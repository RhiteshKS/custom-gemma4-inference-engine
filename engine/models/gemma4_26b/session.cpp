#include "engine/models/gemma4_26b/session.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "engine/core/timer.h"

namespace g4 {

static std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
  return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

std::string Session::render(const std::vector<ChatMessage>& msgs) {
  std::string p = "<bos>";
  size_t i = 0;
  if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
    p += "<|turn>system\n" + trim(msgs[0].content) + "<turn|>\n";
    i = 1;
  }
  for (; i < msgs.size(); i++) {
    const auto& m = msgs[i];
    if (m.role == "assistant" || m.role == "model")
      p += "<|turn>model\n<|channel>thought\n<channel|>" + trim(m.content) + "<turn|>\n";
    else
      p += "<|turn>" + m.role + "\n" + trim(m.content) + "<turn|>\n";
  }
  p += "<|turn>model\n<|channel>thought\n<channel|>";
  return p;
}

// Longest prefix of `prompt` whose KV is still valid in the cache.
int Session::reusable_prefix(const std::vector<int>& prompt) const {
  int n = 0;
  const int lim = static_cast<int>(std::min(prompt.size(), cached_.size()));
  while (n < lim && prompt[n] == cached_[n]) n++;
  // the last prompt token is always re-run: its logits produce the first new token
  if (n >= static_cast<int>(prompt.size())) n = static_cast<int>(prompt.size()) - 1;
  // local layers: positions older than cached.size() - kLocalRing were overwritten in the ring; the first new query
  // (position n) still needs keys back to n - (kWindow - 1)
  const int oldest = std::max(0, static_cast<int>(cached_.size()) - kLocalRing);
  if (n > 0 && oldest > 0 && n - (kWindow - 1) < oldest) n = 0;
  return std::max(0, n);
}

int Session::sample(const GenParams& p) {
  m_.copy_logits(logits_.data());
  const float inv_t = 1.0f / p.temperature;
  const int k = std::clamp(p.top_k, 1, kVocab);
  std::vector<int> idx(kVocab);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return logits_[a] > logits_[b]; });
  std::vector<double> pr(k);
  double mx = logits_[idx[0]] * inv_t, sum = 0;
  for (int i = 0; i < k; i++) sum += (pr[i] = std::exp(logits_[idx[i]] * inv_t - mx));
  // top-p: smallest prefix with cumulative probability >= top_p
  double cum = 0;
  int keep = k;
  for (int i = 0; i < k; i++) {
    cum += pr[i] / sum;
    if (cum >= p.top_p) { keep = i + 1; break; }
  }
  double tot = 0;
  for (int i = 0; i < keep; i++) tot += pr[i];
  double r = std::uniform_real_distribution<double>(0.0, tot)(rng_);
  for (int i = 0; i < keep; i++) {
    r -= pr[i];
    if (r <= 0) return idx[i];
  }
  return idx[keep - 1];
}

GenStats Session::generate(const std::vector<int>& prompt, const GenParams& p,
                           const std::function<bool(const std::string&)>& on_text) {
  GenStats st;
  st.prompt_tokens = static_cast<int>(prompt.size());
  const int max_ctx = m_.max_ctx();
  if (prompt.empty() || static_cast<int>(prompt.size()) >= max_ctx) {
    st.finish_reason = "length";
    return st;
  }
  if (p.seed) rng_.seed(p.seed);
  if (logits_.empty()) logits_.resize(kVocab);
  const double t0 = engine::now_ms();
  m_.set_need_logits(p.temperature > 0);  // sampling needs every logit; greedy can use the progressive LM head
  const int reuse = reusable_prefix(prompt);
  st.reused_tokens = reuse;
  st.prefilled_tokens = static_cast<int>(prompt.size()) - reuse;
  int next = m_.prefill(prompt.data() + reuse, st.prefilled_tokens, reuse);
  cached_.assign(prompt.begin(), prompt.end());
  if (p.temperature > 0) next = sample(p);
  st.ttft_ms = engine::now_ms() - t0;

  const double t1 = engine::now_ms();
  std::string pending;
  int pos = static_cast<int>(prompt.size());
  st.finish_reason = "length";
  // speculative decoding (greedy + drafter): a round yields 1..k+1 tokens; all but the last are already fed
  const bool spec = p.temperature <= 0 && m_.spec_ready() && p.spec;
  int ready[Model::kMaxVerify];
  int n_ready = 0, i_ready = 0;
  while (st.gen_tokens < p.max_new) {
    if (next == kEndOfTurn || next == kEos) {
      st.finish_reason = "stop";
      break;
    }
    st.gen_tokens++;
    std::string piece = t_.decode_piece(next, pending);
    if (!piece.empty() && !on_text(piece)) {
      st.finish_reason = "cancelled";
      break;
    }
    if (pos + 1 >= max_ctx || st.gen_tokens >= p.max_new) break;
    if (i_ready < n_ready) {  // `next` was fed by the last speculative round
      cached_.push_back(next);
      pos++;
      next = ready[i_ready++];
      continue;
    }
    if (spec && m_.spec_useful(pos)) {
      const int fed = next;
      n_ready = m_.spec_step(fed, pos, ready, std::min(Model::kMaxVerify, p.max_new - st.gen_tokens));
      cached_.push_back(fed);
      pos++;
      next = ready[0];
      i_ready = 1;
      continue;
    }
    int fed = next;
    // greedy: the next token's graph is launched ahead whenever the next iteration will feed it (unless it stops)
    const bool more = p.temperature <= 0 && pos + 2 < max_ctx && st.gen_tokens + 1 < p.max_new;
    next = m_.step(fed, pos++, nullptr, more ? Model::kAheadArgmax : Model::kAheadNone);
    cached_.push_back(fed);
    if (p.temperature > 0) next = sample(p);
  }
  if (!pending.empty()) on_text(pending);
  st.decode_ms = engine::now_ms() - t1;
  if (m_.ahead_pending()) {  // cancelled with the next token already running: complete it, its KV entry is valid
    m_.finish_ahead();
    cached_.push_back(next);
  }
  return st;
}

}  // namespace g4
