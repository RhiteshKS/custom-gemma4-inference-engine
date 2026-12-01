// attn_check: end-to-end validation of global decode attention backends (kernels.h set_global_decode_tc) at long
// context, against the production kernel (v2) on the same prefilled KV cache.
//
//   attn_check --doc F [--doc F ...] [--ctx 4096,16384,...] [--tokens 128] [--variants 0,6,3,1,2] [--needle 1]
//
// Teacher forcing: the documents ("<bos>" + concatenation, truncated to ctx tokens) are prefilled except the last
// `tokens`, which are then fed one by one through the decode path with each variant (the prefill does not use decode
// attention, so every variant starts from the identical KV cache; decode positions are rewritten before they are
// read). Per variant vs the first one: max |logit difference|, mean / max KL(ref || variant) of the softmax, top-1
// agreement, continuation NLL / perplexity, and routing agreement (identical top-8 expert sets per (token, layer)).
// Needle retrieval (--needle 1): a "secret code" sentence at 10% / 50% / 90% depth of a ctx-token haystack, a chat
// question at the end, 12 greedy tokens per variant (the first comes from the prefill, the rest from decode).
// Eager decode path (dump hooks; graph == eager), adaptive expert cache off (fixed residency: CPU / GPU expert
// placement stays the same for every variant).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "engine/core/mmap_file.h"
#include "engine/core/timer.h"
#include "engine/models/gemma4_26b/kernels.h"
#include "engine/models/gemma4_26b/model.h"
#include "engine/models/gemma4_26b/tokenizer.h"

using namespace g4;

static std::vector<int> parse_list(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  for (std::string x; std::getline(ss, x, ',');) v.push_back(std::atoi(x.c_str()));
  return v;
}

static const char* vname(int v) {
  static const char* n[] = {"v2 fp32", "fp16 QK + fp32 PV", "fp32 QK + fp16 PV", "fp16 both",
                            "fp32 (tc kernel)", "split QK", "split QK + P"};
  return v >= 0 && v <= 6 ? n[v] : "?";
}

static void set_variant(int v) { set_global_decode_tc(v, 16, 2); }

static double log_softmax_at(const float* x, int n, int i, double* lse_out = nullptr) {
  double m = -1e300;
  for (int k = 0; k < n; k++) m = std::max(m, double(x[k]));
  double s = 0;
  for (int k = 0; k < n; k++) s += std::exp(double(x[k]) - m);
  const double lse = m + std::log(s);
  if (lse_out) *lse_out = lse;
  return double(x[i]) - lse;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  std::string dir = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine";
  std::vector<std::string> docs;
  std::vector<int> ctxs = {4096, 16384, 32768, 65536}, variants = {0, 6, 3, 1, 2};
  int T = 128, needle = 1;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--doc") docs.push_back(engine::read_text_file(next()));
    else if (a == "--ctx") ctxs = parse_list(next());
    else if (a == "--tokens") T = std::atoi(next().c_str());
    else if (a == "--variants") variants = parse_list(next());
    else if (a == "--needle") needle = std::atoi(next().c_str());
    else if (a == "--model-dir") dir = next();
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }
  if (docs.empty()) {
    std::fprintf(stderr, "usage: attn_check --doc F [--doc F ...] [--ctx a,b] [--tokens N] [--variants 0,6,...]\n");
    return 1;
  }
  Tokenizer tok(dir + "/tokenizer.bin");
  std::string all;
  for (auto& d : docs) all += d + "\n\n";
  const std::vector<int> stream = tok.encode("<bos>" + all);
  const int max_ctx = *std::max_element(ctxs.begin(), ctxs.end());
  std::printf("documents: %zu tokens\n", stream.size());
  ModelOptions opt;
  opt.weights_dir = dir;
  opt.max_ctx = max_ctx + 256;
  opt.adaptive_experts = 0;
  Model model(opt);
  model.set_need_logits(true);
  constexpr size_t RT = size_t(kLayers) * kTopK;

  for (int ctx : ctxs) {
    if (ctx > static_cast<int>(stream.size())) {
      std::printf("ctx %d: documents too short, skipped\n", ctx);
      continue;
    }
    const int P = ctx - T;
    double t0 = engine::now_ms();
    model.prefill(stream.data(), P, 0);
    std::printf("\n== teacher forcing: ctx %d (prefill %d tokens, %.1f s), %d forced tokens\n", ctx, P,
                (engine::now_ms() - t0) / 1000, T - 1);
    std::vector<float> ref_logits(size_t(T - 1) * kVocab), lg(kVocab);
    std::vector<int> ref_routes, ref_top;
    for (size_t vi = 0; vi < variants.size(); vi++) {
      const int v = variants[vi];
      set_variant(v);
      std::vector<int> routes;
      model.dump_topk = &routes;
      double nll = 0, maxd = 0, kl_sum = 0, kl_max = 0;
      int top_agree = 0, route_same = 0, route_diff_experts = 0;
      t0 = engine::now_ms();
      for (int t = 0; t + 1 < T; t++) {
        float* out = vi == 0 ? ref_logits.data() + size_t(t) * kVocab : lg.data();
        model.step(stream[P + t], P + t, out);
        const int target = stream[P + t + 1];
        nll -= log_softmax_at(out, kVocab, target);
        const int top = static_cast<int>(std::max_element(out, out + kVocab) - out);
        if (vi == 0) {
          ref_top.push_back(top);
          continue;
        }
        top_agree += top == ref_top[t];
        const float* r = ref_logits.data() + size_t(t) * kVocab;
        double lr, lv;
        log_softmax_at(r, kVocab, 0, &lr);
        log_softmax_at(out, kVocab, 0, &lv);
        double kl = 0;
        for (int k = 0; k < kVocab; k++) {
          maxd = std::max(maxd, std::fabs(double(out[k]) - r[k]));
          const double pr = double(r[k]) - lr;
          kl += std::exp(pr) * (pr - (double(out[k]) - lv));
        }
        kl_sum += kl;
        kl_max = std::max(kl_max, kl);
      }
      model.dump_topk = nullptr;
      if (vi == 0) ref_routes = routes;
      else {
        for (size_t s = 0; s < routes.size() / kTopK && s < ref_routes.size() / kTopK; s++) {
          std::vector<int> a(routes.begin() + s * kTopK, routes.begin() + (s + 1) * kTopK),
              b(ref_routes.begin() + s * kTopK, ref_routes.begin() + (s + 1) * kTopK);
          std::sort(a.begin(), a.end());
          std::sort(b.begin(), b.end());
          int common = 0;
          for (int x : a) common += std::binary_search(b.begin(), b.end(), x);
          route_same += common == kTopK;
          route_diff_experts += kTopK - common;
        }
      }
      const int n = T - 1;
      const double ms = (engine::now_ms() - t0) / n;
      if (vi == 0)
        std::printf("%-20s NLL %.4f  ppl %.3f  (%.1f ms/token eager)\n", vname(v), nll / n, std::exp(nll / n), ms);
      else
        std::printf("%-20s NLL %.4f  ppl %.3f  top-1 %d/%d  KL mean %.2e max %.2e  max|dlogit| %.3e  routing %zu/%zu "
                    "identical (%d experts differ)  (%.1f ms/token)\n",
                    vname(v), nll / n, std::exp(nll / n), top_agree, n, kl_sum / n, kl_max, maxd, size_t(route_same),
                    routes.size() / kTopK, route_diff_experts, ms);
      (void)RT;
    }
  }

  if (needle) {
    const char* depths_name[] = {"10%", "50%", "90%"};
    const double depths[] = {0.1, 0.5, 0.9};
    const std::string codes[] = {"482917", "730256", "159384"};
    for (int ctx : ctxs) {
      for (int di = 0; di < 3; di++) {
        // haystack of ~ctx tokens (character budget from the measured chars / token of the documents)
        const double cpt = double(all.size()) / stream.size();
        const size_t chars = std::min(all.size(), size_t((ctx - 200) * cpt));
        std::string hay = all.substr(0, chars);
        size_t at = hay.find('\n', size_t(chars * depths[di]));
        if (at == std::string::npos) at = size_t(chars * depths[di]);
        hay.insert(at + 1, "Important: the secret code is " + codes[di] + ". Remember it.\n");
        const auto ids = tok.encode(Tokenizer::chat_prompt(
            hay + "\n\nWhat is the secret code mentioned in the text above? Answer with the code only."));
        if (static_cast<int>(ids.size()) + 16 > model.max_ctx()) {
          std::printf("needle ctx %d: %zu tokens do not fit\n", ctx, ids.size());
          continue;
        }
        const int first = model.prefill(ids.data(), static_cast<int>(ids.size()), 0);
        std::printf("needle ctx %d (%zu tokens) depth %s code %s:", ctx, ids.size(), depths_name[di], codes[di].c_str());
        std::vector<int> scratch;  // dump hook: eager path, so the variant switch takes effect (no captured graph)
        model.dump_topk = &scratch;
        for (int v : variants) {
          set_variant(v);
          std::vector<int> out = {first};
          int next = first, pos = static_cast<int>(ids.size());
          for (int i = 0; i < 11; i++) out.push_back(next = model.step(next, pos++));
          std::string text = tok.decode(out);
          for (auto& ch : text)
            if (ch == '\n') ch = ' ';
          const bool ok = text.find(codes[di]) != std::string::npos;
          std::printf("  [%s] %s '%s'", vname(v), ok ? "OK" : "MISS", text.substr(0, 24).c_str());
        }
        model.dump_topk = nullptr;
        std::printf("\n");
      }
    }
  }
  set_global_decode_tc(0);
  return 0;
}
