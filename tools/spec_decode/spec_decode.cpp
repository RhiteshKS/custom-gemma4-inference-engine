// spec_decode: speculative greedy decoding with the MTP drafter vs plain greedy decoding.
//
//   spec_decode --drafter BASE[:VOCAB] [--k K] [--prompts-file F] [--tokens N] [--check] [--plain 0|1] [--model-dir D]
//
// --check: correctness of the multi-row verification step. Learning of the adaptive expert cache is off, so expert
//   residency is fixed; per prompt, a plain greedy decode records every position's token and final hidden state, then
//   the same continuation is re-run through Model::verify in rows of 2..4 (teacher-forced) and every row's greedy
//   token and final hidden state must equal the plain step's bit for bit.
// default: per prompt, plain greedy decode (production path, launch-ahead) and speculative greedy decode (rounds: the
//   drafter proposes K tokens, the target verifies [t, d1..dK] in one step, the longest matching prefix + the target's
//   own next token are accepted); prints tok/s of both, acceptance, and whether the texts are equal (they can differ
//   only where the expert residency differs between the two schedules and a near-tie flips; see docs/perf.md).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/core/timer.h"
#include "engine/models/gemma4_26b/drafter.h"
#include "engine/models/gemma4_26b/model.h"
#include "engine/models/gemma4_26b/tokenizer.h"

using namespace g4;

static bool stop_token(int t) { return t == kEos || t == kEndOfTurn; }

int main(int argc, char** argv) {
  std::string dir = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine";
  std::string prompts_file, spec;
  int n_tokens = 256, K = 2;
  bool check = false, plain = true, adaptive = true, spec_on = true;
  std::string out_path;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--drafter") spec = next();
    else if (a == "--prompts-file") prompts_file = next();
    else if (a == "--tokens") n_tokens = std::atoi(next().c_str());
    else if (a == "--k") K = std::atoi(next().c_str());
    else if (a == "--check") check = true;
    else if (a == "--plain") plain = std::atoi(next().c_str()) != 0;
    else if (a == "--spec") spec_on = std::atoi(next().c_str()) != 0;
    else if (a == "--out") out_path = next();
    else if (a == "--adaptive") adaptive = std::atoi(next().c_str()) != 0;
    else if (a == "--model-dir") dir = next();
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }
  ENGINE_CHECK(K >= 1 && K < Model::kMaxVerify, "--k must be 1..%d", Model::kMaxVerify - 1);
  std::vector<std::string> prompts;
  if (!prompts_file.empty()) {
    std::ifstream in(prompts_file);
    for (std::string l; std::getline(in, l);)
      if (!l.empty()) prompts.push_back(l);
  } else {
    prompts.push_back("Explain how a hash map works, with an example in C++.");
  }
  Tokenizer tok(dir + "/tokenizer.bin");
  ModelOptions opt;
  opt.weights_dir = dir;
  if (!spec.empty()) opt.vram_reserve += 260u << 20;  // the drafter is loaded after the expert pool
  Model model(opt);
  std::unique_ptr<Drafter> dr;
  if (!spec.empty()) {
    const auto c = spec.rfind(':');
    dr = std::make_unique<Drafter>(c == std::string::npos ? spec : spec.substr(0, c), model.draft_target(),
                                   c == std::string::npos ? 0 : std::atoi(spec.c_str() + c + 1));
  }

  if (check) {
    model.set_adaptive(false);
    int bad = 0, rows = 0;
    for (size_t pi = 0; pi < prompts.size(); pi++) {
      const auto ids = tok.encode(Tokenizer::chat_prompt(prompts[pi]));
      const int p0 = static_cast<int>(ids.size());
      int next = model.prefill(ids.data(), p0, 0);
      std::vector<int> seq{next};
      std::vector<float> hid;  // [i][kHidden]: final hidden at position p0 + i
      for (int i = 0; i < n_tokens; i++) {
        next = model.step(seq.back(), p0 + i);
        seq.push_back(next);
        hid.resize(hid.size() + kHidden);
        CUDA_CHECK(cudaMemcpy(hid.data() + hid.size() - kHidden, model.final_hidden(), sizeof(float) * kHidden,
                              cudaMemcpyDeviceToHost));
      }
      model.prefill(ids.data(), p0, 0);  // same KV prefix, then the continuation again in verify rows
      int i = 0, n = 2;
      std::vector<float> h(kHidden);
      while (i < n_tokens) {
        const int m = std::min(n, n_tokens - i);
        int out[Model::kMaxVerify];
        model.verify(seq.data() + i, m, p0 + i, out);
        for (int j = 0; j < m; j++) {
          CUDA_CHECK(cudaMemcpy(h.data(), model.verify_hidden(j), sizeof(float) * kHidden, cudaMemcpyDeviceToHost));
          const bool same_h = std::memcmp(h.data(), hid.data() + static_cast<size_t>(i + j) * kHidden,
                                          sizeof(float) * kHidden) == 0;
          const bool same_t = out[j] == seq[i + j + 1];
          rows++;
          if (!same_h || !same_t) {
            if (bad < 10)
              std::printf("prompt %zu pos %d (row %d of %d): token %s (%d vs %d), hidden %s\n", pi, p0 + i + j, j, m,
                          same_t ? "same" : "DIFF", out[j], seq[i + j + 1], same_h ? "same" : "DIFF");
            bad++;
          }
        }
        i += m;
        n = n == Model::kMaxVerify ? 2 : n + 1;
      }
      std::fprintf(stderr, "prompt %zu checked\n", pi);
    }
    std::printf("verify check: %d of %d rows differ -> %s\n", bad, rows, bad ? "FAIL" : "PASS (bitwise identical)");
    return bad ? 1 : 0;
  }

  ENGINE_CHECK(dr || !spec_on, "need --drafter (or --spec 0: plain decoding only, without the drafter's VRAM)");
  model.set_adaptive(adaptive);  // 0: fixed expert residency (then spec == plain bit for bit)
  double plain_ms = 0, spec_ms = 0, draft_ms = 0, verify_ms = 0, commit_ms = 0, cpu_ms = 0, wait_ms = 0;
  int plain_n = 0, spec_n = 0, rounds = 0, accepted = 0, same_texts = 0;
  for (size_t pi = 0; pi < prompts.size(); pi++) {
    const auto ids = tok.encode(Tokenizer::chat_prompt(prompts[pi]));
    const int p0 = static_cast<int>(ids.size());
    std::vector<int> a, b;
    if (plain) {  // plain greedy, production path
      int next = model.prefill(ids.data(), p0, 0);
      a.push_back(next);
      const double t0 = engine::now_ms();
      int pos = p0;
      while (static_cast<int>(a.size()) < n_tokens && !stop_token(a.back())) {
        const bool more = static_cast<int>(a.size()) + 1 < n_tokens;
        next = model.step(a.back(), pos++, nullptr, more ? Model::kAheadArgmax : Model::kAheadNone);
        a.push_back(next);
      }
      if (model.ahead_pending()) model.finish_ahead();
      plain_ms += engine::now_ms() - t0;
      plain_n += static_cast<int>(a.size()) - 1;
    }
    if (spec_on) {  // speculative greedy
      int t = model.prefill(ids.data(), p0, 0);
      b.push_back(t);
      const double t0 = engine::now_ms();
      int pos = p0;
      const float* hprev = model.final_hidden();
      while (static_cast<int>(b.size()) < n_tokens && !stop_token(b.back())) {
        const int k = std::min(K, n_tokens - static_cast<int>(b.size()) - 1);
        int rows[Model::kMaxVerify], out[Model::kMaxVerify];
        rows[0] = t;
        double c0 = engine::now_ms();
        if (k > 0) {
          dr->draft(t, pos, hprev, k);
          dr->sync();
          for (int j = 0; j < k; j++) rows[1 + j] = dr->drafts_host()[j];
        }
        double c1 = engine::now_ms();
        const double cpu0 = model.times.cpu_moe_ms, w0 = model.times.gpu_wait_ms;
        model.verify(rows, k + 1, pos, out);
        double c2 = engine::now_ms();
        draft_ms += c1 - c0;
        verify_ms += c2 - c1;
        cpu_ms += model.times.cpu_moe_ms - cpu0;
        wait_ms += model.times.gpu_wait_ms - w0;
        int m = 0;
        while (m < k && rows[1 + m] == out[m]) m++;
        int emitted = 0;
        for (int j = 0; j <= m; j++) {
          b.push_back(out[j]);
          emitted++;
          if (stop_token(out[j]) || static_cast<int>(b.size()) >= n_tokens) break;
        }
        const double c3 = engine::now_ms();
        model.verify_commit(emitted);
        commit_ms += engine::now_ms() - c3;
        rounds++;
        accepted += emitted - 1;
        hprev = model.verify_hidden(emitted - 1);
        t = b.back();
        pos += emitted;
      }
      spec_ms += engine::now_ms() - t0;
      spec_n += static_cast<int>(b.size()) - 1;
    }
    size_t d = 0;
    while (d < a.size() && d < b.size() && a[d] == b[d]) d++;
    const bool same = plain && a == b;
    same_texts += same;
    std::printf("prompt %zu: plain %zu tokens, spec %zu tokens, %s\n", pi, a.size(), b.size(),
                !plain ? "-" : same ? "identical" : ("first difference at token " + std::to_string(d)).c_str());
    std::fflush(stdout);
    if (!out_path.empty()) {
      FILE* f = std::fopen(out_path.c_str(), pi == 0 ? "w" : "a");
      for (int x : spec_on ? b : a) std::fprintf(f, "%d ", x);
      std::fputc('\n', f);
      std::fclose(f);
    }
  }
  if (plain) std::printf("plain: %d tokens, %.1f tok/s\n", plain_n, plain_n / plain_ms * 1000);
  std::printf("spec k=%d: %d tokens, %.1f tok/s, %d rounds, %.2f tokens/round, acceptance %.3f; identical texts %d of "
              "%zu\n",
              K, spec_n, spec_n / spec_ms * 1000, rounds, static_cast<double>(spec_n) / std::max(rounds, 1),
              static_cast<double>(accepted) / std::max(1, rounds * K), same_texts, prompts.size());
  std::printf("per round: draft %.2f ms, verify %.2f ms (CPU experts %.2f, host waiting for GPU %.2f), commit %.3f ms\n",
              draft_ms / std::max(rounds, 1), verify_ms / std::max(rounds, 1), cpu_ms / std::max(rounds, 1),
              wait_ms / std::max(rounds, 1), commit_ms / std::max(rounds, 1));
  if (model.verify_profile_rounds() > 0) {
    std::printf("verify GPU stages (G4_VERIFY_PROF=1), ms per round over %d rounds:\n", model.verify_profile_rounds());
    for (int i = 0; i < Model::kVerifyStageCount; i++)
      std::printf("  %-18s %7.3f\n", Model::kVerifyStages[i], model.verify_profile()[i] / model.verify_profile_rounds());
  }
  return 0;
}
