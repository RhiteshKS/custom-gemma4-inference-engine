// spec_accept: acceptance rate of MTP drafters against this engine's exact greedy decode (no speculation yet).
//
//   spec_accept --drafter BASE[:VOCAB] [--drafter ...] [--prompts-file F] [--tokens N] [--k K] [--model-dir D]
//
// Greedy-decodes every prompt with the production graph path. After each step at position p (output t = the token at
// p+1), every drafter proposes K tokens from (t, the target's normed final hidden state at p, the target KV < p+1);
// the proposals are compared with the tokens the target actually produces next. A round that verifies k drafts would
// accept the longest matching prefix (capped at k) plus the target's own next token, so tokens / round for k drafts =
// 1 + E[min(run, k)] over all start positions. VOCAB (optional) limits the drafter's LM head to token ids < VOCAB.
// Draft time per step is measured with CUDA events (the drafter runs as a CUDA graph).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/models/gemma4_26b/drafter.h"
#include "engine/models/gemma4_26b/model.h"
#include "engine/models/gemma4_26b/tokenizer.h"

using namespace g4;

int main(int argc, char** argv) {
  std::string dir = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine";
  std::string prompts_file;
  std::vector<std::string> specs;
  int n_tokens = 256, K = 6;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--drafter") specs.push_back(next());
    else if (a == "--prompts-file") prompts_file = next();
    else if (a == "--tokens") n_tokens = std::atoi(next().c_str());
    else if (a == "--k") K = std::min(Drafter::kMaxDraft, std::atoi(next().c_str()));
    else if (a == "--model-dir") dir = next();
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }
  ENGINE_CHECK(!specs.empty(), "need --drafter BASE[:VOCAB]");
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
  opt.vram_reserve += specs.size() * (260u << 20);  // room for the drafters (loaded after the expert pool)
  Model model(opt);
  struct D {
    std::string name;
    std::unique_ptr<Drafter> d;
    std::vector<int> run;  // per start position: matching prefix length (<= K)
    double ms = 0;
    int calls = 0;
  };
  std::vector<D> ds;
  for (const auto& s : specs) {
    const auto c = s.rfind(':');
    const std::string base = c == std::string::npos ? s : s.substr(0, c);
    const int vocab = c == std::string::npos ? 0 : std::atoi(s.c_str() + c + 1);
    ds.push_back({s, std::make_unique<Drafter>(base, model.draft_target(), vocab), {}, 0, 0});
  }
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  const cudaStream_t s = model.draft_target().s;
  for (size_t pi = 0; pi < prompts.size(); pi++) {
    const auto ids = tok.encode(Tokenizer::chat_prompt(prompts[pi]));
    int pos = static_cast<int>(ids.size());
    int next = model.prefill(ids.data(), pos, 0);
    std::vector<int> out{next};                         // out[j] = token at position pos0 + j
    std::vector<std::vector<std::vector<int>>> drafts(ds.size());  // [drafter][j] = drafts made after out[j]
    const int pos0 = pos;
    for (int i = 0; i < n_tokens && pos + 1 < model.max_ctx(); i++) {
      if (next == kEos || next == kEndOfTurn) break;
      next = model.step(next, pos++);  // greedy token at pos (out.back() was fed at pos - 1 ... see below)
      out.push_back(next);
      // drafts following `next` (position pos, not processed yet), from the hidden state of position pos - 1
      for (size_t d = 0; d < ds.size(); d++) {
        CUDA_CHECK(cudaEventRecord(e0, s));
        ds[d].d->draft(next, pos, model.final_hidden(), K);
        CUDA_CHECK(cudaEventRecord(e1, s));
        ds[d].d->sync();
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (i >= 2) {  // skip graph captures
          ds[d].ms += ms;
          ds[d].calls++;
        }
        drafts[d].push_back(std::vector<int>(ds[d].d->drafts_host(), ds[d].d->drafts_host() + K));
      }
    }
    (void)pos0;
    // drafts[d][j] were made after out[j+1] was produced: they predict out[j+2 ..]
    for (size_t d = 0; d < ds.size(); d++) {
      for (size_t j = 0; j < drafts[d].size(); j++) {
        int r = 0;
        while (r < K && j + 2 + r < out.size() && drafts[d][j][r] == out[j + 2 + r]) r++;
        if (j + 2 + std::min(r, K - 1) >= out.size() && r < K) continue;  // ran past the end: unknown, skip
        ds[d].run.push_back(r);
      }
    }
    std::fprintf(stderr, "prompt %zu: %zu tokens\n", pi, out.size());
  }
  for (auto& d : ds) {
    const double n = static_cast<double>(d.run.size());
    std::printf("\n%s: %zu start positions, draft %.3f ms per step (%d calls of %d steps)\n", d.name.c_str(),
                d.run.size(), d.calls ? d.ms / d.calls / K : 0.0, d.calls, K);
    std::printf("  j  P(run>=j)  P(draft j ok | j-1 ok)  tokens/round with k=j drafts\n");
    double prev = 1.0, tpr = 1.0;
    for (int j = 1; j <= K; j++) {
      const double c = std::count_if(d.run.begin(), d.run.end(), [&](int r) { return r >= j; }) / n;
      tpr += c;
      std::printf("  %d  %8.3f  %22.3f  %10.3f\n", j, c, prev > 0 ? c / prev : 0.0, tpr);
      prev = c;
    }
  }
  return 0;
}
