// trace_routing: records, per conversation, the expert routing of the prompt (prefill) and of a greedy decode, the
// decode tokens and the final normed hidden states (LM-head inputs) -- inputs for tools/sim_expert_cache.py and the
// offline LM-head experiment (tools/lmhead_exp).
//
//   trace_routing --out DIR [--tokens N] [--prompts-file F (one prompt per line)] [--prompt-file F (whole file,
//                 repeatable)] [--hidden 0|1] [--layers 0|1]
// Per conversation i: DIR/conv_i.txt   "prompt N" + N lines, "decode M" + M lines; a line = 30 layers x 8 expert ids
//                     DIR/conv_i.tok   decode input tokens (ids, one line)
//                     DIR/conv_i.hid   float32 [M][2816] final normed hidden states (--hidden 1)
//                     DIR/conv_i.rin   float32 [M][30][2816] router inputs (post-attention residual) (--layers 1)
//                     DIR/conv_i.xo    float32 [M][30][2816] layer outputs (--layers 1)
// Runs the eager decode path (dump hooks); routing and tokens are those of the graph path (graph == eager).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine/core/mmap_file.h"
#include "engine/core/timer.h"
#include "engine/models/gemma4_26b/model.h"
#include "engine/models/gemma4_26b/tokenizer.h"

using namespace g4;

static void write_routing(std::ofstream& f, const char* tag, const std::vector<int>& ids) {
  const size_t per = static_cast<size_t>(kLayers) * kTopK, n = ids.size() / per;
  f << tag << ' ' << n << '\n';
  for (size_t t = 0; t < n; t++) {
    for (size_t j = 0; j < per; j++) f << ids[t * per + j] << (j + 1 < per ? ' ' : '\n');
  }
}

int main(int argc, char** argv) {
  std::string dir = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine", out;
  std::vector<std::string> prompts;
  int n_tokens = 256, hidden = 1, layers = 0;
  ModelOptions opt;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--out") out = next();
    else if (a == "--tokens") n_tokens = std::atoi(next().c_str());
    else if (a == "--hidden") hidden = std::atoi(next().c_str());
    else if (a == "--layers") layers = std::atoi(next().c_str());
    else if (a == "--prompts-file") {
      std::istringstream in(engine::read_text_file(next()));
      for (std::string line; std::getline(in, line);)
        if (!line.empty()) prompts.push_back(line);
    } else if (a == "--prompt-file") prompts.push_back(engine::read_text_file(next()));
    else if (a == "--model-dir") dir = next();
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }
  if (out.empty() || prompts.empty()) {
    std::fprintf(stderr, "usage: trace_routing --out DIR [--prompts-file F] [--prompt-file F]...\n");
    return 1;
  }
  Tokenizer tok(dir + "/tokenizer.bin");
  opt.weights_dir = dir;
  Model model(opt);
  for (size_t c = 0; c < prompts.size(); c++) {
    const auto ids = tok.encode(Tokenizer::chat_prompt(prompts[c]));
    if (static_cast<int>(ids.size()) + n_tokens + 1 > model.max_ctx()) {
      std::fprintf(stderr, "conversation %zu: %zu prompt tokens do not fit, skipped\n", c, ids.size());
      continue;
    }
    std::vector<int> pre, dec, toks;
    std::vector<float> hid, rin, xo;
    const double t0 = engine::now_ms();
    model.dump_topk = &pre;
    int next = model.prefill(ids.data(), static_cast<int>(ids.size()), 0);
    model.dump_topk = &dec;
    if (hidden) model.dump_final = &hid;
    if (layers) {
      model.dump_router = &rin;
      model.dump = &xo;
    }
    int pos = static_cast<int>(ids.size());
    for (int i = 0; i < n_tokens; i++) {
      toks.push_back(next);
      next = model.step(next, pos++);
    }
    model.dump_topk = nullptr;
    model.dump_final = nullptr;
    model.dump_router = nullptr;
    model.dump = nullptr;
    const std::string base = out + "/conv_" + std::to_string(c);
    std::ofstream f(base + ".txt");
    write_routing(f, "prompt", pre);
    write_routing(f, "decode", dec);
    std::ofstream ft(base + ".tok");
    for (int t : toks) ft << t << ' ';
    ft << next << '\n';
    if (hidden) {
      std::ofstream fh(base + ".hid", std::ios::binary);
      fh.write(reinterpret_cast<const char*>(hid.data()), static_cast<std::streamsize>(hid.size() * sizeof(float)));
    }
    if (layers) {
      std::ofstream fr(base + ".rin", std::ios::binary), fx(base + ".xo", std::ios::binary);
      fr.write(reinterpret_cast<const char*>(rin.data()), static_cast<std::streamsize>(rin.size() * sizeof(float)));
      fx.write(reinterpret_cast<const char*>(xo.data()), static_cast<std::streamsize>(xo.size() * sizeof(float)));
    }
    std::fprintf(stderr, "conversation %zu: %zu prompt tokens, %d decode tokens, %.1f s\n", c, ids.size(), n_tokens,
                 (engine::now_ms() - t0) / 1000);
  }
  return 0;
}
