// g4: command-line runner for the Gemma-4 26B-A4B engine.
//   g4 --prompt "..." [--max-new N] [--threads T] [--model-dir DIR] [--dump FILE] [--raw-ids 1,2,3]
//   g4 --prompts-file F --stats OUT     run every line of F as its own chat; write expert usage counts to OUT
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine/core/timer.h"
#include "engine/models/gemma4_26b/model.h"
#include "engine/models/gemma4_26b/tokenizer.h"

struct RunResult {
  double ttft_ms = 0, decode_ms = 0;
  int prompt_tokens = 0, decode_steps = 0;
};

static bool g_batched_prefill = true;
static bool g_spec = false;  // greedy speculative decoding (the model has a drafter; graph path)

static RunResult run_chat(g4::Model& model, const g4::Tokenizer& tok, const std::vector<int>& ids, int max_new,
                          bool print, std::vector<int>* out_ids) {
  RunResult r;
  r.prompt_tokens = static_cast<int>(ids.size());
  double t_start = engine::now_ms();
  int next = 0, pos = 0;
  g4::StepTimes before = model.times;
  if (g_batched_prefill) {
    next = model.prefill(ids.data(), static_cast<int>(ids.size()), 0);
    pos = static_cast<int>(ids.size());
  } else {
    for (int id : ids) next = model.step(id, pos++);
  }
  double t_first = engine::now_ms();
  if (print)
    std::fprintf(stderr, "[prefill] %.1f ms: CPU experts %.1f ms, host waiting on GPU %.1f ms, GPU expert share %.1f%%\n",
                 t_first - t_start, model.times.cpu_moe_ms - before.cpu_moe_ms,
                 model.times.gpu_wait_ms - before.gpu_wait_ms,
                 100.0 * (model.times.gpu_expert_hits - before.gpu_expert_hits) /
                     std::max<uint64_t>(1, model.times.expert_total - before.expert_total));
  if (print && engine::cpu::g_moe_batch_profile.calls) {
    const auto& BP = engine::cpu::g_moe_batch_profile;
    std::fprintf(stderr, "[prefill] CPU expert phases (total): quant %.1f  gate_up %.1f  act %.1f  down %.1f ms\n",
                 BP.quant, BP.gate_up, BP.act, BP.down);
  }
  if (print && engine::cpu::g_moe_batch_profile.calls)
    std::fprintf(stderr,
                 "[prefill] per layer-chunk: CPU %.1f experts (%.1f token-pairs), streamed to GPU %.1f experts\n",
                 double(engine::cpu::g_moe_batch_profile.experts) / engine::cpu::g_moe_batch_profile.calls,
                 double(engine::cpu::g_moe_batch_profile.pairs) / engine::cpu::g_moe_batch_profile.calls,
                 double(model.times.streamed_experts - before.streamed_experts) / engine::cpu::g_moe_batch_profile.calls);
  model.dump = nullptr;
  model.dump_topk = nullptr;
  std::string pending;
  int n_gen = 0;
  int ready[g4::Model::kMaxVerify], n_ready = 0, i_ready = 0;  // speculative round: all but the last already fed
  while (n_gen < max_new && pos < model.max_ctx()) {
    if (out_ids) out_ids->push_back(next);
    n_gen++;
    if (next == g4::kEndOfTurn || next == g4::kEos) break;
    if (print) {
      std::fputs(tok.decode_piece(next, pending).c_str(), stdout);
      std::fflush(stdout);
    }
    if (i_ready < n_ready) {
      pos++;
      next = ready[i_ready++];
      continue;
    }
    if (g_spec && model.spec_useful(pos)) {
      n_ready = model.spec_step(next, pos, ready, std::min(g4::Model::kMaxVerify, std::max(1, max_new - n_gen)));
      pos++;
      next = ready[0];
      i_ready = 1;
      continue;
    }
    // launch-ahead when the next iteration will feed the returned token (a stop token is skipped on the device)
    const bool more = n_gen < max_new && pos + 1 < model.max_ctx();
    next = model.step(next, pos, nullptr, more ? g4::Model::kAheadArgmax : g4::Model::kAheadNone);
    pos++;
  }
  if (print) std::printf("\n");
  r.ttft_ms = t_first - t_start;
  r.decode_ms = engine::now_ms() - t_first;
  r.decode_steps = n_gen > 1 ? n_gen - 1 : 0;
  return r;
}

int main(int argc, char** argv) {
  std::string dir = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine";
  std::string prompt = "What is the capital of France? Answer in one sentence.";
  std::string dump_path, raw_ids, prompts_file, stats_path;
  int max_new = 64;
  std::string drafter = "auto";  // auto: MODEL_DIR/drafter_qat if present; none: plain decoding; else a path base
  g4::ModelOptions opt;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--prompt") prompt = next();
    else if (a == "--prompt-file") prompt = engine::read_text_file(next());
    else if (a == "--max-new") max_new = std::atoi(next().c_str());
    else if (a == "--threads") opt.cpu_threads = std::atoi(next().c_str());
    else if (a == "--ctx") opt.max_ctx = std::atoi(next().c_str());
    else if (a == "--gpu-experts") opt.gpu_experts = std::atoi(next().c_str());
    else if (a == "--kv-fp8") opt.kv_fp8 = true;
    else if (a == "--adaptive") opt.adaptive_experts = std::atoi(next().c_str());
    else if (a == "--adaptive-uploads") opt.adaptive_uploads = std::atoi(next().c_str());
    else if (a == "--global-kv") opt.global_kv = std::atoi(next().c_str());
    else if (a == "--vram-reserve") opt.vram_reserve = size_t(std::atoi(next().c_str())) << 20;  // MB
    else if (a == "--expert-counts") opt.expert_counts_path = next();
    else if (a == "--no-graph") opt.use_graph = false;
    else if (a == "--no-prefill") g_batched_prefill = false;
    else if (a == "--staging") opt.staging_slots = std::atoi(next().c_str());
    else if (a == "--pinned") opt.pinned_experts = std::atoi(next().c_str());
    else if (a == "--host-reserve") opt.host_reserve = size_t(std::atoi(next().c_str())) << 20;  // MB
    else if (a == "--no-fuse") opt.fused = false;
    else if (a == "--prefill-super") opt.prefill_super = std::atoi(next().c_str());
    else if (a == "--drafter") drafter = next();
    else if (a == "--spec-k") opt.spec_k = std::atoi(next().c_str());
    else if (a == "--model-dir") dir = next();
    else if (a == "--dump") dump_path = next();
    else if (a == "--raw-ids") raw_ids = next();
    else if (a == "--prompts-file") prompts_file = next();
    else if (a == "--stats") stats_path = next();
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }

  double t0 = engine::now_ms();
  g4::Tokenizer tok(dir + "/tokenizer.bin");
  opt.weights_dir = dir;
  opt.drafter = g4::resolve_drafter(drafter, dir);
  if (!dump_path.empty()) opt.drafter.clear();  // golden dumps: plain decoding, no drafter
  g4::Model model(opt);
  // eager validation (--no-graph) keeps the drafter loaded but unused: same VRAM, so the same expert residency as the
  // speculative graph run it is compared with (tools/check_graph.sh)
  g_spec = model.spec_ready();
  std::fprintf(stderr, "loaded in %.1f s\n", (engine::now_ms() - t0) / 1000);
  if (const char* e = std::getenv("G4_EXACT_EXPERTS")) model.exact_experts = std::atoi(e) != 0;

  // ---- calibration / statistics mode ----
  if (!prompts_file.empty()) {
    std::vector<uint64_t> counts(g4::kLayers * g4::kExperts, 0);
    model.expert_counts = &counts;
    std::istringstream in(engine::read_text_file(prompts_file));
    std::string line;
    int n = 0, total_tokens = 0;
    while (std::getline(in, line)) {
      if (line.empty()) continue;
      std::vector<int> out;
      auto ids = tok.encode(g4::Tokenizer::chat_prompt(line));
      const g4::StepTimes before = model.times;
      RunResult r = run_chat(model, tok, ids, max_new, false, &out);
      total_tokens += r.prompt_tokens + static_cast<int>(out.size());
      const double cpu_per_layer = double(model.times.decode_cpu_experts - before.decode_cpu_experts) /
                                   std::max<uint64_t>(1, model.times.decode_layer_steps - before.decode_layer_steps);
      std::fprintf(stderr, "[%d] %d+%zu tokens  ttft %.0f ms  decode %.1f tok/s  CPU experts/layer %.2f  | %.60s\n",
                   ++n, r.prompt_tokens, out.size(), r.ttft_ms, r.decode_steps * 1000.0 / (r.decode_ms + 1e-9),
                   cpu_per_layer, line.c_str());
    }
    std::fprintf(stderr, "decode CPU experts/layer overall %.3f, adaptive cache uploads %llu\n",
                 double(model.times.decode_cpu_experts) / std::max<uint64_t>(1, model.times.decode_layer_steps),
                 static_cast<unsigned long long>(model.adaptive_uploads()));
    if (!stats_path.empty()) {
      std::ofstream f(stats_path);
      for (int l = 0; l < g4::kLayers; l++) {
        for (int e = 0; e < g4::kExperts; e++) f << counts[l * g4::kExperts + e] << (e + 1 < g4::kExperts ? ' ' : '\n');
      }
      std::fprintf(stderr, "wrote expert counts over %d tokens to %s\n", total_tokens, stats_path.c_str());
    }
    return 0;
  }

  // ---- single prompt ----
  std::vector<int> ids;
  if (!raw_ids.empty()) {
    std::stringstream ss(raw_ids);
    std::string x;
    while (std::getline(ss, x, ',')) ids.push_back(std::atoi(x.c_str()));
  } else {
    ids = tok.encode(g4::Tokenizer::chat_prompt(prompt));
  }
  std::fprintf(stderr, "prompt = %zu tokens\n", ids.size());

  std::vector<float> dump;
  std::vector<int> dump_topk;
  if (!dump_path.empty()) {
    model.dump = &dump;
    model.dump_topk = &dump_topk;
  }
  std::vector<int> out;
  RunResult r = run_chat(model, tok, ids, max_new, true, &out);
  std::fprintf(stderr, "\nTTFT %.1f ms (%d prompt tokens, %.1f ms/token)\n", r.ttft_ms, r.prompt_tokens,
               r.ttft_ms / r.prompt_tokens);
  if (r.decode_steps > 0)
    std::fprintf(stderr, "decode %d tokens: %.1f tok/s (%.1f ms/token)\n", r.decode_steps,
                 r.decode_steps * 1000.0 / r.decode_ms, r.decode_ms / r.decode_steps);
  if (model.times.expert_total)
    std::fprintf(stderr, "GPU expert hit rate (this run): %.1f%%\n",
                 100.0 * model.times.gpu_expert_hits / model.times.expert_total);
  auto& P = engine::cpu::g_moe_profile;
  if (P.calls)
    std::fprintf(stderr, "cpu moe per call: gate_up %.3f  act %.3f  down %.3f ms (%d calls); host waited %.1f ms total\n",
                 P.gate_up / P.calls, P.act / P.calls, P.down / P.calls, P.calls, model.times.gpu_wait_ms);
  std::fprintf(stderr, "generated ids:");
  for (int id : out) std::fprintf(stderr, " %d", id);
  std::fprintf(stderr, "\n");

  if (!dump_path.empty()) {
    std::ofstream f(dump_path, std::ios::binary);
    int32_t hdr[3] = {static_cast<int32_t>(ids.size()), g4::kLayers, g4::kHidden};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(dump.data()), dump.size() * sizeof(float));
    f.write(reinterpret_cast<const char*>(dump_topk.data()), dump_topk.size() * sizeof(int));
    std::fprintf(stderr, "dumped %zu floats to %s\n", dump.size(), dump_path.c_str());
  }
  return 0;
}
