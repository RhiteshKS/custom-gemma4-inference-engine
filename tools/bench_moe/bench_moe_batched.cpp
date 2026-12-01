// Microbenchmark: batched CPU MoE (prefill): n_experts experts of one layer, each applied to `tok` tokens out of a
// T-token block. Reports ms per call, us per (expert, token) pair, phase split and effective GMAC/s.
// Usage: bench_moe_batched [threads]
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "engine/core/mmap_file.h"
#include "engine/core/thread_pool.h"
#include "engine/core/timer.h"
#include "engine/kernels/cpu/q4_cpu.h"
#include "engine/models/gemma4_26b/config.h"

int main(int argc, char** argv) {
  const int threads = argc > 1 ? std::atoi(argv[1]) : 12;
  std::string path = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine/experts.bin";
  engine::MappedFile f(path, true);
  engine::SpinPool pool(threads);
  const int T = 1024, H = g4::kHidden;
  std::mt19937 rng(5);
  std::vector<float> X(static_cast<size_t>(T) * H), out(static_cast<size_t>(T) * H);
  for (auto& v : X) v = std::normal_distribution<float>(0, 1)(rng);
  const double macs_per_pair = double(2 * g4::kExpertFF) * H + double(H) * g4::kExpertFF;
  for (int tok : {1, 2, 8, 32}) {
    const int n_exp = 25;
    auto s = engine::cpu::MoeBatchScratch::create(H, g4::kExpertFF, T, n_exp * tok);
    std::vector<int> toks(n_exp * tok);
    std::vector<float> w(n_exp * tok, 0.125f);
    for (auto& t : toks) t = static_cast<int>(rng() % T);
    std::vector<engine::cpu::ExpertJob> jobs;
    for (int e = 0; e < n_exp; e++) {
      const uint8_t* c = f.data() + (size_t(7) * g4::kExperts + e * 3) * g4::kExpertStride;
      jobs.push_back({{c + g4::kGuQs, reinterpret_cast<const uint16_t*>(c + g4::kGuD), c + g4::kDnQs,
                       reinterpret_cast<const uint16_t*>(c + g4::kDnD)},
                      toks.data() + e * tok, w.data() + e * tok, tok});
    }
    engine::cpu::g_moe_batch_profile = {};
    const int iters = 6;
    double total = 0;
    for (int it = 0; it < iters; it++) {
      double t0 = engine::now_ms();
      engine::cpu::moe_forward_batched(pool, X.data(), T, jobs.data(), n_exp, out.data(), s);
      if (it) total += engine::now_ms() - t0;
    }
    const double ms = total / (iters - 1);
    const auto& P = engine::cpu::g_moe_batch_profile;
    const double c = P.calls;
    std::printf("tok/expert=%2d: %.2f ms/call, %.1f us/pair, %.0f GMAC/s | quant %.2f gate_up %.2f act %.2f down %.2f ms\n",
                tok, ms, ms * 1000 / (n_exp * tok), macs_per_pair * n_exp * tok / ms / 1e6, P.quant / c,
                P.gate_up / c, P.act / c, P.down / c);
  }
  return 0;
}
