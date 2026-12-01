// Microbenchmark: CPU MoE forward (8 experts of one layer) on real weights from experts.bin.
// Reports ms per layer-call and effective weight bandwidth. Usage: bench_moe [threads...]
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
  std::string path = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine/experts.bin";
  double t0 = engine::now_ms();
  engine::MappedFile f(path, true);
  std::printf("mapped %.1f GB in %.1f s\n", f.size() / 1e9, (engine::now_ms() - t0) / 1000);
  std::vector<int> thread_counts;
  for (int i = 1; i < argc; i++) thread_counts.push_back(std::atoi(argv[i]));
  if (thread_counts.empty()) thread_counts = {8, 12, 16, 20, 24};

  std::mt19937 rng(1);
  std::vector<float> x(g4::kHidden), out(g4::kHidden);
  for (auto& v : x) v = std::normal_distribution<float>(0, 1)(rng);
  float w[g4::kTopK];
  for (auto& v : w) v = 0.125f;
  const double bytes = double(g4::kExpertBytes) * g4::kTopK;

  for (int nt : thread_counts) {
    engine::SpinPool pool(nt);
    auto scratch = engine::cpu::MoeScratch::create(g4::kHidden, g4::kExpertFF, g4::kTopK);
    const int iters = 300;
    double best = 1e9, total = 0;
    for (int it = 0; it < iters; it++) {
      int l = it % g4::kLayers;
      engine::cpu::ExpertWeights ex[g4::kTopK];
      for (int k = 0; k < g4::kTopK; k++) {
        int e = (it * 37 + k * 16) % g4::kExperts;
        const uint8_t* c = f.data() + (size_t(l) * g4::kExperts + e) * g4::kExpertStride;
        ex[k] = {c + g4::kGuQs, reinterpret_cast<const uint16_t*>(c + g4::kGuD), c + g4::kDnQs,
                 reinterpret_cast<const uint16_t*>(c + g4::kDnD)};
      }
      double t = engine::now_ms();
      engine::cpu::moe_forward(pool, x.data(), g4::kTopK, ex, w, out.data(), scratch);
      double dt = engine::now_ms() - t;
      if (it >= 10) { total += dt; if (dt < best) best = dt; }
    }
    double avg = total / (iters - 10);
    auto& P = engine::cpu::g_moe_profile;
    std::printf("   phases per call: quant %.3f  gate_up %.3f  act %.3f  down %.3f ms\n", P.quant / P.calls,
                P.gate_up / P.calls, P.act / P.calls, P.down / P.calls);
    P = {};
    std::printf("threads=%2d  avg %.3f ms/layer (%.1f GB/s)  best %.3f ms (%.1f GB/s)  -> %.1f ms/token for 30 layers\n",
                nt, avg, bytes / avg / 1e6, best, bytes / best / 1e6, avg * 30);
  }
  return 0;
}
