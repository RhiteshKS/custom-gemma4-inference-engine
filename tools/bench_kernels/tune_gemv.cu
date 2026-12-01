// tune_gemv: launch-configuration sweep of the fused decode GEMV (gemv_q4s_fused_cfg) at the model's decode shapes.
// Weights rotate through enough copies (>= 192 MB, 6x L2) that every launch streams them from DRAM, as in decode.
// Every configuration's output is compared bit for bit with the current default configuration.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/gemv_fused.h"

namespace ec = engine::cuda;

static uint8_t* q4s(int rows, int K, std::mt19937& rng) {
  const size_t qb = size_t(rows) * K / 32 * 16, db = size_t(rows) * K / 32 * 2;
  std::vector<uint8_t> h(qb + db);
  for (size_t i = 0; i < qb; i++) h[i] = static_cast<uint8_t>(rng());
  for (size_t i = qb; i < qb + db; i += 2) {  // f16 scales ~ 2^-6 .. 2^-4
    const uint16_t v = static_cast<uint16_t>(0x2000 + (rng() & 0x7FF));
    std::memcpy(&h[i], &v, 2);
  }
  uint8_t* d;
  CUDA_CHECK(cudaMalloc(&d, h.size()));
  CUDA_CHECK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
  return d;
}

int main() {
  struct Shape { const char* name; int ra, rb, rc, K; bool norm; };
  const Shape shapes[] = {{"QKV local  (4096+2048+2048) x 2816, norm", 4096, 2048, 2048, 2816, true},
                          {"QKV global (8192+1024) x 2816, norm", 8192, 1024, 0, 2816, true},
                          {"O local    2816 x 4096", 2816, 0, 0, 4096, false},
                          {"O global   2816 x 8192", 2816, 0, 0, 8192, false},
                          {"dense down 2816 x 2112", 2816, 0, 0, 2112, false}};
  std::mt19937 rng(11);
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  for (const Shape& sh : shapes) {
    const int total = sh.ra + sh.rb + sh.rc;
    const double bytes = double(total) * sh.K * 18 / 32;
    const int copies = std::max(2, static_cast<int>(192e6 / bytes) + 1);
    struct Set { uint8_t *a, *b, *c; };
    std::vector<Set> sets;
    for (int i = 0; i < copies; i++)
      sets.push_back({q4s(sh.ra, sh.K, rng), sh.rb ? q4s(sh.rb, sh.K, rng) : nullptr,
                      sh.rc ? q4s(sh.rc, sh.K, rng) : nullptr});
    std::vector<float> hx(sh.K), hn(sh.K);
    for (auto& v : hx) v = std::normal_distribution<float>(0, 1)(rng);
    for (auto& v : hn) v = 1.0f + 0.1f * std::normal_distribution<float>(0, 1)(rng);
    float *x, *nw, *y;
    CUDA_CHECK(cudaMalloc(&x, sh.K * 4));
    CUDA_CHECK(cudaMalloc(&nw, sh.K * 4));
    CUDA_CHECK(cudaMalloc(&y, total * 4));
    CUDA_CHECK(cudaMemcpy(x, hx.data(), sh.K * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(nw, hn.data(), sh.K * 4, cudaMemcpyHostToDevice));
    auto outs = [&](const Set& st) {
      return std::make_tuple(ec::GemvOut{st.a, sh.ra, y}, sh.rb ? ec::GemvOut{st.b, sh.rb, y + sh.ra} : ec::GemvOut{},
                             sh.rc ? ec::GemvOut{st.c, sh.rc, y + sh.ra + sh.rb} : ec::GemvOut{});
    };
    auto run = [&](const ec::GemvConfig& cfg, int i) {
      auto [a, b, c] = outs(sets[i % copies]);
      ec::gemv_q4s_fused_cfg(cfg, a, b, c, sh.K, x, sh.norm ? nw : nullptr, 1e-6f, 1.0f, s);
    };
    // reference output: the default configuration on set 0
    std::vector<float> ref(total), got(total);
    run(ec::GemvConfig{}, 0);
    CUDA_CHECK(cudaMemcpy(ref.data(), y, total * 4, cudaMemcpyDeviceToHost));
    struct Res { ec::GemvConfig cfg; double us; bool same; };
    std::vector<Res> res;
    for (int w : {4, 8, 16, 32})
      for (int r : {1, 2, 4})
        for (int bps : {1, 2, 3, 4, 6, 8, 12, 16}) {
          if (sh.norm && w < 8) continue;
          if (w * bps > 64) continue;  // max 2048 threads per SM
          const ec::GemvConfig cfg{w, r, bps};
          run(cfg, 0);
          CUDA_CHECK(cudaMemcpy(got.data(), y, total * 4, cudaMemcpyDeviceToHost));
          const bool same = std::memcmp(ref.data(), got.data(), total * 4) == 0;
          for (int i = 0; i < copies; i++) run(cfg, i);  // warm-up
          const int it = std::max(60, copies * 10);
          CUDA_CHECK(cudaEventRecord(e0, s));
          for (int i = 0; i < it; i++) run(cfg, i);
          CUDA_CHECK(cudaEventRecord(e1, s));
          CUDA_CHECK(cudaEventSynchronize(e1));
          float ms;
          CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
          res.push_back({cfg, 1000.0 * ms / it, same});
        }
    const Res def = *std::find_if(res.begin(), res.end(), [](const Res& r) {
      return r.cfg.warps == 8 && r.cfg.rows == 1 && r.cfg.blocks_per_sm == 8;
    });
    std::sort(res.begin(), res.end(), [](const Res& a, const Res& b) { return a.us < b.us; });
    std::printf("== %s: %.2f MB, %d weight copies; default (8 warps, 1 row, 8 blocks/SM) %.1f us = %.0f GB/s\n",
                sh.name, bytes / 1e6, copies, def.us, bytes / def.us / 1e3);
    int shown = 0;
    for (const Res& r : res) {
      if (shown++ >= 6) break;
      std::printf("   warps %2d rows %d blocks/SM %2d: %6.1f us = %4.0f GB/s (%+.1f%%)%s\n", r.cfg.warps, r.cfg.rows,
                  r.cfg.blocks_per_sm, r.us, bytes / r.us / 1e3, 100 * (r.us / def.us - 1),
                  r.same ? "" : "  OUTPUT DIFFERS");
    }
    int differ = 0;
    for (const Res& r : res) differ += !r.same;
    std::printf("   %zu configurations, %d with output different from the default\n", res.size(), differ);
    for (auto& st : sets) {
      cudaFree(st.a);
      if (st.b) cudaFree(st.b);
      if (st.c) cudaFree(st.c);
    }
    cudaFree(x);
    cudaFree(nw);
    cudaFree(y);
  }
  return 0;
}
