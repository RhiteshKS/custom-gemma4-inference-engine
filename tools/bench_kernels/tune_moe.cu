// tune_moe: launch-configuration sweep of the decode resident-expert kernels (moe_gpu_cfg).
// A 1.07 GB pool of 320 random experts (>> L2), slot maps with ~82% of each layer's experts resident (the decode hit
// rate), 8 routed experts per call drawn at random, so every call streams its experts from DRAM. Every configuration's
// output (act and y) is compared bit for bit with the default configuration.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/models/gemma4_26b/config.h"
#include "engine/models/gemma4_26b/kernels.h"

using namespace g4;

int main() {
  constexpr int kPool = 320, kSets = 2048;
  std::mt19937 rng(5);
  // pool: random nibbles, f16 scales ~2^-6..2^-4 in the d planes
  std::vector<uint8_t> h(kExpertStride);
  uint8_t* pool;
  CUDA_CHECK(cudaMalloc(&pool, size_t(kPool) * kExpertStride));
  for (int e = 0; e < kPool; e++) {
    for (auto& b : h) b = static_cast<uint8_t>(rng());
    auto scales = [&](size_t off, size_t n) {
      for (size_t i = 0; i < n; i++) {
        const uint16_t v = static_cast<uint16_t>(0x2000 + (rng() & 0x7FF));
        std::memcpy(&h[off + 2 * i], &v, 2);
      }
    };
    scales(kGuD, size_t(2 * kExpertFF) * (kHidden / 32));
    scales(kDnD, size_t(kHidden) * (kExpertFF / 32));
    CUDA_CHECK(cudaMemcpy(pool + size_t(e) * kExpertStride, h.data(), kExpertStride, cudaMemcpyHostToDevice));
  }
  // slot maps: per layer, 82% of the experts resident in random pool slots
  std::vector<int> map(kLayers * kExperts);
  int resident = 0;
  for (auto& m : map) {
    m = (rng() % 1000) < 824 ? static_cast<int>(rng() % kPool) : -1;
    resident += m >= 0;
  }
  // routed sets: layer + 8 distinct experts
  std::vector<int> layer(kSets), ids(kSets * kTopK);
  for (int i = 0; i < kSets; i++) {
    layer[i] = static_cast<int>(rng() % kLayers);
    std::vector<int> perm(kExperts);
    for (int e = 0; e < kExperts; e++) perm[e] = e;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int k = 0; k < kTopK; k++) ids[i * kTopK + k] = perm[k];
  }
  double res_per_call = 0;
  for (int i = 0; i < kSets; i++)
    for (int k = 0; k < kTopK; k++) res_per_call += map[layer[i] * kExperts + ids[i * kTopK + k]] >= 0;
  res_per_call /= kSets;
  int *d_map, *d_ids;
  float *x, *act, *y;
  CUDA_CHECK(cudaMalloc(&d_map, map.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_ids, ids.size() * 4));
  CUDA_CHECK(cudaMemcpy(d_map, map.data(), map.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
  std::vector<float> hx(kHidden);
  for (auto& v : hx) v = std::normal_distribution<float>(0, 1)(rng);
  CUDA_CHECK(cudaMalloc(&x, kHidden * 4));
  CUDA_CHECK(cudaMalloc(&act, kTopK * 2 * kExpertFF * 4));
  CUDA_CHECK(cudaMalloc(&y, kTopK * kHidden * 4));
  CUDA_CHECK(cudaMemcpy(x, hx.data(), kHidden * 4, cudaMemcpyHostToDevice));
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  auto call = [&](const MoeGpuConfig& c, int i) {
    i %= kSets;
    moe_gpu_cfg(c, pool, kExpertStride, d_map + layer[i] * kExperts, d_ids + i * kTopK, x, act, y, s);
  };
  auto snapshot = [&](const MoeGpuConfig& c) {
    CUDA_CHECK(cudaMemset(act, 0, kTopK * 2 * kExpertFF * 4));
    CUDA_CHECK(cudaMemset(y, 0, kTopK * kHidden * 4));
    call(c, 7);
    std::vector<float> o(kTopK * 2 * kExpertFF + kTopK * kHidden);
    CUDA_CHECK(cudaMemcpy(o.data(), act, kTopK * 2 * kExpertFF * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o.data() + kTopK * 2 * kExpertFF, y, kTopK * kHidden * 4, cudaMemcpyDeviceToHost));
    return o;
  };
  const MoeGpuConfig def{};
  const auto ref = snapshot(def);
  struct Res { MoeGpuConfig c; double us; bool same; };
  std::vector<Res> res;
  for (int gw : {4, 8, 16})
    for (int gr : {1, 2, 4})
      for (int dw : {4, 8, 16})
        for (int dr : {1, 2, 4}) {
          const MoeGpuConfig c{gw, gr, dw, dr};
          const bool same = snapshot(c) == ref;
          for (int i = 0; i < 64; i++) call(c, i);
          const int it = 1500;
          CUDA_CHECK(cudaEventRecord(e0, s));
          for (int i = 0; i < it; i++) call(c, i);
          CUDA_CHECK(cudaEventRecord(e1, s));
          CUDA_CHECK(cudaEventSynchronize(e1));
          float ms;
          CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
          res.push_back({c, 1000.0 * ms / it, same});
        }
  const double bytes = res_per_call * kExpertBytes;
  const Res d = *std::find_if(res.begin(), res.end(), [&](const Res& r) {
    return r.c.gu_warps == def.gu_warps && r.c.gu_rows == def.gu_rows && r.c.dn_warps == def.dn_warps &&
           r.c.dn_rows == def.dn_rows;
  });
  std::sort(res.begin(), res.end(), [](const Res& a, const Res& b) { return a.us < b.us; });
  std::printf("moe_gpu: %.2f resident experts per call (%.1f MB); default (8x4 / 8x4) %.1f us = %.0f GB/s\n",
              res_per_call, bytes / 1e6, d.us, bytes / d.us / 1e3);
  for (int i = 0; i < 8; i++)
    std::printf("   gate/up %2d warps x %d rows, down %2d warps x %d rows: %6.1f us = %4.0f GB/s (%+.1f%%)%s\n",
                res[i].c.gu_warps, res[i].c.gu_rows, res[i].c.dn_warps, res[i].c.dn_rows, res[i].us,
                bytes / res[i].us / 1e3, 100 * (res[i].us / d.us - 1), res[i].same ? "" : "  OUTPUT DIFFERS");
  int differ = 0;
  for (const Res& r : res) differ += !r.same;
  std::printf("   %zu configurations, %d with output different from the default\n", res.size(), differ);
  return 0;
}
