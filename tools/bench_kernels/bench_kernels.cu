// Per-kernel timing at Gemma-4 decode shapes. Reports microseconds and effective bandwidth vs ~340 GB/s peak.
#include <cuda_runtime.h>

#include <cstdio>
#include <functional>
#include <random>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/gemv_fused.h"
#include "engine/kernels/cuda/ops.h"
#include "engine/models/gemma4_26b/config.h"
#include "engine/models/gemma4_26b/kernels.h"

using namespace g4;
namespace ec = engine::cuda;

static void* dev_random(size_t bytes) {
  std::vector<uint8_t> h(bytes);
  std::mt19937 rng(7);
  for (auto& b : h) b = static_cast<uint8_t>(rng());
  // keep f16 scales finite: zero every byte pattern that could be an inf/nan exponent is overkill; scale bytes are
  // overwritten below for q4s
  void* d;
  CUDA_CHECK(cudaMalloc(&d, bytes));
  CUDA_CHECK(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice));
  return d;
}

static uint8_t* q4s(int rows, int K) {
  size_t qb = size_t(rows) * K / 32 * 16, db = size_t(rows) * K / 32 * 2;
  uint8_t* p = static_cast<uint8_t*>(dev_random(qb + db));
  std::vector<uint16_t> d(db / 2, 0x2000);  // small positive f16
  CUDA_CHECK(cudaMemcpy(p + qb, d.data(), db, cudaMemcpyHostToDevice));
  return p;
}

static float* fvec(size_t n) {
  std::vector<float> h(n);
  std::mt19937 rng(3);
  for (auto& v : h) v = std::normal_distribution<float>(0, 1)(rng);
  float* d;
  CUDA_CHECK(cudaMalloc(&d, n * 4));
  CUDA_CHECK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice));
  return d;
}

static void bench(const char* name, double bytes, const std::function<void(cudaStream_t)>& f) {
  cudaStream_t s;
  cudaStreamCreate(&s);
  for (int i = 0; i < 5; i++) f(s);
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  const int it = 200;
  cudaEventRecord(a, s);
  for (int i = 0; i < it; i++) f(s);
  cudaEventRecord(b, s);
  CUDA_CHECK(cudaEventSynchronize(b));
  float ms;
  cudaEventElapsedTime(&ms, a, b);
  double us = ms * 1000 / it;
  if (bytes > 0)
    std::printf("%-44s %8.1f us  %6.1f GB/s\n", name, us, bytes / us / 1e3);
  else
    std::printf("%-44s %8.1f us\n", name, us);
  cudaStreamDestroy(s);
}

int main() {
  float* x = fvec(16384);
  float* y = fvec(kVocab);
  struct G { int rows, K; const char* n; } gs[] = {{4096, 2816, "q4s gemv q (local)   4096x2816"},
                                                   {2048, 2816, "q4s gemv k/v (local) 2048x2816"},
                                                   {8192, 2816, "q4s gemv q (global)  8192x2816"},
                                                   {2816, 4096, "q4s gemv o (local)   2816x4096"},
                                                   {2816, 8192, "q4s gemv o (global)  2816x8192"},
                                                   {2112, 2816, "q4s gemv gate/up     2112x2816"},
                                                   {2816, 2112, "q4s gemv down        2816x2112"}};
  for (auto& g : gs) {
    uint8_t* W = q4s(g.rows, g.K);
    bench(g.n, double(g.rows) * g.K * 18 / 32, [&](cudaStream_t s) { ec::gemv_q4s(W, g.rows, g.K, x, y, s); });
    cudaFree(W);
  }
  // fused decode GEMVs as the model calls them (G4_GEMV_ROWS=1: one row per warp step, default: 4)
  {
    auto qb = [](int rows, int K) { return double(rows) * K * 18 / 32; };
    uint8_t *Wq = q4s(4096, 2816), *Wk = q4s(2048, 2816), *Wv = q4s(2048, 2816), *Wo = q4s(2816, 4096);
    uint8_t *Wg = q4s(2112, 2816), *Wu = q4s(2112, 2816), *Wd = q4s(2816, 2112);
    float *nw = fvec(16384), *yq = fvec(8192), *yk = fvec(4096), *yv = fvec(4096);
    bench("fused norm+QKV (local)  8192x2816", qb(8192, 2816), [&](cudaStream_t s) {
      ec::gemv_q4s_fused({Wq, 4096, yq}, {Wk, 2048, yk}, {Wv, 2048, yv}, 2816, x, nw, 1e-6f, 1.0f, s);
    });
    bench("fused o-proj (local)    2816x4096", qb(2816, 4096),
          [&](cudaStream_t s) { ec::gemv_q4s_fused({Wo, 2816, y}, {}, {}, 4096, x, nullptr, 1e-6f, 1.0f, s); });
    bench("fused norm+gate/up+gelu 2x2112x2816", qb(4224, 2816),
          [&](cudaStream_t s) { ec::gemv_q4s_gate_up_gelu(Wg, Wu, 2112, 2816, x, nw, 1e-6f, y, s); });
    bench("fused down              2816x2112", qb(2816, 2112),
          [&](cudaStream_t s) { ec::gemv_q4s_fused({Wd, 2816, y}, {}, {}, 2112, x, nullptr, 1e-6f, 1.0f, s); });
    for (void* p : {static_cast<void*>(Wq), static_cast<void*>(Wk), static_cast<void*>(Wv), static_cast<void*>(Wo),
                    static_cast<void*>(Wg), static_cast<void*>(Wu), static_cast<void*>(Wd), static_cast<void*>(nw),
                    static_cast<void*>(yq), static_cast<void*>(yk), static_cast<void*>(yv)})
      cudaFree(p);
  }
  {
    size_t R = kVocab, K = kHidden;
    ec::Q6Planes P;
    P.ql = static_cast<uint8_t*>(dev_random(R * K / 2));
    P.qh = static_cast<uint8_t*>(dev_random(R * K / 4));
    P.sc = static_cast<int8_t*>(dev_random(R * K / 16));
    std::vector<uint16_t> d(R * K / 256, 0x2000);
    uint16_t* dd;
    cudaMalloc(&dd, d.size() * 2);
    cudaMemcpy(dd, d.data(), d.size() * 2, cudaMemcpyHostToDevice);
    P.d = dd;
    int* d_next;
    unsigned long long* key;
    cudaMalloc(&d_next, 4);
    cudaMalloc(&key, 8);
    cudaMemset(key, 0, 8);
    double bytes = R * K / 2 + R * K / 4 + R * K / 16 + R * K / 128;
    bench("q6s LM head + softcap + argmax 262144x2816", bytes,
          [&](cudaStream_t s) { ec::gemv_q6s_softcap_argmax(P, kVocab, kHidden, x, 30.f, y, key, d_next, s); });
  }
  float* Wr = fvec(size_t(kExperts) * kHidden);
  bench("f32 router gemv 128x2816", kExperts * kHidden * 4.0, [&](cudaStream_t s) { ec::gemv_f32(Wr, kExperts, kHidden, x, y, s); });
  float* w = fvec(kHidden);
  float* o = fvec(kHidden);
  bench("rmsnorm 2816", 0, [&](cudaStream_t s) { ec::rmsnorm(x, w, 1.f, 1e-6f, o, kHidden, s); });
  bench("gelu_mul 2112", 0, [&](cudaStream_t s) { ec::gelu_mul(x, x, o, kFF, s); });

  // attention at a few context lengths
  init_kernels(8192);
  float* work = fvec(attention_workspace_floats(8192));
  int* d_pos;
  cudaMalloc(&d_pos, 4);
  uint8_t *kc, *vc;  // fp16 KV caches (bytes 0x3c3c = 1.06 everywhere; G4_KV_FP8=1 is not used here)
  cudaMalloc(&kc, size_t(8192) * 2 * 512 * 2);
  cudaMalloc(&vc, size_t(8192) * 2 * 512 * 2);
  cudaMemset(kc, 0x3c, size_t(8192) * 2 * 512 * 2);
  cudaMemset(vc, 0x3c, size_t(8192) * 2 * 512 * 2);
  float* att = fvec(8192);
  for (int pos : {100, 1000, 4000}) {
    cudaMemcpy(d_pos, &pos, 4, cudaMemcpyHostToDevice);
    char name[64];
    std::snprintf(name, sizeof(name), "attention local  pos=%d", pos);
    double lb = double(std::min(pos + 1, kWindow)) * 8 * 256 * 2 * 2;
    bench(name, lb, [&](cudaStream_t s) { attention_decode(x, kc, vc, d_pos, 256, 8, kWindow, kLocalRing, work, att, s); });
    std::snprintf(name, sizeof(name), "attention global pos=%d", pos);
    double gb = double(pos + 1) * 2 * 512 * 2 * 2;
    bench(name, gb, [&](cudaStream_t s) { attention_decode(x, kc, vc, d_pos, 512, 2, 0, 0, work, att, s); });
  }
  bench("qkv_norm_rope local", 0, [&](cudaStream_t s) {
    qkv_norm_rope(x, x, x, w, w, w, d_pos, 256, 8, att, kc, vc, kWindow, s);
  });

  // GPU-resident experts, all 8 resident
  size_t pool_bytes = size_t(kTopK) * kExpertStride;
  uint8_t* pool = static_cast<uint8_t*>(dev_random(pool_bytes));
  {
    std::vector<uint16_t> d(kExpertStride / 2, 0x2000);
    for (int e = 0; e < kTopK; e++) {
      uint8_t* c = pool + e * kExpertStride;
      cudaMemcpy(c + kGuD, d.data(), kDnQs - kGuD, cudaMemcpyHostToDevice);
      cudaMemcpy(c + kDnD, d.data(), kExpertBytes - kDnD, cudaMemcpyHostToDevice);
    }
  }
  int ids_h[kTopK], map_h[kExperts];
  for (int k = 0; k < kTopK; k++) ids_h[k] = k;
  for (int e = 0; e < kExperts; e++) map_h[e] = e < kTopK ? e : -1;
  int *ids, *map;
  cudaMalloc(&ids, sizeof(ids_h));
  cudaMalloc(&map, sizeof(map_h));
  cudaMemcpy(ids, ids_h, sizeof(ids_h), cudaMemcpyHostToDevice);
  cudaMemcpy(map, map_h, sizeof(map_h), cudaMemcpyHostToDevice);
  float* act = fvec(kTopK * 2 * kExpertFF);
  float* yg = fvec(kTopK * kHidden);
  bench("moe_gpu 8 resident experts", double(kTopK) * kExpertBytes,
        [&](cudaStream_t s) { moe_gpu(pool, kExpertStride, map, ids, x, act, yg, s); });
  float wts[kTopK] = {0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
  float* wd;
  cudaMalloc(&wd, sizeof(wts));
  cudaMemcpy(wd, wts, sizeof(wts), cudaMemcpyHostToDevice);
  float* xs = fvec(kHidden);
  bench("ffn_combine", 0, [&](cudaStream_t s) { ffn_combine(xs, o, w, o, yg, ids, wd, map, w, w, w, s); });
  float* lg = fvec(kExperts);
  bench("route_topk", 0, [&](cudaStream_t s) { route_topk(lg, w, ids, wd, s); });
  return 0;
}
