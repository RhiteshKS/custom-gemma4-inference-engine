// q4s tensor-core GEMM (engine/kernels/cuda/gemm_q4s) at the shapes of a Gemma-4 26B-A4B prefill:
// attention projections per 256-token sub-chunk, dense MLP per 1024-token super-chunk, grouped expert GEMMs per wave
// (tasks of up to 64 tokens of one expert, each expert its own weight slot).
//   bench_gemm             time every shape: ms, useful TFLOPS (rows that exist), weight GB/s
//   bench_gemm one <i>     2 launches of shape i only (for Nsight Compute)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/gemm_q4s.h"

using namespace engine::cuda;

struct Shape {
  const char* name;
  int N, K;
  int M;          // plain GEMM rows (tasks == 0)
  int tasks;      // grouped: number of (expert, <= 64 tokens) tasks, each its own weight slot
  int rows;       // grouped: rows per task
};

static const Shape kShapes[] = {
    {"attn q local   (256 tok)", 4096, 2816, 256, 0, 0},
    {"attn k|v local (256 tok)", 2048, 2816, 256, 0, 0},
    {"attn q global  (256 tok)", 8192, 2816, 256, 0, 0},
    {"attn o local   (256 tok)", 2816, 4096, 256, 0, 0},
    {"attn o global  (256 tok)", 2816, 8192, 256, 0, 0},
    {"dense gate|up (1024 tok)", 2112, 2816, 1024, 0, 0},
    {"dense down    (1024 tok)", 2816, 2112, 1024, 0, 0},
    {"expert gate|up 40x64 tok", 1408, 2816, 0, 40, 64},
    {"expert gate|up 40x16 tok", 1408, 2816, 0, 40, 16},
    {"expert gate|up 40x4 tok ", 1408, 2816, 0, 40, 4},
    {"expert down    40x64 tok", 2816, 704, 0, 40, 64},
    {"expert down    40x16 tok", 2816, 704, 0, 40, 16},
};

int main(int argc, char** argv) {
  const bool one = argc == 3 && std::string(argv[1]) == "one";
  const int only = one ? std::atoi(argv[2]) : -1;
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  std::mt19937 rng(7);
  // one: kernel from G4_GEMM_Q4 / G4_GEMM_STAGES; table: v1, v2 2-stage, v2 3-stage
  struct Var { int v, st; };
  const Var vars[] = {{1, 2}, {2, 2}, {2, 3}};
  if (!one)
    std::printf("%-26s %6s %6s %6s | %9s %9s %9s | best: %6s %8s\n", "shape", "N", "K", "rows", "v1 us", "v2s2 us",
                "v2s3 us", "TFLOPS", "W GB/s");
  for (int i = 0; i < static_cast<int>(sizeof(kShapes) / sizeof(kShapes[0])); i++) {
    if (one && i != only) continue;
    const Shape& sh = kShapes[i];
    const int slots = sh.tasks ? sh.tasks : 1;
    const int rows = sh.tasks ? sh.tasks * sh.rows : sh.M;
    const size_t qs = size_t(sh.N) * (sh.K / 32) * 16, ds = size_t(sh.N) * (sh.K / 32) * 2;
    const size_t stride = (qs + ds + 255) / 256 * 256;
    std::vector<uint8_t> w(stride * slots);
    for (auto& b : w) b = static_cast<uint8_t>(rng());
    for (int sl = 0; sl < slots; sl++) {
      __half* d = reinterpret_cast<__half*>(w.data() + sl * stride + qs);
      for (size_t j = 0; j < ds / 2; j++) d[j] = __float2half(0.01f);
    }
    std::vector<float> a(size_t(rows) * sh.K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : a) v = nd(rng);
    uint8_t* dw;
    float *da, *dc;
    GemmTask* dt = nullptr;
    CUDA_CHECK(cudaMalloc(&dw, w.size()));
    CUDA_CHECK(cudaMalloc(&da, a.size() * 4));
    CUDA_CHECK(cudaMalloc(&dc, size_t(rows) * sh.N * 4));
    CUDA_CHECK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(da, a.data(), a.size() * 4, cudaMemcpyHostToDevice));
    if (sh.tasks) {
      std::vector<GemmTask> t(sh.tasks);
      for (int k = 0; k < sh.tasks; k++) t[k] = GemmTask{k, k * sh.rows, sh.rows, k * sh.rows};
      CUDA_CHECK(cudaMalloc(&dt, t.size() * sizeof(GemmTask)));
      CUDA_CHECK(cudaMemcpy(dt, t.data(), t.size() * sizeof(GemmTask), cudaMemcpyHostToDevice));
    }
    GemmQ4Args g{dw, stride, 0, qs, sh.N, sh.K, da, sh.K, nullptr, dc, sh.N};
    auto run = [&] {
      if (sh.tasks) gemm_q4s_tasks(g, dt, sh.tasks, s);
      else gemm_q4s(dw, sh.N, sh.K, da, sh.M, dc, s);
    };
    if (one) {
      run();
      run();
      CUDA_CHECK(cudaStreamSynchronize(s));
      std::printf("%s: done\n", sh.name);
    } else {
      double us_v[3], best_us = 1e30;
      for (int vi = 0; vi < 3; vi++) {
        set_gemm_q4s_version(vars[vi].v, vars[vi].st);
        for (int k = 0; k < 5; k++) run();
        float best = 1e30f;
        for (int rep = 0; rep < 5; rep++) {
          CUDA_CHECK(cudaEventRecord(e0, s));
          for (int k = 0; k < 20; k++) run();
          CUDA_CHECK(cudaEventRecord(e1, s));
          CUDA_CHECK(cudaEventSynchronize(e1));
          float ms;
          CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
          best = std::min(best, ms / 20);
        }
        us_v[vi] = best * 1e3;
        best_us = std::min(best_us, us_v[vi]);
      }
      const double flops = 2.0 * rows * sh.N * sh.K;
      std::printf("%-26s %6d %6d %6d | %9.1f %9.1f %9.1f | %12.1f %8.1f\n", sh.name, sh.N, sh.K, rows, us_v[0],
                  us_v[1], us_v[2], flops / best_us / 1e6, (qs + ds) * double(slots) / best_us / 1e3);
    }
    cudaFree(dw);
    cudaFree(da);
    cudaFree(dc);
    if (dt) cudaFree(dt);
  }
  return 0;
}
