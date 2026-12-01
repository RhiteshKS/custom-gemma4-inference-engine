#pragma once
// Tensor-core GEMM for q4s weights (Q4_0 split layout): C[m][n] = sum_k A[m][k] * W[n][k].
//
// Weights stay exact: the int4 values (-8..7) are fed to mma.sync as exact fp16 integers, each 32-wide K block is
// accumulated separately and scaled by its f16 block scale in fp32. Activations are rounded fp32 -> fp16 (the only
// approximation). fp32 accumulate.
//
// Work is described by tasks so one launch can cover a plain GEMM or a grouped (MoE) GEMM:
//   task = (weight slot, first A row, row count <= 64, first C row)
//   weights of a task live at w_base + slot * w_stride (+ qs_off for nibbles, + d_off for scales)
//   A row i of a task is gather[a_start + i] if gather != nullptr, else a_start + i.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace engine::cuda {

struct GemmTask {
  int w_slot;
  int a_start;
  int count;
  int c_start;
};

constexpr int kGemmBM = 64;

struct GemmQ4Args {
  const uint8_t* w_base;
  size_t w_stride;   // bytes between weight slots (0 for a single matrix)
  size_t qs_off;     // byte offset of the nibble array inside a slot
  size_t d_off;      // byte offset of the f16 scales inside a slot
  int N, K;
  const float* A;
  int lda;
  const int* gather;  // optional
  float* C;
  int ldc;
};

// Grouped GEMM over `n_tasks` device-resident tasks.
void gemm_q4s_tasks(const GemmQ4Args& a, const GemmTask* tasks, int n_tasks, cudaStream_t s);

// Plain GEMM: C[M][N] = A[M][K] * W^T for a single q4s matrix W [N][K] (A and C densely packed).
void gemm_q4s(const uint8_t* W, int N, int K, const float* A, int M, float* C, cudaStream_t s);

// Kernel choice (process-wide; tests / benchmarks): 1 = v1 (64x64 tile, load-then-compute), 2 = v2 (pipelined
// cp.async ring of `stages` (2 / 3) K tiles, register dequant, 64x128 tile). Default: env G4_GEMM_Q4 / G4_GEMM_STAGES,
// else v2 with 2 stages. Requirements: K % 64 == 0, N % 32 == 0 (v1: N % 64 == 0).
void set_gemm_q4s_version(int version, int stages = 2);

}  // namespace engine::cuda
