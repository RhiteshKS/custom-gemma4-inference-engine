#pragma once
// Low-precision tensor-core GEMM backends for q4s weights (research; see docs/perf.md "Block-scaled / low-precision
// GEMM backends"). Same task / gather interface as gemm_q4s (GemmQ4Args, GemmTask); the activations are quantized
// once per GEMM input by quantize_a_* and the GEMM reads the quantized rows (gathered through GemmQ4Args::gather).
//
// INT8 backends (mma.sync m16n8k32 s8 x u8 -> s32, 4x the f16 -> f32 rate on sm_120):
//   weights: the Q4_0 nibbles become exact s8 values q - 8 in registers (XOR + sign extension, no tables); one
//            m16n8k32 mma is one Q4_0 block, so the f16 block scale is applied in fp32 per block (as in gemm_q4s)
//   activations, per (row, 32-block) absmax scale s = max|a| / 127:
//     x1: a ~ s * h,             h = rint(a / s) in [-127, 127]                     (~8 bits)
//     x2: a ~ s * (h + l / 254), l = rint((a / s - h) * 254) in [-127, 127]          (~15 bits, 2 mma per block)
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "engine/kernels/cuda/gemm_q4s.h"

namespace engine::cuda {

struct QuantA {
  int8_t* hi = nullptr;   // [rows][K]
  int8_t* lo = nullptr;   // [rows][K] (x2 only)
  float* scale = nullptr; // [rows][K / 32]: s (x1) or s / 254 (x2)
  int K = 0;
  bool x2 = false;
};
// Bytes of device memory a QuantA for `rows` x K needs (one allocation, carved by quant_a_carve).
size_t quant_a_bytes(int rows, int K, bool x2);
QuantA quant_a_carve(void* mem, int rows, int K, bool x2);
// The same quantized matrix starting at row r0 (e.g. to quantize it in row blocks).
inline QuantA quant_a_rows(const QuantA& q, int r0) {
  QuantA r = q;
  r.hi += static_cast<size_t>(r0) * q.K;
  if (q.x2) r.lo += static_cast<size_t>(r0) * q.K;
  r.scale += static_cast<size_t>(r0) * (q.K / 32);
  return r;
}

// A [rows][K] (row stride lda floats) -> q.
void quantize_a_int8(const float* A, int rows, int K, int lda, const QuantA& q, cudaStream_t s);

// C = A * W^T with W in q4s (a.w_base / w_stride / qs_off / d_off / N / K / gather / C / ldc as for gemm_q4s; a.A and
// a.lda are ignored: A comes from q). Plain (tasks == nullptr, M rows) or grouped (tasks; M = total rows of all tasks,
// used to pick the pipeline depth).
void gemm_q4s_i8(const GemmQ4Args& a, const QuantA& q, const GemmTask* tasks, int n_tasks, int M, cudaStream_t s);

}  // namespace engine::cuda
