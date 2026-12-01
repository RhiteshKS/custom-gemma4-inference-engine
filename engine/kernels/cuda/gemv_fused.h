#pragma once
// Fused decode GEMVs over q4s weights (reusable).
//
// All kernels use a persistent grid (a few blocks per SM, warps stride over rows), stage the input vector in shared
// memory once per block, and can fold an RMSNorm of the input into that staging step:
//   xs = x / rms(x) * norm_w * extra      (norm_w == nullptr: xs = x, no normalisation)
#include <cuda_runtime.h>

#include <cstdint>

namespace engine::cuda {

struct GemvOut {
  const uint8_t* w = nullptr;  // q4s [rows][K]; nullptr = unused
  int rows = 0;
  float* y = nullptr;
};

// Up to three matrices that share the same input (e.g. Q, K, V projections) in one launch. The launch configuration
// comes from a per-shape table (tuned with tools/bench_kernels/tune_gemv); every configuration computes each row with
// the same per-lane block order and warp reduction, and the RMSNorm with the same 256 partial sums, so the results are
// bitwise identical whatever the configuration.
void gemv_q4s_fused(const GemvOut& a, const GemvOut& b, const GemvOut& c, int K, const float* x, const float* norm_w,
                    float eps, float extra, cudaStream_t s);

// Launch configuration of the fused GEMV: warps per block (4, 8, 16, 32; >= 8 with a norm), rows per warp step
// (1, 2, 4: independent rows in flight), blocks per SM (grid = SMs x blocks_per_sm, capped by the work).
struct GemvConfig {
  int warps = 8, rows = 1, blocks_per_sm = 8;
};
void gemv_q4s_fused_cfg(const GemvConfig& cfg, const GemvOut& a, const GemvOut& b, const GemvOut& c, int K,
                        const float* x, const float* norm_w, float eps, float extra, cudaStream_t s);
// The configuration gemv_q4s_fused uses for this shape (total rows, K, normalised input or not).
GemvConfig gemv_config_for(int total_rows, int K, bool norm);

// out[i] = gelu_tanh(Wg[i] . xs) * (Wu[i] . xs) for i < F, with the RMSNorm fold above.
void gemv_q4s_gate_up_gelu(const uint8_t* Wg, const uint8_t* Wu, int F, int K, const float* x, const float* norm_w,
                           float eps, float* out, cudaStream_t s);

}  // namespace engine::cuda
