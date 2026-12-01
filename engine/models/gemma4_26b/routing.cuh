#pragma once
// Gemma-4 router selection, one warp: softmax over 128 logits -> top-8 (ties: lower expert index, matching the
// reference's stable sort) -> renormalise -> * per_expert_scale. Single source of truth for routing.
#include "engine/kernels/cuda/common.cuh"
#include "engine/models/gemma4_26b/config.h"

namespace g4 {

// Call with all 32 lanes of a warp. `logits` may be read with any load (callers ensure visibility).
__device__ __forceinline__ void route_warp(const float* logits, const float* __restrict__ pes, int* ids, float* wts) {
  const int lane = threadIdx.x & 31;
  float p[4];
#pragma unroll
  for (int j = 0; j < 4; j++) p[j] = logits[lane + 32 * j];
  float m = fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3]));
  m = engine::cuda::warp_max(m);
  float s = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; j++) s += (p[j] = expf(p[j] - m));
  s = engine::cuda::warp_sum(s);
#pragma unroll
  for (int j = 0; j < 4; j++) p[j] /= s;
  unsigned taken = 0;
  int sel[kTopK];
  float ps[kTopK], tsum = 0.0f;
#pragma unroll
  for (int k = 0; k < kTopK; k++) {
    float bv = -1.0f;
    int bi = 1 << 30;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if (taken & (1u << j)) continue;
      int idx = lane + 32 * j;
      if (p[j] > bv || (p[j] == bv && idx < bi)) { bv = p[j]; bi = idx; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
    sel[k] = bi;
    ps[k] = bv;
    tsum += bv;
  }
  if (lane < kTopK) {
    float pk = 0.0f;
    int ik = 0;
#pragma unroll
    for (int k = 0; k < kTopK; k++) if (k == lane) { pk = ps[k]; ik = sel[k]; }
    ids[lane] = ik;
    wts[lane] = pk / tsum * pes[ik];
  }
}

}  // namespace g4
