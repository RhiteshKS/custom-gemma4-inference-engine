// Small kernels of the MTP drafter (engine/models/gemma4_26b/drafter.h).
#include <cuda_runtime.h>

#include "engine/core/cuda_check.h"

namespace g4 {

__device__ __forceinline__ unsigned long long argmax_key(float v, int i) {
  unsigned u = __float_as_uint(v);
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);  // order-preserving
  return (static_cast<unsigned long long>(u) << 32) | (0xFFFFFFFFu - static_cast<unsigned>(i));  // ties: lowest i
}

__global__ void draft_argmax_kernel(const float* __restrict__ x, int n, unsigned long long* key) {
  __shared__ unsigned long long red[32];
  unsigned long long best = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const unsigned long long k = argmax_key(x[i], i);
    best = k > best ? k : best;
  }
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned long long v = __shfl_xor_sync(0xffffffffu, best, o);
    best = v > best ? v : best;
  }
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (lane == 0) red[w] = best;
  __syncthreads();
  if (w == 0) {
    best = lane < static_cast<int>(blockDim.x >> 5) ? red[lane] : 0;
    for (int o = 16; o > 0; o >>= 1) {
      const unsigned long long v = __shfl_xor_sync(0xffffffffu, best, o);
      best = v > best ? v : best;
    }
    if (lane == 0) atomicMax(key, best);
  }
}

__global__ void draft_argmax_final(unsigned long long* key, int* out) {
  *out = static_cast<int>(0xFFFFFFFFu - static_cast<unsigned>(*key & 0xFFFFFFFFull));
  *key = 0;
}

__global__ void draft_scale_kernel(float* x, const float* s, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= *s;
}

// *out = argmax_i x[i] (ties: lowest i); `key` must be 0 before the call (reset after it).
void draft_argmax(const float* x, int n, unsigned long long* key, int* out, cudaStream_t s) {
  draft_argmax_kernel<<<120, 512, 0, s>>>(x, n, key);
  CUDA_CHECK_LAST();
  draft_argmax_final<<<1, 1, 0, s>>>(key, out);
  CUDA_CHECK_LAST();
}

void draft_scale(float* x, const float* scale, int n, cudaStream_t s) {
  draft_scale_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, scale, n);
  CUDA_CHECK_LAST();
}

}  // namespace g4
