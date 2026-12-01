#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/common.cuh"
#include "engine/models/gemma4_26b/config.h"
#include "engine/models/gemma4_26b/fused.h"
#include "engine/models/gemma4_26b/model.h"  // kEx* layout constants
#include "engine/models/gemma4_26b/routing.cuh"

namespace g4 {

using engine::cuda::block_sum;

// ---------------------------------------------------------------- post-attention: add + 3 norms, one block
constexpr int kPerThread = (kHidden + 1023) / 1024;

__global__ void __launch_bounds__(1024) post_attn_kernel(float* __restrict__ x, const float* __restrict__ o,
                                                         const float* __restrict__ w_pa,
                                                         const float* __restrict__ rscale,
                                                         const float* __restrict__ w_pre2, float* __restrict__ rn,
                                                         float* __restrict__ he) {
  __shared__ float red[32];
  float ov[kPerThread], xv[kPerThread];
  float so = 0.0f;
#pragma unroll
  for (int j = 0; j < kPerThread; j++) {
    int i = threadIdx.x + j * 1024;
    ov[j] = i < kHidden ? o[i] : 0.0f;
    so += ov[j] * ov[j];
  }
  const float ro = rsqrtf(block_sum(so, red) / kHidden + kEps);
  float sx = 0.0f;
#pragma unroll
  for (int j = 0; j < kPerThread; j++) {
    int i = threadIdx.x + j * 1024;
    if (i < kHidden) {
      xv[j] = x[i] + ov[j] * ro * w_pa[i];
      x[i] = xv[j];
      sx += xv[j] * xv[j];
    }
  }
  const float rx = rsqrtf(block_sum(sx, red) / kHidden + kEps);
  const float rs = rsqrtf(static_cast<float>(kHidden));
#pragma unroll
  for (int j = 0; j < kPerThread; j++) {
    int i = threadIdx.x + j * 1024;
    if (i < kHidden) {
      float xh = xv[j] * rx;
      rn[i] = xh * rscale[i] * rs;
      he[i] = xh * w_pre2[i];
    }
  }
}

void post_attn_fused(float* x, const float* o, const float* w_pa, const float* router_scale, const float* w_pre2,
                     float* rn, float* he, cudaStream_t s) {
  post_attn_kernel<<<1, 1024, 0, s>>>(x, o, w_pa, router_scale, w_pre2, rn, he);
  CUDA_CHECK_LAST();
}

// one block per row (row j: x, o, rn at j * kHidden; he at he + j * he_stride): the single-row kernel's arithmetic
__global__ void __launch_bounds__(1024) post_attn_rows_kernel(float* x, const float* o, const float* w_pa,
                                                              const float* rscale, const float* w_pre2, float* rn,
                                                              float* he, int he_stride) {
  const size_t j = blockIdx.x;
  // same body as post_attn_kernel on the row's pointers
  float* xr = x + j * kHidden;
  const float* orow = o + j * kHidden;
  float* rnr = rn + j * kHidden;
  float* her = he + j * he_stride;
  __shared__ float red[32];
  float ov[kPerThread], xv[kPerThread];
  float so = 0.0f;
#pragma unroll
  for (int jj = 0; jj < kPerThread; jj++) {
    int i = threadIdx.x + jj * 1024;
    ov[jj] = i < kHidden ? orow[i] : 0.0f;
    so += ov[jj] * ov[jj];
  }
  const float ro = rsqrtf(block_sum(so, red) / kHidden + kEps);
  float sx = 0.0f;
#pragma unroll
  for (int jj = 0; jj < kPerThread; jj++) {
    int i = threadIdx.x + jj * 1024;
    if (i < kHidden) {
      xv[jj] = xr[i] + ov[jj] * ro * w_pa[i];
      xr[i] = xv[jj];
      sx += xv[jj] * xv[jj];
    }
  }
  const float rx = rsqrtf(block_sum(sx, red) / kHidden + kEps);
  const float rs = rsqrtf(static_cast<float>(kHidden));
#pragma unroll
  for (int jj = 0; jj < kPerThread; jj++) {
    int i = threadIdx.x + jj * 1024;
    if (i < kHidden) {
      float xh = xv[jj] * rx;
      rnr[i] = xh * rscale[i] * rs;
      her[i] = xh * w_pre2[i];
    }
  }
}

void post_attn_fused_rows(float* x, const float* o, const float* w_pa, const float* router_scale, const float* w_pre2,
                          float* rn, float* he, int he_stride, int n, cudaStream_t s) {
  post_attn_rows_kernel<<<n, 1024, 0, s>>>(x, o, w_pa, router_scale, w_pre2, rn, he, he_stride);
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- router GEMV + top-k + publish
constexpr int kRouterWarps = 8;
constexpr int kRouterBlocks = kExperts / kRouterWarps;  // 16

__global__ void __launch_bounds__(kRouterWarps * 32) router_kernel(const float* __restrict__ Wr,
                                                                   const float* __restrict__ rn,
                                                                   const float* __restrict__ pes, float* ex,
                                                                   int* counter, float* host_ex, int* flag,
                                                                   const int* seq, int tag) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * kRouterWarps + warp;
  {
    const float4* w = reinterpret_cast<const float4*>(Wr + static_cast<size_t>(row) * kHidden);
    const float4* v = reinterpret_cast<const float4*>(rn);
    float acc = 0.0f;
    for (int i = lane; i < kHidden / 4; i += 32) {
      float4 a = w[i], b = v[i];
      acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = engine::cuda::warp_sum(acc);
    if (lane == 0) ex[kExLogits + row] = acc;
  }
  // last block to finish does the selection (classic threadfence-reduction pattern)
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(counter, 1) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  // other blocks' logits are in L2; read them with L2-coherent loads into shared memory
  __shared__ float lg[kExperts];
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) lg[i] = __ldcg(ex + kExLogits + i);
  __syncthreads();
  if (warp == 0) route_warp(lg, pes, reinterpret_cast<int*>(ex + kExIds), ex + kExW);
  if (threadIdx.x == 0) *counter = 0;
  if (!host_ex) return;
  __syncthreads();
  __threadfence();
  for (int i = threadIdx.x; i < kExSize; i += blockDim.x)
    reinterpret_cast<volatile float*>(host_ex)[i] = __ldcg(ex + i);
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    int v = *seq * 64 + tag;
    asm volatile("st.release.sys.global.s32 [%0], %1;" ::"l"(flag), "r"(v) : "memory");
  }
}

void router_topk_publish(const float* Wr, const float* rn, const float* per_expert_scale, float* ex, int* counter,
                         float* host_ex, int* flag, const int* seq, int tag, cudaStream_t s) {
  router_kernel<<<kRouterBlocks, kRouterWarps * 32, 0, s>>>(Wr, rn, per_expert_scale, ex, counter, host_ex, flag, seq,
                                                            tag);
  CUDA_CHECK_LAST();
}

// grid (16, n): row j = blockIdx.y with rn + j * kHidden, ex + j * kExSize, its own counter; no publish
__global__ void __launch_bounds__(kRouterWarps * 32) router_rows_kernel(const float* __restrict__ Wr,
                                                                        const float* __restrict__ rn,
                                                                        const float* __restrict__ pes, float* ex,
                                                                        int* counter) {
  const size_t j = blockIdx.y;
  rn += j * kHidden;
  ex += j * kExSize;
  counter += j;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * kRouterWarps + warp;
  {
    const float4* w = reinterpret_cast<const float4*>(Wr + static_cast<size_t>(row) * kHidden);
    const float4* v = reinterpret_cast<const float4*>(rn);
    float acc = 0.0f;
    for (int i = lane; i < kHidden / 4; i += 32) {
      float4 a = w[i], b = v[i];
      acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = engine::cuda::warp_sum(acc);
    if (lane == 0) ex[kExLogits + row] = acc;
  }
  __shared__ bool last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(counter, 1) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  __shared__ float lg[kExperts];
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) lg[i] = __ldcg(ex + kExLogits + i);
  __syncthreads();
  if (warp == 0) route_warp(lg, pes, reinterpret_cast<int*>(ex + kExIds), ex + kExW);
  if (threadIdx.x == 0) *counter = 0;
}

void router_topk_rows(const float* Wr, const float* rn, const float* per_expert_scale, float* ex, int* counters, int n,
                      cudaStream_t s) {
  router_rows_kernel<<<dim3(kRouterBlocks, n), kRouterWarps * 32, 0, s>>>(Wr, rn, per_expert_scale, ex, counters);
  CUDA_CHECK_LAST();
}

}  // namespace g4
