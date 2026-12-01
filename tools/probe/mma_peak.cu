// Peak tensor-core throughput per mma.sync kind on this GPU (sm_120a): every warp issues independent chains of one
// instruction kind; grid = SMs x 8 blocks of 4 warps. Reports dense TFLOPS (2 * M * N * K per mma).
//   f16 x f16 -> f32 (m16n8k16)            current GEMMs / attention
//   f16 x f16 -> f16 (m16n8k16)
//   e4m3 x e4m3 -> f32 (m16n8k32, kind::f8f6f4)
//   e4m3 x e4m3 -> f32, MXFP8 block scale (m16n8k32, kind::mxf8f6f4, ue8m0 per 32)
//   e2m1 x e2m1 -> f32, MXFP4 (m16n8k64, kind::mxf4, ue8m0 per 32)
//   e2m1 x e2m1 -> f32, NVFP4 (m16n8k64, kind::mxf4nvf4, ue4m3 per 16)
//   s8 x s8 -> s32 (m16n8k32)
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "engine/core/cuda_check.h"

constexpr int kChains = 8, kIters = 4096;

#define MMA_F16_F32(c, a, b)                                                                                          \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])                                                       \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))
#define MMA_F16_F16(c, a, b)                                                                                \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" \
               : "+r"(c[0]), "+r"(c[1])                                                                     \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))
#define MMA_E4M3(c, a, b)                                                                                     \
  asm volatile(                                                                                               \
      "mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9}," \
      "{%0,%1,%2,%3};"                                                                                        \
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])                                                        \
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))
#define MMA_MXF8(c, a, b, sa, sb)                                                                                    \
  asm volatile(                                                                                                      \
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "          \
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"                                       \
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])                                                               \
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb))
#define MMA_MXF4(c, a, b, sa, sb)                                                                                    \
  asm volatile(                                                                                                      \
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "              \
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"                                       \
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])                                                               \
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb))
#define MMA_NVF4(c, a, b, sa, sb)                                                                                    \
  asm volatile(                                                                                                      \
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "          \
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"                                       \
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])                                                               \
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb))
#define MMA_S8(c, a, b)                                                                                        \
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" \
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])                                                \
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))

template <int KIND>
__global__ void __launch_bounds__(128) peak_kernel(unsigned seed, float* sink) {
  uint32_t a[4], b[2];
#pragma unroll
  for (int i = 0; i < 4; i++) a[i] = 0x3c003c00u ^ (seed * (threadIdx.x + i));  // operands are irrelevant to rate
#pragma unroll
  for (int i = 0; i < 2; i++) b[i] = 0x3c003c00u ^ (seed * (threadIdx.x + 7 * i));
  const uint32_t sa = 0x7f7f7f7fu, sb = 0x7f7f7f7fu;  // ue8m0 127 = 1.0
  float cf[kChains][4] = {};
  uint32_t ch[kChains][2] = {}, ci[kChains][4] = {};
  for (int it = 0; it < kIters; it++) {
#pragma unroll
    for (int c = 0; c < kChains; c++) {
      if constexpr (KIND == 0) MMA_F16_F32(cf[c], a, b);
      if constexpr (KIND == 1) MMA_F16_F16(ch[c], a, b);
      if constexpr (KIND == 2) MMA_E4M3(cf[c], a, b);
      if constexpr (KIND == 3) MMA_MXF8(cf[c], a, b, sa, sb);
      if constexpr (KIND == 4) MMA_MXF4(cf[c], a, b, sa, sb);
      if constexpr (KIND == 5) MMA_NVF4(cf[c], a, b, 0x38383838u, 0x38383838u);  // ue4m3 0x38 = 1.0
      if constexpr (KIND == 6) MMA_S8(ci[c], a, b);
    }
  }
  float s = 0.0f;
#pragma unroll
  for (int c = 0; c < kChains; c++) s += cf[c][0] + __uint_as_float(ch[c][0]) + float(ci[c][0]);
  if (s == 123.456f) sink[threadIdx.x] = s;
}

template <int KIND>
static void run(const char* name, int k, int sms, float* sink) {
  const dim3 grid(sms * 8), block(128);
  peak_kernel<KIND><<<grid, block>>>(1u, sink);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  float best = 1e30f;
  for (int rep = 0; rep < 3; rep++) {
    cudaEventRecord(e0);
    peak_kernel<KIND><<<grid, block>>>(rep + 2u, sink);
    cudaEventRecord(e1);
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    best = ms < best ? ms : best;
  }
  const double flops = 2.0 * 16 * 8 * k * kChains * double(kIters) * (grid.x * block.x / 32);
  std::printf("%-46s %8.1f TFLOPS\n", name, flops / (best * 1e-3) / 1e12);
}

int main() {
  int sms;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  float* sink;
  CUDA_CHECK(cudaMalloc(&sink, 4096));
  std::printf("mma.sync peak, %d SMs (dense TFLOPS, 2*M*N*K per instruction)\n", sms);
  run<0>("f16 x f16 -> f32      m16n8k16", 16, sms, sink);
  run<1>("f16 x f16 -> f16      m16n8k16", 16, sms, sink);
  run<2>("e4m3 x e4m3 -> f32    m16n8k32 (f8f6f4)", 32, sms, sink);
  run<3>("MXFP8 e4m3 block-scaled m16n8k32", 32, sms, sink);
  run<4>("MXFP4 e2m1 block-scaled m16n8k64", 64, sms, sink);
  run<5>("NVFP4 e2m1 (ue4m3 / 16) m16n8k64", 64, sms, sink);
  run<6>("s8 x s8 -> s32        m16n8k32", 32, sms, sink);
  return 0;
}
