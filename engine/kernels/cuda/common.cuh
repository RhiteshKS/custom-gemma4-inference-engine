#pragma once
#include <cuda_fp16.h>

#include <cstdint>

namespace engine::cuda {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Block-wide sum; `red` must hold blockDim.x/32 floats. All threads get the result.
__device__ __forceinline__ float block_sum(float v, float* red) {
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  float t = lane < nw ? red[lane] : 0.0f;
  return warp_sum(t);
}

__device__ __forceinline__ float block_max(float v, float* red) {
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) red[w] = v;
  __syncthreads();
  float t = lane < nw ? red[lane] : -INFINITY;
  return warp_max(t);
}

// Streaming 16-byte load that bypasses L1 (weights are read once per token).
__device__ __forceinline__ uint4 ld_stream_16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ float gelu_tanh(float x) {
  return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// Dot product of one q4s row (nb blocks) with x held in shared memory in padded layout
// (element b*32+j stored at b*33+j). Whole-warp call; returns the full sum on every lane.
__device__ __forceinline__ float q4s_row_dot(const uint8_t* __restrict__ qrow, const __half* __restrict__ drow, int nb,
                                             const float* __restrict__ xs) {
  const int lane = threadIdx.x & 31;
  float acc = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    uint4 v = ld_stream_16(qrow + b * 16);
    float s = __half2float(drow[b]);
    const float* xb = xs + b * 33;
    uint32_t w[4] = {v.x, v.y, v.z, v.w};
    float part = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t byte = (w[k] >> (8 * j)) & 0xFFu;
        int e = 4 * k + j;
        part += static_cast<float>(static_cast<int>(byte & 0xF) - 8) * xb[e];
        part += static_cast<float>(static_cast<int>(byte >> 4) - 8) * xb[e + 16];
      }
    }
    acc += s * part;
  }
  return warp_sum(acc);
}

// R rows at once (one warp): row r's blocks at q[r] / d[r]. Every lane issues the 16-byte loads of all R rows before
// computing, so R x more loads are in flight than with q4s_row_dot; each row's arithmetic (per-lane block order,
// per-block expression, warp reduction) is exactly q4s_row_dot's, so the results are bitwise identical.
template <int R>
__device__ __forceinline__ void q4s_rows_dot(const uint8_t* const (&q)[R], const __half* const (&d)[R], int nb,
                                             const float* __restrict__ xs, float (&out)[R]) {
  const int lane = threadIdx.x & 31;
  float acc[R];
#pragma unroll
  for (int r = 0; r < R; r++) acc[r] = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    uint4 v[R];
    float s[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      v[r] = ld_stream_16(q[r] + b * 16);
      s[r] = __half2float(d[r][b]);
    }
    const float* xb = xs + b * 33;
#pragma unroll
    for (int r = 0; r < R; r++) {
      uint32_t w[4] = {v[r].x, v[r].y, v[r].z, v[r].w};
      float part = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; k++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          uint32_t byte = (w[k] >> (8 * j)) & 0xFFu;
          int e = 4 * k + j;
          part += static_cast<float>(static_cast<int>(byte & 0xF) - 8) * xb[e];
          part += static_cast<float>(static_cast<int>(byte >> 4) - 8) * xb[e + 16];
        }
      }
      acc[r] += s[r] * part;
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) out[r] = warp_sum(acc[r]);
}

// R rows x NI input vectors (input i at xs + i * xs_stride, padded layout): each row's 16-byte blocks are loaded
// once for all inputs; per (row, input) the arithmetic is exactly q4s_row_dot's, so results are bitwise identical.
template <int R, int NI>
__device__ __forceinline__ void q4s_rows_dot_multi(const uint8_t* const (&q)[R], const __half* const (&d)[R], int nb,
                                                   const float* __restrict__ xs, int xs_stride, float (&out)[NI][R]) {
  const int lane = threadIdx.x & 31;
  float acc[NI][R];
#pragma unroll
  for (int i = 0; i < NI; i++)
#pragma unroll
    for (int r = 0; r < R; r++) acc[i][r] = 0.0f;
  for (int b = lane; b < nb; b += 32) {
    uint4 v[R];
    float s[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      v[r] = ld_stream_16(q[r] + b * 16);
      s[r] = __half2float(d[r][b]);
    }
#pragma unroll
    for (int i = 0; i < NI; i++) {
      const float* xb = xs + i * xs_stride + b * 33;
#pragma unroll
      for (int r = 0; r < R; r++) {
        uint32_t w[4] = {v[r].x, v[r].y, v[r].z, v[r].w};
        float part = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
#pragma unroll
          for (int j = 0; j < 4; j++) {
            uint32_t byte = (w[k] >> (8 * j)) & 0xFFu;
            int e = 4 * k + j;
            part += static_cast<float>(static_cast<int>(byte & 0xF) - 8) * xb[e];
            part += static_cast<float>(static_cast<int>(byte >> 4) - 8) * xb[e + 16];
          }
        }
        acc[i][r] += s[r] * part;
      }
    }
  }
#pragma unroll
  for (int i = 0; i < NI; i++)
#pragma unroll
    for (int r = 0; r < R; r++) out[i][r] = warp_sum(acc[i][r]);
}

// Value of element i (0..255) of a Q6_K block.
__device__ __forceinline__ float q6k_value(const uint8_t* blk, int i) {
  const uint8_t* ql = blk;
  const uint8_t* qh = blk + 128;
  const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
  float d = __half2float(*reinterpret_cast<const __half*>(blk + 208));
  int half = i >> 7, j = i & 127, qd = j >> 5, l = j & 31;
  ql += 64 * half;
  qh += 32 * half;
  sc += 8 * half;
  int lo = (qd & 1) ? ql[l + 32] : ql[l];
  lo = (qd & 2) ? (lo >> 4) : (lo & 0xF);
  int hi = (qh[l] >> (2 * qd)) & 3;
  int q = (lo | (hi << 4)) - 32;
  return d * static_cast<float>(sc[(l >> 4) + 2 * qd]) * static_cast<float>(q);
}

}  // namespace engine::cuda
