// v1 reference-quality kernels: correct and reasonably fast, tuned later against docs/hardware.md.
#include <cstdlib>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/common.cuh"
#include "engine/kernels/cuda/ops.h"

namespace engine::cuda {

// ---------------------------------------------------------------- q4s GEMV
// One warp per output row; each lane handles whole 32-weight blocks. x lives in shared memory
// with one pad float per block (stride 33) so lanes reading different blocks hit different banks.
constexpr int kGemvWarps = 8;

__global__ void gemv_q4s_kernel(const uint8_t* __restrict__ qs, const __half* __restrict__ dsc, int rows, int nb,
                                const float* __restrict__ x, float* __restrict__ y) {
  extern __shared__ float xs[];  // nb * 33
  for (int i = threadIdx.x; i < nb * 32; i += blockDim.x) xs[(i >> 5) * 33 + (i & 31)] = x[i];
  __syncthreads();
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * kGemvWarps + warp;
  if (row >= rows) return;
  float acc = q4s_row_dot(qs + static_cast<size_t>(row) * nb * 16, dsc + static_cast<size_t>(row) * nb, nb, xs);
  if (lane == 0) y[row] = acc;
}

void gemv_q4s(const uint8_t* W, int rows, int K, const float* x, float* y, cudaStream_t s) {
  int nb = K / 32;
  const __half* d = reinterpret_cast<const __half*>(W + static_cast<size_t>(rows) * nb * 16);
  int grid = (rows + kGemvWarps - 1) / kGemvWarps;
  size_t smem = sizeof(float) * nb * 33;
  gemv_q4s_kernel<<<grid, kGemvWarps * 32, smem, s>>>(W, d, rows, nb, x, y);
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- q6s GEMV + softcap + argmax (LM head)
// Persistent grid: each block stages x (and per-16-group sums of x) in shared memory once, then every warp
// walks rows with a grid stride. Lane handles 16-element groups g = lane + 32j: one 8-byte ql load, one 4-byte
// qh load, one sc byte and one f16 d per group. sum_t (q_t - 32) x_t = sum_t q_t x_t - 32 * sumx[g].
constexpr int kQ6Warps = 8;

__device__ __forceinline__ unsigned long long argmax_key(float v, int row) {
  uint32_t b = __float_as_uint(v);
  uint32_t ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  return (static_cast<unsigned long long>(ord) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(row));
}

__device__ __forceinline__ uint32_t ld_nc_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ld_nc_u32x2(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

// q of element e (0..15) of a group from its raw words (lq = ql bytes 8g.., hq = qh bytes 4g..). Original layout:
// ql = the 4 low bits, qh = the 2 high bits. Split layout (repack_q6_ql): ql = n = q >> 2, qh = q & 3 (same element
// positions), q = 4 n + (q & 3).
template <int SPLIT>
__device__ __forceinline__ int q6_q(uint2 lq, uint32_t hq, int e) {
  const uint32_t nib = ((e < 8 ? lq.x : lq.y) >> (4 * (e & 7))) & 0xFu, two = (hq >> (2 * e)) & 3u;
  return SPLIT ? static_cast<int>(4 * nib + two) : static_cast<int>(nib | (two << 4));
}

// One group's contribution to a row's logit: the arithmetic of the LM head (shared by every kernel that computes an
// exact logit, so they agree bit for bit; both layouts give the same q integers): s * (sum_t q_t x_t - 32 * sumx[g]).
template <int SPLIT>
__device__ __forceinline__ float q6_group_exact(uint2 lq, uint32_t hq, float s, const float* xs16, float sumxg) {
  const float4* xv = reinterpret_cast<const float4*>(xs16);
  float part = 0.0f;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    float4 xx = xv[c];
    const int e0 = 4 * c;
    int q0 = q6_q<SPLIT>(lq, hq, e0 + 0);
    int q1 = q6_q<SPLIT>(lq, hq, e0 + 1);
    int q2 = q6_q<SPLIT>(lq, hq, e0 + 2);
    int q3 = q6_q<SPLIT>(lq, hq, e0 + 3);
    part += q0 * xx.x + q1 * xx.y + q2 * xx.z + q3 * xx.w;
  }
  return s * (part - 32.0f * sumxg);
}

// exact pre-softcap logit of one row (one warp; all lanes return the sum)
template <int SPLIT>
__device__ __forceinline__ float q6_row_exact(const Q6Planes& W, int K, int row, const float* xs, const float* sumx) {
  const int ng = K / 16, lane = threadIdx.x & 31;
  const uint8_t* qlr = W.ql + static_cast<size_t>(row) * (K / 2);
  const uint8_t* qhr = W.qh + static_cast<size_t>(row) * (K / 4);
  const int8_t* scr = W.sc + static_cast<size_t>(row) * ng;
  const __half* dr = reinterpret_cast<const __half*>(W.d) + static_cast<size_t>(row) * (K / 256);
  float acc = 0.0f;
  for (int g = lane; g < ng; g += 32) {
    const uint2 lq = ld_nc_u32x2(qlr + g * 8);
    const uint32_t hq = ld_nc_u32(qhr + g * 4);
    const float s = __half2float(dr[g >> 4]) * static_cast<float>(scr[g]);
    acc += q6_group_exact<SPLIT>(lq, hq, s, xs + g * 16, sumx[g]);
  }
  return warp_sum(acc);
}

// stages x and the per-16-group sums (and |x| sums) in shared memory
__device__ __forceinline__ void q6_stage_x(const float* __restrict__ x, int K, float* xs, float* sumx, float* absx) {
  const int ng = K / 16;
  for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i];
  __syncthreads();
  for (int g = threadIdx.x; g < ng; g += blockDim.x) {
    float s = 0.0f, a = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; t++) {
      s += xs[g * 16 + t];
      a += fabsf(xs[g * 16 + t]);
    }
    sumx[g] = s;
    if (absx) absx[g] = a;
  }
  __syncthreads();
}

template <int SPLIT>
__global__ void __launch_bounds__(kQ6Warps * 32) gemv_q6s_argmax_kernel(Q6Planes W, int rows, int K,
                                                                        const float* __restrict__ x, float cap,
                                                                        float* __restrict__ y,
                                                                        unsigned long long* __restrict__ key) {
  extern __shared__ float sm[];
  float* xs = sm;            // K
  float* sumx = sm + K;      // K/16
  q6_stage_x(x, K, xs, sumx, nullptr);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int stride = gridDim.x * kQ6Warps;
  unsigned long long best = 0;
  for (int row = blockIdx.x * kQ6Warps + warp; row < rows; row += stride) {
    const float acc = q6_row_exact<SPLIT>(W, K, row, xs, sumx);
    if (lane == 0) {
      float v = tanhf(acc / cap) * cap;
      y[row] = v;
      unsigned long long k = argmax_key(v, row);
      best = k > best ? k : best;
    }
  }
  // block-level max of the lane-0 keys, then one atomic per block
  __shared__ unsigned long long bk[kQ6Warps];
  if (lane == 0) bk[warp] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long b = 0;
    for (int w = 0; w < kQ6Warps; w++) b = bk[w] > b ? bk[w] : b;
    atomicMax(key, b);
  }
}

__global__ void argmax_finalize_kernel(unsigned long long* key, int* out) {
  unsigned long long k = *key;
  *out = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(k & 0xFFFFFFFFull));
  *key = 0;
}

void gemv_q6s_softcap_argmax(const Q6Planes& W, int rows, int K, const float* x, float cap, float* y,
                             unsigned long long* key, int* out, cudaStream_t s) {
  static int grid = 0;
  if (!grid) {
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    grid = sms * 8;
  }
  size_t smem = sizeof(float) * (K + K / 16);
  if (W.split) gemv_q6s_argmax_kernel<1><<<grid, kQ6Warps * 32, smem, s>>>(W, rows, K, x, cap, y, key);
  else gemv_q6s_argmax_kernel<0><<<grid, kQ6Warps * 32, smem, s>>>(W, rows, K, x, cap, y, key);
  CUDA_CHECK_LAST();
  argmax_finalize_kernel<<<1, 1, 0, s>>>(key, out);
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- q6 split layout + progressive greedy LM head
// one thread per (row, 16-element group): ql bytes 8g..8g+7 and qh bytes 4g..4g+3 of the row are rewritten in place
// (each group keeps its own byte positions, so no other group's data is touched)
__global__ void repack_q6_ql_kernel(uint8_t* ql, uint8_t* qh, int rows, int K) {
  const int ng = K / 16;
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= static_cast<size_t>(rows) * ng) return;
  const size_t row = t / ng;
  const int g = static_cast<int>(t % ng);
  uint2* lp = reinterpret_cast<uint2*>(ql + row * (K / 2) + g * 8);
  uint32_t* hp = reinterpret_cast<uint32_t*>(qh + row * (K / 4) + g * 4);
  const uint2 lq = *lp;
  const uint32_t hq = *hp;
  uint2 a = {0, 0};
  uint32_t b = 0;
#pragma unroll
  for (int e = 0; e < 16; e++) {
    const uint32_t q = (((e < 8 ? lq.x : lq.y) >> (4 * (e & 7))) & 0xFu) | (((hq >> (2 * e)) & 3u) << 4);
    if (e < 8) a.x |= (q >> 2) << (4 * e);
    else a.y |= (q >> 2) << (4 * (e - 8));
    b |= (q & 3u) << (2 * e);
  }
  *lp = a;
  *hp = b;
}

void repack_q6_ql(Q6Planes& W, int rows, int K, cudaStream_t s) {
  if (W.split) return;
  ENGINE_CHECK(K % 16 == 0, "repack_q6_ql: K %d", K);
  const size_t n = static_cast<size_t>(rows) * (K / 16);
  repack_q6_ql_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(const_cast<uint8_t*>(W.ql),
                                                                          const_cast<uint8_t*>(W.qh), rows, K);
  CUDA_CHECK_LAST();
  W.split = 1;
}

__device__ __forceinline__ uint32_t ordered_bits(float v) {
  const uint32_t b = __float_as_uint(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float from_ordered_bits(uint32_t o) {
  return __uint_as_float((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
}

// Pass 1: per row, the logit from n = q >> 2 only (q in [4n, 4n + 3], midpoint 4n + 1.5) and a certified bound.
// x is quantized per 16-group as int8 x2 (x ~ sx (h + l / 254), |error| <= sx / 508 per element) so the 4-bit dot
// products run as dp4a (n bytes from the nibble plane with two masks); the bound adds that error:
//   |exact - approx| <= sum_g |s_g| (1.5 sum|x| + 4 * 15 * 16 sx / 508)  + fp32 rounding of both computations
// (2^-12 * 32 sum|s||x|: each term passes through < 40 roundings; generous). Stores the softcapped upper bound; the
// max of the softcapped lower bounds goes into lo_key.
constexpr float kQ6BoundScale = 1.5f + 32.0f / 4096.0f;
constexpr float kQ6QuantBound = 4.0f * 15.0f * 16.0f / 508.0f + 0.01f;
__global__ void __launch_bounds__(kQ6Warps * 32) lm_prog_coarse_kernel(Q6Planes W, int rows, int K,
                                                                       const float* __restrict__ x, float cap,
                                                                       float* __restrict__ ub,
                                                                       unsigned* __restrict__ lo_key) {
  extern __shared__ float sm[];
  const int ng = K / 16;
  float *xs = sm, *sumx = sm + K, *absx = sm + K + ng, *sxs = sm + K + 2 * ng;
  uint4* qxh = reinterpret_cast<uint4*>(sm + K + 3 * ng + (4 - (K + 3 * ng) % 4) % 4);  // [ng] int8 h words
  uint4* qxl = qxh + ng;                                                                  // [ng] int8 l words
  q6_stage_x(x, K, xs, sumx, absx);
  for (int g = threadIdx.x; g < ng; g += blockDim.x) {  // int8 x2 quantization of x, bytes in dp4a order
    float m = 0.0f;
    for (int e = 0; e < 16; e++) m = fmaxf(m, fabsf(xs[g * 16 + e]));
    const float sx = m > 0.0f ? m / 127.0f : 1.0f;
    sxs[g] = sx;
    uint32_t hw[4] = {0, 0, 0, 0}, lw[4] = {0, 0, 0, 0};
    for (int e = 0; e < 16; e++) {
      const float y = xs[g * 16 + e] / sx, hf = rintf(y);
      const int h = max(-127, min(127, static_cast<int>(hf)));
      const int l = max(-127, min(127, static_cast<int>(rintf((y - hf) * 254.0f))));
      // word 0: elements 0,2,4,6; 1: 1,3,5,7; 2: 8,10,12,14; 3: 9,11,13,15 (byte k = element 2k (+1) of the half)
      const int wi = (e >= 8 ? 2 : 0) + (e & 1), byte = (e & 7) >> 1;
      hw[wi] |= (static_cast<uint32_t>(h) & 0xFFu) << (8 * byte);
      lw[wi] |= (static_cast<uint32_t>(l) & 0xFFu) << (8 * byte);
    }
    qxh[g] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
    qxl[g] = make_uint4(lw[0], lw[1], lw[2], lw[3]);
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float best = -INFINITY;
  for (int row = blockIdx.x * kQ6Warps + warp; row < rows; row += gridDim.x * kQ6Warps) {
    const uint8_t* nr = W.ql + static_cast<size_t>(row) * (K / 2);  // n = q >> 2 nibbles
    const int8_t* scr = W.sc + static_cast<size_t>(row) * ng;
    const __half* dr = reinterpret_cast<const __half*>(W.d) + static_cast<size_t>(row) * (K / 256);
    float a = 0.0f, sa = 0.0f, sq = 0.0f;
    for (int g = lane; g < ng; g += 32) {
      const uint2 nw = ld_nc_u32x2(nr + g * 8);
      const float s = __half2float(dr[g >> 4]) * static_cast<float>(scr[g]);
      const uint4 H = qxh[g], L = qxl[g];
      const int e0 = static_cast<int>(nw.x & 0x0F0F0F0Fu), o0 = static_cast<int>((nw.x >> 4) & 0x0F0F0F0Fu);
      const int e1 = static_cast<int>(nw.y & 0x0F0F0F0Fu), o1 = static_cast<int>((nw.y >> 4) & 0x0F0F0F0Fu);
      int ih = __dp4a(e0, static_cast<int>(H.x), 0);
      ih = __dp4a(o0, static_cast<int>(H.y), ih);
      ih = __dp4a(e1, static_cast<int>(H.z), ih);
      ih = __dp4a(o1, static_cast<int>(H.w), ih);
      int il = __dp4a(e0, static_cast<int>(L.x), 0);
      il = __dp4a(o0, static_cast<int>(L.y), il);
      il = __dp4a(e1, static_cast<int>(L.z), il);
      il = __dp4a(o1, static_cast<int>(L.w), il);
      const float sx = sxs[g];
      const float nx = sx * (static_cast<float>(ih) + static_cast<float>(il) * (1.0f / 254.0f));  // ~ sum n x
      a += s * (4.0f * nx + (1.5f - 32.0f) * sumx[g]);
      const float as = fabsf(s);
      sa += as * absx[g];
      sq += as * sx;
    }
    a = warp_sum(a);
    sa = warp_sum(sa);
    sq = warp_sum(sq);
    if (lane == 0) {
      const float b = sa * kQ6BoundScale + sq * kQ6QuantBound;
      const float fu = tanhf((a + b) / cap) * cap, fl = tanhf((a - b) / cap) * cap;
      ub[row] = fu;
      best = fmaxf(best, fl);
    }
  }
  __shared__ float bb[kQ6Warps];
  if (lane == 0) bb[warp] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = bb[0];
    for (int w = 1; w < kQ6Warps; w++) m = fmaxf(m, bb[w]);
    atomicMax(lo_key, ordered_bits(m));
  }
}

// Pass 2: rows whose softcapped upper bound can reach the largest softcapped lower bound (margin 2e-5 covers tanhf's
// 2-ulp error and the /cap, *cap roundings at |v| <= 30) -> candidate list
constexpr float kQ6SoftcapMargin = 2e-5f;
__global__ void lm_prog_compact_kernel(const float* __restrict__ ub, int rows, const unsigned* __restrict__ lo_key,
                                       int* __restrict__ cand, int* __restrict__ count) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const float L = from_ordered_bits(*lo_key);
  if (ub[row] + kQ6SoftcapMargin >= L - kQ6SoftcapMargin) cand[atomicAdd(count, 1)] = row;
}

// Pass 3: exact logits (same arithmetic as the full head) of the candidates, same argmax key
__global__ void __launch_bounds__(kQ6Warps * 32) lm_prog_exact_kernel(Q6Planes W, int K, const float* __restrict__ x,
                                                                      float cap, const int* __restrict__ cand,
                                                                      const int* __restrict__ count,
                                                                      unsigned long long* __restrict__ key) {
  extern __shared__ float sm[];
  float *xs = sm, *sumx = sm + K;
  const int n = *count;
  if (static_cast<int>(blockIdx.x) * kQ6Warps >= n) return;
  q6_stage_x(x, K, xs, sumx, nullptr);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  unsigned long long best = 0;
  for (int i = blockIdx.x * kQ6Warps + warp; i < n; i += gridDim.x * kQ6Warps) {
    const int row = cand[i];
    const float acc = q6_row_exact<1>(W, K, row, xs, sumx);
    if (lane == 0) {
      const float v = tanhf(acc / cap) * cap;
      const unsigned long long k = argmax_key(v, row);
      best = k > best ? k : best;
    }
  }
  __shared__ unsigned long long bk[kQ6Warps];
  if (lane == 0) bk[warp] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long b = 0;
    for (int w = 0; w < kQ6Warps; w++) b = bk[w] > b ? bk[w] : b;
    atomicMax(key, b);
  }
}

__global__ void lm_prog_finalize_kernel(unsigned long long* key, int* out, unsigned* lo_key, int* count,
                                        int* last_count) {
  const unsigned long long k = *key;
  *out = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(k & 0xFFFFFFFFull));
  *key = 0;
  *last_count = *count;
  *count = 0;
  *lo_key = 0;
}

size_t lm_head_prog_scratch_bytes(int rows) { return size_t(rows) * 8 + 256; }

LmHeadProgScratch lm_head_prog_scratch(void* mem, int rows) {
  auto* p = static_cast<uint8_t*>(mem);
  LmHeadProgScratch s;
  s.ub = reinterpret_cast<float*>(p);
  s.cand = reinterpret_cast<int*>(p + size_t(rows) * 4);
  s.lo_key = reinterpret_cast<unsigned*>(p + size_t(rows) * 8);
  s.count = reinterpret_cast<int*>(p + size_t(rows) * 8 + 64);
  s.last_count = reinterpret_cast<int*>(p + size_t(rows) * 8 + 128);
  return s;
}

void lm_head_greedy_prog(const Q6Planes& W, int rows, int K, const float* x, float cap, const LmHeadProgScratch& sc,
                         unsigned long long* key, int* out, cudaStream_t s) {
  ENGINE_CHECK(W.split, "lm_head_greedy_prog needs the split q6 layout (repack_q6_ql)");
  static int sms = 0;
  if (!sms) CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const int ng = K / 16;
  const size_t coarse_smem = sizeof(float) * (K + 3 * ng + 3) + 2 * sizeof(uint4) * ng;
  lm_prog_coarse_kernel<<<sms * 8, kQ6Warps * 32, coarse_smem, s>>>(W, rows, K, x, cap, sc.ub, sc.lo_key);
  CUDA_CHECK_LAST();
  lm_prog_compact_kernel<<<(rows + 255) / 256, 256, 0, s>>>(sc.ub, rows, sc.lo_key, sc.cand, sc.count);
  CUDA_CHECK_LAST();
  lm_prog_exact_kernel<<<sms * 2, kQ6Warps * 32, sizeof(float) * (K + ng), s>>>(W, K, x, cap, sc.cand, sc.count, key);
  CUDA_CHECK_LAST();
  lm_prog_finalize_kernel<<<1, 1, 0, s>>>(key, out, sc.lo_key, sc.count, sc.last_count);
  CUDA_CHECK_LAST();
}

// ---- several rows (speculative verification): pass 1 reads the weights once for NI inputs, with each input's bound
// computed exactly as in lm_prog_coarse_kernel; passes 2-4 run per row on its own scratch. The certified argmax (and
// its tie-break) is that of the single-row head for every row.
// Shared memory: one staging scratch xs [K] reused by every row, then per row sumx | absx | sxs [ng each] and the
// int8 x2 words qxh | qxl [ng uint4 each] (only these are read by the row loop): ~7.7 KB per row at K = 2816.
__host__ __device__ constexpr int lm_multi_row_floats(int K) {
  return (3 * (K / 16) + 3) / 4 * 4 + 8 * (K / 16);
}
__host__ __device__ constexpr int lm_multi_base_floats(int K) { return (K + 3) / 4 * 4; }

template <int NI, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) lm_prog_coarse_multi_kernel(Q6Planes W, int rows, int K,
                                                                          const float* __restrict__ x, float cap,
                                                                          LmProgRowScratch sc) {
  extern __shared__ float sm[];
  const int ng = K / 16, per = lm_multi_row_floats(K), base = lm_multi_base_floats(K);
  float* xs = sm;
  for (int n = 0; n < NI; n++) {
    float* r = sm + base + n * per;
    float *sumx = r, *absx = r + ng, *sxs = r + 2 * ng;
    uint4* qxh = reinterpret_cast<uint4*>(r + (3 * ng + 3) / 4 * 4);
    uint4* qxl = qxh + ng;
    q6_stage_x(x + static_cast<size_t>(n) * K, K, xs, sumx, absx);
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
      float m = 0.0f;
      for (int e = 0; e < 16; e++) m = fmaxf(m, fabsf(xs[g * 16 + e]));
      const float sx = m > 0.0f ? m / 127.0f : 1.0f;
      sxs[g] = sx;
      uint32_t hw[4] = {0, 0, 0, 0}, lw[4] = {0, 0, 0, 0};
      for (int e = 0; e < 16; e++) {
        const float y = xs[g * 16 + e] / sx, hf = rintf(y);
        const int h = max(-127, min(127, static_cast<int>(hf)));
        const int l = max(-127, min(127, static_cast<int>(rintf((y - hf) * 254.0f))));
        const int wi = (e >= 8 ? 2 : 0) + (e & 1), byte = (e & 7) >> 1;
        hw[wi] |= (static_cast<uint32_t>(h) & 0xFFu) << (8 * byte);
        lw[wi] |= (static_cast<uint32_t>(l) & 0xFFu) << (8 * byte);
      }
      qxh[g] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
      qxl[g] = make_uint4(lw[0], lw[1], lw[2], lw[3]);
    }
    __syncthreads();  // xs is reused by the next row
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float best[NI];
#pragma unroll
  for (int n = 0; n < NI; n++) best[n] = -INFINITY;
  for (int row = blockIdx.x * WARPS + warp; row < rows; row += gridDim.x * WARPS) {
    const uint8_t* nr = W.ql + static_cast<size_t>(row) * (K / 2);
    const int8_t* scr = W.sc + static_cast<size_t>(row) * ng;
    const __half* dr = reinterpret_cast<const __half*>(W.d) + static_cast<size_t>(row) * (K / 256);
    float a[NI], sa[NI], sq[NI];
#pragma unroll
    for (int n = 0; n < NI; n++) a[n] = sa[n] = sq[n] = 0.0f;
    for (int g = lane; g < ng; g += 32) {
      const uint2 nw = ld_nc_u32x2(nr + g * 8);
      const float s = __half2float(dr[g >> 4]) * static_cast<float>(scr[g]);
      const int e0 = static_cast<int>(nw.x & 0x0F0F0F0Fu), o0 = static_cast<int>((nw.x >> 4) & 0x0F0F0F0Fu);
      const int e1 = static_cast<int>(nw.y & 0x0F0F0F0Fu), o1 = static_cast<int>((nw.y >> 4) & 0x0F0F0F0Fu);
      const float as = fabsf(s);
#pragma unroll
      for (int n = 0; n < NI; n++) {
        const float* r = sm + base + n * per;
        const uint4* qxh = reinterpret_cast<const uint4*>(r + (3 * ng + 3) / 4 * 4);
        const uint4 H = qxh[g], L = qxh[ng + g];
        int ih = __dp4a(e0, static_cast<int>(H.x), 0);
        ih = __dp4a(o0, static_cast<int>(H.y), ih);
        ih = __dp4a(e1, static_cast<int>(H.z), ih);
        ih = __dp4a(o1, static_cast<int>(H.w), ih);
        int il = __dp4a(e0, static_cast<int>(L.x), 0);
        il = __dp4a(o0, static_cast<int>(L.y), il);
        il = __dp4a(e1, static_cast<int>(L.z), il);
        il = __dp4a(o1, static_cast<int>(L.w), il);
        const float sx = r[2 * ng + g];
        const float nx = sx * (static_cast<float>(ih) + static_cast<float>(il) * (1.0f / 254.0f));
        a[n] += s * (4.0f * nx + (1.5f - 32.0f) * r[g]);
        sa[n] += as * r[ng + g];
        sq[n] += as * sx;
      }
    }
#pragma unroll
    for (int n = 0; n < NI; n++) {
      const float an = warp_sum(a[n]), san = warp_sum(sa[n]), sqn = warp_sum(sq[n]);
      if (lane == 0) {
        const float b = san * kQ6BoundScale + sqn * kQ6QuantBound;
        const float fu = tanhf((an + b) / cap) * cap, fl = tanhf((an - b) / cap) * cap;
        sc.ub[n][row] = fu;
        best[n] = fmaxf(best[n], fl);
      }
    }
  }
  __shared__ float bb[NI][WARPS];
#pragma unroll
  for (int n = 0; n < NI; n++)
    if (lane == 0) bb[n][warp] = best[n];
  __syncthreads();
  if (threadIdx.x < NI) {
    const int n = threadIdx.x;
    float m = bb[n][0];
    for (int w = 1; w < WARPS; w++) m = fmaxf(m, bb[n][w]);
    atomicMax(sc.lo_key[n], ordered_bits(m));
  }
}

template <int NI, int WARPS>
static void launch_lm_coarse_multi(int grid, size_t smem, const Q6Planes& W, int rows, int K, const float* x,
                                   float cap, const LmProgRowScratch& rs, cudaStream_t s) {
  static bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(lm_prog_coarse_multi_kernel<NI, WARPS>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, 96 << 10));
    return true;
  }();
  (void)attr;
  lm_prog_coarse_multi_kernel<NI, WARPS><<<grid, WARPS * 32, smem, s>>>(W, rows, K, x, cap, rs);
}

// G4_LMH_MULTI=warps,blocks_per_sm (tuning; default 16,4)
static void lm_multi_config(int& warps, int& bps) {
  static int w = 16, b = 4;
  static bool init = [] {
    if (const char* e = std::getenv("G4_LMH_MULTI")) std::sscanf(e, "%d,%d", &w, &b);
    return true;
  }();
  (void)init;
  warps = w;
  bps = b;
}

void lm_head_greedy_prog_rows(const Q6Planes& W, int rows, int K, const float* x, int n, float cap,
                              const LmHeadProgScratch* sc, unsigned long long* keys, int* out, cudaStream_t s) {
  ENGINE_CHECK(W.split, "lm_head_greedy_prog_rows needs the split q6 layout (repack_q6_ql)");
  ENGINE_CHECK(n >= 1 && n <= kLmMaxRows, "lm_head_greedy_prog_rows: %d rows", n);
  static int sms = 0;
  if (!sms) CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  const int ng = K / 16;
  LmProgRowScratch rs{};
  for (int i = 0; i < n; i++) {
    rs.ub[i] = sc[i].ub;
    rs.lo_key[i] = sc[i].lo_key;
  }
  int warps, bps;
  lm_multi_config(warps, bps);
  const size_t smem = sizeof(float) * (lm_multi_base_floats(K) + static_cast<size_t>(n) * lm_multi_row_floats(K));
  const int grid = sms * bps;
#define G4_LMH_W(WW)                                                                     \
  if (warps == WW) {                                                                     \
    switch (n) {                                                                         \
      case 1: launch_lm_coarse_multi<1, WW>(grid, smem, W, rows, K, x, cap, rs, s); break; \
      case 2: launch_lm_coarse_multi<2, WW>(grid, smem, W, rows, K, x, cap, rs, s); break; \
      case 3: launch_lm_coarse_multi<3, WW>(grid, smem, W, rows, K, x, cap, rs, s); break; \
      default: launch_lm_coarse_multi<4, WW>(grid, smem, W, rows, K, x, cap, rs, s); break; \
    }                                                                                    \
  }
  G4_LMH_W(8) else G4_LMH_W(16) else G4_LMH_W(32) else ENGINE_CHECK(false, "G4_LMH_MULTI: warps 8/16/32");
#undef G4_LMH_W
  CUDA_CHECK_LAST();
  for (int i = 0; i < n; i++) {
    lm_prog_compact_kernel<<<(rows + 255) / 256, 256, 0, s>>>(sc[i].ub, rows, sc[i].lo_key, sc[i].cand, sc[i].count);
    CUDA_CHECK_LAST();
    lm_prog_exact_kernel<<<sms * 2, kQ6Warps * 32, sizeof(float) * (K + ng), s>>>(
        W, K, x + static_cast<size_t>(i) * K, cap, sc[i].cand, sc[i].count, keys + i);
    CUDA_CHECK_LAST();
    lm_prog_finalize_kernel<<<1, 1, 0, s>>>(keys + i, out + i, sc[i].lo_key, sc[i].count, sc[i].last_count);
    CUDA_CHECK_LAST();
  }
}

// ---------------------------------------------------------------- f32 GEMV (router)
__global__ void gemv_f32_kernel(const float* __restrict__ W, int rows, int K, const float* __restrict__ x,
                                float* __restrict__ y) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * kGemvWarps + warp;
  if (row >= rows) return;
  const float4* wr = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K);
  const float4* xv = reinterpret_cast<const float4*>(x);
  float acc = 0.0f;
  for (int i = lane; i < K / 4; i += 32) {
    float4 a = wr[i], b = xv[i];
    acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
  acc = warp_sum(acc);
  if (lane == 0) y[row] = acc;
}

void gemv_f32(const float* W, int rows, int K, const float* x, float* y, cudaStream_t s) {
  gemv_f32_kernel<<<(rows + kGemvWarps - 1) / kGemvWarps, kGemvWarps * 32, 0, s>>>(W, rows, K, x, y);
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- f32 GEMM (batched router)
// Block = 4 tokens staged in shared memory; each warp computes rows of W against all 4 tokens, so W is read once
// per 4 tokens (it stays in L2 across blocks).
constexpr int kF32Tok = 4;

__global__ void gemm_f32_kernel(const float* __restrict__ W, int N, int K, const float* __restrict__ A, int M,
                                float* __restrict__ C) {
  extern __shared__ float as[];  // [kF32Tok][K]
  const int m0 = blockIdx.x * kF32Tok;
  const int nt = min(kF32Tok, M - m0);
  for (int i = threadIdx.x; i < kF32Tok * K; i += blockDim.x) {
    int t = i / K;
    as[i] = t < nt ? A[static_cast<size_t>(m0 + t) * K + (i % K)] : 0.0f;
  }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  for (int n = warp; n < N; n += nw) {
    const float4* wr = reinterpret_cast<const float4*>(W + static_cast<size_t>(n) * K);
    float acc[kF32Tok] = {};
    for (int i = lane; i < K / 4; i += 32) {
      float4 w = wr[i];
#pragma unroll
      for (int t = 0; t < kF32Tok; t++) {
        float4 a = reinterpret_cast<const float4*>(as + t * K)[i];
        acc[t] += w.x * a.x + w.y * a.y + w.z * a.z + w.w * a.w;
      }
    }
#pragma unroll
    for (int t = 0; t < kF32Tok; t++) {
      float v = warp_sum(acc[t]);
      if (lane == 0 && t < nt) C[static_cast<size_t>(m0 + t) * N + n] = v;
    }
  }
}

// Tiled version for many tokens: block = 32 tokens x 128 outputs, K in tiles of 32 through shared memory, each of the
// 256 threads accumulates 4 tokens x 4 outputs in fp32 (fixed order over k: deterministic). W is read once per 32
// tokens instead of once per 4 (the 4-token kernel moved ~360 MB through L2 for a 1024-token router GEMM).
constexpr int kF32TM = 32, kF32TN = 128, kF32TK = 32;

__global__ void __launch_bounds__(256) gemm_f32_tiled_kernel(const float* __restrict__ W, int N, int K,
                                                             const float* __restrict__ A, int M,
                                                             float* __restrict__ C) {
  __shared__ float As[kF32TK][kF32TM + 4];  // [k][token]
  __shared__ float Ws[kF32TK][kF32TN + 4];  // [k][n]
  const int m0 = blockIdx.x * kF32TM, n0 = blockIdx.y * kF32TN;
  const int tid = threadIdx.x, tm = (tid >> 5) * 4, tn = (tid & 31) * 4;  // 8 x 32 threads: 4 tokens x 4 outputs
  float acc[4][4] = {}, comp[4][4] = {};  // Kahan-compensated sum over K tiles
  for (int k0 = 0; k0 < K; k0 += kF32TK) {
    // A tile: 32 tokens x 32 k (one float4 per thread), stored transposed
    {
      const int r = tid >> 3, c = (tid & 7) * 4;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (m0 + r < M && k0 + c < K) v = *reinterpret_cast<const float4*>(A + static_cast<size_t>(m0 + r) * K + k0 + c);
      As[c][r] = v.x; As[c + 1][r] = v.y; As[c + 2][r] = v.z; As[c + 3][r] = v.w;
    }
    // W tile: 128 outputs x 32 k (four float4 per thread), stored transposed
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int idx = tid + i * 256, r = idx >> 3, c = (idx & 7) * 4;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (n0 + r < N && k0 + c < K) v = *reinterpret_cast<const float4*>(W + static_cast<size_t>(n0 + r) * K + k0 + c);
      Ws[c][r] = v.x; Ws[c + 1][r] = v.y; Ws[c + 2][r] = v.z; Ws[c + 3][r] = v.w;
    }
    __syncthreads();
    // per 32-wide K tile: 2 interleaved 16-term FMA chains, added pairwise; across tiles: Kahan summation. Rounding
    // error stays at the level of the 4-token kernel's lane sums + warp tree (unit test: vs double precision).
    float part[2][4][4] = {};
#pragma unroll 4
    for (int k = 0; k < kF32TK; k += 2) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float4 a = *reinterpret_cast<const float4*>(&As[k + h][tm]);
        const float4 w = *reinterpret_cast<const float4*>(&Ws[k + h][tn]);
        const float av[4] = {a.x, a.y, a.z, a.w}, wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
          for (int j = 0; j < 4; j++) part[h][i][j] = fmaf(av[i], wv[j], part[h][i][j]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float y = (part[0][i][j] + part[1][i][j]) - comp[i][j];
        const float t = acc[i][j] + y;
        comp[i][j] = (t - acc[i][j]) - y;
        acc[i][j] = t;
      }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int m = m0 + tm + i;
    if (m >= M) continue;
#pragma unroll
    for (int j = 0; j < 4; j++)
      if (n0 + tn + j < N) C[static_cast<size_t>(m) * N + n0 + tn + j] = acc[i][j];
  }
}

void gemm_f32(const float* W, int N, int K, const float* A, int M, float* C, cudaStream_t s) {
  if (M <= 0) return;
  // Opt-in (G4_GEMM_F32_TILED=1): the tiled kernel is ~6x faster and slightly more accurate (8.6e-8 vs 1.1e-7 vs
  // double precision), but any change of the router's fp32 rounding flips near-tie expert choices of the golden
  // prompt (4 flips vs the numpy reference, 0 with the 4-token kernel), and it saves only ~1% of TTFT.
  static const bool tiled = [] {
    const char* e = std::getenv("G4_GEMM_F32_TILED");
    return e && *e == '1';
  }();
  if (tiled && M >= 16 && K % 4 == 0) {
    gemm_f32_tiled_kernel<<<dim3((M + kF32TM - 1) / kF32TM, (N + kF32TN - 1) / kF32TN), 256, 0, s>>>(W, N, K, A, M, C);
  } else {
    gemm_f32_kernel<<<(M + kF32Tok - 1) / kF32Tok, 256, sizeof(float) * kF32Tok * K, s>>>(W, N, K, A, M, C);
  }
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- embedding
__device__ __forceinline__ void embed_row(const Q6Planes& E, int K, size_t r, float scale, float* __restrict__ x) {
  const uint8_t* ql = E.ql + r * (K / 2);
  const uint8_t* qh = E.qh + r * (K / 4);
  const int8_t* sc = E.sc + r * (K / 16);
  const __half* d = reinterpret_cast<const __half*>(E.d) + r * (K / 256);
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    int q;
    if (E.split) {  // ql holds q >> 2 (4 bits), qh holds q & 3 (2 bits), same element positions as before
      q = 4 * ((ql[i >> 1] >> (4 * (i & 1))) & 0xF) + ((qh[i >> 2] >> (2 * (i & 3))) & 3);
    } else {
      q = ((ql[i >> 1] >> (4 * (i & 1))) & 0xF) | (((qh[i >> 2] >> (2 * (i & 3))) & 3) << 4);
    }
    x[i] = __half2float(d[i >> 8]) * static_cast<float>(sc[i >> 4]) * static_cast<float>(q - 32) * scale;
  }
}

__global__ void embed_q6s_kernel(Q6Planes E, int K, const int* __restrict__ toks, float scale, float* __restrict__ x) {
  embed_row(E, K, static_cast<size_t>(toks[blockIdx.x]), scale, x + static_cast<size_t>(blockIdx.x) * K);
}

void embed_q6s(const Q6Planes& E, int K, const int* tok, float scale, float* x, cudaStream_t s) {
  embed_q6s_kernel<<<1, 1024, 0, s>>>(E, K, tok, scale, x);
  CUDA_CHECK_LAST();
}

void embed_q6s_rows(const Q6Planes& E, int K, const int* toks, int rows, float scale, float* x, cudaStream_t s) {
  if (rows <= 0) return;
  embed_q6s_kernel<<<rows, 1024, 0, s>>>(E, K, toks, scale, x);
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- norms (one block per row)
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float extra, float eps,
                               float* __restrict__ y, int n, const int* __restrict__ rows_idx = nullptr) {
  __shared__ float red[32];
  x += static_cast<size_t>(rows_idx ? rows_idx[blockIdx.x] : blockIdx.x) * n;
  y += static_cast<size_t>(blockIdx.x) * n;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
  ss = block_sum(ss, red);
  float r = rsqrtf(ss / n + eps) * extra;
  for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * r * (w ? w[i] : 1.0f);
}

void rmsnorm(const float* x, const float* w, float extra_scale, float eps, float* y, int n, cudaStream_t s, int rows) {
  if (rows <= 0) return;
  rmsnorm_kernel<<<rows, 1024, 0, s>>>(x, w, extra_scale, eps, y, n);
  CUDA_CHECK_LAST();
}

void rmsnorm_gather(const float* x, const int* rows_idx, const float* w, float extra_scale, float eps, float* y, int n,
                    cudaStream_t s, int rows) {
  if (rows <= 0) return;
  rmsnorm_kernel<<<rows, 1024, 0, s>>>(x, w, extra_scale, eps, y, n, rows_idx);
  CUDA_CHECK_LAST();
}

__global__ void add_rows_scatter_kernel(float* __restrict__ dst, const int* __restrict__ rows_idx,
                                        const float* __restrict__ src, int n) {
  float* d = dst + static_cast<size_t>(rows_idx[blockIdx.x]) * n;
  const float* x = src + static_cast<size_t>(blockIdx.x) * n;
  for (int i = threadIdx.x; i < n; i += blockDim.x) d[i] += x[i];
}

void add_rows_scatter(float* dst, const int* rows_idx, const float* src, int n, cudaStream_t s, int rows) {
  if (rows <= 0) return;
  add_rows_scatter_kernel<<<rows, 256, 0, s>>>(dst, rows_idx, src, n);
  CUDA_CHECK_LAST();
}

__global__ void add_rmsnorm_kernel(float* __restrict__ resid, const float* __restrict__ x, const float* __restrict__ w,
                                   float eps, int n) {
  __shared__ float red[32];
  x += static_cast<size_t>(blockIdx.x) * n;
  resid += static_cast<size_t>(blockIdx.x) * n;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
  ss = block_sum(ss, red);
  float r = rsqrtf(ss / n + eps);
  for (int i = threadIdx.x; i < n; i += blockDim.x) resid[i] += x[i] * r * w[i];
}

void add_rmsnorm(float* resid, const float* x, const float* w, float eps, int n, cudaStream_t s, int rows) {
  if (rows <= 0) return;
  add_rmsnorm_kernel<<<rows, 1024, 0, s>>>(resid, x, w, eps, n);
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- elementwise
__global__ void gelu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = gelu_tanh(g[i]) * u[i];
}

void gelu_mul(const float* g, const float* u, float* y, int n, cudaStream_t s) {
  if (n <= 0) return;
  gelu_mul_kernel<<<(n + 255) / 256, 256, 0, s>>>(g, u, y, n);
  CUDA_CHECK_LAST();
}

__global__ void gelu_mul_split_kernel(const float* __restrict__ gu, int F, int rows, float* __restrict__ y) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(rows) * F) return;
  size_t r = i / F, c = i % F;
  y[i] = gelu_tanh(gu[r * 2 * F + c]) * gu[r * 2 * F + F + c];
}

void gelu_mul_split(const float* gu, int F, int rows, float* y, cudaStream_t s) {
  if (rows <= 0) return;
  size_t n = static_cast<size_t>(rows) * F;
  gelu_mul_split_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(gu, F, rows, y);
  CUDA_CHECK_LAST();
}

}  // namespace engine::cuda
