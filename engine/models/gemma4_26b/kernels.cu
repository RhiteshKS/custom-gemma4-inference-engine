#include <cuda_fp8.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/common.cuh"
#include "engine/models/gemma4_26b/config.h"
#include "engine/models/gemma4_26b/kernels.h"

using engine::cuda::block_max;
using engine::cuda::block_sum;

namespace g4 {

// ---------------------------------------------------------------- KV cache rows
// One row = one (slot, kv head): fp16 -> D halves; fp8 -> D e4m3 bytes (value / scale) + fp32 scale (= row amax / 448)
// at byte D, padded to a 16-byte stride. Row (slot, h) starts at (slot * n_kv + h) * kv_row_bytes(D).
static bool g_kv_fp8 = false;
static int g_global_kv = 0;
void set_kv_fp8(bool on) {
  ENGINE_CHECK(!(on && g_global_kv), "fp8 KV is only implemented for separate global K/V (global KV mode 0)");
  g_kv_fp8 = on;
}
void set_global_kv_mode(int mode) {
  ENGINE_CHECK(mode >= 0 && mode <= 2, "global KV mode %d (0 = K+V, 1 = V + rotated K, 2 = V only)", mode);
  ENGINE_CHECK(!(mode && g_kv_fp8), "global KV modes 1/2 need the fp16 KV cache");
  g_global_kv = mode;
}
int global_kv_mode() { return g_global_kv; }
// Global layers: dims [0, kRot) and [D/2, D/2 + kRot) are rotated (rotate-half pairs (i, i + D/2), i < kRot); the rest
// of K equals V * k_norm exactly (same RMS normalisation of the shared projection, V without weight, K with).
constexpr int kRot = kGlobalRotPairs;
bool kv_fp8() { return g_kv_fp8; }
__host__ __device__ constexpr size_t kv_row_bytes_t(int D, bool f8) { return f8 ? size_t(D) + 16 : size_t(D) * 2; }
size_t kv_row_bytes(int D) { return kv_row_bytes_t(D, g_kv_fp8); }
size_t global_k_row_bytes() {
  return g_global_kv == 0 ? kv_row_bytes(kGlobalHeadDim) : g_global_kv == 1 ? sizeof(__half) * 2 * kRot : 0;
}
__host__ __device__ constexpr bool is_rot_dim(int d) {
  return d < kRot || (d >= kGlobalHeadDim / 2 && d < kGlobalHeadDim / 2 + kRot);
}
__host__ __device__ constexpr int rot_index(int d) { return d < kRot ? d : kRot + d - kGlobalHeadDim / 2; }

// sin / cos of x = float(p) * inv_freq (the exact fp32 angle the K write uses) for |x| < ~1e5: Cody-Waite reduction
// by 2*pi (hi part has 8 significant bits, so k * hi is exact for k < 2^16) and the SFU on [-pi, pi]. Absolute error
// ~1e-6, ~10 instructions instead of sincosf's polynomial + slow-path branch.
__device__ __forceinline__ void rope_sincos(float x, float* s, float* c) {
  const float k = rintf(x * 0.15915494309189535f);
  float r = fmaf(-k, 6.28125f, x);
  r = fmaf(-k, 1.9353071795864769e-3f, r);
  __sincosf(r, s, c);
}

__device__ __forceinline__ float f8_to_f32(uint8_t x) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(x, __NV_E4M3)));
}
template <bool F8>
__device__ __forceinline__ float kv_at(const uint8_t* row, int d) {  // unscaled element
  if constexpr (F8) return f8_to_f32(row[d]);
  else return __half2float(reinterpret_cast<const __half*>(row)[d]);
}
template <bool F8>
__device__ __forceinline__ float kv_scale(const uint8_t* row, int D) {
  if constexpr (F8) return *reinterpret_cast<const float*>(row + D);
  else return 1.0f;
}
// 8 consecutive elements c8..c8+7 as fp16 (scale applied), 16 bytes
template <bool F8>
__device__ __forceinline__ uint4 kv_load8_h(const uint8_t* row, int c8, int D) {
  if constexpr (!F8) {
    return *reinterpret_cast<const uint4*>(row + 2 * c8);
  } else {
    const uint2 raw = *reinterpret_cast<const uint2*>(row + c8);
    const float s = *reinterpret_cast<const float*>(row + D);
    uint4 out;
    uint32_t* o = &out.x;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t w = i < 2 ? raw.x : raw.y;
      const auto pair = static_cast<__nv_fp8x2_storage_t>((w >> (16 * (i & 1))) & 0xffffu);
      const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3)));
      __half2 h = __floats2half2_rn(f.x * s, f.y * s);
      o[i] = *reinterpret_cast<uint32_t*>(&h);
    }
    return out;
  }
}

void kv_encode_host(const float* src, size_t rows, int D, uint8_t* dst) {
  const size_t rb = kv_row_bytes(D);
  for (size_t r = 0; r < rows; r++) {
    const float* x = src + r * D;
    uint8_t* row = dst + r * rb;
    if (!g_kv_fp8) {
      for (int d = 0; d < D; d++) reinterpret_cast<__half*>(row)[d] = __float2half_rn(x[d]);
      continue;
    }
    float amax = 0.0f;
    for (int d = 0; d < D; d++) amax = std::fmax(amax, std::fabs(x[d]));
    const float sc = amax > 0.0f ? amax / 448.0f : 1.0f, inv = 1.0f / sc;
    for (int d = 0; d < D; d++) row[d] = __nv_cvt_float_to_fp8(x[d] * inv, __NV_SATFINITE, __NV_E4M3);
    std::memcpy(row + D, &sc, 4);
  }
}

void kv_decode_host(const uint8_t* src, size_t rows, int D, float* dst) {
  const size_t rb = kv_row_bytes(D);
  for (size_t r = 0; r < rows; r++) {
    const uint8_t* row = src + r * rb;
    if (!g_kv_fp8) {
      for (int d = 0; d < D; d++) dst[r * D + d] = __half2float(reinterpret_cast<const __half*>(row)[d]);
      continue;
    }
    float sc;
    std::memcpy(&sc, row + D, 4);
    for (int d = 0; d < D; d++)
      dst[r * D + d] = __half2float(__half(__nv_cvt_fp8_to_halfraw(row[d], __NV_E4M3))) * sc;
  }
}

// grid: (kHeads + 2*n_kv, T), blockDim = D/2; each thread owns the rope pair (i, i+D/2). Token t is at position
// *pos_p + t; q/k/v inputs are [T][heads][D] (k and v may alias for global layers).
template <bool F8>
__global__ void qkv_norm_rope_kernel(const float* __restrict__ q_in, const float* __restrict__ k_in,
                                     const float* __restrict__ v_in, const float* __restrict__ q_norm,
                                     const float* __restrict__ k_norm, const float* __restrict__ inv_freq,
                                     const int* __restrict__ pos_p, int D, int n_kv, float* __restrict__ q_out,
                                     uint8_t* __restrict__ k_cache, uint8_t* __restrict__ v_cache, int slot_mod,
                                     int kmode) {
  __shared__ float red[32];
  const size_t RB = kv_row_bytes_t(D, F8);
  // global KV mode 1: the K cache keeps only the rotated dims (row of 2*kRot halves); mode 2: no K cache at all
  if (kmode == 2 && blockIdx.x >= kHeads && blockIdx.x < kHeads + n_kv) return;
  const int half = D / 2, i = threadIdx.x;
  const int t = blockIdx.y;
  const int pos = *pos_p + t;
  const int slot = slot_mod ? pos % slot_mod : pos;
  q_in += static_cast<size_t>(t) * kHeads * D;
  q_out += static_cast<size_t>(t) * kHeads * D;
  k_in += static_cast<size_t>(t) * n_kv * D;
  v_in += static_cast<size_t>(t) * n_kv * D;
  int h = blockIdx.x;
  const float* src;
  const float* w = nullptr;
  float* dst = nullptr;     // Q (fp32)
  uint8_t* row = nullptr;   // K / V cache row
  bool rope = true;
  if (h < kHeads) {
    src = q_in + h * D; w = q_norm; dst = q_out + h * D;
  } else if (h < kHeads + n_kv) {
    h -= kHeads;
    src = k_in + h * D; w = k_norm;
    row = k_cache + (static_cast<size_t>(slot) * n_kv + h) * (kmode == 1 ? sizeof(__half) * 2 * kRot : RB);
  } else {
    h -= kHeads + n_kv;
    src = v_in + h * D; row = v_cache + (static_cast<size_t>(slot) * n_kv + h) * RB; rope = false;
  }
  float a = src[i], b = src[i + half];
  float ss = block_sum(a * a + b * b, red);
  float r = rsqrtf(ss / D + kEps);
  a *= r * (w ? w[i] : 1.0f);
  b *= r * (w ? w[i + half] : 1.0f);
  if (rope) {
    float ang = static_cast<float>(pos) * inv_freq[i];
    float sn, cs;
    sincosf(ang, &sn, &cs);
    float a2 = a * cs - b * sn;
    float b2 = b * cs + a * sn;
    a = a2; b = b2;
  }
  if (dst) {
    dst[i] = a;
    dst[i + half] = b;
  } else if constexpr (F8) {  // block-uniform branch: the whole block owns this K/V row
    const float amax = block_max(fmaxf(fabsf(a), fabsf(b)), red);
    const float sc = amax > 0.0f ? amax / 448.0f : 1.0f, inv = 1.0f / sc;
    row[i] = __nv_cvt_float_to_fp8(a * inv, __NV_SATFINITE, __NV_E4M3);
    row[i + half] = __nv_cvt_float_to_fp8(b * inv, __NV_SATFINITE, __NV_E4M3);
    if (i == 0) *reinterpret_cast<float*>(row + D) = sc;
  } else if (kmode == 1 && w) {  // K row of a global layer, mode 1: rotated pairs only
    if (i < kRot) {
      reinterpret_cast<__half*>(row)[i] = __float2half_rn(a);
      reinterpret_cast<__half*>(row)[kRot + i] = __float2half_rn(b);
    }
  } else {
    reinterpret_cast<__half*>(row)[i] = __float2half_rn(a);
    reinterpret_cast<__half*>(row)[i + half] = __float2half_rn(b);
  }
}

void qkv_norm_rope(const float* q_in, const float* k_in, const float* v_in, const float* q_norm, const float* k_norm,
                   const float* inv_freq, const int* pos, int D, int n_kv, float* q_out, uint8_t* k_cache,
                   uint8_t* v_cache, int slot_mod, cudaStream_t s, int T) {
  if (T <= 0) return;
  auto kern = g_kv_fp8 ? qkv_norm_rope_kernel<true> : qkv_norm_rope_kernel<false>;
  const int kmode = (slot_mod == 0 && D == kGlobalHeadDim) ? g_global_kv : 0;
  kern<<<dim3(kHeads + 2 * n_kv, T), D / 2, 0, s>>>(q_in, k_in, v_in, q_norm, k_norm, inv_freq, pos, D, n_kv, q_out,
                                                    k_cache, v_cache, slot_mod, kmode);
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- prefill attention (tiled, CUDA cores)
// grid (n_kv, ceil(T/BQ)): a block owns BQ query tokens x the G query heads of one KV head (R = G*BQ rows) and
// sweeps the visible key range in tiles of BKV positions staged in shared memory, with an online softmax.
// Lane j%BKV scores key j of the tile; with BKV < 32 the head dimension is split over 32/BKV lane groups.
template <int D, int G, int BQ, int BKV, int NW, bool F8>
__global__ void __launch_bounds__(NW * 32) attn_prefill_kernel(const float* __restrict__ q,
                                                               const uint8_t* __restrict__ kc,
                                                               const uint8_t* __restrict__ vc,
                                                               const int* __restrict__ p0_p, int T, int n_kv,
                                                               int window, int ring, float* __restrict__ out) {
  constexpr int R = G * BQ, RW = R / NW, P = 32 / BKV, DP = D / P, C = D / 32;
  static_assert(R % NW == 0 && 32 % BKV == 0, "bad tiling");
  extern __shared__ float sm[];
  float* Qs = sm;                       // [R][D]
  float* Ks = Qs + R * D;               // [BKV][D+1]
  float* Vs = Ks + BKV * (D + 1);       // [BKV][D]
  const int kvh = blockIdx.x, t0 = blockIdx.y * BQ;
  const int p0 = *p0_p;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  // rows: r = tq * G + g  ->  token t0 + tq, head kvh*G + g
  for (int i = threadIdx.x; i < R * D; i += blockDim.x) {
    int r = i / D, d = i % D, tq = r / G, g = r % G;
    int t = min(t0 + tq, T - 1);
    Qs[i] = q[(static_cast<size_t>(t) * kHeads + kvh * G + g) * D + d];
  }
  const int qp_lo = p0 + t0, qp_hi = p0 + min(T, t0 + BQ) - 1;
  const int key_lo = window ? max(0, qp_lo - window + 1) : 0;

  float m[RW], l[RW], o[RW][C];
  int qp[RW];
#pragma unroll
  for (int rr = 0; rr < RW; rr++) {
    int r = warp * RW + rr;
    qp[rr] = p0 + t0 + r / G;
    m[rr] = -INFINITY;
    l[rr] = 0.0f;
#pragma unroll
    for (int c = 0; c < C; c++) o[rr][c] = 0.0f;
  }
  const int j = lane % BKV, part = lane / BKV;

  for (int kb = key_lo; kb <= qp_hi; kb += BKV) {
    __syncthreads();  // previous tile fully consumed (and Qs written on the first pass)
    for (int i = threadIdx.x; i < BKV * D; i += blockDim.x) {
      int jj = i / D, d = i % D, p = kb + jj;
      float kv = 0.0f, vv = 0.0f;
      if (p <= qp_hi) {
        int slot = ring ? p % ring : p;
        const size_t off = (static_cast<size_t>(slot) * n_kv + kvh) * kv_row_bytes_t(D, F8);
        kv = kv_at<F8>(kc + off, d) * kv_scale<F8>(kc + off, D);
        vv = kv_at<F8>(vc + off, d) * kv_scale<F8>(vc + off, D);
      }
      Ks[jj * (D + 1) + d] = kv;
      Vs[jj * D + d] = vv;
    }
    __syncthreads();
    // scores for this lane's key j against the warp's RW rows
    float s[RW];
#pragma unroll
    for (int rr = 0; rr < RW; rr++) s[rr] = 0.0f;
    const float* krow = Ks + j * (D + 1) + part * DP;
    for (int d = 0; d < DP; d++) {
      float kv = krow[d];
#pragma unroll
      for (int rr = 0; rr < RW; rr++) s[rr] += Qs[(warp * RW + rr) * D + part * DP + d] * kv;
    }
#pragma unroll
    for (int rr = 0; rr < RW; rr++) {
#pragma unroll
      for (int off = BKV; off < 32; off <<= 1) s[rr] += __shfl_xor_sync(0xffffffffu, s[rr], off);
      const int p = kb + j;
      const bool ok = p <= qp[rr] && (!window || qp[rr] - p < window);
      float sv = ok ? s[rr] : -INFINITY;
      float mt = engine::cuda::warp_max(sv);
      float mn = fmaxf(m[rr], mt);
      if (mn == -INFINITY) continue;  // nothing visible yet for this row (warp-uniform)
      float corr = __expf(m[rr] - mn);
      float pj = ok ? __expf(sv - mn) : 0.0f;
      float ps = engine::cuda::warp_sum(part == 0 ? pj : 0.0f);
      l[rr] = l[rr] * corr + ps;
      m[rr] = mn;
#pragma unroll
      for (int c = 0; c < C; c++) o[rr][c] *= corr;
      for (int jj = 0; jj < BKV; jj++) {
        float pk = __shfl_sync(0xffffffffu, pj, jj);
        if (pk == 0.0f) continue;
        const float* vrow = Vs + jj * D + lane;
#pragma unroll
        for (int c = 0; c < C; c++) o[rr][c] += pk * vrow[32 * c];
      }
    }
  }
#pragma unroll
  for (int rr = 0; rr < RW; rr++) {
    int r = warp * RW + rr, tq = r / G, g = r % G, t = t0 + tq;
    if (t >= T) continue;
    float inv = 1.0f / l[rr];
    float* dst = out + (static_cast<size_t>(t) * kHeads + kvh * G + g) * D;
#pragma unroll
    for (int c = 0; c < C; c++) dst[lane + 32 * c] = o[rr][c] * inv;
  }
}

// ---------------------------------------------------------------- prefill attention on tensor cores
// FlashAttention-2 style with mma.sync m16n8k16 (fp16 in, fp32 accumulate). A block owns ROWS query rows
// (row = token * G + group head) of one KV head. Warp w handles row group w % RG (16 rows) and, for DS = 2,
// output half w / RG of the head dimension (keeps O within registers). Both warps of such a pair need the same S:
// XS = false: each computes all of S = Q K^T; XS = true: each computes the partial S over its half of the head
// dimension and the pair exchanges partials through shared memory (half the QK^T mma / ldmatrix work).
// Q is staged once as fp16; K/V tiles of BK positions are copied from the fp16 cache (ring slots resolved per row).
namespace tc {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const __half* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const __half* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
// named barrier over `threads` threads (id 0 is __syncthreads)
__device__ __forceinline__ void bar_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
// 16-byte global -> shared async copy; !pred zero-fills (no bytes read)
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(smem)), "l"(gmem), "r"(pred ? 16 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

}  // namespace tc

// dynamic shared memory of attn_prefill_tc_kernel: Q tile, K tile, V tile (+ the S exchange buffer when XS)
__host__ __device__ constexpr size_t prefill_tc_smem(int D, int rows, int bk, int km = 0, bool xs = false) {
  return sizeof(__half) * ((rows + bk) * (D + 8) + bk * (km ? 2 * kRot + 8 : D + 8)) +
         (xs ? sizeof(float) * (rows / 16) * 2 * 32 * (bk / 8) * 4 : 0);
}
constexpr size_t kMaxSmemOptin = 101376;  // sm_120: 99 KB of dynamic shared memory per block (opt-in)

// KM: global KV mode (0 = K and V stored; 1 = V + rotated K dims; 2 = V only, K rebuilt from V in shared memory).
// kw = the layer's k_norm weight, ifreq = global inv_freq (both only read for KM != 0).
template <int D, int G, int ROWS, int BK, int DS, bool F8, int KM, bool XS = false>
__global__ void __launch_bounds__((ROWS / 16) * DS * 32)
    attn_prefill_tc_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                           const int* __restrict__ p0_p, int T, int n_kv, int window, int ring,
                           float* __restrict__ out, const float* __restrict__ kw, const float* __restrict__ ifreq) {
  static_assert(KM == 0 || (D == kGlobalHeadDim && !F8), "K=V modes are for fp16 global layers");
  // XS with K=V: each half of the head dimension starts with its kRot rotated dims, so is_rot_dim(half * D/2 + kk) ==
  // is_rot_dim(kk) and the K source of every 16-dim step stays compile-time
  static_assert(!XS || (DS == 2 && D == kGlobalHeadDim), "shared S is for the global layers' warp pairs");
  constexpr int RG = ROWS / 16, SD = D + 8;  // smem row stride (halves): ldmatrix conflict-free
  constexpr int DO = D / DS;                               // output dims per warp
  constexpr int NT_S = BK / 8, NT_O = DO / 8;               // n8 tiles of S and of O
  static_assert(BK % 16 == 0 && D % 16 == 0 && DO % 16 == 0, "tiling");
  extern __shared__ __align__(16) __half smh[];
  __half* Qs = smh;              // [ROWS][SD]
  // K tile: full rows (KM == 0) or only the 2*kRot rotated columns (KM != 0: the rest of K is read from the V tile)
  constexpr int SDK = KM ? 2 * kRot + 8 : SD;
  __half* Ks = Qs + ROWS * SD;   // [BK][SDK]
  __half* Vs = Ks + BK * SDK;    // [BK][SD]
  // XS: per warp, the lane-ordered partial S fragments [32 lanes][NT_S * 4] (16-byte aligned: every tile above is)
  float* Xs = reinterpret_cast<float*>(Vs + BK * SD);
  const int kvh = blockIdx.x, tok0 = blockIdx.y * (ROWS / G);
  const int p0 = *p0_p;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rg = warp % RG, dh = warp / RG;

  // ---- stage Q (fp32 -> fp16) ----
  for (int i = threadIdx.x; i < ROWS * (D / 2); i += blockDim.x) {
    const int r = i / (D / 2), d2 = (i % (D / 2)) * 2;
    const int t = min(tok0 + r / G, T - 1), g = r % G;
    float2 v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * kHeads + kvh * G + g) * D + d2);
    if constexpr (KM != 0) {  // K = V * k_norm on unrotated dims: fold k_norm into Q, read those K dims from Vs
      if (!is_rot_dim(d2)) {
        v.x *= kw[d2];
        v.y *= kw[d2 + 1];
      }
    }
    *reinterpret_cast<__half2*>(Qs + r * SD + d2) = __floats2half2_rn(v.x, v.y);
  }
  // rows of this thread inside its 16-row group: lane/4 and lane/4 + 8
  int qp[2];
#pragma unroll
  for (int h = 0; h < 2; h++) qp[h] = p0 + tok0 + (rg * 16 + (lane >> 2) + 8 * h) / G;
  const int qp_lo = p0 + tok0, qp_hi = p0 + min(T, tok0 + ROWS / G) - 1;
  const int key_lo = window ? max(0, qp_lo - window + 1) : 0;

  float o[NT_O][4];
#pragma unroll
  for (int j = 0; j < NT_O; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};

  for (int kb = key_lo; kb <= qp_hi; kb += BK) {
    __syncthreads();
    // ---- K/V tile: 8 elements per chunk from the cache as fp16 (zero beyond qp_hi) ----
    for (int i = threadIdx.x; i < BK * (D / 8); i += blockDim.x) {
      const int j = i / (D / 8), c8 = (i % (D / 8)) * 8, p = kb + j;
      uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
      if (p <= qp_hi) {
        const size_t row = static_cast<size_t>(ring ? p % ring : p) * n_kv + kvh;
        vv = kv_load8_h<F8>(vc + row * kv_row_bytes_t(D, F8), c8, D);
        if constexpr (KM == 0) kv = kv_load8_h<F8>(kc + row * kv_row_bytes_t(D, F8), c8, D);
      }
      if constexpr (KM == 0) *reinterpret_cast<uint4*>(Ks + j * SDK + c8) = kv;
      *reinterpret_cast<uint4*>(Vs + j * SD + c8) = vv;
    }
    // KM == 2: rebuilding the rotated K in a separate pass spreads the sincos over all threads; folding it into the
    // load loop above (1 thread in 8 doing it) measured 38% slower at 64K.
    if constexpr (KM == 1) {  // stored rotated K: 2*kRot halves per row, copied as is (rot_index order)
      for (int i = threadIdx.x; i < BK * (2 * kRot / 8); i += blockDim.x) {
        const int j = i / (2 * kRot / 8), r8 = (i % (2 * kRot / 8)) * 8, p = kb + j;
        uint4 kv = make_uint4(0, 0, 0, 0);
        if (p <= qp_hi)
          kv = *reinterpret_cast<const uint4*>(kc + (static_cast<size_t>(p) * n_kv + kvh) * (sizeof(__half) * 2 * kRot) +
                                               sizeof(__half) * r8);
        *reinterpret_cast<uint4*>(Ks + j * SDK + r8) = kv;
      }
    }
    if constexpr (KM == 2) {  // rotated K pairs (r, r + D/2) = rope(V * k_norm, p)
      __syncthreads();
      for (int i = threadIdx.x; i < BK * kRot; i += blockDim.x) {
        const int j = i / kRot, r = i % kRot, p = kb + j;
        float k1 = 0.0f, k2 = 0.0f;
        if (p <= qp_hi) {
          const float x = __half2float(Vs[j * SD + r]) * kw[r];
          const float y = __half2float(Vs[j * SD + r + D / 2]) * kw[r + D / 2];
          float sn, cs;
          rope_sincos(static_cast<float>(p) * ifreq[r], &sn, &cs);
          k1 = x * cs - y * sn;
          k2 = y * cs + x * sn;
        }
        Ks[j * SDK + r] = __float2half_rn(k1);
        Ks[j * SDK + kRot + r] = __float2half_rn(k2);
      }
    }
    __syncthreads();
    // ---- S = Q K^T for this warp's 16 rows x BK keys ----
    float sc[NT_S][4];
#pragma unroll
    for (int j = 0; j < NT_S; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
    // XS: this warp's half of the head dimension only (dims [dh * KD, dh * KD + KD))
    constexpr int KD = XS ? D / DS : D;
    const int kbase = XS ? dh * KD : 0;
    // K=V modes: fully unrolled so the K source (V tile / rotated-K tile) of every 16-dim step is compile-time
#pragma unroll((KM || XS) ? KD / 16 : 4)
    for (int kk = 0; kk < KD; kk += 16) {
      const int k0 = kbase + kk;
      uint32_t a[4];
      tc::ldsm_x4(a, Qs + (rg * 16 + (lane & 15)) * SD + k0 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < NT_S / 2; np++) {
        uint32_t b[4];
        // K = V on unrotated dims for KM != 0 (k_norm folded into Q)
        const bool from_v = KM != 0 && !is_rot_dim(XS ? kk : k0);
        const __half* kt = from_v ? Vs : Ks;
        const int kst = (KM == 0 || from_v) ? SD : SDK, kcol = (KM == 0 || from_v) ? k0 : rot_index(k0);
        tc::ldsm_x4(b, kt + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * kst + kcol + ((lane >> 3) & 1) * 8);
        tc::mma(sc[2 * np], a, b[0], b[1]);
        tc::mma(sc[2 * np + 1], a, b[2], b[3]);
      }
    }
    if constexpr (XS) {  // S = partial(own half) + partial(partner's half); fp32 add commutes, so both warps of the pair
                         // hold bitwise-identical S (same max / sum / P)
      float4* mine = reinterpret_cast<float4*>(Xs + (warp * 32 + lane) * (NT_S * 4));
      const float4* other = reinterpret_cast<const float4*>(Xs + (((1 - dh) * RG + rg) * 32 + lane) * (NT_S * 4));
#pragma unroll
      for (int j = 0; j < NT_S; j++) mine[j] = make_float4(sc[j][0], sc[j][1], sc[j][2], sc[j][3]);
      tc::bar_sync(1 + rg, 64);  // the pair only; the buffer is rewritten after the next tile's __syncthreads
#pragma unroll
      for (int j = 0; j < NT_S; j++) {
        const float4 v = other[j];
        sc[j][0] += v.x;
        sc[j][1] += v.y;
        sc[j][2] += v.z;
        sc[j][3] += v.w;
      }
    }
    // ---- mask + online softmax (rows lane/4 and lane/4+8; this thread holds 2 columns per n8 tile) ----
    float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int j = 0; j < NT_S; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int h = e >> 1, p = kb + j * 8 + (lane & 3) * 2 + (e & 1);
        const bool ok = p <= qp[h] && (!window || qp[h] - p < window);
        sc[j][e] = ok ? sc[j][e] : -INFINITY;  // attention scale is 1.0 for Gemma-4
        mt[h] = fmaxf(mt[h], sc[j][e]);
      }
    float corr[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      mt[h] = fmaxf(mt[h], __shfl_xor_sync(0xffffffffu, mt[h], 1));
      mt[h] = fmaxf(mt[h], __shfl_xor_sync(0xffffffffu, mt[h], 2));
      const float mn = fmaxf(m[h], mt[h]);
      corr[h] = mn == -INFINITY ? 1.0f : __expf(m[h] - mn);
      m[h] = mn;
    }
    float ls[2] = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < NT_S; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int h = e >> 1;
        const float pv = m[h] == -INFINITY ? 0.0f : __expf(sc[j][e] - m[h]);
        sc[j][e] = pv;
        ls[h] += pv;
      }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      ls[h] += __shfl_xor_sync(0xffffffffu, ls[h], 1);
      ls[h] += __shfl_xor_sync(0xffffffffu, ls[h], 2);
      l[h] = l[h] * corr[h] + ls[h];
    }
#pragma unroll
    for (int j = 0; j < NT_O; j++) {
      o[j][0] *= corr[0]; o[j][1] *= corr[0];
      o[j][2] *= corr[1]; o[j][3] *= corr[1];
    }
    // ---- O += P V: P (fp16) straight from the S accumulators as A fragments ----
#pragma unroll
    for (int kk = 0; kk < BK / 16; kk++) {
      uint32_t a[4];
      a[0] = tc::pack_h2(sc[2 * kk][0], sc[2 * kk][1]);
      a[1] = tc::pack_h2(sc[2 * kk][2], sc[2 * kk][3]);
      a[2] = tc::pack_h2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
      a[3] = tc::pack_h2(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
#pragma unroll
      for (int np = 0; np < NT_O / 2; np++) {
        uint32_t b[4];
        const int d0 = dh * DO + np * 16;
        tc::ldsm_x4_t(b, Vs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * SD + d0 + (lane >> 4) * 8);
        tc::mma(o[2 * np], a, b[0], b[1]);
        tc::mma(o[2 * np + 1], a, b[2], b[3]);
      }
    }
  }
  // ---- write O / l ----
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int r = rg * 16 + (lane >> 2) + 8 * h, t = tok0 + r / G, g = r % G;
    if (t >= T) continue;
    const float inv = 1.0f / l[h];
    float* dst = out + (static_cast<size_t>(t) * kHeads + kvh * G + g) * D + dh * DO;
#pragma unroll
    for (int j = 0; j < NT_O; j++) {
      const int c = j * 8 + (lane & 3) * 2;
      *reinterpret_cast<float2*>(dst + c) = make_float2(o[j][2 * h] * inv, o[j][2 * h + 1] * inv);
    }
  }
}

// ---------------------------------------------------------------- global prefill attention, pipelined
// Global layers (D = 512, G = 8, fp16 cache), shared S. With shared S a warp only needs the Q fragments of its 16
// rows x its 256-dim half (64 registers), so Q lives in registers and shared memory holds STAGES K/V tiles of 16
// keys, filled with cp.async while earlier tiles are computed (the plain kernel loads, waits, then computes).
// Per tile: wait for tile i, one barrier (also frees tile i-1's stage), issue tile i+STAGES-1, [KM 2: rebuild the
// rotated K of tile i + barrier], partial S, pair exchange, online softmax, P V.
namespace gpf {
constexpr int D = kGlobalHeadDim, G = kHeads / kGlobalKvHeads, BK = 16, H = D / 2, SD = D + 8;
__host__ __device__ constexpr int sdk(int km) { return km ? 2 * kRot + 8 : SD; }
__host__ __device__ constexpr int stage_halves(int km) { return BK * SD + BK * sdk(km); }  // V tile, then K tile
__host__ __device__ constexpr int pipe_halves(int rows, int km, int stages) {  // Q staging area aliases the stages
  return rows * SD > stages * stage_halves(km) ? rows * SD : stages * stage_halves(km);
}
__host__ __device__ constexpr size_t pipe_smem(int rows, int km, int stages) {
  return sizeof(__half) * pipe_halves(rows, km, stages) + sizeof(float) * (rows / 16) * 2 * 32 * (BK / 8) * 4;
}
template <int KM, int ROWS, int STAGES>
constexpr bool pipe_fits() {
  return STAGES >= 2 && pipe_smem(ROWS, KM, STAGES) <= kMaxSmemOptin;
}
}  // namespace gpf

template <int ROWS, int KM, int STAGES>
__global__ void __launch_bounds__((ROWS / 16) * 2 * 32, 1)
    attn_prefill_global_pipe_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kc,
                                    const uint8_t* __restrict__ vc, const int* __restrict__ p0_p, int T, int n_kv,
                                    float* __restrict__ out, const float* __restrict__ kw,
                                    const float* __restrict__ ifreq) {
  using namespace gpf;
  constexpr int RG = ROWS / 16, SDK = sdk(KM), STAGE = stage_halves(KM);
  constexpr int NT_S = BK / 8, NT_O = H / 8, KS = H / 16;
  extern __shared__ __align__(16) __half smh[];
  float* Xs = reinterpret_cast<float*>(smh + pipe_halves(ROWS, KM, STAGES));
  const int kvh = blockIdx.x, tok0 = blockIdx.y * (ROWS / G);
  const int p0 = *p0_p;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rg = warp % RG, dh = warp / RG;

  // ---- Q: stage fp16 in shared memory (k_norm folded into the unrotated dims), then this warp's fragments ----
  for (int i = threadIdx.x; i < ROWS * (D / 2); i += blockDim.x) {
    const int r = i / (D / 2), d2 = (i % (D / 2)) * 2;
    const int t = min(tok0 + r / G, T - 1), g = r % G;
    float2 v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * kHeads + kvh * G + g) * D + d2);
    if constexpr (KM != 0) {
      if (!is_rot_dim(d2)) {
        v.x *= kw[d2];
        v.y *= kw[d2 + 1];
      }
    }
    *reinterpret_cast<__half2*>(smh + r * SD + d2) = __floats2half2_rn(v.x, v.y);
  }
  __syncthreads();
  uint32_t qa[KS][4];
#pragma unroll
  for (int kk = 0; kk < KS; kk++) tc::ldsm_x4(qa[kk], smh + (rg * 16 + (lane & 15)) * SD + dh * H + kk * 16 + (lane >> 4) * 8);
  __syncthreads();  // the staging area becomes the K/V stages

  int qp[2];
#pragma unroll
  for (int h = 0; h < 2; h++) qp[h] = p0 + tok0 + (rg * 16 + (lane >> 2) + 8 * h) / G;
  const int qp_hi = p0 + min(T, tok0 + ROWS / G) - 1;
  const int n_tiles = qp_hi / BK + 1;

  auto load_tile = [&](int i) {
    if (i < n_tiles) {
      __half* Vs = smh + (i % STAGES) * STAGE;
      __half* Ks = Vs + BK * SD;
      const int kb = i * BK;
      for (int c = threadIdx.x; c < BK * (D / 8); c += blockDim.x) {
        const int j = c / (D / 8), c8 = (c % (D / 8)) * 8, p = kb + j;
        const bool ok = p <= qp_hi;
        const size_t row = static_cast<size_t>(ok ? p : qp_hi) * n_kv + kvh;
        tc::cp_async16(Vs + j * SD + c8, vc + (row * D + c8) * sizeof(__half), ok);
        if constexpr (KM == 0) tc::cp_async16(Ks + j * SDK + c8, kc + (row * D + c8) * sizeof(__half), ok);
      }
      if constexpr (KM == 1) {
        for (int c = threadIdx.x; c < BK * (2 * kRot / 8); c += blockDim.x) {
          const int j = c / (2 * kRot / 8), r8 = (c % (2 * kRot / 8)) * 8, p = kb + j;
          const bool ok = p <= qp_hi;
          const size_t row = static_cast<size_t>(ok ? p : qp_hi) * n_kv + kvh;
          tc::cp_async16(Ks + j * SDK + r8, kc + (row * 2 * kRot + r8) * sizeof(__half), ok);
        }
      }
    }
    tc::cp_async_commit();  // always (empty groups keep the wait count uniform)
  };
#pragma unroll
  for (int i = 0; i < STAGES - 1; i++) load_tile(i);
  // KM 2: rotated K pairs (r, r + H) = rope(V * k_norm, p) of tile i into its stage's K area. The block size is a
  // multiple of kRot, so every thread always rebuilds the same pair r (its k_norm / inv_freq stay in registers).
  static_assert(((ROWS / 16) * 2 * 32) % kRot == 0, "rebuild mapping");
  constexpr int JSTEP = (ROWS / 16) * 2 * 32 / kRot;
  const int rr = threadIdx.x % kRot, rj0 = threadIdx.x / kRot;
  float rw1 = 0.0f, rw2 = 0.0f, rf = 0.0f;
  if constexpr (KM == 2) {
    rw1 = kw[rr];
    rw2 = kw[rr + H];
    rf = ifreq[rr];
  }
  auto rebuild = [&](int i) {
    const int kb = i * BK;
    const __half* Vs = smh + (i % STAGES) * STAGE;
    __half* Ks = smh + (i % STAGES) * STAGE + BK * SD;
#pragma unroll
    for (int j = rj0; j < BK; j += JSTEP) {
      const int p = kb + j;
      float k1 = 0.0f, k2 = 0.0f;
      if (p <= qp_hi) {
        const float x = __half2float(Vs[j * SD + rr]) * rw1;
        const float y = __half2float(Vs[j * SD + rr + H]) * rw2;
        float sn, cs;
        rope_sincos(static_cast<float>(p) * rf, &sn, &cs);
        k1 = x * cs - y * sn;
        k2 = y * cs + x * sn;
      }
      Ks[j * SDK + rr] = __float2half_rn(k1);
      Ks[j * SDK + kRot + rr] = __float2half_rn(k2);
    }
  };
  // AHEAD (KM 2, >= 3 stages): tile i+1 has landed while tile i is computed, so its rotated K is rebuilt one
  // iteration early and the next iteration's barrier publishes it (no second barrier per tile)
  constexpr bool AHEAD = KM == 2 && STAGES >= 3;
  if constexpr (AHEAD) {
    tc::cp_async_wait<STAGES - 2>();
    __syncthreads();
    rebuild(0);
  }

  float o[NT_O][4];
#pragma unroll
  for (int j = 0; j < NT_O; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
  float4* xs_mine = reinterpret_cast<float4*>(Xs + (warp * 32 + lane) * (NT_S * 4));
  const float4* xs_other = reinterpret_cast<const float4*>(Xs + (((1 - dh) * RG + rg) * 32 + lane) * (NT_S * 4));

  for (int i = 0; i < n_tiles; i++) {
    // this thread's copies of tile i (AHEAD: and i+1) are done; the barrier makes everyone's visible, and everyone
    // finished tile i-1 (its stage is free)
    if constexpr (AHEAD) tc::cp_async_wait<STAGES - 3>();
    else tc::cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_tile(i + STAGES - 1);
    const int kb = i * BK;
    const __half* Vs = smh + (i % STAGES) * STAGE;
    const __half* Ks = smh + (i % STAGES) * STAGE + BK * SD;
    if constexpr (AHEAD) {
      if (i + 1 < n_tiles) rebuild(i + 1);  // stage (i+1) % STAGES: not read this iteration
    } else if constexpr (KM == 2) {
      rebuild(i);
      __syncthreads();
    }
    // ---- partial S over this warp's half: [dh * H, dh * H + H); each half starts with its kRot rotated dims ----
    float sc[NT_S][4];
#pragma unroll
    for (int j = 0; j < NT_S; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < KS; kk++) {
#pragma unroll
      for (int np = 0; np < NT_S / 2; np++) {
        uint32_t b[4];
        const bool from_v = KM != 0 && kk * 16 >= kRot;  // compile-time
        const __half* kt = from_v ? Vs : Ks;
        const int kst = (KM == 0 || from_v) ? SD : SDK;
        const int kcol = (KM == 0 || from_v) ? dh * H + kk * 16 : dh * kRot + kk * 16;  // rot_index of the dim
        tc::ldsm_x4(b, kt + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * kst + kcol + ((lane >> 3) & 1) * 8);
        tc::mma(sc[2 * np], qa[kk], b[0], b[1]);
        tc::mma(sc[2 * np + 1], qa[kk], b[2], b[3]);
      }
    }
#pragma unroll
    for (int j = 0; j < NT_S; j++) xs_mine[j] = make_float4(sc[j][0], sc[j][1], sc[j][2], sc[j][3]);
    tc::bar_sync(1 + rg, 64);
#pragma unroll
    for (int j = 0; j < NT_S; j++) {
      const float4 v = xs_other[j];
      sc[j][0] += v.x;
      sc[j][1] += v.y;
      sc[j][2] += v.z;
      sc[j][3] += v.w;
    }
    // ---- mask + online softmax ----
    float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int j = 0; j < NT_S; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int h = e >> 1, p = kb + j * 8 + (lane & 3) * 2 + (e & 1);
        sc[j][e] = p <= qp[h] ? sc[j][e] : -INFINITY;
        mt[h] = fmaxf(mt[h], sc[j][e]);
      }
    float corr[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      mt[h] = fmaxf(mt[h], __shfl_xor_sync(0xffffffffu, mt[h], 1));
      mt[h] = fmaxf(mt[h], __shfl_xor_sync(0xffffffffu, mt[h], 2));
      const float mn = fmaxf(m[h], mt[h]);
      corr[h] = mn == -INFINITY ? 1.0f : __expf(m[h] - mn);
      m[h] = mn;
    }
    float ls[2] = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < NT_S; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int h = e >> 1;
        const float pv = m[h] == -INFINITY ? 0.0f : __expf(sc[j][e] - m[h]);
        sc[j][e] = pv;
        ls[h] += pv;
      }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      ls[h] += __shfl_xor_sync(0xffffffffu, ls[h], 1);
      ls[h] += __shfl_xor_sync(0xffffffffu, ls[h], 2);
      l[h] = l[h] * corr[h] + ls[h];
    }
#pragma unroll
    for (int j = 0; j < NT_O; j++) {
      o[j][0] *= corr[0]; o[j][1] *= corr[0];
      o[j][2] *= corr[1]; o[j][3] *= corr[1];
    }
    // ---- O += P V ----
    uint32_t a[4];
    a[0] = tc::pack_h2(sc[0][0], sc[0][1]);
    a[1] = tc::pack_h2(sc[0][2], sc[0][3]);
    a[2] = tc::pack_h2(sc[1][0], sc[1][1]);
    a[3] = tc::pack_h2(sc[1][2], sc[1][3]);
#pragma unroll
    for (int np = 0; np < NT_O / 2; np++) {
      uint32_t b[4];
      tc::ldsm_x4_t(b, Vs + ((lane & 7) + ((lane >> 3) & 1) * 8) * SD + dh * H + np * 16 + (lane >> 4) * 8);
      tc::mma(o[2 * np], a, b[0], b[1]);
      tc::mma(o[2 * np + 1], a, b[2], b[3]);
    }
  }
  tc::cp_async_wait<0>();
  // ---- write O / l ----
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int r = rg * 16 + (lane >> 2) + 8 * h, t = tok0 + r / G, g = r % G;
    if (t >= T) continue;
    const float inv = 1.0f / l[h];
    float* dst = out + (static_cast<size_t>(t) * kHeads + kvh * G + g) * D + dh * H;
#pragma unroll
    for (int j = 0; j < NT_O; j++) {
      const int c = j * 8 + (lane & 3) * 2;
      *reinterpret_cast<float2*>(dst + c) = make_float2(o[j][2 * h] * inv, o[j][2 * h + 1] * inv);
    }
  }
}

// ---------------------------------------------------------------- local prefill attention, pipelined
// Local (sliding-window) layers: D = 256, G = 2, fp16 cache in a ring of `ring` slots. Each warp owns 16 query rows
// and all 256 output dims (no split, no exchange); its Q fragments (16 rows x 256 dims) live in registers, so shared
// memory only holds STAGES K/V tiles of BK keys, filled with cp.async while earlier tiles are computed.
// BK = 32 reproduces the plain kernel's arithmetic exactly (same key tiles, same online-softmax steps, same mma
// order): bitwise-identical outputs. BK = 16 is faster (2 blocks per SM) but rounds P at other running maxima, which
// is as accurate but flips near-tie routing decisions relative to the established numerics.
namespace lpf {
constexpr int D = kLocalHeadDim, G = kHeads / kLocalKvHeads, SD = D + 8;
__host__ __device__ constexpr int stage_halves(int bk) { return 2 * bk * SD; }  // K tile, then V tile
__host__ __device__ constexpr size_t smem(int rows, int stages, int bk) {
  return sizeof(__half) * (rows * SD > stages * stage_halves(bk) ? rows * SD : stages * stage_halves(bk));
}
}  // namespace lpf

template <int ROWS, int STAGES, int BK>
__global__ void __launch_bounds__((ROWS / 16) * 32)
    attn_prefill_local_pipe_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kc,
                                   const uint8_t* __restrict__ vc, const int* __restrict__ p0_p, int T, int n_kv,
                                   int window, int ring, float* __restrict__ out) {
  using namespace lpf;
  constexpr int NT_S = BK / 8, NT_O = D / 8, KS = D / 16, STAGE = stage_halves(BK);
  extern __shared__ __align__(16) __half smh[];
  const int kvh = blockIdx.x, tok0 = blockIdx.y * (ROWS / G);
  const int p0 = *p0_p;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  // ---- Q: stage fp16, then this warp's fragments ----
  for (int i = threadIdx.x; i < ROWS * (D / 2); i += blockDim.x) {
    const int r = i / (D / 2), d2 = (i % (D / 2)) * 2;
    const int t = min(tok0 + r / G, T - 1), g = r % G;
    const float2 v = *reinterpret_cast<const float2*>(q + (static_cast<size_t>(t) * kHeads + kvh * G + g) * D + d2);
    *reinterpret_cast<__half2*>(smh + r * SD + d2) = __floats2half2_rn(v.x, v.y);
  }
  __syncthreads();
  uint32_t qa[KS][4];
#pragma unroll
  for (int kk = 0; kk < KS; kk++) tc::ldsm_x4(qa[kk], smh + (warp * 16 + (lane & 15)) * SD + kk * 16 + (lane >> 4) * 8);
  __syncthreads();

  int qp[2];
#pragma unroll
  for (int h = 0; h < 2; h++) qp[h] = p0 + tok0 + (warp * 16 + (lane >> 2) + 8 * h) / G;
  const int qp_lo = p0 + tok0, qp_hi = p0 + min(T, tok0 + ROWS / G) - 1;
  const int key_lo = window ? max(0, qp_lo - window + 1) : 0;
  const int n_tiles = (qp_hi - key_lo) / BK + 1;
  auto load_tile = [&](int i) {
    if (i < n_tiles) {
      __half* Ks = smh + (i % STAGES) * STAGE;
      __half* Vs = Ks + BK * SD;
      const int kb = key_lo + i * BK;
      for (int c = threadIdx.x; c < BK * (D / 8); c += blockDim.x) {
        const int j = c / (D / 8), c8 = (c % (D / 8)) * 8, p = kb + j;
        const bool ok = p <= qp_hi;
        const int pp = ok ? p : qp_hi;
        const size_t row = static_cast<size_t>(ring ? pp % ring : pp) * n_kv + kvh;
        tc::cp_async16(Ks + j * SD + c8, kc + (row * D + c8) * sizeof(__half), ok);
        tc::cp_async16(Vs + j * SD + c8, vc + (row * D + c8) * sizeof(__half), ok);
      }
    }
    tc::cp_async_commit();
  };
#pragma unroll
  for (int i = 0; i < STAGES - 1; i++) load_tile(i);

  float o[NT_O][4];
#pragma unroll
  for (int j = 0; j < NT_O; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
  for (int i = 0; i < n_tiles; i++) {
    tc::cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_tile(i + STAGES - 1);
    const int kb = key_lo + i * BK;
    const __half* Ks = smh + (i % STAGES) * STAGE;
    const __half* Vs = Ks + BK * SD;
    float sc[NT_S][4];
#pragma unroll
    for (int j = 0; j < NT_S; j++) sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < KS; kk++) {
#pragma unroll
      for (int np = 0; np < NT_S / 2; np++) {
        uint32_t b[4];
        tc::ldsm_x4(b, Ks + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * SD + kk * 16 + ((lane >> 3) & 1) * 8);
        tc::mma(sc[2 * np], qa[kk], b[0], b[1]);
        tc::mma(sc[2 * np + 1], qa[kk], b[2], b[3]);
      }
    }
    float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int j = 0; j < NT_S; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int h = e >> 1, p = kb + j * 8 + (lane & 3) * 2 + (e & 1);
        const bool ok = p <= qp[h] && (!window || qp[h] - p < window);
        sc[j][e] = ok ? sc[j][e] : -INFINITY;
        mt[h] = fmaxf(mt[h], sc[j][e]);
      }
    float corr[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
      mt[h] = fmaxf(mt[h], __shfl_xor_sync(0xffffffffu, mt[h], 1));
      mt[h] = fmaxf(mt[h], __shfl_xor_sync(0xffffffffu, mt[h], 2));
      const float mn = fmaxf(m[h], mt[h]);
      corr[h] = mn == -INFINITY ? 1.0f : __expf(m[h] - mn);
      m[h] = mn;
    }
    float ls[2] = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < NT_S; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int h = e >> 1;
        const float pv = m[h] == -INFINITY ? 0.0f : __expf(sc[j][e] - m[h]);
        sc[j][e] = pv;
        ls[h] += pv;
      }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      ls[h] += __shfl_xor_sync(0xffffffffu, ls[h], 1);
      ls[h] += __shfl_xor_sync(0xffffffffu, ls[h], 2);
      l[h] = l[h] * corr[h] + ls[h];
    }
#pragma unroll
    for (int j = 0; j < NT_O; j++) {
      o[j][0] *= corr[0]; o[j][1] *= corr[0];
      o[j][2] *= corr[1]; o[j][3] *= corr[1];
    }
#pragma unroll
    for (int kk = 0; kk < BK / 16; kk++) {
      uint32_t a[4];
      a[0] = tc::pack_h2(sc[2 * kk][0], sc[2 * kk][1]);
      a[1] = tc::pack_h2(sc[2 * kk][2], sc[2 * kk][3]);
      a[2] = tc::pack_h2(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
      a[3] = tc::pack_h2(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
#pragma unroll
      for (int np = 0; np < NT_O / 2; np++) {
        uint32_t b[4];
        tc::ldsm_x4_t(b, Vs + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * SD + np * 16 + (lane >> 4) * 8);
        tc::mma(o[2 * np], a, b[0], b[1]);
        tc::mma(o[2 * np + 1], a, b[2], b[3]);
      }
    }
  }
  tc::cp_async_wait<0>();
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int r = warp * 16 + (lane >> 2) + 8 * h, t = tok0 + r / G, g = r % G;
    if (t >= T) continue;
    const float inv = 1.0f / l[h];
    float* dst = out + (static_cast<size_t>(t) * kHeads + kvh * G + g) * D;
#pragma unroll
    for (int j = 0; j < NT_O; j++) {
      const int c = j * 8 + (lane & 3) * 2;
      *reinterpret_cast<float2*>(dst + c) = make_float2(o[j][2 * h] * inv, o[j][2 * h + 1] * inv);
    }
  }
}

static int g_lpf = -1;  // local prefill kernel: -1 = not chosen yet (env G4_LPF: 0 plain, 2 / 3 pipelined stages)
void set_local_prefill_pipe(int stages) {
  ENGINE_CHECK(stages == 0 || stages == 2 || stages == 3, "local prefill stages %d (0 / 2 / 3)", stages);
  g_lpf = stages;
}
static int local_prefill_pipe() {
  if (g_lpf < 0) {
    const char* e = std::getenv("G4_LPF");
    set_local_prefill_pipe(e && *e ? std::atoi(e) : 2);
  }
  return g_lpf;
}
// query tile of the pipelined local kernel: 32 / 64 (env G4_LPF_ROWS, default 64). 32 rows measured 1.56x slower: the
// K/V ring (33.8 KB) is the same, so an SM holds 2 blocks of 2 warps instead of 2 blocks of 4.
static int g_lpf_rows = 0;
void set_local_prefill_rows(int rows) {
  ENGINE_CHECK(rows == 32 || rows == 64, "local prefill rows %d (32 / 64)", rows);
  g_lpf_rows = rows;
}
static int local_prefill_rows() {
  if (!g_lpf_rows) {
    const char* e = std::getenv("G4_LPF_ROWS");
    set_local_prefill_rows(e && *e ? std::atoi(e) : 64);
  }
  return g_lpf_rows;
}
static int g_lpf_bk = 0;  // key tile of the pipelined local kernel: 32 (bitwise = plain kernel, default) / 16
void set_local_prefill_bk(int bk) {
  ENGINE_CHECK(bk == 16 || bk == 32, "local prefill key tile %d (16 / 32)", bk);
  g_lpf_bk = bk;
}
static int local_prefill_bk() {
  if (!g_lpf_bk) {
    const char* e = std::getenv("G4_LPF_BK");
    set_local_prefill_bk(e && *e ? std::atoi(e) : 32);
  }
  return g_lpf_bk;
}
template <int R, int ST, int BK>
static void launch_local_pipe(const float* q, const uint8_t* kc, const uint8_t* vc, const int* p0, int T, int n_kv,
                              int window, int ring, float* out, cudaStream_t s) {
  constexpr int TOK = R / lpf::G;
  attn_prefill_local_pipe_kernel<R, ST, BK><<<dim3(n_kv, (T + TOK - 1) / TOK), (R / 16) * 32, lpf::smem(R, ST, BK),
                                              s>>>(q, kc, vc, p0, T, n_kv, window, ring, out);
}
template <int R, int BK>
static void launch_local_pipe_st(int st, const float* q, const uint8_t* kc, const uint8_t* vc, const int* p0, int T,
                                 int n_kv, int window, int ring, float* out, cudaStream_t s) {
  if (st == 3) launch_local_pipe<R, 3, BK>(q, kc, vc, p0, T, n_kv, window, ring, out, s);
  else launch_local_pipe<R, 2, BK>(q, kc, vc, p0, T, n_kv, window, ring, out, s);
}

// local:  D=256, G=2: 64 rows (32 tokens) per block, keys in tiles of 32, 4 warps
// global: D=512, G=8: ROWS = 32 / 48 / 64 query rows (4 / 6 / 8 tokens) per block, keys in tiles of 16,
//         ROWS/16 row groups x 2 output halves = 4 / 6 / 8 warps. Every block streams all visible K/V once, so larger
//         tiles cut K/V traffic proportionally; 64 rows is the shared-memory limit (fp16 Q tile = 66.5 KB).
#define G4_LOCAL_PREFILL_TC(F8) attn_prefill_tc_kernel<kLocalHeadDim, kHeads / kLocalKvHeads, 64, 32, 1, F8, 0>
#define G4_GLOBAL_PREFILL_TC(F8, KM, ROWS, XS) \
  attn_prefill_tc_kernel<kGlobalHeadDim, kHeads / kGlobalKvHeads, ROWS, 16, 2, F8, KM, XS>
// shared S needs 1 KB per warp more shared memory; it does not fit next to a full K tile at 64 rows (mode 0)
template <int KM, int ROWS>
constexpr bool gpf_xs_fits() {
  return prefill_tc_smem(kGlobalHeadDim, ROWS, 16, KM, true) <= kMaxSmemOptin;
}

static int g_gpf_rows = 0;  // 0 = not chosen yet: G4_GPF_ROWS or kGlobalPrefillRows
void set_global_prefill_rows(int rows) {
  ENGINE_CHECK(rows == 32 || rows == 48 || rows == 64, "global prefill rows %d (32 / 48 / 64)", rows);
  g_gpf_rows = rows;
}
static int global_prefill_rows() {
  if (!g_gpf_rows) {
    const char* e = std::getenv("G4_GPF_ROWS");
    set_global_prefill_rows(e && *e ? std::atoi(e) : kGlobalPrefillRows);
  }
  return g_gpf_rows;
}
static int g_gpf_share_s = -1;  // -1 = not chosen yet: G4_GPF_SHARE_S (default on)
void set_global_prefill_share_s(bool on) { g_gpf_share_s = on; }
static bool global_prefill_share_s() {
  if (g_gpf_share_s < 0) {
    const char* e = std::getenv("G4_GPF_SHARE_S");
    g_gpf_share_s = !(e && *e == '0');
  }
  return g_gpf_share_s;
}
static int g_gpf_stages = -1;  // -1 = not chosen yet: G4_GPF_STAGES (default 3); 0 = plain kernel
void set_global_prefill_stages(int stages) {
  ENGINE_CHECK(stages == 0 || (stages >= 2 && stages <= 4), "global prefill stages %d (0 / 2..4)", stages);
  g_gpf_stages = stages;
}
static int global_prefill_stages() {
  if (g_gpf_stages < 0) {
    const char* e = std::getenv("G4_GPF_STAGES");
    set_global_prefill_stages(e && *e ? std::atoi(e) : 3);
  }
  return g_gpf_stages;
}
// pipelined kernel with the most stages <= `stages` that fit (mode 0 at 64 rows: 2)
template <int KM, int ROWS>
static void launch_global_prefill_pipe(int stages, dim3 grid, const float* q, const uint8_t* kc, const uint8_t* vc,
                                       const int* p0, int T, int n_kv, float* out, const float* kw, const float* ifreq,
                                       cudaStream_t s) {
  constexpr int threads = (ROWS / 16) * 2 * 32;
#define G4_GPF_PIPE_LAUNCH(S)                                                                                \
  attn_prefill_global_pipe_kernel<ROWS, KM, S><<<grid, threads, gpf::pipe_smem(ROWS, KM, S), s>>>(q, kc, vc, p0, T, \
                                                                                                   n_kv, out, kw, ifreq)
  if constexpr (gpf::pipe_fits<KM, ROWS, 4>()) {
    if (stages >= 4) { G4_GPF_PIPE_LAUNCH(4); return; }
  }
  if constexpr (gpf::pipe_fits<KM, ROWS, 3>()) {
    if (stages >= 3) { G4_GPF_PIPE_LAUNCH(3); return; }
  }
  G4_GPF_PIPE_LAUNCH(2);
#undef G4_GPF_PIPE_LAUNCH
}

template <bool F8, int KM, int ROWS>
static void launch_global_prefill(const float* q, const uint8_t* kc, const uint8_t* vc, const int* p0, int T, int n_kv,
                                  float* out, const float* kw, const float* ifreq, cudaStream_t s) {
  constexpr int TOK = ROWS / (kHeads / kGlobalKvHeads);
  const dim3 grid(n_kv, (T + TOK - 1) / TOK);
  constexpr int threads = (ROWS / 16) * 2 * 32;
  if constexpr (!F8) {  // pipelined kernel (fp16 cache, shared S)
    const int st = global_prefill_stages();
    if (st && global_prefill_share_s()) {
      launch_global_prefill_pipe<KM, ROWS>(st, grid, q, kc, vc, p0, T, n_kv, out, kw, ifreq, s);
      return;
    }
  }
  if constexpr (gpf_xs_fits<KM, ROWS>()) {
    if (global_prefill_share_s()) {
      G4_GLOBAL_PREFILL_TC(F8, KM, ROWS, true)<<<grid, threads, prefill_tc_smem(kGlobalHeadDim, ROWS, 16, KM, true),
                                                 s>>>(q, kc, vc, p0, T, n_kv, 0, 0, out, kw, ifreq);
      return;
    }
  }
  G4_GLOBAL_PREFILL_TC(F8, KM, ROWS, false)<<<grid, threads, prefill_tc_smem(kGlobalHeadDim, ROWS, 16, KM), s>>>(
      q, kc, vc, p0, T, n_kv, 0, 0, out, kw, ifreq);
}
template <bool F8, int KM>
static void launch_global_prefill_rows(int rows, const float* q, const uint8_t* kc, const uint8_t* vc, const int* p0,
                                       int T, int n_kv, float* out, const float* kw, const float* ifreq,
                                       cudaStream_t s) {
  if (rows == 64) launch_global_prefill<F8, KM, 64>(q, kc, vc, p0, T, n_kv, out, kw, ifreq, s);
  else if (rows == 48) launch_global_prefill<F8, KM, 48>(q, kc, vc, p0, T, n_kv, out, kw, ifreq, s);
  else launch_global_prefill<F8, KM, 32>(q, kc, vc, p0, T, n_kv, out, kw, ifreq, s);
}

static bool use_tc_attention() {
  static const bool v = [] {
    const char* e = std::getenv("G4_ATTN_TC");
    return !(e && *e == '0');
  }();
  return v;
}

// local: D=256, G=2, 16 tokens/block (32 rows), keys in tiles of 32, 8 warps
// global: D=512, G=8, 2 tokens/block (16 rows), keys in tiles of 16, 4 warps
#define G4_LOCAL_PREFILL(F8) attn_prefill_kernel<kLocalHeadDim, kHeads / kLocalKvHeads, 16, 32, 8, F8>
#define G4_GLOBAL_PREFILL(F8) attn_prefill_kernel<kGlobalHeadDim, kHeads / kGlobalKvHeads, 2, 16, 4, F8>

static size_t prefill_smem(int D, int R, int BKV) { return sizeof(float) * (R * D + BKV * (D + 1) + BKV * D); }

void attention_prefill(const float* q, const uint8_t* kc, const uint8_t* vc, const int* p0, int T, int D, int n_kv,
                       int window, int ring, float* out, cudaStream_t s, const float* k_norm, const float* inv_freq) {
  if (T <= 0) return;
  const bool f8 = g_kv_fp8;
  const int km = window ? 0 : g_global_kv;
  ENGINE_CHECK(km == 0 || (k_norm && inv_freq), "global KV mode %d needs k_norm and inv_freq", km);
  if (use_tc_attention()) {
    if (window) {
      const int st = local_prefill_pipe(), rows = local_prefill_rows(), bk = local_prefill_bk();
      if (!f8 && st) {
        if (rows == 64 && bk == 32) launch_local_pipe_st<64, 32>(st, q, kc, vc, p0, T, n_kv, window, ring, out, s);
        else if (rows == 64) launch_local_pipe_st<64, 16>(st, q, kc, vc, p0, T, n_kv, window, ring, out, s);
        else if (bk == 32) launch_local_pipe_st<32, 32>(st, q, kc, vc, p0, T, n_kv, window, ring, out, s);
        else launch_local_pipe_st<32, 16>(st, q, kc, vc, p0, T, n_kv, window, ring, out, s);
      } else {
        auto kern = f8 ? G4_LOCAL_PREFILL_TC(true) : G4_LOCAL_PREFILL_TC(false);
        kern<<<dim3(n_kv, (T + 31) / 32), 128, prefill_tc_smem(D, 64, 32), s>>>(q, kc, vc, p0, T, n_kv, window, ring,
                                                                               out, nullptr, nullptr);
      }
    } else {
      const int rows = global_prefill_rows();
      if (f8) launch_global_prefill_rows<true, 0>(rows, q, kc, vc, p0, T, n_kv, out, k_norm, inv_freq, s);
      else if (km == 1) launch_global_prefill_rows<false, 1>(rows, q, kc, vc, p0, T, n_kv, out, k_norm, inv_freq, s);
      else if (km == 2) launch_global_prefill_rows<false, 2>(rows, q, kc, vc, p0, T, n_kv, out, k_norm, inv_freq, s);
      else launch_global_prefill_rows<false, 0>(rows, q, kc, vc, p0, T, n_kv, out, k_norm, inv_freq, s);
    }
    CUDA_CHECK_LAST();
    return;
  }
  ENGINE_CHECK(km == 0, "the CUDA-core prefill fallback (G4_ATTN_TC=0) supports global KV mode 0 only");
  if (window) {
    auto kern = f8 ? G4_LOCAL_PREFILL(true) : G4_LOCAL_PREFILL(false);
    kern<<<dim3(n_kv, (T + 15) / 16), 256, prefill_smem(D, 32, 32), s>>>(q, kc, vc, p0, T, n_kv, window, ring, out);
  } else {
    auto kern = f8 ? G4_GLOBAL_PREFILL(true) : G4_GLOBAL_PREFILL(false);
    kern<<<dim3(n_kv, (T + 1) / 2), 128, prefill_smem(D, 16, 16), s>>>(q, kc, vc, p0, T, n_kv, 0, 0, out);
  }
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- split-K decode attention (flash-decoding)
// grid (n_kv, splits): each block owns one KV head and one contiguous slice of the visible positions, and
// computes all G query heads of that KV group, so K and V are read once. Outputs unnormalised partial results
// (o, max, sum) that attention_merge combines. The slice size is derived from the device-side position, so the
// same launch (and CUDA graph) works at every context length.
constexpr int kAttnThreads = 256;

template <int D, int G, bool F8>
__global__ void __launch_bounds__(kAttnThreads) attn_split_kernel(const float* __restrict__ q,
                                                                  const uint8_t* __restrict__ kc,
                                                                  const uint8_t* __restrict__ vc,
                                                                  const int* __restrict__ pos_p, int n_kv, int window, int ring,
                                                                  int splits, int max_chunk, float* __restrict__ part_o,
                                                                  float* __restrict__ part_ml) {
  extern __shared__ float sm[];
  float* qs = sm;            // [G][D]
  float* sc = sm + G * D;    // [G][max_chunk]
  const int kvh = blockIdx.x, split = blockIdx.y;
  const int pos = *pos_p;
  const int first = window ? max(0, pos - window + 1) : 0;
  const int n = pos - first + 1;
  const int chunk = (n + splits - 1) / splits;
  const int start = split * chunk;
  const int len = max(0, min(n, start + chunk) - start);
  const size_t pidx = (static_cast<size_t>(kvh) * splits + split) * G;
  for (int i = threadIdx.x; i < G * D; i += blockDim.x) qs[i] = q[(kvh * G) * D + i];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  constexpr int kWarps = kAttnThreads / 32;
  // scores: one warp per position, lane covers dims lane + 32c, all G heads at once
  for (int t = warp; t < len; t += kWarps) {
    int p = first + start + t;
    int slot = ring ? p % ring : p;
    const uint8_t* k = kc + (static_cast<size_t>(slot) * n_kv + kvh) * kv_row_bytes_t(D, F8);
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; g++) acc[g] = 0.0f;
#pragma unroll
    for (int c = 0; c < D / 32; c++) {
      float kv = kv_at<F8>(k, lane + 32 * c);
#pragma unroll
      for (int g = 0; g < G; g++) acc[g] += qs[g * D + lane + 32 * c] * kv;
    }
    const float ks = kv_scale<F8>(k, D);
#pragma unroll
    for (int g = 0; g < G; g++) {
      float v = engine::cuda::warp_sum(acc[g]) * ks;
      if (lane == 0) sc[g * max_chunk + t] = v;  // attention scale is 1.0 for Gemma-4
    }
  }
  __syncthreads();
  // per-head max / exp / sum over this slice
  for (int g = warp; g < G; g += kWarps) {
    float m = -INFINITY;
    for (int t = lane; t < len; t += 32) m = fmaxf(m, sc[g * max_chunk + t]);
    m = engine::cuda::warp_max(m);
    float l = 0.0f;
    for (int t = lane; t < len; t += 32) {
      float e = __expf(sc[g * max_chunk + t] - m);
      sc[g * max_chunk + t] = e;
      l += e;
    }
    l = engine::cuda::warp_sum(l);
    if (lane == 0) {
      part_ml[(pidx + g) * 2 + 0] = len ? m : -INFINITY;
      part_ml[(pidx + g) * 2 + 1] = l;
    }
  }
  __syncthreads();
  // o[g][d] = sum_t e[g][t] * V[t][d]; each thread owns dims d, reads every V element once
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc[G];
#pragma unroll
    for (int g = 0; g < G; g++) acc[g] = 0.0f;
    for (int t = 0; t < len; t++) {
      int p = first + start + t;
      int slot = ring ? p % ring : p;
      const uint8_t* vr = vc + (static_cast<size_t>(slot) * n_kv + kvh) * kv_row_bytes_t(D, F8);
      float v = kv_at<F8>(vr, d) * kv_scale<F8>(vr, D);
#pragma unroll
      for (int g = 0; g < G; g++) acc[g] += sc[g * max_chunk + t] * v;
    }
#pragma unroll
    for (int g = 0; g < G; g++) part_o[(pidx + g) * D + d] = acc[g];
  }
}

// grid kHeads, block D/2 threads (two dims each): merge the splits of one query head.
__global__ void attn_merge_kernel(const float* __restrict__ part_o, const float* __restrict__ part_ml, int D, int G,
                                  int splits, float* __restrict__ out) {
  const int h = blockIdx.x, kvh = h / G, g = h % G;
  float M = -INFINITY;
  for (int s = 0; s < splits; s++) M = fmaxf(M, part_ml[((static_cast<size_t>(kvh) * splits + s) * G + g) * 2]);
  float L = 0.0f;
  for (int s = 0; s < splits; s++) {
    size_t i = (static_cast<size_t>(kvh) * splits + s) * G + g;
    float m = part_ml[i * 2];
    if (m != -INFINITY) L += part_ml[i * 2 + 1] * __expf(m - M);
  }
  float inv = 1.0f / L;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < splits; s++) {
      size_t i = (static_cast<size_t>(kvh) * splits + s) * G + g;
      float m = part_ml[i * 2];
      if (m != -INFINITY) acc += part_o[i * D + d] * __expf(m - M);
    }
    out[h * D + d] = acc * inv;
  }
}

// splits per KV head, chosen so every layer type launches ~64 blocks (2+ per SM)
constexpr int kLocalSplits = 8;    // 8 kv heads x 8 = 64 blocks, slice <= 128 positions
constexpr int kGlobalSplits = 32;  // 2 kv heads x 32 = 64 blocks (default; set_global_decode_splits / G4_GDEC_SPLITS)
constexpr int kMaxGlobalSplits = 64;  // more splits measured slower (bench_kv gdec); workspace sized for this
static int g_gsplits = -1;
void set_global_decode_splits(int n) { g_gsplits = n; }
static bool global_decode_v2();
static int global_splits() {
  if (g_gsplits < 0) {
    const char* e = std::getenv("G4_GDEC_SPLITS");
    g_gsplits = e && *e ? std::atoi(e) : 0;  // 0: automatic
  }
  if (g_gsplits == 0) {  // v1: 32; v2: one full wave at 2 blocks per SM over the 2 kv heads = SM count
    if (!global_decode_v2()) return kGlobalSplits;
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    return std::max(1, std::min(kMaxGlobalSplits, sms));
  }
  return std::max(1, std::min(kMaxGlobalSplits, g_gsplits));
}

static int g_max_ctx = 0;
static int g_smem_optin = 0;  // per-block dynamic shared memory limit (opt-in), read in init_kernels

size_t attention_workspace_floats(int max_ctx) {
  (void)max_ctx;
  size_t local = size_t(kLocalKvHeads) * kLocalSplits * (kHeads / kLocalKvHeads) * (kLocalHeadDim + 2);
  size_t global = size_t(kGlobalKvHeads) * kMaxGlobalSplits * (kHeads / kGlobalKvHeads) * (kGlobalHeadDim + 2);
  return local > global ? local : global;
}

static size_t attn_smem(int D, int G, int max_chunk) { return sizeof(float) * (G * D + G * max_chunk); }

// ---------------------------------------------------------------- single-pass global decode attention (K = V modes)
// grid (2 kv heads, kGlobalSplits), 8 warps: warp w takes positions w, w+8, ... of the block's slice; for each
// position the lane holds V[lane + 32c] (c < 16) in registers, scores the 8 query heads and accumulates p * V with a
// per-warp online softmax, so every V row is read once. Warps are merged in a fixed order (deterministic).
//   MODE 0: score = q . K                     (K row read: 1024 B + V 1024 B per position and head)
//   MODE 1: score = (q*w) . V_unrot + q . K_rot  (stored rotated K: 256 B + V)
//   MODE 2: score = (q*w) . V_unrot + sum_rot V_d (alpha_d cos + beta_d sin)   (V only: rope rebuilt per position)
// with w = k_norm; for MODE 2 the rotated pair (i, i+256) of K = rope(V*w, p) is folded into per-head coefficients:
//   dim i:     alpha = w_i q_i,           beta = w_i q_{i+256}
//   dim i+256: alpha = w_{i+256} q_{i+256}, beta = -w_{i+256} q_i
// PF: positions of a warp's stream whose V rows (and stored K parts) are loaded together before they are processed --
// PF x the loads in flight per warp; the positions are still processed one by one in the same order (online softmax
// updates unchanged), so every PF gives bitwise-identical results. PF = 1 is the original kernel.
template <int MODE, int PF = 1>
__global__ void __launch_bounds__(kAttnThreads) attn_global_kernel(const float* __restrict__ q,
                                                                   const uint8_t* __restrict__ kc,
                                                                   const uint8_t* __restrict__ vc,
                                                                   const float* __restrict__ kw,
                                                                   const float* __restrict__ ifreq,
                                                                   const int* __restrict__ pos_p, int splits,
                                                                   float* __restrict__ part_o,
                                                                   float* __restrict__ part_ml) {
  constexpr int D = kGlobalHeadDim, G = kHeads / kGlobalKvHeads, C = D / 32, NW = kAttnThreads / 32;
  constexpr int NKV = kGlobalKvHeads, H = D / 2;
  __shared__ float qs[G][D];        // q (MODE 0) | q*w on unrotated dims, q (MODE 1) / alpha (MODE 2) on rotated
  __shared__ float qb[G][2 * kRot];  // MODE 2: beta on rotated dims (rot_index order)
  __shared__ float acc[G][D];
  __shared__ float wm[NW][G / 2], wl[NW][G / 2];  // per warp: its half of the heads
  const int kvh = blockIdx.x, split = blockIdx.y;
  const int pos = *pos_p, n = pos + 1;
  const int chunk = (n + splits - 1) / splits, start = split * chunk;
  const int len = max(0, min(n, start + chunk) - start);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int i = threadIdx.x; i < G * D; i += blockDim.x) {
    const int g = i / D, d = i % D;
    const float* qh = q + (kvh * G + g) * D;
    float v = qh[d];
    if constexpr (MODE == 1) {
      if (!is_rot_dim(d)) v *= kw[d];
    } else if constexpr (MODE == 2) {
      if (!is_rot_dim(d)) {
        v *= kw[d];
      } else if (d < H) {
        v = kw[d] * qh[d];
        qb[g][rot_index(d)] = kw[d] * qh[d + H];
      } else {
        v = kw[d] * qh[d];
        qb[g][rot_index(d)] = -kw[d] * qh[d - H];
      }
    }
    qs[g][d] = v;
    acc[g][d] = 0.0f;
  }
  __syncthreads();

  // warp pair per position stream: warp w handles heads [hh*GH, hh*GH+GH) (hh = w & 1) of positions stream, stream+NS..
  // (keeps the per-lane accumulators at GH x C = 64 registers: no spills). The pair reads the same V row (L1 hit).
  constexpr int GH = G / 2, NS = NW / 2;
  const int hh = warp & 1, stream = warp >> 1, g0 = hh * GH;
  float m[GH], l[GH], o[GH][C];
#pragma unroll
  for (int g = 0; g < GH; g++) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
#pragma unroll
    for (int c = 0; c < C; c++) o[g][c] = 0.0f;
  }
  for (int t0 = stream; t0 < len; t0 += NS * PF) {
    // loads of PF positions first (raw halves; MODE 0 K rows and MODE 1 rotated K parts too)
    __half vh[PF][C];
    __half kh[PF][MODE == 0 ? C : MODE == 1 ? 4 : 1];
#pragma unroll
    for (int u = 0; u < PF; u++) {
      const int t = t0 + u * NS;
      if (t < len) {
        const size_t row = static_cast<size_t>(start + t) * NKV + kvh;
        const __half* vr = reinterpret_cast<const __half*>(vc) + row * D;
#pragma unroll
        for (int c = 0; c < C; c++) vh[u][c] = vr[lane + 32 * c];
        if constexpr (MODE == 0) {
          const __half* kr = reinterpret_cast<const __half*>(kc) + row * D;
#pragma unroll
          for (int c = 0; c < C; c++) kh[u][c] = kr[lane + 32 * c];
        } else if constexpr (MODE == 1) {
          const __half* krow = reinterpret_cast<const __half*>(kc) + row * (2 * kRot);
#pragma unroll
          for (int j = 0; j < 4; j++) kh[u][j] = krow[lane + 32 * j];
        }
      }
    }
#pragma unroll
  for (int u = 0; u < PF; u++) {
    const int t = t0 + u * NS;
    if (t >= len) break;
    const int p = start + t;
    float v[C];
#pragma unroll
    for (int c = 0; c < C; c++) v[c] = __half2float(vh[u][c]);
    float sc[GH];
#pragma unroll
    for (int g = 0; g < GH; g++) sc[g] = 0.0f;
    if constexpr (MODE == 0) {
#pragma unroll
      for (int c = 0; c < C; c++) {
        const float kv = __half2float(kh[u][c]);
#pragma unroll
        for (int g = 0; g < GH; g++) sc[g] += qs[g0 + g][lane + 32 * c] * kv;
      }
    } else {
      float kr[4];  // MODE 1: stored rotated K for dims lane, lane+32, H+lane, H+lane+32
      float cs[2], sn[2];  // MODE 2: rope of pairs lane, lane+32 at position p
      if constexpr (MODE == 1) {
#pragma unroll
        for (int j = 0; j < 4; j++) kr[j] = __half2float(kh[u][j]);
      } else {
#pragma unroll
        for (int j = 0; j < 2; j++) rope_sincos(static_cast<float>(p) * ifreq[lane + 32 * j], &sn[j], &cs[j]);
      }
#pragma unroll
      for (int c = 0; c < C; c++) {
        const int d = lane + 32 * c;
        // rotated dims are exactly c = 0, 1 (d < 64) and c = 8, 9 (256 <= d < 320)
        const bool rot = c == 0 || c == 1 || c == C / 2 || c == C / 2 + 1;
        if (!rot) {
#pragma unroll
          for (int g = 0; g < GH; g++) sc[g] += qs[g0 + g][d] * v[c];
        } else {
          const int j = c < C / 2 ? c : c - C / 2 + 2;  // rot_index(d) = lane + 32 j
          if constexpr (MODE == 1) {
#pragma unroll
            for (int g = 0; g < GH; g++) sc[g] += qs[g0 + g][d] * kr[j];
          } else {
            const int pj = j & 1;  // pair index lane + 32 pj
#pragma unroll
            for (int g = 0; g < GH; g++)
              sc[g] += v[c] * (qs[g0 + g][d] * cs[pj] + qb[g0 + g][lane + 32 * j] * sn[pj]);
          }
        }
      }
    }
#pragma unroll
    for (int g = 0; g < GH; g++) {
      const float s = engine::cuda::warp_sum(sc[g]);  // attention scale is 1.0 for Gemma-4
      const float mn = fmaxf(m[g], s);
      const float corr = __expf(m[g] - mn), e = __expf(s - mn);
      l[g] = l[g] * corr + e;
      m[g] = mn;
#pragma unroll
      for (int c = 0; c < C; c++) o[g][c] = o[g][c] * corr + e * v[c];
    }
  }  // u
  }    // t0
  if (lane == 0) {
#pragma unroll
    for (int g = 0; g < GH; g++) {
      wm[warp][g] = m[g];
      wl[warp][g] = l[g];
    }
  }
  __syncthreads();
  float M[GH];  // block max per head of this warp's half, over the warps of the same half
#pragma unroll
  for (int g = 0; g < GH; g++) {
    M[g] = -INFINITY;
    for (int w = hh; w < NW; w += 2) M[g] = fmaxf(M[g], wm[w][g]);
  }
  for (int w = 0; w < NW; w++) {  // fixed merge order
    if (warp == w) {
#pragma unroll
      for (int g = 0; g < GH; g++) {
        const float f = m[g] == -INFINITY ? 0.0f : __expf(m[g] - M[g]);
#pragma unroll
        for (int c = 0; c < C; c++) acc[g0 + g][lane + 32 * c] += o[g][c] * f;
      }
    }
    __syncthreads();
  }
  const size_t pidx = (static_cast<size_t>(kvh) * splits + split) * G;
  for (int i = threadIdx.x; i < G * D; i += blockDim.x) part_o[pidx * D + i] = acc[i / D][i % D];
  if (threadIdx.x < G) {
    const int g = threadIdx.x, h2 = g / GH, gg = g % GH;
    float Mg = -INFINITY, L = 0.0f;
    for (int w = h2; w < NW; w += 2) Mg = fmaxf(Mg, wm[w][gg]);
    for (int w = h2; w < NW; w += 2)
      if (wm[w][gg] != -INFINITY) L += wl[w][gg] * __expf(wm[w][gg] - Mg);
    part_ml[(pidx + g) * 2 + 0] = Mg;
    part_ml[(pidx + g) * 2 + 1] = L;
  }
}

// Mode 0 uses the two-pass split kernel unless single-pass is selected (G4_GLOBAL_SINGLE_PASS=1 or
// set_global_single_pass), for like-for-like comparisons with modes 1/2.
static int g_single_pass = -1;
void set_global_single_pass(bool on) { g_single_pass = on ? 1 : 0; }
static bool global_single_pass() {
  if (g_single_pass < 0) {
    const char* e = std::getenv("G4_GLOBAL_SINGLE_PASS");
    g_single_pass = e && *e == '1';
  }
  return g_single_pass == 1;
}

// ---- v2: occupancy-oriented single-pass global decode (G4_GDEC_V2=1) ----
// Nsight (mode 2, 64K): v1 holds 206 registers and 36 KB of shared memory -> 1 block (8 warps) per SM, 16.7%
// occupancy, 2.5 waves of its 64 blocks, stalls on long scoreboard: memory latency with 1 row in flight per warp.
// v2: GH query heads per warp (2: half the per-lane accumulators), NG = G / GH warps cover a position's heads, so a
// block runs NW / NG position streams; q*w and the merge accumulator share one shared buffer (20 KB per block);
// __launch_bounds__(256, 2) -> 2 blocks per SM; PF rows loaded together per warp. Same per-position math as v1 (score
// = warp_sum, online softmax, fixed merge order) but positions are spread over fewer streams per block, so results
// are not bitwise identical to v1 (fp32 order); accuracy is tested against double precision (test_attention).
template <int MODE, int GH, int PF>
__global__ void __launch_bounds__(kAttnThreads, 2) attn_global2_kernel(const float* __restrict__ q,
                                                                        const uint8_t* __restrict__ kc,
                                                                        const uint8_t* __restrict__ vc,
                                                                        const float* __restrict__ kw,
                                                                        const float* __restrict__ ifreq,
                                                                        const int* __restrict__ pos_p, int splits,
                                                                        float* __restrict__ part_o,
                                                                        float* __restrict__ part_ml) {
  constexpr int D = kGlobalHeadDim, G = kHeads / kGlobalKvHeads, C = D / 32, NW = kAttnThreads / 32;
  constexpr int NKV = kGlobalKvHeads, H = D / 2, NG = G / GH, NS = NW / NG;
  __shared__ float qs[G][D];         // q*w / alpha during the scan, then the merge accumulator
  __shared__ float qb[G][2 * kRot];  // MODE 2: beta on rotated dims
  __shared__ float wm[NW][GH], wl[NW][GH];
  const int kvh = blockIdx.x, split = blockIdx.y;
  const int pos = *pos_p, n = pos + 1;
  const int chunk = (n + splits - 1) / splits, start = split * chunk;
  const int len = max(0, min(n, start + chunk) - start);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int i = threadIdx.x; i < G * D; i += blockDim.x) {
    const int g = i / D, d = i % D;
    const float* qh = q + (kvh * G + g) * D;
    float v = qh[d];
    if constexpr (MODE == 1) {
      if (!is_rot_dim(d)) v *= kw[d];
    } else if constexpr (MODE == 2) {
      if (!is_rot_dim(d)) {
        v *= kw[d];
      } else if (d < H) {
        v = kw[d] * qh[d];
        qb[g][rot_index(d)] = kw[d] * qh[d + H];
      } else {
        v = kw[d] * qh[d];
        qb[g][rot_index(d)] = -kw[d] * qh[d - H];
      }
    }
    qs[g][d] = v;
  }
  __syncthreads();
  const int hg = warp % NG, stream = warp / NG, g0 = hg * GH;
  float m[GH], l[GH], o[GH][C];
#pragma unroll
  for (int g = 0; g < GH; g++) {
    m[g] = -INFINITY;
    l[g] = 0.0f;
#pragma unroll
    for (int c = 0; c < C; c++) o[g][c] = 0.0f;
  }
  for (int t0 = stream; t0 < len; t0 += NS * PF) {
    __half vh[PF][C];
    __half kh[PF][MODE == 0 ? C : MODE == 1 ? 4 : 1];
#pragma unroll
    for (int u = 0; u < PF; u++) {
      const int t = t0 + u * NS;
      if (t < len) {
        const size_t row = static_cast<size_t>(start + t) * NKV + kvh;
        const __half* vr = reinterpret_cast<const __half*>(vc) + row * D;
#pragma unroll
        for (int c = 0; c < C; c++) vh[u][c] = vr[lane + 32 * c];
        if constexpr (MODE == 0) {
          const __half* kr = reinterpret_cast<const __half*>(kc) + row * D;
#pragma unroll
          for (int c = 0; c < C; c++) kh[u][c] = kr[lane + 32 * c];
        } else if constexpr (MODE == 1) {
          const __half* krow = reinterpret_cast<const __half*>(kc) + row * (2 * kRot);
#pragma unroll
          for (int j = 0; j < 4; j++) kh[u][j] = krow[lane + 32 * j];
        }
      }
    }
#pragma unroll
    for (int u = 0; u < PF; u++) {
      const int t = t0 + u * NS;
      if (t >= len) break;
      const int p = start + t;
      float sc[GH];
#pragma unroll
      for (int g = 0; g < GH; g++) sc[g] = 0.0f;
      float cs[2], sn[2];
      if constexpr (MODE == 2) {
#pragma unroll
        for (int j = 0; j < 2; j++) rope_sincos(static_cast<float>(p) * ifreq[lane + 32 * j], &sn[j], &cs[j]);
      }
#pragma unroll
      for (int c = 0; c < C; c++) {
        const int d = lane + 32 * c;
        const float vc_ = __half2float(vh[u][c]);
        if constexpr (MODE == 0) {
          const float kv = __half2float(kh[u][c]);
#pragma unroll
          for (int g = 0; g < GH; g++) sc[g] += qs[g0 + g][d] * kv;
        } else {
          const bool rot = c == 0 || c == 1 || c == C / 2 || c == C / 2 + 1;
          if (!rot) {
#pragma unroll
            for (int g = 0; g < GH; g++) sc[g] += qs[g0 + g][d] * vc_;
          } else {
            const int j = c < C / 2 ? c : c - C / 2 + 2;
            if constexpr (MODE == 1) {
              const float kr = __half2float(kh[u][j]);
#pragma unroll
              for (int g = 0; g < GH; g++) sc[g] += qs[g0 + g][d] * kr;
            } else {
              const int pj = j & 1;
#pragma unroll
              for (int g = 0; g < GH; g++)
                sc[g] += vc_ * (qs[g0 + g][d] * cs[pj] + qb[g0 + g][lane + 32 * j] * sn[pj]);
            }
          }
        }
      }
#pragma unroll
      for (int g = 0; g < GH; g++) {
        const float s = engine::cuda::warp_sum(sc[g]);
        const float mn = fmaxf(m[g], s);
        const float corr = __expf(m[g] - mn), e = __expf(s - mn);
        l[g] = l[g] * corr + e;
        m[g] = mn;
#pragma unroll
        for (int c = 0; c < C; c++) o[g][c] = o[g][c] * corr + e * __half2float(vh[u][c]);
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int g = 0; g < GH; g++) {
      wm[warp][g] = m[g];
      wl[warp][g] = l[g];
    }
  }
  __syncthreads();  // all warps done with qs / qb: reuse qs as the merge accumulator
  for (int i = threadIdx.x; i < G * D; i += blockDim.x) qs[i / D][i % D] = 0.0f;
  __syncthreads();
  float M[GH];
#pragma unroll
  for (int g = 0; g < GH; g++) {
    M[g] = -INFINITY;
    for (int w = hg; w < NW; w += NG) M[g] = fmaxf(M[g], wm[w][g]);
  }
  for (int w = 0; w < NW; w++) {  // fixed merge order
    if (warp == w) {
#pragma unroll
      for (int g = 0; g < GH; g++) {
        const float f = m[g] == -INFINITY ? 0.0f : __expf(m[g] - M[g]);
#pragma unroll
        for (int c = 0; c < C; c++) qs[g0 + g][lane + 32 * c] += o[g][c] * f;
      }
    }
    __syncthreads();
  }
  const size_t pidx = (static_cast<size_t>(kvh) * splits + split) * G;
  for (int i = threadIdx.x; i < G * D; i += blockDim.x) part_o[pidx * D + i] = qs[i / D][i % D];
  if (threadIdx.x < G) {
    const int g = threadIdx.x, h2 = g / GH, gg = g % GH;
    float Mg = -INFINITY, L = 0.0f;
    for (int w = h2; w < NW; w += NG) Mg = fmaxf(Mg, wm[w][gg]);
    for (int w = h2; w < NW; w += NG)
      if (wm[w][gg] != -INFINITY) L += wl[w][gg] * __expf(wm[w][gg] - Mg);
    part_ml[(pidx + g) * 2 + 0] = Mg;
    part_ml[(pidx + g) * 2 + 1] = L;
  }
}

static int g_gdec_v2 = -1, g_gdec_gh = -1;
void set_global_decode_v2(bool on, int heads_per_warp) {
  g_gdec_v2 = on ? 1 : 0;
  g_gdec_gh = heads_per_warp;
}
static bool global_decode_v2() {
  if (g_gdec_v2 < 0) {
    const char* e = std::getenv("G4_GDEC_V2");  // default on (promoted); G4_GDEC_V2=0 = v1
    g_gdec_v2 = !(e && *e == '0');
    const char* h = std::getenv("G4_GDEC_GH");
    g_gdec_gh = h && *h ? std::atoi(h) : 2;
  }
  return g_gdec_v2 == 1;
}
template <int MODE>
static auto global_decode2_kernel(int gh, int pf) {
  if (gh >= 4) return pf >= 2 ? attn_global2_kernel<MODE, 4, 2> : attn_global2_kernel<MODE, 4, 1>;
  if (gh == 1) return pf >= 2 ? attn_global2_kernel<MODE, 1, 2> : attn_global2_kernel<MODE, 1, 1>;
  return pf >= 4 ? attn_global2_kernel<MODE, 2, 4> : pf == 2 ? attn_global2_kernel<MODE, 2, 2>
                                                             : attn_global2_kernel<MODE, 2, 1>;
}

// ---- tensor-core global decode attention, V-only cache (MODE 2): default variant 6 (split2), G4_GDEC_TC=0 = v2 ----
// grid (2 kv heads, splits), 8 warps; warp w owns head dims [64w, 64w + 64) of all 8 query heads. Position tiles of BT
// rows are copied into shared memory by cp.async (ST stages in flight). Per tile:
//   1. all threads rebuild the rotated K columns (rope(V * k_norm), fp32 math, 2 * kRot columns) into shared memory
//   2. each warp computes the partial scores of its dims, S_w[g][t] (8 heads x BT positions)
//      QK_TC: mma m16n8k16, A = q' (rows = the 8 query heads, rows 8-15 zero; q' = q * k_norm on plain dims, q on
//             rotated dims, fp16), B = K^T straight from the V tile (plain dims) or the rotated K tile (fp16)
//      else : fp32 FMAs on the same (g, t) entries (q' in registers)
//   3. the 8 partials are summed in a fixed order by every warp (identical S, so identical softmax state everywhere:
//      no merge between warps), online softmax in fp32 (the C-fragment layout gives each thread one head)
//   4. O[g][own dims] += P V
//      PV_TC: mma m16n8k16, A = P (fp16) directly from the S accumulators (FlashAttention-2 layout), B = V^T
//             (ldmatrix.trans); else fp32 FMAs with P shuffled within the quad
// Each warp writes its dims of the split's partial output; the usual merge kernel follows. Accumulation, softmax, l
// and the merge are fp32 in all variants; the fp16 roundings are q', K (rotated dims) for QK_TC and P for PV_TC.
namespace gtc {
constexpr int D = kGlobalHeadDim, G = kHeads / kGlobalKvHeads, NW = kAttnThreads / 32, DW = D / NW, H = D / 2;
constexpr int SD = D + 8;  // V tile row stride (halves): rows 16 B apart mod 128 -> ldmatrix conflict-free
constexpr int R2 = 2 * kRot;
static_assert(G == 8 && NW == 8 && DW == 64 && kRot == DW && H == 4 * DW, "warp w in {0, 4} owns the rotated dims");
template <bool QK_TC>
constexpr int kr_stride() { return QK_TC ? R2 + 8 : R2 + 4; }  // halves (QK_TC) / floats
template <bool QK_TC>
constexpr size_t smem(int bt, int st, bool split = false) {
  return sizeof(__half) * st * bt * SD +
         (QK_TC ? sizeof(__half) : sizeof(float)) * bt * kr_stride<QK_TC>() * (split ? 2 : 1) +
         sizeof(float) * NW * G * bt;
}
}  // namespace gtc

// SP (both on tensor cores only): fp16 hi + lo operand pairs in the otherwise empty rows 8-15 of the A tiles (8 query
// heads fill only half of the mma's 16 rows): rows 0-7 = hi, rows 8-15 = lo, and the two accumulator rows are added
// (c0 + c2, c1 + c3) -- the split costs no extra mma. SP 1: q' (and the rotated K, one extra mma in the 2 warps that
// own rotated dims) -> ~fp32-accurate scores; V needs no split, it is the fp16 cache itself. SP 2: P too.
template <bool QK_TC, bool PV_TC, int BT, int ST, int SP = 0>
__global__ void __launch_bounds__(kAttnThreads, (BT * ST <= 32) ? 2 : 1)
    attn_global_tc_kernel(const float* __restrict__ q, const uint8_t* __restrict__ vc, const float* __restrict__ kw,
                          const float* __restrict__ ifreq, const int* __restrict__ pos_p, int splits,
                          float* __restrict__ part_o, float* __restrict__ part_ml) {
  using namespace gtc;
  constexpr int NKV = kGlobalKvHeads, NT = BT / 8, KRS = kr_stride<QK_TC>();
  using KrT = std::conditional_t<QK_TC, __half, float>;
  extern __shared__ __align__(16) uint8_t gtc_smem[];
  __half* Vs = reinterpret_cast<__half*>(gtc_smem);
  KrT* Kr = reinterpret_cast<KrT*>(gtc_smem + sizeof(__half) * ST * BT * SD);
  static_assert(SP == 0 || (QK_TC && PV_TC), "split operands need both products on tensor cores");
  KrT* Krl = Kr + BT * KRS;  // SP >= 1: low halves of the rotated K
  float* Sp = reinterpret_cast<float*>(gtc_smem + sizeof(__half) * ST * BT * SD +
                                       sizeof(KrT) * BT * KRS * (SP ? 2 : 1));
  const int kvh = blockIdx.x, split = blockIdx.y;
  const int n = *pos_p + 1;
  const int chunk = (n + splits - 1) / splits, start = split * chunk;
  const int len = max(0, min(n, start + chunk) - start);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, qd = lane & 3, g = lane >> 2;
  const bool rotw = warp == 0 || warp == NW / 2;
  const int d0 = warp * DW;
  const float* qg = q + (kvh * G + g) * D;

  // q' of this thread's head, own dims: QK_TC as A fragments (a0 / a2 per 16-dim step), else 64 floats
  uint32_t qa[4][2], ql[SP ? 4 : 1][2];
  float qf[QK_TC ? 1 : DW];
  if constexpr (QK_TC) {
#pragma unroll
    for (int kk = 0; kk < 4; kk++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int d = d0 + 16 * kk + 8 * h + 2 * qd;
        const float a = rotw ? qg[d] : qg[d] * kw[d], b = rotw ? qg[d + 1] : qg[d + 1] * kw[d + 1];
        qa[kk][h] = tc::pack_h2(a, b);
        if constexpr (SP > 0) {
          const __half2 hi = __floats2half2_rn(a, b);
          ql[kk][h] = tc::pack_h2(a - __low2float(hi), b - __high2float(hi));
        }
      }
  } else {
#pragma unroll
    for (int i = 0; i < DW; i++) qf[i] = rotw ? qg[d0 + i] : qg[d0 + i] * kw[d0 + i];
  }
  // rotated-K rebuild: thread -> pair r (fixed), rows j0, j0 + 4, ...
  const int rr = tid % kRot, rj0 = tid / kRot;
  const float wr0 = kw[rr], wr1 = kw[H + rr], fr = ifreq[rr];

  float m = -INFINITY, l = 0.0f, o[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int e = 0; e < 4; e++) o[j][e] = 0.0f;

  const int ntiles = (len + BT - 1) / BT;
  const __half* vbase = reinterpret_cast<const __half*>(vc) + static_cast<size_t>(kvh) * D;
  auto load_tile = [&](int tile) {
    __half* dst = Vs + (tile % ST) * BT * SD;
#pragma unroll
    for (int i = tid; i < BT * (D / 8); i += kAttnThreads) {
      const int j = i / (D / 8), c = i % (D / 8), t = tile * BT + j;
      const bool ok = t < len;
      const __half* src = vbase + static_cast<size_t>(ok ? start + t : 0) * NKV * D + 8 * c;
      tc::cp_async16(dst + j * SD + 8 * c, src, ok);
    }
  };
#pragma unroll
  for (int s = 0; s < ST - 1; s++) {
    if (s < ntiles) load_tile(s);
    tc::cp_async_commit();
  }
  for (int it = 0; it < ntiles; it++) {
    tc::cp_async_wait<ST - 2>();
    __syncthreads();  // tile `it` visible; every warp is done with tile it - 1 (its stage, Kr, Sp)
    if (it + ST - 1 < ntiles) load_tile(it + ST - 1);
    tc::cp_async_commit();
    const __half* V = Vs + (it % ST) * BT * SD;
    const int valid = min(BT, len - it * BT);
    // 1. rotated K of the tile (fp32 rope of V * k_norm, as the reference K write)
#pragma unroll
    for (int j = rj0; j < BT; j += kAttnThreads / kRot) {
      const float x = __half2float(V[j * SD + rr]) * wr0, y = __half2float(V[j * SD + H + rr]) * wr1;
      float sn, cs;
      rope_sincos(static_cast<float>(start + it * BT + j) * fr, &sn, &cs);
      const float k1 = x * cs - y * sn, k2 = y * cs + x * sn;
      if constexpr (QK_TC) {
        const __half h1 = __float2half_rn(k1), h2 = __float2half_rn(k2);
        Kr[j * KRS + rr] = h1;
        Kr[j * KRS + kRot + rr] = h2;
        if constexpr (SP > 0) {
          Krl[j * KRS + rr] = __float2half_rn(k1 - __half2float(h1));
          Krl[j * KRS + kRot + rr] = __float2half_rn(k2 - __half2float(h2));
        }
      } else {
        Kr[j * KRS + rr] = k1;
        Kr[j * KRS + kRot + rr] = k2;
      }
    }
    __syncthreads();
    // 2. partial scores over the warp's dims: s[nt][e] = S_w[g][8 nt + 2 qd + e]
    float s[NT][2];
    if constexpr (QK_TC) {
      float c[NT][4];
#pragma unroll
      for (int nt = 0; nt < NT; nt++) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.0f;
      const __half* src = rotw ? reinterpret_cast<const __half*>(Kr) + (warp ? kRot : 0) : V + d0;
      const int stride = rotw ? KRS : SD;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const uint32_t a[4] = {qa[kk][0], SP ? ql[kk][0] : 0u, qa[kk][1], SP ? ql[kk][1] : 0u};
#pragma unroll
        for (int np = 0; np < NT / 2; np++) {
          uint32_t b[4];
          tc::ldsm_x4(b, src + (16 * np + (lane & 7) + ((lane >> 4) << 3)) * stride + 16 * kk + ((lane >> 3) & 1) * 8);
          tc::mma(c[2 * np], a, b[0], b[1]);
          tc::mma(c[2 * np + 1], a, b[2], b[3]);
          if constexpr (SP > 0) {
            if (rotw) {  // + (q_hi; q_lo) x K_lo
              uint32_t bl[4];
              tc::ldsm_x4(bl, reinterpret_cast<const __half*>(Krl) + (warp ? kRot : 0) +
                                  (16 * np + (lane & 7) + ((lane >> 4) << 3)) * KRS + 16 * kk + ((lane >> 3) & 1) * 8);
              tc::mma(c[2 * np], a, bl[0], bl[1]);
              tc::mma(c[2 * np + 1], a, bl[2], bl[3]);
            }
          }
        }
      }
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        s[nt][0] = SP ? c[nt][0] + c[nt][2] : c[nt][0];
        s[nt][1] = SP ? c[nt][1] + c[nt][3] : c[nt][1];
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int t = 8 * nt + 2 * qd + e;
          float acc = 0.0f;
          if (rotw) {
            const float* kr = reinterpret_cast<const float*>(Kr) + t * KRS + (warp ? kRot : 0);
#pragma unroll
            for (int i = 0; i < DW; i += 4) {
              const float4 k4 = *reinterpret_cast<const float4*>(kr + i);
              acc += qf[i] * k4.x + qf[i + 1] * k4.y + qf[i + 2] * k4.z + qf[i + 3] * k4.w;
            }
          } else {
            const __half* vr = V + t * SD + d0;
#pragma unroll
            for (int i = 0; i < DW; i += 8) {
              const uint4 raw = *reinterpret_cast<const uint4*>(vr + i);
              const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
              for (int u = 0; u < 4; u++) {
                const float2 f = __half22float2(h2[u]);
                acc += qf[i + 2 * u] * f.x + qf[i + 2 * u + 1] * f.y;
              }
            }
          }
          s[nt][e] = acc;
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
      *reinterpret_cast<float2*>(Sp + (warp * G + g) * BT + 8 * nt + 2 * qd) = make_float2(s[nt][0], s[nt][1]);
    __syncthreads();
    // 3. full scores (fixed order over the warps), online softmax of head g
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      float2 acc = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int w = 0; w < NW; w++) {
        const float2 v = *reinterpret_cast<const float2*>(Sp + (w * G + g) * BT + 8 * nt + 2 * qd);
        acc.x += v.x;
        acc.y += v.y;
      }
      const int t = 8 * nt + 2 * qd;
      s[nt][0] = t < valid ? acc.x : -INFINITY;
      s[nt][1] = t + 1 < valid ? acc.y : -INFINITY;
      mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float mn = fmaxf(m, mx), corr = __expf(m - mn);
    m = mn;
    float ls = 0.0f;
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        s[nt][e] = __expf(s[nt][e] - mn);
        ls += s[nt][e];
      }
    l = l * corr + ls;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      o[j][0] *= corr;
      o[j][1] *= corr;
      if constexpr (SP > 1) {
        o[j][2] *= corr;
        o[j][3] *= corr;
      }
    }
    // 4. O[g][d0 + 8 j + 2 qd + e] += sum_t P[g][t] V[t][d]
    if constexpr (PV_TC) {
#pragma unroll
      for (int ks = 0; ks < BT / 16; ks++) {
        uint32_t a[4] = {tc::pack_h2(s[2 * ks][0], s[2 * ks][1]), 0u, tc::pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]), 0u};
        if constexpr (SP > 1) {  // P_lo in rows 8-15
          const __half2 h0 = *reinterpret_cast<const __half2*>(&a[0]), h1 = *reinterpret_cast<const __half2*>(&a[2]);
          a[1] = tc::pack_h2(s[2 * ks][0] - __low2float(h0), s[2 * ks][1] - __high2float(h0));
          a[3] = tc::pack_h2(s[2 * ks + 1][0] - __low2float(h1), s[2 * ks + 1][1] - __high2float(h1));
        }
#pragma unroll
        for (int jp = 0; jp < 4; jp++) {
          uint32_t b[4];
          tc::ldsm_x4_t(b, V + (16 * ks + (lane & 7) + ((lane >> 3) & 1) * 8) * SD + d0 + 16 * jp + (lane >> 4) * 8);
          tc::mma(o[2 * jp], a, b[0], b[1]);
          tc::mma(o[2 * jp + 1], a, b[2], b[3]);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < NT; nt++)
#pragma unroll
        for (int sq = 0; sq < 4; sq++) {
          const int src = (lane & ~3) | sq;
          const float p0 = __shfl_sync(0xffffffffu, s[nt][0], src), p1 = __shfl_sync(0xffffffffu, s[nt][1], src);
          const int t = 8 * nt + 2 * sq;
#pragma unroll
          for (int j = 0; j < 8; j++) {
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(V + t * SD + d0 + 8 * j + 2 * qd));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(V + (t + 1) * SD + d0 + 8 * j + 2 * qd));
            o[j][0] += p0 * v0.x + p1 * v1.x;
            o[j][1] += p0 * v0.y + p1 * v1.y;
          }
        }
    }
  }
  tc::cp_async_wait<0>();
  l += __shfl_xor_sync(0xffffffffu, l, 1);
  l += __shfl_xor_sync(0xffffffffu, l, 2);
  const size_t pidx = (static_cast<size_t>(kvh) * splits + split) * G + g;
#pragma unroll
  for (int j = 0; j < 8; j++)
    *reinterpret_cast<float2*>(part_o + pidx * D + d0 + 8 * j + 2 * qd) =
        SP > 1 ? make_float2(o[j][0] + o[j][2], o[j][1] + o[j][3]) : make_float2(o[j][0], o[j][1]);
  if (warp == 0 && qd == 0) {
    part_ml[pidx * 2 + 0] = m;
    part_ml[pidx * 2 + 1] = l;
  }
}

// variant: 0 off, 1 = fp16 QK (tensor cores) + fp32 PV, 2 = fp32 QK + fp16 PV (tensor cores), 3 = both on tensor
// cores, 4 = the same kernel structure in fp32 only (control), 5 = both on tensor cores with q' / rotated K as fp16
// hi + lo (split), 6 = 5 + P as hi + lo (split2); the lo halves ride in the unused mma rows 8-15. Env G4_GDEC_TC (0..6 or off / qk / pv / both / fp32 / split / split2),
// G4_GDEC_TC_BT (16 / 32), G4_GDEC_TC_ST (2..4).
static int g_gtc = -1, g_gtc_bt = 16, g_gtc_st = 2;  // bt 16 st 2 = 2 blocks per SM: fastest (bench_kv gdec tc)
void set_global_decode_tc(int variant, int bt, int st) {
  g_gtc = variant;
  g_gtc_bt = bt;
  g_gtc_st = st;
}
static int global_decode_tc() {
  if (g_gtc < 0) {
    const char* e = std::getenv("G4_GDEC_TC");
    const std::string v = e && *e ? e : "6";  // default: split2 (promoted; G4_GDEC_TC=0 = v2)
    g_gtc = v == "qk" || v == "1"       ? 1
            : v == "pv" || v == "2"     ? 2
            : v == "both" || v == "3"   ? 3
            : v == "fp32" || v == "4"   ? 4
            : v == "split" || v == "5"  ? 5
            : v == "split2" || v == "6" ? 6
                                        : 0;
    if (const char* b = std::getenv("G4_GDEC_TC_BT")) g_gtc_bt = std::atoi(b);
    if (const char* s = std::getenv("G4_GDEC_TC_ST")) g_gtc_st = std::atoi(s);
  }
  return g_gtc;
}
using GtcKernel = void (*)(const float*, const uint8_t*, const float*, const float*, const int*, int, float*, float*);
template <bool QK, bool PV, int SP = 0>
static GtcKernel gtc_pick(int bt, int st) {
  if (bt <= 16)
    return st >= 4 ? attn_global_tc_kernel<QK, PV, 16, 4, SP>
           : st == 3 ? attn_global_tc_kernel<QK, PV, 16, 3, SP>
                     : attn_global_tc_kernel<QK, PV, 16, 2, SP>;
  return attn_global_tc_kernel<QK, PV, 32, 2, SP>;
}
struct GtcLaunch {
  GtcKernel k;
  size_t smem;
  int splits;
};
static GtcLaunch gtc_launch(int variant) {
  const int bt = g_gtc_bt <= 16 ? 16 : 32, st = bt == 32 ? 2 : std::max(2, std::min(4, g_gtc_st));
  const bool qk = variant == 1 || variant == 3 || variant >= 5, pv = variant == 2 || variant == 3 || variant >= 5;
  GtcKernel k = variant == 5   ? gtc_pick<true, true, 1>(bt, st)
                : variant == 6 ? gtc_pick<true, true, 2>(bt, st)
                : qk ? (pv ? gtc_pick<true, true>(bt, st) : gtc_pick<true, false>(bt, st))
                     : (pv ? gtc_pick<false, true>(bt, st) : gtc_pick<false, false>(bt, st));
  const size_t smem = qk ? gtc::smem<true>(bt, st, variant >= 5) : gtc::smem<false>(bt, st);
  static std::vector<std::pair<GtcKernel, int>> occ;  // blocks per SM, cached per kernel
  int per_sm = 0;
  for (auto& [kk, b] : occ)
    if (kk == k) per_sm = b;
  if (!per_sm) {
    CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, kAttnThreads, smem));
    ENGINE_CHECK(per_sm > 0, "tensor-core global decode: no occupancy (smem %zu)", smem);
    occ.push_back({k, per_sm});
  }
  int sms = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  int splits = std::max(1, std::min(kMaxGlobalSplits, per_sm * sms / kGlobalKvHeads));
  if (g_gsplits > 0) splits = std::min(kMaxGlobalSplits, g_gsplits);
  return {k, smem, splits};
}

// single-pass global decode: positions loaded together per warp (attn_global_kernel PF); G4_GDEC_PF or setter
static int g_gdec_pf = -1;
void set_global_decode_pf(int pf) { g_gdec_pf = pf; }
static int global_decode_pf() {
  if (g_gdec_pf < 0) {
    const char* e = std::getenv("G4_GDEC_PF");
    g_gdec_pf = e && *e ? std::atoi(e) : 1;
  }
  return g_gdec_pf;
}
template <int MODE>
static auto global_decode_kernel(int pf) {
  return pf >= 4 ? attn_global_kernel<MODE, 4> : pf == 2 ? attn_global_kernel<MODE, 2> : attn_global_kernel<MODE, 1>;
}

void attention_decode(const float* q, const uint8_t* k_cache, const uint8_t* v_cache, const int* pos, int D, int n_kv,
                      int window, int ring, float* work, float* out, cudaStream_t s, const float* k_norm,
                      const float* inv_freq) {
  const int G = kHeads / n_kv;
  if (!window && g_global_kv == 2 && global_decode_tc()) {  // experimental tensor-core kernel (V-only cache)
    ENGINE_CHECK(k_norm && inv_freq, "global KV mode 2 needs k_norm and inv_freq");
    global_splits();  // reads G4_GDEC_SPLITS
    const GtcLaunch L = gtc_launch(g_gtc);
    float* part_ml = work;
    float* part_o = work + size_t(n_kv) * L.splits * G * 2;
    L.k<<<dim3(n_kv, L.splits), kAttnThreads, L.smem, s>>>(q, v_cache, k_norm, inv_freq, pos, L.splits, part_o,
                                                          part_ml);
    CUDA_CHECK_LAST();
    attn_merge_kernel<<<kHeads, D / 2, 0, s>>>(part_o, part_ml, D, G, L.splits, out);
    CUDA_CHECK_LAST();
    return;
  }
  // the single-pass global kernels take any split count; the two-pass split kernel's shared memory is sized for 32
  const bool single = !window && (g_global_kv != 0 || (global_single_pass() && !g_kv_fp8));
  const int splits = window ? kLocalSplits : single ? global_splits() : kGlobalSplits;
  const int span = window ? window : g_max_ctx;
  const int max_chunk = (span + splits - 1) / splits;
  float* part_ml = work;
  float* part_o = work + size_t(n_kv) * splits * G * 2;
  dim3 grid(n_kv, splits);
  const bool f8 = g_kv_fp8;
  if (window) {
    auto kern = f8 ? attn_split_kernel<kLocalHeadDim, kHeads / kLocalKvHeads, true>
                   : attn_split_kernel<kLocalHeadDim, kHeads / kLocalKvHeads, false>;
    kern<<<grid, kAttnThreads, attn_smem(D, G, max_chunk), s>>>(q, k_cache, v_cache, pos, n_kv, window, ring, splits,
                                                                max_chunk, part_o, part_ml);
  } else if (g_global_kv != 0 || (global_single_pass() && !f8)) {
    ENGINE_CHECK(g_global_kv == 0 || (k_norm && inv_freq), "global KV mode %d needs k_norm and inv_freq", g_global_kv);
    const int pf = global_decode_pf();
    if (global_decode_v2()) {
      auto kern = g_global_kv == 1   ? global_decode2_kernel<1>(g_gdec_gh, pf)
                  : g_global_kv == 2 ? global_decode2_kernel<2>(g_gdec_gh, pf)
                                     : global_decode2_kernel<0>(g_gdec_gh, pf);
      kern<<<grid, kAttnThreads, 0, s>>>(q, k_cache, v_cache, k_norm, inv_freq, pos, splits, part_o, part_ml);
    } else {
      auto kern = g_global_kv == 1   ? global_decode_kernel<1>(pf)
                  : g_global_kv == 2 ? global_decode_kernel<2>(pf)
                                     : global_decode_kernel<0>(pf);
      kern<<<grid, kAttnThreads, 0, s>>>(q, k_cache, v_cache, k_norm, inv_freq, pos, splits, part_o, part_ml);
    }
  } else {
    ENGINE_CHECK(attn_smem(D, G, max_chunk) <= static_cast<size_t>(g_smem_optin),
                 "context %d is too long for the two-pass global attention fallback (KV mode 0 with fp8 KV or "
                 "G4_GLOBAL_SINGLE=0); use --global-kv 1 or 2", g_max_ctx);
    auto kern = f8 ? attn_split_kernel<kGlobalHeadDim, kHeads / kGlobalKvHeads, true>
                   : attn_split_kernel<kGlobalHeadDim, kHeads / kGlobalKvHeads, false>;
    kern<<<grid, kAttnThreads, attn_smem(D, G, max_chunk), s>>>(q, k_cache, v_cache, pos, n_kv, window, ring, splits,
                                                                max_chunk, part_o, part_ml);
  }
  CUDA_CHECK_LAST();
  attn_merge_kernel<<<kHeads, D / 2, 0, s>>>(part_o, part_ml, D, G, splits, out);
  CUDA_CHECK_LAST();
}

void init_kernels(int max_ctx) {
  g_max_ctx = max_ctx;
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&g_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  int gmax = (max_ctx + kGlobalSplits - 1) / kGlobalSplits;
  int lmax = (kWindow + kLocalSplits - 1) / kLocalSplits;
  // the two-pass global split kernel (KV mode 0 fallback only) stages a whole 1/32 slice of scores in shared memory:
  // above ~84K positions that exceeds the per-block limit, so it is capped here and the fallback refuses to run there
  // (the single-pass / tensor-core kernels of modes 1 and 2 have no context limit)
  const int gsmem = static_cast<int>(
      std::min<size_t>(attn_smem(kGlobalHeadDim, kHeads / kGlobalKvHeads, gmax), static_cast<size_t>(g_smem_optin)));
  auto setup = [&](auto f8_tag) {
    constexpr bool F8 = decltype(f8_tag)::value;
    CUDA_CHECK(cudaFuncSetAttribute(attn_split_kernel<kGlobalHeadDim, kHeads / kGlobalKvHeads, F8>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, gsmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_split_kernel<kLocalHeadDim, kHeads / kLocalKvHeads, F8>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(attn_smem(kLocalHeadDim, kHeads / kLocalKvHeads, lmax))));
    CUDA_CHECK(cudaFuncSetAttribute(G4_LOCAL_PREFILL(F8), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(prefill_smem(kLocalHeadDim, 32, 32))));
    CUDA_CHECK(cudaFuncSetAttribute(G4_GLOBAL_PREFILL(F8), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(prefill_smem(kGlobalHeadDim, 16, 16))));
    CUDA_CHECK(cudaFuncSetAttribute(G4_LOCAL_PREFILL_TC(F8), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(prefill_tc_smem(kLocalHeadDim, 64, 32))));
  };
  setup(std::false_type{});
  setup(std::true_type{});
  auto set_lpf = [](auto rows_tag, auto bk_tag) {
    constexpr int R = decltype(rows_tag)::value, BK = decltype(bk_tag)::value;
    CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_local_pipe_kernel<R, 2, BK>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(lpf::smem(R, 2, BK))));
    CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_local_pipe_kernel<R, 3, BK>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(lpf::smem(R, 3, BK))));
  };
  set_lpf(std::integral_constant<int, 32>{}, std::integral_constant<int, 16>{});
  set_lpf(std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{});
  set_lpf(std::integral_constant<int, 64>{}, std::integral_constant<int, 16>{});
  set_lpf(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{});
  // global tensor-core prefill: every (fp8, KV mode, query tile) instance
  auto set_gpf = [](auto f8_tag, auto km_tag, auto rows_tag) {
    constexpr bool F8 = decltype(f8_tag)::value;
    constexpr int KM = decltype(km_tag)::value, ROWS = decltype(rows_tag)::value;
    CUDA_CHECK(cudaFuncSetAttribute(G4_GLOBAL_PREFILL_TC(F8, KM, ROWS, false),
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(prefill_tc_smem(kGlobalHeadDim, ROWS, 16, KM))));
    if constexpr (gpf_xs_fits<KM, ROWS>())
      CUDA_CHECK(cudaFuncSetAttribute(G4_GLOBAL_PREFILL_TC(F8, KM, ROWS, true),
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(prefill_tc_smem(kGlobalHeadDim, ROWS, 16, KM, true))));
    if constexpr (!F8) {
      auto set_pipe = [](auto st_tag) {
        constexpr int S = decltype(st_tag)::value;
        if constexpr (gpf::pipe_fits<KM, ROWS, S>())
          CUDA_CHECK(cudaFuncSetAttribute(attn_prefill_global_pipe_kernel<ROWS, KM, S>,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(gpf::pipe_smem(ROWS, KM, S))));
      };
      set_pipe(std::integral_constant<int, 2>{});
      set_pipe(std::integral_constant<int, 3>{});
      set_pipe(std::integral_constant<int, 4>{});
    }
  };
  auto set_rows = [&](auto f8_tag, auto km_tag) {
    set_gpf(f8_tag, km_tag, std::integral_constant<int, 32>{});
    set_gpf(f8_tag, km_tag, std::integral_constant<int, 48>{});
    set_gpf(f8_tag, km_tag, std::integral_constant<int, 64>{});
  };
  set_rows(std::true_type{}, std::integral_constant<int, 0>{});
  set_rows(std::false_type{}, std::integral_constant<int, 0>{});
  set_rows(std::false_type{}, std::integral_constant<int, 1>{});
  set_rows(std::false_type{}, std::integral_constant<int, 2>{});
}

// ---------------------------------------------------------------- routing (one warp)
// Each lane holds 4 of the 128 probabilities (expert lane + 32j); 8 rounds of warp argmax pick the top-8
// (ties -> lower expert index, matching the reference's stable sort).
__global__ void route_topk_kernel(const float* __restrict__ logits, const float* __restrict__ pes,
                                  int* __restrict__ ids, float* __restrict__ wts) {
  const int lane = threadIdx.x;
  logits += static_cast<size_t>(blockIdx.x) * kExperts;  // one warp (block) per token
  ids += blockIdx.x * kTopK;
  wts += blockIdx.x * kTopK;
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

void route_topk(const float* logits, const float* per_expert_scale, int* ids, float* weights, cudaStream_t s, int T) {
  if (T <= 0) return;
  route_topk_kernel<<<T, 32, 0, s>>>(logits, per_expert_scale, ids, weights);
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- layer-major prefill helpers
__global__ void moe_wave_scatter_kernel(const float* __restrict__ y, const int* __restrict__ utok,
                                        const int* __restrict__ uoff, const int* __restrict__ plist,
                                        const float* __restrict__ pw, float* __restrict__ acc) {
  const int u = blockIdx.x;
  const int j0 = uoff[u], j1 = uoff[u + 1];
  float* dst = acc + static_cast<size_t>(utok[u]) * kHidden;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    float v = 0.0f;
    for (int j = j0; j < j1; j++) v += pw[j] * y[static_cast<size_t>(plist[j]) * kHidden + i];
    dst[i] += v;
  }
}

void moe_wave_scatter(const float* y, const int* utok, const int* uoff, const int* plist, const float* pw, int U,
                      float* acc, cudaStream_t s) {
  if (U <= 0) return;
  moe_wave_scatter_kernel<<<U, 256, 0, s>>>(y, utok, uoff, plist, pw, acc);
  CUDA_CHECK_LAST();
}

__global__ void ffn_combine_rows2_kernel(float* __restrict__ x, const float* __restrict__ m,
                                         const float* __restrict__ w1, const float* __restrict__ moe_a,
                                         const float* __restrict__ moe_b, const float* __restrict__ w2,
                                         const float* __restrict__ w_post, const float* __restrict__ layer_scale) {
  __shared__ float red[32];
  __shared__ float tmp[kHidden];
  __shared__ float moe[kHidden];
  const size_t t = blockIdx.x;
  x += t * kHidden;
  m += t * kHidden;
  if (moe_a) moe_a += t * kHidden;
  moe_b += t * kHidden;
  float s1 = 0.0f, s2 = 0.0f;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    float v = moe_a ? moe_a[i] + moe_b[i] : moe_b[i];
    moe[i] = v;
    s1 += m[i] * m[i];
    s2 += v * v;
  }
  float r1 = rsqrtf(block_sum(s1, red) / kHidden + kEps);
  float r2 = rsqrtf(block_sum(s2, red) / kHidden + kEps);
  float s3 = 0.0f;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    float v = m[i] * r1 * w1[i] + moe[i] * r2 * w2[i];
    tmp[i] = v;
    s3 += v * v;
  }
  float r3 = rsqrtf(block_sum(s3, red) / kHidden + kEps);
  float ls = *layer_scale;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) x[i] = (x[i] + tmp[i] * r3 * w_post[i]) * ls;
}

void ffn_combine_rows2(float* x, const float* m, const float* w1, const float* moe_a, const float* moe_b,
                       const float* w2, const float* w_post, const float* layer_scale, int T, cudaStream_t s) {
  if (T <= 0) return;
  ffn_combine_rows2_kernel<<<T, 1024, 0, s>>>(x, m, w1, moe_a, moe_b, w2, w_post, layer_scale);
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- prefill combine
// Per token t: moe = cpu_moe[t] + sum_k (flat[t][k] >= 0 ? w[t][k] * y_flat[flat[t][k]] : 0) in fixed k order;
// x[t] = (x[t] + rms(rms(m[t])*w1 + rms(moe)*w2) * w_post) * (*layer_scale)
__global__ void ffn_combine_rows_kernel(float* __restrict__ x, const float* __restrict__ m,
                                        const float* __restrict__ w1, const float* __restrict__ cpu_moe,
                                        const float* __restrict__ y_flat, const int* __restrict__ flat,
                                        const float* __restrict__ wts, const float* __restrict__ w2,
                                        const float* __restrict__ w_post, const float* __restrict__ layer_scale) {
  __shared__ float red[32];
  __shared__ float tmp[kHidden];
  __shared__ float moe[kHidden];
  __shared__ int fl[kTopK];
  __shared__ float fw[kTopK];
  const size_t t = blockIdx.x;
  x += t * kHidden;
  m += t * kHidden;
  cpu_moe += t * kHidden;
  if (threadIdx.x < kTopK) {
    fl[threadIdx.x] = flat[t * kTopK + threadIdx.x];
    fw[threadIdx.x] = wts[t * kTopK + threadIdx.x];
  }
  __syncthreads();
  float s1 = 0.0f, s2 = 0.0f;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    float v = cpu_moe[i];
#pragma unroll
    for (int k = 0; k < kTopK; k++)
      if (fl[k] >= 0) v += fw[k] * y_flat[static_cast<size_t>(fl[k]) * kHidden + i];
    moe[i] = v;
    s1 += m[i] * m[i];
    s2 += v * v;
  }
  float r1 = rsqrtf(block_sum(s1, red) / kHidden + kEps);
  float r2 = rsqrtf(block_sum(s2, red) / kHidden + kEps);
  float s3 = 0.0f;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    float v = m[i] * r1 * w1[i] + moe[i] * r2 * w2[i];
    tmp[i] = v;
    s3 += v * v;
  }
  float r3 = rsqrtf(block_sum(s3, red) / kHidden + kEps);
  float ls = *layer_scale;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) x[i] = (x[i] + tmp[i] * r3 * w_post[i]) * ls;
}

void ffn_combine_rows(float* x, const float* m, const float* w1, const float* cpu_moe, const float* y_flat,
                      const int* flat, const float* weights, const float* w2, const float* w_post,
                      const float* layer_scale, int T, cudaStream_t s) {
  if (T <= 0) return;
  ffn_combine_rows_kernel<<<T, 1024, 0, s>>>(x, m, w1, cpu_moe, y_flat, flat, weights, w2, w_post, layer_scale);
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- GPU-resident experts
constexpr int kMoeWarps = 8;

__global__ void moe_gate_up_kernel(const uint8_t* __restrict__ pool, size_t stride, const int* __restrict__ slot_map,
                                   const int* __restrict__ ids, const float* __restrict__ x, float* __restrict__ act) {
  const int k = blockIdx.y;
  const int slot = slot_map[ids[k]];
  if (slot < 0) return;
  constexpr int nb = kHidden / 32;
  __shared__ float xs[nb * 33];
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) xs[(i >> 5) * 33 + (i & 31)] = x[i];
  __syncthreads();
  const int row = blockIdx.x * kMoeWarps + (threadIdx.x >> 5);
  if (row >= 2 * kExpertFF) return;
  const uint8_t* base = pool + static_cast<size_t>(slot) * stride;
  float acc = engine::cuda::q4s_row_dot(base + kGuQs + static_cast<size_t>(row) * nb * 16,
                                        reinterpret_cast<const __half*>(base + kGuD) + static_cast<size_t>(row) * nb,
                                        nb, xs);
  if ((threadIdx.x & 31) == 0) act[k * 2 * kExpertFF + row] = acc;
}

__global__ void moe_down_kernel(const uint8_t* __restrict__ pool, size_t stride, const int* __restrict__ slot_map,
                                const int* __restrict__ ids, const float* __restrict__ act, float* __restrict__ y) {
  const int k = blockIdx.y;
  const int slot = slot_map[ids[k]];
  if (slot < 0) return;
  constexpr int nb = kExpertFF / 32;
  __shared__ float as[nb * 33];
  const float* g = act + k * 2 * kExpertFF;
  for (int i = threadIdx.x; i < kExpertFF; i += blockDim.x)
    as[(i >> 5) * 33 + (i & 31)] = engine::cuda::gelu_tanh(g[i]) * g[kExpertFF + i];
  __syncthreads();
  const int row = blockIdx.x * kMoeWarps + (threadIdx.x >> 5);
  if (row >= kHidden) return;
  const uint8_t* base = pool + static_cast<size_t>(slot) * stride;
  float acc = engine::cuda::q4s_row_dot(base + kDnQs + static_cast<size_t>(row) * nb * 16,
                                        reinterpret_cast<const __half*>(base + kDnD) + static_cast<size_t>(row) * nb,
                                        nb, as);
  if ((threadIdx.x & 31) == 0) y[k * kHidden + row] = acc;
}

// R rows per warp (q4s_rows_dot): R x the loads in flight and an R x smaller per-block prologue (staging x / the GELU
// of the 704 activations is done once per 32 rows instead of once per 8); bitwise-identical rows.
constexpr int kMoeRows = 4;

__global__ void moe_gate_up_rows_kernel(const uint8_t* __restrict__ pool, size_t stride,
                                        const int* __restrict__ slot_map, const int* __restrict__ ids,
                                        const float* __restrict__ x, float* __restrict__ act) {
  const int k = blockIdx.y;
  const int slot = slot_map[ids[k]];
  if (slot < 0) return;
  constexpr int nb = kHidden / 32, rows = 2 * kExpertFF;
  __shared__ float xs[nb * 33];
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) xs[(i >> 5) * 33 + (i & 31)] = x[i];
  __syncthreads();
  const int row0 = (blockIdx.x * kMoeWarps + (threadIdx.x >> 5)) * kMoeRows;
  if (row0 >= rows) return;
  const uint8_t* base = pool + static_cast<size_t>(slot) * stride;
  const uint8_t* q[kMoeRows];
  const __half* d[kMoeRows];
#pragma unroll
  for (int i = 0; i < kMoeRows; i++) {
    const int r = min(row0 + i, rows - 1);
    q[i] = base + kGuQs + static_cast<size_t>(r) * nb * 16;
    d[i] = reinterpret_cast<const __half*>(base + kGuD) + static_cast<size_t>(r) * nb;
  }
  float o[kMoeRows];
  engine::cuda::q4s_rows_dot<kMoeRows>(q, d, nb, xs, o);
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int i = 0; i < kMoeRows; i++)
      if (row0 + i < rows) act[k * 2 * kExpertFF + row0 + i] = o[i];
  }
}

__global__ void moe_down_rows_kernel(const uint8_t* __restrict__ pool, size_t stride, const int* __restrict__ slot_map,
                                     const int* __restrict__ ids, const float* __restrict__ act,
                                     float* __restrict__ y) {
  const int k = blockIdx.y;
  const int slot = slot_map[ids[k]];
  if (slot < 0) return;
  constexpr int nb = kExpertFF / 32;
  __shared__ float as[nb * 33];
  const float* g = act + k * 2 * kExpertFF;
  for (int i = threadIdx.x; i < kExpertFF; i += blockDim.x)
    as[(i >> 5) * 33 + (i & 31)] = engine::cuda::gelu_tanh(g[i]) * g[kExpertFF + i];
  __syncthreads();
  const int row0 = (blockIdx.x * kMoeWarps + (threadIdx.x >> 5)) * kMoeRows;
  if (row0 >= kHidden) return;
  const uint8_t* base = pool + static_cast<size_t>(slot) * stride;
  const uint8_t* q[kMoeRows];
  const __half* d[kMoeRows];
#pragma unroll
  for (int i = 0; i < kMoeRows; i++) {
    const int r = min(row0 + i, kHidden - 1);
    q[i] = base + kDnQs + static_cast<size_t>(r) * nb * 16;
    d[i] = reinterpret_cast<const __half*>(base + kDnD) + static_cast<size_t>(r) * nb;
  }
  float o[kMoeRows];
  engine::cuda::q4s_rows_dot<kMoeRows>(q, d, nb, as, o);
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int i = 0; i < kMoeRows; i++)
      if (row0 + i < kHidden) y[k * kHidden + row0 + i] = o[i];
  }
}

// ---- configurable launch (warps per block, rows per warp): bitwise identical to the kernels above ----
template <int WARPS, int R>
__global__ void __launch_bounds__(WARPS * 32) moe_gate_up_cfg_kernel(const uint8_t* __restrict__ pool, size_t stride,
                                                                      const int* __restrict__ slot_map,
                                                                      const int* __restrict__ ids,
                                                                      const float* __restrict__ x,
                                                                      float* __restrict__ act) {
  const int k = blockIdx.y;
  const int slot = slot_map[ids[k]];
  if (slot < 0) return;
  constexpr int nb = kHidden / 32, rows = 2 * kExpertFF;
  __shared__ float xs[nb * 33];
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) xs[(i >> 5) * 33 + (i & 31)] = x[i];
  __syncthreads();
  const int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R;
  if (row0 >= rows) return;
  const uint8_t* base = pool + static_cast<size_t>(slot) * stride;
  const uint8_t* q[R];
  const __half* d[R];
#pragma unroll
  for (int i = 0; i < R; i++) {
    const int r = min(row0 + i, rows - 1);
    q[i] = base + kGuQs + static_cast<size_t>(r) * nb * 16;
    d[i] = reinterpret_cast<const __half*>(base + kGuD) + static_cast<size_t>(r) * nb;
  }
  float o[R];
  if constexpr (R == 1) o[0] = engine::cuda::q4s_row_dot(q[0], d[0], nb, xs);
  else engine::cuda::q4s_rows_dot<R>(q, d, nb, xs, o);
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int i = 0; i < R; i++)
      if (row0 + i < rows) act[k * 2 * kExpertFF + row0 + i] = o[i];
  }
}

template <int WARPS, int R>
__global__ void __launch_bounds__(WARPS * 32) moe_down_cfg_kernel(const uint8_t* __restrict__ pool, size_t stride,
                                                                   const int* __restrict__ slot_map,
                                                                   const int* __restrict__ ids,
                                                                   const float* __restrict__ act,
                                                                   float* __restrict__ y) {
  const int k = blockIdx.y;
  const int slot = slot_map[ids[k]];
  if (slot < 0) return;
  constexpr int nb = kExpertFF / 32;
  __shared__ float as[nb * 33];
  const float* g = act + k * 2 * kExpertFF;
  for (int i = threadIdx.x; i < kExpertFF; i += blockDim.x)
    as[(i >> 5) * 33 + (i & 31)] = engine::cuda::gelu_tanh(g[i]) * g[kExpertFF + i];
  __syncthreads();
  const int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R;
  if (row0 >= kHidden) return;
  const uint8_t* base = pool + static_cast<size_t>(slot) * stride;
  const uint8_t* q[R];
  const __half* d[R];
#pragma unroll
  for (int i = 0; i < R; i++) {
    const int r = min(row0 + i, kHidden - 1);
    q[i] = base + kDnQs + static_cast<size_t>(r) * nb * 16;
    d[i] = reinterpret_cast<const __half*>(base + kDnD) + static_cast<size_t>(r) * nb;
  }
  float o[R];
  if constexpr (R == 1) o[0] = engine::cuda::q4s_row_dot(q[0], d[0], nb, as);
  else engine::cuda::q4s_rows_dot<R>(q, d, nb, as, o);
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int i = 0; i < R; i++)
      if (row0 + i < kHidden) y[k * kHidden + row0 + i] = o[i];
  }
}

template <int W1, int R1, int W2, int R2>
static void moe_gpu_launch(const uint8_t* pool, size_t stride, const int* slot_map_layer, const int* ids,
                           const float* x, float* act, float* y, cudaStream_t s) {
  dim3 g1((2 * kExpertFF + W1 * R1 - 1) / (W1 * R1), kTopK), g2((kHidden + W2 * R2 - 1) / (W2 * R2), kTopK);
  moe_gate_up_cfg_kernel<W1, R1><<<g1, W1 * 32, 0, s>>>(pool, stride, slot_map_layer, ids, x, act);
  CUDA_CHECK_LAST();
  moe_down_cfg_kernel<W2, R2><<<g2, W2 * 32, 0, s>>>(pool, stride, slot_map_layer, ids, act, y);
  CUDA_CHECK_LAST();
}

void moe_gpu_cfg(const MoeGpuConfig& c, const uint8_t* pool, size_t stride, const int* slot_map_layer, const int* ids,
                 const float* x, float* act, float* y, cudaStream_t s) {
  if (!pool) return;
  // gate/up and down are tuned independently: (warps, rows) in {4, 8, 16} x {1, 2, 4} each
#define G4_MOE_DN(W1, R1)                                                                                         \
  {                                                                                                               \
    if (c.dn_warps == 4 && c.dn_rows == 1) return moe_gpu_launch<W1, R1, 4, 1>(pool, stride, slot_map_layer, ids, x, act, y, s);   \
    if (c.dn_warps == 4 && c.dn_rows == 2) return moe_gpu_launch<W1, R1, 4, 2>(pool, stride, slot_map_layer, ids, x, act, y, s);   \
    if (c.dn_warps == 4 && c.dn_rows == 4) return moe_gpu_launch<W1, R1, 4, 4>(pool, stride, slot_map_layer, ids, x, act, y, s);   \
    if (c.dn_warps == 8 && c.dn_rows == 1) return moe_gpu_launch<W1, R1, 8, 1>(pool, stride, slot_map_layer, ids, x, act, y, s);   \
    if (c.dn_warps == 8 && c.dn_rows == 2) return moe_gpu_launch<W1, R1, 8, 2>(pool, stride, slot_map_layer, ids, x, act, y, s);   \
    if (c.dn_warps == 8 && c.dn_rows == 4) return moe_gpu_launch<W1, R1, 8, 4>(pool, stride, slot_map_layer, ids, x, act, y, s);   \
    if (c.dn_warps == 16 && c.dn_rows == 1) return moe_gpu_launch<W1, R1, 16, 1>(pool, stride, slot_map_layer, ids, x, act, y, s); \
    if (c.dn_warps == 16 && c.dn_rows == 2) return moe_gpu_launch<W1, R1, 16, 2>(pool, stride, slot_map_layer, ids, x, act, y, s); \
    if (c.dn_warps == 16 && c.dn_rows == 4) return moe_gpu_launch<W1, R1, 16, 4>(pool, stride, slot_map_layer, ids, x, act, y, s); \
  }
  if (c.gu_warps == 4 && c.gu_rows == 1) G4_MOE_DN(4, 1)
  if (c.gu_warps == 4 && c.gu_rows == 2) G4_MOE_DN(4, 2)
  if (c.gu_warps == 4 && c.gu_rows == 4) G4_MOE_DN(4, 4)
  if (c.gu_warps == 8 && c.gu_rows == 1) G4_MOE_DN(8, 1)
  if (c.gu_warps == 8 && c.gu_rows == 2) G4_MOE_DN(8, 2)
  if (c.gu_warps == 8 && c.gu_rows == 4) G4_MOE_DN(8, 4)
  if (c.gu_warps == 16 && c.gu_rows == 1) G4_MOE_DN(16, 1)
  if (c.gu_warps == 16 && c.gu_rows == 2) G4_MOE_DN(16, 2)
  if (c.gu_warps == 16 && c.gu_rows == 4) G4_MOE_DN(16, 4)
#undef G4_MOE_DN
  ENGINE_CHECK(false, "moe_gpu_cfg: unsupported configuration");
}

// tools/bench_kernels/tune_moe (6.6 resident experts per call from a 1 GB pool): 8x4 / 8x4 91.0 us (242 GB/s) ->
// gate/up 16 warps x 4 rows, down 8 x 4: 87.6 us (252 GB/s). Launch configuration alone gains little here: the limit
// is the per-expert grid (blocks of non-resident experts exit) and the gap between the two kernels.
MoeGpuConfig moe_gpu_default_config() { return MoeGpuConfig{16, 4, 8, 4}; }

void moe_gpu(const uint8_t* pool, size_t stride, const int* slot_map_layer, const int* ids, const float* x, float* act,
             float* y, cudaStream_t s) {
  if (!pool) return;
  static const bool rows = [] {  // G4_MOE_ROWS=1: one row per warp (8 per block), as before
    const char* e = std::getenv("G4_MOE_ROWS");
    return !(e && *e == '1');
  }();
  static const bool tuned = [] {  // G4_MOE_TUNED=0: the untuned launch (8 warps x 4 rows for both kernels)
    const char* e = std::getenv("G4_MOE_TUNED");
    return !(e && *e == '0');
  }();
  if (rows && tuned) return moe_gpu_cfg(moe_gpu_default_config(), pool, stride, slot_map_layer, ids, x, act, y, s);
  if (rows) {
    constexpr int R = kMoeWarps * kMoeRows;
    dim3 g1((2 * kExpertFF + R - 1) / R, kTopK), g2((kHidden + R - 1) / R, kTopK);
    moe_gate_up_rows_kernel<<<g1, kMoeWarps * 32, 0, s>>>(pool, stride, slot_map_layer, ids, x, act);
    CUDA_CHECK_LAST();
    moe_down_rows_kernel<<<g2, kMoeWarps * 32, 0, s>>>(pool, stride, slot_map_layer, ids, act, y);
    CUDA_CHECK_LAST();
    return;
  }
  dim3 g1((2 * kExpertFF + kMoeWarps - 1) / kMoeWarps, kTopK), g2((kHidden + kMoeWarps - 1) / kMoeWarps, kTopK);
  moe_gate_up_kernel<<<g1, kMoeWarps * 32, 0, s>>>(pool, stride, slot_map_layer, ids, x, act);
  CUDA_CHECK_LAST();
  moe_down_kernel<<<g2, kMoeWarps * 32, 0, s>>>(pool, stride, slot_map_layer, ids, act, y);
  CUDA_CHECK_LAST();
}

// ---------------------------------------------------------------- GPU experts for several rows (verification)
// Block (x, y = j * 8 + k) serves pair (row j, slot k). Only the "leader" pair of an expert (its first occurrence in
// row-major pair order) runs; it loads the expert's weights once and computes every later row that chose the same
// expert (rows choose distinct experts, so followers are in later rows). Per (row, expert) the arithmetic is exactly
// moe_gate_up_cfg_kernel's / moe_down_cfg_kernel's: outputs equal moe_gpu's for each row on its own.
constexpr int kMoeMultiMax = 4;  // rows per verification step
struct MoePairs {
  int n;                      // pairs served (leader + followers)
  int pair[kMoeMultiMax];     // j * 8 + k of each
};

// ids of row j at ids + j * ids_stride (the ex_ layout)
__device__ __forceinline__ int moe_id(const int* __restrict__ ids, int ids_stride, int pair) {
  return ids[(pair / kTopK) * ids_stride + pair % kTopK];
}
// Plan of one multi-row step (computed once per layer by moe_rows_plan_kernel): [0] = number of distinct resident
// experts, then per expert {slot, n, pair[0..3]} in first-occurrence order (row-major pairs). Static device memory, so
// the decode graphs need no allocation.
constexpr int kMoePlanEntry = 2 + kMoeMultiMax;
__device__ int g_moe_plan[1 + kMoeMultiMax * kTopK * kMoePlanEntry];

// Row j's slot map: slot_map + min(j, n_maps - 1) * map_stride (rows can see different residency, Model::verify).
// Pairs share an entry when they have the same expert in the same slot.
__device__ __forceinline__ int moe_slot_of(const int* __restrict__ slot_map, int map_stride, int n_maps,
                                           const int* __restrict__ ids, int ids_stride, int pair) {
  return slot_map[min(pair / kTopK, n_maps - 1) * map_stride + moe_id(ids, ids_stride, pair)];
}
__global__ void moe_rows_plan_kernel(const int* __restrict__ slot_map, int map_stride, int n_maps,
                                     const int* __restrict__ ids, int ids_stride, int n_rows) {
  // one warp: every lane loads one pair's expert and slot (all loads in flight), thread 0 groups them from shared memory
  __shared__ int se[kMoeMultiMax * kTopK], ss[kMoeMultiMax * kTopK];
  const int np = n_rows * kTopK;
  for (int p = threadIdx.x; p < np; p += blockDim.x) {
    se[p] = moe_id(ids, ids_stride, p);
    ss[p] = moe_slot_of(slot_map, map_stride, n_maps, ids, ids_stride, p);
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  int cnt = 0;
  for (int self = 0; self < np; self++) {
    const int e = se[self], slot = ss[self];
    if (slot < 0) continue;
    bool first = true;
    for (int i = 0; i < self && first; i++) first = !(se[i] == e && ss[i] == slot);
    if (!first) continue;
    int* en = g_moe_plan + 1 + cnt * kMoePlanEntry;
    en[0] = slot;
    int n = 1;
    en[2] = self;
    for (int q = (self / kTopK + 1) * kTopK; q < np; q++)
      if (se[q] == e && ss[q] == slot) en[2 + n++] = q;
    en[1] = n;
    cnt++;
  }
  g_moe_plan[0] = cnt;
}

__device__ __forceinline__ bool moe_plan_entry(int y, int& slot, MoePairs& p) {
  if (y >= g_moe_plan[0]) return false;
  const int* en = g_moe_plan + 1 + y * kMoePlanEntry;
  slot = en[0];
  p.n = en[1];
#pragma unroll
  for (int i = 0; i < kMoeMultiMax; i++) p.pair[i] = en[2 + i];
  return true;
}

template <int WARPS, int R, int NI>
__device__ __forceinline__ void moe_gu_rows(const uint8_t* base, const float* xs, int xs_stride, const MoePairs& p,
                                            float* __restrict__ act) {
  constexpr int nb = kHidden / 32, rows = 2 * kExpertFF;
  const int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R;
  if (row0 >= rows) return;
  const uint8_t* q[R];
  const __half* d[R];
#pragma unroll
  for (int i = 0; i < R; i++) {
    const int r = min(row0 + i, rows - 1);
    q[i] = base + kGuQs + static_cast<size_t>(r) * nb * 16;
    d[i] = reinterpret_cast<const __half*>(base + kGuD) + static_cast<size_t>(r) * nb;
  }
  float o[NI][R];
  engine::cuda::q4s_rows_dot_multi<R, NI>(q, d, nb, xs, xs_stride, o);
  if ((threadIdx.x & 31) == 0)
#pragma unroll
    for (int n = 0; n < NI; n++)
#pragma unroll
      for (int i = 0; i < R; i++)
        if (row0 + i < rows) act[static_cast<size_t>(p.pair[n]) * 2 * kExpertFF + row0 + i] = o[n][i];
}

template <int WARPS, int R>
__global__ void __launch_bounds__(WARPS * 32, 1024 / (WARPS * 32)) moe_gate_up_multi_kernel(const uint8_t* __restrict__ pool,
                                                                        size_t stride, const int* __restrict__ slot_map,
                                                                        const int* __restrict__ ids, int ids_stride,
                                                                        int n_rows, const float* __restrict__ x,
                                                                        int x_stride, float* __restrict__ act) {
  (void)slot_map;
  (void)ids;
  (void)ids_stride;
  (void)n_rows;
  int slot;
  MoePairs p;
  if (!moe_plan_entry(blockIdx.y, slot, p)) return;
  constexpr int nb = kHidden / 32, xs_stride = nb * 33;
  extern __shared__ float xs[];
  for (int n = 0; n < p.n; n++) {
    const float* xr = x + static_cast<size_t>(p.pair[n] / kTopK) * x_stride;
    for (int i = threadIdx.x; i < kHidden; i += blockDim.x) xs[n * xs_stride + (i >> 5) * 33 + (i & 31)] = xr[i];
  }
  __syncthreads();
  const uint8_t* base = pool + static_cast<size_t>(slot) * stride;
  switch (p.n) {
    case 1: moe_gu_rows<WARPS, R, 1>(base, xs, xs_stride, p, act); break;
    case 2: moe_gu_rows<WARPS, R, 2>(base, xs, xs_stride, p, act); break;
    case 3: moe_gu_rows<WARPS, R, 3>(base, xs, xs_stride, p, act); break;
    default: moe_gu_rows<WARPS, R, 4>(base, xs, xs_stride, p, act); break;
  }
}

template <int WARPS, int R, int NI>
__device__ __forceinline__ void moe_dn_rows(const uint8_t* base, const float* as, int as_stride, const MoePairs& p,
                                            float* __restrict__ y) {
  constexpr int nb = kExpertFF / 32;
  const int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R;
  if (row0 >= kHidden) return;
  const uint8_t* q[R];
  const __half* d[R];
#pragma unroll
  for (int i = 0; i < R; i++) {
    const int r = min(row0 + i, kHidden - 1);
    q[i] = base + kDnQs + static_cast<size_t>(r) * nb * 16;
    d[i] = reinterpret_cast<const __half*>(base + kDnD) + static_cast<size_t>(r) * nb;
  }
  float o[NI][R];
  engine::cuda::q4s_rows_dot_multi<R, NI>(q, d, nb, as, as_stride, o);
  if ((threadIdx.x & 31) == 0)
#pragma unroll
    for (int n = 0; n < NI; n++)
#pragma unroll
      for (int i = 0; i < R; i++)
        if (row0 + i < kHidden) y[static_cast<size_t>(p.pair[n]) * kHidden + row0 + i] = o[n][i];
}

template <int WARPS, int R>
__global__ void __launch_bounds__(WARPS * 32, 1024 / (WARPS * 32)) moe_down_multi_kernel(const uint8_t* __restrict__ pool, size_t stride,
                                                                     const int* __restrict__ slot_map,
                                                                     const int* __restrict__ ids, int ids_stride,
                                                                     int n_rows, const float* __restrict__ act,
                                                                     float* __restrict__ y) {
  (void)slot_map;
  (void)ids;
  (void)ids_stride;
  (void)n_rows;
  int slot;
  MoePairs p;
  if (!moe_plan_entry(blockIdx.y, slot, p)) return;
  constexpr int nb = kExpertFF / 32, as_stride = nb * 33;
  __shared__ float as[kMoeMultiMax * as_stride];
  for (int n = 0; n < p.n; n++) {
    const float* g = act + static_cast<size_t>(p.pair[n]) * 2 * kExpertFF;
    for (int i = threadIdx.x; i < kExpertFF; i += blockDim.x)
      as[n * as_stride + (i >> 5) * 33 + (i & 31)] = engine::cuda::gelu_tanh(g[i]) * g[kExpertFF + i];
  }
  __syncthreads();
  const uint8_t* base = pool + static_cast<size_t>(slot) * stride;
  switch (p.n) {
    case 1: moe_dn_rows<WARPS, R, 1>(base, as, as_stride, p, y); break;
    case 2: moe_dn_rows<WARPS, R, 2>(base, as, as_stride, p, y); break;
    case 3: moe_dn_rows<WARPS, R, 3>(base, as, as_stride, p, y); break;
    default: moe_dn_rows<WARPS, R, 4>(base, as, as_stride, p, y); break;
  }
}

template <int W1, int R1, int W2, int R2>
static void moe_rows_launch(const uint8_t* pool, size_t stride, const int* slot_map_layer, int map_stride, int n_maps,
                            const int* ids, int ids_stride, int n_rows, const float* x, int x_stride, float* act,
                            float* y, cudaStream_t s) {
  const size_t smem1 = sizeof(float) * n_rows * (kHidden / 32) * 33;
  static bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(moe_gate_up_multi_kernel<W1, R1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(sizeof(float) * kMoeMultiMax * (kHidden / 32) * 33)));
    return true;
  }();
  (void)attr;
  dim3 g1((2 * kExpertFF + W1 * R1 - 1) / (W1 * R1), n_rows * kTopK);
  dim3 g2((kHidden + W2 * R2 - 1) / (W2 * R2), n_rows * kTopK);
  moe_rows_plan_kernel<<<1, 32, 0, s>>>(slot_map_layer, map_stride, n_maps, ids, ids_stride, n_rows);
  CUDA_CHECK_LAST();
  moe_gate_up_multi_kernel<W1, R1><<<g1, W1 * 32, smem1, s>>>(pool, stride, slot_map_layer, ids, ids_stride, n_rows,
                                                              x, x_stride, act);
  CUDA_CHECK_LAST();
  moe_down_multi_kernel<W2, R2><<<g2, W2 * 32, 0, s>>>(pool, stride, slot_map_layer, ids, ids_stride, n_rows, act, y);
  CUDA_CHECK_LAST();
}

// G4_MOE_MULTI=W1,R1,W2,R2 (tuning): gate/up and down launch shapes, each in {8, 16} warps x {2, 4} rows
void moe_gpu_rows(const uint8_t* pool, size_t stride, const int* slot_map_layer, int map_stride, int n_maps,
                  const int* ids, int ids_stride, int n_rows, const float* x, int x_stride, float* act, float* y,
                  cudaStream_t s) {
  if (!pool || n_rows <= 0) return;
  ENGINE_CHECK(n_rows <= kMoeMultiMax, "moe_gpu_rows: %d rows (max %d)", n_rows, kMoeMultiMax);
  static int c[4] = {16, 4, 8, 4};
  static bool init = [] {
    if (const char* e = std::getenv("G4_MOE_MULTI")) std::sscanf(e, "%d,%d,%d,%d", &c[0], &c[1], &c[2], &c[3]);
    return true;
  }();
  (void)init;
#define G4_MOE_R(A, B, C, D)                                                                                       if (c[0] == A && c[1] == B && c[2] == C && c[3] == D)                                                             return moe_rows_launch<A, B, C, D>(pool, stride, slot_map_layer, map_stride, n_maps, ids, ids_stride, n_rows, x, \
                                       x_stride, act, y, s);
  G4_MOE_R(16, 4, 8, 4) G4_MOE_R(16, 2, 8, 4) G4_MOE_R(8, 4, 8, 4) G4_MOE_R(8, 2, 8, 4)
  G4_MOE_R(16, 4, 8, 2) G4_MOE_R(16, 4, 16, 4) G4_MOE_R(8, 4, 8, 2) G4_MOE_R(8, 2, 8, 2) G4_MOE_R(16, 2, 16, 2)
#undef G4_MOE_R
  ENGINE_CHECK(false, "G4_MOE_MULTI: unsupported shape");
}

// ---------------------------------------------------------------- end-of-layer combine
__global__ void ffn_combine_kernel(float* __restrict__ x, const float* __restrict__ m, const float* __restrict__ w1,
                                   const float* __restrict__ cpu_moe, const float* __restrict__ y_gpu,
                                   const int* __restrict__ ids, const float* __restrict__ wts,
                                   const int* __restrict__ slot_map, const float* __restrict__ w2,
                                   const float* __restrict__ w_post, const float* __restrict__ layer_scale) {
  __shared__ float red[32];
  __shared__ float tmp[kHidden];
  __shared__ float moe[kHidden];
  __shared__ float gw[kTopK];
  if (threadIdx.x < kTopK) gw[threadIdx.x] = slot_map[ids[threadIdx.x]] >= 0 ? wts[threadIdx.x] : 0.0f;
  __syncthreads();
  float s1 = 0.0f, s2 = 0.0f;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    float v = cpu_moe[i];
#pragma unroll
    for (int k = 0; k < kTopK; k++)
      if (gw[k] != 0.0f) v += gw[k] * y_gpu[k * kHidden + i];
    moe[i] = v;
    s1 += m[i] * m[i];
    s2 += v * v;
  }
  float r1 = rsqrtf(block_sum(s1, red) / kHidden + kEps);
  float r2 = rsqrtf(block_sum(s2, red) / kHidden + kEps);
  float s3 = 0.0f;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    float v = m[i] * r1 * w1[i] + moe[i] * r2 * w2[i];
    tmp[i] = v;
    s3 += v * v;
  }
  float r3 = rsqrtf(block_sum(s3, red) / kHidden + kEps);
  float ls = *layer_scale;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) x[i] = (x[i] + tmp[i] * r3 * w_post[i]) * ls;
}

void ffn_combine(float* x, const float* m, const float* w1, const float* cpu_moe, const float* y_gpu, const int* ids,
                 const float* weights, const int* slot_map_layer, const float* w2, const float* w_post,
                 const float* layer_scale, cudaStream_t s) {
  ffn_combine_kernel<<<1, 1024, 0, s>>>(x, m, w1, cpu_moe, y_gpu, ids, weights, slot_map_layer, w2, w_post,
                                        layer_scale);
  CUDA_CHECK_LAST();
}

// n rows, one block each: row j uses x / m / cpu_moe at j * kHidden, y_gpu at j * 8 * kHidden, ids / weights at
// ex + j * ex_stride (the ex_ layout); same arithmetic as ffn_combine per row.
__global__ void ffn_combine_rows_ex_kernel(float* x, const float* m, const float* w1, const float* cpu_moe,
                                           const float* y_gpu, const float* ex, int ex_stride, int ids_off, int w_off,
                                           const int* slot_map, int map_stride, int n_maps, const float* w2,
                                           const float* w_post, const float* layer_scale) {
  const int j = blockIdx.x;
  slot_map += min(j, n_maps - 1) * map_stride;
  const float* exj = ex + static_cast<size_t>(j) * ex_stride;
  // the single-row kernel's body, on row j's pointers (launch with one block per row: identical per-row arithmetic)
  float* xr = x + static_cast<size_t>(j) * kHidden;
  const float* mr = m + static_cast<size_t>(j) * kHidden;
  const float* cr = cpu_moe + static_cast<size_t>(j) * kHidden;
  const float* yr = y_gpu + static_cast<size_t>(j) * kTopK * kHidden;
  const int* ids = reinterpret_cast<const int*>(exj + ids_off);
  const float* wts = exj + w_off;
  __shared__ float red[32];
  __shared__ float tmp[kHidden];
  __shared__ float moe[kHidden];
  __shared__ float gw[kTopK];
  if (threadIdx.x < kTopK) gw[threadIdx.x] = slot_map[ids[threadIdx.x]] >= 0 ? wts[threadIdx.x] : 0.0f;
  __syncthreads();
  float s1 = 0.0f, s2 = 0.0f;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    float v = cr[i];
#pragma unroll
    for (int k = 0; k < kTopK; k++)
      if (gw[k] != 0.0f) v += gw[k] * yr[k * kHidden + i];
    moe[i] = v;
    s1 += mr[i] * mr[i];
    s2 += v * v;
  }
  float r1 = rsqrtf(block_sum(s1, red) / kHidden + kEps);
  float r2 = rsqrtf(block_sum(s2, red) / kHidden + kEps);
  float s3 = 0.0f;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    float v = mr[i] * r1 * w1[i] + moe[i] * r2 * w2[i];
    tmp[i] = v;
    s3 += v * v;
  }
  float r3 = rsqrtf(block_sum(s3, red) / kHidden + kEps);
  float ls = *layer_scale;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) xr[i] = (xr[i] + tmp[i] * r3 * w_post[i]) * ls;
}

void ffn_combine_rows_ex(float* x, const float* m, const float* w1, const float* cpu_moe, const float* y_gpu,
                         const float* ex, int ex_stride, int ids_off, int w_off, const int* slot_map_layer,
                         int map_stride, int n_maps, const float* w2, const float* w_post, const float* layer_scale,
                         int n, cudaStream_t s) {
  ffn_combine_rows_ex_kernel<<<n, 1024, 0, s>>>(x, m, w1, cpu_moe, y_gpu, ex, ex_stride, ids_off, w_off,
                                                slot_map_layer, map_stride, n_maps, w2, w_post, layer_scale);
  CUDA_CHECK_LAST();
}

}  // namespace g4
