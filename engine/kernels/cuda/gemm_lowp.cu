// Low-precision tensor-core GEMM backends for q4s weights (see gemm_lowp.h).
#include <cuda_fp16.h>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/gemm_lowp.h"

namespace engine::cuda {

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 8 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 4 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
// s8 (A, row) x s8 (B, col) -> s32, m16n8k32
__device__ __forceinline__ void mma_s8s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 4 Q4_0 nibbles n (bits [0,4) of each byte of x) -> 4 s8 bytes n - 8: v = n ^ 8 is the 4-bit two's complement of
// n - 8; sign-extend by OR-ing 0xF0 into bytes whose bit 3 is set (0x08 * 0x1E = 0xF0, no carries between bytes)
__device__ __forceinline__ uint32_t nib_to_s8(uint32_t x) {
  const uint32_t v = (x & 0x0F0F0F0Fu) ^ 0x08080808u;
  return v | ((v & 0x08080808u) * 0x1Eu);
}

// ---------------------------------------------------------------- activation quantization
// 8 threads per 32-block, 4 consecutive elements (one float4) each; absmax over the 8 lanes.
__device__ __forceinline__ uint32_t pack_s8x4(int a, int b, int c, int d) {
  return (static_cast<uint32_t>(a) & 0xFFu) | ((static_cast<uint32_t>(b) & 0xFFu) << 8) |
         ((static_cast<uint32_t>(c) & 0xFFu) << 16) | (static_cast<uint32_t>(d) << 24);
}
__global__ void quantize_a_int8_kernel(const float* __restrict__ A, int rows, int K, int lda, QuantA q) {
  const int nb = K / 32;
  const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t blk = t >> 3;  // (row, block)
  if (blk >= static_cast<size_t>(rows) * nb) return;  // whole 8-lane groups exit together
  const int r = static_cast<int>(blk / nb), b = static_cast<int>(blk % nb), j = (threadIdx.x & 7) * 4;
  const float4 v = *reinterpret_cast<const float4*>(A + static_cast<size_t>(r) * lda + b * 32 + j);
  float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
  for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float s = m > 0.0f ? m / 127.0f : 1.0f;
  const float x[4] = {v.x, v.y, v.z, v.w};
  int h[4], l[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float y = x[i] / s, hf = rintf(y);
    h[i] = max(-127, min(127, static_cast<int>(hf)));
    l[i] = q.x2 ? max(-127, min(127, static_cast<int>(rintf((y - hf) * 254.0f)))) : 0;
  }
  const size_t e = static_cast<size_t>(r) * K + b * 32 + j;
  *reinterpret_cast<uint32_t*>(q.hi + e) = pack_s8x4(h[0], h[1], h[2], h[3]);
  if (q.x2) *reinterpret_cast<uint32_t*>(q.lo + e) = pack_s8x4(l[0], l[1], l[2], l[3]);
  if ((threadIdx.x & 7) == 0) q.scale[static_cast<size_t>(r) * nb + b] = q.x2 ? s / 254.0f : s;
}

// ---------------------------------------------------------------- INT8 GEMM
// Tile 64 x 128 x 64 (two Q4_0 blocks), 4 warps side by side along N (each all 64 rows x 32 columns: padded m16
// tiles of short tasks are skipped). cp.async STAGES-deep ring of: quantized A rows (hi [, lo]), their per-block
// scales and corrections, raw Q4_0 bytes of 128 weight rows and their f16 block scales.
namespace i8 {
constexpr int BM = 64, BN = 128, BK = 64, SA = BK + 16, SB = 48, kThreads = 128;
template <bool X2>
constexpr int stage_bytes() {
  return BM * SA * (X2 ? 2 : 1) + BM * 2 * 4 + BN * SB + BN * 4;
}
}  // namespace i8

template <bool X2, int STAGES>
__global__ void __launch_bounds__(i8::kThreads) gemm_q4s_i8_kernel(GemmQ4Args g, QuantA q,
                                                                   const GemmTask* __restrict__ tasks, int M) {
  using namespace i8;
  constexpr int STAGE = stage_bytes<X2>();
  constexpr int OFF_LO = BM * SA, OFF_S = BM * SA * (X2 ? 2 : 1), OFF_B = OFF_S + BM * 8, OFF_D = OFF_B + BN * SB;
  extern __shared__ __align__(16) uint8_t sm[];
  GemmTask t;
  if (tasks) {
    t = tasks[blockIdx.y];
  } else {
    t.w_slot = 0;
    t.a_start = blockIdx.y * BM;
    t.count = min(BM, M - t.a_start);
    t.c_start = t.a_start;
  }
  const int n0 = blockIdx.x * BN;
  const int K = g.K, nbK = K / 32, n_tiles = K / BK;
  const uint8_t* wslot = g.w_base + static_cast<size_t>(t.w_slot) * g.w_stride;
  const uint8_t* wqs = wslot + g.qs_off;
  const __half* wd = reinterpret_cast<const __half*>(wslot + g.d_off);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  // A rows: thread copies 16-byte column (tid % 4) of rows tid / 4 and tid / 4 + 32
  const int a_col = (tid & 3) * 16;
  int a_src[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int r = (tid >> 2) + 32 * i;
    a_src[i] = r < t.count ? (g.gather ? g.gather[t.a_start + r] : t.a_start + r) : -1;
  }
  // per-row activation scales of the tile's two blocks (threads 0..63)
  const int sc_row = tid & 63;
  const int sc_src = sc_row < t.count ? (g.gather ? g.gather[t.a_start + sc_row] : t.a_start + sc_row) : -1;
  // weights (as gemm_q4s v2)
  const int b_row = tid >> 1, b_blk = tid & 1;
  const bool b_ok0 = n0 + b_row < g.N, b_ok1 = n0 + b_row + 64 < g.N;
  const uint8_t* b_src0 = wqs + (static_cast<size_t>(min(n0 + b_row, g.N - 1)) * nbK + b_blk) * 16;
  const uint8_t* b_src1 = wqs + (static_cast<size_t>(min(n0 + b_row + 64, g.N - 1)) * nbK + b_blk) * 16;
  const bool d_ok = n0 + tid < g.N;
  const __half* d_src = wd + static_cast<size_t>(min(n0 + tid, g.N - 1)) * nbK;

  auto load = [&](int kt) {
    if (kt < n_tiles) {
      uint8_t* st = sm + (kt % STAGES) * STAGE;
      const int k0 = kt * BK, kb = kt * 2;
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int r = (tid >> 2) + 32 * i;
        const size_t off = static_cast<size_t>(a_src[i] < 0 ? 0 : a_src[i]) * K + k0 + a_col;
        cp_async16(st + r * SA + a_col, q.hi + off, a_src[i] >= 0);
        if constexpr (X2) cp_async16(st + OFF_LO + r * SA + a_col, q.lo + off, a_src[i] >= 0);
      }
      const size_t soff = static_cast<size_t>(sc_src < 0 ? 0 : sc_src) * nbK + kb;
      if (tid < 64) cp_async8(st + OFF_S + sc_row * 8, q.scale + soff, sc_src >= 0);
      cp_async16(st + OFF_B + b_row * SB + b_blk * 16, b_src0 + static_cast<size_t>(kb) * 16, b_ok0);
      cp_async16(st + OFF_B + (b_row + 64) * SB + b_blk * 16, b_src1 + static_cast<size_t>(kb) * 16, b_ok1);
      cp_async4(st + OFF_D + tid * 4, d_src + kb, d_ok);
    }
    cp_commit();
  };

  const int mt_active = (t.count + 15) >> 4;
  const bool warp_cols = n0 + warp * 32 < g.N;
  const int c = lane & 3, r4 = lane >> 2;
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

#pragma unroll
  for (int i = 0; i < STAGES - 1; i++) load(i);
  for (int kt = 0; kt < n_tiles; kt++) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    load(kt + STAGES - 1);
    if (!warp_cols) continue;
    const uint8_t* st = sm + (kt % STAGES) * STAGE;
    const uint8_t* Bs = st + OFF_B + (warp * 32) * SB;
    const __half* Ds = reinterpret_cast<const __half*>(st + OFF_D) + (warp * 32) * 2;
    const float* Ss = reinterpret_cast<const float*>(st + OFF_S);
#pragma unroll
    for (int blk = 0; blk < 2; blk++) {
      // weight fragments: u32 of bytes 4c..4c+3 of column nt*8 + r4: low nibbles = k 4c.., high nibbles = k 16+4c..,
      // as s8 q - 8 (exact)
      uint32_t bf[4][2];
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const uint32_t x = *reinterpret_cast<const uint32_t*>(Bs + (nt * 8 + r4) * SB + blk * 16 + 4 * c);
        bf[nt][0] = nib_to_s8(x);
        bf[nt][1] = nib_to_s8(x >> 4);
      }
      float dw[4][2];
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        dw[nt][0] = __half2float(Ds[(nt * 8 + 2 * c) * 2 + blk]);
        dw[nt][1] = __half2float(Ds[(nt * 8 + 2 * c + 1) * 2 + blk]);
      }
      // all row tiles' fragments first, then the mma of every (mt, nt) pair: 16 independent chains per warp
      uint32_t ah[4][4], al[4][4];
#pragma unroll
      for (int mt = 0; mt < 4; mt++) {
        if (mt < mt_active) {
          ldsm_x4(ah[mt], st + (mt * 16 + (lane & 15)) * SA + blk * 32 + (lane >> 4) * 16);
          if constexpr (X2) ldsm_x4(al[mt], st + OFF_LO + (mt * 16 + (lane & 15)) * SA + blk * 32 + (lane >> 4) * 16);
        }
      }
      int ci[4][4][4];
#pragma unroll
      for (int mt = 0; mt < 4; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          ci[mt][nt][0] = ci[mt][nt][1] = ci[mt][nt][2] = ci[mt][nt][3] = 0;
          if (mt < mt_active) mma_s8s8(ci[mt][nt], ah[mt], bf[nt][0], bf[nt][1]);
        }
      if constexpr (X2) {
#pragma unroll
        for (int mt = 0; mt < 4; mt++)
#pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            if (mt < mt_active) {
#pragma unroll
              for (int e = 0; e < 4; e++) ci[mt][nt][e] *= 254;
              mma_s8s8(ci[mt][nt], al[mt], bf[nt][0], bf[nt][1]);
            }
          }
      }
#pragma unroll
      for (int mt = 0; mt < 4; mt++) {
        if (mt < mt_active) {
          const int ra = mt * 16 + r4, rb = ra + 8;
          const float sa0 = Ss[ra * 2 + blk], sa1 = Ss[rb * 2 + blk];
#pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            acc[mt][nt][0] += static_cast<float>(ci[mt][nt][0]) * (sa0 * dw[nt][0]);
            acc[mt][nt][1] += static_cast<float>(ci[mt][nt][1]) * (sa0 * dw[nt][1]);
            acc[mt][nt][2] += static_cast<float>(ci[mt][nt][2]) * (sa1 * dw[nt][0]);
            acc[mt][nt][3] += static_cast<float>(ci[mt][nt][3]) * (sa1 * dw[nt][1]);
          }
        }
      }
    }
  }
  cp_wait<0>();
  if (!warp_cols) return;
#pragma unroll
  for (int mt = 0; mt < 4; mt++) {
    if (mt >= mt_active) break;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int n = n0 + warp * 32 + nt * 8 + 2 * c;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int r = mt * 16 + r4 + h * 8;
        if (r < t.count) {
          float* cp = g.C + static_cast<size_t>(t.c_start + r) * g.ldc + n;
          *reinterpret_cast<float2*>(cp) = make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
        }
      }
    }
  }
}

template <bool X2, int STAGES>
void launch_i8(const GemmQ4Args& a, const QuantA& q, const GemmTask* tasks, int ny, int M, cudaStream_t s) {
  constexpr int smem = STAGES * i8::stage_bytes<X2>();
  static bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(gemm_q4s_i8_kernel<X2, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    return true;
  }();
  (void)attr;
  gemm_q4s_i8_kernel<X2, STAGES><<<dim3((a.N + i8::BN - 1) / i8::BN, ny), i8::kThreads, smem, s>>>(a, q, tasks, M);
}

}  // namespace

size_t quant_a_bytes(int rows, int K, bool x2) {
  const size_t n = static_cast<size_t>(rows) * K, nb = n / 32;
  auto up = [](size_t b) { return (b + 255) / 256 * 256; };
  return up(n) * (x2 ? 2 : 1) + up(nb * 4);
}

QuantA quant_a_carve(void* mem, int rows, int K, bool x2) {
  const size_t n = static_cast<size_t>(rows) * K;
  auto up = [](size_t b) { return (b + 255) / 256 * 256; };
  uint8_t* p = static_cast<uint8_t*>(mem);
  QuantA q;
  q.K = K;
  q.x2 = x2;
  q.hi = reinterpret_cast<int8_t*>(p);
  p += up(n);
  if (x2) {
    q.lo = reinterpret_cast<int8_t*>(p);
    p += up(n);
  }
  q.scale = reinterpret_cast<float*>(p);
  return q;
}

void quantize_a_int8(const float* A, int rows, int K, int lda, const QuantA& q, cudaStream_t s) {
  if (rows <= 0) return;
  ENGINE_CHECK(K % 32 == 0 && K == q.K && lda % 4 == 0, "quantize_a_int8: K %d lda %d", K, lda);
  const size_t threads = static_cast<size_t>(rows) * (K / 32) * 8;
  quantize_a_int8_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, s>>>(A, rows, K, lda, q);
  CUDA_CHECK_LAST();
}

void gemm_q4s_i8(const GemmQ4Args& a, const QuantA& q, const GemmTask* tasks, int n_tasks, int M, cudaStream_t s) {
  ENGINE_CHECK(a.K % 64 == 0 && a.N % 32 == 0 && a.K == q.K, "gemm_q4s_i8: N %d K %d", a.N, a.K);
  const int ny = tasks ? n_tasks : (M + i8::BM - 1) / i8::BM;
  if (ny <= 0) return;
  // 2 stages (2 blocks per SM). A 3-stage ring for short tasks measured slower (one block per SM at 208 registers /
  // 54 KB): 40 experts x 4 tokens 557 -> 781 us.
  if (q.x2) launch_i8<true, 2>(a, q, tasks, ny, M, s);
  else launch_i8<false, 2>(a, q, tasks, ny, M, s);
  CUDA_CHECK_LAST();
}

}  // namespace engine::cuda
