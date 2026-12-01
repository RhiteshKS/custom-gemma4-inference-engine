// Tensor-core q4s GEMM (see gemm_q4s.h). Tile 64(M) x 64(N) x 64(K), 4 warps each owning 32x32.
// Per 64-wide K tile: A (fp32) -> fp16 smem, weights -> exact fp16 integers (q - 8) in smem plus fp32 block
// scales. For each 32-wide block: two m16n8k16 mma into a temporary accumulator, then acc += temp * scale[n].
#include <cuda_fp16.h>

#include <cstdlib>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/gemm_q4s.h"

namespace engine::cuda {

namespace {

constexpr int BM = 64, BN = 64, BK = 64, SK = BK + 8;  // smem row stride (halves) keeps ldmatrix conflict-free
constexpr int kThreads = 128;

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const __half* p) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(kThreads) gemm_q4s_kernel(GemmQ4Args g, const GemmTask* __restrict__ tasks, int M) {
  __shared__ __align__(16) __half As[BM][SK];
  __shared__ __align__(16) __half Bs[BN][SK];
  __shared__ float Ds[BN][2];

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
  const int nbK = g.K / 32;
  const uint8_t* wslot = g.w_base + static_cast<size_t>(t.w_slot) * g.w_stride;
  const uint8_t* wqs = wslot + g.qs_off;
  const __half* wd = reinterpret_cast<const __half*>(wslot + g.d_off);

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;

  // this thread's A row for loading (two threads per row, 32 floats each)
  const int a_row = tid >> 1, a_col = (tid & 1) * 32;
  const float* a_src = nullptr;
  if (a_row < t.count) {
    int r = g.gather ? g.gather[t.a_start + a_row] : t.a_start + a_row;
    a_src = g.A + static_cast<size_t>(r) * g.lda + a_col;
  }
  // this thread's weight row/block for loading
  const int b_row = tid >> 1, b_blk = tid & 1;
  const uint8_t* b_src = wqs + (static_cast<size_t>(n0 + b_row) * nbK + b_blk) * 16;
  const __half* d_src = wd + static_cast<size_t>(n0 + b_row) * nbK + b_blk;

  float acc[2][4][4] = {};

  for (int k0 = 0; k0 < g.K; k0 += BK) {
    // ---- stage A (fp32 -> fp16) ----
    {
      __half2* dst = reinterpret_cast<__half2*>(&As[a_row][a_col]);
      if (a_src) {
        const float4* s4 = reinterpret_cast<const float4*>(a_src + k0);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          float4 v = s4[i];
          dst[2 * i] = __floats2half2_rn(v.x, v.y);
          dst[2 * i + 1] = __floats2half2_rn(v.z, v.w);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; i++) dst[i] = __floats2half2_rn(0.f, 0.f);
      }
    }
    // ---- stage weights: exact integers q - 8 as fp16, scales as fp32 ----
    {
      const int kb = k0 / 32;
      uint4 v = *reinterpret_cast<const uint4*>(b_src + static_cast<size_t>(kb) * 16);
      Ds[b_row][b_blk] = __half2float(d_src[kb]);
      uint32_t w[4] = {v.x, v.y, v.z, v.w};
      __half2* lo = reinterpret_cast<__half2*>(&Bs[b_row][b_blk * 32]);
      __half2* hi = reinterpret_cast<__half2*>(&Bs[b_row][b_blk * 32 + 16]);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        uint32_t x = w[q];
        // bytes j = 4q .. 4q+3; element j (low nibble), element j+16 (high nibble)
        float l0 = float(int(x & 0xF) - 8), l1 = float(int((x >> 8) & 0xF) - 8);
        float l2 = float(int((x >> 16) & 0xF) - 8), l3 = float(int((x >> 24) & 0xF) - 8);
        float h0 = float(int((x >> 4) & 0xF) - 8), h1 = float(int((x >> 12) & 0xF) - 8);
        float h2 = float(int((x >> 20) & 0xF) - 8), h3 = float(int((x >> 28) & 0xF) - 8);
        lo[2 * q] = __floats2half2_rn(l0, l1);
        lo[2 * q + 1] = __floats2half2_rn(l2, l3);
        hi[2 * q] = __floats2half2_rn(h0, h1);
        hi[2 * q + 1] = __floats2half2_rn(h2, h3);
      }
    }
    __syncthreads();
    // ---- two 32-wide scaled blocks ----
#pragma unroll
    for (int sb = 0; sb < 2; sb++) {
      float tmp[2][4][4] = {};
#pragma unroll
      for (int kk = 0; kk < 32; kk += 16) {
        const int kc = sb * 32 + kk;
        uint32_t af[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++) ldmatrix_x4(af[mt], &As[wm + mt * 16 + (lane & 15)][kc + (lane >> 4) * 8]);
#pragma unroll
        for (int np = 0; np < 2; np++) {  // two pairs of n8 tiles
          uint32_t bf[4];
          ldmatrix_x4(bf, &Bs[wn + np * 16 + (lane & 7) + ((lane >> 4) << 3)][kc + ((lane >> 3) & 1) * 8]);
#pragma unroll
          for (int mt = 0; mt < 2; mt++) {
            mma_f16(tmp[mt][np * 2 + 0], af[mt], bf[0], bf[1]);
            mma_f16(tmp[mt][np * 2 + 1], af[mt], bf[2], bf[3]);
          }
        }
      }
      // scale by the block scale of each output column n
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const int n = wn + nt * 8 + (lane & 3) * 2;
        const float s0 = Ds[n][sb], s1 = Ds[n + 1][sb];
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
          acc[mt][nt][0] += tmp[mt][nt][0] * s0;
          acc[mt][nt][1] += tmp[mt][nt][1] * s1;
          acc[mt][nt][2] += tmp[mt][nt][2] * s0;
          acc[mt][nt][3] += tmp[mt][nt][3] * s1;
        }
      }
    }
    __syncthreads();
  }
  // ---- store ----
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      const int n = n0 + wn + nt * 8 + (lane & 3) * 2;
      const int r0 = wm + mt * 16 + (lane >> 2);
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int r = r0 + h * 8;
        if (r < t.count) {
          float* c = g.C + static_cast<size_t>(t.c_start + r) * g.ldc + n;
          *reinterpret_cast<float2*>(c) = make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
        }
      }
    }
  }
}

// ---------------------------------------------------------------- v2: pipelined, register dequant
// Tile 64(M) x 128(N) x 64(K), 4 warps side by side along N, each owning all 64 rows x 32 columns (so padded rows of
// a short task skip whole m16 tiles: a 16-token task costs 1/4 of a full one). Per K tile, cp.async brings into a
// STAGES-deep ring: A as fp32 rows (gathered, zero-filled past the task), the raw Q4_0 bytes of 128 weight rows and
// their two f16 block scales. Weight fragments are decoded in registers straight from the raw bytes (PRMT + LOP3
// magic-number trick -> exact fp16 integers q - 8), A fragments are converted fp32 -> fp16 from shared memory.
// EXACT: each 32-wide K block is accumulated separately and scaled in fp32 (weights stay exact, as in v1).
namespace v2 {
constexpr int BM = 64, BN = 128, BK = 64, SA = BK + 8;  // A row stride (floats): conflict-free 64-bit fragment loads
constexpr int SB = 48;                                  // weight row stride (bytes): conflict-free 16-bit loads
constexpr int kThreads = 128;
constexpr int kStageBytes = BM * SA * 4 + BN * SB + BN * 4;
constexpr int smem_bytes(int stages) { return stages * kStageBytes; }

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0)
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
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
// half2 (1024 + q_lo, 1024 + q_hi) from the nibbles at bits [s, s+4) and [s+16, s+20) of y, minus 1032 -> q - 8
template <int S>
__device__ __forceinline__ uint32_t nib2h(uint32_t y) {
  uint32_t t;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(y >> S), "r"(0x000F000Fu), "r"(0x64006400u));  // (a & b) | c
  __half2 h = __hsub2(*reinterpret_cast<__half2*>(&t), __half2half2(__ushort_as_half(0x6408)));       // 1032
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t f2h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

template <int STAGES>
__global__ void __launch_bounds__(kThreads) gemm_q4s_v2_kernel(GemmQ4Args g, const GemmTask* __restrict__ tasks,
                                                               int M) {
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
  const int nbK = g.K / 32, n_tiles = g.K / BK;
  const uint8_t* wslot = g.w_base + static_cast<size_t>(t.w_slot) * g.w_stride;
  const uint8_t* wqs = wslot + g.qs_off;
  const __half* wd = reinterpret_cast<const __half*>(wslot + g.d_off);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  // ---- per-thread load assignments (fixed over K) ----
  // A: 64 rows x 16 chunks of 4 floats; thread: chunk column tid % 16, rows tid / 16 + 8 i
  const int a_c4 = (tid & 15) * 4;
  const float* a_src[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = (tid >> 4) + 8 * i;
    a_src[i] = nullptr;
    if (r < t.count) {
      const int src = g.gather ? g.gather[t.a_start + r] : t.a_start + r;
      a_src[i] = g.A + static_cast<size_t>(src) * g.lda + a_c4;
    }
  }
  // B: 128 rows x 2 blocks of 16 bytes; thread: rows tid / 2 and tid / 2 + 64, block tid % 2
  const int b_row = tid >> 1, b_blk = tid & 1;
  const bool b_ok0 = n0 + b_row < g.N, b_ok1 = n0 + b_row + 64 < g.N;
  const uint8_t* b_src0 = wqs + (static_cast<size_t>(min(n0 + b_row, g.N - 1)) * nbK + b_blk) * 16;
  const uint8_t* b_src1 = wqs + (static_cast<size_t>(min(n0 + b_row + 64, g.N - 1)) * nbK + b_blk) * 16;
  // scales: row tid (both blocks of the K tile, 4 bytes)
  const bool d_ok = n0 + tid < g.N;
  const __half* d_src = wd + static_cast<size_t>(min(n0 + tid, g.N - 1)) * nbK;

  auto stage_a = [&](int s) { return reinterpret_cast<float*>(sm + s * kStageBytes); };
  auto stage_b = [&](int s) { return sm + s * kStageBytes + BM * SA * 4; };
  auto stage_d = [&](int s) { return reinterpret_cast<__half*>(sm + s * kStageBytes + BM * SA * 4 + BN * SB); };
  auto load = [&](int kt) {
    if (kt < n_tiles) {
      const int s = kt % STAGES, k0 = kt * BK, kb = kt * 2;
      float* As = stage_a(s);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int r = (tid >> 4) + 8 * i;
        cp_async16(As + r * SA + a_c4, a_src[i] ? a_src[i] + k0 : g.A, a_src[i] != nullptr);
      }
      uint8_t* Bs = stage_b(s);
      cp_async16(Bs + b_row * SB + b_blk * 16, b_src0 + static_cast<size_t>(kb) * 16, b_ok0);
      cp_async16(Bs + (b_row + 64) * SB + b_blk * 16, b_src1 + static_cast<size_t>(kb) * 16, b_ok1);
      cp_async4(stage_d(s) + tid * 2, d_src + kb, d_ok);
    }
    cp_commit();
  };

  const int mt_active = (t.count + 15) >> 4;     // m16 tiles holding real rows (warp-uniform)
  const bool warp_cols = n0 + warp * 32 < g.N;  // N is a multiple of 32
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
    const int s = kt % STAGES;
    const float* As = stage_a(s);
    const uint8_t* Bs = stage_b(s) + (warp * 32) * SB;
    const __half* Ds = stage_d(s) + (warp * 32) * 2;
#pragma unroll
    for (int blk = 0; blk < 2; blk++) {
      // weight fragments of the 4 n8 tiles, both 16-wide k steps: column n = nt * 8 + r4, bytes 2c, 2c+1, 2c+8, 2c+9
      uint32_t bf[4][2][2];
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const uint8_t* p = Bs + (nt * 8 + r4) * SB + blk * 16 + 2 * c;
        const uint32_t lo = *reinterpret_cast<const uint16_t*>(p), hi = *reinterpret_cast<const uint16_t*>(p + 8);
        const uint32_t y = prmt(lo, hi, 0x5140);  // bytes [2c, 2c+8, 2c+1, 2c+9]
        bf[nt][0][0] = nib2h<0>(y);   // k 2c, 2c+1
        bf[nt][0][1] = nib2h<8>(y);   // k 2c+8, 2c+9
        bf[nt][1][0] = nib2h<4>(y);   // k 16+2c, 16+2c+1
        bf[nt][1][1] = nib2h<12>(y);  // k 24+2c, 24+2c+1
      }
      float tmp[4][4][4];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) tmp[i][j][0] = tmp[i][j][1] = tmp[i][j][2] = tmp[i][j][3] = 0.0f;
#pragma unroll
      for (int mt = 0; mt < 4; mt++) {
        if (mt >= mt_active) break;
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
          const float* ap = As + (mt * 16 + r4) * SA + blk * 32 + ks * 16 + 2 * c;
          const float2 x0 = *reinterpret_cast<const float2*>(ap);
          const float2 x1 = *reinterpret_cast<const float2*>(ap + 8 * SA);
          const float2 x2 = *reinterpret_cast<const float2*>(ap + 8);
          const float2 x3 = *reinterpret_cast<const float2*>(ap + 8 * SA + 8);
          const uint32_t a[4] = {f2h2(x0.x, x0.y), f2h2(x1.x, x1.y), f2h2(x2.x, x2.y), f2h2(x3.x, x3.y)};
#pragma unroll
          for (int nt = 0; nt < 4; nt++) mma_f16(tmp[mt][nt], a, bf[nt][ks][0], bf[nt][ks][1]);
        }
      }
      // acc += tmp * block scale of the output column (C fragment columns nt * 8 + 2c, + 1)
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        const float s0 = __half2float(Ds[(nt * 8 + 2 * c) * 2 + blk]);
        const float s1 = __half2float(Ds[(nt * 8 + 2 * c + 1) * 2 + blk]);
#pragma unroll
        for (int mt = 0; mt < 4; mt++) {
          if (mt >= mt_active) break;
          acc[mt][nt][0] += tmp[mt][nt][0] * s0;
          acc[mt][nt][1] += tmp[mt][nt][1] * s1;
          acc[mt][nt][2] += tmp[mt][nt][2] * s0;
          acc[mt][nt][3] += tmp[mt][nt][3] * s1;
        }
      }
    }
  }
  cp_wait<0>();
  if (!warp_cols) return;
  // ---- store ----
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
}  // namespace v2

int g_version = 0;  // 0 = not chosen yet: G4_GEMM_Q4 (1 = v1, default 2)
int g_stages = 2;
int version() {
  if (!g_version) {
    const char* e = std::getenv("G4_GEMM_Q4");
    g_version = (e && *e == '1') ? 1 : 2;
    const char* st = std::getenv("G4_GEMM_STAGES");
    if (st && *st) g_stages = std::atoi(st) == 3 ? 3 : 2;
  }
  return g_version;
}
template <int STAGES>
void launch_v2(const GemmQ4Args& a, const GemmTask* tasks, int ny, int M, cudaStream_t s) {
  static bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(v2::gemm_q4s_v2_kernel<STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    v2::smem_bytes(STAGES)));
    return true;
  }();
  (void)attr;
  dim3 grid((a.N + v2::BN - 1) / v2::BN, ny);
  v2::gemm_q4s_v2_kernel<STAGES><<<grid, v2::kThreads, v2::smem_bytes(STAGES), s>>>(a, tasks, M);
}
void launch(const GemmQ4Args& a, const GemmTask* tasks, int ny, int M, cudaStream_t s) {
  if (version() == 1) {
    gemm_q4s_kernel<<<dim3(a.N / BN, ny), kThreads, 0, s>>>(a, tasks, M);
  } else if (g_stages == 3) {
    launch_v2<3>(a, tasks, ny, M, s);
  } else {
    launch_v2<2>(a, tasks, ny, M, s);
  }
  CUDA_CHECK_LAST();
}

}  // namespace

void set_gemm_q4s_version(int version, int stages) {
  g_version = version;
  g_stages = stages;
}

void gemm_q4s_tasks(const GemmQ4Args& a, const GemmTask* tasks, int n_tasks, cudaStream_t s) {
  if (n_tasks <= 0) return;
  launch(a, tasks, n_tasks, 0, s);
}

void gemm_q4s(const uint8_t* W, int N, int K, const float* A, int M, float* C, cudaStream_t s) {
  if (M <= 0) return;
  GemmQ4Args a{W, 0, 0, static_cast<size_t>(N) * (K / 32) * 16, N, K, A, K, nullptr, C, N};
  launch(a, nullptr, (M + BM - 1) / BM, M, s);
}

}  // namespace engine::cuda
