#include <algorithm>
#include <cstdlib>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/common.cuh"
#include "engine/kernels/cuda/gemv_fused.h"

namespace engine::cuda {

namespace {

constexpr int kWarps = 8;
constexpr int kMaxK = 8192;

int persistent_grid() {
  static int g = 0;
  if (!g) {
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    g = sms * 8;
  }
  return g;
}

// Stage x (optionally RMS-normalised and scaled) into shared memory in the padded layout q4s_row_dot expects.
__device__ __forceinline__ void stage_x(float* xs, const float* __restrict__ x, int K, const float* __restrict__ nw,
                                        float eps, float extra, float* red) {
  float r = 1.0f;
  if (nw) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss, red);
    r = rsqrtf(ss / K + eps) * extra;
  }
  for (int i = threadIdx.x; i < K; i += blockDim.x) xs[(i >> 5) * 33 + (i & 31)] = nw ? x[i] * r * nw[i] : x[i];
  __syncthreads();
}

__global__ void __launch_bounds__(kWarps * 32) gemv_fused_kernel(GemvOut a, GemvOut b, GemvOut c, int K,
                                                                 const float* __restrict__ x,
                                                                 const float* __restrict__ nw, float eps,
                                                                 float extra) {
  extern __shared__ float xs[];
  __shared__ float red[32];
  stage_x(xs, x, K, nw, eps, extra, red);
  const int nb = K / 32, lane = threadIdx.x & 31;
  const int total = a.rows + b.rows + c.rows;
  for (int row = blockIdx.x * kWarps + (threadIdx.x >> 5); row < total; row += gridDim.x * kWarps) {
    const GemvOut* m = &a;
    int r = row;
    if (r >= a.rows) {
      r -= a.rows;
      m = &b;
      if (r >= b.rows) {
        r -= b.rows;
        m = &c;
      }
    }
    const __half* d = reinterpret_cast<const __half*>(m->w + static_cast<size_t>(m->rows) * nb * 16);
    float acc = q4s_row_dot(m->w + static_cast<size_t>(r) * nb * 16, d + static_cast<size_t>(r) * nb, nb, xs);
    if (lane == 0) m->y[r] = acc;
  }
}

__global__ void __launch_bounds__(kWarps * 32) gate_up_gelu_kernel(const uint8_t* __restrict__ Wg,
                                                                   const uint8_t* __restrict__ Wu, int F, int K,
                                                                   const float* __restrict__ x,
                                                                   const float* __restrict__ nw, float eps,
                                                                   float* __restrict__ out) {
  extern __shared__ float xs[];
  __shared__ float red[32];
  stage_x(xs, x, K, nw, eps, 1.0f, red);
  const int nb = K / 32, lane = threadIdx.x & 31;
  const __half* dg = reinterpret_cast<const __half*>(Wg + static_cast<size_t>(F) * nb * 16);
  const __half* du = reinterpret_cast<const __half*>(Wu + static_cast<size_t>(F) * nb * 16);
  for (int row = blockIdx.x * kWarps + (threadIdx.x >> 5); row < F; row += gridDim.x * kWarps) {
    float g = q4s_row_dot(Wg + static_cast<size_t>(row) * nb * 16, dg + static_cast<size_t>(row) * nb, nb, xs);
    float u = q4s_row_dot(Wu + static_cast<size_t>(row) * nb * 16, du + static_cast<size_t>(row) * nb, nb, xs);
    if (lane == 0) out[row] = gelu_tanh(g) * u;
  }
}

// ---- R rows per warp step (q4s_rows_dot: R x the loads in flight, bitwise-identical rows) ----
template <int R>
__global__ void __launch_bounds__(kWarps * 32) gemv_fused_rows_kernel(GemvOut a, GemvOut b, GemvOut c, int K,
                                                                      const float* __restrict__ x,
                                                                      const float* __restrict__ nw, float eps,
                                                                      float extra) {
  extern __shared__ float xs[];
  __shared__ float red[32];
  stage_x(xs, x, K, nw, eps, extra, red);
  const int nb = K / 32, lane = threadIdx.x & 31;
  const int total = a.rows + b.rows + c.rows;
  for (int row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * R; row0 < total; row0 += gridDim.x * kWarps * R) {
    const uint8_t* q[R];
    const __half* d[R];
    float* y[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
      int r = min(row0 + i, total - 1);
      const GemvOut* m = &a;
      if (r >= a.rows) {
        r -= a.rows;
        m = &b;
        if (r >= b.rows) {
          r -= b.rows;
          m = &c;
        }
      }
      q[i] = m->w + static_cast<size_t>(r) * nb * 16;
      d[i] = reinterpret_cast<const __half*>(m->w + static_cast<size_t>(m->rows) * nb * 16) + static_cast<size_t>(r) * nb;
      y[i] = m->y + r;
    }
    float o[R];
    q4s_rows_dot<R>(q, d, nb, xs, o);
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < R; i++)
        if (row0 + i < total) *y[i] = o[i];
    }
  }
}

// 2 output rows per warp step = 4 dot products (gate and up of each row)
__global__ void __launch_bounds__(kWarps * 32) gate_up_gelu_rows_kernel(const uint8_t* __restrict__ Wg,
                                                                        const uint8_t* __restrict__ Wu, int F, int K,
                                                                        const float* __restrict__ x,
                                                                        const float* __restrict__ nw, float eps,
                                                                        float* __restrict__ out) {
  extern __shared__ float xs[];
  __shared__ float red[32];
  stage_x(xs, x, K, nw, eps, 1.0f, red);
  const int nb = K / 32, lane = threadIdx.x & 31;
  const __half* dg = reinterpret_cast<const __half*>(Wg + static_cast<size_t>(F) * nb * 16);
  const __half* du = reinterpret_cast<const __half*>(Wu + static_cast<size_t>(F) * nb * 16);
  for (int row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * 2; row0 < F; row0 += gridDim.x * kWarps * 2) {
    const int r1 = min(row0 + 1, F - 1);
    const uint8_t* q[4] = {Wg + static_cast<size_t>(row0) * nb * 16, Wu + static_cast<size_t>(row0) * nb * 16,
                           Wg + static_cast<size_t>(r1) * nb * 16, Wu + static_cast<size_t>(r1) * nb * 16};
    const __half* d[4] = {dg + static_cast<size_t>(row0) * nb, du + static_cast<size_t>(row0) * nb,
                          dg + static_cast<size_t>(r1) * nb, du + static_cast<size_t>(r1) * nb};
    float o[4];
    q4s_rows_dot<4>(q, d, nb, xs, o);
    if (lane == 0) {
      out[row0] = gelu_tanh(o[0]) * o[1];
      if (row0 + 1 < F) out[row0 + 1] = gelu_tanh(o[2]) * o[3];
    }
  }
}

// ---- configurable launch (warps per block, rows per warp step); bitwise identical to gemv_fused_kernel ----
// Norm: the sum of squares is always taken as 256 per-thread partials (thread t: x[t], x[t+256], ...) reduced exactly
// like block_sum with 8 warps (extra warps contribute exact zeros), so rms(x) does not depend on the block size.
template <int WARPS, int R>
__global__ void __launch_bounds__(WARPS * 32) gemv_cfg_kernel(GemvOut a, GemvOut b, GemvOut c, int K,
                                                               const float* __restrict__ x,
                                                               const float* __restrict__ nw, float eps, float extra) {
  extern __shared__ float xs[];
  __shared__ float red[32];
  float r = 1.0f;
  if (nw) {
    float ss = 0.0f;
    if (threadIdx.x < 256)
      for (int i = threadIdx.x; i < K; i += 256) ss += x[i] * x[i];
    ss = block_sum(ss, red);
    r = rsqrtf(ss / K + eps) * extra;
  }
  for (int i = threadIdx.x; i < K; i += blockDim.x) xs[(i >> 5) * 33 + (i & 31)] = nw ? x[i] * r * nw[i] : x[i];
  __syncthreads();
  const int nb = K / 32, lane = threadIdx.x & 31;
  const int total = a.rows + b.rows + c.rows;
  for (int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R; row0 < total; row0 += gridDim.x * WARPS * R) {
    const uint8_t* q[R];
    const __half* d[R];
    float* y[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
      int rr = min(row0 + i, total - 1);
      const GemvOut* m = &a;
      if (rr >= a.rows) {
        rr -= a.rows;
        m = &b;
        if (rr >= b.rows) {
          rr -= b.rows;
          m = &c;
        }
      }
      q[i] = m->w + static_cast<size_t>(rr) * nb * 16;
      d[i] = reinterpret_cast<const __half*>(m->w + static_cast<size_t>(m->rows) * nb * 16) + static_cast<size_t>(rr) * nb;
      y[i] = m->y + rr;
    }
    float o[R];
    if constexpr (R == 1) o[0] = q4s_row_dot(q[0], d[0], nb, xs);
    else q4s_rows_dot<R>(q, d, nb, xs, o);
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < R; i++)
        if (row0 + i < total) *y[i] = o[i];
    }
  }
}

template <int WARPS, int R>
void launch_cfg(const GemvConfig& cfg, const GemvOut& a, const GemvOut& b, const GemvOut& c, int K, const float* x,
                const float* nw, float eps, float extra, cudaStream_t s) {
  const size_t smem = sizeof(float) * (K / 32) * 33;
  static bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(gemv_cfg_kernel<WARPS, R>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    sizeof(float) * (kMaxK / 32) * 33));
    return true;
  }();
  (void)attr;
  const int total = a.rows + b.rows + c.rows;
  const int grid = std::min(persistent_grid() / 8 * cfg.blocks_per_sm, (total + WARPS * R - 1) / (WARPS * R));
  gemv_cfg_kernel<WARPS, R><<<std::max(grid, 1), WARPS * 32, smem, s>>>(a, b, c, K, x, nw, eps, extra);
}

// Opt-in (G4_GEMV_ROWS=4): measured 3-13% slower than one row per warp step at the model's decode shapes (the
// persistent grid already keeps enough loads in flight: 200-275 GB/s), unlike the per-expert kernels (moe_gpu).
constexpr int kRowsPerWarp = 4;
bool rows_kernels() {
  static const bool on = [] {
    const char* e = std::getenv("G4_GEMV_ROWS");
    return e && *e == '4';
  }();
  return on;
}

// ---- several input vectors (speculative verification): each weight row is loaded once and dotted with NI inputs.
// Per (row, input) the arithmetic is exactly q4s_row_dot's (per-lane block order, per-block expression, warp
// reduction) and the input's RMSNorm is the 256-partial form of gemv_cfg_kernel, so every output equals the
// single-input kernels' bit for bit.
// Stages NI inputs (row i at x + i*K), each RMS-normalised like gemv_cfg_kernel (256 per-thread partials).
template <int NI>
__device__ __forceinline__ void stage_multi(float* xs, int xs_stride, const float* __restrict__ x, int K,
                                            const float* __restrict__ nw, float eps, float extra, float* red) {
#pragma unroll
  for (int i = 0; i < NI; i++) {
    const float* xi = x + static_cast<size_t>(i) * K;
    float r = 1.0f;
    if (nw) {
      float ss = 0.0f;
      if (threadIdx.x < 256)
        for (int k = threadIdx.x; k < K; k += 256) ss += xi[k] * xi[k];
      ss = block_sum(ss, red);
      r = rsqrtf(ss / K + eps) * extra;
    }
    float* xo = xs + i * xs_stride;
    for (int k = threadIdx.x; k < K; k += blockDim.x) xo[(k >> 5) * 33 + (k & 31)] = nw ? xi[k] * r * nw[k] : xi[k];
  }
  __syncthreads();
}

template <int WARPS, int R, int NI>
__global__ void __launch_bounds__(WARPS * 32) gemv_multi_kernel(GemvOut a, GemvOut b, GemvOut c, int K,
                                                                const float* __restrict__ x, int y_row0,
                                                                const float* __restrict__ nw, float eps, float extra) {
  extern __shared__ float xs[];
  __shared__ float red[32];
  const int nb = K / 32, xs_stride = nb * 33;
  stage_multi<NI>(xs, xs_stride, x, K, nw, eps, extra, red);
  const int lane = threadIdx.x & 31;
  const int total = a.rows + b.rows + c.rows;
  for (int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R; row0 < total; row0 += gridDim.x * WARPS * R) {
    const uint8_t* q[R];
    const __half* d[R];
    float* y[R];
    int ys[R];
#pragma unroll
    for (int i = 0; i < R; i++) {
      int rr = min(row0 + i, total - 1);
      const GemvOut* m = &a;
      if (rr >= a.rows) {
        rr -= a.rows;
        m = &b;
        if (rr >= b.rows) {
          rr -= b.rows;
          m = &c;
        }
      }
      q[i] = m->w + static_cast<size_t>(rr) * nb * 16;
      d[i] = reinterpret_cast<const __half*>(m->w + static_cast<size_t>(m->rows) * nb * 16) + static_cast<size_t>(rr) * nb;
      y[i] = m->y + static_cast<size_t>(y_row0) * m->rows + rr;
      ys[i] = m->rows;
    }
    float o[NI][R];
    q4s_rows_dot_multi<R, NI>(q, d, nb, xs, xs_stride, o);
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < R; i++)
        if (row0 + i < total)
#pragma unroll
          for (int n = 0; n < NI; n++) y[i][static_cast<size_t>(n) * ys[i]] = o[n][i];
    }
  }
}

// R output rows per warp step = 2R dot products (gate and up of each row)
template <int WARPS, int R, int NI>
__global__ void __launch_bounds__(WARPS * 32) gate_up_gelu_multi_kernel(const uint8_t* __restrict__ Wg,
                                                                        const uint8_t* __restrict__ Wu, int F, int K,
                                                                        const float* __restrict__ x,
                                                                        const float* __restrict__ nw, float eps,
                                                                        float* __restrict__ out) {
  extern __shared__ float xs[];
  __shared__ float red[32];
  const int nb = K / 32, xs_stride = nb * 33;
  stage_multi<NI>(xs, xs_stride, x, K, nw, eps, 1.0f, red);
  const int lane = threadIdx.x & 31;
  const __half* dg = reinterpret_cast<const __half*>(Wg + static_cast<size_t>(F) * nb * 16);
  const __half* du = reinterpret_cast<const __half*>(Wu + static_cast<size_t>(F) * nb * 16);
  for (int row0 = (blockIdx.x * WARPS + (threadIdx.x >> 5)) * R; row0 < F; row0 += gridDim.x * WARPS * R) {
    const uint8_t* q[2 * R];
    const __half* d[2 * R];
#pragma unroll
    for (int i = 0; i < R; i++) {
      const int r = min(row0 + i, F - 1);
      q[2 * i] = Wg + static_cast<size_t>(r) * nb * 16;
      q[2 * i + 1] = Wu + static_cast<size_t>(r) * nb * 16;
      d[2 * i] = dg + static_cast<size_t>(r) * nb;
      d[2 * i + 1] = du + static_cast<size_t>(r) * nb;
    }
    float o[NI][2 * R];
    q4s_rows_dot_multi<2 * R, NI>(q, d, nb, xs, xs_stride, o);
    if (lane == 0)
#pragma unroll
      for (int i = 0; i < R; i++)
        if (row0 + i < F)
#pragma unroll
          for (int n = 0; n < NI; n++)
            out[static_cast<size_t>(n) * F + row0 + i] = gelu_tanh(o[n][2 * i]) * o[n][2 * i + 1];
  }
}

constexpr size_t kMultiSmemMax = 96 * 1024;

template <int W, int R, int NI>
void launch_gemv_multi(int grid, size_t smem, const GemvOut& a, const GemvOut& b, const GemvOut& c, int K,
                       const float* x, int i0, const float* nw, float eps, float extra, cudaStream_t s) {
  static bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(gemv_multi_kernel<W, R, NI>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(kMultiSmemMax)));
    return true;
  }();
  (void)attr;
  gemv_multi_kernel<W, R, NI><<<grid, W * 32, smem, s>>>(a, b, c, K, x, i0, nw, eps, extra);
}
template <int W, int R, int NI>
void launch_gu_multi(int grid, size_t smem, const uint8_t* Wg, const uint8_t* Wu, int F, int K, const float* x,
                     const float* nw, float eps, float* out, cudaStream_t s) {
  static bool attr = [] {
    CUDA_CHECK(cudaFuncSetAttribute(gate_up_gelu_multi_kernel<W, R, NI>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(kMultiSmemMax)));
    return true;
  }();
  (void)attr;
  gate_up_gelu_multi_kernel<W, R, NI><<<grid, W * 32, smem, s>>>(Wg, Wu, F, K, x, nw, eps, out);
}

// dispatch over the number of inputs (1..4)
#define G4_MULTI_NI(FN, W, R, ni, ...)       \
  switch (ni) {                              \
    case 1: FN<W, R, 1>(__VA_ARGS__); break; \
    case 2: FN<W, R, 2>(__VA_ARGS__); break; \
    case 3: FN<W, R, 3>(__VA_ARGS__); break; \
    default: FN<W, R, 4>(__VA_ARGS__); break; \
  }

}  // namespace

// tools/bench_kernels/tune_multi (RTX 5060 Laptop, DRAM-streamed weights; all configurations bitwise identical).
// Time relative to one single-input call: n = 2 ~1.15-1.25x, n = 3 ~1.3-1.6x, n = 4 ~1.6-1.9x (O global, K = 8192:
// at most 2 inputs per launch fit in shared memory).
GemvConfig gemv_rows_config_for(int total_rows, int K, int n) {
  (void)total_rows;
  if (n <= 2 || K > 4096) return GemvConfig{16, 4, 1};
  if (K == 4096 && n == 3) return GemvConfig{16, 2, 1};
  return GemvConfig{8, 4, 1};
}
GemvConfig gate_up_rows_config_for(int F, int K, int n) {
  (void)F;
  (void)K;
  if (n <= 2) return GemvConfig{16, 2, 1};
  if (n == 3) return GemvConfig{16, 1, 1};
  return GemvConfig{8, 2, 1};
}

void gemv_q4s_fused_rows(const GemvOut& a, const GemvOut& b, const GemvOut& c, int K, const float* x, int n,
                         const float* norm_w, float eps, float extra, cudaStream_t s, const GemvConfig* cfg_in) {
  const int total = a.rows + b.rows + c.rows;
  if (total <= 0 || n <= 0) return;
  ENGINE_CHECK(K <= kMaxK && K % 32 == 0, "gemv_q4s_fused_rows: bad K %d", K);
  const GemvConfig cfg = cfg_in ? *cfg_in : gemv_rows_config_for(total, K, n);
  ENGINE_CHECK(cfg.warps >= 8, "gemv_q4s_fused_rows: >= 8 warps");
  const size_t per = sizeof(float) * (K / 32) * 33;
  const int max_ni = std::max(1, std::min<int>(4, static_cast<int>(kMultiSmemMax / per)));
  const int grid = std::max(1, std::min(persistent_grid() / 8 * cfg.blocks_per_sm,
                                        (total + cfg.warps * cfg.rows - 1) / (cfg.warps * cfg.rows)));
  for (int i0 = 0; i0 < n; i0 += max_ni) {
    const int ni = std::min(max_ni, n - i0);
    const float* xi = x + static_cast<size_t>(i0) * K;
    const size_t smem = per * ni;
    bool done = false;
#define G4_GEMV_M(W, R)                                                                              \
  if (!done && cfg.warps == W && cfg.rows == R) {                                                    \
    G4_MULTI_NI(launch_gemv_multi, W, R, ni, grid, smem, a, b, c, K, xi, i0, norm_w, eps, extra, s)  \
    done = true;                                                                                     \
  }
    G4_GEMV_M(8, 1) G4_GEMV_M(8, 2) G4_GEMV_M(8, 4)
    G4_GEMV_M(16, 1) G4_GEMV_M(16, 2) G4_GEMV_M(16, 4)
    G4_GEMV_M(32, 1) G4_GEMV_M(32, 2) G4_GEMV_M(32, 4)
#undef G4_GEMV_M
    ENGINE_CHECK(done, "gemv_q4s_fused_rows: unsupported config %d x %d", cfg.warps, cfg.rows);
    CUDA_CHECK_LAST();
  }
}

void gemv_q4s_gate_up_gelu_rows(const uint8_t* Wg, const uint8_t* Wu, int F, int K, const float* x, int n,
                                const float* norm_w, float eps, float* out, cudaStream_t s, const GemvConfig* cfg_in) {
  if (n <= 0) return;
  const GemvConfig cfg = cfg_in ? *cfg_in : gate_up_rows_config_for(F, K, n);
  ENGINE_CHECK(cfg.warps >= 8, "gemv_q4s_gate_up_gelu_rows: >= 8 warps");
  const size_t per = sizeof(float) * (K / 32) * 33;
  const int max_ni = std::max(1, std::min<int>(4, static_cast<int>(kMultiSmemMax / per)));
  const int grid = std::max(1, std::min(persistent_grid() / 8 * cfg.blocks_per_sm,
                                        (F + cfg.warps * cfg.rows - 1) / (cfg.warps * cfg.rows)));
  for (int i0 = 0; i0 < n; i0 += max_ni) {
    const int ni = std::min(max_ni, n - i0);
    const float* xi = x + static_cast<size_t>(i0) * K;
    float* oi = out + static_cast<size_t>(i0) * F;
    const size_t smem = per * ni;
    bool done = false;
#define G4_GU_M(W, R)                                                                         \
  if (!done && cfg.warps == W && cfg.rows == R) {                                             \
    G4_MULTI_NI(launch_gu_multi, W, R, ni, grid, smem, Wg, Wu, F, K, xi, norm_w, eps, oi, s)  \
    done = true;                                                                              \
  }
    G4_GU_M(8, 1) G4_GU_M(8, 2) G4_GU_M(16, 1) G4_GU_M(16, 2) G4_GU_M(32, 1) G4_GU_M(32, 2)
#undef G4_GU_M
    ENGINE_CHECK(done, "gemv_q4s_gate_up_gelu_rows: unsupported config %d x %d", cfg.warps, cfg.rows);
    CUDA_CHECK_LAST();
  }
}

void gemv_q4s_fused(const GemvOut& a, const GemvOut& b, const GemvOut& c, int K, const float* x, const float* norm_w,
                    float eps, float extra, cudaStream_t s) {
  const int total = a.rows + b.rows + c.rows;
  if (total <= 0) return;
  ENGINE_CHECK(K <= kMaxK && K % 32 == 0, "gemv_q4s_fused: bad K %d", K);
  static const bool tuned = [] {  // G4_GEMV_TUNED=0: the untuned launch (8 warps, 1 row, 8 blocks/SM) for A/B
    const char* e = std::getenv("G4_GEMV_TUNED");
    return !(e && *e == '0');
  }();
  if (tuned && !rows_kernels()) {
    gemv_q4s_fused_cfg(gemv_config_for(total, K, norm_w != nullptr), a, b, c, K, x, norm_w, eps, extra, s);
    return;
  }
  if (rows_kernels()) {
    const int grid = std::min(persistent_grid(), (total + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp));
    gemv_fused_rows_kernel<kRowsPerWarp><<<grid, kWarps * 32, sizeof(float) * (K / 32) * 33, s>>>(a, b, c, K, x,
                                                                                                  norm_w, eps, extra);
  } else {
    const int grid = std::min(persistent_grid(), (total + kWarps - 1) / kWarps);
    gemv_fused_kernel<<<grid, kWarps * 32, sizeof(float) * (K / 32) * 33, s>>>(a, b, c, K, x, norm_w, eps, extra);
  }
  CUDA_CHECK_LAST();
}

void gemv_q4s_fused_cfg(const GemvConfig& cfg, const GemvOut& a, const GemvOut& b, const GemvOut& c, int K,
                        const float* x, const float* norm_w, float eps, float extra, cudaStream_t s) {
  if (a.rows + b.rows + c.rows <= 0) return;
  ENGINE_CHECK(K <= kMaxK && K % 32 == 0, "gemv_q4s_fused: bad K %d", K);
  ENGINE_CHECK(!norm_w || cfg.warps >= 8, "gemv_q4s_fused_cfg: a normalised input needs >= 8 warps");
#define G4_GEMV_CASE(W, R)                                                \
  if (cfg.warps == W && cfg.rows == R) {                                  \
    launch_cfg<W, R>(cfg, a, b, c, K, x, norm_w, eps, extra, s);          \
    CUDA_CHECK_LAST();                                                    \
    return;                                                               \
  }
  G4_GEMV_CASE(4, 1) G4_GEMV_CASE(4, 2) G4_GEMV_CASE(4, 4)
  G4_GEMV_CASE(8, 1) G4_GEMV_CASE(8, 2) G4_GEMV_CASE(8, 4)
  G4_GEMV_CASE(16, 1) G4_GEMV_CASE(16, 2) G4_GEMV_CASE(16, 4)
  G4_GEMV_CASE(32, 1) G4_GEMV_CASE(32, 2) G4_GEMV_CASE(32, 4)
#undef G4_GEMV_CASE
  ENGINE_CHECK(false, "gemv_q4s_fused_cfg: unsupported config %d warps x %d rows", cfg.warps, cfg.rows);
}

GemvConfig gemv_config_for(int total_rows, int K, bool norm) {
  // tools/bench_kernels/tune_gemv (RTX 5060 Laptop, weights streamed from DRAM; default = 8 warps, 1 row, 8 blocks/SM):
  //   QKV local 8192x2816 + norm   50.5 -> 43.2 us (32 warps, 2 rows, 1 block/SM)
  //   QKV global 9216x2816 + norm  55.4 -> 50.5 us (same)
  //   O local 2816x4096            28.6 -> 26.1 us (16 warps, 1 row, 2 blocks/SM)
  //   O global 2816x8192           68.7 -> 43.6 us (same: the 33 KB input staging no longer re-runs in 3 waves)
  //   dense down 2816x2112         25.6 -> 20.6 us isolated (16 warps, 1 row, 3 blocks/SM), but no gain inside decode
  //                                (18.8 -> 19.4 us, tools/profile_decode): kept at the default
  if (norm && K == 2816 && total_rows >= 8192) return {32, 2, 1};
  if (!norm && total_rows == 2816 && (K == 4096 || K == 8192)) return {16, 1, 2};
  return GemvConfig{};
}

void gemv_q4s_gate_up_gelu(const uint8_t* Wg, const uint8_t* Wu, int F, int K, const float* x, const float* norm_w,
                           float eps, float* out, cudaStream_t s) {
  if (rows_kernels()) {
    const int grid = std::min(persistent_grid(), (F + kWarps * 2 - 1) / (kWarps * 2));
    gate_up_gelu_rows_kernel<<<grid, kWarps * 32, sizeof(float) * (K / 32) * 33, s>>>(Wg, Wu, F, K, x, norm_w, eps,
                                                                                       out);
  } else {
    const int grid = std::min(persistent_grid(), (F + kWarps - 1) / kWarps);
    gate_up_gelu_kernel<<<grid, kWarps * 32, sizeof(float) * (K / 32) * 33, s>>>(Wg, Wu, F, K, x, norm_w, eps, out);
  }
  CUDA_CHECK_LAST();
}

}  // namespace engine::cuda
