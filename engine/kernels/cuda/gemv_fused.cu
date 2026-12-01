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

}  // namespace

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
