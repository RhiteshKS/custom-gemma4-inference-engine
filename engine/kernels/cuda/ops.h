#pragma once
// Reusable CUDA kernels (model-agnostic). Activations are fp32; weights use the engine formats:
//   q4s  Q4_0 split: [rows][K/32][16] nibbles, then [rows][K/32] f16 scales  (tools/convert.py)
//   q6k  Q6_K blocks (210 bytes / 256 weights)
#include <cuda_runtime.h>

#include <cstdint>

namespace engine::cuda {

// "q6s" plane layout (tools/convert.py): w[i] = d[i/256] * sc[i/16] * (q6[i] - 32)
struct Q6Planes {
  const uint8_t* ql;  // [rows][K/2]: split == 0: the 4 low bits of q; split == 1: n = q >> 2 (4 high bits);
                      // element i's nibble at bits 4*(i&1) of byte i/2 either way
  const uint8_t* qh;  // [rows][K/4]: split == 0: the 2 high bits of q; split == 1: q & 3; element i at bits
                      // 2*(i&3) of byte i/4 either way
  const int8_t* sc;   // [rows][K/16]
  const uint16_t* d;  // [rows][K/256] f16
  int split = 0;      // ql layout (repack_q6_ql: lossless, in place)
};
// Rewrites ql / qh in place into the split layout (same bytes per row, same q values) and sets W.split. The progressive
// LM head's first pass reads only the ql plane (4 of the 6 bits) plus the scales.
void repack_q6_ql(Q6Planes& W, int rows, int K, cudaStream_t s);

// Exact greedy LM head with progressive precision (W.split required): pass 1 reads only the top 4 of the 6 bits of
// every row and bounds each logit (quantization interval + fp32 rounding); rows that cannot reach the maximum after
// the softcap are dropped; the survivors are recomputed with exactly the arithmetic of gemv_q6s_softcap_argmax, so the
// argmax (and its lowest-row tie-break) is the same. No logits are written. Scratch from lm_head_prog_scratch_bytes.
struct LmHeadProgScratch {
  float* ub = nullptr;             // [rows] softcapped upper bounds
  int* cand = nullptr;             // [rows] surviving rows
  unsigned* lo_key = nullptr;      // ordered max of the softcapped lower bounds
  int* count = nullptr;            // survivors this token
  int* last_count = nullptr;       // survivors of the previous call (statistics)
};
size_t lm_head_prog_scratch_bytes(int rows);
LmHeadProgScratch lm_head_prog_scratch(void* mem, int rows);
void lm_head_greedy_prog(const Q6Planes& W, int rows, int K, const float* x, float cap, const LmHeadProgScratch& sc,
                         unsigned long long* key, int* out, cudaStream_t s);

// The progressive head for n <= kLmMaxRows rows x[n][K] (speculative verification): the 4-bit pass reads the
// weights once for all rows; row i uses scratch sc[i] and key keys[i] and writes its argmax to out[i] (the same token
// as lm_head_greedy_prog on that row alone).
constexpr int kLmMaxRows = 4;
struct LmProgRowScratch {
  float* ub[kLmMaxRows];
  unsigned* lo_key[kLmMaxRows];
};
void lm_head_greedy_prog_rows(const Q6Planes& W, int rows, int K, const float* x, int n, float cap,
                              const LmHeadProgScratch* sc, unsigned long long* keys, int* out, cudaStream_t s);

// y[r] = sum_k W[r,k] x[k]
void gemv_q4s(const uint8_t* W, int rows, int K, const float* x, float* y, cudaStream_t s);
void gemv_f32(const float* W, int rows, int K, const float* x, float* y, cudaStream_t s);

// LM head: y[r] = cap * tanh((W x)[r] / cap) and the argmax of y (ties -> lowest row) written to *out.
// `key` is an 8-byte device scratch word that must be zero before the first call (it is reset after each use).
void gemv_q6s_softcap_argmax(const Q6Planes& W, int rows, int K, const float* x, float cap, float* y,
                             unsigned long long* key, int* out, cudaStream_t s);

// x = row `*tok` of a q6s matrix [rows][K], times `scale`
void embed_q6s(const Q6Planes& E, int K, const int* tok, float scale, float* x, cudaStream_t s);

// y = x / rms(x) * (w ? w : 1) * extra_scale, per row of length n (rows are contiguous, stride n)
void rmsnorm(const float* x, const float* w, float extra_scale, float eps, float* y, int n, cudaStream_t s,
             int rows = 1);
// the same for rows x[rows_idx[i]] -> y[i] (bitwise identical per row)
void rmsnorm_gather(const float* x, const int* rows_idx, const float* w, float extra_scale, float eps, float* y, int n,
                    cudaStream_t s, int rows);
// dst[rows_idx[i]] += src[i], per row of length n (rows_idx without duplicates)
void add_rows_scatter(float* dst, const int* rows_idx, const float* src, int n, cudaStream_t s, int rows);
// resid += x / rms(x) * w, per row
void add_rmsnorm(float* resid, const float* x, const float* w, float eps, int n, cudaStream_t s, int rows = 1);

// y[i] = gelu_tanh(g[i]) * u[i]
void gelu_mul(const float* g, const float* u, float* y, int n, cudaStream_t s);
// rows of [gate (F) | up (F)] -> y[r][i] = gelu_tanh(gate) * up
void gelu_mul_split(const float* gu, int F, int rows, float* y, cudaStream_t s);

// x[r] = row toks[r] of a q6s matrix, times `scale`, for r < rows
void embed_q6s_rows(const Q6Planes& E, int K, const int* toks, int rows, float scale, float* x, cudaStream_t s);

// C[M][N] = A[M][K] * W[N][K]^T, fp32 (small N, e.g. a router)
void gemm_f32(const float* W, int N, int K, const float* A, int M, float* C, cudaStream_t s);


}  // namespace engine::cuda
