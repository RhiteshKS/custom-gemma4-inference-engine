#pragma once
// CPU kernels for "q4s" weights (Q4_0 split layout, see tools/convert.py) on AVX2 + AVX-VNNI.
#include <cstdint>

#include "engine/core/thread_pool.h"

namespace engine::cpu {

// Activation vector quantized per 32-element block: q[i] = round(x[i] / d[b]), d = max|x| / 127,
// plus each block's sum of q (needed for the unsigned-nibble correction term).
struct Q8Vec {
  int8_t* q;
  float* d;
  int32_t* sum;
  int n_blocks;
};

void quantize_q8(const float* x, int n, Q8Vec out);

// dot(q4s row, q8 vector) over nb blocks of 32. `qs` = nb * 16 bytes, `d` = nb f16 scales.
float dot_q4s_q8(const uint8_t* qs, const uint16_t* d, const Q8Vec& x);

// One MoE expert's weights, q4s layout.
struct ExpertWeights {
  const uint8_t* gu_qs;   // [2F][H/32][16]  rows 0..F-1 = gate, F..2F-1 = up
  const uint16_t* gu_d;   // [2F][H/32]
  const uint8_t* dn_qs;   // [H][F/32][16]
  const uint16_t* dn_d;   // [H][F/32]
};

// out[H] = sum_e w[e] * down_e( gelu_tanh(gate_e(x)) * up_e(x) ), computed on `pool`.
// Scratch must be allocated with MoeScratch::create.
struct MoeScratch {
  int H, F, max_experts;
  Q8Vec xq;
  float* act;      // [max_experts][2F]
  Q8Vec* aq;       // [max_experts]
  static MoeScratch create(int H, int F, int max_experts);
};

// exact_fp32 = true skips activation quantization (slow; used to validate against the fp32 reference).
void moe_forward(SpinPool& pool, const float* x, int n_experts, const ExpertWeights* experts,
                 const float* weights, float* out, MoeScratch& s, bool exact_fp32 = false);

// ---- batched (prefill): each expert applied to all of its tokens, weights read from RAM once ----
struct ExpertJob {
  ExpertWeights w;
  const int* tokens;     // rows of X / out
  const float* weights;  // routing weight per token
  int n;
};

struct MoeBatchScratch {
  int H, F, max_tokens, max_pairs;
  Q8Vec* xq;    // [max_tokens]
  float* act;   // [max_pairs][2F]
  Q8Vec* aq;    // [max_pairs]
  float* a32;   // [max_pairs][F] (exact mode)
  static MoeBatchScratch create(int H, int F, int max_tokens, int max_pairs);
};

// out[t] = sum over jobs containing t of weight * expert(X[t]), for t < T (rows without any job are zeroed).
void moe_forward_batched(SpinPool& pool, const float* X, int T, const ExpertJob* jobs, int n_jobs, float* out,
                         MoeBatchScratch& s, bool exact_fp32 = false);

// Several rows (speculative verification, T <= 8 rows of <= 8 experts): row t computes row_experts[t][0..n) in that
// order; each distinct expert (by key) is read from RAM once for all rows that chose it. out[t] is bitwise identical
// to moe_forward(row t alone) (same per-pair arithmetic; per row the same summation order).
struct RowExpert {
  int key;  // identity of the expert (e.g. layer * 128 + id)
  ExpertWeights w;
  float weight;
};
void moe_forward_rows(SpinPool& pool, const float* X, int x_stride, int T, const RowExpert* const* row_experts,
                      const int* n_per_row, float* out, MoeBatchScratch& s);

// Cumulative phase timings of moe_forward (ms), for profiling.
struct MoeProfile {
  double quant = 0, gate_up = 0, act = 0, down = 0;
  int calls = 0;
};
extern MoeProfile g_moe_profile;
struct MoeBatchProfile {
  long calls = 0, experts = 0, pairs = 0;
  double quant = 0, gate_up = 0, act = 0, down = 0;  // ms, cumulative
};
extern MoeBatchProfile g_moe_batch_profile;

// dot(q4s row, fp32 vector), exact up to fp32 rounding
float dot_q4s_f32(const uint8_t* qs, const uint16_t* d, const float* x, int nb);

}  // namespace engine::cpu
