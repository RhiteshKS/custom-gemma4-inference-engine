#include "engine/kernels/cpu/q4_cpu.h"

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "engine/core/timer.h"

namespace engine::cpu {

MoeProfile g_moe_profile;
MoeBatchProfile g_moe_batch_profile;

// Software prefetch of weight rows `G4_CPU_PREFETCH` rows ahead in the batched expert kernel (0 = off, default).
// Results are bitwise identical either way (tools/bench_moe/bench_cpu_expert measures the effect).
static int prefetch_rows() {
  static const int n = [] {
    const char* v = std::getenv("G4_CPU_PREFETCH");
    return v ? std::atoi(v) : 0;
  }();
  return n;
}
static inline void prefetch_range(const void* p, size_t bytes) {
  const char* c = static_cast<const char*>(p);
  for (size_t o = 0; o < bytes; o += 64) _mm_prefetch(c + o, _MM_HINT_T0);
}

static void* aligned(size_t bytes) {
  void* p = std::aligned_alloc(64, (bytes + 63) / 64 * 64);
  std::memset(p, 0, (bytes + 63) / 64 * 64);
  return p;
}

static Q8Vec make_q8(int n) {
  int nb = n / 32;
  return Q8Vec{static_cast<int8_t*>(aligned(n)), static_cast<float*>(aligned(nb * 4)),
               static_cast<int32_t*>(aligned(nb * 4)), nb};
}

MoeScratch MoeScratch::create(int H, int F, int max_experts) {
  MoeScratch s{H, F, max_experts, make_q8(H), nullptr, nullptr};
  s.act = static_cast<float*>(aligned(sizeof(float) * max_experts * 2 * F));
  s.aq = new Q8Vec[max_experts];
  for (int e = 0; e < max_experts; e++) s.aq[e] = make_q8(F);
  return s;
}

void quantize_q8(const float* x, int n, Q8Vec out) {
  for (int b = 0; b < n / 32; b++) {
    const float* xb = x + b * 32;
    __m256 m = _mm256_setzero_ps();
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < 32; i += 8) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(xb + i)));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    float amax = _mm_cvtss_f32(m4);
    float d = amax / 127.0f;
    float id = d > 0 ? 1.0f / d : 0.0f;
    out.d[b] = d;
    int32_t sum = 0;
    for (int i = 0; i < 32; i++) {
      int v = static_cast<int>(std::nearbyint(xb[i] * id));
      out.q[b * 32 + i] = static_cast<int8_t>(v);
      sum += v;
    }
    out.sum[b] = sum;
  }
}

static inline float gelu_tanh(float x) {
  return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

static inline float hsum(__m256 v) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

// w = (nibble - 8) * dw;  sum_i w_i x_i = dw*dx * (sum_i nibble_i q_i - 8 * sum_i q_i)
float dot_q4s_q8(const uint8_t* qs, const uint16_t* d, const Q8Vec& x) {
  const __m128i mask = _mm_set1_epi8(0x0F);
  __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
  float corr = 0.0f;
  const int nb = x.n_blocks;
  int b = 0;
  for (; b + 1 < nb; b += 2) {
    __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + b * 16));
    __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + b * 16 + 16));
    __m256i w0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask), _mm_and_si128(r0, mask));
    __m256i w1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r1, 4), mask), _mm_and_si128(r1, mask));
    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q + b * 32));
    __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q + b * 32 + 32));
    __m256i p0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, x0);
    __m256i p1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w1, x1);
    float s0 = _cvtsh_ss(d[b]) * x.d[b];
    float s1 = _cvtsh_ss(d[b + 1]) * x.d[b + 1];
    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(s1), acc1);
    corr += s0 * static_cast<float>(x.sum[b]) + s1 * static_cast<float>(x.sum[b + 1]);
  }
  for (; b < nb; b++) {
    __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + b * 16));
    __m256i w0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r0, 4), mask), _mm_and_si128(r0, mask));
    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.q + b * 32));
    __m256i p0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, x0);
    float s0 = _cvtsh_ss(d[b]) * x.d[b];
    acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(s0), acc0);
    corr += s0 * static_cast<float>(x.sum[b]);
  }
  return hsum(_mm256_add_ps(acc0, acc1)) - 8.0f * corr;
}

// Sum of each of 8 int32x8 vectors, returned as one int32x8 (lane k = total of v[k]).
static inline __m256i reduce8(__m256i v0, __m256i v1, __m256i v2, __m256i v3, __m256i v4, __m256i v5, __m256i v6,
                              __m256i v7) {
  __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(v0, v1), _mm256_hadd_epi32(v2, v3));  // [0..3 lo | 0..3 hi]
  __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(v4, v5), _mm256_hadd_epi32(v6, v7));  // [4..7 lo | 4..7 hi]
  return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}

// One q4s row against n q8 vectors. The row is unpacked once into L1 (nibbles as unsigned bytes, scales as fp32);
// then per vector, groups of 8 blocks are dotted with VNNI, reduced to one int32 per block, and scaled with a single
// convert + FMA:  sum_b dw_b dx_b (sum_i nib_i q_i - 8 sum_i q_i).
static void dot_q4s_q8_multi(const uint8_t* qs, const uint16_t* d, int nb, const Q8Vec* const* x, int n,
                             float* res, size_t res_stride) {
  alignas(32) uint8_t wu[96 * 32];
  alignas(32) float dw[96];
  const __m128i mask = _mm_set1_epi8(0x0F);
  for (int b = 0; b < nb; b++) {
    __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + b * 16));
    _mm256_store_si256(reinterpret_cast<__m256i*>(wu + b * 32),
                       _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r, 4), mask), _mm_and_si128(r, mask)));
  }
  const int nb8 = nb & ~7;
  for (int b = 0; b < nb8; b += 8)
    _mm256_store_ps(dw + b, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(d + b))));
  for (int b = nb8; b < nb; b++) dw[b] = _cvtsh_ss(d[b]);

  for (int i = 0; i < n; i++) {
    const Q8Vec& xv = *x[i];
    __m256 acc = _mm256_setzero_ps(), corr = _mm256_setzero_ps();
    for (int b = 0; b < nb8; b += 8) {
      auto dp = [&](int k) {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(),
                                       _mm256_load_si256(reinterpret_cast<const __m256i*>(wu + (b + k) * 32)),
                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xv.q + (b + k) * 32)));
      };
      __m256i tot = reduce8(dp(0), dp(1), dp(2), dp(3), dp(4), dp(5), dp(6), dp(7));
      __m256 s = _mm256_mul_ps(_mm256_load_ps(dw + b), _mm256_loadu_ps(xv.d + b));
      acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot), s, acc);
      corr = _mm256_fmadd_ps(
          _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xv.sum + b))), s, corr);
    }
    float tail = 0.0f;
    for (int b = nb8; b < nb; b++) {
      __m256i p = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(),
                                          _mm256_load_si256(reinterpret_cast<const __m256i*>(wu + b * 32)),
                                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xv.q + b * 32)));
      __m128i h = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
      h = _mm_hadd_epi32(h, h);
      h = _mm_hadd_epi32(h, h);
      const float s = dw[b] * xv.d[b];
      tail += s * static_cast<float>(_mm_cvtsi128_si32(h) - 8 * xv.sum[b]);
    }
    res[i * res_stride] = hsum(_mm256_fnmadd_ps(_mm256_set1_ps(8.0f), corr, acc)) + tail;
  }
}

MoeBatchScratch MoeBatchScratch::create(int H, int F, int max_tokens, int max_pairs) {
  MoeBatchScratch s{H, F, max_tokens, max_pairs, nullptr, nullptr, nullptr, nullptr};
  s.xq = new Q8Vec[max_tokens];
  for (int t = 0; t < max_tokens; t++) s.xq[t] = make_q8(H);
  s.act = static_cast<float*>(aligned(sizeof(float) * size_t(max_pairs) * 2 * F));
  s.aq = new Q8Vec[max_pairs];
  for (int p = 0; p < max_pairs; p++) s.aq[p] = make_q8(F);
  s.a32 = static_cast<float*>(aligned(sizeof(float) * size_t(max_pairs) * F));
  return s;
}

float dot_q4s_f32(const uint8_t* qs, const uint16_t* d, const float* x, int nb);

void moe_forward_batched(SpinPool& pool, const float* X, int T, const ExpertJob* jobs, int n_jobs, float* out,
                         MoeBatchScratch& s, bool exact) {
  const int H = s.H, F = s.F, nbH = H / 32, nbF = F / 32;
  std::vector<int> pb(n_jobs + 1, 0);
  for (int j = 0; j < n_jobs; j++) pb[j + 1] = pb[j] + jobs[j].n;
  g_moe_batch_profile.calls++;
  g_moe_batch_profile.experts += n_jobs;
  g_moe_batch_profile.pairs += pb[n_jobs];
  double tp0 = engine::now_ms();
  const int pairs = pb[n_jobs];
  // ---- quantize every token row once ----
  if (!exact) {
    pool.run([&](int t, int nt) {
      for (int r = T * t / nt; r < T * (t + 1) / nt; r++) quantize_q8(X + static_cast<size_t>(r) * H, H, s.xq[r]);
    });
  }
  double tp1 = engine::now_ms();
  // ---- gate+up: (job, row) items, each row applied to all of the job's tokens ----
  const int items1 = n_jobs * 2 * F;
  const int pf = prefetch_rows();
  pool.run([&](int t, int nt) {
    std::vector<const Q8Vec*> xs;
    const int it1 = static_cast<int>(int64_t(items1) * (t + 1) / nt);
    for (int it = static_cast<int>(int64_t(items1) * t / nt); it < it1; it++) {
      const int j = it / (2 * F), row = it % (2 * F);
      const ExpertJob& J = jobs[j];
      if (pf > 0 && it + pf < it1) {
        const int jp = (it + pf) / (2 * F), rp = (it + pf) % (2 * F);
        prefetch_range(jobs[jp].w.gu_qs + static_cast<size_t>(rp) * nbH * 16, size_t(nbH) * 16);
        prefetch_range(jobs[jp].w.gu_d + static_cast<size_t>(rp) * nbH, size_t(nbH) * 2);
      }
      const uint8_t* qs = J.w.gu_qs + static_cast<size_t>(row) * nbH * 16;
      const uint16_t* dd = J.w.gu_d + static_cast<size_t>(row) * nbH;
      float* res = s.act + static_cast<size_t>(pb[j]) * 2 * F + row;
      if (exact) {
        for (int i = 0; i < J.n; i++)
          res[static_cast<size_t>(i) * 2 * F] = dot_q4s_f32(qs, dd, X + static_cast<size_t>(J.tokens[i]) * H, nbH);
      } else {
        xs.resize(J.n);
        for (int i = 0; i < J.n; i++) xs[i] = &s.xq[J.tokens[i]];
        dot_q4s_q8_multi(qs, dd, nbH, xs.data(), J.n, res, 2 * F);
      }
    }
  });
  double tp2 = engine::now_ms();
  // ---- activation per (job, token) pair ----
  pool.run([&](int t, int nt) {
    for (int p = pairs * t / nt; p < pairs * (t + 1) / nt; p++) {
      const float* g = s.act + static_cast<size_t>(p) * 2 * F;
      float* a = s.a32 + static_cast<size_t>(p) * F;
      for (int i = 0; i < F; i++) a[i] = gelu_tanh(g[i]) * g[F + i];
      if (!exact) quantize_q8(a, F, s.aq[p]);
    }
  });
  double tp3 = engine::now_ms();
  // ---- down: output rows split over threads; jobs accumulated in a fixed order (deterministic) ----
  pool.run([&](int t, int nt) {
    const int r0 = H * t / nt, r1 = H * (t + 1) / nt;
    for (int tok = 0; tok < T; tok++)
      std::memset(out + static_cast<size_t>(tok) * H + r0, 0, sizeof(float) * (r1 - r0));
    std::vector<const Q8Vec*> as;
    std::vector<float> res;
    for (int j = 0; j < n_jobs; j++) {
      const ExpertJob& J = jobs[j];
      res.resize(J.n);
      as.resize(J.n);
      for (int i = 0; i < J.n; i++) as[i] = &s.aq[pb[j] + i];
      for (int r = r0; r < r1; r++) {
        const uint8_t* qs = J.w.dn_qs + static_cast<size_t>(r) * nbF * 16;
        const uint16_t* dd = J.w.dn_d + static_cast<size_t>(r) * nbF;
        if (pf > 0 && r + pf < r1) {
          prefetch_range(qs + static_cast<size_t>(pf) * nbF * 16, size_t(nbF) * 16);
          prefetch_range(dd + static_cast<size_t>(pf) * nbF, size_t(nbF) * 2);
        }
        if (exact) {
          for (int i = 0; i < J.n; i++)
            res[i] = dot_q4s_f32(qs, dd, s.a32 + static_cast<size_t>(pb[j] + i) * F, nbF);
        } else {
          dot_q4s_q8_multi(qs, dd, nbF, as.data(), J.n, res.data(), 1);
        }
        for (int i = 0; i < J.n; i++) out[static_cast<size_t>(J.tokens[i]) * H + r] += J.weights[i] * res[i];
      }
    }
  });
  double tp4 = engine::now_ms();
  g_moe_batch_profile.quant += tp1 - tp0;
  g_moe_batch_profile.gate_up += tp2 - tp1;
  g_moe_batch_profile.act += tp3 - tp2;
  g_moe_batch_profile.down += tp4 - tp3;
}

void moe_forward_rows(SpinPool& pool, const float* X, int x_stride, int T, const RowExpert* const* row_experts,
                      const int* n_per_row, float* out, MoeBatchScratch& s) {
  const int H = s.H, F = s.F, nbH = H / 32, nbF = F / 32;
  // jobs = distinct experts in first-appearance order; pairs grouped by job (as in moe_forward_batched)
  struct Job {
    const ExpertWeights* w;
    int key, n;
    int tok[8], slot[8];  // token, index in that token's expert list
  };
  Job jobs[64];
  int n_jobs = 0;
  for (int t = 0; t < T; t++)
    for (int k = 0; k < n_per_row[t]; k++) {
      const RowExpert& e = row_experts[t][k];
      int j = 0;
      while (j < n_jobs && jobs[j].key != e.key) j++;
      if (j == n_jobs) jobs[n_jobs++] = {&e.w, e.key, 0, {}, {}};
      jobs[j].tok[jobs[j].n] = t;
      jobs[j].slot[jobs[j].n++] = k;
    }
  int pb[65] = {0};
  for (int j = 0; j < n_jobs; j++) pb[j + 1] = pb[j] + jobs[j].n;
  int pair_of[8][8];  // [token][index in its list] -> pair
  for (int j = 0; j < n_jobs; j++)
    for (int i = 0; i < jobs[j].n; i++) pair_of[jobs[j].tok[i]][jobs[j].slot[i]] = pb[j] + i;
  const int pairs = pb[n_jobs];
  for (int t = 0; t < T; t++) quantize_q8(X + static_cast<size_t>(t) * x_stride, H, s.xq[t]);
  const int items1 = n_jobs * 2 * F;
  pool.run([&](int t, int nt) {
    const Q8Vec* xs[8];
    const int it1 = static_cast<int>(int64_t(items1) * (t + 1) / nt);
    for (int it = static_cast<int>(int64_t(items1) * t / nt); it < it1; it++) {
      const int j = it / (2 * F), row = it % (2 * F);
      const Job& J = jobs[j];
      for (int i = 0; i < J.n; i++) xs[i] = &s.xq[J.tok[i]];
      dot_q4s_q8_multi(J.w->gu_qs + static_cast<size_t>(row) * nbH * 16, J.w->gu_d + static_cast<size_t>(row) * nbH,
                       nbH, xs, J.n, s.act + static_cast<size_t>(pb[j]) * 2 * F + row, 2 * F);
    }
  });
  pool.run([&](int t, int nt) {
    for (int p = pairs * t / nt; p < pairs * (t + 1) / nt; p++) {
      const float* g = s.act + static_cast<size_t>(p) * 2 * F;
      float* a = s.a32 + static_cast<size_t>(p) * F;
      for (int i = 0; i < F; i++) a[i] = gelu_tanh(g[i]) * g[F + i];
      quantize_q8(a, F, s.aq[p]);
    }
  });
  pool.run([&](int t, int nt) {
    const int r0 = H * t / nt, r1 = H * (t + 1) / nt;
    for (int tok = 0; tok < T; tok++) std::memset(out + static_cast<size_t>(tok) * H + r0, 0, sizeof(float) * (r1 - r0));
    float res[64];
    const Q8Vec* as[8];
    for (int r = r0; r < r1; r++) {
      for (int j = 0; j < n_jobs; j++) {
        const Job& J = jobs[j];
        for (int i = 0; i < J.n; i++) as[i] = &s.aq[pb[j] + i];
        dot_q4s_q8_multi(J.w->dn_qs + static_cast<size_t>(r) * nbF * 16, J.w->dn_d + static_cast<size_t>(r) * nbF, nbF,
                         as, J.n, res + pb[j], 1);
      }
      // each row sums its experts in its own order (the single-row path's job order)
      for (int tok = 0; tok < T; tok++)
        for (int k = 0; k < n_per_row[tok]; k++)
          out[static_cast<size_t>(tok) * H + r] += row_experts[tok][k].weight * res[pair_of[tok][k]];
    }
  });
}

float dot_q4s_f32(const uint8_t* qs, const uint16_t* d, const float* x, int nb) {
  float acc = 0.0f;
  for (int b = 0; b < nb; b++) {
    float part = 0.0f;
    for (int j = 0; j < 16; j++) {
      uint8_t byte = qs[b * 16 + j];
      part += static_cast<float>((byte & 0xF) - 8) * x[b * 32 + j];
      part += static_cast<float>((byte >> 4) - 8) * x[b * 32 + 16 + j];
    }
    acc += _cvtsh_ss(d[b]) * part;
  }
  return acc;
}

static void moe_forward_exact(SpinPool& pool, const float* x, int n_experts, const ExpertWeights* ex,
                              const float* weights, float* out, MoeScratch& s) {
  const int H = s.H, F = s.F, nbH = H / 32, nbF = F / 32;
  const int rows1 = n_experts * 2 * F;
  pool.run([&](int t, int nt) {
    for (int r = rows1 * t / nt; r < rows1 * (t + 1) / nt; r++) {
      int e = r / (2 * F), row = r % (2 * F);
      s.act[e * 2 * F + row] = dot_q4s_f32(ex[e].gu_qs + static_cast<size_t>(row) * nbH * 16,
                                           ex[e].gu_d + static_cast<size_t>(row) * nbH, x, nbH);
    }
  });
  std::vector<float> a(static_cast<size_t>(n_experts) * F);
  for (int e = 0; e < n_experts; e++)
    for (int i = 0; i < F; i++) a[e * F + i] = gelu_tanh(s.act[e * 2 * F + i]) * s.act[e * 2 * F + F + i];
  pool.run([&](int t, int nt) {
    for (int r = H * t / nt; r < H * (t + 1) / nt; r++) {
      float acc = 0.0f;
      for (int e = 0; e < n_experts; e++)
        acc += weights[e] * dot_q4s_f32(ex[e].dn_qs + static_cast<size_t>(r) * nbF * 16,
                                        ex[e].dn_d + static_cast<size_t>(r) * nbF, a.data() + e * F, nbF);
      out[r] = acc;
    }
  });
}

void moe_forward(SpinPool& pool, const float* x, int n_experts, const ExpertWeights* ex,
                 const float* weights, float* out, MoeScratch& s, bool exact_fp32) {
  if (exact_fp32) return moe_forward_exact(pool, x, n_experts, ex, weights, out, s);
  static const bool decode_multi = [] {  // default on; G4_DECODE_MULTI=0 selects the older per-block kernel
    const char* v = std::getenv("G4_DECODE_MULTI");
    return !(v && *v == '0');
  }();
  if (decode_multi) {
    // decode through the batched kernel (one token per expert)
    static thread_local MoeBatchScratch bs = MoeBatchScratch::create(s.H, s.F, 1, 8);
    ExpertJob jobs[8];
    static const int tok0 = 0;
    for (int e = 0; e < n_experts; e++) jobs[e] = {ex[e], &tok0, &weights[e], 1};
    return moe_forward_batched(pool, x, 1, jobs, n_experts, out, bs, false);
  }
  const int H = s.H, F = s.F;
  const int nbH = H / 32, nbF = F / 32;
  MoeProfile& P = g_moe_profile;
  double t0 = engine::now_ms();
  quantize_q8(x, H, s.xq);
  double t1 = engine::now_ms();

  // gate+up: n_experts * 2F rows, split evenly over threads
  const int rows1 = n_experts * 2 * F;
  pool.run([&](int t, int nt) {
    int r0 = static_cast<int>(static_cast<int64_t>(rows1) * t / nt);
    int r1 = static_cast<int>(static_cast<int64_t>(rows1) * (t + 1) / nt);
    for (int r = r0; r < r1; r++) {
      int e = r / (2 * F), row = r % (2 * F);
      s.act[e * 2 * F + row] =
          dot_q4s_q8(ex[e].gu_qs + static_cast<size_t>(row) * nbH * 16, ex[e].gu_d + static_cast<size_t>(row) * nbH, s.xq);
    }
  });

  double t2 = engine::now_ms();
  float tmp[4096];
  for (int e = 0; e < n_experts; e++) {
    const float* g = s.act + e * 2 * F;
    for (int i = 0; i < F; i++) tmp[i] = gelu_tanh(g[i]) * g[F + i];
    quantize_q8(tmp, F, s.aq[e]);
  }
  double t3 = engine::now_ms();

  // down: H rows, each summing over experts
  pool.run([&](int t, int nt) {
    int r0 = H * t / nt, r1 = H * (t + 1) / nt;
    for (int r = r0; r < r1; r++) {
      float acc = 0.0f;
      for (int e = 0; e < n_experts; e++)
        acc += weights[e] * dot_q4s_q8(ex[e].dn_qs + static_cast<size_t>(r) * nbF * 16,
                                       ex[e].dn_d + static_cast<size_t>(r) * nbF, s.aq[e]);
      out[r] = acc;
    }
  });
  double t4 = engine::now_ms();
  P.quant += t1 - t0;
  P.gate_up += t2 - t1;
  P.act += t3 - t2;
  P.down += t4 - t3;
  P.calls++;
}

}  // namespace engine::cpu
