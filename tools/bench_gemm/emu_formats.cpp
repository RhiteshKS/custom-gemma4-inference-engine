// Accuracy of low-precision GEMM formats for q4s weights, by exact emulation on the CPU (no kernels needed):
// output relative L2 error vs double precision with the unrounded fp32 activations and the exact Q4_0 weights.
// Activations: real model hidden states (--dump file of g4: every layer's output for every prompt token, each row
// RMS-normalised like the GEMM inputs) and synthetic activation-like rows. Weights: random Q4_0 (per-32 f16 scales).
// Usage: emu_formats <dump.bin> [rows]
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------- element formats (round to nearest even)
static float round_fp16(float x) {  // IEEE half, RNE (normal range is enough here)
  if (x == 0.0f) return 0.0f;
  int e;
  const float m = std::frexp(x, &e);  // x = m * 2^e, 0.5 <= |m| < 1
  const float q = std::nearbyint(std::ldexp(m, 11));
  return std::ldexp(q, e - 11);
}
static float round_e4m3(float x) {  // OCP e4m3: bias 7, max 448, min normal 2^-6, subnormal step 2^-9; saturating
  const float a = std::fabs(x);
  if (a == 0.0f) return 0.0f;
  int e;
  std::frexp(a, &e);  // a in [2^(e-1), 2^e)
  int exp = e - 1;
  if (exp < -6) exp = -6;  // subnormals share the step of 2^-6 * 2^-3
  const float step = std::ldexp(1.0f, exp - 3);
  float r = std::nearbyint(a / step) * step;
  r = std::min(r, 448.0f);
  return std::copysign(r, x);
}
static float round_e2m1(float x) {  // values 0, 0.5, 1, 1.5, 2, 3, 4, 6 (RNE between grid points)
  static const float g[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float a = std::min(std::fabs(x), 6.0f);
  int best = 0;
  for (int i = 1; i < 8; i++)
    if (std::fabs(g[i] - a) < std::fabs(g[best] - a) ||
        (std::fabs(g[i] - a) == std::fabs(g[best] - a) && (i & 1) == 0))
      best = i;
  return std::copysign(g[best], x);
}
static float round_ue4m3_scale(float s) {  // positive e4m3 scale (NVFP4 block scale)
  return std::max(round_e4m3(s), std::ldexp(1.0f, -9));
}

// ---------------------------------------------------------------- block quantizers (in place on one row)
using RowQ = std::function<void(float*, int)>;
static RowQ q_none() { return [](float*, int) {}; }
static RowQ q_fp16() {
  return [](float* v, int K) {
    for (int k = 0; k < K; k++) v[k] = round_fp16(v[k]);
  };
}
static RowQ q_int8(bool x2) {
  return [x2](float* v, int K) {
    for (int b = 0; b < K; b += 32) {
      float m = 0;
      for (int i = 0; i < 32; i++) m = std::max(m, std::fabs(v[b + i]));
      const float s = m > 0 ? m / 127.0f : 1.0f;
      for (int i = 0; i < 32; i++) {
        const float y = v[b + i] / s, h = std::nearbyint(y);
        float r = h;
        if (x2) r += std::max(-127.0f, std::min(127.0f, std::nearbyint((y - h) * 254.0f))) / 254.0f;
        v[b + i] = r * s;
      }
    }
  };
}
// MX: shared power-of-two exponent per `bs` elements, scale = 2^(floor(log2 amax) - emax_elem)
static RowQ q_mx(int bs, int emax, float (*elem)(float), bool x2) {
  return [=](float* v, int K) {
    for (int b = 0; b < K; b += bs) {
      float hi[64];
      for (int pass = 0; pass < (x2 ? 2 : 1); pass++) {
        float m = 0;
        for (int i = 0; i < bs; i++) {
          const float t = pass ? v[b + i] - hi[i] : v[b + i];
          m = std::max(m, std::fabs(t));
        }
        int e;
        std::frexp(m, &e);
        const float s = m > 0 ? std::ldexp(1.0f, (e - 1) - emax) : 1.0f;
        for (int i = 0; i < bs; i++) {
          if (pass == 0) hi[i] = elem(v[b + i] / s) * s;
          else hi[i] += elem((v[b + i] - hi[i]) / s) * s;
        }
      }
      for (int i = 0; i < bs; i++) v[b + i] = hi[i];
    }
  };
}
// NVFP4: e2m1 per 16 with an e4m3 block scale, under a per-row fp32 scale g (so block scales use e4m3's range)
static RowQ q_nvfp4() {
  return [](float* v, int K) {
    float gmax = 0;
    for (int k = 0; k < K; k++) gmax = std::max(gmax, std::fabs(v[k]));
    const float g = gmax > 0 ? gmax / (6.0f * 448.0f) : 1.0f;
    for (int b = 0; b < K; b += 16) {
      float m = 0;
      for (int i = 0; i < 16; i++) m = std::max(m, std::fabs(v[b + i]));
      const float s = round_ue4m3_scale(m / 6.0f / g) * g;
      for (int i = 0; i < 16; i++) v[b + i] = round_e2m1(v[b + i] / s) * s;
    }
  };
}

// ---------------------------------------------------------------- data
static std::vector<float> load_dump_rows(const std::string& path, int want, int K) {
  std::ifstream f(path, std::ios::binary);
  int32_t hdr[3];
  if (!f.read(reinterpret_cast<char*>(hdr), sizeof(hdr)) || hdr[2] != K) {
    std::fprintf(stderr, "cannot read %s (hidden %d)\n", path.c_str(), hdr[2]);
    std::exit(1);
  }
  const size_t rows_avail = size_t(hdr[0]) * hdr[1];
  std::vector<float> all(rows_avail * K);
  f.read(reinterpret_cast<char*>(all.data()), all.size() * 4);
  // spread `want` rows over all (token, layer) rows; RMS-normalise each
  std::vector<float> out(size_t(want) * K);
  for (int i = 0; i < want; i++) {
    const size_t r = size_t(i) * rows_avail / want;
    double ss = 0;
    for (int k = 0; k < K; k++) ss += double(all[r * K + k]) * all[r * K + k];
    const float inv = float(1.0 / std::sqrt(ss / K + 1e-6));
    for (int k = 0; k < K; k++) out[size_t(i) * K + k] = all[r * K + k] * inv;
  }
  return out;
}
static std::vector<float> synth_rows(int rows, int K, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.0f, 1.0f), ln(0.0f, 0.5f);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  std::vector<float> ch(K), A(size_t(rows) * K);
  for (auto& c : ch) c = std::exp(ln(rng));
  for (int r = 0; r < rows; r++)
    for (int k = 0; k < K; k++) {
      float v = nd(rng) * ch[k];
      if (u(rng) < 0.005f) v *= 8.0f;
      A[size_t(r) * K + k] = v;
    }
  return A;
}
// exact Q4_0 weights [N][K] as floats (q - 8) * d
static std::vector<float> q4_weights(int N, int K, std::mt19937& rng) {
  std::uniform_int_distribution<int> qd(0, 15);
  std::uniform_real_distribution<float> dd(0.004f, 0.03f);
  std::vector<float> W(size_t(N) * K);
  for (int n = 0; n < N; n++)
    for (int b = 0; b < K; b += 32) {
      const float d = round_fp16(dd(rng));
      for (int i = 0; i < 32; i++) W[size_t(n) * K + b + i] = float(qd(rng) - 8) * d;
    }
  return W;
}

// rel L2 of (Aq x Wq^T) vs (A x W^T), double accumulation, threaded over rows
static double gemm_err(const std::vector<float>& A, const std::vector<float>& Aq, const std::vector<float>& W,
                       const std::vector<float>& Wq, int M, int N, int K) {
  std::atomic<int> next{0};
  std::vector<double> e2(M, 0.0), r2(M, 0.0);
  auto work = [&] {
    for (int m; (m = next++) < M;) {
      const float *a = &A[size_t(m) * K], *aq = &Aq[size_t(m) * K];
      for (int n = 0; n < N; n++) {
        const float *w = &W[size_t(n) * K], *wq = &Wq[size_t(n) * K];
        double r = 0, q = 0;
        for (int k = 0; k < K; k++) {
          r += double(a[k]) * w[k];
          q += double(aq[k]) * wq[k];
        }
        e2[m] += (q - r) * (q - r);
        r2[m] += r * r;
      }
    }
  };
  std::vector<std::thread> th;
  for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency()); i++) th.emplace_back(work);
  for (auto& t : th) t.join();
  double e = 0, r = 0;
  for (int m = 0; m < M; m++) {
    e += e2[m];
    r += r2[m];
  }
  return std::sqrt(e / r);
}

int main(int argc, char** argv) {
  const int K = 2816, N = 1024, M = argc > 2 ? std::atoi(argv[2]) : 96;
  std::mt19937 rng(9);
  const std::vector<float> W = q4_weights(N, K, rng);
  struct Src { const char* name; std::vector<float> A; };
  std::vector<Src> srcs;
  if (argc > 1) srcs.push_back({"real hidden states (RMS-normalised)", load_dump_rows(argv[1], M, K)});
  srcs.push_back({"synthetic (lognormal channels + 0.5% x8 outliers)", synth_rows(M, K, rng)});

  struct Fmt {
    const char* name;
    RowQ a, w;
    const char* mma;
  };
  const auto e4m3 = [](float x) { return round_e4m3(x); };
  const auto e2m1 = [](float x) { return round_e2m1(x); };
  const std::vector<Fmt> fmts = {
      {"A fp16          W exact Q4 (current)", q_fp16(), q_none(), "f16 m16n8k16, 26.8 TF peak, per-block fp32 epilogue"},
      {"A int8 /32      W exact Q4", q_int8(false), q_none(), "s8 m16n8k32, 107 TF peak, per-block epilogue"},
      {"A int8x2 /32    W exact Q4", q_int8(true), q_none(), "2 x s8, ~53 TF eff., per-block epilogue"},
      {"A MXFP8         W exact Q4", q_mx(32, 8, e4m3, false), q_none(), "mxf8f6f4 (A scaled in hw), 106 TF, epilogue for d"},
      {"A MXFP8 x2      W exact Q4", q_mx(32, 8, e4m3, true), q_none(), "2 x mxf8f6f4, ~53 TF eff., epilogue for d"},
      {"A MXFP8         W MXFP8 (requant)", q_mx(32, 8, e4m3, false), q_mx(32, 8, e4m3, false), "mxf8f6f4, 106 TF, no epilogue"},
      {"A MXFP8         W MXFP4 (requant)", q_mx(32, 8, e4m3, false), q_mx(32, 2, e2m1, false), "mxf8f6f4 e4m3 x e2m1, no epilogue"},
      {"A fp16          W NVFP4 (requant)", q_fp16(), q_nvfp4(), "(weight error alone)"},
      {"A NVFP4         W NVFP4 (requant)", q_nvfp4(), q_nvfp4(), "mxf4nvf4 4X ue4m3, 213 TF, no epilogue"},
      {"A MXFP4         W MXFP4 (requant)", q_mx(32, 2, e2m1, false), q_mx(32, 2, e2m1, false), "mxf4 2X ue8m0, 214 TF, no epilogue"},
  };
  // requantized weights per format (computed once per weight quantizer)
  std::printf("GEMM output error vs double precision (exact Q4_0 weights, unrounded activations); N=%d K=%d M=%d rows\n",
              N, K, M);
  for (const auto& src : srcs) {
    std::printf("\n%s\n", src.name);
    for (const auto& f : fmts) {
      std::vector<float> Aq = src.A, Wq = W;
      for (int m = 0; m < M; m++) f.a(&Aq[size_t(m) * K], K);
      for (int n = 0; n < N; n++) f.w(&Wq[size_t(n) * K], K);
      const double e = gemm_err(src.A, Aq, W, Wq, M, N, K);
      std::printf("  %-38s err %.2e   [%s]\n", f.name, e, f.mma);
    }
  }
  return 0;
}
