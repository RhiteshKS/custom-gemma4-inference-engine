// GEMM backend research: time + accuracy of each q4s GEMM backend at the model's prefill shapes.
//   fp16  : gemm_q4s v2 (f16 x f16 -> f32 mma, exact weights, activations rounded to fp16)   = current
//   int8  : s8 x u8 -> s32 mma, exact weights, activations int8 per 32-block absmax         (gemm_lowp)
//   int8x2: same with a residual byte (~15-bit activations), 2 mma per block
// Error: relative L2 vs a double-precision reference with the *unrounded* fp32 activations and exact Q4 weights
// (sampled rows, all columns), so every backend's activation rounding is measured on the same scale.
// Activations: N(0,1) x per-channel scale (lognormal) with 0.5% x8 outliers (activation-like; int8 is outlier-sensitive).
// Usage: bench_lowp [quick]
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/gemm_lowp.h"
#include "engine/kernels/cuda/gemm_q4s.h"

using namespace engine::cuda;

struct Weights {  // `slots` q4s matrices [N][K] in one pool
  int N, K, slots;
  size_t qs, ds, stride;
  std::vector<uint8_t> host;
  uint8_t* dev = nullptr;
  float w(int slot, int n, int k) const {
    const uint8_t* p = host.data() + slot * stride;
    const int b = k / 32, j = k % 32;
    const uint8_t byte = p[(size_t(n) * (K / 32) + b) * 16 + (j & 15)];
    const int q = (j < 16 ? byte & 0xF : byte >> 4) - 8;
    const __half d = reinterpret_cast<const __half*>(p + qs)[size_t(n) * (K / 32) + b];
    return float(q) * __half2float(d);
  }
};

static Weights make_weights(int N, int K, int slots, std::mt19937& rng) {
  Weights W{N, K, slots, size_t(N) * K / 32 * 16, size_t(N) * K / 32 * 2, 0, {}};
  W.stride = (W.qs + W.ds + 4095) / 4096 * 4096;
  W.host.assign(W.stride * slots, 0);
  std::uniform_real_distribution<float> ud(0.004f, 0.03f);
  for (int s = 0; s < slots; s++) {
    uint8_t* p = W.host.data() + s * W.stride;
    for (size_t i = 0; i < W.qs; i++) p[i] = static_cast<uint8_t>(rng());
    __half* d = reinterpret_cast<__half*>(p + W.qs);
    for (size_t i = 0; i < W.ds / 2; i++) d[i] = __float2half(ud(rng));
  }
  CUDA_CHECK(cudaMalloc(&W.dev, W.host.size()));
  CUDA_CHECK(cudaMemcpy(W.dev, W.host.data(), W.host.size(), cudaMemcpyHostToDevice));
  return W;
}

static std::vector<float> make_acts(int rows, int K, std::mt19937& rng) {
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

static double time_us(cudaStream_t s, const std::function<void()>& f) {
  for (int i = 0; i < 3; i++) f();
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  float best = 1e30f;
  for (int rep = 0; rep < 5; rep++) {
    cudaEventRecord(e0, s);
    for (int i = 0; i < 10; i++) f();
    cudaEventRecord(e1, s);
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    best = std::min(best, ms / 10);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return best * 1e3;
}

struct Backend {
  const char* name;
  int kind;  // 0 fp16 v2, 1 int8, 2 int8x2
};
static const Backend kBackends[] = {{"fp16 (v2)", 0}, {"int8", 1}, {"int8x2", 2}};

// One problem: C[rows] = A[gather[rows]] x W[slot]^T over tasks (or plain M rows); reference on `check` rows.
struct Problem {
  std::string name;
  const Weights* W;
  int a_rows;                      // rows of the source activation matrix
  std::vector<int> gather;         // per C row: source row (empty: identity)
  std::vector<GemmTask> tasks;     // empty: plain
  std::vector<int> row_slot;       // per C row: weight slot
  int M;                           // C rows
};

static void run_problem(const Problem& P, const std::vector<float>& A, const float* dA, cudaStream_t s) {
  const Weights& W = *P.W;
  const int N = W.N, K = W.K, M = P.M;
  int* dG = nullptr;
  GemmTask* dT = nullptr;
  float* dC;
  CUDA_CHECK(cudaMalloc(&dC, size_t(M) * N * 4));
  if (!P.gather.empty()) {
    CUDA_CHECK(cudaMalloc(&dG, P.gather.size() * 4));
    CUDA_CHECK(cudaMemcpy(dG, P.gather.data(), P.gather.size() * 4, cudaMemcpyHostToDevice));
  }
  if (!P.tasks.empty()) {
    CUDA_CHECK(cudaMalloc(&dT, P.tasks.size() * sizeof(GemmTask)));
    CUDA_CHECK(cudaMemcpy(dT, P.tasks.data(), P.tasks.size() * sizeof(GemmTask), cudaMemcpyHostToDevice));
  }
  // reference rows: up to 12 spread over the C rows
  std::vector<int> chk;
  const int nchk = std::min(M, 12);
  for (int i = 0; i < nchk; i++) chk.push_back(int((long long)i * M / nchk));
  std::vector<double> ref(size_t(nchk) * N);
  for (int i = 0; i < nchk; i++) {
    const int r = chk[i], src = P.gather.empty() ? r : P.gather[r], slot = P.row_slot.empty() ? 0 : P.row_slot[r];
    for (int n = 0; n < N; n++) {
      double acc = 0;
      for (int k = 0; k < K; k++) acc += double(A[size_t(src) * K + k]) * W.w(slot, n, k);
      ref[size_t(i) * N + n] = acc;
    }
  }
  const double flops = 2.0 * M * N * K;
  void* qmem[2];
  QuantA q[2];
  for (int x = 0; x < 2; x++) {
    CUDA_CHECK(cudaMalloc(&qmem[x], quant_a_bytes(P.a_rows, K, x == 1)));
    q[x] = quant_a_carve(qmem[x], P.a_rows, K, x == 1);
  }
  GemmQ4Args g{W.dev, W.stride, 0, W.qs, N, K, dA, K, dG, dC, N};
  for (const auto& b : kBackends) {
    std::function<void()> gemm;
    double quant_us = 0;
    if (b.kind == 0) {
      gemm = [&] {
        if (P.tasks.empty()) gemm_q4s(W.dev, N, K, dA, M, dC, s);
        else gemm_q4s_tasks(g, dT, int(P.tasks.size()), s);
      };
    } else {
      const QuantA& qa = q[b.kind - 1];
      quant_us = time_us(s, [&] { quantize_a_int8(dA, P.a_rows, K, K, qa, s); });
      gemm = [&, qa] { gemm_q4s_i8(g, qa, P.tasks.empty() ? nullptr : dT, int(P.tasks.size()), M, s); };
    }
    CUDA_CHECK(cudaMemset(dC, 0xff, size_t(M) * N * 4));
    gemm();
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<float> C(size_t(M) * N);
    CUDA_CHECK(cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost));
    double e = 0, n2 = 0;
    for (int i = 0; i < nchk; i++)
      for (int n = 0; n < N; n++) {
        const double d = C[size_t(chk[i]) * N + n] - ref[size_t(i) * N + n];
        e += d * d;
        n2 += ref[size_t(i) * N + n] * ref[size_t(i) * N + n];
      }
    const double us = time_us(s, gemm);
    std::printf("  %-34s %-10s %9.1f us %7.1f TFLOPS  quant %6.1f us  err %.2e\n", P.name.c_str(), b.name, us,
                flops / us / 1e6, quant_us, std::sqrt(e / n2));
  }
  for (int x = 0; x < 2; x++) cudaFree(qmem[x]);
  cudaFree(dC);
  if (dG) cudaFree(dG);
  if (dT) cudaFree(dT);
}

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::string(argv[1]) == "quick";
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  // profiling hook: bench_lowp one <N> <K> <M> <x2 0|1>  -> quantize + 2 plain int8 GEMM launches, nothing else
  if (argc == 6 && std::string(argv[1]) == "one") {
    const int N = std::atoi(argv[2]), K = std::atoi(argv[3]), M = std::atoi(argv[4]);
    const bool x2 = std::atoi(argv[5]) != 0;
    std::mt19937 r1(5);
    Weights W = make_weights(N, K, 1, r1);
    std::vector<float> Ah = make_acts(M, K, r1);
    float *dA, *dC;
    CUDA_CHECK(cudaMalloc(&dA, Ah.size() * 4));
    CUDA_CHECK(cudaMalloc(&dC, size_t(M) * N * 4));
    CUDA_CHECK(cudaMemcpy(dA, Ah.data(), Ah.size() * 4, cudaMemcpyHostToDevice));
    void* qm;
    CUDA_CHECK(cudaMalloc(&qm, quant_a_bytes(M, K, x2)));
    QuantA q = quant_a_carve(qm, M, K, x2);
    GemmQ4Args g{W.dev, W.stride, 0, W.qs, N, K, dA, K, nullptr, dC, N};
    quantize_a_int8(dA, M, K, K, q, s);
    for (int i = 0; i < 2; i++) gemm_q4s_i8(g, q, nullptr, 0, M, s);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::printf("one: N %d K %d M %d x2 %d done\n", N, K, M, int(x2));
    return 0;
  }
  std::mt19937 rng(5);
  const int maxM = 1024, maxK = 8192;
  std::vector<float> A = make_acts(maxM, maxK, rng);  // row-major [1024][8192]; shapes with K < 8192 use a prefix
  std::printf("q4s GEMM backends: time (useful TFLOPS) and error vs double precision (unrounded fp32 activations)\n");
  struct PS { const char* name; int N, K; } plain[] = {{"attn Q   N8192 K2816", 8192, 2816},
                                                       {"attn O   N2816 K8192", 2816, 8192},
                                                       {"dense gate N2112 K2816", 2112, 2816},
                                                       {"dense down N2816 K2112", 2816, 2112}};
  const std::vector<int> Ms = quick ? std::vector<int>{4, 64, 1024} : std::vector<int>{4, 8, 16, 32, 64, 256, 1024};
  for (const auto& ps : plain) {
    Weights W = make_weights(ps.N, ps.K, 1, rng);
    // activations as [rows][K] for this K
    std::vector<float> Ak(size_t(maxM) * ps.K);
    for (int r = 0; r < maxM; r++) std::copy_n(A.begin() + size_t(r) * maxK, ps.K, Ak.begin() + size_t(r) * ps.K);
    float* dA;
    CUDA_CHECK(cudaMalloc(&dA, Ak.size() * 4));
    CUDA_CHECK(cudaMemcpy(dA, Ak.data(), Ak.size() * 4, cudaMemcpyHostToDevice));
    std::printf("%s\n", ps.name);
    for (int M : Ms) {
      Problem P{std::string("M=") + std::to_string(M), &W, M, {}, {}, {}, M};
      run_problem(P, Ak, dA, s);
    }
    cudaFree(dA);
    cudaFree(W.dev);
  }
  // grouped experts: 40 experts (own weight slots), `per` tokens each, rows gathered from a 1024-row activation matrix
  struct GS { const char* name; int N, K; } grouped[] = {{"expert gate|up N1408 K2816", 1408, 2816},
                                                         {"expert down N2816 K704", 2816, 704}};
  const std::vector<int> pers = quick ? std::vector<int>{4, 64} : std::vector<int>{4, 8, 16, 32, 64};
  for (const auto& gs : grouped) {
    const int E = 40;
    Weights W = make_weights(gs.N, gs.K, E, rng);
    std::vector<float> Ak(size_t(maxM) * gs.K);
    for (int r = 0; r < maxM; r++) std::copy_n(A.begin() + size_t(r) * maxK, gs.K, Ak.begin() + size_t(r) * gs.K);
    float* dA;
    CUDA_CHECK(cudaMalloc(&dA, Ak.size() * 4));
    CUDA_CHECK(cudaMemcpy(dA, Ak.data(), Ak.size() * 4, cudaMemcpyHostToDevice));
    std::printf("%s (40 experts)\n", gs.name);
    for (int per : pers) {
      Problem P{std::string("40 x ") + std::to_string(per) + " tok", &W, maxM, {}, {}, {}, E * per};
      std::uniform_int_distribution<int> tok(0, maxM - 1);
      for (int e = 0; e < E; e++) {
        P.tasks.push_back({e, e * per, per, e * per});
        for (int i = 0; i < per; i++) {
          P.gather.push_back(tok(rng));
          P.row_slot.push_back(e);
        }
      }
      run_problem(P, Ak, dA, s);
    }
    cudaFree(dA);
    cudaFree(W.dev);
  }
  return 0;
}
