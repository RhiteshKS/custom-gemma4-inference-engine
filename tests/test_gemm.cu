// gemm_q4s / gemm_q4s_tasks vs a double-precision CPU reference (A rounded to fp16 like the kernel).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/gemm_q4s.h"
#include "engine/kernels/cuda/ops.h"

using namespace engine::cuda;

struct Q4 {
  std::vector<uint8_t> bytes;  // q4s: qs then d
  int N, K;
  float w(int n, int k) const {
    int nb = K / 32, b = k / 32, j = k % 32;
    uint8_t byte = bytes[(size_t(n) * nb + b) * 16 + (j % 16)];
    int q = j < 16 ? (byte & 0xF) : (byte >> 4);
    uint16_t dh = reinterpret_cast<const uint16_t*>(bytes.data() + size_t(N) * nb * 16)[size_t(n) * nb + b];
    return __half2float(__ushort_as_half(dh)) * (q - 8);
  }
};

static Q4 make_q4(int N, int K, std::mt19937& rng) {
  Q4 m{std::vector<uint8_t>(size_t(N) * K / 32 * 18), N, K};
  for (size_t i = 0; i < size_t(N) * K / 32 * 16; i++) m.bytes[i] = static_cast<uint8_t>(rng());
  uint16_t* d = reinterpret_cast<uint16_t*>(m.bytes.data() + size_t(N) * K / 32 * 16);
  std::uniform_real_distribution<float> u(0.002f, 0.03f);
  for (size_t i = 0; i < size_t(N) * K / 32; i++) d[i] = __half_as_ushort(__float2half(u(rng)));
  return m;
}

static double check(const std::vector<float>& got, const std::vector<double>& ref) {
  double e = 0, n = 0;
  for (size_t i = 0; i < ref.size(); i++) {
    e += (got[i] - ref[i]) * (got[i] - ref[i]);
    n += ref[i] * ref[i];
  }
  return std::sqrt(e / n);
}

// kernel variants checked against every reference: (version, stages)
struct Variant { int version, stages; const char* name; };
static const Variant kVariants[] = {{1, 2, "v1"}, {2, 2, "v2 2-stage"}, {2, 3, "v2 3-stage"}};

int main() {
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  bool ok = true;
  // ---- plain GEMMs at the model's shapes, including partial M tiles and N % 128 != 0 ----
  struct S { int M, N, K; } shapes[] = {{1, 2048, 2816}, {25, 4096, 2816}, {64, 2816, 4096}, {100, 2112, 2816},
                                        {130, 2816, 2112}, {7, 2816, 8192}, {256, 1024, 2816}};
  for (auto sh : shapes) {
    Q4 W = make_q4(sh.N, sh.K, rng);
    std::vector<float> A(size_t(sh.M) * sh.K);
    for (auto& v : A) v = nd(rng);
    uint8_t* dW;
    float *dA, *dC;
    CUDA_CHECK(cudaMalloc(&dW, W.bytes.size()));
    CUDA_CHECK(cudaMalloc(&dA, A.size() * 4));
    CUDA_CHECK(cudaMalloc(&dC, size_t(sh.M) * sh.N * 4));
    cudaMemcpy(dW, W.bytes.data(), W.bytes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
    std::vector<double> R(size_t(sh.M) * sh.N);
    for (int m = 0; m < sh.M; m++)
      for (int n = 0; n < sh.N; n++) {
        double s = 0;
        for (int k = 0; k < sh.K; k++) s += double(__half2float(__float2half(A[size_t(m) * sh.K + k]))) * W.w(n, k);
        R[size_t(m) * sh.N + n] = s;
      }
    for (const auto& v : kVariants) {
      set_gemm_q4s_version(v.version, v.stages);
      CUDA_CHECK(cudaMemset(dC, 0xff, size_t(sh.M) * sh.N * 4));  // NaN: unwritten outputs fail
      gemm_q4s(dW, sh.N, sh.K, dA, sh.M, dC, nullptr);
      std::vector<float> C(size_t(sh.M) * sh.N);
      CUDA_CHECK(cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost));
      double e = check(C, R);
      const bool pass = e < 1e-5;
      std::printf("plain   M=%4d N=%5d K=%5d  %-11s rel err %.2e%s\n", sh.M, sh.N, sh.K, v.name, e,
                  pass ? "" : "  <-- FAIL");
      ok &= pass;
    }
    cudaFree(dW); cudaFree(dA); cudaFree(dC);
  }
  // ---- grouped: 3 "experts" in one pool, gathered rows, partial tiles; gate|up and down shapes ----
  struct GS { int N, K; } gshapes[] = {{1408, 2816}, {2816, 704}};
  for (auto gs : gshapes) {
    const int N = gs.N, K = gs.K, E = 4, T = 40;
    std::vector<Q4> Ws;
    size_t per = size_t(N) * K / 32 * 18, stride = (per + 4095) / 4096 * 4096;
    std::vector<uint8_t> pool(stride * E, 0);
    for (int e = 0; e < E; e++) {
      Ws.push_back(make_q4(N, K, rng));
      std::copy(Ws[e].bytes.begin(), Ws[e].bytes.end(), pool.begin() + stride * e);
    }
    std::vector<float> A(size_t(T) * K);
    for (auto& v : A) v = nd(rng);
    // expert e gets tokens: 70 rows (two tiles), 3, 1, 17 rows (gathered from a 40-row A)
    std::vector<int> gather;
    std::vector<GemmTask> tasks;
    std::vector<std::pair<int, int>> rows;  // (expert, token) per C row
    int counts[E] = {70, 3, 1, 17};
    for (int e = 0; e < E; e++) {
      int start = static_cast<int>(gather.size());
      for (int i = 0; i < counts[e]; i++) {
        int tok = (i * 7 + e) % T;
        gather.push_back(tok);
        rows.push_back({e, tok});
      }
      for (int o = 0; o < counts[e]; o += 64) tasks.push_back({e, start + o, std::min(64, counts[e] - o), start + o});
    }
    uint8_t* dP;
    float *dA, *dC;
    int* dG;
    GemmTask* dT;
    CUDA_CHECK(cudaMalloc(&dP, pool.size()));
    CUDA_CHECK(cudaMalloc(&dA, A.size() * 4));
    CUDA_CHECK(cudaMalloc(&dC, rows.size() * N * 4));
    CUDA_CHECK(cudaMalloc(&dG, gather.size() * 4));
    CUDA_CHECK(cudaMalloc(&dT, tasks.size() * sizeof(GemmTask)));
    cudaMemcpy(dP, pool.data(), pool.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dG, gather.data(), gather.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dT, tasks.data(), tasks.size() * sizeof(GemmTask), cudaMemcpyHostToDevice);
    GemmQ4Args a{dP, stride, 0, size_t(N) * K / 32 * 16, N, K, dA, K, dG, dC, N};
    std::vector<double> R(rows.size() * N);
    for (size_t r = 0; r < rows.size(); r++)
      for (int n = 0; n < N; n++) {
        double s = 0;
        for (int k = 0; k < K; k++)
          s += double(__half2float(__float2half(A[size_t(rows[r].second) * K + k]))) * Ws[rows[r].first].w(n, k);
        R[r * N + n] = s;
      }
    for (const auto& v : kVariants) {
      set_gemm_q4s_version(v.version, v.stages);
      CUDA_CHECK(cudaMemset(dC, 0xff, rows.size() * N * 4));
      gemm_q4s_tasks(a, dT, static_cast<int>(tasks.size()), nullptr);
      std::vector<float> C(rows.size() * N);
      CUDA_CHECK(cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost));
      double e = check(C, R);
      const bool pass = e < 1e-5;
      std::printf("grouped N=%4d K=%4d %zu tasks, %zu rows %-11s rel err %.2e%s\n", N, K, tasks.size(), rows.size(),
                  v.name, e, pass ? "" : "  <-- FAIL");
      ok &= pass;
    }
    cudaFree(dP); cudaFree(dA); cudaFree(dC); cudaFree(dG); cudaFree(dT);
  }
  set_gemm_q4s_version(2, 2);
  // ---- fp32 GEMM (router) vs double precision: default 4-token kernel; tiled kernel with G4_GEMM_F32_TILED=1 ----
  const char* tiled_env = std::getenv("G4_GEMM_F32_TILED");
  const bool tiled = tiled_env && *tiled_env == '1';
  for (int M : {1, 7, 100, 1024}) {
    const int N = 128, K = 2816;
    std::vector<float> W(size_t(N) * K), A(size_t(M) * K);
    for (auto& v : W) v = nd(rng) * 0.05f;
    for (auto& v : A) v = nd(rng);
    float *dW, *dA, *dC;
    CUDA_CHECK(cudaMalloc(&dW, W.size() * 4));
    CUDA_CHECK(cudaMalloc(&dA, A.size() * 4));
    CUDA_CHECK(cudaMalloc(&dC, size_t(M) * N * 4));
    cudaMemcpy(dW, W.data(), W.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice);
    CUDA_CHECK(cudaMemset(dC, 0xff, size_t(M) * N * 4));
    gemm_f32(dW, N, K, dA, M, dC, nullptr);
    std::vector<float> C(size_t(M) * N);
    CUDA_CHECK(cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<double> R(C.size());
    for (int m = 0; m < M; m++)
      for (int n = 0; n < N; n++) {
        double s = 0;
        for (int k = 0; k < K; k++) s += double(A[size_t(m) * K + k]) * W[size_t(n) * K + k];
        R[size_t(m) * N + n] = s;
      }
    const double e = check(C, R);
    const bool pass = e < 1e-6;
    std::printf("f32     M=%4d N=%5d K=%5d  %-11s rel err %.2e%s\n", M, N, K, tiled && M >= 16 ? "tiled" : "4-token", e,
                pass ? "" : "  <-- FAIL");
    ok &= pass;
    cudaFree(dW); cudaFree(dA); cudaFree(dC);
  }
  std::printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}
