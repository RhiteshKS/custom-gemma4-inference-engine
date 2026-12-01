// tune_multi: multi-input decode GEMVs (speculative verification) vs n single-input calls, at the model's shapes.
// Weights rotate through >= 192 MB of copies (DRAM-streamed, as in decode). For every configuration the n outputs are
// compared bit for bit with the production single-input kernel (gemv_q4s_fused / gemv_q4s_gate_up_gelu) on each input.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/gemv_fused.h"

namespace ec = engine::cuda;

static uint8_t* q4s(int rows, int K, std::mt19937& rng) {
  const size_t qb = size_t(rows) * K / 32 * 16, db = size_t(rows) * K / 32 * 2;
  std::vector<uint8_t> h(qb + db);
  for (size_t i = 0; i < qb; i++) h[i] = static_cast<uint8_t>(rng());
  for (size_t i = qb; i < qb + db; i += 2) {
    const uint16_t v = static_cast<uint16_t>(0x2000 + (rng() & 0x7FF));
    std::memcpy(&h[i], &v, 2);
  }
  uint8_t* d;
  CUDA_CHECK(cudaMalloc(&d, h.size()));
  CUDA_CHECK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
  return d;
}

int main(int argc, char** argv) {
  const int only_n = argc > 1 ? std::atoi(argv[1]) : 0;
  struct Shape { const char* name; int ra, rb, rc, K; bool norm, gate_up; };
  const Shape shapes[] = {{"QKV local (4096+2048+2048) x 2816 +norm", 4096, 2048, 2048, 2816, true, false},
                          {"QKV global (8192+1024) x 2816 +norm", 8192, 1024, 0, 2816, true, false},
                          {"O local 2816 x 4096", 2816, 0, 0, 4096, false, false},
                          {"O global 2816 x 8192", 2816, 0, 0, 8192, false, false},
                          {"dense gate/up 2 x 2112 x 2816 +norm", 2112, 2112, 0, 2816, true, true},
                          {"dense down 2816 x 2112", 2816, 0, 0, 2112, false, false}};
  std::mt19937 rng(11);
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreate(&s));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  for (const Shape& sh : shapes) {
    const int total = sh.ra + sh.rb + sh.rc, outw = sh.gate_up ? sh.ra : total;
    const double bytes = double(total) * sh.K * 18 / 32;
    const int copies = std::max(2, static_cast<int>(192e6 / bytes) + 1);
    struct Set { uint8_t *a, *b, *c; };
    std::vector<Set> sets;
    for (int i = 0; i < copies; i++)
      sets.push_back({q4s(sh.ra, sh.K, rng), sh.rb ? q4s(sh.rb, sh.K, rng) : nullptr,
                      sh.rc ? q4s(sh.rc, sh.K, rng) : nullptr});
    std::vector<float> hx(4 * sh.K), hn(sh.K);
    for (auto& v : hx) v = std::normal_distribution<float>(0, 1)(rng);
    for (auto& v : hn) v = 1.0f + 0.1f * std::normal_distribution<float>(0, 1)(rng);
    float *x, *nw, *y, *y1;
    CUDA_CHECK(cudaMalloc(&x, 4 * sh.K * 4));
    CUDA_CHECK(cudaMalloc(&nw, sh.K * 4));
    CUDA_CHECK(cudaMalloc(&y, 4 * total * 4));
    CUDA_CHECK(cudaMalloc(&y1, 4 * total * 4));
    CUDA_CHECK(cudaMemcpy(x, hx.data(), 4 * sh.K * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(nw, hn.data(), sh.K * 4, cudaMemcpyHostToDevice));
    const float* norm = sh.norm ? nw : nullptr;
    // single-input production kernels, input j -> y1 + j * outw (one output vector per input; QKV split per matrix)
    auto single = [&](int i, int n) {
      const Set& st = sets[i % copies];
      for (int j = 0; j < n; j++) {
        float* yo = y1 + static_cast<size_t>(j) * total;
        if (sh.gate_up)
          ec::gemv_q4s_gate_up_gelu(st.a, st.b, sh.ra, sh.K, x + j * sh.K, norm, 1e-6f, yo, s);
        else
          ec::gemv_q4s_fused({st.a, sh.ra, yo}, sh.rb ? ec::GemvOut{st.b, sh.rb, yo + sh.ra} : ec::GemvOut{},
                             sh.rc ? ec::GemvOut{st.c, sh.rc, yo + sh.ra + sh.rb} : ec::GemvOut{}, sh.K, x + j * sh.K,
                             norm, 1e-6f, 1.0f, s);
      }
    };
    // multi: per matrix outputs [n][rows] in y (matrix a at y, b at y + n*ra, c at y + n*(ra+rb))
    auto multi = [&](int i, int n, const ec::GemvConfig& cfg) {
      const Set& st = sets[i % copies];
      if (sh.gate_up)
        ec::gemv_q4s_gate_up_gelu_rows(st.a, st.b, sh.ra, sh.K, x, n, norm, 1e-6f, y, s, &cfg);
      else
        ec::gemv_q4s_fused_rows({st.a, sh.ra, y}, sh.rb ? ec::GemvOut{st.b, sh.rb, y + n * sh.ra} : ec::GemvOut{},
                                sh.rc ? ec::GemvOut{st.c, sh.rc, y + n * (sh.ra + sh.rb)} : ec::GemvOut{}, sh.K, x, n,
                                norm, 1e-6f, 1.0f, s, &cfg);
    };
    auto same = [&](int n) {
      std::vector<float> a(4 * total), b(4 * total);
      CUDA_CHECK(cudaStreamSynchronize(s));
      CUDA_CHECK(cudaMemcpy(a.data(), y1, 4 * total * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b.data(), y, 4 * total * 4, cudaMemcpyDeviceToHost));
      for (int j = 0; j < n; j++) {
        const float* r = a.data() + static_cast<size_t>(j) * total;
        if (sh.gate_up) {
          if (std::memcmp(r, b.data() + static_cast<size_t>(j) * sh.ra, sh.ra * 4)) return false;
        } else {
          size_t off = 0;
          for (int m = 0, rows = sh.ra; m < 3; m++, rows = m == 1 ? sh.rb : sh.rc) {
            if (!rows) continue;
            if (std::memcmp(r + off, b.data() + static_cast<size_t>(n) * off + static_cast<size_t>(j) * rows, rows * 4))
              return false;
            off += rows;
          }
        }
      }
      return true;
    };
    auto timeit = [&](const std::function<void(int)>& f) {
      for (int i = 0; i < copies; i++) f(i);
      const int it = std::max(40, copies * 6);
      CUDA_CHECK(cudaEventRecord(e0, s));
      for (int i = 0; i < it; i++) f(i);
      CUDA_CHECK(cudaEventRecord(e1, s));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      return 1000.0 * ms / it;
    };
    std::printf("== %s: %.2f MB, %d copies\n", sh.name, bytes / 1e6, copies);
    for (int n = 1; n <= 4; n++) {
      if (only_n && n != only_n) continue;
      const double t1 = timeit([&](int i) { single(i, n); });
      struct Res { ec::GemvConfig c; double us; bool ok; };
      std::vector<Res> res;
      for (int w : {8, 16, 32})
        for (int r : {1, 2, 4})
          for (int bps : {1, 2, 3, 4, 6, 8}) {
            if (sh.gate_up && r == 4) continue;
            if (w * bps > 64) continue;
            const ec::GemvConfig cfg{w, r, bps};
            single(0, n);
            multi(0, n, cfg);
            const bool ok = same(n);
            res.push_back({cfg, timeit([&](int i) { multi(i, n, cfg); }), ok});
          }
      std::sort(res.begin(), res.end(), [](const Res& a, const Res& b) { return a.us < b.us; });
      int bad = 0;
      for (auto& r : res) bad += !r.ok;
      std::printf("  n=%d: %d single calls %7.1f us (%4.0f GB/s per call) | best multi %7.1f us (%.2fx of 1 call) "
                  "warps %d rows %d bps %d | %d configs differ\n",
                  n, n, t1, n * bytes / t1 / 1e3, res[0].us, res[0].us / (t1 / n), res[0].c.warps, res[0].c.rows,
                  res[0].c.blocks_per_sm, bad);
      for (int k = 1; k < 4 && k < static_cast<int>(res.size()); k++)
        std::printf("        next: %7.1f us warps %d rows %d bps %d\n", res[k].us, res[k].c.warps, res[k].c.rows,
                    res[k].c.blocks_per_sm);
    }
    for (auto& st : sets) {
      cudaFree(st.a);
      if (st.b) cudaFree(st.b);
      if (st.c) cudaFree(st.c);
    }
    cudaFree(x);
    cudaFree(nw);
    cudaFree(y);
    cudaFree(y1);
  }
  return 0;
}
