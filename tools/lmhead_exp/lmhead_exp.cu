// lmhead_exp: offline progressive-precision experiment for the q6 LM head (greedy decode), on recorded hidden states.
//
//   lmhead_exp TRACE_DIR [--model-dir D]      (TRACE_DIR from tools/trace_routing: conv_*.hid, conv_*.tok)
//
// q6 weight = d(f16 per 256) * sc(int8 per 16) * (q - 32), q = ql (4 low bits) | qh (2 high bits) << 4.
// Knowing only the top b bits of q bounds it to an interval of 2^(6-b) values; with the midpoint the per-weight error
// is <= (2^(6-b) - 1) / 2. So for every vocabulary row v:  approx_b(v) +- bound_b(v), bound_b = sum |h_i d sc| * err_b
// (an L1 / worst-case bound: certified, no statistics). A row whose upper bound is below the largest lower bound cannot
// be the argmax; softcap is monotonic, so the greedy token is the argmax of the exact logits of the survivors.
// Levels: b = 2 (qh only), b = 4 (qh + the top 2 bits of each ql nibble: needs a lossless bit-plane repack).
// For every token: survivors at each level (and level 4 among level-2 survivors), check that the exact argmax survives
// and equals the token the engine chose; memory traffic of each scheme vs the current single pass.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <glob.h>
#include <string>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/models/gemma4_26b/config.h"
#include "engine/models/gemma4_26b/weights.h"

using namespace g4;

struct RowOut {
  float exact, a2, b2, a4, b4;
};

// one warp per vocabulary row
__global__ void lm_rows(engine::cuda::Q6Planes E, int V, const float* __restrict__ h, RowOut* __restrict__ out) {
  constexpr int K = kHidden;
  const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= V) return;
  const uint8_t* ql = E.ql + size_t(row) * (K / 2);
  const uint8_t* qh = E.qh + size_t(row) * (K / 4);
  const int8_t* sc = E.sc + size_t(row) * (K / 16);
  const __half* d = reinterpret_cast<const __half*>(E.d) + size_t(row) * (K / 256);
  float ex = 0, a2 = 0, b2 = 0, a4 = 0, b4 = 0;
  for (int i = lane; i < K; i += 32) {
    const int lo = (ql[i >> 1] >> (4 * (i & 1))) & 0xF, hi = (qh[i >> 2] >> (2 * (i & 3))) & 3;
    const int q = lo | (hi << 4);
    const float s = __half2float(d[i >> 8]) * float(sc[i >> 4]), x = h[i];
    const float sx = s * x, asx = fabsf(sx);
    ex += sx * float(q - 32);
    a2 += sx * (float(hi << 4) + 7.5f - 32.0f);
    b2 += asx * 7.5f;
    a4 += sx * (float((hi << 4) | (lo & 0xC)) + 1.5f - 32.0f);
    b4 += asx * 1.5f;
  }
  for (int o = 16; o; o >>= 1) {
    ex += __shfl_xor_sync(0xffffffffu, ex, o);
    a2 += __shfl_xor_sync(0xffffffffu, a2, o);
    b2 += __shfl_xor_sync(0xffffffffu, b2, o);
    a4 += __shfl_xor_sync(0xffffffffu, a4, o);
    b4 += __shfl_xor_sync(0xffffffffu, b4, o);
  }
  if (lane == 0) {
    // fp32 rounding of the sums: widen each bound by a relative 1e-5 of the magnitude sum (asx-based) -- conservative
    const float eps2 = 1e-5f * (fabsf(a2) + b2 / 7.5f * 40.0f), eps4 = 1e-5f * (fabsf(a4) + b4 / 1.5f * 40.0f);
    out[row] = {ex, a2, b2 + eps2, a4, b4 + eps4};
  }
}

int main(int argc, char** argv) {
  std::string dir = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine", traces = argc > 1 ? argv[1] : "";
  for (int i = 2; i < argc; i++)
    if (std::string(argv[i]) == "--model-dir" && i + 1 < argc) dir = argv[++i];
  Weights w(dir);
  const int V = kVocab;
  glob_t g;
  glob((traces + "/conv_*.hid").c_str(), 0, nullptr, &g);
  std::vector<std::vector<float>> hs;
  std::vector<int> expect;
  for (size_t f = 0; f < g.gl_pathc; f++) {
    std::string hp = g.gl_pathv[f], tp = hp.substr(0, hp.size() - 4) + ".tok";
    std::ifstream fh(hp, std::ios::binary), ft(tp);
    std::vector<int> toks;
    for (int x; ft >> x;) toks.push_back(x);
    std::vector<float> buf(kHidden);
    for (size_t t = 0; fh.read(reinterpret_cast<char*>(buf.data()), kHidden * 4); t++) {
      hs.push_back(buf);
      expect.push_back(t + 1 < toks.size() ? toks[t + 1] : -1);  // decode input t+1 = argmax of hidden state t
    }
  }
  globfree(&g);
  std::printf("%zu hidden states from %s\n", hs.size(), traces.c_str());
  float* dh;
  RowOut* dout;
  CUDA_CHECK(cudaMalloc(&dh, kHidden * 4));
  CUDA_CHECK(cudaMalloc(&dout, sizeof(RowOut) * V));
  std::vector<RowOut> out(V);
  std::vector<double> s2, s4, s42;
  int match = 0, cert_fail = 0, n = 0;
  for (size_t t = 0; t < hs.size(); t++) {
    CUDA_CHECK(cudaMemcpy(dh, hs[t].data(), kHidden * 4, cudaMemcpyHostToDevice));
    lm_rows<<<(V + 7) / 8, 256>>>(w.embed, V, dh, dout);
    CUDA_CHECK(cudaMemcpy(out.data(), dout, sizeof(RowOut) * V, cudaMemcpyDeviceToHost));
    int arg = 0;
    float lo2 = -1e30f, lo4 = -1e30f;
    for (int v = 0; v < V; v++) {
      if (out[v].exact > out[arg].exact) arg = v;
      lo2 = std::max(lo2, out[v].a2 - out[v].b2);
      lo4 = std::max(lo4, out[v].a4 - out[v].b4);
    }
    int n2 = 0, n4 = 0, n42 = 0;
    float lo4_in2 = -1e30f;
    for (int v = 0; v < V; v++)
      if (out[v].a2 + out[v].b2 >= lo2) lo4_in2 = std::max(lo4_in2, out[v].a4 - out[v].b4);
    for (int v = 0; v < V; v++) {
      const bool sv2 = out[v].a2 + out[v].b2 >= lo2, sv4 = out[v].a4 + out[v].b4 >= lo4;
      n2 += sv2;
      n4 += sv4;
      n42 += sv2 && out[v].a4 + out[v].b4 >= lo4_in2;
    }
    const bool ok = out[arg].a2 + out[arg].b2 >= lo2 && out[arg].a4 + out[arg].b4 >= lo4;
    cert_fail += !ok;
    match += expect[t] < 0 || expect[t] == arg;
    n += expect[t] >= 0;
    s2.push_back(n2);
    s4.push_back(n4);
    s42.push_back(n42);
  }
  auto stats = [](std::vector<double> v, const char* name) {
    std::sort(v.begin(), v.end());
    double m = 0;
    for (double x : v) m += x;
    m /= v.size();
    std::printf("  %-40s mean %9.1f  median %8.0f  P95 %8.0f  max %8.0f  (of %d rows)\n", name, m, v[v.size() / 2],
                v[size_t(0.95 * (v.size() - 1))], v.back(), kVocab);
    return m;
  };
  std::printf("exact argmax == engine's greedy token: %d of %d; certified elimination violated: %d\n", match, n,
              cert_fail);
  std::printf("surviving vocabulary rows per token:\n");
  const double m2 = stats(s2, "level 2 (qh only, error +-7.5)");
  const double m4 = stats(s4, "level 4 (top 4 bits, error +-1.5)");
  const double m42 = stats(s42, "level 4 computed on level-2 survivors");
  // bytes per row: ql 1408, qh 704, sc 176, d 22  (repacked planes: p54 = qh, p32 / p10 = halves of ql, 704 each)
  const double full = 2310.0 * V, base = 902.0 * V;
  const double A = base + m2 * 1408, B = base + m2 * 704 + m42 * 704, C = (base + 704.0 * V) + m4 * 704;
  std::printf("LM-head bytes per token: current %.0f MB\n", full / 1e6);
  std::printf("  A  qh+scales pass, then ql of the level-2 survivors (no repack)  %.0f MB (%.0f%%)\n", A / 1e6,
              100 * A / full);
  std::printf("  B  repacked 2-bit planes: 2-bit pass, 4-bit on survivors, 6-bit on survivors  %.0f MB (%.0f%%)\n",
              B / 1e6, 100 * B / full);
  std::printf("  C  repacked: 4-bit pass, then the low 2-bit plane of the survivors  %.0f MB (%.0f%%)\n", C / 1e6,
              100 * C / full);
  return 0;
}
