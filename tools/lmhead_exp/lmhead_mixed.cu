// lmhead_mixed: offline experiment, column-adaptive precision for the certified progressive LM head.
//
//   lmhead_mixed TRACE_DIR [--model-dir D] [--every N]
//
// The progressive head reads the top 4 of the 6 bits of every weight for all 262144 rows (bound +-1.5 per weight).
// Here the precision is chosen per 32-dim column block from the token's input x (same for every row): the blocks with
// the largest importance sum(|x_k|) * mean|scale| read all 6 bits (exact), the least important only the top 2 (+-7.5),
// the rest 4. The bound stays certified (L1, per weight); the question is whether fewer bytes give no more survivors.
// Reports per policy: coarse bytes per row, survivors (mean / median / P95), total bytes per token (coarse + exact
// recompute of the survivors), and a certification check (the exact argmax always survives).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <glob.h>
#include <numeric>
#include <string>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/models/gemma4_26b/config.h"
#include "engine/models/gemma4_26b/weights.h"

using namespace g4;
constexpr int K = kHidden, kBlk = 32, kNB = K / kBlk;

__device__ __forceinline__ unsigned long long fkey(float v, unsigned idx) {
  unsigned u = __float_as_uint(v);
  u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return (static_cast<unsigned long long>(u) << 32) | (0xFFFFFFFFu - idx);  // ties -> lowest index
}
__device__ __forceinline__ float key_f(unsigned long long k) {
  unsigned u = static_cast<unsigned>(k >> 32);
  u = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
  return __uint_as_float(u);
}

// mean |d * sc| per 16-group over all rows (column importance weights)
__global__ void mean_scale(engine::cuda::Q6Planes E, int V, float* acc) {
  const int g = blockIdx.x;  // group 0..K/16
  float s = 0;
  for (int r = threadIdx.x; r < V; r += blockDim.x) {
    const __half* d = reinterpret_cast<const __half*>(E.d) + size_t(r) * (K / 256);
    const int8_t* sc = E.sc + size_t(r) * (K / 16);
    s += fabsf(__half2float(d[g >> 4]) * float(sc[g]));
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float red[32];
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0;
    for (int i = 0; i < blockDim.x / 32; i++) t += red[i];
    acc[g] = t / V;
  }
}

// one warp per row: approx / bound with per-dim bits, exact logit; max lower bound + exact argmax via atomics
__global__ void rows(engine::cuda::Q6Planes E, int V, const float* __restrict__ h, const unsigned char* __restrict__ bits,
                     float* __restrict__ ap, float* __restrict__ bd, unsigned long long* lo_key,
                     unsigned long long* ex_key) {
  const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= V) return;
  const uint8_t* ql = E.ql + size_t(row) * (K / 2);
  const uint8_t* qh = E.qh + size_t(row) * (K / 4);
  const int8_t* sc = E.sc + size_t(row) * (K / 16);
  const __half* d = reinterpret_cast<const __half*>(E.d) + size_t(row) * (K / 256);
  float ex = 0, a = 0, b = 0, mag = 0;
  for (int i = lane; i < K; i += 32) {
    const int lo = (ql[i >> 1] >> (4 * (i & 1))) & 0xF, hi = (qh[i >> 2] >> (2 * (i & 3))) & 3;
    const int q = lo | (hi << 4);
    const float s = __half2float(d[i >> 8]) * float(sc[i >> 4]), sx = s * h[i], asx = fabsf(sx);
    const int sh = 6 - bits[i];
    const float mid = 0.5f * float((1 << sh) - 1);
    ex += sx * float(q - 32);
    a += sx * (float((q >> sh) << sh) + mid - 32.0f);
    b += asx * mid;
    mag += asx;
  }
  for (int o = 16; o; o >>= 1) {
    ex += __shfl_xor_sync(0xffffffffu, ex, o);
    a += __shfl_xor_sync(0xffffffffu, a, o);
    b += __shfl_xor_sync(0xffffffffu, b, o);
    mag += __shfl_xor_sync(0xffffffffu, mag, o);
  }
  if (lane == 0) {
    b += 1e-5f * (fabsf(a) + 40.0f * mag);  // fp32 rounding allowance (as in lmhead_exp)
    ap[row] = a;
    bd[row] = b;
    atomicMax(lo_key, fkey(a - b, row));
    atomicMax(ex_key, fkey(ex, row));
  }
}

__global__ void count(const float* ap, const float* bd, int V, const unsigned long long* lo_key,
                      const unsigned long long* ex_key, int* out) {
  const float lo = key_f(*lo_key);
  const int arg = static_cast<int>(0xFFFFFFFFu - static_cast<unsigned>(*ex_key & 0xFFFFFFFFu));
  int n = 0;
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < V; r += gridDim.x * blockDim.x) {
    const bool sv = ap[r] + bd[r] >= lo;
    n += sv;
    if (r == arg && !sv) atomicAdd(out + 1, 1);  // certification violated
  }
  for (int o = 16; o; o >>= 1) n += __shfl_xor_sync(0xffffffffu, n, o);
  if ((threadIdx.x & 31) == 0 && n) atomicAdd(out, n);
}

int main(int argc, char** argv) {
  std::string dir = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine", traces = argc > 1 ? argv[1] : "";
  int every = 4;
  for (int i = 2; i < argc; i++) {
    if (std::string(argv[i]) == "--model-dir" && i + 1 < argc) dir = argv[++i];
    else if (std::string(argv[i]) == "--every" && i + 1 < argc) every = std::atoi(argv[++i]);
  }
  Weights w(dir);
  const int V = kVocab;
  glob_t g;
  glob((traces + "/conv_*.hid").c_str(), 0, nullptr, &g);
  std::vector<std::vector<float>> hs;
  for (size_t f = 0; f < g.gl_pathc; f++) {
    std::ifstream fh(g.gl_pathv[f], std::ios::binary);
    std::vector<float> buf(K);
    for (size_t t = 0; fh.read(reinterpret_cast<char*>(buf.data()), K * 4); t++)
      if (t % every == 0) hs.push_back(buf);
  }
  globfree(&g);
  std::printf("%zu hidden states (every %d-th) from %s\n", hs.size(), every, traces.c_str());

  float *dscale, *dh, *ap, *bd;
  unsigned char* dbits;
  unsigned long long* keys;
  int* dout;
  CUDA_CHECK(cudaMalloc(&dscale, sizeof(float) * K / 16));
  CUDA_CHECK(cudaMalloc(&dh, K * 4));
  CUDA_CHECK(cudaMalloc(&dbits, K));
  CUDA_CHECK(cudaMalloc(&ap, sizeof(float) * V));
  CUDA_CHECK(cudaMalloc(&bd, sizeof(float) * V));
  CUDA_CHECK(cudaMalloc(&keys, 16));
  CUDA_CHECK(cudaMalloc(&dout, 8));
  mean_scale<<<K / 16, 1024>>>(w.embed, V, dscale);
  std::vector<float> scale(K / 16);
  CUDA_CHECK(cudaMemcpy(scale.data(), dscale, sizeof(float) * K / 16, cudaMemcpyDeviceToHost));

  // concentration of the importance mass over column blocks
  {
    std::vector<double> top10, bot50;
    for (const auto& h : hs) {
      std::vector<double> imp(kNB, 0);
      for (int k = 0; k < K; k++) imp[k / kBlk] += std::fabs(h[k]) * scale[k / 16];
      std::sort(imp.begin(), imp.end());
      const double tot = std::accumulate(imp.begin(), imp.end(), 0.0);
      double b = 0, t = 0;
      for (int i = 0; i < kNB / 2; i++) b += imp[i];
      for (int i = kNB - kNB / 10; i < kNB; i++) t += imp[i];
      top10.push_back(t / tot);
      bot50.push_back(b / tot);
    }
    std::printf("importance mass (|x| * mean|scale|, %d blocks of %d dims): top 10%% of blocks hold %.1f%%, bottom 50%% "
                "hold %.1f%% (means over tokens)\n",
                kNB, kBlk, 100 * std::accumulate(top10.begin(), top10.end(), 0.0) / top10.size(),
                100 * std::accumulate(bot50.begin(), bot50.end(), 0.0) / bot50.size());
  }

  // static ranking: mean importance over all tokens (a fixed layout could then store each block at its precision)
  std::vector<double> mean_imp(kNB, 0);
  for (const auto& h : hs)
    for (int k = 0; k < K; k++) mean_imp[k / kBlk] += std::fabs(h[k]) * scale[k / 16];
  struct Pol { double f6, f2; bool stat; };
  std::vector<Pol> pols;
  for (bool st : {false, true})
    for (double f6 : {0.0, 0.05, 0.1, 0.2})
      for (double f2 : {0.0, 0.2, 0.35, 0.5, 0.65}) {
        if (st && f6 == 0.0 && f2 == 0.0) continue;
        pols.push_back({f6, f2, st});
      }
  std::printf("%-20s %10s %10s %8s %8s %8s %12s %6s\n", "policy f6 / f2", "B/row", "coarse MB", "mean sv", "median",
              "P95", "total MB/tok", "viol");
  for (const Pol& p : pols) {
    std::vector<double> sv;
    double bytes_row = 0;
    int viol = 0;
    for (const auto& h : hs) {
      std::vector<std::pair<double, int>> imp(kNB);
      for (int b = 0; b < kNB; b++) imp[b] = {p.stat ? mean_imp[b] : 0.0, b};
      if (!p.stat)
        for (int k = 0; k < K; k++) imp[k / kBlk].first += std::fabs(h[k]) * scale[k / 16];
      std::sort(imp.begin(), imp.end());  // ascending importance
      const int n2 = static_cast<int>(p.f2 * kNB + 0.5), n6 = static_cast<int>(p.f6 * kNB + 0.5);
      std::vector<unsigned char> bits(K, 4);
      int bitsum = 0;
      for (int i = 0; i < kNB; i++) {
        const int bb = i < n2 ? 2 : i >= kNB - n6 ? 6 : 4;
        for (int k = 0; k < kBlk; k++) bits[imp[i].second * kBlk + k] = static_cast<unsigned char>(bb);
        bitsum += bb * kBlk;
      }
      bytes_row += bitsum / 8.0 + K / 16 + 2.0 * K / 256;  // planes + int8 scales + f16 d
      CUDA_CHECK(cudaMemcpy(dh, h.data(), K * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dbits, bits.data(), K, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(keys, 0, 16));
      CUDA_CHECK(cudaMemset(dout, 0, 8));
      rows<<<(V + 7) / 8, 256>>>(w.embed, V, dh, dbits, ap, bd, keys, keys + 1);
      count<<<256, 256>>>(ap, bd, V, keys, keys + 1, dout);
      int o[2];
      CUDA_CHECK(cudaMemcpy(o, dout, 8, cudaMemcpyDeviceToHost));
      sv.push_back(o[0]);
      viol += o[1];
    }
    bytes_row /= hs.size();
    std::vector<double> s = sv;
    std::sort(s.begin(), s.end());
    const double mean = std::accumulate(s.begin(), s.end(), 0.0) / s.size();
    const double coarse = bytes_row * V / 1e6, total = coarse + mean * 2310 / 1e6;
    std::printf("%-7s %4.2f / %4.2f    %10.1f %10.1f %8.0f %8.0f %8.0f %12.1f %6d\n", p.stat ? "static" : "token",
                p.f6, p.f2, bytes_row, coarse, mean,
                s[s.size() / 2], s[size_t(0.95 * (s.size() - 1))], total, viol);
    std::fflush(stdout);
  }
  return 0;
}
