// lmhead_check: validation + timing of the split q6 layout and the progressive exact greedy LM head.
//
//   lmhead_check TRACE_DIR... [--model-dir D]   (hidden states conv_*.hid from tools/trace_routing)
//
// For every hidden state: the original full head (original layout) -> reference logits + argmax; the full head on the
// split layout -> logits must be bitwise identical; the progressive head -> argmax must equal the reference (and the
// engine's recorded greedy token). Reports survivor-count percentiles and per-kernel latency.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <glob.h>
#include <string>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/ops.h"
#include "engine/models/gemma4_26b/config.h"
#include "engine/models/gemma4_26b/weights.h"

using namespace g4;
namespace ec = engine::cuda;

int main(int argc, char** argv) {
  std::string dir = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine";
  std::vector<std::string> traces;
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--model-dir" && i + 1 < argc) dir = argv[++i];
    else traces.push_back(argv[i]);
  }
  Weights w(dir);
  const int V = kVocab, K = kHidden;
  // original layout: copy of the ql plane before the in-place repack
  ec::Q6Planes orig = w.embed;
  uint8_t *ql_copy, *qh_copy;
  CUDA_CHECK(cudaMalloc(&ql_copy, size_t(V) * K / 2));
  CUDA_CHECK(cudaMalloc(&qh_copy, size_t(V) * K / 4));
  CUDA_CHECK(cudaMemcpy(ql_copy, w.embed.ql, size_t(V) * K / 2, cudaMemcpyDeviceToDevice));
  CUDA_CHECK(cudaMemcpy(qh_copy, w.embed.qh, size_t(V) * K / 4, cudaMemcpyDeviceToDevice));
  orig.ql = ql_copy;
  orig.qh = qh_copy;
  orig.split = 0;
  ec::Q6Planes split = w.embed;
  ec::repack_q6_ql(split, V, K, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  // hidden states + recorded greedy tokens
  std::vector<std::vector<float>> hs;
  std::vector<int> expect;
  for (const auto& t : traces) {
    glob_t g;
    glob((t + "/conv_*.hid").c_str(), 0, nullptr, &g);
    for (size_t f = 0; f < g.gl_pathc; f++) {
      std::string hp = g.gl_pathv[f], tp = hp.substr(0, hp.size() - 4) + ".tok";
      std::ifstream fh(hp, std::ios::binary), ft(tp);
      std::vector<int> toks;
      for (int x; ft >> x;) toks.push_back(x);
      std::vector<float> buf(K);
      for (size_t i = 0; fh.read(reinterpret_cast<char*>(buf.data()), K * 4); i++) {
        hs.push_back(buf);
        expect.push_back(i + 1 < toks.size() ? toks[i + 1] : -1);
      }
    }
    globfree(&g);
  }
  if (const char* m = std::getenv("LMH_MAX_TOKENS")) {  // profiling: the first N tokens only
    const size_t n = std::min(hs.size(), size_t(std::atoi(m)));
    hs.resize(n);
    expect.resize(n);
  }
  std::printf("%zu hidden states\n", hs.size());
  float *dx, *y0, *y1, *ydummy;
  unsigned long long* key;
  int *out, *count;
  void* scratch;
  CUDA_CHECK(cudaMalloc(&dx, K * 4));
  CUDA_CHECK(cudaMalloc(&y0, V * 4));
  CUDA_CHECK(cudaMalloc(&y1, V * 4));
  CUDA_CHECK(cudaMalloc(&ydummy, V * 4));
  CUDA_CHECK(cudaMalloc(&key, 8));
  CUDA_CHECK(cudaMalloc(&out, 4 * 3));
  CUDA_CHECK(cudaMemset(key, 0, 8));
  CUDA_CHECK(cudaMalloc(&scratch, ec::lm_head_prog_scratch_bytes(V)));
  CUDA_CHECK(cudaMemset(scratch, 0, ec::lm_head_prog_scratch_bytes(V)));
  (void)count;
  const auto sc = ec::lm_head_prog_scratch(scratch, V);
  cudaEvent_t e[6];
  for (auto& x : e) CUDA_CHECK(cudaEventCreate(&x));
  std::vector<float> h0(V), h1(V);
  std::vector<int> surv;
  int logit_diff = 0, arg_full = 0, arg_prog = 0, vs_engine = 0, n_engine = 0;
  double t_orig = 0, t_split = 0, t_prog = 0;
  for (size_t t = 0; t < hs.size(); t++) {
    CUDA_CHECK(cudaMemcpy(dx, hs[t].data(), K * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e[0]));
    ec::gemv_q6s_softcap_argmax(orig, V, K, dx, kLogitCap, y0, key, out + 0, nullptr);
    CUDA_CHECK(cudaEventRecord(e[1]));
    ec::gemv_q6s_softcap_argmax(split, V, K, dx, kLogitCap, y1, key, out + 1, nullptr);
    CUDA_CHECK(cudaEventRecord(e[2]));
    ec::lm_head_greedy_prog(split, V, K, dx, kLogitCap, sc, key, out + 2, nullptr);
    CUDA_CHECK(cudaEventRecord(e[3]));
    CUDA_CHECK(cudaEventSynchronize(e[3]));
    float a, b, c;
    CUDA_CHECK(cudaEventElapsedTime(&a, e[0], e[1]));
    CUDA_CHECK(cudaEventElapsedTime(&b, e[1], e[2]));
    CUDA_CHECK(cudaEventElapsedTime(&c, e[2], e[3]));
    if (t >= 8) {  // warm-up excluded from timing
      t_orig += a;
      t_split += b;
      t_prog += c;
    }
    int o[3], n = 0;
    CUDA_CHECK(cudaMemcpy(o, out, 12, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&n, sc.last_count, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h0.data(), y0, V * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h1.data(), y1, V * 4, cudaMemcpyDeviceToHost));
    logit_diff += std::memcmp(h0.data(), h1.data(), V * 4) != 0;
    arg_full += o[1] == o[0];
    arg_prog += o[2] == o[0];
    if (expect[t] >= 0) {
      n_engine++;
      vs_engine += o[0] == expect[t];
    }
    surv.push_back(n);
  }
  const size_t T = hs.size(), Tt = T > 8 ? T - 8 : 1;
  std::sort(surv.begin(), surv.end());
  double mean = 0;
  for (int s : surv) mean += s;
  mean /= T;
  auto pct = [&](double q) { return surv[std::min(T - 1, size_t(q * (T - 1) + 0.5))]; };
  std::printf("split layout, full head: logits bitwise different from the original on %d of %zu tokens; argmax equal "
              "%d / %zu\n",
              logit_diff, T, arg_full, T);
  std::printf("progressive head: argmax equal to the original %d / %zu; original argmax == engine's recorded greedy "
              "token %d / %d\n",
              arg_prog, T, vs_engine, n_engine);
  std::printf("survivors (exactly recomputed rows of %d): mean %.1f  median %d  P95 %d  P99 %d  max %d\n", V, mean,
              pct(0.5), pct(0.95), pct(0.99), surv.back());
  const double full_b = double(V) * (K / 2 + K / 4 + K / 16 + K / 128), coarse_b = double(V) * (K / 2 + K / 16 + K / 128);
  std::printf("kernel time per token: original full %.1f us, split full %.1f us, progressive %.1f us (all 3 passes)\n",
              1000 * t_orig / Tt, 1000 * t_split / Tt, 1000 * t_prog / Tt);
  std::printf("weight bytes per token: full %.0f MB; progressive %.0f MB coarse + %.2f MB survivors (mean) + 2 MB "
              "bounds/candidates\n",
              full_b / 1e6, coarse_b / 1e6, mean * (K / 2 + K / 4 + K / 16 + K / 128) / 1e6);
  return 0;
}
