// Global-layer attention cost per KV cache layout (Gemma-4 K = V):
//   mode 0: K + V rows (two-pass split kernel = production, and the single-pass kernel used by modes 1/2)
//   mode 1: V + rotated K (62.5% of the bytes)       mode 2: V only, rotated K rebuilt per position (50%)
// For each context length: decode attention time for one global layer (CUDA graph of back-to-back calls, so launch
// overhead is excluded), bytes read, achieved GB/s vs. the measured VRAM read peak, and prefill attention time for a
// 256-token chunk ending at that context (tensor cores).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/models/gemma4_26b/config.h"
#include "engine/models/gemma4_26b/kernels.h"

using namespace g4;

__global__ void read_peak_kernel(const uint4* __restrict__ p, size_t n, unsigned* sink) {
  uint4 acc = {0, 0, 0, 0};
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const uint4 v = p[i];
    acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
  }
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x9e3779b9u) atomicAdd(sink, 1u);
}

template <class F>
static double time_graph_us(cudaStream_t s, int iters, F&& body) {
  body(s);  // warm-up (also checks for launch errors outside capture)
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaGraph_t g;
  cudaGraphExec_t ge;
  CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < iters; i++) body(s);
  CUDA_CHECK(cudaStreamEndCapture(s, &g));
  CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
  CUDA_CHECK(cudaGraphLaunch(ge, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  float best = 1e30f;
  for (int r = 0; r < 5; r++) {
    CUDA_CHECK(cudaEventRecord(a, s));
    CUDA_CHECK(cudaGraphLaunch(ge, s));
    CUDA_CHECK(cudaEventRecord(b, s));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    best = std::min(best, ms);
  }
  cudaGraphExecDestroy(ge);
  cudaGraphDestroy(g);
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return best * 1000.0 / iters;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  constexpr int D = kGlobalHeadDim, NKV = kGlobalKvHeads, H = D / 2;
  const int max_ctx = 65536;
  init_kernels(max_ctx);
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  // profiling hook (Nsight Compute): bench_kv prefill <ctx> <mode> <rows> <stages>  -> 2 launches of that config only
  const bool prof = argc == 6 && std::string(argv[1]) == "prefill";

  // VRAM read peak (512 MB streamed, 40 passes; best of the last runs once the clocks have ramped up)
  double peak_gbs = 0;
  if (!prof) {
    const size_t n = 512ull << 20;
    uint4* buf;
    unsigned* sink;
    CUDA_CHECK(cudaMalloc(&buf, n));
    CUDA_CHECK(cudaMalloc(&sink, 4));
    CUDA_CHECK(cudaMemset(buf, 1, n));
    int sms;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    for (int rep = 0; rep < 3; rep++) {
      const double us = time_graph_us(s, 40, [&](cudaStream_t st) {
        read_peak_kernel<<<sms * 8, 256, 0, st>>>(buf, n / 16, sink);
      });
      peak_gbs = std::max(peak_gbs, n / us / 1e3);
    }
    cudaFree(buf);
    cudaFree(sink);
  }
  if (!prof) std::printf("VRAM read peak: %.0f GB/s\n\n", peak_gbs);

  // caches sized for the largest context; values ~1.06 (0x3c3c) keep the softmax finite
  const size_t rows = size_t(max_ctx) * NKV;
  uint8_t *kc, *vc;
  CUDA_CHECK(cudaMalloc(&kc, rows * D * 2));
  CUDA_CHECK(cudaMalloc(&vc, rows * D * 2));
  CUDA_CHECK(cudaMemset(kc, 0x3c, rows * D * 2));
  CUDA_CHECK(cudaMemset(vc, 0x3c, rows * D * 2));
  std::vector<float> w(D, 1.0f), fr(H, 0.0f), qh(size_t(kPrefillChunk) * kHeads * D, 0.01f);
  for (int i = 0; i < kGlobalRotPairs; i++) fr[i] = static_cast<float>(1.0 / std::pow(double(kGlobalRopeBase), 2.0 * i / D));
  float *dw, *dfr, *q, *out, *work;
  int* dpos;
  CUDA_CHECK(cudaMalloc(&dw, D * 4));
  CUDA_CHECK(cudaMalloc(&dfr, H * 4));
  CUDA_CHECK(cudaMalloc(&q, qh.size() * 4));
  CUDA_CHECK(cudaMalloc(&out, qh.size() * 4));
  CUDA_CHECK(cudaMalloc(&work, attention_workspace_floats(max_ctx) * 4));
  CUDA_CHECK(cudaMalloc(&dpos, 4));
  cudaMemcpy(dw, w.data(), D * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dfr, fr.data(), H * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(q, qh.data(), qh.size() * 4, cudaMemcpyHostToDevice);
  if (argc == 6 && std::string(argv[1]) == "gdecprof") {  // Nsight hook: bench_kv gdecprof <ctx> <mode> <splits> <pf>
    const int pos = std::atoi(argv[2]) - 1;
    cudaMemcpy(dpos, &pos, 4, cudaMemcpyHostToDevice);
    CUDA_CHECK(cudaMemset(vc, 0x31, rows * D * 2));
    set_global_kv_mode(std::atoi(argv[3]));
    set_global_single_pass(true);
    set_global_decode_splits(std::atoi(argv[4]));
    set_global_decode_pf(std::atoi(argv[5]));
    for (int i = 0; i < 2; i++) attention_decode(q, kc, vc, dpos, D, NKV, 0, 0, work, out, s, dw, dfr);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::printf("gdecprof done\n");
    return 0;
  }
  if (argc >= 2 && std::string(argv[1]) == "gdec") {
    set_global_decode_tc(0);  // v1 / v2 sweeps below; "gdec tc" selects the variants itself
    // decode PF sweep: random caches / queries; time and bitwise output vs PF 1 (single-pass kernel, modes 0/1/2)
    std::mt19937 rng(9);
    std::vector<uint16_t> hv(rows * D);
    for (auto& x : hv) x = static_cast<uint16_t>(0x3000 + (rng() & 0x0FFF) + ((rng() & 1) << 15));  // |v| ~0.1..1
    CUDA_CHECK(cudaMemcpy(vc, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    for (auto& x : hv) x = static_cast<uint16_t>(0x3000 + (rng() & 0x0FFF) + ((rng() & 1) << 15));
    CUDA_CHECK(cudaMemcpy(kc, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    std::vector<float> hq(size_t(kHeads) * D), hw(D);
    for (auto& x : hq) x = std::normal_distribution<float>(0, 0.05f)(rng);
    for (auto& x : hw) x = 1.0f + 0.1f * std::normal_distribution<float>(0, 1)(rng);
    CUDA_CHECK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw, hw.data(), D * 4, cudaMemcpyHostToDevice));
    std::printf("decode attention PF sweep (one global layer, random caches; bitwise vs PF 1)\n");
    std::printf("%-7s %-5s %-4s %9s %9s %s\n", "ctx", "mode", "PF", "time us", "GB/s", "bitwise");
    std::vector<float> ref(kHeads * D), got(kHeads * D);
    if (argc >= 3 && std::string(argv[2]) == "tc") {  // bench_kv gdec tc: tensor-core decode backends (mode 2)
      // q at the engine's scale (unit-RMS rows, as after q_norm) so the softmax is not flat
      for (auto& x : hq) x = std::normal_distribution<float>(0, 1.0f)(rng);
      CUDA_CHECK(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
      set_global_kv_mode(2);
      set_global_single_pass(true);
      struct Cfg { const char* name; int v, bt, st; };
      const Cfg cfgs[] = {{"v2 (fp32)", 0, 0, 0},   {"fp32 bt32", 4, 32, 2}, {"qk bt32", 1, 32, 2},
                          {"pv bt32", 2, 32, 2},    {"both bt32", 3, 32, 2}, {"both bt16 st2", 3, 16, 2},
                          {"both bt16 st3", 3, 16, 3}, {"both bt16 st4", 3, 16, 4}, {"qk bt16 st2", 1, 16, 2},
                          {"pv bt16 st2", 2, 16, 2}, {"fp32 bt16 st2", 4, 16, 2}, {"split bt16 st2", 5, 16, 2},
                          {"split2 bt16 st2", 6, 16, 2}, {"split bt16 st3", 5, 16, 3}, {"split2 bt16 st3", 6, 16, 3},
                          {"split2 bt32", 6, 32, 2}};
      const int only = argc >= 4 ? std::atoi(argv[3]) : 0;  // optional single context
      for (int ctx : {4096, 8192, 16384, 32768, 65536}) {
        if (only && ctx != only) continue;
        const int pos = ctx - 1;
        cudaMemcpy(dpos, &pos, 4, cudaMemcpyHostToDevice);
        for (const Cfg& c : cfgs) {
          set_global_decode_tc(c.v, c.bt, c.st);
          attention_decode(q, kc, vc, dpos, D, NKV, 0, 0, work, out, s, dw, dfr);
          CUDA_CHECK(cudaStreamSynchronize(s));
          const bool is_ref = c.v == 0;
          CUDA_CHECK(cudaMemcpy(is_ref ? ref.data() : got.data(), out, kHeads * D * 4, cudaMemcpyDeviceToHost));
          double num = 0, den = 0;
          for (int i = 0; i < kHeads * D && !is_ref; i++) {
            num += (double(got[i]) - ref[i]) * (double(got[i]) - ref[i]);
            den += double(ref[i]) * ref[i];
          }
          const double us = time_graph_us(s, ctx >= 16384 ? 20 : 100, [&](cudaStream_t st) {
            attention_decode(q, kc, vc, dpos, D, NKV, 0, 0, work, out, st, dw, dfr);
          });
          const double mb = D * 2.0 * NKV * ctx / 1e6;
          std::printf("ctx %-6d %-15s %8.1f us %6.1f GB/s  rel vs v2 %.1e\n", ctx, c.name, us, mb / us * 1e3,
                      is_ref ? 0.0 : std::sqrt(num / den));
        }
      }
      set_global_decode_tc(0);
      return 0;
    }
    if (argc >= 3 && std::string(argv[2]) == "v2") {  // bench_kv gdec v2: occupancy-oriented kernel sweep (mode 2)
      struct Cfg { bool v2; int gh, pf, splits; };
      std::vector<Cfg> cfgs = {{false, 4, 1, 32}, {false, 4, 1, 64}};
      for (int gh : {1, 2, 4})
        for (int pf : {1, 2})
          for (int sp : {26, 52, 64}) cfgs.push_back({true, gh, pf, sp});
      for (int mode : {2, 1}) {
        set_global_kv_mode(mode);
        set_global_single_pass(true);
        const double bpp = mode == 2 ? D * 2.0 : (D + 2.0 * kGlobalRotPairs) * 2;
        for (int ctx : {4096, 16384, 65536}) {
          const int pos = ctx - 1;
          cudaMemcpy(dpos, &pos, 4, cudaMemcpyHostToDevice);
          for (const Cfg& c : cfgs) {
            set_global_decode_v2(c.v2, c.gh);
            set_global_decode_pf(c.pf);
            set_global_decode_splits(c.splits);
            attention_decode(q, kc, vc, dpos, D, NKV, 0, 0, work, out, s, dw, dfr);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const bool is_ref = &c == &cfgs[0];
            CUDA_CHECK(cudaMemcpy(is_ref ? ref.data() : got.data(), out, kHeads * D * 4, cudaMemcpyDeviceToHost));
            double num = 0, den = 0;
            for (int i = 0; i < kHeads * D && !is_ref; i++) {
              num = std::max(num, std::fabs(double(got[i]) - ref[i]));
              den = std::max(den, std::fabs(double(ref[i])));
            }
            const double us = time_graph_us(s, ctx >= 16384 ? 20 : 100, [&](cudaStream_t st) {
              attention_decode(q, kc, vc, dpos, D, NKV, 0, 0, work, out, st, dw, dfr);
            });
            const double mb = bpp * NKV * ctx / 1e6;
            std::printf("mode %d ctx %-6d %s heads/warp %d PF %d splits %-4d %8.1f us %6.1f GB/s  max rel vs v1 %.1e\n",
                        mode, ctx, c.v2 ? "v2" : "v1", c.gh, c.pf, c.splits, us, mb / us * 1e3,
                        is_ref ? 0.0 : num / den);
          }
        }
      }
      set_global_decode_v2(false);
      set_global_decode_pf(1);
      set_global_decode_splits(32);
      return 0;
    }
    for (int ctx : {4096, 16384, 32768, 65536}) {
      const int pos = ctx - 1;
      cudaMemcpy(dpos, &pos, 4, cudaMemcpyHostToDevice);
      for (int mode : {2, 1, 0}) {
        set_global_kv_mode(mode);
        set_global_single_pass(true);
        const double bpp = mode == 2 ? D * 2.0 : mode == 1 ? (D + 2.0 * kGlobalRotPairs) * 2 : 2.0 * D * 2;
        for (int splits : {32, 64})
          for (int pf : {1, 2, 4}) {
            set_global_decode_splits(splits);
            set_global_decode_pf(pf);
            attention_decode(q, kc, vc, dpos, D, NKV, 0, 0, work, out, s, dw, dfr);
            CUDA_CHECK(cudaStreamSynchronize(s));
            const bool is_ref = splits == 32 && pf == 1;
            CUDA_CHECK(cudaMemcpy(is_ref ? ref.data() : got.data(), out, kHeads * D * 4, cudaMemcpyDeviceToHost));
            double maxrel = 0;
            bool same = true;
            if (!is_ref) {
              same = std::memcmp(ref.data(), got.data(), kHeads * D * 4) == 0;
              double num = 0, den = 0;
              for (int i = 0; i < kHeads * D; i++) {
                num = std::max(num, std::fabs(double(got[i]) - ref[i]));
                den = std::max(den, std::fabs(double(ref[i])));
              }
              maxrel = num / den;
            }
            const double us = time_graph_us(s, ctx >= 16384 ? 20 : 100, [&](cudaStream_t st) {
              attention_decode(q, kc, vc, dpos, D, NKV, 0, 0, work, out, st, dw, dfr);
            });
            const double mb = bpp * NKV * ctx / 1e6;
            std::printf("%-7d %-5d splits %-4d PF %-2d %9.1f us %7.1f GB/s  %s", ctx, mode, splits, pf, us,
                        mb / us * 1e3, is_ref ? "(reference)" : same ? "identical" : "differs");
            if (!is_ref && !same) std::printf(" (max rel %.1e)", maxrel);
            std::printf("\n");
          }
      }
    }
    set_global_decode_pf(1);
    set_global_decode_splits(32);
    return 0;
  }
  if (prof) {
    const int ctx = std::atoi(argv[2]), p0 = ctx - kPrefillChunk;
    set_global_kv_mode(std::atoi(argv[3]));
    set_global_prefill_rows(std::atoi(argv[4]));
    set_global_prefill_stages(std::atoi(argv[5]));
    cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice);
    for (int i = 0; i < 2; i++) attention_prefill(q, kc, vc, dpos, kPrefillChunk, D, NKV, 0, 0, out, s, dw, dfr);
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::printf("prefill ctx %d mode %s rows %s stages %s: done\n", ctx, argv[3], argv[4], argv[5]);
    return 0;
  }

  struct Variant { const char* name; int mode; bool single; double bytes_per_pos; };
  const Variant vars[] = {{"K+V  two-pass ", 0, false, 2.0 * D * 2}, {"K+V  one-pass ", 0, true, 2.0 * D * 2},
                          {"V+Krot one-pass", 1, true, (D + 2.0 * kGlobalRotPairs) * 2},
                          {"V only one-pass", 2, true, 1.0 * D * 2}};
  std::printf("decode attention, one global layer (2 kv heads x 8 query heads x 512 dims)\n");
  std::printf("%-7s %-16s %9s %10s %9s %7s\n", "ctx", "variant", "time us", "MB read", "GB/s", "% peak");
  for (int ctx : {128, 1024, 4096, 8192, 16384, 32768, 65536}) {
    const int pos = ctx - 1;
    cudaMemcpy(dpos, &pos, 4, cudaMemcpyHostToDevice);
    for (const auto& v : vars) {
      set_global_kv_mode(v.mode);
      set_global_single_pass(v.single);
      const double us = time_graph_us(s, ctx >= 16384 ? 20 : 100, [&](cudaStream_t st) {
        attention_decode(q, kc, vc, dpos, D, NKV, 0, 0, work, out, st, dw, dfr);
      });
      const double mb = v.bytes_per_pos * NKV * ctx / 1e6;
      std::printf("%-7d %-16s %9.1f %10.2f %9.1f %6.0f%%\n", ctx, v.name, us, mb, mb / us * 1e3,
                  100.0 * mb / us * 1e3 / peak_gbs);
    }
  }
  std::printf("\nprefill attention, one global layer: 256 new tokens ending at ctx (tensor cores), per query tile\n");
  std::printf("(plain kernel with duplicated / shared S; pipelined kernel (Q in registers, cp.async K/V) with 2 / 3 / 4 "
              "stages, fewer where shared memory is short)\n");
  std::printf("%-7s %-16s %5s %9s %9s %9s %9s %9s %9s\n", "ctx", "variant", "rows", "dup S ms", "shared", "pipe2",
              "pipe3", "pipe4", "TFLOPS");
  for (int ctx : {1024, 4096, 16384, 65536}) {
    const int p0 = ctx - kPrefillChunk;
    cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice);
    for (const auto& v : vars) {
      if (v.single && v.mode == 0) continue;  // prefill has one kernel per mode
      set_global_kv_mode(v.mode);
      for (int rows : {32, 48, 64}) {
        set_global_prefill_rows(rows);
        // causal: query t sees p0 + t + 1 keys; QK^T and PV: 2 * 2 * D flops per (query head, key)
        const double pairs = double(kPrefillChunk) * p0 + double(kPrefillChunk) * (kPrefillChunk + 1) / 2;
        struct Cfg { int xs, st; } cfg[] = {{0, 0}, {1, 0}, {1, 2}, {1, 3}, {1, 4}};
        double us[5], best = 1e30;
        for (int c = 0; c < 5; c++) {
          set_global_prefill_share_s(cfg[c].xs);
          set_global_prefill_stages(cfg[c].st);
          us[c] = time_graph_us(s, 3, [&](cudaStream_t st) {
            attention_prefill(q, kc, vc, dpos, kPrefillChunk, D, NKV, 0, 0, out, st, dw, dfr);
          });
          best = std::min(best, us[c]);
        }
        std::printf("%-7d %-16s %5d %9.3f %9.3f %9.3f %9.3f %9.3f %9.1f\n", ctx, v.name, rows, us[0] / 1e3,
                    us[1] / 1e3, us[2] / 1e3, us[3] / 1e3, us[4] / 1e3, pairs * kHeads * 4.0 * D / best / 1e6);
      }
    }
  }
  set_global_prefill_share_s(true);
  set_global_prefill_stages(3);

  // local (sliding-window) layer: 8 kv heads x 256 dims, ring of kLocalRing slots, 256-token chunk with a full window
  {
    constexpr int LD = kLocalHeadDim, LKV = kLocalKvHeads;
    uint8_t *lk, *lv;
    float *lq, *lo;
    const size_t lrows = size_t(kLocalRing) * LKV;
    CUDA_CHECK(cudaMalloc(&lk, lrows * LD * 2));
    CUDA_CHECK(cudaMalloc(&lv, lrows * LD * 2));
    CUDA_CHECK(cudaMemset(lk, 0x3c, lrows * LD * 2));
    CUDA_CHECK(cudaMemset(lv, 0x3c, lrows * LD * 2));
    CUDA_CHECK(cudaMalloc(&lq, size_t(kPrefillChunk) * kHeads * LD * 4));
    CUDA_CHECK(cudaMalloc(&lo, size_t(kPrefillChunk) * kHeads * LD * 4));
    CUDA_CHECK(cudaMemset(lq, 0, size_t(kPrefillChunk) * kHeads * LD * 4));
    const int p0 = 4096;
    cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice);
    std::printf("\nprefill attention, one local layer (window %d): 256 new tokens at position %d\n", kWindow, p0);
    struct LV { int st, rows, bk; const char* name; } lvars[] = {{0, 64, 32, "plain tensor-core"},
                                                                 {2, 64, 16, "pipe 64 rows, 2 st, bk16"},
                                                                 {3, 64, 16, "pipe 64 rows, 3 st, bk16"},
                                                                 {2, 64, 32, "pipe 64 rows, 2 st, bk32"},
                                                                 {3, 64, 32, "pipe 64 rows, 3 st, bk32"},
                                                                 {2, 32, 32, "pipe 32 rows, 2 st, bk32"}};
    for (const auto& v : lvars) {
      set_local_prefill_pipe(v.st);
      set_local_prefill_rows(v.rows);
      set_local_prefill_bk(v.bk);
      const double us = time_graph_us(s, 20, [&](cudaStream_t sx) {
        attention_prefill(lq, lk, lv, dpos, kPrefillChunk, LD, LKV, kWindow, kLocalRing, lo, sx);
      });
      const double pairs = double(kPrefillChunk) * kWindow;  // ~every query sees a full window
      std::printf("  %-26s %8.1f us  %5.1f TFLOPS\n", v.name, us, pairs * kHeads * 4.0 * LD / us / 1e6);
    }
    set_local_prefill_pipe(2);
    set_local_prefill_rows(64);
    set_local_prefill_bk(32);
    cudaFree(lk); cudaFree(lv); cudaFree(lq); cudaFree(lo);
  }
  set_global_kv_mode(0);
  return 0;
}
