// attention_decode and attention_prefill vs a double-precision CPU reference, for local (ring buffer) and global
// layers at positions that exercise empty slices, window wrap-around, ring reuse and the full context.
// Each case's data and reference are built once (reference threaded over (token, head)); every kernel variant of
// that case (global layers: query tile, shared S, pipeline stages) is then checked against it.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/models/gemma4_26b/config.h"
#include "engine/models/gemma4_26b/kernels.h"

using namespace g4;

// Reference attention in double precision for T queries at positions p0..p0+T-1, q [T][kHeads][D].
// key(p, kvh) / val(p, kvh): pointers to the D values of position p; first(qp): first visible position.
// Threaded over (token, head); P V accumulates position by position (contiguous rows).
template <class KF, class VF, class FF>
static std::vector<double> ref_attention(const float* q, int T, int p0, int D, int n_kv, KF key, VF val, FF first) {
  const int G = kHeads / n_kv, n = T * kHeads;
  std::vector<double> out(static_cast<size_t>(n) * D);
  std::atomic<int> next{0};
  auto work = [&] {
    std::vector<double> sc, o(D);
    for (int i; (i = next++) < n;) {
      const int t = i / kHeads, kvh = (i % kHeads) / G, qp = p0 + t, f = first(qp);
      const float* qv = q + static_cast<size_t>(i) * D;
      sc.resize(qp - f + 1);
      double m = -1e300;
      for (int p = f; p <= qp; p++) {
        const auto* k = key(p, kvh);
        double s = 0;
        for (int d = 0; d < D; d++) s += double(qv[d]) * k[d];
        sc[p - f] = s;
        m = std::max(m, s);
      }
      double l = 0;
      for (auto& s : sc) l += (s = std::exp(s - m));
      std::fill(o.begin(), o.end(), 0.0);
      for (int p = f; p <= qp; p++) {
        const auto* v = val(p, kvh);
        const double w = sc[p - f];
        for (int d = 0; d < D; d++) o[d] += w * v[d];
      }
      for (int d = 0; d < D; d++) out[static_cast<size_t>(i) * D + d] = o[d] / l;
    }
  };
  const int nt = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
  std::vector<std::thread> th;
  for (int i = 0; i < nt; i++) th.emplace_back(work);
  for (auto& t : th) t.join();
  return out;
}

static double rel_err(const std::vector<float>& got, const std::vector<double>& ref) {
  double err = 0, nrm = 0;
  for (size_t i = 0; i < ref.size(); i++) {
    err += (got[i] - ref[i]) * (got[i] - ref[i]);
    nrm += ref[i] * ref[i];
  }
  return std::sqrt(err / (nrm + 1e-30));
}

// Fills a cache whose slots hold positions (p0+T-slots, p0+T] for a ring (or 0..p0+T for linear), runs either
// decode (T == 1, query at position p0) or prefill (T queries at p0..p0+T-1), and compares with a CPU reference.
static double run_case(int D, int n_kv, bool local, int p0, int T, int max_ctx, bool prefill) {
  const int window = local ? kWindow : 0, ring = local ? kLocalRing : 0;
  const int slots = local ? kLocalRing : max_ctx;
  std::mt19937 rng(p0 * 31 + D + T);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> q(static_cast<size_t>(T) * kHeads * D), kc(size_t(slots) * n_kv * D), vc(kc.size());
  // encode the cache in the current format (fp16 or fp8 + row scale) and use the decoded values in the reference
  for (auto& v : q) v = nd(rng) * 0.3f;
  for (auto& v : kc) v = nd(rng) * 0.3f;
  for (auto& v : vc) v = nd(rng);
  const size_t rows = size_t(slots) * n_kv, rb = kv_row_bytes(D);
  std::vector<uint8_t> kh(rows * rb), vh(rows * rb);
  kv_encode_host(kc.data(), rows, D, kh.data());
  kv_encode_host(vc.data(), rows, D, vh.data());
  kv_decode_host(kh.data(), rows, D, kc.data());
  kv_decode_host(vh.data(), rows, D, vc.data());
  float *dq, *dout, *work;
  uint8_t *dk, *dv;
  int* dpos;
  CUDA_CHECK(cudaMalloc(&dq, q.size() * 4));
  CUDA_CHECK(cudaMalloc(&dk, kh.size()));
  CUDA_CHECK(cudaMalloc(&dv, vh.size()));
  CUDA_CHECK(cudaMalloc(&dout, q.size() * 4));
  CUDA_CHECK(cudaMalloc(&work, attention_workspace_floats(max_ctx) * 4));
  CUDA_CHECK(cudaMalloc(&dpos, 4));
  cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(dk, kh.data(), kh.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dv, vh.data(), vh.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice);
  if (prefill)
    attention_prefill(dq, dk, dv, dpos, T, D, n_kv, window, ring, dout, nullptr);
  else
    attention_decode(dq, dk, dv, dpos, D, n_kv, window, ring, work, dout, nullptr);
  std::vector<float> out(q.size());
  CUDA_CHECK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
  for (void* p : {static_cast<void*>(dq), static_cast<void*>(dk), static_cast<void*>(dv), static_cast<void*>(dout),
                  static_cast<void*>(work), static_cast<void*>(dpos)})
    cudaFree(p);

  auto slot_row = [&](const std::vector<float>& c, int p, int kvh) {
    const int slot = local ? p % ring : p;
    return c.data() + (size_t(slot) * n_kv + kvh) * D;
  };
  const auto ref = ref_attention(
      q.data(), T, p0, D, n_kv, [&](int p, int h) { return slot_row(kc, p, h); },
      [&](int p, int h) { return slot_row(vc, p, h); },
      [&](int qp) { return local ? std::max(0, qp - kWindow + 1) : 0; });
  return rel_err(out, ref);
}

// Global layer with the real K = V structure: V = r, K = rope(r * w, p) on the first kGlobalRotPairs pairs. Caches are
// written in the layout of the given global KV mode; the reference uses exactly the values the kernels can see
// (fp16 V; mode 0: fp16 K; mode 1: fp16(V)*w + fp16 rotated K; mode 2: rope(fp16(V)*w) in double precision).
// Built once per (mode, p0, T): run() launches the current kernel configuration and compares with the reference.
class GlobalKvCase {
 public:
  static constexpr int D = kGlobalHeadDim, NKV = kGlobalKvHeads, H = D / 2, R = kGlobalRotPairs;
  GlobalKvCase(int mode, int p0, int T, int max_ctx) : mode_(mode), p0_(p0), T_(T), max_ctx_(max_ctx) {
    set_global_kv_mode(mode);
    const int slots = p0 + T;
    std::mt19937 rng(p0 * 17 + T + 3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> uw(0.3f, 1.3f);
    std::vector<float> w(D), ifreq(H, 0.0f);
    q_.resize(static_cast<size_t>(T) * kHeads * D);
    for (auto& v : q_) v = nd(rng) * 0.3f;
    for (auto& v : w) v = uw(rng);
    for (int i = 0; i < R; i++) ifreq[i] = static_cast<float>(1.0 / std::pow(double(kGlobalRopeBase), 2.0 * i / D));
    const size_t rows = size_t(slots) * NKV;  // only the visible positions are allocated / filled
    std::vector<__half> vh(rows * D), kh(rows * D, __float2half(0.0f));
    std::vector<double> kref(rows * D), vref(rows * D);
    for (int p = 0; p < slots; p++)
      for (int h = 0; h < NKV; h++) {
        const size_t row = size_t(p) * NKV + h;
        float r[D];
        for (int d = 0; d < D; d++) r[d] = nd(rng) * 0.5f;
        float k[D];  // what qkv_norm_rope stores for K: rope(r * w) in fp32
        for (int d = 0; d < D; d++) k[d] = r[d] * w[d];
        for (int i = 0; i < H; i++) {
          const float ang = static_cast<float>(p) * ifreq[i];
          const float sn = std::sin(ang), cs = std::cos(ang);
          const float a = k[i], b = k[i + H];
          k[i] = a * cs - b * sn;
          k[i + H] = b * cs + a * sn;
        }
        for (int d = 0; d < D; d++) {
          vh[row * D + d] = __float2half_rn(r[d]);
          vref[row * D + d] = __half2float(vh[row * D + d]);
        }
        for (int d = 0; d < D; d++) {
          const bool rot = d < R || (d >= H && d < H + R);
          const __half ks = __float2half_rn(k[d]);
          if (mode == 0) {
            kh[row * D + d] = ks;
            kref[row * D + d] = __half2float(ks);
          } else if (!rot) {
            kref[row * D + d] = vref[row * D + d] * w[d];
          } else if (mode == 1) {
            kh[row * 2 * R + (d < R ? d : R + d - H)] = ks;  // packed rotated K
            kref[row * D + d] = __half2float(ks);
          }
        }
        if (mode == 2)
          for (int i = 0; i < R; i++) {
            const double ang = static_cast<float>(static_cast<float>(p) * ifreq[i]);
            const double x = vref[row * D + i] * w[i], y = vref[row * D + i + H] * w[i + H];
            kref[row * D + i] = x * std::cos(ang) - y * std::sin(ang);
            kref[row * D + i + H] = y * std::cos(ang) + x * std::sin(ang);
          }
      }
    CUDA_CHECK(cudaMalloc(&dq_, q_.size() * 4));
    CUDA_CHECK(cudaMalloc(&dv_, vh.size() * 2));
    if (mode != 2) CUDA_CHECK(cudaMalloc(&dk_, rows * global_k_row_bytes()));
    CUDA_CHECK(cudaMalloc(&dout_, q_.size() * 4));
    CUDA_CHECK(cudaMalloc(&work_, attention_workspace_floats(max_ctx) * 4));
    CUDA_CHECK(cudaMalloc(&dpos_, 4));
    CUDA_CHECK(cudaMalloc(&dw_, D * 4));
    CUDA_CHECK(cudaMalloc(&dfreq_, H * 4));
    cudaMemcpy(dq_, q_.data(), q_.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv_, vh.data(), vh.size() * 2, cudaMemcpyHostToDevice);
    if (dk_) cudaMemcpy(dk_, kh.data(), rows * global_k_row_bytes(), cudaMemcpyHostToDevice);
    cudaMemcpy(dpos_, &p0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_, w.data(), D * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dfreq_, ifreq.data(), H * 4, cudaMemcpyHostToDevice);
    ref_ = ref_attention(
        q_.data(), T, p0, D, NKV, [&](int p, int h) { return kref.data() + (size_t(p) * NKV + h) * D; },
        [&](int p, int h) { return vref.data() + (size_t(p) * NKV + h) * D; }, [](int) { return 0; });
  }
  ~GlobalKvCase() {
    for (void* p : {static_cast<void*>(dq_), static_cast<void*>(dk_), static_cast<void*>(dv_), static_cast<void*>(dout_),
                    static_cast<void*>(work_), static_cast<void*>(dpos_), static_cast<void*>(dw_),
                    static_cast<void*>(dfreq_)})
      cudaFree(p);
    set_global_kv_mode(0);
  }
  double run(bool prefill) {
    set_global_kv_mode(mode_);
    CUDA_CHECK(cudaMemset(dout_, 0xff, q_.size() * 4));  // NaN: a variant that skips outputs cannot pass
    if (prefill)
      attention_prefill(dq_, dk_, dv_, dpos_, T_, D, NKV, 0, 0, dout_, nullptr, dw_, dfreq_);
    else
      attention_decode(dq_, dk_, dv_, dpos_, D, NKV, 0, 0, work_, dout_, nullptr, dw_, dfreq_);
    std::vector<float> out(q_.size());
    CUDA_CHECK(cudaMemcpy(out.data(), dout_, out.size() * 4, cudaMemcpyDeviceToHost));
    return rel_err(out, ref_);
  }

 private:
  int mode_, p0_, T_, max_ctx_;
  std::vector<float> q_;
  std::vector<double> ref_;
  float *dq_ = nullptr, *dout_ = nullptr, *work_ = nullptr, *dw_ = nullptr, *dfreq_ = nullptr;
  uint8_t *dk_ = nullptr, *dv_ = nullptr;
  int* dpos_ = nullptr;
};

int main() {
  const auto t_start = std::chrono::steady_clock::now();
  const int max_ctx = 8192;
  init_kernels(max_ctx);
  bool ok = true;
  // prefill runs on the tensor cores by default (fp16 Q and P): ~1e-3 relative; G4_ATTN_TC=0 selects the fp32 path
  const char* tc_env = std::getenv("G4_ATTN_TC");
  const double prefill_tol = (tc_env && *tc_env == '0') ? 1e-4 : 5e-3;
  std::printf("prefill path: %s (tolerance %.0e)\n", prefill_tol < 1e-3 ? "CUDA cores fp32" : "tensor cores fp16",
              prefill_tol);
  auto report = [&](const char* what, int p0, int T, double e) {
    const bool pass = e < (what[0] == 'p' ? prefill_tol : 1e-4);  // NaN fails
    std::printf("%-16s p0=%5d T=%4d  rel err %.2e%s\n", what, p0, T, e, pass ? "" : "  <-- FAIL");
    ok &= pass;
  };
  for (bool f8 : {false, true}) {
    set_kv_fp8(f8);
    std::printf("== KV cache %s\n", f8 ? "fp8 e4m3 + row scale" : "fp16");
    for (int pos : {0, 1, 7, 31, 100, 1023, 1024, 1025, 2047, 3000})
      report("decode local", pos, 1, run_case(kLocalHeadDim, kLocalKvHeads, true, pos, 1, max_ctx, false));
    for (int pos : {0, 1, 31, 100, 1000, 4095, 8191})
      report("decode global", pos, 1, run_case(kGlobalHeadDim, kGlobalKvHeads, false, pos, 1, max_ctx, false));
    struct C { int p0, T; } pc[] = {{0, 1}, {0, 25}, {0, 256}, {100, 37}, {1000, 256}, {2900, 200}};
    // local prefill: plain kernel and (fp16 cache) the pipelined kernel with 2 / 3 stages
    // the 64-row, 32-key pipelined kernel must reproduce the plain kernel (64 rows, 32 keys) bit for bit: same data ->
    // exactly the same error (other query tiles start their sliding-window key tiles elsewhere)
    std::vector<double> plain_err;
    for (int st : {0, 2, 3})
      for (int rows : {32, 64})
        for (int bk : {16, 32}) {
          if (!st && (rows != 64 || bk != 32)) continue;
          if (f8 && st) continue;
          set_local_prefill_pipe(st);
          set_local_prefill_rows(rows);
          set_local_prefill_bk(bk);
          char what[48];
          std::snprintf(what, sizeof(what), "prefill local st%d r%d bk%d", st, rows, bk);
          for (size_t ci = 0; ci < sizeof(pc) / sizeof(pc[0]); ci++) {
            const auto c = pc[ci];
            const double e = run_case(kLocalHeadDim, kLocalKvHeads, true, c.p0, c.T, max_ctx, true);
            report(what, c.p0, c.T, e);
            if (!st) plain_err.push_back(e);
            else if (bk == 32 && rows == 64 && e != plain_err[ci]) {
              std::printf("   ^ not bitwise identical to the plain kernel  <-- FAIL\n");
              ok = false;
            }
          }
        }
    set_local_prefill_pipe(2);
    set_local_prefill_rows(64);
    set_local_prefill_bk(32);
    for (auto c : pc)
      report("prefill global", c.p0, c.T, run_case(kGlobalHeadDim, kGlobalKvHeads, false, c.p0, c.T, max_ctx, true));
  }
  set_kv_fp8(false);
  // global layers with the real K = V structure, every cache layout (context up to 64K for decode)
  const int big_ctx = 65536 + 256;
  init_kernels(big_ctx);
  for (int mode : {0, 1, 2}) {
    std::printf("== global KV mode %d (%s)\n", mode,
                mode == 0 ? "K + V" : mode == 1 ? "V + rotated K" : "V only, rotated K rebuilt");
    for (int pos : {0, 1, 100, 4095, 16383, 65535}) {
      GlobalKvCase c(mode, pos, 1, big_ctx);
      set_global_decode_tc(0);  // mode 2: v2 (the TC variants follow)
      report("decode global", pos, 1, c.run(false));
      if (mode != 2) continue;
      // experimental tensor-core decode backends (V-only cache): fp32-only control at the fp32 tolerance, fp16
      // tensor-core variants at the prefill tolerance; error printed for the record
      struct T { const char* name; int v, bt, st; } tv[] = {{"decode gtc fp32", 4, 32, 2}, {"decode gtc qk", 1, 32, 2},
                                                            {"decode gtc pv", 2, 32, 2},   {"decode gtc both", 3, 32, 2},
                                                            {"decode gtc both16", 3, 16, 3}, {"decode gtc split", 5, 16, 2},
                                                            {"decode gtc split2", 6, 16, 2}, {"decode gtc split2b", 6, 32, 2}};
      for (auto t : tv) {
        set_global_decode_tc(t.v, t.bt, t.st);
        const double e = c.run(false);
        const bool pass = e < (t.v == 4 || t.v == 6 ? 1e-4 : 5e-3);
        std::printf("%-16s p0=%5d T=%4d  rel err %.2e%s\n", t.name, pos, 1, e, pass ? "" : "  <-- FAIL");
        ok &= pass;
      }
      set_global_decode_tc(0);
    }
    // prefill variants: query tile x (shared S, pipeline stages) = plain kernel without / with shared S, pipelined
    // kernel with 2 / 3 / 4 stages
    struct C { int p0, T; } gc[] = {{0, 25}, {1000, 256}, {8000, 64}};
    struct V { int xs, st; } gv[] = {{0, 0}, {1, 0}, {1, 2}, {1, 3}, {1, 4}};
    for (auto cs : gc) {
      GlobalKvCase c(mode, cs.p0, cs.T, big_ctx);
      for (int rows : {32, 48, 64})
        for (auto v : gv) {
          set_global_prefill_rows(rows);
          set_global_prefill_share_s(v.xs);
          set_global_prefill_stages(v.st);
          char what[64];
          std::snprintf(what, sizeof(what), "prefill global r%d %s st%d", rows, v.xs ? "xs" : "--", v.st);
          report(what, cs.p0, cs.T, c.run(true));
        }
    }
    set_global_prefill_rows(kGlobalPrefillRows);
    set_global_prefill_share_s(true);
    set_global_prefill_stages(3);
  }
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::printf("(%.0f s)\n", secs);
  std::printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}
