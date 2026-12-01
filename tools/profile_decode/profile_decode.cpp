// profile_decode: where a decode token's time goes (graph path, production settings).
//
//   profile_decode [--prompt TEXT] [--tokens N] [--sample K] [--continuation FILE] [--record FILE] [--trace FILE]
//                  [--csv FILE] [--ctx N] [--adaptive N] [--adaptive-uploads U] [--adaptive-burst B]
//                  [--adaptive-margin M] [--adaptive-idle 0|1] [--model-dir D]
//
// Sampled profiling: every K-th token (default 8; 0 = never) runs a second copy of the decode graph with a GPU
// timestamp kernel (%globaltimer) between every stage of every layer; all other tokens run the production graph, so
// one process yields uninstrumented timings (median / P95 inter-token latency, CPU expert phases) and the per-stage
// breakdown, and the instrumentation overhead is measured in the same process (marked vs plain tokens). The host
// records when it sees each router publish, its CPU expert compute and when it raises the flag back. GPU and host
// clocks are aligned from the handoffs in both directions (NTP-style: offset error = half the latency asymmetry, a
// few us). Every layer's post-publish segment (GPU: dense MLP + resident experts -> wait for the CPU; CPU: see
// publish -> experts -> raise flag) is attributed to whichever side ended it later, so the critical-path table sums
// exactly to the marked tokens' period; the other side's work is listed as overlapped (hidden). Marker cost (one tiny
// kernel per interval) is measured in place (an empty interval) and subtracted from the GPU stage times.
//
// --continuation FILE: teacher-forced decode (whitespace-separated token ids: the input of step i is id i, whatever
// the model predicts), so different configurations process identical tokens. --record FILE writes the decode inputs
// the model chose itself (a continuation for later runs). --trace FILE: routing trace (G4_TRACE_ROUTING format).
// The last line of stdout is a JSON summary for scripts.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "engine/core/timer.h"
#include "engine/models/gemma4_26b/model.h"
#include "engine/models/gemma4_26b/tokenizer.h"

using namespace g4;
using DP = DecodeProfile;

struct TokenRec {
  DecodeProfile p;
  std::vector<unsigned long long> g;  // GPU marks (marked tokens only)
  int pos = 0;
  long long next_launch = 0;  // launch of the following token (period end)
  double quant = 0, gate_up = 0, act = 0, down = 0;  // CPU expert phases of this token (ms)
  double period_ms() const { return (next_launch - p.launch) / 1e6; }
};

static double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}
static double pct(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1) + 0.5))];
}

int main(int argc, char** argv) {
  std::string dir = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine";
  std::string prompt =
      "Write a detailed technical article of at least 1500 words explaining how CPU caches, virtual memory and TLBs "
      "interact. Use sections with headings, concrete examples and numbers.";
  std::string csv, cont_path, record_path, trace_path;
  int n_tokens = 512, sample = 8;
  ModelOptions opt;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--prompt") prompt = next();
    else if (a == "--tokens") n_tokens = std::atoi(next().c_str());
    else if (a == "--sample") sample = std::atoi(next().c_str());
    else if (a == "--continuation") cont_path = next();
    else if (a == "--record") record_path = next();
    else if (a == "--trace") trace_path = next();
    else if (a == "--csv") csv = next();
    else if (a == "--ctx") opt.max_ctx = std::atoi(next().c_str());
    else if (a == "--adaptive") opt.adaptive_experts = std::atoi(next().c_str());
    else if (a == "--adaptive-uploads") opt.adaptive_uploads = std::atoi(next().c_str());
    else if (a == "--adaptive-burst") opt.adaptive_burst = std::atoi(next().c_str());
    else if (a == "--adaptive-margin") opt.adaptive_margin = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--adaptive-idle") opt.adaptive_idle = std::atoi(next().c_str()) != 0;
    else if (a == "--model-dir") dir = next();
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }
  constexpr int kWarm = 4;  // warm-up tokens: graph captures, first uploads
  std::vector<int> cont;
  if (!cont_path.empty()) {
    std::ifstream in(cont_path);
    for (int x; in >> x;) cont.push_back(x);
    n_tokens = std::min<int>(n_tokens, static_cast<int>(cont.size()) - kWarm - 1);
  }
  if (!trace_path.empty()) setenv("G4_TRACE_ROUTING", trace_path.c_str(), 1);  // read at the first decode step
  Tokenizer tok(dir + "/tokenizer.bin");
  opt.weights_dir = dir;
  Model model(opt);
  const auto ids = tok.encode(Tokenizer::chat_prompt(prompt));
  int next = model.prefill(ids.data(), static_cast<int>(ids.size()), 0);
  int pos = static_cast<int>(ids.size());
  model.set_decode_profile(true, sample);

  std::vector<TokenRec> all;
  std::vector<int> inputs;
  std::string text, pending;
  const int n_steps = n_tokens + kWarm + 1;
  for (int i = 0; i < n_steps && pos < model.max_ctx(); i++) {
    const int cur = cont.empty() ? next : cont[i];
    // launch-ahead: the next input is known (teacher forcing) or the greedy token (a stop token is skipped on the
    // device; the next step then launches normally)
    const int ahead = i + 1 >= n_steps ? Model::kAheadNone : cont.empty() ? Model::kAheadArgmax : cont[i + 1];
    inputs.push_back(cur);
    if (i >= kWarm) text += tok.decode_piece(cur, pending);
    const auto P0 = engine::cpu::g_moe_batch_profile;
    next = model.step(cur, pos, nullptr, ahead);  // end of turn is ignored: the profile wants a fixed token count
    const auto& P1 = engine::cpu::g_moe_batch_profile;
    if (!all.empty()) all.back().next_launch = model.decode_profile().launch;
    TokenRec r;
    r.p = model.decode_profile();
    r.pos = pos++;
    r.quant = P1.quant - P0.quant;
    r.gate_up = P1.gate_up - P0.gate_up;
    r.act = P1.act - P0.act;
    r.down = P1.down - P0.down;
    if (r.p.marked) r.g.assign(r.p.gpu, r.p.gpu + DP::kSlots);
    all.push_back(std::move(r));
  }
  all.pop_back();  // the last token has no following launch
  all.erase(all.begin(), all.begin() + kWarm);
  if (!record_path.empty()) {
    std::ofstream f(record_path);
    for (int x : inputs) f << x << ' ';
    f << next << '\n';
  }
  std::vector<TokenRec> plain, rec;
  for (auto& r : all) (r.p.marked ? rec : plain).push_back(r);
  std::fprintf(stderr, "decoded %zu tokens (positions %d..%d): %zu plain, %zu with stage markers\n", all.size(),
               all.front().pos, all.back().pos, plain.size(), rec.size());

  // ---- uninstrumented view (plain tokens) ----
  auto summarize = [](const std::vector<TokenRec>& v, double& n_cpu, double& cpu_ms) {
    n_cpu = cpu_ms = 0;
    for (const auto& r : v)
      for (int l = 0; l < kLayers; l++) {
        n_cpu += r.p.layer[l].n_cpu;
        cpu_ms += (r.p.layer[l].cpu1 - r.p.layer[l].cpu0) / 1e6;
      }
  };
  std::vector<double> per, per_m;
  for (const auto& r : plain) per.push_back(r.period_ms());
  for (const auto& r : rec) per_m.push_back(r.period_ms());
  auto mean = [](const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / v.size();
  };
  const double P = static_cast<double>(plain.size());
  double n_cpu = 0, cpu_ms = 0, q = 0, gu = 0, ac = 0, dn = 0, uploads = 0, up_ms = 0, apply = 0, endtok = 0;
  int up_n = 0;
  summarize(plain, n_cpu, cpu_ms);
  for (const auto& r : plain) {
    q += r.quant;
    gu += r.gate_up;
    ac += r.act;
    dn += r.down;
    uploads += r.p.uploads;
    apply += (r.p.apply1 - r.p.apply0) / 1e6;
    endtok += (r.p.end1 - r.p.end0) / 1e6;
    if (r.p.upload_ms >= 0) {
      up_ms += r.p.upload_ms;
      up_n++;
    }
  }
  const double tp_plain = mean(per), e = std::max(1.0, n_cpu);
  std::printf("\n== uninstrumented decode (%zu plain tokens, positions %d..%d)\n", plain.size(), all.front().pos,
              all.back().pos);
  std::printf("inter-token latency: mean %.3f ms (%.1f tok/s), median %.3f, P95 %.3f, P99 %.3f, max %.3f ms\n",
              tp_plain, 1000 / tp_plain, median(per), pct(per, 0.95), pct(per, 0.99), pct(per, 1.0));
  std::printf("marked tokens (stage markers): mean %.3f ms -> instrumentation overhead %.3f ms/token (%.1f%%)\n",
              mean(per_m), mean(per_m) - tp_plain, 100 * (mean(per_m) - tp_plain) / tp_plain);
  std::printf("CPU experts: %.3f per layer (GPU hit rate %.1f%%), %.3f ms/token = %.1f us per expert = %.1f GB/s\n",
              n_cpu / P / kLayers, 100.0 * (1 - n_cpu / P / kLayers / kTopK), cpu_ms / P, 1000 * cpu_ms / e,
              n_cpu * kExpertBytes / (cpu_ms / 1e3) / 1e9);
  const double gu_bytes = double(kDnQs - kGuQs), dn_bytes = double(kExpertBytes - kDnQs);
  std::printf("CPU expert phases per expert (us): quantize input %.1f | gate/up %.1f (%.1f GB/s) | activation %.1f | "
              "down %.1f (%.1f GB/s)\n",
              1000 * q / e, 1000 * gu / e, gu_bytes / (gu / e * 1e6), 1000 * ac / e, 1000 * dn / e,
              dn_bytes / (dn / e * 1e6));
  {  // fill dynamics (all tokens): CPU experts per layer and latency by decode-token window
    const int edges[] = {0, 64, 128, 256, 1 << 30};
    std::printf("by decode token:");
    for (int w = 0; w < 4; w++) {
      double c = 0, per_sum = 0;
      int nt = 0;
      for (size_t i = 0; i < all.size(); i++) {
        const int idx = static_cast<int>(i) + kWarm;
        if (idx < edges[w] || idx >= edges[w + 1]) continue;
        for (int l = 0; l < kLayers; l++) c += all[i].p.layer[l].n_cpu;
        per_sum += all[i].period_ms();
        nt++;
      }
      if (nt) std::printf("  [%d,%s) CPU/layer %.3f, %.2f ms", edges[w], w == 3 ? "end" : std::to_string(edges[w + 1]).c_str(),
                          c / nt / kLayers, per_sum / nt);
    }
    std::printf("\n");
  }
  std::printf("adaptive cache: %.2f uploads/token (%.1f MB/token), upload copy %.3f ms per batch; host between "
              "tokens: adapt_apply %.3f ms, adapt_end_token %.3f ms\n",
              uploads / P, uploads / P * kExpertStride / 1e6, up_n ? up_ms / up_n : 0.0, apply / P, endtok / P);
  // JSON summary (last line of stdout), plain-token values
  auto json = [&, n_cpu, cpu_ms]() {
    std::printf("{\"tokens\":%zu,\"mean_ms\":%.4f,\"median_ms\":%.4f,\"p95_ms\":%.4f,\"p99_ms\":%.4f,"
                "\"cpu_per_layer\":%.4f,\"cpu_us_per_expert\":%.2f,\"cpu_gbs\":%.2f,\"uploads_per_token\":%.3f,"
                "\"marked_mean_ms\":%.4f}\n",
                plain.size(), tp_plain, median(per), pct(per, 0.95), pct(per, 0.99), n_cpu / P / kLayers,
                1000 * cpu_ms / e, n_cpu * kExpertBytes / (cpu_ms / 1e3) / 1e9, uploads / P, mean(per_m));
  };
  if (rec.empty()) {
    std::printf("\nreply (first 160 chars): %.160s\n", text.c_str());
    json();
    return 0;
  }
  // ---- stage breakdown from the marked tokens ----
  const int T = static_cast<int>(rec.size());
  const double tp = mean(per_m);
  summarize(rec, n_cpu, cpu_ms);
  std::printf("\n== stage breakdown from %d marked tokens (mean period %.3f ms)\n", T, tp);

  // ---- clock alignment: off = host_ns - gpu_ns, per token from the handoffs of a +-16-token window (drift) ----
  auto G = [](const TokenRec& r, int slot) { return static_cast<long long>(r.g[slot]); };
  std::vector<long long> a_tok(T, 1LL << 62), b_tok(T, 1LL << 62), offs(T);
  for (int t = 0; t < T; t++)
    for (int l = 0; l < kLayers; l++) {
      const auto& r = rec[t];
      a_tok[t] = std::min(a_tok[t], r.p.layer[l].seen - G(r, DP::layer_mark(l, DP::kRouter)));
      b_tok[t] = std::min(b_tok[t], G(r, DP::layer_mark(l, DP::kCpuWait)) - r.p.layer[l].raised);
    }
  double rt_sum = 0, drift_lo = 0, drift_hi = 0;
  for (int t = 0; t < T; t++) {
    long long a = 1LL << 62, b = 1LL << 62;
    for (int u = std::max(0, t - 16); u <= std::min(T - 1, t + 16); u++) {
      a = std::min(a, a_tok[u]);
      b = std::min(b, b_tok[u]);
    }
    offs[t] = (a - b) / 2;
    rt_sum += (a + b) / 1e3;
    const double d = double(offs[t] - offs[0]);
    drift_lo = std::min(drift_lo, d);
    drift_hi = std::max(drift_hi, d);
  }
  std::printf("clock alignment: GPU<->host round trip >= %.2f us (one-way ~%.2f us); offset drift over the run "
              "%.1f us\n",
              rt_sum / T, rt_sum / T / 2, (drift_hi - drift_lo) / 1e3);

  // marker cost: the empty interval between the embed-end and layer-0-start marks
  std::vector<double> empty;
  for (const auto& r : rec) empty.push_back((G(r, DP::layer_mark(0, DP::kLayerStart)) - G(r, DP::kEmbedEnd)) / 1e3);
  const double mk = median(empty);
  // minimum duration of the wait kernel (flag already raised): its fixed cost
  std::vector<double> waits;
  for (const auto& r : rec)
    for (int l = 0; l < kLayers; l++)
      waits.push_back((G(r, DP::layer_mark(l, DP::kCpuWait)) - G(r, DP::layer_mark(l, DP::kGpuExperts))) / 1e3);
  const double wait_fixed = *std::min_element(waits.begin(), waits.end());
  std::printf("marker cost %.2f us per interval (median empty interval, subtracted below); wait kernel fixed cost "
              "%.2f us (flag already up + 11 KB copy)\n",
              mk, wait_fixed);

  // ---- per-token accounting (us) ----
  enum Row {
    kLaunch, kEmbed, kQkvL, kQkvG, kRopeR, kAttnL, kAttnG, kOL, kOG, kPost, kRouterR, kDenseGU, kDenseDn, kGpuEx,
    kGpuWaitFixed, kHandOut, kCpuBook, kCpuEx, kRaise, kWake, kCombine, kHead, kFinal, kBetween, kRows
  };
  const char* names[kRows] = {"graph launch -> first kernel", "embedding",
                              "QKV projection (local layers)", "QKV projection (global layers)",
                              "q/k norm + rope + KV write", "attention, local layers (window 1024)",
                              "attention, global layers", "O projection (local)", "O projection (global)",
                              "post-attention add + norms", "router GEMV + top-k + publish",
                              "dense MLP gate/up + GELU", "dense MLP down", "GPU experts (resident)",
                              "wait kernel fixed cost", "handoff GPU -> CPU (see publish)",
                              "CPU routing bookkeeping + adaptive observe", "CPU experts (compute + RAM read)",
                              "CPU raise flag", "handoff CPU -> GPU + 11 KB copy", "combine (FFN norms + residual)",
                              "LM head (norm + q6 GEMV + softcap/argmax)", "final publish -> host sees token",
                              "host between tokens (adaptive cache, loop)"};
  std::vector<double> crit(kRows, 0), hidden(kRows, 0), busy(kRows, 0);
  double gpu_idle_wait = 0, cpu_critical_layers = 0, n_layers = 0;
  std::vector<std::vector<double>> per_layer(kLayers, std::vector<double>(DP::kMarks + 1, 0));
  std::ofstream f;
  if (!csv.empty()) {
    f.open(csv);
    f << "token,pos,layer,qkv,rope,attn,oproj,post,router,dense_gu,dense_dn,gpu_experts,wait,combine,"
         "handoff_out,cpu_book,cpu_experts,raise,wake,n_cpu,cpu_critical\n";
  }
  for (int ti = 0; ti < T; ti++) {
    const TokenRec& r = rec[ti];
    const long long off = offs[ti];
    auto hg = [&](long long h) { return h - off; };  // host ns -> GPU ns
    auto us = [](long long a, long long b) { return (b - a) / 1e3; };
    const long long t_launch = hg(r.p.launch);
    crit[kLaunch] += us(t_launch, G(r, DP::kTokStart));
    crit[kEmbed] += us(G(r, DP::kTokStart), G(r, DP::layer_mark(0, DP::kLayerStart)));
    for (int l = 0; l < kLayers; l++) {
      const bool glob = is_global(l);
      long long m[DP::kMarks + 1];
      for (int k = 0; k < DP::kMarks; k++) m[k] = G(r, DP::layer_mark(l, k));
      m[DP::kMarks] = l + 1 < kLayers ? G(r, DP::layer_mark(l + 1, DP::kLayerStart)) : G(r, DP::kHeadStart);
      double st[DP::kMarks];  // stage k = [m[k], m[k+1])
      for (int k = 0; k < DP::kMarks; k++) {
        st[k] = us(m[k], m[k + 1]);
        per_layer[l][k] += st[k];
      }
      crit[glob ? kQkvG : kQkvL] += st[DP::kLayerStart];
      crit[kRopeR] += st[DP::kQkv];
      crit[glob ? kAttnG : kAttnL] += st[DP::kRope];
      crit[glob ? kOG : kOL] += st[DP::kAttn];
      crit[kPost] += st[DP::kOproj];
      crit[kRouterR] += st[DP::kPostAttn];
      crit[kCombine] += st[DP::kCpuWait];
      // post-publish segment [m[kRouter], m[kCpuWait]): GPU dense + experts + wait  vs  CPU path
      const auto& L = r.p.layer[l];
      const double gpu_side[3] = {st[DP::kRouter], st[DP::kDenseGateUp], st[DP::kDenseDown]};
      const double wait = st[DP::kGpuExperts];
      const double cpu_side[5] = {us(m[DP::kRouter], hg(L.seen)), us(hg(L.seen), hg(L.cpu0)), us(hg(L.cpu0), hg(L.cpu1)),
                                  us(hg(L.cpu1), hg(L.raised)), us(hg(L.raised), m[DP::kCpuWait])};
      const bool cpu_crit = wait > wait_fixed + 2.0;  // the GPU waited for the CPU beyond the kernel's fixed cost
      n_layers++;
      gpu_idle_wait += std::max(0.0, wait - wait_fixed);
      for (int k = 0; k < 3; k++) busy[kDenseGU + k] += gpu_side[k];
      for (int k = 0; k < 5; k++) busy[kHandOut + k] += cpu_side[k];
      if (cpu_crit) {
        cpu_critical_layers++;
        for (int k = 0; k < 5; k++) crit[kHandOut + k] += cpu_side[k];
        for (int k = 0; k < 3; k++) hidden[kDenseGU + k] += gpu_side[k];
      } else {
        for (int k = 0; k < 3; k++) crit[kDenseGU + k] += gpu_side[k];
        crit[kGpuWaitFixed] += wait;
        for (int k = 0; k < 5; k++) hidden[kHandOut + k] += cpu_side[k];
      }
      if (f.is_open()) {
        f << ti << ',' << r.pos << ',' << l;
        for (int k = 0; k < DP::kMarks; k++) f << ',' << st[k];
        for (int k = 0; k < 5; k++) f << ',' << cpu_side[k];
        f << ',' << L.n_cpu << ',' << (cpu_crit ? 1 : 0) << '\n';
      }
    }
    crit[kHead] += us(G(r, DP::kHeadStart), G(r, DP::kHeadEnd));
    crit[kFinal] += us(G(r, DP::kHeadEnd), hg(r.p.final_seen));
    crit[kBetween] += us(hg(r.p.final_seen), hg(r.next_launch));
  }
  // marker cost: every GPU-measured interval contains one marker kernel
  double total_crit = 0, total_marker = 0;
  for (int k = 0; k < kRows; k++) total_crit += crit[k];
  std::printf("\n== critical path per token (sums to the measured period; marker cost shown separately)\n");
  std::printf("%-46s %10s %8s %12s\n", "component", "us/token", "share", "hidden(us)");
  for (int k = 0; k < kRows; k++) {
    double v = crit[k] / T;
    // count marker-bearing intervals on the critical path for this row
    double n_int = 0;
    if (k == kLaunch) n_int = 1;      // ... + the first marker
    else if (k == kEmbed) n_int = 2;  // embed + the empty interval
    else if (k == kQkvL || k == kAttnL || k == kOL) n_int = kLayers - kLayers / 6;
    else if (k == kQkvG || k == kAttnG || k == kOG) n_int = kLayers / 6;
    else if (k == kRopeR || k == kPost || k == kRouterR || k == kCombine) n_int = kLayers;
    else if (k == kDenseGU || k == kDenseDn || k == kGpuEx || k == kGpuWaitFixed)
      n_int = (n_layers - cpu_critical_layers) / T;
    else if (k == kWake) n_int = cpu_critical_layers / T;
    else if (k == kHead) n_int = 1;
    const double mcost = n_int * mk;
    total_marker += mcost;
    std::printf("%-46s %10.1f %7.1f%% %12.1f\n", names[k], v - mcost, 100 * (v - mcost) / (total_crit / T),
                hidden[k] / T);
  }
  std::printf("%-46s %10.1f %7.1f%%\n", "profiling markers (cost of the instrumentation)", total_marker,
              100 * total_marker / (total_crit / T));
  std::printf("%-46s %10.1f   (measured period %.1f us)\n", "total", total_crit / T, tp * 1000);
  std::printf("layers where the CPU path was critical: %.1f%% (%.1f of %d per token)\n",
              100 * cpu_critical_layers / n_layers, cpu_critical_layers / T, kLayers);

  // ---- GPU busy vs idle ----
  double gpu_busy = 0;
  for (int k : {kEmbed, kQkvL, kQkvG, kRopeR, kAttnL, kAttnG, kOL, kOG, kPost, kRouterR, kCombine, kHead})
    gpu_busy += crit[k];
  for (int k : {kDenseGU, kDenseDn, kGpuEx}) gpu_busy += busy[k];
  // markers inside the busy intervals: embed (2), 10 per layer (all but the wait interval), head (1)
  gpu_busy = gpu_busy / T - (2 + kLayers * 10 + 1) * mk;
  std::printf("\n== GPU timeline per token (us)\n");
  std::printf("busy (kernels, marker cost removed)            %10.1f  (%.1f%% of the period)\n", gpu_busy,
              100 * gpu_busy / (tp * 1000));
  std::printf("idle: waiting for CPU experts                  %10.1f\n", gpu_idle_wait / T);
  std::printf("idle: wait-kernel fixed cost x %d              %10.1f\n", kLayers, (wait_fixed - mk) * kLayers);
  std::printf("idle: launch -> first kernel                   %10.1f\n", crit[kLaunch] / T - mk);
  std::printf("idle: final publish -> host -> next launch     %10.1f\n", (crit[kFinal] + crit[kBetween]) / T);
  std::printf("instrumentation markers (%d per token)        %10.1f\n", DP::kSlots, DP::kSlots * mk);

  // ---- per-stage means and effective bandwidth ----
  const double q4 = 18.0 / 32;  // bytes per q4s weight
  double pos_mean = 0;
  for (const auto& r : rec) pos_mean += r.pos;
  pos_mean /= T;
  std::printf("\n== per-layer stage means (us, marker cost removed) and effective bandwidth\n");
  std::printf("%-30s %9s %9s %12s %12s\n", "stage", "local", "global", "local GB/s", "global GB/s");
  auto stage_mean = [&](int k, bool glob) {
    double s = 0;
    int n = 0;
    for (int l = 0; l < kLayers; l++)
      if (is_global(l) == glob) {
        s += per_layer[l][k] / T;
        n++;
      }
    return s / n - mk;
  };
  struct S { const char* name; int k; double bl, bg; };
  const double kv_local = std::min(pos_mean + 1, double(kWindow)) * kLocalKvHeads * kLocalHeadDim * 2 * 2;
  const double kv_global = (pos_mean + 1) * kGlobalKvHeads * kGlobalHeadDim * 2;  // K=V mode 2: V only
  const S stages[] = {
      {"QKV projection", DP::kLayerStart, (16.0 * 256 + 2 * 8 * 256) * kHidden * q4, (16.0 * 512 + 2 * 512) * kHidden * q4},
      {"q/k norm + rope + KV write", DP::kQkv, 0, 0},
      {"attention (KV read, approx)", DP::kRope, kv_local, kv_global},
      {"O projection", DP::kAttn, kHidden * 16.0 * 256 * q4, kHidden * 16.0 * 512 * q4},
      {"post-attention norms", DP::kOproj, 0, 0},
      {"router + top-k + publish", DP::kPostAttn, kExperts * kHidden * 4.0, kExperts * kHidden * 4.0},
      {"dense gate/up + GELU", DP::kRouter, 2.0 * kFF * kHidden * q4, 2.0 * kFF * kHidden * q4},
      {"dense down", DP::kDenseGateUp, double(kHidden) * kFF * q4, double(kHidden) * kFF * q4},
      {"GPU experts (all resident)", DP::kDenseDown, (kTopK - n_cpu / T / kLayers) * double(kExpertBytes),
       (kTopK - n_cpu / T / kLayers) * double(kExpertBytes)},
      {"wait for CPU (+ copy)", DP::kGpuExperts, 0, 0},
      {"combine", DP::kCpuWait, 0, 0},
  };
  for (const auto& s : stages) {
    const double a = stage_mean(s.k, false), b = stage_mean(s.k, true);
    std::printf("%-30s %9.1f %9.1f", s.name, a, b);
    if (s.bl > 0) std::printf(" %12.0f %12.0f", s.bl / (a * 1e3), s.bg / (b * 1e3));
    std::printf("\n");
  }
  double head = crit[kHead] / T - mk;
  std::printf("%-30s %9.1f  (%.0f GB/s over %.0f MB of q6 weights)\n", "LM head (per token)", head,
              kVocab * double(kHidden) * 6.5 / 8 / (head * 1e3), kVocab * double(kHidden) * 6.5 / 8 / 1e6);
  std::printf("(GB/s columns count weight / KV bytes only; mean position %.0f)\n", pos_mean);
  std::printf("\nreply (first 160 chars): %.160s\n", text.c_str());
  json();
  return 0;
}
