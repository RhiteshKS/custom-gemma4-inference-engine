#include "engine/models/gemma4_26b/model.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <thread>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "engine/core/cuda_check.h"
#include "engine/core/timer.h"
#include "engine/kernels/cuda/gemm_lowp.h"
#include "engine/kernels/cuda/gemm_q4s.h"
#include "engine/kernels/cuda/gemv_fused.h"
#include "engine/models/gemma4_26b/fused.h"
#include "engine/kernels/cuda/hostlink.h"
#include "engine/kernels/cuda/ops.h"
#include "engine/models/gemma4_26b/kernels.h"

namespace g4 {

namespace ec = engine::cuda;

// VRAM audit (G4_VRAM_AUDIT=1): every dalloc is attributed to the current lifetime group
// Linux MemAvailable (free + reclaimable page cache) in bytes; 0 if unknown
static size_t host_mem_available() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char key[64];
  unsigned long long kb = 0;
  size_t bytes = 0;
  while (std::fscanf(f, "%63s %llu kB", key, &kb) == 2) {
    if (std::strcmp(key, "MemAvailable:") == 0) {
      bytes = static_cast<size_t>(kb) * 1024;
      break;
    }
  }
  std::fclose(f);
  return bytes;
}

static const char* g_vram_tag = "decode: activations";
static std::vector<std::pair<std::string, size_t>> g_vram;
static void vram_account(const char* tag, size_t bytes) {
  for (auto& [t, b] : g_vram)
    if (t == tag) {
      b += bytes;
      return;
    }
  g_vram.push_back({tag, bytes});
}

template <typename T>
static T* dalloc(size_t n) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  vram_account(g_vram_tag, n * sizeof(T));
  return p;
}

template <typename T>
static T* mapped(size_t n, T** dev_alias) {
  T* p;
  CUDA_CHECK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
  std::memset(p, 0, n * sizeof(T));
  CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(dev_alias), p, 0));
  return p;
}

Model::Model(const ModelOptions& opt)
    : w_(opt.weights_dir), pool_(opt.cpu_threads),
      moe_scratch_(engine::cpu::MoeScratch::create(kHidden, kExpertFF, kTopK)), max_ctx_(opt.max_ctx),
      use_graph_(opt.use_graph) {
  {  // KV cache format: ModelOptions::kv_fp8 (--kv-fp8) or G4_KV_FP8=1
    const char* e = std::getenv("G4_KV_FP8");
    set_kv_fp8(opt.kv_fp8 || (e && *e == '1'));
    const char* g = std::getenv("G4_GLOBAL_KV");  // global-layer K = V layout: --global-kv or G4_GLOBAL_KV
    set_global_kv_mode(opt.global_kv >= 0 ? opt.global_kv : (g && *g ? std::atoi(g) : kv_fp8() ? 0 : 2));
  }
  size_t vram_free0 = 0, vram_total0 = 0;  // VRAM audit: free once the CUDA context exists, before our allocations
  CUDA_CHECK(cudaFree(nullptr));
  CUDA_CHECK(cudaMemGetInfo(&vram_free0, &vram_total0));
  init_kernels(opt.max_ctx);
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_router_, cudaEventDisableTiming));
  const int qmax = kHeads * kGlobalHeadDim;  // 8192
  x_ = dalloc<float>(kHidden);
  h_ = dalloc<float>(kHidden);
  q_ = dalloc<float>(qmax);
  k_ = dalloc<float>(qmax);
  v_ = dalloc<float>(qmax);
  qr_ = dalloc<float>(qmax);
  att_ = dalloc<float>(qmax);
  o_ = dalloc<float>(kHidden);
  rn_ = dalloc<float>(kHidden);
  hm_ = dalloc<float>(kHidden);
  g_ = dalloc<float>(kFF);
  u_ = dalloc<float>(kFF);
  a_ = dalloc<float>(kFF);
  m_ = dalloc<float>(kHidden);
  ex_ = dalloc<float>(kExSize);
  moe_ = dalloc<float>(kHidden);
  logits_ = dalloc<float>(kVocab);
  act_gpu_ = dalloc<float>(kTopK * 2 * kExpertFF);
  y_gpu_ = dalloc<float>(kTopK * kHidden);
  d_io_ = dalloc<int>(4);
  d_next_ = dalloc<int>(1);
  d_err_ = dalloc<int>(1);
  d_key_ = dalloc<unsigned long long>(1);
  d_counter_ = dalloc<int>(1);
  fused_ = opt.fused;
  {  // G4_LAUNCH_AHEAD: 1 (default) launch-ahead of the next token's graph, 0 off (same gated graphs), legacy
    const char* e = std::getenv("G4_LAUNCH_AHEAD");
    const std::string m = e ? e : "1";
    ahead_mode_ = m == "legacy" ? 2 : m == "0" ? 0 : 1;
  }
  g_vram_tag = "decode: split-K attention workspace";
  att_work_ = dalloc<float>(attention_workspace_floats(max_ctx_));
  {  // LM head: G4_LMHEAD=prog (default: split q6 layout + progressive exact greedy head) | full (split layout, full
     // head) | orig (original layout, full head)
    const char* e = std::getenv("G4_LMHEAD");
    const std::string m = e ? e : "prog";
    if (m != "orig") ec::repack_q6_ql(w_.embed, kVocab, kHidden, s_);
    lmhead_prog_ = m == "prog";
    g_vram_tag = "decode: progressive LM-head scratch";
    lmh_mem_ = dalloc<uint8_t>(ec::lm_head_prog_scratch_bytes(kVocab));
    CUDA_CHECK(cudaStreamSynchronize(s_));
  }
  g_vram_tag = "decode: activations";

  // RoPE inverse frequencies (rotate-half pairing, fp32 like the reference implementation)
  std::vector<float> fl(kLocalHeadDim / 2), fg(kGlobalHeadDim / 2, 0.0f);
  for (int i = 0; i < kLocalHeadDim / 2; i++)
    fl[i] = static_cast<float>(1.0 / std::pow(double(kLocalRopeBase), 2.0 * i / kLocalHeadDim));
  for (int i = 0; i < kGlobalRotPairs; i++)
    fg[i] = static_cast<float>(1.0 / std::pow(double(kGlobalRopeBase), 2.0 * i / kGlobalHeadDim));
  inv_freq_local_ = dalloc<float>(fl.size());
  inv_freq_global_ = dalloc<float>(fg.size());
  CUDA_CHECK(cudaMemcpy(inv_freq_local_, fl.data(), fl.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(inv_freq_global_, fg.data(), fg.size() * 4, cudaMemcpyHostToDevice));

  size_t kv_local = 0, kv_global = 0;
  for (int l = 0; l < kLayers; l++) {
    const bool g = is_global(l);
    const size_t rows = (g ? static_cast<size_t>(max_ctx_) : kLocalRing) * kv_heads(l);
    const size_t nv = rows * kv_row_bytes(head_dim(l)), nk = g ? rows * global_k_row_bytes() : nv;
    g_vram_tag = g ? "KV cache: global layers (max_ctx positions)" : "KV cache: local layers (1280-position ring)";
    kcache_.push_back(nk ? dalloc<uint8_t>(nk) : nullptr);
    vcache_.push_back(dalloc<uint8_t>(nv));
    (g ? kv_global : kv_local) += nk + nv;
  }
  std::fprintf(stderr, "KV cache: local %.0f MB + global %.0f MB (ctx %d, global KV mode %d%s)\n", kv_local / 1048576.0,
               kv_global / 1048576.0, max_ctx_, global_kv_mode(), kv_fp8() ? ", fp8" : "");
  h_ex_ = mapped<float>(kExSize, &dh_ex_);
  h_moe_ = mapped<float>(kHidden, &dh_moe_);
  h_io_ = mapped<int>(16, &dh_io_);
  h_flags_ = mapped<int>(64, &dh_flags_);

  // ---- prefill buffers shared by both prefill paths: one 256-token attention sub-chunk ----
  {
    const char* e = std::getenv("G4_ARENA");
    arena_ = opt.prefill_arena && !(e && *e == '0') && opt.staging_slots >= 0;
  }
  auto R = [&](auto*& p, size_t n) { arena_reserve(reinterpret_cast<void**>(&p), n * sizeof(*p)); };
  {
    g_vram_tag = "prefill: attention sub-chunk buffers";
    const size_t C = kPrefillChunk;
    R(pf_h_, C * kHidden);
    R(pf_q_, C * qmax);
    R(pf_k_, C * kLocalKvHeads * kLocalHeadDim);
    R(pf_v_, C * kLocalKvHeads * kLocalHeadDim);
    R(pf_att_, C * qmax);
    R(pf_o_, C * kHidden);
    R(pf_toks_, C);
    CUDA_CHECK(cudaHostAlloc(&hp_toks_, sizeof(int) * C, cudaHostAllocDefault));
  }
  prefill_super_ = std::clamp(opt.prefill_super, 0, kMaxPrefillSuper);
  {  // prefill GEMM backend (allocated before the expert cache takes the remaining VRAM)
    int b = opt.prefill_gemm;
    if (b < 0) {
      const char* e = std::getenv("G4_PREFILL_GEMM");
      const std::string v = e ? e : "";
      b = v == "fp16" ? 0 : v == "int8" ? 1 : 2;  // default int8x2: faster and ~5x more accurate per GEMM than fp16
    }
    prefill_gemm_ = prefill_super_ > 0 ? b : 0;
    if (prefill_super_ > 0) alloc_super_buffers();
    if (prefill_gemm_) {
      const bool x2 = prefill_gemm_ == 2;
      const size_t S = prefill_super_, C = std::min<size_t>(S, kSuperSub);
      // largest other GEMM input: dense inputs (sub-chunk x hidden / FF), attention (chunk x 8192), expert wave act
      const size_t elems = std::max({C * kHidden, C * kFF, size_t(kPrefillChunk) * qmax, size_t(kWavePairs) * kExpertFF});
      qa_gen_bytes_ = engine::cuda::quant_a_bytes(static_cast<int>((elems + 2815) / 2816), 2816, x2) + (1 << 16);
      qa_he_bytes_ = engine::cuda::quant_a_bytes(static_cast<int>(S), kHidden, x2);
      g_vram_tag = "prefill: int8 GEMM activation scratch";
      arena_reserve(&qa_gen_, qa_gen_bytes_);
      arena_reserve(&qa_he_, qa_he_bytes_);
      std::fprintf(stderr, "prefill GEMM backend: %s (activation scratch %.1f MB)\n", x2 ? "int8x2" : "int8",
                   (qa_gen_bytes_ + qa_he_bytes_) / 1048576.0);
    }
  }

  // ---- MTP drafter + verification buffers (before the expert cache takes the remaining VRAM) ----
  if (!opt.drafter.empty()) {
    g_vram_tag = "speculative decoding: MTP drafter + verify buffers";
    drafter_ = std::make_unique<Drafter>(opt.drafter, draft_target(), opt.drafter_vocab);
    vram_account(g_vram_tag, drafter_->bytes());
    alloc_verify_buffers();
    drafter_->set_output(dh_vio_ + 4);  // rows 1.. of the verify step's inputs (spec_step)
    spec_k_ = std::clamp(opt.spec_k, 1, kMaxVerify - 1);
    spec_max_pos_ = opt.spec_max_pos;
    std::fprintf(stderr, "speculative decoding: MTP drafter %s (%.0f MB), %d draft%s per round\n", opt.drafter.c_str(),
                 drafter_->bytes() / 1048576.0, spec_k_, spec_k_ > 1 ? "s" : "");
  }

  // ---- GPU expert cache: fill the remaining VRAM with the most-used experts ----
  init_expert_memory(opt);
  if (const char* a = std::getenv("G4_VRAM_AUDIT"); a && *a == '1') {
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    vram_account("weights: gpu.bin (attention, dense MLP, router, norms, q6 LM head / embedding)", w_.gpu_bytes());
    vram_account("experts: resident slots (static + adaptive)", size_t(cache_->size()) * kExpertStride);
    vram_account("prefill: expert staging slots (PCIe streaming)", size_t(cache_->staging_slots()) * kExpertStride);
    size_t sum = 0;
    std::fprintf(stderr, "== VRAM audit (MB): device total %.0f, free now %.0f\n", total_b / 1048576.0,
                 free_b / 1048576.0);
    std::stable_sort(g_vram.begin(), g_vram.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
    for (const auto& [t, b] : g_vram) {
      std::fprintf(stderr, "  %9.1f  %s\n", b / 1048576.0, t.c_str());
      sum += b;
    }
    std::fprintf(stderr,
                 "  %9.1f  accounted; at model start (CUDA context up, before any allocation) %.1f MB were already in "
                 "use (other processes + this context); %.1f MB of allocator / module overhead since\n",
                 sum / 1048576.0, (total_b - vram_free0) / 1048576.0,
                 (double(vram_free0) - double(free_b) - double(sum)) / 1048576.0);
  }
}

// Buffers of the chunk-major prefill path (only allocated if that path is used).
void Model::alloc_chunk_buffers() {
  if (pf_x_) return;
  g_vram_tag = "prefill: chunk-major path buffers";
  {
    const size_t C = kPrefillChunk, P = C * kTopK;
    pf_x_ = dalloc<float>(C * kHidden);
    pf_rn_ = dalloc<float>(C * kHidden);
    pf_logit_ = dalloc<float>(C * kExperts);
    pf_w_ = dalloc<float>(P);
    pf_he_ = dalloc<float>(C * kHidden);
    pf_hm_ = dalloc<float>(C * kHidden);
    pf_g_ = dalloc<float>(C * kFF);
    pf_u_ = dalloc<float>(C * kFF);
    pf_a_ = dalloc<float>(C * kFF);
    pf_m_ = dalloc<float>(C * kHidden);
    pf_moe_ = dalloc<float>(C * kHidden);
    pf_act_ = dalloc<float>(P * 2 * kExpertFF);
    pf_aflat_ = dalloc<float>(P * kExpertFF);
    pf_y_ = dalloc<float>(P * kHidden);
    pf_ids_ = dalloc<int>(P);
    pf_flat_ = dalloc<int>(P);
    pf_gather_ = dalloc<int>(P);
    pf_tasks_ = dalloc<engine::cuda::GemmTask>(P);
    CUDA_CHECK(cudaHostAlloc(&hp_ids_, sizeof(int) * P, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&hp_flat_, sizeof(int) * P, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&hp_gather_, sizeof(int) * P, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&hp_w_, sizeof(float) * P, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&hp_he_, sizeof(float) * C * kHidden, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&hp_moe_, sizeof(float) * C * kHidden, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&hp_tasks_, sizeof(engine::cuda::GemmTask) * P, cudaHostAllocDefault));
    pf_scratch_ = engine::cpu::MoeBatchScratch::create(kHidden, kExpertFF, kPrefillChunk, kPrefillChunk * kTopK);
  }
}

// Buffers of the layer-major prefill path: whole super-chunk activations + one expert wave.
void Model::alloc_super_buffers() {
  const size_t S = prefill_super_, P = size_t(S) * kTopK, W = kWavePairs, C = std::min<size_t>(S, kSuperSub);
  auto R = [&](auto*& p, size_t n) { arena_reserve(reinterpret_cast<void**>(&p), n * sizeof(*p)); };
  g_vram_tag = "prefill: super-chunk buffers (S rows)";
  R(sp_x_, S * kHidden);
  R(sp_h_, C * kHidden);
  sp_he_ = nullptr;
  if (!prefill_gemm_) R(sp_he_, S * kHidden);  // fp16 GEMM backend: gathered by the expert waves
  R(sp_m_, S * kHidden);
  g_vram_tag = "prefill: sub-chunk / wave / CPU-exchange buffers";
  R(sp_cpu_io_, size_t(kCpuIoRows) * kHidden);
  R(sp_cpu_rows_, S);
  CUDA_CHECK(cudaHostAlloc(&hs_cpu_rows_, sizeof(int) * S, cudaHostAllocDefault));
  {
    int lo = 0, hi = 0;  // the CPU-input gather should not queue behind the dense MLP's blocks
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&aux_s_, cudaStreamNonBlocking, hi));
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_cpu_in_, cudaEventDisableTiming));
  g_vram_tag = "prefill: super-chunk buffers (S rows)";
  R(sp_gmoe_, S * kHidden);
  R(sp_logit_, S * kExperts);
  R(sp_w_, P);
  R(sp_ids_, P);
  R(sp_toks_, S);
  g_vram_tag = "prefill: sub-chunk / wave / CPU-exchange buffers";
  R(sp_g_, C * kFF);
  R(sp_u_, C * kFF);
  R(sp_a_, C * kFF);
  R(sp_subpos_, kMaxPrefillSuper / kPrefillChunk + 1);
  R(wv_act_, W * 2 * kExpertFF);
  R(wv_aflat_, W * kExpertFF);
  R(wv_y_, W * kHidden);
  // per-layer wave metadata (all waves of a layer uploaded at once): sized for the worst case P pairs
  R(wv_meta_, MetaLayout::ints(P));
  CUDA_CHECK(cudaHostAlloc(&hw_meta_, sizeof(int) * MetaLayout::ints(P), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&hs_toks_, sizeof(int) * S, cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&hs_subpos_, sizeof(int) * (kMaxPrefillSuper / kPrefillChunk + 1), cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&hs_ids_, sizeof(int) * P, cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&hs_w_, sizeof(float) * P, cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&hs_he_, sizeof(float) * S * kHidden, cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&hs_cmoe_, sizeof(float) * S * kHidden, cudaHostAllocDefault));
  sp_scratch_ = engine::cpu::MoeBatchScratch::create(kHidden, kExpertFF, static_cast<int>(S), static_cast<int>(P));
  for (auto& e : ev_wave_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  for (auto& e : ev_half_free_) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
}

void Model::init_expert_memory(const ModelOptions& opt) {
  // ---- GPU expert cache: fill the remaining VRAM with the most-used experts ----
  cache_ = std::make_unique<engine::moe::ExpertCache>(kLayers, kExperts, kExpertStride);
  const int staging = std::max(0, opt.staging_slots);
  // arena: the prefill buffers become extra pool slots after the staging slots (same VRAM as separate allocations)
  const int extra = arena_ ? static_cast<int>((arena_bytes_ + kExpertStride - 1) / kExpertStride) : 0;
  int cap = opt.gpu_experts;
  if (cap < 0)
    cap = std::max(0, engine::moe::ExpertCache::capacity_for_free_memory(kExpertStride, opt.vram_reserve) - staging -
                          extra);
  std::string counts_path = opt.expert_counts_path.empty() ? opt.weights_dir + "/calib/expert_counts.txt"
                                                           : opt.expert_counts_path;
  auto counts = engine::moe::read_counts(counts_path, kLayers, kExperts);
  if (counts.empty()) {
    std::fprintf(stderr, "no expert statistics at %s: caching experts uniformly\n", counts_path.c_str());
    counts.assign(kLayers * kExperts, 1);
  }
  {
    double t0 = engine::now_ms();
    cache_->load_most_used(counts, cap, [&](int l, int e) { return w_.expert_chunk(l, e); }, staging, extra);
    std::fprintf(stderr,
                 "GPU expert cache: %d of %d experts (%.2f GB) + %d staging slots, expected hit rate %.1f%%, "
                 "loaded in %.1f s\n",
                 cache_->size(), kLayers * kExperts, cache_->size() * double(kExpertStride) / 1e9, staging,
                 100 * cache_->expected_hit_rate(), (engine::now_ms() - t0) / 1000);
  }
  if (arena_) {  // resolve the prefill buffers into the extra region; staging + extra slots are decode flex slots
    uint8_t* base = cache_->extra_region();
    for (auto& [p, off] : arena_fix_) *p = base + off;
    for (int i = 0; i < staging; i++) flex_slots_.push_back(cache_->staging_slot(i));
    for (int i = 0; i < extra; i++) flex_slots_.push_back(cache_->extra_slot(i));
    std::fprintf(stderr, "prefill arena: %.1f MB of prefill buffers in %d pool slots; %zu flex expert slots in decode\n",
                 arena_bytes_ / 1048576.0, extra, flex_slots_.size());
  }
  // ---- host memory plan for the experts ----
  // resident on the GPU: page-cache copy no longer needed;
  // the most used non-resident ones: pinned (CPU compute + PCIe streaming source);
  // the rest: read through the mmap (CPU compute only), read-ahead started asynchronously.
  // adaptive tail: the least-used static slots become dynamic; their initial experts can be evicted later, so they
  // need host copies (pinned) like the non-resident ones
  const int n_dyn = std::clamp(opt.adaptive_experts, 0, cache_->size());
  std::vector<uint8_t> dyn_key(kLayers * kExperts, 0);
  std::vector<int> dyn_slots, dyn_keys;
  for (int s = cache_->size() - n_dyn; s < cache_->size(); s++) {
    dyn_slots.push_back(s);
    dyn_keys.push_back(cache_->key_in_slot(s));
    dyn_key[cache_->key_in_slot(s)] = 1;
  }
  {
    std::vector<int> nonres;  // every expert that can run on the CPU: non-resident + the dynamic tail
    for (int id = 0; id < kLayers * kExperts; id++) {
      if (cache_->slot(id / kExperts, id % kExperts) >= 0 && !dyn_key[id])
        w_.release_expert(id / kExperts, id % kExperts);
      else
        nonres.push_back(id);
    }
    std::stable_sort(nonres.begin(), nonres.end(), [&](int a, int b) { return counts[a] > counts[b]; });
    std::vector<uint8_t> pin(kLayers * kExperts, 0);
    int n_pin = opt.pin_host_experts ? std::min<int>(opt.pinned_experts, static_cast<int>(nonres.size())) : 0;
    if (opt.pin_host_experts && opt.pinned_experts == ModelOptions{}.pinned_experts) {  // automatic: host budget
      const size_t avail = host_mem_available();
      if (avail > 0) {
        const size_t budget = avail > opt.host_reserve ? avail - opt.host_reserve : 0;
        const int fit = static_cast<int>(budget / kExpertStride);
        std::fprintf(stderr, "host RAM available %.2f GB, reserve %.2f GB: pinning up to %d experts (%.2f GB)%s\n",
                     avail / 1e9, opt.host_reserve / 1e9, fit, fit * double(kExpertStride) / 1e9,
                     fit < n_pin ? ", the rest via mmap" : "");
        n_pin = std::min(n_pin, fit);
      }
    }
    for (int i = 0; i < n_pin; i++) pin[nonres[i]] = 1;
    double t0 = engine::now_ms();
    host_ = std::make_unique<engine::moe::HostExpertStore>(
        kLayers, kExperts, kExpertStride, [&](int l, int e) { return pin[l * kExperts + e] != 0; },
        [&](int l, int e) { return w_.expert_chunk(l, e); });
    for (int i = 0; i < n_pin; i++) w_.release_expert(nonres[i] / kExperts, nonres[i] % kExperts);
    // Fault in the mmap-served experts now (in parallel) instead of on the first requests: otherwise the first
    // prompts after load pay disk reads inside the CPU expert path (measured: 2x slower TTFT and decode).
    double tf = engine::now_ms();
    std::vector<int> rest(nonres.begin() + n_pin, nonres.end());
    {  // drop every expert that is not served through the mmap, in maximal contiguous runs: the per-expert releases
       // above leave the huge pages straddling two experts cached (measured: 5.9 GB of experts.bin stayed in the guest
       // page cache, pushing the WSL VM past physical RAM so Windows paged out the pinned experts)
      std::vector<uint8_t> keep(kLayers * kExperts, 0);
      for (int id : rest) keep[id] = 1;
      for (int a = 0; a < kLayers * kExperts;) {
        if (keep[a]) {
          a++;
          continue;
        }
        int b = a;
        while (b < kLayers * kExperts && !keep[b]) b++;
        w_.release_experts(a, b - a);
        a = b;
      }
    }
    std::atomic<size_t> next{0};
    std::atomic<uint64_t> sink{0};
    auto touch = [&] {
      uint64_t acc = 0;
      for (size_t i = next.fetch_add(1); i < rest.size(); i = next.fetch_add(1)) {
        const uint8_t* c = w_.expert_chunk(rest[i] / kExperts, rest[i] % kExperts);
        for (size_t off = 0; off < kExpertBytes; off += 4096) acc += c[off];
      }
      sink += acc;
    };
    std::vector<std::thread> th;
    for (int t = 1; t < 16; t++) th.emplace_back(touch);
    touch();
    for (auto& t : th) t.join();
    std::fprintf(stderr, "faulted in %zu mmap-served experts (%.2f GB) in %.1f s\n", rest.size(),
                 rest.size() * double(kExpertStride) / 1e9, (engine::now_ms() - tf) / 1000);
    std::fprintf(stderr,
                 "pinned host experts: %d (%.2f GB) in %.1f s (alloc %.1f s, copy %.1f s); %zu more via mmap\n",
                 host_->pinned_count(), host_->pinned_bytes() / 1e9, (engine::now_ms() - t0) / 1000,
                 host_->alloc_ms() / 1000, host_->copy_ms() / 1000, nonres.size() - n_pin);
  }
  CUDA_CHECK(cudaStreamCreateWithFlags(&copy_s_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_copy_done_, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_staging_free_, cudaEventDisableTiming));
  if (n_dyn > 0) {
    for (int s : flex_slots_) {  // arena: free adaptive slots during decode (emptied before every prefill)
      dyn_slots.push_back(s);
      dyn_keys.push_back(-1);
    }
    adapt_ = std::make_unique<engine::moe::AdaptiveExpertPolicy>(
        kLayers * kExperts, dyn_slots, dyn_keys, opt.adaptive_decay, std::max(1, opt.adaptive_uploads),
        opt.adaptive_burst, opt.adaptive_margin);
    int bonus = opt.arena_fill_bonus;
    if (bonus < 0) {
      const char* e = std::getenv("G4_ARENA_BONUS");
      bonus = e && *e ? std::atoi(e) : 2;  // measured: refills faster after each prefill (multi-turn +5.5% vs +1.2%)
    }
    adapt_->set_fill_bonus(bonus);
    adapt_idle_ = opt.adaptive_idle;
    CUDA_CHECK(cudaStreamCreateWithFlags(&upload_s_, cudaStreamNonBlocking));
    std::fprintf(stderr,
                 "adaptive expert cache: %d dynamic slots, <= %d uploads / token (burst %d, margin %.2f%s), decay "
                 "%.2f\n",
                 n_dyn, std::max(1, opt.adaptive_uploads), std::max(opt.adaptive_burst, opt.adaptive_uploads),
                 opt.adaptive_margin, adapt_idle_ ? ", CPU-idle copies" : "", opt.adaptive_decay);
  }
}

// adaptive_idle: issues up to max_chunks queued upload chunks; a batch's completion event follows its last chunk.
void Model::issue_upload_chunks(size_t max_chunks) {
  for (size_t n = 0; n < max_chunks && chunk_next_ < chunks_.size(); n++) {
    const UploadChunk& c = chunks_[chunk_next_++];
    CUDA_CHECK(cudaMemcpyAsync(c.dst, c.src, c.bytes, cudaMemcpyHostToDevice, upload_s_));
    for (auto& b : inflight_)
      if (b.token == c.batch_token && --b.chunks_left == 0) CUDA_CHECK(cudaEventRecord(b.ev, upload_s_));
  }
  if (chunk_next_ == chunks_.size()) {
    chunks_.clear();
    chunk_next_ = 0;
  }
}

// Adaptive expert cache schedule. Deterministic (results never depend on copy timing): after token t the policy
// chooses a batch of uploads (key K replaces victim V in V's slot). V stays resident through token t+1 and leaves at
// t+2; K's copy into the freed slot runs during token t+2 (issued once token t+1's GPU work is done) and K is live from
// token t+3. So the residency of token u depends only on decisions made after tokens <= u-2: the next token's
// residency is known one token ahead, which lets a speculative verify step run two tokens with exactly the residency
// plain decoding gives each of them (Model::verify). (Before 2026-12-01 victims left at t+1 and K was live at t+2; the
// extra token of lag costs +0.8% CPU experts in tools/sim_expert_cache.py, within noise end to end.)
//
// adapt_apply runs before every token u, with c = tokens ended so far: batches chosen after token count <= c-1 enter
// phase 1 (victims leave the map, copies start), batches with count <= c-2 enter phase 2 (keys go live). `wait` (before
// a prefill) completes everything. gpu_busy: the previous token may still read the victims (launch-ahead), so the
// copies wait for adapt_issue_deferred().
void Model::adapt_apply(bool wait, bool stage_only, bool gpu_busy) {
  if (!adapt_) return;
  const uint64_t c = adapt_tokens_;
  constexpr int kChunksPerExpert = 2;
  const size_t chunk = (kExpertStride / kChunksPerExpert + 4095) / 4096 * 4096;
  for (UploadBatch& b : inflight_) {
    if (b.phase == 0 && (wait || b.token + 1 <= c)) {
      for (const auto& u : b.ups)
        if (u.evict_key >= 0) cache_->unassign(u.evict_key);
      b.phase = 1;
      if (adapt_idle_) {
        // queue the copies (two chunks per expert, ~0.1 ms each at PCIe speed); step_graph issues one after each
        // layer's CPU experts, while the host would otherwise spin, so the DMA's RAM reads do not slow CPU experts
        for (const auto& u : b.ups) {
          auto* dst = static_cast<uint8_t*>(cache_->slot_ptr(u.slot));
          const auto* src = host_->get(u.key / kExperts, u.key % kExperts);
          for (size_t o = 0; o < kExpertStride; o += chunk) {
            chunks_.push_back({dst + o, src + o, std::min(chunk, kExpertStride - o), b.token});
            b.chunks_left++;
          }
        }
        if (wait || !gpu_busy) issue_upload_chunks(chunks_.size());
      } else {
        b.deferred = true;
        if (wait || !gpu_busy) adapt_issue(b);
      }
    }
    if (b.phase == 1 && (wait || b.token + 2 <= c)) {
      if (b.deferred) adapt_issue(b);
      if (b.chunks_left > 0) issue_upload_chunks(chunks_.size());
      CUDA_CHECK(cudaEventSynchronize(b.ev));  // copied during the previous token: normally long done
      for (const auto& u : b.ups) {
        cache_->assign(u.key, u.slot);
        adapt_->complete(u);
      }
      free_events_.push_back(b.ev);
      b.phase = 2;
    }
  }
  inflight_.erase(std::remove_if(inflight_.begin(), inflight_.end(), [](const UploadBatch& b) { return b.phase == 2; }),
                  inflight_.end());
  if (stage_only)
    cache_->stage_device_map();  // the decode loop graph copies it at the start of the token
  else
    cache_->sync_device_map(s_);
}

// After a token: the policy observes it and chooses this token's batch (see adapt_apply for when it takes effect).
void Model::adapt_end_token() {
  if (!adapt_ || !adapt_on_) return;
  adapt_tokens_++;
  const auto& ups = adapt_->end_token();
  if (ups.empty()) return;
  UploadBatch b;
  b.token = adapt_tokens_;
  if (free_events_.empty()) {
    CUDA_CHECK(cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming));
  } else {
    b.ev = free_events_.back();
    free_events_.pop_back();
  }
  b.ups.assign(ups.begin(), ups.end());
  inflight_.push_back(std::move(b));
}

void Model::adapt_issue(UploadBatch& b) {
  if (!b.deferred) return;
  if (prof_on_ && h_prof_) {
    if (prof_up_pending_) {  // the previous batch (started after the previous token) has copied during this token
      CUDA_CHECK(cudaEventSynchronize(prof_up1_));
      CUDA_CHECK(cudaEventElapsedTime(&prof_.upload_ms, prof_up0_, prof_up1_));
    }
    CUDA_CHECK(cudaEventRecord(prof_up0_, upload_s_));
  }
  for (const auto& u : b.ups)
    CUDA_CHECK(cudaMemcpyAsync(cache_->slot_ptr(u.slot), host_->get(u.key / kExperts, u.key % kExperts), kExpertStride,
                               cudaMemcpyHostToDevice, upload_s_));
  CUDA_CHECK(cudaEventRecord(b.ev, upload_s_));
  if (prof_on_ && h_prof_) {
    CUDA_CHECK(cudaEventRecord(prof_up1_, upload_s_));
    prof_up_pending_ = true;
  }
  b.deferred = false;
}

void Model::adapt_issue_deferred() {
  for (auto& b : inflight_) adapt_issue(b);
}

engine::cpu::ExpertWeights Model::host_expert(int l, int e) const {
  const uint8_t* c = host_->get(l, e);
  return {c + kGuQs, reinterpret_cast<const uint16_t*>(c + kGuD), c + kDnQs, reinterpret_cast<const uint16_t*>(c + kDnD)};
}

Model::~Model() {
  if (graph_) cudaGraphExecDestroy(graph_);
  if (graph_prof_) cudaGraphExecDestroy(graph_prof_);
  for (float* p : {x_, h_, q_, k_, v_, qr_, att_, o_, rn_, hm_, g_, u_, a_, m_, ex_, moe_, logits_, act_gpu_, y_gpu_,
                   inv_freq_local_, inv_freq_global_})
    cudaFree(p);
  for (int* p : {d_io_, d_next_, d_err_}) cudaFree(p);
  cudaFree(d_key_);
  cudaFree(att_work_);
  for (auto p : kcache_) cudaFree(p);
  for (auto p : vcache_) cudaFree(p);
  for (void* p : {static_cast<void*>(h_ex_), static_cast<void*>(h_moe_), static_cast<void*>(h_io_),
                  static_cast<void*>(h_flags_)})
    cudaFreeHost(p);
  cudaEventDestroy(ev_router_);
  cudaStreamDestroy(s_);
}

// ------------------------------------------------------------------ GPU work per layer
void Model::enqueue_attention_and_router(int l, bool publish) {
  cudaStream_t s = s_;
  const LayerWeights& L = w_.layers[l];
  const int D = head_dim(l), nkv = kv_heads(l);
  const bool glob = is_global(l);
  const int* d_pos = d_io_ + 1;
  using DP = DecodeProfile;
  auto mark = [&](int k) { prof_mark(DP::layer_mark(l, k)); };
  mark(DP::kLayerStart);
  if (fused_) {
    // 6 kernels: fused norm+QKV, norm/rope/KV write, attention (2), O projection, post-attention norms,
    // router + top-8 (+ publish to the CPU)
    ec::gemv_q4s_fused({L.wq, kHeads * D, q_}, {L.wk, nkv * D, k_},
                       glob ? ec::GemvOut{} : ec::GemvOut{L.wv, nkv * D, v_}, kHidden, x_, L.attn_norm, kEps, 1.0f, s);
    mark(DP::kQkv);
    qkv_norm_rope(q_, k_, glob ? k_ : v_, L.q_norm, L.k_norm, glob ? inv_freq_global_ : inv_freq_local_, d_pos, D,
                  nkv, qr_, kcache_[l], vcache_[l], glob ? 0 : kLocalRing, s);
    mark(DP::kRope);
    attention_decode(qr_, kcache_[l], vcache_[l], d_pos, D, nkv, glob ? 0 : kWindow, glob ? 0 : kLocalRing,
                     att_work_, att_, s, L.k_norm, inv_freq_global_);
    mark(DP::kAttn);
    ec::gemv_q4s_fused({L.wo, kHidden, o_}, {}, {}, kHeads * D, att_, nullptr, kEps, 1.0f, s);
    mark(DP::kOproj);
    post_attn_fused(x_, o_, L.post_attn_norm, L.router_scale, L.pre_ffw_norm_2, rn_, ex_ + kExIn, s);
    mark(DP::kPostAttn);
    router_topk_publish(L.router_w, rn_, L.expert_scale, ex_, d_counter_, publish ? dh_ex_ : nullptr, dh_flags_,
                        d_io_ + 2, l + 1, s);
    mark(DP::kRouter);
    return;
  }
  ec::rmsnorm(x_, L.attn_norm, 1.0f, kEps, h_, kHidden, s);
  ec::gemv_q4s(L.wq, kHeads * D, kHidden, h_, q_, s);
  ec::gemv_q4s(L.wk, nkv * D, kHidden, h_, k_, s);
  if (!glob) ec::gemv_q4s(L.wv, nkv * D, kHidden, h_, v_, s);
  mark(DP::kQkv);
  qkv_norm_rope(q_, k_, glob ? k_ : v_, L.q_norm, L.k_norm, glob ? inv_freq_global_ : inv_freq_local_, d_pos, D, nkv,
                qr_, kcache_[l], vcache_[l], glob ? 0 : kLocalRing, s);
  mark(DP::kRope);
  attention_decode(qr_, kcache_[l], vcache_[l], d_pos, D, nkv, glob ? 0 : kWindow, glob ? 0 : kLocalRing, att_work_,
                   att_, s, L.k_norm, inv_freq_global_);
  mark(DP::kAttn);
  ec::gemv_q4s(L.wo, kHidden, kHeads * D, att_, o_, s);
  mark(DP::kOproj);
  ec::add_rmsnorm(x_, o_, L.post_attn_norm, kEps, kHidden, s);
  ec::rmsnorm(x_, L.router_scale, 1.0f / std::sqrt(float(kHidden)), kEps, rn_, kHidden, s);
  mark(DP::kPostAttn);
  ec::gemv_f32(L.router_w, kExperts, kHidden, rn_, ex_ + kExLogits, s);
  route_topk(ex_ + kExLogits, L.expert_scale, reinterpret_cast<int*>(ex_ + kExIds), ex_ + kExW, s);
  ec::rmsnorm(x_, L.pre_ffw_norm_2, 1.0f, kEps, ex_ + kExIn, kHidden, s);
  if (publish) ec::hostlink_publish(ex_, kExSize, dh_ex_, dh_flags_, d_io_ + 2, l + 1, s);
  mark(DP::kRouter);
}

void Model::enqueue_dense_and_gpu_experts(int l) {
  cudaStream_t s = s_;
  const LayerWeights& L = w_.layers[l];
  using DP = DecodeProfile;
  if (fused_) {
    ec::gemv_q4s_gate_up_gelu(L.w_gate, L.w_up, kFF, kHidden, x_, L.ffn_norm, kEps, a_, s);
    prof_mark(DP::layer_mark(l, DP::kDenseGateUp));
    ec::gemv_q4s_fused({L.w_down, kHidden, m_}, {}, {}, kFF, a_, nullptr, kEps, 1.0f, s);
  } else {
    ec::rmsnorm(x_, L.ffn_norm, 1.0f, kEps, hm_, kHidden, s);
    ec::gemv_q4s(L.w_gate, kFF, kHidden, hm_, g_, s);
    ec::gemv_q4s(L.w_up, kFF, kHidden, hm_, u_, s);
    ec::gelu_mul(g_, u_, a_, kFF, s);
    prof_mark(DP::layer_mark(l, DP::kDenseGateUp));
    ec::gemv_q4s(L.w_down, kHidden, kFF, a_, m_, s);
  }
  prof_mark(DP::layer_mark(l, DP::kDenseDown));
  moe_gpu(cache_->pool(), cache_->stride(), cache_->slot_map_device() + l * kExperts,
          reinterpret_cast<const int*>(ex_ + kExIds), ex_ + kExIn, act_gpu_, y_gpu_, s);
  prof_mark(DP::layer_mark(l, DP::kGpuExperts));
}

void Model::prof_mark(int slot) {
  if (!prof_capturing_) return;
  if (ahead_mode_ != 2)  // loop graph: double-buffered by sequence parity (the next iteration may already run)
    ec::gpu_timestamp_alt(dh_prof_ + slot, d_io_ + 2, DecodeProfile::kSlots, s_);
  else
    ec::gpu_timestamp(dh_prof_ + slot, s_);
}

static long long now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

void Model::set_decode_profile(bool on, int marker_every) {
  if (!h_prof_) {
    CUDA_CHECK(cudaHostAlloc(&h_prof_, sizeof(unsigned long long) * 2 * DecodeProfile::kSlots, cudaHostAllocMapped));
    std::memset(h_prof_, 0, sizeof(unsigned long long) * 2 * DecodeProfile::kSlots);
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dh_prof_), h_prof_, 0));
    CUDA_CHECK(cudaEventCreate(&prof_up0_));
    CUDA_CHECK(cudaEventCreate(&prof_up1_));
    prof_.gpu = h_prof_;
  }
  prof_on_ = on;
  prof_every_ = on ? std::max(0, marker_every) : 0;
  prof_tok_ = 0;
}

void Model::enqueue_combine(int l) {
  const LayerWeights& L = w_.layers[l];
  ffn_combine(x_, m_, L.post_ffw_norm_1, moe_, y_gpu_, reinterpret_cast<const int*>(ex_ + kExIds), ex_ + kExW,
              cache_->slot_map_device() + l * kExperts, L.post_ffw_norm_2, L.post_ffw_norm, L.layer_scale, s_);
}

void Model::enqueue_head() {
  ec::rmsnorm(x_, w_.out_norm, 1.0f, kEps, h_, kHidden, s_);
  lm_head(h_);
}

void Model::lm_head(const float* h) {
  if (lmhead_prog_ && !need_logits_)
    ec::lm_head_greedy_prog(w_.embed, kVocab, kHidden, h, kLogitCap, ec::lm_head_prog_scratch(lmh_mem_, kVocab), d_key_,
                            d_next_, s_);
  else
    ec::gemv_q6s_softcap_argmax(w_.embed, kVocab, kHidden, h, kLogitCap, logits_, d_key_, d_next_, s_);
}

void Model::set_need_logits(bool on) {
  if (on == need_logits_) return;
  finish_ahead();
  need_logits_ = on;
  if (!lmhead_prog_) return;
  // the LM head is part of the decode graphs: capture them again with the other head
  CUDA_CHECK(cudaStreamSynchronize(s_));
  if (graph_) CUDA_CHECK(cudaGraphExecDestroy(graph_));
  if (graph_prof_) CUDA_CHECK(cudaGraphExecDestroy(graph_prof_));
  graph_ = graph_prof_ = nullptr;
}

int Model::lm_head_survivors() {
  finish_ahead();
  if (!lmhead_prog_ || need_logits_) return -1;
  CUDA_CHECK(cudaStreamSynchronize(s_));
  int n = 0;
  CUDA_CHECK(cudaMemcpy(&n, ec::lm_head_prog_scratch(lmh_mem_, kVocab).last_count, sizeof(int), cudaMemcpyDeviceToHost));
  return n;
}

// ------------------------------------------------------------------ CPU experts
void Model::cpu_experts(int l) {
  const int* ids = reinterpret_cast<const int*>(h_ex_ + kExIds);
  // G4_TRACE_ROUTING=<file>: per decode step and layer, the 8 chosen experts with a GPU-resident flag (analysis only)
  static FILE* trace = [] {
    const char* p = std::getenv("G4_TRACE_ROUTING");
    return p && *p ? std::fopen(p, "w") : nullptr;
  }();
  if (trace) {
    std::fprintf(trace, "%d", l);
    for (int k = 0; k < kTopK; k++) std::fprintf(trace, " %d:%d", ids[k], cache_->slot(l, ids[k]) >= 0 ? 1 : 0);
    std::fputc('\n', trace);
    if (l == kLayers - 1) std::fflush(trace);
  }
  if (adapt_ && adapt_on_)
    for (int k = 0; k < kTopK; k++) adapt_->observe(l * kExperts + ids[k], cache_->slot(l, ids[k]) >= 0);
  const float* wts = h_ex_ + kExW;
  engine::cpu::ExpertWeights ex[kTopK];
  float cw[kTopK];
  int n_cpu = 0;
  for (int k = 0; k < kTopK; k++) {
    if (cache_->slot(l, ids[k]) >= 0) continue;
    ex[n_cpu] = host_expert(l, ids[k]);
    cw[n_cpu++] = wts[k];
  }
  if (prof_on_) prof_.layer[l].cpu0 = now_ns();
  double t = engine::now_ms();
  if (n_cpu > 0) {
    engine::cpu::moe_forward(pool_, h_ex_ + kExIn, n_cpu, ex, cw, h_moe_, moe_scratch_, exact_experts);
  } else {
    std::memset(h_moe_, 0, sizeof(float) * kHidden);
  }
  times.cpu_moe_ms += engine::now_ms() - t;
  if (prof_on_) {
    prof_.layer[l].cpu1 = now_ns();
    prof_.layer[l].n_cpu = n_cpu;
  }
  times.gpu_expert_hits += kTopK - n_cpu;
  times.decode_cpu_experts += n_cpu;
  times.decode_layer_steps++;
  times.expert_total += kTopK;
  if (dump_topk) dump_topk->insert(dump_topk->end(), ids, ids + kTopK);
  if (expert_counts)
    for (int k = 0; k < kTopK; k++) (*expert_counts)[l * kExperts + ids[k]]++;
}

// ------------------------------------------------------------------ eager path (validation, dumps)
int Model::step_eager(int token, int pos, float* logits_out) {
  cudaStream_t s = s_;
  if (adapt_idle_) issue_upload_chunks(chunks_.size());  // eager path: no idle points, copy everything now
  h_io_[0] = token;
  h_io_[1] = pos;
  CUDA_CHECK(cudaMemcpyAsync(d_io_, h_io_, 2 * sizeof(int), cudaMemcpyHostToDevice, s));
  ec::embed_q6s(w_.embed, kHidden, d_io_, std::sqrt(float(kHidden)), x_, s);
  for (int l = 0; l < kLayers; l++) {
    enqueue_attention_and_router(l);
    if (dump_router) {  // x_ holds the post-attention residual r (router input) until enqueue_combine
      size_t off = dump_router->size();
      dump_router->resize(off + kHidden);
      CUDA_CHECK(cudaMemcpyAsync(dump_router->data() + off, x_, sizeof(float) * kHidden, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
    }
    CUDA_CHECK(cudaMemcpyAsync(h_ex_, ex_, sizeof(float) * kExSize, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaEventRecord(ev_router_, s));
    enqueue_dense_and_gpu_experts(l);
    double t0 = engine::now_ms();
    CUDA_CHECK(cudaEventSynchronize(ev_router_));
    times.gpu_wait_ms += engine::now_ms() - t0;
    cpu_experts(l);
    CUDA_CHECK(cudaMemcpyAsync(moe_, h_moe_, sizeof(float) * kHidden, cudaMemcpyHostToDevice, s));
    enqueue_combine(l);
    if (dump) {
      size_t off = dump->size();
      dump->resize(off + kHidden);
      CUDA_CHECK(cudaMemcpyAsync(dump->data() + off, x_, sizeof(float) * kHidden, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
    }
  }
  enqueue_head();
  if (dump_final) {
    const size_t off = dump_final->size();
    dump_final->resize(off + kHidden);
    CUDA_CHECK(cudaMemcpyAsync(dump_final->data() + off, h_, sizeof(float) * kHidden, cudaMemcpyDeviceToHost, s));
  }
  CUDA_CHECK(cudaMemcpyAsync(&h_io_[3], d_next_, sizeof(int), cudaMemcpyDeviceToHost, s));
  if (logits_out) CUDA_CHECK(cudaMemcpyAsync(logits_out, logits_, sizeof(float) * kVocab, cudaMemcpyDeviceToHost, s));
  CUDA_CHECK(cudaStreamSynchronize(s));
  return h_io_[3];
}

// ------------------------------------------------------------------ graph path
// One CUDA graph per token. Per layer the GPU publishes [expert input | routing] into mapped host memory and
// raises flag[0]; the CPU computes the non-resident experts, writes h_moe_ and raises flag[32]; a wait kernel
// in the graph spins on flag[32] and pulls h_moe_ in. Dense MLP + GPU experts run between the two flags.
// Persistent decode loop (ahead_mode_ 1, and 0 = the same graph without launch-ahead): the graph is one WHILE
// conditional node; its body loads the step inputs (token / pos / seq from mapped host memory), copies the staged
// expert slot map (stream-ordered work queued outside the graph would only run after the loop ends), runs one token
// and ends with hostlink_loop_gate, which waits for the host: io[4] = seq + 1 runs the next token (inputs written
// first), -(seq + 1) ends the loop. One launch serves a whole run of greedy tokens; WHILE iterations are ~6 us apart on
// the GPU, separate graph launches ~100 us (with a conditional node in the graph ~165 us; tools/probe/graph_gap.cu).
// ahead_mode_ 2 (legacy): one plain graph launch per token.
cudaGraphExec_t Model::capture_graph(bool markers) {
  cudaGraph_t g, body;
  cudaGraphExec_t exec = nullptr;
  using DP = DecodeProfile;
  prof_capturing_ = markers;
  const bool loop = ahead_mode_ != 2;
  cudaGraphConditionalHandle cond{};
  if (loop) {
    cache_->ensure_staging();  // no allocation while capturing
    CUDA_CHECK(cudaGraphCreate(&g, 0));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&cond, g, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams cp = {};
    cp.type = cudaGraphNodeTypeConditional;
    cp.conditional.handle = cond;
    cp.conditional.type = cudaGraphCondTypeWhile;
    cp.conditional.size = 1;
    cudaGraphNode_t cn;
    CUDA_CHECK(cudaGraphAddNode(&cn, g, nullptr, 0, &cp));
    body = cp.conditional.phGraph_out[0];
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(s_, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    ec::hostlink_load_ints(dh_io_, 3, d_io_, s_);
    cache_->copy_staged_to_device(s_);
  } else {
    CUDA_CHECK(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
    ec::hostlink_load_ints(dh_io_, 3, d_io_, s_);
  }
  prof_mark(DP::kTokStart);
  ec::embed_q6s(w_.embed, kHidden, d_io_, std::sqrt(float(kHidden)), x_, s_);
  prof_mark(DP::kEmbedEnd);
  for (int l = 0; l < kLayers; l++) {
    enqueue_attention_and_router(l, /*publish=*/true);
    enqueue_dense_and_gpu_experts(l);
    ec::hostlink_wait(dh_flags_ + 32, d_io_ + 2, l + 1, dh_moe_, kHidden, moe_, d_err_, s_);
    prof_mark(DP::layer_mark(l, DP::kCpuWait));
    enqueue_combine(l);
  }
  prof_mark(DP::kHeadStart);
  enqueue_head();
  prof_mark(DP::kHeadEnd);
  ec::hostlink_publish(reinterpret_cast<const float*>(d_next_), 1, reinterpret_cast<float*>(dh_io_ + 3), dh_flags_,
                       d_io_ + 2, kTagFinal, s_);
  if (loop) {
    ec::hostlink_loop_gate(dh_io_ + 4, d_io_ + 2, d_err_, cond, s_);
    CUDA_CHECK(cudaStreamEndCapture(s_, &body));
  } else {
    CUDA_CHECK(cudaStreamEndCapture(s_, &g));
  }
  prof_capturing_ = false;
  CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
  CUDA_CHECK(cudaGraphDestroy(g));
  return exec;
}

// Flags only grow (seq * 64 + tag, seq increasing): wait until *flag >= want. With launch-ahead the next token's
// layer-0 publish can overwrite the final-token flag before the host has looked at it.
static void spin_until(volatile int* flag, int want, const char* what) {
  double t0 = engine::now_ms();
  int spins = 0;
  while (*flag - want < 0) {
    _mm_pause();
    if (++spins == 1 << 20) {
      spins = 0;
      ENGINE_CHECK(engine::now_ms() - t0 < 5000, "timed out waiting for GPU (%s, flag %d, want %d)", what, *flag, want);
    }
  }
}

// Launches the decode graph (a new loop, or the legacy per-token graph) for (token, pos) with a new sequence number.
bool Model::launch_graph(int token, int pos) {
  const bool marked = prof_on_ && prof_every_ > 0 && prof_tok_++ % prof_every_ == 0;
  cudaGraphExec_t& exec = marked ? graph_prof_ : graph_;
  if (!exec) exec = capture_graph(marked);
  seq_++;
  volatile int* io = h_io_;
  io[0] = token;
  io[1] = pos;
  io[2] = seq_;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  CUDA_CHECK(cudaGraphLaunch(exec, s_));
  return marked;
}

int Model::step_graph(int token, int pos, float* logits_out, int ahead) {
  volatile int* io = h_io_;
  volatile int* flags = h_flags_;
  if (ahead_pending_) {  // the running loop's next iteration, released at the end of the previous step
    ahead_pending_ = false;
    prof_.marked = ahead_marked_;
    prof_.apply0 = ahead_apply0_;
    prof_.apply1 = ahead_apply1_;
    prof_.launch = ahead_launch_;
  } else {
    if (prof_on_) prof_.launch = now_ns();
    prof_.marked = launch_graph(token, pos);
    if (adapt_idle_ && chunk_next_ < chunks_.size()) issue_upload_chunks(1);  // CPU idle until layer 0's router
  }
  const int seq = seq_;
  if (h_prof_) prof_.gpu = h_prof_ + (ahead_mode_ != 2 ? (seq & 1) * DecodeProfile::kSlots : 0);
  for (int l = 0; l < kLayers; l++) {
    const int want = seq * 64 + l + 1;
    double t0 = engine::now_ms();
    spin_until(&flags[0], want, "router");
    if (prof_on_) prof_.layer[l].seen = now_ns();
    times.gpu_wait_ms += engine::now_ms() - t0;
    cpu_experts(l);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (prof_on_) prof_.layer[l].raised = now_ns();
    flags[32] = want;
    // CPU idle until the next layer's router publish (combine + attention on the GPU): one queued upload chunk
    if (adapt_idle_ && chunk_next_ < chunks_.size()) issue_upload_chunks(1);
  }
  const bool loop = ahead_mode_ != 2;
  // Launch-ahead: the CPU part of this token is done. While the GPU finishes it (last combine + LM head, ~1.4 ms), end
  // the token for the adaptive cache (copies deferred until the GPU is done with it) and stage the next token's slot
  // map, so the loop can go straight on once the greedy token is known. The next iteration runs the same graph, so a
  // change of marker variant (profiling) ends the loop instead.
  bool la = ahead_mode_ == 1 && ahead != kAheadNone && !logits_out && !adapt_idle_ && pos + 1 < max_ctx_;
  if (la && prof_on_ && prof_every_ > 0 && (prof_tok_ % prof_every_ == 0) != prof_.marked) la = false;
  if (la) {
    if (prof_on_) prof_.end0 = now_ns();
    adapt_end_token();
    if (prof_on_) {
      prof_.end1 = now_ns();
      ahead_apply0_ = now_ns();
    }
    adapt_apply(false, /*stage_only=*/true, /*gpu_busy=*/true);
    if (prof_on_) ahead_apply1_ = now_ns();
    ended_ = true;
  }
  double t0 = engine::now_ms();
  spin_until(&flags[0], seq * 64 + kTagFinal, "final token");
  if (prof_on_) prof_.final_seen = now_ns();
  times.gpu_wait_ms += engine::now_ms() - t0;
  int next = io[3];
  if (loop) {
    const bool go = la && !(ahead == kAheadArgmax && (next == kEos || next == kEndOfTurn));
    if (go) {
      const int tok = ahead >= 0 ? ahead : next;
      seq_++;
      prof_tok_++;
      io[0] = tok;
      io[1] = pos + 1;
      io[2] = seq_;
      std::atomic_thread_fence(std::memory_order_seq_cst);
      io[4] = seq_;  // the loop runs the next token
      if (prof_on_) ahead_launch_ = now_ns();
      ahead_pending_ = true;
      ahead_marked_ = prof_.marked;
      ahead_token_ = tok;
      ahead_pos_ = pos + 1;
    } else {
      std::atomic_thread_fence(std::memory_order_seq_cst);
      io[4] = -(seq + 1);  // the loop ends
    }
    if (la) adapt_issue_deferred();  // this token's GPU work is complete: the victims' slots may be overwritten now
  }
  if (logits_out) {
    CUDA_CHECK(cudaStreamSynchronize(s_));
    CUDA_CHECK(cudaMemcpy(logits_out, logits_, sizeof(float) * kVocab, cudaMemcpyDeviceToHost));
  }
  return next;
}

std::string resolve_drafter(const std::string& arg, const std::string& dir) {
  if (arg.empty() || arg == "none") return "";
  if (arg != "auto") return arg;
  const std::string base = dir + "/drafter_qat";
  FILE* f = std::fopen((base + ".index").c_str(), "r");
  if (!f) return "";
  std::fclose(f);
  return base;
}

DraftTarget Model::draft_target() const {
  constexpr int lg = kLayers - 1, ll = kLayers - 2;  // last global (29) and last local (28) layer
  static_assert(is_global(lg) && !is_global(ll));
  return {w_.embed,       kcache_[ll],          vcache_[ll],      kcache_[lg], vcache_[lg], w_.layers[lg].k_norm,
          inv_freq_local_, inv_freq_global_, att_work_, s_};
}

void Model::copy_logits(float* host) {
  finish_ahead();
  CUDA_CHECK(cudaStreamSynchronize(s_));
  CUDA_CHECK(cudaMemcpy(host, logits_, sizeof(float) * kVocab, cudaMemcpyDeviceToHost));
}

// ------------------------------------------------------------------ batched prefill
int Model::prefill(const int* tokens, int n, int p0) {
  ENGINE_CHECK(n > 0 && p0 + n <= max_ctx_, "prefill does not fit the context (%d + %d > %d)", p0, n, max_ctx_);
  finish_ahead();  // a launched-ahead token nobody consumed (its KV entry is overwritten by this prefill if needed)
  if (graph_ || graph_prof_) CUDA_CHECK(cudaStreamSynchronize(s_));
  adapt_apply(true);  // prefill plans with the host map: no uploads in flight, device map current
  enter_prefill_phase();  // arena: the flex slots' memory becomes prefill buffers
  std::vector<float>* dump_all = dump;
  if (dump_all) dump_all->assign(static_cast<size_t>(n) * kLayers * kHidden, 0.0f);
  std::vector<int> topk_all;
  if (dump_topk) topk_all.assign(static_cast<size_t>(n) * kLayers * kTopK, 0);
  std::vector<int>* saved_topk = dump_topk;
  const float* last_row;
  if (prefill_super_ > 0) {
    for (int c0 = 0; c0 < n; c0 += prefill_super_) {
      const int S = std::min(prefill_super_, n - c0);
      dump_topk = saved_topk ? &topk_all : nullptr;
      prefill_super(tokens + c0, S, p0 + c0, dump_all, c0);
    }
    last_row = sp_x_ + static_cast<size_t>((n - 1) % prefill_super_) * kHidden;
  } else {
    alloc_chunk_buffers();
    for (int c0 = 0; c0 < n; c0 += kPrefillChunk) {
      const int T = std::min(kPrefillChunk, n - c0);
      dump_topk = saved_topk ? &topk_all : nullptr;
      prefill_chunk(tokens + c0, T, p0 + c0, dump_all, c0, n);
    }
    last_row = pf_x_ + static_cast<size_t>((n - 1) % kPrefillChunk) * kHidden;
  }
  dump_topk = saved_topk;
  if (saved_topk) saved_topk->insert(saved_topk->end(), topk_all.begin(), topk_all.end());
  // next token from the last row
  ec::rmsnorm(last_row, w_.out_norm, 1.0f, kEps, h_, kHidden, s_);
  lm_head(h_);
  spec_h_ = h_;
  spec_pos_ = p0 + n - 1;
  CUDA_CHECK(cudaMemcpyAsync(&h_io_[3], d_next_, sizeof(int), cudaMemcpyDeviceToHost, s_));
  CUDA_CHECK(cudaStreamSynchronize(s_));
  exit_prefill_phase();  // every prefill kernel and copy has finished (s_ synchronised; the streaming copies and the
                         // CPU-input gathers were consumed by s_ / waited for by the host)
  return h_io_[3];
}

void Model::arena_reserve(void** p, size_t bytes) {
  if (!arena_) {  // separate allocation, as before
    CUDA_CHECK(cudaMalloc(p, bytes));
    CUDA_CHECK(cudaMemset(*p, 0, bytes));
    vram_account(g_vram_tag, bytes);
    return;
  }
  arena_fix_.push_back({p, arena_bytes_});
  arena_bytes_ += (bytes + 255) / 256 * 256;
  vram_account("prefill arena (decode: flex expert slots)", bytes);
}

void Model::enter_prefill_phase() {
  if (!arena_ || in_prefill_phase_) return;
  in_prefill_phase_ = true;
  if (!adapt_) return;  // flex slots only hold experts when the adaptive cache runs
  // adapt_apply(true) has published every upload (none in flight); forget the flex slots' experts and make the device
  // map current before the prefill overwrites their memory (stream-ordered on s_)
  for (int key : adapt_->disable_slots(flex_slots_)) cache_->unassign(key);
  cache_->sync_device_map(s_);
}

void Model::exit_prefill_phase() {
  if (!arena_ || !in_prefill_phase_) return;
  in_prefill_phase_ = false;
  if (adapt_) adapt_->enable_slots(flex_slots_);  // free slots: filled first by the next decode tokens' uploads
}

// ------------------------------------------------------------------ layer-major prefill
void Model::prefill_gemm(const uint8_t* W, int N, int K, const float* A, int M, float* C, cudaStream_t s,
                         bool quantize) {
  if (!prefill_gemm_) {
    ec::gemm_q4s(W, N, K, A, M, C, s);
    return;
  }
  const bool x2 = prefill_gemm_ == 2;
  ENGINE_CHECK(engine::cuda::quant_a_bytes(M, K, x2) <= qa_gen_bytes_, "prefill_gemm: %d x %d exceeds scratch", M, K);
  const engine::cuda::QuantA q = engine::cuda::quant_a_carve(qa_gen_, M, K, x2);
  if (quantize) engine::cuda::quantize_a_int8(A, M, K, K, q, s);  // else: same A as the previous call
  const engine::cuda::GemmQ4Args a{W, 0, 0, static_cast<size_t>(N) * (K / 32) * 16, N, K, A, K, nullptr, C, N};
  engine::cuda::gemm_q4s_i8(a, q, nullptr, 0, M, s);
}

void Model::prefill_super(const int* tokens, const int S, const int pos, std::vector<float>* dump_all,
                          const int dump_t0) {
  cudaStream_t s = s_;
  const size_t P = static_cast<size_t>(prefill_super_) * kTopK;  // metadata layout capacity
  const int n_sub = (S + kPrefillChunk - 1) / kPrefillChunk;
  std::memcpy(hs_toks_, tokens, sizeof(int) * S);
  for (int c = 0; c < n_sub; c++) hs_subpos_[c] = pos + c * kPrefillChunk;
  CUDA_CHECK(cudaMemcpyAsync(sp_toks_, hs_toks_, sizeof(int) * S, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(sp_subpos_, hs_subpos_, sizeof(int) * n_sub, cudaMemcpyHostToDevice, s));
  ec::embed_q6s_rows(w_.embed, kHidden, sp_toks_, S, std::sqrt(float(kHidden)), sp_x_, s);
  std::vector<float> layer_out;

  // G4_PROFILE=1: GPU time per stage, summed over layers (events on the compute stream between stages)
  static const int prof_level = [] {
    const char* v = std::getenv("G4_PROFILE");
    return v ? std::atoi(v) : 0;
  }();
  const bool prof = prof_level >= 1;
  // G4_PROFILE=2: also the expert-wave sub-steps (events between every kernel) and task-size statistics
  enum { kPcieWait, kGuRes, kGuStr, kAct, kDnRes, kDnStr, kScatter, kSub };
  static const char* sub_names[kSub] = {"PCIe wait",     "gate|up GEMM resident",
                                        "gate|up GEMM streamed",  "gelu + quantize", "down GEMM resident",
                                        "down GEMM streamed",     "scatter"};
  static std::vector<cudaEvent_t> sub_ev;
  std::vector<int> sub_cat;  // interval i (sub_ev[i] -> sub_ev[i + 1]) belongs to category sub_cat[i]
  size_t sub_n = 0;
  auto sub_tick = [&](int cat_before) {  // record an event; the interval since the previous one is cat_before
    if (prof_level < 2) return;
    if (sub_n == sub_ev.size()) {
      sub_ev.emplace_back();
      CUDA_CHECK(cudaEventCreate(&sub_ev.back()));
    }
    CUDA_CHECK(cudaEventRecord(sub_ev[sub_n], s));
    if (sub_n > 0) sub_cat.push_back(cat_before);
    sub_n++;
  };
  struct TaskStats {
    uint64_t experts_res = 0, experts_str = 0, pairs = 0, tasks = 0, rows16 = 0, small = 0;
  } tstat;
  constexpr int kStages = 5;
  static std::vector<cudaEvent_t> pev;
  if (prof && pev.empty()) {
    pev.resize(kLayers * (kStages + 1));
    for (auto& e : pev) CUDA_CHECK(cudaEventCreate(&e));
  }
  auto mark = [&](int l, int k) {
    if (prof) CUDA_CHECK(cudaEventRecord(pev[l * (kStages + 1) + k], s));
  };
  const StepTimes t_before = times;

  for (int l = 0; l < kLayers; l++) {
    const LayerWeights& L = w_.layers[l];
    const int D = head_dim(l), nkv = kv_heads(l);
    const bool glob = is_global(l);
    mark(l, 0);
    // ---- attention, per 256-token sub-chunk ----
    for (int c = 0; c < n_sub; c++) {
      const int o = c * kPrefillChunk, T = std::min(kPrefillChunk, S - o);
      float* x = sp_x_ + static_cast<size_t>(o) * kHidden;
      const int* d_pos = sp_subpos_ + c;
      ec::rmsnorm(x, L.attn_norm, 1.0f, kEps, pf_h_, kHidden, s, T);
      prefill_gemm(L.wq, kHeads * D, kHidden, pf_h_, T, pf_q_, s);
      prefill_gemm(L.wk, nkv * D, kHidden, pf_h_, T, pf_k_, s, /*quantize=*/false);
      if (!glob) prefill_gemm(L.wv, nkv * D, kHidden, pf_h_, T, pf_v_, s, /*quantize=*/false);
      qkv_norm_rope(pf_q_, pf_k_, glob ? pf_k_ : pf_v_, L.q_norm, L.k_norm, glob ? inv_freq_global_ : inv_freq_local_,
                    d_pos, D, nkv, pf_q_, kcache_[l], vcache_[l], glob ? 0 : kLocalRing, s, T);
      attention_prefill(pf_q_, kcache_[l], vcache_[l], d_pos, T, D, nkv, glob ? 0 : kWindow, glob ? 0 : kLocalRing,
                        pf_att_, s, L.k_norm, inv_freq_global_);
      prefill_gemm(L.wo, kHidden, kHeads * D, pf_att_, T, pf_o_, s);
      ec::add_rmsnorm(x, pf_o_, L.post_attn_norm, kEps, kHidden, s, T);
    }
    mark(l, 1);
    // ---- routing + expert inputs for the whole super-chunk (row-wise stages per sub-chunk); ids -> host ----
    // low-precision backend: the expert inputs are kept quantized (qa_he_) for the waves
    const bool lowp = prefill_gemm_ != 0, x2 = prefill_gemm_ == 2;
    engine::cuda::QuantA q_he;
    if (lowp) q_he = engine::cuda::quant_a_carve(qa_he_, S, kHidden, x2);
    for (int o = 0; o < S; o += kSuperSub) {
      const int T = std::min(kSuperSub, S - o);
      const float* x = sp_x_ + static_cast<size_t>(o) * kHidden;
      ec::rmsnorm(x, L.router_scale, 1.0f / std::sqrt(float(kHidden)), kEps, sp_h_, kHidden, s, T);
      ec::gemm_f32(L.router_w, kExperts, kHidden, sp_h_, T, sp_logit_ + static_cast<size_t>(o) * kExperts, s);
      // (int8 backends: fp32 expert inputs only transiently, in sp_h_ once the router GEMM has read it)
      float* he = lowp ? sp_h_ : sp_he_ + static_cast<size_t>(o) * kHidden;
      ec::rmsnorm(x, L.pre_ffw_norm_2, 1.0f, kEps, he, kHidden, s, T);
      if (lowp) engine::cuda::quantize_a_int8(he, T, kHidden, kHidden, engine::cuda::quant_a_rows(q_he, o), s);
    }
    route_topk(sp_logit_, L.expert_scale, sp_ids_, sp_w_, s, S);
    CUDA_CHECK(cudaMemcpyAsync(hs_ids_, sp_ids_, sizeof(int) * S * kTopK, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(hs_w_, sp_w_, sizeof(float) * S * kTopK, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaEventRecord(ev_router_, s));
    mark(l, 2);
    // ---- dense MLP for all tokens while the host plans the experts ----
    for (int o = 0; o < S; o += kSuperSub) {
      const int T = std::min(kSuperSub, S - o);
      ec::rmsnorm(sp_x_ + static_cast<size_t>(o) * kHidden, L.ffn_norm, 1.0f, kEps, sp_h_, kHidden, s, T);
      prefill_gemm(L.w_gate, kFF, kHidden, sp_h_, T, sp_g_, s);
      prefill_gemm(L.w_up, kFF, kHidden, sp_h_, T, sp_u_, s, /*quantize=*/false);
      ec::gelu_mul(sp_g_, sp_u_, sp_a_, T * kFF, s);
      prefill_gemm(L.w_down, kHidden, kFF, sp_a_, T, sp_m_ + static_cast<size_t>(o) * kHidden, s);
    }
    mark(l, 3);
    CUDA_CHECK(cudaMemsetAsync(sp_gmoe_, 0, sizeof(float) * S * kHidden, s));
    double t0 = engine::now_ms();
    CUDA_CHECK(cudaEventSynchronize(ev_router_));
    times.gpu_wait_ms += engine::now_ms() - t0;

    // ---- group (token, k) pairs by expert ----
    std::vector<std::vector<std::pair<int, float>>> by_expert(kExperts);  // (token, weight)
    for (int t = 0; t < S; t++)
      for (int k = 0; k < kTopK; k++) by_expert[hs_ids_[t * kTopK + k]].push_back({t, hs_w_[t * kTopK + k]});
    if (dump_topk)
      for (int t = 0; t < S; t++)
        std::copy(hs_ids_ + t * kTopK, hs_ids_ + (t + 1) * kTopK,
                  dump_topk->begin() + ((static_cast<size_t>(dump_t0) + t) * kLayers + l) * kTopK);

    // ---- schedule non-resident experts: CPU vs streamed (LPT, both sides finish together) ----
    // CPU cost per (expert, token) pair is measured online (cpu_pair_ms_, EMA); PCIe cost per streamed expert fixed
    constexpr double kCpuBwMs = 0.11, kStreamMs = 0.21;
    std::vector<int> resident, streamed, on_cpu;
    std::vector<int> nonres;
    for (int e = 0; e < kExperts; e++) {
      if (by_expert[e].empty()) continue;
      if (expert_counts) (*expert_counts)[l * kExperts + e] += by_expert[e].size();
      times.expert_total += by_expert[e].size();
      if (cache_->slot(l, e) >= 0) {
        resident.push_back(e);
        times.gpu_expert_hits += by_expert[e].size();
      } else {
        nonres.push_back(e);
      }
    }
    auto cpu_ms = [&](int e) { return std::max(kCpuBwMs, cpu_pair_ms_ * by_expert[e].size()); };
    std::sort(nonres.begin(), nonres.end(), [&](int a, int b) { return cpu_ms(a) > cpu_ms(b); });
    {
      double cpu_t = 0, gpu_t = 0;
      const bool can_stream = cache_->staging_slots() >= 2 && !exact_experts;
      for (int e : nonres) {
        if (can_stream && host_->pinned(l, e) && gpu_t + kStreamMs < cpu_t + cpu_ms(e)) {
          streamed.push_back(e);
          gpu_t += kStreamMs;
        } else {
          on_cpu.push_back(e);
          cpu_t += cpu_ms(e);
        }
      }
    }
    times.streamed_experts += streamed.size();
    times.cpu_experts += on_cpu.size();

    // ---- CPU expert inputs: only the rows of tokens routed to CPU experts (ascending token order), recomputed from
    // the residual on aux_s_ (high priority: the CPU should not wait behind the dense MLP) ----
    std::vector<int> cpu_row(S, -1);  // token -> compact row
    int n_cpu_rows = 0;
    for (int e : on_cpu)
      for (const auto& tw : by_expert[e]) cpu_row[tw.first] = 0;
    for (int t = 0; t < S; t++)
      if (cpu_row[t] == 0) {
        cpu_row[t] = n_cpu_rows;
        hs_cpu_rows_[n_cpu_rows++] = t;
      }
    if (n_cpu_rows > 0) {
      CUDA_CHECK(cudaStreamWaitEvent(aux_s_, ev_router_, 0));
      CUDA_CHECK(cudaMemcpyAsync(sp_cpu_rows_, hs_cpu_rows_, sizeof(int) * n_cpu_rows, cudaMemcpyHostToDevice, aux_s_));
      for (int o = 0; o < n_cpu_rows; o += kCpuIoRows) {
        const int T = std::min(kCpuIoRows, n_cpu_rows - o);
        ec::rmsnorm_gather(sp_x_, sp_cpu_rows_ + o, L.pre_ffw_norm_2, 1.0f, kEps, sp_cpu_io_, kHidden, aux_s_, T);
        CUDA_CHECK(cudaMemcpyAsync(hs_he_ + static_cast<size_t>(o) * kHidden, sp_cpu_io_, sizeof(float) * T * kHidden,
                                   cudaMemcpyDeviceToHost, aux_s_));
      }
      CUDA_CHECK(cudaEventRecord(ev_cpu_in_, aux_s_));
    }

    // ---- GPU waves: resident experts first, then streamed ones through two halves of the staging slots ----
    struct Wave {
      int g0, g1;        // gather / pair range (layer-wide pair indices)
      int t0, t1;        // task range
      int u0, u1;        // unique-token range (uoff has one extra entry per wave)
      int half;          // staging half (-1: resident only)
      std::vector<std::pair<int, int>> copies;  // (expert, staging slot)
    };
    std::vector<Wave> waves;
    int* M = hw_meta_;
    int* g_gather = M + MetaLayout::gather(P);
    int* g_plist = M + MetaLayout::plist(P);
    float* g_pw = reinterpret_cast<float*>(M + MetaLayout::pw(P));
    int* g_utok = M + MetaLayout::utok(P);
    int* g_uoff = M + MetaLayout::uoff(P);
    auto* g_tasks = reinterpret_cast<engine::cuda::GemmTask*>(M + MetaLayout::tasks(P));
    int n_pairs = 0, n_tasks = 0, n_u = 0, n_uoff = 0, streamed_waves = 0;
    const int half_slots = cache_->staging_slots() / 2;
    auto make_waves = [&](const std::vector<int>& experts, bool stream) {
      size_t i = 0;
      int off = 0;  // pairs of experts[i] already placed in earlier waves
      while (i < experts.size()) {
        Wave w{n_pairs, 0, n_tasks, 0, n_u, 0, stream ? (streamed_waves & 1) : -1, {}};
        const int wave_idx = static_cast<int>(waves.size());
        int wave_pairs = 0, used_slots = 0;
        std::vector<std::pair<int, float>> pairs;  // (token, weight) in wave pair-row order
        while (i < experts.size()) {
          const int e = experts[i];
          const auto& v = by_expert[e];
          const int rem = static_cast<int>(v.size()) - off, room = kWavePairs - wave_pairs;
          // an expert stays in one wave unless it has more pairs than a whole wave (super-chunks > kWavePairs
          // tokens): then it fills the rest of this wave and continues in the next (a streamed one is copied into
          // each wave's staging half)
          if (room <= 0 || (wave_pairs > 0 && rem > room && rem <= kWavePairs)) break;
          if (stream && used_slots == half_slots) break;
          const int take = std::min(rem, room);
          const int slot = stream ? cache_->staging_slot(w.half * half_slots + used_slots++) : cache_->slot(l, e);
          if (stream) w.copies.push_back({e, slot});
          const int start = wave_pairs;
          for (int j = off; j < off + take; j++) {
            g_gather[n_pairs++] = v[j].first;
            pairs.push_back(v[j]);
          }
          for (int o = 0; o < take; o += engine::cuda::kGemmBM)
            g_tasks[n_tasks++] = {slot, start + o, std::min<int>(engine::cuda::kGemmBM, take - o), start + o};
          wave_pairs += take;
          off += take;
          if (off == static_cast<int>(v.size())) {
            i++;
            off = 0;
          }
        }
        // deterministic scatter: per unique token, its pair rows in expert order
        std::vector<int> order(pairs.size());
        for (size_t r = 0; r < pairs.size(); r++) order[r] = static_cast<int>(r);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pairs[a].first < pairs[b].first; });
        int base_list = w.g0;  // plist / pw share the pair index space
        for (size_t k = 0; k < order.size(); k++) {
          const int r = order[k];
          if (k == 0 || pairs[r].first != pairs[order[k - 1]].first) {
            g_utok[n_u++] = pairs[r].first;
            g_uoff[n_uoff++] = static_cast<int>(k);
          }
          g_plist[base_list + k] = r;
          g_pw[base_list + k] = pairs[r].second;
        }
        g_uoff[n_uoff++] = static_cast<int>(order.size());
        w.g1 = n_pairs;
        w.t1 = n_tasks;
        w.u1 = n_u;
        (void)wave_idx;
        waves.push_back(std::move(w));
        if (stream) streamed_waves++;
        ENGINE_CHECK(static_cast<int>(waves.size()) <= kMaxWaves, "too many expert waves");
      }
    };
    make_waves(resident, false);
    make_waves(streamed, true);
    // uoff entries: wave k's uoff block starts at (u0 + k) since every wave adds one terminating entry
    if (n_pairs > 0)
      CUDA_CHECK(cudaMemcpyAsync(wv_meta_, hw_meta_, sizeof(int) * MetaLayout::ints(P), cudaMemcpyHostToDevice, s));

    // ---- enqueue: copies on the copy stream (double-buffered staging halves), GEMMs on the compute stream ----
    {
      // low-precision backend: every wave gathers its rows of the quantized expert inputs (q_he)
      if (prof_level >= 2) {
        tstat.experts_res += resident.size();
        tstat.experts_str += streamed.size();
        for (int e : resident) {
          const int n = static_cast<int>(by_expert[e].size());
          tstat.pairs += n;
          tstat.tasks += (n + engine::cuda::kGemmBM - 1) / engine::cuda::kGemmBM;
          tstat.rows16 += (n + 15) / 16 * 16;
          tstat.small += n <= 16;
        }
        for (int e : streamed) {
          const int n = static_cast<int>(by_expert[e].size());
          tstat.pairs += n;
          tstat.tasks += (n + engine::cuda::kGemmBM - 1) / engine::cuda::kGemmBM;
          tstat.rows16 += (n + 15) / 16 * 16;
          tstat.small += n <= 16;
        }
      }
      sub_tick(-1);  // the interval since the previous layer's last wave is not counted
      const int* d_gather = wv_meta_ + MetaLayout::gather(P);
      const int* d_plist = wv_meta_ + MetaLayout::plist(P);
      const float* d_pw = reinterpret_cast<const float*>(wv_meta_ + MetaLayout::pw(P));
      const int* d_utok = wv_meta_ + MetaLayout::utok(P);
      const int* d_uoff = wv_meta_ + MetaLayout::uoff(P);
      const auto* d_tasks = reinterpret_cast<const engine::cuda::GemmTask*>(wv_meta_ + MetaLayout::tasks(P));
      for (size_t k = 0; k < waves.size(); k++) {
        const Wave& w = waves[k];
        if (w.half >= 0) {
          CUDA_CHECK(cudaStreamWaitEvent(copy_s_, ev_half_free_[w.half], 0));
          for (auto [e, slot] : w.copies)
            CUDA_CHECK(cudaMemcpyAsync(cache_->slot_ptr(slot), host_->get(l, e), kExpertBytes,
                                       cudaMemcpyHostToDevice, copy_s_));
          CUDA_CHECK(cudaEventRecord(ev_wave_[k], copy_s_));
          CUDA_CHECK(cudaStreamWaitEvent(s, ev_wave_[k], 0));
        }
        sub_tick(kPcieWait);
        const bool str = w.half >= 0;
        const int np = w.g1 - w.g0;
        engine::cuda::GemmQ4Args gu{cache_->pool(), cache_->stride(), kGuQs, kGuD, 2 * kExpertFF, kHidden,
                                    sp_he_, kHidden, d_gather + w.g0, wv_act_, 2 * kExpertFF};
        if (lowp) engine::cuda::gemm_q4s_i8(gu, q_he, d_tasks + w.t0, w.t1 - w.t0, np, s);
        else engine::cuda::gemm_q4s_tasks(gu, d_tasks + w.t0, w.t1 - w.t0, s);
        sub_tick(str ? kGuStr : kGuRes);
        ec::gelu_mul_split(wv_act_, kExpertFF, np, wv_aflat_, s);
        engine::cuda::GemmQ4Args dn{cache_->pool(), cache_->stride(), kDnQs, kDnD, kHidden, kExpertFF,
                                    wv_aflat_, kExpertFF, nullptr, wv_y_, kHidden};
        if (lowp) {
          const engine::cuda::QuantA q_act = engine::cuda::quant_a_carve(qa_gen_, np, kExpertFF, x2);
          engine::cuda::quantize_a_int8(wv_aflat_, np, kExpertFF, kExpertFF, q_act, s);
          sub_tick(kAct);
          engine::cuda::gemm_q4s_i8(dn, q_act, d_tasks + w.t0, w.t1 - w.t0, np, s);
        } else {
          sub_tick(kAct);
          engine::cuda::gemm_q4s_tasks(dn, d_tasks + w.t0, w.t1 - w.t0, s);
        }
        sub_tick(str ? kDnStr : kDnRes);
        moe_wave_scatter(wv_y_, d_utok + w.u0, d_uoff + w.u0 + static_cast<int>(k), d_plist + w.g0, d_pw + w.g0,
                         w.u1 - w.u0, sp_gmoe_, s);
        sub_tick(kScatter);
        if (w.half >= 0) CUDA_CHECK(cudaEventRecord(ev_half_free_[w.half], s));
      }
    }

    mark(l, 4);
    // ---- CPU: the remaining non-resident experts over all of the super-chunk's tokens ----
    {
      std::vector<int> cpu_tok;
      std::vector<float> cpu_w;
      std::vector<int> off;
      for (int e : on_cpu) {
        off.push_back(static_cast<int>(cpu_tok.size()));
        for (const auto& [t, wt] : by_expert[e]) {
          cpu_tok.push_back(cpu_row[t]);  // compact row of hs_he_ / hs_cmoe_
          cpu_w.push_back(wt);
        }
      }
      off.push_back(static_cast<int>(cpu_tok.size()));
      std::vector<engine::cpu::ExpertJob> jobs;
      for (size_t j = 0; j < on_cpu.size(); j++)
        jobs.push_back({host_expert(l, on_cpu[j]), cpu_tok.data() + off[j], cpu_w.data() + off[j], off[j + 1] - off[j]});
      static const bool sync_before_cpu = [] {  // debug: serialise GPU and CPU work to measure interference
        const char* v = std::getenv("G4_SYNC_BEFORE_CPU");
        return v && *v == '1';
      }();
      if (sync_before_cpu) {
        CUDA_CHECK(cudaStreamSynchronize(s));
        CUDA_CHECK(cudaStreamSynchronize(copy_s_));
      }
      if (n_cpu_rows > 0) {
        const double t0w = engine::now_ms();
        CUDA_CHECK(cudaEventSynchronize(ev_cpu_in_));
        times.gpu_wait_ms += engine::now_ms() - t0w;
      }
      double t1 = engine::now_ms();
      engine::cpu::moe_forward_batched(pool_, hs_he_, n_cpu_rows, jobs.data(), static_cast<int>(jobs.size()), hs_cmoe_,
                                       sp_scratch_, exact_experts);
      const double dt = engine::now_ms() - t1;
      times.cpu_moe_ms += dt;
      // update the measured CPU cost per (expert, token) pair; only batches with real compute load are informative
      const double pairs = static_cast<double>(cpu_tok.size());
      if (pairs >= 4 * jobs.size() && pairs > 0) cpu_pair_ms_ = 0.7 * cpu_pair_ms_ + 0.3 * (dt / pairs);
    }
    // CPU results (compact rows) added into the GPU expert sum: gmoe + cmoe == cmoe + gmoe, bitwise
    for (int o = 0; o < n_cpu_rows; o += kCpuIoRows) {
      const int T = std::min(kCpuIoRows, n_cpu_rows - o);
      CUDA_CHECK(cudaMemcpyAsync(sp_cpu_io_, hs_cmoe_ + static_cast<size_t>(o) * kHidden, sizeof(float) * T * kHidden,
                                 cudaMemcpyHostToDevice, s));
      ec::add_rows_scatter(sp_gmoe_, sp_cpu_rows_ + o, sp_cpu_io_, kHidden, s, T);
    }
    ffn_combine_rows2(sp_x_, sp_m_, L.post_ffw_norm_1, nullptr, sp_gmoe_, L.post_ffw_norm_2, L.post_ffw_norm,
                      L.layer_scale, S, s);
    mark(l, 5);
    if (dump_all) {
      layer_out.resize(static_cast<size_t>(S) * kHidden);
      CUDA_CHECK(cudaMemcpyAsync(layer_out.data(), sp_x_, sizeof(float) * S * kHidden, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      for (int t = 0; t < S; t++)
        std::copy(layer_out.begin() + static_cast<size_t>(t) * kHidden, layer_out.begin() + (t + 1) * kHidden,
                  dump_all->begin() + ((static_cast<size_t>(dump_t0) + t) * kLayers + l) * kHidden);
    }
  }
  if (prof) {
    CUDA_CHECK(cudaStreamSynchronize(s));
    double st[kStages] = {};
    for (int l = 0; l < kLayers; l++)
      for (int k = 0; k < kStages; k++) {
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, pev[l * (kStages + 1) + k], pev[l * (kStages + 1) + k + 1]));
        st[k] += ms;
      }
    std::fprintf(stderr,
                 "[profile] super-chunk %d tok: GPU attention %.1f | routing %.1f | dense MLP %.1f | expert waves "
                 "(incl. PCIe waits) %.1f | wait for CPU + combine %.1f ms;  CPU experts %.1f ms\n",
                 S, st[0], st[1], st[2], st[3], st[4], times.cpu_moe_ms - t_before.cpu_moe_ms);
    if (prof_level >= 2 && sub_n > 1) {
      double sub[kSub] = {};
      for (size_t i = 0; i + 1 < sub_n; i++) {
        if (sub_cat[i] < 0) continue;
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, sub_ev[i], sub_ev[i + 1]));
        sub[sub_cat[i]] += ms;
      }
      std::fprintf(stderr, "[profile2] super-chunk %d tok:", S);
      for (int k = 0; k < kSub; k++) std::fprintf(stderr, " %s %.1f |", sub_names[k], sub[k]);
      std::fprintf(stderr,
                   " experts resident %llu streamed %llu, pairs %llu, tasks %llu, rows16 %llu, experts<=16 tok %llu\n",
                   (unsigned long long)tstat.experts_res, (unsigned long long)tstat.experts_str,
                   (unsigned long long)tstat.pairs, (unsigned long long)tstat.tasks,
                   (unsigned long long)tstat.rows16, (unsigned long long)tstat.small);
    }
  }
}

// ------------------------------------------------------------------ chunk-major prefill
void Model::prefill_chunk(const int* tokens, int T, int pos, std::vector<float>* dump_all, int dump_t0,
                          int dump_total) {
  cudaStream_t s = s_;
  namespace ec = engine::cuda;
  std::memcpy(hp_toks_, tokens, sizeof(int) * T);
  h_io_[1] = pos;
  CUDA_CHECK(cudaMemcpyAsync(pf_toks_, hp_toks_, sizeof(int) * T, cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(d_io_ + 1, &h_io_[1], sizeof(int), cudaMemcpyHostToDevice, s));
  const int* d_pos = d_io_ + 1;
  ec::embed_q6s_rows(w_.embed, kHidden, pf_toks_, T, std::sqrt(float(kHidden)), pf_x_, s);
  std::vector<float> layer_out;

  for (int l = 0; l < kLayers; l++) {
    const LayerWeights& L = w_.layers[l];
    const int D = head_dim(l), nkv = kv_heads(l);
    const bool glob = is_global(l);
    // ---- attention ----
    ec::rmsnorm(pf_x_, L.attn_norm, 1.0f, kEps, pf_h_, kHidden, s, T);
    ec::gemm_q4s(L.wq, kHeads * D, kHidden, pf_h_, T, pf_q_, s);
    ec::gemm_q4s(L.wk, nkv * D, kHidden, pf_h_, T, pf_k_, s);
    if (!glob) ec::gemm_q4s(L.wv, nkv * D, kHidden, pf_h_, T, pf_v_, s);
    qkv_norm_rope(pf_q_, pf_k_, glob ? pf_k_ : pf_v_, L.q_norm, L.k_norm, glob ? inv_freq_global_ : inv_freq_local_,
                  d_pos, D, nkv, pf_q_, kcache_[l], vcache_[l], glob ? 0 : kLocalRing, s, T);
    attention_prefill(pf_q_, kcache_[l], vcache_[l], d_pos, T, D, nkv, glob ? 0 : kWindow, glob ? 0 : kLocalRing,
                      pf_att_, s, L.k_norm, inv_freq_global_);
    ec::gemm_q4s(L.wo, kHidden, kHeads * D, pf_att_, T, pf_o_, s);
    ec::add_rmsnorm(pf_x_, pf_o_, L.post_attn_norm, kEps, kHidden, s, T);
    // ---- routing + expert inputs -> host ----
    ec::rmsnorm(pf_x_, L.router_scale, 1.0f / std::sqrt(float(kHidden)), kEps, pf_rn_, kHidden, s, T);
    ec::gemm_f32(L.router_w, kExperts, kHidden, pf_rn_, T, pf_logit_, s);
    route_topk(pf_logit_, L.expert_scale, pf_ids_, pf_w_, s, T);
    ec::rmsnorm(pf_x_, L.pre_ffw_norm_2, 1.0f, kEps, pf_he_, kHidden, s, T);
    CUDA_CHECK(cudaMemcpyAsync(hp_ids_, pf_ids_, sizeof(int) * T * kTopK, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(hp_w_, pf_w_, sizeof(float) * T * kTopK, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(hp_he_, pf_he_, sizeof(float) * T * kHidden, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaEventRecord(ev_router_, s));
    // ---- dense MLP on the GPU while the host groups tokens by expert ----
    ec::rmsnorm(pf_x_, L.ffn_norm, 1.0f, kEps, pf_hm_, kHidden, s, T);
    ec::gemm_q4s(L.w_gate, kFF, kHidden, pf_hm_, T, pf_g_, s);
    ec::gemm_q4s(L.w_up, kFF, kHidden, pf_hm_, T, pf_u_, s);
    ec::gelu_mul(pf_g_, pf_u_, pf_a_, T * kFF, s);
    ec::gemm_q4s(L.w_down, kHidden, kFF, pf_a_, T, pf_m_, s);
    double t0 = engine::now_ms();
    CUDA_CHECK(cudaEventSynchronize(ev_router_));
    times.gpu_wait_ms += engine::now_ms() - t0;

    // ---- group (token, k) pairs by expert ----
    std::vector<std::vector<std::pair<int, int>>> by_expert(kExperts);  // (token, k)
    for (int t = 0; t < T; t++)
      for (int k = 0; k < kTopK; k++) by_expert[hp_ids_[t * kTopK + k]].push_back({t, k});
    if (dump_topk)
      for (int t = 0; t < T; t++)
        std::copy(hp_ids_ + t * kTopK, hp_ids_ + (t + 1) * kTopK,
                  dump_topk->begin() + ((static_cast<size_t>(dump_t0) + t) * kLayers + l) * kTopK);

    // ---- schedule non-resident experts: CPU vs. streamed over PCIe into GPU staging slots ----
    // Longest-processing-time first onto whichever side finishes earlier. CPU cost: RAM-bound for few tokens,
    // compute-bound for many; streaming cost: one PCIe copy (GPU compute is negligible next to it).
    constexpr double kCpuBwMs = 0.11, kStreamMs = 0.21;
    std::vector<int> nonres;
    for (int e = 0; e < kExperts; e++)
      if (!by_expert[e].empty() && cache_->slot(l, e) < 0) nonres.push_back(e);
    auto cpu_ms = [&](int e) { return std::max(kCpuBwMs, cpu_pair_ms_ * by_expert[e].size()); };
    std::sort(nonres.begin(), nonres.end(), [&](int a, int b) { return cpu_ms(a) > cpu_ms(b); });
    std::vector<int> stream_slot(kExperts, -1);
    {
      double cpu_t = 0, gpu_t = 0;
      int used = 0;
      for (int e : nonres) {
        if (used < cache_->staging_slots() && host_->pinned(l, e) && !exact_experts &&
            gpu_t + kStreamMs < cpu_t + cpu_ms(e)) {
          stream_slot[e] = cache_->staging_slot(used++);
          gpu_t += kStreamMs;
        } else {
          cpu_t += cpu_ms(e);
        }
      }
    }
    // copies for streamed experts (copy stream; staging slots are free once the previous layer's GEMMs finished)
    int n_streamed = 0;
    CUDA_CHECK(cudaStreamWaitEvent(copy_s_, ev_staging_free_, 0));
    for (int e : nonres)
      if (stream_slot[e] >= 0) {
        CUDA_CHECK(cudaMemcpyAsync(cache_->slot_ptr(stream_slot[e]), host_->get(l, e), kExpertBytes,
                                   cudaMemcpyHostToDevice, copy_s_));
        n_streamed++;
      }
    CUDA_CHECK(cudaEventRecord(ev_copy_done_, copy_s_));
    times.streamed_experts += n_streamed;

    // ---- build GPU tasks (resident first, then streamed) and CPU jobs ----
    auto* tasks = static_cast<engine::cuda::GemmTask*>(hp_tasks_);
    int n_tasks = 0, n_pairs = 0;
    std::vector<int> cpu_tok, cpu_off;
    std::vector<float> cpu_w;
    std::vector<engine::cpu::ExpertJob> jobs;
    std::vector<int> job_expert;
    auto add_gpu = [&](int e, int slot) {
      const auto& v = by_expert[e];
      const int start = n_pairs;
      for (auto [t, k] : v) {
        hp_gather_[n_pairs] = t;
        hp_flat_[t * kTopK + k] = n_pairs;
        n_pairs++;
      }
      for (int o = 0; o < static_cast<int>(v.size()); o += engine::cuda::kGemmBM)
        tasks[n_tasks++] = {slot, start + o, std::min<int>(engine::cuda::kGemmBM, static_cast<int>(v.size()) - o),
                            start + o};
    };
    for (int e = 0; e < kExperts; e++) {
      const auto& v = by_expert[e];
      if (v.empty()) continue;
      if (expert_counts) (*expert_counts)[l * kExperts + e] += v.size();
      times.expert_total += v.size();
      if (cache_->slot(l, e) >= 0) {
        times.gpu_expert_hits += v.size();
        add_gpu(e, cache_->slot(l, e));
      }
    }
    const int n_res_tasks = n_tasks;
    for (int e : nonres)
      if (stream_slot[e] >= 0) add_gpu(e, stream_slot[e]);
    for (int e = 0; e < kExperts; e++) {
      if (by_expert[e].empty() || cache_->slot(l, e) >= 0 || stream_slot[e] >= 0) continue;
      job_expert.push_back(e);
      cpu_off.push_back(static_cast<int>(cpu_tok.size()));
      for (auto [t, k] : by_expert[e]) {
        hp_flat_[t * kTopK + k] = -1;
        cpu_tok.push_back(t);
        cpu_w.push_back(hp_w_[t * kTopK + k]);
      }
    }
    cpu_off.push_back(static_cast<int>(cpu_tok.size()));
    for (size_t j = 0; j < job_expert.size(); j++)
      jobs.push_back({host_expert(l, job_expert[j]), cpu_tok.data() + cpu_off[j], cpu_w.data() + cpu_off[j],
                      cpu_off[j + 1] - cpu_off[j]});
    times.cpu_experts += jobs.size();

    // ---- GPU: resident + streamed experts as grouped GEMMs ----
    CUDA_CHECK(cudaMemcpyAsync(pf_flat_, hp_flat_, sizeof(int) * T * kTopK, cudaMemcpyHostToDevice, s));
    if (n_tasks > 0) {
      CUDA_CHECK(cudaMemcpyAsync(pf_gather_, hp_gather_, sizeof(int) * n_pairs, cudaMemcpyHostToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(pf_tasks_, hp_tasks_, sizeof(engine::cuda::GemmTask) * n_tasks,
                                 cudaMemcpyHostToDevice, s));
      auto* dtasks = static_cast<const engine::cuda::GemmTask*>(pf_tasks_);
      engine::cuda::GemmQ4Args gu{cache_->pool(), cache_->stride(), kGuQs, kGuD, 2 * kExpertFF, kHidden,
                                  pf_he_, kHidden, pf_gather_, pf_act_, 2 * kExpertFF};
      engine::cuda::gemm_q4s_tasks(gu, dtasks, n_res_tasks, s);                       // resident: start now
      CUDA_CHECK(cudaStreamWaitEvent(s, ev_copy_done_, 0));                           // streamed: after copies
      engine::cuda::gemm_q4s_tasks(gu, dtasks + n_res_tasks, n_tasks - n_res_tasks, s);
      ec::gelu_mul_split(pf_act_, kExpertFF, n_pairs, pf_aflat_, s);
      engine::cuda::GemmQ4Args dn{cache_->pool(), cache_->stride(), kDnQs, kDnD, kHidden, kExpertFF,
                                  pf_aflat_, kExpertFF, nullptr, pf_y_, kHidden};
      engine::cuda::gemm_q4s_tasks(dn, dtasks, n_tasks, s);
    }
    CUDA_CHECK(cudaEventRecord(ev_staging_free_, s));
    // ---- CPU: non-resident experts, each read once for all of its tokens ----
    double t1 = engine::now_ms();
    engine::cpu::moe_forward_batched(pool_, hp_he_, T, jobs.data(), static_cast<int>(jobs.size()), hp_moe_,
                                     pf_scratch_, exact_experts);
    times.cpu_moe_ms += engine::now_ms() - t1;
    CUDA_CHECK(cudaMemcpyAsync(pf_moe_, hp_moe_, sizeof(float) * T * kHidden, cudaMemcpyHostToDevice, s));
    ffn_combine_rows(pf_x_, pf_m_, L.post_ffw_norm_1, pf_moe_, pf_y_, pf_flat_, pf_w_, L.post_ffw_norm_2,
                     L.post_ffw_norm, L.layer_scale, T, s);
    if (dump_all) {
      layer_out.resize(static_cast<size_t>(T) * kHidden);
      CUDA_CHECK(cudaMemcpyAsync(layer_out.data(), pf_x_, sizeof(float) * T * kHidden, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      for (int t = 0; t < T; t++)
        std::copy(layer_out.begin() + static_cast<size_t>(t) * kHidden, layer_out.begin() + (t + 1) * kHidden,
                  dump_all->begin() + ((static_cast<size_t>(dump_t0) + t) * kLayers + l) * kHidden);
    }
  }
  (void)dump_total;
}

int Model::step(int token, int pos, float* logits_out, int ahead) {
  ENGINE_CHECK(pos < max_ctx_, "context full (%d)", max_ctx_);
  const bool eager = !use_graph_ || dump || dump_topk || dump_final || dump_router || exact_experts;
  // a launched-ahead token the caller does not feed after all: run it to completion first
  if (ahead_pending_ && (eager || logits_out || token != ahead_token_ || pos != ahead_pos_)) finish_ahead();
  if (logits_out) set_need_logits(true);  // the caller wants every logit: full LM head from now on
  if (prof_on_) prof_.upload_ms = -1;
  const uint64_t up_before = adaptive_uploads();
  ended_ = false;
  int next;
  if (ahead_pending_) {
    next = step_graph(token, pos, nullptr, ahead);  // its adapt_apply ran before the launch
  } else {
    if (prof_on_) prof_.apply0 = now_ns();
    adapt_apply(false, /*stage_only=*/!eager && ahead_mode_ != 2);
    if (prof_on_) prof_.apply1 = now_ns();
    if (eager) {
      if (graph_ || graph_prof_) CUDA_CHECK(cudaStreamSynchronize(s_));
      next = step_eager(token, pos, logits_out);
    } else {
      next = step_graph(token, pos, logits_out, ahead);
    }
  }
  if (!ended_) {
    if (prof_on_) prof_.end0 = now_ns();
    adapt_end_token();
    if (prof_on_) prof_.end1 = now_ns();
  }
  if (prof_on_) prof_.uploads = static_cast<int>(adaptive_uploads() - up_before);
  // the drafter can continue from here unless the next token is already running (its h_ is being overwritten)
  spec_h_ = h_;
  spec_pos_ = ahead_pending_ ? -1 : pos;
  return next;
}

int Model::finish_ahead() {
  if (!ahead_pending_) return -1;
  ended_ = false;
  const int pos = ahead_pos_;
  const int next = step_graph(ahead_token_, pos, nullptr, kAheadNone);
  adapt_end_token();
  spec_h_ = h_;
  spec_pos_ = pos;
  return next;
}

}  // namespace g4
