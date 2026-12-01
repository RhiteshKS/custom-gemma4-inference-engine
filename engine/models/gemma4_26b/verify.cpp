// Speculative verification: n tokens through the target in one multi-row decode step (see Model::verify).
//
// Same structure as the decode graph (per layer: GPU attention + router -> publish to the CPU -> dense MLP + resident
// experts -> wait for the CPU experts -> combine), with every kernel in its multi-row form. Each multi-row kernel
// computes every row with exactly the single-row kernel's arithmetic, so row j's results equal step()'s at position
// pos + j bit for bit, given the same expert residency; the weights (and each distinct expert) are read once per step
// instead of once per row.
#include <immintrin.h>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <cstring>

#include "engine/core/cuda_check.h"
#include "engine/core/timer.h"
#include "engine/kernels/cuda/gemv_fused.h"
#include "engine/kernels/cuda/hostlink.h"
#include "engine/kernels/cuda/ops.h"
#include "engine/models/gemma4_26b/fused.h"
#include "engine/models/gemma4_26b/kernels.h"
#include "engine/models/gemma4_26b/model.h"

namespace g4 {

namespace ec = engine::cuda;

template <typename T>
static T* vzero(size_t n) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}
template <typename T>
static T* vmapped(size_t n, T** dev) {
  T* p;
  CUDA_CHECK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
  std::memset(p, 0, n * sizeof(T));
  CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(dev), p, 0));
  return p;
}

void Model::alloc_verify_buffers() {
  constexpr int R = kMaxVerify;
  const size_t qmax = static_cast<size_t>(kHeads) * kGlobalHeadDim;
  vx_ = vzero<float>(R * kHidden);
  vq_ = vzero<float>(R * qmax);
  vk_ = vzero<float>(R * qmax);
  vv_ = vzero<float>(R * qmax);
  vqr_ = vzero<float>(R * qmax);
  vatt_ = vzero<float>(R * qmax);
  vo_ = vzero<float>(R * kHidden);
  vrn_ = vzero<float>(R * kHidden);
  va_ = vzero<float>(R * kFF);
  vm_ = vzero<float>(R * kHidden);
  vex_ = vzero<float>(R * kExSize);
  vact_ = vzero<float>(R * kTopK * 2 * kExpertFF);
  vy_ = vzero<float>(R * kTopK * kHidden);
  vmoe_ = vzero<float>(R * kHidden);
  vh_ = vzero<float>(R * kHidden);
  d_vio_ = vzero<int>(32);
  d_vcount_ = vzero<int>(R);
  d_vnext_ = vzero<int>(R);
  d_vkeys_ = vzero<unsigned long long>(R);
  const size_t sb = (ec::lm_head_prog_scratch_bytes(kVocab) + 255) / 256 * 256;
  CUDA_CHECK(cudaMalloc(&vlmh_mem_, sb * R));
  CUDA_CHECK(cudaMemset(vlmh_mem_, 0, sb * R));
  h_vio_ = vmapped<int>(32, &dh_vio_);
  h_vex_ = vmapped<float>(static_cast<size_t>(R) * kExSize, &dh_vex_);
  h_vmoe_ = vmapped<float>(static_cast<size_t>(R) * kHidden, &dh_vmoe_);
  vscratch_ = engine::cpu::MoeBatchScratch::create(kHidden, kExpertFF, R, R * kTopK);
  vroute_.assign(static_cast<size_t>(R) * kLayers * kTopK, 0);
  h_vmap_ = vmapped<int>(2 * static_cast<size_t>(kLayers) * kExperts, &dh_vmap_);
  d_vmap_ = vzero<int>(2 * static_cast<size_t>(kLayers) * kExperts);
}

const char* const Model::kVerifyStages[Model::kVerifyStageCount] = {
    "embed", "QKV", "rope+KV", "attention", "O proj", "post-attn", "router+publish", "dense gate/up", "dense down",
    "GPU experts", "wait CPU experts", "combine", "final norm", "LM head", "final publish"};

// prof: record an event after every stage (eager profiling run, G4_VERIFY_PROF=1); otherwise captured into a graph
void Model::enqueue_verify(int n, bool prof) {
  cudaStream_t s = s_;
  int ei = 0;
  auto mark = [&](int stage) {
    if (!prof) return;
    CUDA_CHECK(cudaEventRecord(vev_[ei], s));
    vev_stage_[ei++] = stage;
  };
  if (prof) mark(-1);
  const size_t sb = (ec::lm_head_prog_scratch_bytes(kVocab) + 255) / 256 * 256;
  ec::LmHeadProgScratch lsc[kMaxVerify];
  for (int j = 0; j < n; j++) lsc[j] = ec::lm_head_prog_scratch(static_cast<uint8_t*>(vlmh_mem_) + j * sb, kVocab);
  const int* d_pos = d_vio_;
  const int* d_seq = d_vio_ + 2;
  ec::hostlink_load_ints(dh_vio_, 13, d_vio_, s);
  ec::copy_mapped_ints(dh_vmap_, 2 * kLayers * kExperts, d_vmap_, s);  // row 0 / row 1+ residency (see verify)
  ec::embed_q6s_rows(w_.embed, kHidden, d_vio_ + 3, n, std::sqrt(float(kHidden)), vx_, s);
  mark(0);
  for (int l = 0; l < kLayers; l++) {
    const LayerWeights& L = w_.layers[l];
    const int D = head_dim(l), nkv = kv_heads(l);
    const bool glob = is_global(l);
    ec::gemv_q4s_fused_rows({L.wq, kHeads * D, vq_}, {L.wk, nkv * D, vk_},
                            glob ? ec::GemvOut{} : ec::GemvOut{L.wv, nkv * D, vv_}, kHidden, vx_, n, L.attn_norm, kEps,
                            1.0f, s);
    mark(1);
    qkv_norm_rope(vq_, vk_, glob ? vk_ : vv_, L.q_norm, L.k_norm, glob ? inv_freq_global_ : inv_freq_local_, d_pos, D,
                  nkv, vqr_, kcache_[l], vcache_[l], glob ? 0 : kLocalRing, s, n);
    mark(2);
    for (int j = 0; j < n; j++)  // row j attends positions <= pos + j (later rows' new entries are not visible)
      attention_decode(vqr_ + static_cast<size_t>(j) * kHeads * D, kcache_[l], vcache_[l], d_vio_ + 8 + j, D, nkv,
                       glob ? 0 : kWindow, glob ? 0 : kLocalRing, att_work_, vatt_ + static_cast<size_t>(j) * kHeads * D,
                       s, L.k_norm, inv_freq_global_);
    mark(3);
    ec::gemv_q4s_fused_rows({L.wo, kHidden, vo_}, {}, {}, kHeads * D, vatt_, n, nullptr, kEps, 1.0f, s);
    mark(4);
    post_attn_fused_rows(vx_, vo_, L.post_attn_norm, L.router_scale, L.pre_ffw_norm_2, vrn_, vex_ + kExIn, kExSize, n,
                         s);
    mark(5);
    router_topk_rows(L.router_w, vrn_, L.expert_scale, vex_, d_vcount_, n, s);
    ec::hostlink_publish(vex_, n * kExSize, dh_vex_, dh_flags_, d_seq, l + 1, s);
    mark(6);
    ec::gemv_q4s_gate_up_gelu_rows(L.w_gate, L.w_up, kFF, kHidden, vx_, n, L.ffn_norm, kEps, va_, s);
    mark(7);
    ec::gemv_q4s_fused_rows({L.w_down, kHidden, vm_}, {}, {}, kFF, va_, n, nullptr, kEps, 1.0f, s);
    mark(8);
    moe_gpu_rows(cache_->pool(), cache_->stride(), d_vmap_ + l * kExperts, kLayers * kExperts, 2,
                 reinterpret_cast<const int*>(vex_ + kExIds), kExSize, n, vex_ + kExIn, kExSize, vact_, vy_, s);
    mark(9);
    ec::hostlink_wait(dh_flags_ + 32, d_seq, l + 1, dh_vmoe_, n * kHidden, vmoe_, d_err_, s);
    mark(10);
    ffn_combine_rows_ex(vx_, vm_, L.post_ffw_norm_1, vmoe_, vy_, vex_, kExSize, kExIds, kExW, d_vmap_ + l * kExperts,
                        kLayers * kExperts, 2, L.post_ffw_norm_2, L.post_ffw_norm, L.layer_scale, n, s);
    mark(11);
  }
  ec::rmsnorm(vx_, w_.out_norm, 1.0f, kEps, vh_, kHidden, s, n);
  mark(12);
  ec::lm_head_greedy_prog_rows(w_.embed, kVocab, kHidden, vh_, n, kLogitCap, lsc, d_vkeys_, d_vnext_, s);
  mark(13);
  ec::hostlink_publish(reinterpret_cast<const float*>(d_vnext_), n, reinterpret_cast<float*>(dh_vio_ + 16), dh_flags_,
                       d_seq, kTagFinal, s);
  mark(14);
  vev_n_ = ei;
}

cudaGraphExec_t Model::capture_verify(int n) {
  ENGINE_CHECK(fused_ && lmhead_prog_, "verify needs the fused decode kernels and the progressive LM head");
  cudaGraph_t g;
  CUDA_CHECK(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
  enqueue_verify(n, false);
  CUDA_CHECK(cudaStreamEndCapture(s_, &g));
  cudaGraphExec_t exec;
  CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
  CUDA_CHECK(cudaGraphDestroy(g));
  return exec;
}

static void spin_flag(volatile int* flag, int want, const char* what) {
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

void Model::verify_cpu_experts(int l, int n) {
  engine::cpu::RowExpert lists[kMaxVerify][kTopK];
  const engine::cpu::RowExpert* ptrs[kMaxVerify];
  int cnt[kMaxVerify];
  for (int j = 0; j < n; j++) {
    const float* ex = h_vex_ + static_cast<size_t>(j) * kExSize;
    const int* ids = reinterpret_cast<const int*>(ex + kExIds);
    const float* w = ex + kExW;
    cnt[j] = 0;
    ptrs[j] = lists[j];
    const int* map = h_vmap_ + static_cast<size_t>(std::min(j, 1)) * kLayers * kExperts;
    for (int k = 0; k < kTopK; k++) {
      const bool res = map[l * kExperts + ids[k]] >= 0;
      vroute_[(static_cast<size_t>(j) * kLayers + l) * kTopK + k] = ids[k] | (res ? 1 << 16 : 0);
      if (!res) lists[j][cnt[j]++] = {l * kExperts + ids[k], host_expert(l, ids[k]), w[k]};
    }
    times.decode_cpu_experts += cnt[j];
    times.decode_layer_steps++;
  }
  double t = engine::now_ms();
  engine::cpu::moe_forward_rows(pool_, h_vex_ + kExIn, kExSize, n, ptrs, cnt, h_vmoe_, vscratch_);
  times.cpu_moe_ms += engine::now_ms() - t;
}

void Model::verify(const int* toks, int n, int pos, int* out, bool drafts_on_device) {
  ENGINE_CHECK(n >= 1 && n <= kMaxVerify && pos + n <= max_ctx_, "verify: %d rows at %d", n, pos);
  finish_ahead();
  if (!vx_) alloc_verify_buffers();
  // Expert residency: row 0 (position pos) uses the map plain decoding would use for that token; rows 1+ use the map of
  // the token after (the adaptive schedule fixes it one token ahead: see Model::adapt_apply). So with 2 rows both rows
  // see exactly plain decoding's residency and the step's results equal two plain steps bit for bit; rows >= 2 reuse
  // row 1's map (deterministic, not equal to plain decoding).
  adapt_apply(false);
  const size_t N = static_cast<size_t>(kLayers) * kExperts;
  std::memcpy(h_vmap_, cache_->slot_map_host(), sizeof(int) * N);
  std::memcpy(h_vmap_ + N, cache_->slot_map_host(), sizeof(int) * N);
  for (const UploadBatch& b : inflight_) {
    if (b.phase == 0 && b.token == adapt_tokens_)  // its victims leave at the next token
      for (const auto& u : b.ups)
        if (u.evict_key >= 0) h_vmap_[N + u.evict_key] = -1;
    if (b.phase == 1 && b.token + 1 == adapt_tokens_) {  // live at the next token: copies issued by adapt_apply above
      for (const auto& u : b.ups) h_vmap_[N + u.key] = u.slot;
      CUDA_CHECK(cudaStreamWaitEvent(s_, b.ev, 0));
    }
  }
  static const bool prof = [] {
    const char* e = std::getenv("G4_VERIFY_PROF");
    return e && *e == '1';
  }();
  if (!prof && !vgraph_[n]) vgraph_[n] = capture_verify(n);
  seq_++;
  volatile int* io = h_vio_;
  io[0] = pos;
  io[2] = seq_;
  for (int j = 0; j < n; j++) {
    if (j == 0 || !drafts_on_device) io[3 + j] = toks[j];  // else written by the drafter's graph (set_output)
    io[8 + j] = pos + j;
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (prof) {
    if (vev_.empty()) {
      vev_.resize(4 + kLayers * 12);
      vev_stage_.resize(vev_.size());
      for (auto& e : vev_) CUDA_CHECK(cudaEventCreate(&e));
      vprof_.assign(kVerifyStageCount, 0.0);
    }
    enqueue_verify(n, true);
  } else {
    CUDA_CHECK(cudaGraphLaunch(vgraph_[n], s_));
  }
  v_n_ = n;
  volatile int* flags = h_flags_;
  const int seq = seq_;
  for (int l = 0; l < kLayers; l++) {
    const int want = seq * 64 + l + 1;
    double t0 = engine::now_ms();
    spin_flag(&flags[0], want, "verify router");
    times.gpu_wait_ms += engine::now_ms() - t0;
    verify_cpu_experts(l, n);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    flags[32] = want;
  }
  spin_flag(&flags[0], seq * 64 + kTagFinal, "verify final");
  for (int j = 0; j < n; j++) out[j] = io[16 + j];
  if (prof) {
    CUDA_CHECK(cudaStreamSynchronize(s_));
    for (int i = 1; i < vev_n_; i++) {
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, vev_[i - 1], vev_[i]));
      vprof_[vev_stage_[i]] += ms;
    }
    vprof_rounds_++;
  }
}

void Model::verify_commit(int n_acc) {
  if (!adapt_ || !adapt_on_) return;
  for (int j = 0; j < n_acc && j < v_n_; j++) {
    for (int l = 0; l < kLayers; l++)
      for (int k = 0; k < kTopK; k++) {
        const int v = vroute_[(static_cast<size_t>(j) * kLayers + l) * kTopK + k];
        adapt_->observe(l * kExperts + (v & 0xFFFF), (v >> 16) != 0);
      }
    adapt_end_token();
  }
}

}  // namespace g4

namespace g4 {

// One speculative round: the drafter proposes k tokens after t, the target verifies [t, d1..dk] in one multi-row step,
// the longest prefix of drafts equal to the target's own greedy tokens is accepted plus the target's next token.
int Model::spec_step(int t, int pos, int* out, int max_out) {
  ENGINE_CHECK(drafter_ && max_out >= 1, "spec_step needs a drafter");
  const int k = std::min({spec_k_, max_out - 1, max_ctx_ - 1 - pos});
  if (k <= 0 || spec_pos_ != pos - 1 || !spec_h_) {  // no room to draft, or no drafter start state: one plain step
    out[0] = step(t, pos);
    return 1;
  }
  const double t0 = engine::now_ms();
  // the draft graph writes its tokens into the verify step's inputs (mapped io[4..]); the verify graph is enqueued right
  // behind it on the same stream, so the host neither waits for the draft nor pays a second launch gap
  drafter_->draft(t, pos, spec_h_, k);
  int rows[kMaxVerify], res[kMaxVerify];
  rows[0] = t;
  const double t1 = engine::now_ms();
  verify(rows, k + 1, pos, res, /*drafts_on_device=*/true);
  for (int j = 0; j < k; j++) rows[1 + j] = drafter_->drafts_host()[j];  // copied before the verify graph ran
  int m = 0;
  while (m < k && rows[1 + m] == res[m]) m++;
  int n = 0;
  for (int j = 0; j <= m; j++) {
    out[n++] = res[j];
    if (res[j] == kEos || res[j] == kEndOfTurn || n >= max_out) break;
  }
  verify_commit(n);  // rows 0..n-1 (t and the accepted drafts) are now part of the sequence
  spec_h_ = verify_hidden(n - 1);
  spec_pos_ = pos + n - 1;
  spec_stats.rounds++;
  spec_stats.drafted += k;
  spec_stats.accepted += n - 1;
  spec_stats.draft_ms += t1 - t0;
  spec_stats.verify_ms += engine::now_ms() - t1;
  return n;
}

}  // namespace g4
