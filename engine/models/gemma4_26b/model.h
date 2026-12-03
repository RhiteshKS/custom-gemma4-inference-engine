#pragma once
#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

#include "engine/core/thread_pool.h"
#include "engine/kernels/cpu/q4_cpu.h"
#include "engine/moe/adaptive_cache.h"
#include "engine/moe/expert_cache.h"
#include "engine/moe/host_store.h"
#include "engine/models/gemma4_26b/config.h"
#include "engine/models/gemma4_26b/drafter.h"
#include "engine/models/gemma4_26b/weights.h"

namespace g4 {

struct ModelOptions {
  std::string weights_dir;
  int cpu_threads = 12;
  int max_ctx = 8192;
  int gpu_experts = -1;              // -1: as many as fit; 0: none
  bool kv_fp8 = false;  // fp8 e4m3 KV cache (per-row scale) instead of fp16
  int global_kv = -1;    // global-layer K=V cache layout 0/1/2 (see kernels.h); -1: G4_GLOBAL_KV, else 2 (V only; 0 with fp8 KV)
  size_t vram_reserve = 128u << 20;  // left free after the expert pool (nothing allocates after warm-up; see perf.md)
  std::string expert_counts_path;    // routing statistics used to pick cached experts (empty: weights_dir/calib/...)
  bool use_graph = true;             // one CUDA graph per token with flag-based CPU handoffs
  int staging_slots = 24;            // GPU slots for experts streamed over PCIe during prefill (0 disables)
  bool pin_host_experts = true;      // copy the most used non-resident experts into pinned host memory
  // how many (default: all non-resident that fit the host budget below; pinning runs at ~0.5 GB/s under WSL)
  int pinned_experts = 1 << 20;
  // host RAM kept unpinned when the pinned count is automatic: pin at most MemAvailable - host_reserve, the rest is
  // read through the mmap. Pinned memory cannot be reclaimed. Measured in the 14 GB WSL VM (MemAvailable ~13.2 GB at
  // this point): at 256K context (607 GPU experts) pinning 11.24 GB or 10.49 GB made the next CUDA stream creation
  // fail with out-of-memory; 9.70 GB worked (128K: 10.35 GB worked). 3.5 GB keeps 256K at ~9.7 GB; 8K-64K pin all.
  size_t host_reserve = size_t(3584) << 20;
  bool fused = true;                 // fused decode kernels (false: the unfused reference chain)
  // layer-major prefill super-chunk (tokens, <= 8192); 0 = chunk-major prefill. Larger = each non-resident expert
  // streamed / read once per more tokens (TTFT 8K: 1024 4.98 s, 2048 4.30 s, 4096 4.00 s, 8192 3.82 s) but more VRAM
  // (~40 KB / token: 4096 costs ~25 GPU experts vs 2048, 8192 ~75)
  int prefill_super = 4096;
  // adaptive expert cache (engine/moe/adaptive_cache.h): the least-used `adaptive_experts` static slots follow the
  // conversation's hot experts during decode (decayed LFU, <= adaptive_uploads PCIe uploads per token). 0 disables.
  int adaptive_experts = 256;
  int adaptive_uploads = 2;
  float adaptive_decay = 0.95f;
  int adaptive_burst = 0;         // upload budget saved up to this many per token (<= adaptive_uploads: no carry-over)
  float adaptive_margin = 0.0f;   // cost-aware admission: a miss must beat the coldest slot's score by this much
  bool adaptive_idle = false;     // issue uploads only while the CPU is idle (after each layer's CPU experts)
  // Phase-aware VRAM arena: the prefill-only buffers live in extra expert-pool slots that serve as additional adaptive
  // expert slots during decode (emptied before every prefill, refilled by uploads). env G4_ARENA=0 disables.
  bool prefill_arena = true;
  int arena_fill_bonus = -1;  // extra uploads per token while arena slots are empty (-1: env G4_ARENA_BONUS, else 2)
  // GEMM backend of the layer-major prefill (q4s weights): 0 = fp16 tensor cores (gemm_q4s), 1 = int8 activations,
  // 2 = int8 x2 (~15-bit activations, engine/kernels/cuda/gemm_lowp). -1: env G4_PREFILL_GEMM (fp16 / int8 / int8x2),
  // default int8x2
  int prefill_gemm = -1;
  // Speculative decoding (greedy only) with Google's MTP drafter for this QAT checkpoint
  // (gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant, tools/convert_drafter.py): the drafter proposes spec_k tokens per
  // round, the target verifies them in one multi-row step. Path base of drafter.bin/.index; empty: none.
  std::string drafter;
  int spec_k = 1;          // drafts per round (1: output bitwise identical to plain decoding; see Model::verify)
  int drafter_vocab = 0;   // > 0: the drafter's LM head scores only token ids < drafter_vocab (faster, lower acceptance)
  // positions >= spec_max_pos decode without speculation (each verify row adds a full attention pass: neutral at 32K,
  // a loss beyond; the output is the same either way)
  int spec_max_pos = 32768;
};

// --drafter argument: "auto" = DIR/drafter_qat if its files exist, "none" / "" = no drafter, else a path base.
std::string resolve_drafter(const std::string& arg, const std::string& dir);

// Decode profile of the most recent graph-path token (Model::set_decode_profile(true); tools/profile_decode).
// GPU marks are %globaltimer ns written by marker kernels inside the decode graph; host times are steady_clock ns.
struct DecodeProfile {
  // per-layer GPU marks: the interval [k, k+1) is the stage named by kStage[k]; mark kMarks of layer l is mark 0 of
  // layer l+1 (or kHeadStart after the last layer)
  enum Mark { kLayerStart, kQkv, kRope, kAttn, kOproj, kPostAttn, kRouter, kDenseGateUp, kDenseDown, kGpuExperts,
              kCpuWait, kMarks };
  // token-level GPU marks
  enum TokenMark { kTokStart, kEmbedEnd, kHeadStart, kHeadEnd, kTokMarks };
  static int layer_mark(int l, int k) { return kTokMarks + l * kMarks + k; }
  static constexpr int kSlots = kTokMarks + kLayers * kMarks;
  const unsigned long long* gpu = nullptr;  // [kSlots], mapped host memory (valid until the next token)
  bool marked = false;                      // this token ran the marker graph (gpu[] is current)
  struct Layer {
    long long seen = 0;     // host saw the router publish
    long long cpu0 = 0;     // CPU expert compute start (after routing bookkeeping / adaptive observe)
    long long cpu1 = 0;     // CPU expert compute end
    long long raised = 0;   // host raised the CPU -> GPU flag
    int n_cpu = 0;          // experts computed on the CPU
  } layer[kLayers];
  long long apply0 = 0, apply1 = 0;    // adapt_apply (before the token)
  long long launch = 0;                // cudaGraphLaunch issued
  long long final_seen = 0;            // host saw the final-token publish
  long long end0 = 0, end1 = 0;        // adapt_end_token (after the token)
  int uploads = 0;                     // adaptive-cache uploads started after this token
  float upload_ms = -1;                // GPU copy time of the upload batch started after the previous token (-1: none)
};

struct StepTimes {
  double gpu_wait_ms = 0;  // host waiting for the GPU (router output of each layer, final token)
  double cpu_moe_ms = 0;   // CPU expert compute
  uint64_t gpu_expert_hits = 0, expert_total = 0;  // (token, expert) pairs served by resident experts / all
  uint64_t streamed_experts = 0, cpu_experts = 0;  // prefill: distinct non-resident experts streamed / on CPU
  uint64_t decode_cpu_experts = 0, decode_layer_steps = 0;  // decode: experts computed on the CPU / (token, layer)s
};

class Model {
 public:
  explicit Model(const ModelOptions& opt);
  ~Model();

  // Runs one token at position `pos` (positions must be fed in order starting at 0).
  // Returns the greedy next token. If `logits` is non-null, the softcapped logits are copied there.
  // `ahead`: what the caller will feed at pos + 1 if it continues. kAheadArgmax = the returned greedy token, unless it
  // is kEos / kEndOfTurn; a token id = that token; kAheadNone = unknown / nothing. Graph path only: decode runs as a
  // persistent loop graph; the next token's inputs are prepared while this one's LM head runs and the loop goes straight
  // on as soon as the greedy token is known (or ends, for a stop token), before this call returns. A later call that
  // does not feed exactly that (token, pos) first completes the running token (finish_ahead).
  static constexpr int kAheadNone = -2, kAheadArgmax = -1;
  int step(int token, int pos, float* logits = nullptr, int ahead = kAheadNone);
  // A launched-ahead token is in flight (its caller has not consumed it yet).
  bool ahead_pending() const { return ahead_pending_; }
  int ahead_pos() const { return ahead_pos_; }
  // Runs the in-flight launched-ahead token to completion (its KV entry is then valid at ahead_pos(), as if the caller
  // had fed it); returns its greedy next token, or -1 if none was in flight.
  int finish_ahead();

  // Batched prefill of n tokens at positions p0 .. p0+n-1 (in chunks of kPrefillChunk).
  // Returns the greedy next token after the last one.
  int prefill(const int* tokens, int n, int p0);

  // Softcapped logits [kVocab] of the most recent prefill/step (for sampling on the host). Only valid when the full LM
  // head ran: call set_need_logits(true) before the prefill / steps whose logits are wanted (greedy decoding otherwise
  // uses the progressive head, which computes only the argmax).
  void copy_logits(float* host);
  void set_need_logits(bool on);
  int lm_head_survivors();  // rows the progressive head recomputed exactly for the last token (-1: not used)

  // Debug / validation hooks (force the eager, non-graph path).
  std::vector<float>* dump = nullptr;      // hidden state after every layer
  std::vector<int>* dump_topk = nullptr;   // chosen experts per layer
  std::vector<float>* dump_final = nullptr;  // decode: final normed hidden state (LM-head input) per token
  std::vector<float>* dump_router = nullptr;  // eager decode: router input (post-attention residual) per layer
  bool exact_experts = false;              // exact fp32 CPU experts
  std::vector<uint64_t>* expert_counts = nullptr;  // [layer][expert] selection counts
  StepTimes times;

  int max_ctx() const { return max_ctx_; }
  const engine::moe::ExpertCache& cache() const { return *cache_; }
  // Adaptive expert cache: learning on/off (e.g. off during a server warm-up), uploads done so far.
  void set_adaptive(bool on) { adapt_on_ = on; }
  uint64_t adaptive_uploads() const { return adapt_ ? adapt_->uploads() : 0; }
  // Decode profiling (graph path). Host timestamps are recorded for every token while on; GPU stage markers only on
  // sampled tokens: every `marker_every`-th token runs a second graph with timestamp kernels between the stages
  // (0: never), the others run the production graph, so one process yields both the breakdown and uninstrumented
  // timings. The record of the last token: decode_profile() (markers valid iff decode_profile().marked).
  void set_decode_profile(bool on, int marker_every = 8);
  const DecodeProfile& decode_profile() const { return prof_; }

  // MTP drafter inputs (engine/models/gemma4_26b/drafter.h): target embedding, layer-28/29 KV, ... on the model stream.
  DraftTarget draft_target() const;
  // Normed final hidden state (LM-head input) of the most recent step / prefill (device; valid once it has finished).
  const float* final_hidden() const { return h_; }

  // ---- speculative verification (verify.cpp) ----
  // Runs n <= kMaxVerify tokens toks[0..n) at positions pos..pos+n-1 through the target in one multi-row graph step and
  // writes the greedy next token after each row to out[0..n). Each row's computation is bitwise identical to step()'s
  // for the same expert residency (multi-row kernels with per-row single-row arithmetic). All rows' KV entries are
  // written; a caller that accepts only a prefix simply continues from there (later positions are overwritten).
  static constexpr int kMaxVerify = 4;
  // drafts_on_device: rows 1.. come from the model's drafter, enqueued just before on the same stream (spec_step)
  void verify(const int* toks, int n, int pos, int* out, bool drafts_on_device = false);
  const float* verify_hidden(int row) const { return vh_ + static_cast<size_t>(row) * kHidden; }
  // The caller accepted verify rows [0, n_acc): the adaptive expert cache learns their routing (one token each).
  void verify_commit(int n_acc);

  // Greedy speculative decoding (needs ModelOptions::drafter). Feeds token t at position pos (the caller's next input)
  // and returns the number n >= 1 of greedy tokens produced: out[j] is the greedy token at position pos+1+j;
  // out[0..n-1) have been fed as well (their KV entries are valid), out[n-1] is the next input. Stops after a stop token;
  // n <= max_out. With spec_k == 1 the tokens and the model state equal n plain steps bit for bit.
  bool has_drafter() const { return drafter_ != nullptr; }
  bool spec_ready() const { return drafter_ != nullptr && use_graph_; }  // graph path only
  bool spec_useful(int pos) const { return spec_ready() && pos < spec_max_pos_; }
  int spec_k() const { return spec_k_; }
  int spec_step(int t, int pos, int* out, int max_out);
  struct SpecStats {
    uint64_t rounds = 0, drafted = 0, accepted = 0;
    double draft_ms = 0, verify_ms = 0;
  } spec_stats;
  // G4_VERIFY_PROF=1: verify runs eagerly with an event after every stage; GPU ms per stage summed over all rounds
  static constexpr int kVerifyStageCount = 15;
  static const char* const kVerifyStages[kVerifyStageCount];
  const std::vector<double>& verify_profile() const { return vprof_; }
  int verify_profile_rounds() const { return vprof_rounds_; }

 private:
  // verify.cpp
  void alloc_verify_buffers();
  cudaGraphExec_t capture_verify(int n);
  void enqueue_verify(int n, bool prof);
  std::vector<cudaEvent_t> vev_;
  std::vector<int> vev_stage_;
  int vev_n_ = 0, vprof_rounds_ = 0;
  std::vector<double> vprof_;
  void verify_cpu_experts(int l, int n);
  cudaGraphExec_t vgraph_[kMaxVerify + 1] = {};
  float *vx_ = nullptr, *vq_, *vk_, *vv_, *vqr_, *vatt_, *vo_, *vrn_, *va_, *vm_, *vex_, *vact_, *vy_, *vmoe_, *vh_;
  int *d_vio_ = nullptr, *d_vcount_ = nullptr, *d_vnext_ = nullptr;
  unsigned long long* d_vkeys_ = nullptr;
  void* vlmh_mem_ = nullptr;
  int *h_vio_ = nullptr, *dh_vio_ = nullptr;   // [0] pos, [2] seq, [3..7] tokens, [8..12] row positions, [16..20] out
  float *h_vex_ = nullptr, *dh_vex_ = nullptr;  // [kMaxVerify][kExSize]
  float *h_vmoe_ = nullptr, *dh_vmoe_ = nullptr;  // [kMaxVerify][kHidden]
  engine::cpu::MoeBatchScratch vscratch_{};
  std::vector<int> vroute_;  // [row][layer][8]: expert id | (resident << 16) of the last verify
  int *h_vmap_ = nullptr, *dh_vmap_ = nullptr, *d_vmap_ = nullptr;  // [2][layer][expert] slot maps of rows 0 / 1+
  std::unique_ptr<Drafter> drafter_;
  int spec_k_ = 1, spec_max_pos_ = 32768;
  // the drafter starts from the normed final hidden state of position spec_pos_ (prefill / step / verify row)
  const float* spec_h_ = nullptr;
  int spec_pos_ = -1;
  int v_n_ = 0;
  int step_eager(int token, int pos, float* logits);
  int step_graph(int token, int pos, float* logits, int ahead);
  bool launch_graph(int token, int pos);  // returns whether the marker graph was launched
  // launch-ahead (G4_LAUNCH_AHEAD: 1 = persistent decode loop graph with launch-ahead (default), 0 = the loop graph
  // without launch-ahead, legacy = one plain graph launch per token)
  int ahead_mode_ = 1;
  bool ahead_pending_ = false, ahead_marked_ = false;
  int ahead_token_ = -1, ahead_pos_ = -1;
  long long ahead_apply0_ = 0, ahead_apply1_ = 0, ahead_launch_ = 0;
  bool ended_ = false;  // step_graph already ran adapt_end_token for this token
  // GPU work of one layer, split around the CPU expert handoff.
  // ... -> ex_ = [expert input | router logits | ids | weights]; publish: also hand it to the CPU (graph path)
  void enqueue_attention_and_router(int l, bool publish = false);
  bool fused_ = true;
  int* d_counter_ = nullptr;  // router last-block counter
  void enqueue_dense_and_gpu_experts(int l);
  void enqueue_combine(int l);               // needs moe_ = CPU expert sum
  void enqueue_head();                       // final norm, LM head, softcap + argmax -> d_next_
  void lm_head(const float* h);              // LM head on the normed final hidden state (progressive or full)
  bool lmhead_prog_ = false, need_logits_ = false;
  void* lmh_mem_ = nullptr;
  int* h_lmh_count_ = nullptr;  // pinned copy of the survivor count (statistics)
  // decode profiling
  bool prof_on_ = false, prof_capturing_ = false;
  int prof_every_ = 0;
  uint64_t prof_tok_ = 0;
  cudaGraphExec_t graph_prof_ = nullptr;  // the decode graph with stage markers (sampled tokens)
  cudaGraphExec_t capture_graph(bool markers);
  DecodeProfile prof_;
  unsigned long long *h_prof_ = nullptr, *dh_prof_ = nullptr;  // mapped host memory [2][DecodeProfile::kSlots]
  cudaEvent_t prof_up0_ = nullptr, prof_up1_ = nullptr;         // timing of the last upload batch
  bool prof_up_pending_ = false;
  void prof_mark(int slot);  // enqueue a GPU timestamp into slot (only while capturing a profiled graph)
  // CPU experts for layer l from h_ex_ into h_moe_.
  void cpu_experts(int l);

  Weights w_;
  engine::SpinPool pool_;
  engine::cpu::MoeScratch moe_scratch_;
  int max_ctx_;
  bool use_graph_;
  cudaStream_t s_ = nullptr;
  cudaEvent_t ev_router_ = nullptr;
  cudaGraphExec_t graph_ = nullptr;
  int seq_ = 0;
  std::unique_ptr<engine::moe::ExpertCache> cache_;
  std::unique_ptr<engine::moe::HostExpertStore> host_;
  cudaStream_t copy_s_ = nullptr;
  cudaEvent_t ev_copy_done_ = nullptr, ev_staging_free_ = nullptr;
  engine::cpu::ExpertWeights host_expert(int l, int e) const;
  // adaptive expert cache: slot-map changes only at token boundaries (CPU and GPU see the same map within a token);
  // uploads run on upload_s_ during the next token and go live at the start of the token after (deterministic)
  std::unique_ptr<engine::moe::AdaptiveExpertPolicy> adapt_;
  bool adapt_on_ = true;
  cudaStream_t upload_s_ = nullptr;
  struct UploadBatch {  // the uploads started after one token, with their own completion event
    cudaEvent_t ev;
    uint64_t token = 0;  // adapt_tokens_ when started
    std::vector<engine::moe::AdaptiveExpertPolicy::Upload> ups;
    int chunks_left = 0;  // adaptive_idle: copies not issued yet (ev is recorded after the last one)
    bool deferred = false;  // copies wait for adapt_issue_deferred (launch-ahead)
    int phase = 0;          // 0: chosen; 1: victims evicted, copies started; (2: live, removed)
  };
  // adaptive_idle: copy chunks waiting for a CPU-idle moment (in batch order)
  struct UploadChunk {
    void* dst;
    const void* src;
    size_t bytes;
    uint64_t batch_token;
  };
  bool adapt_idle_ = false;
  std::vector<UploadChunk> chunks_;
  size_t chunk_next_ = 0;
  void issue_upload_chunks(size_t max_chunks);  // issues up to max_chunks pending chunks on upload_s_
  uint64_t adapt_tokens_ = 0;  // decode tokens seen by the adaptive cache
  std::vector<UploadBatch> inflight_;  // oldest first
  std::vector<cudaEvent_t> free_events_;
  // token start / prefill start: advance the upload schedule (see model.cpp), sync the device map (stage_only: for the
  // decode loop graph). gpu_busy: the previous token may still be running (launch-ahead), so new copies are deferred.
  void adapt_apply(bool wait, bool stage_only = false, bool gpu_busy = false);
  // token end: the policy chooses this token's uploads (a batch; victims leave and copies start two tokens later)
  void adapt_end_token();
  void adapt_issue_deferred();
  void adapt_issue(UploadBatch& b);
  // phase-aware arena (ModelOptions::prefill_arena)
  bool arena_ = false;
  bool in_prefill_phase_ = false;
  size_t arena_bytes_ = 0;
  std::vector<std::pair<void**, size_t>> arena_fix_;  // pointer to set, offset in the arena
  std::vector<int> flex_slots_;                        // staging + arena slots (adaptive during decode)
  void arena_reserve(void** p, size_t bytes);           // arena offset (resolved in init_expert_memory) or cudaMalloc
  void enter_prefill_phase();                           // empty the flex slots (map + policy) before a prefill
  void exit_prefill_phase();                            // flex slots become free adaptive slots again
 public:
  int arena_slots() const { return static_cast<int>(flex_slots_.size()); }
  size_t arena_bytes() const { return arena_bytes_; }
 private:

  // device activations
  float *x_, *h_, *q_, *k_, *v_, *qr_, *att_, *o_, *rn_, *hm_, *g_, *u_, *a_, *m_, *ex_, *moe_, *logits_;
  float *act_gpu_, *y_gpu_;
  int* d_io_;  // [0]=token, [1]=pos, [2]=seq
  int *d_next_, *d_err_;
  unsigned long long* d_key_;  // LM-head argmax scratch
  float* att_work_;            // split-K attention partials
  float *inv_freq_local_, *inv_freq_global_;
  std::vector<uint8_t*> kcache_, vcache_;  // K / V rows (fp16, or fp8 + scale: see kv_row_bytes)
  void init_expert_memory(const ModelOptions& opt);

  // ---- layer-major prefill (super-chunk of up to prefill_super_ tokens) ----
  // Every layer runs once over the whole super-chunk: attention in kPrefillChunk sub-chunks (keeps the local KV ring
  // valid), then routing, dense MLP and experts for all tokens at once, so each expert is fetched once per layer.
  static constexpr int kMaxPrefillSuper = 8192;
  // Row-wise stages of a super-chunk (router / expert-input norms, dense MLP, combine) run in sub-chunks of this many
  // tokens, so only the residual, the dense output, the GPU expert sum and the quantized expert inputs scale with
  // the super-chunk size (per-row results do not depend on the sub-chunking: bitwise identical).
  static constexpr int kSuperSub = 1024;
  static constexpr int kWavePairs = 2048;  // (token, expert) pairs per GPU expert wave
  static constexpr int kMaxWaves = 128;
  struct MetaLayout {  // per-layer wave metadata, one int buffer: gather | plist | pw | utok | uoff | tasks
    static size_t ints(size_t P) { return 10 * P + 16; }
    static size_t gather(size_t) { return 0; }
    static size_t plist(size_t P) { return P; }
    static size_t pw(size_t P) { return 2 * P; }
    static size_t utok(size_t P) { return 3 * P; }
    static size_t uoff(size_t P) { return 4 * P; }
    static size_t tasks(size_t P) { return 6 * P; }
  };
  void alloc_super_buffers();
  void prefill_super(const int* tokens, int S, int pos, std::vector<float>* dump_all, int dump_t0);
  int prefill_super_ = 0;
  double cpu_pair_ms_ = 0.12;  // measured CPU cost per (expert, token) pair in batched prefill (EMA)
  // [S] rows: sp_x_, sp_m_, sp_gmoe_, sp_logit_ (and sp_he_ for the fp16 GEMM backend); [kSuperSub] rows: sp_h_,
  // sp_cpu_io_, sp_g_ / sp_u_ / sp_a_ (and sp_he_ for the int8 backends, which keep the expert inputs quantized in
  // qa_he_)
  float *sp_x_ = nullptr, *sp_h_, *sp_he_, *sp_m_, *sp_gmoe_, *sp_g_, *sp_u_, *sp_a_, *sp_logit_, *sp_w_;
  int *sp_ids_, *sp_toks_, *sp_subpos_;
  // CPU experts exchange only the rows of the tokens routed to them: their expert inputs are recomputed from the
  // residual on aux_s_ (gathered rmsnorm, blocks of kSuperSub rows through sp_cpu_io_) and copied to hs_he_; their
  // results (hs_cmoe_, same compact row order) come back through sp_cpu_io_ and are added into sp_gmoe_.
  static constexpr int kCpuIoRows = 256;
  float* sp_cpu_io_ = nullptr;
  int *sp_cpu_rows_ = nullptr, *hs_cpu_rows_ = nullptr;  // compact row -> token
  cudaStream_t aux_s_ = nullptr;
  cudaEvent_t ev_cpu_in_ = nullptr;
  float *wv_act_, *wv_aflat_, *wv_y_;
  int* wv_meta_;
  int *hw_meta_, *hs_toks_, *hs_subpos_, *hs_ids_;
  float *hs_w_, *hs_he_, *hs_cmoe_;
  engine::cpu::MoeBatchScratch sp_scratch_{};
  cudaEvent_t ev_wave_[kMaxWaves]{}, ev_half_free_[2]{};
  // low-precision prefill GEMM backend (ModelOptions::prefill_gemm): quantized-activation scratch, general and the
  // expert inputs (quantized once per layer, gathered by every wave)
  int prefill_gemm_ = 0;
  void* qa_gen_ = nullptr;
  void* qa_he_ = nullptr;
  size_t qa_gen_bytes_ = 0, qa_he_bytes_ = 0;
  // C[M][N] = A[M][K] x W^T in the selected backend (A quantized into qa_gen_ first unless `pre` is given)
  void prefill_gemm(const uint8_t* W, int N, int K, const float* A, int M, float* C, cudaStream_t s,
                    bool quantize = true);

  // ---- chunk-major prefill (chunk of up to kPrefillChunk tokens) ----
  void alloc_chunk_buffers();
  void prefill_chunk(const int* tokens, int T, int pos, std::vector<float>* dump_all, int dump_t0, int dump_total);
  float *pf_x_ = nullptr, *pf_h_, *pf_q_, *pf_k_, *pf_v_, *pf_att_, *pf_o_, *pf_rn_, *pf_logit_, *pf_w_, *pf_he_, *pf_hm_;
  float *pf_g_, *pf_u_, *pf_a_, *pf_m_, *pf_moe_, *pf_act_, *pf_aflat_, *pf_y_;
  int *pf_toks_, *pf_ids_, *pf_flat_, *pf_gather_;
  void* pf_tasks_;
  // pinned host side
  int *hp_toks_, *hp_ids_, *hp_flat_, *hp_gather_;
  float *hp_w_, *hp_he_, *hp_moe_;
  void* hp_tasks_;
  engine::cpu::MoeBatchScratch pf_scratch_{};

  // mapped pinned host memory (+ device aliases)
  float *h_ex_, *h_moe_, *dh_ex_, *dh_moe_;
  int *h_io_, *dh_io_;        // [0]=token, [1]=pos, [2]=seq, [3]=next token
  int *h_flags_, *dh_flags_;  // [0] = GPU->CPU flag, [32] = CPU->GPU flag
};

// ex_ / h_ex_ layout: expert input | router logits | selected ids (int bits) | selected weights
constexpr int kExIn = 0;
constexpr int kExLogits = kHidden;
constexpr int kExIds = kHidden + kExperts;
constexpr int kExW = kExIds + kTopK;
constexpr int kExSize = kExW + kTopK;
constexpr int kTagFinal = 63;  // hostlink tag of the final-token publish (layers use 1..30)

}  // namespace g4
