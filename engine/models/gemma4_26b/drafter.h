#pragma once
// MTP drafter for Gemma-4 26B-A4B (Google's gemma-4-26B-A4B-it[-qat-q4_0-unquantized]-assistant, converted by
// tools/convert_drafter.py). It only proposes tokens; the 26B target verifies every one, so the drafter's numerics
// affect the acceptance rate, never the output.
//
// One draft step at the constant position q (the newest token t, not yet processed by the target):
//   in  = [ target_embed(t) * sqrt(2816) | h ]     h: the target's normed final hidden state at q-1 (first step),
//                                                     then the drafter's own projected state
//   x   = pre_projection(in)                        5632 -> 1024
//   4 x layer (sliding, sliding, sliding, full): Q only, attending the target's layer-28 (sliding) / layer-29 (full)
//        KV cache over positions < q; Gemma-4 norms, dense GELU MLP, layer scalar
//   xf  = rms(x) * norm;  h_next = post_projection(xf) (1024 -> 2816);  draft = argmax(lm_head(xf))
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

#include "engine/kernels/cuda/ops.h"

namespace g4 {

// What the drafter reads from the target model (all device pointers; owned by the Model).
struct DraftTarget {
  engine::cuda::Q6Planes embed;               // target input embedding (q6s [vocab][2816])
  const uint8_t *k_local, *v_local;           // layer 28 KV ring
  const uint8_t *k_global, *v_global;         // layer 29 KV (global layout per kernels.h)
  const float* k_norm_global;                 // layer 29 k_norm (global K is rebuilt from V in layout 2)
  const float *inv_freq_local, *inv_freq_global;
  float* att_work;                            // attention_decode scratch (stream-ordered use)
  cudaStream_t s;
};

class Drafter {
 public:
  static constexpr int kHid = 1024, kFF = 8192, kLayers = 4, kMaxDraft = 8;
  // Loads BASE.bin / BASE.index. vocab_rows: the LM head scores only token ids < vocab_rows (0 = all; the low ids
  // are the frequent ones), which cuts its 151 MB read per draft step.
  Drafter(const std::string& base, const DraftTarget& t, int vocab_rows = 0);
  ~Drafter();
  // Drafts k tokens following token t at position q, given the target's normed final hidden state h_prev (device) at
  // q-1. Asynchronous on the target stream: the drafts land in drafts_device()[0..k) (and in the pinned
  // drafts_host() after sync()).
  void draft(int t, int q, const float* h_prev, int k);
  void sync();
  // Also copy the drafts to dst (device-visible, e.g. mapped host memory read by a following graph on the same
  // stream), so a verification step can be enqueued right behind the draft without waiting for it. Set before drafting.
  void set_output(int* dst) { out_dst_ = dst; }
  const int* drafts_host() const { return h_out_; }
  const int* drafts_device() const { return d_out_; }
  size_t bytes() const { return bytes_; }

 private:
  struct Layer {
    const uint8_t *wq, *wo, *wg, *wu, *wd;  // q4s
    const float *q_norm, *in_ln, *post_attn_ln, *pre_ffw_ln, *post_ffw_ln, *scalar;
  };
  void enqueue(int k);  // k draft steps (captured once per k)
  DraftTarget t_;
  int vocab_rows_;
  size_t bytes_ = 0;
  uint8_t* base_ = nullptr;
  uint8_t* lm_small_ = nullptr;  // compact q4s copy of the first vocab_rows_ LM-head rows
  Layer L_[kLayers];
  const uint8_t *pre_, *post_, *lm_;
  const float* norm_;
  float *in_, *x_, *q_, *qr_, *att_, *o_, *a_, *m_, *xf_, *logits_;
  int *d_io_, *d_out_, *h_io_, *h_out_;  // io: [0] token, [1] q, [2] q - 1
  unsigned long long* d_key_;
  int* out_dst_ = nullptr;
  cudaGraphExec_t graph_[kMaxDraft + 1] = {};
};

}  // namespace g4
