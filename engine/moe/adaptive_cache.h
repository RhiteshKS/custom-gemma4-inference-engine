#pragma once
// Adaptive (per-conversation) expert caching on top of a static, calibration-chosen ExpertCache (reusable).
//
// A set of "dynamic" GPU slots follows the experts the current conversation actually uses: every routed expert's
// score is incremented, all scores decay by `decay` per token (decayed LFU), and after each token at most
// `uploads_per_token` of the experts that just missed the GPU replace the coldest dynamic slot, if they are hotter.
// Simulated on held-out decode traces (tools/sim_adaptive_cache.py): 256 dynamic slots, 2 uploads per token cut the
// non-resident (CPU) expert reads by ~37% vs. the static cache alone.
//
// The policy only decides; the caller owns the slot maps and the uploads (see Gemma-4 Model::adapt_experts).
#include <cstdint>
#include <vector>

namespace engine::moe {

class AdaptiveExpertPolicy {
 public:
  struct Upload {
    int slot, evict_key, key;  // replace evict_key (may be -1) in `slot` with key
  };
  // dynamic_slots[i] initially holds initial_keys[i] (or -1). Upload budget: uploads_per_token per token, saved up
  // to `burst` (burst <= uploads_per_token: no carry-over). A miss replaces the coldest dynamic slot only if its
  // decayed score exceeds that slot's by more than `margin` (cost-aware admission; 0 = just hotter).
  AdaptiveExpertPolicy(int n_keys, std::vector<int> dynamic_slots, const std::vector<int>& initial_keys,
                       float decay, int uploads_per_token, int burst = 0, float margin = 0.0f);

  void observe(int key, bool resident) {  // one routed (token, expert)
    score_[key] += 1.0f;
    if (!resident) missed_.push_back(key);
  }
  // Ends a token: decays scores and returns the replacements to make now (keys in flight are excluded until
  // complete() is called for them).
  const std::vector<Upload>& end_token();
  void complete(const Upload& u);  // the upload landed: u.key now lives in u.slot

  // Phase-shared slots (e.g. memory that holds prefill buffers while a prefill runs): disabled slots are never chosen;
  // disabling forgets their keys (returned, for the caller to unassign; no upload may be in flight to them), enabling
  // makes them free slots that the policy fills first. While enabled slots are free, end_token may start up to
  // `fill_bonus` uploads beyond the normal budget.
  std::vector<int> disable_slots(const std::vector<int>& slots);
  void enable_slots(const std::vector<int>& slots);
  void set_fill_bonus(int n) { fill_bonus_ = n; }
  int free_slots() const;

  uint64_t uploads() const { return uploads_; }
  int dynamic_slots() const { return static_cast<int>(slots_.size()); }

 private:
  std::vector<float> score_;
  std::vector<int> slots_, slot_key_;  // dynamic slot ids and the key each holds (-1: free / in flight)
  std::vector<uint8_t> busy_;          // slot has an upload in flight
  std::vector<uint8_t> disabled_;      // slot temporarily unavailable (phase-shared memory in use elsewhere)
  int fill_bonus_ = 0;
  std::vector<uint8_t> pending_key_;   // key is being uploaded
  std::vector<int> missed_;
  std::vector<Upload> out_;
  float decay_;
  int per_token_, burst_;
  float margin_, bucket_ = 0.0f;
  uint64_t uploads_ = 0;
};

}  // namespace engine::moe
