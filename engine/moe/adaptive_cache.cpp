#include "engine/moe/adaptive_cache.h"

#include <algorithm>

namespace engine::moe {

AdaptiveExpertPolicy::AdaptiveExpertPolicy(int n_keys, std::vector<int> dynamic_slots,
                                           const std::vector<int>& initial_keys, float decay, int uploads_per_token,
                                           int burst, float margin)
    : score_(n_keys, 0.0f),
      slots_(std::move(dynamic_slots)),
      slot_key_(initial_keys),
      busy_(slots_.size(), 0),
      disabled_(slots_.size(), 0),
      pending_key_(n_keys, 0),
      decay_(decay),
      per_token_(uploads_per_token),
      burst_(std::max(burst, uploads_per_token)),
      margin_(margin) {
  slot_key_.resize(slots_.size(), -1);
}

const std::vector<AdaptiveExpertPolicy::Upload>& AdaptiveExpertPolicy::end_token() {
  out_.clear();
  // upload budget: a token bucket refilled by per_token_ each token, holding at most burst_ (burst_ == per_token_:
  // exactly per_token_ per token, unused budget is not carried over)
  bucket_ = std::min<float>(static_cast<float>(burst_), bucket_ + static_cast<float>(per_token_));
  const int base_budget = static_cast<int>(bucket_);
  const int budget = base_budget + (fill_bonus_ > 0 && free_slots() > 0 ? fill_bonus_ : 0);
  // hottest misses first (ties: lower key), each key once
  std::sort(missed_.begin(), missed_.end(), [&](int a, int b) {
    return score_[a] != score_[b] ? score_[a] > score_[b] : a < b;
  });
  missed_.erase(std::unique(missed_.begin(), missed_.end()), missed_.end());
  for (int k : missed_) {
    if (static_cast<int>(out_.size()) >= budget) break;
    if (pending_key_[k]) continue;
    // coldest dynamic slot that is not being refilled (free slots count as score -1)
    int best = -1;
    float best_score = 0;
    for (size_t i = 0; i < slots_.size(); i++) {
      if (busy_[i] || disabled_[i]) continue;
      const float s = slot_key_[i] < 0 ? -1.0f : score_[slot_key_[i]];
      if (best < 0 || s < best_score) {
        best = static_cast<int>(i);
        best_score = s;
      }
    }
    // cost-aware admission: an upload costs PCIe + RAM bandwidth (slowing concurrent CPU experts), so the miss must be
    // hotter than the coldest slot by margin_ (expected extra uses); margin_ 0: just hotter
    if (best < 0 || best_score + margin_ >= score_[k]) break;
    out_.push_back({slots_[best], slot_key_[best], k});
    busy_[best] = 1;
    pending_key_[k] = 1;
    slot_key_[best] = -1;
    uploads_++;
  }
  bucket_ -= static_cast<float>(std::min<int>(static_cast<int>(out_.size()), base_budget));
  missed_.clear();
  for (float& s : score_) s *= decay_;
  return out_;
}

std::vector<int> AdaptiveExpertPolicy::disable_slots(const std::vector<int>& slots) {
  std::vector<int> keys;
  for (size_t i = 0; i < slots_.size(); i++) {
    if (std::find(slots.begin(), slots.end(), slots_[i]) == slots.end()) continue;
    disabled_[i] = 1;
    if (slot_key_[i] >= 0) keys.push_back(slot_key_[i]);
    slot_key_[i] = -1;
  }
  return keys;
}

void AdaptiveExpertPolicy::enable_slots(const std::vector<int>& slots) {
  for (size_t i = 0; i < slots_.size(); i++)
    if (std::find(slots.begin(), slots.end(), slots_[i]) != slots.end()) disabled_[i] = 0;
}

int AdaptiveExpertPolicy::free_slots() const {
  int n = 0;
  for (size_t i = 0; i < slots_.size(); i++) n += !disabled_[i] && !busy_[i] && slot_key_[i] < 0;
  return n;
}

void AdaptiveExpertPolicy::complete(const Upload& u) {
  for (size_t i = 0; i < slots_.size(); i++)
    if (slots_[i] == u.slot) {
      busy_[i] = 0;
      slot_key_[i] = u.key;
    }
  pending_key_[u.key] = 0;
}

}  // namespace engine::moe
