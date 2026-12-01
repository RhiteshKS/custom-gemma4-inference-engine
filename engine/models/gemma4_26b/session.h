#pragma once
// A conversation session over one Model: prefix-cache reuse + generation + sampling.
//
// The KV cache always holds the token sequence `cached_` (positions 0..n-1). A new request only prefills the tokens
// after the longest common prefix with it. Global layers keep every position; local (sliding) layers keep a ring of
// kLocalRing positions, so reuse is only valid if every key still visible to the first new query survives in the ring.
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "engine/models/gemma4_26b/model.h"
#include "engine/models/gemma4_26b/tokenizer.h"

namespace g4 {

struct GenParams {
  int max_new = 512;
  float temperature = 0.0f;  // 0 = greedy (argmax on the GPU)
  int top_k = 64;
  float top_p = 0.95f;
  uint64_t seed = 0;
  bool spec = true;  // greedy: speculative decoding when the model has a drafter (same output, faster)
};

struct GenStats {
  int prompt_tokens = 0;
  int reused_tokens = 0;     // served from the prefix cache
  int prefilled_tokens = 0;  // actually prefilled
  int gen_tokens = 0;
  double ttft_ms = 0, decode_ms = 0;
  std::string finish_reason;  // "stop" | "length" | "cancelled"
};

struct ChatMessage {
  std::string role, content;
};

class Session {
 public:
  Session(Model& m, const Tokenizer& t) : m_(m), t_(t) {}

  // Gemma-4 chat prompt (thinking disabled). Previous model turns are rendered exactly the way generation produced
  // them (empty thought channel), so a follow-up request shares the whole previous conversation as a prefix.
  static std::string render(const std::vector<ChatMessage>& msgs);

  // Generates a reply. on_text receives decoded text pieces as they are produced; returning false cancels.
  GenStats generate(const std::vector<int>& prompt, const GenParams& p,
                    const std::function<bool(const std::string&)>& on_text);

  void reset() { cached_.clear(); }
  const std::vector<int>& cached() const { return cached_; }

 private:
  int reusable_prefix(const std::vector<int>& prompt) const;
  int sample(const GenParams& p);

  Model& m_;
  const Tokenizer& t_;
  std::vector<int> cached_;
  std::vector<float> logits_;
  std::mt19937_64 rng_{0x9e3779b97f4a7c15ull};
};

}  // namespace g4
