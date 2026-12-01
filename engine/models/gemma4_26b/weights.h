#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/core/mmap_file.h"
#include "engine/kernels/cpu/q4_cpu.h"
#include "engine/kernels/cuda/ops.h"
#include "engine/models/gemma4_26b/config.h"

namespace g4 {

struct LayerWeights {
  // device pointers
  const uint8_t *wq, *wk, *wv, *wo;            // q4s (wv == nullptr on global layers)
  const float *q_norm, *k_norm;
  const float *attn_norm, *post_attn_norm;
  const uint8_t *w_gate, *w_up, *w_down;       // dense MLP, q4s
  const float *ffn_norm, *post_ffw_norm_1, *post_ffw_norm_2, *pre_ffw_norm_2, *post_ffw_norm;
  const float *router_w, *router_scale;        // f32 [128][2816], [2816]
  const float* layer_scale;                    // f32 [1]
  const float* expert_scale;                   // f32 [128] per-expert output scale (device)
  // host
  std::array<float, kExperts> per_expert_scale;
};

class Weights {
 public:
  explicit Weights(const std::string& dir);
  ~Weights();

  engine::cuda::Q6Planes embed{};   // device, q6s [vocab][hidden] (input embedding and tied LM head)
  const float* out_norm = nullptr;  // device
  std::array<LayerWeights, kLayers> layers{};

  // expert e of layer l, in host memory (mmap of experts.bin)
  engine::cpu::ExpertWeights expert(int l, int e) const;
  const uint8_t* expert_chunk(int l, int e) const {
    return experts_.data() + (static_cast<size_t>(l) * kExperts + e) * kExpertStride;
  }

  size_t gpu_bytes() const { return gpu_bytes_; }

  // Page-cache hints for one expert chunk of experts.bin.
  void prefetch_expert(int l, int e) const {
    experts_.will_need((static_cast<size_t>(l) * kExperts + e) * kExpertStride, kExpertStride);
  }
  // Experts held elsewhere (GPU cache or pinned copy): drop them from the page cache entirely.
  void release_expert(int l, int e) const {
    experts_.drop_cache((static_cast<size_t>(l) * kExperts + e) * kExpertStride, kExpertStride);
  }
  // The same for `count` consecutive experts (flat ids l * kExperts + e) in one range: per-expert ranges cannot drop
  // the (transparent huge) pages that straddle two experts.
  void release_experts(int first, int count) const {
    experts_.drop_cache(static_cast<size_t>(first) * kExpertStride, static_cast<size_t>(count) * kExpertStride);
  }

 private:
  struct Entry {
    std::string type;
    size_t offset, nbytes;
    std::vector<int64_t> shape;
    std::vector<size_t> planes;  // q6s: offsets of the ql, qh, sc, d planes
  };
  const uint8_t* dev(const std::string& name, const char* type) const;

  std::unordered_map<std::string, Entry> index_;
  uint8_t* gpu_base_ = nullptr;
  size_t gpu_bytes_ = 0;
  engine::MappedFile experts_;
};

}  // namespace g4
