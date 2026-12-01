#include "engine/models/gemma4_26b/weights.h"

#include <cuda_runtime.h>

#include <cstring>
#include <sstream>

#include "engine/core/cuda_check.h"

namespace g4 {

Weights::Weights(const std::string& dir) {
  {
    std::istringstream in(engine::read_text_file(dir + "/gpu.index"));
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty()) continue;
      std::istringstream ls(line);
      std::string name;
      Entry e;
      ls >> name >> e.type >> e.offset >> e.nbytes;
      std::string tokn;
      bool planes = false;
      while (ls >> tokn) {
        if (tokn == "|") { planes = true; continue; }
        if (planes) e.planes.push_back(std::stoull(tokn)); else e.shape.push_back(std::stoll(tokn));
      }
      index_[name] = e;
    }
  }
  {
    engine::MappedFile gpu(dir + "/gpu.bin", true);
    gpu_bytes_ = gpu.size();
    CUDA_CHECK(cudaMalloc(&gpu_base_, gpu_bytes_));
    CUDA_CHECK(cudaMemcpy(gpu_base_, gpu.data(), gpu_bytes_, cudaMemcpyHostToDevice));
    // per-expert scales are needed on the host (routing happens on the CPU in v1)
    for (int l = 0; l < kLayers; l++) {
      const Entry& e = index_.at("blk." + std::to_string(l) + ".ffn_down_exps.scale");
      std::memcpy(layers[l].per_expert_scale.data(), gpu.data() + e.offset, sizeof(float) * kExperts);
    }
    gpu.drop_cache(0, gpu_bytes_);  // now on the GPU: free the 1.6 GB of page cache (host RAM is the scarce resource)
  }
  {
    dev("token_embd.weight", "q6s");  // type check
    const Entry& e = index_.at("token_embd.weight");
    ENGINE_CHECK(e.planes.size() == 4, "token_embd.weight: expected 4 q6s planes");
    embed.ql = gpu_base_ + e.planes[0];
    embed.qh = gpu_base_ + e.planes[1];
    embed.sc = reinterpret_cast<const int8_t*>(gpu_base_ + e.planes[2]);
    embed.d = reinterpret_cast<const uint16_t*>(gpu_base_ + e.planes[3]);
  }
  out_norm = reinterpret_cast<const float*>(dev("output_norm.weight", "f32"));
  for (int l = 0; l < kLayers; l++) {
    std::string p = "blk." + std::to_string(l) + ".";
    LayerWeights& L = layers[l];
    auto f = [&](const char* n) { return reinterpret_cast<const float*>(dev(p + n, "f32")); };
    auto q = [&](const char* n) { return dev(p + n, "q4s"); };
    L.wq = q("attn_q.weight");
    L.wk = q("attn_k.weight");
    L.wv = is_global(l) ? nullptr : q("attn_v.weight");
    L.wo = q("attn_output.weight");
    L.q_norm = f("attn_q_norm.weight");
    L.k_norm = f("attn_k_norm.weight");
    L.attn_norm = f("attn_norm.weight");
    L.post_attn_norm = f("post_attention_norm.weight");
    L.w_gate = q("ffn_gate.weight");
    L.w_up = q("ffn_up.weight");
    L.w_down = q("ffn_down.weight");
    L.ffn_norm = f("ffn_norm.weight");
    L.post_ffw_norm_1 = f("post_ffw_norm_1.weight");
    L.post_ffw_norm_2 = f("post_ffw_norm_2.weight");
    L.pre_ffw_norm_2 = f("pre_ffw_norm_2.weight");
    L.post_ffw_norm = f("post_ffw_norm.weight");
    L.router_w = f("ffn_gate_inp.weight");
    L.router_scale = f("ffn_gate_inp.scale");
    L.layer_scale = f("layer_output_scale.weight");
    L.expert_scale = f("ffn_down_exps.scale");
  }
  // not pre-faulted: the model decides which experts stay in host memory (see Model constructor)
  experts_ = engine::MappedFile(dir + "/experts.bin", false);
  ENGINE_CHECK(experts_.size() == kExpertStride * kExperts * kLayers, "experts.bin has unexpected size %zu",
               experts_.size());
}

Weights::~Weights() {
  if (gpu_base_) cudaFree(gpu_base_);
}

const uint8_t* Weights::dev(const std::string& name, const char* type) const {
  auto it = index_.find(name);
  ENGINE_CHECK(it != index_.end(), "missing tensor %s", name.c_str());
  ENGINE_CHECK(it->second.type == type, "tensor %s has type %s, expected %s", name.c_str(), it->second.type.c_str(),
               type);
  return gpu_base_ + it->second.offset;
}

engine::cpu::ExpertWeights Weights::expert(int l, int e) const {
  const uint8_t* c = expert_chunk(l, e);
  return {c + kGuQs, reinterpret_cast<const uint16_t*>(c + kGuD), c + kDnQs, reinterpret_cast<const uint16_t*>(c + kDnD)};
}

}  // namespace g4
