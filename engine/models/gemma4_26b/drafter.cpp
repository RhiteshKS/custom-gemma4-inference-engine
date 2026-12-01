// MTP drafter (see drafter.h).
#include "engine/models/gemma4_26b/drafter.h"

#include <cmath>
#include <cstdio>
#include <sstream>
#include <unordered_map>

#include "engine/core/cuda_check.h"
#include "engine/core/mmap_file.h"
#include "engine/kernels/cuda/gemv_fused.h"
#include "engine/kernels/cuda/hostlink.h"
#include "engine/models/gemma4_26b/config.h"
#include "engine/models/gemma4_26b/kernels.h"

namespace g4 {

namespace ec = engine::cuda;

void draft_argmax(const float* x, int n, unsigned long long* key, int* out, cudaStream_t s);
void draft_scale(float* x, const float* scale, int n, cudaStream_t s);

template <typename T>
static T* dzero(size_t n) {
  T* p;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}

Drafter::Drafter(const std::string& base, const DraftTarget& t, int vocab_rows)
    : t_(t), vocab_rows_(vocab_rows > 0 && vocab_rows < kVocab ? vocab_rows : kVocab) {
  std::unordered_map<std::string, std::pair<std::string, size_t>> index;  // name -> (type, offset)
  {
    std::istringstream in(engine::read_text_file(base + ".index"));
    std::string line;
    while (std::getline(in, line)) {
      std::istringstream ls(line);
      std::string name, type;
      size_t off, nbytes;
      if (ls >> name >> type >> off >> nbytes) index[name] = {type, off};
    }
  }
  engine::MappedFile f(base + ".bin", true);
  bytes_ = f.size();
  CUDA_CHECK(cudaMalloc(&base_, f.size()));
  CUDA_CHECK(cudaMemcpy(base_, f.data(), f.size(), cudaMemcpyHostToDevice));
  f.drop_cache(0, f.size());
  auto get = [&](const std::string& n, const char* type) -> const uint8_t* {
    auto it = index.find(n);
    ENGINE_CHECK(it != index.end(), "drafter tensor %s missing", n.c_str());
    ENGINE_CHECK(it->second.first == type, "drafter tensor %s: type %s", n.c_str(), it->second.first.c_str());
    return base_ + it->second.second;
  };
  auto f32 = [&](const std::string& n) { return reinterpret_cast<const float*>(get(n, "f32")); };
  for (int i = 0; i < kLayers; i++) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    Layer& L = L_[i];
    L.wq = get(p + "self_attn.q_proj.weight", "q4s");
    L.wo = get(p + "self_attn.o_proj.weight", "q4s");
    L.wg = get(p + "mlp.gate_proj.weight", "q4s");
    L.wu = get(p + "mlp.up_proj.weight", "q4s");
    L.wd = get(p + "mlp.down_proj.weight", "q4s");
    L.q_norm = f32(p + "self_attn.q_norm.weight");
    L.in_ln = f32(p + "input_layernorm.weight");
    L.post_attn_ln = f32(p + "post_attention_layernorm.weight");
    L.pre_ffw_ln = f32(p + "pre_feedforward_layernorm.weight");
    L.post_ffw_ln = f32(p + "post_feedforward_layernorm.weight");
    L.scalar = f32(p + "layer_scalar");
  }
  pre_ = get("pre_projection.weight", "q4s");
  post_ = get("post_projection.weight", "q4s");
  lm_ = get("model.embed_tokens.weight", "q4s");  // tied LM head [vocab][1024]
  if (vocab_rows_ < kVocab) {
    // q4s keeps all rows' nibbles, then all rows' scales: the first N rows need their own compact copy
    const size_t qs = size_t(kHid) / 2, sc = size_t(kHid) / 32 * 2;
    CUDA_CHECK(cudaMalloc(&lm_small_, size_t(vocab_rows_) * (qs + sc)));
    CUDA_CHECK(cudaMemcpy(lm_small_, lm_, size_t(vocab_rows_) * qs, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(lm_small_ + size_t(vocab_rows_) * qs, lm_ + size_t(kVocab) * qs, size_t(vocab_rows_) * sc,
                          cudaMemcpyDeviceToDevice));
    lm_ = lm_small_;
  }
  norm_ = f32("model.norm.weight");
  in_ = dzero<float>(2 * kHidden);
  x_ = dzero<float>(kHid);
  q_ = dzero<float>(kHeads * kGlobalHeadDim);
  qr_ = dzero<float>(kHeads * kGlobalHeadDim);
  att_ = dzero<float>(kHeads * kGlobalHeadDim);
  o_ = dzero<float>(kHid);
  a_ = dzero<float>(kFF);
  m_ = dzero<float>(kHid);
  xf_ = dzero<float>(kHid);
  logits_ = dzero<float>(kVocab);
  d_io_ = dzero<int>(4);
  d_out_ = dzero<int>(kMaxDraft);
  d_key_ = dzero<unsigned long long>(1);
  CUDA_CHECK(cudaHostAlloc(&h_io_, sizeof(int) * 4, cudaHostAllocDefault));
  CUDA_CHECK(cudaHostAlloc(&h_out_, sizeof(int) * kMaxDraft, cudaHostAllocDefault));
}

Drafter::~Drafter() {
  for (auto g : graph_)
    if (g) cudaGraphExecDestroy(g);
  for (void* p : {static_cast<void*>(base_), static_cast<void*>(lm_small_), static_cast<void*>(in_), static_cast<void*>(x_), static_cast<void*>(q_),
                  static_cast<void*>(qr_), static_cast<void*>(att_), static_cast<void*>(o_), static_cast<void*>(a_),
                  static_cast<void*>(m_), static_cast<void*>(xf_), static_cast<void*>(logits_),
                  static_cast<void*>(d_io_), static_cast<void*>(d_out_), static_cast<void*>(d_key_)})
    cudaFree(p);
  cudaFreeHost(h_io_);
  cudaFreeHost(h_out_);
}

void Drafter::enqueue(int k) {
  cudaStream_t s = t_.s;
  const int* tok = d_io_;
  for (int step = 0; step < k; step++) {
    ec::embed_q6s(t_.embed, kHidden, tok, std::sqrt(float(kHidden)), in_, s);
    ec::gemv_q4s_fused({pre_, kHid, x_}, {}, {}, 2 * kHidden, in_, nullptr, kEps, 1.0f, s);
    for (int i = 0; i < kLayers; i++) {
      const Layer& L = L_[i];
      const bool full = i == kLayers - 1;
      const int D = full ? kGlobalHeadDim : kLocalHeadDim, nkv = full ? kGlobalKvHeads : kLocalKvHeads;
      ec::gemv_q4s_fused({L.wq, kHeads * D, q_}, {}, {}, kHid, x_, L.in_ln, kEps, 1.0f, s);
      // Q norm + RoPE at position q (Q only: n_kv = 0)
      qkv_norm_rope(q_, q_, q_, L.q_norm, L.q_norm, full ? t_.inv_freq_global : t_.inv_freq_local, d_io_ + 1, D, 0,
                    qr_, nullptr, nullptr, 0, s);
      attention_decode(qr_, full ? t_.k_global : t_.k_local, full ? t_.v_global : t_.v_local, d_io_ + 2, D, nkv,
                       full ? 0 : kWindow, full ? 0 : kLocalRing, t_.att_work, att_, s,
                       full ? t_.k_norm_global : nullptr, full ? t_.inv_freq_global : nullptr);
      ec::gemv_q4s_fused({L.wo, kHid, o_}, {}, {}, kHeads * D, att_, nullptr, kEps, 1.0f, s);
      ec::add_rmsnorm(x_, o_, L.post_attn_ln, kEps, kHid, s);
      ec::gemv_q4s_gate_up_gelu(L.wg, L.wu, kFF, kHid, x_, L.pre_ffw_ln, kEps, a_, s);
      ec::gemv_q4s_fused({L.wd, kHid, m_}, {}, {}, kFF, a_, nullptr, kEps, 1.0f, s);
      ec::add_rmsnorm(x_, m_, L.post_ffw_ln, kEps, kHid, s);
      draft_scale(x_, L.scalar, kHid, s);
    }
    ec::rmsnorm(x_, norm_, 1.0f, kEps, xf_, kHid, s);
    if (step + 1 < k)  // the next step's state input
      ec::gemv_q4s_fused({post_, kHidden, in_ + kHidden}, {}, {}, kHid, xf_, nullptr, kEps, 1.0f, s);
    ec::gemv_q4s_fused({lm_, vocab_rows_, logits_}, {}, {}, kHid, xf_, nullptr, kEps, 1.0f, s);
    draft_argmax(logits_, vocab_rows_, d_key_, d_out_ + step, s);
    tok = d_out_ + step;
  }
  if (out_dst_) ec::copy_mapped_ints(d_out_, k, out_dst_, s);
}

void Drafter::draft(int t, int q, const float* h_prev, int k) {
  ENGINE_CHECK(q >= 1 && k >= 1 && k <= kMaxDraft, "bad draft request (q %d, k %d)", q, k);
  cudaStream_t s = t_.s;
  h_io_[0] = t;
  h_io_[1] = q;
  h_io_[2] = q - 1;
  CUDA_CHECK(cudaMemcpyAsync(d_io_, h_io_, 3 * sizeof(int), cudaMemcpyHostToDevice, s));
  CUDA_CHECK(cudaMemcpyAsync(in_ + kHidden, h_prev, sizeof(float) * kHidden, cudaMemcpyDeviceToDevice, s));
  if (!graph_[k]) {
    cudaGraph_t g;
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    enqueue(k);
    CUDA_CHECK(cudaStreamEndCapture(s, &g));
    CUDA_CHECK(cudaGraphInstantiate(&graph_[k], g, 0));
    CUDA_CHECK(cudaGraphDestroy(g));
  }
  CUDA_CHECK(cudaGraphLaunch(graph_[k], s));
  CUDA_CHECK(cudaMemcpyAsync(h_out_, d_out_, sizeof(int) * k, cudaMemcpyDeviceToHost, s));
}

void Drafter::sync() { CUDA_CHECK(cudaStreamSynchronize(t_.s)); }

}  // namespace g4
