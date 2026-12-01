#pragma once
// Fused decode kernels specific to Gemma-4's layer structure.
#include <cuda_runtime.h>

namespace g4 {

// x += rms(o) * w_pa;  then with x̂ = x / rms(x):
//   rn = x̂ * router_scale / sqrt(hidden)     (router input)
//   he = x̂ * pre_ffw_norm_2                  (expert input)
void post_attn_fused(float* x, const float* o, const float* w_pa, const float* router_scale, const float* w_pre2,
                     float* rn, float* he, cudaStream_t s);

// The same for n rows (x, o, rn: [n][hidden]; he of row j at he + j * he_stride), bitwise identical per row.
void post_attn_fused_rows(float* x, const float* o, const float* w_pa, const float* router_scale, const float* w_pre2,
                          float* rn, float* he, int he_stride, int n, cudaStream_t s);
// Router + top-8 for n rows (rn [n][hidden]; row j's ex block at ex + j * kExSize; counters[n] start at 0), no
// publish; bitwise identical per row to router_topk_publish.
void router_topk_rows(const float* Wr, const float* rn, const float* per_expert_scale, float* ex, int* counters, int n,
                      cudaStream_t s);

// logits = Wr . rn (f32 router, 128 x hidden) into ex[kExLogits..], then (last block to finish) top-8 routing into
// ex[kExIds..] / ex[kExW..]. If host_ex != nullptr, also copies the whole ex buffer (expert input | logits | ids |
// weights) to mapped host memory and publishes *flag = (*seq) * 64 + tag (system scope) for the CPU.
// `counter` is a device int that must start at 0 (the kernel resets it).
void router_topk_publish(const float* Wr, const float* rn, const float* per_expert_scale, float* ex, int* counter,
                         float* host_ex, int* flag, const int* seq, int tag, cudaStream_t s);

}  // namespace g4
