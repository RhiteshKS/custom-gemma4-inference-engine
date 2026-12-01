#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace g4 {

// One-time kernel attribute setup (must run before any CUDA graph capture).
void init_kernels(int max_ctx);

// KV cache format (process-wide, set before allocating caches / capturing graphs): fp16 (default) or fp8 e4m3 with
// one fp32 scale per (slot, kv head) row. A row (slot, h) starts at byte (slot * n_kv + h) * kv_row_bytes(D).
void set_kv_fp8(bool on);
bool kv_fp8();
size_t kv_row_bytes(int D);
// Host-side encode / decode of `rows` rows of D floats in the current format (tests).
void kv_encode_host(const float* src, size_t rows, int D, uint8_t* dst);
void kv_decode_host(const uint8_t* src, size_t rows, int D, float* dst);

// Global-layer KV cache layout (process-wide, set before allocating caches). Gemma-4 global layers share one K/V
// projection: V = rmsnorm(x), K = rope(rmsnorm(x) * k_norm) with rope on 64 of 256 pairs, so 75% of K is V * k_norm.
//   0: K and V rows of 512 halves (default)
//   1: V rows + K rows holding only the 128 rotated dims ([0,64) then [256,320))   -> 62.5% of mode 0
//   2: V rows only; the rotated part of K is rebuilt from V (sincos per position)   -> 50%
// Modes 1/2 need the fp16 cache and the layer's k_norm / inv_freq in attention_decode / attention_prefill.
void set_global_kv_mode(int mode);
int global_kv_mode();
size_t global_k_row_bytes();  // bytes per (slot, kv head) of a global layer's K cache (0 in mode 2)
// Mode 0 decode: use the single-pass kernel of modes 1/2 instead of the two-pass split kernel (benchmarks).
void set_global_single_pass(bool on);
// Single-pass global decode attention: positions whose rows each warp loads together (1, 2, 4; bitwise identical;
// default env G4_GDEC_PF, else 1).
void set_global_decode_pf(int pf);
// Global decode attention: position splits per kv head (grid = 2 x splits; 1..64, default automatic, env
// G4_GDEC_SPLITS).
// Changes the fp32 merge order (not bitwise identical to 32); fixed when the decode graph is captured.
void set_global_decode_splits(int n);
// Global decode attention v2 (default; occupancy-oriented: heads_per_warp 1 / 2 / 4, 2 blocks per SM, splits = SM
// count; env G4_GDEC_V2=0 = v1, G4_GDEC_GH): not bitwise identical to v1 (different position streams), tested
// against double precision.
void set_global_decode_v2(bool on, int heads_per_warp = 2);
// Tensor-core global decode attention for the V-only cache (mode 2; default variant 6, env G4_GDEC_TC, 0 = v2):
// variant 0 off, 1 fp16 QK (tensor cores) + fp32 PV, 2 fp32 QK + fp16 PV (tensor cores), 3 both on tensor cores,
// 4 same kernel structure in fp32 only, 5 = 3 with q / rotated K as fp16 hi + lo, 6 = 5 with P as hi + lo too;
// bt = position tile (16 / 32), st = cp.async stages (bt 16: 2..4; bt 32: 2).
void set_global_decode_tc(int variant, int bt = 16, int st = 2);
// Global prefill attention query tile: 32 / 48 / 64 rows (default kGlobalPrefillRows, env G4_GPF_ROWS).
void set_global_prefill_rows(int rows);
// Global prefill: the two warps of a pair split the Q K^T reduction and exchange partial S through shared memory
// instead of both computing all of S (default on, env G4_GPF_SHARE_S=0 disables; mode 0 at 64 rows has no room for it).
void set_global_prefill_share_s(bool on);
// Global prefill with the fp16 cache and shared S: pipelined kernel (Q in registers, cp.async K/V tiles) with up to
// `stages` tiles in flight (2..4, fewer where shared memory is short), 0 = the plain kernel. Env G4_GPF_STAGES.
void set_global_prefill_stages(int stages);
// Local prefill (fp16 cache): pipelined kernel (Q in registers, cp.async K/V ring of 2 / 3 tiles) or 0 = the plain
// tensor-core kernel. Env G4_LPF, default 2.
void set_local_prefill_pipe(int stages);
// Query tile of the pipelined local kernel: 32 / 64 rows (16 / 32 tokens x 2 heads). Env G4_LPF_ROWS, default 64.
void set_local_prefill_rows(int rows);
// Key tile of the pipelined local kernel: 32 = same arithmetic as the plain kernel (bitwise-identical, default),
// 16 = faster, equally accurate, different rounding. Env G4_LPF_BK.
void set_local_prefill_bk(int bk);

// Floats of scratch memory attention_decode needs (partial outputs of the split-K decomposition).
size_t attention_workspace_floats(int max_ctx);

// Per-head RMSNorm (+weight) and rotate-half RoPE on Q and K; V gets a weightless per-head RMSNorm.
// T tokens at positions *pos .. *pos+T-1; inputs [T][heads][D]. Writes Q to q_out and K, V to cache slot
// (pos % slot_mod, or pos if slot_mod == 0). For global layers pass v_in == k_in (V is the raw K projection).
void qkv_norm_rope(const float* q_in, const float* k_in, const float* v_in, const float* q_norm, const float* k_norm,
                   const float* inv_freq, const int* pos, int D, int n_kv, float* q_out, uint8_t* k_cache, uint8_t* v_cache,
                   int slot_mod, cudaStream_t s, int T = 1);

// Single-query attention over cached positions (split-K, GQA-grouped). Sliding layers: only the last `window`
// positions are visible, stored in a ring of `ring` slots. Global layers: window = ring = 0 (linear cache).
void attention_decode(const float* q, const uint8_t* k_cache, const uint8_t* v_cache, const int* pos, int D, int n_kv,
                      int window, int ring, float* work, float* out, cudaStream_t s, const float* k_norm = nullptr,
                      const float* inv_freq = nullptr);

// Causal attention for T new tokens at positions *p0 .. *p0+T-1 (their K/V already in the cache), over every
// visible cached position. q, out: [T][kHeads][D].
void attention_prefill(const float* q, const uint8_t* k_cache, const uint8_t* v_cache, const int* p0, int T, int D,
                       int n_kv, int window, int ring, float* out, cudaStream_t s, const float* k_norm = nullptr,
                       const float* inv_freq = nullptr);

// softmax(128 router logits) -> top-8 (ties: lower index) -> renormalise -> * per_expert_scale, per token.
// logits [T][128] -> ids [T][8], weights [T][8]. Single source of truth for routing (GPU and CPU both read it).
void route_topk(const float* logits, const float* per_expert_scale, int* ids, float* weights, cudaStream_t s,
                int T = 1);

// GPU part of the MoE (decode): for each of the 8 selected experts that is resident in the cache (slot_map >= 0),
// act[k] = W_gate_up(x) and y[k] = W_down(gelu(gate) * up). Non-resident experts are skipped.
void moe_gpu(const uint8_t* pool, size_t stride, const int* slot_map_layer, const int* ids, const float* x,
             float* act /*[8][1408]*/, float* y /*[8][2816]*/, cudaStream_t s);
// Launch configuration of moe_gpu's two kernels (warps per block x rows per warp step, each in {4, 8, 16} x {1, 2, 4};
// bitwise identical for every configuration). moe_gpu uses moe_gpu_default_config() (tools/bench_kernels/tune_moe).
struct MoeGpuConfig {
  int gu_warps = 8, gu_rows = 4, dn_warps = 8, dn_rows = 4;
};
void moe_gpu_cfg(const MoeGpuConfig& c, const uint8_t* pool, size_t stride, const int* slot_map_layer, const int* ids,
                 const float* x, float* act, float* y, cudaStream_t s);
MoeGpuConfig moe_gpu_default_config();

// moe_gpu for n_rows <= 4 rows (speculative verification): row j's ids at ids + j * ids_stride, its expert input at
// x + j * x_stride; outputs act [j*8+k][1408], y [j*8+k][2816]. Each resident expert is read once for all rows that
// chose it; every (row, expert) output is bitwise identical to moe_gpu's for that row alone.
// Row j uses the slot map at slot_map_layer + min(j, n_maps - 1) * map_stride.
void moe_gpu_rows(const uint8_t* pool, size_t stride, const int* slot_map_layer, int map_stride, int n_maps,
                  const int* ids, int ids_stride, int n_rows, const float* x, int x_stride, float* act, float* y,
                  cudaStream_t s);
// ffn_combine for n rows (x / m / cpu_moe [n][2816], y_gpu [n*8][2816], ids / weights of row j in the ex_ layout at
// ex + j * ex_stride + ids_off / w_off); bitwise identical to ffn_combine per row.
void ffn_combine_rows_ex(float* x, const float* m, const float* w1, const float* cpu_moe, const float* y_gpu,
                         const float* ex, int ex_stride, int ids_off, int w_off, const int* slot_map_layer,
                         int map_stride, int n_maps, const float* w2, const float* w_post, const float* layer_scale,
                         int n, cudaStream_t s);

// Decode: moe = cpu_moe + sum over resident k of w[k] * y[k];
// x = (x + rms(rms(m)*w1 + rms(moe)*w2) * w_post) * (*layer_scale)
void ffn_combine(float* x, const float* m, const float* w1, const float* cpu_moe, const float* y_gpu,
                 const int* ids, const float* weights, const int* slot_map_layer, const float* w2,
                 const float* w_post, const float* layer_scale, cudaStream_t s);

// Layer-major prefill: per token, moe = moe_a[t] + moe_b[t] (CPU part + GPU part; moe_a may be null), then the same
// combine.
void ffn_combine_rows2(float* x, const float* m, const float* w1, const float* moe_a, const float* moe_b,
                       const float* w2, const float* w_post, const float* layer_scale, int T, cudaStream_t s);

// Deterministic scatter-add of one wave of expert outputs: for each of U tokens,
//   acc[utok[u]] += sum_{j in uoff[u]..uoff[u+1]} pw[j] * y[plist[j]]     (fixed order -> reproducible)
void moe_wave_scatter(const float* y, const int* utok, const int* uoff, const int* plist, const float* pw, int U,
                      float* acc, cudaStream_t s);

// Prefill: same per token, with GPU expert outputs addressed through flat[t][k] (-1 = computed on the CPU).
void ffn_combine_rows(float* x, const float* m, const float* w1, const float* cpu_moe, const float* y_flat,
                      const int* flat, const float* weights, const float* w2, const float* w_post,
                      const float* layer_scale, int T, cudaStream_t s);

}  // namespace g4
