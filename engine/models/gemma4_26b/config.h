#pragma once
// Gemma-4 26B-A4B: every shape is a compile-time constant (this engine runs exactly one model).
#include <cstddef>

namespace g4 {

constexpr int kHidden = 2816;
constexpr int kLayers = 30;
constexpr int kHeads = 16;
constexpr int kVocab = 262144;
constexpr float kEps = 1e-6f;
constexpr float kLogitCap = 30.0f;

// local ("sliding") layers
constexpr int kLocalHeadDim = 256;
constexpr int kLocalKvHeads = 8;
constexpr int kWindow = 1024;
// Prompt tokens processed per batched prefill pass. The local KV ring holds window + chunk positions so the
// oldest key still visible to the first query of a chunk survives while the chunk's own keys are written.
constexpr int kPrefillChunk = 256;
constexpr int kLocalRing = kWindow + kPrefillChunk;
constexpr float kLocalRopeBase = 10000.0f;
// global layers (every 6th, l % 6 == 5): K = V projection, partial "proportional" rope
constexpr int kGlobalHeadDim = 512;
constexpr int kGlobalKvHeads = 2;
constexpr int kGlobalRotPairs = 64;  // of 256 frequency pairs
constexpr float kGlobalRopeBase = 1000000.0f;
// prefill attention query tile of global layers (rows = tokens x 8 query heads of one kv head): 32 / 48 / 64
constexpr int kGlobalPrefillRows = 64;

constexpr bool is_global(int l) { return l % 6 == 5; }
constexpr int head_dim(int l) { return is_global(l) ? kGlobalHeadDim : kLocalHeadDim; }
constexpr int kv_heads(int l) { return is_global(l) ? kGlobalKvHeads : kLocalKvHeads; }

// dense MLP
constexpr int kFF = 2112;
// MoE
constexpr int kExperts = 128;
constexpr int kTopK = 8;
constexpr int kExpertFF = 704;
constexpr size_t kExpertBytes = size_t(2 * kExpertFF) * (kHidden / 32) * 18 + size_t(kHidden) * (kExpertFF / 32) * 18;
constexpr size_t kExpertStride = (kExpertBytes + 4095) / 4096 * 4096;
// offsets inside one expert chunk (tools/convert.py)
constexpr size_t kGuQs = 0;
constexpr size_t kGuD = kGuQs + size_t(2 * kExpertFF) * (kHidden / 32) * 16;
constexpr size_t kDnQs = kGuD + size_t(2 * kExpertFF) * (kHidden / 32) * 2;
constexpr size_t kDnD = kDnQs + size_t(kHidden) * (kExpertFF / 32) * 16;
static_assert(kDnD + size_t(kHidden) * (kExpertFF / 32) * 2 == kExpertBytes);

// special tokens
constexpr int kBos = 2;
constexpr int kEos = 1;
constexpr int kEndOfTurn = 106;

}  // namespace g4
