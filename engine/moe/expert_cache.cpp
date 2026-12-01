#include "engine/moe/expert_cache.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <string>
#include <fstream>
#include <numeric>

#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/hostlink.h"

namespace engine::moe {

ExpertCache::ExpertCache(int n_layers, int n_experts, size_t stride)
    : n_layers_(n_layers), n_experts_(n_experts), stride_(stride), slot_host_(n_layers * n_experts, -1) {
  CUDA_CHECK(cudaMalloc(&slot_dev_, sizeof(int) * n_layers * n_experts));
  CUDA_CHECK(cudaMemcpy(slot_dev_, slot_host_.data(), sizeof(int) * slot_host_.size(), cudaMemcpyHostToDevice));
}

ExpertCache::~ExpertCache() {
  if (pool_) cudaFree(pool_);
  if (slot_dev_) cudaFree(slot_dev_);
  if (slot_pinned_) cudaFreeHost(slot_pinned_);
}

void ExpertCache::assign(int key, int slot) {
  if (slot_key_[slot] >= 0) slot_host_[slot_key_[slot]] = -1;
  if (slot_host_[key] >= 0) slot_key_[slot_host_[key]] = -1;
  slot_host_[key] = slot;
  slot_key_[slot] = key;
  dirty_ = true;
}

void ExpertCache::unassign(int key) {
  const int s = slot_host_[key];
  if (s < 0) return;
  slot_key_[s] = -1;
  slot_host_[key] = -1;
  dirty_ = true;
}

void ExpertCache::ensure_staging() {
  if (slot_pinned_) return;
  CUDA_CHECK(cudaHostAlloc(&slot_pinned_, sizeof(int) * slot_host_.size(), cudaHostAllocMapped));
  CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&slot_pinned_dev_), slot_pinned_, 0));
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_map_, cudaEventDisableTiming));
  std::copy(slot_host_.begin(), slot_host_.end(), slot_pinned_);
}

void ExpertCache::copy_staged_to_device(cudaStream_t s) {
  engine::cuda::copy_mapped_ints(slot_pinned_dev_, static_cast<int>(slot_host_.size()), slot_dev_, s);
}

void ExpertCache::stage_device_map() {
  if (!dirty_) return;
  ensure_staging();
  CUDA_CHECK(cudaEventSynchronize(ev_map_));  // a copy queued by sync_device_map has read the staging copy
  std::copy(slot_host_.begin(), slot_host_.end(), slot_pinned_);
  dirty_ = false;
  staged_ = true;
}

void ExpertCache::sync_device_map(cudaStream_t s) {
  if (!dirty_ && !staged_) return;
  // Default: a kernel reads the mapped staging copy (zero-copy). cudaMemcpyAsync (G4_MAP_SYNC=copy) queues behind
  // the adaptive cache's expert uploads on the single copy engine, and the next decode graph waits for it: graph
  // launch -> first kernel 161 -> 402 us with uploads (tools/profile_decode).
  static const bool use_copy = [] {
    const char* v = std::getenv("G4_MAP_SYNC");
    return v && std::string(v) == "copy";
  }();
  ensure_staging();
  CUDA_CHECK(cudaEventSynchronize(ev_map_));  // previous upload has read the staging copy
  if (dirty_) std::copy(slot_host_.begin(), slot_host_.end(), slot_pinned_);
  if (use_copy)
    CUDA_CHECK(cudaMemcpyAsync(slot_dev_, slot_pinned_, sizeof(int) * slot_host_.size(), cudaMemcpyHostToDevice, s));
  else
    engine::cuda::copy_mapped_ints(slot_pinned_dev_, static_cast<int>(slot_host_.size()), slot_dev_, s);
  CUDA_CHECK(cudaEventRecord(ev_map_, s));
  dirty_ = staged_ = false;
}

int ExpertCache::capacity_for_free_memory(size_t stride, size_t reserve_bytes) {
  size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  if (free_b <= reserve_bytes) return 0;
  return static_cast<int>((free_b - reserve_bytes) / stride);
}

int ExpertCache::load_most_used(const std::vector<uint64_t>& counts, int capacity,
                                const std::function<const uint8_t*(int, int)>& src, int staging_slots,
                                int extra_slots) {
  const int n = n_layers_ * n_experts_;
  capacity = std::clamp(capacity, 0, n);
  n_staging_ = std::max(0, staging_slots);
  n_extra_ = std::max(0, extra_slots);
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  // most used first; ties broken by index so the choice is deterministic
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[a] > counts[b]; });
  if (pool_) cudaFree(pool_);
  pool_ = nullptr;
  std::fill(slot_host_.begin(), slot_host_.end(), -1);
  slot_key_.assign(capacity + n_staging_ + n_extra_, -1);
  if (capacity + n_staging_ + n_extra_ > 0)
    CUDA_CHECK(cudaMalloc(&pool_, stride_ * (capacity + n_staging_ + n_extra_)));
  uint64_t hit = 0, total = std::accumulate(counts.begin(), counts.end(), uint64_t{0});
  for (int s = 0; s < capacity; s++) {
    int id = order[s];
    int l = id / n_experts_, e = id % n_experts_;
    CUDA_CHECK(cudaMemcpy(pool_ + stride_ * s, src(l, e), stride_, cudaMemcpyHostToDevice));
    slot_host_[id] = s;
    slot_key_[s] = id;
    hit += counts[id];
  }
  CUDA_CHECK(cudaMemcpy(slot_dev_, slot_host_.data(), sizeof(int) * n, cudaMemcpyHostToDevice));
  n_cached_ = capacity;
  hit_rate_ = total ? double(hit) / double(total) : double(capacity) / n;
  return capacity;
}

std::vector<uint64_t> read_counts(const std::string& path, int n_layers, int n_experts) {
  std::vector<uint64_t> c(static_cast<size_t>(n_layers) * n_experts, 0);
  std::ifstream f(path);
  if (!f) return {};
  for (auto& v : c) f >> v;
  return c;
}

}  // namespace engine::moe
