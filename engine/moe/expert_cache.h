#pragma once
// GPU-resident expert cache for MoE models whose experts don't all fit in VRAM (reusable).
// Each expert is one contiguous chunk of `stride` bytes in host memory; the cache copies the
// chosen chunks into one device pool and keeps a [layer][expert] -> slot map (-1 = not resident)
// both on the host and on the device.
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace engine::moe {

class ExpertCache {
 public:
  ExpertCache(int n_layers, int n_experts, size_t stride);
  ~ExpertCache();
  ExpertCache(const ExpertCache&) = delete;
  ExpertCache& operator=(const ExpertCache&) = delete;

  // Chooses the `capacity` most frequently used experts (counts[l*n_experts+e]) and uploads them.
  // `src(l, e)` returns the host pointer of an expert chunk. Returns the number of experts cached.
  // `staging_slots` extra slots are reserved after the cached ones for experts streamed in on demand.
  // `extra_slots` more slots follow the staging ones (a phase-shared region: the caller can carve other buffers out of
  // it or use the slots for experts; see extra_slot / extra_region).
  int load_most_used(const std::vector<uint64_t>& counts, int capacity,
                     const std::function<const uint8_t*(int, int)>& src, int staging_slots = 0, int extra_slots = 0);

  // Slot index of staging slot i (valid for i < staging_slots()).
  int staging_slot(int i) const { return n_cached_ + i; }
  int staging_slots() const { return n_staging_; }
  // Extra slots after the staging slots (one contiguous region of extra_slots() x stride bytes).
  int extra_slot(int i) const { return n_cached_ + n_staging_ + i; }
  int extra_slots() const { return n_extra_; }
  uint8_t* extra_region() const { return pool_ + stride_ * static_cast<size_t>(n_cached_ + n_staging_); }
  uint8_t* slot_ptr(int slot) const { return pool_ + stride_ * static_cast<size_t>(slot); }

  // Slots that fit in the currently free device memory minus `reserve_bytes`.
  static int capacity_for_free_memory(size_t stride, size_t reserve_bytes);

  int slot(int l, int e) const { return slot_host_[l * n_experts_ + e]; }
  const int* slot_map_host() const { return slot_host_.data(); }  // [n_layers][n_experts]
  const int* slot_map_device() const { return slot_dev_; }  // [n_layers][n_experts]

  // Re-assignment of cached slots (adaptive caching). Changes apply to the host map at once and to the device map at
  // the next sync_device_map(); callers must change maps only where no kernel can read them concurrently.
  void assign(int key, int slot);  // key = l * n_experts + e becomes resident in `slot`
  void unassign(int key);          // key is no longer resident (its slot is free for reuse)
  int key_in_slot(int slot) const { return slot_key_[slot]; }  // -1: none
  // Enqueues the host map -> device map copy on `s` if anything changed since the last sync.
  void sync_device_map(cudaStream_t s);
  // For a CUDA graph that copies the map itself (a persistent decode loop: kernels queued on the stream would only run
  // after the loop): host map -> pinned staging copy only, if changed. The graph runs copy_staged_to_device() at its
  // start; a later sync_device_map() also copies anything staged.
  void stage_device_map();
  void copy_staged_to_device(cudaStream_t s);  // staging copy -> device map (a kernel; capturable in a graph)
  void ensure_staging();                       // allocate the staging copy (call before capturing the copy)
  const uint8_t* pool() const { return pool_; }
  size_t stride() const { return stride_; }
  int size() const { return n_cached_; }
  // Expected fraction of expert activations served from the GPU, given the counts used to choose.
  double expected_hit_rate() const { return hit_rate_; }

 private:
  int n_layers_, n_experts_;
  size_t stride_;
  uint8_t* pool_ = nullptr;
  int* slot_dev_ = nullptr;
  std::vector<int> slot_host_;
  std::vector<int> slot_key_;    // slot -> key
  int* slot_pinned_ = nullptr;   // pinned (mapped) staging copy of slot_host_ for async uploads
  int* slot_pinned_dev_ = nullptr;  // its device alias
  cudaEvent_t ev_map_ = nullptr;  // last upload of slot_pinned_
  bool dirty_ = false;
  bool staged_ = false;  // staging copy newer than what sync_device_map last copied
  int n_cached_ = 0;
  int n_staging_ = 0;
  int n_extra_ = 0;
  double hit_rate_ = 0;
};

// Reads a counts file written by `g4 --stats` (n_layers lines of n_experts integers).
std::vector<uint64_t> read_counts(const std::string& path, int n_layers, int n_experts);

}  // namespace engine::moe
