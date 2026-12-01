#include "engine/moe/host_store.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <utility>

namespace engine::moe {

HostExpertStore::HostExpertStore(int n_layers, int n_experts, size_t stride, const std::function<bool(int, int)>& want,
                                 const std::function<const uint8_t*(int, int)>& src, size_t block_bytes)
    : n_experts_(n_experts), ptr_(static_cast<size_t>(n_layers) * n_experts, nullptr),
      pinned_(static_cast<size_t>(n_layers) * n_experts, 0) {
  // Pass 1 (serial, cheap): allocate pinned blocks and assign every wanted expert a destination.
  auto t0 = std::chrono::steady_clock::now();
  const size_t per_block = block_bytes / stride;
  uint8_t* block = nullptr;
  size_t used = per_block;  // forces a new block on the first copy
  bool out_of_pinned = false;
  std::vector<std::pair<uint8_t*, const uint8_t*>> copies;  // (dst, src)
  for (int l = 0; l < n_layers; l++) {
    for (int e = 0; e < n_experts; e++) {
      const size_t id = static_cast<size_t>(l) * n_experts + e;
      ptr_[id] = src(l, e);
      if (!want(l, e) || out_of_pinned) continue;
      if (used == per_block) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, per_block * stride, cudaHostAllocDefault) != cudaSuccess) {
          cudaGetLastError();
          out_of_pinned = true;
          continue;
        }
        blocks_.push_back(p);
        block = static_cast<uint8_t*>(p);
        used = 0;
      }
      uint8_t* dst = block + used * stride;
      copies.emplace_back(dst, src(l, e));
      ptr_[id] = dst;
      pinned_[id] = 1;
      used++;
      pinned_bytes_ += stride;
      pinned_count_++;
    }
  }
  // Pass 2 (parallel): copy the expert chunks. Threads pull chunks from a shared counter so a slow page fault on
  // one chunk does not stall a whole static range. Parallel copies also overlap disk reads when the source mapping
  // is not in the page cache yet.
  auto t1 = std::chrono::steady_clock::now();
  alloc_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const int n_threads = static_cast<int>(std::min<size_t>(std::min(hw, 16u), copies.size()));
  std::atomic<size_t> next{0};
  auto worker = [&] {
    for (size_t i = next.fetch_add(1); i < copies.size(); i = next.fetch_add(1))
      std::memcpy(copies[i].first, copies[i].second, stride);
  };
  std::vector<std::thread> threads;
  for (int t = 1; t < n_threads; t++) threads.emplace_back(worker);
  worker();
  for (auto& t : threads) t.join();
  copy_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
}

HostExpertStore::~HostExpertStore() {
  for (void* p : blocks_) cudaFreeHost(p);
}

}  // namespace engine::moe
