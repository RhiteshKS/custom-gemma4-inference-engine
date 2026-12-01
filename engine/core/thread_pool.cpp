#include "engine/core/thread_pool.h"

#include <immintrin.h>

namespace engine {

SpinPool::SpinPool(int n_threads) : n_(n_threads < 1 ? 1 : n_threads) {
  for (int i = 1; i < n_; i++) threads_.emplace_back([this, i] { worker(i); });
}

SpinPool::~SpinPool() {
  stop_.store(true, std::memory_order_release);
  generation_.fetch_add(1, std::memory_order_acq_rel);
  for (auto& t : threads_) t.join();
}

void SpinPool::worker(int idx) {
  uint64_t seen = 0;
  for (;;) {
    uint64_t g;
    int spins = 0;
    while ((g = generation_.load(std::memory_order_acquire)) == seen) {
      if (++spins < 200000) {
        _mm_pause();
      } else {
        std::this_thread::yield();
      }
    }
    seen = g;
    if (stop_.load(std::memory_order_acquire)) return;
    (*job_)(idx, n_);
    remaining_.fetch_sub(1, std::memory_order_acq_rel);
  }
}

void SpinPool::run(const std::function<void(int, int)>& fn) {
  job_ = &fn;
  remaining_.store(n_ - 1, std::memory_order_release);
  generation_.fetch_add(1, std::memory_order_acq_rel);
  fn(0, n_);
  while (remaining_.load(std::memory_order_acquire) != 0) _mm_pause();
}

}  // namespace engine
