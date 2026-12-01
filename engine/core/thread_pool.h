#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace engine {

// Low-latency fork/join pool for per-layer CPU work. Workers spin on a generation counter
// (wake-up in well under a microsecond) and fall back to yielding after a while so an idle
// engine does not burn every core. The calling thread participates as worker 0.
class SpinPool {
 public:
  explicit SpinPool(int n_threads);
  ~SpinPool();
  SpinPool(const SpinPool&) = delete;
  SpinPool& operator=(const SpinPool&) = delete;

  int size() const { return n_; }

  // Runs fn(thread_index, n_threads) on every thread and returns when all have finished.
  void run(const std::function<void(int, int)>& fn);

 private:
  void worker(int idx);

  int n_;
  std::vector<std::thread> threads_;
  const std::function<void(int, int)>* job_ = nullptr;
  alignas(64) std::atomic<uint64_t> generation_{0};
  alignas(64) std::atomic<int> remaining_{0};
  alignas(64) std::atomic<bool> stop_{false};
};

}  // namespace engine
