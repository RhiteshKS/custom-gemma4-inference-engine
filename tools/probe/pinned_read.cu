// CPU read bandwidth from cudaHostAlloc (pinned) memory vs malloc memory under WSL, idle and while the GPU is
// DMA-reading from (a different part of) the same pinned allocation.
#include <cuda_runtime.h>
#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static double read_bw(const char* p, size_t n, int threads) {
  double best = 0;
  for (int r = 0; r < 3; r++) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    std::vector<long long> sink(threads * 8);
    for (int t = 0; t < threads; t++)
      th.emplace_back([&, t] {
        size_t a = n * t / threads / 32 * 32, b = n * (t + 1) / threads / 32 * 32;
        __m256i acc = _mm256_setzero_si256();
        for (size_t i = a; i < b; i += 32)
          acc = _mm256_add_epi64(acc, _mm256_load_si256(reinterpret_cast<const __m256i*>(p + i)));
        sink[t * 8] = _mm256_extract_epi64(acc, 0);
      });
    for (auto& x : th) x.join();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (n / s / 1e9 > best) best = n / s / 1e9;
  }
  return best;
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const size_t n = 1ull << 30;  // region the CPU reads
  char* m = static_cast<char*>(std::aligned_alloc(64, n));
  std::memset(m, 1, n);
  char* p = nullptr;  // pinned: [0, n) read by the CPU, [n, 2n) DMA source
  if (cudaHostAlloc(&p, 2 * n, cudaHostAllocDefault) != cudaSuccess) { std::printf("cudaHostAlloc failed\n"); return 1; }
  std::memset(p, 1, 2 * n);
  void* d;
  cudaMalloc(&d, 64ull << 20);
  cudaStream_t s;
  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  std::printf("idle:                         malloc %.1f GB/s   pinned %.1f GB/s\n", read_bw(m, n, 12), read_bw(p, n, 12));
  std::atomic<bool> stop{false};
  std::thread dma([&] {
    size_t off = 0;
    while (!stop) {
      for (int i = 0; i < 16; i++) {
        cudaMemcpyAsync(d, p + n + off, 3346432, cudaMemcpyHostToDevice, s);
        off = (off + 3346432) % (n - 3346432);
      }
      cudaStreamSynchronize(s);
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  std::printf("GPU DMA from same allocation: malloc %.1f GB/s   pinned %.1f GB/s\n", read_bw(m, n, 12), read_bw(p, n, 12));
  stop = true;
  dma.join();
  return 0;
}
