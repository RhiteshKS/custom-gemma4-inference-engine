// Multi-threaded DRAM read bandwidth (AVX2), threads = argv[1]
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
int main(int argc, char** argv) {
  int T = argc > 1 ? atoi(argv[1]) : 16;
  size_t n = (size_t)4 << 30;  // 4 GiB
  char* p = (char*)aligned_alloc(64, n);
  for (size_t i = 0; i < n; i += 4096) p[i] = 1;
  std::vector<double> sink(T * 8);
  double best = 0;
  for (int r = 0; r < 4; r++) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int t = 0; t < T; t++) th.emplace_back([&, t] {
      size_t chunk = n / T; const __m256i* q = (const __m256i*)(p + t * chunk);
      __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
      for (size_t i = 0; i < chunk / 32; i += 4) {
        a0 = _mm256_add_epi64(a0, _mm256_load_si256(q + i)); a1 = _mm256_add_epi64(a1, _mm256_load_si256(q + i + 1));
        a2 = _mm256_add_epi64(a2, _mm256_load_si256(q + i + 2)); a3 = _mm256_add_epi64(a3, _mm256_load_si256(q + i + 3));
      }
      a0 = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
      sink[t * 8] = (double)_mm256_extract_epi64(a0, 0);
    });
    for (auto& x : th) x.join();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (n / s / 1e9 > best) best = n / s / 1e9;
  }
  printf("threads=%d DRAM read: %.1f GB/s\n", T, best);
  return sink[0] == 12345.0;
}
