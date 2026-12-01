// Zero-copy probe: a GPU kernel reading expert-sized blocks (3.35 MB) directly from pinned host memory over PCIe,
// idle and while CPU threads stream RAM (the decode CPU expert kernel's access pattern). Decides whether decode can
// split a layer's non-resident experts between the CPU and the GPU reading host memory.
#include <cuda_runtime.h>
#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x)                                                                   \
  do {                                                                          \
    cudaError_t e = (x);                                                        \
    if (e != cudaSuccess) {                                                     \
      std::printf("%s failed: %s\n", #x, cudaGetErrorString(e));                \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

__global__ void read_kernel(const uint4* __restrict__ p, size_t n16, unsigned long long* sink) {
  uint4 acc = {0, 0, 0, 0};
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n16; i += size_t(gridDim.x) * blockDim.x) {
    uint4 v = __ldg(p + i);
    acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
  }
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678u) atomicAdd(sink, 1ull);
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const size_t expert = 3346 * 1024, nexp = 64, host_n = expert * nexp;
  char* h = nullptr;
  CK(cudaHostAlloc(&h, host_n, cudaHostAllocMapped));
  std::memset(h, 1, host_n);
  char* d = nullptr;
  CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), h, 0));
  std::printf("host ptr %p device ptr %p (%s)\n", h, d, h == d ? "UVA identical" : "different");
  unsigned long long* sink;
  CK(cudaMalloc(&sink, 8));
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));

  // CPU load: 12 threads streaming a separate 1 GB malloc buffer
  const size_t cn = 1ull << 30;
  char* m = static_cast<char*>(std::aligned_alloc(64, cn));
  std::memset(m, 1, cn);
  std::atomic<bool> stop{false};
  std::atomic<long long> bytes{0};
  auto cpu_load = [&](int t, int T) {
    size_t lo = cn * t / T / 32 * 32, hi = cn * (t + 1) / T / 32 * 32;
    __m256i acc = _mm256_setzero_si256();
    while (!stop.load(std::memory_order_relaxed)) {
      for (size_t i = lo; i < hi; i += 32)
        acc = _mm256_add_epi64(acc, _mm256_load_si256(reinterpret_cast<const __m256i*>(m + i)));
      bytes += hi - lo;
    }
    if (_mm256_extract_epi64(acc, 0) == 42) std::printf(".");
  };

  for (int loaded = 0; loaded < 2; loaded++) {
    std::vector<std::thread> th;
    auto t0 = std::chrono::steady_clock::now();
    bytes = 0;
    if (loaded)
      for (int t = 0; t < 12; t++) th.emplace_back(cpu_load, t, 12);
    std::printf("== %s\n", loaded ? "while 12 CPU threads stream RAM" : "idle CPU");
    for (int blocks_per_sm : {2, 4, 8}) {
      for (int k : {1, 2, 4}) {  // experts read per launch
        float best = 1e9, sum = 0;
        const int reps = 20;
        for (int r = 0; r < reps; r++) {
          const char* src = d + (size_t(r * k) % (nexp - k)) * expert;  // fresh experts each rep
          CK(cudaEventRecord(a, s));
          read_kernel<<<sms * blocks_per_sm, 256, 0, s>>>(reinterpret_cast<const uint4*>(src), k * expert / 16, sink);
          CK(cudaEventRecord(b, s));
          CK(cudaEventSynchronize(b));
          float ms;
          CK(cudaEventElapsedTime(&ms, a, b));
          best = ms < best ? ms : best;
          sum += ms;
        }
        std::printf("  grid %3d x 256, %d expert(s): best %.3f ms  mean %.3f ms  -> %.1f GB/s (mean)\n",
                    sms * blocks_per_sm, k, best, sum / reps, k * expert / (sum / reps) / 1e6);
      }
    }
    if (loaded) {
      double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      stop = true;
      for (auto& x : th) x.join();
      std::printf("  CPU streamed %.1f GB/s meanwhile\n", bytes.load() / sec / 1e9);
      stop = false;
    }
  }
  // CPU-only baseline bandwidth for comparison
  {
    std::vector<std::thread> th;
    bytes = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < 12; t++) th.emplace_back(cpu_load, t, 12);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    stop = true;
    for (auto& x : th) x.join();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("== CPU alone: %.1f GB/s\n", bytes.load() / sec / 1e9);
  }
  return 0;
}
