// How much pinned host memory does cudaHostAlloc give under WSL, and what H2D bandwidth do expert-sized copies
// (3.35 MB) get from it? (cudaHostRegister of the 12.9 GB experts.bin mapping fails with out-of-memory.)
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <vector>

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const size_t chunk = 512ull << 20, stride = 3346432;
  std::vector<void*> blocks;
  size_t got = 0;
  while (got < (14ull << 30)) {
    void* h = nullptr;
    cudaError_t e = cudaHostAlloc(&h, chunk, cudaHostAllocDefault);
    if (e != cudaSuccess) {
      std::printf("cudaHostAlloc stopped after %.1f GB: %s\n", got / 1e9, cudaGetErrorString(e));
      cudaGetLastError();
      break;
    }
    blocks.push_back(h);
    got += chunk;
  }
  std::printf("pinned allocated: %.1f GB\n", got / 1e9);
  void* d;
  cudaMalloc(&d, stride * 32);
  for (int rep = 0; rep < 2; rep++) {
    cudaDeviceSynchronize();
    auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < 64; i++)
      cudaMemcpyAsync(static_cast<char*>(d) + (i % 32) * stride, static_cast<char*>(blocks[i % blocks.size()]) + (i % 100) * stride,
                      stride, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    if (rep) std::printf("H2D 3.35 MB copies from pinned: %.1f GB/s\n", 64 * stride / s / 1e9);
  }
  return 0;
}
