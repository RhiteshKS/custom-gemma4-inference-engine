// ctx_mem: VRAM taken by a bare CUDA context on this machine (WSL2 / WDDM), and by its resource limits.
#include <cuda_runtime.h>

#include <cstdio>

static double used_mb() {
  size_t f = 0, t = 0;
  cudaMemGetInfo(&f, &t);
  return (t - f) / 1048576.0;
}

__global__ void touch(int* p) { p[threadIdx.x] = threadIdx.x; }

int main() {
  cudaFree(nullptr);
  std::printf("bare context: %.1f MB in use\n", used_mb());
  size_t v = 0;
  cudaDeviceGetLimit(&v, cudaLimitStackSize);
  std::printf("  stack size limit %zu B/thread\n", v);
  cudaDeviceGetLimit(&v, cudaLimitMallocHeapSize);
  std::printf("  device malloc heap %zu MB\n", v >> 20);
  cudaDeviceGetLimit(&v, cudaLimitPrintfFifoSize);
  std::printf("  printf fifo %zu MB\n", v >> 20);
  int* p;
  cudaMalloc(&p, 4096);
  touch<<<1, 32>>>(p);
  cudaDeviceSynchronize();
  std::printf("after a 4 KB allocation + first kernel: %.1f MB\n", used_mb());
  cudaDeviceSetLimit(cudaLimitStackSize, 256);
  cudaDeviceSetLimit(cudaLimitMallocHeapSize, 1 << 20);
  cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 1 << 20);
  touch<<<1, 32>>>(p);
  cudaDeviceSynchronize();
  std::printf("after shrinking stack 256 B / heap 1 MB / printf 1 MB: %.1f MB\n", used_mb());
  return 0;
}
