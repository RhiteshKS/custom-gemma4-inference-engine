// How much host CPU time do "async" H2D copies from pinned memory consume under WSL2?
// Issues 3.35 MB copies (expert-sized) for a few seconds and compares process CPU time with wall time.
#include <cuda_runtime.h>
#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

static double cpu_s() {
  rusage r{};
  getrusage(RUSAGE_SELF, &r);
  return r.ru_utime.tv_sec + r.ru_utime.tv_usec * 1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec * 1e-6;
}

int main(int argc, char** argv) {
  const size_t stride = 3346432, n = 64;
  void *h, *d;
  cudaHostAlloc(&h, stride * n, cudaHostAllocDefault);
  cudaMalloc(&d, stride * 24);
  cudaStream_t s;
  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  if (argc > 2) {  // like below, but cycling through argv[2] GB of distinct pinned pages (as the engine does)
    const double secs = std::atof(argv[1]);
    const size_t big = static_cast<size_t>(std::atof(argv[2]) * 1e9) / stride * stride;
    std::vector<char*> blocks;
    for (size_t got = 0; got < big; got += 256ull << 20) {
      char* b = nullptr;
      if (cudaHostAlloc(&b, 256ull << 20, cudaHostAllocDefault) != cudaSuccess) break;
      std::memset(b, 1, 256ull << 20);
      blocks.push_back(b);
    }
    const size_t per = (256ull << 20) / stride;
    std::printf("cycling over %zu pinned blocks (%.1f GB)\n", blocks.size(), blocks.size() * 0.268);
    size_t k = 0;
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
      for (size_t i = 0; i < 48; i++, k++)
        cudaMemcpyAsync(static_cast<char*>(d) + (i % 24) * stride, blocks[(k / per) % blocks.size()] + (k % per) * stride,
                        stride, cudaMemcpyHostToDevice, s);
      while (cudaStreamQuery(s) == cudaErrorNotReady) {
        timespec ts{0, 1000000};
        nanosleep(&ts, nullptr);
      }
    }
    return 0;
  }
  if (argc > 1) {  // background load mode: stream copies continuously for argv[1] seconds, host thread sleeping
    const double secs = std::atof(argv[1]);
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
      for (size_t i = 0; i < 48; i++)
        cudaMemcpyAsync(static_cast<char*>(d) + (i % 24) * stride, static_cast<char*>(h) + (i % n) * stride, stride,
                        cudaMemcpyHostToDevice, s);
      while (cudaStreamQuery(s) == cudaErrorNotReady) {
        timespec ts{0, 1000000};
        nanosleep(&ts, nullptr);
      }
    }
    return 0;
  }
  for (int mode = 0; mode < 2; mode++) {
    cudaDeviceSynchronize();
    double c0 = cpu_s();
    auto t0 = std::chrono::steady_clock::now();
    size_t copies = 0;
    if (mode == 0) {  // enqueue a batch, then block in cudaStreamSynchronize (default spin/yield behaviour)
      for (int rep = 0; rep < 40; rep++) {
        for (size_t i = 0; i < 48; i++, copies++)
          cudaMemcpyAsync(static_cast<char*>(d) + (i % 24) * stride, static_cast<char*>(h) + (i % n) * stride, stride,
                          cudaMemcpyHostToDevice, s);
        cudaStreamSynchronize(s);
      }
    } else {  // enqueue a batch, then sleep (host thread idle) until done: CPU time = pure driver cost
      for (int rep = 0; rep < 40; rep++) {
        for (size_t i = 0; i < 48; i++, copies++)
          cudaMemcpyAsync(static_cast<char*>(d) + (i % 24) * stride, static_cast<char*>(h) + (i % n) * stride, stride,
                          cudaMemcpyHostToDevice, s);
        while (cudaStreamQuery(s) == cudaErrorNotReady) {
          timespec ts{0, 2000000};
          nanosleep(&ts, nullptr);
        }
      }
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double cpu = cpu_s() - c0;
    std::printf("%s: %.1f GB/s, wall %.2f s, process CPU %.2f s (%.0f%% of one core)\n",
                mode == 0 ? "copies + stream sync      " : "copies + host sleeps (idle)", copies * stride / wall / 1e9,
                wall, cpu, 100 * cpu / wall);
  }
  return 0;
}
