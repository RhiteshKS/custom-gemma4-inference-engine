// Phase-0 probe for the Gemma-4 engine on RTX 5060 Laptop (sm_120a) under WSL2.
//  1. device limits relevant to kernel design
//  2. GPU<->CPU signalling latency (mapped pinned memory spin, stream wait-value)
//  3. CUDA graph launch overhead
//  4. peak VRAM read bandwidth with tuned loads
//  5. tensor-core throughput per data type (mma.sync, incl. sm_120a FP8/FP4 kinds)
#include <cuda.h>
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>

#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("CUDA err %s @%d\n", cudaGetErrorString(e_), __LINE__); exit(1);} } while (0)
using clk = std::chrono::steady_clock;
static double us_since(clk::time_point t) { return std::chrono::duration<double, std::micro>(clk::now() - t).count(); }

// ---------------- 2. signalling ----------------
// gives up after ~0.5 s per wait (clock64 at ~2-3 GHz); writes -1 to g2c on timeout
__global__ void pingpong(volatile int* g2c, volatile int* c2g, int iters) {
  for (int i = 1; i <= iters; i++) {
    *g2c = i;
    __threadfence_system();
    long long t0 = clock64();
    while (*c2g != i) {
      if (clock64() - t0 > 1500000000LL) { *g2c = -1; __threadfence_system(); return; }
    }
  }
}
__global__ void ack_kernel(volatile int* ack, int v) { *ack = v; __threadfence_system(); }
__global__ void empty_kernel() {}

// ---------------- 4. bandwidth ----------------
__global__ void read_nc(const int4* __restrict__ p, size_t n, int* out) {
  int acc = 0;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n; i += 4 * stride) {
    int4 a, b, c, d;
    asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(p + i));
    asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "l"(p + i + stride));
    asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(c.x), "=r"(c.y), "=r"(c.z), "=r"(c.w) : "l"(p + i + 2 * stride));
    asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w) : "l"(p + i + 3 * stride));
    acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
  }
  if (acc == 0x12345678) *out = acc;
}

// ---------------- 5. tensor cores ----------------
// Each warp runs NACC independent accumulator chains to hide mma latency.
#define NACC 4
template <int V> __device__ __forceinline__ void do_mma(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]);
// bf16 x bf16 -> f32, m16n8k16
template <> __device__ __forceinline__ void do_mma<0>(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// f16 x f16 -> f16 accumulate, m16n8k16 (uses c[0..1] as packed half2)
template <> __device__ __forceinline__ void do_mma<1>(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  uint32_t* ci = reinterpret_cast<uint32_t*>(c);
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
               : "+r"(ci[0]), "+r"(ci[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// s8 x s8 -> s32, m16n8k32
template <> __device__ __forceinline__ void do_mma<2>(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  int* ci = reinterpret_cast<int*>(c);
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+r"(ci[0]), "+r"(ci[1]), "+r"(ci[2]), "+r"(ci[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// e4m3 x e4m3 -> f32, m16n8k32 (sm_89+ form)
template <> __device__ __forceinline__ void do_mma<3>(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// e4m3 -> f16 accumulate, m16n8k32
template <> __device__ __forceinline__ void do_mma<4>(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  uint32_t* ci = reinterpret_cast<uint32_t*>(c);
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
               : "+r"(ci[0]), "+r"(ci[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// sm_120a block-scaled FP4 (e2m1) with ue8m0 scales, m16n8k64
template <> __device__ __forceinline__ void do_mma<5>(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  uint32_t sfa = 0x7f7f7f7f, sfb = 0x7f7f7f7f;
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
}
// sm_120a block-scaled FP8 (e4m3) with ue8m0 scales, m16n8k32
template <> __device__ __forceinline__ void do_mma<6>(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  uint32_t sfa = 0x7f7f7f7f, sfb = 0x7f7f7f7f;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
}

// sm_120a kind::f8f6f4 mixed formats, no block scale: e4m3 (A, e.g. activations / Q) x e2m1 (B, e.g. FP4 K-cache), m16n8k32
template <> __device__ __forceinline__ void do_mma<7>(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e4m3.e2m1.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// sm_120a kind::f8f6f4 FP6 e2m3 x e2m3 (exact container for Q4_0 int4 * 0.5), m16n8k32
template <> __device__ __forceinline__ void do_mma<8>(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e2m3.e2m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// sm_120a NVFP4: e2m1 with ue4m3 scales per 16 elements (scale_vec::4X), m16n8k64
template <> __device__ __forceinline__ void do_mma<9>(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  uint32_t sfa = 0x38383838, sfb = 0x38383838;
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
}

template <int V>
__global__ void mma_bench(int iters, float* out) {
  uint32_t a[4], b[2];
  for (int i = 0; i < 4; i++) a[i] = 0x3c003c00u ^ (threadIdx.x * 7 + i);
  b[0] = 0x3c003c00u ^ threadIdx.x; b[1] = b[0] * 3;
  float c[NACC][4] = {};
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int j = 0; j < NACC; j++) do_mma<V>(c[j], a, b);
  }
  float s = 0;
  for (int j = 0; j < NACC; j++) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
  if (s == 1234.5f) *out = s;
}

template <int V>
void run_mma(const char* name, double flops_per_mma, int sms) {
  float* out; CK(cudaMalloc(&out, 4));
  int iters = 4096, blocks = sms * 4, threads = 256;
  mma_bench<V><<<blocks, threads>>>(16, out); CK(cudaDeviceSynchronize());
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a); mma_bench<V><<<blocks, threads>>>(iters, out); cudaEventRecord(b);
  CK(cudaEventSynchronize(b)); float ms; cudaEventElapsedTime(&ms, a, b);
  double tot = (double)blocks * (threads / 32) * iters * NACC * flops_per_mma;
  printf("  %-38s %7.1f TFLOPS/TOPS\n", name, tot / ms / 1e9);
  cudaFree(out);
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  // ---------- 1. limits ----------
  size_t fr0, tot0; CK(cudaMemGetInfo(&fr0, &tot0));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  int v;
  printf("== device\n%s  sm_%d%d  SMs=%d  clock(max)=%d MHz\n", p.name, p.major, p.minor, p.multiProcessorCount, p.clockRate / 1000);
  printf("VRAM free at start (context only): %.2f / %.2f GB\n", fr0 / 1e9, tot0 / 1e9);
  printf("smem/block optin=%zu KB  smem/SM=%zu KB  regs/SM=%d  maxThreads/SM=%d  maxBlocks/SM=%d\n",
         p.sharedMemPerBlockOptin >> 10, p.sharedMemPerMultiprocessor >> 10, p.regsPerMultiprocessor,
         p.maxThreadsPerMultiProcessor, p.maxBlocksPerMultiProcessor);
  printf("L2=%d MB  persistingL2Max=%d MB  accessPolicyMaxWindow=%d MB\n", p.l2CacheSize >> 20,
         p.persistingL2CacheMaxSize >> 20, p.accessPolicyMaxWindowSize >> 20);
  cudaDeviceGetAttribute(&v, cudaDevAttrClusterLaunch, 0); printf("clusterLaunch=%d  ", v);
  printf("canMapHost=%d  hostNativeAtomics=%d  pageableAccess=%d  concurrentManaged=%d  asyncEngines=%d\n",
         p.canMapHostMemory, p.hostNativeAtomicSupported, p.pageableMemoryAccess, p.concurrentManagedAccess, p.asyncEngineCount);
  CUdevice dev; cuDeviceGet(&dev, 0);
  int wv = 0; cuDeviceGetAttribute(&wv, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR, dev);
  int memops = 0; cuDeviceGetAttribute(&memops, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, dev);
  printf("streamWaitValueNOR=%d  64bitStreamMemOps=%d\n", wv, memops);

  // ---------- 2. signalling ----------
  printf("== GPU<->CPU signalling\n");
  int* hflags; CK(cudaHostAlloc(&hflags, 4096, cudaHostAllocMapped));
  volatile int* g2c = hflags; volatile int* c2g = hflags + 32;  // separate cache lines
  int *dg2c, *dc2g; CK(cudaHostGetDevicePointer(&dg2c, (void*)g2c, 0)); CK(cudaHostGetDevicePointer(&dc2g, (void*)c2g, 0));
  for (int rep = 0; rep < 2; rep++) {
    *g2c = 0; *c2g = 0;
    int iters = 20000;
    std::atomic<int> cpu_ok{1};
    std::thread cpu([&] {
      for (int i = 1; i <= iters; i++) {
        auto t0 = clk::now();
        while (*g2c != i) {
          if (*g2c == -1 || us_since(t0) > 2e6) { cpu_ok = 0; return; }
        }
        *c2g = i;
      }
    });
    auto t = clk::now();
    pingpong<<<1, 1>>>(dg2c, dc2g, iters);
    CK(cudaDeviceSynchronize()); cpu.join();
    if (!cpu_ok || *g2c == -1) { printf("persistent-kernel <-> CPU spin: TIMEOUT (mapped memory not coherent while kernel runs)\n"); break; }
    if (rep) printf("persistent-kernel <-> CPU spin round trip (mapped pinned): %.2f us\n", us_since(t) / iters);
  }
  {  // stream wait-value: GPU stream blocks on host flag, then a kernel acks
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    CUdeviceptr dflag; cuMemHostGetDevicePointer(&dflag, (void*)c2g, 0);
    *c2g = 0; *g2c = 0;
    int iters = 256;  // WDDM queue depth is limited; deeper blocked queues deadlock the enqueue
    for (int i = 1; i <= iters; i++) {
      cuStreamWaitValue32(s, dflag, i, CU_STREAM_WAIT_VALUE_GEQ);
      ack_kernel<<<1, 1, 0, s>>>(dg2c, i);
    }
    auto t = clk::now();
    bool ok = true;
    for (int i = 1; i <= iters && ok; i++) {
      *c2g = i;
      auto t0 = clk::now();
      while (*g2c != i) if (us_since(t0) > 2e6) { ok = false; break; }
    }
    double us = us_since(t);
    if (!ok) { *c2g = 1 << 30; printf("cuStreamWaitValue32: TIMEOUT\n"); }
    CK(cudaStreamSynchronize(s));
    if (ok) printf("cuStreamWaitValue32 + kernel ack round trip:          %.2f us\n", us / iters);
  }

  // ---------- 3. graphs ----------
  printf("== launch overhead\n");
  {
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    const int N = 300;
    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < N; i++) empty_kernel<<<26, 128, 0, s>>>();
    cudaStreamEndCapture(s, &g); CK(cudaGraphInstantiate(&ge, g, 0));
    for (int i = 0; i < 5; i++) cudaGraphLaunch(ge, s);
    cudaStreamSynchronize(s);
    auto t = clk::now();
    for (int i = 0; i < 50; i++) cudaGraphLaunch(ge, s);
    cudaStreamSynchronize(s);
    double g_us = us_since(t) / 50;
    t = clk::now();
    for (int r = 0; r < 10; r++) for (int i = 0; i < N; i++) empty_kernel<<<26, 128, 0, s>>>();
    cudaStreamSynchronize(s);
    double k_us = us_since(t) / 10;
    printf("300 kernels: stream launches %.0f us (%.2f us each) | CUDA graph %.0f us (%.2f us each)\n", k_us, k_us / N, g_us, g_us / N);
  }

  // ---------- 4. bandwidth ----------
  printf("== VRAM read bandwidth (1 GiB, ld.global.nc.L1::no_allocate.v4)\n");
  {
    size_t big = 1ull << 30; int4* d; int* o; CK(cudaMalloc(&d, big)); CK(cudaMalloc(&o, 4)); cudaMemset(d, 1, big);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int bpsm : {2, 4, 8, 16}) for (int th : {256, 512}) {
      float best = 1e9;
      for (int r = 0; r < 4; r++) {
        cudaEventRecord(a); read_nc<<<p.multiProcessorCount * bpsm, th>>>(d, big / 16, o); cudaEventRecord(b);
        cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); if (ms < best) best = ms;
      }
      printf("  blocks/SM=%2d threads=%d: %.1f GB/s\n", bpsm, th, big / best / 1e6);
    }
    cudaFree(d);
  }

  // ---------- 5. tensor cores ----------
  printf("== tensor-core mma.sync throughput\n");
  int sms = p.multiProcessorCount;
  run_mma<0>("bf16 -> f32  (m16n8k16)", 2.0 * 16 * 8 * 16, sms);
  run_mma<1>("f16  -> f16  (m16n8k16)", 2.0 * 16 * 8 * 16, sms);
  run_mma<2>("s8   -> s32  (m16n8k32)", 2.0 * 16 * 8 * 32, sms);
  run_mma<3>("e4m3 -> f32  (m16n8k32)", 2.0 * 16 * 8 * 32, sms);
  run_mma<4>("e4m3 -> f16  (m16n8k32)", 2.0 * 16 * 8 * 32, sms);
  run_mma<6>("mxf8 e4m3 block-scaled -> f32 (k32)", 2.0 * 16 * 8 * 32, sms);
  run_mma<7>("f8f6f4 e4m3 x e2m1 (mixed) -> f32 (k32)", 2.0 * 16 * 8 * 32, sms);
  run_mma<8>("f8f6f4 e2m3 x e2m3 (FP6) -> f32 (k32)", 2.0 * 16 * 8 * 32, sms);
  run_mma<5>("MXFP4 e2m1 ue8m0/32 block-scaled (k64)", 2.0 * 16 * 8 * 64, sms);
  run_mma<9>("NVFP4 e2m1 ue4m3/16 block-scaled (k64)", 2.0 * 16 * 8 * 64, sms);
  size_t fr, tot; cudaMemGetInfo(&fr, &tot);
  printf("VRAM free at end: %.2f GB\n", fr / 1e9);
  return 0;
}
