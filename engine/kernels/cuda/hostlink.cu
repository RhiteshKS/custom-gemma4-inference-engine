#include "engine/core/cuda_check.h"
#include "engine/kernels/cuda/hostlink.h"

namespace engine::cuda {

__global__ void hostlink_publish_kernel(const float* __restrict__ src, int n, float* dst, int* flag, const int* seq,
                                        int tag) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) reinterpret_cast<volatile float*>(dst)[i] = src[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    int v = *seq * 64 + tag;
    asm volatile("st.release.sys.global.s32 [%0], %1;" ::"l"(flag), "r"(v) : "memory");
  }
}

void hostlink_publish(const float* src_dev, int n_floats, float* dst_host, int* flag_host, const int* seq_dev, int tag,
                      cudaStream_t s) {
  hostlink_publish_kernel<<<1, 1024, 0, s>>>(src_dev, n_floats, dst_host, flag_host, seq_dev, tag);
  CUDA_CHECK_LAST();
}

__global__ void hostlink_wait_kernel(const int* flag, const int* seq, int tag, const float* src, int n, float* dst,
                                     int* err) {
  __shared__ int ok;
  if (threadIdx.x == 0) {
    const int want = *seq * 64 + tag;
    long long t0 = clock64();
    int v;
    ok = 1;
    for (;;) {
      asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory");
      if (v == want) break;
      if (clock64() - t0 > 10000000000LL) {  // ~4 s at ~2.5 GHz
        *err = tag;
        ok = 0;
        break;
      }
    }
  }
  __syncthreads();
  if (!ok) return;
  for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = __ldcv(src + i);
}

void hostlink_wait(const int* flag_host, const int* seq_dev, int tag, const float* src_host, int n_floats,
                   float* dst_dev, int* err_dev, cudaStream_t s) {
  hostlink_wait_kernel<<<1, 1024, 0, s>>>(flag_host, seq_dev, tag, src_host, n_floats, dst_dev, err_dev);
  CUDA_CHECK_LAST();
}

__global__ void hostlink_load_ints_kernel(const int* src, int n, int* dst) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = __ldcv(src + i);
}

void hostlink_load_ints(const int* src_host, int n, int* dst_dev, cudaStream_t s) {
  hostlink_load_ints_kernel<<<1, 32, 0, s>>>(src_host, n, dst_dev);
  CUDA_CHECK_LAST();
}

__global__ void hostlink_loop_gate_kernel(const int* go, const int* seq, int* err, cudaGraphConditionalHandle cond) {
  const int want = *seq + 1;
  const long long t0 = clock64();
  unsigned run = 0;
  for (;;) {
    int v;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(go) : "memory");
    if (v == want) { run = 1; break; }
    if (v == -want) break;
    if (clock64() - t0 > 10000000000LL) {  // ~4 s
      *err = 64;
      break;
    }
  }
  cudaGraphSetConditional(cond, run);
}

void hostlink_loop_gate(const int* go_host, const int* seq_dev, int* err_dev, cudaGraphConditionalHandle cond,
                        cudaStream_t s) {
  hostlink_loop_gate_kernel<<<1, 1, 0, s>>>(go_host, seq_dev, err_dev, cond);
  CUDA_CHECK_LAST();
}

__global__ void copy_mapped_ints_kernel(const int* src, int n, int* dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __ldcv(src + i);
}

void copy_mapped_ints(const int* src_host, int n, int* dst_dev, cudaStream_t s) {
  if (n <= 0) return;
  copy_mapped_ints_kernel<<<(n + 255) / 256, 256, 0, s>>>(src_host, n, dst_dev);
  CUDA_CHECK_LAST();
}

__global__ void gpu_timestamp_kernel(unsigned long long* dst) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  *reinterpret_cast<volatile unsigned long long*>(dst) = t;
}

void gpu_timestamp(unsigned long long* dst, cudaStream_t s) {
  gpu_timestamp_kernel<<<1, 1, 0, s>>>(dst);
  CUDA_CHECK_LAST();
}

__global__ void gpu_timestamp_alt_kernel(unsigned long long* dst, const int* seq, int stride) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  *reinterpret_cast<volatile unsigned long long*>(dst + (*seq & 1) * stride) = t;
}

void gpu_timestamp_alt(unsigned long long* dst, const int* seq_dev, int stride, cudaStream_t s) {
  gpu_timestamp_alt_kernel<<<1, 1, 0, s>>>(dst, seq_dev, stride);
  CUDA_CHECK_LAST();
}

}  // namespace engine::cuda
