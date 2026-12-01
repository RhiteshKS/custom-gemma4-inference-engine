// graph_gap: GPU idle time between consecutive executions of a decode-sized CUDA graph (a chain of N small kernels),
// measured with %globaltimer stamps in the first and last kernel:
//   (a) back-to-back cudaGraphLaunch of one exec, (b) alternating two execs, (c) a WHILE conditional node looping over
//   the chain (one launch), (d) the chain inside an IF node (as the engine's gated decode graph), back-to-back.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <vector>

#define CK(x)                                                                                  \
  do {                                                                                         \
    cudaError_t e_ = (x);                                                                      \
    if (e_ != cudaSuccess) {                                                                   \
      std::printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));           \
      return 1;                                                                                \
    }                                                                                          \
  } while (0)

__device__ unsigned long long g_t[2][4096];
__device__ int g_iter;

__global__ void stamp(int which) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    g_t[which][g_iter] = t;
  }
}
__global__ void work(float* p) {  // ~3 us of trivial work on 26 blocks
  float v = p[threadIdx.x];
  for (int i = 0; i < 200; i++) v = v * 0.999f + 0.001f;
  p[blockIdx.x * blockDim.x + threadIdx.x] = v;
}
__global__ void bump() {
  if (threadIdx.x == 0) g_iter++;
}
__global__ void loop_ctl(cudaGraphConditionalHandle h, int n) {
  if (threadIdx.x == 0) cudaGraphSetConditional(h, g_iter < n ? 1u : 0u);
}
__global__ void if_ctl(cudaGraphConditionalHandle h) {
  if (threadIdx.x == 0) cudaGraphSetConditional(h, 1u);
}

static void chain(cudaStream_t s, float* p, int n) {
  stamp<<<1, 32, 0, s>>>(0);
  for (int i = 0; i < n; i++) work<<<26, 256, 0, s>>>(p);
  stamp<<<1, 32, 0, s>>>(1);
  bump<<<1, 32, 0, s>>>();
}

static void report(const char* name, int iters) {
  std::vector<unsigned long long> t0(4096), t1(4096);
  cudaMemcpyFromSymbol(t0.data(), g_t, 8 * 4096, 0);
  cudaMemcpyFromSymbol(t1.data(), g_t, 8 * 4096, 8 * 4096);
  std::vector<double> gaps, body;
  for (int i = 1; i < iters; i++) gaps.push_back((t0[i] - t1[i - 1]) / 1e3);
  for (int i = 0; i < iters; i++) body.push_back((t1[i] - t0[i]) / 1e3);
  std::sort(gaps.begin(), gaps.end());
  std::sort(body.begin(), body.end());
  std::printf("%-44s gap between executions: median %7.1f us, P90 %7.1f us (chain %.0f us)\n", name,
              gaps[gaps.size() / 2], gaps[gaps.size() * 9 / 10], body[body.size() / 2]);
}

int main() {
  const int N = 700, iters = 64;
  float* p;
  CK(cudaMalloc(&p, 26 * 256 * 4));
  CK(cudaMemset(p, 0, 26 * 256 * 4));
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  int zero = 0;
  // (a) / (b): plain graphs
  cudaGraph_t g;
  cudaGraphExec_t ea, eb;
  CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  chain(s, p, N);
  CK(cudaStreamEndCapture(s, &g));
  CK(cudaGraphInstantiate(&ea, g, 0));
  CK(cudaGraphInstantiate(&eb, g, 0));
  for (int mode = 0; mode < 2; mode++) {
    CK(cudaMemcpyToSymbol(g_iter, &zero, 4));
    for (int i = 0; i < iters; i++) CK(cudaGraphLaunch(mode == 1 && (i & 1) ? eb : ea, s));
    CK(cudaStreamSynchronize(s));
    report(mode ? "(b) alternating two execs, queued" : "(a) one exec, back-to-back, queued", iters);
  }
  // (c) WHILE loop
  {
    cudaGraph_t w;
    CK(cudaGraphCreate(&w, 0));
    cudaGraphConditionalHandle h;
    CK(cudaGraphConditionalHandleCreate(&h, w, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams cp = {};
    cp.type = cudaGraphNodeTypeConditional;
    cp.conditional.handle = h;
    cp.conditional.type = cudaGraphCondTypeWhile;
    cp.conditional.size = 1;
    cudaGraphNode_t cn;
    CK(cudaGraphAddNode(&cn, w, nullptr, 0, &cp));
    cudaGraph_t body = cp.conditional.phGraph_out[0];
    CK(cudaStreamBeginCaptureToGraph(s, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    chain(s, p, N);
    loop_ctl<<<1, 32, 0, s>>>(h, iters);
    CK(cudaStreamEndCapture(s, &body));
    cudaGraphExec_t ew;
    CK(cudaGraphInstantiate(&ew, w, 0));
    CK(cudaMemcpyToSymbol(g_iter, &zero, 4));
    CK(cudaGraphLaunch(ew, s));
    CK(cudaStreamSynchronize(s));
    report("(c) WHILE node, one launch", iters);
  }
  // (d) IF body, back-to-back launches (engine's gated graph shape)
  {
    cudaGraph_t gi;
    CK(cudaGraphCreate(&gi, 0));
    cudaGraphConditionalHandle h;
    CK(cudaGraphConditionalHandleCreate(&h, gi, 0, cudaGraphCondAssignDefault));
    CK(cudaStreamBeginCaptureToGraph(s, gi, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    if_ctl<<<1, 32, 0, s>>>(h);
    CK(cudaStreamEndCapture(s, &gi));
    cudaGraphNode_t first;
    size_t n = 1;
    CK(cudaGraphGetNodes(gi, &first, &n));
    cudaGraphNodeParams cp = {};
    cp.type = cudaGraphNodeTypeConditional;
    cp.conditional.handle = h;
    cp.conditional.type = cudaGraphCondTypeIf;
    cp.conditional.size = 1;
    cudaGraphNode_t cn;
    CK(cudaGraphAddNode(&cn, gi, &first, 1, &cp));
    cudaGraph_t body = cp.conditional.phGraph_out[0];
    CK(cudaStreamBeginCaptureToGraph(s, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
    chain(s, p, N);
    CK(cudaStreamEndCapture(s, &body));
    cudaGraphExec_t ei;
    CK(cudaGraphInstantiate(&ei, gi, 0));
    CK(cudaMemcpyToSymbol(g_iter, &zero, 4));
    for (int i = 0; i < iters; i++) CK(cudaGraphLaunch(ei, s));
    CK(cudaStreamSynchronize(s));
    report("(d) IF-gated graph, back-to-back, queued", iters);
  }
  // (e) small graph (N = 20) back-to-back, for the size dependence
  {
    cudaGraph_t gs;
    cudaGraphExec_t es;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    chain(s, p, 20);
    CK(cudaStreamEndCapture(s, &gs));
    CK(cudaGraphInstantiate(&es, gs, 0));
    CK(cudaMemcpyToSymbol(g_iter, &zero, 4));
    for (int i = 0; i < iters; i++) CK(cudaGraphLaunch(es, s));
    CK(cudaStreamSynchronize(s));
    report("(e) 20-kernel graph, back-to-back, queued", iters);
  }
  return 0;
}
