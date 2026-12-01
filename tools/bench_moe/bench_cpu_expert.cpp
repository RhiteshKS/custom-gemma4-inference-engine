// bench_cpu_expert: decode-path CPU expert throughput (moe_forward on one token, as in decode) on real weights.
//
//   bench_cpu_expert [--mem hostalloc|thp|thp_reg|small] [--threads N] [--affinity none|spread|packed]
//                    [--pcie 0|1] [--k EXPERTS_PER_CALL] [--calls N] [--clock]
//   (software prefetch: env G4_CPU_PREFETCH=rows ahead, read by the kernel)
//
// 256 experts (857 MB, >> L3) are copied from experts.bin into the chosen memory:
//   hostalloc: cudaHostAlloc (what the engine uses for pinned experts; 4 KB shared-memory pages under WSL)
//   thp:       anonymous memory with MADV_HUGEPAGE (2 MB pages), not pinned for DMA
//   thp_reg:   the same + cudaHostRegister (pinned for DMA, so usable as the engine's expert store)
//   small:     anonymous memory with MADV_NOHUGEPAGE (4 KB pages)
// --pcie 1 runs a background thread copying pinned host memory to the GPU continuously (as the adaptive cache /
// prefill streaming do) and reports its rate. --clock probes the effective clock of every vCPU (dependent adds).
#include <cuda_runtime.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "engine/core/cuda_check.h"
#include "engine/core/thread_pool.h"
#include "engine/core/timer.h"
#include "engine/kernels/cpu/q4_cpu.h"
#include "engine/models/gemma4_26b/config.h"

static void pin_to(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// effective clock: 4 dependent 1-cycle adds per iteration
static double probe_ghz(long iters = 20000000) {
  uint64_t x = 1;
  const double t0 = engine::now_ms();
  for (long i = 0; i < iters; i++) asm volatile("add %0, %0\n\tadd %0, %0\n\tadd %0, %0\n\tadd %0, %0" : "+r"(x));
  const double ms = engine::now_ms() - t0;
  return 4.0 * iters / (ms * 1e6);
}

static long anon_huge_kb() {
  std::ifstream f("/proc/meminfo");
  std::string k;
  long v;
  std::string unit;
  while (f >> k >> v >> unit)
    if (k == "AnonHugePages:") return v;
  return -1;
}

int main(int argc, char** argv) {
  std::string mem = "hostalloc", affinity = "none";
  int threads = 12, pcie = 0, k = 2, calls = 3000;
  bool clock = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--mem") mem = next();
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--affinity") affinity = next();
    else if (a == "--pcie") pcie = std::atoi(next().c_str());
    else if (a == "--k") k = std::atoi(next().c_str());
    else if (a == "--calls") calls = std::atoi(next().c_str());
    else if (a == "--clock") clock = true;
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }
  const int ncpu = static_cast<int>(sysconf(_SC_NPROCESSORS_ONLN));
  if (clock) {
    std::printf("effective clock per vCPU (single thread pinned, GHz):");
    for (int c = 0; c < ncpu; c++) {
      std::thread th([&] {
        pin_to(c);
        probe_ghz(2000000);
        std::printf(" %d:%.2f", c, probe_ghz());
      });
      th.join();
    }
    std::printf("\n");
  }

  // ---- expert store ----
  constexpr int kE = 256;
  const size_t stride = g4::kExpertStride, bytes = stride * kE;
  uint8_t* buf = nullptr;
  if (mem == "hostalloc") {
    CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&buf), bytes, cudaHostAllocDefault));
  } else {
    buf = static_cast<uint8_t*>(std::aligned_alloc(2 << 20, (bytes + (2 << 20) - 1) / (2 << 20) * (2 << 20)));
    madvise(buf, bytes, mem == "small" ? MADV_NOHUGEPAGE : MADV_HUGEPAGE);
  }
  const long huge0 = anon_huge_kb();
  {
    const std::string path = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine/experts.bin";
    std::ifstream f(path, std::ios::binary);
    for (int i = 0; i < kE; i++) {  // spread over layers / experts
      const size_t id = (static_cast<size_t>(i) * 15) % (g4::kLayers * g4::kExperts);
      f.seekg(static_cast<std::streamoff>(id * stride));
      f.read(reinterpret_cast<char*>(buf + i * stride), static_cast<std::streamsize>(stride));
    }
  }
  if (mem == "thp_reg") CUDA_CHECK(cudaHostRegister(buf, bytes, cudaHostRegisterDefault));
  const long huge1 = anon_huge_kb();

  // ---- background PCIe traffic ----
  std::atomic<bool> stop{false};
  std::atomic<double> pcie_gbs{0};
  std::thread bg;
  if (pcie) {
    bg = std::thread([&] {
      cudaStream_t s;
      CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
      const size_t chunk = stride, n = 16;
      uint8_t *src = nullptr, *dst = nullptr;
      CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&src), chunk * n, cudaHostAllocDefault));
      std::memset(src, 1, chunk * n);
      CUDA_CHECK(cudaMalloc(&dst, chunk * n));
      double moved = 0;
      const double t0 = engine::now_ms();
      while (!stop) {
        for (size_t i = 0; i < n; i++)
          CUDA_CHECK(cudaMemcpyAsync(dst + i * chunk, src + i * chunk, chunk, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        moved += double(chunk) * n;
      }
      pcie_gbs = moved / ((engine::now_ms() - t0) * 1e6);
      cudaFree(dst);
      cudaFreeHost(src);
      cudaStreamDestroy(s);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }

  // ---- measure ----
  engine::SpinPool pool(threads);
  if (affinity != "none") {
    pool.run([&](int t, int) {
      const int cpu = affinity == "packed" ? t % ncpu : (2 * t < ncpu ? 2 * t : (2 * t - ncpu + 1) % ncpu);
      pin_to(cpu);
    });
  }
  std::vector<double> ghz(threads, 0);
  pool.run([&](int t, int) { ghz[t] = probe_ghz(5000000); });  // all-core clock under the pool
  auto scratch = engine::cpu::MoeScratch::create(g4::kHidden, g4::kExpertFF, g4::kTopK);
  std::mt19937 rng(7);
  std::vector<float> x(g4::kHidden), out(g4::kHidden);
  for (auto& v : x) v = std::normal_distribution<float>(0, 1)(rng);
  float w[g4::kTopK];
  for (auto& v : w) v = 0.125f;
  std::uniform_int_distribution<int> pick(0, kE - 1);
  engine::cpu::ExpertWeights ex[g4::kTopK];
  auto set_experts = [&] {
    for (int j = 0; j < k; j++) {
      const uint8_t* c = buf + static_cast<size_t>(pick(rng)) * stride;
      ex[j] = {c + g4::kGuQs, reinterpret_cast<const uint16_t*>(c + g4::kGuD), c + g4::kDnQs,
               reinterpret_cast<const uint16_t*>(c + g4::kDnD)};
    }
  };
  for (int i = 0; i < 50; i++) {  // warm-up
    set_experts();
    engine::cpu::moe_forward(pool, x.data(), k, ex, w, out.data(), scratch);
  }
  engine::cpu::g_moe_batch_profile = {};
  std::vector<double> per;
  for (int i = 0; i < calls; i++) {
    set_experts();
    const double t0 = engine::now_ms();
    engine::cpu::moe_forward(pool, x.data(), k, ex, w, out.data(), scratch);
    per.push_back(engine::now_ms() - t0);
  }
  stop = true;
  if (bg.joinable()) bg.join();
  std::sort(per.begin(), per.end());
  double sum = 0;
  for (double v : per) sum += v;
  const double mean_us = 1000 * sum / calls / k, med_us = 1000 * per[per.size() / 2] / k;
  const auto& P = engine::cpu::g_moe_batch_profile;
  const double e = double(calls) * k;
  double gmin = 1e9, gmax = 0, gsum = 0;
  for (double g : ghz) gmin = std::min(gmin, g), gmax = std::max(gmax, g), gsum += g;
  const char* pf = std::getenv("G4_CPU_PREFETCH");
  std::printf("mem %-9s threads %2d affinity %-6s prefetch %-2s pcie %d (%.1f GB/s) k %d | per expert: mean %.1f us "
              "median %.1f us = %.1f GB/s | gate/up %.1f down %.1f quant %.1f act %.1f us | clock %.2f-%.2f GHz "
              "(mean %.2f) | THP %ld -> %ld MB\n",
              mem.c_str(), threads, affinity.c_str(), pf ? pf : "0", pcie, pcie_gbs.load(), k, mean_us, med_us,
              g4::kExpertBytes / (med_us * 1e3), 1000 * P.gate_up / e, 1000 * P.down / e, 1000 * P.quant / e,
              1000 * P.act / e, gmin, gmax, gsum / threads, huge0 / 1024, huge1 / 1024);
  return 0;
}
