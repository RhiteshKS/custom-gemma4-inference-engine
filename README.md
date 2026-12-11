# gemma4-engine

A from-scratch inference engine for exactly one model, `google/gemma-4-26B-A4B-it` (QAT Q4_0),
on one machine: RTX 5060 Laptop (sm_120a, 8 GB) + i7-14650HX + 24 GB DDR5. Priority: time to first token.

Allowed external code: CUDA runtime/driver, cuBLAS/cuBLASLt, CUTLASS (headers). Nothing else.

## Performance

The hard part: the model's 3,840 experts (30 layers x 128) take 12.9 GB at 4 bits, and the GPU has 8 GB. Most experts
must live in host RAM, which is single-channel DDR5 (33-38 GB/s). PCIe moves ~16 GB/s. Every decode token picks 8
experts per layer, so speed depends on how few experts have to come from host RAM, and how little the GPU waits for them.

| | First working version | Now |
|---|---|---|
| Decode, short chat prompt | 8.5-12 tok/s | **~96 tok/s** (~90 without speculative decoding) |
| Time to first token, 23-token prompt | 2.9-5.4 s | **~130-150 ms** |
| Time to first token, 2,624-token prompt | 12.6 s | **1.34 s** |
| Prompt processing, 4K-8K tokens | - | **~2,000 tok/s** |
| 64K-token prompt (time to first token / decode) | 111 s / 34 tok/s (first measurement) | **52 s / 38-53 tok/s** |
| Longest context that runs | 84K | **256K** |

Measured on an RTX 5060 Laptop GPU (8 GB) + i7-14650HX + 24 GB DDR5-5600 under WSL2, on AC power: 8 held-out chat
prompts (22-27 tokens), 128-256 greedy tokens. The full log, with every experiment and how it was measured, is in
[docs/perf.md](docs/perf.md).

### How decode went from ~10 to ~96 tok/s

| # | Change | Decode tok/s | Time to first token (22-27-token prompt) |
|---|---|---|---|
| 1 | First correct engine: every expert computed on the CPU, one kernel at a time | 8.5-12 | 2.9-5.4 s |
| 2 | (no code change) page cache and Windows Defender settled | 23-25 | 0.9-1.3 s |
| 3 | GPU expert cache: the 1,385 most-used experts kept in VRAM (~69% of expert reads hit) | 38-46 | 0.51-0.64 s |
| 4 | Whole token as one CUDA graph; CPU experts started by a 1.6 µs flag handoff | 51-64 | 0.36-0.45 s |
| 5 | LM head in 6-bit planes with fused softcap/argmax, split-K decode attention, single-warp top-k routing | 66-70 | 0.34-0.45 s |
| 6 | Batched prefill: tensor-core 4-bit GEMMs, new CPU expert kernel, experts streamed over PCIe | 50-70 | 140-179 ms |
| 7 | fp16 KV cache (frees ~430 MB for experts) | 52-74 | 139-201 ms |
| 8 | Fused decode chain: 22 -> 13 kernels per layer | ~70 | 143 ms |
| 9 | Persistent server with prefix cache, layer-major prefill | 63-71 | 150 ms |
| 10 | Tensor-core prefill attention, VRAM reserve 384 -> 128 MB, global layers store V only (K rebuilt) | ~67 | 139-145 ms |
| 11 | Adaptive expert cache: decayed-LFU, 256 dynamic slots, 2 uploads per token (CPU expert reads -38%) | 75.8 | 154-167 ms |
| 12 | Prefill work: pipelined attention, q4 GEMM v2, int8x2 tensor-core GEMMs, 4,096-token expert waves (long-prompt TTFT about -30%; decode unchanged) | 70-76 | 122-153 ms |
| 13 | Decode study: fixed a page-cache leak that made Windows page out the VM, slot-map sync off the copy engine (launch 446 -> 128 µs), tuned GEMV launches | 79.1 | 122-147 ms |
| 14 | VRAM arena: prefill buffers double as 108 extra expert slots during decode; exact two-pass 6-bit LM head (-36% LM-head time) | 87.7 | 133 ms |
| 15 | Tensor-core global decode attention (64K layer 1,024 -> 400 µs) | 88.7 | 140 ms |
| 16 | Launch-ahead: decode runs as one persistent CUDA graph loop (gap between tokens ~470 -> ~16 µs) | 91.5 | 132 ms |
| 17 | Speculative decoding with Google's QAT MTP drafter, 1 draft per round, output identical to plain decoding | **96.5** | unchanged |

Decode numbers from different days are not directly comparable: Windows memory pressure moves them by ~10%. Every
change was A/B-tested against the previous build in the same session, and every promoted change passed the
correctness gates: matches a numpy reference, CUDA graph output equals eager output, and server output equals CLI output.

### Time to first token vs prompt length

| Stage | 23 tokens | 284 tokens | 1,064 tokens | 2,624 tokens |
|---|---|---|---|---|
| Batched prefill + new CPU expert kernel | 145-157 ms | 1,253 ms | 4,222 ms | 12,630 ms |
| + experts streamed to the GPU over PCIe | | 995 ms | 2,746 ms | 7,350 ms |
| + layer-major prefill, non-resident experts pinned | 150 ms | 414 ms | 1,158 ms | 2,860 ms |
| + tensor-core prefill attention | 147 ms | 370 ms | 900 ms | 1,898 ms |
| + q4 GEMM v2, int8x2 GEMMs, 4,096-token expert waves | **131-147 ms** | **557 ms*** | **837 ms** | **1,335 ms** |

(*single cold runs at short prompts swing by ±150 ms.)

### Long context

Fresh server per length, one prompt, 128 greedy tokens:

| Context | Before (TTFT / decode) | Now (TTFT / prompt tok/s / decode) |
|---|---|---|
| 1K | 712 ms / 47 tok/s | 682 ms / 1,468 / 43 |
| 4K | 3.00 s / 48 | 1.9 s / 2,150 / 51-59 |
| 8K | 6.32 s / 58 | 4.0 s / 2,045 / 61-69 |
| 16K | 15.0 s / 53 | 8.7 s / 1,875 / 52-55 |
| 32K | 38.4 s / 47 | 20.4 s / 1,607 / 46-55 |
| 64K | 111.2 s / 34 | 52.5 s / 1,249 / 38-53 |

Full sweep up to 256K tokens (current build, including the drafter; one synthetic summarisation prompt per length,
which sends more experts to the CPU than chat does):

| Prompt tokens | Time to first token | Prompt processing | Decode |
|---|---|---|---|
| 105 | 0.30-0.35 s | 302 tok/s | 80-86 tok/s |
| 253 | 0.41 s | 615 tok/s | 78 tok/s |
| 1,989 | 1.05-1.16 s | 1,708 tok/s | 50-53 tok/s |
| 8,161 | 4.1 s | 1,998 tok/s | 71 tok/s |
| 16,351 | 8.9 s | 1,834 tok/s | 62 tok/s |
| 65,491 | 53 s | 1,233 tok/s | 53 tok/s |
| 131,017 | 153 s | 859 tok/s | 39 tok/s |
| 261,817 | 1,481 s | 177 tok/s | 10 tok/s |

At 256K the KV cache leaves room for only 607 experts in VRAM, and ~10 GB of experts must sit in a 14 GB VM, so host
RAM, not the kernels, sets the speed.

### Compared with llama.cpp and PolyStrata

Same laptop, same model weights, same 8 prompts with identical prompt tokens, 256 greedy tokens, context 8192:

| Engine | Decode tok/s | Time to first token |
|---|---|---|
| llama.cpp, stock settings | 25 | 457-632 ms |
| llama.cpp + MTP drafter | 33 | 525-632 ms |
| llama.cpp, hand-tuned expert offload + drafter | 41 | - |
| PolyStrata, no draft model | 54-55 | 555-593 ms |
| PolyStrata, stock (MTP draft model) | 32-33 | 1.3-1.4 s |
| **This engine, plain** | **90-91** | **134-164 ms** |
| **This engine + MTP drafter** | **95-98** | **139-189 ms** |

### Tried and dropped

- Speculative decoding with Google's general (non-QAT) drafter: 37-40 tok/s against 67 plain.
- k = 2 or 3 drafts per round: slower than 1, because expert reads grow with every verified row.
- GPU reading non-resident experts directly from host RAM: at best +5%, since CPU and GPU share one DDR5 channel.
- FP8 KV cache: +2% decode but 35x more error. Kept as an opt-in flag.
- FP8 / FP4 block-scaled tensor cores for the GEMMs: too inaccurate for this Q4_0 checkpoint.
- More adaptive-cache uploads per token (512 slots x 4): fewer CPU reads but no faster, since every upload is itself a RAM read.
- Score-based expert cache priority (HybriMoE's MRS): 1-2% slower than counting in simulation.
- Lossy tricks (KTransformers' Expert Deferral, SMoE expert substitution): not pursued, because they change the output.

## Layout

```
engine/core/              memory arenas, pinned buffers, streams/graphs, thread pool    (reusable)
engine/kernels/cuda/      q4 GEMV/GEMM, attention, norms, rope, moe, sampling          (reusable)
engine/kernels/cpu/       q4 x q8 AVX-VNNI expert kernels                                (reusable)
engine/moe/               expert cache, hybrid CPU/GPU scheduler, prefetcher            (reusable for MoE)
engine/models/gemma4_26b/ the only model-specific code
tools/                    probe (hardware), gguf reader, numpy reference model, tokenizer
docs/hardware.md          measured limits of the target machine
```

## Build (WSL2)

```bash
export CUDA_HOME=$HOME/resume-agent-runtime/cuda PATH=$HOME/resume-agent-runtime/cuda/bin:$PATH
cmake -S . -B ~/build/gemma4-engine -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DCMAKE_CXX_COMPILER=g++-13
cmake --build ~/build/gemma4-engine -j
```

## Convert weights (once)

```bash
~/venvs/gemma4/bin/python tools/convert.py    # GGUF -> ~/models/gemma4-26b/engine/{gpu.bin,gpu.index,experts.bin,tokenizer.bin}
```

## Run

```bash
export LD_LIBRARY_PATH=$HOME/resume-agent-runtime/cuda/lib64:/usr/lib/wsl/lib
~/build/gemma4-engine/g4 --prompt "Explain RoPE in two sentences." --max-new 128
```

## Validate against the reference

```bash
bash tools/validate.sh   # exact-fp32 experts must match to ~1e-6; fast path shows activation-quantization drift
```

## Reference model (golden outputs for every kernel test)

```bash
~/venvs/gemma4/bin/python tools/reference.py --prompt "..." --dump ~/golden/x.npz
```
