# gemma4-engine

A from-scratch inference engine for exactly one model, `google/gemma-4-26B-A4B-it` (QAT Q4_0),
on one machine: RTX 5060 Laptop (sm_120a, 8 GB) + i7-14650HX + 24 GB DDR5. Priority: time to first token.

Allowed external code: CUDA runtime/driver, cuBLAS/cuBLASLt, CUTLASS (headers). Nothing else.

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
