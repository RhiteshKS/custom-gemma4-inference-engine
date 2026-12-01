# Target hardware (measured)

Measured with `tools/bench_hw.sh` (probe + cpubw) on 2026-11-30, WSL2 Ubuntu, CUDA 12.9, driver 610.91,
on AC power (GPU power limit 115 W). A first run on battery (35 W cap) gave the same tensor-core peaks,
so the probe's short bursts don't hit the power limit; sustained prefill may still throttle thermally.

## GPU: RTX 5060 Laptop, sm_120 (compile for `compute_120a,code=sm_120a`)

| Property | Value | Design consequence |
|---|---|---|
| SMs | 26 | grid sizes: multiples of 26 |
| Usable VRAM | 7.37 GB free with a CUDA context | ~7.0 GB budget |
| VRAM read BW | 348-352 GB/s on AC at any occupancy (`ld.global.nc.L1::no_allocate.v4`, 4 loads in flight/thread); 285-372 GB/s on battery depending on occupancy | GEMV target: >= 330 GB/s effective |
| L2 | 32 MB, 20 MB can be set persisting | pin router weights (~6 MB), norms, hidden state |
| Shared memory | 99 KB/block opt-in, 100 KB/SM | tile sizes for prefill GEMM / attention |
| Registers | 64K/SM, 1536 threads/SM, 24 blocks/SM | |
| Clusters | supported | distributed smem available |
| Copy engines | 1 | H2D and D2H serialize: don't rely on overlapping both |

### Tensor cores (`mma.sync`, dense, measured)

| Instruction | TFLOPS/TOPS |
|---|---|
| bf16 -> f32 | 33 |
| f16 -> f16 | 66 |
| e4m3 -> f32 (plain) | 67 |
| f8f6f4 kind (FP6 e2m3, mixed e4m3 x e2m1), no block scale | 67 |
| s8 -> s32 | 132 |
| e4m3 -> f16 | 132 |
| **MXFP8 block-scaled e4m3 -> f32** | **132** |
| **MXFP4 / NVFP4 block-scaled e2m1 -> f32** | **265** |

Takeaways: f32 accumulation is half rate on this GeForce part *except* in the block-scaled kinds,
which run at full rate with f32 accumulation. Use block-scaled kinds (with unit scales if needed) for all
heavy matmuls; never bf16.

### Launch / sync (WSL2)

| Mechanism | Cost |
|---|---|
| plain kernel launch | 6-13 us each |
| CUDA graph node | 0.54-0.59 us each |
| persistent kernel <-> CPU spin on mapped pinned memory | **1.6 us round trip** |
| `cuStreamWaitValue32` + kernel | 28-54 us (avoid) |
| blocking `cudaMemcpy` 11 KB round trip | 76 us (avoid) |

## Host

| Property | Value |
|---|---|
| CPU | i7-14650HX, 24 threads, AVX2 + AVX-VNNI, no AVX-512 |
| RAM | 1 x 24 GB DDR5-5600 (**single channel**) |
| RAM read BW | 33-38 GB/s (8-24 threads; more threads don't help) |
| PCIe H2D / D2H pinned | 19 / 18 GB/s (16 GB/s in 3.35 MB chunks) |
| WSL memory limit | 18 GB + 8 GB swap (`%USERPROFILE%\.wslconfig`) |

A second matching 24 GB DDR5-5600 SODIMM would roughly double RAM bandwidth (the decode bottleneck).
