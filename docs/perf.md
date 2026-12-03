# Performance log

Machine: RTX 5060 Laptop (8 GB, sm_120a) + i7-14650HX + 1x24 GB DDR5-5600, WSL2, on AC power.
Workload: `tools/bench_decode.sh` (8 held-out chat prompts, 22-27 prompt tokens, 128 new tokens, greedy).
Correctness gate for every row: `tools/validate.sh` (exact-fp32 experts within ~1e-6 of the numpy reference),
`tools/check_graph.sh` (graph == eager token for token), `test_attention` (vs double-precision CPU).

## Summary: every improvement in order

Overall: decode **8.5-12 -> ~96 tok/s** (~9x; speculative, lossless); TTFT for a 23-token chat prompt **2.9-5.4 s -> ~130-150 ms**; TTFT
for a 2624-token prompt **12.6 s -> 1.34 s**; prompt processing ~2000 tok/s at 4K-8K; 64K-token prompts now run (TTFT
111 s -> **52.4 s**, decode 34 -> ~38-45 tok/s). Details of each step are in the sections below.

### Decode speed and chat-length TTFT, step by step

Held-out chat prompts (22-27 tokens), 128 greedy tokens (256 for the adaptive cache row), default ctx 8192.

| # | Change | Decode tok/s | TTFT (22-27 tok) | GPU experts |
|---|---|---|---|---|
| 1 | v1: all experts on the CPU, eager, per-layer event sync | 8.5-12 | 2.9-5.4 s | 0 |
| 2 | (no code change) page cache / Defender settled | 23-25 | 0.9-1.3 s | 0 |
| 3 | GPU expert cache: most-used experts resident in VRAM (~69% hit rate) | 38-46 | 0.51-0.64 s | 1385 |
| 4 | one CUDA graph per token, 1.6 us flag handoff to the CPU | 51-64 | 0.36-0.45 s | 1385 |
| 5 | LM head in q6 planes + fused softcap/argmax, split-K GQA decode attention, single-warp top-k | 66-70 | 0.34-0.45 s | 1385 |
| 6 | batched prefill: tensor-core q4 GEMMs, new CPU expert kernel, PCIe expert streaming (24 slots) | 50-70 | 140-179 ms | 1296 |
| 7 | fp16 KV cache (frees ~430 MB for experts) | 52-74 | 139-201 ms | 1408 |
| 8 | fused decode chain (22 -> 13 kernels per layer) | 69.7 / 69.3 | 143 ms | 1408 |
| 9 | persistent server (prefix cache) + layer-major prefill | 63-71 | 150 ms | 1384 |
| 10 | host memory fix (`.wslconfig autoMemoryReclaim=gradual`): removed run-to-run stalls | - | - | - |
| 11 | tensor-core (FlashAttention-2 style) prefill attention | unchanged | 147 ms | 1384 |
| 12 | VRAM reserve 384 -> 128 MB | 67.3 | 139 ms | 1464 |
| 13 | global-layer KV stores V only (K = V, K rebuilt; mode 2) + global prefill query tile 32 -> 64 rows | ~67 | 140-145 ms | 1489 |
| 14 | adaptive expert cache (256 dynamic slots, 2 uploads/token; CPU expert reads -38%) | **75.8 / 75.9** | 154-167 ms* | 1489 |
| 15 | shared S between warp pairs in global prefill attention (long-context TTFT -4..-6%) | 74.0 (regression mean) | 129-151 ms | 1489 |
| 16 | pipelined global prefill attention: Q in registers, cp.async K/V stages (64K TTFT -19%) | 72.5 (regression mean) | 133-154 ms | 1489 |
| 17 | q4 GEMM v2 (pipelined, register dequant, short expert tasks) + pipelined local attention, both bitwise-identical (TTFT -13..-15% at 1K-32K) | 75.1 (regression mean) | 122-153 ms | 1489 |
| 18 | int8 x2 tensor-core prefill GEMMs (exact Q4 weights, ~15-bit activations, 5x more accurate than fp16; TTFT -7..-11% at 4K-32K) + 4-row resident-expert GEMVs | 76.2 (regression mean) | 124-153 ms | 1485 |
| 19 | expert waves: 4096-token prefill super-chunks with slim buffers, CPU experts exchange only their rows, oversize experts split across waves (TTFT -20..-29% at 4K-32K, 64K 60.7 -> 52.4 s) | 70-72 this session** (75.2 / 74.8 earlier the same day) | 131-147 ms (server) | 1458 |

| 20 | decode study: experts.bin page-cache leak fixed (host memory oversubscription), slot-map sync without the copy engine (launch latency 446 -> 128 us), tuned GEMV / expert launches (bitwise identical) | **79.1** (regression mean; same-session A/B 71.4 -> 76.1, P95 17.8 -> 16.8 ms) | 122-147 ms | 1458 |

| 21 | residency study (simulations, VRAM audit, LM-head and compression analyses) + global decode attention v2 (2 blocks/SM: 64K layer 1266 -> 1024 us, 32K decode +9%) | 78.8 (regression mean; 32K: 51.6 -> 56.5 tok/s) | 128-161 ms | 1457 |

| 22 | phase-aware VRAM arena (+108 decode expert slots from prefill buffers) + exact progressive q6 LM head (-36% LM-head time, bitwise-identical greedy) | **87.7** (regression mean) | 133 ms (server) | 1460 + 108 flex |
| 23 | tensor-core global decode attention, fp16 hi+lo operands in the spare mma rows (64K layer 1024 -> 400 us, ~fp32 accuracy; 32K decode +11%) | **88.7** (regression mean; 32K: 60 -> 66.7 tok/s) | 140 ms (server) | 1460 + 108 flex |
| 24 | launch-ahead: persistent WHILE-loop decode graph, next token released ~7 us after the greedy token is known (GPU gap between tokens ~470 -> ~16 us) | **91.5** (same-session held-out 8 x 256; legacy 89.0), continuation -4.1% | 132 ms (CLI, same session; legacy 168) | 1460 + 108 flex |
| 25 | speculative decoding with Google's QAT MTP drafter (1 draft / round, 2-row verification step with per-row bitwise-identical kernels; adaptive-cache schedule shifted one token so speculation equals plain decoding bit for bit) | **96.5** (CLI held-out 8 x 256, fresh processes; plain 90.1) | 158-236 ms (CLI, noise; unchanged) | 1385 + 108 flex (drafter 236 MB) |

(**the session of row 19 ran slower: the first 2-3 held-out prompts of every run decoded at 40-65 tok/s for both the
old and the new super-chunk size; same-session A/B 1024 vs 4096: 65.8 / 59.6 / 60.4 vs 70.2 / 70.3 / 64.2 tok/s.)

(*CLI, 256-token runs; same as cache off in the A/B: 161 ms. The adaptive cache does not touch prefill.)

### TTFT vs prompt length

Prompt tokens 23-24 / 89 / 284 / 1064 / 2624. Rows up to "+ PCIe streaming" were measured with the CLI, later rows
through g4-server (3 reps, median).

| Stage | 23-24 | 89 | 284 | 1064 | 2624 |
|---|---|---|---|---|---|
| token-by-token prefill | 449-518 ms | | | | |
| batched prefill, CPU experts only | 195-217 ms | | | | |
| + new CPU expert kernel | 145-157 ms | 490 ms | 1253 ms | 4222 ms | 12630 ms |
| + PCIe streaming to GPU staging slots | | 491 ms | 995 ms | 2746 ms | 7350 ms |
| + layer-major prefill (server), all non-resident experts pinned | 150 ms | 256 ms | 414 ms | 1158 ms | 2860 ms |
| + tensor-core prefill attention | 147 ms | | 370 ms | 900 ms | 1898 ms |
| + VRAM reserve 128 MB | 139 ms | | 352 ms | 879 ms | 1897 ms |
| + K=V mode 2 + 64-row global prefill tile | 140-145 ms | 235-244 ms | 354-372 ms | 890-924 ms | 1889-1946 ms |
| + q4 GEMM v2 + pipelined local attention (CLI cold runs) | 122-153 ms | 263 ms | 487 ms | 934 ms | 1880 ms |
| + int8 x2 prefill GEMMs (CLI cold runs) | 124-153 ms | 425 ms* | 589 ms* | 929 ms | 1743 ms |
| + 4096-token super-chunks, compact CPU transfers (CLI cold runs, current) | 131-147 ms (server) | 582 ms* | 557 ms | 837 ms | **1335 ms** |

(*single cold CLI runs swing by +-150 ms at short prompts: the same build measured 263 / 487 ms one run earlier.)

### Long context (fresh g4-server per run with --ctx N+320, one long prompt, 128 greedy tokens)

| Context | before: K and V stored, 32-row tile (TTFT / decode) | K=V mode 2, 32-row tile | mode 2, 64-row tile | + adaptive cache + shared S (TTFT) | + pipelined prefill attention (TTFT / decode) | + GEMM v2, local attn, int8x2 GEMMs (TTFT) | current: + 4096-token super-chunks, compact CPU transfers (TTFT / prefill tok/s / decode) |
|---|---|---|---|---|---|---|---|
| 105 | 275 ms / 65.3 tok/s | 260 ms / 68.5 | | | | | |
| 1K | 712 ms / 47.3 | 714 ms / 46.5 | | | | 701 ms (session: 820 old kernels) | 682 ms / 1468 / 43 |
| 4K | 3.00 s / 47.8 | 3.02 s / 49.9 | | | | 2.55-2.73 s (session: 3.29 old) | **1.88-1.94 s / 2150 / 51-59** |
| 8K | 6.32 s / 57.7 | 6.37 s / 57.5 | 5.99 s / 59.4 | 6.01 s | 5.64 s / 59.4 | 5.21-5.27 s | **3.99 s / 2045 / 61-69** |
| 16K | 15.0 s / 53.4 | 14.7 s / 56.5 | | | | 12.17-12.19 s (same session) | **8.72-8.76 s / 1875 / 52-55** |
| 32K | 38.4 s / 46.6 | 39.8 s / 52.3 | 30.8 s / 50.2 | 29.8-30.2 s | 25.6-26.5 s / 51 | 26.1-26.4 s (session: 31.3 old) | **20.3-20.6 s / 1607 / 46-55** |
| 64K | 111.2 s / 34.3 | 119.6 s / 44.2 | 80.9 s / 43.9 | 76.5-76.9 s | 60.7-62.3 s / 44-45 | | **52.4-52.7 s / 1249 / 38** |

The last column ran in a ~15-20% slower session (the old kernels measured 31.3 s at 32K there vs 26.2 s earlier in
the day), so it is listed with that session's old-kernel baseline: -15% at 1K, -17..-22% at 4K, -16% at 32K.

Blank cells were not measured. The 64-row tile, shared S and the pipelined kernel only change prefill attention. Decode at long context is
a single 128-token run and noisy: with the adaptive cache it measured 48.5-51.7 tok/s at 32K and 29.9-45.0 tok/s at
64K over four runs, so no long-context decode gain from the adaptive cache can be claimed yet.

### Tried and not adopted

| Experiment | Result | Why dropped |
|---|---|---|
| Speculative decoding with Google's general MTP drafter, prefill-path verification | 37-40 vs 67 tok/s | removed; redone with the QAT drafter and a multi-row decode step (row 25: +7%, lossless) |
| Zero-copy GPU reads of non-resident experts | +5% combined bandwidth at best | CPU and GPU share single-channel DDR5 |
| FP8 KV cache (`--kv-fp8`) | +2% decode | error 9e-4 -> 3.2e-2, replies diverge; kept as an opt-in flag |
| K=V mode 1 (V + rotated K) | equal to mode 2 up to 16K | mode 2 uses less memory and is as fast or faster |
| Rotated-K rebuild fused into the tile load | 38% slower | reverted to a separate pass |
| More adaptive slots/uploads (512 x 4) | -47% CPU reads, not faster | each upload is itself a 3.35 MB RAM read |
| 48 staging slots, 16 CPU threads | within noise | kept 24 slots / 12 threads |

## Detailed log

| Step | Decode tok/s | TTFT (22-27 tok prompt) | Notes |
|---|---|---|---|
| v1: all experts on CPU, eager, per-layer event sync | 8.5-12 | 2.9-5.4 s | first correct engine |
| (same, after page cache / Defender settled) | 23-25 | 0.9-1.3 s | CPU expert kernel at RAM limit (~35 GB/s) |
| + GPU expert cache (1385 most-used experts, 4.6 GB, ~69% hit rate held-out) | 38-46 | 0.51-0.64 s | CPU reads ~2.5 experts/layer instead of 8 |
| + one CUDA graph per token, 1.6 us flag handoff to the CPU | 51-64 | 0.36-0.45 s | |
| + LM head in aligned q6 planes with fused softcap/argmax (2.9 -> 1.9 ms) | | | |
| + split-K GQA-grouped decode attention (global @4K: 1181 -> 123 us) | | | |
| + single-warp top-k routing (39 -> 7 us) | **66-70** | **0.34-0.45 s** | 14.5 ms/token |

## Batched prefill (TTFT)

Per prompt chunk (<= 256 tokens), per layer: tensor-core q4 GEMMs (exact int4 weights as fp16 integers, fp32 block
scaling), tiled causal attention, batched routing; experts grouped by token: resident ones as grouped GEMMs on the
GPU, non-resident ones either on the CPU (each read once per chunk) or streamed over PCIe into GPU staging slots
(pinned host copies, LPT scheduler balancing CPU vs. PCIe per layer).
Correctness: golden prefill within 7.6e-4 (fp16 activation rounding), zero routing differences.

| Prompt tokens | token-by-token | batched (CPU experts only) | + new CPU kernel | + PCIe streaming (24 slots) |
|---|---|---|---|---|
| 24 | 449-518 ms | 195-217 ms | 145-157 ms | |
| 89 | | | 490 ms | 491 ms |
| 284 | | | 1253 ms | 995 ms |
| 1064 | | | 4222 ms | 2746 ms |
| 2624 | | | 12630 ms | 7350 ms |

Findings:
- For short prompts the non-resident experts are rarely shared between tokens (the shared, popular ones are
  already resident), so TTFT is bound by reading ~30 distinct experts/layer from RAM: ~3 GB for 24 tokens.
- With more tokens per expert the CPU int8 path becomes compute-bound (~55 us per expert-token); streaming the
  expert over PCIe (0.21 ms) and computing it on the tensor cores wins for experts with more than ~4 tokens.
- WSL: cudaHostRegister of the 12.9 GB mmap fails (out of memory); cudaHostAlloc allows ~11.8 GB, so the ~8.4 GB of
  non-resident experts are copied into pinned blocks at load. Pageable mmap -> GPU copies only reach ~5 GB/s.

Tuning notes: 48 staging slots vs 24 and 16 vs 12 CPU threads made no measurable difference at chat-length
prompts (run-to-run noise ~±200 ms); kept 24 slots / 12 threads (fewer slots leave more VRAM for resident experts).

## fp16 KV cache + load time

| Change | GPU experts cached | Decode tok/s | TTFT (22-27 tok) |
|---|---|---|---|
| batched prefill + streaming, fp32 KV | 1296 (65.5%) | 50-70 | 140-179 ms |
| fp16 KV (frees ~430 MB) | 1408 (68.6%) | 52-74 | 139-201 ms (cold first prompt 201) |

Golden (exact experts) with fp16 KV + fp16 GEMM activations: worst 1.4e-3, tokens unchanged.

Load time (WSL, 18 GB): pinning all 8.5 GB of non-resident experts took 19-32 s (cudaHostAlloc pins at
~0.5 GB/s and the page cache could not keep experts.bin, so the copy re-read the disk). Now only the 1024 most-used
non-resident experts are pinned (3.4 GB, ~5 s); the rest are read through the mmap with async read-ahead.
Total load 14-24 s, dominated by disk reads; a persistent server process removes it from the per-request path.

## Fused decode chain (22 -> 13 kernels per layer)

norm folded into the GEMV prologue (persistent grid, input staged once per block), Q/K/V in one launch,
post-attention add + router-input norm + expert-input norm in one block, router GEMV + top-8 + publish-to-CPU in one
launch (last block finishing does the selection), dense gate+up+GELU in one launch.

| | mean TTFT | mean decode (2 alternating rounds, 8 held-out prompts) |
|---|---|---|
| unfused | 143 ms | 68.4 / 69.2 tok/s |
| fused (default) | 143 ms | 69.7 / 69.3 tok/s |

~1%: the GPU pre-router chain is not the critical path; each layer mostly waits on the CPU experts. Fused and
unfused agree with the reference on the golden prompt; on long generations they can diverge after ~85 tokens
(different fp32 reduction order flips a near-tie), both coherent.

## Persistent server + layer-major prefill (measured through g4-server, 3 reps, median)

`g4-server` loads once and serves `/v1/chat/completions` (stream or not) with a prefix cache: a follow-up turn only
prefills its new tokens (turn 2 with 79 of 103 tokens reused: TTFT 142 ms; first streamed chunk 110 ms client-side).

Layer-major prefill: per super-chunk (<= 1024 tokens) every layer runs once over all tokens (attention in 256-token
sub-chunks to keep the local KV ring valid), so each expert is fetched once per layer instead of once per 256 tokens;
busy experts are streamed over PCIe in waves (double-buffered staging), the CPU takes the light ones; CPU cost per
(expert, token) pair is measured online.

| Prompt tokens | chunk-major (baseline) | layer-major, all non-resident experts pinned |
|---|---|---|
| 23 | 157 ms | 150 ms |
| 89 | 328 ms | 256 ms |
| 284 | 985 ms | 414 ms |
| 1064 | 3970 ms | 1158 ms |
| 2624 | 9482 ms | 2860 ms |

Decode unchanged (63-71 tok/s). Server start 17 s -> 45 s (pinning 8.2 GB at ~0.5 GB/s under WSL), once.

### Host memory pressure (root cause of run-to-run noise)

Windows (23.7 GB) showed 31-32 GB committed, 7 GB in "Memory Compression" and 4-14k pages/s: the WSL2 VM kept
~10-13 GB of Linux page cache (model files) that it does not return to Windows, so Windows compressed VM pages and the
engine's CPU threads hit decompression stalls (CPU expert cost per pair swung 30 -> 836 us between identical runs).
Engine fix: drop page cache of everything copied elsewhere (gpu.bin after upload, experts on GPU / in pinned
memory). System fix (needs WSL restart): `.wslconfig` `[experimental] autoMemoryReclaim=gradual`, optionally lower
`memory=`. Probes ruling out other causes: pinned memory reads at full speed (28-36 GB/s), concurrent PCIe copies cost
the CPU kernel nothing and RAM bandwidth ~15%, GPU load does not throttle the CPU.

Applied (user-approved): `.wslconfig` `[experimental] autoMemoryReclaim=gradual` + WSL restart. Windows free memory
after restart: 15.8 GB (was 5-6 GB).

Golden note: with layer-major prefill the exact-expert golden shows one near-tie routing flip at layer 29 (the GPU
cache shrank 1408 -> 1384 experts, moving a few experts from the fp16 GPU path to the fp32 CPU path); layers 0-28 stay
at 1e-4..1e-3 with zero flips and generated tokens are identical. compare_golden.py now also reports the worst error
over tokens whose routing matched the reference so far (the precise correctness signal) plus the flip count.

## Tensor-core prefill attention

FlashAttention-2 style on mma.sync m16n8k16 (fp16 Q/K/V/P, fp32 accumulate and softmax): rows = (token, group head)
of one KV head, K via ldmatrix, V via ldmatrix.trans, P reused from the S accumulators as A fragments; global layers
(D = 512) split the output dimension across warp pairs to keep O in registers. No register spills.
Accuracy vs double precision at every prefill position / chunk boundary: 2.0-4.0e-4 (fp32 CUDA-core path: ~1e-6,
kept as fallback, `G4_ATTN_TC=0`). Profile before: CUDA-core prefill attention ~486 ms GPU per 1024-token super-chunk.

Server A/B (3 reps, median TTFT): CUDA-core vs tensor-core prefill attention — 23 tok 156 -> 147 ms, 284 tok
399 -> 370 ms, 1064 tok 1128 -> 900 ms, 2624 tok 2860 -> 1898 ms; decode unchanged. Tensor-core path is the default.
Full regression passed on layer-major prefill + full pinning + tensor-core attention (promoted).

## Speculative decoding with Google's MTP drafter (gemma-4-26B-A4B-it-assistant) — tried, removed

(Superseded: see "Speculative decoding with the QAT MTP drafter (promoted, lossless)" above.)

Removed from the engine (no gain: 37-40 vs 67 tok/s). Record kept here for reference.

Drafter: 0.4B dense, 4 layers (hidden 1024), input = [target embedding of the newest token | target's normed final
hidden state], cross-attends the target's own layer-28 / layer-29 KV, constant position; converted to q4s (236 MB).
Verification: target runs [t, d1..dk] in one batched pass (layer-major prefill path) + batched LM head (605 MB read
once for all rows). Outputs agree with plain greedy for long stretches (later divergence = fp16 verify path vs fp32
decode path numerics).

| k drafts | acceptance | tokens / round | draft ms / round | verify ms / round | decode tok/s |
|---|---|---|---|---|---|
| 0 (plain) | - | 1 | - | - | 67.3 |
| 2 | 51-71% | 2.0-2.4 | 2.7 | 55-60 | 36.6 |
| 4 | 36-58% | 2.4-3.3 | 4.9 | 61-70 | 40.0 |
| 6 | 27-43% | 2.6-3.6 | 7.0 | 66-76 | 37.6 |

Why it is slower here, and its ceiling on this machine:
- verification currently uses the prefill path: one host round trip + batched CPU expert kernel per layer
  (~1.8 ms/layer) vs. ~0.47 ms/layer for the graph-captured single-token decode step.
- expert locality (tools/analyze_locality.py): verifying 5 tokens needs ~7.3 distinct non-resident experts per layer
  (62% of 5 independent tokens) but only ~2.8 tokens are accepted per round -> ~2.6 expert reads per accepted token,
  the same as plain decode (2.4). Rejected drafts' expert reads are wasted, so speculation cannot cut the RAM-bound
  CPU half of a token; it can only amortise the GPU-side fixed cost (~6-7 ms/token).
- ceiling with a graph-captured multi-token verify step: ~11 ms/token (~1.3x, 85-90 tok/s).

## VRAM reserve 384 -> 128 MB (promoted)

Free VRAM measured after warm-up and after every request (server log) stays exactly at the reserve: nothing allocates
after the expert pool is filled (all buffers incl. super-chunk prefill are allocated up front, graph captured at
warm-up). Server A/B, 3 reps median (TTFT 23 / 284 / 1064 / 2624 tokens; held-out decode mean):

| reserve | GPU experts | hit rate (calib) | TTFT | decode |
|---|---|---|---|---|
| 384 MB | 1384 | 68.0% | 147 / 451 / 1009 / 1912 ms | 61.1* |
| 192 MB | 1444 | 69.5% | 154 / 362 / 896 / 1907 ms | 67.4 |
| 128 MB | 1464 | 70.0% | 139 / 352 / 879 / 1897 ms | 67.3 |

(*noisy run; the regression measured ~66.) 128 MB kept as margin for other Windows GPU clients. Golden (exact experts)
with 1464 experts: 9.0e-4, zero routing flips.

## Decode is RAM-bound: two things that do not help

- Zero-copy (tools/probe/zero_copy.cu): a GPU kernel reading a 3.35 MB expert from pinned host memory gets 23 GB/s
  idle, but only ~7 GB/s while 12 CPU threads stream RAM, and the CPU drops 34.6 -> 29.5 GB/s: combined only ~5% above
  the CPU alone (single-channel DDR5 is the shared limit). Splitting non-resident experts CPU / GPU-over-PCIe during
  decode cannot help.
- FP8 KV cache (e4m3 + fp32 scale per (slot, head) row; `--kv-fp8` / `G4_KV_FP8=1`, off by default): frees ~215 MB
  -> 1514 experts (71.3%). Decode 67.7 -> 69.1 tok/s (+2%), TTFT within noise; but golden error on matching-routing
  tokens 9.0e-4 -> 3.2e-2 with 98 routing flips, and 256-token greedy replies diverge from fp16 after 90-391 chars on
  all 8 held-out prompts. Not worth it; fp16 stays the default (NVFP4 would cost more accuracy for ~+4%).
  Kernels are correct (test_attention covers both formats vs double precision).

## Global-layer K = V cache layouts (`--global-kv 0|1|2`, `G4_GLOBAL_KV`)

Gemma-4 global layers project K and V with the same weights: V = rmsnorm(x), K = rope(rmsnorm(x) * k_norm), rope on
64 of 256 pairs (dims [0,64) and [256,320)). So 75% of K is exactly V * k_norm and the rest is rope(V * k_norm, p).
- mode 0: K and V rows (512 + 512 halves per position and kv head) — production layout
- mode 1: V + the 128 rotated K dims (640 halves, 62.5%); attention folds k_norm into q for the unrotated dims
- mode 2: V only (512, 50%); the rotated K part is rebuilt per position from V (rope folded into per-head
  coefficients: score += V_d (alpha_d cos + beta_d sin)); sin/cos of the exact fp32 angle float(p)*inv_freq with a
  Cody-Waite reduction + SFU `__sincosf` (abs error ~1e-6; `sincosf` made mode 2 ~20% slower)
Decode (modes 1/2, and mode 0 for comparison) uses a new single-pass kernel (V read once, per-warp online softmax,
warp pair per position each owning 4 of the 8 query heads — no register spills, deterministic merge). Prefill (tensor
cores): k_norm folded into Q, the QK^T mma reads the unrotated K dims straight from the V tile; only the 128 rotated
columns are written (mode 1: copied, mode 2: rebuilt).

Correctness: test_attention vs double precision with real K = V structure, decode up to position 65535 and prefill:
all modes 4-7e-7 (decode) and 3-6e-4 (prefill, fp16 tensor cores), same as mode 0. Golden (exact experts):
mode 0 9.0e-4, mode 1 1.9e-3, mode 2 9.3e-4, zero routing flips in all; graph == eager in all.

Microbenchmark (tools/bench_kv, one global layer = 2 kv heads x 8 query heads x 512; VRAM read peak 371 GB/s):

| ctx | mode 0 two-pass (prod) | mode 0 one-pass | mode 1 V+Krot | mode 2 V only |
|---|---|---|---|---|
| 128 | 19 us | 26 | 25 | 29 |
| 1K | 39 us (29% of peak BW) | 44 | 35 | 39 |
| 4K | 104 us (43%) | 106 | 69 (41%) | 73 (31%) |
| 8K | 245 us (37%) | 253 | 114 (49%) | 117 (39%) |
| 16K | 545 us | 579 | 276 | 253 |
| 32K | 1068 us (34%) | 1123 | 532 (42%) | 529 (34%) |
| 64K | 2100 us (34%) | 2217 | 1027 (44%) | 1013 (36%) |

Prefill attention for a 256-token chunk ending at ctx: mode 0 0.92 / 3.9 / 24.5 / 99 ms at 1K / 4K / 16K / 64K;
modes 1/2 are 10-17% slower (the rotated columns are built in shared memory each tile; the kernel re-reads all K/V
for every 4 query tokens, so it is L2/DRAM-bound at long context: ~5 TFLOPS of 33).

When is rebuilding K cheaper than reading it?
- vs. reading the full stored K (mode 0): from ~1K positions on (equal at 1K, 1.4x faster at 4K, 2.1x at 8K+).
- vs. reading only the stored rotated part (mode 1, 256 B per position and head): from ~16K on (8K: 117 vs 114 us,
  16K: 253 vs 276 us, 64K: 1013 vs 1027 us). Below that the extra SFU / FMA work costs more than the 256 bytes.
- Neither layout is bandwidth-saturated (33-49% of peak): the kernels are latency-bound (one 1 KB row per warp in
  flight), which is why mode 1 gains more than its byte ratio.

End to end (tools/bench_long.sh: fresh g4-server per run with --ctx N+320, so the expert cache gets whatever VRAM the
KV cache leaves; one long prompt; 128 greedy tokens; best of 2 TTFT runs up to 8K, 1 run beyond):

| ctx | mode | global KV | GPU experts (hit) | TTFT | decode tok/s |
|---|---|---|---|---|---|
| 105 | 0 / 1 / 2 | 9 / 5 / 4 MB | 1511 / 1512 / 1512 | 275 / 268 / 260 ms | 65.3 / 68.7 / 68.5 |
| 1K | 0 / 1 / 2 | 26 / 16 / 13 MB | 1502 / 1507 / 1508 | 712 / 707 / 714 ms | 47.3 / 49.4 / 46.5 |
| 4K | 0 / 1 / 2 | 86 / 54 / 43 MB | 1483 / 1492 / 1499 | 3.00 / 3.02 / 3.02 s | 47.8 / 46.8 / 49.9 |
| 8K | 0 / 1 / 2 | 166 / 104 / 83 MB | 1458 / 1477 / 1486 | 6.32 / 6.36 / 6.37 s | 57.7 / 57.6 / 57.5 |
| 16K | 0 / 1 / 2 | 326 / 204 / 163 MB | 1408 / 1445 / 1461 | 15.0 / 15.1 / 14.7 s | 53.4 / 55.6 / 56.5 |
| 32K | 0 / 1 / 2 | 646 / 404 / 323 MB | 1308 / 1383 / 1411 | 38.4 / 41.2 / 39.8 s | 46.6 / 51.6 / 52.3 |
| 64K | 0 / 1 / 2 | 1286 / 804 / 643 MB | 1107 (59.9%) / 1257 (64.4%) / 1311 (66.0%) | 111.2 / 123.8 / 119.6 s | 34.3 / 44.0 / 44.2 |

Peak host RSS 15.5-16.4 GB in every run (pinned non-resident experts + mmap). Decode at 1K-4K is noisy (single
128-token run). Replies: identical to mode 0 at 1K and 16K; elsewhere they diverge after 32-256 characters (fp16 V*w vs
stored fp16 K flips a near-tie in greedy decoding) and stay coherent and equivalent in content.
Verdict: at <= 8K the layouts are equivalent; from 16K the smaller cache pays: at 64K mode 2 frees 643 MB (+204
experts) and decodes 29% faster (34.3 -> 44.2 tok/s), mode 1 +28%. TTFT is 4-11% worse at >= 32K because global
prefill attention is 10-17% slower in modes 1/2 and dominates long-prompt TTFT (~50% of the 111 s at 64K). The global
prefill attention kernel itself (re-reads all K/V for every 4 query tokens, ~5 TFLOPS) is the next long-context lever
for every mode.

### Promoted: mode 2 (V only) default + global prefill query tile 32 -> 64 rows

Global prefill attention re-reads all visible K/V once per block, so the query tile (rows = tokens x 8 heads of one
kv head) sets the K/V traffic. Made selectable (32 / 48 / 64 rows; `G4_GPF_ROWS`, `kGlobalPrefillRows`); 64 is the
shared-memory limit (fp16 Q tile 66.5 KB; K=V modes keep only the 128 rotated K columns in smem). The QK^T loop is
fully unrolled for K=V modes (K source per 16-dim step is compile-time: 12% -> 8% gap to mode 0). Folding the rotated-K
rebuild into the tile load (1 thread in 8 doing the sincos) was 38% slower and was reverted.

256-token chunk ending at ctx, one global layer (ms):

| ctx | mode 0, 32 rows | mode 0, 64 rows | mode 2, 32 rows | mode 2, 64 rows |
|---|---|---|---|---|
| 1K | 0.93 | 0.60 | 1.11 | 0.64 |
| 4K | 3.91 | 2.52 | 4.73 | 2.71 |
| 16K | 24.4 | 12.6 | 27.5 | 13.6 |
| 64K | 98.5 | 50.6 | 113.0 | 57.3 |

End to end with the 64-row tile (old 32-row numbers in brackets):

| ctx | mode | TTFT | decode tok/s | global KV | GPU experts |
|---|---|---|---|---|---|
| 8K | 0 | 6.02 s (6.32) | 57.8 | 166 MB | 1458 |
| 8K | 2 | 5.99 s (6.37) | 59.4 | 83 MB | 1486 |
| 32K | 0 | 30.7 s (38.4) | 46.3 | 646 MB | 1308 |
| 32K | 2 | 30.8 s (39.8) | 50.2 | 323 MB | 1411 |
| 64K | 0 | 78.9 s (111.2) | 35.0 | 1286 MB | 1107 |
| 64K | 2 | 80.9 s (119.6) | 43.9 | 643 MB | 1311 |

Chat-length server A/B, alternating, 3 reps median (old = mode 0 + 32 rows, new = mode 2 + 64 rows), TTFT at 23 / 89 /
284 / 1064 / 2624 tokens: old 154/253/401/932/1980 and 142/239/365/920/1944 ms; new 145/235/372/924/1946 and
140/244/354/890/1889 ms. Default ctx 8192: global KV 160 -> 80 MB, GPU experts 1464 -> 1489. Golden 9.3e-4, zero
routing flips; full regression passed (promoted).

### Shared S between warp pairs in global prefill attention

Global prefill splits the 512-dim output across a warp pair (keeps O in registers), and both warps of the pair used
to compute the full S = Q K^T for their 16 rows: 64 of the 96 mma per warp per 16-key tile, half of it duplicated.
Now each warp computes the partial S over its 256-dim half (half the Q K^T mma and Q ldmatrix), writes it to shared
memory (1 KB per warp), syncs with its partner only (named barrier), and adds the partner's half. fp32 addition
commutes, so both warps hold bitwise-identical S. Mode 0 at 64 rows has no shared memory left for the exchange
(99.8 of 99 KB) and keeps the old path. `G4_GPF_SHARE_S=0` / `set_global_prefill_share_s(false)` disables it.
Accuracy: test_attention errors unchanged in every mode / tile (2.6-4.6e-4 vs double precision).

256-token chunk ending at ctx, one global layer, 64 rows (tools/bench_kv):

| ctx | mode 2 before | mode 2 shared S | mode 0 (no room, unchanged) |
|---|---|---|---|
| 1K | 0.639 ms | 0.534 ms (-16%) | 0.598 |
| 4K | 2.70 | 2.24 (-17%) | 2.51 |
| 16K | 13.6 | 11.7 (-14%) | 12.6 |
| 64K | 57.3 | 49.8 (-13%) | 50.5 |

(At 32 / 48 rows it also helps mode 0: -10..-17%.) Mode 2 is now the fastest layout for prefill too.

End to end (bench_long, mode 2, two runs each in opposite order):

| ctx | TTFT before | TTFT shared S |
|---|---|---|
| 8K | 5.96 s | 6.01 s (noise) |
| 32K | 31.4 / 31.1 s | 30.2 / 29.8 s (-4%) |
| 64K | 81.5 / 82.0 s | 76.9 / 76.5 s (-6%) |

Decode is not affected (different kernel); single 128-token runs at 64K swing 30-45 tok/s in both configurations.
Full regression passed (golden 7.3e-4, zero routing flips; graph == eager; server == CLI; held-out decode mean
74.0 tok/s). Promoted (default on).

### Pipelined global prefill attention (Q in registers, cp.async K/V stages)

With shared S a warp only needs the Q fragments of its 16 rows x its 256-dim half: 64 registers. New kernel
`attn_prefill_global_pipe_kernel` (fp16 cache): Q is staged once, moved into registers, and the 66.5 KB Q tile becomes
STAGES (2-4) cp.async K/V tiles of 16 keys, so loads run under the compute of earlier tiles (the plain kernel loaded,
waited, then computed, with one block per SM). 250-255 registers, no spills. Mode 2: each thread always rebuilds the
same rotated pair (k_norm / inv_freq in registers), and with >= 3 stages the rotated K of tile i+1 is rebuilt while
tile i is computed (one barrier per tile instead of two). `G4_GPF_STAGES` / `set_global_prefill_stages` (default 3, 0
= plain kernel). Accuracy: test_attention errors identical to the plain kernel in every mode / tile / stage count.

256-token chunk ending at ctx, one global layer, 64 rows (ms):

| ctx | mode 0 plain | mode 0 pipelined | mode 1 plain (shared S) | mode 1 pipelined | mode 2 plain (shared S) | mode 2 pipelined |
|---|---|---|---|---|---|---|
| 1K | 0.60 | 0.37 | 0.50 | 0.37 | 0.54 | 0.40 |
| 4K | 2.54 | 1.55 | 2.09 | 1.54 | 2.26 | 1.66 |
| 16K | 12.7 | 6.2 | 12.4 | 6.2 | 12.5 | 6.7 |
| 64K | 53.1 | 24.9 (-53%) | 49.9 | 24.9 (-50%) | 50.2 | 28.2 (-44%) |

~22 TFLOPS (mode 2: ~20) of ~33; 2, 3 and 4 stages measure the same (loads are hidden). Mode 2 stays ~13% behind
mode 1 at 64K: every block rebuilds the rotated K of every key tile (32 blocks per kv head redo the same sincos).

End to end (bench_long, mode 2, alternating order):

| ctx | TTFT plain (shared S) | TTFT pipelined |
|---|---|---|
| 8K | ~6.0 s | 5.64 s |
| 32K | 29.2 / 30.6 s | 25.6 / 26.5 s (-13%) |
| 64K | 75.5 / 75.7 s | 60.7 / 62.3 s (-19%) |

Decode unchanged (different kernel). Full regression passed (golden 7.3e-4, zero routing flips; graph == eager;
server == CLI; held-out decode mean 72.5 tok/s). Promoted (3 stages default).

## Nsight Compute profile of prefill + kernel optimizations (q4 GEMM v2, pipelined local attention)

Nsight Compute 2026.2.1 (`~/tools/nsight-compute`; 2024.1 from Ubuntu does not know GB206). GPU performance counters
had to be opened to non-admin users (Windows: NVIDIA Control Panel > Developer > Manage GPU Performance Counters, or
`RmProfilingAdminOnly = 0`).

Where a 32K prefill goes (G4_PROFILE stage events, 26.2 s TTFT): attention stage 42% (q/k/v/o GEMMs + local attention
~6 s, global attention ~4.4 s), expert waves 40%, dense MLP 9%, waiting for CPU experts 6%, routing 4%. Kernel time of a
3.4K-token prefill (every kernel timed by Nsight): **the q4 GEMM (`gemm_q4s`) is 80%** (expert gate|up 28%, q/k/v 17%,
expert down 14%, dense MLP 12%, o-proj 10%), local attention 7%, small kernels (norms / rope / combine / routing) 4%,
global attention 3% (grows with context), expert scatter / activation 3%, router GEMM 2%.

Global prefill attention at 64K (pipelined, mode 2): tensor pipe 68% busy while active, top stall "math pipe throttle"
(4.0 of 8.5 cycles per instruction), L2 hit 93.5% / DRAM 3% (memory is not the limit), SM active 82% of elapsed (64
blocks on 26 SMs = 2.46 waves). Modes 0/1/2 measure 34.1 / 34.5 / 36.8 ms under the profiler: mode 2's extra cost is
issue slots for the rotated-K rebuild (23.4% vs 19.6% issue-busy).

### q4 GEMM v2 (`engine/kernels/cuda/gemm_q4s.cu`, default; `G4_GEMM_Q4=1` = v1)

v1 profile (attention q, M = 256): tensor pipe 50%, stalls: shared-memory queue (MIO throttle 5.9), global loads (long
scoreboard 3.8), math throttle 3.4, barrier 2.3 -- load, wait, then compute; int4 -> fp16 through float conversions
and a shared-memory round trip; every N-block re-converts A; a 16-token expert task pays for 64 rows.
v2: 64 x 128 tile, 4 warps side by side along N (each all 64 rows x 32 columns, so padded m16 tiles of a short expert
task are skipped), cp.async 2-stage ring of fp32 A rows (gathered, zero-filled), raw Q4_0 bytes (48-byte row stride:
conflict-free 16-bit fragment loads) and block scales; weight fragments decoded in registers straight from the raw
bytes (PRMT + LOP3 magic-number trick -> exact fp16 integers q - 8); per-32-block fp32 scaling as before, so **outputs
are bitwise identical to v1** (test_gemm: same errors vs double precision for every shape, plain and grouped).
Profile after: tensor pipe 70% busy (=> ~25 TFLOPS is the fp16 x fp16 -> fp32 peak here), load / barrier / MIO stalls
gone. 3 stages measured slower (75 KB of shared memory: one block per SM).

| shape (tools/bench_gemm) | v1 | v2 |
|---|---|---|
| attn q local, 256 tok (N 4096, K 2816) | 466 us | 396 us |
| attn q global, 256 tok (8192 x 2816) | 908 | 661 (-27%) |
| attn o global, 256 tok (2816 x 8192) | 957 | 754 |
| dense gate/up, 1024 tok (2112 x 2816) | 950 | 777 |
| dense down, 1024 tok (2816 x 2112) | 940 | 692 (-26%) |
| expert gate/up, 40 tasks x 64 tok | 1748 | 1186 (-32%) |
| expert gate/up, 40 x 16 tok | 1023 | 550 (-46%) |
| expert gate/up, 40 x 4 tok | 952 | 536 (-44%) |
| expert down, 40 x 16 tok | 497 | 257 (-48%) |

### Pipelined local prefill attention (default; `G4_LPF=0` = plain kernel)

Same structure as the global one (Q fragments in registers, cp.async K/V ring, ring slot resolved per key). With
32-key tiles and 64 query rows it performs exactly the plain kernel's arithmetic (same key tiles, same online-softmax
steps, same mma order): **bitwise-identical** (test_attention asserts it). One local layer, 256 tokens, full window:
plain 546 us, pipelined 362-367 us (-33%). 16-key tiles are faster (300 us, `G4_LPF_BK=16`) and as accurate vs double
precision, but round P at other running maxima, which flipped 2 near-tie routing decisions of the golden prompt
(error 2.8e-2) -- kept opt-in. 32-row tiles are slower (the K/V ring needs the same shared memory, so half the warps).

### End to end (GEMM v2 + pipelined local attention; same session, fresh server per run)

| ctx | TTFT old kernels | TTFT new | attention stage | dense MLP stage | expert waves stage |
|---|---|---|---|---|---|
| 1K | 820 ms | 701 ms (-15%) | 0.24 -> 0.19 s | 0.09 -> 0.07 s | 0.41 -> 0.36 s |
| 4K | 3292 ms | 2827 ms (-14%) | 1.11 -> 0.90 s | 0.36 -> 0.29 s | 1.52 -> 1.33 s |
| 32K | 31.3 s | 27.3 s (-13%) | 14.3 -> 12.5 s | 2.91 -> 2.32 s | 11.7 -> 10.0 s |

(This session ran ~15% slower overall than earlier ones -- the 32K TTFT with the old kernels measured 26.2 s in the
morning -- so compare within the table.) Full regression passed with the golden **bit-identical** to the promoted
build (7.331e-4, zero routing flips); graph == eager, server == CLI, held-out decode mean 75.1 tok/s; CLI TTFT sweep
262 / 487 / 934 / 1880 ms at 89 / 284 / 1064 / 2624 tokens (was 477 / 598 / 1049 / 2065). Promoted.

### Tiled fp32 router GEMM -- tried, opt-in (`G4_GEMM_F32_TILED=1`)

The 4-token router GEMM re-reads the 1.44 MB router matrix from L2 per 4 tokens (~0.45 ms per layer per 1024 tokens).
A 32-token tiled SGEMM with Kahan-compensated K tiles is ~6x faster and more accurate (8.6e-8 vs 1.1e-7 vs double
precision), but the golden prompt has expert-score near-ties so close that any change of the router's fp32 rounding
flips them (4 flips vs the numpy reference; an uncompensated version: 0 flips but a different error). It saved only
~12% of the routing stage (~1% of TTFT), so the established kernel stays the default.

## Blackwell block-scaled / low-precision GEMM backends (research)

### Tensor-core peaks on this GPU (tools/probe/mma_peak.cu, mma.sync, dense TFLOPS)

| instruction | TFLOPS | vs current |
|---|---|---|
| f16 x f16 -> f32 m16n8k16 (all current GEMMs / attention) | 26.8 | 1x |
| f16 x f16 -> f16 | 53.5 | 2x |
| e4m3 x e4m3 -> f32 m16n8k32, plain `kind::f8f6f4` | 53.5 | 2x |
| MXFP8 block-scaled `kind::mxf8f6f4` (ue8m0 / 32) | 106.4 | 4x |
| MXFP4 `kind::mxf4` (ue8m0 / 32), m16n8k64 | 213.8 | 8x |
| NVFP4 `kind::mxf4nvf4` (ue4m3 / 16), m16n8k64 | 212.8 | 8x |
| s8 x s8 -> s32 m16n8k32 | 107.0 | 4x |

Plain FP8 is only 2x; the same e4m3 math through the block-scaled instruction is 4x. q4 GEMM v2 runs at ~18 of the
26.8 TF f16 ceiling.

### Accuracy (tools/bench_gemm/emu_formats.cpp: exact emulation; GPU kernels agree where both exist)

GEMM output error vs double precision with the unrounded activations and exact Q4_0 weights; N 1024, K 2816, 96 rows
of **real hidden states** of a 401-token prompt (all layers, RMS-normalised) -- synthetic activation-like rows give
the same picture:

| activations | weights | error | instruction / speed |
|---|---|---|---|
| fp16 (current) | exact Q4 | 2.1e-4 | f16, 26.8 TF |
| int8 per 32 | exact Q4 | 9.2e-3 | s8, 4x peak |
| **int8 x2** (hi + residual byte, ~15 bits) | exact Q4 | **3.9e-5** | 2 x s8 |
| MXFP8 | exact Q4 | 3.7e-2 | mxf8f6f4, 4x |
| MXFP8 x2 | exact Q4 | 1.7e-3 | 2 x mxf8f6f4 |
| MXFP8 | MXFP8 (requantized) | 4.8e-2 | mxf8f6f4, 4x, no per-block epilogue |
| MXFP8 | MXFP4 (requantized) | 1.2e-1 | mxf8f6f4 e4m3 x e2m1 |
| fp16 | NVFP4 (requantized) | 1.0e-1 | (weight requantization alone) |
| NVFP4 | NVFP4 | 1.3e-1 | mxf4nvf4, 8x |
| MXFP4 | MXFP4 | 1.8e-1 | mxf4, 8x |

- The Q4_0 weights cannot use the hardware block scales exactly: their scales are f16, not powers of two (ue8m0) or
  ue4m3, so exact weights need a per-32-block fp32 epilogue on every path (one k32 mma = one Q4_0 block).
- Requantizing Q4_0 (16 uniform levels x f16 scale) to FP4 (e2m1: 8 non-uniform magnitudes) costs ~10% per GEMM on its
  own; FP8 activations cost 3.7e-2 (e4m3 has 3 mantissa bits). For comparison the opt-in FP8 KV cache (~3e-2 end to
  end) already made greedy replies diverge. FP8 / FP4 are not usable for this Q4_0 QAT checkpoint without large
  accuracy loss (an NVFP4-trained checkpoint would be a different story).
- int8 x2 is the one low-precision path that is both faster and **more accurate than the current fp16 path** (5x).

### INT8 GEMM kernels (`engine/kernels/cuda/gemm_lowp.{h,cu}`, research, not used by the model yet)

Same task / gather interface as gemm_q4s. Activations quantized once per GEMM input (float4 per thread, absmax per
32-block, ~300 GB/s); Q4_0 nibbles -> exact s8 (q - 8) in registers (XOR + sign extension, 5 ops per 8 weights);
s8 x s8 -> s32 m16n8k32 (one mma per Q4_0 block); x2: hi mma, x254, residual mma; fp32 epilogue per block
(int -> float, activation scale x weight scale). 2-stage cp.async ring, 64 x 128 tile, 208 registers, no spills.

tools/bench_gemm/bench_lowp (time; error vs double with unrounded activations):

| shape | fp16 v2 | int8 | int8 x2 |
|---|---|---|---|
| attn Q N8192 K2816, M=4 | 115 us | 105 us | 110 us |
| attn Q, M=64 | 232 us | 123 | 172 (-26%) |
| attn Q, M=1024 | 2595 us (18.2 TF) | 1414 (33.4 TF) | 2013 (23.5 TF, -22%) |
| attn O N2816 K8192, M=1024 | 2613 | 1436 | 2055 (-21%) |
| dense gate N2112 K2816, M=1024 | 776 | 415 | 565 (-27%) |
| dense down N2816 K2112, M=1024 | 693 | 378 | 541 (-22%) |
| expert gate/up, 40 x 64 tok | 1184 | 692 | 908 (-23%) |
| expert gate/up, 40 x 4 tok | 543 | 508 | 558 (+3%) |
| expert down, 40 x 64 tok | 589 | 333 | 456 (-23%) |
| error | 2.1e-4 | 8.3e-3 | 3.2e-5 |

(+ activation quantization: 27 us for 1024 x 2816, 125 us for 1024 x 8192.) Profile (int8 x2, M = 1024): tensor pipe
44%, issue 48% busy, ~17 instructions per IMMA: the per-block epilogue is the limit, as predicted. Short expert tasks
(4 tokens) are weight-streaming-bound and only at parity so far.

### int8 x2 as the prefill GEMM backend (`G4_PREFILL_GEMM=int8x2|fp16|int8`, `ModelOptions::prefill_gemm`)

Layer-major prefill: q/k/v share one quantized input, gate/up share one, o / down quantize their own; the expert
inputs of a super-chunk are quantized once per layer and gathered by every wave, each wave's down input is quantized
per wave. Scratch for the quantized activations (~12 MB) is allocated before the expert cache is sized.

Golden (exact experts): fp16 7.33e-4 / int8x2 8.27e-4, both zero routing flips (fast CPU experts: 10 -> 5 flips,
matching-routing error 1.6e-2 -> 9.6e-3); single int8: 2.7e-1 with 59 flips (unusable, as the emulation predicted).

End to end (fresh g4-server per run, alternating, 64 greedy tokens):

| ctx | TTFT fp16 | TTFT int8x2 | dense MLP stage | attention stage | expert waves stage |
|---|---|---|---|---|---|
| 1K | 720 ms | 701 ms | 0.07 -> 0.06 s | 0.20 -> 0.16 s | 0.37 -> 0.36 s |
| 4K | 3004 / 2905 ms | 2728 / 2553 ms (-11%) | 0.29 -> 0.23 s | 0.90 -> 0.76 s | 1.46 / 1.39 -> 1.34 / 1.25 s |
| 32K | 28.7 / 27.9 s | 26.1 / 26.4 s (-7%) | 2.33 -> 1.82 s (-22%) | 12.5 -> 11.4 s | 11.0 / 10.4 -> 10.2 s |

Replies (64 greedy tokens) vs fp16: identical at 1K; at 4K / 32K identical for 181 / 350 characters, then reworded
with the same content (rounding differs -- the GEMMs are more accurate, not less). Expert waves gain least: their
tasks are short (weight-streaming-bound, int8x2 at parity there) and they wait for PCIe streaming.

Promoted (default int8x2; `G4_PREFILL_GEMM=fp16` restores the fp16 path). Full regression passed: golden 8.27e-4 with
zero routing flips, graph == eager, server == CLI, held-out decode mean 76.2 tok/s, CLI TTFT sweep 425 / 589 / 929 /
1743 ms at 89 / 284 / 1064 / 2624 tokens; GPU experts 1489 -> 1485 (12 MB scratch).

Also this round (decode): the resident-expert GEMVs (moe_gpu) now take 4 rows per warp (q4s_rows_dot: all loads of 4
rows issued before computing, prologue amortised over 32 rows per block): 121 -> 103 us per layer, bitwise-identical
(hidden-state dumps compared byte for byte); `G4_MOE_ROWS=1` = old. The same change made the persistent fused GEMVs
(QKV / O / dense) 3-13% slower -- they already run at 200-275 GB/s -- so it stays opt-in there (`G4_GEMV_ROWS=4`).

## Expert waves: larger super-chunks, compact CPU transfers — promoted

Profile (`G4_PROFILE=2`: events between every expert-wave kernel + task statistics), 32K prompt, 1024-token
super-chunks, int8x2 GEMMs: expert-wave stage 9.6 s of 25.4 s TTFT = PCIe wait 3.3 s + GEMMs on streamed experts
3.1 s (overlapping their copies) + GEMMs on resident experts 2.2 s + scatter / gelu / quantize 0.9 s. Per layer and
super-chunk ~44 non-resident experts were streamed (148 MB; 142 GB for the whole prompt = the copy engine saturated at
~15 GB/s, hardware limit 16 GB/s for 3.35 MB chunks) while the CPU read ~13 more from RAM; both share the
single-channel DDR5. So the stage is bound by host memory / PCIe, not by the GEMMs: the lever is reading each
non-resident expert fewer times, i.e. more tokens per super-chunk.

Changes (bitwise-identical at equal super-chunk size: old vs new binary, deterministic config `--staging 0
--gpu-experts 1300`, identical replies at 1024 and 2048):
- row-wise stages (router / expert-input norms, router GEMM, dense MLP) run in 1024-token sub-chunks, so only the
  residual, the dense output, the GPU expert sum and the quantized expert inputs (~40 KB / token) scale with the
  super-chunk; the fp32 expert inputs live only transiently (int8 backends)
- CPU experts exchange only the rows of tokens routed to them: their inputs are recomputed from the residual by a
  gathered rmsnorm on a high-priority stream (does not queue behind the dense MLP) and copied in 256-row blocks;
  their results are added into the GPU expert sum (gmoe + cmoe == cmoe + gmoe bitwise). Before, every layer copied
  S x 11 KB to the host and back (~1.2 s of serialized copies at 32K) and the CPU quantized all S rows.
- an expert with more pairs than a wave (possible once a super-chunk exceeds 2048 tokens) is split across waves (a
  streamed one is copied into each wave's staging half); kMaxPrefillSuper 2048 -> 8192, kMaxWaves 64 -> 128

TTFT (fresh g4-server per run, two rounds):

| ctx | before (1024, old buffers) | 1024 new | 2048 | **4096 (default)** | 8192 |
|---|---|---|---|---|---|
| 4K | 2.67 s | 2.43-2.52 s | 2.02-2.11 s | **1.88-1.90 s (-29%)** | 1.88-1.90 s |
| 8K | 5.21-5.27 s | 4.98-4.99 s | 4.26-4.34 s | **3.99-4.01 s (-24%)** | 3.82-3.83 s |
| 32K | 25.4-25.5 s | 24.1-25.3 s | 21.5-21.7 s | **20.3-20.4 s (-20%)** | 19.7 s |
| GPU experts (8K ctx) | 1482 | 1492 | 1480 | 1455 | 1405 |

32K stage breakdown 1024 -> 4096: expert waves 9.7 -> 6.2 s (PCIe wait 3.3 -> 0.7 s), CPU experts 8.8 -> 2.6 s,
wait for CPU + combine 1.3 -> 0.3 s, routing 1.2 -> 0.6 s; streamed experts per 1024 tokens 44 -> 13. The wave stage
is now GEMM-bound (5.2 of 6.1 s: GEMMs + scatter), the next target together with global attention (11.4 s).

Held-out decode (CLI, 8 prompts x 128 tokens, two rounds): 2048 71.2 / 70.3, 4096 75.2 / 74.8, 8192 64.3 / 74.3
tok/s (1483 / 1458 / 1408 GPU experts; noise dominates). 4096 is the default: no measurable decode cost, most of the
TTFT gain; `--prefill-super 8192` gives another 3-4% on prompts > 4K tokens for 50 fewer resident experts.
Long-context decode, same binary, 1024 / 2048 / 4096 alternating: 4K 54-60 / 53-54 / 51-59, 8K 65-66 / 64-65 / 61-64
tok/s (single 128-token runs: noise). At 16K the pre-change binary and the new one in the same session: TTFT 12.17 ->
8.75 s, decode 26-31 vs 52-55 tok/s (the low decode readings are session noise, not this change).

Regression (release build, default 4096): unit tests pass, golden 6.73e-4 with zero routing flips (fast CPU experts
8 flips), graph == eager, server == CLI with the prefix cache, CLI TTFT 557 / 837 / 1335 ms at 284 / 1064 / 2624
tokens (was 589 / 929 / 1743).

## Decode bottleneck study (tools/profile_decode) — 2026-12-01

Prefill work frozen; checkpoint, fp16 KV cache and non-speculative greedy decode unchanged; no expert skipping, no new
lossy quantization. Every engine change below is bitwise identical (golden 6.732e-4 before and after, graph == eager).

### Method: tools/profile_decode (sampled, critical-path accounting)

Every 8th decode token runs a second copy of the decode graph with a GPU timestamp kernel (`%globaltimer` into mapped
host memory) between all stages of all layers; the other 7 run the production graph, so one process gives
uninstrumented timings (mean / median / P95 / P99 inter-token latency, CPU expert phases from per-token deltas) and the
stage breakdown. The host records when it sees each router publish, its CPU expert compute and when it raises the
flag. GPU and host clocks are aligned from the handoffs in both directions (round trip >= 1.7-3.8 us, drift < 7 us
over 512 tokens). Each layer's post-router segment (GPU: dense MLP + resident experts, then wait; CPU: see publish ->
experts -> raise flag) is attributed to the side that ended it, so the critical path sums exactly to the measured
period and the other side's work is listed as hidden. Marker cost: 0.67 us per interval (measured on an empty
interval, subtracted); total instrumentation overhead measured in-process 0.18-0.30 ms on marked tokens only.
`--continuation FILE` teacher-forces a recorded token sequence so configurations process identical tokens;
`--record` / `--trace` record a continuation and the routing trace. tools/sim_expert_cache.py replays traces offline.

### Finding 1: host memory oversubscription (the dominant decode variance) — fixed

CPU experts ran at 11-23 GB/s (128-288 us per expert) and inter-token latency had P95 = 2x median. Windows counters
during decode: the WSL VM's private memory grew to 24.8 GB on a 23.7 GB machine, its resident set swung 15.6 -> 1.4 ->
12.5 GB, available memory 0.02 GB, 100K-900K page faults/s: Windows was paging out the VM, including the pinned
experts the CPU reads every token. Inside the guest, 5.9 GB of experts.bin stayed in the page cache after loading
(mincore) although every expert is either on the GPU or pinned: experts.bin is mapped with MADV_HUGEPAGE and expert
chunks (3.35 MB) are not 2 MB-aligned, so the per-expert POSIX_FADV_DONTNEED could not drop the huge pages straddling
two experts. Fix: release in maximal contiguous runs (`Weights::release_experts`): 0 MB cached after load, guest
footprint 15.1 -> 9.1 GB.

| same session, 512 tokens | before | after |
|---|---|---|
| mean inter-token | 17.18 ms (58.2 tok/s) | 13.63 ms (73.4 tok/s) |
| median / P95 / P99 | 14.9 / 31.8 / 43.6 ms | 13.1 / 16.8 / 20.7 ms |
| CPU expert | 204 us (16.4 GB/s) | 120 us (27.9 GB/s) |

Windows still reported some pressure (available < 1 GB at times): the VM returns freed memory only gradually
(`autoMemoryReclaim=gradual`). Applied (user-approved): `.wslconfig memory=18GB -> 14GB` (backup `.wslconfig.bak-18GB`).
With the cap, during decode Windows keeps 1.6-2.5 GB available (was down to 0.02), the VM's resident set stays at
12-14 GB (no collapse), the compression store < 1.6 GB, page faults tens of thousands/s instead of 100K-900K. The
engine fits: 64K prompt peak RSS 12.9 GB, swap 86 MB, 32K / 64K TTFT 20.2 / 52.0 s (unchanged). Decode, fixed
continuation, 3 runs: 12.88 / 14.31 / 14.22 ms mean (best 77.7 tok/s, median 12.35 ms); runs 2-3 differ only in CPU
expert time (119 vs 145-148 us) with healthy memory counters, so the remaining variance points at CPU clock / thermal
state under sustained load (all-core clock 2.4-4.8 GHz in bench_cpu_expert), not paging.

### Finding 2: CPU expert bandwidth (tools/bench_moe/bench_cpu_expert, decode path, 857 MB of real experts)

| variable | result |
|---|---|
| memory type (12 threads) | cudaHostAlloc 31-36 GB/s; THP anonymous 32; THP + cudaHostRegister 33-36; 4 KB anonymous 30 (no clear THP win) |
| threads | 8-20: 30-37 GB/s; 24 (= all vCPUs): stalls (mean 594 us/expert) |
| affinity (none / spread / packed) | 35.8 / 36.5 / 37.8 GB/s (noise); WSL exposes 12 identical 2-thread vCPU cores, real P/E placement is Windows' |
| clocks | every vCPU reaches 4.9-5.1 GHz single-threaded; all-core under the pool 2.4-4.8 (mean ~4.1) GHz |
| software prefetch (`G4_CPU_PREFETCH`, 1-8 rows) | +0-6% hostalloc, -2..-10% THP: noise, not adopted (opt-in) |
| concurrent PCIe upload (~15 GB/s) | -17..-22% (32 -> 25 GB/s): single-channel DDR5 contention |
| experts per call k = 1 / 2 / 4 | 96-104 / 91-96 / 88-92 us per expert (~8 us fixed cost per call) |

In isolation the kernel reads at 32-38 GB/s, the DRAM limit (cpubw 38.7). In decode it gets 24-28 GB/s: PCIe uploads
(-20% while copying), residual host memory pressure and the spinning handoff thread. Decode CPU experts are RAM-bound;
only fewer bytes or less overlap help.

### Finding 3: graph launch latency with the adaptive cache (161 -> 402 us) — fixed

The adaptive cache changes the slot map every token, and `ExpertCache::sync_device_map` copied it with
cudaMemcpyAsync on the compute stream right before the graph launch — behind the previous token's 6.7 MB expert upload
on the single copy engine, so the graph's first kernel waited for the upload. Now a kernel reads the map from mapped
pinned memory (`copy_mapped_ints`; `G4_MAP_SYNC=copy` = old). Same session, fixed continuation, 2 rounds: launch ->
first kernel 446 / 464 -> 128 / 138 us; mean 13.90 / 13.78 -> 13.70 / 13.49 ms. The remaining ~130 us launch +
~200 us host work between tokens could be hidden by launching the next token's graph ahead (not done yet).

### Finding 4: adaptive cache policies (end to end, fixed 517-token continuation, uninstrumented)

| policy | CPU experts / layer | uploads / token | mean ms (r1 / r2) | median ms (r1 / r2) |
|---|---|---|---|---|
| off | 2.300 | 0 | 18.96* / 15.74 | 16.88* / 15.29 |
| 1 upload / token | 1.455 | 1 | 15.29* / 13.38 | 13.56* / 12.92 |
| 2 / token (default) | 1.405 | 2 | 15.91* / 13.70 | 13.60* / 13.14 |
| 2 / token, burst 8 | 1.405 | 2 | 13.11 / 13.42 | 12.61 / 12.95 |
| 2 / token, CPU-idle-only copies | 1.405 | 2 | 13.30 / 13.53 | 12.78 / 13.03 |
| 4 / token, CPU-idle-only copies | 1.388 | 4 | 13.39 / 13.39 | 12.94 / 12.92 |
| 2 / token, cost-aware margin 0.5 / 1.0 | 1.405 / 1.403 | 2 | 13.63 / 13.33, 13.78 / 13.31 | 13.06 / 12.84, 13.19 / 12.77 |

(*round 1's first three runs hit a memory-pressure episode: CPU 161-178 us per expert.) The cache is worth ~2.0-2.4 ms
per token; 1 upload/token matches 2 in latency (3.6% more CPU experts, half the RAM traffic); burst and margin never
engage (LFU always finds 2 candidates far hotter than the coldest slot: identical uploads and CPU counts); CPU-idle
copies are within noise. New knobs stay opt-in (`ModelOptions::adaptive_burst / adaptive_margin / adaptive_idle`).

### Finding 5: future-aware cache oracle (tools/sim_expert_cache.py, recorded 517-token trace, 1458 slots, 256 dynamic)

Constraints as in the engine: D dynamic slots, U uploads per token, publication 2 tokens after the decision. Latency
model per layer: max(GPU dense + 13.5 us x resident experts, 19 us + 112 us x CPU experts); +20 us per upload of RAM
contention. The simulator reproduces the engine: CPU experts per layer static 2.297 (engine 2.300), LFU U1 1.457
(1.455), U2 1.406 (1.405), U4 1.389 (1.388); predicted gain of the cache -2.22 ms (measured -2.0..-2.2).

| policy | CPU experts / layer | uploads / token | post-router us / token |
|---|---|---|---|
| static | 2.297 | 0 | 8883 |
| LFU U2 (engine; decay 0.7-0.99 and margins: 1.397-1.495, 0.95 is optimal) | 1.406 | 2 | 6659 |
| Belady demand (next use) U2 | 1.255 | 2 | 6346 |
| window oracle, demand only, U2, H 32 tokens | 1.146 | 2 | 6154 |
| window oracle with prefetch U1 / U2 / U4, H 32 | 1.289 / 1.092 / 1.008 | 1 / 2 / 4 | 6430 / 6058 / 5930 |
| unlimited bandwidth (capacity bound) | 0.010 | 38 | 4800 |

"Soonest next use" (Belady) prefetching is wrong under a bandwidth limit (1.79 at U2): the oracle must value uses within
a horizon. Perfect future knowledge is worth ~0.5-0.6 ms per token at today's bandwidth (mostly admission/eviction,
not prefetch); capacity is not the limit (256 slots hold nearly the whole working set given enough uploads). LFU tuning
cannot close the gap; a predictive signal (e.g. cross-layer routing correlation) would be needed.

### Finding 6: decode GEMV launch tuning (tools/bench_kernels/tune_gemv, tune_moe; weights streamed from DRAM)

`gemv_q4s_fused` and `moe_gpu` now take a per-shape launch configuration (warps per block, rows per warp step, blocks
per SM). Every configuration computes each row with the same lane-to-block order and warp reduction, and the RMSNorm
from the same 256 partial sums, so all 252 + 81 tested configurations are bitwise identical to the default (checked).
The old bench_kernels numbers were L2-resident (one 13 MB matrix repeated); the tuners rotate >= 192 MB of copies.

| shape | default (8 warps, 1 row, 8 blocks/SM) | tuned | config |
|---|---|---|---|
| QKV local 8192 x 2816 + norm | 50.5 us (257 GB/s) | 43.2 us (301 GB/s) | 32 warps, 2 rows, 1 block/SM |
| QKV global 9216 x 2816 + norm | 55.4 us | 50.5 us | same |
| O local 2816 x 4096 | 28.6 us | 26.1 us | 16 warps, 1 row, 2 blocks/SM |
| O global 2816 x 8192 | 68.7 us (189 GB/s) | 43.6 us (298 GB/s) | same (the 33 KB input staging no longer runs in 3 waves) |
| dense down 2816 x 2112 | 25.6 us | 20.6 us isolated, no gain in decode (18.8 -> 19.4) | kept default |
| resident experts (6.6 per call) | 91.0 us (242 GB/s) | 87.6 us (252 GB/s) | gate/up 16 warps x 4 rows, down 8 x 4 |

In decode (marked tokens): QKV local 52.4 -> 45.5 us, O global 67.0 -> 44.3 us, O local 26.4 -> 24.5 us, experts
89 -> 86 us. `G4_GEMV_TUNED=0` / `G4_MOE_TUNED=0` = old launches. The resident-expert kernels are limited by their
per-expert grid (blocks of non-resident experts exit) and the gap between gate/up and down, not by launch shape.

### Result (same session, fixed continuation, 3 rounds alternating; old = copy-engine map sync + untuned launches)

| | old | new |
|---|---|---|
| mean inter-token (r1 / r2 / r3) | 13.60 / 14.29 / 14.13 ms | 13.17 / 12.87 / 13.37 ms (-6.2%; 71.4 -> 76.1 tok/s) |
| median | 13.07 / 13.74 / 13.54 ms | 12.71 / 12.42 / 12.86 ms (-5.9%) |
| P95 | 16.94 / 18.46 / 18.10 ms | 16.99 / 16.38 / 17.09 ms |

On top of the page-cache fix (17.2 -> 13.6 ms mean in its own A/B). Regression (release build): unit tests pass,
golden bitwise identical (6.732e-4, zero routing flips), graph == eager, server == CLI (prefix cache ok), held-out
decode mean **79.1 tok/s** (72.2-82.8 per prompt; was 76.2), CLI TTFT 347 / 549 / 785 / 1324 ms at 89 / 284 / 1064 /
2624 tokens.

### Updated critical path per token (new defaults, 64 marked tokens, period 13.88 ms; CPU experts 135 us each in this run)

| component | us / token | share | hidden (us) |
|---|---|---|---|
| CPU experts (16 of 30 layers CPU-critical) | 4958 | 35.7% | 636 |
| LM head (q6 GEMV 290 GB/s + softcap/argmax) | 2066 | 14.9% | |
| QKV projections (local 1138 + global 262) | 1400 | 10.1% | |
| GPU experts / dense MLP on GPU-critical layers | 1359 / 729 | 15.0% | 1258 / 855 |
| O projections (local 613 + global 222) | 835 | 6.0% | |
| attention (local 489 + global 225) | 714 | 5.1% | |
| router GEMV + top-k + publish | 516 | 3.7% | |
| norms / rope / combine / embedding | 449 | 3.2% | |
| handoffs (GPU -> CPU 168, CPU -> GPU 39, wait fixed 69) | 276 | 2.0% | |
| launch -> first kernel / host between tokens / final | 118 / 247 / 7 | 2.7% | |
| instrumentation markers | 192 | 1.4% | |

GPU busy 10.15 ms (73% of the period, was 10.53); GPU idle: waiting for CPU experts 3.0 ms, launch + between tokens
0.37 ms, wait-kernel fixed cost 0.13 ms. Remaining levers, by size: CPU expert bytes (cache policy: oracle headroom
~0.5 ms; RAM contention), LM head (290 of ~350 GB/s), launch-ahead of the next token's graph (~0.3 ms), router GEMV
(1.4 MB fp32 at 82-94 GB/s, ~0.35 ms; must stay fp32-exact), resident-expert kernel structure.

## Phase-aware VRAM arena + exact progressive LM head — 2026-12-01 (third campaign)

References kept: `~/build/ref-79tok` (79.1 tok/s), `~/build/ref-87tok` + `~/ref/gemma4-engine-87tok-src.tgz` (this one).

### P0: phase-aware VRAM arena (promoted; `G4_ARENA=0` = separate allocations)

The prefill-only buffers (attention sub-chunk, super-chunk, waves, CPU exchange, int8 scratch: 267 MB) are fixed
carve-outs of 84 extra slots at the end of the expert pool (bump allocator, offsets resolved after the pool exists;
same total VRAM). During decode those slots and the 24 staging slots are 108 extra adaptive expert slots. Before
every prefill: all uploads are published (adapt_apply(true)), the flex slots' experts are unassigned from the slot map
and the policy (AdaptiveExpertPolicy::disable_slots), the device map is synced on the compute stream, then the
prefill overwrites the region; after the prefill (stream synchronised) the slots are re-enabled empty and the
adaptive policy fills them by uploads (free slots first), with `arena_fill_bonus` (default 2) extra uploads per
token while some are empty. Decode-graph addresses never change (the graph only sees the pool base and the slot map);
only non-static experts (all with pinned host copies) ever enter flex slots: no new host memory. No prefill code relied
on zero-initialised buffers (all are written before being read).

Same session, same binary (env switches), 2 rounds in opposite order:

| workload | arena off | arena on | arena on + fill bonus 2 (default) |
|---|---|---|---|
| held-out chat 8 x 128 tokens (CLI) | 77.4 / 78.8 tok/s | 80.6 / 80.5 | 78.8 / 82.2 |
| held-out 8 x 384 | 75.4 / 81.0 | 81.2 / 83.0 | 81.5 / 83.6 |
| 3 prompts x 1024 | 74.1 / 77.9 | 75.3 / 80.7 | 76.1 / 80.9 |
| server, 3 conversations x 4 turns (prefix cache; arena emptied every turn) | 73.7 / 79.5 | 74.8 / 80.3 | 79.4 / 82.2 |
| fixed 512-token continuation, mean inter-token | 12.92 / 12.92 ms | 12.95 / 12.23 | 12.96 / 12.37 |
| CPU experts / layer (held-out 128 / 384 / 1024) | 1.554 / 1.466 / 1.640 | 1.400 / 1.270 / 1.400 | 1.288 / 1.232 / 1.350 |

Fill dynamics (continuation, CPU experts / layer by decode token): off 1.84 / 1.18 / 1.23 / 1.44 for tokens 0-63 /
64-127 / 128-255 / 256+, on 1.76 / 1.03 / 1.01 / 1.19, bonus 2 1.58 / 0.95 / 1.01 / 1.19. Uploads 2.00 -> 2.09 per
token. TTFT unchanged within the noise of cold CLI runs. Golden 7.4e-4 / 0 flips (GPU expert count 1457 -> 1461).

### P0: exact progressive greedy LM head (promoted; `G4_LMHEAD=prog|full|orig`)

Layout (lossless, in place at load): the q6 `ql` region holds n = q >> 2 (4 bits), the `qh` region q & 3 (2 bits),
same element positions and bytes (`repack_q6_ql`). Embedding lookup, full head and exact recomputation rebuild
q = 4n + (q & 3) and run the original per-group expression, so logits are bitwise identical to the original layout.
Head: (1) coarse pass over all rows reading only the n plane + scales (1606 of 2310 bytes per row): n as bytes from the
nibbles with two masks, x quantised per 16 as int8 x2 (x ~ sx (h + l/254)), 8 dp4a per 16 weights; per row an
interval = approx +- (sum|s|(1.5 sum|x| + 1.89 sx) + 2^-12 x 32 sum|s||x| fp32 rounding allowance); (2) rows whose
softcapped upper bound + 2e-5 is below the largest softcapped lower bound - 2e-5 are dropped (the margin covers tanhf's
2-ulp error and the /cap, *cap roundings, so no dropped row could reach or tie the maximum after softcap), the rest
are compacted on the GPU; (3) survivors are recomputed with exactly the original arithmetic and the original argmax key
(ties -> lowest row). Full head kept for sampling: `Model::set_need_logits` (the session sets it for temperature > 0)
switches the head and re-captures the decode graphs; `step(logits_out)` forces it.

First version (2-bit planes, element-wise extraction) read 30% fewer bytes but was not faster (2188 vs 2097 us):
Nsight showed every LM-head kernel issue-bound (213-306M warp instructions, 50-60% issue), not bandwidth-bound. The
dp4a coarse pass fixed it.

tools/lmhead_exp/lmhead_check (4608 recorded decode hidden states, 12 conversations incl. 4.6-6.3K-token prompts):

| | result |
|---|---|
| split layout, full head: logits vs original | bitwise identical 4608 / 4608 |
| progressive argmax vs original / vs engine's recorded greedy tokens | 4608 / 4608, 4608 / 4608 |
| survivors (rows recomputed of 262144) | median 33, mean 3994, P95 20746, P99 79068, max 214055 |
| time per token: original full / split full / progressive (3 passes) | 2099 / 2092 / 1336 us (-36%) |
| weight bytes: full / progressive | 606 MB / 421 MB coarse + 9.2 MB survivors (mean) |
| registers (coarse / exact / full) | 46 / 48 / 47, no spills; CUDA graph compatible (device-side counts) |

Engine A/B (arena on in both, 2 rounds): fixed continuation 12.38 / 12.36 -> 11.78 / 11.71 ms (80.8 -> 85.2 tok/s),
held-out 8 x 256 82.7 / 80.9 -> 86.9 / 87.9 tok/s (+6.8%). Golden 6.732e-4 / 0 flips, graph == eager, server == CLI,
sampling smoke test (temperature 0.8) through the full head OK.

### Cumulative (full regression, release build, ref-87tok)

Unit tests pass, golden 6.732e-4 / 0 routing flips, graph == eager, server == CLI (prefix cache), held-out decode mean
**87.7 tok/s** (78.8-92.4 per prompt; was 78.8-79.1), CPU experts per layer 1.547 -> 1.277, server first turn 91.7
tok/s, CLI TTFT 464 / 919 / 1431 ms at 284 / 1064 / 2624 tokens (cold single runs, unchanged prefill).

### P1: projection-level expert residency (tools/sim_projection.py) — negative, not implemented

Same VRAM (364 dynamic slots) and upload bytes: whole experts (engine) vs the down projections of 3x as many experts
(CPU reads only gate/up for those, but their down GEMV can only run on the GPU after the CPU returns the activations):
post-router critical path 7189 vs 10339 us/token, CPU expert-equivalents 1.59 vs 2.56 per layer. Down-only caching
saves a third of each covered expert -- no more bytes than whole experts -- and serialises CPU and GPU in every layer
that has one.

### P1: tensor-core global decode attention (V-only cache) — split2 promoted (`G4_GDEC_TC`, 0 = v2)

`attn_global_tc_kernel` (kernels.cu): grid (2 kv heads, splits), 8 warps, warp w owns head dims [64w, 64w + 64) of
all 8 query heads; V tiles of 16 positions by cp.async (2 stages, 2 blocks per SM, splits = 26). Per tile: all threads
rebuild the 128 rotated K columns (fp32 rope of V * k_norm) into shared memory; each warp computes its partial
S[8 heads][16 positions] with mma m16n8k16 (A = q', the heads as rows; B = K^T straight from the V tile or the rotated
K tile, ldmatrix); the 8 partials are summed in a fixed order by every warp (identical S everywhere, so no merge
between warps); fp32 online softmax (one head per thread of the C fragment); O += P V with A = P taken directly from
the S accumulators (FlashAttention-2 layout) and B = V^T (ldmatrix.trans). Variants: fp16 QK + fp32 PV, fp32 QK +
fp16 PV, fp16 both, an fp32-only control with the same structure, and **split** operands.
The 8 query heads fill only rows 0-7 of the mma's 16, so the low halves of fp16 hi + lo pairs ride in rows 8-15 for
free (accumulator rows summed: c0 + c2, c1 + c3): split = q' and rotated K as hi + lo (V needs none, it is the fp16
cache), split2 = P too. As separate mmas the split cost +35-50% (consumer Blackwell runs fp16 mma with fp32
accumulation at half rate, and half of every tile was empty); in the spare rows it costs ~2%.

| one global layer (bench_kv gdec tc) | v2 | fp32 ctrl | fp16 QK | fp16 PV | fp16 both | split2 |
|---|---|---|---|---|---|---|
| 4K | 70.8 us | 71.6 | 54.2 | 57.1 | 34.7 | 39.6 |
| 8K | 121.5 | 124.6 | 93.3 | 94.7 | 54.3 | 63.4 |
| 16K | 275 | 231 | 173 | 171 | 96.0 | 112 |
| 32K | 528 | 440 | 328 | 320 | 206 | 211 |
| 64K | 1024 (131 GB/s) | 856 | 666 | 634 | 391 (343 GB/s) | 400 (336 GB/s; VRAM peak 370) |
| error vs double (test_attention, up to 64K) | <= 6e-7 | <= 1e-6 | <= 6e-4 | <= 5e-5 | <= 6e-4 | <= 3e-6 |

(bt 16 / st 2 shown; 32-position tiles and 3-4 stages at 1 block per SM are 10-40% slower.)

End to end (tools/attn_check: documents prefilled once, so every variant starts from the identical KV cache; 127
teacher-forced tokens per context through the eager decode path, adaptive cache off): v2 vs itself is bitwise
identical, but the fp32 control -- a ~1e-6 change -- already moves KL(v2 || x) to 4e-3..2e-2 and 7-16% of the
(token, layer) expert sets: router near-ties amplify any rounding change, so the control is the noise floor.

| ctx | fp32 ctrl KL / experts differ | split2 | fp16 both | fp16 QK | fp16 PV | ppl v2 / ctrl / split2 / both |
|---|---|---|---|---|---|---|
| 4K | 4.1e-3 / 219 | 2.8e-3 / 167 | 8.4e-3 / 309 | 3.5e-3 / 235 | 7.3e-3 / 224 | 14.12 / 13.82 / 13.99 / 13.62 |
| 16K | 1.6e-2 / 488 | 7.6e-3 / 328 | 1.4e-2 / 412 | 8.8e-3 / 348 | 7.4e-3 / 324 | 37.11 / 36.62 / 37.37 / 36.62 |
| 32K | 2.0e-2 / 626 | 2.3e-2 / 527 | 4.0e-2 / 944 | 3.9e-2 / 855 | 2.5e-2 / 704 | 19.49 / 19.11 / 19.66 / 19.39 |
| 64K | 4.5e-3 / 333 | 5.0e-3 / 296 | 4.5e-3 / 274 | 2.6e-3 / 275 | 3.8e-3 / 319 | 5.65 / 5.57 / 5.50 / 5.52 |

split2 is within the fp32 noise floor everywhere; the fp16 variants reach ~2x it at 32K; no variant changes the
perplexity beyond the floor's own +-0.03 NLL. Needle retrieval (a 6-digit code at 10 / 50 / 90% depth of a 4K / 16K /
32K / 64K haystack): 12 / 12 for every variant. Golden 6.732e-4 / 0 flips and graph == eager with split2.

Decode, fresh server per run, 256 tokens, 2 rounds in opposite order (TTFT unchanged):

| | v2 | split2 |
|---|---|---|
| 8K | 71.2 / 72.7 tok/s | 73.8 / 75.6 (+3.7%) |
| 32K | 60.5 / 59.4 | 68.3 / 65.0 (+11%) |
| chat (fixed 512-token continuation): global attention per token | 128 us | 94 us (-34 us, within run-to-run noise end to end) |

Full regression (release, split2 default; router / GEMV experiments below reverted): unit tests pass, golden
6.732e-4 / 0 flips, graph == eager, server == CLI (prefix cache), held-out decode mean **88.7 tok/s** (81.6-93.4),
CLI TTFT 409 / 556 / 717 / 1372 ms at 89 / 284 / 1064 / 2624 tokens (cold single runs). Reference build
`~/build/ref-tcattn` + `~/ref/gemma4-engine-tcattn-src.tgz`.

### P1: SM120 memory-level parallelism in the decode GEMVs — negative, reverted

* Router GEMV (fp32, 1.44 MB / layer, 16 blocks of 8 warps): 32 blocks of 4 warps with all 22 weight loads of a lane
  issued before the first FMA (same per-lane order: bitwise identical, golden unchanged) -> router stage 17.3 ->
  18.5 us per layer in decode (both rounds). The stage is the last-block top-k and the mapped-memory publish, not
  the weight stream.
* q4 GEMV (QKV / O / dense down), register-pipelined kernel: each lane holds whole rows (ceil(nb / 32) blocks), the
  warp's first row group loaded before the RMSNorm / x-staging prologue and the next group while the current one is
  computed (bitwise identical in all 504 configurations), plus programmatic dependent launch (griddepcontrol.wait
  after the weight loads, so a kernel's weight stream may start under the previous kernel). Best of each, tune_gemv:
  QKV local 43.6 (tuned) vs 47.0 (pipe) vs 47.1 us (pipe + PDL); QKV global 50.5 / 52.0 / 52.1; O local 26.6 / 26.9 /
  26.9; O global 43.6 / 49.1 / 49.1; dense down 20.5 / 20.5 / 19.8. The tuned launches already keep ~290-300 GB/s
  (13 MB in 43.6 us vs 35 us at the 370 GB/s streaming peak); the gap is not exposed latency that overlap can hide.

## Context sweep 128 -> 256K, contexts above 84K, and two ideas from the MoE-offloading literature — 2026-12-03

### Context sweep (fresh g4-server per length, `tools/bench_long.sh`, default options incl. drafter, 256 greedy tokens)

| prompt tokens (target) | TTFT | prefill tok/s | decode tok/s | GPU experts | global KV |
|---|---|---|---|---|---|
| 105 (128) | 348 ms (rerun 298) | 302 | 85.6 (rerun 79.7) | 1408 | 4 MB |
| 253 (256) | 411 ms | 615 | 78.1 | 1407 | 6 MB |
| 1989 (2K) | 1.16 s (rerun 1.05) | 1708 | 52.6 (rerun 50.3) | 1400 | 23 MB |
| 8161 (8K) | 4.08 s | 1998 | 71.1 | 1381 | 83 MB |
| 16351 (16K) | 8.92 s | 1834 | 61.5 | 1356 | 163 MB |
| 65491 (64K) | 53.1 s | 1233 | 53.2 | 1206 | 643 MB |
| 131017 (128K) | 152.5 s | 859 | 39.3 | 1005 | 1283 MB |
| 261817 (256K) | 1480.7 s | 177 | 10.3 | 607 | 2560 MB |

Decode here is one synthetic summarisation prompt per length, not the held-out chat set: its replies route to more
non-resident experts (CLI, same session: chat prompts 1.12-1.93 CPU experts / layer, the 1- / 3- / 24-section synthetic
prompts 1.59 / 1.68 / 2.80, decode 78-82 / 58 tok/s). 256K ran with 9.7 GB of experts pinned and the rest through the
mmap in a 14 GB VM (peak RSS 12.7 GB): TTFT and decode are bound by host memory there, not by the kernels (128K -> 256K
is 9.7x TTFT for 2x tokens).

Two fixes were needed above 84K:
- `init_kernels`: the two-pass global split-attention fallback (KV mode 0 only) sized its shared memory by the context
  and asked for 148 KB at 128K (limit 99 KB), so the server died at startup in every mode. The attribute is now capped
  at the device limit and that fallback refuses contexts it cannot hold (modes 1 / 2 have no limit).
- Pinned host experts are capped automatically (`ModelOptions::host_reserve`, `--host-reserve MB`, default 3.5 GB):
  pin at most MemAvailable - reserve, the rest is read through the mmap. At 256K (607 GPU experts) pinning all 11.24 GB,
  or 10.49 GB, made the next CUDA stream creation fail with out-of-memory; 9.70 GB worked (128K: 10.35 GB worked).
  Startup now: 256K 9.29 GB pinned + 712 via mmap, 128K 9.63 GB + 214, 64K 9.67 GB + 1, 8K all 2711 pinned (unchanged).
  An explicit `--pinned N` still overrides.

### Session check: held-out decode 81-86 tok/s today vs 96.5 on 12-01

Not a regression: the 19f7470 build and the current build, alternating, 81.0 / 83.6 vs 83.4 / 84.9 tok/s. Windows
memory pressure: 23.7 GB RAM, 35.8 GB committed; during a held-out run available memory fell to ~500 MB and Windows
trimmed the WSL VM's working set from 13.4 to 9.9 GB mid-run (page-ins up to 2,600/s). Same root cause as the earlier
host-memory oversubscription finding: compare decode only within one session.

### Ideas from Fiddler / KTransformers / HybriMoE / SMoE / ASP-DAC'26 CPU-GPU collaborative / NVIDIA pipelined sharding

Already in the engine (or not applicable): popularity-placed resident experts with CPU compute of the rest (Fiddler),
per-expert CPU-vs-PCIe choice in prefill (Fiddler, HybriMoE), the whole decode token in one CUDA graph with in-graph
CPU handoff (KTransformers; ours is a 1.6 us flag spin + persistent loop graph), asynchronous post-fetch of missed experts
(collaborative paper; ours is decayed LFU, LRU simulated 12% worse), prompt-size-dependent weight streaming (NVIDIA).
AMX / AVX-512 / NUMA (KTransformers) do not apply (i7-14650HX: AVX2 + VNNI, one socket). Lossy ideas not pursued:
KTransformers' Expert Deferral (outputs of some experts consumed one layer late; +33-45% decode in the paper, changes the
output) and SMoE's expert substitution (swaps a non-resident expert for a resident one with a close router score).

Two lossless ideas simulated with `tools/sim_prefetch.py` on 12 recorded conversations x 384 decode tokens
(`tools/trace_routing --layers 1` now also writes every layer's router input and output; recomputed routing matches the
engine on 100% of 138,240 token-layers). Latency model as `tools/sim_expert_cache.py` (1568 slots, 364 dynamic,
pre-router GPU segment 120 us / layer); the per-layer copy timing and its RAM contention are new and not yet validated
against the engine.

Next-layer expert prediction (HybriMoE / SMoE): recall of the true 8 in the predicted top 8 / 12 / 16:

| predictor | top-8 | top-12 | top-16 |
|---|---|---|---|
| x1: router of layer l on the output of layer l-1 | 79.7% | 90.1% | 93.6% |
| r1: router of layer l on the router input of layer l-1 | 69.8% | 81.9% | 87.5% |
| r2: two layers ahead | 60.0% | 71.7% | 78.4% |

Prefetch into a staging slot (3.35 MB, 210 us over PCIe), engine-default plain decode at 10,382 us / token:

| predictor @ copy start | K = 1 copy / layer | K = 2 | K = 3 |
|---|---|---|---|
| oracle @ layer start | -997 us | +161 | +1789 |
| **x1 @ layer start** | **-935 us (-9%)** (28.7 copies / token, 18.0 useful) | +2021 | +7055 |
| oracle @ previous router | -940 | -684 | +912 |
| r1 @ previous router | -717 | +1613 | +6570 |
| oracle @ two layers ahead | -897 | -1031 | +363 |
| r2 @ two layers ahead | -548 | +1337 | +6082 |

One copy per layer fits the idle-RAM window of the next layer's attention; more copies queue on PCIe and make the GPU
wait. Positive in simulation; would need a per-layer prediction (router GEMV of the next layer), a host-issued copy into a
staging ring and a GPU-side wait, and a design for the 2-row speculative verify step. Not built.

Score-based cache priority (HybriMoE "MRS"): negative.

| adaptive-cache priority | us / token | CPU experts / layer |
|---|---|---|
| LFU count (engine), decay 0.95 / 0.90 / 0.98 | 10382 / 10406 / 10371 | 1.410 / 1.421 / 1.401 |
| chosen experts weighted by router weight | 10532 | 1.489 |
| MRS: router probabilities of the top 16, decay 0.95 / 0.90 / 0.98 | 10532 / 10599 / 10495 | 1.471 / 1.502 / 1.452 |
| MRS + near-miss experts as upload candidates; MRS top 24 | 10532; 10520 | 1.472; 1.468 |

Counting chosen experts stays best; probability mass on unchosen candidates dilutes the signal.

## Comparison with stock llama.cpp and PolyStrata — 2026-12-01

Same machine, same model file (`gemma-4-26B_q4_0-it.gguf`), same 8 held-out prompts with identical prompt tokens
(rendered with this engine's chat template, thinking off; llama-server gets the token ids on `/completion`), 256
greedy tokens, context 8192, fresh context per prompt, one warm-up request; server-reported TTFT and decode rate
(`tools/compare/bench_vs_llamacpp.py`). llama.cpp 4ddf2b9 (2026-11-16, CUDA, sm_120), stock settings: only `-c 8192`
(its automatic GPU/CPU fit, 12 threads, mmap); speculative: `--spec-type draft-mtp -md` the same QAT assistant converted
with llama.cpp's converter and quantized to Q4_0 (default `--spec-draft-n-max 3`). Two rounds, alternating:

| engine | decode tok/s (r1 / r2) | TTFT ms (r1 / r2) | draft acceptance |
|---|---|---|---|
| llama.cpp, plain | 25.3 / 24.9 | 457 / 632 | |
| llama.cpp + MTP drafter | 33.1 / 32.7 | 525 / 632 | 0.62 (3 drafts) |
| this engine, plain (`--drafter none`) | 90.1 / 91.2 | 143 / 134 | |
| this engine + MTP drafter | **97.9 / 97.1** | 139 / 158 | 0.81 (1 draft) |

This engine decodes 3.6x faster than stock llama.cpp without speculation and 2.9x faster with it; TTFT is ~3.5x lower.
PolyStrata ([github.com/VecSzn/PolyStrata](https://github.com/VecSzn/PolyStrata), 6864a41, engine 0.1.66, ready-made
`strata-poly` CUDA 13 build with sm_120), installed in the same WSL VM (14 GB cap) with its installer and the recommended
answers (`./setup.sh --yes --family gemma4 --model QAT-UD-Q4_K_XL --context 8192`; `STRATA_UV=1` so the Python
environment needs no sudo): Unsloth's 4-bit quantization of the same QAT weights (14.2 GB), its stock draft model
(`mtp-gemma-4-26B-A4B-it-Q8_0.gguf`), 1133 experts in VRAM, 17 CPU threads. Plain = the same run config without
`--draft-model` (what setup's `--no-draft` writes; its prompt-lookup drafts from repeated text stay on). Requests through
its OpenAI endpoint with thinking off (`chat_template_kwargs`): the same prompt token counts as above. Same session as
two more runs of this engine, alternating:

| engine | decode tok/s (r1 / r2) | TTFT ms (r1 / r2) | draft acceptance |
|---|---|---|---|
| PolyStrata, no draft model | 54.9 / 53.6 | 555 / 593 | 0.39-0.46 (prompt lookup only) |
| PolyStrata, stock (MTP draft model) | 33.0 / 32.2 | 1381 / 1292 | 0.74 |
| this engine, plain | 89.7 / 89.9 | 134 / 164 | |
| this engine + MTP drafter | **97.2 / 95.3** | 163 / 189 | 0.81 |

PolyStrata's draft model makes it slower on this laptop (its setup warns that the QAT file wants ~19 GB of RAM beside an
8 GB card); this engine is 1.6-1.7x faster than PolyStrata without its draft model and 2.9-3.0x faster than its stock
configuration; TTFT 3.5-8x lower.

Hand-tuned llama.cpp (not stock: all layers on the GPU, experts of the first 16-18 layers on the CPU, 6 threads, no
mmap) reached 36.4 tok/s plain and 40.6 tok/s with the drafter (1 draft, `--n-cpu-moe 18`).

## Speculative decoding with the QAT MTP drafter (promoted, lossless) — 2026-12-01

Greedy decoding now runs in speculative rounds: Google's MTP drafter for this checkpoint proposes one token, and the
26B target verifies [current token, draft] in one two-row step. The output is **bit for bit the plain greedy output**
(also with the adaptive expert cache on). CLI held-out A/B, 8 prompts x 256 tokens, fresh processes in alternating
order: **plain 90.4 / 89.8 -> speculative 96.7 / 96.3 tok/s (+7.1%)**.

### The right drafter

The first attempt (section "Speculative decoding with Google's MTP drafter ... tried, removed" below) used the general
assistant `gemma-4-26B-A4B-it-assistant`. The model card of the QAT release says that a QAT target needs the QAT
assistant of the same precision: `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant` (same architecture: 4
layers, hidden 1024, cross-attends the target's layer-28 / 29 KV; 0.4B parameters).

Its bf16 weights sit exactly on a 4-bit grid per 32-weight block (<= 16 distinct values, mean 12.7, against 31.6 for
the general drafter), values `d * (q - 8)` with q in 0..15, but in ~37% of blocks the largest-magnitude weight is
`+7d`, which the Q4_0 rule (`d = max / -8`) maps to a different grid: 5% relative error. `tools/convert_drafter.py` now
picks `d = max / -8` or `d = max / 7` per block, whichever fits: 0.19% error (only the fp16 rounding of d).

Acceptance against this engine's greedy decode (`tools/spec_accept`, 8 held-out prompts x 256 tokens, ~2000 start
positions; tokens / round = 1 + E[min(accepted run, k)]):

| drafter | P(draft 1 ok) | P(draft j ok, given j-1 ok), j = 2..6 | tokens / round k = 1 / 2 / 3 / 4 |
|---|---|---|---|
| general assistant (q4 of bf16) | 0.696 | 0.66 0.66 0.63 0.62 0.57 | 1.70 / 2.16 / 2.46 / 2.65 |
| **QAT assistant (grid-exact q4)** | **0.808** | 0.78 0.76 0.76 0.74 0.72 | **1.81 / 2.44 / 2.92 / 3.29** |

One draft step takes 1.1 ms (236 MB: the drafter's own 262K-row LM head is 151 MB). Restricting its LM head to low
token ids is not an option: 23% of generated tokens have ids >= 200000 (single characters / punctuation live at the top
of the vocabulary); ids < 32768 drop the first-draft acceptance from 0.70 to 0.51.

### The verification step (engine/models/gemma4_26b/verify.cpp)

`Model::verify(tokens, n, pos)` runs n <= 4 rows through the target in one CUDA graph with the decode graph's structure
(per layer: attention + router -> publish to the CPU -> dense MLP + resident experts -> wait for the CPU experts ->
combine), every kernel in a multi-row form whose per-row arithmetic is exactly the single-row kernel's:

- GEMVs (`gemv_q4s_fused_rows`, `gemv_q4s_gate_up_gelu_rows`): each weight row is loaded once and dotted with every
  input (`q4s_rows_dot_multi`), same per-lane block order, expression and warp reduction; RMSNorm from the same 256
  per-thread partials.
- GPU experts (`moe_gpu_rows`): a one-warp plan kernel groups the rows' (expert, slot) pairs; each distinct resident
  expert is read once for all rows that chose it.
- CPU experts (`moe_forward_rows`): each distinct non-resident expert is read from RAM once; per row the same q8 dot
  products, summed in that row's own top-k order.
- LM head (`lm_head_greedy_prog_rows`): the 4-bit certified pass reads the 421 MB once for all rows; compact / exact /
  argmax per row (the certified argmax is that of the single-row head).
- attention, rope / KV write, norms, router, combine: per-row launches or one block per row of the single-row kernels.

`tools/spec_decode --check` (adaptive cache frozen) compares every row's greedy token and final hidden state with plain
`step()` on the same tokens: **0 of 192 rows differ** (rows of 2, 3 and 4). `tools/bench_kernels/tune_multi` tuned the
multi-input GEMV launches (every configuration bitwise identical); cost relative to one single-input call:

| shape | 2 inputs | 3 inputs | 4 inputs |
|---|---|---|---|
| QKV local 8192 x 2816 + norm | 1.15x | 1.41x | 1.70x |
| O local 2816 x 4096 | 1.23x | 1.58x | 1.89x |
| O global 2816 x 8192 (2 inputs per launch fit in shared memory) | 1.25x | 2.33x | 2.56x |
| dense gate/up 2 x 2112 x 2816 + norm | 1.02x | 1.38x | 1.58x |

The first untuned version was no faster than separate rows (3 rows: QKV 3.45, O 3.48, dense 3.9, LM head 5.9 ms per
step); tuned and with a lighter LM-head staging (one shared scratch + 7.7 KB per row instead of 19 KB): 2.19 / 1.96 /
2.65 / 2.2 ms. GPU and CPU expert reads do not amortise: the rows of a round share few experts, so a 2-row step reads
~1.9x the resident experts and ~1.9x the CPU experts of one token (per layer ~275 us GPU, ~270 us CPU, balanced).

### Lossless with the adaptive expert cache

CPU experts use q8 activations and GPU experts fp32, so the output depends (at near-ties) on which experts are
resident. Plain decoding evicted the victims chosen after token t at t+1 and made the new experts live at t+2, so the
residency of token t+1 depended on token t's routing: a step verifying tokens t and t+1 could not know it. New schedule
(`Model::adapt_apply`): victims leave at t+2, the new expert is copied into the freed slot during t+2 and is live at
t+3. The residency of token u then depends only on decisions after tokens <= u-2, so a 2-row step gives row 0 the map
of token u and row 1 the map of token u+1 (two device maps; the GPU waits for the copies that go live at u+1). Cost in
`tools/sim_expert_cache.py`: CPU experts / layer 1.179 -> 1.188 (+0.8%), within noise end to end.

Checks: speculative vs plain greedy from fresh processes with the adaptive cache on, 8 held-out prompts x 192 tokens:
all identical; `tools/check_graph.sh` (speculative graph CLI vs eager plain CLI, same VRAM layout): SAME x 3; golden
unchanged (6.732e-4, zero routing flips; fast experts 8 flips as before). With k >= 2 (3+ rows) rows >= 2 use the map
of u+1, deterministic but not equal to plain decoding.

### How many drafts

Same process for both modes (drafter loaded in both, so the plain numbers here are ~2% low), 8 x 128 tokens:

| k | speculative | plain | tokens / round | per round |
|---|---|---|---|---|
| 1 | **101.4** | 87.8 | 1.81 | draft 1.9 + verify 15.9 ms |
| 2 | 94.4 | 87.4 | 2.41 | draft 3.1 + verify 22.3 ms |
| 3 | 86.9 | 88.2 | 2.87 | draft 4.3 + verify 28.6 ms |

Each extra row costs ~6.5 ms (its CPU and GPU expert reads) for ~0.6 more tokens: k = 1 is best and is the only
setting that is bitwise equal to plain decoding.

### Integration and long context

`ModelOptions::drafter` (CLI / server `--drafter auto|none|PATH`, default auto = `MODEL_DIR/drafter_qat` if present),
`--spec-k`, `Model::spec_step` (one round; the draft graph writes its token straight into the verify step's mapped
inputs, so both graphs are enqueued back to back), used by `Session::generate` and the CLI for greedy requests
(sampling and `--dump` / `--no-graph` decode plainly; `--no-graph` keeps the drafter loaded so the eager run has the
same expert residency). The drafter + verify buffers take 236 + ~10 MB of VRAM: 75 fewer resident experts
(1460 -> 1385).

Long context (fresh server per run, 128 tokens, alternating): 16K plain 68.3 / 66.3 vs speculative 71.8 / 62.3 tok/s
(noise); 32K 65.8 / 65.7 vs 65.5 / 65.3 (neutral: each row adds a full attention pass); TTFT +1% (fewer resident
experts). Positions >= `spec_max_pos` (32768) decode plainly with launch-ahead (same output).

Regression (quick, release build, speculation on by default): unit tests pass, golden unchanged, graph == eager (SAME x 3),
server == CLI with prefix reuse, held-out decode mean 94.7 tok/s at 128 tokens (89.0 plain in row 24's regression),
`tools/cancel_test.py` PASS (client disconnects mid-round, next replies equal the CLI). Reference build
~/build/ref-spec.

Not done: a persistent loop graph for the rounds (~2 graph launches + one sync per round, est. 1-2%); a frequency-
ranked drafter vocabulary (needs a large token-frequency table).

## Launch-ahead (persistent decode loop graph) + LM head limits — 2026-12-01

Reference kept: `~/build/ref-loop` + `~/ref/gemma4-engine-loop-src.tgz`. `G4_LAUNCH_AHEAD=1` (default) | `0` (loop
graph, no launch-ahead) | `legacy` (one plain graph launch per token, as before).

### Launch-ahead: promoted

Before: after a token's final publish the GPU idled ~470 us per token: the host saw the token, returned it, ran the
adaptive cache's end-of-token / start-of-token work (~0.2 ms), the caller's loop, and launched the next graph
(~100 us launch -> first kernel).

1. First version: launch the next token's graph during the current LM head behind a gate kernel (spins on a mapped
   go / skip word) followed by an IF conditional node around the body (a stop token skips the body for free).
   Same-session A/B vs legacy (2 rounds): fixed continuation 11.79 / 11.28 -> 11.08 / 11.13 ms, held-out 8 x 256
   88.1 / 88.7 -> 90.8 / 90.1 tok/s. Host time between tokens 375 -> 0.3 us, but the gate kernel still started
   ~120-145 us after the previous graph's last kernel: not the slot-map sync (gap unchanged without it) and not a
   submission flush (cudaStreamQuery after the launch: unchanged).
2. tools/probe/graph_gap.cu (700-kernel chain, globaltimer stamps): consecutive launches of a plain graph are 4.0 us
   apart on the GPU, WHILE-node iterations 5.7 us, but launches of a graph that contains an IF conditional node
   169 us (P90 185). The conditional graph itself was the cost.
3. Promoted design: one persistent decode loop per run of greedy tokens. The graph is a WHILE node; its body loads the
   step inputs (mapped memory), copies the staged expert slot map (`ExpertCache::stage_device_map` /
   `copy_staged_to_device`: a stream-ordered sync kernel would only run after the loop ends), runs the token, publishes
   it and ends with `hostlink_loop_gate`, which waits for the host's io[4] = seq + 1 (inputs written first: next
   token) or -(seq + 1) (loop ends). After the last layer's CPU experts the host ends the token for the adaptive
   cache (copies deferred until the token's GPU work is done, so a victim slot is never overwritten while that token
   can still read it), stages the next slot map, then spins on the final publish and answers the gate within ~7 us.
   `Model::step(token, pos, logits, ahead)`: `kAheadArgmax` (greedy callers; the loop ends on kEos / kEndOfTurn) or a
   known next token (teacher forcing); a call that does not feed the expected (token, pos), a prefill, sampling or the
   eager path first completes the running token (`finish_ahead`; its KV entry is then valid, and the session appends it
   to its cached tokens). Adaptive-cache decisions happen in the same order as before (graph == eager, server == CLI).
   Profiling markers are double-buffered by sequence parity (the next iteration runs while the host reads).

Measured (marker every token, the loop running): release -> first kernel of the next token 9.2 us, final publish ->
host -> release 6.8 us (legacy: 98 us launch -> first kernel + 372 us final publish -> host -> next launch).

| same session, 2 rounds in opposite order | legacy | loop + launch-ahead |
|---|---|---|
| fixed 512-token continuation, mean inter-token | 11.70 / 11.60 ms | 11.16 / 11.24 ms (-4.1%) |
| held-out 8 x 256 | 89.3 / 88.7 tok/s | 91.8 / 91.2 tok/s (+2.8%) |
| server, 3 conversations x 4 turns | 86.4 / 85.7 tok/s | 90.0 / 88.5 tok/s (+3.8%) |
| CLI TTFT, held-out prompts 2-8, 64-token replies | 170 / 165 ms | 132 / 135 ms |

Regression (release): unit tests pass, golden 6.732e-4 / 0 flips (unchanged), graph == eager, server == CLI (prefix
cache, streaming), held-out decode mean 89.0 tok/s (128-token replies). tools/cancel_test.py: client disconnects after
3 / 12 streamed chunks (the next token already running): the server completes it, the next replies equal the CLI's.

### LM head: at the hardware limit for an exact head — two negative results

* Nsight Compute (lmhead_check, 4608 recorded states): the coarse pass runs at 87-92% of peak DRAM throughput (48
  registers, issue 42-50%); compact + exact recompute + finalize take ~22 us together. In decode the whole head (norm
  + 3 passes) is 1.32 ms for 421 MB: 94% of the measured 350 GB/s streaming peak.
* Fewer bits where x is small (tools/lmhead_exp/lmhead_mixed.cu, 1152 states): precision per 32-dim column block from
  |x| x mean|scale| (top blocks 6 bits = exact, bottom blocks 2 bits, rest 4), per token or from a static ranking. The
  importance is nearly flat (top 10% of blocks hold 12.7% of it, the bottom half 43%), and the certified bound has no
  slack: 2 bits on 20% of the blocks -> mean survivors 3947 -> 124232 (static ranking: 140598), total bytes 430 ->
  670 MB per token. 6-bit top blocks cut survivors (20% exact: mean 166) but add bytes (459 MB). 4 bits everywhere
  stays optimal. Without lossy weights (excluded), the exact greedy head stays ~1.3 ms per token.

## Memory traffic and expert residency study — 2026-12-01 (second campaign)

Reference baseline preserved: release binaries of the promoted 79.1 tok/s engine in `~/build/ref-79tok/`, source
snapshot `~/ref/gemma4-engine-79tok-src.tgz`. Inputs: `tools/trace_routing` recorded 12 conversations (8 held-out chat
prompts, the technical-article prompt, three 4.6K / 6.3K / 5.2K-token prompts: synthetic notes, docs/perf.md, C++
code), each with prompt routing, 384 greedy decode tokens, their routing and the final normed hidden states.

### 1. Expert capacity (tools/sim_expert_study.py, simulator validated in the first campaign)

Post-router critical time per decode token, mean of the 12 conversations (engine policy: LFU, 2 uploads/token):

| extra VRAM | as dynamic (adaptive) slots | as static slots (next by calibration) |
|---|---|---|
| 0 (today, 1458 slots) | 7428 us, 1.691 CPU experts/layer, exposed CPU 3288 us | |
| +64 MB (+20 slots) | -120 us | -73 us |
| +128 MB (+40) | -235 us | -144 us |
| +256 MB (+80) | -443 us | -275 us |
| +384 MB (+120) | -631 us | -410 us |
| +512 MB (+160) | -790 us (1.330 CPU experts/layer, exposed CPU 2351 us) | -530 us |

Extra VRAM is worth ~1.6x more as adaptive slots than as static ones. Uploads stay at 2 per token (6.7 MB); the gain is
roughly linear in capacity over this range.

### 2. Prompt-informed cache initialization (same simulator; dynamic slots filled before the first decode token)

| initialization | post-router us/token | vs calibration init | initial uploads |
|---|---|---|---|
| calibration tail (engine today) | 7428 | 0 | 0 |
| prompt routing frequency | 7338 | -90 | 208 (~660 MB) |
| prompt, recency-weighted 0.98 / 0.90 per token | 7330 / 7302 | -98 / -126 | ~208 |
| hybrid prompt + 0.5 / 2 x calibration | 7336 / 7327 | -92 / -101 | 206 / 185 |
| prompt init + LFU scores seeded from the prompt | 7329 | -98 | 208 |
| future init (next 64 tokens: oracle bound) | 7218 | -209 | 190 |
| oracle policy (window H32, U2), calibration / prompt init | 6666 / 6578 | -762 / -849 | 0 / 208 |
| +344 MB prefill arena (+107 dynamic), calibration / prompt init | 6854 / 6748 | -574 / -680 | 0 / 267 |

Negative result: initialization matters little (even a future-aware one is worth only ~0.2 ms/token) and costs ~200
uploads (~41 ms of PCIe) per conversation; the upload policy (oracle -0.76 ms) and capacity (-0.57 ms for the prefill
arena) are the levers. Long prompts decode with more CPU experts (2.0-3.2 per layer vs 1.2-2.0 for chat prompts).

### 3. VRAM audit (G4_VRAM_AUDIT=1, ctx 8192) and unified-arena design

| group | MB | lifetime |
|---|---|---|
| experts: resident slots | 4653 | decode + prefill |
| weights: gpu.bin (incl. 600 MB q6 LM head / embedding) | 1504 | always |
| KV cache: local layers (1280-position ring x 25 layers) | 250 | always; used fraction min(pos, 1280) / 1280 |
| KV cache: global layers | 80 (ctx 8K) / 320 (ctx 32K) | grows with the position |
| prefill: super-chunk buffers 145, expert staging slots 77, sub-chunk / wave / CPU exchange 67, int8 GEMM scratch 29, attention sub-chunk 26 | 344 | prefill only |
| decode activations + split-K attention workspace | 3.4 | always |
| CUDA context (bare context already reports 1118 MB in use under WSL/WDDM; limits shrink it by 28 MB) | ~1120 | not reclaimable |

Reclaimable for decode: the 344 MB of prefill-only buffers (~107 expert slots: -574..-680 us/token simulated), the
unused part of the local KV ring for conversations shorter than 1280 tokens (up to 250 MB) and of the global KV tail
(80-320 MB), and part of the 128 MB VRAM reserve. Design (not implemented yet): one pool allocation = [static slots |
dynamic slots | flex region]; prefill buffers are fixed carve-outs of the flex region; during decode the flex region is
a set of extra dynamic slots (the adaptive policy fills them); before a prefill, flex slots are unassigned in the slot
map (device map synced) and pending uploads into them are waited for. CUDA graph addresses stay stable because the
decode graph only sees the pool base and slot indices (moe_gpu / combine read the slot map at run time); prefill
buffers are never captured. The staging slots' last streamed experts can be kept as flex residents at no upload cost.
KV-tail reclaim is a second phase (slots must be evicted as the context grows; mostly useful with large max_ctx).

### 4. Progressive-precision q6 LM head (tools/lmhead_exp, 4608 recorded hidden states)

q6 = 2 high bits (qh) + 4 low bits (ql). Knowing the top b bits bounds every weight to an interval; an L1 (worst-case)
bound per vocabulary row certifies which rows can still be the argmax (softcap is monotonic). Exact argmax ==
engine's greedy token: 4608 / 4608; certified elimination violated: 0.

| first pass | surviving rows (of 262144) per token | LM-head bytes per token |
|---|---|---|
| 2 bits (qh only, +-7.5) | all (the bound never eliminates anything) | no gain |
| 4 bits (qh + top 2 bits of ql, +-1.5) | median 30, mean 3731, P95 19049, max 210457 | 424 MB vs 606 MB (-30%) |

So a 4-bit first pass over all rows + the low 2-bit plane of the survivors would read 30% less (~-0.6 ms/token at the
same bandwidth), exact for greedy decoding; it needs a lossless repack of ql into two 2-bit planes (embedding lookup
reads the same planes) and a full pass whenever logits are requested (sampling). Not implemented yet.

### 5. Lossless compressibility of the Q4_0 experts (tools/analyze_q4_entropy.py, 96 experts / 321 MB) — negative

4-bit weights: order-0 entropy 3.705 bits (per-row model 3.691, given the neighbour 3.651); f16 block scales 9.0 bits
of 16 (exponent 1.2 + mantissa 6.9; row deltas 9.2). Bound: 3.93 vs 4.5 bits per weight = at most 12.6% fewer bytes;
zlib -9 / lzma -9 on whole experts: 89.8% / 89.2% of the size. Entropy decoding at the 250-300 GB/s the GPU kernels
stream at, or faster than the CPU's 30+ GB/s RAM reads, is not realistic for a 10-12% saving; a fixed-width repack of
the scales alone saves ~2.4%. Not pursued.

### 6. Long-context V-only decode attention — v2 promoted

Nsight (mode 2, 64K, v1): 206 registers + 36 KB shared memory -> 1 block (8 warps) per SM, occupancy 16.7%, 2.5 waves
of 64 blocks, top stall long scoreboard, DRAM 28%: memory latency with one V row in flight per warp. Tried first,
bitwise identical: loading 2 / 4 positions per warp before processing (PF) -> mode 2 slower (1266 -> 1491 / 1291 us
at 64K; only mode 0, which reads K and V, gains: 2771 -> 1540 us). More splits (64 / 128 / 256, not bitwise): 64 is
-11% at 64K, more is slower (merge + per-block prologue).
v2 (`attn_global2_kernel`): 2 query heads per warp (half the per-lane accumulators), the q buffer reused as the merge
accumulator (20 KB shared), `__launch_bounds__(256, 2)` -> 2 blocks per SM, splits = SM count (one wave).

| one global layer (bench_kv gdec v2, random caches) | v1 (32 splits) | v2 |
|---|---|---|
| mode 2, 4K / 16K / 64K | 101.4 / 323.4 / 1265.8 us (106 GB/s at 64K) | 70.9 / 274.7 / 1024.3 us (131 GB/s) |
| mode 1, 4K / 16K / 64K | 95.5 / 346.7 / 1272.7 us | 67.8 / 281.8 / 1039.1 us (162 GB/s) |

(4 heads per warp or PF 2 under the 2-block bound spill and are slower.) Accuracy vs double precision
(test_attention, every mode, positions up to 65535): <= 6.8e-7 as before. Golden 8.605e-4, zero routing flips (decode
rounding changed: v1 6.732e-4); graph == eager; 32K end to end (fresh server, 256 tokens, 2 rounds): decode 51.6 /
52.1 -> 56.5 / 56.2 tok/s (+9%), TTFT unchanged, replies identical for 142 chars then reworded. Promoted
(`G4_GDEC_V2=0` = v1). Short of the 200-300 GB/s goal: per-position dependency chains (5-step shuffle reductions per
head, exp, rope) with ~4 warps per scheduler remain; the next step is a tensor-core decode kernel (8 query heads as an
MMA tile, fp16 operands as in prefill: error ~3e-4 instead of ~5e-7).

Full regression (release, v2 default): unit tests pass, golden 8.605e-4 / 0 flips, graph == eager, server == CLI,
held-out decode mean 78.8 tok/s (chat length: global attention is a small share), CLI TTFT 553 / 909 / 1405 ms at 284 /
1064 / 2624 tokens (single cold runs; prefill code unchanged in this campaign).

## Adaptive expert cache (decode) — promoted

`engine/moe/adaptive_cache.{h,cpp}` (policy, reusable) + Model::adapt_apply / adapt_end_token. The 256 least-used
static slots become dynamic (their initial experts also get pinned host copies so they can run on the CPU once
evicted). Decayed LFU: every routed expert +1, all scores x0.95 per token; after each token at most 2 experts that just
ran on the CPU replace the coldest dynamic slot if hotter. Slot maps change only between tokens (CPU and GPU agree for
a whole token); the 3.35 MB copy runs on its own stream during the next token and goes live at the start of the token
after that (fixed lag, so results do not depend on copy timing: graph == eager, server == CLI). Prefill publishes
everything in flight first. The server warm-up does not train it. `--adaptive N` (0 = off), `--adaptive-uploads U`.

First implementation published uploads through one shared event that every token re-armed, so almost none ever went
live (-10% CPU reads, no speed-up); per-batch events fixed it.

Held-out prompts x 256 tokens, alternating rounds (CLI, default ctx 8192, 1489 GPU experts):

| config | CPU experts / layer-token | decode tok/s (round 1 / 2) | mean TTFT |
|---|---|---|---|
| off | 2.327 | 68.0 / 65.6 | 161 / 217* ms |
| 256 slots, 2 uploads/token (default) | 1.447 (-38%) | 75.8 / 75.9 | 154 / 167 ms |
| 512 slots, 2 uploads | 1.382 | 74.2 / 76.1 | 160 / 168 ms |
| 256 slots, 4 uploads | 1.394 | 72.0 / 72.0 | 161 / 160 ms |
| 512 slots, 4 uploads | 1.224 (-47%) | 73.1 / 74.6 | 177 / 166 ms |

(*noisy run.) The measured reduction matches the trace simulation (-37.5% for 256 x 2). More slots / uploads cut CPU
reads further but do not decode faster: each upload is itself a 3.35 MB RAM read (over PCIe), and the dynamic slots
come out of the static tail. TTFT unchanged.

## Where a decode token's 14.5 ms went (before the adaptive cache; superseded by "Decode bottleneck study" above)

- CPU experts (non-resident, ~2 per layer): ~6.7 ms, at the RAM bandwidth limit
- GPU serial path per layer (attention + router, ~13 small kernels) + combine: ~6 ms total
- LM head: 1.9 ms (605 MB of 6-bit weights at 315 GB/s)

## Next

Done since this list was first written: batched + layer-major prefill, fp16 KV, fused decode chain, persistent server,
tensor-core prefill attention. Remaining levers (decode and short-prompt TTFT are both bound by reading non-resident
experts from single-channel RAM):
1. Adaptive expert cache: the static cache is chosen from global calibration counts; within one conversation expert
   usage is skewed further (consecutive-token locality, topic). Re-assign some GPU slots to the conversation's hot
   non-resident experts (small async uploads while decoding). Simulated (tools/sim_adaptive_cache.py on a 2048-token
   held-out decode trace, static cache 1464): static 2.39 CPU experts / layer-token; decayed-LFU with D dynamic slots
   (taken from the static tail) and U uploads per token: D=128 U=1 1.69 (-29%), D=256 U=2 1.50 (-37%, 6.7 MB/token
   upload), D=512 U=4 1.28 (-47%); LRU is much worse (D=256 U=2: -12%). Implemented (see "Adaptive expert cache").
2. Short-prompt TTFT (~140 ms for 23 tokens) is the union of non-resident experts over the prompt, read from RAM /
   streamed over PCIe; same lever as 1.
