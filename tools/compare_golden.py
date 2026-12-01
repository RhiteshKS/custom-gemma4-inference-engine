"""Compare an engine layer dump (g4 --dump) with the numpy reference's golden activations.

Usage: compare_golden.py golden.npz engine_dump.bin
Dump format: int32 [T, L, H] header, then float32 hidden states ordered token-major: [T][L][H].
"""
import sys

import numpy as np

golden = np.load(sys.argv[1])
raw = open(sys.argv[2], "rb").read()
T, L, H = (int(v) for v in np.frombuffer(raw[:12], dtype=np.int32))
nf = T * L * H
eng = np.frombuffer(raw[12:12 + 4 * nf], dtype=np.float32).reshape(T, L, H)
topk = None
if len(raw) > 12 + 4 * nf:
    topk = np.frombuffer(raw[12 + 4 * nf:], dtype=np.int32).reshape(T, L, -1)

worst = 0.0
worst_same = 0.0  # over tokens whose routing matched the reference at every layer so far
flipped = np.zeros(T, dtype=bool)
n_flips = 0
print(f"{'layer':>5} {'rel L2 (worst token)':>22} {'rel L2 (mean)':>14} {'cosine (min)':>13} {'routing diffs':>14}")
for l in range(L):
    ref = golden[f"layer{l}"]  # [T, H]
    e = eng[:, l, :]
    rel = np.linalg.norm(e - ref, axis=1) / np.linalg.norm(ref, axis=1)
    cos = np.sum(e * ref, axis=1) / (np.linalg.norm(e, axis=1) * np.linalg.norm(ref, axis=1))
    worst = max(worst, rel.max())
    rd = ""
    if topk is not None:
        g = golden[f"layer{l}.topk"]
        # tokens whose selected expert *set* differs from the reference (near-tie flips from rounding)
        diff = np.array([set(topk[t, l]) != set(g[t]) for t in range(T)])
        rd = int(diff.sum())
        n_flips += rd
        flipped |= diff
    ok = ~flipped
    if ok.any():
        worst_same = max(worst_same, rel[ok].max())
    print(f"{l:5d} {rel.max():22.3e} {rel.mean():14.3e} {cos.min():13.6f} {rd!s:>14}")
print(f"worst relative error over all layers/tokens: {worst:.3e}")
if topk is not None:
    print(f"worst relative error, tokens with identical routing so far: {worst_same:.3e}  "
          f"(routing flips: {n_flips}, tokens affected: {int(flipped.sum())})")
