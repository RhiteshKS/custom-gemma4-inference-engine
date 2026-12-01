"""Expert-usage statistics from `g4 --stats`: hit rate of a global most-used cache vs its size.

Usage: analyze_counts.py counts.txt [held_out_counts.txt]
With a second file, the cache is chosen on the first and evaluated on the second (generalisation).
"""
import sys

import numpy as np

c = np.loadtxt(sys.argv[1], dtype=np.int64)  # [30, 128]
ev = np.loadtxt(sys.argv[2], dtype=np.int64) if len(sys.argv) > 2 else c
L, E = c.shape
print(f"{c.sum() // 8 // L} tokens; activations per layer {c.sum(1)[0]}")
order = np.argsort(-c.reshape(-1), kind="stable")
flat_ev = ev.reshape(-1)
tot = flat_ev.sum()
for cap in [384, 768, 1000, 1150, 1300, 1450, 1600, 1920, 2400, 3840]:
    hit = flat_ev[order[:cap]].sum() / tot
    print(f"cache {cap:5d} experts ({cap / (L * E):5.1%} of all, {cap * 3.346 / 1000:5.2f} GB): hit rate {hit:6.1%}"
          f"  -> CPU reads {8 * (1 - hit):.2f} experts/layer")
# skew per layer: share of activations taken by the top 32 of 128 experts
top32 = np.sort(c, axis=1)[:, ::-1][:, :32].sum(1) / c.sum(1)
print("per-layer share of top-32 experts:", " ".join(f"{v:.2f}" for v in top32))
never = (c == 0).sum()
print(f"experts never selected: {never} of {L * E}")
