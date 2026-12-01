"""Expert reuse across consecutive decode tokens (does speculative verification amortise CPU expert reads?).

Input: a G4_TRACE_ROUTING file (lines: layer id:resident x8, one line per layer per decode step).
For windows of k consecutive tokens, reports the mean number of distinct NON-resident experts per layer
(what the CPU must read when verifying k tokens at once) vs. k x the single-token mean.
"""
import sys
from collections import defaultdict

steps = defaultdict(list)  # layer -> list of per-token sets of non-resident experts
for line in open(sys.argv[1]):
    parts = line.split()
    l = int(parts[0])
    nonres = {int(p.split(":")[0]) for p in parts[1:] if p.endswith(":0")}
    steps[l].append(nonres)
L = len(steps)
n = min(len(v) for v in steps.values())
print(f"{n} decode tokens x {L} layers")
single = sum(len(s) for l in steps for s in steps[l][:n]) / (n * L)
print(f"k=1: {single:.2f} non-resident experts / layer / token")
for k in (2, 3, 4, 5, 6, 8):
    tot, cnt = 0, 0
    for l in steps:
        for i in range(0, n - k + 1):
            u = set().union(*steps[l][i:i + k])
            tot += len(u)
            cnt += 1
    union = tot / cnt
    print(f"k={k}: union {union:5.2f} vs {k * single:5.2f} if independent  -> {union / k:.2f} per token "
          f"({union / (k * single):.0%} of the independent cost)")
