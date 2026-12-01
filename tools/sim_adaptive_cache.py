"""Simulate an adaptive GPU expert cache on a decode routing trace.

The static cache holds the top-`cap` experts by calibration count. Variant: the top (cap - D) stay static and D slots
are dynamic (per conversation): a non-resident expert is computed on the CPU as today and then uploaded to a dynamic
slot (at most U uploads per token, done before the next token), evicting by LRU or by decayed frequency (LFU).
Reports CPU experts per layer-token (what decode reads from RAM) and uploads per token (PCIe / RAM traffic).

Usage: sim_adaptive_cache.py trace.txt expert_counts.txt cap
  trace: G4_TRACE_ROUTING output (one line per decode step and layer: "layer id:resident x8").
"""
import sys
from collections import OrderedDict

trace_path, counts_path, cap = sys.argv[1], sys.argv[2], int(sys.argv[3])
counts = [int(x) for line in open(counts_path) for x in line.split()]
E = 128
order = sorted(range(len(counts)), key=lambda i: (-counts[i], i))  # == stable sort by count desc
rank = {k: r for r, k in enumerate(order)}

# tokens: list of per-token lists of (layer, [experts])
tokens, cur, check_bad = [], [], 0
for line in open(trace_path):
    p = line.split()
    l = int(p[0])
    ids = []
    for t in p[1:]:
        e, res = t.split(":")
        ids.append(int(e))
        check_bad += (rank[l * E + int(e)] < cap) != (res == "1")
    cur.append((l, ids))
    if l == 29:
        tokens.append(cur)
        cur = []
print(f"{len(tokens)} decode tokens; resident flags inconsistent with top-{cap}: {check_bad}")


def simulate(D, U, policy, decay=0.95):
    static_cap = cap - D
    dyn = OrderedDict()   # key -> score (LFU) ; order = recency (LRU)
    freq = {}             # decayed frequency of every expert seen
    misses = uploads = 0
    for tok in tokens:
        pending = []
        for l, ids in tok:
            for e in ids:
                k = l * E + e
                if policy == "lfu":
                    freq[k] = freq.get(k, 0.0) + 1.0
                if rank[k] < static_cap:
                    continue
                if k in dyn:
                    dyn.move_to_end(k)
                    continue
                misses += 1
                pending.append(k)
        if policy == "lfu":  # decay once per token
            for k in list(freq):
                freq[k] *= decay
                if freq[k] < 1e-3:
                    del freq[k]
        if D == 0:
            continue
        # uploads after this token: the most recent misses (LRU) or the hottest misses (LFU)
        if policy == "lfu":
            pending.sort(key=lambda k: -freq.get(k, 0.0))
        else:
            pending.reverse()
        done = 0
        for k in pending:
            if done >= U or k in dyn:
                continue
            if len(dyn) >= D:
                if policy == "lfu":
                    victim = min(dyn, key=lambda x: freq.get(x, 0.0))
                    if freq.get(victim, 0.0) >= freq.get(k, 0.0):
                        continue  # not hotter than anything cached
                else:
                    victim = next(iter(dyn))
                del dyn[victim]
            dyn[k] = 1
            uploads += 1
            done += 1
    n = len(tokens)
    return misses / (n * 30), uploads / n


base, _ = simulate(0, 0, "lru")
print(f"static top-{cap}: {base:.3f} CPU experts / layer-token")
for policy in ("lru", "lfu"):
    for D in (64, 128, 256, 512):
        for U in (1, 2, 4, 8):
            m, u = simulate(D, U, policy)
            print(f"  {policy}  D={D:4d} U={U}: {m:.3f} CPU experts / layer-token ({m / base - 1:+.1%})  "
                  f"uploads {u:.2f} / token ({u * 3.35:.1f} MB)")
