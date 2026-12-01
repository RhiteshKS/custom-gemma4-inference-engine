"""Projection-level expert residency: do whole-expert slots or per-projection slots (down only) give the shorter decode
critical path under the same VRAM and upload budget? Offline, on recorded conversations (tools/trace_routing).

Usage: sim_projection.py TRACE_DIR COUNTS [--slots 1461] [--dynamic 364]
Static part: the top (slots - dynamic) experts by calibration count, whole. The dynamic budget (dynamic x expert bytes;
364 = 256 adaptive + 108 arena slots) holds either
  whole  : `dynamic` whole experts (decayed LFU, <= 2 uploads / token: the engine today)
  down   : the down projections (1/3 of an expert) of 3 x dynamic experts (decayed LFU over experts, <= 6 uploads of a
           down projection per token = the same upload bytes)
Per layer critical path after the router (us; constants from tools/profile_decode):
  GPU  = 51.5 dense + 13.5 per whole resident expert + 4.5 per resident down projection
  CPU  = 19 + 112 per CPU expert, or + 75 (gate/up only, 2/3) for an expert whose down projection is resident
  whole experts only: max(GPU, CPU)
  split experts present: max(GPU without the split downs, CPU + 8 handoff) + 4.5 x split + 6 (extra launch / sync):
  their down projections can only run after the CPU has computed and returned their gate/up activations.
"""
import sys
from collections import defaultdict
from glob import glob

E, L, K = 128, 30, 8


def opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


trace_dir, counts_path = sys.argv[1], sys.argv[2]
SLOTS, DYN = opt("--slots", 1461), opt("--dynamic", 364)
counts = [int(x) for line in open(counts_path) for x in line.split()]
order = sorted(range(len(counts)), key=lambda i: (-counts[i], i))
rank = {k: r for r, k in enumerate(order)}
static_cap = SLOTS - DYN


def load(path):
    conv, cur = {}, None
    for line in open(path):
        p = line.split()
        if p[0] in ("prompt", "decode"):
            cur = p[0]
            conv[cur] = []
            continue
        ids = list(map(int, p))
        conv[cur].append([[l * E + ids[l * K + j] for j in range(K)] for l in range(L)])
    return conv["decode"]


convs = [load(f) for f in sorted(glob(f"{trace_dir}/conv_*.txt"))]


def run(decode, mode, decay=0.95):
    cap = DYN if mode == "whole" else 3 * DYN
    U = 2 if mode == "whole" else 6
    dyn = set(order[static_cap: static_cap + cap]) if mode == "whole" else set(order[static_cap: static_cap + cap])
    score = defaultdict(float)
    inflight = []
    post = cpu_exp = 0.0
    for t, tok in enumerate(decode):
        dyn.update(k for (w, k) in inflight if w <= t)
        inflight = [(w, k) for (w, k) in inflight if w > t]
        missed = []
        for ids in tok:
            n_gpu = n_cpu = n_split = 0
            for k in ids:
                score[k] += 1.0
                if rank[k] < static_cap or (mode == "whole" and k in dyn):
                    n_gpu += 1
                elif mode == "down" and k in dyn:
                    n_split += 1
                else:
                    n_cpu += 1
                    missed.append(k)
            cpu_exp += n_cpu + n_split * 2 / 3
            gpu = 51.5 + 13.5 * n_gpu
            cpu = (19 + 112 * n_cpu + 75 * n_split) if (n_cpu or n_split) else 0.0
            if n_split:
                post += max(gpu, cpu + 8) + 4.5 * n_split + 6
            else:
                post += max(gpu, cpu)
        pending = {k for (_, k) in inflight}
        chosen = []
        for k in sorted(set(missed), key=lambda k: (-score[k], k)):
            if len(chosen) >= U:
                break
            if k in pending or k in dyn:
                continue
            victim = min(dyn, key=lambda x: (score[x], x))
            if score[victim] >= score[k]:
                break
            dyn.discard(victim)
            chosen.append(k)
        inflight += [(t + 2, k) for k in chosen]
        post += 20.0 * len(chosen) * (1 if mode == "whole" else 1 / 3)
        for k in score:
            score[k] *= decay
    T = len(decode)
    return post / T, cpu_exp / (T * L)


for mode in ("whole", "down"):
    p = c = 0.0
    for d in convs:
        a, b = run(d, mode)
        p += a
        c += b
    print(f"{mode:6s}: post-router {p / len(convs):7.0f} us/token, CPU expert-equivalents per layer {c / len(convs):.3f}")
