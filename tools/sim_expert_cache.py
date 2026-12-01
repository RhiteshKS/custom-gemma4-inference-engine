"""Expert-cache policies vs. future-aware oracles on a recorded decode routing trace (offline, no GPU).

Usage: sim_expert_cache.py TRACE COUNTS GPU_SLOTS [--dynamic D] [--json]
  TRACE:     G4_TRACE_ROUTING output of a decode ("layer id:resident x8" per token and layer; profile_decode --trace)
  COUNTS:    calibration counts (calib/expert_counts.txt): the static cache = the top GPU_SLOTS experts
  GPU_SLOTS: GPU expert slots of the run (the "GPU expert cache: N of 3840" line)

Engine constraints modelled for every policy:
  - D dynamic slots (VRAM): the D least-used static slots, initially holding their static experts
  - upload budget: U per token (optionally a token bucket up to `burst`)
  - publication delay: an upload chosen after token t is usable from token t+2; the evicted expert is gone from t+1
Policies: static only; decayed LFU (engine default, + burst / margin variants); oracles that know the future:
  belady-demand   (uploads only experts that just missed, Belady admission / eviction by next use)
  belady-prefetch (may upload any expert ahead of its use, soonest next use first)
  belady-unlimited (prefetch oracle with an unlimited upload budget: the capacity bound)
Latency model (per layer, us; constants from tools/profile_decode on this machine): the post-router segment takes
max(GPU dense MLP + resident experts, CPU handoff + CPU experts); each upload costs CPU experts `UPLOAD_PENALTY_US`
of extra RAM contention (0 for CPU-idle copies).
"""
import json
import sys
from bisect import bisect_left
from collections import defaultdict

E, L = 128, 30
GPU_DENSE_US, GPU_EXPERT_US = 51.5, 13.5          # dense MLP; per resident expert (moe_gpu)
CPU_FIXED_US, CPU_EXPERT_US, HANDOFF_US = 10.0, 112.0, 9.0
UPLOAD_PENALTY_US = 20.0                           # ~20% slower CPU experts during a ~0.2 ms copy (bench_cpu_expert)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
trace_path, counts_path, gpu_slots = args[0], args[1], int(args[2])
D = 256
if "--dynamic" in sys.argv:
    D = int(sys.argv[sys.argv.index("--dynamic") + 1])
counts = [int(x) for line in open(counts_path) for x in line.split()]
order = sorted(range(len(counts)), key=lambda i: (-counts[i], i))
rank = {k: r for r, k in enumerate(order)}
static_cap = gpu_slots - D
initial_dyn = order[static_cap:gpu_slots]

tokens, cur = [], []
for line in open(trace_path):
    p = line.split()
    l = int(p[0])
    cur.append([l * E + int(t.split(":")[0]) for t in p[1:]])
    if l == L - 1:
        tokens.append(cur)
        cur = []
T = len(tokens)
uses = defaultdict(list)  # key -> sorted token indices of use
for t, tok in enumerate(tokens):
    for ids in tok:
        for k in ids:
            if not uses[k] or uses[k][-1] != t:
                uses[k].append(t)
ptr = {}


def next_use(k, t):
    """first token index >= t where k is used (T + 1 if never)"""
    u = uses.get(k)
    if not u:
        return T + 1
    i = ptr.get(k, 0)
    while i < len(u) and u[i] < t:
        i += 1
    ptr[k] = i
    return u[i] if i < len(u) else T + 1


def window_uses(k, a, b):
    """number of tokens in [a, b) that use k"""
    u = uses.get(k)
    return bisect_left(u, b) - bisect_left(u, a) if u else 0


def layer_cost(n_cpu, n_gpu):
    gpu = GPU_DENSE_US + GPU_EXPERT_US * n_gpu
    cpu = HANDOFF_US + CPU_FIXED_US + CPU_EXPERT_US * n_cpu if n_cpu else 0.0
    return max(gpu, cpu)


def run(policy, U=2, burst=0, margin=0.0, decay=0.95, idle=False, H=32):
    ptr.clear()
    dyn = set(initial_dyn) if D else set()
    inflight = []  # (live_from_token, key)
    score = defaultdict(float)
    bucket = 0.0
    cpu_total = post_total = uploads = 0
    penalty = 0.0 if idle else UPLOAD_PENALTY_US
    for t, tok in enumerate(tokens):
        # uploads chosen after token t-2 go live now
        live = [k for (when, k) in inflight if when <= t]
        inflight = [(w, k) for (w, k) in inflight if w > t]
        dyn.update(live)
        missed = []
        for ids in tok:
            n_cpu = 0
            for k in ids:
                score[k] += 1.0
                if rank[k] < static_cap or k in dyn:
                    continue
                n_cpu += 1
                missed.append(k)
            cpu_total += n_cpu
            post_total += layer_cost(n_cpu, len(ids) - n_cpu)
        if D == 0 or policy == "static":
            continue
        pending = {k for (_, k) in inflight}
        bucket = min(max(burst, U), bucket + U) if U < 10**6 else 10**9
        budget = int(bucket)
        chosen = []
        if policy == "lfu":
            cand = sorted(set(missed), key=lambda k: (-score[k], k))
            for k in cand:
                if len(chosen) >= budget:
                    break
                if k in pending or k in dyn:
                    continue
                victim = min(dyn, key=lambda x: (score[x], x)) if dyn else None
                if victim is None or score[victim] + margin >= score[k]:
                    break
                dyn.discard(victim)
                chosen.append(k)
        elif policy.startswith("window"):
            # bandwidth-aware oracle: upload the experts with the most uses in the next H tokens (from when they go
            # live), evicting the dynamic expert with the fewest uses in its next H tokens
            cand = set(missed) if policy == "window-demand" else {k for k in uses if rank[k] >= static_cap}
            cand = [k for k in cand if k not in dyn and k not in pending]
            val = {k: window_uses(k, t + 2, t + 2 + H) for k in cand}
            cand = sorted((k for k in cand if val[k] > 0), key=lambda k: (-val[k], k))
            dyn_val = {x: window_uses(x, t + 1, t + 1 + H) for x in dyn}
            for k in cand:
                if len(chosen) >= budget:
                    break
                if len(dyn) + len(pending) + len(chosen) < D:
                    chosen.append(k)
                    continue
                victim = min(dyn_val, key=lambda x: (dyn_val[x], x))
                if dyn_val[victim] + margin >= val[k]:
                    break
                del dyn_val[victim]
                dyn.discard(victim)
                chosen.append(k)
        else:  # Belady variants: keep the experts used soonest
            if policy == "belady-demand":
                cand = set(missed)
            else:  # any non-static expert used again
                cand = {k for k in uses if rank[k] >= static_cap}
            cand = [k for k in cand if k not in dyn and k not in pending]
            nu = {k: next_use(k, t + 2) for k in cand}
            cand = [k for k in cand if nu[k] <= T]
            want = budget if budget < 10**6 else len(cand)
            best = sorted(cand, key=lambda k: (nu[k], k))[: max(0, want)]
            dyn_nu = {x: next_use(x, t + 1) for x in dyn}
            for k in best:
                if len(dyn) + len(pending) + len(chosen) < D:
                    chosen.append(k)
                    continue
                if not dyn_nu:
                    break
                victim = max(dyn_nu, key=lambda x: (dyn_nu[x], x))
                if dyn_nu[victim] <= nu[k]:
                    break
                del dyn_nu[victim]
                dyn.discard(victim)
                chosen.append(k)
        for k in chosen:
            inflight.append((t + 2, k))
        bucket -= len(chosen)
        uploads += len(chosen)
        post_total += penalty * len(chosen)
        if policy == "lfu":
            for k in score:
                score[k] *= decay
    return {"cpu_per_layer": cpu_total / (T * L), "uploads_per_token": uploads / T,
            "post_us_per_token": post_total / T}


configs = [("static", "static", {}), ("lfu U1", "lfu", {"U": 1}), ("lfu U2 (engine default)", "lfu", {"U": 2}),
           ("lfu U2 burst8", "lfu", {"U": 2, "burst": 8}), ("lfu U2 idle copies", "lfu", {"U": 2, "idle": True}),
           ("lfu U4 idle copies", "lfu", {"U": 4, "idle": True}), ("lfu U2 margin0.5", "lfu", {"U": 2, "margin": 0.5}),
           ("lfu U2 margin1", "lfu", {"U": 2, "margin": 1.0}),
           ("belady-demand U2", "belady-demand", {"U": 2}), ("belady-prefetch U1", "belady-prefetch", {"U": 1}),
           ("belady-prefetch U2", "belady-prefetch", {"U": 2}), ("belady-prefetch U4", "belady-prefetch", {"U": 4}),
           ("belady-unlimited", "belady-prefetch", {"U": 10**9, "idle": True})]
for H in (8, 32, 128):
    configs.append((f"window-demand U2 H{H}", "window-demand", {"U": 2, "H": H}))
for U in (1, 2, 4):
    for H in (8, 32, 128):
        configs.append((f"window-prefetch U{U} H{H}", "window-prefetch", {"U": U, "H": H}))
print(f"{T} decode tokens, {gpu_slots} GPU slots ({D} dynamic), static top-{static_cap}")
print(f"{'policy':28s} {'CPU experts/layer':>18s} {'uploads/token':>14s} {'post-router us/token':>21s} {'vs static':>10s}")
results = {}
base = None
for name, pol, kw in configs:
    r = run(pol, **kw)
    results[name] = r
    base = base or r["post_us_per_token"]
    print(f"{name:28s} {r['cpu_per_layer']:18.3f} {r['uploads_per_token']:14.2f} {r['post_us_per_token']:21.0f} "
          f"{r['post_us_per_token'] - base:+10.0f}")
if "--json" in sys.argv:
    print(json.dumps(results))
