"""Expert-residency study on recorded conversations (tools/trace_routing output): VRAM capacity, cache initialization
from the prompt's routing, and future-aware oracles. Offline, no GPU. The single-trace tool is sim_expert_cache.py.

Usage: sim_expert_study.py TRACE_DIR COUNTS [--slots 1458] [--dynamic 256]
  TRACE_DIR/conv_*.txt: "prompt N" + N lines, "decode M" + M lines; a line = 30 layers x 8 routed expert ids
  COUNTS: calibration counts (calib/expert_counts.txt); static cache = top (slots - dynamic) by count

Each conversation's decode is simulated from a fresh decode state (as after a prefill), with the engine's constraints:
dynamic slots (VRAM), <= U uploads per token, an upload decided after token t is usable from token t+2, an eviction
takes effect at t+1. Latency model per layer (us, from tools/profile_decode): post-router segment =
max(GPU 51.5 + 13.5 x resident experts, CPU 19 + 112 x CPU experts if any); "exposed CPU" = the part of the CPU path
the GPU waits for (sum over layers of max(0, CPU - GPU)); each upload adds 20 us of RAM contention.
Initial dynamic set (before the first decode token; how it gets there is reported as `init uploads`):
  calib          the calibration tail (engine today)
  prompt         most-routed non-static experts of the prompt
  prompt-recency the same with weights decay^(distance from the prompt end)
  hybrid(l)      prompt frequency + l x calibration frequency (both normalised)
  seeded         prompt init + LFU scores seeded with the prompt counts (engine policy continues from them)
  future         most-used non-static experts of the next 64 decode tokens (oracle bound for initialisation)
"""
import sys
from bisect import bisect_left
from collections import defaultdict
from glob import glob

E, L, K = 128, 30, 8
GPU_DENSE_US, GPU_EXPERT_US = 51.5, 13.5
CPU_FIXED_US, CPU_EXPERT_US, HANDOFF_US = 10.0, 112.0, 9.0
UPLOAD_PENALTY_US = 20.0
EXPERT_MB = 3.19  # stride (MiB)


def opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


trace_dir, counts_path = sys.argv[1], sys.argv[2]
SLOTS, DYN = opt("--slots", 1458), opt("--dynamic", 256)
counts = [int(x) for line in open(counts_path) for x in line.split()]
order = sorted(range(len(counts)), key=lambda i: (-counts[i], i))
rank = {k: r for r, k in enumerate(order)}
calib_total = float(sum(counts))


def load(path):
    conv, cur, n = {}, None, 0
    for line in open(path):
        p = line.split()
        if p[0] in ("prompt", "decode"):
            cur = p[0]
            conv[cur] = []
            continue
        ids = list(map(int, p))
        conv[cur].append([[l * E + ids[l * K + j] for j in range(K)] for l in range(L)])
    return conv


convs = []
for f in sorted(glob(f"{trace_dir}/conv_*.txt"), key=lambda s: int(s.split("_")[-1].split(".")[0])):
    c = load(f)
    convs.append((f.split("/")[-1], c["prompt"], c["decode"]))
print(f"{len(convs)} conversations: prompt tokens {[len(c[1]) for c in convs]}, decode tokens {len(convs[0][2])} each")


def layer_cost(n_cpu, n_gpu):
    gpu = GPU_DENSE_US + GPU_EXPERT_US * n_gpu
    cpu = HANDOFF_US + CPU_FIXED_US + CPU_EXPERT_US * n_cpu if n_cpu else 0.0
    return max(gpu, cpu), max(0.0, cpu - gpu)


def init_set(kind, prompt, decode, static_cap, D, lam=1.0, decay=0.98):
    tail = [k for k in order[static_cap: static_cap + D]]
    if kind == "calib":
        return set(tail)
    score = defaultdict(float)
    if kind == "future":
        for tok in decode[:64]:
            for ids in tok:
                for k in ids:
                    score[k] += 1.0
    else:
        n = len(prompt)
        for t, tok in enumerate(prompt):
            w = decay ** (n - 1 - t) if kind == "prompt-recency" else 1.0
            for ids in tok:
                for k in ids:
                    score[k] += w
        if kind == "hybrid":
            tot = sum(score.values()) or 1.0
            for k in list(score):
                score[k] /= tot
            for k in order[static_cap: static_cap + 4 * D]:
                score[k] += lam * counts[k] / calib_total
    cand = sorted((k for k in score if rank[k] >= static_cap), key=lambda k: (-score[k], rank[k]))[:D]
    # fill the rest with the calibration tail
    s = set(cand)
    for k in tail:
        if len(s) >= D:
            break
        s.add(k)
    return s


def simulate(decode, static_cap, D, dyn0, policy="lfu", U=2, decay=0.95, H=32, seed=None):
    uses = defaultdict(list)
    for t, tok in enumerate(decode):
        for ids in tok:
            for k in ids:
                if not uses[k] or uses[k][-1] != t:
                    uses[k].append(t)

    def win(k, a, b):
        u = uses.get(k)
        return bisect_left(u, b) - bisect_left(u, a) if u else 0

    dyn = set(dyn0)
    inflight = []
    score = defaultdict(float, seed or {})
    cpu = post = exposed = uploads = 0.0
    T = len(decode)
    for t, tok in enumerate(decode):
        live = [k for (w, k) in inflight if w <= t]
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
            cpu += n_cpu
            p, e = layer_cost(n_cpu, K - n_cpu)
            post += p
            exposed += e
        if D == 0 or policy == "static":
            continue
        pending = {k for (_, k) in inflight}
        chosen = []
        if policy == "lfu":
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
        else:  # window oracle with prefetch
            cand = [k for k in uses if rank[k] >= static_cap and k not in dyn and k not in pending]
            val = {k: win(k, t + 2, t + 2 + H) for k in cand}
            cand = sorted((k for k in cand if val[k] > 0), key=lambda k: (-val[k], k))
            dv = {x: win(x, t + 1, t + 1 + H) for x in dyn}
            for k in cand:
                if len(chosen) >= U:
                    break
                victim = min(dv, key=lambda x: (dv[x], x))
                if dv[victim] >= val[k]:
                    break
                del dv[victim]
                dyn.discard(victim)
                chosen.append(k)
        for k in chosen:
            inflight.append((t + 2, k))
        uploads += len(chosen)
        post += UPLOAD_PENALTY_US * len(chosen)
        if policy == "lfu":
            for k in score:
                score[k] *= decay
    return cpu / (T * L), post / T, exposed / T, uploads / T


def study(name, extra=0, extra_as="dynamic", init="calib", policy="lfu", U=2, lam=1.0, seed=False, rdecay=0.98):
    static_cap = SLOTS - DYN + (extra if extra_as == "static" else 0)
    D = DYN + (extra if extra_as == "dynamic" else 0)
    tot = [0.0] * 4
    init_up = 0
    for _, prompt, decode in convs:
        dyn0 = init_set(init, prompt, decode, static_cap, D, lam=lam, decay=rdecay)
        calib0 = init_set("calib", prompt, decode, static_cap, D)
        init_up += len(dyn0 - calib0)
        sd = None
        if seed:
            sd = defaultdict(float)
            for tok in prompt:
                for ids in tok:
                    for k in ids:
                        sd[k] += 1.0 / max(1, len(prompt)) * 16  # ~16 decode tokens' worth of evidence
        r = simulate(decode, static_cap, D, dyn0, policy=policy, U=U, seed=sd)
        for i in range(4):
            tot[i] += r[i]
    n = len(convs)
    return name, [x / n for x in tot], init_up / n


def show(rows, base=None):
    print(f"  {'configuration':46s} {'CPU exp/layer':>13s} {'post us/tok':>11s} {'exposed CPU us':>14s} "
          f"{'uploads/tok':>11s} {'init uploads':>12s} {'vs base':>8s}")
    for name, (cpu, post, exp, up), iu in rows:
        b = base if base is not None else rows[0][1][1]
        print(f"  {name:46s} {cpu:13.3f} {post:11.0f} {exp:14.0f} {up:11.2f} {iu:12.1f} {post - b:+8.0f}")


print("\n== 1. capacity: extra VRAM as expert slots (engine policy LFU U2, calibration init)")
rows = [study("today: 1458 slots (256 dynamic)")]
for mb in (64, 128, 256, 384, 512):
    x = int(mb / EXPERT_MB)
    rows.append(study(f"+{mb} MB = +{x} slots as dynamic", x, "dynamic"))
    rows.append(study(f"+{mb} MB = +{x} slots as static (calib rank)", x, "static"))
rows.append(study("static only (no adaptive cache)", 0, "dynamic", policy="static"))
show(rows)

print("\n== 2. initialization of the dynamic slots from the prompt (LFU U2 continues from there)")
base = study("calib init (engine today)")
rows = [base,
        study("prompt frequency", init="prompt"),
        study("prompt, recency-weighted (0.98/token)", init="prompt-recency", rdecay=0.98),
        study("prompt, recency-weighted (0.90/token)", init="prompt-recency", rdecay=0.90),
        study("hybrid prompt + 0.5 x calibration", init="hybrid", lam=0.5),
        study("hybrid prompt + 2 x calibration", init="hybrid", lam=2.0),
        study("prompt init + LFU scores seeded", init="prompt", seed=True),
        study("future init (next 64 tokens; oracle bound)", init="future"),
        study("oracle policy (window H32 U2), calib init", policy="window"),
        study("oracle policy (window H32 U2), prompt init", init="prompt", policy="window"),
        study("+344 MB prefill arena (+107 dyn), prompt init", 107, "dynamic", init="prompt"),
        study("+344 MB prefill arena (+107 dyn), calib init", 107, "dynamic")]
show(rows)

print("\n== per conversation: calib vs prompt init (+0 MB)")
for name, prompt, decode in convs:
    static_cap, D = SLOTS - DYN, DYN
    a = simulate(decode, static_cap, D, init_set("calib", prompt, decode, static_cap, D))
    b = simulate(decode, static_cap, D, init_set("prompt", prompt, decode, static_cap, D))
    print(f"  {name:12s} prompt {len(prompt):5d} tok: CPU/layer {a[0]:.3f} -> {b[0]:.3f}, post {a[1]:.0f} -> {b[1]:.0f} us")
