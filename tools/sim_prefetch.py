"""Next-layer expert prediction + prefetch, and score-based cache priorities, on recorded decodes (offline, no GPU).

Ideas from HybriMoE / SMoE (predict the next layer's experts and upload them ahead) and HybriMoE's score-based cache
("MRS": rank experts by the router probabilities of the top 2k candidates, not by how often they were chosen).

Usage: sim_prefetch.py TRACE_DIR GGUF COUNTS --slots N [--dynamic D] [--convs 0,1,..] [--pre-us 120]
  TRACE_DIR: tools/trace_routing --layers 1 output (conv_i.txt routing, conv_i.rin router inputs, conv_i.xo layer
             outputs; float32 [M][30][2816])
  GGUF:      the model file (router weights blk.l.ffn_gate_inp.{weight,scale} are F32)
  COUNTS:    calibration counts: the static cache = top (N - D) experts
  --slots N: GPU expert slots of the run (static + dynamic), --dynamic D: dynamic (adaptive) slots

Engine model (constants from tools/profile_decode, as in tools/sim_expert_cache.py): per layer a pre-router GPU segment
(attention, router: --pre-us) then max(GPU dense + 13.5 us x resident experts, handoff + CPU experts x 112 us).
Adaptive cache: decayed LFU (0.95 / token), 2 uploads / token, live 2 tokens after the decision, +20 us of RAM contention
per upload. Prefetch: a predicted non-resident expert is copied over PCIe (3.35 MB, 210 us) into a staging slot; it
counts as a GPU expert when it was predicted right, and costs RAM contention for the part of the copy that overlaps the
CPU experts. Prediction sources for layer l: x1 = router_l(output of layer l-1) (known when layer l starts: the copy
overlaps layer l's attention), r1 = router_l(router input of layer l-1) (known at layer l-1's router: the copy also
overlaps layer l-1's experts), r2 = router_l(router input of layer l-2), oracle = the true routing.
"""
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf import GGUF  # noqa: E402

E, L, H, K = 128, 30, 2816, 8
GPU_DENSE_US, GPU_EXPERT_US = 51.5, 13.5
CPU_FIXED_US, CPU_EXPERT_US, HANDOFF_US = 10.0, 112.0, 9.0
UPLOAD_PENALTY_US = 20.0   # RAM contention of one whole 3.35 MB copy overlapping the CPU experts
UPLOAD_US = 210.0          # one expert over PCIe (16 GB/s in 3.35 MB chunks)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opt = {sys.argv[i][2:]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
trace_dir, gguf_path, counts_path = args[0], args[1], args[2]
SLOTS = int(opt["slots"])
D = int(opt.get("dynamic", 256))
PRE_US = float(opt.get("pre-us", 120))
counts = [int(x) for line in open(counts_path) for x in line.split()]
order = sorted(range(len(counts)), key=lambda i: (-counts[i], i))
rank = {k: r for r, k in enumerate(order)}
static_cap = SLOTS - D
initial_dyn = order[static_cap:SLOTS]

# ---- router weights ----
g = GGUF(gguf_path)
mm = np.memmap(gguf_path, dtype=np.uint8, mode="r")


def f32(name):
    t = g.tensors[name]
    return np.frombuffer(mm[t.offset:t.offset + t.nbytes].tobytes(), dtype=np.float32).reshape(t.shape)


RW = [f32(f"blk.{l}.ffn_gate_inp.weight") for l in range(L)]       # [128, 2816]
RS = [f32(f"blk.{l}.ffn_gate_inp.scale") for l in range(L)]        # [2816]


def router_probs(v, l):
    """softmax router probabilities of layer l for vectors v [T, 2816] (as the engine / tools/reference.py)"""
    rn = v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + 1e-6) * RS[l] * np.float32(H ** -0.5)
    z = rn @ RW[l].T
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


# ---- load conversations ----
convs = sorted(int(f[5:-4]) for f in os.listdir(trace_dir) if f.startswith("conv_") and f.endswith(".rin"))
if "convs" in opt:
    convs = [int(c) for c in opt["convs"].split(",")]
data = []
for c in convs:
    lines = open(f"{trace_dir}/conv_{c}.txt").read().split("\n")
    i = next(j for j, s in enumerate(lines) if s.startswith("decode"))
    M = int(lines[i].split()[1])
    route = np.array([[int(x) for x in lines[i + 1 + t].split()] for t in range(M)]).reshape(M, L, K)
    rin = np.fromfile(f"{trace_dir}/conv_{c}.rin", dtype=np.float32).reshape(M, L, H)
    xo = np.fromfile(f"{trace_dir}/conv_{c}.xo", dtype=np.float32).reshape(M, L, H)
    P = np.stack([router_probs(rin[:, l], l) for l in range(L)], 1)                     # [M, L, 128] true
    preds = {"x1": np.zeros_like(P), "r1": np.zeros_like(P), "r2": np.zeros_like(P)}
    for l in range(1, L):
        preds["x1"][:, l] = router_probs(xo[:, l - 1], l)
        preds["r1"][:, l] = router_probs(rin[:, l - 1], l)
        if l >= 2:
            preds["r2"][:, l] = router_probs(rin[:, l - 2], l)
    del rin, xo
    data.append({"route": route, "P": P, "preds": preds})
    print(f"conversation {c}: {M} decode tokens", flush=True)

# ---- A. validation: recomputed top-8 vs the engine's routing ----
same = tot = 0
for d in data:
    top = np.argsort(-d["P"], axis=-1, kind="stable")[..., :K]
    for t in range(top.shape[0]):
        for l in range(L):
            same += set(top[t, l]) == set(d["route"][t, l])
            tot += 1
print(f"\nA. recomputed router top-8 == engine routing: {same / tot * 100:.2f}% of {tot} (token, layer) pairs")

# ---- B. prediction accuracy (layers >= 1, >= 2 for r2) ----
print("\nB. next-layer prediction: recall of the true 8 experts in the predicted top-m")
print(f"{'source':8s} {'top-8':>7s} {'top-12':>7s} {'top-16':>7s}")
for src in ("x1", "r1", "r2"):
    lo = 2 if src == "r2" else 1
    rec = {8: [0, 0], 12: [0, 0], 16: [0, 0]}
    for d in data:
        pr = np.argsort(-d["preds"][src], axis=-1, kind="stable")
        for m in rec:
            for l in range(lo, L):
                pm = pr[:, l, :m]
                for t in range(pm.shape[0]):
                    rec[m][0] += len(set(pm[t]) & set(d["route"][t, l]))
                    rec[m][1] += K
    print(f"{src:8s} " + " ".join(f"{rec[m][0] / rec[m][1] * 100:6.1f}%" for m in (8, 12, 16)))


# ---- C/D. timeline simulation: adaptive cache (count- or score-based) + optional prefetch ----
LEAD = {"x1": 0, "r1": 1, "r2": 2}  # copies for layer l are issued at layer l's start (x1) or layer l-LEAD's router


def simulate(d, score_mode="lfu", decay=0.95, U=2, pred=None, timing="x1", kmax=0, cand_mode="missed", top_p=16):
    route, P = d["route"], d["P"]
    M = route.shape[0]
    porder = None if pred in (None, "oracle") else np.argsort(-d["preds"][pred], axis=-1, kind="stable")[..., :16]
    lead = LEAD[timing]
    dyn = set(initial_dyn) if D else set()
    inflight = []
    score = defaultdict(float)
    total = cpu_n = pf_up = pf_hit = up_n = 0.0

    def resident(k):
        return rank[k] < static_cap or k in dyn

    for t in range(M):
        live = [k for (w, k) in inflight if w <= t]
        inflight = [(w, k) for (w, k) in inflight if w > t]
        dyn.update(live)
        missed, near = [], []
        pcie_free = 0.0                    # PCIe timeline within the token (us from token start)
        copies = []                        # (start, arrival, key, target layer)
        clock = 0.0

        def issue(target, at):
            nonlocal pcie_free, pf_up
            if target >= L or target < 1:
                return
            if pred == "oracle":
                want = sorted(route[t, target], key=lambda e: -P[t, target, e])
            else:
                want = porder[t, target]
            want = [target * E + int(e) for e in want if not resident(target * E + int(e))][:kmax]
            for k in want:
                st = max(at, pcie_free)
                pcie_free = st + UPLOAD_US
                copies.append((st, pcie_free, k, target))
                pf_up += 1

        for l in range(L):
            ids = [l * E + int(e) for e in route[t, l]]
            layer_start = clock
            pre_end = layer_start + PRE_US
            if kmax and pred is not None:
                if lead == 0:
                    issue(l, layer_start)
                elif l + lead < L:
                    issue(l + lead, pre_end)       # known at this layer's router
            staged = {k: arr for (st, arr, k, tl) in copies if tl == l}
            n_res = n_pf = n_cpu = 0
            last_arr = 0.0
            for k in ids:
                if resident(k):
                    n_res += 1
                elif k in staged:
                    n_pf += 1
                    last_arr = max(last_arr, staged[k])
                else:
                    n_cpu += 1
                    missed.append(k)
            pf_hit += n_pf
            gpu_end = pre_end + GPU_DENSE_US + GPU_EXPERT_US * (n_res + n_pf)
            if n_pf:
                gpu_end = max(gpu_end, last_arr + GPU_EXPERT_US)
            end = gpu_end
            if n_cpu:
                cpu_start = pre_end + HANDOFF_US
                cpu_end = cpu_start + CPU_FIXED_US + CPU_EXPERT_US * n_cpu
                ov = sum(max(0.0, min(arr, cpu_end) - max(st, cpu_start)) for (st, arr, k, tl) in copies)
                cpu_end += UPLOAD_PENALTY_US * ov / UPLOAD_US   # copies read the same RAM as the CPU experts
                end = max(gpu_end, cpu_end)
            cpu_n += n_cpu
            clock = end
            # adaptive-cache scores
            if score_mode == "lfu":
                for k in ids:
                    score[k] += 1.0
            elif score_mode == "lfu-w":
                w = P[t, l, route[t, l]]
                w = w / w.sum()
                for k, x in zip(ids, w):
                    score[k] += float(x) * K
            else:  # mrs: router probabilities of the top-p candidates
                top = np.argpartition(-P[t, l], top_p)[:top_p]
                for e in top:
                    score[l * E + int(e)] += float(P[t, l, e]) * K
                if cand_mode == "near":
                    near += [l * E + int(e) for e in top if not resident(l * E + int(e))]
        total += clock
        if D:  # adaptive cache uploads, decided after token t, live at t + 2
            pending = {k for (_, k) in inflight}
            cand = set(missed) | set(near)
            chosen = []
            for k in sorted(cand, key=lambda k: (-score[k], k)):
                if len(chosen) >= U:
                    break
                if k in pending or k in dyn:
                    continue
                victim = min(dyn, key=lambda x: (score[x], x)) if dyn else None
                if victim is None or score[victim] >= score[k]:
                    break
                dyn.discard(victim)
                chosen.append(k)
            for k in chosen:
                inflight.append((t + 2, k))
            up_n += len(chosen)
            total += UPLOAD_PENALTY_US * len(chosen)
            for k in score:
                score[k] *= decay
    return {"us": total / M, "cpu": cpu_n / (M * L), "pf_up": pf_up / M, "pf_hit": pf_hit / M, "up": up_n / M}


def run_all(**kw):
    rs = [simulate(d, **kw) for d in data]
    return {k: sum(r[k] for r in rs) / len(rs) for k in rs[0]}


base = run_all()
print(f"\nC. prefetch (cache: LFU U2 as the engine; {SLOTS} slots, {D} dynamic; pre-router segment {PRE_US:.0f} us/layer)")
print(f"{'predictor / copy start':28s} {'us/token':>9s} {'vs engine':>10s} {'CPU exp/layer':>14s} {'copies/token':>13s} "
      f"{'useful/token':>13s}")
print(f"{'engine (no prefetch)':28s} {base['us']:9.0f} {0:+10.0f} {base['cpu']:14.3f} {0:13.1f} {0:13.1f}")
for pred, timing in [("oracle", "x1"), ("x1", "x1"), ("oracle", "r1"), ("r1", "r1"), ("oracle", "r2"), ("r2", "r2")]:
    for kmax in (1, 2, 3):
        r = run_all(pred=pred, timing=timing, kmax=kmax)
        print(f"{pred + ' @' + timing + ' K=' + str(kmax):28s} {r['us']:9.0f} {r['us'] - base['us']:+10.0f} "
              f"{r['cpu']:14.3f} {r['pf_up']:13.1f} {r['pf_hit']:13.1f}", flush=True)

print("\nD. cache priority (no prefetch)")
print(f"{'policy':28s} {'us/token':>9s} {'vs engine':>10s} {'CPU exp/layer':>14s} {'uploads/token':>14s}")
for name, kw in [("LFU count (engine) d0.95", {}), ("LFU count d0.90", {"decay": 0.90}),
                 ("LFU count d0.98", {"decay": 0.98}), ("LFU router-weighted d0.95", {"score_mode": "lfu-w"}),
                 ("MRS top-16 d0.95", {"score_mode": "mrs"}), ("MRS top-16 d0.90", {"score_mode": "mrs", "decay": 0.90}),
                 ("MRS top-16 d0.98", {"score_mode": "mrs", "decay": 0.98}),
                 ("MRS top-16 + near-miss cand", {"score_mode": "mrs", "cand_mode": "near"}),
                 ("MRS top-24 d0.95", {"score_mode": "mrs", "top_p": 24})]:
    r = run_all(**kw)
    print(f"{name:28s} {r['us']:9.0f} {r['us'] - base['us']:+10.0f} {r['cpu']:14.3f} {r['up']:14.2f}", flush=True)
