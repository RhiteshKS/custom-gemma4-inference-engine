"""Speculative decoding on this engine: cost model on recorded routing traces (offline, no GPU).

Usage: sim_spec.py COUNTS TRACE... [--slots 1568] [--dynamic 364]
  TRACE: tools/trace_routing conv_i.txt files ("decode M" + M lines of 30 x 8 expert ids)

A round verifies B = k + 1 rows (the newest token + k drafts) in one multi-row decode step, then accepts n of the k
drafts (+ the target's own next token). Rows are modelled by B consecutive recorded tokens (accepted drafts are the
recorded tokens; rejected ones are other tokens with the same routing statistics). Per layer, rows share every weight
read: GEMVs once, each distinct GPU-resident expert once, each distinct CPU expert once (the multi-row step's expert
kernels apply an expert to all rows routed to it). The adaptive cache (decayed LFU, 2 uploads per accepted token,
publication 2 tokens later) evolves with the accepted tokens.

Per-stage costs (us) from tools/profile_decode on this machine (B = 1 reproduces the measured ~10.9 ms / token):
  pre-router  GEMVs (QKV 47, O 28, router 17) x (1 + g (B-1)); attention 24 x B; norms / rope 11 x B
  post-router max(dense 51.5 x (1 + g (B-1)) + 13.5 per distinct resident expert + r per extra (row, expert) pair,
                  handoff 19 + 112 per distinct CPU expert + c per extra pair)
  LM head 1320 + 60 (B - 1); per round fixed 180 (embed, launch gap, final handoff); drafter d per draft
Acceptance: each draft accepted with probability a (independent), so E[tokens / round] = (1 - a^(k+1)) / (1 - a).
"""
import random
import sys
from collections import defaultdict

E, L = 128, 30
args = [a for a in sys.argv[1:] if not a.startswith("--")]
opt = {sys.argv[i][2:]: float(sys.argv[i + 1]) for i in range(len(sys.argv) - 1) if sys.argv[i].startswith("--")}
counts = [int(x) for line in open(args[0]) for x in line.split()]
SLOTS, D = int(opt.get("slots", 1568)), int(opt.get("dynamic", 364))
order = sorted(range(len(counts)), key=lambda i: (-counts[i], i))
rank = {k: r for r, k in enumerate(order)}
static_cap = SLOTS - D
convs = []
for p in args[1:]:
    lines = open(p).read().split("\n")
    i = next(j for j, s in enumerate(lines) if s.startswith("decode"))
    n = int(lines[i].split()[1])
    toks = []
    for s in lines[i + 1:i + 1 + n]:
        v = [int(x) for x in s.split()]
        toks.append([[l * E + e for e in v[l * 8:(l + 1) * 8]] for l in range(L)])
    convs.append(toks)


def run(k, a, g, r, c, d, seed=1):
    rnd = random.Random(seed)
    tot_us = tot_tok = 0.0
    cpu_d = 0
    for toks in convs:
        dyn = set(order[static_cap:SLOTS])
        inflight, score, t = [], defaultdict(float), 0
        T = len(toks)
        while t < T:
            B = min(k + 1, T - t)
            n_acc = 0
            while n_acc < B - 1 and rnd.random() < a:
                n_acc += 1
            adv = n_acc + 1
            rows = toks[t:t + B]
            us = 180.0 + 1320 + 60 * (B - 1) + d * (B - 1)
            for l in range(L):
                gem = (47 + 28 + 17) * (1 + g * (B - 1)) + 24 * B + 11 * B
                res, cpu = defaultdict(int), defaultdict(int)
                for row in rows:
                    for key in row[l]:
                        if rank[key] < static_cap or key in dyn:
                            res[key] += 1
                        else:
                            cpu[key] += 1
                gpu = 51.5 * (1 + g * (B - 1)) + 13.5 * len(res) + r * (sum(res.values()) - len(res))
                cp = (19 + 112 * len(cpu) + c * (sum(cpu.values()) - len(cpu))) if cpu else 0
                cpu_d += len(cpu)
                us += gem + max(gpu, cp)
            # the adaptive cache sees the accepted tokens, one at a time
            for j in range(adv):
                tt = t + j
                live = [kk for (w, kk) in inflight if w <= tt]
                inflight = [(w, kk) for (w, kk) in inflight if w > tt]
                dyn.update(live)
                missed = []
                for ids in toks[tt]:
                    for key in ids:
                        score[key] += 1
                        if not (rank[key] < static_cap or key in dyn):
                            missed.append(key)
                pending = {kk for (_, kk) in inflight}
                chosen = []
                for key in sorted(set(missed), key=lambda x: (-score[x], x)):
                    if len(chosen) >= 2:
                        break
                    if key in pending or key in dyn:
                        continue
                    victim = min(dyn, key=lambda x: (score[x], x))
                    if score[victim] >= score[key]:
                        break
                    dyn.discard(victim)
                    chosen.append(key)
                inflight += [(tt + 2, kk) for kk in chosen]
                us += 20 * len(chosen)
                for key in score:
                    score[key] *= 0.95
            tot_us += us
            tot_tok += adv
            t += adv
    return tot_us / tot_tok / 1000, cpu_d


base, _ = run(0, 0, 0, 0, 0, 0)
print(f"plain decode (B = 1): {base:.2f} ms / token = {1000 / base:.1f} tok/s")
for d in (450, 800):
    for g, r, c in ((0.05, 2, 10), (0.15, 4, 25), (0.3, 6, 50)):
        print(f"\ndrafter {d} us / draft; GEMV cost +{g:.0%} per extra row, extra pair GPU {r} us CPU {c} us")
        print("  a \\ k " + "".join(f"{kk:>14d}" for kk in (1, 2, 3, 4)))
        for a in (0.5, 0.6, 0.7, 0.8):
            row = []
            for kk in (1, 2, 3, 4):
                ms, _ = run(kk, a, g, r, c, d)
                row.append(f"{ms:6.2f} ({1000 / ms:5.1f})")
            print(f"  {a:4.1f}  " + "".join(f"{s:>14s}" for s in row))
