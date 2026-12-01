"""TTFT / decode benchmark through a running g4-server (model loaded once -> far less noise than per-run CLI loads).

For each prompt length: N repetitions with the prefix cache reset (full prefill), median server-side TTFT and decode
speed. Usage: bench_server.py [base_url] [reps]
"""
import json
import statistics
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8085"
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
PARA = ("The history of computing is a story of abstraction layered on abstraction. Early machines were programmed by "
        "rewiring panels; later, stored programs let the same hardware run many tasks. Compilers turned human-readable "
        "code into machine instructions, operating systems shared processors among many programs, and networks "
        "connected machines into systems larger than any single computer. ")


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


for _ in range(900):
    try:
        if urllib.request.urlopen(BASE + "/health", timeout=2).status == 200:
            break
    except Exception:
        time.sleep(1)

cases = [("chat", "Explain the difference between a process and a thread.")]
for reps in (1, 4, 16, 40):
    cases.append((f"~{reps * 64}", PARA * reps + "\n\nSummarize the text above in one sentence."))
print(f"{'prompt':>8} {'tokens':>7} {'TTFT median':>12} {'TTFT runs (ms)':>28} {'decode tok/s':>13}")
for name, text in cases:
    ttfts, decs, ntok = [], [], 0
    for _ in range(REPS):
        post("/v1/reset", {})
        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": 64})
        t = r["timings"]
        ttfts.append(t["ttft_ms"])
        decs.append(t["decode_tok_s"])
        ntok = t["prompt_tokens"]
    runs = " ".join(f"{v:.0f}" for v in ttfts)
    print(f"{name:>8} {ntok:7d} {statistics.median(ttfts):10.0f} ms {runs:>28} {statistics.median(decs):13.1f}",
          flush=True)
