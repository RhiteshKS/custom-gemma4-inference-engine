"""Long-context run through a g4-server: a prompt of ~N tokens (exact count via /v1/tokenize), greedy reply.
Prints one JSON line: prompt tokens, TTFT, decode tok/s, reply text, server peak RSS (VmHWM of SERVER_PID).
Usage: bench_long.py base_url n_tokens reps max_tokens
"""
import json
import os
import sys
import time
import urllib.request

BASE, N, REPS, MAX = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


for _ in range(900):
    try:
        if urllib.request.urlopen(BASE + "/health", timeout=2).status == 200:
            break
    except Exception:
        time.sleep(1)

QUESTION = "\n\nSummarise the notes above in three sentences, then list the section numbers that mention compilers."
SECTION = ("Section {i}. The history of computing is a story of abstraction layered on abstraction. Early machines "
           "were programmed by rewiring panels; later, stored programs let the same hardware run many tasks. "
           "Compilers turned human-readable code into machine instructions, and operating systems shared processors "
           "among many programs. Note {i}: networks connected machines into systems larger than any one computer.\n")


def text_for(n_sections):
    return "".join(SECTION.format(i=i + 1) for i in range(n_sections)) + QUESTION


# largest section count whose prompt fits in N tokens (token count grows monotonically with sections)
lo, hi = 0, 1
while post("/v1/tokenize", {"text": text_for(hi)})["prompt_tokens"] <= N:
    lo, hi = hi, hi * 2
while hi - lo > 1:
    mid = (lo + hi) // 2
    if post("/v1/tokenize", {"text": text_for(mid)})["prompt_tokens"] <= N:
        lo = mid
    else:
        hi = mid
text = text_for(lo)

runs = []
for _ in range(REPS):
    post("/v1/reset", {})
    r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": MAX})
    runs.append(r)
t = min(runs, key=lambda r: r["timings"]["ttft_ms"])["timings"]
rss = 0
pid = os.environ.get("SERVER_PID")
if pid:
    for line in open(f"/proc/{pid}/status"):
        if line.startswith("VmHWM"):
            rss = int(line.split()[1]) / 1024 / 1024
print(json.dumps({"target": N, "prompt_tokens": t["prompt_tokens"], "ttft_ms": round(t["ttft_ms"], 1),
                  "ttft_runs": [round(r["timings"]["ttft_ms"]) for r in runs], "decode_tok_s": t["decode_tok_s"],
                  "peak_rss_gb": round(rss, 2), "text": runs[0]["choices"][0]["message"]["content"]}))
