"""Consecutive conversation turns through a running g4-server (prefix cache on): per turn TTFT, decode speed, tokens.

Usage: bench_turns.py BASE_URL [max_tokens] [conversations] [turns]
Each conversation starts from a reset cache; every turn appends the previous reply and a follow-up question, so the
server prefills only the new tokens (the arena's flex slots are emptied and refilled on every turn).
The last line of stdout is a JSON summary.
"""
import json
import statistics
import sys
import time
import urllib.request

BASE = sys.argv[1]
MAX = int(sys.argv[2]) if len(sys.argv) > 2 else 128
NCONV = int(sys.argv[3]) if len(sys.argv) > 3 else 3
TURNS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
TOPICS = ["Explain how a CPU cache hierarchy works.", "What were the main causes of World War I?",
          "How do I make sourdough bread from scratch?", "Explain supervised versus unsupervised learning."]
FOLLOW = ["Can you go into more detail on the most important point?", "Give a concrete example.",
          "Summarise everything so far in three bullet points.", "What is a common misconception about this?"]


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


for _ in range(900):
    try:
        if urllib.request.urlopen(BASE + "/health", timeout=2).status == 200:
            break
    except Exception:
        time.sleep(1)

per_turn = [[] for _ in range(TURNS)]
for c in range(NCONV):
    post("/v1/reset", {})
    msgs = [{"role": "user", "content": TOPICS[c % len(TOPICS)]}]
    for t in range(TURNS):
        r = post("/v1/chat/completions", {"messages": msgs, "max_tokens": MAX})
        tm = r["timings"]
        per_turn[t].append(tm)
        msgs.append({"role": "assistant", "content": r["choices"][0]["message"]["content"]})
        msgs.append({"role": "user", "content": FOLLOW[t % len(FOLLOW)]})
print(f"{'turn':>4} {'prompt':>7} {'prefilled':>9} {'TTFT ms':>8} {'decode tok/s':>12}")
summary = []
for t in range(TURNS):
    xs = per_turn[t]
    row = {"turn": t + 1, "prompt": statistics.mean(x["prompt_tokens"] for x in xs),
           "prefilled": statistics.mean(x["prefilled_tokens"] for x in xs),
           "ttft": statistics.mean(x["ttft_ms"] for x in xs), "tps": statistics.mean(x["decode_tok_s"] for x in xs)}
    summary.append(row)
    print(f"{t + 1:4d} {row['prompt']:7.0f} {row['prefilled']:9.0f} {row['ttft']:8.1f} {row['tps']:12.1f}")
print(json.dumps({"ttft_mean": statistics.mean(r["ttft"] for r in summary),
                  "tps_mean": statistics.mean(r["tps"] for r in summary), "turns": summary}))
