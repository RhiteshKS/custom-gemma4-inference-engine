"""End-to-end test of g4-server (stdlib only).

1. turn 1 (fresh) and turn 2 (full history resent): turn 2 must reuse the cached prefix and have a small TTFT
2. streaming: client-side time to first content chunk
3. prefix reuse vs. fresh: same follow-up after /v1/reset; reports how many leading tokens agree
Usage: server_test.py [base_url] [expected_turn1_text_file]
"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8085"


def post(path, body, stream=False):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    resp = urllib.request.urlopen(req, timeout=600)
    if not stream:
        return json.loads(resp.read()), time.time() - t0
    first = None
    text = ""
    final = None
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload == "[DONE]":
            break
        ev = json.loads(payload)
        delta = ev["choices"][0]["delta"].get("content")
        if delta:
            if first is None:
                first = time.time() - t0
            text += delta
        if "timings" in ev:
            final = ev
    return {"text": text, "final": final, "first_chunk_s": first}, time.time() - t0


def wait_health():
    for _ in range(600):
        try:
            if urllib.request.urlopen(BASE + "/health", timeout=2).status == 200:
                return
        except Exception:
            time.sleep(1)
    raise SystemExit("server did not become healthy")


def show(tag, r, wall):
    t = r["timings"]
    print(f"{tag:28s} prompt {t['prompt_tokens']:5d}  reused {t['reused_tokens']:5d}  prefilled {t['prefilled_tokens']:5d}  "
          f"ttft {t['ttft_ms']:7.1f} ms  decode {t['decode_tok_s']:5.1f} tok/s  wall {wall:5.2f} s")


wait_health()
ok = True
q1 = "Explain what a mutex is in two sentences."
q2 = "Now give a one-line C++ example."
post("/v1/reset", {})
r1, w1 = post("/v1/chat/completions", {"messages": [{"role": "user", "content": q1}], "max_tokens": 96})
show("turn 1 (fresh)", r1, w1)
a1 = r1["choices"][0]["message"]["content"]
print("  reply:", a1[:120].replace("\n", " "), "...")
if len(sys.argv) > 2:
    expected = open(sys.argv[2], encoding="utf-8").read().strip()
    same = a1.strip() == expected
    print("  matches CLI output:", same)
    ok &= same

hist = [{"role": "user", "content": q1}, {"role": "assistant", "content": a1}, {"role": "user", "content": q2}]
r2, w2 = post("/v1/chat/completions", {"messages": hist, "max_tokens": 64})
show("turn 2 (history resent)", r2, w2)
t2 = r2["timings"]
reuse_ok = t2["reused_tokens"] >= t2["prompt_tokens"] - 40
print("  prefix reused:", reuse_ok)
ok &= reuse_ok
a2 = r2["choices"][0]["message"]["content"]

s, ws = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Name three prime numbers."}],
                                       "max_tokens": 32, "stream": True}, stream=True)
print(f"{'stream (new topic)':28s} first chunk after {s['first_chunk_s'] * 1000:.0f} ms (client side), "
      f"server ttft {s['final']['timings']['ttft_ms']:.1f} ms, text: {s['text'][:60]!r}")

post("/v1/reset", {})
r3, w3 = post("/v1/chat/completions", {"messages": hist, "max_tokens": 64})
show("turn 2 again, fresh cache", r3, w3)
a3 = r3["choices"][0]["message"]["content"]
n = 0
while n < min(len(a2), len(a3)) and a2[n] == a3[n]:
    n += 1
print(f"  reuse vs fresh: identical first {n} chars of {max(len(a2), len(a3))}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
