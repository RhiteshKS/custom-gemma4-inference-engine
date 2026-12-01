"""Greedy replies for every prompt through a running g4-server, written as JSON (for A/B output comparisons).
Usage: gen_texts.py base_url prompts_file max_tokens out.json
       gen_texts.py --compare a.json b.json      (per prompt: identical prefix length, in characters)
"""
import json
import sys
import time
import urllib.request

if sys.argv[1] == "--compare":
    a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[2:4])
    full = 0
    for x, y in zip(a, b):
        n = 0
        while n < min(len(x["text"]), len(y["text"])) and x["text"][n] == y["text"][n]:
            n += 1
        full += x["text"] == y["text"]
        print(f"  same {n:4d}/{len(x['text']):4d} chars  | {x['prompt'][:60]}")
    print(f"identical replies: {full}/{len(a)}")
    sys.exit(0)

BASE, PROMPTS, MAX, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
for _ in range(900):
    try:
        if urllib.request.urlopen(BASE + "/health", timeout=2).status == 200:
            break
    except Exception:
        time.sleep(1)
res = []
for prompt in [p for p in open(PROMPTS, encoding="utf-8").read().split("\n") if p.strip()]:
    urllib.request.urlopen(urllib.request.Request(BASE + "/v1/reset", data=b"{}"), timeout=60).read()
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": MAX}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=900).read())
    res.append({"prompt": prompt, "text": r["choices"][0]["message"]["content"], "timings": r["timings"]})
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
print(f"wrote {len(res)} replies to {OUT}; mean decode "
      f"{sum(x['timings']['decode_tok_s'] for x in res) / len(res):.1f} tok/s")
