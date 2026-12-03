"""Decode / TTFT comparison client: this engine's g4-server vs llama.cpp's llama-server and PolyStrata (stdlib only).

  bench_vs_llamacpp.py {g4|llamacpp|polystrata} BASE_URL PROMPTS_FILE [max_new=256] [label]

g4-server and llama-server get the same prompt tokens: the user message rendered with this engine's Gemma-4 chat
template (thinking off, Session::render) and tokenized with tools/tokenizer.py (validated against the C++ tokenizer);
g4-server receives the message and renders it itself, llama-server receives the token ids on /completion (no template,
no BOS added). PolyStrata's server receives the message with thinking turned off (`chat_template_kwargs`) and renders
it with its own template (same token counts). Greedy, fresh context per prompt, one warm-up request first. Reported per prompt and as means: TTFT (server-side
prompt processing to first token) and decode tok/s (server-side; for llama.cpp `predicted_per_second`, which includes
drafting and verification), plus the draft acceptance llama.cpp reports. Last line: JSON summary.
"""
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tokenizer import Tokenizer  # noqa: E402

kind, base, prompts_file = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3]
max_new = int(sys.argv[4]) if len(sys.argv) > 4 else 256
label = sys.argv[5] if len(sys.argv) > 5 else kind
prompts = [l.strip() for l in open(prompts_file, encoding="utf-8") if l.strip()]
tok = Tokenizer(os.path.expanduser("~/models/gemma4-26b/tokenizer.json"))


def render(user):
    return "<bos><|turn>user\n" + user.strip() + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=1200).read())


for _ in range(900):  # wait for the server
    try:
        if urllib.request.urlopen(base + "/health", timeout=2).status == 200:
            break
    except Exception:
        time.sleep(1)


def run(text, n):
    if kind == "g4":
        post("/v1/reset", {})
        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": n,
                                          "temperature": 0})
        t = r["timings"]
        return {"prompt": t["prompt_tokens"], "gen": t["generated_tokens"], "ttft_ms": t["ttft_ms"],
                "tok_s": t["decode_tok_s"], "text": r["choices"][0]["message"]["content"]}
    if kind == "polystrata":
        r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": n,
                                          "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        t = r["timings"]
        out = {"prompt": t.get("prompt_n"), "gen": t.get("predicted_n"), "ttft_ms": t.get("prompt_ms"),
               "tok_s": t.get("predicted_per_second"), "text": r["choices"][0]["message"].get("content") or ""}
        if t.get("draft_n"):
            out["draft_n"], out["draft_acc"] = t["draft_n"], t.get("draft_n_accepted", 0)
        return out
    ids = tok.encode(render(text))
    r = post("/completion", {"prompt": ids, "n_predict": n, "temperature": 0, "cache_prompt": False, "seed": 0})
    t = r["timings"]
    out = {"prompt": t.get("prompt_n"), "gen": t.get("predicted_n"), "ttft_ms": t.get("prompt_ms"),
           "tok_s": t.get("predicted_per_second"), "text": r.get("content", "")}
    if "draft_n" in t:
        out["draft_n"], out["draft_acc"] = t["draft_n"], t.get("draft_n_accepted", 0)
    return out


run("Hi", 8)  # warm-up
rows = []
for i, p in enumerate(prompts):
    r = run(p, max_new)
    rows.append(r)
    extra = f"  draft acc {r['draft_acc']}/{r['draft_n']}" if r.get("draft_n") else ""
    print(f"[{label}] {i + 1} {r['prompt']}+{r['gen']} tokens  ttft {r['ttft_ms']:7.1f} ms  decode {r['tok_s']:6.1f} tok/s"
          f"{extra}  | {p[:50]}", flush=True)
n = len(rows)
summ = {"label": label, "decode_tok_s": sum(r["tok_s"] for r in rows) / n, "ttft_ms": sum(r["ttft_ms"] for r in rows) / n,
        "gen_tokens": sum(r["gen"] for r in rows)}
dn = sum(r.get("draft_n", 0) for r in rows)
if dn:
    summ["draft_acceptance"] = sum(r.get("draft_acc", 0) for r in rows) / dn
print(f"[{label}] mean decode {summ['decode_tok_s']:.1f} tok/s, mean TTFT {summ['ttft_ms']:.0f} ms"
      + (f", draft acceptance {summ['draft_acceptance']:.3f}" if dn else ""))
print(json.dumps({**summ, "texts": [r["text"][:120] for r in rows]}))
