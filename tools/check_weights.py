"""Sanity checks on the GGUF: small-tensor values, and decoder correctness vs Google's bf16 QAT weights."""
import json
import struct
import sys
import urllib.request

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from gguf import GGUF  # noqa: E402
from quant import dequant  # noqa: E402

g = GGUF(sys.argv[1])
np.set_printoptions(precision=4, suppress=False, linewidth=140)

if __name__ == "__main__":
    rf = dequant(g, "rope_freqs.weight")
    print("rope_freqs: unique values", np.unique(rf)[:10], " count of 1.0:", int((rf == 1.0).sum()), "of", rf.size)
    print("layer_output_scale:", [round(float(dequant(g, f"blk.{i}.layer_output_scale.weight")[0]), 4) for i in range(30)])
    s = dequant(g, "blk.0.ffn_down_exps.scale")
    print("blk.0 ffn_down_exps.scale (per-expert):", s[:6], "min/max", s.min(), s.max())
    print("blk.0 ffn_gate_inp.scale:", dequant(g, "blk.0.ffn_gate_inp.scale")[:6])
    print("blk.0 attn_q_norm:", dequant(g, "blk.0.attn_q_norm.weight")[:6])

# --- decoder correctness: compare against bf16 QAT-unquantized tensors via HTTP range reads
REPO = "https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized/resolve/main/"


def fetch(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(req).read()


idx = json.loads(urllib.request.urlopen(REPO + "model.safetensors.index.json").read())["weight_map"]


def hf_tensor(name, row_limit=None):
    fn = idx[name]
    n = struct.unpack("<Q", fetch(REPO + fn, 0, 7))[0]
    hdr = json.loads(fetch(REPO + fn, 8, 7 + n))
    t = hdr[name]
    a, b = t["data_offsets"]
    shape = t["shape"]
    if row_limit:
        rowbytes = int(np.prod(shape[1:])) * 2
        b = a + rowbytes * row_limit
        shape = [row_limit] + shape[1:]
    raw = fetch(REPO + fn, 8 + n + a, 8 + n + b - 1)
    u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).reshape(shape), t["dtype"]


def compare(label, ours, ref):
    err = np.abs(ours - ref)
    rel = np.linalg.norm(ours - ref) / np.linalg.norm(ref)
    print(f"{label}: shape {ours.shape} max|diff| {err.max():.3e}  rel L2 {rel:.3e}  exact-match frac {(err == 0).mean():.3f}")


if __name__ == "__main__":
    ref, dt = hf_tensor("model.language_model.layers.0.self_attn.q_proj.weight")
    compare(f"blk.0.attn_q (Q4_0) vs HF {dt}", dequant(g, "blk.0.attn_q.weight"), ref)
    ref, dt = hf_tensor("model.language_model.embed_tokens.weight", row_limit=512)
    compare(f"token_embd rows 0..511 (Q6_K) vs HF {dt}", dequant(g, "token_embd.weight")[:512], ref)
    ref, dt = hf_tensor("model.language_model.layers.0.experts.down_proj")  # [128, 2816, 704]
    ours = dequant(g, "blk.0.ffn_down_exps.weight")
    compare(f"blk.0 experts.down (Q4_0) vs HF {dt}", ours, ref)
    ref, dt = hf_tensor("model.language_model.layers.0.router.proj.weight")
    compare(f"blk.0 router (F32) vs HF {dt}", dequant(g, "blk.0.ffn_gate_inp.weight"), ref)
