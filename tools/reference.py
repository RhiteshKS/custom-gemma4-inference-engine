"""Reference Gemma-4 26B-A4B forward pass in numpy (fp32 math on the dequantized QAT weights).

Slow on purpose: every step is written out plainly so it can serve as the golden model that every
CUDA/C++ kernel is tested against. Derived from transformers' modeling_gemma4.py (read, not imported).

Per layer (l = 0..29, global if l % 6 == 5):
  h  = rms(x) * attn_norm
  q  = rope(rms_heads(h Wq) * q_norm);  k = rope(rms_heads(h Wk) * k_norm);  v = rms_heads(h Wv)   (no weight)
       global layers have no Wv: v = rms_heads(h Wk)  (the *raw* k projection)
  a  = softmax(q k^T) v        scale 1.0, causal; sliding layers only see the last 1024 positions
  x  = x + rms(a Wo) * post_attention_norm
  r  = x
  h1 = rms(mlp(rms(r) * ffn_norm)) * post_ffw_norm_1           dense GELU-tanh MLP 2816->2112->2816
  router: p = softmax((rms(r) * gate_inp_scale / sqrt(2816)) Wr); top-8, renormalise, * per_expert_scale
  h2 = rms(sum_k w_k expert_k(rms(r) * pre_ffw_norm_2)) * post_ffw_norm_2
  x  = (r + rms(h1 + h2) * post_ffw_norm) * layer_output_scale
logits = softcap_30( (rms(x) * output_norm) E^T ),  E = token embedding (tied); input = E[tok] * sqrt(2816)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from gguf import GGUF  # noqa: E402
from quant import dequant, q4_0_dequant  # noqa: E402

H = 2816
NH = 16
N_LAYERS = 30
N_EXP, TOPK, EXP_FF = 128, 8, 704
WINDOW = 1024
EPS = 1e-6
SOFTCAP = 30.0


def is_global(l):
    return l % 6 == 5


def rms(x, w=None):
    y = x * (np.mean(x * x, axis=-1, keepdims=True) + EPS) ** -0.5
    return y * w if w is not None else y


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def rope_tables(l, positions):
    if is_global(l):
        D, base, n_rot = 512, 1e6, 64          # proportional: only 64 of 256 frequency pairs rotate
        inv = np.zeros(D // 2, dtype=np.float64)
        inv[:n_rot] = 1.0 / base ** (np.arange(0, 2 * n_rot, 2) / D)
    else:
        D, base = 256, 1e4
        inv = 1.0 / base ** (np.arange(0, D, 2) / D)
    f = np.asarray(positions, dtype=np.float64)[:, None] * inv[None, :]
    emb = np.concatenate([f, f], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def apply_rope(x, cos, sin):  # x [T, heads, D]; rotate_half pairs dim i with i + D/2
    half = x.shape[-1] // 2
    rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


class Reference:
    def __init__(self, gguf_path, cache_dense=True):
        self.g = GGUF(gguf_path)
        self.mm = np.memmap(gguf_path, dtype=np.uint8, mode="r")
        self.cache_dense = cache_dense
        self._dense = {}
        print("loading embedding (Q6_K -> fp32, 2.95 GB)...", flush=True)
        self.E = dequant(self.g, "token_embd.weight")
        self.small = {n: dequant(self.g, n) for n, ti in self.g.tensors.items() if ti.type_name == "F32"}
        self.kv = [[None, None] for _ in range(N_LAYERS)]  # per layer: K [S, nkv, D], V [S, nkv, D]
        self.pos = 0

    def W(self, name):
        if name in self._dense:
            return self._dense[name]
        w = dequant(self.g, name)
        if self.cache_dense:
            self._dense[name] = w
        return w

    def s(self, name):
        return self.small[name]

    def expert(self, l, e):
        ti = self.g.tensors[f"blk.{l}.ffn_gate_up_exps.weight"]
        per = 2 * EXP_FF * (H // 32) * 18
        gu = q4_0_dequant(self.mm[ti.offset + e * per: ti.offset + (e + 1) * per].tobytes(), 2 * EXP_FF, H)
        ti = self.g.tensors[f"blk.{l}.ffn_down_exps.weight"]
        per = H * (EXP_FF // 32) * 18
        dn = q4_0_dequant(self.mm[ti.offset + e * per: ti.offset + (e + 1) * per].tobytes(), H, EXP_FF)
        return gu, dn

    def reset(self):
        self.kv = [[None, None] for _ in range(N_LAYERS)]
        self.pos = 0

    def forward(self, tokens, dump=None):
        """Process `tokens` (appending to the KV cache); returns logits [T, vocab]."""
        T = len(tokens)
        positions = np.arange(self.pos, self.pos + T)
        x = self.E[np.asarray(tokens)] * np.float32(math.sqrt(H))
        if dump is not None:
            dump["embed"] = x.copy()
        for l in range(N_LAYERS):
            p = f"blk.{l}."
            glob = is_global(l)
            D, NKV = (512, 2) if glob else (256, 8)
            # ---- attention ----
            h = rms(x, self.s(p + "attn_norm.weight"))
            q = (h @ self.W(p + "attn_q.weight").T).reshape(T, NH, D)
            k_raw = (h @ self.W(p + "attn_k.weight").T).reshape(T, NKV, D)
            v_raw = k_raw if glob else (h @ self.W(p + "attn_v.weight").T).reshape(T, NKV, D)
            cos, sin = rope_tables(l, positions)
            q = apply_rope(rms(q, self.s(p + "attn_q_norm.weight")), cos, sin)
            k = apply_rope(rms(k_raw, self.s(p + "attn_k_norm.weight")), cos, sin)
            v = rms(v_raw)
            K, V = self.kv[l]
            K = k if K is None else np.concatenate([K, k])
            V = v if V is None else np.concatenate([V, v])
            self.kv[l] = [K, V]
            S = K.shape[0]
            kpos = np.arange(S)
            allowed = kpos[None, :] <= positions[:, None]
            if not glob:
                allowed &= (positions[:, None] - kpos[None, :]) < WINDOW
            grp = NH // NKV
            att = np.empty((T, NH, D), dtype=np.float32)
            for hq in range(NH):
                kv_h = hq // grp
                sc = q[:, hq, :] @ K[:, kv_h, :].T                     # scale = 1.0
                sc = np.where(allowed, sc, -np.inf)
                sc = sc - sc.max(axis=-1, keepdims=True)
                pr = np.exp(sc)
                pr /= pr.sum(axis=-1, keepdims=True)
                att[:, hq, :] = pr @ V[:, kv_h, :]
            o = att.reshape(T, NH * D) @ self.W(p + "attn_output.weight").T
            x = x + rms(o, self.s(p + "post_attention_norm.weight"))
            r = x
            # ---- dense MLP ----
            hm = rms(r, self.s(p + "ffn_norm.weight"))
            m = (gelu_tanh(hm @ self.W(p + "ffn_gate.weight").T) * (hm @ self.W(p + "ffn_up.weight").T)) \
                @ self.W(p + "ffn_down.weight").T
            h1 = rms(m, self.s(p + "post_ffw_norm_1.weight"))
            # ---- router ----
            rn = rms(r) * self.s(p + "ffn_gate_inp.scale") * np.float32(H ** -0.5)
            logits_r = rn @ self.s(p + "ffn_gate_inp.weight").T              # [T, 128]
            pr = np.exp(logits_r - logits_r.max(axis=-1, keepdims=True))
            pr /= pr.sum(axis=-1, keepdims=True)
            top = np.argsort(-pr, axis=-1, kind="stable")[:, :TOPK]
            wt = np.take_along_axis(pr, top, axis=-1)
            wt = wt / wt.sum(axis=-1, keepdims=True)
            wt = wt * self.s(p + "ffn_down_exps.scale")[top]
            # ---- experts ----
            he = rms(r, self.s(p + "pre_ffw_norm_2.weight"))
            moe = np.zeros_like(x)
            for e in np.unique(top):
                rows, slot = np.nonzero(top == e)
                gu, dn = self.expert(l, int(e))
                a = he[rows] @ gu.T
                y = (gelu_tanh(a[:, :EXP_FF]) * a[:, EXP_FF:]) @ dn.T
                moe[rows] += y * wt[rows, slot][:, None]
            h2 = rms(moe, self.s(p + "post_ffw_norm_2.weight"))
            x = r + rms(h1 + h2, self.s(p + "post_ffw_norm.weight"))
            x = x * self.s(p + "layer_output_scale.weight")[0]
            if dump is not None:
                dump[f"layer{l}"] = x.copy()
                dump[f"layer{l}.topk"] = top.copy()
            print(f"  layer {l:2d} done", end="\r", flush=True)
        xf = rms(x, self.s("output_norm.weight"))
        logits = xf @ self.E.T
        logits = np.tanh(logits / SOFTCAP) * SOFTCAP
        self.pos += T
        return logits


def main():
    import argparse
    import time

    from tokenizer import Tokenizer, chat_prompt

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models/gemma4-26b"))
    ap.add_argument("--prompt", default="What is the capital of France? Answer in one sentence.")
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--dump", default=None, help="save golden activations to this .npz")
    a = ap.parse_args()

    tok = Tokenizer(os.path.join(a.model_dir, "tokenizer.json"))
    ids = tok.encode(chat_prompt(a.prompt))
    print("prompt ids:", ids)
    print("round trip:", repr(tok.decode(ids)))
    ref = Reference(os.path.join(a.model_dir, "gemma-4-26B_q4_0-it.gguf"))
    dump = {} if a.dump else None
    t = time.time()
    logits = ref.forward(ids, dump=dump)
    print(f"\nprefill {len(ids)} tokens: {time.time() - t:.1f}s")
    out = []
    nxt = int(np.argmax(logits[-1]))
    if dump is not None:
        dump["prompt_ids"] = np.asarray(ids)
        dump["prefill_last_logits"] = logits[-1].copy()
    for step in range(a.max_new):
        out.append(nxt)
        top5 = np.argsort(-logits[-1])[:5]
        print(f"step {step}: {nxt:6d} {tok.decode([nxt])!r:20s} top5={[(int(i), tok.decode([int(i)])) for i in top5]}")
        if nxt in (1, 106):
            break
        logits = ref.forward([nxt])
        nxt = int(np.argmax(logits[-1]))
    print("\nOUTPUT:", repr(tok.decode(out)))
    if dump is not None:
        dump["generated_ids"] = np.asarray(out)
        np.savez_compressed(a.dump, **dump)
        print("saved", a.dump)


if __name__ == "__main__":
    main()
