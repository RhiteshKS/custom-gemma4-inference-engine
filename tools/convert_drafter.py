"""Convert a Gemma-4 26B-A4B MTP drafter (bf16 safetensors) into engine format.

  convert_drafter.py SRC.safetensors OUT_BASENAME      e.g.
  convert_drafter.py ~/models/gemma4-26b/assistant-qat/model.safetensors ~/models/gemma4-26b/engine/drafter_qat

Drafters: google/gemma-4-26B-A4B-it-assistant (general) and google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant
(trained for the Q4_0 QAT target this engine runs; its bf16 weights are meant to be quantized with the Q4_0 rule).
Output: OUT.bin + OUT.index, same index format as gpu.bin:
  2-D weights -> q4s (Q4_0 rule: per 32 weights d = (signed max-abs value) / -8, q = clamp(round(w / d) + 8, 0, 15),
                 split layout: nibbles [rows][K/32][16] then f16 scales [rows][K/32])
  1-D weights -> f32
The drafter only proposes tokens (the 26B model verifies every one), so its weights affect the acceptance rate only,
never the output. Reports the per-tensor quantization error.
"""
import json
import os
import struct
import sys

import numpy as np


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    out = {}
    for name, t in hdr.items():
        a, b = t["data_offsets"]
        assert t["dtype"] == "BF16", (name, t["dtype"])
        u = mm[a:b].view(np.uint16).astype(np.uint32) << 16
        out[name] = u.view(np.float32).reshape(t["shape"])
    return out


def quantize_q4s(w, chunk=16384):
    """Q4_0 rule, except that a block already on a 4-bit grid (QAT weights: values = d * (q - 8), q in 0..15, where the
    largest-magnitude value is -8d or +7d) keeps its grid exactly: d = max / 7 is used when it fits better."""
    rows, cols = w.shape
    assert cols % 32 == 0
    qs_all, d_all, err_num, err_den = [], [], 0.0, 0.0
    for r0 in range(0, rows, chunk):
        x = w[r0:r0 + chunk].reshape(-1, cols // 32, 32)
        idx = np.argmax(np.abs(x), axis=2)
        mx = np.take_along_axis(x, idx[..., None], axis=2)[..., 0]

        def fit(d):
            d = d.astype(np.float16).astype(np.float32)
            inv = np.where(d != 0, 1.0 / np.where(d == 0, 1, d), 0.0)
            q = np.clip(np.round(x * inv[..., None]) + 8, 0, 15)
            return d, q, np.sum(((q - 8) * d[..., None] - x) ** 2, axis=2)

        d8, q8, e8 = fit(mx / -8.0)
        d7, q7, e7 = fit(mx / 7.0)
        use7 = e7 < e8
        d = np.where(use7, d7, d8)
        q = np.where(use7[..., None], q7, q8).astype(np.uint8)
        deq = (q.astype(np.float32) - 8) * d[..., None]
        err_num += float(np.sum((deq - x) ** 2))
        err_den += float(np.sum(x ** 2))
        lo, hi = q[..., :16], q[..., 16:]
        qs_all.append((lo | (hi << 4)).astype(np.uint8).tobytes())
        d_all.append(d.astype(np.float16).tobytes())
    return b"".join(qs_all) + b"".join(d_all), (err_num / max(err_den, 1e-30)) ** 0.5


def main():
    src, out = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
    tensors = load_safetensors(src)
    lines = []
    with open(out + ".bin", "wb") as f:
        for name in sorted(tensors):
            w = tensors[name]
            off = f.tell()
            if w.ndim == 2:
                data, rel = quantize_q4s(w)
                typ = "q4s"
                print(f"{name:55s} {str(w.shape):18s} q4s  rel err {rel:.4f}")
            else:
                data, typ = w.astype(np.float32).reshape(-1).tobytes(), "f32"
            f.write(data)
            f.write(b"\0" * ((-f.tell()) % 256))
            lines.append(f"{name} {typ} {off} {len(data)} " + " ".join(str(d) for d in w.shape))
    with open(out + ".index", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{out}.bin: {len(lines)} tensors, {os.path.getsize(out + '.bin') / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
