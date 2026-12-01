"""Convert Google's Gemma-4 26B-A4B QAT GGUF into the engine's own files.

Output directory:
  gpu.bin        every non-expert tensor, 256-byte aligned
  gpu.index      text index, one line per tensor:  name type offset nbytes dim0 [dim1 ...]
  experts.bin    30 layers x 128 experts, one page-aligned chunk of EXP_STRIDE bytes per expert:
                   gate_up qs [1408][88][16] | gate_up d [1408][88] f16 | down qs [2816][22][16] | down d [2816][22] f16
  tokenizer.bin  vocab + ranked merges + special tokens (format in write_tokenizer)

Tensor types:
  q4s  "Q4_0 split": all 16-byte nibble blocks first ([rows][K/32][16]), then the f16 scales ([rows][K/32]).
       Nibble order is Q4_0's: byte j holds element j (low nibble) and element j+16 (high nibble); w = (q - 8) * d.
       Splitting qs from d keeps every 16-byte quant load aligned for both CUDA and AVX2.
  q6k  Q6_K blocks unchanged (210 bytes / 256 weights).
  q6s  "Q6 planes" (same values as Q6_K, aligned for vector loads), for a [rows][K] matrix, planes in order:
         ql [rows][K/2]   low 4 bits; byte j = element 2j (low nibble) | element 2j+1 (high nibble)
         qh [rows][K/4]   high 2 bits; byte j = elements 4j..4j+3 at bits 0-1, 2-3, 4-5, 6-7
         sc [rows][K/16]  int8 sub-block scale
         d  [rows][K/256] f16 super-block scale
       w[i] = d[i/256] * sc[i/16] * (q6[i] - 32). Each plane starts 256-byte aligned.
  f32  raw little-endian float32.
"""
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from gguf import GGUF  # noqa: E402

H, EXP_FF, N_EXP, N_LAYERS = 2816, 704, 128, 30
EXP_BYTES = 1408 * 88 * 18 + 2816 * 22 * 18          # 3,345,408
EXP_STRIDE = (EXP_BYTES + 4095) // 4096 * 4096        # 3,346,432


def split_q4(raw, rows, cols):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols // 32, 18)
    return b[:, :, 2:].tobytes(), b[:, :, :2].tobytes()


def q6k_to_planes(raw, rows, cols, chunk=8192):
    """Q6_K blocks -> (ql, qh, sc, d) planes in natural element order (exact same values)."""
    nsb = cols // 256
    b_all = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nsb, 210)
    out = [bytearray(), bytearray(), bytearray(), bytearray()]
    l = np.arange(32)
    for r0 in range(0, rows, chunk):
        b = b_all[r0:r0 + chunk]
        n = b.shape[0]
        q = np.empty((n, nsb, 256), dtype=np.uint8)
        for half in range(2):
            L = b[:, :, 64 * half: 64 * half + 64].astype(np.uint16)
            H = b[:, :, 128 + 32 * half: 128 + 32 * half + 32].astype(np.uint16)
            base = 128 * half
            q[:, :, base + l] = (L[:, :, l] & 0xF) | (((H[:, :, l] >> 0) & 3) << 4)
            q[:, :, base + 32 + l] = (L[:, :, l + 32] & 0xF) | (((H[:, :, l] >> 2) & 3) << 4)
            q[:, :, base + 64 + l] = (L[:, :, l] >> 4) | (((H[:, :, l] >> 4) & 3) << 4)
            q[:, :, base + 96 + l] = (L[:, :, l + 32] >> 4) | (((H[:, :, l] >> 6) & 3) << 4)
        q = q.reshape(n, cols)
        lo = q & 0xF
        hi = q >> 4
        out[0] += (lo[:, 0::2] | (lo[:, 1::2] << 4)).astype(np.uint8).tobytes()
        out[1] += (hi[:, 0::4] | (hi[:, 1::4] << 2) | (hi[:, 2::4] << 4) | (hi[:, 3::4] << 6)).astype(np.uint8).tobytes()
        out[2] += b[:, :, 192:208].reshape(n, nsb * 16).tobytes()   # sc[i/16] is already in natural order
        out[3] += b[:, :, 208:210].reshape(n, nsb * 2).tobytes()    # one f16 per super-block
    return [bytes(p) for p in out]


def check_q6_planes(planes, raw, rows, cols, n=64):
    """Decode the first n rows from the planes and require bit-exact equality with the Q6_K decode."""
    from quant import q6k_dequant
    ql = np.frombuffer(planes[0], np.uint8).reshape(rows, cols // 2)[:n]
    qh = np.frombuffer(planes[1], np.uint8).reshape(rows, cols // 4)[:n]
    sc = np.frombuffer(planes[2], np.int8).reshape(rows, cols // 16)[:n].astype(np.float32)
    d = np.frombuffer(planes[3], np.float16).reshape(rows, cols // 256)[:n].astype(np.float32)
    lo = np.empty((n, cols), np.int32)
    lo[:, 0::2], lo[:, 1::2] = ql & 0xF, ql >> 4
    hi = np.empty((n, cols), np.int32)
    for j in range(4):
        hi[:, j::4] = (qh >> (2 * j)) & 3
    q = (lo | (hi << 4)) - 32
    w = np.repeat(d, 256, axis=1) * np.repeat(sc, 16, axis=1) * q
    ref = q6k_dequant(bytes(np.frombuffer(raw, np.uint8)[: n * (cols // 256) * 210]), n, cols)
    assert np.array_equal(w, ref), "q6 plane repack mismatch"
    print(f"q6s planes verified bit-exact on {n} rows")


def write_tokenizer(tok_json, out_path):
    """u32 n_vocab, n_vocab x (u32 len, bytes) | u32 n_merges, n x (u32 left, u32 right, u32 merged)
       | u32 n_special, n x (u32 id, u32 len, bytes).  Merge rank = index."""
    t = json.load(open(tok_json, encoding="utf-8"))
    vocab = t["model"]["vocab"]
    id_to_tok = [None] * len(vocab)
    for s, i in vocab.items():
        id_to_tok[i] = s
    with open(out_path, "wb") as f:
        f.write(struct.pack("<I", len(id_to_tok)))
        for s in id_to_tok:
            b = s.encode("utf-8")
            f.write(struct.pack("<I", len(b)) + b)
        merges = []
        for pair in t["model"]["merges"]:
            a, b = pair if isinstance(pair, list) else pair.split(" ", 1)
            ia, ib, im = vocab.get(a), vocab.get(b), vocab.get(a + b)
            if ia is not None and ib is not None and im is not None:
                merges.append((ia, ib, im))
        f.write(struct.pack("<I", len(merges)))
        f.write(np.asarray(merges, dtype=np.uint32).tobytes())
        sp = t["added_tokens"]
        f.write(struct.pack("<I", len(sp)))
        for a in sp:
            b = a["content"].encode("utf-8")
            f.write(struct.pack("<II", a["id"], len(b)) + b)
    print(f"tokenizer.bin: {len(id_to_tok)} tokens, {len(merges)} merges, {len(sp)} specials")


def main(model_dir, out_dir, write_experts=True):
    os.makedirs(out_dir, exist_ok=True)
    g = GGUF(os.path.join(model_dir, "gemma-4-26B_q4_0-it.gguf"))
    mm = np.memmap(g.path, dtype=np.uint8, mode="r")

    # ---- experts ----
    if write_experts:
        write_experts_bin(g, mm, out_dir)
    write_gpu_bin(g, mm, out_dir)
    write_tokenizer(os.path.join(model_dir, "tokenizer.json"), os.path.join(out_dir, "tokenizer.bin"))


def write_experts_bin(g, mm, out_dir):
    with open(os.path.join(out_dir, "experts.bin"), "wb") as f:
        pad = b"\0" * (EXP_STRIDE - EXP_BYTES)
        for l in range(N_LAYERS):
            gu = g.tensors[f"blk.{l}.ffn_gate_up_exps.weight"]
            dn = g.tensors[f"blk.{l}.ffn_down_exps.weight"]
            assert gu.shape == (N_EXP, 2 * EXP_FF, H) and dn.shape == (N_EXP, H, EXP_FF)
            gper, dper = gu.nbytes // N_EXP, dn.nbytes // N_EXP
            for e in range(N_EXP):
                gq, gd = split_q4(mm[gu.offset + e * gper: gu.offset + (e + 1) * gper], 2 * EXP_FF, H)
                dq, dd = split_q4(mm[dn.offset + e * dper: dn.offset + (e + 1) * dper], H, EXP_FF)
                f.write(gq + gd + dq + dd + pad)
            print(f"experts: layer {l} done", end="\r", flush=True)
    print()
    print(f"experts.bin: {os.path.getsize(os.path.join(out_dir, 'experts.bin')) / 1e9:.3f} GB, stride {EXP_STRIDE}")


def write_gpu_bin(g, mm, out_dir):
    lines = []
    with open(os.path.join(out_dir, "gpu.bin"), "wb") as f:
        def put(data):
            off = f.tell()
            f.write(data)
            f.write(b"\0" * ((-f.tell()) % 256))
            return off

        for name, ti in g.tensors.items():
            if "_exps.weight" in name:
                continue
            raw = mm[ti.offset: ti.offset + ti.nbytes]
            rows, cols = int(np.prod(ti.shape[:-1])), ti.shape[-1]
            if ti.type_name == "Q4_0":
                q, d = split_q4(raw, rows, cols)
                off = put(q + d)
                lines.append(f"{name} q4s {off} {len(q) + len(d)} " + " ".join(str(x) for x in ti.shape))
            elif ti.type_name == "Q6_K":
                planes = q6k_to_planes(raw, rows, cols)
                check_q6_planes(planes, raw, rows, cols)
                offs = [put(p) for p in planes]
                # q6s entry: offset of the ql plane; the other plane offsets follow as extra fields after the shape
                lines.append(f"{name} q6s {offs[0]} {f.tell() - offs[0]} {rows} {cols} | " + " ".join(map(str, offs)))
            elif ti.type_name == "F32":
                off = put(raw.tobytes())
                lines.append(f"{name} f32 {off} {ti.nbytes} " + " ".join(str(x) for x in ti.shape))
            else:
                raise NotImplementedError(f"{name}: {ti.type_name}")
    with open(os.path.join(out_dir, "gpu.index"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"gpu.bin: {len(lines)} tensors, {os.path.getsize(os.path.join(out_dir, 'gpu.bin')) / 1e9:.3f} GB")


if __name__ == "__main__":
    md = os.path.expanduser("~/models/gemma4-26b")
    main(md, os.path.join(md, "engine"), write_experts="--skip-experts" not in sys.argv)
