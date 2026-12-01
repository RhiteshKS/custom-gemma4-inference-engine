"""Numpy decoders for the two block formats in Google's Gemma-4 QAT GGUF.

Q4_0  (32 weights, 18 bytes):  f16 d | 16 bytes of nibbles
      w[j]    = ((qs[j] & 0xF) - 8) * d     j = 0..15
      w[j+16] = ((qs[j] >> 4)  - 8) * d
Q6_K  (256 weights, 210 bytes): ql[128] low 4 bits | qh[64] high 2 bits | int8 sc[16] | f16 d
      w = d * sc[sub] * (q6 - 32), q6 = 6-bit value assembled from ql/qh (see q6k_dequant)
"""
import numpy as np


def q4_0_unpack(raw: bytes, rows: int, cols: int):
    """-> (q int8 [rows, cols] in -8..7, d float32 [rows, cols/32])"""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols // 32, 18)
    d = b[:, :, :2].copy().view(np.float16)[..., 0].astype(np.float32)
    qs = b[:, :, 2:]
    lo = (qs & 0xF).astype(np.int8) - 8
    hi = (qs >> 4).astype(np.int8) - 8
    q = np.concatenate([lo, hi], axis=2).reshape(rows, cols)
    return q, d


def q4_0_dequant(raw: bytes, rows: int, cols: int) -> np.ndarray:
    q, d = q4_0_unpack(raw, rows, cols)
    return (q.reshape(rows, cols // 32, 32).astype(np.float32) * d[:, :, None]).reshape(rows, cols)


def q6k_dequant(raw: bytes, rows: int, cols: int) -> np.ndarray:
    nb = rows * cols // 256
    b = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 210)
    ql = b[:, 0:128].astype(np.int32)
    qh = b[:, 128:192].astype(np.int32)
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    d = b[:, 208:210].copy().view(np.float16)[:, 0].astype(np.float32)
    out = np.empty((nb, 256), dtype=np.float32)
    for half in range(2):  # each half covers 128 weights
        L = ql[:, 64 * half: 64 * half + 64]
        H = qh[:, 32 * half: 32 * half + 32]
        s = sc[:, 8 * half: 8 * half + 8]
        l = np.arange(32)
        q1 = ((L[:, l] & 0xF) | (((H[:, l] >> 0) & 3) << 4)) - 32
        q2 = ((L[:, l + 32] & 0xF) | (((H[:, l] >> 2) & 3) << 4)) - 32
        q3 = ((L[:, l] >> 4) | (((H[:, l] >> 4) & 3) << 4)) - 32
        q4 = ((L[:, l + 32] >> 4) | (((H[:, l] >> 6) & 3) << 4)) - 32
        is_ = l // 16
        base = 128 * half
        out[:, base + l] = d[:, None] * s[:, is_ + 0] * q1
        out[:, base + 32 + l] = d[:, None] * s[:, is_ + 2] * q2
        out[:, base + 64 + l] = d[:, None] * s[:, is_ + 4] * q3
        out[:, base + 96 + l] = d[:, None] * s[:, is_ + 6] * q4
    return out.reshape(rows, cols)


def dequant(g, name) -> np.ndarray:
    ti = g.tensors[name]
    raw = g.read(name)
    if ti.type_name == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(ti.shape).copy()
    rows = int(np.prod(ti.shape[:-1]))
    cols = ti.shape[-1]
    if ti.type_name == "Q4_0":
        return q4_0_dequant(raw, rows, cols).reshape(ti.shape)
    if ti.type_name == "Q6_K":
        return q6k_dequant(raw, rows, cols).reshape(ti.shape)
    raise NotImplementedError(ti.type_name)
