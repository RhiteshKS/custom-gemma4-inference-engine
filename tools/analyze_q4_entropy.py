"""Lossless compressibility of the Q4_0 expert weights (experts.bin), before writing any compression kernel.

Usage: analyze_q4_entropy.py EXPERTS_BIN [N_EXPERTS]   (needs numpy; ~/venvs/gemma4/bin/python)

Expert chunk layout (config.h): gate|up nibbles [1408 rows][88 blocks][16 B] | gate|up f16 scales [1408][88] |
down nibbles [2816][22][16 B] | down f16 scales [2816][22]; byte j of a block = element j (low) | element j+16 (high).
Reports, over a sample of experts spread across layers:
  - order-0 entropy of the 4-bit weights (global histogram, per-row histograms, per-expert histograms)
  - entropy of a weight given its neighbour in the block (order-1), and of whole bytes (2 weights)
  - f16 block-scale entropy: raw, exponent / mantissa split, delta to the previous scale of the row
  - practical lossless codecs on whole experts (zlib -9, lzma preset 9): the ratio a real coder would reach
  - bits per weight: 4.5 today (4 + 16/32) vs the entropy bounds above
"""
import lzma
import sys
import zlib

import numpy as np

H, F, NE, L = 2816, 704, 128, 30
NBH, NBF = H // 32, F // 32
GU_QS = 2 * F * NBH * 16
GU_D = 2 * F * NBH * 2
DN_QS = H * NBF * 16
DN_D = H * NBF * 2
EXPERT_BYTES = GU_QS + GU_D + DN_QS + DN_D
STRIDE = (EXPERT_BYTES + 4095) // 4096 * 4096
WEIGHTS = 2 * F * H + H * F


def entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def nibbles(qs, rows, nb):
    """[rows][nb*32] uint8 values 0..15 in element order"""
    b = qs.reshape(rows, nb, 16)
    lo, hi = b & 0x0F, b >> 4
    return np.concatenate([lo, hi], axis=2).reshape(rows, nb * 32)


def main():
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 96
    data = np.memmap(path, dtype=np.uint8, mode="r")
    ids = [(i * 37) % (L * NE) for i in range(n)]  # spread over layers and experts
    hist = np.zeros(16, np.int64)
    pair = np.zeros((16, 16), np.int64)
    byte_hist = np.zeros(256, np.int64)
    row_bits = expert_bits = 0.0
    n_rows = n_w = 0
    sc_hist = np.zeros(65536, np.int64)
    exp_hist = np.zeros(32, np.int64)
    man_hist = np.zeros(1024, np.int64)
    dsc_hist = {}
    n_scales = 0
    zl = lz = raw = 0
    for k, eid in enumerate(ids):
        chunk = np.asarray(data[eid * STRIDE: eid * STRIDE + EXPERT_BYTES])
        o = 0
        parts = []
        for qs_len, d_len, rows, nb in ((GU_QS, GU_D, 2 * F, NBH), (DN_QS, DN_D, H, NBF)):
            qs = chunk[o: o + qs_len]
            d = chunk[o + qs_len: o + qs_len + d_len].view(np.uint16).reshape(rows, nb)
            o += qs_len + d_len
            w = nibbles(qs, rows, nb)
            parts.append(w)
            h = np.bincount(w.ravel(), minlength=16)
            hist += h
            byte_hist += np.bincount(qs, minlength=256)
            # per-row adaptive order-0 (ideal per-row model, ignores model cost)
            for r in range(0, rows, 16):  # sample every 16th row (cost)
                row_bits += entropy(np.bincount(w[r], minlength=16)) * w.shape[1]
                n_rows += w.shape[1]
            # neighbour pairs within each 32-element block
            blk = w.reshape(rows, nb, 32)
            a, b = blk[:, :, :-1].ravel(), blk[:, :, 1:].ravel()
            pair += np.bincount(a.astype(np.int64) * 16 + b, minlength=256).reshape(16, 16)
            # scales
            sc_hist += np.bincount(d.ravel(), minlength=65536)
            exp_hist += np.bincount(((d >> 10) & 0x1F).ravel(), minlength=32)
            man_hist += np.bincount((d & 0x3FF).ravel(), minlength=1024)
            delta = (d[:, 1:].astype(np.int32) - d[:, :-1].astype(np.int32)).ravel()
            u, c = np.unique(delta, return_counts=True)
            for x, y in zip(u.tolist(), c.tolist()):
                dsc_hist[x] = dsc_hist.get(x, 0) + y
            n_scales += d.size
        all_w = np.concatenate([p.ravel() for p in parts])
        expert_bits += entropy(np.bincount(all_w, minlength=16)) * all_w.size
        n_w += all_w.size
        if k < 24:  # practical codecs on whole experts (slow)
            b = chunk.tobytes()
            raw += len(b)
            zl += len(zlib.compress(b, 9))
            lz += len(lzma.compress(b, preset=9))
    h0 = entropy(hist)
    h_pair = entropy(pair.ravel())
    h_cond = h_pair - entropy(pair.sum(axis=1))
    h_byte = entropy(byte_hist)
    h_sc = entropy(sc_hist)
    h_exp, h_man = entropy(exp_hist), entropy(man_hist)
    h_dsc = entropy(np.array(list(dsc_hist.values()), dtype=np.int64))
    print(f"sample: {n} experts ({n * EXPERT_BYTES / 1e6:.0f} MB), {n_w / 1e6:.0f}M weights, {n_scales / 1e6:.2f}M scales")
    print("4-bit weight histogram (value 0..15, %):", " ".join(f"{100 * x / hist.sum():.1f}" for x in hist))
    print(f"weights: order-0 entropy {h0:.3f} bits (global), {expert_bits / n_w:.3f} (per-expert model), "
          f"{row_bits / n_rows:.3f} (per-row model, model cost ignored)")
    print(f"weights: order-1 (given the previous weight in the block) {h_cond:.3f} bits; per byte (2 weights) "
          f"{h_byte / 2:.3f} bits/weight")
    print(f"scales (f16, 1 per 32 weights): raw entropy {h_sc:.2f} bits (exponent {h_exp:.2f} + mantissa {h_man:.2f}); "
          f"delta to previous scale in the row {h_dsc:.2f} bits")
    base = 4 + 16 / 32
    best_w = min(h0, expert_bits / n_w, h_cond)
    best_s = min(h_sc, h_dsc)
    print(f"bits per weight: stored {base:.3f}; entropy bound {best_w + best_s / 32:.3f} "
          f"(weights {best_w:.3f} + scales {best_s / 32:.3f}) -> at most {100 * (1 - (best_w + best_s / 32) / base):.1f}% "
          f"fewer bytes")
    if raw:
        print(f"practical codecs on {raw / 1e6:.0f} MB of whole experts: zlib -9 {100 * zl / raw:.1f}%, "
              f"lzma -9 {100 * lz / raw:.1f}% of the original size")


if __name__ == "__main__":
    main()
