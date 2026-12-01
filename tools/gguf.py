"""Minimal GGUF reader (stdlib only). Written from the GGUF file-format spec; no ggml/llama.cpp code.

Layout (little endian):
  magic "GGUF" | u32 version | u64 n_tensors | u64 n_kv
  n_kv x (string key, u32 type, value)
  n_tensors x (string name, u32 n_dims, u64 dims[n_dims] (innermost first), u32 ggml_type, u64 offset)
  padding to `general.alignment` (default 32), then tensor data; offsets are relative to that point.
"""
import struct
import sys
from dataclasses import dataclass

# ggml tensor types we may meet: id -> (name, block_elems, block_bytes)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 14: ("Q6_K", 256, 210), 30: ("BF16", 1, 2),
}
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


@dataclass
class TensorInfo:
    name: str
    shape: tuple  # outermost first (row-major convention, i.e. reversed GGUF dims)
    ggml_type: int
    offset: int   # absolute file offset
    nbytes: int

    @property
    def type_name(self):
        return GGML_TYPES.get(self.ggml_type, (f"type{self.ggml_type}",))[0]


class GGUF:
    def __init__(self, path):
        self.path = path
        self.f = open(path, "rb")
        f = self.f
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        self.version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        self.kv = {}
        for _ in range(n_kv):
            key = self._str()
            (t,) = struct.unpack("<I", f.read(4))
            self.kv[key] = self._val(t)
        infos = []
        for _ in range(n_tensors):
            name = self._str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            t, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, tuple(reversed(dims)), t, off))
        align = self.kv.get("general.alignment", 32)
        base = (f.tell() + align - 1) // align * align
        self.data_start = base
        self.tensors = {}
        for name, shape, t, off in infos:
            n = 1
            for d in shape:
                n *= d
            _, be, bb = GGML_TYPES.get(t, ("?", 1, 0))
            self.tensors[name] = TensorInfo(name, shape, t, base + off, n // be * bb)

    def _str(self):
        (n,) = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode("utf-8", errors="replace")

    def _val(self, t):
        if t in _SCALAR:
            fmt = _SCALAR[t]
            return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]
        if t == 8:
            return self._str()
        if t == 9:
            et, n = struct.unpack("<IQ", self.f.read(12))
            return [self._val(et) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {t}")

    def read(self, name):
        ti = self.tensors[name]
        self.f.seek(ti.offset)
        return self.f.read(ti.nbytes)


def main(path):
    g = GGUF(path)
    print(f"GGUF v{g.version}  tensors={len(g.tensors)}  data_start={g.data_start}")
    print("== metadata")
    for k, v in g.kv.items():
        if isinstance(v, list):
            preview = v[:8] if len(v) <= 64 else f"[{len(v)} items] first: {v[:5]}"
            print(f"  {k} = {preview}")
        else:
            s = str(v)
            print(f"  {k} = {s[:200]}{'...' if len(s) > 200 else ''}")
    print("== tensors (non-block, blk.0, blk.5)")
    for n, ti in g.tensors.items():
        if n.startswith("blk.") and not (n.startswith("blk.0.") or n.startswith("blk.5.")):
            continue
        print(f"  {n:45s} {ti.type_name:5s} {str(ti.shape):22s} {ti.nbytes/1e6:9.2f} MB")
    by_type = {}
    for ti in g.tensors.values():
        c = by_type.setdefault(ti.type_name, [0, 0])
        c[0] += 1
        c[1] += ti.nbytes
    print("== bytes by type:", {k: (v[0], f"{v[1]/1e9:.3f} GB") for k, v in by_type.items()})
    end = max(ti.offset + ti.nbytes for ti in g.tensors.values())
    import os
    print(f"== last tensor ends at {end}, file size {os.path.getsize(path)}")


if __name__ == "__main__":
    main(sys.argv[1])
