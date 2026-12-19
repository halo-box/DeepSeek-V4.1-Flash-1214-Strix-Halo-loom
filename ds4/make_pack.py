"""Write the packed-expert parameter file (streamed, one layer in memory at a time).

Tensors per backbone layer L (x3k/pack.py layout): ds4.moe.L.blob i32 [words], ds4.moe.L.table i32 [385][8],
ds4.moe.L.suh13 f16 [385][2][5120], ds4.moe.L.svh13 f16 [385][2][2304], ds4.moe.L.suh2 f16 [385][2304], ds4.moe.L.svh2 f16 [385][5120].
usage: make_pack.py OUT.safetensors [LAYERS ...]   (default all 40)
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "x3k"))
import pack  # noqa: E402

E, H, I = 384, 5120, 2304


def layer_shapes(rd, L):
    words = 0
    for e in list(range(E)) + ["s"]:
        base = f"layers.{L}.ffn.experts.{e}" if e != "s" else f"layers.{L}.ffn.shared_experts"
        for w in ("w1", "w3", "w2"):
            name = base + f".{w}.trellis"
            f = rd.map[name]
            if f not in rd.files:
                from safetensors import safe_open
                rd.files[f] = safe_open(rd.root / f, "np")
            shp = rd.files[f].get_slice(name).get_shape()
            words += shp[0] * shp[1] * shp[2] // 2
    return {"blob": ("I32", [words]), "table": ("I32", [E + 1, 8]), "suh13": ("F16", [E + 1, 2, H]),
            "svh13": ("F16", [E + 1, 2, I]), "suh2": ("F16", [E + 1, I]), "svh2": ("F16", [E + 1, H])}


def main(out, layers):
    rd = pack.Reader()
    hdr, off, order = {}, 0, []
    size = {"I32": 4, "F16": 2}
    for L in layers:
        for k, (dt, shp) in layer_shapes(rd, L).items():
            n = int(np.prod(shp)) * size[dt]
            name = f"ds4.moe.{L}.{k}"
            hdr[name] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + n]}
            order.append((L, k, n))
            off += n
    hb = json.dumps(hdr).encode()
    hb += b" " * (-len(hb) % 8)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        cur = None
        for L, k, n in order:
            if cur is None or cur[0] != L:
                cur = (L, pack.pack_layer(rd, f"layers.{L}.ffn", E))
                print("layer", L, flush=True)
            arr = np.ascontiguousarray(cur[1][k])
            assert arr.nbytes == n, (L, k, arr.nbytes, n)
            f.write(arr.tobytes())
    print("wrote", out, off / 2**30, "GiB")


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]] or list(range(40)))
