"""Pack one layer's routed experts + shared expert of the EXL3 quant into the grouped MoE layout (gen_moe_x3.py)."""
import os
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

QUANT = Path(os.environ.get("DS4_MODEL_DIR", Path.home() / "models/ds41-1214/DeepSeek-V4.1-Flash-1214-One-DGX-Spark"))


class Reader:
    def __init__(self, root=QUANT):
        self.root = root
        self.map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}

    def get(self, name):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(self.root / f, "np")
        return self.files[f].get_tensor(name)


def pack_layer(rd, prefix, n_experts):
    """prefix e.g. 'layers.3.ffn' -> dict(blob i32, table i32 [E+1][8], suh13, svh13, suh2, svh2)."""
    names = [f"{prefix}.experts.{e}" for e in range(n_experts)] + [f"{prefix}.shared_experts"]
    words, table = [], np.zeros((len(names), 8), np.int32)
    suh13, svh13, suh2, svh2 = [], [], [], []
    off = 0
    for e, base in enumerate(names):
        for j, w in enumerate(("w1", "w3", "w2")):
            tr = np.ascontiguousarray(rd.get(f"{base}.{w}.trellis"))
            k2 = tr.shape[2] // 8
            v = tr.view(np.int32).reshape(-1)
            table[e, 2 * j], table[e, 2 * j + 1] = off, k2
            words.append(v)
            off += v.size
        suh13.append(np.stack([rd.get(f"{base}.w1.suh"), rd.get(f"{base}.w3.suh")]))
        svh13.append(np.stack([rd.get(f"{base}.w1.svh"), rd.get(f"{base}.w3.svh")]))
        suh2.append(rd.get(f"{base}.w2.suh"))
        svh2.append(rd.get(f"{base}.w2.svh"))
    assert off < 2 ** 31
    return dict(blob=np.concatenate(words), table=table, suh13=np.stack(suh13).astype(np.float16),
                svh13=np.stack(svh13).astype(np.float16), suh2=np.stack(suh2).astype(np.float16),
                svh2=np.stack(svh2).astype(np.float16))
