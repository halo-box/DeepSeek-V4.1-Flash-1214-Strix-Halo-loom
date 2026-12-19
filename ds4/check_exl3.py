import os
import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).parent))
import exl3
import remote_st

SRC = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
QUANT = Path(os.environ.get("DS4_MODEL_DIR", Path.home() / "models/ds41-1214/DeepSeek-V4.1-Flash-1214-One-DGX-Spark"))


def e4m3(u8):
    import torch
    return torch.from_numpy(u8.copy()).view(torch.float8_e4m3fn).float().numpy()


def e8m0(u8):
    return np.ldexp(np.float32(1), u8.astype(np.int32) - 127)


def fp8_weight(name):
    shard = remote_st.shard_of(SRC, name + ".weight")
    t = remote_st.fetch(SRC, shard, [name + ".weight", name + ".scale"])
    w = e4m3(t[name + ".weight"][0])
    s = e8m0(t[name + ".scale"][0])
    s = np.repeat(np.repeat(s, 32, 0), 32, 1)[: w.shape[0], : w.shape[1]]
    return w * s


def exl3_tensors(prefix):
    idx = json.loads((QUANT / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for part in ("trellis", "suh", "svh"):
        key = f"{prefix}.{part}"
        with safe_open(QUANT / idx[key], "numpy") as f:
            out[part] = f.get_tensor(key)
    return out


def main(name):
    ref = fp8_weight(name)
    q = exl3_tensors(name)
    print(name, "trellis", q["trellis"].shape, "ref", ref.shape)
    w = exl3.dense_weight(q["trellis"], q["suh"], q["svh"])
    err = np.linalg.norm(w - ref) / np.linalg.norm(ref)
    cos = (w * ref).sum() / np.linalg.norm(w) / np.linalg.norm(ref)
    print(f"rel_err {err:.4f} cos {cos:.5f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "layers.0.attn.wq_a")
