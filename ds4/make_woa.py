"""Derived tensors for the grouped decode wo_a (x3k/gen_x3rt.py act_g / mv_g / epi_g): per backbone layer L, the 8 output
groups' EXL3 tensors back to back, bytes unchanged:
  ds4.woa.L.trellis i32 [8 * words], ds4.woa.L.suh f16 [8, 4096], ds4.woa.L.svh f16 [8, 1024].
usage: make_woa.py OUT.safetensors"""
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_exl3 import exl3_tensors  # noqa: E402

LAYERS, G = 40, 8


def main(out):
    t = {}
    for L in range(LAYERS):
        qs = [exl3_tensors(f"layers.{L}.attn.wo_a.slice.{g}") for g in range(G)]
        assert len({q["trellis"].shape for q in qs}) == 1, L
        t[f"ds4.woa.{L}.trellis"] = np.concatenate([np.ascontiguousarray(q["trellis"]).view(np.int32).reshape(-1) for q in qs])
        t[f"ds4.woa.{L}.suh"] = np.stack([q["suh"] for q in qs]).astype(np.float16)
        t[f"ds4.woa.{L}.svh"] = np.stack([q["svh"] for q in qs]).astype(np.float16)
    save_file(t, out)
    print(len(t), "tensors")


if __name__ == "__main__":
    main(sys.argv[1])
