"""Derived tensors for the DSpark drafter's MoE (3 draft layers mtp.0 .. mtp.2): each layer's 128 routed experts + shared
expert packed exactly like ds4-moe.safetensors (x3k/pack.py), the table and rotation vectors padded to the target's
384 + 1 rows (rows 128 .. 383 unused; the shared expert in row 384) so the decode MoE kernels apply unchanged:
  ds4.moe.mtpJ.{blob, table, suh13, svh13, suh2, svh2}
usage: make_mtp.py OUT.safetensors"""
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "x3k"))
import pack  # noqa: E402

E_DRAFT, E_TARGET, LAYERS = 128, 384, 3


def pad(a, rows, shared_row):
    out = np.zeros((rows,) + a.shape[1:], a.dtype)
    out[:E_DRAFT] = a[:E_DRAFT]
    out[shared_row] = a[E_DRAFT]
    return out


def main(out):
    rd = pack.Reader()
    t = {}
    for j in range(LAYERS):
        p = pack.pack_layer(rd, f"mtp.{j}.ffn", E_DRAFT)
        t[f"ds4.moe.mtp{j}.blob"] = p["blob"]
        for k in ("table", "suh13", "svh13", "suh2", "svh2"):
            t[f"ds4.moe.mtp{j}.{k}"] = pad(p[k], E_TARGET + 1, E_TARGET)
    save_file(t, out)
    print({k: v.shape for k, v in t.items() if k.endswith("table")})


if __name__ == "__main__":
    main(sys.argv[1])
