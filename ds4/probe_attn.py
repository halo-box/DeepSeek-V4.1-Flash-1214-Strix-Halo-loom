"""Feed exllamav3's recorded attention/MLP inputs (x3hook.py) through ref_model's and compare outputs."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import golden  # noqa: E402
import ref_model as R  # noqa: E402


def rel(a, b, sl):
    return ((a[sl] - b[sl]).norm() / b[sl].norm()).item()


def main(name, layers):
    rec = torch.load(golden.GOLD / f"{name}_x3hook.pt")
    m = R.Model.__new__(R.Model)
    m.c, m.w, m.engram, m.expert_topp = R.CFG, R.Weights(), {}, None
    for li, rule in [(l, r) for l in layers for r in (None,)]:
        m.pool_rule = rule
        R.EMULATE_QUANT = __import__("os").environ.get("EMUQ", "1") == "1"
        x = rec[f"L{li}.attn.in"][0].to(R.DEV)
        y = m.attention(li, x, {}).cpu()
        ref = rec[f"L{li}.attn.out"][0]
        print(f"L{li} attn rule={rule}: early {rel(y, ref, slice(0, 9)):.4f} late {rel(y, ref, slice(9, None)):.4f}  "
              f"per-pos {[round(((y[p] - ref[p]).norm() / ref[p].norm()).item(), 3) for p in range(min(12, y.shape[0]))]}")



if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]])
