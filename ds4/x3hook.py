"""Record inputs/outputs of exllamav3's attention and MLP modules of given layers on a golden prompt (.venv-x3).
Saves results/golden/{name}_x3hook.pt: {"L{i}.attn.in": ..., "L{i}.attn.out": ..., "L{i}.mlp.in": ..., "L{i}.mlp.out": ...}."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
MODEL = Path.home() / "models/ds41-1214/x3merged"


@torch.inference_mode()
def main(name, layers):
    sys.path.insert(0, str(ROOT))
    import golden
    from exllamav3 import Config, Model
    from exllamav3.modules.transformer import TransformerBlock
    config = Config.from_directory(str(MODEL))
    config.infer_params.no_reconstruct = True
    model = Model.from_config(config)
    model.load(progressbar=True)
    rec = {}
    blocks = [m for m, _, _ in model.fwd_modules if isinstance(m, TransformerBlock)]
    for li in layers:
        for part in ("attn", "mlp"):
            mod = getattr(blocks[li], part)
            orig = mod.forward

            def fwd(x, params, *a, _o=orig, _k=f"L{li}.{part}", **kw):
                y = _o(x, params, *a, **kw)
                rec[_k + ".in"] = x.float().cpu().clone()
                rec[_k + ".out"] = y.float().cpu().clone()
                return y
            mod.forward = fwd
    g = json.loads((golden.GOLD / f"{name}.json").read_text())
    model.forward(torch.tensor([g["full_ids"][:-1]], dtype=torch.long), {"attn_mode": "flash_attn_nc"})
    torch.save(rec, golden.GOLD / f"{name}_x3hook.pt")
    print({k: tuple(v.shape) for k, v in rec.items()})


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]])
