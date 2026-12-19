"""Teacher-forced logits from exllamav3 (the quant's native framework) for the golden prompts. Run with .venv-x3.

usage: x3ref.py [--only NAME ...] [--expert-topp P]
Writes results/golden/{name}_x3.pt and prints the comparison with the Spark (golden.compare).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
MODEL = Path.home() / "models/ds41-1214/x3merged"


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    import golden
    from exllamav3 import Config, Model
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT.parent / "ref/tokenizer.json"))
    config = Config.from_directory(str(MODEL))
    config.infer_params.no_reconstruct = True
    model = Model.from_config(config)
    model.load(progressbar=True)
    for f in sorted(golden.GOLD.glob("*.json")):
        name = f.stem
        if a.only and name not in a.only:
            continue
        g = json.loads(f.read_text())
        ids = torch.tensor([g["full_ids"][:-1]], dtype=torch.long)
        logits = model.forward(ids, {"attn_mode": "flash_attn_nc"})[0].float().cpu()
        torch.save(logits, golden.GOLD / f"{name}_x3.pt")
        print(name, "x3", ids.shape[1], json.dumps(golden.compare(g, logits, tok, False)), flush=True)


if __name__ == "__main__":
    main()
