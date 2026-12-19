"""Per-layer residual streams of ref_model on a golden prompt: results/golden/{name}_reftrace.pt (list of [S, 4, H])."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def main(name):
    sys.path.insert(0, str(ROOT))
    import golden
    import ref_model
    g = json.loads((golden.GOLD / f"{name}.json").read_text())
    m = ref_model.Model(ROOT.parent / "ref/tokenizer.json")
    trace = []
    logits = m.forward(g["full_ids"][:-1], trace=trace)
    torch.save([t.float().cpu() for t in trace] + [logits.float().cpu()], golden.GOLD / f"{name}_reftrace.pt")
    print("saved", len(trace))


if __name__ == "__main__":
    main(sys.argv[1])
