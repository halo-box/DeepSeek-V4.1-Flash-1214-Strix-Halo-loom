"""Per-module states of exllamav3 on a golden prompt (run with .venv-x3). Saves results/golden/{name}_x3trace.pt:
list of (module name, state tensor on cpu)."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
MODEL = Path.home() / "models/ds41-1214/x3merged"


@torch.inference_mode()
def main(name):
    sys.path.insert(0, str(ROOT))
    import golden
    from exllamav3 import Config, Model
    config = Config.from_directory(str(MODEL))
    config.infer_params.no_reconstruct = True
    model = Model.from_config(config)
    model.load(progressbar=True)
    g = json.loads((golden.GOLD / f"{name}.json").read_text())
    ids = torch.tensor([g["full_ids"][:-1]], dtype=torch.long)
    params = {"attn_mode": "flash_attn_nc"}
    from exllamav3.modules.hyperconnections import hc_flush
    state = model.prepare_inputs(ids, params)
    out = []
    for i, (module, mname, idx) in enumerate(model.fwd_modules):
        state = model.run_section(state, params, i, i + 1, False)
        pending = params.pop("resid_pending", None)
        if pending is not None:
            state = state + pending
        if "hc_pending" in params:
            hc_flush(params)
        if isinstance(state, torch.Tensor):
            out.append((f"{idx}:{mname}", state.float().cpu().clone()))
            print(idx, mname, tuple(state.shape), flush=True)
    torch.save(out, golden.GOLD / f"{name}_x3trace.pt")


if __name__ == "__main__":
    main(sys.argv[1])
