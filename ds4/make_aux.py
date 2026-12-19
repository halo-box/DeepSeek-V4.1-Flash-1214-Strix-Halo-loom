"""Write the aux parameter file: RoPE tables for both theta sets, exact in float64, stored f32.

rope.{plain,yarn}.{hi,lo}: [1024][32][2] f32 = (cos, sin) of pos * freq_i for pos = a * 1024 (hi) and pos = b (lo);
a rotation at pos = a * 1024 + b is hi[a] * lo[b] (complex). Covers positions < 1048576.
usage: make_aux.py OUT.safetensors
"""
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

# The 32 frequencies of each theta set as the reference computes them (torch float32: base ** (arange / dim), the YaRN ramp), as float32
# bytes: another library may round the last bit differently.
FREQS = {name: np.frombuffer(bytes.fromhex(h), np.float32).astype(np.float64) for name, h in {
    "plain":
    "0000803f11f93f3f9af50f3f9be8d73e9be8a13e23d4723e8718363e778d083ecdcccc3d0d94993dc255663d15ba2c3de386013d4f43c23c39ad913cf27b5a3c"
    "0ad7233cb0b9f53b9c44b83b772e8a3b383e4f3b0d691b3b2815e93a8ec9ae3a6f12833a8c94443a166a133a2517dd3960cba53915a8783953773a3972d40b39",
    "yarn":
    "0000803f3a0a303f1f1cf23e017da63e2ef9643e75741d3eb48cd83d63e9943dcdcc4c3dfbd40c3d19b0c13cce30853cbf2d373c88edfb3b5e3dad3b37426e3b"
    "e17a143be014b73ab6bd5e3ace30053aafb39b39785930394d90be385f9b3e380cd7a337d043b436a6eb7736e87b2a36ff77ea35dc3ba13530bf5d354d7c1835"}.items()}


def tables(freq):
    a = np.arange(1024, dtype=np.float64)
    hi = np.outer(a * 1024, freq) % (2 * np.pi)
    lo = np.outer(a, freq) % (2 * np.pi)
    return (np.stack([np.cos(hi), np.sin(hi)], -1).astype(np.float32),
            np.stack([np.cos(lo), np.sin(lo)], -1).astype(np.float32))


def main(out):
    t = {}
    for name, f in FREQS.items():
        hi, lo = tables(f)
        t[f"rope.{name}.hi"], t[f"rope.{name}.lo"] = hi, lo
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "x3k"))
    import gen_engram
    tm, pad = gen_engram.tmap(Path(__file__).resolve().parent.parent / "ref/tokenizer.json")
    t["engram.tmap"] = tm
    save_file(t, out)
    print({k: v.shape for k, v in t.items()})


if __name__ == "__main__":
    main(sys.argv[1])
