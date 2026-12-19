"""Copies of the small tensors two parts of the split target program read (kit/gen_ds4.py PART_COPIES): loom-serve places a program's
parameters as one block, so a tensor of another part's block needs a copy of its own (name + ".p<part>").
usage: make_aux_parts.py ds4-aux.safetensors OUT.safetensors"""
import sys
from pathlib import Path

from safetensors.numpy import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kit"))
from gen_ds4 import PART_COPIES  # noqa: E402

if __name__ == "__main__":
    aux = load_file(sys.argv[1])
    save_file({f"{n}.p{k}": aux[n] for k, names in PART_COPIES.items() for n in names}, sys.argv[2])
