"""Build the kit cfg.json for arch "ds4" (kit/gen_ds4.py).

usage: make_cfg.py OUT.json [--context N] [--chat CHAT_BLOCK.json]
Image input (kit/vision/deepseek.py): on when the quant has vision.safetensors; DS4_VISION=0 turns it off, DS4_VISION=1 requires the file.
Parameter files: every safetensors file of the quant that holds a tensor the program binds (not routed-*, which the
packed file replaces), ds4-moe.safetensors, ds4-aux.safetensors, ds4-woa.safetensors. Tensor table: name -> {type, shape, bytes, hf}.
"""
import os
import argparse
import json
import struct
import sys
from pathlib import Path

QUANT = Path(os.environ.get("DS4_MODEL_DIR", Path.home() / "models/ds41-1214/DeepSeek-V4.1-Flash-1214-One-DGX-Spark"))
LOOMW = Path(os.environ.get("DS4_WORK_DIR", Path.home() / "models/ds41-1214/loom"))
ROOT = Path(__file__).resolve().parent.parent
DT = {"I32": "i32", "I16": "i16", "F16": "f16", "BF16": "bf16", "F32": "f32", "I8": "i8", "U8": "u8", "F8_E4M3": "u8", "F8_E8M0": "u8"}


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def engram_pad():
    import sys as _s
    _s.path.insert(0, str(ROOT / "x3k"))
    import gen_engram
    return gen_engram.tmap(ROOT / "ref/tokenizer.json")[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--chat", default=str(ROOT / "ds4/chat/chat_block.json"))
    a = ap.parse_args()
    files, tens = [], {}
    sources = sorted(p for p in QUANT.glob("*.safetensors") if not p.name.startswith(("routed-", "vision", "mtp-")))
    sources += [LOOMW / "ds4-moe.safetensors", LOOMW / "ds4-aux.safetensors", LOOMW / "ds4-aux-parts.safetensors", LOOMW / "ds4-woa.safetensors"]
    sources += [LOOMW / "ds4-engram-1.safetensors", LOOMW / "ds4-engram-14.safetensors"]
    if os.environ.get("DS4_DSPARK", "0") == "1":
        sources += [QUANT / "mtp-dense.safetensors", QUANT / "mtp-native.safetensors", LOOMW / "ds4-mtp.safetensors"]
    tower = QUANT / "vision.safetensors"
    vision = os.environ.get("DS4_VISION") or str(int(tower.exists()))
    if vision != "0":
        sources.append(tower)
    for p in sources:
        h = header(p)
        used = False
        for k, v in h.items():
            if k == "__metadata__" or ".experts." in k or (p == tower and not (k.startswith("layers.") and k.endswith(".gate.bias_vl"))) or (p.name.startswith("ds4-engram") and ".embed." not in k):
                continue
            a0, a1 = v["data_offsets"]
            shape = list(reversed(v["shape"])) or [1]
            tens[k] = {"type": DT[v["dtype"]], "shape": shape, "bytes": a1 - a0, "hf": k}
            used = True
        if used:
            files.append(str(p))
    hcfg = json.loads((ROOT / "ref/config.json").read_text())
    tc = hcfg["text_config"]
    # trunk-required names (gen_llm sizes token_embd / output): token_embd -> the bf16 embedding; output.weight is a
    # placeholder the head rewrite replaces (sized as bf16 so the trunk's head text generates)
    tens["token_embd.weight"] = dict(tens["embed.weight"], hf="embed.weight")
    tens["output.weight"] = {"type": "bf16", "shape": [5120, 129280], "bytes": 5120 * 129280 * 2, "hf": "embed.weight"}
    chat = json.loads(Path(a.chat).read_text()) if Path(a.chat).exists() else None
    cfg = {
        "name": "DeepSeek-V4.1-Flash-1214", "arch": "ds4",
        "hidden": 5120, "layers": 40, "heads": 16, "kv_heads": 2, "head_dim": 256, "kv_layers": 3,
        "vocab": 129280, "ffn": 2304, "rms_eps": 1e-20, "rope_theta": 10000.0, "rope_dims": 64,
        "context_length": a.context, "prefill_capacity": 2048,
        "eos_id": hcfg["eos_token_id"], "bos_id": hcfg["bos_token_id"], "extra_eos_ids": [],
        "tied_embeddings": False, "qk_norm": False, "attn_gate": False, "post_norms": False,
        "moe": {"experts": 384, "used": 6, "ffn": 2304, "leading_dense": 0, "gating": 2, "norm_weights": True, "scale": 1.5, "probs_bias": True, "shared_ffn": 2304},
        "expert_topp": 0.85,
        "source": {"kind": "safetensors"},
        "weights": {"format": "safetensors", "files": files},
        "tensors": tens,
        "ds4": {"compress_ratios": tc["compress_ratios"], "engram_pad": engram_pad()},
    }
    if chat:
        cfg["chat"] = chat
    if vision != "0":
        sys.path.insert(0, str(ROOT / "kit/vision"))
        import deepseek
        cfg["vision"] = deepseek.config(tower)
    Path(a.out).write_text(json.dumps(cfg, indent=1))
    print(f"{len(tens)} tensors, {len(files)} files, chat {'yes' if chat else 'MISSING'}, image input {'on' if vision != '0' else 'off'}")


if __name__ == "__main__":
    main()
