"""Attention-block check: exllamav3-recorded attn.in -> all Loom kernels (ds4_block.attention) -> attn.out.
usage: test_block.py LAYER [--split N]  (two epochs [0, N), [N, S); N = S: one epoch)"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import ds4_block as B  # noqa: E402
import gen_ds4attn as A  # noqa: E402
import golden  # noqa: E402
import ref_model as R  # noqa: E402
from test_attn import meta_bytes  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/block"
POOL, BLOCKS, PLANES = 64, 4, 5
PLANE_OF = {2: 1, 8: 2, 14: 3, 20: 0}
RINGOFF, PENDOFF = 0, 40 * A.RING * 1024


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def main():
    if A.PACKED:
        sys.exit("this test lays out f16 planes: run it with DS4_KV=f16")
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", type=int)
    ap.add_argument("--split", type=int, default=16)
    a = ap.parse_args()
    L = a.layer
    rec = torch.load(golden.GOLD / "france_x3hook.pt")
    h = rec[f"L{L}.attn.in"][0].numpy()
    want = rec[f"L{L}.attn.out"][0].numpy()
    S = h.shape[0]
    N = min(a.split, S)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "out").mkdir(exist_ok=True)
    wts = R.Weights()
    aux = load_file(str(Path.home() / "models/ds41-1214/loom/ds4-aux.safetensors"))
    vals, types = {}, {}

    def W(name):
        v = "%w_" + re.sub(r"[^A-Za-z0-9]", "_", name)
        if v not in vals:
            if name in aux:
                arr = aux[name]
            else:
                t = wts.get(name, "cpu")
                if t.dtype == torch.bfloat16:
                    arr = t.view(torch.int16).numpy()
                elif t.dtype == torch.int16:
                    arr = np.ascontiguousarray(t.numpy()).view(np.int32).reshape(-1)
                else:
                    arr = t.numpy()
            fn = v[1:] + ".npy"
            np.save(WORK / fn, arr)
            dt = {"int16": "i16", "int32": "i32", "float16": "f16", "float32": "f32"}[str(arr.dtype)]
            vals[v] = f'  {v} = check.file.read.npy path("{fn}") : {_t(list(arr.shape), dt)}'
            types[v] = _t(list(arr.shape), dt)
        return v

    def k2_of(name):
        return wts.get(name + ".trellis", "cpu").shape[2] // 8

    epochs = [(0, N), (N, S)] if N < S else [(0, S)]
    slot = PLANES * POOL * 1024
    arena = np.zeros(slot + PENDOFF + 4 * A.PEND * 4096, np.int8)
    origins = np.zeros(10 + BLOCKS, np.int32)
    origins.view(np.int64)[:5] = [0, slot, 0, 0, 40]
    origins[10:10 + BLOCKS] = np.arange(BLOCKS)
    np.save(WORK / "arena.npy", arena)
    np.save(WORK / "origins.npy", origins)
    fixed = {"%arena": _t([arena.size], "i8"), "%origins": _t([origins.size], "i32")}
    cases, k2s = [], set()
    allk = set()
    for e, (s0, s1) in enumerate(epochs):
        n = s1 - s0
        info = np.stack([np.zeros(n), np.arange(s0, s1), np.ones(n), np.zeros(n)], 1).astype(np.int32)
        np.save(WORK / f"info{e}.npy", info)
        np.save(WORK / f"meta{e}.npy", meta_bytes([(n, s0, 0)]))
        np.save(WORK / f"h{e}.npy", h[s0:s1])
        sz = {"%h": [n, 5120], "%qa": [n, 1280], "%qr": [n, 1280], "%q": [n, 32768], "%kvr": [n, 512], "%kv": [n, 512],
              "%kraw": [n, 512], "%sraw": [n, 512], "%lat": [n, 512], "%o": [8, n, 4096], "%ya": [n, 8192], "%y": [n, 5120],
              "%xr": [n, 8192], "%part": [4, n, 32768]}
        TY = dict(fixed)
        TY.update({k: _t(v, "f32") for k, v in sz.items()})
        TY.update({"%sel": _t([n, 512], "i32"), "%selflag": _t([n], "i32"), "%info": _t([n, 4], "i32"),
                   "%meta": _t([4 + 9 * 8192], "i32")})
        ctx = B.Ctx(W, lambda v: TY.get(v) or types.get(v) or "index", k2_of, None)
        B.attention(ctx, L)
        allk |= ctx.kernels
        k2s |= {int(m) for m in re.findall(r"%k2_(\d+)", "\n".join(ctx.lines))}
        body = "\n".join(ctx.lines)
        body = re.sub(r"%(t|info|meta|h|qa|qr|q|kvr|kv|kraw|sraw|lat|sel|selflag|o|ya|y|xr|part|og\d)\b", lambda m_: f"%{m_.group(1)}_e{e}", body)
        body = re.sub(r"%og(\d)_e(\d+) = index.mul %t_e\d+, %c\d+x : index",
                      lambda m_: f"%og{m_.group(1)}_e{m_.group(2)} = check.literal value({n * int(m_.group(1)) * 4096}) : index", body)
        alloc = "\n".join(f"  %{k[1:]}_e{e} = check.generate.fill value(0.0) : {TY[k]}" for k in sz if k != "%h")
        cases.append(f"""  %t_e{e} = check.literal value({n}) : index
  %info_e{e} = check.file.read.npy path("info{e}.npy") : {TY['%info']}
  %meta_e{e} = check.file.read.npy path("meta{e}.npy") : {TY['%meta']}
  %h_e{e} = check.file.read.npy path("h{e}.npy") : {TY['%h']}
  %sel_e{e} = check.generate.fill value(0) : {TY['%sel']}
  %selflag_e{e} = check.generate.fill value(0) : {TY['%selflag']}
{alloc}
{body}
  check.file.write.npy value(%y_e{e}) path("y{e}.npy") mode(always) : {TY['%y']}""")
    ctx_all = B.Ctx(W, None, k2_of, None)
    ctx_all.kernels = allk
    consts = B.const_text(ctx_all, [0]) + "".join(f"  %k2_{k} = index.constant {k} : index\n" for k in sorted(k2s))
    consts += "".join(f"  %plane{s} = index.constant {p} : index\n" for s, p in PLANE_OF.items())
    consts += "".join(f"  %pendoff{s} = index.constant {PENDOFF + i * A.PEND * 4096} : index\n" for i, s in enumerate((2, 8, 14, 20)))
    consts += f"  %c0x2 = index.constant 0 : index\n  %ringoff = index.constant {RINGOFF} : index\n  %layer{L} = index.constant {L} : index\n"
    consts += f"  %blocks = index.constant {BLOCKS} : index\n  %pool = index.constant {POOL} : index\n"
    consts = re.sub(r"(%\w+) = index.constant (\d+) : index", r"\1 = check.literal value(\2) : index", consts)
    src = B.kernels_text(ctx_all) + f"""check.case public @block {{
{consts}  %arena = check.file.read.npy path("arena.npy") : {fixed['%arena']}
  %origins = check.file.read.npy path("origins.npy") : {fixed['%origins']}
{chr(10).join(vals.values())}
{chr(10).join(cases)}
  check.return
}}
"""
    (WORK / "block.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "block.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"],
                       capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-5000:])
        sys.exit(1)
    for e, (s0, s1) in enumerate(epochs):
        y = np.load(WORK / f"out/y{e}.npy")
        rel = np.linalg.norm(y - want[s0:s1]) / np.linalg.norm(want[s0:s1])
        print(f"layer {L} epoch {e} [{s0},{s1}): attention block vs exllamav3 rel {rel:.2e}")


if __name__ == "__main__":
    main()
