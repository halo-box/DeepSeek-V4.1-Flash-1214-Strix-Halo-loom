"""GPU check of the runtime-token MoE with pruned slots. usage: test_moert.py LAYER T"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_exl3  # noqa: E402
import gen_moert as mr  # noqa: E402
import pack  # noqa: E402
import exl3  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/moert"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def ref(rd, prefix, x, idx, wts):
    y = np.zeros((x.shape[0], mr.H), np.float32)
    for t in range(x.shape[0]):
        for s in range(mr.S1):
            if s < mr.KU and idx[t, s] < 0:
                continue
            base = f"{prefix}.experts.{idx[t, s]}" if s < mr.KU else f"{prefix}.shared_experts"
            wt = wts[t, s] if s < mr.KU else 1.0
            L = lambda w, v: exl3.linear(v, rd.get(f"{base}.{w}.trellis"), rd.get(f"{base}.{w}.suh"), rd.get(f"{base}.{w}.svh"))
            g = np.minimum(L("w1", x[t:t + 1]), mr.LIMIT)
            u = np.clip(L("w3", x[t:t + 1]), -mr.LIMIT, mr.LIMIT)
            y[t] += L("w2", g / (1 + np.exp(-g)) * u * wt)[0]
    return y


def main(layer, T):
    prefix = f"layers.{layer}.ffn"
    rd = pack.Reader()
    p = pack.pack_layer(rd, prefix, mr.E)
    rng = np.random.default_rng(4)
    x = rng.standard_normal((T, mr.H)).astype(np.float32)
    idx = np.stack([rng.choice(mr.E, mr.KU, replace=False) for _ in range(T)]).astype(np.int32)
    idx[:, 4:] = np.where(rng.random((T, 2)) < 0.5, -1, idx[:, 4:])
    wts = rng.uniform(0.1, 0.5, (T, mr.KU)).astype(np.float32)
    d = WORK / f"l{layer}_t{T}"
    (d / "out").mkdir(parents=True, exist_ok=True)
    data = dict(x=x, idx=idx, wts=wts, **p)
    for k, v in data.items():
        np.save(d / f"{k}.npy", v.reshape(-1) if k == "blob" else v)
    P = T * mr.S1
    dt = {"int32": "i32", "float32": "f32", "float16": "f16"}
    Ty = {k: _t([v.size] if k == "blob" else list(v.shape), dt[str(v.dtype)]) for k, v in data.items()}
    Ty.update(xr=_t([2 * P, mr.H], "f16"), p1=_t([4, 2 * P, mr.I], "f32"), xr2=_t([P, mr.I], "f16"), p2=_t([2, P, mr.H], "f32"),
              y=_t([T, mr.H], "f32"))
    reads = "\n".join(f'  %{k} = check.file.read.npy path("{k}.npy") : {Ty[k]}' for k in data)
    fills = "\n".join(f"  %{k} = check.generate.fill value(0.0) : {Ty[k]}" for k in ("xr", "p1", "xr2", "p2", "y"))
    import os
    w64 = os.environ.get("W64") == "1"
    src = gen_exl3.target() + mr.library() + (mr.library_w64() + mr.library_w64_shared() if w64 else "") + f"""check.case public @moert {{
  %t = check.literal value({T}) : index
{reads}
{fills}
  kernel.launch @x3mr_rot13[%t](%x, %idx, %suh13, %xr, %t) : [index]({Ty['x']}, {Ty['idx']}, {Ty['suh13']}, {Ty['xr']}, index)
  kernel.launch @x3mr_gmv{'64s' if w64 else ''}_gu_s4[%t](%xr, %idx, %blob, %table, %p1, %t) : [index]({Ty['xr']}, {Ty['idx']}, {Ty['blob']}, {Ty['table']}, {Ty['p1']}, index)
  kernel.launch @x3mr_act_s4[%t](%p1, %idx, %wts, %svh13, %suh2, %xr2, %t) : [index]({Ty['p1']}, {Ty['idx']}, {Ty['wts']}, {Ty['svh13']}, {Ty['suh2']}, {Ty['xr2']}, index)
  kernel.launch @x3mr_gmv{'64s' if w64 else ''}_dn_s2[%t](%xr2, %idx, %blob, %table, %p2, %t) : [index]({Ty['xr2']}, {Ty['idx']}, {Ty['blob']}, {Ty['table']}, {Ty['p2']}, index)
  kernel.launch @x3mr_out_s2[%t](%p2, %idx, %svh2, %y, %t) : [index]({Ty['p2']}, {Ty['idx']}, {Ty['svh2']}, {Ty['y']}, index)
  check.file.write.npy value(%y) path("y.npy") mode(always) : {Ty['y']}
  check.return
}}
"""
    (d / "moert.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(d / "moert.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"],
                       capture_output=True, text=True, cwd=d)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-5000:])
        sys.exit(1)
    y = np.load(d / "out/y.npy")
    yr = ref(rd, prefix, x, idx, wts)
    e = np.abs(y - yr).max() / np.abs(yr).max()
    print(f"moert layer {layer} t{T} pruned {(idx < 0).sum()}: rel {e:.2e} {'PASS' if e < 1e-3 else 'FAIL'}")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
