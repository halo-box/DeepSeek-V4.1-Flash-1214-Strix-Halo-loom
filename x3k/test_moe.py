"""GPU check of the grouped MoE kernels on a real layer vs numpy. usage: test_moe.py LAYER [--m M]"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_exl3  # noqa: E402
import gen_moe_x3 as gm  # noqa: E402
import exl3  # noqa: E402
import pack  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def ref(p, rd, prefix, x, idx, wts):
    m = x.shape[0]
    y = np.zeros((m, gm.H), np.float32)
    h_all = np.zeros((m, gm.KU + 1, gm.I), np.float32)
    for t in range(m):
        for s in range(gm.KU + 1):
            base = f"{prefix}.experts.{idx[t, s]}" if s < gm.KU else f"{prefix}.shared_experts"
            wt = wts[t, s] if s < gm.KU else 1.0
            L = lambda w, v: exl3.linear(v, rd.get(f"{base}.{w}.trellis"), rd.get(f"{base}.{w}.suh"), rd.get(f"{base}.{w}.svh"))
            g = np.minimum(L("w1", x[t:t + 1]), gm.LIMIT)
            u = np.clip(L("w3", x[t:t + 1]), -gm.LIMIT, gm.LIMIT)
            h = g / (1 + np.exp(-g)) * u * wt
            h_all[t, s] = h[0]
            y[t] += L("w2", h)[0]
    return h_all, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", type=int)
    ap.add_argument("--m", type=int, default=1)
    a = ap.parse_args()
    m, prefix = a.m, f"layers.{a.layer}.ffn"
    rd = pack.Reader()
    p = pack.pack_layer(rd, prefix, gm.E)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((m, gm.H)).astype(np.float32)
    idx = np.stack([rng.choice(gm.E, gm.KU, replace=False) for _ in range(m)]).astype(np.int32)
    wts = rng.uniform(0.1, 0.5, (m, gm.KU)).astype(np.float32)
    d = WORK / f"moe_l{a.layer}_m{m}"
    (d / "data").mkdir(parents=True, exist_ok=True)
    (d / "out").mkdir(exist_ok=True)
    for k, v in dict(x=x, idx=idx, wts=wts, **p).items():
        np.save(d / f"data/{k}.npy", v.reshape(-1) if k == "blob" else v)
    P = m * (gm.KU + 1)
    T = dict(x=_t([m, gm.H], "f32"), idx=_t([m, gm.KU], "i32"), wts=_t([m, gm.KU], "f32"), blob=_t([p["blob"].size], "i32"),
             table=_t(list(p["table"].shape), "i32"), suh13=_t(list(p["suh13"].shape), "f16"),
             svh13=_t(list(p["svh13"].shape), "f16"), suh2=_t(list(p["suh2"].shape), "f16"),
             svh2=_t(list(p["svh2"].shape), "f16"), h=_t([P, gm.I], "f32"), part=_t([P, gm.H], "f32"), y=_t([m, gm.H], "f32"))
    reads = "\n".join(f'  %{k} = check.file.read.npy path("data/{k}.npy") : {T[k]}'
                      for k in ("x", "idx", "wts", "blob", "table", "suh13", "svh13", "suh2", "svh2"))
    src = gen_exl3.target() + gm.gu(m) + gm.down(m) + gm.msum(m) + f"""check.case public @moe {{
{reads}
  %h = check.generate.fill value(0.0) : {T['h']}
  %part = check.generate.fill value(0.0) : {T['part']}
  %y = check.generate.fill value(0.0) : {T['y']}
  kernel.launch @x3_moe_gu_m{m}[](%x, %idx, %wts, %blob, %table, %suh13, %svh13, %h) : []({T['x']}, {T['idx']}, {T['wts']}, {T['blob']}, {T['table']}, {T['suh13']}, {T['svh13']}, {T['h']})
  kernel.launch @x3_moe_down_m{m}[](%h, %idx, %blob, %table, %suh2, %svh2, %part) : []({T['h']}, {T['idx']}, {T['blob']}, {T['table']}, {T['suh2']}, {T['svh2']}, {T['part']})
  kernel.launch @x3_moe_sum_m{m}[](%part, %y) : []({T['part']}, {T['y']})
  check.file.write.npy value(%h) path("h.npy") mode(always) : {T['h']}
  check.file.write.npy value(%y) path("y.npy") mode(always) : {T['y']}
  check.return
}}
"""
    (d / "moe.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(d / "moe.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"],
                       capture_output=True, text=True, cwd=d)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-6000:])
        sys.exit(1)
    h_ref, y_ref = ref(p, rd, prefix, x, idx, wts)
    h = np.load(d / "out/h.npy").reshape(m, gm.KU + 1, gm.I)
    y = np.load(d / "out/y.npy")
    eh = np.abs(h - h_ref).max() / np.abs(h_ref).max()
    ey = np.abs(y - y_ref).max() / np.abs(y_ref).max()
    print(f"layer {a.layer} m{m} rates {sorted(set(p['table'][:, 1]))}: gu rel {eh:.2e}  y rel {ey:.2e}  "
          f"{'PASS' if eh < 1e-4 and ey < 1e-4 else 'FAIL'}")


if __name__ == "__main__":
    main()
