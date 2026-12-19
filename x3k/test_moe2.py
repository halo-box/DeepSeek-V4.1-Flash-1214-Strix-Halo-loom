"""GPU check (and --bench timing) of the v2 grouped MoE on a real layer. usage: test_moe2.py LAYER [--m M] [--s S] [--bench]"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_exl3  # noqa: E402
import gen_moe2 as g2  # noqa: E402
import gen_gmv3 as g3  # noqa: E402
import pack  # noqa: E402
from test_moe import ref  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", type=int)
    ap.add_argument("--m", type=int, default=1)
    ap.add_argument("--s", type=int, default=4)
    ap.add_argument("--s2", type=int, default=2)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--v3", action="store_true")
    a = ap.parse_args()
    m, s, s2, prefix = a.m, a.s, a.s2, f"layers.{a.layer}.ffn"
    rd = pack.Reader()
    p = pack.pack_layer(rd, prefix, g2.E)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((m, g2.H)).astype(np.float32)
    idx = np.stack([rng.choice(g2.E, g2.KU, replace=False) for _ in range(m)]).astype(np.int32)
    wts = rng.uniform(0.1, 0.5, (m, g2.KU)).astype(np.float32)
    d = WORK / f"moe2_l{a.layer}_m{m}_s{s}_{s2}{'_v3' if a.v3 else ''}"
    (d / "data").mkdir(parents=True, exist_ok=True)
    (d / "out").mkdir(exist_ok=True)
    data = dict(x=x, idx=idx, wts=wts, **p)
    for k, v in data.items():
        np.save(d / f"data/{k}.npy", v.reshape(-1) if k == "blob" else v)
    P = m * g2.S1
    dt = {"int32": "i32", "float32": "f32", "float16": "f16"}
    T = {k: _t([v.size] if k == "blob" else list(v.shape), dt[str(v.dtype)]) for k, v in data.items()}
    T.update(xr=_t([2 * P, g2.H], "f32"), p1=_t([s, 2 * P, g2.I], "f32"), xr2=_t([P, g2.I], "f32"),
             p2=_t([s2, P, g2.H], "f32"), y=_t([m, g2.H], "f32"))
    reads = "\n".join(f'  %{k} = check.file.read.npy path("data/{k}.npy") : {T[k]}' for k in data)
    fills = "\n".join(f"  %{k} = check.generate.fill value(0.0) : {T[k]}" for k in ("xr", "p1", "xr2", "p2", "y"))
    if a.v3:
        gu_k, dn_k = f"x3g_gu_n{g2.I}_k{g2.H}_m{m}_s{s}", f"x3g_dn_n{g2.H}_k{g2.I}_m{m}_s{s2}"
        mid = g3.gmv3(g2.I, g2.H, "gu", m, s) + g2.act(m, s) + g3.gmv3(g2.H, g2.I, "dn", m, s2)
    else:
        gu_k, dn_k = f"x3m_gmv_gu_m{m}_s{s}", f"x3m_gmv_dn_m{m}_s{s2}"
        mid = g2.gmv(g2.I, g2.H, "gu", m, s) + g2.act(m, s) + g2.gmv(g2.H, g2.I, "dn", m, s2)
    src = gen_exl3.target() + g2.rot13(m) + mid + g2.out(m, s2)
    name = f"moe2_l{a.layer}_m{m}"
    src += f"""check.case public @{name} {{
{reads}
{fills}
  kernel.launch @x3m_rot13_m{m}[](%x, %idx, %suh13, %xr) : []({T['x']}, {T['idx']}, {T['suh13']}, {T['xr']})
  kernel.launch @{gu_k}[](%xr, %idx, %blob, %table, %p1) : []({T['xr']}, {T['idx']}, {T['blob']}, {T['table']}, {T['p1']})
  kernel.launch @x3m_act_m{m}_s{s}[](%p1, %idx, %wts, %svh13, %suh2, %xr2) : []({T['p1']}, {T['idx']}, {T['wts']}, {T['svh13']}, {T['suh2']}, {T['xr2']})
  kernel.launch @{dn_k}[](%xr2, %idx, %blob, %table, %p2) : []({T['xr2']}, {T['idx']}, {T['blob']}, {T['table']}, {T['p2']})
  kernel.launch @x3m_out_m{m}_s{s2}[](%p2, %idx, %svh2, %y) : []({T['p2']}, {T['idx']}, {T['svh2']}, {T['y']})
{"" if a.bench else '  check.file.write.npy value(%y) path("y.npy") mode(always) : ' + T['y']}
  check.return
}}
{f"check.benchmark<@{name}> @bm_{name}" if a.bench else ""}
"""
    f = d / "moe2.loom"
    f.write_text(src)
    if a.bench:
        out = d / "bench.json"
        r = subprocess.run([str(LOOM / "loom-benchmark"), str(f), "--device=amdgpu", "--measure=dispatch_complete",
                            "--batch-size=16", "--warmup-time-ms=300", "--min-time-ms=800", f"--output={out}",
                            f"--benchmark=@bm_{name}"], capture_output=True, text=True, cwd=d, timeout=1800)
        if r.returncode:
            print(r.stderr[-4000:])
            sys.exit(1)
        t = json.loads(out.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]
        tab = p["table"]
        used = set(idx.reshape(-1).tolist()) | {g2.E}
        words = sum((g2.H // 16) * (g2.I // 16) * 4 * (tab[e, 1] + tab[e, 3] + tab[e, 5]) for e in used)
        us = t["p50"] / 1000
        print(json.dumps({"layer": a.layer, "M": m, "s": s, "s2": s2, "MB": round(words * 4 / 1e6, 1), "p50_us": round(us, 1),
                          "GBps": round(words * 4 / us / 1e3, 1)}))
        return
    r = subprocess.run([str(LOOM / "loom-test"), str(f), "--device=amdgpu", f"--file-output-root={d / 'out'}"],
                       capture_output=True, text=True, cwd=d)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-6000:])
        sys.exit(1)
    _, y_ref = ref(p, rd, prefix, x, idx, wts)
    y = np.load(d / "out/y.npy")
    ey = np.abs(y - y_ref).max() / np.abs(y_ref).max()
    print(f"v2 layer {a.layer} m{m} s{s}/{s2}: y rel {ey:.2e}  {'PASS' if ey < (1e-3 if a.v3 else 1e-4) else 'FAIL'}")


if __name__ == "__main__":
    main()
