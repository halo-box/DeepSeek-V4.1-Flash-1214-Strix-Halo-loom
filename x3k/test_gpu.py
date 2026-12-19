"""GPU check of the EXL3 kernels on real tensors of Mia's quant vs ds4/exl3.py.

usage: test_gpu.py TENSOR [--m M] [--splits S]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_exl3  # noqa: E402
import exl3  # noqa: E402
from check_exl3 import exl3_tensors  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def module(n, k, k2, m, splits, v2=False):
    tk, tn = k // 16, n // 16
    wt = _t([tk * tn * 4 * k2], "i32")
    x, xr, y = _t([m, k], "f32"), _t([m, k], "f32"), _t([m, n], "f32")
    suh, svh = _t([k], "f16"), _t([n], "f16")
    parts = [gen_exl3.target(), gen_exl3.act(k, m), (gen_exl3.mv2 if v2 else gen_exl3.mv)(n, k, k2, m, splits)]
    mvname = f"x3_mv_n{n}_k{k}_r{k2}_m{m}_s{splits}" + ("_v2" if v2 else "")
    if splits == 1:
        launch = f"""  %y = check.generate.fill value(0.0) : {y}
  kernel.launch @{mvname}[](%xr, %w, %svh, %y) : []({xr}, {wt}, {svh}, {y})"""
    else:
        parts.append(gen_exl3.epi(n, m, splits))
        pt = _t([splits, m, n], "f32")
        launch = f"""  %p = check.generate.fill value(0.0) : {pt}
  %y = check.generate.fill value(0.0) : {y}
  kernel.launch @{mvname}[](%xr, %w, %svh, %p) : []({xr}, {wt}, {svh}, {pt})
  kernel.launch @x3_epi_n{n}_m{m}_s{splits}[](%p, %svh, %y) : []({pt}, {svh}, {y})"""
    case = f"""check.case public @mv {{
  %x = check.file.read.npy path("data/x.npy") : {x}
  %w = check.file.read.npy path("data/w.npy") : {wt}
  %suh = check.file.read.npy path("data/suh.npy") : {suh}
  %svh = check.file.read.npy path("data/svh.npy") : {svh}
  %xr = check.generate.fill value(0.0) : {xr}
  kernel.launch @x3_act_k{k}_m{m}[](%x, %suh, %xr) : []({x}, {suh}, {xr})
{launch}
  check.file.write.npy value(%xr) path("xr.npy") mode(always) : {xr}
  check.file.write.npy value(%y) path("y.npy") mode(always) : {y}
  check.return
}}
"""
    return "".join(parts) + case


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tensor")
    ap.add_argument("--m", type=int, default=1)
    ap.add_argument("--splits", type=int, default=1)
    ap.add_argument("--v2", action="store_true")
    a = ap.parse_args()
    q = exl3_tensors(a.tensor)
    tr = q["trellis"]
    k, n, k2 = tr.shape[0] * 16, tr.shape[1] * 16, tr.shape[2] // 8
    d = WORK / f"{a.tensor}_m{a.m}_s{a.splits}{'_v2' if a.v2 else ''}"
    (d / "data").mkdir(parents=True, exist_ok=True)
    (d / "out").mkdir(exist_ok=True)
    x = np.random.default_rng(1).standard_normal((a.m, k)).astype(np.float32)
    np.save(d / "data/x.npy", x)
    np.save(d / "data/w.npy", np.ascontiguousarray(tr).view(np.int32).reshape(-1))
    np.save(d / "data/suh.npy", q["suh"])
    np.save(d / "data/svh.npy", q["svh"])
    (d / "x3.loom").write_text(module(n, k, k2, a.m, a.splits, a.v2))
    p = subprocess.run([str(LOOM / "loom-test"), str(d / "x3.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"],
                       capture_output=True, text=True, cwd=d)
    if p.returncode:
        print(p.stdout[-4000:], p.stderr[-6000:])
        sys.exit(1)
    xr_ref = exl3.hadamard_128(x * q["suh"].astype(np.float32)) * exl3.HAD_SCALE
    y_ref = exl3.linear(x, tr, q["suh"], q["svh"])
    xr = np.load(d / "out/xr.npy")
    y = np.load(d / "out/y.npy")
    ex = np.abs(xr - xr_ref).max() / np.abs(xr_ref).max()
    ey = np.abs(y - y_ref).max() / np.abs(y_ref).max()
    print(f"{'v2 ' if a.v2 else ''}{a.tensor} n{n} k{k} k2={k2} m{a.m} s{a.splits}: act rel {ex:.2e}  mv rel {ey:.2e}  "
          f"{'PASS' if ex < 1e-5 and ey < 1e-4 else 'FAIL'}")


if __name__ == "__main__":
    main()
