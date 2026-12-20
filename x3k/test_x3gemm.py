"""GPU check of the EXL3 prefill linear (x3rt act -> x3g GEMM -> x3rt epi, one split) on real tensors; T a multiple of 64.
usage: test_x3gemm.py TENSOR T [TN | BMxBN]   (BMxBN: the f16-activation big-tile kernel, e.g. 256x128)"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_exl3  # noqa: E402
import gen_x3gemm as xg  # noqa: E402
import gen_x3rt as rt  # noqa: E402
import exl3  # noqa: E402
from check_exl3 import exl3_tensors  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/x3gemm"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def main(tensor, T, TN="64"):
    q = exl3_tensors(tensor)
    tr = q["trellis"]
    k, n, k2 = tr.shape[0] * 16, tr.shape[1] * 16, tr.shape[2] // 8
    big = "x" in TN
    d = WORK / f"{tensor}_t{T}_w{TN}"
    (d / "out").mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(2).standard_normal((T, k)).astype(np.float32)
    np.save(d / "x.npy", x)
    np.save(d / "w.npy", np.ascontiguousarray(tr).view(np.int32).reshape(-1))
    np.save(d / "suh.npy", q["suh"])
    np.save(d / "svh.npy", q["svh"])
    X, W, SU, SV, Y = _t([T, k], "f32"), _t([tr.size // 2], "i32"), _t([k], "f16"), _t([n], "f16"), _t([T, n], "f32")
    XR, P, h = (_t([T, k], "f16"), _t([T, n], "f16"), "_h") if big else (X, Y, "")
    if big:
        bm, bn = (int(v) for v in TN.split("x"))
        gk, gname = xg.gemm_big(k2, bm, bn), xg.big_name(k2, bm, bn)
    else:
        gk, gname = xg.gemm(k2, int(TN)), xg.name(k2, int(TN))
    src = gen_exl3.target() + __import__("gen_gmv3").hash_fn(32) + rt.act(k, big) + gk + rt.epi(n, 1, half=big) + f"""check.case public @x3g {{
  %t = check.literal value({T}) : index
  %ks = check.literal value({k}) : index %ns = check.literal value({n}) : index
  %z = check.literal value(0) : index
  %x = check.file.read.npy path("x.npy") : {X}
  %w = check.file.read.npy path("w.npy") : {W}
  %suh = check.file.read.npy path("suh.npy") : {SU}
  %svh = check.file.read.npy path("svh.npy") : {SV}
  %xr = check.generate.fill value(0.0) : {XR}
  %p = check.generate.fill value(0.0) : {P}
  %y = check.generate.fill value(0.0) : {Y}
  kernel.launch @x3rt_act_k{k}{"_h" if big else ""}[%t](%x, %suh, %xr, %t, %ks, %z) : [index]({X}, {SU}, {XR}, index, index, index)
  kernel.launch @{gname}[%t, %ns](%t, %ks, %ns, %xr, %w, %p) : [index, index](index, index, index, {XR}, {W}, {P})
  kernel.launch @x3rt_epi_n{n}_s1{h}[%t](%p, %svh, %y, %t, %ns, %z, %z) : [index]({P}, {SV}, {Y}, index, index, index, index)
  check.file.write.npy value(%y) path("y.npy") mode(always) : {Y}
  check.return
}}
"""
    (d / "x3g.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(d / "x3g.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"],
                       capture_output=True, text=True, cwd=d)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-5000:])
        sys.exit(1)
    y = np.load(d / "out/y.npy")
    want = exl3.linear(x, tr, q["suh"], q["svh"])
    e = np.abs(y - want).max() / np.abs(want).max()
    print(f"{tensor} t{T} w{TN} k2={k2}: rel {e:.2e} {'PASS' if e < 2e-3 else 'FAIL'}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:4])
