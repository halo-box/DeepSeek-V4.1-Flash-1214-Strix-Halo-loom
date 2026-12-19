"""GPU check of the runtime-token EXL3 linear (act -> mv -> epi) on real tensors. usage: test_x3rt.py TENSOR T [S [LIVE]]
LIVE: the decode form (one weight pass for 8 rows on wave64, rows past the LIVE-th padding), checked over the live rows."""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_ds4k  # noqa: E402
import gen_exl3  # noqa: E402
import gen_gmv3  # noqa: E402
import gen_x3rt as rt  # noqa: E402
import exl3  # noqa: E402
from check_exl3 import exl3_tensors  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/x3rt"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def main(tensor, T, S=4, live=0):
    q = exl3_tensors(tensor)
    tr = q["trellis"]
    k, n, k2 = tr.shape[0] * 16, tr.shape[1] * 16, tr.shape[2] // 8
    d = WORK / f"{tensor}_t{T}_s{S}"
    (d / "out").mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(2).standard_normal((T, k)).astype(np.float32)
    np.save(d / "x.npy", x)
    np.save(d / "w.npy", np.ascontiguousarray(tr).view(np.int32).reshape(-1))
    np.save(d / "suh.npy", q["suh"])
    np.save(d / "svh.npy", q["svh"])
    X, W, SU, SV = _t([T, k], "f32"), _t([tr.size // 2], "i32"), _t([k], "f16"), _t([n], "f16")
    P, Y = _t([S, T, n], "f32"), _t([T, n], "f32")
    info = np.zeros((T, 4), np.int32)
    info[:live, 2] = 1
    np.save(d / "info.npy", info)
    I = _t([T, 4], "i32")
    mv = gen_exl3.target64() + gen_gmv3.hash_fn(64) + gen_exl3.to_w64(rt.mv(n, k, S, mb=8, live=True)) if live else rt.mv(n, k, S)
    head = gen_ds4k.TGT if live else gen_exl3.target() + gen_gmv3.hash_fn(32)
    sfx, arg, ty = ("_b8_lv", ", %info", f", {I}") if live else ("", "", "")
    src = head + rt.act(k) + mv + rt.epi(n, S) + f"""check.case public @x3rt {{
  %t = check.literal value({T}) : index
  %ks = check.literal value({k}) : index %ns = check.literal value({n}) : index %k2 = check.literal value({k2}) : index
  %z = check.literal value(0) : index
  %x = check.file.read.npy path("x.npy") : {X}
  %w = check.file.read.npy path("w.npy") : {W}
  %suh = check.file.read.npy path("suh.npy") : {SU}
  %svh = check.file.read.npy path("svh.npy") : {SV}
  %xr = check.generate.fill value(0.0) : {X}
  %info = check.file.read.npy path("info.npy") : {I}
  %p = check.generate.fill value(0.0) : {P}
  %y = check.generate.fill value(0.0) : {Y}
  kernel.launch @x3rt_act_k{k}[%t](%x, %suh, %xr, %t, %ks, %z) : [index]({X}, {SU}, {X}, index, index, index)
  kernel.launch @x3rt_mv_n{n}_k{k}_s{S}{sfx}[%t](%xr, %w, %p, %t, %k2{arg}) : [index]({X}, {W}, {P}, index, index{ty})
  kernel.launch @x3rt_epi_n{n}_s{S}[%t](%p, %svh, %y, %t, %ns, %z, %z) : [index]({P}, {SV}, {Y}, index, index, index, index)
  check.file.write.npy value(%y) path("y.npy") mode(always) : {Y}
  check.return
}}
"""
    (d / "x3rt.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(d / "x3rt.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"],
                       capture_output=True, text=True, cwd=d)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-5000:])
        sys.exit(1)
    y = np.load(d / "out/y.npy")
    want = exl3.linear(x, tr, q["suh"], q["svh"])
    if live:
        y, want = y[:live], want[:live]
    e = np.abs(y - want).max() / np.abs(want).max()
    print(f"{tensor} t{T} s{S} k2={k2}{f" live {live}" if live else ""}: rel {e:.2e} {'PASS' if e < 1e-3 else 'FAIL'}")


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:5]))
