"""GPU check of the grouped EXL3 linear (x3rt act_g -> mv_g -> epi_g) on a layer's 8 wo_a slices.
usage: test_woa.py LAYER T"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_exl3  # noqa: E402
import gen_x3rt as rt  # noqa: E402
import exl3  # noqa: E402
from check_exl3 import exl3_tensors  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/woa"
G, K, N, S = 8, 4096, 1024, 16


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def main(L, T):
    qs = [exl3_tensors(f"layers.{L}.attn.wo_a.slice.{g}") for g in range(G)]
    k2 = qs[0]["trellis"].shape[2] // 8
    d = WORK / f"l{L}_t{T}"
    (d / "out").mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(3).standard_normal((G, T, K)).astype(np.float32)
    np.save(d / "x.npy", x)
    np.save(d / "w.npy", np.concatenate([np.ascontiguousarray(q["trellis"]).view(np.int32).reshape(-1) for q in qs]))
    np.save(d / "suh.npy", np.stack([q["suh"] for q in qs]))
    np.save(d / "svh.npy", np.stack([q["svh"] for q in qs]))
    words = sum(q["trellis"].size // 2 for q in qs)
    X, W, SU, SV = _t([G, T, K], "f32"), _t([words], "i32"), _t([G, K], "f16"), _t([G, N], "f16")
    XR, P, Y = _t([G * T, K], "f32"), _t([S * G, T, N], "f32"), _t([T, G * N], "f32")
    src = gen_exl3.target() + rt.act_g(K, G) + rt.mv_g(N, K, S, G) + rt.epi_g(N, S, G) + f"""check.case public @woa {{
  %t = check.literal value({T}) : index
  %ks = check.literal value({K}) : index %ys = check.literal value({G * N}) : index %k2 = check.literal value({k2}) : index
  %z = check.literal value(0) : index
  %x = check.file.read.npy path("x.npy") : {X}
  %w = check.file.read.npy path("w.npy") : {W}
  %suh = check.file.read.npy path("suh.npy") : {SU}
  %svh = check.file.read.npy path("svh.npy") : {SV}
  %xr = check.generate.fill value(0.0) : {XR}
  %p = check.generate.fill value(0.0) : {P}
  %y = check.generate.fill value(0.0) : {Y}
  kernel.launch @x3rt_act_k{K}_g{G}[%t](%x, %suh, %xr, %t, %ks, %z) : [index]({X}, {SU}, {XR}, index, index, index)
  kernel.launch @x3rt_mv_n{N}_k{K}_s{S}_g{G}[%t](%xr, %w, %p, %t, %k2) : [index]({XR}, {W}, {P}, index, index)
  kernel.launch @x3rt_epi_n{N}_s{S}_g{G}[%t](%p, %svh, %y, %t, %ys, %z, %z) : [index]({P}, {SV}, {Y}, index, index, index, index)
  check.file.write.npy value(%y) path("y.npy") mode(always) : {Y}
  check.return
}}
"""
    (d / "woa.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(d / "woa.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"],
                       capture_output=True, text=True, cwd=d)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-4000:])
        sys.exit(1)
    y = np.load(d / "out/y.npy")
    want = np.concatenate([exl3.linear(x[g], q["trellis"], q["suh"], q["svh"]) for g, q in enumerate(qs)], -1)
    e = np.abs(y - want).max() / np.abs(want).max()
    print(f"woa layer {L} t{T} k2={k2}: rel {e:.2e} {'PASS' if e < 1e-3 else 'FAIL'}")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
