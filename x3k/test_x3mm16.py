"""GPU check and timing of the 16-row WMMA matvec (act -> x3m16 -> epi16) on real tensors, beside the 8-row decode matvec.
usage: test_x3mm16.py TENSOR S T [T ...]; env LIVE=n (the _lv form, rows from n on dead), G=8 (TENSOR ends in .slice.0: its slices, grouped),
NARROW=1 (the 4-row kernel of steps with few live rows, with LIVE up to 4)"""
import json
import os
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
import gen_x3mm16 as m16  # noqa: E402
import gen_x3rt as rt  # noqa: E402
import exl3  # noqa: E402
from check_exl3 import exl3_tensors  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/x3mm16"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def run(cmd, d):
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=d)
    if r.returncode:
        sys.exit(r.stdout[-2000:] + r.stderr[-5000:])


def main(tensor, S, T):
    live, G = int(os.environ.get("LIVE", 0)), int(os.environ.get("G", 1))
    qs = [exl3_tensors(tensor if G == 1 else f"{tensor[:-1]}{g}") for g in range(G)]
    tr = np.concatenate([q["trellis"].reshape(-1) for q in qs])
    ks, ns, w2 = qs[0]["trellis"].shape
    k, n, k2 = ks * 16, ns * 16, w2 // 8
    t16 = (T + 15) // 16 * 16
    d = WORK / f"{tensor}_s{S}_t{T}_g{G}_l{live}"
    (d / "out").mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(2).standard_normal((G, T, k)).astype(np.float32)
    if os.environ.get("XFILE"):   # real inputs (rows repeated to T), the error of each row against its own size
        x = np.resize(np.load(os.environ["XFILE"]), (1, T, k)).astype(np.float32)
    info = np.zeros((T, 4), np.int32)
    info[:live or T, 2] = 1
    for name, a in (("x", x.reshape(-1, k)), ("w", np.ascontiguousarray(tr).view(np.int32)), ("suh", np.concatenate([q["suh"] for q in qs])),
                    ("svh", np.concatenate([q["svh"] for q in qs])), ("info", info)):
        np.save(d / f"{name}.npy", a)
    X, W, SU, SV, I = _t([G * T, k], "f32"), _t([tr.size // 2], "i32"), _t([G * k], "f16"), _t([G * n], "f16"), _t([T, 4], "i32")
    P, Y = _t([G * S, t16, n], "f32"), _t([T, G * n], "f32")
    g = f"_g{G}" if G > 1 else ""
    consts = f"""  %t = check.literal value({T}) : index %z = check.literal value(0) : index
  %ks = check.literal value({k}) : index %ns = check.literal value({n}) : index %k2 = check.literal value({k2}) : index %ys = check.literal value({G * n}) : index
  %w = check.file.read.npy path("w.npy") : {W}
  %info = check.file.read.npy path("info.npy") : {I}
"""
    part = lambda v: f"  %p = check.generate.fill value({v}) : {P}\n"
    tail, ty = (", %info", f", {I}") if live else ("", "")
    new = f"  kernel.launch @{m16.name(k2, S, G, bool(live))}[%t, %ns](%t, %ks, %ns, %xr, %w, %p{tail}) : [index, index](index, index, index, {X}, {W}, {P}{ty})\n"
    if os.environ.get("NARROW"):
        new = f"  kernel.launch @{m16.narrow_name(n, k, S, G)}[%t](%xr, %w, %p, %t, %k2, %info) : [index]({X}, {W}, {P}, index, index, {I})\n"
    old = f"  kernel.launch @x3rt_mv_n{n}_k{k}_s{S}{g}_b8_lv[%t](%xr, %w, %p, %t, %k2, %info) : [index]({X}, {W}, {P}, index, index, {I})\n"
    fill = f"  %xr = check.generate.fill value(0.5) : {X}\n"
    act, mv = (rt.act_g(k, G), rt.mv_g(n, k, S, G, mb=8, live=True)) if G > 1 else (rt.act(k), rt.mv(n, k, S, mb=8, live=True))
    head = (gen_ds4k.TGT + act + m16.matvec(k2, S, G, bool(live)) + m16.epi16(n, S, G) + gen_exl3.target64() + gen_gmv3.hash_fn(64) + gen_gmv3.hash_fn(32) + gen_exl3.to_w64(mv) + m16.narrow(n, k, S, G))
    ok = f"""check.case public @ok {{
{consts}{part(7.0)}  %x = check.file.read.npy path("x.npy") : {X}
  %suh = check.file.read.npy path("suh.npy") : {SU}
  %svh = check.file.read.npy path("svh.npy") : {SV}
  %xr = check.generate.fill value(0.0) : {X}
  %y = check.generate.fill value(0.0) : {Y}
  kernel.launch @x3rt_act_k{k}{g}[%t](%x, %suh, %xr, %t, %ks, %z) : [index]({X}, {SU}, {X}, index, index, index)
{new}  kernel.launch @x3rt_epi16_n{n}_s{S}{g}[%t](%p, %svh, %y, %t, %ys, %z, %z) : [index]({P}, {SV}, {Y}, index, index, index, index)
  check.file.write.npy value(%y) path("y.npy") mode(always) : {Y}
  check.return
}}
"""
    (d / "ok.loom").write_text(head + ok)
    (d / "bench.loom").write_text(head + f"""check.case public @new {{
{consts}{part(0.0)}{fill}{new}  check.return
}}
check.case public @old {{
{consts}{part(0.0)}{fill}{old}  check.return
}}
check.benchmark<@new> @bm_new
check.benchmark<@old> @bm_old
""")
    run([str(LOOM / "loom-test"), str(d / "ok.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"], d)
    want = np.concatenate([exl3.linear(x[i], q["trellis"], q["suh"], q["svh"]) for i, q in enumerate(qs)], axis=1)
    got = np.load(d / "out/y.npy")
    rows = live or T
    e = np.abs(got[:rows] - want[:rows]).max() / np.abs(want).max()
    us = {}
    if os.environ.get("XFILE"):
        per = np.linalg.norm(got - want, axis=1) / np.linalg.norm(want, axis=1)
        return print(f"{tensor} t{T}: error of each row {np.array2string(per[:8], precision=1)}", flush=True)
    if os.environ.get("ONLY_CHECK"): return print(f"{tensor} s{S} g{G} t{T} live {rows}: rel {e:.2e} worst row {int(np.abs(got[:rows] - want[:rows]).max(1).argmax())} {'PASS' if e < 2e-3 else 'FAIL'}", flush=True)
    for b in ("new", "old"):
        run([str(LOOM / "loom-benchmark"), str(d / "bench.loom"), "--device=amdgpu", "--measure=dispatch_complete", "--batch-size=8", "--warmup-time-ms=300",
             "--min-time-ms=500", "--stable-p90-to-p50-ppm=0", f"--output={d / b}.json", f"--benchmark=@bm_{b}"], d)
        us[b] = json.loads((d / f"{b}.json").read_text())["work_items"][0]["measurement"]["operation_timing_ns"]["p50"] / 1000
    gb = tr.nbytes / 1e3
    print(f"{tensor} n{n} k{k} r{k2} s{S} g{G} t{T} live {rows}: rel {e:.2e} {'PASS' if e < 2e-3 else 'FAIL'} | 16-row {us['new']:.0f} us ({gb / us['new']:.0f} GB/s), "
          f"8-row {us['old']:.0f} us ({gb / us['old']:.0f} GB/s)", flush=True)


if __name__ == "__main__":
    for t in sys.argv[3:]:
        main(sys.argv[1], int(sys.argv[2]), int(t))
