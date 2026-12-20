"""Microbenchmark of the EXL3 prefill GEMM: TFLOPS and trellis GB/s. usage: bench_x3gemm.py N K k2 ROWS [N K k2 ROWS ...]
env TN=64|256 (x3g_r*), or TN=BMxBN (the f16-activation big-tile kernel, e.g. 256x128); ABL=nox,nodec ablations."""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_x3gemm as xg  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_bench"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def run(n, k, k2, rows, tn="64"):
    big = "x" in tn
    wb = (k // 16) * (n // 16) * 16 * k2
    W, X, Y = _t([wb // 4], "i32"), _t([rows, k], "f16" if big else "f32"), _t([rows, n], "f16" if big else "f32")
    name = f"x3g_n{n}_k{k}_r{k2}_m{rows}_w{tn}" + os.environ.get("ABL", "").replace(",", "_")
    abl = os.environ.get("ABL", "")
    if big:
        bm, bn = (int(v) for v in tn.split("x"))
        gk, gname = xg.gemm_big(k2, bm, bn, abl), xg.big_name(k2, bm, bn)
    else:
        gk, gname = xg.gemm(k2, int(tn), abl), xg.name(k2, int(tn))
    src = xg.target() + __import__("gen_gmv3").hash_fn(32) + gk + f"""check.case public @{name} {{
  %t = check.literal value({rows}) : index %ks = check.literal value({k}) : index %ns = check.literal value({n}) : index
  %w = check.generate.fill value(1431655765) : {W}
  %x = check.generate.fill value(0.5) : {X}
  %y = check.generate.fill value(0.0) : {Y}
  kernel.launch @{gname}[%t, %ns](%t, %ks, %ns, %x, %w, %y) : [index, index](index, index, index, {X}, {W}, {Y})
  check.return
}}
check.benchmark<@{name}> @bm_{name}
"""
    WORK.mkdir(parents=True, exist_ok=True)
    f = WORK / f"{name}.loom"
    f.write_text(src)
    out = WORK / f"{name}.json"
    cmd = [str(LOOM / "loom-benchmark"), str(f), "--device=amdgpu", "--measure=dispatch_complete", "--batch-size=8",
           "--warmup-time-ms=300", "--min-time-ms=500", "--stable-p90-to-p50-ppm=0", f"--output={out}", f"--benchmark=@bm_{name}"]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=WORK, timeout=1200)
    if p.returncode:
        raise RuntimeError(p.stderr[-3000:])
    us = json.loads(out.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]["p50"] / 1000
    print(json.dumps({"kernel": name, "p50_us": round(us, 1), "TFLOPS": round(2 * rows * n * k / us / 1e6, 2),
                      "us_per_row": round(us / rows, 3)}), flush=True)


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    for i in range(0, len(a), 4):
        run(*a[i:i + 4], tn=os.environ.get("TN", "64"))
