"""Cold-DRAM microbenchmark of x3_mv (+ epi): GB/s of trellis bytes. usage: bench.py N K k2 M S [N K k2 M S ...]"""
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_exl3  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_bench"
COLD = 512 << 20


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def case(n, k, k2, m, s, v2=False, pipe=""):
    wb = (k // 16) * (n // 16) * 16 * k2
    wt, xr, svh = _t([wb // 4], "i32"), _t([m, k], "f32"), _t([n], "f16")
    name = f"mv_n{n}_k{k}_r{k2}_m{m}_s{s}" + ("_v2" if v2 else "")
    src = gen_exl3.target() + (gen_exl3.mv2(n, k, k2, m, s) if v2 else gen_exl3.mv(n, k, k2, m, s, pipe))
    if s == 1:
        y = _t([m, n], "f32")
        body = f"""  %y = check.generate.fill value(0.0) : {y}
  kernel.launch @x3_{name}[](%xr, %w, %svh, %y) : []({xr}, {wt}, {svh}, {y})"""
    else:
        src += gen_exl3.epi(n, m, s)
        p, y = _t([s, m, n], "f32"), _t([m, n], "f32")
        body = f"""  %p = check.generate.fill value(0.0) : {p}
  %y = check.generate.fill value(0.0) : {y}
  kernel.launch @x3_{name}[](%xr, %w, %svh, %p) : []({xr}, {wt}, {svh}, {p})
  kernel.launch @x3_epi_n{n}_m{m}_s{s}[](%p, %svh, %y) : []({p}, {svh}, {y})"""
    src += f"""check.case public @{name} {{
  %w = check.generate.fill value(1431655765) : {wt}
  %xr = check.generate.fill value(0.5) : {xr}
  %svh = check.generate.fill value(1.0) : {svh}
{body}
  check.return
}}
check.benchmark<@{name}> @bm_{name}
"""
    return name, src, wb


def run(n, k, k2, m, s, v2=False, pipe=""):
    name, src, wb = case(n, k, k2, m, s, v2, pipe)
    WORK.mkdir(parents=True, exist_ok=True)
    f = WORK / f"{name}.loom"
    f.write_text(src)
    out = WORK / f"{name}.json"
    ring = max(1, math.ceil(COLD / wb))
    cmd = [str(LOOM / "loom-benchmark"), str(f), "--device=amdgpu", "--measure=dispatch_complete",
           f"--batch-size={max(16, ring)}", "--warmup-time-ms=300", "--min-time-ms=500", f"--output={out}",
           f"--benchmark=@bm_{name}", f"--input-ring-count={ring}"]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=WORK, timeout=1200)
    if p.returncode:
        raise RuntimeError(p.stderr[-3000:])
    t = json.loads(out.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]
    us = t["p50"] / 1000
    row = {"kernel": name, "MB": round(wb / 1e6, 2), "p50_us": round(us, 1), "GBps": round(wb / us / 1e3, 1)}
    print(json.dumps(row), flush=True)
    return row


if __name__ == "__main__":
    import os
    v2 = "--v2" in sys.argv
    a = [int(x) for x in sys.argv[1:] if x != "--v2"]
    for i in range(0, len(a), 5):
        run(*a[i:i + 5], v2=v2, pipe=os.environ.get("PIPE", ""))
