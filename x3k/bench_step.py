"""Estimated ms of the weight reads of a verify step by its live rows (dense matvecs of the 40 layers and the head, synthetic weights; the
routed experts of one real layer x 40), without loading the model. Adds up to the shape of ROUND_MS (kit/gen_ds4_draft.py), not to its
level: the pointwise kernels, the drafter's pass and the gaps between launches are not in it.
usage: bench_step.py PACKAGE T LIVE [LIVE ...]   (T: the step's padded rows; MOE=0 leaves the experts out)"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_ds4k  # noqa: E402
import gen_exl3  # noqa: E402
import gen_gmv3  # noqa: E402
import gen_x3rt as rt  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_bench/step"
COLD = 256 << 20


def dense(pkg, t):
    """{(n, k, splits, groups, k2): launches} of the verify program's steps with t padded rows (the small-epoch branch)."""
    text = (Path(pkg) / "program/llm.loom").read_text()
    body = text[text.index("command.def public @llm_verify()"):]
    body = body[: body.index("\n}\n")]
    sfx = "_b8_lv" if t >= 5 else "_lv"
    out = Counter()
    for n, k, s, g, k2 in re.findall(r"@x3rt_mv_n(\d+)_k(\d+)_s(\d+)(?:_g(\d+))?" + sfx + r"\[%\w+\]\([^)]*?%h?k2_(\d+)", body):
        out[int(n), int(k), int(s), int(g or 1), int(k2) if int(n) != 129280 else 12] += 1
    return out


def others():
    return subprocess.run(["pgrep", "-x", "loom-benchmark|loom-test|loom-run|loom-serve"], capture_output=True).returncode == 0


def quiet(run, tries=12):
    """The fastest of two runs that no other Loom process shared the GPU with (polled during the run)."""
    best, n = None, 0
    for _ in range(tries):
        while others():
            time.sleep(0.3)
        seen, stop = [False], [False]

        def watch():
            while not stop[0]:
                k = subprocess.run(["pgrep", "-cx", "loom-benchmark|loom-test|loom-run|loom-serve"], capture_output=True, text=True).stdout
                seen[0] |= int(k or 0) > 1
                time.sleep(0.05)
        w = threading.Thread(target=watch)
        w.start()
        v = run()
        stop[0] = True
        w.join()
        if not seen[0]:
            best, n = v if best is None else min(best, v), n + 1
            if n == 2:
                return best
    sys.exit("bench_step.py: the GPU is never quiet")


def time_dense(shape, t, live):
    n, k, s, g, k2 = shape
    mb = 8 if t >= 5 else 4
    words = (k // 16) * (n // 16) * 4 * k2 * g
    src = rt.mv(n, k, s, mb=mb, live=True) if g == 1 else rt.mv_g(n, k, s, g, mb=mb, live=True)
    name = re.search(r'export\("(\w+)"\)', src).group(1)
    info = np.zeros((t, 4), np.int32)
    info[:live, 2] = 1
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / f"info_{t}_{live}.npy", info)
    xr, w, p, ti = f"tensor<{g * t}x{k}xf32>", f"tensor<{words}xi32>", f"tensor<{s * g}x{t}x{n}xf32>", f"tensor<{t}x4xi32>"
    text = gen_ds4k.TGT + gen_exl3.target64() + gen_gmv3.hash_fn(64) + gen_exl3.to_w64(src) + f"""check.case public @c {{
  %t = check.literal value({t}) : index
  %k2 = check.literal value({k2}) : index
  %xr = check.generate.fill value(0.5) : {xr}
  %w = check.generate.fill value(1431655765) : {w}
  %p = check.generate.fill value(0.0) : {p}
  %info = check.file.read.npy path("info_{t}_{live}.npy") : {ti}
  kernel.launch @{name}[%t](%xr, %w, %p, %t, %k2, %info) : [index]({xr}, {w}, {p}, index, index, {ti})
  check.return
}}
check.benchmark<@c> @bm
"""
    f, out = WORK / f"{name}_{t}_{live}.loom", WORK / f"{name}_{t}_{live}.json"
    f.write_text(text)
    ring = max(1, min(64, -(-COLD // (4 * words))))
    r = subprocess.run([str(LOOM / "loom-benchmark"), str(f), "--device=amdgpu", "--measure=dispatch_complete", f"--batch-size={max(8, ring)}",
                        "--warmup-time-ms=100", "--min-time-ms=200", f"--output={out}", "--benchmark=@bm", f"--input-ring-count={ring}", f"--file-output-root={WORK / 'out'}"], capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        sys.exit(r.stderr[-3000:] + (out.read_text()[:3000] if out.exists() else ""))
    return json.loads(out.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]["p50"] / 1e6


def moe(rows):
    r = subprocess.run([sys.executable, str(HERE / "bench_moes.py"), "20", str(max(rows, 2)), "grp:all"], capture_output=True, text=True)
    return float(r.stdout.rsplit(":", 1)[1].split()[0]) / 1000 if r.returncode == 0 else sys.exit(r.stderr[-2000:])


def main(pkg, t, lives):
    shapes = dense(pkg, t)
    for live in lives:
        d = sum(c * quiet(lambda: time_dense(sh, t, live)) for sh, c in shapes.items())
        e = 40 * quiet(lambda: moe(live)) if os.environ.get("MOE", "1") == "1" else 0.0
        print(f"t {t} live {live}: dense {d:.1f} ms, experts {e:.1f} ms, together {d + e:.1f} ms", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), [int(a) for a in sys.argv[3:]])
