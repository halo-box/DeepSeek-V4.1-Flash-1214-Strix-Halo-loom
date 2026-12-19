"""Time the grouped MoE decode (gu + down + sum) on a real packed layer. usage: bench_moe.py LAYER M"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_exl3  # noqa: E402
import gen_moe_x3 as gm  # noqa: E402
import pack  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_bench"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def main(layer, m):
    p = pack.pack_layer(pack.Reader(), f"layers.{layer}.ffn", gm.E)
    rng = np.random.default_rng(5)
    idx = np.stack([rng.choice(gm.E, gm.KU, replace=False) for _ in range(m)]).astype(np.int32)
    d = WORK / f"moe_l{layer}_m{m}"
    (d / "data").mkdir(parents=True, exist_ok=True)
    data = dict(x=rng.standard_normal((m, gm.H)).astype(np.float32), idx=idx,
                wts=np.full((m, gm.KU), 0.25, np.float32), **p)
    for k, v in data.items():
        np.save(d / f"data/{k}.npy", v.reshape(-1) if k == "blob" else v)
    P = m * (gm.KU + 1)
    T = {k: _t([v.size] if k == "blob" else list(v.shape), {"int32": "i32", "float32": "f32", "float16": "f16"}[str(v.dtype)])
         for k, v in data.items()}
    T.update(h=_t([P, gm.I], "f32"), part=_t([P, gm.H], "f32"), y=_t([m, gm.H], "f32"))
    reads = "\n".join(f'  %{k} = check.file.read.npy path("data/{k}.npy") : {T[k]}' for k in data)
    KS = __import__("os").environ.get("KS", "gu,down,sum").split(",")
    name = f"moe_l{layer}_m{m}_" + "_".join(KS)
    src = gen_exl3.target() + gm.gu(m) + gm.down(m) + gm.msum(m) + f"""check.case public @{name} {{
{reads}
  %h = check.generate.fill value(0.0) : {T['h']}
  %part = check.generate.fill value(0.0) : {T['part']}
  %y = check.generate.fill value(0.0) : {T['y']}
{"" if "gu" in KS else "//"}  kernel.launch @x3_moe_gu_m{m}[](%x, %idx, %wts, %blob, %table, %suh13, %svh13, %h) : []({T['x']}, {T['idx']}, {T['wts']}, {T['blob']}, {T['table']}, {T['suh13']}, {T['svh13']}, {T['h']})
{"" if "down" in KS else "//"}  kernel.launch @x3_moe_down_m{m}[](%h, %idx, %blob, %table, %suh2, %svh2, %part) : []({T['h']}, {T['idx']}, {T['blob']}, {T['table']}, {T['suh2']}, {T['svh2']}, {T['part']})
{"" if "sum" in KS else "//"}  kernel.launch @x3_moe_sum_m{m}[](%part, %y) : []({T['part']}, {T['y']})
  check.return
}}
check.benchmark<@{name}> @bm_{name}
"""
    f = d / "bench.loom"
    f.write_text(src)
    out = d / "bench.json"
    r = subprocess.run([str(LOOM / "loom-benchmark"), str(f), "--device=amdgpu", "--measure=dispatch_complete",
                        "--batch-size=16", "--warmup-time-ms=300", "--min-time-ms=800", f"--output={out}",
                        f"--benchmark=@bm_{name}"], capture_output=True, text=True, cwd=d, timeout=1800)
    if r.returncode:
        print(r.stderr[-3000:])
        sys.exit(1)
    t = json.loads(out.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]
    tab = p["table"]
    used = set(idx.reshape(-1).tolist()) | {gm.E}
    words = sum(((gm.H // 16) * (gm.I // 16) * 4 * (tab[e, 1] + tab[e, 3] + tab[e, 5])) for e in used)
    us = t["p50"] / 1000
    print(json.dumps({"layer": layer, "M": m, "experts_read": len(used), "MB": round(words * 4 / 1e6, 1), "p50_us": round(us, 1),
                      "GBps": round(words * 4 / us / 1e3, 1)}))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
