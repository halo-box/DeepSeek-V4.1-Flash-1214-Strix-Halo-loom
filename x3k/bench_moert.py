"""Time the decode MoE gate/up matvec (x3mr_rot13 + x3mr_gmv_gu_s4) on a real packed layer at T tokens.
ABL=nomul replaces the mul1 multiply by an add (timing only). usage: bench_moert.py LAYER T"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_exl3  # noqa: E402
import gen_moert as mr  # noqa: E402
import pack  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_bench"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def gx64(t):
    return gen_exl3.target64() + gen_exl3.to_w64(t)


def main(layer, T):
    abl = os.environ.get("ABL", "")
    S = int(os.environ.get("S", "4"))
    d = WORK / f"moert_l{layer}_t{T}"
    (d / "data").mkdir(parents=True, exist_ok=True)
    if not (d / "data/blob.npy").exists():
        p = pack.pack_layer(pack.Reader(), f"layers.{layer}.ffn", mr.E)
        rng = np.random.default_rng(5)
        data = dict(x=rng.standard_normal((T, mr.H)).astype(np.float32),
                    idx=np.stack([rng.choice(mr.E, mr.KU, replace=False) for _ in range(T)]).astype(np.int32), **p)
        for k, v in data.items():
            np.save(d / f"data/{k}.npy", v.reshape(-1) if k == "blob" else v)
    data = {k: np.load(d / f"data/{k}.npy", mmap_mode="r") for k in ("x", "idx", "blob", "table", "suh13")}
    dt = {"int32": "i32", "float32": "f32", "float16": "f16"}
    Ty = {k: _t(list(v.shape), dt[str(v.dtype)]) for k, v in data.items()}
    P = T * mr.S1
    Ty.update(xr=_t([2 * P, mr.H], "f16"), p1=_t([S, 2 * P, mr.I], "f32"))
    w64 = os.environ.get("W64") == "1"
    lib = mr.rot13() + (gx64(mr.gmv("gu", S)) if w64 else mr.gmv("gu", S))
    import re as _re
    if "noloop" in abl:
        lib = _re.sub(r"scf\.for (%kt_r(?:__\d+)?) = \[%kt0 to %kt1 step %c1\]", r"scf.for \1 = [%kt0 to %kt0 step %c1]", lib)
    if "nomul" in abl or "nodec" in abl:
        lib = _re.sub(r"vector\.muli (%sv(?:__\d+)?), %vmul", r"vector.addi \1, %vmul", lib)
    if "nodec" in abl:
        lib = _re.sub(r"vector\.dot4i<u8u8> (%hb(?:__\d+)?), %ones8, %v6400", r"vector.addi \1, \1", lib)
    if "noload" in abl:
        lib = _re.sub(r"(%w[012](?:__\d+)?) = view\.load %bw\[(%aw[012](?:__\d+)?)\] : view<\[%nbw\]xi32> -> i32", r"\1 = index.cast \2 : index to i32", lib)
    if "noload" in abl and "nox" in abl:
        lib = lib.replace(" pipeline(%c2) {", " {")
    if "nox" in abl:
        lib = _re.sub(r"(%x[ab]0(?:__\d+)?) = vector\.load %xv\[[^\]]*\] : view<[^>]*> -> vector<2xf16>", r"\1 = vector.splatf 0.5 : vector<2xf16>", lib)
    name = f"moert_gu_t{T}_s{S}" + (("_" + abl.replace(",", "_")) if abl else "")
    reads = "\n".join(f'  %{k} = check.file.read.npy path("data/{k}.npy") : {Ty[k]}' for k in data)
    src = gen_exl3.target() + lib + f"""check.case public @{name} {{
  %t = check.literal value({T}) : index
{reads}
  %xr = check.generate.fill value(0.0) : {Ty['xr']}
  %p1 = check.generate.fill value(0.0) : {Ty['p1']}
  kernel.launch @x3mr_rot13[%t](%x, %idx, %suh13, %xr, %t) : [index]({Ty['x']}, {Ty['idx']}, {Ty['suh13']}, {Ty['xr']}, index)
  {"// " if abl == "rotonly" else ""}kernel.launch @x3mr_gmv_gu_s{S}[%t](%xr, %idx, %blob, %table, %p1, %t) : [index]({Ty['xr']}, {Ty['idx']}, {Ty['blob']}, {Ty['table']}, {Ty['p1']}, index)
  check.return
}}
check.benchmark<@{name}> @bm_{name}
"""
    f = d / f"{name}.loom"
    f.write_text(src)
    out = d / f"{name}.json"
    r = subprocess.run([str(LOOM / "loom-benchmark"), str(f), "--device=amdgpu", "--measure=dispatch_complete", "--batch-size=16",
                        "--warmup-time-ms=300", "--min-time-ms=1000", f"--output={out}", f"--benchmark=@bm_{name}"] + os.environ.get("BENCH_EXTRA", "").split(),
                       capture_output=True, text=True, cwd=d, timeout=1800)
    if r.returncode:
        print(r.stderr[-3000:])
        sys.exit(1)
    us = json.loads(out.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]["p50"] / 1000
    print(json.dumps({"case": name, "p50_us": round(us, 1)}))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
