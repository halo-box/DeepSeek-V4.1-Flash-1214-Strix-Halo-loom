"""Synthetic long-sequence check: WMMA prefill attention (ds4_attn_pf_r* + ds4_attn_fin; ds4_attn_px_r* with the wo_a input
transform included, compared after x3rt_act_k4096_h; ds4_q_fin vs epi + rope) vs the decode kernel ds4_attn_r* on the same random q / kv / compressed pool / selections, two epochs (the second reads the first through the ring).
usage: test_attn_pf.py RATIO [T]"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_ds4attn as A  # noqa: E402
import gen_ds4attn_pf as PF  # noqa: E402
import gen_ds4attn_pf2 as PX  # noqa: E402
import gen_x3rt as rt  # noqa: E402
import gen_ds4kv as kvf  # noqa: E402
import kv_np as K  # noqa: E402
from test_attn import meta_bytes, _t, LOOM  # noqa: E402

WORK = HERE.parent / ".local/x3k_tests/attn_pf"
PLANES, PLANE = 5, 1


def main(ratio, T=600):
    rng = np.random.default_rng(3)
    blocks = -(-T // 16) + 1
    pool = blocks * 16
    slot = blocks * kvf.BLOCK_BYTES if A.PACKED else PLANES * pool * 1024
    arena = np.zeros(slot + 40 * A.RING * A.RING_ROW + 4096, np.uint8)
    src = {0: 2, 1: 20, 2: 8}[ratio]
    plane = kvf.COMP_AT[src] if A.PACKED else PLANE
    kv = (rng.standard_normal((T, 512)) * 0.5).astype(np.float32)
    if A.PACKED:
        kv = K.window(kv)[1]
        if ratio:
            K.put(arena, K.comp((rng.standard_normal((T // ratio, 512)) * 0.5).astype(np.float32))[0], kvf.COMP_AT, src, ratio, np.arange(blocks))
    elif ratio:
        comp = (rng.standard_normal((T // ratio + 1, 512)) * 0.5).astype(np.float16)
        for j in range(comp.shape[0]):
            pos = j * ratio + ratio - 1
            if pos < pool:
                o = (PLANE * pool + pos) * 1024
                arena[o:o + 1024] = comp[j].view(np.uint8)
    origins = np.zeros(10 + blocks + blocks % 2, np.int32)
    origins.view(np.int64)[:5] = [0, slot, 0, 0, 40]
    origins[10:10 + blocks] = np.arange(blocks)
    sel = -np.ones((T, 512), np.int32)
    if ratio:
        for p in range(T):
            avail = (p + 1) // ratio
            k = min(avail, 512)
            if k:
                sel[p, :k] = np.sort(rng.choice(avail, k, replace=False))
    q = (rng.standard_normal((T, 64, 512)) * 0.5).astype(np.float32)
    sink = rng.standard_normal(64).astype(np.float32)
    from safetensors.numpy import load_file
    aux = load_file(str(Path.home() / "models/ds41-1214/loom/ds4-aux.safetensors"))
    tab = "yarn" if ratio else "plain"
    suh = np.where(rng.random((8, 4096)) < 0.5, -1, 1).astype(np.float16) * (1 + rng.random((8, 4096)) / 4).astype(np.float16)
    svh = np.where(rng.random(32768) < 0.5, -1, 1).astype(np.float16)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "out").mkdir(exist_ok=True)
    for k, v in dict(origins=origins, arena=arena.view(np.int8), sink=sink, suh=suh, **{f"suh{g}": suh[g] for g in range(8)}, svh=svh, hi=aux[f"rope.{tab}.hi"], lo=aux[f"rope.{tab}.lo"]).items():
        np.save(WORK / f"{k}.npy", v)
    H = _t([1024, 32, 2], "f32")
    epochs = [(0, T // 2), (T // 2, T)]
    cases = []
    for e, (s0, s1) in enumerate(epochs):
        n = s1 - s0
        np.save(WORK / f"info{e}.npy", np.stack([np.zeros(n), np.arange(s0, s1), np.ones(n), np.zeros(n)], 1).astype(np.int32))
        np.save(WORK / f"meta{e}.npy", meta_bytes([(n, s0, 0)]))
        np.save(WORK / f"q{e}.npy", q[s0:s1])
        np.save(WORK / f"qh{e}.npy", q[s0:s1].astype(np.float16))
        np.save(WORK / f"kvc{e}.npy", kv[s0:s1])
        np.save(WORK / f"sel{e}.npy", sel[s0:s1])
        t = dict(q=_t([n, 64, 512], "f32"), kvc=_t([n, 512], "f32"), info=_t([n, 4], "i32"), meta=_t([16 // 4 + 9 * 8192], "i32"),
                 origins=_t([origins.size], "i32"), arena=_t([arena.size], "i8"), sel=_t([n, 512], "i32"), sink=_t([64], "f32"),
                 o=_t([n, 64, 512], "f32"), qh=_t([n, 64, 512], "f16"), x=_t([n, 4096], "f16"))
        cases.append(f"""  %t{e} = check.literal value({n}) : index
  %info{e} = check.file.read.npy path("info{e}.npy") : {t['info']}
  %meta{e} = check.file.read.npy path("meta{e}.npy") : {t['meta']}
  %q{e} = check.file.read.npy path("q{e}.npy") : {t['q']}
  %kvc{e} = check.file.read.npy path("kvc{e}.npy") : {t['kvc']}
  %sel{e} = check.file.read.npy path("sel{e}.npy") : {t['sel']}
  %oa{e} = check.generate.fill value(0.0) : {t['o']}
  %ob{e} = check.generate.fill value(0.0) : {t['o']}
  %ot{e} = check.generate.fill value(0.0) : {t['o']}
  kernel.launch @ds4_attn_r{ratio}[%t{e}](%q{e}, %kvc{e}, %info{e}, %meta{e}, %origins, %arena, %sel{e}, %sink, %hi, %lo, %oa{e}, %t{e}, %lay, %pl, %rof, %blk, %pool) : [index]({t['q']}, {t['kvc']}, {t['info']}, {t['meta']}, {t['origins']}, {t['arena']}, {t['sel']}, {t['sink']}, {H}, {H}, {t['o']}, index, index, index, index, index, index)
  kernel.launch @ds4_attn_pf_r{ratio}[%t{e}](%q{e}, %kvc{e}, %info{e}, %meta{e}, %origins, %arena, %sel{e}, %sink, %ot{e}, %t{e}, %lay, %pl, %rof, %blk, %pool) : [index]({t['q']}, {t['kvc']}, {t['info']}, {t['meta']}, {t['origins']}, {t['arena']}, {t['sel']}, {t['sink']}, {t['o']}, index, index, index, index, index, index)
  kernel.launch @ds4_attn_fin[%t{e}](%ot{e}, %info{e}, %hi, %lo, %ob{e}, %t{e}) : [index]({t['o']}, {t['info']}, {H}, {H}, {t['o']}, index)
  %qh{e} = check.file.read.npy path("qh{e}.npy") : {t['qh']}
{"".join(f"""  %xa{e}_{g} = check.generate.fill value(0.0) : {t['x']}
  %xb{e}_{g} = check.generate.fill value(0.0) : {t['x']}
  %go{e}_{g} = check.literal value({g * n * 4096}) : index
  kernel.launch @x3rt_act_k4096_h[%t{e}](%oa{e}, %suh{g}, %xa{e}_{g}, %t{e}, %c4096, %go{e}_{g}) : [index]({t['o']}, {_t([4096], "f16")}, {t['x']}, index, index, index)
  check.file.write.npy value(%xa{e}_{g}) path("xa{e}_{g}.npy") mode(always) : {t['x']}
""" for g in range(8))}  kernel.launch @ds4_attn_px_r{ratio}[%t{e}](%qh{e}, %kvc{e}, %info{e}, %meta{e}, %origins, %arena, %sel{e}, %sink, %hi, %lo, %suh, {", ".join(f"%xb{e}_{g}" for g in range(8))}, %t{e}, %lay, %pl, %rof, %blk, %pool) : [index]({t['qh']}, {t['kvc']}, {t['info']}, {t['meta']}, {t['origins']}, {t['arena']}, {t['sel']}, {t['sink']}, {H}, {H}, {_t([8, 4096], "f16")}, {", ".join([t['x']] * 8)}, index, index, index, index, index, index)
{"".join(f"""  check.file.write.npy value(%xb{e}_{g}) path("xb{e}_{g}.npy") mode(always) : {t['x']}
""" for g in range(8))}  %qe{e} = check.generate.fill value(0.0) : {t['o']}
  %qo{e} = check.generate.fill value(0.0) : {t['qh']}
  kernel.launch @x3rt_epi_n32768_s1[%t{e}](%q{e}, %svh, %qe{e}, %t{e}, %c32768, %rof, %rof) : [index]({t['q']}, {_t([32768], "f16")}, {t['o']}, index, index, index, index)
  kernel.launch @ds4_rope_64x512_{tab}[%t{e}](%qe{e}, %info{e}, %hi, %lo, %t{e}) : [index]({t['o']}, {t['info']}, {H}, {H}, index)
  kernel.launch @ds4_q_fin[%t{e}](%qh{e}, %svh, %info{e}, %hi, %lo, %qo{e}, %t{e}) : [index]({t['qh']}, {_t([32768], "f16")}, {t['info']}, {H}, {H}, {t['qh']}, index)
  check.file.write.npy value(%qe{e}) path("qe{e}.npy") mode(always) : {t['o']}
  check.file.write.npy value(%qo{e}) path("qo{e}.npy") mode(always) : {t['qh']}
  check.file.write.npy value(%oa{e}) path("oa{e}.npy") mode(always) : {t['o']}
  kernel.launch @ds4_ring_store[%t{e}](%kvc{e}, %info{e}, %meta{e}, %origins, %arena, %t{e}, %lay, %rof) : [index]({t['kvc']}, {t['info']}, {t['meta']}, {t['origins']}, {t['arena']}, index, index, index)
  check.file.write.npy value(%ob{e}) path("ob{e}.npy") mode(always) : {t['o']}""")
    text = A.library() + PF.library() + PX.library() + rt.epi(32768, 1) + rt.act(4096, True) + f"""check.case public @attn_pf {{
  %c4096 = check.literal value(4096) : index %c32768 = check.literal value(32768) : index
  %suh = check.file.read.npy path("suh.npy") : {_t([8, 4096], "f16")}
  %svh = check.file.read.npy path("svh.npy") : {_t([32768], "f16")}
{chr(10).join(f'  %suh{g} = check.file.read.npy path("suh{g}.npy") : {_t([4096], "f16")}' for g in range(8))}
  %lay = check.literal value(3) : index
  %pl = check.literal value({plane}) : index
  %rof = check.literal value(0) : index
  %blk = check.literal value({blocks}) : index
  %pool = check.literal value({pool}) : index
  %origins = check.file.read.npy path("origins.npy") : {_t([origins.size], "i32")}
  %arena = check.file.read.npy path("arena.npy") : {_t([arena.size], "i8")}
  %sink = check.file.read.npy path("sink.npy") : {_t([64], "f32")}
  %hi = check.file.read.npy path("hi.npy") : {H}
  %lo = check.file.read.npy path("lo.npy") : {H}
{chr(10).join(cases)}
  check.return
}}
"""
    (WORK / "attn_pf.loom").write_text(text)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "attn_pf.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"],
                       capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-5000:])
        sys.exit(1)
    for e in range(2):
        a, b = np.load(WORK / f"out/oa{e}.npy"), np.load(WORK / f"out/ob{e}.npy")
        rel = float(np.linalg.norm(a - b) / np.linalg.norm(a))
        print(f"r{ratio} T{T} epoch {e}: pf vs decode kernel rel {rel:.2e} {'PASS' if rel < 3e-3 else 'FAIL'} finite {np.isfinite(b).all()}")
        xa, xb = (np.stack([np.load(WORK / f"out/x{v}{e}_{g}.npy").astype(np.float64) for g in range(8)]) for v in "ab")
        rel = float(np.linalg.norm(xa - xb) / np.linalg.norm(xa))
        qe, qo = np.load(WORK / f"out/qe{e}.npy").astype(np.float64), np.load(WORK / f"out/qo{e}.npy").astype(np.float64)
        rq = float(np.linalg.norm(qe - qo) / np.linalg.norm(qe))
        print(f"r{ratio} T{T} epoch {e}: px vs decode kernel + act rel {rel:.2e} {'PASS' if rel < 3e-3 else 'FAIL'}  "
              f"q_fin vs epi + rope rel {rq:.2e} {'PASS' if rq < 5e-4 else 'FAIL'}")


if __name__ == "__main__":
    main(int(sys.argv[1]), *(int(x) for x in sys.argv[2:3]))
