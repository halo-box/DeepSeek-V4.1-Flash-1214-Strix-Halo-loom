"""Microbenchmarks of the prefill non-GEMM kernels, the decode-shaped kernel next to its prefill replacement.
usage: bench_pf.py GROUP [T] [REPEATS]   groups: see CASES. Prints the median over REPEATS runs of the p50 dispatch time."""
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_ds4k as k  # noqa: E402
import gen_ds4pf as pf  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_bench/pf"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def check_mem():
    kib = next(int(ln.split()[1]) for ln in open("/proc/meminfo") if ln.startswith("MemAvailable"))
    if kib < 20 << 20:
        sys.exit(f"MemAvailable {kib >> 20} GiB < 20 GiB: the main session has the model loaded")


def bench(text, cases, T, repeats=3):
    """cases: {name: (launches, tensors)}, tensors {name: (shape, dtype, fill value or .npy file name)}."""
    WORK.mkdir(parents=True, exist_ok=True)
    src = [text]
    for name, (launches, tens) in cases.items():
        ln = [f"check.case public @{name} {{", f"  %t = check.literal value({T}) : index"]
        for n, (shape, dt, init) in tens.items():
            if dt == "index":
                ln.append(f"  %{n} = check.literal value({init}) : index")
                continue
            ln.append(f'  %{n} = check.file.read.npy path("{init}") : {_t(shape, dt)}' if isinstance(init, str) else
                      f"  %{n} = check.generate.fill value({init}) : {_t(shape, dt)}")
        for kern, args, *grid in launches:
            grid = grid[0] if grid else ("t",)
            ln.append(f"  kernel.launch @{kern}[{', '.join('%' + g for g in grid)}]({', '.join('%' + a for a in args)}) : [{', '.join(['index'] * len(grid))}]({', '.join('index' if a == 't' or tens[a][1] == 'index' else _t(*tens[a][:2]) for a in args)})")
        src.append("\n".join(ln) + f"\n  check.return\n}}\ncheck.benchmark<@{name}> @bm_{name}\n")
    f = WORK / "bench.loom"
    f.write_text("".join(src))
    res = {n: [] for n in cases}
    only = os.environ.get("ONLY")
    for _ in range(repeats):
        for n in (c for c in cases if not only or c in only.split(",")):
            check_mem()
            out = WORK / f"{n}.json"
            p = subprocess.run([str(LOOM / "loom-benchmark"), str(f), "--device=amdgpu", "--measure=dispatch_complete", "--batch-size=4",
                                "--warmup-time-ms=200", "--min-time-ms=300", "--stable-p90-to-p50-ppm=0", f"--output={out}", f"--benchmark=@bm_{n}"],
                               capture_output=True, text=True, cwd=WORK, timeout=900)
            if p.returncode:
                import re
                sys.exit(p.stderr[-2000:] + "\n".join(m[:800] for m in re.findall(r'"message":"(.*?)"[,}]', out.read_text())[:12]))
            res[n].append(json.loads(out.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]["p50"] / 1000)
    for n, v in res.items():
        if not v:
            continue
        print(f"{n:28s} t={T} median {statistics.median(v):9.1f} us   runs {[round(x, 1) for x in v]}", flush=True)


def router(T):
    tens = dict(h=([T, 5120], "f32", 0.01), w=([384, 5120], "i16", 15000), sc=([T, 384], "f32", 0.0))
    return k.TGT + k.router_scores() + pf.router_scores_mm(), {
        "router_old": ([("ds4_router_scores", ("h", "w", "sc", "t"))], tens),
        "router_mm": ([("ds4_router_scores_mm", ("h", "w", "sc", "t"))], tens)}


def hc(T):
    tens = dict(x=([T, 4, 5120], "f32", 0.01), y=([T, 5120], "f32", 0.01), mix=([T, 32], "f32", 0.1), fn=([24, 20480], "f32", 0.01),
                w=([5120], "i16", 16000), dots=([T, 32], "f32", 0.0), h=([T, 5120], "f32", 0.0))
    return k.TGT + k.hc_post() + k.hc_dots1() + k.hc_pre() + pf.hc_boundary(), {
        "hc_post_old": ([("ds4_hc_post", ("x", "y", "mix", "t"))], tens),
        "hc_dots_old": ([("ds4_hc_dots1", ("x", "fn", "dots", "t"))], tens),
        "hc_pre_old": ([("ds4_hc_pre", ("x", "mix", "w", "h", "t"))], tens),
        "hc_boundary": ([("ds4_hc_boundary", ("x", "y", "mix", "fn", "w", "dots", "h", "t"))], tens)}


def attn(T, ratio):
    """One 0 .. T - 1 span from an empty row: window keys from the epoch, min(visible, 512) random compressed keys per token."""
    import numpy as np
    import gen_ds4attn as A
    import gen_ds4attn_pf as P
    import gen_ds4attn_pf2 as P2
    import gen_x3rt as rt
    from test_attn import meta_bytes
    WORK.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    blocks = T // 16
    slot = 5 * T * 1024
    origins = np.zeros(10 + blocks + blocks % 2, np.int32)
    origins.view(np.int64)[:5] = [0, slot, 0, 0, 40]
    origins[10:10 + blocks] = np.arange(blocks)
    sel = -np.ones((T, 512), np.int32)
    for p in range(T):
        n = min((p + 1) // max(ratio, 1), 512)
        sel[p, :n] = np.sort(rng.choice((p + 1) // max(ratio, 1), n, replace=False))
    info = np.stack([np.zeros(T), np.arange(T), np.ones(T), np.zeros(T)], 1).astype(np.int32)
    meta = meta_bytes([(T, 0, 0)])
    for n, v in dict(origins=origins, sel=sel, info=info, meta=meta).items():
        np.save(WORK / f"{n}.npy", v)
    ix = {n: (None, "index", v) for n, v in dict(lay=3, pl=A.kv.COMP_AT[20 if ratio == 1 else 8] if A.PACKED else 1, rof=0, blk=blocks, pool=T, n32768=32768, n4096=4096, z=0).items()}
    tens = dict(q=([T, 64, 512], "f32", 0.1), part=([T, 32768], "f32", 0.1), svh=([32768], "f16", 1.0), kvc=([T, 512], "f32", 0.1), info=([T, 4], "i32", "info.npy"),
                meta=([4 + 9 * 8192], "i32", "meta.npy"), origins=([origins.size], "i32", "origins.npy"), arena=([slot + 40 * A.RING * 1024 + 4096], "i8", 0),
                sel=([T, 512], "i32", "sel.npy"), sink=([64], "f32", 0.1), hi=([1024, 32, 2], "f32", 0.5), lo=([1024, 32, 2], "f32", 0.5),
                ot=([T, 64, 512], "f32", 0.0), o=([T, 64, 512], "f32", 0.0), suh=([4096], "f16", 1.0), xr=([T, 4096], "f16", 0.0), **ix)
    at = ("info", "meta", "origins", "arena", "sel", "sink")
    tail = ("t", "lay", "pl", "rof", "blk", "pool")
    tens |= {"qh": ([T, 64, 512], "f16", 0.1), "suh8": ([8, 4096], "f16", 1.0)} | {f"x{g}": ([T, 4096], "f16", 0.0) for g in range(8)}
    text = A.TGT + A.offsets() + P.library() + P2.library() + A.rope(64, 512, "yarn") + rt.epi(32768, 1) + rt.act(4096, True)
    return text, {
        "epi_n32768": ([("x3rt_epi_n32768_s1", ("part", "svh", "q", "t", "n32768", "z", "z"))], tens),
        "rope_64x512": ([("ds4_rope_64x512_yarn", ("q", "info", "hi", "lo", "t"))], tens),
        f"attn_pf_r{ratio}": ([(f"ds4_attn_pf_r{ratio}", ("q", "kvc", *at, "ot", *tail))], tens),
        "attn_fin": ([("ds4_attn_fin", ("ot", "info", "hi", "lo", "o", "t"))], tens),
        "q_fin": ([("ds4_q_fin", ("part", "svh", "info", "hi", "lo", "qh", "t"))], tens),
        f"attn_px_r{ratio}": ([(f"ds4_attn_px_r{ratio}", ("qh", "kvc", *at, "hi", "lo", "suh8", *(f"x{g}" for g in range(8)), *tail))], tens),
        "act_k4096_h_x8": ([("x3rt_act_k4096_h", ("o", "suh", "xr", "t", "n4096", "z"))] * 8, tens)}


def idx(T, ratio):
    """Top-512 selection of one 0 .. T - 1 span over random 128-dim keys (nmax T / ratio)."""
    import numpy as np
    import gen_ds4attn as A
    import gen_ds4idx as I
    WORK.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    blocks = T // 16
    origins = np.zeros(10 + blocks + blocks % 2, np.int32)
    origins.view(np.int64)[:5] = [0, 0, 0, 0, 40]
    origins[10:10 + blocks] = np.arange(blocks)
    arena = np.zeros((T, 1024), np.uint8)
    arena[:, 768:] = rng.standard_normal((T, 128)).astype(np.float16).view(np.uint8)
    info = np.stack([np.zeros(T), np.arange(T), np.ones(T), np.zeros(T)], 1).astype(np.int32)
    for n, v in dict(iorig=origins, iarena=arena.reshape(-1).view(np.int8), iinfo=info, iq=rng.standard_normal((T, 32, 128)).astype(np.float32),
                     iw=rng.standard_normal((T, 32)).astype(np.float32)).items():
        np.save(WORK / f"{n}.npy", v)
    tens = dict(q=([T, 32, 128], "f32", "iq.npy"), w=([T, 32], "f32", "iw.npy"), info=([T, 4], "i32", "iinfo.npy"), origins=([origins.size], "i32", "iorig.npy"),
                arena=([T * 1024], "i8", "iarena.npy"), sel=([T, 512], "i32", 0), scr=([T, T], "i32", 0),
                **{n: (None, "index", v) for n, v in dict(pl=0, bo=768, blk=blocks, pool=T, nmax=T // ratio).items()})
    a = ("q", "w", "info", "origins", "arena", "sel", "scr", "t", "pl", "bo", "blk", "pool", "nmax")
    return A.TGT + A.KV_OFFSET + A.idx_select(ratio) + I.idx_select_mm(ratio), {
        f"idx_old_r{ratio}": ([(f"ds4_idx_select_r{ratio}", a)], tens), f"idx_mm_r{ratio}": ([(f"ds4_idx_select_mm_r{ratio}", a)], tens)}


def idx_long(T, ratio, n=None):
    """The same selection for T rows at the end of a context of env N positions, packed: one strip of score, (candidates,) pick.
    DS4_KV=f16: the former kernels, whose score scratch is T x N / ratio x 4 bytes."""
    import numpy as np
    import gen_ds4attn as A
    import gen_ds4idx as I
    kv = A.kv
    N = int(os.environ.get("N", 131072))
    WORK.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    blocks, nmax = N // 16, N // ratio
    origins = np.zeros(10 + blocks + blocks % 2, np.int32)
    origins.view(np.int64)[:5] = [0, 0, 0, 0, 40]
    origins[10:10 + blocks] = np.arange(blocks)
    info = np.stack([np.zeros(T), N - T + np.arange(T), np.ones(T), np.zeros(T)], 1).astype(np.int32)
    nbytes = blocks * kv.BLOCK_BYTES if A.PACKED else N * 1024
    for name, v in dict(iorig=origins, iinfo=info, iarena=rng.integers(0x2c, 0x3c, nbytes, dtype=np.int8), iq=rng.standard_normal((T, 32, 128)).astype(np.float32),
                        iw=rng.standard_normal((T, 32)).astype(np.float32), icand=np.tile(np.arange(2048, dtype=np.int32) * (nmax // 8 // 2048 or 1), (T, 1))).items():
        np.save(WORK / f"{name}.npy", v)
    tens = dict(q=([T, 32, 128], "f32", "iq.npy"), w=([T, 32], "f32", "iw.npy"), info=([T, 4], "i32", "iinfo.npy"), origins=([origins.size], "i32", "iorig.npy"),
                arena=([nbytes], "i8", "iarena.npy"), sel=([T, 512], "i32", 0), scr=([T, nmax], "i32", 0), cand=([T, 2048], "i32", "icand.npy"),
                **{k: (None, "index", v) for k, v in dict(pl=0, bo=768, blk=blocks, pool=N, nmax=nmax, first=0, base=kv.KEY_AT[20 if ratio == 1 else 8],
                                                         parts=max(1, min(16, 128 // T, nmax // 1024))).items()})
    if not A.PACKED:
        a = ("q", "w", "info", "origins", "arena", "sel", "scr", "t", "pl", "bo", "blk", "pool", "nmax")
        return A.TGT + A.offsets() + A.idx_select(ratio) + I.idx_select_mm(ratio), {
            f"idx_old_r{ratio}_{N}": ([(f"ds4_idx_select_r{ratio}", a)], tens), f"idx_mm_r{ratio}_{N}": ([(f"ds4_idx_select_mm_r{ratio}", a)], tens)}
    cases = {}
    for c in ("", "_c") if ratio == 1 else ("",):
        x = ("cand",) if c else ()
        score = (f"ds4_idx_score_r{ratio}{c}", ("q", "w", "info", "origins", "arena", "scr", *x, "first", "parts", "t", "base", "blk", "nmax"), ("t", "parts"))
        pick = (f"ds4_idx_pick_r{ratio}{c}", ("info", "scr", "sel", *x, "first", "t", "nmax"))
        cases |= {f"score_r{ratio}{c}_{N}": ([score], tens), f"pick_r{ratio}{c}_{N}": ([pick], tens)}
        if ratio == 1 and not c:
            cases[f"cand_{N}"] = ([("ds4_idx_cand", ("info", "scr", "cand", "first", "t", "nmax"))], tens)
    return A.TGT + A.offsets() + I.library(), cases


CASES = {"router": router, "hc": hc, "attn1": lambda T: attn(T, 1), "attn2": lambda T: attn(T, 2), "idx1": lambda T: idx(T, 1), "idx2": lambda T: idx(T, 2), "long1": lambda T: idx_long(T, 1), "long2": lambda T: idx_long(T, 2)}

if __name__ == "__main__":
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    bench(*CASES[sys.argv[1]](T), T, int(sys.argv[3]) if len(sys.argv) > 3 else 3)
