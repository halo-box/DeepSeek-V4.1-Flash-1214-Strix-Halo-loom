"""GPU check of ds4_idx_select and ds4_idx_select_mm (prefill) vs numpy top-512 (random q / w / keys in a paged plane). usage: test_idx.py RATIO"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_ds4attn as A  # noqa: E402
import gen_ds4idx as I  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/idx"
POOL, PLANES, PLANE, BYTEOFF, NMAX = 1600, 5, 4, 768, 2048


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def main(ratio):
    rng = np.random.default_rng(7)
    pos = np.concatenate([[700, 1500, 30, 511, 512, 513, 1023, 1024, 1025, 1599], np.arange(1100, 1400, 7)]).astype(np.int32)
    T = len(pos)
    q = rng.standard_normal((T, 32, 128)).astype(np.float32)
    w = rng.standard_normal((T, 32)).astype(np.float32)
    keys = rng.standard_normal((POOL, 128)).astype(np.float16)
    blocks = POOL // 16
    arena = np.zeros(PLANES * POOL * 1024, np.uint8)
    for p_ in range(POOL):
        o = (PLANE * POOL + p_) * 1024 + BYTEOFF
        arena[o:o + 256] = keys[p_].view(np.uint8)
    origins = np.zeros(10 + blocks, np.int32)
    origins.view(np.int64)[:5] = [0, 0, 0, 0, 40]
    origins[10:] = np.arange(blocks)
    info = np.stack([np.zeros(T), pos, np.ones(T), np.zeros(T)], 1).astype(np.int32)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "out").mkdir(exist_ok=True)
    for n, v in dict(q=q, w=w, arena=arena.view(np.int8), origins=origins, info=info).items():
        np.save(WORK / f"{n}.npy", v)
    Ty = dict(q=_t([T, 32, 128], "f32"), w=_t([T, 32], "f32"), arena=_t([arena.size], "i8"), origins=_t([origins.size], "i32"),
              info=_t([T, 4], "i32"), sel=_t([T, 512], "i32"), scr=_t([T, NMAX], "i32"))
    src = A.TGT + A.KV_OFFSET + A.idx_select(ratio) + I.idx_select_mm(ratio) + f"""check.case public @idx {{
  %t = check.literal value({T}) : index
  %pl = check.literal value({PLANE}) : index %bo = check.literal value({BYTEOFF}) : index
  %blk = check.literal value({blocks}) : index %pool = check.literal value({POOL}) : index %nmax = check.literal value({NMAX}) : index
{chr(10).join(f'  %{n} = check.file.read.npy path("{n}.npy") : {Ty[n]}' for n in ("q", "w", "arena", "origins", "info"))}
  %sel = check.generate.fill value(0) : {Ty['sel']}
  %scr = check.generate.fill value(0) : {Ty['scr']}
  kernel.launch @ds4_idx_select_r{ratio}[%t](%q, %w, %info, %origins, %arena, %sel, %scr, %t, %pl, %bo, %blk, %pool, %nmax) : [index]({Ty['q']}, {Ty['w']}, {Ty['info']}, {Ty['origins']}, {Ty['arena']}, {Ty['sel']}, {Ty['scr']}, index, index, index, index, index, index)
  check.file.write.npy value(%sel) path("sel.npy") mode(always) : {Ty['sel']}
  %selm = check.generate.fill value(0) : {Ty['sel']}
  %scrm = check.generate.fill value(0) : {Ty['scr']}
  kernel.launch @ds4_idx_select_mm_r{ratio}[%t](%q, %w, %info, %origins, %arena, %selm, %scrm, %t, %pl, %bo, %blk, %pool, %nmax) : [index]({Ty['q']}, {Ty['w']}, {Ty['info']}, {Ty['origins']}, {Ty['arena']}, {Ty['sel']}, {Ty['scr']}, index, index, index, index, index, index)
  check.file.write.npy value(%selm) path("selm.npy") mode(always) : {Ty['sel']}
  check.return
}}
"""
    (WORK / "idx.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "idx.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"],
                       capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-5000:])
        sys.exit(1)
    for name in ("sel", "selm"):
        sel = np.load(WORK / f"out/{name}.npy")
        for t in range(T):
            n = (pos[t] + 1) // ratio
            kk = keys[np.arange(n) * ratio + ratio - 1].astype(np.float64)
            sc = (np.maximum(np.einsum("hd,jd->hj", q[t].astype(np.float64), kk), 0) * w[t][:, None]).sum(0)
            want = np.sort(np.argsort(-sc, kind="stable")[:512]) if n > 512 else np.arange(n)
            got = sel[t][sel[t] >= 0]
            print(f"{name} r{ratio} pos {pos[t]} n {n}: selected {got.size}, match {np.array_equal(np.sort(got), want)}, ascending {bool(np.all(np.diff(got) > 0))}")



def packed(ratio, cand, n_max):
    """ds4_idx_score / cand / pick over strips against the official selection (FP4 keys and queries, candidate blocks)."""
    rng = np.random.default_rng(11)
    base = rng.integers(n_max // 2, n_max, 9)
    T = 70
    pos = np.unique(np.concatenate([[30, 511, 512, 513, 1023, 1024, 1025, 1536], base, [n_max - 1, n_max - 2, 16383, 16384, 16385, 16391, 16392]]).clip(0, n_max - 1)).astype(np.int32)
    pos = np.resize(pos, T)
    blocks = -(-n_max // 16)
    n_keys, src = n_max // ratio, {1: 20, 2: 8}[ratio]
    q = (rng.standard_normal((T, 32, 128)) * np.exp2(rng.integers(-3, 4, (T, 1, 1)))).astype(np.float32)
    w = rng.standard_normal((T, 32)).astype(np.float32)
    rows, keys = K.key((rng.standard_normal((n_keys, 128)) * np.exp2(rng.integers(-2, 3, (n_keys, 1)))).astype(np.float32))
    pages = rng.permutation(blocks)
    arena = np.zeros(blocks * kv.BLOCK_BYTES, np.uint8)
    per = 16 // ratio
    at = pages[np.arange(n_keys) // per].astype(np.int64) * kv.BLOCK_BYTES + kv.KEY_AT[src] + np.arange(n_keys) % per * kv.KEY_ROW
    arena[at[:, None] + np.arange(kv.KEY_ROW)] = rows
    origins = np.zeros(10 + blocks + blocks % 2, np.int32)
    origins.view(np.int64)[:5] = [0, 0, 0, 0, 40]
    origins[10:10 + blocks] = pages
    info = np.stack([np.zeros(T), pos, np.ones(T), np.zeros(T)], 1).astype(np.int32)
    strip, parts = 32, 4
    nmax = n_keys
    (WORK / "out").mkdir(parents=True, exist_ok=True)
    for n, v in dict(q=q, w=w, arena=arena.view(np.int8), origins=origins, info=info).items():
        np.save(WORK / f"{n}.npy", v)
    Ty = dict(q=_t([T, 32, 128], "f32"), w=_t([T, 32], "f32"), arena=_t([arena.size], "i8"), origins=_t([origins.size], "i32"),
              info=_t([T, 4], "i32"), sel=_t([T, 512], "i32"), cand=_t([T, 2048], "i32"), scr=_t([strip, nmax], "i32"))
    calls = []
    for st in range(0, T, strip):
        for c in (("", "_c") if cand else ("",)):
            extra, ety = (", %cand", f", {Ty['cand']}") if c else ("", "")
            calls.append(f"""  %f{st}{c} = check.literal value({st}) : index %n{st}{c} = check.literal value({min(strip, T - st)}) : index
  kernel.launch @ds4_idx_score_r{ratio}{c}[%n{st}{c}, %parts](%q, %w, %info, %origins, %arena, %scr{extra}, %f{st}{c}, %parts, %t, %base, %blk, %nmax) : [index, index]({Ty['q']}, {Ty['w']}, {Ty['info']}, {Ty['origins']}, {Ty['arena']}, {Ty['scr']}{ety}, index, index, index, index, index, index)
""" + (f"  kernel.launch @ds4_idx_cand[%n{st}](%info, %scr, %cand, %f{st}, %t, %nmax) : [index]({Ty['info']}, {Ty['scr']}, {Ty['cand']}, index, index, index)\n" if cand and not c else "")
                + f"  kernel.launch @ds4_idx_pick_r{ratio}{c}[%n{st}{c}](%info, %scr, %sel{c}{extra}, %f{st}{c}, %t, %nmax) : [index]({Ty['info']}, {Ty['scr']}, {Ty['sel']}{ety}, index, index, index)\n")
    src_t = A.TGT + A.offsets() + I.library() + f"""check.case public @idx {{
  %t = check.literal value({T}) : index %parts = check.literal value({parts}) : index
  %base = check.literal value({kv.KEY_AT[src]}) : index %blk = check.literal value({blocks}) : index %nmax = check.literal value({nmax}) : index
{chr(10).join(f'  %{n} = check.file.read.npy path("{n}.npy") : {Ty[n]}' for n in ("q", "w", "arena", "origins", "info"))}
{"".join(f"  %{n} = check.generate.fill value(0) : {Ty[n[:4].rstrip('_')]}{chr(10)}" for n in ("sel", "sel_c", "cand", "scr"))}{"".join(calls)}{"".join(f'  check.file.write.npy value(%{n}) path("{n}.npy") mode(always) : {Ty[n[:4].rstrip("_")]}{chr(10)}' for n in ("sel", "sel_c", "cand"))}  check.return
}}
"""
    (WORK / "idx.loom").write_text(src_t)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "idx.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"], capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-5000:])
        sys.exit(1)
    qv = K.key(q)[1].astype(np.float64)
    got_c = np.load(WORK / "out/cand.npy")
    ok = True
    for name in ("sel", "sel_c") if cand else ("sel",):
        sel = np.load(WORK / f"out/{name}.npy")
        bad = []
        for t in range(T):
            n = (pos[t] + 1) // ratio
            sc = (np.maximum(qv[t] @ keys[:n].T.astype(np.float64), 0) * w[t][:, None]).sum(0)
            if cand and n > 16384:
                nb = -(-n // 8)
                best = np.pad(sc, (0, nb * 8 - n), constant_values=-np.inf).reshape(nb, 8).max(1)
                best[-1] = np.inf
                blk = np.sort(np.argsort(-best, kind="stable")[:2048])
                if name == "sel" and not np.array_equal(blk, got_c[t]):
                    swapped = np.setxor1d(blk, got_c[t])
                    if np.ptp(best[swapped]) > 1e-5 * np.abs(best[swapped]).max() or not np.all(np.diff(got_c[t]) > 0):
                        bad.append((int(pos[t]), "cand", len(swapped)))
                if name == "sel_c":
                    sc = np.where(np.isin(np.arange(n) // 8, got_c[t]), sc, -np.inf)
            want = np.sort(np.argsort(-sc, kind="stable")[:512]) if n > 512 else np.arange(n)
            got = sel[t][sel[t] >= 0]
            if not np.array_equal(got, want):
                swapped = np.setxor1d(got, want)
                if len(got) != len(want) or np.any(np.diff(got) <= 0) or np.ptp(sc[swapped]) > 1e-5 * np.abs(sc[swapped]).max():
                    bad.append((int(pos[t]), len(swapped)))
        ok &= not bad
        print(f"packed {name} r{ratio}, up to {n_max} positions: {T - len(bad)} of {T} rows match {'PASS' if not bad else f'FAIL {bad[:6]}'}")
    return ok


if __name__ == "__main__":
    if A.PACKED:
        import gen_ds4kv as kv
        import kv_np as K
        r = int(sys.argv[1])
        sys.exit(0 if packed(r, r == 1, 40000) & packed(r, False, 3008) else 1)
    main(int(sys.argv[1]))
