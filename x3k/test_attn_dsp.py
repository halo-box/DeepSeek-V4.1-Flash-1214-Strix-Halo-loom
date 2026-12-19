"""GPU check of ds4_attn_dsp (DSpark drafter attention core, before the inverse RoPE) against torch.
usage: test_attn_dsp.py [P] [--paged]   (--paged: the served form; packed KV: the span is at its row's fork position, so the window is in the
reader slot and the writer slot holds garbage; DS4_KV=f16: the window written by ds4_dsp_store into shuffled draft-cache pages)"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kit")]
import gen_ds4_draft as D  # noqa: E402
import gen_ds4attn as A  # noqa: E402
import gen_ds4attn_pf as PF  # noqa: E402
import kv_np as K  # noqa: E402
from test_attn import meta_bytes, _t, LOOM  # noqa: E402

WORK = HERE.parent / ".local/x3k_tests/attn_dsp"
BLOCK, LAYER, RINGOFF = 5, 1, 4096


def main(P=300, paged=False):
    rng = np.random.default_rng(11)
    slot = 64 * 1024
    arena = np.zeros(slot + RINGOFF + 3 * A.RING * A.RING_ROW + 4096, np.uint8)
    lo = max(0, P - 128)
    win = (rng.standard_normal((P - lo, 512)) * 0.5).astype(np.float16)
    rows = win.view(np.uint8)
    if A.PACKED:
        rows, win = K.window(win.astype(np.float32))
    for i, pos in enumerate(range(lo, P)):
        o = slot + RINGOFF + (LAYER * A.RING + pos % A.RING) * A.RING_ROW
        arena[o:o + A.RING_ROW] = rows[i]
    origins = np.zeros(12, np.int32)
    origins.view(np.int64)[:5] = [0, slot, 0, 0, 40]
    n_win, pages, pool, blocks = P - lo, 40, 640, 1
    if paged and A.PACKED:
        origins.view(np.int64)[:5] = [slot, 0, 0, P, 40]
        arena[:slot] = 77
    elif paged:
        blocks = 32
        arena = np.zeros(3 * pool * D.POS_BYTES, np.uint8)
        origins = np.zeros(10 + blocks, np.int32)
        origins.view(np.int64)[:5] = [0, 0, 0, 0, 40]
        origins[10:] = rng.permutation(pages)[:blocks]
    q = (rng.standard_normal((BLOCK, 64, 512)) * 0.5).astype(np.float32)
    kv = (rng.standard_normal((BLOCK, 512)) * 0.5).astype(np.float32)
    sink = rng.standard_normal(64).astype(np.float32)
    info = np.stack([np.zeros(BLOCK), np.arange(P, P + BLOCK), np.ones(BLOCK), np.zeros(BLOCK)], 1).astype(np.int32)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "out").mkdir(exist_ok=True)
    for k, v in dict(origins=origins, arena=arena.view(np.int8), q=q, kv=kv, sink=sink, info=info, meta=meta_bytes([(BLOCK, P, 0)]),
                     wkv=win.astype(np.float32), winfo=np.stack([np.zeros(n_win), np.arange(lo, P), np.ones(n_win), np.zeros(n_win)], 1).astype(np.int32),
                     sel=-np.ones((BLOCK, 512), np.int32)).items():
        np.save(WORK / f"{k}.npy", v)
    t = dict(q=_t([BLOCK, 64, 512], "f32"), kvc=_t([BLOCK, 512], "f32"), info=_t([BLOCK, 4], "i32"), meta=_t([16 // 4 + 9 * 8192], "i32"),
             origins=_t([origins.size], "i32"), arena=_t([arena.size], "i8"), sel=_t([BLOCK, 512], "i32"), sink=_t([64], "f32"),
             o=_t([BLOCK, 64, 512], "f32"))
    kern, where, store = "ds4_attn_dsp", "%lay, %pl, %rof", ""
    if paged and A.PACKED:
        kern = "ds4_attn_dspc"
    elif paged:
        kern, where = "ds4_attn_dspc", "%pl, %lay, %pl"
        store = f"""  %tw = check.literal value({n_win}) : index
  %wkv = check.file.read.npy path("wkv.npy") : {_t([n_win, 512], "f32")}
  %winfo = check.file.read.npy path("winfo.npy") : {_t([n_win, 4], "i32")}
  kernel.launch @ds4_dsp_store[%tw](%wkv, %winfo, %origins, %arena, %tw, %lay, %blk, %pool) : [index]({_t([n_win, 512], "f32")}, {_t([n_win, 4], "i32")}, {t['origins']}, {t['arena']}, index, index, index, index)
"""
    src = A.library() + PF.library() + (D.k_plan() + ("" if A.PACKED else D.k_store()) + D.k_attn() if paged else "") + f"""check.case public @dsp {{
  %t = check.literal value({BLOCK}) : index
  %lay = check.literal value({LAYER}) : index %pl = check.literal value(0) : index %rof = check.literal value({RINGOFF}) : index
  %blk = check.literal value({blocks}) : index %pool = check.literal value({pool}) : index
  %origins = check.file.read.npy path("origins.npy") : {t['origins']}
  %arena = check.file.read.npy path("arena.npy") : {t['arena']}
  %q = check.file.read.npy path("q.npy") : {t['q']}
  %kvc = check.file.read.npy path("kv.npy") : {t['kvc']}
  %sink = check.file.read.npy path("sink.npy") : {t['sink']}
  %info = check.file.read.npy path("info.npy") : {t['info']}
  %meta = check.file.read.npy path("meta.npy") : {t['meta']}
  %sel = check.file.read.npy path("sel.npy") : {t['sel']}
  %ot = check.generate.fill value(0.0) : {t['o']}
{store}  kernel.launch @{kern}[%t](%q, %kvc, %info, %meta, %origins, %arena, %sel, %sink, %ot, %t, {where}, %blk, %pool) : [index]({t['q']}, {t['kvc']}, {t['info']}, {t['meta']}, {t['origins']}, {t['arena']}, {t['sel']}, {t['sink']}, {t['o']}, index, index, index, index, index, index)
  check.file.write.npy value(%ot) path("ot.npy") mode(always) : {t['o']}
  check.return
}}
"""
    (WORK / "dsp.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "dsp.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"],
                       capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-4000:])
        sys.exit(1)
    got = np.load(WORK / "out/ot.npy")
    keys = np.concatenate([win.astype(np.float32), kv.astype(np.float16).astype(np.float32)], 0)
    qh = q.astype(np.float16).astype(np.float32)
    sc = np.einsum("shd,td->sht", qh, keys) / np.sqrt(512.0)
    m = np.maximum(sc.max(-1), sink[None, :])
    e = np.exp(sc - m[..., None])
    den = e.sum(-1) + np.exp(sink[None, :] - m)
    want = np.einsum("sht,td->shd", e, keys) / den[..., None]
    rel = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    print(f"attn_dsp{' paged' if paged else ''} P={P}: rel {rel:.2e} {'PASS' if rel < 3e-3 else 'FAIL'}")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:] if a.isdigit()), paged="--paged" in sys.argv)
