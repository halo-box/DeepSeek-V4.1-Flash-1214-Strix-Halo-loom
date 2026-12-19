"""GPU check of gen_ds4attn kernels vs the reference attention internals (dump) on exllamav3-recorded inputs.

usage: test_attn.py LAYER [--split N]   (two epochs: tokens [0, N) then [N, S), so the ring path runs)
"""
import argparse
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_ds4attn as A  # noqa: E402
import ref_model as R  # noqa: E402
import golden  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/attn"
POOL, BLOCKS, PLANES = 64, 4, 5
PLANE = 1


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def meta_bytes(spans):
    """spans: list of (length, start, first)."""
    hdr = struct.pack("<4i", len(spans), 1, 0, 0)
    recs = b"".join(struct.pack("<9i", ln, st, 0, 0, fi, 0, 1, 0, 0) for ln, st, fi in spans)
    pad = b"\0" * (16 + 36 * 8192 - len(hdr) - len(recs))
    return np.frombuffer(hdr + recs + pad, np.int32)


def main():
    if A.PACKED:
        sys.exit("this test lays out f16 planes: run it with DS4_KV=f16")
    ap = argparse.ArgumentParser()
    ap.add_argument("layer", type=int)
    ap.add_argument("--split", type=int, default=16)
    ap.add_argument("--pf", action="store_true", help="the WMMA prefill kernels (ds4_attn_pf_r* + ds4_attn_fin)")
    a = ap.parse_args()
    L, N = a.layer, a.split
    rec = torch.load(golden.GOLD / "france_x3hook.pt")
    x = rec[f"L{L}.attn.in"][0].to(R.DEV)
    m = R.Model.__new__(R.Model)
    m.c, m.w, m.engram, m.expert_topp = R.CFG, R.Weights(), {}, None
    m.dump = {}
    m.attention(L, x, {})
    D = {k: (v.float().cpu() if isinstance(v, torch.Tensor) else v) for k, v in m.dump.items()}
    S = x.shape[0]
    ratio = R.CFG["compress_ratios"][L]
    sink = m.w.get(f"layers.{L}.attn.attn_sink", "cpu").float().numpy()
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "out").mkdir(exist_ok=True)
    slot = PLANES * POOL * 1024
    arena = np.zeros(slot + 40 * A.RING * 1024 + 4096, np.uint8)
    if ratio:
        comp = D["comp"].numpy().astype(np.float16)
        for j in range(comp.shape[0]):
            pos = j * ratio + ratio - 1
            o = (PLANE * POOL + pos) * 1024
            arena[o:o + 1024] = comp[j].view(np.uint8)
    origins = np.zeros(10 + BLOCKS, np.int32)
    origins.view(np.int64)[:5] = [0, slot, 0, 0, 40]
    origins[10:10 + BLOCKS] = np.arange(BLOCKS)
    sel = -np.ones((S, 512), np.int32)
    if ratio:
        tk = D["topk"].numpy()
        sel[:, :tk.shape[1]] = tk
    epochs = [(0, N), (N, S)]

    def attn_call(e, t):
        if not a.pf:
            return f"""  kernel.launch @ds4_attn_r{ratio}[%t{e}](%q{e}, %kvc{e}, %info{e}, %meta{e}, %origins, %arena, %sel{e}, %sink, %hi, %lo, %o{e}, %t{e}, %lay, %pl, %rof, %blk, %pool) : [index]({t['q']}, {t['kvc']}, {t['info']}, {t['meta']}, {t['origins']}, {t['arena']}, {t['sel']}, {t['sink']}, {_t([1024, 32, 2], "f32")}, {_t([1024, 32, 2], "f32")}, {t['o']}, index, index, index, index, index, index)"""
        return f"""  %ot{e} = check.generate.fill value(0.0) : {t['o']}
  kernel.launch @ds4_attn_pf_r{ratio}[%t{e}](%q{e}, %kvc{e}, %info{e}, %meta{e}, %origins, %arena, %sel{e}, %sink, %ot{e}, %t{e}, %lay, %pl, %rof, %blk, %pool) : [index]({t['q']}, {t['kvc']}, {t['info']}, {t['meta']}, {t['origins']}, {t['arena']}, {t['sel']}, {t['sink']}, {t['o']}, index, index, index, index, index, index)
  kernel.launch @ds4_attn_fin[%t{e}](%ot{e}, %info{e}, %hi, %lo, %o{e}, %t{e}) : [index]({t['o']}, {t['info']}, {_t([1024, 32, 2], "f32")}, {_t([1024, 32, 2], "f32")}, {t['o']}, index)"""
    T = lambda n: dict(q=_t([n, 64, 512], "f32"), kvc=_t([n, 512], "f32"), info=_t([n, 4], "i32"), meta=_t([16 // 4 + 9 * 8192], "i32"),
                       origins=_t([origins.size], "i32"), arena=_t([arena.size], "i8"), sel=_t([n, 512], "i32"), sink=_t([64], "f32"),
                       o=_t([n, 64, 512], "f32"))
    np.save(WORK / "origins.npy", origins)
    np.save(WORK / "arena.npy", arena.view(np.int8))
    np.save(WORK / "sink.npy", sink)
    cases = []
    for e, (s0, s1) in enumerate(epochs):
        n = s1 - s0
        info = np.stack([np.zeros(n), np.arange(s0, s1), np.ones(n), np.zeros(n)], 1).astype(np.int32)
        np.save(WORK / f"info{e}.npy", info)
        np.save(WORK / f"meta{e}.npy", meta_bytes([(n, s0, 0)]))
        np.save(WORK / f"q{e}.npy", D["q"][s0:s1].numpy())
        np.save(WORK / f"kvc{e}.npy", D["kv"][s0:s1].numpy())
        np.save(WORK / f"sel{e}.npy", sel[s0:s1])
        t = T(n)
        cases.append(f"""  %t{e} = check.literal value({n}) : index
  %info{e} = check.file.read.npy path("info{e}.npy") : {t['info']}
  %meta{e} = check.file.read.npy path("meta{e}.npy") : {t['meta']}
  %q{e} = check.file.read.npy path("q{e}.npy") : {t['q']}
  %kvc{e} = check.file.read.npy path("kvc{e}.npy") : {t['kvc']}
  %sel{e} = check.file.read.npy path("sel{e}.npy") : {t['sel']}
  %o{e} = check.generate.fill value(0.0) : {t['o']}
{attn_call(e, t)}
  kernel.launch @ds4_ring_store[%t{e}](%kvc{e}, %info{e}, %meta{e}, %origins, %arena, %t{e}, %lay, %rof) : [index]({t['kvc']}, {t['info']}, {t['meta']}, {t['origins']}, {t['arena']}, index, index, index)
  check.file.write.npy value(%o{e}) path("o{e}.npy") mode(always) : {t['o']}""")
    # rope check on random vectors
    pos = np.array([0, 5, 70000, 1000000], np.int32)
    xr = np.random.default_rng(0).standard_normal((4, 64, 512)).astype(np.float32)
    np.save(WORK / "xr.npy", xr)
    np.save(WORK / "rinfo.npy", np.stack([np.zeros(4), pos, np.ones(4), np.zeros(4)], 1).astype(np.int32))
    from safetensors.numpy import load_file
    aux = load_file(str(Path.home() / "models/ds41-1214/loom/ds4-aux.safetensors"))
    tab = "yarn" if ratio else "plain"
    np.save(WORK / "hi.npy", aux[f"rope.{tab}.hi"])
    np.save(WORK / "lo.npy", aux[f"rope.{tab}.lo"])
    t0 = T(N)
    import gen_ds4attn_pf as PF
    src = A.library() + (PF.library() if a.pf else "") + f"""check.case public @attn {{
  %lay = check.literal value({L}) : index
  %pl = check.literal value({PLANE}) : index
  %rof = check.literal value(0) : index
  %blk = check.literal value({BLOCKS}) : index
  %pool = check.literal value({POOL}) : index
  %origins = check.file.read.npy path("origins.npy") : {t0['origins']}
  %arena = check.file.read.npy path("arena.npy") : {t0['arena']}
  %sink = check.file.read.npy path("sink.npy") : {t0['sink']}
  %hi = check.file.read.npy path("hi.npy") : {_t([1024, 32, 2], "f32")}
  %lo = check.file.read.npy path("lo.npy") : {_t([1024, 32, 2], "f32")}
{chr(10).join(cases)}
  %rt = check.literal value(4) : index
  %xr = check.file.read.npy path("xr.npy") : {_t([4, 64, 512], "f32")}
  %rinfo = check.file.read.npy path("rinfo.npy") : {_t([4, 4], "i32")}
  kernel.launch @ds4_rope_64x512_{tab}[%rt](%xr, %rinfo, %hi, %lo, %rt) : [index]({_t([4, 64, 512], "f32")}, {_t([4, 4], "i32")}, {_t([1024, 32, 2], "f32")}, {_t([1024, 32, 2], "f32")}, index)
  check.file.write.npy value(%xr) path("xr.npy") mode(always) : {_t([4, 64, 512], "f32")}
  check.return
}}
"""
    (WORK / "attn.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "attn.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"],
                       capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-5000:])
        sys.exit(1)
    rel = lambda a_, b_: float(np.linalg.norm(a_ - b_) / np.linalg.norm(b_))
    for e, (s0, s1) in enumerate(epochs):
        o = np.load(WORK / f"out/o{e}.npy").reshape(8, s1 - s0, 8, 512).transpose(1, 0, 2, 3).reshape(s1 - s0, 64, 512)
        print(f"layer {L} r{ratio} epoch {e} [{s0},{s1}): o (inverse-roped) rel {rel(o, D['o'][s0:s1].reshape(s1 - s0, 64, 512).numpy()):.2e}")
    fc = m.layer_freqs(L, 1000001).cpu()
    want = R.rope(torch.from_numpy(xr), fc[torch.from_numpy(pos).long()].to(R.DEV).cpu()) if False else None
    xt = torch.from_numpy(xr)
    want = torch.stack([R.rope(xt[i:i + 1], fc[pos[i]:pos[i] + 1]) [0] for i in range(4)])
    got = np.load(WORK / "out/xr.npy")
    print(f"rope {tab}: rel per pos {[round(rel(got[i], want[i].numpy()), 7) for i in range(4)]}")


if __name__ == "__main__":
    main()
