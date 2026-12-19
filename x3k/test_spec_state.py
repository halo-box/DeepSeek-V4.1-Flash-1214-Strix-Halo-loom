"""Per-row slot state under speculative verification: a verify epoch whose tail is rejected (garbage kv / scores past the
accepted frontier F), then the next epoch from F, must give the same results as a clean run.
  ring: ds4_attn_r0 + ds4_ring_store, T positions, verify span at N .. N + 7, K accepted (window ring of 256 slots).
  pend: ds4_comp_r2 + ds4_pend_store, epochs ending on even and odd positions, two verify spans (pending ring).
usage: test_spec_state.py [--ring128]   (--ring128: generate the kernels with a 128-slot ring; the ring case must then FAIL)"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_ds4attn as A  # noqa: E402
import kv_np  # noqa: E402
from test_attn import meta_bytes, _t, LOOM  # noqa: E402

WORK = HERE.parent / ".local/x3k_tests/spec_state"
POOL, BLOCKS, PLANES, LAYER = 640, 40, 1, 3
SLOT = PLANES * POOL * 1024
PENDOFF = 40 * 256 * A.RING_ROW


def rows(o, n):
    return o.reshape(8, n, 8, 512).transpose(1, 0, 2, 3).reshape(n, -1)


def epoch_text(tag, e, n, arena, body):
    t = dict(info=_t([n, 4], "i32"), meta=_t([4 + 9 * 8192], "i32"))
    return f"""  %t{tag}{e} = check.literal value({n}) : index
  %info{tag}{e} = check.file.read.npy path("info{tag}{e}.npy") : {t['info']}
  %meta{tag}{e} = check.file.read.npy path("meta{tag}{e}.npy") : {t['meta']}
""" + body.format(t=f"%t{tag}{e}", info=f"%info{tag}{e}", meta=f"%meta{tag}{e}", e=f"{tag}{e}", arena=arena)


def save_epoch(tag, e, s0, s1):
    n = s1 - s0
    np.save(WORK / f"info{tag}{e}.npy", np.stack([np.zeros(n), np.arange(s0, s1), np.ones(n), np.zeros(n)], 1).astype(np.int32))
    np.save(WORK / f"meta{tag}{e}.npy", meta_bytes([(n, s0, 0)]))


def ring_case(rng, T=600, N=300, K=3):
    kv = (rng.standard_normal((T, 512)) * 0.5).astype(np.float32)
    q = (rng.standard_normal((T, 64, 512)) * 0.5).astype(np.float32)
    np.save(WORK / "sink.npy", rng.standard_normal(64).astype(np.float32))
    from safetensors.numpy import load_file
    aux = load_file(str(Path.home() / "models/ds41-1214/loom/ds4-aux.safetensors"))
    np.save(WORK / "hi.npy", aux["rope.plain.hi"])
    np.save(WORK / "lo.npy", aux["rope.plain.lo"])
    if A.PACKED:
        kv = kv_np.window(kv)[1]
    F = N + K
    seqs = {"ra": [(0, N), (N, T)], "rb": [(0, N), (N, N + 8), (F, T)]}
    H = _t([1024, 32, 2], "f32")
    out = []
    for tag, eps in seqs.items():
        for e, (s0, s1) in enumerate(eps):
            n = s1 - s0
            save_epoch(tag, e, s0, s1)
            k = kv[s0:s1].copy()
            if tag == "rb" and e == 1:
                k[K:] = (rng.standard_normal((8 - K, 512)) * 5).astype(np.float32)
                if A.PACKED:
                    k = kv_np.window(k)[1]
            np.save(WORK / f"kv{tag}{e}.npy", k)
            np.save(WORK / f"q{tag}{e}.npy", q[s0:s1])
            tq, tk, to, ts = _t([n, 64, 512], "f32"), _t([n, 512], "f32"), _t([n, 64, 512], "f32"), _t([n, 512], "i32")
            ti, tm = _t([n, 4], "i32"), _t([4 + 9 * 8192], "i32")
            ta, tor = "%TA", "%TO"
            body = f"""  %q{{e}} = check.file.read.npy path("q{{e}}.npy") : {tq}
  %kv{{e}} = check.file.read.npy path("kv{{e}}.npy") : {tk}
  %sel{{e}} = check.generate.fill value(-1) : {ts}
  %o{{e}} = check.generate.fill value(0.0) : {to}
  kernel.launch @ds4_attn_r0[{{t}}](%q{{e}}, %kv{{e}}, {{info}}, {{meta}}, %origins, {{arena}}, %sel{{e}}, %sink, %hi, %lo, %o{{e}}, {{t}}, %lay, %pl, %rof, %blk, %pool) : [index]({tq}, {tk}, {ti}, {tm}, {tor}, {ta}, {ts}, {_t([64], "f32")}, {H}, {H}, {to}, index, index, index, index, index, index)
  kernel.launch @ds4_ring_store[{{t}}](%kv{{e}}, {{info}}, {{meta}}, %origins, {{arena}}, {{t}}, %lay, %rof) : [index]({tk}, {ti}, {tm}, {tor}, {ta}, index, index, index)
  check.file.write.npy value(%o{{e}}) path("o{{e}}.npy") mode(always) : {to}
"""
            out.append(epoch_text(tag, e, n, f"%arena_{tag[1]}", body))
    head = f"""  %sink = check.file.read.npy path("sink.npy") : {_t([64], "f32")}
  %hi = check.file.read.npy path("hi.npy") : {H}
  %lo = check.file.read.npy path("lo.npy") : {H}
"""

    def check():
        a = rows(np.load(WORK / "out/ora1.npy"), T - N)[F - N:]
        b = rows(np.load(WORK / "out/orb2.npy"), T - F)
        rel = float(np.linalg.norm(a - b) / np.linalg.norm(a))
        ok = rel < 3e-3
        print(f"ring: verify [{N},{N + 8}) accepts {K}, next epoch from {F} vs clean run rel {rel:.2e} {'PASS' if ok else 'FAIL'}")
        return ok
    return head + "".join(out), check


def pend_case(rng, T=64):
    kr = (rng.standard_normal((T, 512)) * 0.5).astype(np.float32)
    sr = (rng.standard_normal((T, 512)) * 0.5).astype(np.float32)
    nw = (rng.standard_normal(512) * 0.1 + 1).astype(np.float32)
    import torch
    np.save(WORK / "normw.npy", torch.from_numpy(nw).bfloat16().view(torch.int16).numpy())
    eps_b = [(0, 11, None), (11, 20, None), (20, 27, None), (27, 35, 4), (31, 38, None), (38, 46, 1), (39, T, None)]
    seqs = {"pa": [(0, T, None)], "pb": eps_b}
    out = []
    for tag, eps in seqs.items():
        for e, (s0, s1, acc) in enumerate(eps):
            n = s1 - s0
            save_epoch(tag, e, s0, s1)
            k, s = kr[s0:s1].copy(), sr[s0:s1].copy()
            if acc is not None:
                k[acc:] = (rng.standard_normal((n - acc, 512)) * 5).astype(np.float32)
                s[acc:] = (rng.standard_normal((n - acc, 512)) * 5).astype(np.float32)
            np.save(WORK / f"kr{tag}{e}.npy", k)
            np.save(WORK / f"sr{tag}{e}.npy", s)
            tk, ti, tm = _t([n, 512], "f32"), _t([n, 4], "i32"), _t([4 + 9 * 8192], "i32")
            body = f"""  %kr{{e}} = check.file.read.npy path("kr{{e}}.npy") : {tk}
  %sr{{e}} = check.file.read.npy path("sr{{e}}.npy") : {tk}
  %lat{{e}} = check.generate.fill value(0.0) : {tk}
  kernel.launch @ds4_comp_r2[{{t}}](%kr{{e}}, %sr{{e}}, %normw, {{info}}, {{meta}}, %origins, {{arena}}, %lat{{e}}, {{t}}, %pof) : [index]({tk}, {tk}, {_t([512], "i16")}, {ti}, {tm}, %TO, %TA, {tk}, index, index)
  kernel.launch @ds4_pend_store[{{t}}](%kr{{e}}, %sr{{e}}, {{info}}, {{meta}}, %origins, {{arena}}, {{t}}, %pof) : [index]({tk}, {tk}, {ti}, {tm}, %TO, %TA, index, index)
  check.file.write.npy value(%lat{{e}}) path("lat{{e}}.npy") mode(always) : {tk}
"""
            out.append(epoch_text(tag, e, n, f"%arena_{tag[1]}", body))
    head = f'  %normw = check.file.read.npy path("normw.npy") : {_t([512], "i16")}\n'

    def check():
        a = np.load(WORK / "out/latpa0.npy")
        ok = bool(np.abs(a[1::2]).max() > 0)
        for e, (s0, s1, acc) in enumerate(eps_b):
            b = np.load(WORK / f"out/latpb{e}.npy")
            keep = s1 - s0 if acc is None else acc
            g, w = b[:keep], a[s0:s0 + keep]
            rel = float(np.linalg.norm(g - w) / max(np.linalg.norm(w), 1e-30))
            good = rel < 1e-5
            ok &= good
            print(f"pend: epoch [{s0},{s1}){'' if acc is None else f' verify, accepts {acc}'} vs one clean epoch rel {rel:.2e} {'PASS' if good else 'FAIL'}")
        return ok
    return head + "".join(out), check


def main():
    if "--ring128" in sys.argv:
        A.RING = 128
    rng = np.random.default_rng(5)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "out").mkdir(exist_ok=True)
    arena = np.zeros(SLOT + PENDOFF + 4 * A.PEND * 4096, np.uint8)
    origins = np.zeros(10 + BLOCKS, np.int32)
    origins.view(np.int64)[:5] = [0, SLOT, 0, 0, 40]
    origins[10:10 + BLOCKS] = np.arange(BLOCKS)
    np.save(WORK / "arena.npy", arena.view(np.int8))
    np.save(WORK / "origins.npy", origins)
    ta, tor = _t([arena.size], "i8"), _t([origins.size], "i32")
    ring_txt, ring_check = ring_case(rng)
    pend_txt, pend_check = pend_case(rng)
    common = f"""  %origins = check.file.read.npy path("origins.npy") : {tor}
  %arena_a = check.file.read.npy path("arena.npy") : {ta}
  %arena_b = check.file.read.npy path("arena.npy") : {ta}
  %lay = check.literal value({LAYER}) : index %pl = check.literal value(0) : index %rof = check.literal value(0) : index
  %blk = check.literal value({BLOCKS}) : index %pool = check.literal value({POOL}) : index
  %pof = check.literal value({PENDOFF + 4096}) : index
"""
    body = (common + ring_txt + pend_txt).replace("%TA", ta).replace("%TO", tor)
    src = A.library() + f"check.case public @spec_state {{\n{body}  check.return\n}}\n"
    (WORK / "spec_state.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "spec_state.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"],
                       capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-5000:])
        sys.exit(1)
    ok = ring_check() & pend_check()
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
