"""GPU check of the packed KV writers (gen_ds4kv.py formats): ds4_kv_fp8, ds4_ring_store, ds4_comp_store_r*, ds4_key_store_r* must
give the bytes of the numpy reference (kv_np.py). Values span the formats' edges: ties, subnormal codes, zero groups, outliers.
The rotation kernels are checked at the same positions. usage: test_kv.py [START]   (first position; 1048276 ends at the model's last)"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "ds4")]
import gen_ds4attn as A  # noqa: E402
import gen_ds4kv as kv  # noqa: E402
import kv_np as K  # noqa: E402
import make_aux  # noqa: E402
from test_attn import meta_bytes, _t, LOOM  # noqa: E402

WORK = HERE.parent / ".local/x3k_tests/kv"
T, PAGES = 300, 24
START = int(sys.argv[1]) if len(sys.argv) > 1 else 37


ROPES, ROPE_T = (("yarn", 0), ("yarn", 1), ("plain", 0)), _t([1024, 32, 2], "f32")


def freqs(tab):
    return make_aux.FREQS[tab]


def values(rng, n, d, top):
    x = rng.standard_normal((n, d)) * np.exp2(rng.integers(-12, 6, (n, 1)))
    x[::7] = rng.integers(-96, 97, (len(x[::7]), d)) / 16
    x[::11] *= np.exp2(rng.integers(-14, 1, (len(x[::11]), d)))
    x[3] = 0
    x[5, :16] = 0
    x[9, 40] = top
    return x.astype(np.float32)


def readers():
    """read_comp / read_comp4 / read_window: entry or ring slot wg of source 20 / layer 1 -> out[wg][512] f16."""
    f16, v4 = "vector<16xf16>", ", ".join(["vector<16xf16>"] * 4)
    at = kv.comp_at("at", "%g", 1, "  ")
    ring = f"""  %slot = func.call @ds4_slot_base(%origins, %row) : (buffer, index) -> (offset) %rr = index.constant {A.RING} : index %rb = index.constant {kv.RING_ROW} : offset
  %rg = index.add %g, %rr : index %ro = index.scale %rg, %rb : index, offset -> offset %at = index.add %slot, %ro : offset
"""
    one = lambda kind: kv.load(kind, "v", "%at", "%lane", "  ") + f"  vector.store %v, %ov[%g, %lane, %c0] : {f16}, view<[%n]x32x16xf16>\n"
    four = (f"  %seg = index.rem %lane, %c8 : index %s4 = index.mul %seg, %c4 : index\n  %v0, %v1, %v2, %v3 = func.call @ds4_load_comp4(%arena, %at, %seg) : (buffer, offset, index) -> ({v4})\n"
            + "".join(f"  %j{j} = index.constant {j} : index %k{j} = index.add %s4, %j{j} : index vector.store %v{j}, %ov[%g, %k{j}, %c0] : {f16}, view<[%n]x32x16xf16>\n" for j in range(4)))
    return "".join(f"""
kernel.def target(@x3_w32) export("read_{name}") @read_{name}(%n: index) {{
  %c1 = index.constant 1 : index %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%n, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%origins_arg: buffer, %arena_arg: buffer, %out_arg: buffer, %n_arg: index, %blocks: index, %plane: index) {{
  %origins, %arena, %out = buffer.assume.noalias %origins_arg, %arena_arg, %out_arg : buffer, buffer, buffer
  %n = index.assume %n_arg [range(%n_arg, 1, 8192)] : index %c0 = index.constant 0 : index %c4 = index.constant 4 : index %c8 = index.constant 8 : index %o0 = index.constant 0 : offset
  %row = index.constant 0 : index %g_r = kernel.workgroup.id<x> : index %g = index.assume %g_r [lt(%g_r, %n)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %ov = buffer.view %out[%o0] : buffer -> view<[%n]x32x16xf16>
{body}  kernel.return
}}
""" for name, body in (("comp", at + one("comp")), ("comp4", at + four), ("window", ring + one("window"))))


def main():
    rng = np.random.default_rng(2)
    lat, key, win = values(rng, T, 512, 300.0), values(rng, T, 128, 90.0), values(rng, T, 512, 500.0)
    blocks = (START + T + 15) // 16
    pages = np.zeros(blocks, np.int64)
    used = min(PAGES, blocks)
    pages[blocks - used:] = rng.permutation(PAGES)[:used]
    slot = PAGES * kv.BLOCK_BYTES
    arena = np.zeros(slot + 2 * A.RING * kv.RING_ROW, np.uint8)
    origins = np.zeros(10 + blocks, np.int32)
    origins.view(np.int64)[:5] = [0, slot, 0, 0, 40]
    origins[10:] = pages
    info = np.stack([np.zeros(T), np.arange(START, START + T), np.ones(T), np.zeros(T)], 1).astype(np.int32)
    info[17, 2] = 0
    (WORK / "out").mkdir(parents=True, exist_ok=True)
    for n, v in dict(lat=lat, key=key, win=win, arena=arena.view(np.int8), origins=origins, info=info, meta=meta_bytes([(T, START, 0)])).items():
        np.save(WORK / f"{n}.npy", v)
    from safetensors.numpy import load_file
    for k, v in load_file(str(Path.home() / "models/ds41-1214/loom/ds4-aux.safetensors")).items():
        if k.startswith("rope."):
            np.save(WORK / f"{k.split('.')[2]}_{k.split('.')[1]}.npy", v)
    ty = dict(lat=_t([T, 512], "f32"), key=_t([T, 128], "f32"), win=_t([T, 512], "f32"), arena=_t([arena.size], "i8"), origins=_t([origins.size], "i32"),
              info=_t([T, 4], "i32"), meta=_t([4 + 9 * 8192], "i32"))
    store = "".join(f"""  %b{k}{s} = check.literal value({t[s]}) : index
  kernel.launch @ds4_{k}_store_r{r}[%t](%{v}, %info, %origins, %arena, %t, %b{k}{s}, %blk) : [index]({ty[v]}, {ty["info"]}, {ty["origins"]}, {ty["arena"]}, index, index, index)
""" for s, r in kv.SOURCES for k, v, t in (("comp", "lat", kv.COMP_AT), ("key", "key", kv.KEY_AT)))
    N = 256
    out = _t([N, 512], "f16")
    reads = "".join(f"""  %r_{k} = check.generate.fill value(0.0) : {out}
  kernel.launch @read_{k}[%n](%origins, %arena, %r_{k}, %n, %blk, %bcomp20) : [index]({ty["origins"]}, {ty["arena"]}, {out}, index, index, index)
  check.file.write.npy value(%r_{k}) path("r_{k}.npy") mode(always) : {out}
""" for k in ("comp", "comp4", "window"))
    ropes = "".join(f"""  %x_{tab}{off} = check.file.read.npy path("lat.npy") : {ty["lat"]}
  kernel.launch @ds4_rope_1x512_{tab}{f"_off{off}" if off else ""}[%t](%x_{tab}{off}, %info, %hi_{tab}, %lo_{tab}, %t) : [index]({ty["lat"]}, {ty["info"]}, {ROPE_T}, {ROPE_T}, index)
  check.file.write.npy value(%x_{tab}{off}) path("rope_{tab}{off}.npy") mode(always) : {ty["lat"]}
""" for tab, off in ROPES)
    tables = "".join(f'  %{p}_{tab} = check.file.read.npy path("{p}_{tab}.npy") : {ROPE_T}\n' for tab in ("yarn", "plain") for p in ("hi", "lo"))
    src = A.library() + readers() + f"""check.case public @kv {{
  %t = check.literal value({T}) : index %blk = check.literal value({blocks}) : index %lay = check.literal value(1) : index %z = check.literal value(0) : index
{"".join(f'  %{n} = check.file.read.npy path("{n}.npy") : {v}{chr(10)}' for n, v in ty.items())}{store}  kernel.launch @ds4_kv_fp8[%t](%win, %info, %t) : [index]({ty["win"]}, {ty["info"]}, index)
  kernel.launch @ds4_ring_store[%t](%win, %info, %meta, %origins, %arena, %t, %lay, %z) : [index]({ty["win"]}, {ty["info"]}, {ty["meta"]}, {ty["origins"]}, {ty["arena"]}, index, index, index)
  %n = check.literal value({N}) : index
{reads}{tables}{ropes}  check.file.write.npy value(%arena) path("arena.npy") mode(always) : {ty["arena"]}
  check.file.write.npy value(%win) path("win.npy") mode(always) : {ty["win"]}
  check.return
}}
"""
    (WORK / "kv.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "kv.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"], capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-5000:])
        sys.exit(1)
    got = np.load(WORK / "out/arena.npy").view(np.uint8)
    ok = True

    def report(name, a, b):
        nonlocal ok
        bad = int((a != b).sum())
        ok &= bad == 0
        print(f"{name}: {bad} of {b.size} differ {'PASS' if bad == 0 else 'FAIL'}")

    for s, ratio in kv.SOURCES:
        n, at = (START + T) // ratio, START // ratio // (16 // ratio) * (16 // ratio)
        for name, table, rows in (("comp", kv.COMP_AT, K.comp(lat)[0]), ("key", kv.KEY_AT, K.key(key)[0])):
            want = np.zeros((n - at, rows.shape[1]), np.uint8)
            for i in range(T):
                pos = START + i
                if (pos + 1) % ratio == 0 and info[i, 2]:
                    want[pos // ratio - at] = rows[i]
            report(f"{name} source {s}", K.get(got, table, s, ratio, pages[at * ratio // 16:], n - at, rows.shape[1]), want)
    rows, vals = K.window(win)
    report("window values", np.load(WORK / "out/win.npy"), vals)
    ring = got[slot + A.RING * kv.RING_ROW:].reshape(A.RING, kv.RING_ROW)
    want = np.zeros_like(ring)
    for i in range(T - A.WIN, T):
        want[(START + i) % A.RING] = rows[i]
    report("window ring (values: a group whose maximum rounded down to 224 is stored with half the scale)", K.window_values(ring), K.window_values(want))
    lv = K.comp(lat)[1]
    lv[info[:, 2] == 0] = 0
    if START < N:
        want = np.concatenate([np.zeros((START, 512)), lv])[:N].astype(np.float16)
        report("compressed row reader", np.load(WORK / "out/r_comp.npy"), want)
        report("compressed row reader, 4 chunks a lane", np.load(WORK / "out/r_comp4.npy"), want)
    for tab, off in ROPES:
        pos = np.maximum(np.arange(START, START + T) - off, 0)
        a = np.outer(pos, freqs(tab)) % (2 * np.pi)
        z = (lat[:, 448::2] + 1j * lat[:, 449::2]) * np.exp(1j * a)
        want, g = lat.astype(np.float64), np.load(WORK / f"out/rope_{tab}{off}.npy")
        want[:, 448::2], want[:, 449::2] = z.real, z.imag
        want[info[:, 2] == 0] = lat[info[:, 2] == 0]
        rel = np.linalg.norm(g - want) / np.linalg.norm(want)
        ok &= rel < 1e-6
        print(f"rope {tab} offset {off}, positions up to {pos.max()}: rel {rel:.1e} {'PASS' if rel < 1e-6 else 'FAIL'}")
    report("window reader", np.load(WORK / "out/r_window.npy"), K.window_values(ring).astype(np.float16))
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
