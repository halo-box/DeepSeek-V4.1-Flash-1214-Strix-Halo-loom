"""Replay of one layer of two generated packages (kit/build.py output) on the same random state: the active prefill launches of
llm_advance from the hyper-connection step that closes layer L - 1 to the attention input of layer L + 1, real weights, experts and Engram
included. Checks the wiring of the layer text (buffers, branches, strips, views) that the kernel tests cannot see. Layers of the
decoder tail (20 ..) run on the span's last 128 tokens. An f16 and a packed KV package (gen_ds4kv.py): the packed rows the new one stored
must be the official quantization of what the old one stored, the rest differs by the quantization.
usage: test_layer.py PKG_OLD PKG_NEW LAYER [T]   env CTX_NEW: the context PKG_NEW runs at (4,096; two packed packages must then agree to the
byte, however many score strips the larger one takes); MAX_GIB: refuse a replay whose buffers are larger; BENCH=1: the p50 time of the launches in place of the comparison (the strips' grids are
upper bounds, so the new text is charged for a few hundred empty workgroups a layer)"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gen_ds4attn import PEND, RING  # noqa: E402
from test_attn import meta_bytes  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/layer"
CTX, PLANES, DEAD = 4096, 5, 40
CHECK = {"residual": np.int8, "x": np.float32, "h": np.float32, "y": np.float32, "sel": np.int32, "ridx": np.int32, "rwts": np.float32, "mixf": np.float32, "arena": np.int16}


OPS = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "div": lambda a, b: a // b, "rem": lambda a, b: a % b,
       "min": min, "max": max, "scale": lambda a, b: a * b, "madd": lambda a, b, c: a * b + c, "cast": lambda a: a}
CMPS = {"uge": lambda a, b: a >= b, "eq": lambda a, b: a == b, "ult": lambda a, b: a < b, "ne": lambda a, b: a != b, "ule": lambda a, b: a <= b, "ugt": lambda a, b: a > b}


class Program:
    """Interprets the texts of the target's programs (the front parts, llm_advance) for one shape: launches with their grid values and arguments (an index value, or a buffer as
    (root, byte offset, bytes)), and the sizes of the allocations. Grids read from buffers get an upper bound (the kernels stop at
    the real count): the tail's 128 rows, the strips' most rows and tiles."""

    def __init__(self, texts, T, ctx=CTX):
        self.T, self.val, self.size, self.param, self.launches = T, {}, {}, {}, []
        self.cfg = {"llm.tokens": T, "llm.spans": 1, "llm.context": ctx, "llm.pool": ctx}
        for text in texts:
            self.run(text.split("\n")[1:])

    def arg(self, v):
        x = self.val.get(v, v)
        return x if isinstance(x, (int, tuple)) else (v, 0, None)

    def call(self, name):
        import gen_moeq
        return {"ds4_tail_count": min(self.T, 128), "ds4_tail_count64": min(self.T, 128), "x3mq_rows": gen_moeq.CAP, "x3mq_tiles": 2 * gen_moeq.max_tiles(self.T)}[name]

    def line(self, ln):
        for m in re.finditer(r"(%\w+) = ([a-z.0-9]+)(?:<\w+>)? (.*?) ?(?= : |$)", ln):
            n, op, a = m[1], m[2], m[3]
            vs = re.findall(r"%\w+", a)
            if op == "config.get":
                self.val[n] = self.cfg.get(a.lstrip("@"), 0)
            elif op in ("index.constant", "scalar.constant"):
                self.val[n] = float(a) if "." in a else int(a)
            elif op == "index.cmp":
                self.val[n] = CMPS[a.split(" ")[0].rstrip(",")](*(self.val[v] for v in vs))
            elif op == "scf.select":
                self.val[n] = self.val[vs[1]] if self.val[vs[0]] else self.val[vs[2]]
            elif op == "scalar.andi":
                self.val[n] = self.val[vs[0]] and self.val[vs[1]]
            elif op == "buffer.alloca":
                self.size[n] = int(self.val[re.search(r"align\(\d+\) (%\w+)", a)[1]])
            elif op == "buffer.view":
                root, at, _ = self.arg(vs[0])
                self.val[n] = (root, at + self.val[vs[1]], int(self.val[re.search(r"\[(%\w+)\]xi8", ln[m.end():])[1]]))
            elif op == "command.parameter":
                self.param[n] = re.search(r'"([^"]+)"', a)[1]
            elif op == "func.call":
                self.val[n] = self.call(re.search(r"@(\w+)", a)[1])
            elif op.startswith("index."):
                self.val[n] = OPS[op[6:]](*(self.val[v] for v in vs))
        m = re.search(r"kernel\.launch @(\w+)(?:\[(.*?)\])?\((.*?)\) :", ln)
        if m:
            self.launches.append((m[1], [int(self.val[v]) for v in (m[2] or "").split(", ") if v], [self.arg(v) for v in m[3].split(", ")]))

    def run(self, lines):
        i = 0
        while i < len(lines):
            ln = lines[i]
            m = re.match(r"\s*scf\.(if|for) (.*)\{\s*$", ln)
            if not m:
                self.line(ln)
                i += 1
                continue
            depth, j, mid = 1, i, None
            while depth:
                j += 1
                depth += lines[j].count("{") - lines[j].count("}")
                if re.match(r"\s*\} else \{", lines[j]) and depth == 1:
                    mid = j
            body, other = lines[i + 1:mid or j], lines[mid + 1:j] if mid else []
            if m[1] == "if":
                self.run(body if self.val[m[2].strip()] else other)
            else:
                v, lo, hi, step = re.match(r"(%\w+) = \[(%\w+) to (%\w+) step (%\w+)\]", m[2]).groups()
                for k in range(self.val[lo], self.val[hi], self.val[step]):
                    self.val[v] = k
                    self.run(body)
            i = j + 1


class Weights:
    def __init__(self, pkg):
        self.at = {}
        for f in sorted((pkg / "parameter").glob("*.safetensors")):
            with open(f, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                for k, v in json.loads(fh.read(n)).items():
                    if k != "__metadata__":
                        self.at[k] = (f, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])

    def get(self, k):
        f, o, n = self.at[k]
        return np.fromfile(f, np.int8, n, offset=o)


def slot_at(packed, ctx):
    import gen_ds4kv as kv
    return (ctx // 16 * kv.BLOCK_BYTES + 255) // 256 * 256 if packed else PLANES * ctx * 1024


def state(T, ctx=CTX, packed=False, images=None):
    """images: T bools, the rows that are image rows (a package with image input)."""
    rng = np.random.default_rng(11)
    blocks = ctx // 16
    slot = slot_at(packed, ctx)
    origins = np.zeros(10 + blocks, np.int32)
    origins.view(np.int64)[:5] = [0, slot, 0, 0, 40]
    origins[10:] = np.arange(blocks)
    live = np.arange(T) < T - DEAD
    info = np.stack([np.zeros(T), np.where(live, np.arange(T), 0), live, np.zeros(T)], 1).astype(np.int32)
    mix = np.concatenate([rng.random((T, 8)), rng.random((T, 16)) / 4, np.zeros((T, 8))], 1).astype(np.float32)
    x = rng.standard_normal((T, 4, 5120)).astype(np.float32)
    y = rng.standard_normal((T, 5120)).astype(np.float32)
    import gen_ds4tail
    import gen_engram
    res = rng.integers(0, 256, (T, gen_engram.ROW), dtype=np.uint8) & 0xBF
    for li in range(2):
        at = li * gen_engram.LROW + gen_engram.NCOL * gen_engram.WROW
        res[:, at:at + gen_engram.NCOL * gen_engram.SROW] = 120
    return {"%residual": np.concatenate([res.reshape(-1), np.zeros(T * (3 * 5120 * 4 + gen_ds4tail.CARRY_ROW) + gen_ds4tail.CARRY_BYTES + 4096, np.uint8)]), "%origins": origins, "%info": info, "%mixf": mix, "%x": x, "%y": y, "%metadata": meta_bytes([(T - DEAD, 0, 0)]),
            "%tokens": np.where(np.zeros(T, bool) if images is None else images, -99, 99).astype(np.int32)}, \
        slot + 40 * RING * 1024 + 4 * PEND * 4096 + 512 + gen_ds4tail.STASH_BYTES + 3 * RING * 1024


def residual_bytes(pkg):
    """The residual allocation of a package, the step's scratch (gen_ds4.scratch_place) included."""
    return int(re.search(r"%eng_scratch = scalar\.constant (\d+)", (pkg / "program/storage.loom").read_text())[1])


def replay(tag, pkg, L, T, ctx=CTX, images=None):
    text = (pkg / "program/llm.loom").read_text()
    a = text.index("command.def public @")
    prog = Program([m[0] for m in re.finditer(r"command\.def public @(?:llm_ds4_part\d|llm_advance)\(\).*?\n(?=}\n)", text, re.S)], T, ctx)
    packed = "@ds4_kv_fp8[" in text
    ls, w = prog.launches, Weights(pkg)

    def first(p):
        return next((n for n, (_, _, args) in enumerate(ls) if any(isinstance(v, tuple) and v[0].startswith(p) for v in args)), len(ls))
    at = first(f"%p_layers_{L}_hc_attn_scale")
    begin = next((j for j in range(at, -1, -1) if ls[j][0].startswith(("ds4_hc_post", "ds4_hc_boundary"))), None)
    begin = next(j for j, c in enumerate(ls) if c[0] == "ds4_mix_identity") if begin is None else begin
    setup = [c for c in ls[:begin] if c[0] in ("ds4_tail_plan", "ds4_tail_kinds") or c[0] == "g_token_info" and c[2][3][0] == "%tinfo"]
    end = first(f"%p_layers_{L + 1}_attn_wq_a") if L < 39 else next(j for j, c in enumerate(ls) if c[0].startswith("g_nc_head"))
    ls = setup + ls[begin:end]
    d = WORK / tag
    (d / "out").mkdir(parents=True, exist_ok=True)
    init, arena = state(T, ctx, packed, images)
    if re.search(r"ds4_hc_(boundary_b\w|post_b)$", prog.launches[begin][0]):   # the streams lie there in bf16 [t][4][2][5120], half 0 (gen_ds4pf._streams)
        half = np.zeros((T, 4, 2, 5120), np.uint16)
        half[:, :, 0] = init["%x"].view(np.uint32) >> 16
        init["%x"] = half.reshape(T, 4, -1).view(np.float32)
    for n, at in (("%x", prog.val.get("%ax")), ("%mixf", prog.val.get("%mixf"))):
        if at:
            assert at[0] == "%residual", n
            res, raw = init["%residual"], init.pop(n).reshape(-1).view(np.uint8)
            init["%residual"] = res = np.concatenate([res, np.zeros(max(0, at[1] + len(raw) - len(res)), np.uint8)])
            res[at[1]:at[1] + len(raw)] = raw
    res = init["%residual"]
    init["%residual"] = np.concatenate([res, np.zeros(max(0, residual_bytes(pkg) - len(res)), np.uint8)])
    roots = sorted({v[0] for _, _, args in ls for v in args if isinstance(v, tuple)} | {"%h", "%y", "%residual"} | init.keys() - {"%metadata"})
    body, ty, total, ints, views = [], {}, 0, set(), {}
    need = sum(arena if v == "%arena" else init[v].nbytes if v in init else w.at[prog.param[v]][2] if v in prog.param else prog.size[v] for v in roots) / 2 ** 30
    if need > float(os.environ.get("MAX_GIB", "inf")):
        sys.exit(f"{tag}: {len(ls)} launches want {need:.2f} GiB, MAX_GIB is {os.environ['MAX_GIB']}: not run")
    for v in roots:
        n = v[1:]
        data = init[v] if v in init else w.get(prog.param[v]) if v in prog.param else None
        nb = arena if v == "%arena" else data.nbytes if data is not None else prog.size[v]
        total += nb
        ty[v] = (f"tensor<{nb}xi8>", nb)
        if data is None:
            body.append(f"  {v} = check.generate.fill value(0) : {ty[v][0]}")
        else:
            np.save(d / f"{n}.npy", np.ascontiguousarray(data).reshape(-1).view(np.int8))
            body.append(f'  {v} = check.file.read.npy path("{n}.npy") : {ty[v][0]}')
    pre, run = [], []

    def ref(v):
        if not isinstance(v, tuple):
            if v not in ints:
                ints.add(v)
                pre.append(f"  %i{int(v)} = check.literal value({int(v)}) : index")
            return f"%i{int(v)}", "index"
        root, off, nb = v
        if not off and (nb is None or nb == ty[root][1]):
            return root, ty[root][0]
        if v not in views:
            views[v] = f"%v{len(views)}"
            pre.append(f"  {views[v]} = check.tensor.view {root} offset({off}) : {ty[root][0]} -> tensor<{nb}xi8>")
        return views[v], f"tensor<{nb}xi8>"

    named = {c: prog.arg("%ax" if c == "x" and "%ax" in prog.val else "%" + c) for c in CHECK}
    named["residual"] = ("%residual", 0, T * 74112)
    for k, g, args in ls:
        rg, ra = [ref(v) for v in g], [ref(v) for v in args]
        grid = f"[{', '.join(v for v, _ in rg)}]" if g else ""
        run.append(f"  kernel.launch @{k}{grid}({', '.join(v for v, _ in ra)}) : {'[' + ', '.join(t for _, t in rg) + ']' if g else ''}({', '.join(t for _, t in ra)})")
    for c in CHECK:
        v, t = ref(named[c])
        run.append(f'  check.file.write.npy value({v}) path("{c}.npy") mode(always) : {t}')
    print(f"{tag}: {len(ls)} launches, {total / 2 ** 30:.2f} GiB", flush=True)
    (d / "t.loom").write_text(text[:a] + "check.case public @layer {\n" + "\n".join(body + pre + run) + "\n  check.return\n}\n")
    if os.environ.get("BENCH"):
        with open(d / "t.loom", "a") as f:
            f.write("check.benchmark<@layer> @bm\n")
        r = subprocess.run([str(LOOM / "loom-benchmark"), str(d / "t.loom"), "--device=amdgpu", "--benchmark=@bm", "--measure=dispatch_complete", "--input-ring-count=1", "--warmup-time-ms=0",
                            "--min-time-ms=400", f"--iterations={os.environ.get('ITER', 3)}", f"--max-batches={2 * int(os.environ.get('ITER', 3))}", "--stable-p90-to-p50-ppm=0", f"--output={d / 'b.json'}", *os.environ.get("BENCH_FLAGS", "").split()], capture_output=True, text=True, cwd=d)
        for f in d.glob("*.npy"):
            f.unlink()
        if r.returncode:
            sys.exit(r.stdout[-1500:] + r.stderr[-3000:])
        t = json.loads((d / "b.json").read_text())["work_items"][0]["measurement"]["operation_timing_ns"]
        print(f"{tag}: layer {L} T{T} p50 {t['p50'] / 1e6:.2f} ms")
        return None
    r = subprocess.run([str(LOOM / "loom-test"), str(d / "t.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"], capture_output=True, text=True, cwd=d)
    if r.returncode:
        sys.exit(r.stdout[-1500:] + r.stderr[-3000:])
    rows = min(128, T - DEAD) if L > 20 else T - DEAD
    out = {c: np.load(d / f"out/{c}.npy").reshape(-1).view(t) for c, t in CHECK.items()}
    out = {c: v[:T * (len(v) // T)].reshape(T, -1)[:rows] if c not in ("arena", "residual") else v[:len(v) // 512 * 512].reshape(-1, 512) for c, v in out.items()}
    out["residual"] = out["residual"].reshape(-1)[:T * 74112].reshape(T, -1)   # the Engram rows and the drafter's features
    out["raw"] = out["arena"].reshape(-1).view(np.uint8)
    out["arena"] = out["arena"][:slot_at(packed, ctx) // 1024 + (40 * RING * 1024 + 4 * PEND * 4096) // 1024]
    out["packed"], out["slot"] = packed, slot_at(packed, ctx)
    for f in d.glob("*.npy"):
        f.unlink()
    return out


def quantized(old, new, L, T):
    """The packed pages and the layer's window ring of `new` against the numpy quantization of the f16 planes and ring of `old`."""
    import gen_ds4kv as kv
    import kv_np as K
    slot, live, pages = slot_at(False, CTX), T - DEAD, np.arange(CTX // 16)
    f16 = lambda at, n, row, width: np.lib.stride_tricks.as_strided(old[at:].view(np.float16), (n, width), (row, 2)).astype(np.float32)
    same = lambda name, a, b: print(f"layer {L} T{T} {name}: {(a != b).mean():.2e} of the values differ, rel {np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30):.2e}")
    for j, (src, ratio) in enumerate(kv.SOURCES):
        if src == L:
            plane, n = {2: 1, 8: 2, 14: 3, 20: 0}[src] * CTX * 1024, live // ratio
            comp = f16(plane + (ratio - 1) * 1024, n, ratio * 1024, 512)
            key = f16(4 * CTX * 1024 + (ratio - 1) * 1024 + j * 256, n, ratio * 1024, 128)
            same("compressed rows", K.comp_values(K.get(new, kv.COMP_AT, src, ratio, pages, n, 288)), K.comp(comp)[1])
            same("indexer keys", K.key_values(K.get(new, kv.KEY_AT, src, ratio, pages, n, 68)), K.key(key)[1])
    ring = f16(slot + L * RING * 1024, RING, 1024, 512)
    same("window ring", K.window_values(new[slot_at(True, CTX) + L * RING * kv.RING_ROW:][:RING * kv.RING_ROW].reshape(RING, -1)), K.window(ring)[1])


if __name__ == "__main__":
    L, T = int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 640
    a, b = (replay(t, Path(p).resolve(), L, T, c) for t, p, c in zip(("old", "new"), sys.argv[1:3], (CTX, int(os.environ.get("CTX_NEW", CTX)))))
    if a and b["packed"] and not a["packed"]:
        quantized(a["raw"], b["raw"], L, T)
        CHECK.pop("arena")
    elif a and a["packed"]:
        import gen_ds4kv as kv
        pages, ring = -(-T // 16) * kv.BLOCK_BYTES, 40 * RING * kv.RING_ROW
        a["arena"], b["arena"] = (np.concatenate([o["raw"][:pages], o["raw"][o["slot"]:o["slot"] + ring]]).reshape(-1, 16) for o in (a, b))
    for c, t in CHECK.items() if a else ():
        if t in (np.int32, np.int16, np.int8):
            print(f"layer {L} T{T} {c:5s} equal rows {(a[c] == b[c]).all(1).mean():.4f}")
        else:
            e = np.linalg.norm(a[c].astype(np.float64) - b[c]) / np.linalg.norm(a[c].astype(np.float64))
            print(f"layer {L} T{T} {c:5s} rel {e:.2e} finite {np.isfinite(b[c]).all()} norm {np.linalg.norm(a[c]):.3g} equal to the byte {a[c].tobytes() == b[c].tobytes()}")
