"""Checks of the decoder tail that runs once a prompt (gen_ds4tail).
  kernels: four spans over two epochs (a deferred prompt chunk, then a short end of the prompt; a chunk that ends its prompt; a short
    inner chunk; a long end after a deferred chunk) against a numpy model: records, maps, counts, slot headers, gathered rows.
  host: @ds4_tail_shape of kit/ds4_engram.py: the marks and the shape override.
  warm: the drafter's catch-up program of two packages (features in the order each expects: by token, or the packed tails): the latents of
    the last 128 tokens must agree; an f16 cache is quantized before it is compared with a packed window (gen_ds4kv.py).
usage: test_ds4tail.py kernels | host PACKAGE | warm PACKAGE_OLD PACKAGE_NEW [T]"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kit")]
import gen_ds4attn as A  # noqa: E402
import gen_ds4tail as G  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/tail"
T, SP = 832, 4
SLOT = (G.STASHOFF + G.STASH_BYTES + 65535) // 65536 * 65536


def records(spans, total):
    m = np.zeros(4 + 9 * 8192, np.int32)
    m[0] = len(spans)
    at = 0
    for s, (n, pos, sel) in enumerate(spans):
        m[4 + 9 * s:13 + 9 * s] = [n, pos, 0, s, at, 0, sel, 7, 7]
        at += n
    assert at <= total
    return m


def model(spans, x, mix, state):
    """(records, map, total, gathered x, gathered mix) and the slots' new state {row: (end, valid, x, mix)}."""
    rec, mp, gx, gm, at = [], [], [], [], 0
    cur = 0
    for s, (n, pos, sel) in enumerate(spans):
        end, valid, sx, sm = state.get(s, (0, 0, None, None))
        stashed = valid and end == pos
        if not sel and n >= 128:
            rec.append((None, None, None, None, 1))
            state[s] = (pos + n, 1, x[cur + n - 128:cur + n].copy(), mix[cur + n - 128:cur + n].copy())
        else:
            own = min(n, 128)
            ex = 128 - own if stashed else 0
            npos = pos + n - own - ex
            rec.append((own + ex, npos, at, npos if n > own or stashed else 0, 0))
            mp += [-1 - (s * 128 + 128 - ex + j) for j in range(ex)] + [cur + n - own + j for j in range(own)]
            gx += [sx[128 - ex + j] for j in range(ex)] + [x[cur + n - own + j] for j in range(own)]
            gm += [sm[128 - ex + j] for j in range(ex)] + [mix[cur + n - own + j] for j in range(own)]
            at += own + ex
            state[s] = (pos + n, 0, sx, sm)
        cur += n
    return rec, np.array(mp), at, np.array(gx), np.array(gm), state


def kernels():
    rng = np.random.default_rng(2)
    epochs = [[(300, 1000, 0), (200, 0, 1), (60, 64, 0), (260, 0, 0)], [(40, 1300, 1), (1, 200, 1), (30, 124, 1), (300, 260, 1)]]
    (WORK / "out").mkdir(parents=True, exist_ok=True)
    origins = np.zeros((SP, 5), np.int64)
    origins[:, 1] = np.arange(SP) * SLOT
    np.save(WORK / "origins.npy", origins.reshape(-1).view(np.int32))
    ty = {"origins": f"tensor<{SP * 10}xi32>", "arena": f"tensor<{SP * SLOT}xi8>", "meta": f"tensor<{4 + 9 * 8192}xi32>", "x": f"tensor<{T}x20480xf32>", "mix": f"tensor<{T}x32xf32>",
          "map": f"tensor<{T}xi32>", "cnt": "tensor<4xi32>"}
    body, data, outs = [f'  %t = check.literal value({T}) : index %sp = check.literal value({SP}) : index %on = check.literal value(1) : index',
                        f'  %origins = check.file.read.npy path("origins.npy") : {ty["origins"]}', f"  %arena = check.generate.fill value(0) : {ty['arena']}"], [], []
    for e, spans in enumerate(epochs):
        x, mix = rng.standard_normal((T, 20480)).astype(np.float32), rng.standard_normal((T, 32)).astype(np.float32)
        data.append((x, mix))
        for n, v in (("meta", records(spans, T)), ("x", x), ("mix", mix)):
            np.save(WORK / f"{n}{e}.npy", v)
            body.append(f'  %{n}{e} = check.file.read.npy path("{n}{e}.npy") : {ty[n]}')
        body += [f"  %tm{e} = check.generate.fill value(0) : {ty['meta']}", f"  %map{e} = check.generate.fill value(0) : {ty['map']}", f"  %cnt{e} = check.generate.fill value(0) : {ty['cnt']}",
                 f"  %tx{e} = check.generate.fill value(0.0) : {ty['x']}", f"  %tmix{e} = check.generate.fill value(0.0) : {ty['mix']}",
                 f"  %n{e} = check.literal value({512}) : index",
                 f"  kernel.launch @ds4_tail_plan(%meta{e}, %tm{e}, %map{e}, %cnt{e}, %sp, %t, %origins, %arena, %on) : ({ty['meta']}, {ty['meta']}, {ty['map']}, {ty['cnt']}, index, index, {ty['origins']}, {ty['arena']}, index)",
                 f"  kernel.launch @ds4_tail_stash[%sp](%tm{e}, %meta{e}, %x{e}, %mix{e}, %sp, %t, %origins, %arena) : [index]({ty['meta']}, {ty['meta']}, {ty['x']}, {ty['mix']}, index, index, {ty['origins']}, {ty['arena']})",
                 f"  kernel.launch @ds4_tail_gather[%n{e}](%x{e}, %mix{e}, %tx{e}, %tmix{e}, %map{e}, %meta{e}, %t, %origins, %arena) : [index]({ty['x']}, {ty['mix']}, {ty['x']}, {ty['mix']}, {ty['map']}, {ty['meta']}, index, {ty['origins']}, {ty['arena']})"]
        outs += [(f"tm{e}", "meta"), (f"map{e}", "map"), (f"cnt{e}", "cnt"), (f"tx{e}", "x"), (f"tmix{e}", "mix")]
    body += [f'  check.file.write.npy value(%{n}) path("{n}.npy") mode(always) : {ty[k]}' for n, k in outs]
    (WORK / "tail.loom").write_text(A.TGT + A.KV_OFFSET + G.library() + "check.case public @tail {\n" + "\n".join(body) + "\n  check.return\n}\n")
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "tail.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"], capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        sys.exit(r.stdout[-2000:] + r.stderr[-4000:])
    state = {}
    for e, spans in enumerate(epochs):
        rec, mp, n, gx, gm, state = model(spans, *data[e], state)
        o = {k: np.load(WORK / f"out/{k}{e}.npy") for k in ("tm", "map", "cnt", "tx", "tmix")}
        got = o["tm"][4:4 + 9 * SP].reshape(SP, 9)
        ok = all(got[s, 8] == d and (d and got[s, 0] == 0 or tuple(got[s, [0, 1, 4, 7]]) == r_) for s, (*r_, d) in ((s, (*map(int, x[:4]), x[4]) if not x[4] else x) for s, x in enumerate(rec)) for r_ in [tuple(r_)])
        print(f"epoch {e}: records {ok} rows {o['cnt'][:2].tolist()} want {n} map {(o['map'][:n] == mp).all()} x {np.array_equal(o['tx'][:n], gx)} mix {np.array_equal(o['tmix'][:n], gm)}")


def host():
    import ds4_engram as E
    control = (Path(sys.argv[2]) / "program/control.loom").read_text()
    fn = re.search(r"func\.def @plan_capacity\(.*?\n}\n", control, re.S)[0] + E.gate_tail()
    shapes = [(64, 1), (128, 1), (256, 2), (512, 4), (4096, 1), (16, 4), (256, 8)]
    words = E.DRAFT_HEADER // 4
    state = np.zeros(words, np.int32)
    state[E.SHAPES_AT // 4] = len(shapes)
    for i, s in enumerate(shapes):
        state[E.SHAPES_AT // 4 + 1 + 2 * i:][:2] = s
        state[160 + i] = 70 + i
    rec = lambda n, pos, flags, credit=0: [n, pos, 0, 0, 0, n, flags, credit, 0]
    epochs = [([rec(4096, 0, 0)], 0), ([rec(40, 4096, 1)], 2 | 71 << 8), ([rec(40, 5000, 1)], 0), ([rec(4, 4096, 3, 8)], 0), ([rec(300, 4096, 1)], 0),
              ([rec(40, 4096, 1), rec(60, 10, 1)], 3 | 72 << 8), ([rec(200, 8, 0), rec(4, 9, 3, 8), rec(10, 4096, 1)], 4 | 73 << 8), ([rec(3, 208, 1)], 2 | 71 << 8)]
    store = lambda buf, vals: "".join(f"  %{buf}c{i} = scalar.constant {int(v)} : i32\n  view.store %{buf}c{i}, %{buf}v[{i}] : i32, view<{len(vals)}xi32>\n" for i, v in enumerate(vals) if v or buf != "st")
    alloc = lambda buf, n: (f"  %{buf}b = index.constant {4 * n} : offset %{buf} = buffer.alloca<private> align(8) %{buf}b : buffer\n  buffer.fill %i0, %{buf}[%o0], %{buf}b : i32\n"
                            f"  %{buf}v = buffer.view %{buf}[%o0] : buffer -> view<{n}xi32>\n")
    body = "  %o0 = index.constant 0 : offset %i0 = scalar.constant 0 : i32\n" + alloc("st", words) + store("st", state)
    for e, (plan, _) in enumerate(epochs):
        body += alloc(f"p{e}", 9 * len(plan)) + store(f"p{e}", sum(plan, [])) + f"  %n{e} = index.constant {len(plan)} : index\n  %w{e} = func.call @ds4_tail_shape(%st, %p{e}, %n{e}) : (buffer, buffer, index) -> (i32)\n"
    n = len(epochs)
    put = lambda what: "  %rv = buffer.view %out[%o0] : buffer -> view<" + str(n) + "xi32>\n" + "".join(f"  view.store %{what}{e}, %rv[{e}] : i32, view<{n}xi32>\n" for e in range(n))
    d = WORK / "host"
    d.mkdir(parents=True, exist_ok=True)
    (d / "host.loom").write_text(A.TGT + fn + f"func.def @run(%out: buffer) {{\n{body}{put('w')}  func.return\n}}\n" + f"""kernel.def target(@x3_w32) @want() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%out: buffer) {{
  %o0 = index.constant 0 : offset
{"".join(f"  %k{e} = scalar.constant {w} : i32{chr(10)}" for e, (_, w) in enumerate(epochs))}{put('k')}  kernel.return
}}
check.scenario public @host {{
  check.requires<hal.amdgpu.target> {{target = "gfx11-generic"}}
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %out = check.generate.fill value(-1) : tensor<{n}xi32>
    check.compare<@want, @run>(%out) : (tensor<{n}xi32>) -> () {{
      check.expect.bitwise actual(%out) expected(%out) : tensor<{n}xi32>
    }}
  }}
  check.return
}}
""")
    r = subprocess.run([str(LOOM / "loom-test"), str(d / "host.loom"), "--device=amdgpu"], capture_output=True, text=True, cwd=d)
    print("host", "PASS" if not r.returncode else r.stdout[-3000:] + r.stderr[-3000:])


def warm():
    import gen_ds4_draft as D
    import gen_ds4attn as A
    import gen_ds4kv as kv
    import kv_np as K
    import test_layer as L
    n, dead = int(sys.argv[4]) if len(sys.argv) > 4 else 1536, 40
    live, feats = n - dead, np.random.default_rng(4).standard_normal((128, 15360)).astype(np.float32)
    got = []
    for at_pkg, pkg in enumerate(sys.argv[2:4]):
        pkg = Path(pkg).resolve()
        text = (pkg / "program/llm.loom").read_text()
        prog = L.Program([re.search(r"command\.def public @llm_dflash_warm\(\).*?\n(?=}\n)", text, re.S)[0]], n)
        prog.launches = [c for c in prog.launches if c[0] != "ds4_dsp_learn"]
        k, window, w = "%tmeta" in prog.val, "%tstate" in text, L.Weights(pkg)
        init, _ = L.state(n)
        row, fb = 15360 * 4, (n * 12672 + 255) // 256 * 256
        res = np.zeros(max(n * (12672 + row + G.CARRY_ROW) + G.CARRY_BYTES + 4096, L.residual_bytes(pkg)), np.uint8)
        at = fb + (0 if k else (live - 128) * row)
        res[at:at + 128 * row] = feats.reshape(-1).view(np.uint8)
        if k:
            t = prog.val["%tmeta"][1]
            rec = L.meta_bytes([(128, live - 128, 0)])
            res[t:t + rec.nbytes] = rec.view(np.uint8)
            c = prog.val["%tcnt"][1]
            res[c:c + 8] = np.array([128, 128], np.int32).view(np.uint8)
        init = {"%features": res, "%metadata": init["%metadata"], "%origins": init["%origins"], "%tokens": np.zeros(n, np.int32)}
        if window:
            init["%torigins"] = np.zeros(12, np.int32)
        d = WORK / f"warm{at_pkg}"
        (d / "out").mkdir(parents=True, exist_ok=True)
        posb = 4 if window else 1028
        size = {"%arena": (1 if window else 3) * L.CTX * posb, "%tstate": D.WINDOW_AT + D.WINDOW_BYTES, **prog.size}
        ty, body, run, names = {}, [], [], {}

        def ref(v):
            if not isinstance(v, tuple):
                if v not in names:
                    names[v] = f"%i{v}"
                    body.append(f"  %i{v} = check.literal value({v}) : index")
                return names[v], "index"
            r, off, nb = v
            if r not in ty:
                data = init[r] if r in init else w.get(prog.param[r]) if r in prog.param else None
                ty[r] = data.nbytes if data is not None else size[r]
                if data is None:
                    body.append(f"  {r} = check.generate.fill value(0) : tensor<{ty[r]}xi8>")
                else:
                    np.save(d / f"{r[1:]}.npy", np.ascontiguousarray(data).reshape(-1).view(np.int8))
                    body.append(f'  {r} = check.file.read.npy path("{r[1:]}.npy") : tensor<{ty[r]}xi8>')
            if nb is None or (not off and nb == ty[r]):
                return r, f"tensor<{ty[r]}xi8>"
            if v not in names:
                names[v] = f"%v{len(names)}"
                body.append(f"  {names[v]} = check.tensor.view {r} offset({off}) : tensor<{ty[r]}xi8> -> tensor<{nb}xi8>")
            return names[v], f"tensor<{nb}xi8>"
        for kern, g, args in prog.launches:
            rg, ra = [ref(v) for v in g], [ref(v) for v in args]
            run.append(f"  kernel.launch @{kern}[{', '.join(v for v, _ in rg)}]({', '.join(v for v, _ in ra)}) : [{', '.join(t for _, t in rg)}]({', '.join(t for _, t in ra)})")
        a, t = ref(("%tstate" if window else "%arena", 0, None))
        run.append(f'  check.file.write.npy value({a}) path("arena.npy") mode(always) : {t}')
        (d / "warm.loom").write_text(text[:text.index("command.def public @")] + "check.case public @warm {\n" + "\n".join(body + run) + "\n  check.return\n}\n")
        r = subprocess.run([str(LOOM / "loom-test"), str(d / "warm.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"], capture_output=True, text=True, cwd=d)
        if r.returncode:
            sys.exit(r.stdout[-2000:] + r.stderr[-3000:])
        raw, last = np.load(d / "out/arena.npy").view(np.uint8), np.arange(live - 128, live)
        if window:
            rows = raw[D.WINDOW_AT:][:3 * A.RING * kv.RING_ROW].reshape(3, A.RING, kv.RING_ROW)[:, last % A.RING]
            got.append(np.stack([K.window_values(x) for x in rows]))
        else:
            pages = raw.reshape(3, L.CTX // 16, 16 * posb)[:, :, :16 * 1024].reshape(3, L.CTX, 1024)[:, last]
            got.append(np.ascontiguousarray(pages).view(np.float16).astype(np.float32))
        if window and at_pkg and not quantized:
            got[0] = np.stack([K.window(x)[1] for x in got[0]])
        quantized = window
        for f in d.glob("*.npy"):
            f.unlink()
        print(pkg.name, len(prog.launches), "launches")
    print(f"warm rows: {(got[0] != got[1]).mean():.2e} of the values differ, rel {np.abs(got[0] - got[1]).max() / np.abs(got[0]).max():.2e} norm {np.linalg.norm(got[0]):.3g}")


if __name__ == "__main__":
    {"kernels": kernels, "host": host, "warm": warm}[sys.argv[1]]()
