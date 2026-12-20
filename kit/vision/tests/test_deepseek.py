"""deepseek.py against the official ds-inference code (ref/ds-inference: vision.py, image_processor.py) and Pillow.
usage: test_deepseek.py host | pre | blocks VISION.safetensors [WxH] | tower VISION.safetensors [WxH ...]      (torch, Pillow, numpy)
  host   the size rule, the resize tables and the device header of the control program (loom-test's VM, no GPU) on many sizes and all EXIF orientations
  pre    the resize kernels' pixels, as patches, against image_processor.load_image to the bit
  tower  the whole encoder on the checkpoint's weights, from the picture's bytes to the span's rows, against vision.py in F32; vision.py in BF16 (as the
         official code runs it) against the same reference is the yardstick. The tower amplifies rounding with a heavy tail, so one picture may
         come out worse than the official run; more than twice its error fails
  blocks the test that tells rounding from a wrong kernel: every block, and the aligner, from the device's own input of that block in F32 must differ by
         what BF16 operands and F16 q|k|v rows alone give (within 5%)"""
import io
import json
import math
import os
import struct
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(ROOT / "ref/ds-inference")]
import deepseek as S  # noqa: E402
import image_processor as IP  # noqa: E402
import vision as V  # noqa: E402

BIN = Path(os.environ.get("VENV", Path.home() / "loom/.venv")) / "bin"
WORK = Path(os.environ.get("VISION_TEST_DIR", ROOT / ".local/vision_tests")) / "deepseek"
CONF = json.loads((ROOT / "ref/ds-inference/config.json").read_text())
ARGS = types.SimpleNamespace(**CONF)
SIZES = [(640, 480), (300, 1400), (64, 48), (2048, 2048), (3024, 588), (4000, 700)]   # 3024 x 588: 1,024 rows


def picture(w, h, mode="RGB"):
    """A smooth picture with edges and noise, so both the filter's lobes and its clipping show."""
    rng = np.random.default_rng(w * 7 + h)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.stack([127 + 120 * np.sin(x / 17 + y / 41), 127 + 120 * np.cos(y / 23), (x * 3 + y * 2) % 256], -1)
    a[h // 4:h // 2, w // 4:w // 2] = (250, 20, 60)
    a[:, ::max(1, w // 9)] = 0
    a = np.clip(a + rng.normal(0, 9, a.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(a).convert(mode)


def bicubic(x):
    x = abs(x)
    return (1.5 * x - 2.5) * x * x + 1 if x < 1 else (((x - 5) * x + 8) * x - 4) * -0.5 if x < 2 else 0.0


def axis(n, m):
    scale = n / m
    f = max(scale, 1.0)
    sup = 2.0 * f
    stride = 2 * math.ceil(sup) + 3
    t = np.zeros((m, stride), np.int32)
    for o in range(m):
        c = (o + 0.5) * scale
        lo, hi = max(int(c - sup + 0.5), 0), min(int(c + sup + 0.5), n)
        w = [bicubic((k - c + 0.5) * (1.0 / f)) for k in range(lo, hi)]
        s = sum(w)
        t[o, :2] = lo, hi - lo
        t[o, 2:2 + hi - lo] = [int((-0.5 if v < 0 else 0.5) + v * (1 << 22)) for v in (x / s for x in w)]
    return t


def contain(w, h, tw, th):
    cw, ch = tw, th
    if w / h > tw / th:
        ch = round(h / w * tw)
    elif w / h < tw / th:
        cw = round(w / h * th)
    return cw, ch, round((tw - cw) * 0.5), round((th - ch) * 0.5)


def orient(w, h, o):
    col, row = -1 if o in (2, 3, 7, 8) else 1, -w if o in (3, 4, 6, 7) else w
    base = (w - 1 if col < 0 else 0) + ((h - 1) * w if row < 0 else 0)
    return (base, row, col) if o >= 5 else (base, col, row)


def front(ew, eh, o, channels, pixels, tw, th):
    """Header and tables of the device input, as i32 words."""
    w, h = (eh, ew) if o >= 5 else (ew, eh)
    cw, ch, x, y = contain(w, h, tw, th)
    a, b = axis(w, max(cw, 1)), axis(h, max(ch, 1))
    n = S.HEADER + a.size + b.size
    n4 = -(-n // 4) * 4
    head = [h, cw, ch, x, y, *orient(ew, eh, o), channels, 4 * n4 + pixels, S.HEADER, a.shape[1], S.HEADER + a.size, b.shape[1]]
    out = np.zeros(n4, np.int32)
    out[:len(head)] = head
    out[S.HEADER:n] = np.concatenate([a.reshape(-1), b.reshape(-1)])
    return out


def loom_test(name, text, gpu):
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{name}.loom").write_text(text)
    r = subprocess.run([str(BIN / "loom-test"), f"{name}.loom", *(["--device=amdgpu"] if gpu else []), "--file-output-root=."], cwd=WORK, capture_output=True, text=True)
    try:
        res = json.loads(r.stdout)
    except ValueError:
        sys.exit("\n".join(ln for ln in (r.stderr + r.stdout).splitlines() if not ln.startswith('{"format'))[-4000:])
    if not res.get("samples"):
        sys.exit(f"{name}: no samples\n{r.stderr[-3000:]}\n{json.dumps(res)[:2000]}")
    broken = [x for x in res["samples"] if gpu and not x["passed"]]
    if broken:
        sys.exit(f"{name}: {json.dumps(broken[0])[:3000]}")
    return res["samples"]


def rows_of(w, h):
    nh, nw, bh, bw = IP.plan_image_grid(w, h, ARGS)
    return bw, bh, IP.num_image_tokens(nh, nw)


def host():
    rng = np.random.default_rng(5)
    sizes = SIZES + [(1, 1), (4096, 4096), (4096, 1), (1, 4096), (544, 544), (543, 544), (14, 4096), (4096, 14), (1260, 1344), (1344, 1260), (1302, 1302), (41, 4000), (3, 4096)]
    sizes += [tuple(int(v) for v in rng.integers(1, 4097, 2)) for _ in range(400)] + [tuple(int(v) for v in rng.integers(1, 800, 2)) for _ in range(300)]
    cases = []
    for i, (w, h) in enumerate(sizes):
        want = rows_of(w, h)
        cases.append(f"check.case public @size_{i}_{w}x{h} {{\n  %w = check.literal value({w}) : i32\n  %h = check.literal value({h}) : i32\n"
                     "  %a0, %a1, %a2 = func.call @vision_geometry(%w, %h) : (i32, i32) -> (i32, i32, i32)\n"
                     + "".join(f"  %e{k} = check.literal value({v}) : i32\n  check.expect.equal actual(%a{k}) expected(%e{k}) : i32\n" for k, v in enumerate(want)) + "  check.return\n}\n")
    fronts = [(w, h, 1) for w, h in sizes[:40]] + [(301, 97, o) for o in range(1, 9)]
    words = lambda v: sum((int(x) & 0xFFFFFFFF) << (32 * i) for i, x in enumerate(v))
    for i, (w, h, o) in enumerate(fronts):
        dw, dh = (h, w) if o >= 5 else (w, h)
        tw, th, _ = rows_of(dw, dh)
        ref = front(w, h, o, 3 + i % 2, 96, tw, th)
        acc = 7
        for x in ref.tolist():
            acc = (acc * 1000003 + x) & (2 ** 64 - 1)
        acc = acc - 2 ** 64 if acc >= 2 ** 63 else acc
        rec = [1, w, h, dw, dh, o, 96, 0, 3 + i % 2, 0, 0, 0]
        args = "".join(f"  %r{k} = check.literal value({v}) : i32\n" for k, v in enumerate(rec)) + f"  %tw = check.literal value({tw}) : i32\n  %th = check.literal value({th}) : i32\n"
        cases.append(f"check.case public @front_{i}_{w}x{h}_o{o} {{\n{args}  %a = func.call @digest({', '.join(f'%r{k}' for k in range(12))}, %tw, %th) : ({', '.join(['i32'] * 14)}) -> (i64)\n"
                     f"  %e = check.literal value({acc}) : i64\n  check.expect.equal actual(%a) expected(%e) : i64\n  check.return\n}}\n")
    digest = f"""
func.def @digest({", ".join(f"%r{k}: i32" for k in range(12))}, %tw: i32, %th: i32) -> (i64) {{
  %o0 = index.constant 0 : offset
  %bytes = index.constant 48 : offset
  %rec = buffer.alloca<private> align(16) %bytes : buffer
  %v = buffer.view %rec[%o0] : buffer -> view<12xi32>
{"".join(f"  view.store %r{k}, %v[{k}] : i32, view<12xi32>{chr(10)}" for k in range(12))}  %p = func.call @vision_payload(%rec, %r6, %o0, %tw, %th) : (buffer, i32, offset, i32, i32) -> (buffer)
  %len = buffer.length %p
  %front = index.sub %len, %bytes : offset
  %n0 = index.cast %front : offset to index
  %c4 = index.constant 4 : index
  %n = index.div %n0, %c4 : index
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %pv = buffer.view %p[%o0] : buffer -> view<[%n]xi32>
  %seed = scalar.constant 7 : i64
  %mul = scalar.constant 1000003 : i64
  %h = scf.for %i = [%c0 to %n step %c1](%acc = %seed : i64) -> (i64) {{
    %x = view.load %pv[%i] : view<[%n]xi32> -> i32
    %x64 = scalar.extsi %x : i32 to i64
    %m = scalar.muli %acc, %mul : i64
    %s = scalar.addi %m, %x64 : i64
    scf.yield %s : i64
  }}
  func.return %h : i64
}}
"""
    got = loom_test("host", S.geometry() + S.tables() + digest + "".join(cases), False)
    assert all(s["expectations"]["expectation_count"] or not s["passed"] for s in got), "no expectation was checked"
    bad = [s["case"] for s in got if not s["passed"]]
    print(f"host: {len(got)} cases ({len(sizes)} sizes, {len(fronts)} device headers with tables), {len(bad)} failed {bad[:5]}")
    return not bad


def swept():
    """The size rule's F64 steps (sqrt for Python's ** 0.5) against image_processor for every size up to 4096 x 4096 below the pixel minimum."""
    w, h = (a.reshape(-1) for a in np.meshgrid(np.arange(1, 4097), np.arange(1, 4097)))
    few = w * h < S.MIN_PIXELS
    w, h = w[few], h[few]
    q = S.MIN_PIXELS / (w * h)
    a, b = np.sqrt(q), np.array([v ** 0.5 for v in q.tolist()])
    bad = ((w * a).astype(np.int64) != (w * b).astype(np.int64)) | ((h * a).astype(np.int64) != (h * b).astype(np.int64))
    print(f"sweep: {len(w)} small sizes, {int(bad.sum())} differ")
    return not bad.any()


def wired():
    """encoder_program's command text, interpreted for some sizes (x3k/test_layer.Program): its launches are the plan the tower test runs, its buffers fit
    the plan's and scratch_bytes() covers them."""
    sys.path.insert(0, str(ROOT / "x3k"))
    from test_layer import Program
    text = S.encoder_program({"tensors": {n: 2 * math.prod(v) for n, v in S.names().items()}})
    command = text[text.index("command.def public @vision_encode"):].split("\n")[1:-2]
    ops, ok, most = S.plan()[1], True, 0
    for w, h in SIZES + [(1, 4096), (4096, 1), (4096, 4096), (544, 544)]:
        tw, th, n = rows_of(w, h)
        rows, s = 1 << max(8, (h - 1).bit_length()), S.scalars(th, tw)
        p = Program([], 1)
        p.cfg = {"vision.height": th, "vision.width": tw, "vision.rows": rows}
        p.run(command)
        num = lambda v: s[v] if v in s else int(v)
        name = lambda a: num(a[1]) if a[0] == "S" else "%" + {"final": "output"}.get(a[1], a[1]) if a[0] == "B" else a[1]
        seen = [(k, g, [a if isinstance(a, int) else p.param.get(a[0], a[0]) for a in args]) for k, g, args in p.launches]
        want = [("v_ds_resize_h", [tw, rows], [tw, "%input", "%wide"]), ("v_ds_resize_v", [tw, th], [tw, tw * th, "%input", "%wide", "%pixf"])]
        want += [(k, [num(v) for _, v in g], [name(a) for a in args]) for k, g, args in ops]
        ok &= seen == want and s["N"] == n and p.size["%wide"] == rows * tw * 3 and all(p.size["%" + b] == s[r] * c * z for b, (r, c, z) in S.BUFFERS.items())
        most = max(most, sum(p.size.values()))
    print(f"wiring: the command program launches the plan: {ok}; largest scratch {most / 1e6:.0f} MB, forecast {S.scratch_bytes() / 1e6:.0f} MB")
    return ok and most <= S.scratch_bytes()


def packed(img, channels=3):
    """(device input bytes, processed w, h, source rows) of a picture."""
    px = np.asarray(img.convert("RGB" if channels == 3 else "RGBA"))
    tw, th, n = rows_of(*img.size)
    head = front(img.width, img.height, 1, channels, 0, tw, th)
    raw = px.tobytes()
    return np.frombuffer(head.tobytes() + raw + b"\0" * (-len(raw) % 16), np.int8), tw, th, 1 << max(8, (img.height - 1).bit_length()), n


class Case:
    def __init__(self, name):
        self.name, self.lines, self.n = name, [], 0

    def arr(self, a):
        self.n += 1
        dt = {"int8": "i8", "float32": "f32", "int32": "i32"}[str(a.dtype)]
        np.save(WORK / f"{self.name}_{self.n}.npy", a)
        ty = f"tensor<{a.size}x{dt}>"
        self.lines.append(f'  %a{self.n} = check.file.read.npy path("{self.name}_{self.n}.npy") : {ty}')
        return f"%a{self.n}", ty

    def out(self, n, dt):
        self.n += 1
        self.lines.append(f"  %o{self.n} = check.generate.fill value({'0' if dt == 'i8' else '0.0'}) : tensor<{n}x{dt}>")
        return f"%o{self.n}", f"tensor<{n}x{dt}>"

    def idx(self, v):
        self.n += 1
        self.lines.append(f"  %l{self.n} = check.literal value({v}) : index")
        return f"%l{self.n}", "index"

    def launch(self, kern, grid, args):
        names, types_ = (lambda a: ", ".join(x[0] for x in a)), (lambda a: ", ".join(x[1] for x in a))
        self.lines.append(f"  kernel.launch @{kern}[{names(grid)}]({names(args)}) : [{types_(grid)}]({types_(args)})")

    def save(self, buf, name):
        self.lines.append(f'  check.file.write.npy value({buf[0]}) path("{name}.npy") mode(always) : {buf[1]}')

    def text(self):
        return f"check.case public @{self.name} {{\n" + "\n".join(self.lines) + "\n  check.return\n}\n"


def resize(c, data, tw, th, rows):
    w, n, hh, hr = c.idx(tw), c.idx(tw * th), c.idx(th), c.idx(rows)
    inp, wide, pixf = c.arr(data), c.out(rows * tw * 3, "i8"), c.out(tw * th * 3, "f32")
    c.launch("v_ds_resize_h", [w, hr], [w, inp, wide])
    c.launch("v_ds_resize_v", [w, hh], [w, n, inp, wide, pixf])
    return pixf


def encoded(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return {"data": b.getvalue()}


def pre():
    WORK.mkdir(parents=True, exist_ok=True)
    cases, want = [], {}
    for i, (w, h) in enumerate(SIZES + [(544, 544), (1, 700), (1302, 1302), (257, 4096)]):
        img = picture(w, h, "RGBA" if i % 2 else "RGB")
        data, tw, th, rows, _ = packed(img, 4 if i % 2 else 3)
        c = Case(f"pre{i}")
        c.save(resize(c, data, tw, th, rows), f"pre{i}_got")
        cases.append(c.text())
        want[i] = (w, h, tw, th, IP.load_image(encoded(img), ARGS))
    loom_test("pre", "".join(s for _, s in (S.resize_h(), S.resize_v())) + "".join(cases), True)
    ok = True
    for i, (w, h, tw, th, (patches, vh, vw, lh, lw)) in want.items():
        got = np.load(WORK / f"pre{i}_got.npy").reshape(vh, S.P, vw, S.P, 3).transpose(0, 2, 4, 1, 3).reshape(vh * vw, 3, S.P, S.P)
        same = (vh * S.P, vw * S.P) == (th, tw) and np.array_equal(got, patches.float().numpy())
        ok &= same
        print(f"pre: {w}x{h} -> {tw}x{th}, {vh}x{vw} patches, {lh}x{lw} cells: {'equal to the bit' if same else 'DIFFERS, max ' + str(np.abs(got - patches.float().numpy()).max())}")
    for o in range(1, 9):
        img = picture(31, 17)
        ex = Image.Exif()
        ex[0x0112] = o
        b = io.BytesIO()
        img.save(b, "PNG", exif=ex)
        turned = np.asarray(ImageOps.exif_transpose(Image.open(b)))
        base, sx, sy = orient(31, 17, o)
        y, x = np.mgrid[0:turned.shape[0], 0:turned.shape[1]]
        ok &= np.array_equal(np.asarray(img).reshape(-1, 3)[base + x * sx + y * sy], turned)
    print("pre: EXIF orientations 1 .. 8 as ImageOps.exif_transpose:", ok)
    return ok


def stage(raw, kernels, ops, data, tw, th, rows, name, width):
    """Buffer `name` after ops: one loom-test run (its files are written after the last launch, so a run shows one state)."""
    s, c = S.scalars(th, tw), Case("stage")
    bufs, wts = {"pixf": resize(c, data, tw, th, rows), "final": c.out(s["N"] * S.OUT, "f32")}, {}
    for n, (r, w, size) in S.BUFFERS.items():
        bufs[n] = c.out(s[r] * w, "f32" if size == 4 else "f16")

    def arg(a):
        kind, v = a
        if kind == "B":
            return bufs[v]
        if kind == "W":
            if v not in wts:
                wts[v] = c.arr(raw[v])
            return wts[v]
        return c.idx(s[v] if v in s else int(v))
    for kern, grid, args in ops:
        c.launch(kern, [arg(g) for g in grid], [arg(a) for a in args])
    c.save(bufs[name], "stage_got")
    loom_test("stage", "\n".join([*kernels.values(), S.resize_h()[1], S.resize_v()[1]]) + c.text(), True)
    got = np.load(WORK / "stage_got.npy")
    for p in WORK.glob("stage_*.npy"):
        p.unlink()
    return torch.from_numpy(got).view(-1, width)


def weights(path):
    from safetensors import safe_open
    conf = S.config(path)
    with safe_open(path, "pt") as f:
        t = {n: f.get_tensor(n) for n in conf["tensors"]}
    return conf, t, {n: v.view(torch.int8).numpy().reshape(-1) for n, v in t.items()}


def blocks(path, size):
    F = torch.nn.functional
    conf, t, raw = weights(path)
    t = {n: v.float() for n, v in t.items()}
    exact, b16, f16 = (lambda x: x), (lambda x: x.bfloat16().float()), (lambda x: x.half().float())
    data, tw, th, rows, _ = packed(picture(*size))
    kernels, ops = S.plan()
    s = S.scalars(th, tw)
    cos, sin = V.get_vision_cos_sin(s["gh"], s["gw"], 32, S.THETA)
    run = lambda n: stage(raw, kernels, ops[:n], data, tw, th, rows, "h", S.E)[:s["T"]]
    norm_ = lambda x, w: x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w
    turn = lambda z: torch.cat([z[..., :32] * cos - z[..., 32:] * sin, z[..., 32:] * cos + z[..., :32] * sin], -1)

    def block(i, x, a, f):
        p = f"vision.blocks.{i}."
        q = F.linear(a(norm_(x, t[p + "norm1.weight"])), t[p + "attn.wqkv.weight"], t[p + "attn.wqkv.bias"])
        q[:, :S.E] *= S.D ** -0.5
        q = f(q).view(-1, 3, S.NH, S.D)
        qq, k, v = f(turn(q[:, 0])).transpose(0, 1), f(turn(q[:, 1])).transpose(0, 1), q[:, 2].transpose(0, 1)
        o = (torch.softmax(qq @ k.transpose(1, 2), -1) @ v).transpose(0, 1).flatten(1)
        x = x + F.linear(a(o), t[p + "attn.wo.weight"], t[p + "attn.wo.bias"])
        g = a(F.linear(a(norm_(x, t[p + "norm2.weight"])), t[p + "mlp.w1.weight"]))
        return x + F.linear(a(F.silu(g[:, :S.FF]) * g[:, S.FF:]), t[p + "mlp.w2.weight"])

    def align(x, a):
        x = a(norm_(x, t["vision.norm.weight"])).view(s["gh"], s["gw"], -1).permute(2, 0, 1)
        x = F.unfold(F.pad(x, (0, -s["gw"] % 3, 0, -s["gh"] % 3))[None], 3, stride=3)[0].T
        return F.linear(a(F.gelu(F.linear(x, t["aligner.w1.weight"], t["aligner.w1.bias"]))), t["aligner.w2.weight"], t["aligner.w2.bias"])
    per, worst = (len(ops) - 6) // S.LAYERS, 0.0
    assert 1 + per * S.LAYERS + 5 == len(ops)
    prev = run(1)
    for i in range(S.LAYERS):
        cur, ref = run(1 + per * (i + 1)), block(i, prev, exact, exact)
        err = lambda y: float((y - ref).norm() / (ref - prev).norm())
        mine, rounding = err(cur), err(block(i, prev, b16, f16))
        worst = max(worst, mine / rounding)
        print(f"block {i}: {mine:.5f}, rounding alone {rounding:.5f}", flush=True)
        prev = cur
    ref = align(prev, exact)
    out = stage(raw, kernels, ops[:-1], data, tw, th, rows, "out", S.OUT)[:s["M"]]
    mine, rounding = (float((y - ref).norm() / ref.norm()) for y in (out, align(prev, b16)))
    worst = max(worst, mine / rounding)
    print(f"aligner: {mine:.5f}, rounding alone {rounding:.5f}; largest ratio {worst:.3f}")
    return worst < 1.05


def tower(path, sizes):
    conf, t, raw = weights(path)
    vit, ali = V.ViT(ARGS), V.Aligner(ARGS)
    vit.load_state_dict({n[7:]: v for n, v in t.items() if n.startswith("vision.")})
    ali.load_state_dict({n[8:]: v for n, v in t.items() if n.startswith("aligner.")})
    ends = [t[n].float() for n in ("image_start", "image_newline", "image_end")]
    (kernels, ops), ok = S.plan(), True
    for w, h in sizes:
        img = picture(w, h)
        data, tw, th, rows, n = packed(img)
        got = stage(raw, kernels, ops, data, tw, th, rows, "final", S.OUT)
        patches, vh, vw, lh, lw = IP.load_image(encoded(img), ARGS)
        kinds = IP.image_token_types(lh, lw)
        dev = "cuda" if torch.cuda.is_available() and os.environ.get("REF_GPU") == "1" else "cpu"

        def official(dt):
            with torch.inference_mode():
                a, b = vit.to(dev, dt), ali.to(dev, dt)
                r = b(a(patches.to(dev, dt), vh, vw), vh, vw).float().cpu()
            out = torch.empty(len(kinds), S.OUT)
            for k, e in zip((IP.IMAGE_START, IP.IMAGE_NEW_LINE, IP.IMAGE_END), ends):
                out[kinds == k] = e
            out[kinds == IP.IMAGE] = r
            return out

        def compare(x):
            cos = torch.cosine_similarity(x, ref, dim=-1)
            return (f"cosine min {cos.min():.7f} mean {cos.mean():.7f}, relative error (a row's 2-norm) max {((x - ref).norm(dim=-1) / ref.norm(dim=-1)).max():.5f}, "
                    f"(all) {(x - ref).norm() / ref.norm():.5f}"), float((x - ref).norm() / ref.norm())
        ref = official(torch.float32)
        (mine, err), (theirs, limit) = compare(got), compare(official(torch.bfloat16))
        ok &= len(kinds) == n and err <= 2 * limit
        print(f"tower: {w}x{h} -> {tw}x{th}, {vh * vw} patches, {n} rows\n  loom vs vision.py F32: {mine}\n  vision.py BF16 vs F32: {theirs}", flush=True)
    return ok


if __name__ == "__main__":
    what = sys.argv[1]
    picked = [tuple(map(int, a.split("x"))) for a in sys.argv[3:]]
    ok = {"host": lambda: swept() & wired() & host(), "pre": pre, "blocks": lambda: blocks(sys.argv[2], (picked or SIZES)[0]),
          "tower": lambda: tower(sys.argv[2], picked or SIZES[:5])}[what]()
    print(what, "PASS" if ok else "FAIL")
    sys.exit(not ok)
