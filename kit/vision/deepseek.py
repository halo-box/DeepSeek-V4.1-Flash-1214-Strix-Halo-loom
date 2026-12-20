"""DeepSeek-V4.1 image input ("deepseek_v41"): the ViT (32 layers, 2-D RoPE, full attention), the 3 x 3 aligner and the image span of the
official ds-inference/{vision,image_processor}.py, for a checkpoint whose vision.* / aligner.* / image_* tensors are BF16 safetensors.

  config(path)         cfg["vision"] from the file's header (ds4/make_cfg.py)
  plan(c)              the encoder as launches on BF16 activations (gen_vbf16): no row-scale pass, no converted copies of the weights
  encoder_program(c)   vision_encode(weights, input, output), config @vision.height / width (processed pixels) and @vision.rows (source rows)
  write(pkg, card, c)  the component programs and the card entries
  patch_control(...)   size rule, image markers in the chat format, prompt expansion; media_epoch(): the epoch's input packet

Image span: [start] + (h times: w aligner rows + [newline]) + [end]; the projector returns all of them, so every position of the span is
one feature row. Preprocessing is Pillow's (ImageOps.pad, bicubic, 8-bit passes): the batch callback computes the coefficient tables in
F64 as Pillow does, the device applies them in integers, so the pixels are Pillow's to the bit. EXIF orientation is applied (the
official loader ignores it).

Device input (text_image_prepare_batch_v1): HEADER i32 words, the two coefficient tables (per output pixel: first source pixel, count, then
the weights times 2^22), then the host's packet.
Epoch packet: the token ids stay i32 [t]; an image row is -(feature byte offset / 16) (the host's offsets are 16-byte aligned and never 0), so
programs that read ids need no second layout."""
import json
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_chat_vision as GCV   # noqa: E402
import gen_component as GC      # noqa: E402
import gen_vbf16 as B           # noqa: E402
import gen_vision as G          # noqa: E402

FAMILY = "deepseek_v41"
IMAGE_TOKEN = 129264
E, NH, D, FF, LAYERS, OUT, P, R, EPS, THETA = 1024, 16, 64, 2816, 32, 5120, 14, 3, 1e-6, 10000.0
MAX_TOKENS, MIN_PIXELS = 1024, 544 * 544
CELL, K = P * R, E * R * R
MAX_SIDE, MAX_IMAGES = 4096, 4
MAX_PATCHES = (MAX_TOKENS - 3) * R * R
HEADER = 16
TABLE_ROOM = 4 << 20
BIG = 268435456
MARGIN = 1 << 30   # forecast: slab rounding and loading beside the weights, scratch and packet
W_ = lambda n: ("W", n)
B_ = lambda n: ("B", n)
S_ = lambda n: ("S", n)


def names():
    t = {"vision.patch_embed.proj.weight": [E, 3 * P * P], "vision.patch_embed.proj.bias": [E], "vision.norm.weight": [E], "aligner.w1.weight": [OUT, K],
         "aligner.w1.bias": [OUT], "aligner.w2.weight": [OUT, OUT], "aligner.w2.bias": [OUT], "image_start": [OUT], "image_newline": [OUT], "image_end": [OUT]}
    for i in range(LAYERS):
        b = f"vision.blocks.{i}."
        t |= {b + "norm1.weight": [E], b + "attn.wqkv.weight": [3 * E, E], b + "attn.wqkv.bias": [3 * E], b + "attn.wo.weight": [E, E], b + "attn.wo.bias": [E],
              b + "norm2.weight": [E], b + "mlp.w1.weight": [2 * FF, E], b + "mlp.w2.weight": [E, FF]}
    return t


def config(path):
    with open(path, "rb") as f:
        head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    bad = [n for n, s in names().items() if head.get(n, {}).get("dtype") != "BF16" or head[n]["shape"] != s]
    if bad:
        raise SystemExit(f"vision: {path}: {len(bad)} tensors are missing or differ from the official tower, first {bad[0]}")
    return {"family": FAMILY, "source": "safetensors", "file": os.path.basename(path), "image_token": IMAGE_TOKEN, "tensors": {n: 2 * math.prod(s) for n, s in names().items()}}


# ---- kernels ----

def _swap(src, pairs):
    for a, b, n in pairs:
        assert src.count(a) == n, (src.count(a), a)
        src = src.replace(a, b)
    return src


def norm():
    """RMSNorm of f32 rows into BF16 rows, BF16 weight."""
    old, src = G.norm(E, "rmsw", EPS)
    name = f"v_ds_norm_{E}"
    g = E // 32
    return name, _swap(src.replace(old, name), [
        (f"    %w_view = buffer.view %w[%zero] : buffer -> view<{g}x32xf32>\n    %wv = vector.load %w_view[%bl, %c0] : view<{g}x32xf32> -> vector<32xf32>\n",
         f"    %w_view = buffer.view %w[%zero] : buffer -> view<{g}x32xbf16>\n    %wh = vector.load %w_view[%bl, %c0] : view<{g}x32xbf16> -> vector<32xbf16>\n"
         "    %wv = vector.extf %wh : vector<32xbf16> to vector<32xf32>\n", 1),
        (f"    %y_view = buffer.view %y[%zero] : buffer -> view<[%rows]x{g}x32xf32>\n    vector.store %r, %y_view[%row, %bl, %c0] : vector<32xf32>, view<[%rows]x{g}x32xf32>",
         f"    %y_view = buffer.view %y[%zero] : buffer -> view<[%rows]x{g}x32xbf16>\n    %rh = vector.fptrunc %r : vector<32xf32> to vector<32xbf16>\n"
         f"    vector.store %rh, %y_view[%row, %bl, %c0] : vector<32xbf16>, view<[%rows]x{g}x32xbf16>", 1)])


def patch_embed():
    old, src = G.patch_embed(P, E, "bf16", "raster", bias=True)
    name = f"v_ds_patch_{P}_{E}"
    return name, _swap(src.replace(old, name), [
        (f"    %bview = buffer.view %b[%zero] : buffer -> view<{E}xf32>\n    %bb = view.load %bview[%be] : view<{E}xf32> -> f32\n",
         f"    %bview = buffer.view %b[%zero] : buffer -> view<{E}xbf16>\n    %bh = view.load %bview[%be] : view<{E}xbf16> -> bf16\n    %bb = scalar.extf %bh : bf16 to f32\n", 1)])


def rope(off):
    """gen_vision.rope ("qwen_vision": rows turn the first quarter pairs, columns the second) on the f16 q|k|v rows."""
    old, src = G.rope("qwen_vision", D, NH, 3 * E, off, "raster")
    name = f"v_ds_rope_o{off}"
    s = 3 * E
    return name, _swap(src.replace(old, name), [
        (f"    %a = view.load %xv[%t, %clo] : view<[%tokens]x{s}xf32> -> f32\n    %b = view.load %xv[%t, %chi] : view<[%tokens]x{s}xf32> -> f32\n",
         f"    %ah = view.load %xv[%t, %clo] : view<[%tokens]x{s}xf16> -> f16\n    %bh = view.load %xv[%t, %chi] : view<[%tokens]x{s}xf16> -> f16\n"
         "    %a = scalar.extf %ah : f16 to f32\n    %b = scalar.extf %bh : f16 to f32\n", 1),
        (f"    view.store %ra, %xv[%t, %clo] : f32, view<[%tokens]x{s}xf32>\n    view.store %rb, %xv[%t, %chi] : f32, view<[%tokens]x{s}xf32>\n",
         f"    %rah = scalar.fptrunc %ra : f32 to f16\n    %rbh = scalar.fptrunc %rb : f32 to f16\n"
         f"    view.store %rah, %xv[%t, %clo] : f16, view<[%tokens]x{s}xf16>\n    view.store %rbh, %xv[%t, %chi] : f16, view<[%tokens]x{s}xf16>\n", 1),
        (f"view<[%tokens]x{s}xf32>", f"view<[%tokens]x{s}xf16>", 1)])


def _kernel(name, grid, size, args, body):
    """grid: (config arguments, 3 workgroup counts with their setup lines)."""
    decl, setup, groups = grid
    return name, f"""kernel.def export("{name}") @{name}({decl}) {{
  %c1 = index.constant 1 : index
  %csize = index.constant {size} : index
{setup}  kernel.launch.config workgroups({groups}) workgroup_size(%csize, %c1, %c1) : index
}} launch({", ".join(f"%{a}{'_arg' if t == 'index' else ''}: {t}" for a, t in args)}) {{
{"".join(f"  %{a} = index.assume %{a}_arg [range(%{a}_arg, 1, {BIG if a == 'n' else 65536})] : index{chr(10)}" for a, t in args if t == "index")}  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %csize = index.constant {size} : index
  %zf = scalar.constant 0.0 : f32
  %i0 = scalar.constant 0 : i32
  %lid = kernel.workitem.id<x> : index
  %li = index.assume %lid [range(%lid, 0, {size - 1})] : index
{body}  kernel.return
}}
"""


FLAT = ("%a: index, %b: index", "  %n = index.mul %a, %b : index\n  %c255 = index.constant 255 : index\n  %n_up = index.add %n, %c255 : index\n"
        "  %groups = index.div %n_up, %csize : index\n", "%groups, %c1, %c1")
def _head(words):
    return (f"  %hv = buffer.view %input[%zero] : buffer -> view<{HEADER}xi32>\n"
            + "".join(f"  %{n}32 = view.load %hv[{w}] : view<{HEADER}xi32> -> i32\n" for n, w in words.items()))


def _sum(at, fetch):
    """The weighted sums %q0 .. %q2 (i32, 0 .. 255) of one output pixel: %cell = its table record, fetch = lines giving the byte %e0 of source pixel %s32."""
    return f"""    %cell_b = index.mul {at}, %stride : index
    %cell0 = index.add %table, %cell_b : index
    %cell = index.assume %cell0 [range(%cell0, 0, {BIG - 4096})] : index
    %first32 = view.load %words[%cell] : view<{BIG}xi32> -> i32
    %cell1 = index.add %cell, %c1 : index
    %count32 = view.load %words[%cell1] : view<{BIG}xi32> -> i32
    %count_b = scalar.assume %count32 [range(%count32, 0, 65536)] : i32
    %count = index.cast %count_b : i32 to index
    %c2 = index.constant 2 : index
    %w0 = index.add %cell, %c2 : index
    %half = scalar.constant 2097152 : i32
    %a0, %a1, %a2 = scf.for %k = [%c0 to %count step %c1](%s0 = %half : i32, %s1 = %half : i32, %s2 = %half : i32) -> (i32, i32, i32) {{
      %wa = index.add %w0, %k : index
      %wat = index.assume %wa [lt(%wa, %big)] : index
      %w = view.load %words[%wat] : view<{BIG}xi32> -> i32
      %k32 = index.cast %k : index to i32
      %s32 = scalar.addi %first32, %k32 : i32
{fetch}
""" + "".join(f"""      %e{c}_c = index.constant {c} : index
      %e{c}_a = index.add %e, %e{c}_c : index
      %e{c} = index.assume %e{c}_a [lt(%e{c}_a, %big)] : index
      %p{c}_b = view.load %src[%e{c}] : view<{BIG}xi8> -> i8
      %p{c} = scalar.extui %p{c}_b : i8 to i32
      %m{c} = scalar.muli %p{c}, %w : i32
      %n{c} = scalar.addi %s{c}, %m{c} : i32
""" for c in range(3)) + """      scf.yield %n0, %n1, %n2 : i32, i32, i32
    }
    %sh = scalar.constant 22 : i32
    %i255 = scalar.constant 255 : i32
""" + "".join(f"""    %r{c}a = scalar.shrsi %a{c}, %sh : i32
    %r{c}b = scalar.maxsi %r{c}a, %i0 : i32
    %q{c} = scalar.minsi %r{c}b, %i255 : i32
""" for c in range(3))


def _index(*names):
    return "".join(f"  %{n}_b = scalar.assume %{n}32 [range(%{n}32, 0, {BIG - 1})] : i32\n  %{n} = index.cast %{n}_b : i32 to index\n" for n in names)


FLAT_ID = f"""  %gid = kernel.workgroup.id<x> : index
  %i = index.madd %gid, %csize, %li : index
  %big = index.constant {BIG} : index
  %words = buffer.view %input[%zero] : buffer -> view<{BIG}xi32>
"""


def resize_h():
    """Pillow's horizontal pass: wide[y][x] (u8, rows of img_w pixels) for the content's columns, source pixels in display order."""
    body = FLAT_ID + _head(dict(high=0, cols=1, base=5, sx=6, sy=7, chan=8, pix=9, table=10, stride=11)) + _index("high", "cols", "table", "stride", "pix", "chan") + f"""  %y = index.div %i, %img_w : index
  %x = index.rem %i, %img_w : index
  %in_y = index.cmp ult, %y, %high : index
  %in_x = index.cmp ult, %x, %cols : index
  %live = scalar.andi %in_y, %in_x : i1
  %src = buffer.view %input[%pix_at] : buffer -> view<{BIG}xi8>
  scf.if %live {{
    %y32 = index.cast %y : index to i32
    %yo = scalar.muli %y32, %sy32 : i32
    %row32 = scalar.addi %base32, %yo : i32
""" + _sum("%x", f"""      %so = scalar.muli %s32, %sx32 : i32
      %pi32 = scalar.addi %row32, %so : i32
      %pb32 = scalar.muli %pi32, %chan32 : i32
      %pb = scalar.assume %pb32 [range(%pb32, 0, {BIG - 4})] : i32
      %e = index.cast %pb : i32 to index""") + f"""    %dst = buffer.view %wide[%zero] : buffer -> view<{BIG}xi8>
    %c3 = index.constant 3 : index
    %d = index.mul %i, %c3 : index
""" + "".join(f"""    %d{c}_c = index.constant {c} : index
    %d{c}_a = index.add %d, %d{c}_c : index
    %d{c} = index.assume %d{c}_a [lt(%d{c}_a, %big)] : index
    %o{c} = scalar.trunci %q{c} : i32 to i8
    view.store %o{c}, %dst[%d{c}] : i8, view<{BIG}xi8>
""" for c in range(3)) + "  }\n"
    body = body.replace("  %src = buffer.view", "  %pix_at = index.cast %pix : index to offset\n  %src = buffer.view")
    return _kernel("v_ds_resize_h", FLAT, 256, (("img_w", "index"), ("input", "buffer"), ("wide", "buffer")), body)


def resize_v():
    """Pillow's vertical pass, the grey border and the normalization: pixf[Y][X][c] = bf16(u8 / 127.5 - 1) as f32."""
    body = FLAT_ID + _head(dict(cols=1, high=2, px=3, py=4, table=12, stride=13)) + _index("table", "stride") + f"""  %live = index.cmp ult, %i, %n : index
  scf.if %live {{
  %by = index.div %i, %img_w : index
  %bx = index.rem %i, %img_w : index
  %by32 = index.cast %by : index to i32
  %bx32 = index.cast %bx : index to i32
  %y32 = scalar.subi %by32, %py32 : i32
  %x32 = scalar.subi %bx32, %px32 : i32
  %y_lo = scalar.cmpi sge, %y32, %i0 : i32
  %y_hi = scalar.cmpi slt, %y32, %high32 : i32
  %x_lo = scalar.cmpi sge, %x32, %i0 : i32
  %x_hi = scalar.cmpi slt, %x32, %cols32 : i32
  %in_y = scalar.andi %y_lo, %y_hi : i1
  %in_x = scalar.andi %x_lo, %x_hi : i1
  %in = scalar.andi %in_y, %in_x : i1
  %v0, %v1, %v2 = scf.if %in -> (i32, i32, i32) {{
    %src = buffer.view %wide[%zero] : buffer -> view<{BIG}xi8>
    %yb = scalar.assume %y32 [range(%y32, 0, 65535)] : i32
    %xb = scalar.assume %x32 [range(%x32, 0, 65535)] : i32
    %y = index.cast %yb : i32 to index
    %x = index.cast %xb : i32 to index
    %c3 = index.constant 3 : index
""" + _sum("%y", """      %sb = scalar.assume %s32 [range(%s32, 0, 65535)] : i32
      %s = index.cast %sb : i32 to index
      %p = index.madd %s, %img_w, %x : index
      %e = index.mul %p, %c3 : index""") + f"""    scf.yield %q0, %q1, %q2 : i32, i32, i32
  }} else {{
    %grey = scalar.constant 127 : i32
    scf.yield %grey, %grey, %grey : i32, i32, i32
  }}
  %f255 = scalar.constant 255.0 : f32
  %fh = scalar.constant 0.5 : f32
  %dst = buffer.view %pixf[%zero] : buffer -> view<{BIG}xf32>
  %c3o = index.constant 3 : index
  %d = index.mul %i, %c3o : index
""" + "".join(f"""  %d{c}_c = index.constant {c} : index
  %d{c}_a = index.add %d, %d{c}_c : index
  %d{c} = index.assume %d{c}_a [lt(%d{c}_a, %big)] : index
  %f{c}a = scalar.uitofp %v{c} : i32 to f32
  %f{c}b = scalar.divf %f{c}a, %f255 : f32
  %f{c}c = scalar.subf %f{c}b, %fh : f32
  %f{c}d = scalar.divf %f{c}c, %fh : f32
  %f{c}e = scalar.fptrunc %f{c}d : f32 to bf16
  %f{c} = scalar.extf %f{c}e : bf16 to f32
  view.store %f{c}, %dst[%d{c}] : f32, view<{BIG}xf32>
""" for c in range(3)) + "  }\n"
    return _kernel("v_ds_resize_v", FLAT, 256, (("img_w", "index"), ("n", "index"), ("input", "buffer"), ("wide", "buffer"), ("pixf", "buffer")), body)


ROWS = ("%rows: index", "", "%rows, %c1, %c1")


def _rows_id(n="%rows"):
    return f"  %rid = kernel.workgroup.id<x> : index\n  %row = index.assume %rid [lt(%rid, {n})] : index\n"


def glu():
    """f[t] (BF16, 2816) = silu(gate) * up of the fused BF16 rows [gate | up]."""
    body = _rows_id() + f"""  %xv = buffer.view %x[%zero] : buffer -> view<[%rows]x{2 * FF}xbf16>
  %yv = buffer.view %y[%zero] : buffer -> view<[%rows]x{FF}xbf16>
  %c8 = index.constant 8 : index
  %cff = index.constant {FF} : index
  %cq = index.constant {FF // 8} : index
  scf.for %q = [%li to %cq step %csize] {{
    %g0 = index.mul %q, %c8 : index
    %g = index.assume %g0 [range(%g0, 0, {FF - 8})] : index
    %u = index.add %g, %cff : index
    %gh = vector.load %xv[%row, %g] : view<[%rows]x{2 * FF}xbf16> -> vector<8xbf16>
    %uh = vector.load %xv[%row, %u] : view<[%rows]x{2 * FF}xbf16> -> vector<8xbf16>
    %gf = vector.extf %gh : vector<8xbf16> to vector<8xf32>
    %uf = vector.extf %uh : vector<8xbf16> to vector<8xf32>
    %sg = vector.logisticf<afn> %gf : vector<8xf32>
    %s = vector.mulf %gf, %sg : vector<8xf32>
    %r = vector.mulf %s, %uf : vector<8xf32>
    %rh = vector.fptrunc %r : vector<8xf32> to vector<8xbf16>
    vector.store %rh, %yv[%row, %g] : vector<8xbf16>, view<[%rows]x{FF}xbf16>
  }}
"""
    return _kernel("v_ds_glu", ROWS, 256, (("rows", "index"), ("x", "buffer"), ("y", "buffer")), body)


def unfold():
    """F.unfold of the padded patch grid: y[m] (BF16, 9216) = x[patch (dy, dx) of cell m][c] at c * 9 + dy * 3 + dx, 0 past the grid."""
    body = _rows_id() + f"""  %tokens = index.mul %gh, %gw : index
  %xv = buffer.view %x[%zero] : buffer -> view<[%tokens]x{E}xbf16>
  %yv = buffer.view %y[%zero] : buffer -> view<[%rows]x{K}xbf16>
  %c3 = index.constant {R} : index
  %c9 = index.constant {R * R} : index
  %ck = index.constant {K} : index
  %zh = scalar.constant 0.0 : bf16
  %cy = index.div %row, %mw : index
  %cx = index.rem %row, %mw : index
  scf.for %e = [%li to %ck step %csize] {{
    %eb = index.assume %e [range(%e, 0, {K - 1})] : index
    %c = index.div %eb, %c9 : index
    %s = index.rem %eb, %c9 : index
    %dy = index.div %s, %c3 : index
    %dx = index.rem %s, %c3 : index
    %py = index.madd %cy, %c3, %dy : index
    %px = index.madd %cx, %c3, %dx : index
    %in_y = index.cmp ult, %py, %gh : index
    %in_x = index.cmp ult, %px, %gw : index
    %in = scalar.andi %in_y, %in_x : i1
    %v = scf.if %in -> (bf16) {{
      %t0 = index.madd %py, %gw, %px : index
      %t = index.assume %t0 [lt(%t0, %tokens)] : index
      %a = view.load %xv[%t, %c] : view<[%tokens]x{E}xbf16> -> bf16
      scf.yield %a : bf16
    }} else {{
      scf.yield %zh : bf16
    }}
    view.store %v, %yv[%row, %eb] : bf16, view<[%rows]x{K}xbf16>
  }}
"""
    return _kernel("v_ds_unfold", ROWS, 256, (("rows", "index"), ("gh", "index"), ("gw", "index"), ("mw", "index"), ("x", "buffer"), ("y", "buffer")), body)


def assemble():
    """The image span's rows: start, the aligner rows with a newline row after each grid row, end (the delimiters from BF16)."""
    V = f"view<{OUT}xbf16>"
    pick = lambda n: f"""      %{n}v = buffer.view %{n}[%zero] : buffer -> {V}
      %{n}h = vector.load %{n}v[%e] : {V} -> vector<8xbf16>
      %{n}f = vector.extf %{n}h : vector<8xbf16> to vector<8xf32>
      scf.yield %{n}f : vector<8xf32>
"""
    body = _rows_id() + f"""  %m = index.mul %mh, %mw : index
  %xv = buffer.view %x[%zero] : buffer -> view<[%m]x{OUT}xf32>
  %yv = buffer.view %y[%zero] : buffer -> view<[%rows]x{OUT}xf32>
  %mw1 = index.add %mw, %c1 : index
  %last = index.sub %rows, %c1 : index
  %is_start = index.cmp eq, %row, %c0 : index
  %is_end = index.cmp eq, %row, %last : index
  %row1 = index.max %row, %c1 : index
  %q = index.sub %row1, %c1 : index
  %gy = index.div %q, %mw1 : index
  %gx = index.rem %q, %mw1 : index
  %is_nl = index.cmp eq, %gx, %mw : index
  %mlast = index.sub %m, %c1 : index
  %cell0 = index.madd %gy, %mw, %gx : index
  %cell1 = index.min %cell0, %mlast : index
  %cell = index.assume %cell1 [lt(%cell1, %m)] : index
  %c8 = index.constant 8 : index
  %cq = index.constant {OUT // 8} : index
  scf.for %w = [%li to %cq step %csize] {{
    %e0 = index.mul %w, %c8 : index
    %e = index.assume %e0 [range(%e0, 0, {OUT - 8})] : index
    %v = scf.if %is_start -> (vector<8xf32>) {{
{pick("start")}    }} else {{
      %v1 = scf.if %is_end -> (vector<8xf32>) {{
{pick("stop")}      }} else {{
        %v2 = scf.if %is_nl -> (vector<8xf32>) {{
{pick("newline")}        }} else {{
          %a = vector.load %xv[%cell, %e] : view<[%m]x{OUT}xf32> -> vector<8xf32>
          scf.yield %a : vector<8xf32>
        }}
        scf.yield %v2 : vector<8xf32>
      }}
      scf.yield %v1 : vector<8xf32>
    }}
    vector.store %v, %yv[%row, %e] : vector<8xf32>, view<[%rows]x{OUT}xf32>
  }}
"""
    return _kernel("v_ds_assemble", ROWS, 256, (("rows", "index"), ("mh", "index"), ("mw", "index"), ("x", "buffer"), ("start", "buffer"), ("newline", "buffer"),
                                                ("stop", "buffer"), ("y", "buffer")), body)


# ---- the encoder ----
# T patches (Tp: padded to 256), M = mh * mw aligner cells (Mp: padded to 64), N = the span's rows. qkv and fu are used twice: the FFN's gated rows and
# the aligner's hidden rows lie in qkv, the aligner's input in fu.
BUFFERS = {"h": ("Tp", E, 4), "xb": ("Tp", E, 2), "qkv": ("Tp", 3 * E, 2), "ob": ("Tp", E, 2), "fu": ("Tp", 2 * FF, 2), "out": ("Mp", OUT, 4)}


def plan():
    """(kernels {name: text}, ops [(kernel, grid, arguments)]) from the normalized pixels "pixf" to "final"."""
    kernels, ops = {}, []

    def launch(made, grid, args):
        kernels[made[0]] = made[1]
        ops.append((made[0], [S_(g) for g in grid], args))

    def gemm(k, n, epi, bm, x, name, y, rows="Tp", out="f32", bias=True, **kw):
        launch(B.bgemm(k, n, epi, bm, out, bias="bf16" if bias else None, **kw), [rows, str(n)],
               [S_(rows), B_(x), W_(name + ".weight")] + ([W_(name + ".bias")] if bias else []) + [B_(y)])
    launch(patch_embed(), ["T"], [S_("T"), S_("gw"), S_("img_w"), B_("pixf"), W_("vision.patch_embed.proj.weight"), W_("vision.patch_embed.proj.bias"), B_("h")])
    for i in range(LAYERS):
        b = f"vision.blocks.{i}."
        launch(norm(), ["T"], [S_("T"), B_("h"), W_(b + "norm1.weight"), B_("xb")])
        gemm(E, 3 * E, "bias", 256, "xb", b + "attn.wqkv", "qkv", out="f16", qscale=D ** -0.5, qcols=E)
        for off in (0, E):
            launch(rope(off), ["T"], [S_("T"), S_("gw"), B_("qkv")])
        launch(B.fa(D, NH, 3 * E), ["T", "T", "0"], [S_("T"), S_("T"), S_("0"), B_("qkv"), B_("ob")])
        gemm(E, E, "bias_acc", 128, "ob", b + "attn.wo", "h")
        launch(norm(), ["T"], [S_("T"), B_("h"), W_(b + "norm2.weight"), B_("xb")])
        gemm(E, 2 * FF, "bias", 256, "xb", b + "mlp.w1", "fu", out="bf16", bias=False)
        launch(glu(), ["T"], [S_("T"), B_("fu"), B_("qkv")])
        gemm(FF, E, "bias_acc", 128, "qkv", b + "mlp.w2", "h", bias=False)
    launch(norm(), ["T"], [S_("T"), B_("h"), W_("vision.norm.weight"), B_("xb")])
    launch(unfold(), ["M"], [S_("M"), S_("gh"), S_("gw"), S_("mw"), B_("xb"), B_("fu")])
    gemm(K, OUT, "bias_gelu_erf", 64, "fu", "aligner.w1", "qkv", rows="Mp", out="bf16")
    gemm(OUT, OUT, "bias", 64, "qkv", "aligner.w2", "out", rows="Mp")
    launch(assemble(), ["N"], [S_("N"), S_("mh"), S_("mw"), B_("out"), W_("image_start"), W_("image_newline"), W_("image_end"), B_("final")])
    return kernels, ops


def scalars(height, width):
    """The plan's runtime scalars for a processed size, as numbers (tests and the memory forecast)."""
    gh, gw = height // P, width // P
    mh, mw = -(-gh // R), -(-gw // R)
    t, m = gh * gw, mh * mw
    return {"0": 0, "gh": gh, "gw": gw, "T": t, "Tp": -(-t // 256) * 256, "mh": mh, "mw": mw, "M": m, "Mp": -(-m // 64) * 64, "N": mh * (mw + 1) + 2, "img_h": height, "img_w": width}


def scratch_bytes():
    """The encoder's buffers at the largest patch count, and the resize passes' (wide: at most 3 bytes * sqrt(source pixels * processed pixels) * 2)."""
    tp, pixels = -(-MAX_PATCHES // 256) * 256, MAX_PATCHES * P * P
    rows = {"Tp": tp, "Mp": MAX_TOKENS}
    return sum(rows[r] * w * b for r, w, b in BUFFERS.values()) + 12 * pixels + 6 * int(math.sqrt(MAX_SIDE ** 2 * pixels))


def encoder_program(c):
    kernels, ops = plan()
    for n, s in (resize_h(), resize_v()):
        kernels[n] = s
    L = ["".join(f"config.decl @vision.{k} : %value: index where [range(%value, 1, 65536)]\n" for k in ("height", "width", "rows")) + f"""
command.def public @vision_encode() launch(%weights: buffer, %input: buffer, %output: buffer) {{
  %img_h = config.get @vision.height : index
  %img_w = config.get @vision.width : index
  %rows = config.get @vision.rows : index
  %cP = index.constant {P} : index
  %cR = index.constant {R} : index
  %cR1 = index.constant {R - 1} : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %c255 = index.constant 255 : index
  %c256 = index.constant 256 : index
  %gh = index.div %img_h, %cP : index
  %gw = index.div %img_w, %cP : index
  %T = index.mul %gh, %gw : index
  %mh_up = index.add %gh, %cR1 : index
  %mh = index.div %mh_up, %cR : index
  %mw_up = index.add %gw, %cR1 : index
  %mw = index.div %mw_up, %cR : index
  %M = index.mul %mh, %mw : index
  %mw1 = index.add %mw, %c1 : index
  %N = index.madd %mh, %mw1, %c2 : index
  %T_up = index.add %T, %c255 : index
  %T_t = index.div %T_up, %c256 : index
  %Tp = index.mul %T_t, %c256 : index
  %M_up = index.add %M, %c63 : index
  %M_t = index.div %M_up, %c64 : index
  %Mp = index.mul %M_t, %c64 : index
  %px = index.mul %img_h, %img_w : index
  %wpx = index.mul %rows, %img_w : index"""]
    for name, (rows, width, size) in {**BUFFERS, "wide": ("wpx", 3, 1), "pixf": ("px", 3, 4)}.items():
        L.append(f"  %{name}_w = index.constant {width} : index\n  %{name}_n = index.mul %{rows}, %{name}_w : index\n  %{name}_b = index.constant {size} : offset\n"
                 f"  %{name}_z = index.scale %{name}_n, %{name}_b : index, offset -> offset\n  %{name} = buffer.alloca<global> align(256) %{name}_z : buffer")
    L.append("  kernel.launch @v_ds_resize_h[%img_w, %rows](%img_w, %input, %wide) : [index, index](index, buffer, buffer)\n"
             "  kernel.launch @v_ds_resize_v[%img_w, %img_h](%img_w, %px, %input, %wide, %pixf) : [index, index](index, index, buffer, buffer, buffer)")
    ssa, nums = {}, {}
    for kern, grid, args in ops:
        vals, types = [], []
        for kind, n in grid + args:
            if kind == "S" and n.isdigit():
                if n not in nums:
                    nums[n] = f"%k{n}"
                    L.append(f"  %k{n} = index.constant {n} : index")
                vals.append(nums[n]); types.append("index")
            elif kind == "S":
                vals.append("%" + n); types.append("index")
            elif kind == "B":
                vals.append("%output" if n == "final" else "%" + n); types.append("buffer")
            else:
                if n not in ssa:
                    ssa[n] = "%w_" + n.replace(".", "_")
                    L.append(f'  {ssa[n]} = command.parameter %weights, "{n}" : view<{c["tensors"][n]}xi8>')
                vals.append(ssa[n]); types.append(f'view<{c["tensors"][n]}xi8>')
        g = len(grid)
        L.append(f"  kernel.launch @{kern}[{', '.join(vals[:g])}]({', '.join(vals[g:])}) : [{', '.join(types[:g])}]({', '.join(types[g:])})")
    return "\n".join(kernels.values()) + "\n" + "\n".join(L) + "\n  command.return\n}\n"


# ---- host: size rule, resize tables, batch ----

def geometry():
    """@vision_geometry(w, h) -> (processed w, processed h, span rows): image_processor.plan_image_grid in F64, as Python computes it."""
    return f"""
func.def @vision_up(%n: i32, %by: i32) -> (i32) {{
  %one = scalar.constant 1 : i32
  %by1 = scalar.subi %by, %one : i32
  %n1 = scalar.addi %n, %by1 : i32
  %q = scalar.divui %n1, %by : i32
  func.return %q : i32
}}

// The span's rows for a processed size: cells_h * (cells_w + 1) + 2.
func.def @vision_span(%w: i32, %h: i32) -> (i32) {{
  %cell = scalar.constant {CELL} : i32
  %one = scalar.constant 1 : i32
  %two = scalar.constant 2 : i32
  %cw = func.call @vision_up(%w, %cell) : (i32, i32) -> (i32)
  %ch = func.call @vision_up(%h, %cell) : (i32, i32) -> (i32)
  %cw1 = scalar.addi %cw, %one : i32
  %n = scalar.muli %ch, %cw1 : i32
  %rows = scalar.addi %n, %two : i32
  func.return %rows : i32
}}

func.def @vision_scaled(%n: i32, %by: f64) -> (i32) {{
  %nf = scalar.uitofp %n : i32 to f64
  %x = scalar.mulf %nf, %by : f64
  %f = scalar.floorf %x : f64
  %i = scalar.fptoui %f : f64 to i32
  func.return %i : i32
}}

// The largest size of this aspect ratio whose span has at most {MAX_TOKENS} rows (solve_resize_ratio).
func.def @vision_shrink(%w: i32, %h: i32) -> (i32, i32) {{
  %wf = scalar.uitofp %w : i32 to f64
  %hf = scalar.uitofp %h : i32 to f64
  %r = scalar.divf %hf, %wf : f64
  %room = scalar.constant {MAX_TOKENS - 2}.0 : f64
  %quarter = scalar.constant 0.25 : f64
  %half = scalar.constant 0.5 : f64
  %one = scalar.constant 1.0 : f64
  %cellf = scalar.constant {CELL}.0 : f64
  %patchf = scalar.constant {P}.0 : f64
  %patch = scalar.constant {P} : i32
  %s0 = scalar.divf %room, %r : f64
  %s1 = scalar.addf %s0, %quarter : f64
  %s2 = scalar.sqrtf %s1 : f64
  %mw = scalar.subf %s2, %half : f64
  %mh = scalar.mulf %mw, %r : f64
  %tall = scalar.cmpf olt, %mw, %one : f64
  %wide = scalar.cmpf olt, %mh, %one : f64
  %cw = scalar.floorf %mw : f64
  %ch = scalar.floorf %mh : f64
  %pw = scalar.mulf %cw, %cellf : f64
  %ph = scalar.mulf %ch, %cellf : f64
  %bw = scalar.divf %pw, %wf : f64
  %bh = scalar.divf %ph, %hf : f64
  %less = scalar.cmpf olt, %bh, %bw : f64
  %beta = scf.select %less, %bh, %bw : f64
  %nh0 = scalar.mulf %hf, %beta : f64
  %nh1 = scalar.divf %nh0, %patchf : f64
  %nh2 = scalar.floorf %nh1 : f64
  %nw0 = scalar.mulf %wf, %beta : f64
  %nw1 = scalar.divf %nw0, %patchf : f64
  %nw2 = scalar.floorf %nw1 : f64
  %nh3 = scalar.fptoui %nh2 : f64 to i32
  %nw3 = scalar.fptoui %nw2 : f64 to i32
  %nh = scalar.muli %nh3, %patch : i32
  %nw = scalar.muli %nw3, %patch : i32
  %cell = scalar.constant {CELL} : i32
  %long_h = scalar.constant {(MAX_TOKENS - 2) // 2 * CELL} : i32
  %long_w = scalar.constant {(MAX_TOKENS - 3) * CELL} : i32
  %w1 = scf.select %wide, %long_w, %nw : i32
  %h1 = scf.select %wide, %cell, %nh : i32
  %w2 = scf.select %tall, %cell, %w1 : i32
  %h2 = scf.select %tall, %long_h, %h1 : i32
  func.return %w2, %h2 : i32, i32
}}

func.def @vision_geometry(%w0: i32, %h0: i32) -> (i32, i32, i32) {{
  %area = scalar.muli %w0, %h0 : i32
  %least = scalar.constant {MIN_PIXELS} : i32
  %small = scalar.cmpi ult, %area, %least : i32
  %w, %h = scf.if %small -> (i32, i32) {{
    %leastf = scalar.constant {MIN_PIXELS}.0 : f64
    %areaf = scalar.uitofp %area : i32 to f64
    %ratio2 = scalar.divf %leastf, %areaf : f64
    %ratio = scalar.sqrtf %ratio2 : f64
    %sw = func.call @vision_scaled(%w0, %ratio) : (i32, f64) -> (i32)
    %sh = func.call @vision_scaled(%h0, %ratio) : (i32, f64) -> (i32)
    scf.yield %sw, %sh : i32, i32
  }} else {{
    scf.yield %w0, %h0 : i32, i32
  }}
  %patch = scalar.constant {P} : i32
  %pw = func.call @vision_up(%w, %patch) : (i32, i32) -> (i32)
  %ph = func.call @vision_up(%h, %patch) : (i32, i32) -> (i32)
  %bw = scalar.muli %pw, %patch : i32
  %bh = scalar.muli %ph, %patch : i32
  %span = func.call @vision_span(%bw, %bh) : (i32, i32) -> (i32)
  %most = scalar.constant {MAX_TOKENS} : i32
  %over = scalar.cmpi ugt, %span, %most : i32
  %tw, %th = scf.if %over -> (i32, i32) {{
    %nw, %nh = func.call @vision_shrink(%w, %h) : (i32, i32) -> (i32, i32)
    scf.yield %nw, %nh : i32, i32
  }} else {{
    scf.yield %bw, %bh : i32, i32
  }}
  %rows = func.call @vision_span(%tw, %th) : (i32, i32) -> (i32)
  func.return %tw, %th, %rows : i32, i32, i32
}}
"""


def tables():
    """@vision_rows: the source rows a stage is compiled for (a power of two). @vision_contain: ImageOps.contain + the centred offset.
    @vision_axis_size / @vision_axis: Pillow's precompute_coeffs + normalize_coeffs_8bpc (bicubic) for one axis."""
    return """
func.def @vision_rows(%high: i32) -> (i32) {
  %one = scalar.constant 1 : i32
  %bits = scalar.constant 32 : i32
  %least = scalar.constant 256 : i32
  %h = scalar.maxui %high, %least : i32
  %h1 = scalar.subi %h, %one : i32
  %zeros = scalar.ctlzi %h1 : i32
  %log = scalar.subi %bits, %zeros : i32
  %rows = scalar.shli %one, %log : i32
  func.return %rows : i32
}

// round(a / b * c), half to even, as Python rounds the double
func.def @vision_round(%x: f64) -> (i32) {
  %f = scalar.floorf %x : f64
  %d = scalar.subf %x, %f : f64
  %half = scalar.constant 0.5 : f64
  %i = scalar.fptoui %f : f64 to i32
  %one = scalar.constant 1 : i32
  %odd = scalar.andi %i, %one : i32
  %is_odd = scalar.cmpi eq, %odd, %one : i32
  %above = scalar.cmpf ogt, %d, %half : f64
  %tie = scalar.cmpf oeq, %d, %half : f64
  %tie_up = scalar.andi %tie, %is_odd : i1
  %up = scalar.ori %above, %tie_up : i1
  %i1 = scalar.addi %i, %one : i32
  %r = scf.select %up, %i1, %i : i32
  func.return %r : i32
}

func.def @vision_fit(%a: i32, %b: i32, %c: i32) -> (i32) {
  %af = scalar.uitofp %a : i32 to f64
  %bf = scalar.uitofp %b : i32 to f64
  %cf = scalar.uitofp %c : i32 to f64
  %q = scalar.divf %af, %bf : f64
  %x = scalar.mulf %q, %cf : f64
  %r = func.call @vision_round(%x) : (f64) -> (i32)
  func.return %r : i32
}

func.def @vision_contain(%w: i32, %h: i32, %tw: i32, %th: i32) -> (i32, i32, i32, i32) {
  %wf = scalar.uitofp %w : i32 to f64
  %hf = scalar.uitofp %h : i32 to f64
  %twf = scalar.uitofp %tw : i32 to f64
  %thf = scalar.uitofp %th : i32 to f64
  %have = scalar.divf %wf, %hf : f64
  %want = scalar.divf %twf, %thf : f64
  %wider = scalar.cmpf ogt, %have, %want : f64
  %taller = scalar.cmpf olt, %have, %want : f64
  %fh = func.call @vision_fit(%h, %w, %tw) : (i32, i32, i32) -> (i32)
  %fw = func.call @vision_fit(%w, %h, %th) : (i32, i32, i32) -> (i32)
  %ch = scf.select %wider, %fh, %th : i32
  %cw = scf.select %taller, %fw, %tw : i32
  %half = scalar.constant 0.5 : f64
  %dw = scalar.subi %tw, %cw : i32
  %dh = scalar.subi %th, %ch : i32
  %dwf = scalar.uitofp %dw : i32 to f64
  %dhf = scalar.uitofp %dh : i32 to f64
  %xf = scalar.mulf %dwf, %half : f64
  %yf = scalar.mulf %dhf, %half : f64
  %x = func.call @vision_round(%xf) : (f64) -> (i32)
  %y = func.call @vision_round(%yf) : (f64) -> (i32)
  func.return %cw, %ch, %x, %y : i32, i32, i32, i32
}

// (scale, filter scale, support, words of one record: first, count, 2 ceil(support) + 1 weights)
func.def @vision_axis_size(%from: i32, %to: i32) -> (f64, f64, f64, i32) {
  %ff = scalar.uitofp %from : i32 to f64
  %tf = scalar.uitofp %to : i32 to f64
  %one = scalar.constant 1.0 : f64
  %two = scalar.constant 2.0 : f64
  %scale = scalar.divf %ff, %tf : f64
  %up = scalar.cmpf olt, %scale, %one : f64
  %filter = scf.select %up, %one, %scale : f64
  %support = scalar.mulf %two, %filter : f64
  %c = scalar.ceilf %support : f64
  %ci = scalar.fptoui %c : f64 to i32
  %twice = scalar.addi %ci, %ci : i32
  %three = scalar.constant 3 : i32
  %stride = scalar.addi %twice, %three : i32
  func.return %scale, %filter, %support, %stride : f64, f64, f64, i32
}

func.def @vision_bicubic(%x0: f64) -> (f64) {
  %x = scalar.absf %x0 : f64
  %zero = scalar.constant 0.0 : f64
  %one = scalar.constant 1.0 : f64
  %two = scalar.constant 2.0 : f64
  %a2 = scalar.constant 1.5 : f64
  %a3 = scalar.constant 2.5 : f64
  %five = scalar.constant 5.0 : f64
  %eight = scalar.constant 8.0 : f64
  %four = scalar.constant 4.0 : f64
  %a = scalar.constant -0.5 : f64
  %n0 = scalar.mulf %a2, %x : f64
  %n1 = scalar.subf %n0, %a3 : f64
  %n2 = scalar.mulf %n1, %x : f64
  %n3 = scalar.mulf %n2, %x : f64
  %near = scalar.addf %n3, %one : f64
  %f0 = scalar.subf %x, %five : f64
  %f1 = scalar.mulf %f0, %x : f64
  %f2 = scalar.addf %f1, %eight : f64
  %f3 = scalar.mulf %f2, %x : f64
  %f4 = scalar.subf %f3, %four : f64
  %far = scalar.mulf %f4, %a : f64
  %in1 = scalar.cmpf olt, %x, %one : f64
  %in2 = scalar.cmpf olt, %x, %two : f64
  %v0 = scf.select %in2, %far, %zero : f64
  %v = scf.select %in1, %near, %v0 : f64
  func.return %v : f64
}

func.def @vision_weight(%at: i32, %center: f64, %inverse: f64) -> (f64) {
  %half = scalar.constant 0.5 : f64
  %af = scalar.uitofp %at : i32 to f64
  %d = scalar.subf %af, %center : f64
  %e = scalar.addf %d, %half : f64
  %x = scalar.mulf %e, %inverse : f64
  %w = func.call @vision_bicubic(%x) : (f64) -> (f64)
  func.return %w : f64
}

func.def @vision_axis(%from: i32, %to: i32, %out: buffer, %table: offset) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %zero = scalar.constant 0 : i32
  %zf = scalar.constant 0.0 : f64
  %half = scalar.constant 0.5 : f64
  %mhalf = scalar.constant -0.5 : f64
  %one = scalar.constant 1.0 : f64
  %fixed = scalar.constant 4194304.0 : f64
  %scale, %filter, %support, %stride32 = func.call @vision_axis_size(%from, %to) : (i32, i32) -> (f64, f64, f64, i32)
  %inverse = scalar.divf %one, %filter : f64
  %stride_b = scalar.assume %stride32 [range(%stride32, 1, 65536)] : i32
  %stride = index.cast %stride_b : i32 to index
  %to_b = scalar.assume %to [range(%to, 0, 65536)] : i32
  %extent = index.cast %to_b : i32 to index
  %words = index.mul %extent, %stride : index
  %view = buffer.view %out[%table] : buffer -> view<[%words]xi32>
  scf.for %o = [%c0 to %extent step %c1] {
    %o32 = index.cast %o : index to i32
    %of = scalar.uitofp %o32 : i32 to f64
    %oh = scalar.addf %of, %half : f64
    %center = scalar.mulf %oh, %scale : f64
    %lo0 = scalar.subf %center, %support : f64
    %lo1 = scalar.addf %lo0, %half : f64
    %lo2 = scalar.fptosi %lo1 : f64 to i32
    %lo = scalar.maxsi %lo2, %zero : i32
    %hi0 = scalar.addf %center, %support : f64
    %hi1 = scalar.addf %hi0, %half : f64
    %hi2 = scalar.fptosi %hi1 : f64 to i32
    %hi = scalar.minsi %hi2, %from : i32
    %count32 = scalar.subi %hi, %lo : i32
    %count_b = scalar.assume %count32 [range(%count32, 0, 65536)] : i32
    %count = index.cast %count_b : i32 to index
    %sum = scf.for %k = [%c0 to %count step %c1](%acc = %zf : f64) -> (f64) {
      %k32 = index.cast %k : index to i32
      %at = scalar.addi %lo, %k32 : i32
      %w = func.call @vision_weight(%at, %center, %inverse) : (i32, f64, f64) -> (f64)
      %n = scalar.addf %acc, %w : f64
      scf.yield %n : f64
    }
    %record = index.mul %o, %stride : index
    %r0 = index.assume %record [lt(%record, %words)] : index
    view.store %lo, %view[%r0] : i32, view<[%words]xi32>
    %r1a = index.add %record, %c1 : index
    %r1 = index.assume %r1a [lt(%r1a, %words)] : index
    view.store %count32, %view[%r1] : i32, view<[%words]xi32>
    %w0 = index.add %record, %c2 : index
    scf.for %k = [%c0 to %count step %c1] {
      %k32 = index.cast %k : index to i32
      %at = scalar.addi %lo, %k32 : i32
      %w = func.call @vision_weight(%at, %center, %inverse) : (i32, f64, f64) -> (f64)
      %some = scalar.cmpf one, %sum, %zf : f64
      %by = scf.select %some, %sum, %one : f64
      %v = scalar.divf %w, %by : f64
      %x = scalar.mulf %v, %fixed : f64
      %neg = scalar.cmpf olt, %v, %zf : f64
      %r = scf.select %neg, %mhalf, %half : f64
      %xr = scalar.addf %r, %x : f64
      %wi = scalar.fptosi %xr : f64 to i32
      %wa = index.add %w0, %k : index
      %wat = index.assume %wa [lt(%wa, %words)] : index
      view.store %wi, %view[%wat] : i32, view<[%words]xi32>
    }
  }
  func.return
}

// (first pixel, step of a display column, step of a display row) in encoded pixels for an EXIF orientation 1 .. 8
func.def @vision_orient(%w: i32, %h: i32, %o: i32) -> (i32, i32, i32) {
  %zero = scalar.constant 0 : i32
  %one = scalar.constant 1 : i32
  %cols = scalar.constant 396 : i32
  %rows = scalar.constant 216 : i32
  %five = scalar.constant 5 : i32
  %fc0 = scalar.shrui %cols, %o : i32
  %fc1 = scalar.andi %fc0, %one : i32
  %fc = scalar.cmpi ne, %fc1, %zero : i32
  %fr0 = scalar.shrui %rows, %o : i32
  %fr1 = scalar.andi %fr0, %one : i32
  %fr = scalar.cmpi ne, %fr1, %zero : i32
  %w1 = scalar.subi %w, %one : i32
  %h1 = scalar.subi %h, %one : i32
  %lastrow = scalar.muli %h1, %w : i32
  %bc = scf.select %fc, %w1, %zero : i32
  %br = scf.select %fr, %lastrow, %zero : i32
  %base = scalar.addi %bc, %br : i32
  %mone = scalar.constant -1 : i32
  %mw = scalar.subi %zero, %w : i32
  %col = scf.select %fc, %mone, %one : i32
  %row = scf.select %fr, %mw, %w : i32
  %swap = scalar.cmpi uge, %o, %five : i32
  %sx = scf.select %swap, %row, %col : i32
  %sy = scf.select %swap, %col, %row : i32
  func.return %base, %sx, %sy : i32, i32, i32
}

// The device input: header, tables, the packet (its first plane's pixels at %pixels). %plane: the 48-byte plane record at byte %record of %packed.
func.def @vision_payload(%packed: buffer, %pixels: i32, %record: offset, %tw: i32, %th: i32) -> (buffer) {
  %origin = index.constant 0 : offset
  %one = scalar.constant 1 : i32
  %four = scalar.constant 4 : i32
  %plane = buffer.view %packed[%record] : buffer -> view<12xi32>
  %ew = view.load %plane[1] : view<12xi32> -> i32
  %eh = view.load %plane[2] : view<12xi32> -> i32
  %w = view.load %plane[3] : view<12xi32> -> i32
  %h = view.load %plane[4] : view<12xi32> -> i32
  %orientation = view.load %plane[5] : view<12xi32> -> i32
  %channels = view.load %plane[8] : view<12xi32> -> i32
  %cw, %ch, %x, %y = func.call @vision_contain(%w, %h, %tw, %th) : (i32, i32, i32, i32) -> (i32, i32, i32, i32)
  %base, %sx, %sy = func.call @vision_orient(%ew, %eh, %orientation) : (i32, i32, i32) -> (i32, i32, i32)
  %cw1 = scalar.maxui %cw, %one : i32
  %ch1 = scalar.maxui %ch, %one : i32
  %s0, %f0, %u0, %hs = func.call @vision_axis_size(%w, %cw1) : (i32, i32) -> (f64, f64, f64, i32)
  %s1, %f1, %u1, %vs = func.call @vision_axis_size(%h, %ch1) : (i32, i32) -> (f64, f64, f64, i32)
  %head = scalar.constant @HEADER@ : i32
  %hn = scalar.muli %cw1, %hs : i32
  %vn = scalar.muli %ch1, %vs : i32
  %vt = scalar.addi %head, %hn : i32
  %end = scalar.addi %vt, %vn : i32
  %up3 = scalar.constant 3 : i32
  %mask = scalar.constant -4 : i32
  %e0 = scalar.addi %end, %up3 : i32
  %e1 = scalar.andi %e0, %mask : i32
  %front = scalar.muli %e1, %four : i32
  %pix = scalar.addi %front, %pixels : i32
  %front_b = scalar.assume %front [range(%front, 0, 1073741823)] : i32
  %front64 = scalar.extui %front_b : i32 to i64
  %front_o = index.cast %front64 : i64 to offset
  %packed_bytes = buffer.length %packed
  %bytes = index.add %front_o, %packed_bytes : offset
  %payload = buffer.alloca<private> align(16) %bytes : buffer
  %zero = scalar.constant 0 : i32
  buffer.fill %zero, %payload[%origin], %front_o : i32
  buffer.copy %packed[%origin], %payload[%front_o], %packed_bytes
  %hv = buffer.view %payload[%origin] : buffer -> view<@HEADER@xi32>
@STORES@
  %ht4 = index.constant @HEADBYTES@ : offset
  %vt4 = scalar.muli %vt, %four : i32
  %vt_b = scalar.assume %vt4 [range(%vt4, 0, 1073741823)] : i32
  %vt64 = scalar.extui %vt_b : i32 to i64
  %vt_o = index.cast %vt64 : i64 to offset
  func.call @vision_axis(%w, %cw1, %payload, %ht4) : (i32, i32, buffer, offset)
  func.call @vision_axis(%h, %ch1, %payload, %vt_o) : (i32, i32, buffer, offset)
  func.return %payload : buffer
}
""".replace("@HEADER@", str(HEADER)).replace("@HEADBYTES@", str(4 * HEADER)).replace("@STORES@", "\n".join(
        f"  view.store %{n}, %hv[{w}] : i32, view<{HEADER}xi32>" for w, n in enumerate(("h", "cw", "ch", "x", "y", "base", "sx", "sy", "channels", "pix", "head", "hs", "vt", "vs"))))


STAGE = {"family": FAMILY, "stage_keys": ("rows",), "upload_room": TABLE_ROOM}
REQUEST_TAG = """  %meta = buffer.view %request[%mo] : buffer -> view<2xi32>
  %w = view.load %meta[0] : view<2xi32> -> i32
  %h = view.load %meta[1] : view<2xi32> -> i32
  %planes32 = view.load %header[5] : view<8xi32> -> i32
  %planes64 = scalar.extui %planes32 : i32 to i64
  %pb = scalar.assume %planes64 [range(%planes64, 0, 4294967295)] : i64
  %po = index.cast %pb : i64 to offset
  %plane = buffer.view %request[%po] : buffer -> view<12xi32>
  %high = view.load %plane[4] : view<12xi32> -> i32
  %rows32 = func.call @vision_rows(%high) : (i32) -> (i32)
  %w64 = scalar.extui %w : i32 to i64
  %h64 = scalar.extui %h : i32 to i64
  %r64 = scalar.extui %rows32 : i32 to i64
  %shift = scalar.constant 16 : i64
  %t0 = scalar.shli %w64, %shift : i64
  %t1 = scalar.ori %t0, %h64 : i64
  %t2 = scalar.shli %t1, %shift : i64
  %tag = scalar.ori %t2, %r64 : i64"""


def control_program(c):
    """gen_component.control_program with this tower's row rule, request tag and device input."""
    private = sum(c["tensors"].values()) + scratch_bytes() + TABLE_ROOM + MARGIN
    text = GC.control_program({"patch": P, "merge": R}, OUT, MAX_TOKENS, private)
    cut = lambda a, b, new: text[:text.index(a)] + new + text[text.index(b, text.index(a)):]
    text = cut("  // rows check:", "  %ok = scalar.cmpi eq, %expect, %rows32", "  %expect = func.call @vision_span(%dst_w, %dst_h) : (i32, i32) -> (i32)\n")
    text = cut("  %src_w = view.load %plane[1]", "  %expect = func.call @vision_span", "  %high = view.load %plane[4] : view<12xi32> -> i32\n  %pix_rel = view.load %plane[6] : view<12xi32> -> i32\n")
    text = cut("  // payload: 64-byte device header", "  // plan: [output bytes",
               "  %source64b = index.cast %source : offset to i64\n  %source32 = scalar.trunci %source64b : i64 to i32\n  %pix0 = scalar.addi %pix_rel, %source32 : i32\n"
               "  %payload = func.call @vision_payload(%packed, %pix0, %po, %dst_w, %dst_h) : (buffer, i32, offset, i32, i32) -> (buffer)\n"
               "  %stage_rows = func.call @vision_rows(%high) : (i32) -> (i32)\n")
    for old, new in ((GC.stage_decl({}), GC.stage_decl(STAGE)), (GC.stage_call({}, ["%h64", "%w64"]), "%stage_rows64 = scalar.extui %stage_rows : i32 to i64\n  %stage = "
                                                                 + GC.stage_call(STAGE, ["%h64", "%w64", "%stage_rows64"])), (GC.TAG_HW, REQUEST_TAG)):
        assert text.count(old) == 1, old
        text = text.replace(("  %stage = " if old.startswith("func.call") else "") + old, ("  " if old.startswith("func.call") else "") + new)
    return text + geometry() + tables()


def write(pkg, card, c):
    """The component programs of a built package and its card entries (the kit's build_vision.write_component for this tower)."""
    prog = os.path.join(pkg, "program")
    side = int(math.sqrt(MIN_PIXELS)) // P * P + P
    files = {"vision_encoder": encoder_program(c), "vision_prepare": GC.prepare_program(STAGE, (side, side), OUT, MAX_TOKENS, (1024,)),
             "vision_stages": GC.stages_library(STAGE), "vision_control": control_program(c)}
    for n, text in files.items():
        open(os.path.join(prog, n + ".loom"), "w", encoding="utf-8", newline="\n").write(text)
    src = card["programs"]["source"]
    src["inputs"] += ["program/vision_prepare.loom", "program/vision_control.loom"]
    src["libraries"] += ["program/vision_stages.loom", "program/vision_encoder.loom"]
    card["services"]["chat"]["components"] = {"image": {"version": 1}}
    card["variants"]["gguf"]["services"]["chat"]["parameters"]["vision"] = {"files": [{"path": "parameter/" + c["file"], "format": "safetensors"}]}
    return card


# ---- control program ----

def patch_control(text):
    """The ds4 chat format (kit/chat/deepseek_v4.loom) with image parts: a part renders as GCV's sentinel, joined by blank lines like a text part
    (encoding.py), and prepare_input puts the span's rows of IMAGE_TOKEN in its place. @vision_content is called for its projection plan only."""
    import build_vision
    sub = build_vision._sub
    text = sub(text, "// Text content parts (kind 0) of a message joined by a blank line; image parts are rejected.", "// Content parts of a message joined by a blank line; an image part is its sentinel.")
    at = text.index("func.def @ds_parts(")
    head, text = text[:at], text[at:]
    text = sub(text, "    func.call @check(%is_text) : (i1)\n    %source32 = view.load %records[%i, 1]", "    %source32 = view.load %records[%i, 1]")
    text = head + sub(text, "    %piece = func.call @json_range(%content, %source64, %length64) : (buffer, i64, i64) -> (buffer)\n    %later = ", """    %piece = scf.if %is_text -> (buffer) {
      %words = func.call @json_range(%content, %source64, %length64) : (buffer, i64, i64) -> (buffer)
      scf.yield %words : buffer
    } else {
      %sentinel = global.load @vision_sentinel : buffer
      scf.yield %sentinel : buffer
    }
    %later = """)
    text = sub(text, "  func.return %fragment, %next, %empty, %zero64 : buffer, i64, buffer, i64\n}\n\n// The generation prompt after a user turn", """  %plan, %images = scf.if %has_parts -> (buffer, i64) {
    %unused, %p, %n = func.call @vision_content(%content, %parts, %frames, %part_count) : (buffer, buffer, buffer, i64) -> (buffer, buffer, i64)
    func.call @vision_locate(%fragment, %p, %n) : (buffer, buffer, i64)
    scf.yield %p, %n : buffer, i64
  } else {
    scf.yield %empty, %zero64 : buffer, i64
  }
  func.return %fragment, %next, %plan, %images : buffer, i64, buffer, i64
}

// The generation prompt after a user turn""")
    text = sub(text, "func.def public @prepare_input(", "func.def @plain_prepare_input(") + build_vision.PREPARE_INPUT
    text = sub(text, "  %compressed_bytes = scalar.constant 1048576 : i64", "  %compressed_bytes = scalar.constant 67108864 : i64")
    lib = GCV.chat_lib("[", "]", geometry())
    return text + sub(lib, "  buffer.fill %c0_i32, %tokens[%origin], %token_bytes : i32\n",
                      f"  %image_id = scalar.constant {IMAGE_TOKEN} : i32\n  buffer.fill %image_id, %tokens[%origin], %token_bytes : i32\n")


def media_epoch(control, arguments):
    """@encode_epoch for epochs with image rows: the text epoch, without its continuation hint, then every image row's id becomes
    -(feature byte offset / 16). arguments: @encode_epoch's parameter list."""
    old = "func.def public @encode_epoch("
    assert control.count(old) == 1
    return control.replace(old, "func.def @text_epoch_ids(") + f"""
// Image rows: after the ids are packed, the slot of every projected row gets -(byte offset of its feature / 16).
func.def public @encode_epoch({arguments}) -> (i32, buffer, i64, i64) {{
  %i0 = scalar.constant 0 : i32
  %media = scalar.addi %first_media_count, %next_media_count : i32
  %mixed = scalar.cmpi ne, %media, %i0 : i32
  %after = scf.select %mixed, %i0, %next_count : i32
  %count, %state, %begin, %length = func.call @text_epoch_ids(%control_state, %plan, %inputs, %media_plan, %first_count, %after, %input_count, %i0, %i0, %first_packet_capacity, %next_packet_capacity, %eos, %metadata, %tokens) : (buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, buffer, buffer) -> (i32, buffer, i64, i64)
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %o0 = index.constant 0 : offset
  %o16 = index.constant 16 : offset
  %rows_b = scalar.assume %first_media_count [range(%first_media_count, 0, 524288)] : i32
  %rows = index.cast %rows_b : i32 to index
  %spans_b = scalar.assume %first_count [range(%first_count, 1, 8192)] : i32
  %spans = index.cast %spans_b : i32 to index
  %bytes = buffer.length %tokens
  %words0 = index.cast %bytes : offset to index
  %c4 = index.constant 4 : index
  %words = index.div %words0, %c4 : index
  %entries = buffer.view %media_plan[%o0] : buffer -> view<[%rows]x7xi32>
  %records = buffer.view %metadata[%o16] : buffer -> view<[%spans]x9xi32>
  %ids = buffer.view %tokens[%o0] : buffer -> view<[%words]xi32>
  scf.for %e = [%c0 to %rows step %c1] {{
    %span32 = view.load %entries[%e, 0] : view<[%rows]x7xi32> -> i32
    %input = view.load %entries[%e, 1] : view<[%rows]x7xi32> -> i32
    %feature = view.load %entries[%e, 2] : view<[%rows]x7xi32> -> i32
    %span_b = scalar.assume %span32 [range(%span32, 0, 8191)] : i32
    %span_i = index.cast %span_b : i32 to index
    %span = index.assume %span_i [lt(%span_i, %spans)] : index
    %cursor = view.load %records[%span, 4] : view<[%spans]x9xi32> -> i32
    %slot32 = scalar.addi %cursor, %input : i32
    %slot_b = scalar.assume %slot32 [range(%slot32, 0, 8191)] : i32
    %slot_i = index.cast %slot_b : i32 to index
    %slot = index.assume %slot_i [lt(%slot_i, %words)] : index
    %four = scalar.constant 4 : i32
    %unit = scalar.shrui %feature, %four : i32
    %id = scalar.subi %i0, %unit : i32
    view.store %id, %ids[%slot] : i32, view<[%words]xi32>
  }}
  func.return %count, %state, %begin, %length : i32, buffer, i64, i64
}}
"""
