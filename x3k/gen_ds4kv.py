"""Packed KV of DeepSeek-V4.1 in the model's own formats (ref/ds-inference model.py _window_kv / _compress_kv / Indexer.forward).
DS4_KV=f16 selects the former f16 planes and rings instead; every generator asks PACKED here.

All values are quantized after norm and RoPE, ties to even:
  window K (and the drafter's): E4M3 x E8M0 scale per 32 values, scale = pow2_ceil(max(amax, 1e-4) / 448)      528 B a row
  compressed K:                 E2M1 x E4M3 scale per 16 values, scale = E4M3(max(amax, 6 * 2^-9) / 6)          288 B a row
  indexer keys (and queries):   E2M1 x E8M0 scale per 32 values, scale = pow2_ceil(max(amax, 6 * 2^-126) / 6)    68 B a row
Codes come first, then one scale byte per group. A row's values 8 w .. 8 w + 7 are one FP4 word: nibbles 0 .. 3 hold the even
values, 4 .. 7 the odd ones; an FP8 word holds its values 0 .. 3 in bytes 0, 2, 1, 3: both unpack two f16 at a time.
A cache page (16 positions, BLOCK_BYTES contiguous) holds the compressed rows of sources 2, 8, 14 (8 each), 20 (16), then
their indexer rows in the same order: 890 B a position, nothing for positions without a compressed row.
"""
import os

# Compressed scales go through f32: a scalar f16 multiply by a constant gave wrong scales in ds4_attn_pf_r* (Loom 0.3.0).
PACKED = os.environ.get("DS4_KV", "packed") != "f16"
SOURCES = ((2, 2), (8, 2), (14, 2), (20, 1))
COMP_ROW, KEY_ROW, RING_ROW = 288, 68, 528
PAGE = 16


def _layout():
    comp, key, at = {}, {}, 0
    for table, row in ((comp, COMP_ROW), (key, KEY_ROW)):
        for src, ratio in SOURCES:
            table[src] = at
            at += PAGE // ratio * row
    return comp, key, at


COMP_AT, KEY_AT, BLOCK_BYTES = _layout()
POSITION_BYTES = BLOCK_BYTES // PAGE
assert POSITION_BYTES * PAGE == BLOCK_BYTES


def _unpack_fp4():
    """(word) -> 8 values x 2^-14: the 3 magnitude bits as the top of an f16 (exponent 0 is the subnormal 0.5)."""
    s = f"func.def inline @ds4_fp4_raw(%w: i32) -> (vector<8xf16>) {{\n  %mm = scalar.constant {0x0E000E00} : i32 %sm = scalar.constant {0x80008000 - (1 << 32)} : i32\n"
    for p in range(4):
        for tag, at in (("m", 9 - 4 * p), ("s", 12 - 4 * p)):
            op = "shli" if at >= 0 else "shrui"
            s += f"  %{tag}k{p} = scalar.constant {abs(at)} : i32 %{tag}t{p} = scalar.{op} %w, %{tag}k{p} : i32 %{tag}{p} = scalar.andi %{tag}t{p}, %{tag}m : i32\n"
        s += f"  %h{p} = scalar.ori %m{p}, %s{p} : i32\n"
    return s + ("  %v = vector.from_elements %h0, %h1, %h2, %h3 : vector<4xi32> %r = vector.bitcast %v : vector<4xi32> to vector<8xf16>\n"
                "  func.return %r : vector<8xf16>\n}\n")


CODECS = f"""
func.def inline @ds4_pow2_scale(%amax: f32, %floor: f32, %inv: f32) -> (i32, f32) {{
  %c = scalar.maxnumf %amax, %floor : f32 %x = scalar.mulf %c, %inv : f32 %bits = scalar.bitcast %x : f32 to i32
  %up = scalar.constant 8388607 : i32 %k23 = scalar.constant 23 : i32 %k254 = scalar.constant 254 : i32
  %n = scalar.addi %bits, %up : i32 %b = scalar.shrui %n, %k23 : i32
  %rb = scalar.subi %k254, %b : i32 %rs = scalar.shli %rb, %k23 : i32 %r = scalar.bitcast %rs : i32 to f32
  func.return %b, %r : i32, f32
}}

func.def inline @ds4_fp8_code(%x: f32) -> (i32) {{
  %ax = scalar.absf %x : f32 %lim = scalar.constant 448.0 : f32 %a = scalar.minnumf %ax, %lim : f32
  %th = scalar.constant 0.015625 : f32 %sub = scalar.cmpf olt, %a, %th : f32
  %k512 = scalar.constant 512.0 : f32 %magic = scalar.constant 8388608.0 : f32 %s0 = scalar.mulf %a, %k512 : f32 %s1 = scalar.addf %s0, %magic : f32
  %s2 = scalar.bitcast %s1 : f32 to i32 %k15 = scalar.constant 15 : i32 %sr = scalar.andi %s2, %k15 : i32
  %bits = scalar.bitcast %a : f32 to i32 %k20 = scalar.constant 20 : i32 %k1 = scalar.constant 1 : i32 %half = scalar.constant 524287 : i32 %bias = scalar.constant 960 : i32
  %t = scalar.shrui %bits, %k20 : i32 %odd = scalar.andi %t, %k1 : i32 %n0 = scalar.addi %bits, %half : i32 %n1 = scalar.addi %n0, %odd : i32
  %n2 = scalar.shrui %n1, %k20 : i32 %nr = scalar.subi %n2, %bias : i32 %mag = scf.select %sub, %sr, %nr : i32
  %xb = scalar.bitcast %x : f32 to i32 %k24 = scalar.constant 24 : i32 %k128 = scalar.constant 128 : i32 %xs = scalar.shrui %xb, %k24 : i32
  %sg = scalar.andi %xs, %k128 : i32 %code = scalar.ori %mag, %sg : i32
  func.return %code : i32
}}

func.def inline @ds4_fp8_value(%code: i32) -> (f32) {{
  %k127 = scalar.constant 127 : i32 %k128 = scalar.constant 128 : i32 %k8 = scalar.constant 8 : i32 %k20 = scalar.constant 20 : i32 %k24 = scalar.constant 24 : i32
  %bias = scalar.constant 960 : i32 %ulp = scalar.constant 0.001953125 : f32
  %m = scalar.andi %code, %k127 : i32 %sub = scalar.cmpi ult, %m, %k8 : i32 %mf = scalar.uitofp %m : i32 to f32 %sv = scalar.mulf %mf, %ulp : f32
  %e = scalar.addi %m, %bias : i32 %nb = scalar.shli %e, %k20 : i32 %nv = scalar.bitcast %nb : i32 to f32
  %a = scf.select %sub, %sv, %nv : f32 %ab = scalar.bitcast %a : f32 to i32
  %sg = scalar.andi %code, %k128 : i32 %ss = scalar.shli %sg, %k24 : i32 %rb = scalar.ori %ab, %ss : i32 %r = scalar.bitcast %rb : i32 to f32
  func.return %r : f32
}}

func.def inline @ds4_fp4_code(%x: f32) -> (i32) {{
  %ax = scalar.absf %x : f32 %lim = scalar.constant 6.0 : f32 %a = scalar.minnumf %ax, %lim : f32
  %one = scalar.constant 1.0 : f32 %sub = scalar.cmpf olt, %a, %one : f32
  %two = scalar.constant 2.0 : f32 %magic = scalar.constant 8388608.0 : f32 %s0 = scalar.mulf %a, %two : f32 %s1 = scalar.addf %s0, %magic : f32
  %s2 = scalar.bitcast %s1 : f32 to i32 %k3 = scalar.constant 3 : i32 %sr = scalar.andi %s2, %k3 : i32
  %bits = scalar.bitcast %a : f32 to i32 %k22 = scalar.constant 22 : i32 %k1 = scalar.constant 1 : i32 %half = scalar.constant 2097151 : i32 %bias = scalar.constant 252 : i32
  %t = scalar.shrui %bits, %k22 : i32 %odd = scalar.andi %t, %k1 : i32 %n0 = scalar.addi %bits, %half : i32 %n1 = scalar.addi %n0, %odd : i32
  %n2 = scalar.shrui %n1, %k22 : i32 %nr = scalar.subi %n2, %bias : i32 %mag = scf.select %sub, %sr, %nr : i32
  %xb = scalar.bitcast %x : f32 to i32 %k28 = scalar.constant 28 : i32 %k8 = scalar.constant 8 : i32 %xs = scalar.shrui %xb, %k28 : i32
  %sg = scalar.andi %xs, %k8 : i32 %code = scalar.ori %mag, %sg : i32
  func.return %code : i32
}}
{_unpack_fp4()}
func.def inline @ds4_fp8_raw(%w: i32) -> (vector<4xf16>) {{
  %mm = scalar.constant {0x3F803F80} : i32 %sm = scalar.constant {0x80008000 - (1 << 32)} : i32 %k7 = scalar.constant 7 : i32 %k8 = scalar.constant 8 : i32 %k1 = scalar.constant 1 : i32
  %a0 = scalar.shli %w, %k7 : i32 %a1 = scalar.andi %a0, %mm : i32 %a2 = scalar.shli %w, %k8 : i32 %a3 = scalar.andi %a2, %sm : i32 %h0 = scalar.ori %a1, %a3 : i32
  %b0 = scalar.shrui %w, %k1 : i32 %b1 = scalar.andi %b0, %mm : i32 %b3 = scalar.andi %w, %sm : i32 %h1 = scalar.ori %b1, %b3 : i32
  %v = vector.from_elements %h0, %h1 : vector<2xi32> %r = vector.bitcast %v : vector<2xi32> to vector<4xf16>
  func.return %r : vector<4xf16>
}}

func.def inline @ds4_pow2_f16(%b: i32, %bias: i32) -> (f16) {{
  %z = scalar.constant 0 : i32 %k30 = scalar.constant 30 : i32 %k10 = scalar.constant 10 : i32
  %e0 = scalar.subi %b, %bias : i32 %e1 = scalar.maxsi %e0, %z : i32 %e = scalar.minsi %e1, %k30 : i32 %h = scalar.shli %e, %k10 : i32
  %v = vector.splat %h : vector<1xi32> %hv = vector.bitcast %v : vector<1xi32> to vector<2xf16> %r = vector.extract %hv[0] : vector<2xf16> -> f16
  func.return %r : f16
}}

func.def inline @ds4_load_comp(%arena: buffer, %at: offset, %chunk: index) -> (vector<16xf16>) {{
  %c0 = index.constant 0 : index %c256 = index.constant 256 : index %k14 = scalar.constant 16384.0 : f16
  %cv = buffer.view %arena[%at] : buffer -> view<36x2xi32> %bv = buffer.view %arena[%at] : buffer -> view<{COMP_ROW}xi8>
  %w = vector.load %cv[%chunk, %c0] : view<36x2xi32> -> vector<2xi32> %si = index.add %chunk, %c256 : index
  %s8 = view.load %bv[%si] : view<{COMP_ROW}xi8> -> i8 %s32 = scalar.extui %s8 : i8 to i32 %sf = func.call @ds4_fp8_value(%s32) : (i32) -> (f32) %s = scalar.fptrunc %sf : f32 to f16
  %w0 = vector.extract %w[0] : vector<2xi32> -> i32 %w1 = vector.extract %w[1] : vector<2xi32> -> i32
  %r0 = func.call @ds4_fp4_raw(%w0) : (i32) -> (vector<8xf16>) %r1 = func.call @ds4_fp4_raw(%w1) : (i32) -> (vector<8xf16>)
  %r = vector.concat<0> %r0, %r1 : vector<8xf16>, vector<8xf16> -> vector<16xf16>
  %u = vector.splat %k14 : vector<16xf16> %sp = vector.splat %s : vector<16xf16>
  %v = vector.mulf %r, %u : vector<16xf16> %o = vector.mulf %v, %sp : vector<16xf16>
  func.return %o : vector<16xf16>
}}

func.def inline @ds4_load_comp4(%arena: buffer, %at: offset, %seg: index) -> (vector<16xf16>, vector<16xf16>, vector<16xf16>, vector<16xf16>) {{
  %c0 = index.constant 0 : index %c64 = index.constant 64 : index %ff = scalar.constant 255 : i32 %k14 = scalar.constant 16384.0 : f16
  %cv = buffer.view %arena[%at] : buffer -> view<9x8xi32> %bv = buffer.view %arena[%at] : buffer -> view<{COMP_ROW // 4}xi32>
  %w = vector.load %cv[%seg, %c0] : view<9x8xi32> -> vector<8xi32> %si = index.add %seg, %c64 : index
  %s32 = view.load %bv[%si] : view<{COMP_ROW // 4}xi32> -> i32 %u = vector.splat %k14 : vector<16xf16>
{"".join(f"""  %g{j} = scalar.constant {8 * j} : i32 %sb{j} = scalar.shrui %s32, %g{j} : i32 %sc{j} = scalar.andi %sb{j}, %ff : i32 %sf{j} = func.call @ds4_fp8_value(%sc{j}) : (i32) -> (f32) %s{j} = scalar.fptrunc %sf{j} : f32 to f16
  %sp{j} = vector.splat %s{j} : vector<16xf16>
  %wa{j} = vector.extract %w[{2 * j}] : vector<8xi32> -> i32 %wb{j} = vector.extract %w[{2 * j + 1}] : vector<8xi32> -> i32
  %ra{j} = func.call @ds4_fp4_raw(%wa{j}) : (i32) -> (vector<8xf16>) %rb{j} = func.call @ds4_fp4_raw(%wb{j}) : (i32) -> (vector<8xf16>)
  %r{j} = vector.concat<0> %ra{j}, %rb{j} : vector<8xf16>, vector<8xf16> -> vector<16xf16> %v{j} = vector.mulf %r{j}, %u : vector<16xf16> %o{j} = vector.mulf %v{j}, %sp{j} : vector<16xf16>
""" for j in range(4))}  func.return %o0, %o1, %o2, %o3 : vector<16xf16>, vector<16xf16>, vector<16xf16>, vector<16xf16>
}}

func.def inline @ds4_load_window(%arena: buffer, %at: offset, %chunk: index) -> (vector<16xf16>) {{
  %c0 = index.constant 0 : index %c2 = index.constant 2 : index %c512 = index.constant 512 : index %bias = scalar.constant 104 : i32
  %cv = buffer.view %arena[%at] : buffer -> view<33x4xi32> %bv = buffer.view %arena[%at] : buffer -> view<{RING_ROW}xi8>
  %w = vector.load %cv[%chunk, %c0] : view<33x4xi32> -> vector<4xi32> %g = index.div %chunk, %c2 : index %si = index.add %g, %c512 : index
  %s8 = view.load %bv[%si] : view<{RING_ROW}xi8> -> i8 %s32 = scalar.extui %s8 : i8 to i32
  %s = func.call @ds4_pow2_f16(%s32, %bias) : (i32, i32) -> (f16)
{"".join(f"  %w{j} = vector.extract %w[{j}] : vector<4xi32> -> i32 %r{j} = func.call @ds4_fp8_raw(%w{j}) : (i32) -> (vector<4xf16>){chr(10)}" for j in range(4))}  %lo = vector.concat<0> %r0, %r1 : vector<4xf16>, vector<4xf16> -> vector<8xf16> %hi = vector.concat<0> %r2, %r3 : vector<4xf16>, vector<4xf16> -> vector<8xf16>
  %r = vector.concat<0> %lo, %hi : vector<8xf16>, vector<8xf16> -> vector<16xf16> %sp = vector.splat %s : vector<16xf16>
  %o = vector.mulf %r, %sp : vector<16xf16>
  func.return %o : vector<16xf16>
}}

func.def inline @ds4_row_map(%origins: buffer, %row: index) -> (offset) {{
  %stride = index.constant 40 : offset %rb = index.assume %row [range(%row, 0, 2147483646)] : index
  %ro = index.scale %rb, %stride : index, offset -> offset %rec = buffer.view %origins[%ro] : buffer -> view<5xi64>
  %m64 = view.load %rec[4] : view<5xi64> -> i64 %mb = scalar.assume %m64 [range(%m64, 0, 9223372036854775807)] : i64 %m = index.cast %mb : i64 to offset
  func.return %m : offset
}}

func.def inline @ds4_page_of(%origins: buffer, %map: offset, %page: index, %blocks: index) -> (index) {{
  %c1 = index.constant 1 : index %last = index.sub %blocks, %c1 : index
  %pg = index.assume %page [range(%page, 0, %last), lt(%page, %blocks)] : index
  %mv = buffer.view %origins[%map] : buffer -> view<[%blocks]xi32> %p32 = view.load %mv[%pg] : view<[%blocks]xi32> -> i32
  %pb = scalar.assume %p32 [range(%p32, 0, 134217727)] : i32 %p = index.cast %pb : i32 to index
  func.return %p : index
}}

func.def inline @ds4_packed_at(%origins: buffer, %row: index, %j: index, %blocks: index, %base: index, %per_page: index, %row_bytes: offset) -> (offset) {{
  %bb = index.constant {BLOCK_BYTES} : offset
  %map = func.call @ds4_row_map(%origins, %row) : (buffer, index) -> (offset)
  %pg = index.div %j, %per_page : index %in = index.rem %j, %per_page : index
  %p = func.call @ds4_page_of(%origins, %map, %pg, %blocks) : (buffer, offset, index, index) -> (index)
  %a = index.scale %p, %bb : index, offset -> offset %b = index.scale %in, %row_bytes : index, offset -> offset
  %bi = index.assume %base [range(%base, 0, {BLOCK_BYTES - 1})] : index %bo = index.cast %bi : index to offset
  %ab = index.add %a, %b : offset %at = index.add %ab, %bo : offset
  func.return %at : offset
}}

func.def inline @ds4_window_base(%origins: buffer, %row: index, %start: index) -> (offset) {{
  %stride = index.constant 40 : offset %rb = index.assume %row [range(%row, 0, 2147483646)] : index %z = scalar.constant 0 : i64
  %ro = index.scale %rb, %stride : index, offset -> offset %rec = buffer.view %origins[%ro] : buffer -> view<5xi64>
  %rd = view.load %rec[0] : view<5xi64> -> i64 %wr = view.load %rec[1] : view<5xi64> -> i64 %fk = view.load %rec[3] : view<5xi64> -> i64
  %st = index.cast %start : index to i64 %at = scalar.cmpi eq, %st, %fk : i64 %pos = scalar.cmpi sgt, %st, %z : i64 %fork = scalar.andi %at, %pos : i1
  %s = scf.select %fork, %rd, %wr : i64 %sb = scalar.assume %s [range(%s, 0, 9223372036854775807)] : i64 %o = index.cast %sb : i64 to offset
  func.return %o : offset
}}
"""


def comp_at(out, j, ratio, ind=""):
    """%{out} (offset): the row of compressed entry %{j} of the source whose page offset is %plane."""
    return (f"{ind}%{out}_pp = index.constant {PAGE // ratio} : index %{out}_rb = index.constant {COMP_ROW} : offset\n"
            f"{ind}%{out} = func.call @ds4_packed_at(%origins, %row, {j}, %blocks, %plane, %{out}_pp, %{out}_rb) : (buffer, index, index, index, index, index, offset) -> (offset)\n")


def load(kind, out, at, chunk, ind=""):
    """%{out} (vector<16xf16>): values 16 chunk .. + 15 of the packed row at byte %at; kind "comp" or "window"."""
    return f"{ind}%{out} = func.call @ds4_load_{kind}(%arena, {at}, {chunk}) : (buffer, offset, index) -> (vector<16xf16>)\n"


def pack(codes, word, ind=""):
    """%{word}: 8 FP4 codes (i32 values) of consecutive row values."""
    s, cur = "", codes[0]
    for v in range(1, 8):
        at = 4 * (v // 2) + 16 * (v % 2)
        s += f"{ind}%{word}_k{v} = scalar.constant {at} : i32 %{word}_s{v} = scalar.shli {codes[v]}, %{word}_k{v} : i32 %{word}_o{v} = scalar.ori {cur}, %{word}_s{v} : i32\n"
        cur = f"%{word}_o{v}"
    return s + f"{ind}%{word} = scalar.addi {cur}, %i0 : i32\n"
