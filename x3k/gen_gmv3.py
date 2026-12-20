"""Grouped EXL3 matvec v3 (decode): fp16 byte-sum trick + dot2, constant-shift windows per rate (uniform per workgroup).

Per lane and tile: 3 words, a 32-bit funnel to the lane's first window (hi | mid | lo), 8 windows at constant offsets,
x = state * 0x83DCD12D, dot4(bytes(x), 1, 0x6400) = fp16 bits of 1024 + bytesum, dot2_f32_f16 against the f16-rounded x',
and sum(x') by a dot2 with ones. Column value = K_INV * (acc - 1534 * sum x').
Same contract as gen_moe2.gmv: part [S][J][n] = pre-output-Hadamard partials. Rates: k2 in RATES (runtime, uniform).
"""
import re

import gen_exl3 as gx
from gen_moe2 import _eid, _head, S1, E, KU
from gen_moe_x3 import _red4, NBW

RATES = (2, 3, 4, 5, 10, 12)


def _dj(k2, j):
    return (j * k2 + (j & 1)) // 2


def hash_fn(wave=64):
    """@x3_hash{wave}(state < 2^16) = state * MUL1 mod 2^32 in two full-rate instructions: the 24-bit product with MUL1's low half, then the
    state times its high half added to the upper 16 bits. Source-level multiplies become the quarter-rate v_mul_lo_u32."""
    v = "reg<amdgpu.vgpr>"
    return f"""
low.func.def inline target<amdgpu.gfx11.generic.core>(@x3_w{wave}) @x3_hash{wave}(%s: {v}) -> ({v}) {{
  %k = low.const<amdgpu.s_mov_b32> {{imm32 = {gx.MUL1 & 0xFFFF}}} : reg<amdgpu.sgpr>
  %p = low.op<amdgpu.v_mul_u32_u24>(%k, %s) : (reg<amdgpu.sgpr>, {v}) -> {v}
  %x = low.op<amdgpu.v_pk_mad_u16.broadcast_a.src1_lit>(%s, %p) {{imm32 = {gx.MUL1 >> 16 << 16}}} : ({v}, {v}) -> {v}
  low.return %x : {v}
}}
"""


def _windows(k2, ind, fast=True):
    """%wf (8 x f16(1024 + bytesum)) of the 8 states whose 16-bit windows start d_j bits into hi:mid:lo."""
    out = []
    regs = ("%hi", "%mid", "%lo")
    for j in range(8):
        d = _dj(k2, j)
        r, o = divmod(d, 32)
        if o <= 16:
            out.append(f"%st{j} = scalar.bitfield.extractu {regs[r]} {{offset = {16 - o}, width = 16}} : i32 -> i32")
        else:
            out.append(f"%wa{j} = scalar.bitfield.extractu {regs[r]} {{offset = 0, width = {32 - o}}} : i32 -> i32")
            out.append(f"%wb{j} = scalar.bitfield.extractu {regs[r + 1]} {{offset = {48 - o}, width = {o - 16}}} : i32 -> i32")
            out.append(f"%wc{j} = scalar.shli %wa{j}, %ic{o - 16} : i32 %st{j} = scalar.addi %wc{j}, %wb{j} : i32")
    out.append("%sv = vector.from_elements %st0, %st1, %st2, %st3, %st4, %st5, %st6, %st7 : vector<8xi32>")
    if fast:
        out[-1:] = [f"%hx{j} = low.invoke pure @x3_hash32(%st{j}) : (i32) -> (i32)" for j in range(8)]
        out.append("%hv = vector.from_elements %hx0, %hx1, %hx2, %hx3, %hx4, %hx5, %hx6, %hx7 : vector<8xi32>")
    else:
        out.append("%hv = vector.muli %sv, %vmul : vector<8xi32>")
    out.append("%hb = vector.bitcast %hv : vector<8xi32> to vector<32xi8>")
    out.append("%bs = vector.dot4i<u8u8> %hb, %ones8, %v6400 : vector<32xi8>, vector<32xi8>, vector<8xi32>")
    for j in range(8):
        out.append(f"%cbe{j} = index.constant {j} : index %be{j} = vector.extract %bs[%cbe{j}] : vector<8xi32> -> i32")
    for q in range(4):
        out.append(f"%bq{q} = scalar.fmai %be{2 * q + 1}, %i65536, %be{2 * q} : i32")
    out.append("%b4 = vector.from_elements %bq0, %bq1, %bq2, %bq3 : vector<4xi32>")
    out.append("%wf = vector.bitcast %b4 : vector<4xi32> to vector<8xf16>")
    return "".join(ind + ln + "\n" for ln in out)


def _shift_consts():
    return " ".join(f"%ic{c} = scalar.constant {c} : i32" for c in range(1, 33))


def _two_words(k2):
    """All 8 windows of the lane end inside the first 32 stream bits: two trellis words and one 64-bit shift suffice."""
    return _dj(k2, 7) + 16 <= 32


def _words(k2):
    if _two_words(k2):
        return f"""      %w0 = view.load %bw[%aw0] : view<[%nbw]xi32> -> i32 %w1 = view.load %bw[%aw1] : view<[%nbw]xi32> -> i32
      %w0x = scalar.extui %w0 : i32 to i64 %w1x = scalar.extui %w1 : i32 to i64
      %w0s = scalar.shli %w0x, %i64_32 : i64 %w01 = scalar.ori %w0s, %w1x : i64
      %w01s = scalar.shrui %w01, %sh64_{k2} : i64 %hi = scalar.trunci %w01s : i64 to i32
"""
    return f"""      %w0 = view.load %bw[%aw0] : view<[%nbw]xi32> -> i32 %w1 = view.load %bw[%aw1] : view<[%nbw]xi32> -> i32
      %w2 = view.load %bw[%aw2] : view<[%nbw]xi32> -> i32
      %h0 = scalar.shli %w0, %off{k2} : i32 %w1s = scalar.shrui %w1, %i1 : i32 %h1 = scalar.shrui %w1s, %roff{k2} : i32
      %hi = scalar.ori %h0, %h1 : i32
      %m0 = scalar.shli %w1, %off{k2} : i32 %w2s = scalar.shrui %w2, %i1 : i32 %m1 = scalar.shrui %w2s, %roff{k2} : i32
      %mid = scalar.ori %m0, %m1 : i32
      %lo = scalar.shli %w2, %off{k2} : i32
"""


def _loop(k2, tk, tn, J, m, ind, f16x=False, quads=False):
    return _sfx(_loop0(k2, tk, tn, J, m, ind, f16x, quads), k2)


_KEEP = {"%xv", "%ofso", "%wbuf", "%c4o", "%i65536", "%nbw", "%ctn", "%nt", "%ofs", "%kt0", "%kt1", "%c0", "%c1", "%c2", "%r0", "%r2", "%li", "%i1", "%i5",
         "%i31", "%iffff", "%vmul", "%ones8", "%v6400", "%onesh", "%z4"}


def _sfx(text, k2):
    defs = set(re.findall(r"(%[A-Za-z_][A-Za-z0-9_]*) = ", text)) | set(re.findall(r"(%[A-Za-z_][A-Za-z0-9_]*)(?:, %[A-Za-z_0-9]+)* = ", text))
    defs |= set(re.findall(r"scf\.for (%[A-Za-z_0-9]+) = ", text))
    defs |= set(re.findall(r"\((%[A-Za-z_0-9]+) = %z4", text)) | set(re.findall(r", (%[A-Za-z_0-9]+) = %z4", text))
    for d in sorted(defs, key=len, reverse=True):
        if d in _KEEP or d.startswith("%af") or d.startswith("%sf") or d.startswith("%ic"):
            continue
        text = re.sub(re.escape(d) + r"(?![A-Za-z0-9_])", d + f"__{k2}", text)
    return text


def _loop0(k2, tk, tn, J, m, ind, f16x=False, quads=False):
    """The tile loop for rate k2 (constant). Yields per token: vector<4xf32> acc and vector<4xf32> sum-x accumulator.
    f16x: x is f16 ([J][tk][16]) and the sum-x accumulator is passed through (the caller corrects with its own sum).
    quads (wave64 callers, f16x, see hash_fn): the lane's four x of a tile are stored together, at %rq of the member's rows
    (gen_moert._store_rows; byte offset %xo{t}), and trellis rows are byte offsets, so a loop step computes no address in vector
    registers."""
    tw = 4 * k2
    first0 = k2 // 2 - 16 + 128 * k2
    inits = ", ".join(f"%a{t} = %z4, %sx{t} = %z4" for t in range(m))
    tys = ", ".join(["vector<4xf32>"] * (2 * m))
    res = ", ".join(f"%af{t}_{k2}, %sf{t}_{k2}" for t in range(m))
    toks = []
    for t in range(m):
        if quads:
            toks.append(f"""      %xt{t} = index.add %xo{t}, %kxo : offset %xv{t} = buffer.view %xr[%xt{t}] : buffer -> view<16xf16> %xh{t} = vector.load %xv{t}[%rq] : view<16xf16> -> vector<4xf16>
      %x8{t} = vector.concat<0> %xh{t}, %xh{t} : vector<4xf16>, vector<4xf16> -> vector<8xf16>
      %an{t} = vector.dot2f %wf, %x8{t}, %a{t} : vector<8xf16>, vector<8xf16>, vector<4xf32>
      %sn{t} = vector.addf %sx{t}, %z4 : vector<4xf32>""")
            continue
        if f16x:
            toks.append(f"""      %xa{t} = vector.load %xv[%jrow{t}, %kt, %r0] : view<{J}x{tk}x16xf16> -> vector<2xf16>
      %xb{t} = vector.load %xv[%jrow{t}, %kt, %r2] : view<{J}x{tk}x16xf16> -> vector<2xf16>
      %xh{t} = vector.concat<0> %xa{t}, %xb{t} : vector<2xf16>, vector<2xf16> -> vector<4xf16>
      %x8{t} = vector.concat<0> %xh{t}, %xh{t} : vector<4xf16>, vector<4xf16> -> vector<8xf16>
      %an{t} = vector.dot2f %wf, %x8{t}, %a{t} : vector<8xf16>, vector<8xf16>, vector<4xf32>
      %sn{t} = vector.addf %sx{t}, %z4 : vector<4xf32>""")
            continue
        toks.append(f"""      %xa{t} = vector.load %xv[%jrow{t}, %kt, %r0] : view<{J}x{tk}x16xf32> -> vector<2xf32>
      %xb{t} = vector.load %xv[%jrow{t}, %kt, %r2] : view<{J}x{tk}x16xf32> -> vector<2xf32>
      %xq{t} = vector.concat<0> %xa{t}, %xb{t} : vector<2xf32>, vector<2xf32> -> vector<4xf32>
      %xh{t} = vector.fptrunc %xq{t} : vector<4xf32> to vector<4xf16>
      %x8{t} = vector.concat<0> %xh{t}, %xh{t} : vector<4xf16>, vector<4xf16> -> vector<8xf16>
      %an{t} = vector.dot2f %wf, %x8{t}, %a{t} : vector<8xf16>, vector<8xf16>, vector<4xf32>
      %sn{t} = vector.dot2f %x8{t}, %onesh, %sx{t} : vector<8xf16>, vector<8xf16>, vector<4xf32>""")
    yld = ", ".join(f"%an{t}, %sn{t}" for t in range(m))
    pre = ""
    row = f"""      %rowi = index.mul %kt, %tstr_{k2} : index
      %rowb = index.assume %rowi [range(%rowi, 0, {NBW - 1})] : index
      %rowo = index.scale %rowb, %c4o : index, offset -> offset
"""
    if quads:
        pre = f"{ind}%tsb_{k2} = scalar.constant {4 * tw * tn} : i32 %xsb_{k2} = scalar.constant 32 : i32\n"
        row = f"""      %kt32 = index.cast %kt : index to i32 %row32 = scalar.muli %kt32, %tsb_{k2} : i32 %rowi = index.cast %row32 : i32 to index
      %rowb = index.assume %rowi [range(%rowi, 0, {4 * tw * tn * tk})] : index %rowc = index.cast %rowb : index to offset %rowo = index.add %ofso, %rowc : offset
      %kx32 = scalar.muli %kt32, %xsb_{k2} : i32 %kxi = index.cast %kx32 : i32 to index
      %kxb = index.assume %kxi [range(%kxi, 0, {32 * tk})] : index %kxo = index.cast %kxb : index to offset
"""
    return f"""{ind}%k2c{k2} = index.constant {tw} : index
{ind}%fa{k2} = scalar.muli %li, %ik{4 * k2} : i32 %first{k2} = scalar.addi %fa{k2}, %if{k2} : i32
{ind}%wd{k2} = scalar.shrui %first{k2}, %i5 : i32 %off{k2} = scalar.andi %first{k2}, %i31 : i32
{ind}%roff{k2} = scalar.subi %i31, %off{k2} : i32
{ind}%i64_32 = scalar.constant 32 : i64 %offx{k2} = scalar.extui %off{k2} : i32 to i64 %sh64_{k2} = scalar.subi %i64_32, %offx{k2} : i64
{ind}%wdi{k2}r = index.cast %wd{k2} : i32 to index %wdi{k2} = index.assume %wdi{k2}r [range(%wdi{k2}r, 0, 512)] : index
{ind}%wo0_{k2} = index.rem %wdi{k2}, %k2c{k2} : index
{ind}%wo1p{k2} = index.add %wdi{k2}, %c1 : index %wo1_{k2} = index.rem %wo1p{k2}, %k2c{k2} : index
{ind}%wo2p{k2} = index.add %wdi{k2}, %c2 : index %wo2_{k2} = index.rem %wo2p{k2}, %k2c{k2} : index
{ind}%tnb_{k2} = index.mul %nt, %k2c{k2} : index %tbase_{k2} = index.add %tnb_{k2}, {"%c0" if quads else "%ofs"} : index
{ind}%tstr_{k2} = index.mul %ctn, %k2c{k2} : index
{ind}%la0r_{k2} = index.add %tbase_{k2}, %wo0_{k2} : index %la0_{k2} = index.assume %la0r_{k2} [range(%la0r_{k2}, 0, {NBW - 1})] : index
{ind}%la1r_{k2} = index.add %tbase_{k2}, %wo1_{k2} : index %la1_{k2} = index.assume %la1r_{k2} [range(%la1r_{k2}, 0, {NBW - 1})] : index
{ind}%la2r_{k2} = index.add %tbase_{k2}, %wo2_{k2} : index %la2_{k2} = index.assume %la2r_{k2} [range(%la2r_{k2}, 0, {NBW - 1})] : index
{pre}{ind}{res} = scf.for %kt_r = [%kt0 to %kt1 step %c1]({inits} : {tys}) -> ({tys}) pipeline(%c2) {{
      %kt = index.assume %kt_r [range(%kt_r, 0, {tk - 1})] : index
{row}      %bw = buffer.view %wbuf[%rowo] : buffer -> view<[%nbw]xi32>
      %aw0 = index.add %la0_{k2}, %c0 : index %aw1 = index.add %la1_{k2}, %c0 : index %aw2 = index.add %la2_{k2}, %c0 : index
{_words(k2)}{_windows(k2, "      ")}{chr(10).join(toks)}
      scf.yield {yld} : {tys}
{ind}}}
"""


def gmv3(n, k, stage, m, splits, rates=RATES):
    """stage 'gu': J = 2P jobs (expert of pair j // 2, matrix j % 2); 'dn': J = P (w2); 'dense': J = m jobs of one matrix
    (table row 0, cols 0/1), x row j."""
    P = m * S1
    J = {"gu": 2 * P, "dn": P, "dense": m}[stage]
    tk, tn = k // 16, n // 16
    per = (tk + splits - 1) // splits
    name = f"x3g_{stage}_n{n}_k{k}_m{m}_s{splits}"
    if stage == "dense":
        sel = "  %eid = index.constant 0 : index %col_off = index.constant 0 : index %col_k2 = index.constant 1 : index\n"
        jrows = "".join(f"  %jrow{t} = index.constant {t} : index\n" for t in range(m))
        mjobs = 1
    else:
        pair = "%pairj" if stage == "gu" else "%job"
        sel = "  %pairj = index.div %job, %c2 : index\n" + _eid(m, pair) + (
            "  %wsel = index.rem %job, %c2 : index\n  %col_off = index.mul %wsel, %c2 : index %col_k2 = index.add %col_off, %c1 : index\n"
            if stage == "gu" else "  %col_off = index.constant 4 : index %col_k2 = index.constant 5 : index\n")
        jrows = "  %jrow0 = index.add %job, %c0 : index\n"
        mjobs = J
    mm = m if stage == "dense" else 1
    tconsts = " ".join(f"%ik{4 * r} = scalar.constant {4 * r} : i32 %if{r} = scalar.constant {r // 2 - 16 + 128 * r} : i32"
                       for r in rates)
    branches = []
    for i, r in enumerate(rates):
        branches.append((r, _loop(r, tk, tn, J, mm, "    ")))
    # nested scf.if chain on the runtime rate; each branch yields the per-token results
    tys = ", ".join(["vector<4xf32>"] * (2 * mm))

    def names(r):
        return [f"%af{t}_{r}" for t in range(mm) for _ in (0,)] and [x for t in range(mm) for x in (f"%af{t}_{r}", f"%sf{t}_{r}")]

    def chain(i, ind):
        r, body = branches[i]
        if i == len(branches) - 1:
            return body, names(r)
        res = [f"%R{i}_{q}" for q in range(2 * mm)]
        inner, inner_names = chain(i + 1, ind + "  ")
        text = (f"{ind}%is{r} = scalar.cmpi eq, %k2v, %ir{r} : i32\n"
                f"{ind}{', '.join(res)} = scf.if %is{r} -> ({tys}) {{\n{body}{ind}  scf.yield {', '.join(names(r))} : {tys}\n"
                f"{ind}}} else {{\n{inner}{ind}  scf.yield {', '.join(inner_names)} : {tys}\n{ind}}}\n")
        return text, res

    CH = chain(0, "  ")
    outmap = "".join(f"  %A{t} = vector.addf {CH[1][2 * t]}, %z4 : vector<4xf32>\n  %SX{t} = vector.addf {CH[1][2 * t + 1]}, %z4 : vector<4xf32>\n" for t in range(mm))
    rconsts = " ".join(f"%ir{r} = scalar.constant {r} : i32" for r in rates)
    outs = ", ".join(f"%A{t}, %SX{t}" for t in range(mm))
    fin = []
    for t in range(mm):
        fin.append(f"""  %A{t}c0a = vector.extract %A{t}[%c0] : vector<4xf32> -> f32 %A{t}c0b = vector.extract %A{t}[%c1] : vector<4xf32> -> f32
  %A{t}c1a = vector.extract %A{t}[%c2] : vector<4xf32> -> f32 %A{t}c1b = vector.extract %A{t}[%c3] : vector<4xf32> -> f32
  %S{t}a = vector.extract %SX{t}[%c0] : vector<4xf32> -> f32 %S{t}b = vector.extract %SX{t}[%c1] : vector<4xf32> -> f32
  %c0s{t} = scalar.addf %A{t}c0a, %A{t}c0b : f32 %c1s{t} = scalar.addf %A{t}c1a, %A{t}c1b : f32 %sxs{t} = scalar.addf %S{t}a, %S{t}b : f32
{_red4(f"%c0s{t}", f"r0_{t}")}{_red4(f"%c1s{t}", f"r1_{t}")}{_red4(f"%sxs{t}", f"rs_{t}")}  %corr{t} = scalar.mulf %rs_{t}, %f1534 : f32
  %d0_{t} = scalar.subf %r0_{t}, %corr{t} : f32 %d1_{t} = scalar.subf %r1_{t}, %corr{t} : f32
  %y0_{t} = scalar.mulf %d0_{t}, %fkinv : f32 %y1_{t} = scalar.mulf %d1_{t}, %fkinv : f32""")
    stores = []
    for t in range(mm):
        jr = f"%jrow{t}"
        stores.append(f"    view.store %y0_{t}, %pv[%ks, {jr}, %pc0] : f32, view<{splits}x{J}x{n}xf32>")
        stores.append(f"    view.store %y1_{t}, %pv[%ks, {jr}, %pc1] : f32, view<{splits}x{J}x{n}xf32>")
    return _head(name, (n // 128, mjobs, splits), ["xr", "idx", "blob", "table", "part"], ["xr", "idx", "blob", "table", "part"]) + f"""  %iffff = scalar.constant 65535 : i32 %i5 = scalar.constant 5 : i32 %i31 = scalar.constant 31 : i32
  {_shift_consts()}
  {tconsts} {rconsts}
  %vmul = vector.splati {gx.MUL1 - (1 << 32)} : vector<8xi32>
  %ones8 = vector.splati 1 : vector<32xi8> %v6400 = vector.splati 25600 : vector<8xi32>
  %onesh = vector.splatf 1.0 : vector<8xf16> %z4 = vector.splatf 0.0 : vector<4xf32>
  %f1534 = scalar.constant 1534.0 : f32 %fkinv = scalar.constant {gx.KINV!r} : f32
  %nb_r = kernel.workgroup.id<x> : index %nb = index.assume %nb_r [range(%nb_r, 0, {n // 128 - 1})] : index
  %job_r = kernel.workgroup.id<y> : index %job = index.assume %job_r [range(%job_r, 0, {mjobs - 1})] : index
  %ks_r = kernel.workgroup.id<z> : index %ks = index.assume %ks_r [range(%ks_r, 0, {splits - 1})] : index
{sel}{jrows}  %tbv = buffer.view %table[%o0] : buffer -> view<{E + 1}x8xi32>
  %of32 = view.load %tbv[%eid, %col_off] : view<{E + 1}x8xi32> -> i32 %k2v = view.load %tbv[%eid, %col_k2] : view<{E + 1}x8xi32> -> i32
  %ofs = index.cast %of32 : i32 to index
  %li = index.cast %lane : index to i32
  %nbw = index.constant {NBW} : index
  %bw = buffer.view %blob[%o0] : buffer -> view<[%nbw]xi32>
  %l4 = index.rem %lane, %c4 : index %ld4 = index.div %lane, %c4 : index
  %r0 = index.mul %l4, %c2 : index %r2 = index.add %r0, %c8 : index
  %col0 = index.madd %wave, %c16, %ld4 : index %col1 = index.add %col0, %c8 : index
  %nt = index.madd %nb, %c8, %wave : index
  %ctn = index.constant {tn} : index %ctk = index.constant {tk} : index %cper = index.constant {per} : index
  %xv = buffer.view %xr[%o0] : buffer -> view<{J}x{tk}x16xf32>
  %kt0 = index.mul %ks, %cper : index
  %kt1_r = index.add %kt0, %cper : index %kt1 = index.min %kt1_r, %ctk : index
{CH[0]}{outmap}{chr(10).join(fin)}
  %w0l = index.cmp eq, %l4, %c0 : index
  scf.if %w0l {{
    %pv = buffer.view %part[%o0] : buffer -> view<{splits}x{J}x{n}xf32>
    %cb = index.mul %nb, %c128 : index
    %pc0 = index.add %cb, %col0 : index %pc1 = index.add %cb, %col1 : index
{chr(10).join(stores)}
  }}
  kernel.return
}}
"""
