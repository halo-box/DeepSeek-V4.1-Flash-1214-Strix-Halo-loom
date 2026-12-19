"""Grouped EXL3 MoE decode kernels (gfx1151): routed experts at mixed rates + the shared expert, one launch per stage.

Packed layer (x3k/pack.py): one i32 trellis blob for the layer's experts and the shared expert (expert E), each matrix's tiles
[K/16][N/16][4 k2] at a word offset; table i32 [E+1][8] = (off w1, k2 w1, off w3, k2 w3, off w2, k2 w2, 0, 0);
suh13 f16 [E+1][2][H], svh13 f16 [E+1][2][I], suh2 f16 [E+1][I], svh2 f16 [E+1][H].
Pairs p = token * (KU + 1) + slot: slot < KU is routed expert idx[token][slot] with weight wts[token][slot], slot KU is the
shared expert with weight 1.

  x3_moe_gu_m{M}(x f32 [M][H], idx i32 [M][KU], wts f32 [M][KU], blob, table, suh13, svh13, h f32 [M*(KU+1)][I])
      h = silu(min(g, L)) * clamp(u, -L, L) * weight, g = w1 x, u = w3 x
  x3_moe_down_m{M}(h, idx, blob, table, suh2, svh2, part f32 [M*(KU+1)][H])       part = w2 h
  x3_moe_sum_m{M}(part, y f32 [M][H])                                              y = sum of the KU + 1 slots, in slot order
"""
import gen_exl3 as gx

H, I, E, KU = 5120, 2304, 384, 6
LIMIT = 10.0
NBW = (1 << 30) - 1   # words of the largest weight buffer a kernel addresses (4 GB); a target layer's expert blob holds 664 M


def _indent(text, ind):
    return "".join(ind + ln + "\n" if ln.strip() else "\n" for ln in text.rstrip("\n").split("\n"))


def _consts(m):
    j = "".join(f"  %ij{j} = scalar.constant {j} : i32 %ip{j} = scalar.constant {j & 1} : i32\n" for j in range(1, 8))
    return gx.CONSTS + f"""  %i48 = scalar.constant 48 : i32 %i80 = scalar.constant 80 : i32 %iffff = scalar.constant 65535 : i32
  %imul = scalar.constant {gx.MUL1 - (1 << 32)} : i32 %l32 = scalar.constant 32 : i64
  %ones8 = vector.splati 1 : vector<32xi8> %zi8 = vector.splati 0 : vector<8xi32>
  %v510 = vector.splatf 510.0 : vector<8xf32> %vkinv = vector.splatf {gx.KINV!r} : vector<8xf32>
  %i5 = scalar.constant 5 : i32 %i31 = scalar.constant 31 : i32 %i128 = scalar.constant 128 : i32
  %im16 = scalar.constant -16 : i32 %m = index.constant {m} : index
{j}"""


def _lane_rt(k2v, s, ind="  "):
    """Lane start words %wo0..2{s} (index, mod tile words) and window shifts for a runtime rate {k2v} (i32)."""
    out = [f"%k2x4{s} = scalar.shli {k2v}, %i2 : i32",
           f"%fa{s} = scalar.muli %li, %k2x4{s} : i32 %k2h{s} = scalar.shrui {k2v}, %i1 : i32 %k2r{s} = scalar.muli {k2v}, %i128 : i32",
           f"%fb{s} = scalar.addi %fa{s}, %k2h{s} : i32 %fc{s} = scalar.addi %fb{s}, %k2r{s} : i32 %first{s} = scalar.addi %fc{s}, %im16 : i32",
           f"%wd{s} = scalar.shrui %first{s}, %i5 : i32 %off{s} = scalar.andi %first{s}, %i31 : i32",
           f"%tw{s}r = index.cast %k2x4{s} : i32 to index %tw{s} = index.assume %tw{s}r [range(%tw{s}r, 8, 64)] : index",
           f"%wdi{s}r = index.cast %wd{s} : i32 to index %wdi{s} = index.assume %wdi{s}r [range(%wdi{s}r, 0, 512)] : index",
           f"%wo0{s} = index.rem %wdi{s}, %tw{s} : index",
           f"%wo1p{s} = index.add %wdi{s}, %c1 : index %wo1{s} = index.rem %wo1p{s}, %tw{s} : index",
           f"%wo2p{s} = index.add %wdi{s}, %c2 : index %wo2{s} = index.rem %wo2p{s}, %tw{s} : index",
           f"%sp0{s} = scalar.addi %off{s}, %i0 : i32"]
    for j in range(1, 8):
        out.append(f"%dm{j}{s} = scalar.muli {k2v}, %ij{j} : i32 %dp{j}{s} = scalar.addi %dm{j}{s}, %ip{j} : i32")
        out.append(f"%d{j}{s} = scalar.shrui %dp{j}{s}, %i1 : i32 %sp{j}{s} = scalar.addi %off{s}, %d{j}{s} : i32")
    for j in range(8):
        out.append(f"%useb{j}{s} = scalar.cmpi sgt, %sp{j}{s}, %i48 : i32")
        out.append(f"%sha{j}{s} = scalar.subi %i48, %sp{j}{s} : i32 %shb{j}{s} = scalar.subi %i80, %sp{j}{s} : i32")
        out.append(f"%sha64_{j}{s} = scalar.extui %sha{j}{s} : i32 to i64 %shb64_{j}{s} = scalar.extui %shb{j}{s} : i32 to i64")
    return "".join(ind + ln + "\n" for ln in out)


def _decode8_rt(s, w, ind):
    out = [f"%a64h{s} = scalar.extui {w}0 : i32 to i64 %a64l{s} = scalar.extui {w}1 : i32 to i64 %b64l{s} = scalar.extui {w}2 : i32 to i64",
           f"%a64s{s} = scalar.shli %a64h{s}, %l32 : i64 %A{s} = scalar.ori %a64s{s}, %a64l{s} : i64",
           f"%b64s{s} = scalar.shli %a64l{s}, %l32 : i64 %B{s} = scalar.ori %b64s{s}, %b64l{s} : i64"]
    for j in range(8):
        out.append(f"%ra{j}{s} = scalar.shrui %A{s}, %sha64_{j}{s} : i64 %rb{j}{s} = scalar.shrui %B{s}, %shb64_{j}{s} : i64")
        out.append(f"%rr{j}{s} = scf.select %useb{j}{s}, %rb{j}{s}, %ra{j}{s} : i64")
        out.append(f"%t{j}{s} = scalar.trunci %rr{j}{s} : i64 to i32 %st{j}{s} = scalar.andi %t{j}{s}, %iffff : i32")
        out.append(f"%h{j}{s} = scalar.muli %st{j}{s}, %imul : i32")
    hs = ", ".join(f"%h{j}{s}" for j in range(8))
    out += [f"%hv{s} = vector.from_elements {hs} : vector<8xi32>",
            f"%hb{s} = vector.bitcast %hv{s} : vector<8xi32> to vector<32xi8>",
            f"%bs{s} = vector.dot4i<u8u8> %hb{s}, %ones8, %zi8 : vector<32xi8>, vector<32xi8>, vector<8xi32>",
            f"%bsf{s} = vector.sitofp %bs{s} : vector<8xi32> to vector<8xf32>",
            f"%bsc{s} = vector.subf %bsf{s}, %v510 : vector<8xf32>",
            f"%val{s} = vector.mulf %bsc{s}, %vkinv : vector<8xf32>"]
    return "".join(ind + ln + "\n" for ln in out)


def _tile_words(s, kt, nt, ctn, ofs, ind):
    """Load the lane's 3 words of tile (kt, nt) of matrix set {s} (row stride ctn tiles, word offset ofs) from %bw."""
    return "".join(ind + ln + "\n" for ln in [
        f"%tsa{s} = index.mul {kt}, {ctn} : index %tsb{s} = index.add %tsa{s}, {nt} : index",
        f"%tsc{s} = index.mul %tsb{s}, %tw{s} : index %tb{s} = index.add %tsc{s}, {ofs} : index",
        f"%aw0{s}r = index.add %tb{s}, %wo0{s} : index %aw1{s}r = index.add %tb{s}, %wo1{s} : index %aw2{s}r = index.add %tb{s}, %wo2{s} : index",
        f"%aw0{s} = index.assume %aw0{s}r [range(%aw0{s}r, 0, {NBW - 1})] : index",
        f"%aw1{s} = index.assume %aw1{s}r [range(%aw1{s}r, 0, {NBW - 1})] : index",
        f"%aw2{s} = index.assume %aw2{s}r [range(%aw2{s}r, 0, {NBW - 1})] : index",
        f"%w{s}0 = view.load %bw[%aw0{s}] : view<[%nbw]xi32> -> i32 %w{s}1 = view.load %bw[%aw1{s}] : view<[%nbw]xi32> -> i32",
        f"%w{s}2 = view.load %bw[%aw2{s}] : view<[%nbw]xi32> -> i32"])


def _dot(s, xrow, k, ind):
    """%p{s}0n / %p{s}1n: the lane's two column partials += x'[xrow][kt*16 + r0, r0+1, r2, r2+1] . %val{s}."""
    return "".join(ind + ln + "\n" for ln in [
        f"%kb{s} = index.mul %kt, %c16 : index %e0{s} = index.add %kb{s}, %r0 : index %e2{s} = index.add %kb{s}, %r2 : index",
        f"%xa{s} = vector.load %xlf[{xrow}, %e0{s}] : view<2x{k}xf32> -> vector<2xf32>",
        f"%xb{s} = vector.load %xlf[{xrow}, %e2{s}] : view<2x{k}xf32> -> vector<2xf32>",
        f"%xq{s} = vector.concat<0> %xa{s}, %xb{s} : vector<2xf32>, vector<2xf32> -> vector<4xf32>",
        f"%xx{s} = vector.concat<0> %xq{s}, %xq{s} : vector<4xf32>, vector<4xf32> -> vector<8xf32>",
        f"%pr{s} = vector.mulf %xx{s}, %val{s} : vector<8xf32>",
        f"%plo{s} = vector.slice %pr{s}[0] : vector<8xf32> -> vector<4xf32> %phi{s} = vector.slice %pr{s}[4] : vector<8xf32> -> vector<4xf32>",
        f"%p{s}0n = vector.reduce<addf> %plo{s}, %p{s}0 : vector<4xf32>, f32 %p{s}1n = vector.reduce<addf> %phi{s}, %p{s}1 : vector<4xf32>, f32"])


def _red4(a, out):
    return f"""  %{out}_q1, %{out}__1 = kernel.subgroup.shuffle<xor> {a}, %i1, %i32w : f32, i32, i32
  %{out}_s1 = scalar.addf {a}, %{out}_q1 : f32
  %{out}_q2, %{out}__2 = kernel.subgroup.shuffle<xor> %{out}_s1, %i2, %i32w : f32, i32, i32
  %{out} = scalar.addf %{out}_s1, %{out}_q2 : f32
"""


def _pair_head(m):
    return f"""  %pair_r = kernel.workgroup.id<y> : index
  %pair = index.assume %pair_r [range(%pair_r, 0, {m * (KU + 1) - 1})] : index
  %cku1 = index.constant {KU + 1} : index %cku = index.constant {KU} : index %ckum = index.constant {KU - 1} : index
  %tok_r = index.div %pair, %cku1 : index %tok = index.assume %tok_r [range(%tok_r, 0, {m - 1})] : index
  %slot = index.rem %pair, %cku1 : index
  %routed = index.cmp ult, %slot, %cku : index
  %slot_c = index.min %slot, %ckum : index
  %idv = buffer.view %idx[%o0] : buffer -> view<{m}x{KU}xi32>
  %eid32 = view.load %idv[%tok, %slot_c] : view<{m}x{KU}xi32> -> i32
  %eidr = index.cast %eid32 : i32 to index
  %ce = index.constant {E} : index
  %eid_s = scf.select %routed, %eidr, %ce : index
  %eid = index.assume %eid_s [range(%eid_s, 0, {E})] : index
  %tbv = buffer.view %table[%o0] : buffer -> view<{E + 1}x8xi32>
  %li = index.cast %lane : index to i32
  %nbw = index.constant {NBW} : index
  %bw = buffer.view %blob[%o0] : buffer -> view<[%nbw]xi32>
  %l4 = index.rem %lane, %c4 : index %ld4 = index.div %lane, %c4 : index
  %r0 = index.mul %l4, %c2 : index %r2 = index.add %r0, %c8 : index
  %col0 = index.madd %wave, %c16, %ld4 : index %col1 = index.add %col0, %c8 : index
"""


def _rotate(src, srow, suhv, suhrow_expr, k, which_expr, nmat, ind="  "):
    """Waves write H128(src[srow] * suh) / sqrt(128) into %xl rows (nmat of them: block q of matrix q // nb)."""
    nb = k // 128
    return f"""{ind}%cnbr = index.constant {nb} : index %cnbt = index.constant {nmat * nb} : index
{ind}scf.for %rq_r = [%wave to %cnbt step %c8] {{
{ind}  %rq = index.assume %rq_r [range(%rq_r, 0, {nmat * nb - 1})] : index
{ind}  %which = index.div %rq, %cnbr : index %rb = index.rem %rq, %cnbr : index
{ind}  %srow = {suhrow_expr}
{ind}  %xi = vector.load {src}[{srow}, %rb, %lane, %c0] : view<{'{'}SRCSHAPE{'}'}x{nb}x32x4xf32> -> vector<4xf32>
{ind}  %su16 = vector.load {suhv}[%srow, %rb, %lane, %c0] : view<{'{'}SUHROWS{'}'}x{nb}x32x4xf16> -> vector<4xf16>
{ind}  %su = vector.extf %su16 : vector<4xf16> to vector<4xf32>
{ind}  %xs = vector.mulf %xi, %su : vector<4xf32>
{_indent(gx._h128("%xs", "hr", "%lane"), ind)}{ind}  vector.store %hr, %xl[%which, %rb, %lane, %c0] : vector<4xf32>, view<2x{nb}x32x4xf32>
{ind}}}
{ind}kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
"""


def gu(m):
    name = f"x3_moe_gu_m{m}"
    tk, tn, nbh, nbi = H // 16, I // 16, H // 128, I // 128
    rot = _rotate("%xv", "%tok", "%sv2r", "index.madd %eid, %c2, %which : index", H, None, 2)
    rot = rot.replace("{SRCSHAPE}", str(m)).replace("{SUHROWS}", str(2 * (E + 1)))
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}() {{
  %c1 = index.constant 1 : index %cn = index.constant {nbi} : index %cp = index.constant {m * (KU + 1)} : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%cn, %cp, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%x_arg: buffer, %idx_arg: buffer, %wts_arg: buffer, %blob_arg: buffer, %table_arg: buffer, %suh_arg: buffer,
          %svh_arg: buffer, %h_arg: buffer) {{
  %x, %idx, %wts, %blob, %table, %suh, %svh, %hout = buffer.assume.noalias %x_arg, %idx_arg, %wts_arg, %blob_arg, %table_arg, %suh_arg, %svh_arg, %h_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer
{_consts(m)}  %nb_r = kernel.workgroup.id<x> : index %nb = index.assume %nb_r [range(%nb_r, 0, {nbi - 1})] : index
{_pair_head(m)}  %ofg32 = view.load %tbv[%eid, %c0] : view<{E + 1}x8xi32> -> i32 %k2g32 = view.load %tbv[%eid, %c1] : view<{E + 1}x8xi32> -> i32
  %ofu32 = view.load %tbv[%eid, %c2] : view<{E + 1}x8xi32> -> i32 %k2u32 = view.load %tbv[%eid, %c3] : view<{E + 1}x8xi32> -> i32
  %ofg = index.cast %ofg32 : i32 to index %ofu = index.cast %ofu32 : i32 to index
  %ol = index.constant {2 * H * 4 + 2 * 128 * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %xl = buffer.view %lds[%o0] : buffer -> view<2x{nbh}x32x4xf32>
  %xlf = buffer.view %lds[%o0] : buffer -> view<2x{H}xf32>
  %ocol = index.constant {2 * H * 4} : offset
  %ylds = buffer.view %lds[%ocol] : buffer -> view<2x128xf32>
  %ylds4 = buffer.view %lds[%ocol] : buffer -> view<2x32x4xf32>
  %xv = buffer.view %x[%o0] : buffer -> view<{m}x{nbh}x32x4xf32>
  %sv2r = buffer.view %suh[%o0] : buffer -> view<{2 * (E + 1)}x{nbh}x32x4xf16>
{rot}  %nt = index.madd %nb, %c8, %wave : index
  %ctk = index.constant {tk} : index %ctn = index.constant {tn} : index
{_lane_rt("%k2g32", "g")}{_lane_rt("%k2u32", "u")}  %pg0f, %pg1f, %pu0f, %pu1f = scf.for %kt_r = [%c0 to %ctk step %c1](%pg0 = %zf, %pg1 = %zf, %pu0 = %zf, %pu1 = %zf : f32, f32, f32, f32) -> (f32, f32, f32, f32) {{
    %kt = index.assume %kt_r [range(%kt_r, 0, {tk - 1})] : index
{_tile_words("g", "%kt", "%nt", "%ctn", "%ofg", "    ")}{_tile_words("u", "%kt", "%nt", "%ctn", "%ofu", "    ")}{_decode8_rt("g", "%wg", "    ")}{_decode8_rt("u", "%wu", "    ")}{_dot("g", "%c0", H, "    ")}{_dot("u", "%c1", H, "    ")}    scf.yield %pg0n, %pg1n, %pu0n, %pu1n : f32, f32, f32, f32
  }}
{_red4("%pg0f", "fg0")}{_red4("%pg1f", "fg1")}{_red4("%pu0f", "fu0")}{_red4("%pu1f", "fu1")}  %w0l = index.cmp eq, %l4, %c0 : index
  scf.if %w0l {{
    view.store %fg0, %ylds[%c0, %col0] : f32, view<2x128xf32>
    view.store %fg1, %ylds[%c0, %col1] : f32, view<2x128xf32>
    view.store %fu0, %ylds[%c1, %col0] : f32, view<2x128xf32>
    view.store %fu1, %ylds[%c1, %col1] : f32, view<2x128xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %is_w0 = index.cmp eq, %wave, %c0 : index
  scf.if %is_w0 {{
    %eg = vector.load %ylds4[%c0, %lane, %c0] : view<2x32x4xf32> -> vector<4xf32>
    %eu = vector.load %ylds4[%c1, %lane, %c0] : view<2x32x4xf32> -> vector<4xf32>
    %svv = buffer.view %svh[%o0] : buffer -> view<{2 * (E + 1)}x{nbi}x32x4xf16>
    %e2 = index.mul %eid, %c2 : index %e2u = index.add %e2, %c1 : index
    %svg16 = vector.load %svv[%e2, %nb, %lane, %c0] : view<{2 * (E + 1)}x{nbi}x32x4xf16> -> vector<4xf16>
    %svu16 = vector.load %svv[%e2u, %nb, %lane, %c0] : view<{2 * (E + 1)}x{nbi}x32x4xf16> -> vector<4xf16>
    %svg = vector.extf %svg16 : vector<4xf16> to vector<4xf32>
    %svu = vector.extf %svu16 : vector<4xf16> to vector<4xf32>
{_indent(gx._h128("%eg", "hg", "%lane"), "  ")}{_indent(gx._h128("%eu", "hu", "%lane"), "  ")}    %g = vector.mulf %hg, %svg : vector<4xf32>
    %u = vector.mulf %hu, %svu : vector<4xf32>
    %lim = vector.splatf {LIMIT!r} : vector<4xf32> %nlim = vector.splatf {-LIMIT!r} : vector<4xf32>
    %gc = vector.minnumf %g, %lim : vector<4xf32>
    %uc0 = vector.maxnumf %u, %nlim : vector<4xf32> %uc = vector.minnumf %uc0, %lim : vector<4xf32>
    %sg = vector.logisticf<afn> %gc : vector<4xf32>
    %sl = vector.mulf %gc, %sg : vector<4xf32>
    %act = vector.mulf %sl, %uc : vector<4xf32>
    %wtv = buffer.view %wts[%o0] : buffer -> view<{m}x{KU}xf32>
    %wr = view.load %wtv[%tok, %slot_c] : view<{m}x{KU}xf32> -> f32
    %one = scalar.constant 1.0 : f32
    %wsel = scf.select %routed, %wr, %one : f32
    %wsv = vector.splat %wsel : vector<4xf32>
    %out = vector.mulf %act, %wsv : vector<4xf32>
    %hv = buffer.view %hout[%o0] : buffer -> view<{m * (KU + 1)}x{nbi}x32x4xf32>
    vector.store %out, %hv[%pair, %nb, %lane, %c0] : vector<4xf32>, view<{m * (KU + 1)}x{nbi}x32x4xf32>
  }}
  kernel.return
}}
"""


def down(m):
    name = f"x3_moe_down_m{m}"
    tk, tn, nbh, nbi = I // 16, H // 16, H // 128, I // 128
    rot = _rotate("%hv", "%pair", "%sv2", "index.add %eid, %which : index", I, None, 1)
    rot = rot.replace("{SRCSHAPE}", str(m * (KU + 1))).replace("{SUHROWS}", str(E + 1))
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}() {{
  %c1 = index.constant 1 : index %cn = index.constant {nbh} : index %cp = index.constant {m * (KU + 1)} : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%cn, %cp, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%h_arg: buffer, %idx_arg: buffer, %blob_arg: buffer, %table_arg: buffer, %suh_arg: buffer, %svh_arg: buffer,
          %part_arg: buffer) {{
  %h, %idx, %blob, %table, %suh, %svh, %part = buffer.assume.noalias %h_arg, %idx_arg, %blob_arg, %table_arg, %suh_arg, %svh_arg, %part_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer
{_consts(m)}  %nb_r = kernel.workgroup.id<x> : index %nb = index.assume %nb_r [range(%nb_r, 0, {nbh - 1})] : index
{_pair_head(m)}  %ofd32 = view.load %tbv[%eid, %c4] : view<{E + 1}x8xi32> -> i32
  %c5 = index.constant 5 : index
  %k2d32 = view.load %tbv[%eid, %c5] : view<{E + 1}x8xi32> -> i32
  %ofd = index.cast %ofd32 : i32 to index
  %ol = index.constant {2 * I * 4 + 128 * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %xl = buffer.view %lds[%o0] : buffer -> view<2x{nbi}x32x4xf32>
  %xlf = buffer.view %lds[%o0] : buffer -> view<2x{I}xf32>
  %ocol = index.constant {2 * I * 4} : offset
  %ylds = buffer.view %lds[%ocol] : buffer -> view<128xf32>
  %ylds4 = buffer.view %lds[%ocol] : buffer -> view<32x4xf32>
  %hv = buffer.view %h[%o0] : buffer -> view<{m * (KU + 1)}x{nbi}x32x4xf32>
  %sv2 = buffer.view %suh[%o0] : buffer -> view<{E + 1}x{nbi}x32x4xf16>
{rot}  %nt = index.madd %nb, %c8, %wave : index
  %ctk = index.constant {tk} : index %ctn = index.constant {tn} : index
{_lane_rt("%k2d32", "d")}  %pd0f, %pd1f = scf.for %kt_r = [%c0 to %ctk step %c1](%pd0 = %zf, %pd1 = %zf : f32, f32) -> (f32, f32) {{
    %kt = index.assume %kt_r [range(%kt_r, 0, {tk - 1})] : index
{_tile_words("d", "%kt", "%nt", "%ctn", "%ofd", "    ")}{_decode8_rt("d", "%wd", "    ")}{_dot("d", "%c0", I, "    ")}    scf.yield %pd0n, %pd1n : f32, f32
  }}
{_red4("%pd0f", "fd0")}{_red4("%pd1f", "fd1")}  %w0l = index.cmp eq, %l4, %c0 : index
  scf.if %w0l {{
    view.store %fd0, %ylds[%col0] : f32, view<128xf32>
    view.store %fd1, %ylds[%col1] : f32, view<128xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %is_w0 = index.cmp eq, %wave, %c0 : index
  scf.if %is_w0 {{
    %ed = vector.load %ylds4[%lane, %c0] : view<32x4xf32> -> vector<4xf32>
    %svv = buffer.view %svh[%o0] : buffer -> view<{E + 1}x{nbh}x32x4xf16>
    %svd16 = vector.load %svv[%eid, %nb, %lane, %c0] : view<{E + 1}x{nbh}x32x4xf16> -> vector<4xf16>
    %svd = vector.extf %svd16 : vector<4xf16> to vector<4xf32>
{_indent(gx._h128("%ed", "hd", "%lane"), "  ")}    %o = vector.mulf %hd, %svd : vector<4xf32>
    %pv = buffer.view %part[%o0] : buffer -> view<{m * (KU + 1)}x{nbh}x32x4xf32>
    vector.store %o, %pv[%pair, %nb, %lane, %c0] : vector<4xf32>, view<{m * (KU + 1)}x{nbh}x32x4xf32>
  }}
  kernel.return
}}
"""


def msum(m):
    name = f"x3_moe_sum_m{m}"
    n4 = H // 4
    wgs = (m * n4 + 255) // 256
    loads = []
    cur = None
    for s in range(KU + 1):
        loads.append(f"    %s{s}k = index.constant {s} : index %v{s} = vector.load %pv[%tok, %s{s}k, %q, %c0] : view<{m}x{KU + 1}x{n4}x4xf32> -> vector<4xf32>")
        if cur is None:
            cur = f"%v{s}"
        else:
            loads.append(f"    %a{s} = vector.addf {cur}, %v{s} : vector<4xf32>")
            cur = f"%a{s}"
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}() {{
  %c1 = index.constant 1 : index %cw = index.constant {wgs} : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%cw, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%part_arg: buffer, %y_arg: buffer) {{
  %part, %y = buffer.assume.noalias %part_arg, %y_arg : buffer, buffer
  %c0 = index.constant 0 : index %c256 = index.constant 256 : index %o0 = index.constant 0 : offset
  %wg = kernel.workgroup.id<x> : index %li = kernel.workitem.id<x> : index
  %g_r = index.madd %wg, %c256, %li : index
  %cn4 = index.constant {n4} : index %ctot = index.constant {m * n4} : index
  %live = index.cmp ult, %g_r, %ctot : index
  scf.if %live {{
    %g = index.assume %g_r [range(%g_r, 0, {m * n4 - 1})] : index
    %tok = index.div %g, %cn4 : index %q = index.rem %g, %cn4 : index
    %pv = buffer.view %part[%o0] : buffer -> view<{m}x{KU + 1}x{n4}x4xf32>
{chr(10).join(loads)}
    %yv = buffer.view %y[%o0] : buffer -> view<{m}x{n4}x4xf32>
    vector.store {cur}, %yv[%tok, %q, %c0] : vector<4xf32>, view<{m}x{n4}x4xf32>
  }}
  kernel.return
}}
"""
