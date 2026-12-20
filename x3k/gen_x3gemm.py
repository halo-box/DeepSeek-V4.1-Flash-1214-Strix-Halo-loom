"""EXL3 prefill GEMM (WMMA f16, gfx11 wave32), one kernel per rate k2 and tile width TN.

  x3g_r{k2}[_w{TN}](rows, k, n, xr f32 [rows][k], w trellis [k/16][n/16][4 k2] i32, y f32 [rows][n])
  y = KINV * xr . Wint, Wint = bytesum(state * MUL1) - 510 (exact in f16); rows and k multiples of 64, n of TN.
The rest of the EXL3 linear is x3rt act (before) and x3rt epi with one split (after).
A 256-thread workgroup owns a 64 x TN output tile and advances K 64 per stage: the 64 rows of xr go to LDS as f16, and the
4 x TN/16 trellis tiles of the stage are decoded by the 8 waves (TN/32 tiles each; lane L the storage values 8L .. 8L + 7)
into an LDS [n][k] f16 stage. Wave w then owns rows 16 (w / 2) .. + 15 and columns (w % 2) TN/2 .. + TN/2 - 1 (TN/32 WMMA
accumulators). TN = 256 loads each activation row once per 256 output columns (TN = 64: once per 64).
The trellis decode (dec_load, dec_store) is shared with gen_moeq.py.
"""
import re

import gen_exl3 as gx
import gen_gmv3 as g3


def target():
    return gx.target()


def lane_consts(k2, sfx=""):
    """Per-lane ring constants of rate k2: %wo0/1/2{sfx} (word offsets in the tile) and %off/%roff{sfx} (bit shifts)."""
    tw = 4 * k2
    return f"""  %ctw{sfx} = index.constant {tw} : index
  %ik{sfx} = scalar.constant {tw} : i32 %if0{sfx} = scalar.constant {k2 // 2 - 16 + 128 * k2} : i32
  %fa{sfx} = scalar.muli %li, %ik{sfx} : i32 %first{sfx} = scalar.addi %fa{sfx}, %if0{sfx} : i32
  %wd{sfx} = scalar.shrui %first{sfx}, %i5 : i32 %off{sfx} = scalar.andi %first{sfx}, %i31 : i32
  %roff{sfx} = scalar.subi %i31, %off{sfx} : i32
  %wdir{sfx} = index.cast %wd{sfx} : i32 to index %wdi{sfx} = index.assume %wdir{sfx} [range(%wdir{sfx}, 0, 512)] : index
  %wo0{sfx} = index.rem %wdi{sfx}, %ctw{sfx} : index
  %wo1p{sfx} = index.add %wdi{sfx}, %c1 : index %wo1{sfx} = index.rem %wo1p{sfx}, %ctw{sfx} : index
  %wo2p{sfx} = index.add %wdi{sfx}, %c2 : index %wo2{sfx} = index.rem %wo2p{sfx}, %ctw{sfx} : index
"""


def consts():
    return f"""  {" ".join(f"%c{c} = index.constant {c} : index" for c in (0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 64))}
  %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32 %i5 = scalar.constant 5 : i32 %i31 = scalar.constant 31 : i32
  %iffff = scalar.constant 65535 : i32
  {g3._shift_consts()}
  %vmul = vector.splati {gx.MUL1 - (1 << 32)} : vector<8xi32>
  %ones8 = vector.splati 1 : vector<32xi8> %v6400 = vector.splati 25600 : vector<8xi32>
  %v1534 = vector.splatf 1534.0 : vector<8xf16> %i65536 = scalar.constant 65536 : i32
"""


def tile_setup(tn):
    """Wave / lane geometry, LDS stages and decode lane mapping of a 64 x tn tile (needs %out_group, consts())."""
    nt = tn // 32
    return f"""  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, 255)] : index
  %subgroup = kernel.subgroup.id : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %lane_row = index.rem %lane, %c16 : index
  %wave = index.assume %subgroup [range(%subgroup, 0, 7)] : index
  %wave_row_group = index.div %wave, %c2 : index
  %wave_out_group = index.rem %wave, %c2 : index
  %wave_row_u = index.mul %wave_row_group, %c16 : index
  %wave_row = index.assume %wave_row_u [range(%wave_row_u, 0, 48)] : index
  %chalf = index.constant {tn // 2} : index
  %wave_col_u = index.mul %wave_out_group, %chalf : index
  %wave_col = index.assume %wave_col_u [range(%wave_col_u, 0, {tn // 2})] : index
  %ctn_w = index.constant {tn} : index
  %out_origin = index.mul %out_group, %ctn_w : index
  %x_bytes = index.constant 9216 : offset
  %x_stage = buffer.alloca<workgroup> align(16) %x_bytes : buffer
  %x_stage_view = buffer.view %x_stage[%o0] : buffer -> view<64x72xf16>
  %w_bytes = index.constant {tn * 144} : offset
  %w_stage = buffer.alloca<workgroup> align(16) %w_bytes : buffer
  %w_stage_view = buffer.view %w_stage[%o0] : buffer -> view<{tn}x72xf16>
  %w_stage_i32 = buffer.view %w_stage[%o0] : buffer -> view<{tn}x36xi32>
  %stage_row = index.div %workitem, %c4 : index
  %stage_quarter = index.rem %workitem, %c4 : index
  %stage_col = index.mul %stage_quarter, %c16 : index
  %ktl = index.rem %wave, %c4 : index
  %ntq = index.div %wave, %c4 : index
  %cntw = index.constant {nt} : index
  %ntl_base = index.mul %ntq, %cntw : index
  %cotn = index.constant {tn // 16} : index
  %ot_base = index.mul %out_group, %cotn : index
{"".join(f"  %ntl{i} = index.add %ntl_base, %c{i} : index\n" if i < 9 else f"  %cnl{i} = index.constant {i} : index %ntl{i} = index.add %ntl_base, %cnl{i} : index\n" for i in range(nt))}  %l4 = index.rem %lane, %c4 : index %ld4 = index.div %lane, %c4 : index
  %ktl8 = index.mul %ktl, %c8 : index %kh0 = index.add %ktl8, %l4 : index %kh2 = index.add %kh0, %c4 : index
  %cl0 = index.add %ld4, %c0 : index %cl1 = index.add %ld4, %c8 : index
  %li = index.cast %lane : index to i32
"""


def dec_load(k2, tn, sfx="", base="", bound="%nwords", kt="%kt", tag="", ind="    "):
    """Word loads of this wave's tn/32 trellis tiles at K tile kt (n tiles %ot_base + %ntl{i}): %w0/1/2_{i}{sfx}{tag}.
    base: index SSA added to every word address (matrix origin in a shared blob), '' for none."""
    out = []
    for i in range(tn // 32):
        q = f"{i}{sfx}{tag}"
        src = f"%tbo{q}" if base else f"%tbm{q}"
        add = f"{ind}%tbo{q} = index.add %tbm{q}, {base} : index\n" if base else ""
        out.append(f"""{ind}%nt{q} = index.add %ot_base, %ntl{i} : index
{ind}%tsa{q} = index.madd {kt}, %tn, %nt{q} : index %tbm{q} = index.mul %tsa{q}, %ctw{sfx} : index
{add}{ind}%aw0_{q}r = index.add {src}, %wo0{sfx} : index %aw1_{q}r = index.add {src}, %wo1{sfx} : index
{ind}%aw2_{q}r = index.add {src}, %wo2{sfx} : index
{ind}%aw0_{q} = index.assume %aw0_{q}r [lt(%aw0_{q}r, {bound})] : index
{ind}%aw1_{q} = index.assume %aw1_{q}r [lt(%aw1_{q}r, {bound})] : index
{ind}%aw2_{q} = index.assume %aw2_{q}r [lt(%aw2_{q}r, {bound})] : index
{ind}%w0_{q} = view.load %bw[%aw0_{q}] : view<[{bound}]xi32> -> i32 %w1_{q} = view.load %bw[%aw1_{q}] : view<[{bound}]xi32> -> i32
{ind}%w2_{q} = view.load %bw[%aw2_{q}] : view<[{bound}]xi32> -> i32
""")
    return "".join(out)


def dec_next(k2, tn, sfx="", bound="%nwords", buf="%w", origin="%word0", ind="    "):
    """dec_load for K stage %step_n, tag n: the words dec_load(..., tag="p") read before the loop, moved on by whole stages. One scalar
    address a stage: per-lane 64-bit addresses were a fifth of the loop's instructions. origin: the byte offset %bw starts at."""
    out = [f"{ind}%tile_row{sfx} = index.mul %tn, %ctw{sfx} : index %stage_words{sfx} = index.mul %tile_row{sfx}, %step_n : index\n"
           f"{ind}%stage_16{sfx} = index.constant 16 : offset %stage_off{sfx} = index.scale %stage_words{sfx}, %stage_16{sfx} : index, offset -> offset\n"
           f"{ind}%stage_at{sfx} = index.add {origin}, %stage_off{sfx} : offset %bwn{sfx} = buffer.view {buf}[%stage_at{sfx}] : buffer -> view<[{bound}]xi32>\n"]
    for i in range(tn // 32):
        out.append(ind + " ".join(f"%w{v}_{i}{sfx}n = view.load %bwn{sfx}[%aw{v}_{i}{sfx}p] : view<[{bound}]xi32> -> i32" for v in range(3)) + "\n")
    return "".join(out)


def dec_store(k2, tn, sfx="", tag="", ind="    "):
    """Decode of the words dec_load(..., tag) loaded into %w_stage_i32 (the [n][k] f16 stage as f16 pairs: n rows
    %ntl{i} * 16 .., k pairs %kh0 / %kh2 ..)."""
    out = []
    for i in range(tn // 32):
        q = f"{i}{sfx}"
        w = f"{i}{sfx}{tag}"
        win = g3._windows(k2, ind)
        names = set(re.findall(r"(%[A-Za-z_][A-Za-z0-9_]*) = ", win)) | {"%hi", "%mid", "%lo"}
        for d in sorted(names, key=len, reverse=True):
            win = re.sub(re.escape(d) + r"(?![A-Za-z0-9_])", f"{d}{q}_", win)
        out.append(f"""    %h0_{q} = scalar.shli %w0_{w}, %off{sfx} : i32 %w1s_{q} = scalar.shrui %w1_{w}, %i1 : i32 %h1_{q} = scalar.shrui %w1s_{q}, %roff{sfx} : i32
    %hi{q}_ = scalar.ori %h0_{q}, %h1_{q} : i32
    %m0_{q} = scalar.shli %w1_{w}, %off{sfx} : i32 %w2s_{q} = scalar.shrui %w2_{w}, %i1 : i32 %m1_{q} = scalar.shrui %w2s_{q}, %roff{sfx} : i32
    %mid{q}_ = scalar.ori %m0_{q}, %m1_{q} : i32
    %lo{q}_ = scalar.shli %w2_{w}, %off{sfx} : i32
{win}    %wi{q} = vector.subf %wf{q}_, %v1534 : vector<8xf16>
    %wp{q} = vector.bitcast %wi{q} : vector<8xf16> to vector<4xi32>
""")
        for p, (kh, cc) in enumerate((("%kh0", "%cl0"), ("%kh2", "%cl0"), ("%kh0", "%cl1"), ("%kh2", "%cl1"))):
            out.append(f"""    %pp{q}_{p} = vector.extract %wp{q}[%c{p}] : vector<4xi32> -> i32
    %sn{q}_{p} = index.madd %ntl{i}, %c16, {cc} : index
    view.store %pp{q}_{p}, %w_stage_i32[%sn{q}_{p}, {kh}] : i32, view<{tn}x36xi32>
""")
    return "".join(out)


def dec_stage(k2, tn, sfx="", base="", bound="%nwords", ind="    "):
    """Decode this wave's tn/32 trellis tiles of the K stage (%kt; n tiles %ot_base + %ntl{i}) into %w_stage_view.
    base: index SSA added to every word address (matrix origin in a shared blob), '' for none."""
    return dec_load(k2, tn, sfx, base, bound) + dec_store(k2, tn, sfx, ind=ind)


def accs(tn):
    return [f"%a{r}_acc" for r in range(tn // 32)]


def mma(tn):
    """The stage's WMMA steps; returns (text, final accumulator names) for iter args accs(tn)."""
    na = tn // 32
    out = [f"    %wcr{r} = index.constant {16 * r} : index %wcb{r} = index.add %wave_col, %wcr{r} : index "
           f"%w_row{r} = index.add %wcb{r}, %lane_row : index\n" for r in range(na)]
    cur = {r: f"%a{r}_acc" for r in range(na)}
    for kk in range(4):
        out.append(f"""    %fc{kk} = index.constant {kk * 16} : index
    %lhs{kk} = vector.fragment.load<lhs> %x_stage_view[%wave_row, %fc{kk}] shape [%c16, %c16] : view<64x72xf16> -> vector<16xf16>
""")
        for r in range(na):
            out.append(f"""    %rv{r}_{kk} = vector.load %w_stage_view[%w_row{r}, %fc{kk}] : view<{tn}x72xf16> -> vector<16xf16>
    %rhs{r}_{kk} = vector.fragment<rhs> %rv{r}_{kk} shape [%c16, %c16] : vector<16xf16>
    %na{r}_{kk} = vector.mma %lhs{kk}, %rhs{r}_{kk}, {cur[r]} : vector<16xf16>, vector<16xf16>, vector<8xf32>
""")
            cur[r] = f"%na{r}_{kk}"
    return "".join(out), [cur[r] for r in range(na)]


def kloop(tn, x_load, decode, k_steps, live=None):
    """scf.for over K stages: x_load stages this thread's 16 activations at (%stage_row, %k_origin + %stage_col) as
    %xh vector<16xf16>; decode fills %w_stage_view. Results %acc{r}_raw. live: i1/index-cmp SSA; when false the wave's
    WMMAs are skipped (its 16-row slab holds no rows) and its accumulators stay as they are."""
    na = tn // 32
    body, fin = mma(tn)
    ty = ", ".join(["vector<8xf32>"] * na)
    if live:
        accs_in = ", ".join(f"%a{r}_acc" for r in range(na))
        body = (f"    {', '.join(f'%am{r}' for r in range(na))} = scf.if {live} -> ({ty}) {{\n{body}"
                f"      scf.yield {', '.join(fin)} : {ty}\n    }} else {{\n      scf.yield {accs_in} : {ty}\n    }}\n")
        fin = [f"%am{r}" for r in range(na)]
    return f"""  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  {", ".join(f"%acc{r}_raw" for r in range(na))} = scf.for %step = [%c0 to {k_steps} step %c1]({", ".join(f"%a{r}_acc = %init" for r in range(na))} : {ty}) -> ({ty}) {{
    %k_origin = index.mul %step, %c64 : index
    %x_col = index.add %k_origin, %stage_col : index
{x_load}    vector.store %xh, %x_stage_view[%stage_row, %stage_col] : vector<16xf16>, view<64x72xf16>
    %kt4 = index.mul %step, %c4 : index
    %kt = index.add %kt4, %ktl : index
{decode}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{body}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield {", ".join(fin)} : {ty}
  }}
"""


def _uniq(text, sfx):
    """Append sfx to every SSA name text defines (results, scf.for induction variables and iter args)."""
    defs = set()
    for lhs in re.findall(r"(?<!= )(?<!, )(?<!\()((?:%[A-Za-z_][A-Za-z0-9_]*(?:, )?)+) = ", text):
        defs |= set(re.findall(r"%[A-Za-z_][A-Za-z0-9_]*", lhs))
    defs |= set(re.findall(r"[(,] ?(%[A-Za-z_][A-Za-z0-9_]*) = %", text))
    for d in sorted(defs, key=len, reverse=True):
        text = re.sub(re.escape(d) + r"(?![A-Za-z0-9_])", d + sfx, text)
    return text


def name(k2, tn=64):
    return f"x3g_r{k2}" + ("" if tn == 64 else f"_w{tn}")


def gemm(k2, tn=64, ablate=""):
    nm = name(k2, tn)
    na = tn // 32
    stores = "".join(f"""  %ys{r} = vector.mulf %acc{r}_raw, %kinv : vector<8xf32>
  %yc{r}r = index.constant {16 * r} : index %yc{r} = index.add %wave_col, %yc{r}r : index
  vector.fragment.store<result> %ys{r}, %y_view[%wave_row, %yc{r}] shape [%c16, %c16] : vector<8xf32>, view<64x{tn}xf32, %y_layout>
""" for r in range(na))
    return f"""
kernel.def target(@x3_w32) export("{nm}") @{nm}(%rows: index, %n: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index %ctnw = index.constant {tn} : index
  %c256 = index.constant 256 : index
  %row_tiles = index.div %rows, %c64 : index
  %out_tiles = index.div %n, %ctnw : index
  kernel.launch.config workgroups(%row_tiles, %out_tiles, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%rows_arg: index, %k_arg: index, %n_arg: index, %x_arg: buffer, %w_arg: buffer, %y_arg: buffer) {{
  %x, %w, %y = buffer.assume.noalias %x_arg, %w_arg, %y_arg : buffer, buffer, buffer
  %rows = index.assume %rows_arg [range(%rows_arg, 64, 8192), multiple_of(%rows_arg, 64)] : index
  %k = index.assume %k_arg [range(%k_arg, 64, 65536), multiple_of(%k_arg, 64)] : index
  %n = index.assume %n_arg [range(%n_arg, {tn}, 262144), multiple_of(%n_arg, {tn})] : index
  %o0 = index.constant 0 : offset
{consts()}  %kinv = vector.splatf {gx.KINV!r} : vector<8xf32>
  %ctn_g = index.constant {tn} : index
  %row_tile_count = index.div %rows, %c64 : index
  %out_tile_count = index.div %n, %ctn_g : index
  %row_group_id = kernel.workgroup.id<x> : index
  %out_group_id = kernel.workgroup.id<y> : index
  %row_group = index.assume %row_group_id [lt(%row_group_id, %row_tile_count)] : index
  %out_group = index.assume %out_group_id [lt(%out_group_id, %out_tile_count)] : index
{tile_setup(tn)}  %row_origin = index.mul %row_group, %c64 : index
  %x_view = buffer.view %x[%o0] : buffer -> view<[%rows]x[%k]xf32>
  %y_layout = encoding.layout.strided [%n, %c1] : encoding<layout>
  %tile_first = index.madd %row_origin, %n, %out_origin : index
  %four = index.constant 4 : offset
  %tile_offset = index.scale %tile_first, %four : index, offset -> offset
  %y_view = buffer.view %y[%tile_offset] : buffer -> view<64x{tn}xf32, %y_layout>
  %x_row = index.add %row_origin, %stage_row : index
  %bx_row = index.assume %x_row [lt(%x_row, %rows)] : index
  %tk = index.div %k, %c16 : index
  %tn = index.div %n, %c16 : index
  %tiles = index.mul %tk, %tn : index
{lane_consts(k2)}  %nwords = index.mul %tiles, %ctw : index
  %bw = buffer.view %w[%o0] : buffer -> view<[%nwords]xi32>
  %k_steps = index.div %k, %c64 : index
{kloop(tn, ("    %xh = vector.splatf 0.5 : vector<16xf16>\n" if "nox" in ablate else '''    %xf = vector.load %x_view[%bx_row, %x_col] : view<[%rows]x[%k]xf32> -> vector<16xf32>
    %xh = vector.fptrunc %xf : vector<16xf32> to vector<16xf16>
'''), "" if "nodec" in ablate else dec_stage(k2, tn), "%k_steps")}{stores}  kernel.return
}}
"""


def big_tile(n, k):
    """(bm, bn) of the big-tile GEMM for a k -> n linear, None when n is not a multiple of 128. Measured at 256 to 2048 rows:
    256 x 128 is as fast as 128 x 256 on the wo_a slices and 10% faster everywhere else."""
    return None if n % 128 else (256, 128)


def big_name(k2, bm=256, bn=128):
    return f"x3g_r{k2}_m{bm}n{bn}"


def gemm_big(k2, bm=256, bn=128, ablate=""):
    """x3g with a bm x bn tile, f16 activations and f16 partials (y): 8 waves of 64 x 64 (bm / 64 x bn / 64 grid, 16 accumulators each).
    The next stage's activations and trellis words are loaded into registers before the stage's WMMAs (one LDS stage).
    rows: a multiple of 64; the last row tile clamps its activation rows and skips the stores of its 64-row slabs past rows."""
    nm = big_name(k2, bm, bn)
    wc = bn // 64
    xr = bm // 128
    nt = bn // 32
    xreg = [f"%cx{j}" for j in range(xr)]
    words = 3 * nt

    def xload(tag, col):
        return "".join(f"    %xl{j}{tag} = vector.load %x_view[%xg_row{j}, {col}] : view<[%rows]x[%k]xf16> -> vector<32xf16>\n"
                       for j in range(xr))
    nox = "nox" in ablate
    if nox:
        xload = lambda tag, col: "".join(f"    %xl{j}{tag} = vector.splatf 0.5 : vector<32xf16>\n" for j in range(xr))
    accn = [f"{r}{c}" for r in range(4) for c in range(4)]
    mma = [f"    %wbr{c} = index.constant {16 * c} : index %wbc{c} = index.add %wave_col, %wbr{c} : index "
           f"%wb_row{c} = index.add %wbc{c}, %lane_row : index\n" for c in range(4)]
    cur = {a: f"%a{a}" for a in accn}
    for kk in range(4):
        mma.append(f"    %fc{kk} = index.constant {kk * 16} : index\n")
        for r in range(4):
            mma.append(f"    %lhs{r}_{kk} = vector.fragment.load<lhs> %x_stage_view[%wave_row{r}, %fc{kk}] shape [%c16, %c16] : "
                       f"view<{bm}x72xf16> -> vector<16xf16>\n")
        for c in range(4):
            mma.append(f"""    %rv{c}_{kk} = vector.load %w_stage_view[%wb_row{c}, %fc{kk}] : view<{bn}x72xf16> -> vector<16xf16>
    %rhs{c}_{kk} = vector.fragment<rhs> %rv{c}_{kk} shape [%c16, %c16] : vector<16xf16>
""")
        for c in range(4):
            for r in range(4):
                a = f"{r}{c}"
                mma.append(f"    %m{a}_{kk} = vector.mma %lhs{r}_{kk}, %rhs{c}_{kk}, {cur[a]} : vector<16xf16>, vector<16xf16>, vector<8xf32>\n")
                cur[a] = f"%m{a}_{kk}"
    V8, XT = "vector<8xf32>", "vector<32xf16>"
    tys = ", ".join([V8] * 16 + [XT] * xr + ["i32"] * words)
    inits = ", ".join([f"%a{a} = %init" for a in accn] + [f"{xreg[j]} = %xl{j}p" for j in range(xr)]
                      + [f"%cw{v}_{i} = %w{v}_{i}p" for i in range(nt) for v in range(3)])
    outs = ", ".join([f"%o{a}" for a in accn] + [f"%ux{j}" for j in range(xr)] + [f"%uw{q}" for q in range(words)])
    stores = "".join(f"""  %ys{r}{c} = vector.mulf %o{r}{c}, %kinv : vector<8xf32>
  %yc{r}{c}r = index.constant {16 * c} : index %yc{r}{c} = index.add %wave_col, %yc{r}{c}r : index
  %yh{r}{c} = vector.fptrunc %ys{r}{c} : vector<8xf32> to vector<8xf16>
  vector.fragment.store<result> %yh{r}{c}, %y_view[%wave_row{r}, %yc{r}{c}] shape [%c16, %c16] : vector<8xf16>, view<{bm}x{bn}xf16, %y_layout>
""" for r in range(4) for c in range(4))
    dstore = dec_store(k2, bn, tag="c")
    for i in range(nt):
        for v in range(3):
            dstore = re.sub(rf"%w{v}_{i}c(?![0-9A-Za-z_])", f"%cw{v}_{i}", dstore)
    if "nodec" in ablate:
        dstore = ""
    return f"""
kernel.def target(@x3_w32) export("{nm}") @{nm}(%rows: index, %n: index) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index
  %cbm = index.constant {bm} : index %cbm1 = index.constant {bm - 1} : index %cbn = index.constant {bn} : index
  %rows_up = index.add %rows, %cbm1 : index
  %row_tiles = index.div %rows_up, %cbm : index
  %out_tiles = index.div %n, %cbn : index
  kernel.launch.config workgroups(%out_tiles, %row_tiles, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%rows_arg: index, %k_arg: index, %n_arg: index, %x_arg: buffer, %w_arg: buffer, %y_arg: buffer) {{
  %x, %w, %y = buffer.assume.noalias %x_arg, %w_arg, %y_arg : buffer, buffer, buffer
  %rows = index.assume %rows_arg [range(%rows_arg, 64, 8192), multiple_of(%rows_arg, 64)] : index
  %k = index.assume %k_arg [range(%k_arg, 64, 65536), multiple_of(%k_arg, 64)] : index
  %n = index.assume %n_arg [range(%n_arg, {bn}, 262144), multiple_of(%n_arg, {bn})] : index
  %o0 = index.constant 0 : offset
{consts()}  %kinv = vector.splatf {gx.KINV!r} : vector<8xf32>
  %cbm = index.constant {bm} : index %cbm1 = index.constant {bm - 1} : index %cbn = index.constant {bn} : index
  %c128 = index.constant 128 : index %c32 = index.constant 32 : index
  %rows_up = index.add %rows, %cbm1 : index
  %row_tile_count = index.div %rows_up, %cbm : index
  %out_tile_count = index.div %n, %cbn : index
  %row_group_id = kernel.workgroup.id<y> : index
  %out_group_id = kernel.workgroup.id<x> : index
  %row_group = index.assume %row_group_id [lt(%row_group_id, %row_tile_count)] : index
  %out_group = index.assume %out_group_id [lt(%out_group_id, %out_tile_count)] : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, 255)] : index
  %subgroup = kernel.subgroup.id : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %lane_row = index.rem %lane, %c16 : index
  %wave = index.assume %subgroup [range(%subgroup, 0, 7)] : index
  %cwc = index.constant {wc} : index
  %wave_rg = index.div %wave, %cwc : index %wave_cg = index.rem %wave, %cwc : index
  %wave_row_u = index.mul %wave_rg, %c64 : index
  %wave_row = index.assume %wave_row_u [range(%wave_row_u, 0, {bm - 64})] : index
  %wave_col_u = index.mul %wave_cg, %c64 : index
  %wave_col = index.assume %wave_col_u [range(%wave_col_u, 0, {bn - 64})] : index
{"".join(f"  %wr{r}c = index.constant {16 * r} : index %wave_row{r} = index.add %wave_row, %wr{r}c : index{chr(10)}" for r in range(4))}  %row_origin = index.mul %row_group, %cbm : index
  %out_origin = index.mul %out_group, %cbn : index
  %x_bytes = index.constant {bm * 144} : offset
  %x_stage = buffer.alloca<workgroup> align(16) %x_bytes : buffer
  %x_stage_view = buffer.view %x_stage[%o0] : buffer -> view<{bm}x72xf16>
  %w_bytes = index.constant {bn * 144} : offset
  %w_stage = buffer.alloca<workgroup> align(16) %w_bytes : buffer
  %w_stage_view = buffer.view %w_stage[%o0] : buffer -> view<{bn}x72xf16>
  %w_stage_i32 = buffer.view %w_stage[%o0] : buffer -> view<{bn}x36xi32>
  %xs_row0 = index.div %workitem, %c2 : index
  %xs_half = index.rem %workitem, %c2 : index
  %xs_col = index.mul %xs_half, %c32 : index
  %rows_last = index.sub %rows, %c1 : index
{"  %xs_row1 = index.add %xs_row0, %c128 : index" + chr(10) if xr == 2 else ""}{"".join(f"  %xg_raw{j} = index.add %row_origin, %xs_row{j} : index %xg_min{j} = index.min %xg_raw{j}, %rows_last : index{chr(10)}  %xg_row{j} = index.assume %xg_min{j} [lt(%xg_min{j}, %rows)] : index{chr(10)}" for j in range(xr))}  %ktl = index.rem %wave, %c4 : index
  %ntq = index.div %wave, %c4 : index
  %cntw = index.constant {nt} : index
  %ntl_base = index.mul %ntq, %cntw : index
  %cotn = index.constant {bn // 16} : index
  %ot_base = index.mul %out_group, %cotn : index
{"".join(f"  %ntl{i} = index.add %ntl_base, %c{i} : index{chr(10)}" for i in range(nt))}  %l4 = index.rem %lane, %c4 : index %ld4 = index.div %lane, %c4 : index
  %ktl8 = index.mul %ktl, %c8 : index %kh0 = index.add %ktl8, %l4 : index %kh2 = index.add %kh0, %c4 : index
  %cl0 = index.add %ld4, %c0 : index %cl1 = index.add %ld4, %c8 : index
  %li = index.cast %lane : index to i32
  %x_view = buffer.view %x[%o0] : buffer -> view<[%rows]x[%k]xf16>
  %y_layout = encoding.layout.strided [%n, %c1] : encoding<layout>
  %tile_first = index.madd %row_origin, %n, %out_origin : index
  %two_b = index.constant 2 : offset
  %tile_offset = index.scale %tile_first, %two_b : index, offset -> offset
  %y_view = buffer.view %y[%tile_offset] : buffer -> view<{bm}x{bn}xf16, %y_layout>
  %tk = index.div %k, %c16 : index
  %tn = index.div %n, %c16 : index
  %tiles = index.mul %tk, %tn : index
{lane_consts(k2)}  %nwords = index.mul %tiles, %ctw : index
  %word0 = index.constant 0 : offset
  %bw = buffer.view %w[%word0] : buffer -> view<[%nwords]xi32>
  %k_steps = index.div %k, %c64 : index
  %k_last = index.sub %k_steps, %c1 : index
  %c31 = index.constant 31 : index %k_lim31 = index.sub %k, %c31 : index
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %ktp = index.add %ktl, %c0 : index
{xload("p", "%xs_col")}{dec_load(k2, bn, kt="%ktp", tag="p", ind="  ")}  {outs} = scf.for %step = [%c0 to %k_steps step %c1]({inits} : {tys}) -> ({tys}) {{
{"".join(f"    vector.store {xreg[j]}, %x_stage_view[%xs_row{j}, %xs_col] : vector<32xf16>, view<{bm}x72xf16>{chr(10)}" for j in range(xr))}{dstore}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %step_nr = index.add %step, %c1 : index %step_n = index.min %step_nr, %k_last : index
    %kn_origin = index.mul %step_n, %c64 : index %xn_colr = index.add %kn_origin, %xs_col : index
    %xn_col = index.assume %xn_colr [lt(%xn_colr, %k_lim31)] : index
{xload("n", "%xn_col")}{dec_next(k2, bn)}{"".join(mma)}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield {", ".join([cur[a] for a in accn] + [f"%xl{j}n" for j in range(xr)] + [f"%w{v}_{i}n" for i in range(nt) for v in range(3)])} : {tys}
  }}
  %slab_end = index.add %row_origin, %wave_row : index
  %slab_live = index.cmp ult, %slab_end, %rows : index
  scf.if %slab_live {{
{stores}  }}
  kernel.return
}}
"""


def gemm_big_grp(k2, bm=256, bn=128):
    """gemm_big over weight matrices stored back to back: one more launch index, the matrix to read."""
    nm = big_name(k2, bm, bn)
    s = gemm_big(k2, bm, bn).replace(f'"{nm}"', f'"{nm}_grp"').replace(f"@{nm}(", f"@{nm}_grp(")
    for old, new in (("%y_arg: buffer) {", "%y_arg: buffer, %grp_arg: index) {"),
                     ("  %word0 = index.constant 0 : offset\n",
                      "  %grp = index.assume %grp_arg [range(%grp_arg, 0, 63)] : index %grpw = index.mul %grp, %nwords : index\n"
                      "  %grpb = index.constant 4 : offset %word0 = index.scale %grpw, %grpb : index, offset -> offset\n")):
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    return s


def library(rates=g3.RATES, tns=(64, 256)):
    return target() + "".join(gemm(r, w) for r in rates for w in tns)
