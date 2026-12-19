"""Grouped EXL3 MoE decode, v2: rotate inputs once, one-matrix-per-workgroup grouped matvec with K-split, fused epilogues.

Packed layer as gen_moe_x3 (blob, table [E+1][8] = (off w1, k2 w1, off w3, k2 w3, off w2, k2 w2, 0, 0), suh13 [E+1][2][H],
svh13 [E+1][2][I], suh2 [E+1][I], svh2 [E+1][H]). Pairs p = token * S + slot, S = KU + 1 (slot KU = shared expert, weight 1).
Jobs of the gate/up stage: j = 2 p + w (w = 0: w1, 1: w3); of the down stage: j = p.

  x3m_rot13_m{M}(x [M][H], idx, table?, suh13, xr [2P][H])            xr[2p + w] = H128(x[tok] * suh13[e][w]) / sqrt(128)
  x3m_gmv_{n}_{k}_{stage}_m{M}_s{S}(xr [J][k], idx, blob, table, part [S][J][n])   part = trellis matvec, pre output-H128
  x3m_act_m{M}_s{S}(part [S][2P][I], idx, wts, svh13, suh2, xr2 [P][I])  h = act(H128(sum part) * svh); xr2 = H128(h * suh2)/sqrt128
  x3m_out_m{M}_s{S}(part [S][P][H], idx, svh2, y [M][H])                 y[t] = sum_slot H128(sum_s part) * svh2[e]
"""
import gen_exl3 as gx
from gen_moe_x3 import _decode8_rt, _lane_rt, _red4, _indent, NBW, H, I, E, KU, LIMIT

S1 = KU + 1


def _eid(m, pair):
    """%eid (index) of pair `pair` (an index SSA name) from %idx; also %tok, %routed, %slot_c."""
    return f"""  %cs1 = index.constant {S1} : index %cku = index.constant {KU} : index %ckum = index.constant {KU - 1} : index
  %tok_r = index.div {pair}, %cs1 : index %tok = index.assume %tok_r [range(%tok_r, 0, {m - 1})] : index
  %slot = index.rem {pair}, %cs1 : index
  %routed = index.cmp ult, %slot, %cku : index
  %slot_c = index.min %slot, %ckum : index
  %idv = buffer.view %idx[%o0] : buffer -> view<{m}x{KU}xi32>
  %eid32 = view.load %idv[%tok, %slot_c] : view<{m}x{KU}xi32> -> i32
  %eidr = index.cast %eid32 : i32 to index
  %ce = index.constant {E} : index
  %eid_s = scf.select %routed, %eidr, %ce : index
  %eid = index.assume %eid_s [range(%eid_s, 0, {E})] : index
"""


def _head(name, grid, args, noalias_names):
    a = ", ".join(f"%{n}_arg: buffer" for n in args)
    na = ", ".join(f"%{n}" for n in noalias_names)
    nb = ", ".join(f"%{n}_arg" for n in noalias_names)
    ty = ", ".join(["buffer"] * len(noalias_names))
    gx_, gy, gz = grid
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}() {{
  %c1 = index.constant 1 : index %gx = index.constant {gx_} : index %gy = index.constant {gy} : index %gz = index.constant {gz} : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%gx, %gy, %gz) workgroup_size(%c256, %c1, %c1) : index
}} launch({a}) {{
  {na} = buffer.assume.noalias {nb} : {ty}
{gx.CONSTS}"""


def rot13(m):
    """One wave per (job, 128-block): 2 P H/128 waves."""
    P = m * S1
    nb = H // 128
    waves = 2 * P * nb
    name = f"x3m_rot13_m{m}"
    return _head(name, ((waves + 7) // 8, 1, 1), ["x", "idx", "suh", "xr"], ["x", "idx", "suh", "xr"]) + f"""  %wg = kernel.workgroup.id<x> : index
  %gw_r = index.madd %wg, %c8, %wave : index
  %cw = index.constant {waves} : index
  %live = index.cmp ult, %gw_r, %cw : index
  scf.if %live {{
    %gw = index.assume %gw_r [range(%gw_r, 0, {waves - 1})] : index
    %cnb = index.constant {nb} : index
    %job = index.div %gw, %cnb : index %blk = index.rem %gw, %cnb : index
    %pair = index.div %job, %c2 : index %wsel = index.rem %job, %c2 : index
{_indent(_eid(m, "%pair"), "  ")}    %srow = index.madd %eid, %c2, %wsel : index
    %xv = buffer.view %x[%o0] : buffer -> view<{m}x{nb}x32x4xf32>
    %sv = buffer.view %suh[%o0] : buffer -> view<{2 * (E + 1)}x{nb}x32x4xf16>
    %xi = vector.load %xv[%tok, %blk, %lane, %c0] : view<{m}x{nb}x32x4xf32> -> vector<4xf32>
    %s16 = vector.load %sv[%srow, %blk, %lane, %c0] : view<{2 * (E + 1)}x{nb}x32x4xf16> -> vector<4xf16>
    %s32 = vector.extf %s16 : vector<4xf16> to vector<4xf32>
    %xs = vector.mulf %xi, %s32 : vector<4xf32>
{_indent(gx._h128("%xs", "hr", "%lane"), "  ")}    %ov = buffer.view %xr[%o0] : buffer -> view<{2 * P}x{nb}x32x4xf32>
    vector.store %hr, %ov[%job, %blk, %lane, %c0] : vector<4xf32>, view<{2 * P}x{nb}x32x4xf32>
  }}
  kernel.return
}}
"""


def gmv(n, k, stage, m, splits, pipe=" pipeline(%c2)"):
    """stage 'gu': J = 2P jobs (expert of pair j // 2, matrix j % 2 -> table cols 0/1 or 2/3); 'dn': J = P, cols 4/5."""
    P = m * S1
    J = 2 * P if stage == "gu" else P
    tk, tn = k // 16, n // 16
    per = (tk + splits - 1) // splits
    name = f"x3m_gmv_{stage}_m{m}_s{splits}"
    pair = "%pairj" if stage == "gu" else "%job"
    colsel = ("""  %wsel = index.rem %job, %c2 : index
  %col_off = index.mul %wsel, %c2 : index %col_k2 = index.add %col_off, %c1 : index
""" if stage == "gu" else """  %col_off = index.constant 4 : index %col_k2 = index.constant 5 : index
""")
    return _head(name, (n // 128, J, splits), ["xr", "idx", "blob", "table", "part"], ["xr", "idx", "blob", "table", "part"]) + f"""  %i48 = scalar.constant 48 : i32 %i80 = scalar.constant 80 : i32 %iffff = scalar.constant 65535 : i32
  %imul = scalar.constant {gx.MUL1 - (1 << 32)} : i32 %l32 = scalar.constant 32 : i64
  %ones8 = vector.splati 1 : vector<32xi8> %zi8 = vector.splati 0 : vector<8xi32>
  %v510 = vector.splatf 510.0 : vector<8xf32> %vkinv = vector.splatf {gx.KINV!r} : vector<8xf32>
  %i5 = scalar.constant 5 : i32 %i31 = scalar.constant 31 : i32 %i128 = scalar.constant 128 : i32 %im16 = scalar.constant -16 : i32
{"".join(f"  %ij{j} = scalar.constant {j} : i32 %ip{j} = scalar.constant {j & 1} : i32" + chr(10) for j in range(1, 8))}  %nb_r = kernel.workgroup.id<x> : index %nb = index.assume %nb_r [range(%nb_r, 0, {n // 128 - 1})] : index
  %job_r = kernel.workgroup.id<y> : index %job = index.assume %job_r [range(%job_r, 0, {J - 1})] : index
  %ks_r = kernel.workgroup.id<z> : index %ks = index.assume %ks_r [range(%ks_r, 0, {splits - 1})] : index
  %pairj = index.div %job, %c2 : index
{_eid(m, pair)}{colsel}  %tbv = buffer.view %table[%o0] : buffer -> view<{E + 1}x8xi32>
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
{_lane_rt("%k2v", "w")}  %xv = buffer.view %xr[%o0] : buffer -> view<{J}x{tk}x16xf32>
  %kt0 = index.mul %ks, %cper : index
  %kt1_r = index.add %kt0, %cper : index %kt1 = index.min %kt1_r, %ctk : index
  %a0f, %a1f = scf.for %kt_r = [%kt0 to %kt1 step %c1](%a0 = %zf, %a1 = %zf : f32, f32) -> (f32, f32){pipe} {{
    %kt = index.assume %kt_r [range(%kt_r, 0, {tk - 1})] : index
    %tsa = index.mul %kt, %ctn : index %tsb = index.add %tsa, %nt : index
    %tsc = index.mul %tsb, %tww : index %tb = index.add %tsc, %ofs : index
    %aw0r = index.add %tb, %wo0w : index %aw1r = index.add %tb, %wo1w : index %aw2r = index.add %tb, %wo2w : index
    %aw0 = index.assume %aw0r [range(%aw0r, 0, {NBW - 1})] : index
    %aw1 = index.assume %aw1r [range(%aw1r, 0, {NBW - 1})] : index
    %aw2 = index.assume %aw2r [range(%aw2r, 0, {NBW - 1})] : index
    %ww0 = view.load %bw[%aw0] : view<[%nbw]xi32> -> i32 %ww1 = view.load %bw[%aw1] : view<[%nbw]xi32> -> i32
    %ww2 = view.load %bw[%aw2] : view<[%nbw]xi32> -> i32
{_decode8_rt("w", "%ww", "    ")}    %xa = vector.load %xv[%job, %kt, %r0] : view<{J}x{tk}x16xf32> -> vector<2xf32>
    %xb = vector.load %xv[%job, %kt, %r2] : view<{J}x{tk}x16xf32> -> vector<2xf32>
    %xq = vector.concat<0> %xa, %xb : vector<2xf32>, vector<2xf32> -> vector<4xf32>
    %xx = vector.concat<0> %xq, %xq : vector<4xf32>, vector<4xf32> -> vector<8xf32>
    %pr = vector.mulf %xx, %valw : vector<8xf32>
    %plo = vector.slice %pr[0] : vector<8xf32> -> vector<4xf32> %phi = vector.slice %pr[4] : vector<8xf32> -> vector<4xf32>
    %a0n = vector.reduce<addf> %plo, %a0 : vector<4xf32>, f32 %a1n = vector.reduce<addf> %phi, %a1 : vector<4xf32>, f32
    scf.yield %a0n, %a1n : f32, f32
  }}
{_red4("%a0f", "f0")}{_red4("%a1f", "f1")}  %w0l = index.cmp eq, %l4, %c0 : index
  scf.if %w0l {{
    %pv = buffer.view %part[%o0] : buffer -> view<{splits}x{J}x{n}xf32>
    %cb = index.mul %nb, %c128 : index
    %pc0 = index.add %cb, %col0 : index %pc1 = index.add %cb, %col1 : index
    view.store %f0, %pv[%ks, %job, %pc0] : f32, view<{splits}x{J}x{n}xf32>
    view.store %f1, %pv[%ks, %job, %pc1] : f32, view<{splits}x{J}x{n}xf32>
  }}
  kernel.return
}}
"""


def act(m, splits):
    """One wave per (pair, 128-block of I): sum splits of w1/w3 partials, H128 * svh, SwiGLU, weight; rotate for w2."""
    P = m * S1
    nb = I // 128
    waves = P * nb
    name = f"x3m_act_m{m}_s{splits}"
    sums = []
    for w in (0, 1):
        cur = None
        for s in range(splits):
            sums.append(f"    %p{w}_{s} = vector.load %pv[%csp{s}, %j{w}, %blk, %lane, %c0] : view<{splits}x{2 * P}x{nb}x32x4xf32> -> vector<4xf32>")
            if cur is None:
                cur = f"%p{w}_{s}"
            else:
                sums.append(f"    %q{w}_{s} = vector.addf {cur}, %p{w}_{s} : vector<4xf32>")
                cur = f"%q{w}_{s}"
        sums.append(f"    %sum{w} = vector.addf {cur}, %zv : vector<4xf32>")
    sc = " ".join(f"%csp{s} = index.constant {s} : index" for s in range(splits))
    return _head(name, ((waves + 7) // 8, 1, 1), ["part", "idx", "wts", "svh13", "suh2", "xr2"],
                 ["part", "idx", "wts", "svh13", "suh2", "xr2"]) + f"""  {sc} %zv = vector.splatf 0.0 : vector<4xf32>
  %wg = kernel.workgroup.id<x> : index
  %gw_r = index.madd %wg, %c8, %wave : index
  %cw = index.constant {waves} : index
  %live = index.cmp ult, %gw_r, %cw : index
  scf.if %live {{
    %gw = index.assume %gw_r [range(%gw_r, 0, {waves - 1})] : index
    %cnb = index.constant {nb} : index
    %pair = index.div %gw, %cnb : index %blk = index.rem %gw, %cnb : index
{_indent(_eid(m, "%pair"), "  ")}    %j0 = index.mul %pair, %c2 : index %j1 = index.add %j0, %c1 : index
    %pv = buffer.view %part[%o0] : buffer -> view<{splits}x{2 * P}x{nb}x32x4xf32>
{chr(10).join(sums)}
    %svv = buffer.view %svh13[%o0] : buffer -> view<{2 * (E + 1)}x{nb}x32x4xf16>
    %e2 = index.mul %eid, %c2 : index %e2u = index.add %e2, %c1 : index
    %svg = vector.extf %svg16 : vector<4xf16> to vector<4xf32>
    %svu = vector.extf %svu16 : vector<4xf16> to vector<4xf32>
{_indent(gx._h128("%sum0", "hg", "%lane"), "  ")}{_indent(gx._h128("%sum1", "hu", "%lane"), "  ")}    %g = vector.mulf %hg, %svg : vector<4xf32>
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
    %h = vector.mulf %act, %wsv : vector<4xf32>
    %s2v = buffer.view %suh2[%o0] : buffer -> view<{E + 1}x{nb}x32x4xf16>
    %s216 = vector.load %s2v[%eid, %blk, %lane, %c0] : view<{E + 1}x{nb}x32x4xf16> -> vector<4xf16>
    %s2 = vector.extf %s216 : vector<4xf16> to vector<4xf32>
    %hs = vector.mulf %h, %s2 : vector<4xf32>
{_indent(gx._h128("%hs", "hr", "%lane"), "  ")}    %ov = buffer.view %xr2[%o0] : buffer -> view<{P}x{nb}x32x4xf32>
    vector.store %hr, %ov[%pair, %blk, %lane, %c0] : vector<4xf32>, view<{P}x{nb}x32x4xf32>
  }}
  kernel.return
}}
""".replace("    %svg = vector.extf %svg16", f"""    %svg16 = vector.load %svv[%e2, %blk, %lane, %c0] : view<{2 * (E + 1)}x{nb}x32x4xf16> -> vector<4xf16>
    %svu16 = vector.load %svv[%e2u, %blk, %lane, %c0] : view<{2 * (E + 1)}x{nb}x32x4xf16> -> vector<4xf16>
    %svg = vector.extf %svg16""", 1)


def out(m, splits):
    """One wave per (token, 128-block of H): per slot sum splits, H128 * svh2, accumulate slots in order."""
    P = m * S1
    nb = H // 128
    waves = m * nb
    name = f"x3m_out_m{m}_s{splits}"
    body = []
    acc = "%zv"
    for sl in range(S1):
        cur = None
        for s in range(splits):
            body.append(f"    %p{sl}_{s} = vector.load %pv[%csp{s}, %pr{sl}, %blk, %lane, %c0] : view<{splits}x{P}x{nb}x32x4xf32> -> vector<4xf32>")
            if cur is None:
                cur = f"%p{sl}_{s}"
            else:
                body.append(f"    %q{sl}_{s} = vector.addf {cur}, %p{sl}_{s} : vector<4xf32>")
                cur = f"%q{sl}_{s}"
        body.append(f"    %pr{sl} = index.add %pbase, %csl{sl} : index")
        body.append(_eid_slot(m, sl))
        body.append(f"    %sv{sl}16 = vector.load %svv[%e{sl}, %blk, %lane, %c0] : view<{E + 1}x{nb}x32x4xf16> -> vector<4xf16>")
        body.append(f"    %sv{sl} = vector.extf %sv{sl}16 : vector<4xf16> to vector<4xf32>")
        body.append(_indent(gx._h128(cur, f"ho{sl}", "%lane"), "  ").rstrip("\n"))
        body.append(f"    %y{sl} = vector.mulf %ho{sl}, %sv{sl} : vector<4xf32>")
        body.append(f"    %acc{sl} = vector.addf {acc}, %y{sl} : vector<4xf32>")
        acc = f"%acc{sl}"
    # reorder: the pair index must exist before the loads that use it
    lines = []
    for sl in range(S1):
        lines.append(f"    %pr{sl} = index.add %pbase, %csl{sl} : index")
    body = [ln for ln in body if not ln.startswith(f"    %pr") or "index.add %pbase" not in ln]
    sc = " ".join(f"%csp{s} = index.constant {s} : index" for s in range(splits))
    slc = " ".join(f"%csl{sl} = index.constant {sl} : index" for sl in range(S1))
    return _head(name, ((waves + 7) // 8, 1, 1), ["part", "idx", "svh2", "y"], ["part", "idx", "svh2", "y"]) + f"""  {sc} {slc} %zv = vector.splatf 0.0 : vector<4xf32>
  %wg = kernel.workgroup.id<x> : index
  %gw_r = index.madd %wg, %c8, %wave : index
  %cw = index.constant {waves} : index
  %live = index.cmp ult, %gw_r, %cw : index
  scf.if %live {{
    %gw = index.assume %gw_r [range(%gw_r, 0, {waves - 1})] : index
    %cnb = index.constant {nb} : index
    %tok_r = index.div %gw, %cnb : index %tok = index.assume %tok_r [range(%tok_r, 0, {m - 1})] : index
    %blk = index.rem %gw, %cnb : index
    %cs1 = index.constant {S1} : index
    %pbase = index.mul %tok, %cs1 : index
{chr(10).join(lines)}
    %pv = buffer.view %part[%o0] : buffer -> view<{splits}x{P}x{nb}x32x4xf32>
    %svv = buffer.view %svh2[%o0] : buffer -> view<{E + 1}x{nb}x32x4xf16>
    %idv = buffer.view %idx[%o0] : buffer -> view<{m}x{KU}xi32>
{chr(10).join(body)}
    %yv = buffer.view %y[%o0] : buffer -> view<{m}x{nb}x32x4xf32>
    vector.store {acc}, %yv[%tok, %blk, %lane, %c0] : vector<4xf32>, view<{m}x{nb}x32x4xf32>
  }}
  kernel.return
}}
"""


def _eid_slot(m, sl):
    if sl == KU:
        return f"    %e{sl} = index.constant {E} : index"
    return (f"    %ei{sl}32 = view.load %idv[%tok, %csl{sl}] : view<{m}x{KU}xi32> -> i32\n"
            f"    %ei{sl}r = index.cast %ei{sl}32 : i32 to index\n"
            f"    %e{sl} = index.assume %ei{sl}r [range(%ei{sl}r, 0, {E - 1})] : index")
