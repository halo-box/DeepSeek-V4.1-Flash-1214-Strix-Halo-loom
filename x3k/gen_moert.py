"""Runtime-token grouped EXL3 MoE (decode / small epochs): rot13 -> gmv(gu) -> act -> gmv(dn) -> out, P = 7 t pairs.

Same packed layer as gen_moe2. Routed slots with idx -1 (expert top-p pruned) are skipped everywhere (no reads, no
partials; out ignores them). Weights already carry the routing weight (act).
  x3mr_rot13(t)(x [t][H], idx [t][6], suh13, xr [2P][H])
  x3mr_gmv_{gu|dn}_s{S}(t)(xr, idx, blob, table, part [S][J][n])      J = 2P (gu, n = I) or P (dn, n = H)
  x3mr_act_s{S}(t)(part, idx, wts, svh13, suh2, xr2 [P][I])
  x3mr_out_s{S}(t)(part, idx, svh2, y [t][H])
"""
import gen_exl3 as gx
import gen_gmv3 as g3
from gen_moe_x3 import _red4, NBW, H, I, E, KU, LIMIT

S1 = KU + 1
JMAX = 8192 * S1 * 2


def _head(name, args, grid):
    a = ", ".join(f"%{n}_arg: {ty}" for n, ty in args)
    bufs = [n for n, ty in args if ty == "buffer"]
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}(%t: index) {{
  %c1 = index.constant 1 : index %c2 = index.constant 2 : index %c7 = index.constant 7 : index %c8 = index.constant 8 : index
  %cs1 = index.constant {S1} : index %c256 = index.constant 256 : index
  %P = index.mul %t, %cs1 : index
{grid}
}} launch({a}) {{
  {", ".join(f"%{n}" for n in bufs)} = buffer.assume.noalias {", ".join(f"%{n}_arg" for n in bufs)} : {", ".join(["buffer"] * len(bufs))}
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
{gx.CONSTS}  %cs1 = index.constant {S1} : index %c7 = index.constant 7 : index
  %P = index.mul %t, %cs1 : index %P2 = index.mul %P, %c2 : index
"""


def _pair(pair, shared=True):
    """%tok, %slot, %routed, %slot_c, %eid, %pruned of pair `pair` (index)."""
    return f"""  %cku = index.constant {KU} : index %ckum = index.constant {KU - 1} : index
  %tok_r = index.div {pair}, %cs1 : index %tok = index.assume %tok_r [range(%tok_r, 0, 8191), lt(%tok_r, %t)] : index
  %slot = index.rem {pair}, %cs1 : index
  %routed = index.cmp ult, %slot, %cku : index
  %slot_c = index.min %slot, %ckum : index
  %idv = buffer.view %idx[%o0] : buffer -> view<[%t]x{KU}xi32>
  %eid32 = view.load %idv[%tok, %slot_c] : view<[%t]x{KU}xi32> -> i32
  %neg = scalar.cmpi slt, %eid32, %i0 : i32
  %pruned = scalar.andi %routed, %neg : i1
  %eid32c = scalar.maxsi %eid32, %i0 : i32
  %eidr = index.cast %eid32c : i32 to index
  %ce = index.constant {E} : index
  %eid_s = scf.select %routed, %eidr, %ce : index
  %eid = index.assume %eid_s [range(%eid_s, 0, {E})] : index
  %keep0 = scalar.xori %pruned, %true1 : i1
  %keep = {"scalar.ori %keep0, %keep0" if shared else "scalar.andi %keep0, %routed"} : i1
"""


def _wave_sum32(v, out, ind="    "):
    s, cur = "", v
    for m in (1, 2, 4, 8, 16):
        s += f"{ind}%{out}_q{m}, %{out}__{m} = kernel.subgroup.shuffle<xor> {cur}, %i{m}, %i32w : f32, i32, i32\n"
        s += f"{ind}%{out}_s{m} = scalar.addf {cur}, %{out}_q{m} : f32\n"
        cur = f"%{out}_s{m}"
    return s + f"{ind}%{out} = scalar.addf {cur}, %zf1 : f32\n"


def _waves_grid(per_unit):
    return f"""  %cu = index.constant {per_unit} : index %tot = index.mul %P, %cu : index %tp = index.add %tot, %c7 : index
  %wgs = index.div %tp, %c8 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index"""


def _store_rows(v, row, nb, quads, ind):
    """The lane's 4 rotated values into f16 view %ov [rows][nb][32][4]. quads: in the order the tile loops read them (gen_gmv3 lane l:
    rows 2l, 2l + 1, 2l + 8, 2l + 9 of a 16-row tile at 4l), so a lane's x is one 64-bit load."""
    if not quads:
        return f"{ind}vector.store {v}, %ov[{row}, %blk, %lane, %c0] : vector<4xf16>, view<[{'%P2' if row == '%jb' else '%P'}]x{nb}x32x4xf16>\n"
    J = "%P2" if row == "%jb" else "%P"
    return f"""{ind}%qt = index.div %lane, %c4 : index %qi = index.rem %lane, %c4 : index %qh = index.div %qi, %c2 : index %ql = index.rem %qi, %c2 : index
{ind}%ql2 = index.mul %ql, %c2 : index %qt4 = index.madd %qt, %c4, %ql2 : index %qa = index.assume %qt4 [range(%qt4, 0, 30)] : index %qb = index.add %qa, %c1 : index
{ind}%qlo = vector.slice {v}[0] : vector<4xf16> -> vector<2xf16> %qhi = vector.slice {v}[2] : vector<4xf16> -> vector<2xf16>
{ind}%oq = buffer.view %{'xr' if row == '%jb' else 'xr2'}[%o0] : buffer -> view<[{J}]x{nb}x32x2x2xf16>
{ind}vector.store %qlo, %oq[{row}, %blk, %qa, %qh, %c0] : vector<2xf16>, view<[{J}]x{nb}x32x2x2xf16>
{ind}vector.store %qhi, %oq[{row}, %blk, %qb, %qh, %c0] : vector<2xf16>, view<[{J}]x{nb}x32x2x2xf16>
"""


def rot13(shared=True, quads=False):
    nb = H // 128
    return _head("x3mr_rot13" + ("" if shared else "_ns") + ("_q" if quads else ""), [("x", "buffer"), ("idx", "buffer"), ("suh", "buffer"), ("xr", "buffer"), ("t", "index")],
                 _waves_grid(2 * nb)) + f"""  %true1 = index.cmp eq, %c0, %c0 : index
  %cu = index.constant {2 * nb} : index %tot = index.mul %P, %cu : index
  %wg = kernel.workgroup.id<x> : index
  %gw_r = index.madd %wg, %c8, %wave : index
  %live = index.cmp ult, %gw_r, %tot : index
  scf.if %live {{
    %gw = index.assume %gw_r [range(%gw_r, 0, 9175039), lt(%gw_r, %tot)] : index
    %cnb = index.constant {nb} : index
    %job = index.div %gw, %cnb : index %blk = index.rem %gw, %cnb : index
    %pair = index.div %job, %c2 : index %wsel = index.rem %job, %c2 : index
{_pair("%pair", shared)}    scf.if %keep {{
      %srow = index.madd %eid, %c2, %wsel : index
      %xv = buffer.view %x[%o0] : buffer -> view<[%t]x{nb}x32x4xf32>
      %sv = buffer.view %suh[%o0] : buffer -> view<{2 * (E + 1)}x{nb}x32x4xf16>
      %xi = vector.load %xv[%tok, %blk, %lane, %c0] : view<[%t]x{nb}x32x4xf32> -> vector<4xf32>
      %s16 = vector.load %sv[%srow, %blk, %lane, %c0] : view<{2 * (E + 1)}x{nb}x32x4xf16> -> vector<4xf16>
      %s32 = vector.extf %s16 : vector<4xf16> to vector<4xf32>
      %xs = vector.mulf %xi, %s32 : vector<4xf32>
{gx._h128("%xs", "hr", "%lane")}      %jb = index.assume %job [range(%job, 0, {JMAX - 1}), lt(%job, %P2)] : index
      %hr16 = vector.fptrunc %hr : vector<4xf32> to vector<4xf16>
      %ov = buffer.view %xr[%o0] : buffer -> view<[%P2]x{nb}x32x4xf16>
{_store_rows("%hr16", "%jb", nb, quads, "      ")}    }}
  }}
  kernel.return
}}
"""


def gmv(stage, splits, rates=g3.RATES, shared=True):
    n, k = (I, H) if stage == "gu" else (H, I)
    tk, tn = k // 16, n // 16
    per = (tk + splits - 1) // splits
    name = f"x3mr_gmv_{stage}_s{splits}"
    jcount = "%P2" if stage == "gu" else "%P"
    grid = f"""  %P2 = index.mul %P, %c2 : index
  %cn = index.constant {n // 128} : index %cs = index.constant {splits} : index
  kernel.launch.config workgroups(%cn, {jcount}, %cs) workgroup_size(%c256, %c1, %c1) : index"""
    pair = "%pairj" if stage == "gu" else "%job"
    colsel = ("  %wsel = index.rem %job, %c2 : index\n  %col_off = index.mul %wsel, %c2 : index %col_k2 = index.add %col_off, %c1 : index\n"
              if stage == "gu" else "  %col_off = index.constant 4 : index %col_k2 = index.constant 5 : index\n")
    loops = [(r, g3._loop(r, tk, tn, JMAX, 1, "      ", f16x=True).replace("pipeline(%c2)", "pipeline(%c2) unroll(%c2)")) for r in rates]
    tys = "vector<4xf32>, vector<4xf32>"

    def names(r):
        return [f"%af0_{r}", f"%sf0_{r}"]

    def chain(i, ind):
        r, body = loops[i]
        if i == len(loops) - 1:
            return body, names(r)
        res = [f"%R{i}_{q}" for q in range(2)]
        inner, inn = chain(i + 1, ind + "  ")
        return (f"{ind}%is{r} = scalar.cmpi eq, %k2v, %ir{r} : i32\n"
                f"{ind}{', '.join(res)} = scf.if %is{r} -> ({tys}) {{\n{body}{ind}  scf.yield {', '.join(names(r))} : {tys}\n"
                f"{ind}}} else {{\n{inner}{ind}  scf.yield {', '.join(inn)} : {tys}\n{ind}}}\n"), res

    ch, outs = chain(0, "    ")
    return _head(name, [("xr", "buffer"), ("idx", "buffer"), ("blob", "buffer"), ("table", "buffer"), ("part", "buffer"),
                        ("t", "index")], grid) + f"""  %true1 = index.cmp eq, %c0, %c0 : index
  %iffff = scalar.constant 65535 : i32 %i5 = scalar.constant 5 : i32 %i31 = scalar.constant 31 : i32
  {g3._shift_consts()}
  {" ".join(f"%ik{4 * r} = scalar.constant {4 * r} : i32 %if{r} = scalar.constant {r // 2 - 16 + 128 * r} : i32 %ir{r} = scalar.constant {r} : i32" for r in rates)}
  %vmul = vector.splati {gx.MUL1 - (1 << 32)} : vector<8xi32>
  %ones8 = vector.splati 1 : vector<32xi8> %v6400 = vector.splati 25600 : vector<8xi32>
  %onesh = vector.splatf 1.0 : vector<8xf16> %z4 = vector.splatf 0.0 : vector<4xf32>
  %f1534 = scalar.constant 1534.0 : f32 %fkinv = scalar.constant {gx.KINV!r} : f32 %zf1 = scalar.constant 0.0 : f32
  %nb_r = kernel.workgroup.id<x> : index %nb = index.assume %nb_r [range(%nb_r, 0, {n // 128 - 1})] : index
  %job_r = kernel.workgroup.id<y> : index %job = index.assume %job_r [lt(%job_r, {jcount})] : index
  %ks_r = kernel.workgroup.id<z> : index %ks = index.assume %ks_r [range(%ks_r, 0, {splits - 1})] : index
  %pairj = index.div %job, %c2 : index
{_pair(pair, shared)}{colsel}  scf.if %keep {{
    %tbv = buffer.view %table[%o0] : buffer -> view<{E + 1}x8xi32>
    %of32 = view.load %tbv[%eid, %col_off] : view<{E + 1}x8xi32> -> i32 %k2v = view.load %tbv[%eid, %col_k2] : view<{E + 1}x8xi32> -> i32
    %ofs = index.cast %of32 : i32 to index
    %li = index.cast %lane : index to i32
    %nbw = index.constant {NBW} : index
    %bw0 = buffer.view %blob[%o0] : buffer -> view<[%nbw]xi32> %wbuf = buffer.assume.noalias %blob : buffer %c4o = index.constant 4 : offset %i65536 = scalar.constant 65536 : i32
    %l4 = index.rem %lane, %c4 : index %ld4 = index.div %lane, %c4 : index
    %r0 = index.mul %l4, %c2 : index %r2 = index.add %r0, %c8 : index
    %col0 = index.madd %wave, %c16, %ld4 : index %col1 = index.add %col0, %c8 : index
    %nt = index.madd %nb, %c8, %wave : index
    %ctn = index.constant {tn} : index %ctk = index.constant {tk} : index %cper = index.constant {per} : index
    %xv = buffer.view %xr[%o0] : buffer -> view<{JMAX}x{tk}x16xf16>
    %jrow0 = index.assume %job [range(%job, 0, {JMAX - 1})] : index
    %kt0 = index.mul %ks, %cper : index
    %kt1_r = index.add %kt0, %cper : index %kt1 = index.min %kt1_r, %ctk : index
    %sxk0 = index.add %kt0, %lane : index
    %sxacc = scf.for %sk_r = [%sxk0 to %kt1 step %c32](%sa = %zf1 : f32) -> (f32) {{
      %sk = index.assume %sk_r [range(%sk_r, 0, {tk - 1})] : index
      %sxh = vector.load %xv[%jrow0, %sk, %c0] : view<{JMAX}x{tk}x16xf16> -> vector<16xf16>
      %sxf = vector.extf %sxh : vector<16xf16> to vector<16xf32>
      %sxs = vector.reduce<addf> %sxf, %zf1 : vector<16xf32>, f32
      %sna = scalar.addf %sa, %sxs : f32
      scf.yield %sna : f32
    }}
{_wave_sum32("%sxacc", "sxw")}
{ch}    %A = vector.addf {outs[0]}, %z4 : vector<4xf32> %SX = vector.addf {outs[1]}, %z4 : vector<4xf32>
    %Ac0a = vector.extract %A[%c0] : vector<4xf32> -> f32 %Ac0b = vector.extract %A[%c1] : vector<4xf32> -> f32
    %Ac1a = vector.extract %A[%c2] : vector<4xf32> -> f32 %Ac1b = vector.extract %A[%c3] : vector<4xf32> -> f32
    %Sa = vector.extract %SX[%c0] : vector<4xf32> -> f32 %Sb = vector.extract %SX[%c1] : vector<4xf32> -> f32
    %c0s = scalar.addf %Ac0a, %Ac0b : f32 %c1s = scalar.addf %Ac1a, %Ac1b : f32 %sxs = scalar.addf %Sa, %Sb : f32
{_red4("%c0s", "r0s")}{_red4("%c1s", "r1s")}    %corr = scalar.mulf %sxw, %f1534 : f32
    %d0 = scalar.subf %r0s, %corr : f32 %d1 = scalar.subf %r1s, %corr : f32
    %y0 = scalar.mulf %d0, %fkinv : f32 %y1 = scalar.mulf %d1, %fkinv : f32
    %w0l = index.cmp eq, %l4, %c0 : index
    scf.if %w0l {{
      %pv = buffer.view %part[%o0] : buffer -> view<{splits}x[{jcount}]x{n}xf32>
      %cb = index.mul %nb, %c128 : index
      %pc0 = index.add %cb, %col0 : index %pc1 = index.add %cb, %col1 : index
      view.store %y0, %pv[%ks, %job, %pc0] : f32, view<{splits}x[{jcount}]x{n}xf32>
      view.store %y1, %pv[%ks, %job, %pc1] : f32, view<{splits}x[{jcount}]x{n}xf32>
    }}
  }}
  kernel.return
}}
""".replace("x[%P2]x", "x[%P2]x").replace("x[%P]x", "x[%P]x")


def act(splits, shared=True, quads=False):
    nb = I // 128
    sums = []
    for w in (0, 1):
        cur = None
        for s in range(splits):
            sums.append(f"      %p{w}_{s} = vector.load %pv[%csp{s}, %j{w}, %blk, %lane, %c0] : view<{splits}x[%P2]x{nb}x32x4xf32> -> vector<4xf32>")
            if cur is None:
                cur = f"%p{w}_{s}"
            else:
                sums.append(f"      %q{w}_{s} = vector.addf {cur}, %p{w}_{s} : vector<4xf32>")
                cur = f"%q{w}_{s}"
        sums.append(f"      %sum{w} = vector.addf {cur}, %zv : vector<4xf32>")
    sc = " ".join(f"%csp{s} = index.constant {s} : index" for s in range(splits))
    return _head(f"x3mr_act{'' if shared else '_ns'}{'_q' if quads else ''}_s{splits}", [("part", "buffer"), ("idx", "buffer"), ("wts", "buffer"), ("svh13", "buffer"), ("suh2", "buffer"),
                                         ("xr2", "buffer"), ("t", "index")], _waves_grid(nb)) + f"""  %true1 = index.cmp eq, %c0, %c0 : index
  {sc} %zv = vector.splatf 0.0 : vector<4xf32>
  %cu = index.constant {nb} : index %tot = index.mul %P, %cu : index
  %wg = kernel.workgroup.id<x> : index
  %gw_r = index.madd %wg, %c8, %wave : index
  %live = index.cmp ult, %gw_r, %tot : index
  scf.if %live {{
    %gw = index.assume %gw_r [range(%gw_r, 0, 1048575), lt(%gw_r, %tot)] : index
    %cnb = index.constant {nb} : index
    %pair_r = index.div %gw, %cnb : index %pair = index.assume %pair_r [range(%pair_r, 0, {8192 * S1 - 1}), lt(%pair_r, %P)] : index
    %blk = index.rem %gw, %cnb : index
{_pair("%pair", shared)}    scf.if %keep {{
      %j0_r = index.mul %pair, %c2 : index %j0 = index.assume %j0_r [lt(%j0_r, %P2)] : index
      %j1_r = index.add %j0, %c1 : index %j1 = index.assume %j1_r [lt(%j1_r, %P2)] : index
      %pv = buffer.view %part[%o0] : buffer -> view<{splits}x[%P2]x{nb}x32x4xf32>
{chr(10).join(sums)}
      %svv = buffer.view %svh13[%o0] : buffer -> view<{2 * (E + 1)}x{nb}x32x4xf16>
      %e2 = index.mul %eid, %c2 : index %e2u = index.add %e2, %c1 : index
      %svg16 = vector.load %svv[%e2, %blk, %lane, %c0] : view<{2 * (E + 1)}x{nb}x32x4xf16> -> vector<4xf16>
      %svu16 = vector.load %svv[%e2u, %blk, %lane, %c0] : view<{2 * (E + 1)}x{nb}x32x4xf16> -> vector<4xf16>
      %svg = vector.extf %svg16 : vector<4xf16> to vector<4xf32>
      %svu = vector.extf %svu16 : vector<4xf16> to vector<4xf32>
{gx._h128("%sum0", "hg", "%lane")}{gx._h128("%sum1", "hu", "%lane")}      %g = vector.mulf %hg, %svg : vector<4xf32>
      %u = vector.mulf %hu, %svu : vector<4xf32>
      %lim = vector.splatf {LIMIT!r} : vector<4xf32> %nlim = vector.splatf {-LIMIT!r} : vector<4xf32>
      %gc = vector.minnumf %g, %lim : vector<4xf32>
      %uc0 = vector.maxnumf %u, %nlim : vector<4xf32> %uc = vector.minnumf %uc0, %lim : vector<4xf32>
      %sg = vector.logisticf<afn> %gc : vector<4xf32>
      %sl = vector.mulf %gc, %sg : vector<4xf32>
      %actv = vector.mulf %sl, %uc : vector<4xf32>
      %wtv = buffer.view %wts[%o0] : buffer -> view<[%t]x{KU}xf32>
      %wr = view.load %wtv[%tok, %slot_c] : view<[%t]x{KU}xf32> -> f32
      %one = scalar.constant 1.0 : f32
      %wsel = scf.select %routed, %wr, %one : f32
      %wsv = vector.splat %wsel : vector<4xf32>
      %hh = vector.mulf %actv, %wsv : vector<4xf32>
      %s2v = buffer.view %suh2[%o0] : buffer -> view<{E + 1}x{nb}x32x4xf16>
      %s216 = vector.load %s2v[%eid, %blk, %lane, %c0] : view<{E + 1}x{nb}x32x4xf16> -> vector<4xf16>
      %s2 = vector.extf %s216 : vector<4xf16> to vector<4xf32>
      %hs = vector.mulf %hh, %s2 : vector<4xf32>
{gx._h128("%hs", "hr", "%lane")}      %hr16 = vector.fptrunc %hr : vector<4xf32> to vector<4xf16>
      %ov = buffer.view %xr2[%o0] : buffer -> view<[%P]x{nb}x32x4xf16>
{_store_rows("%hr16", "%pair", nb, quads, "      ")}    }}
  }}
  kernel.return
}}
"""


def out(splits, shared=True):
    """One wave per (token, 128-block of H): sum over kept slots of H128(sum splits) * svh2[e], slots in order."""
    nb = H // 128
    body, acc = [], "%zv"
    for sl in range(S1):
        body.append(f"    %psl{sl} = index.add %pbase, %csl{sl} : index")
        if sl < KU:
            body.append(f"    %ei{sl}32 = view.load %idv[%tok, %csl{sl}] : view<[%t]x{KU}xi32> -> i32\n"
                        f"    %kp{sl} = scalar.cmpi sge, %ei{sl}32, %i0 : i32 %ei{sl}c = scalar.maxsi %ei{sl}32, %i0 : i32\n"
                        f"    %ei{sl}r = index.cast %ei{sl}c : i32 to index %e{sl} = index.assume %ei{sl}r [range(%ei{sl}r, 0, {E - 1})] : index")
        else:
            body.append(f"    %e{sl} = index.constant {E} : index %kp{sl} = scalar.cmpi {'eq' if shared else 'ne'}, %i0, %i0 : i32")
        body.append(f"    %acc{sl} = scf.if %kp{sl} -> (vector<4xf32>) {{")
        cur = None
        for s in range(splits):
            body.append(f"      %p{sl}_{s} = vector.load %pv[%csp{s}, %psl{sl}, %blk, %lane, %c0] : view<{splits}x[%P]x{nb}x32x4xf32> -> vector<4xf32>")
            if cur is None:
                cur = f"%p{sl}_{s}"
            else:
                body.append(f"      %q{sl}_{s} = vector.addf {cur}, %p{sl}_{s} : vector<4xf32>")
                cur = f"%q{sl}_{s}"
        body.append(f"      %sv{sl}16 = vector.load %svv[%e{sl}, %blk, %lane, %c0] : view<{E + 1}x{nb}x32x4xf16> -> vector<4xf16>")
        body.append(f"      %sv{sl} = vector.extf %sv{sl}16 : vector<4xf16> to vector<4xf32>")
        body.append("".join("  " + ln + "\n" for ln in gx._h128(cur, f"ho{sl}", "%lane").rstrip("\n").split("\n")).rstrip("\n"))
        body.append(f"      %y{sl} = vector.mulf %ho{sl}, %sv{sl} : vector<4xf32>")
        body.append(f"      %an{sl} = vector.addf {acc}, %y{sl} : vector<4xf32>")
        body.append(f"      scf.yield %an{sl} : vector<4xf32>")
        body.append("    } else {")
        body.append(f"      scf.yield {acc} : vector<4xf32>")
        body.append("    }")
        acc = f"%acc{sl}"
    sc = " ".join(f"%csp{s} = index.constant {s} : index" for s in range(splits))
    slc = " ".join(f"%csl{sl} = index.constant {sl} : index" for sl in range(S1))
    grid = f"""  %cu = index.constant {nb} : index %tot = index.mul %t, %cu : index %tp = index.add %tot, %c7 : index
  %wgs = index.div %tp, %c8 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index"""
    return _head(f"x3mr_out{'' if shared else '_ns'}_s{splits}", [("part", "buffer"), ("idx", "buffer"), ("svh2", "buffer"), ("y", "buffer"), ("t", "index")],
                 grid) + f"""  {sc} {slc} %zv = vector.splatf 0.0 : vector<4xf32>
  %cu = index.constant {nb} : index %tot = index.mul %t, %cu : index
  %wg = kernel.workgroup.id<x> : index
  %gw_r = index.madd %wg, %c8, %wave : index
  %live = index.cmp ult, %gw_r, %tot : index
  scf.if %live {{
    %gw = index.assume %gw_r [range(%gw_r, 0, 1048575), lt(%gw_r, %tot)] : index
    %cnb = index.constant {nb} : index
    %tok_r = index.div %gw, %cnb : index %tok = index.assume %tok_r [range(%tok_r, 0, 8191), lt(%tok_r, %t)] : index
    %blk = index.rem %gw, %cnb : index
    %pbase = index.mul %tok, %cs1 : index
    %pv = buffer.view %part[%o0] : buffer -> view<{splits}x[%P]x{nb}x32x4xf32>
    %svv = buffer.view %svh2[%o0] : buffer -> view<{E + 1}x{nb}x32x4xf16>
    %idv = buffer.view %idx[%o0] : buffer -> view<[%t]x{KU}xi32>
{chr(10).join(body)}
    %yv = buffer.view %y[%o0] : buffer -> view<[%t]x{nb}x32x4xf32>
    vector.store {acc}, %yv[%tok, %blk, %lane, %c0] : vector<4xf32>, view<[%t]x{nb}x32x4xf32>
  }}
  kernel.return
}}
"""


def library_w64_shared(s1=4, s2=2):
    """Single-token decode MoE with the shared expert as slot KU: wave64 gmv x3mr_gmv64s_{gu|dn}_s{S} (+ x3mr_rot13, act, out)."""
    return "".join(gx.to_w64(gmv(st, sp)).replace(f"x3mr_gmv_{st}_s{sp}", f"x3mr_gmv64s_{st}_s{sp}") for st, sp in (("gu", s1), ("dn", s2)))


def library_w64(s1=4, s2=2, target=True):
    """The decode MoE without the shared expert (slot KU is skipped; it runs as a dense FFN, gen_ds4): gmv gu / dn as wave64
    kernels x3mr_gmv64_{gu|dn}_s{S}, x3mr_rot13_ns, x3mr_act_ns_s{S1}, x3mr_out_ns_s{S2}."""
    return ((gx.target64() if target else "") + "".join(gx.to_w64(gmv(st, sp, shared=False)).replace(f"x3mr_gmv_{st}_s{sp}", f"x3mr_gmv64_{st}_s{sp}")
                                                        for st, sp in (("gu", s1), ("dn", s2)))
            + rot13(shared=False) + act(s1, shared=False) + out(s2, shared=False))


def library(s1=4, s2=2):
    return rot13() + gmv("gu", s1) + act(s1) + gmv("dn", s2) + out(s2)
