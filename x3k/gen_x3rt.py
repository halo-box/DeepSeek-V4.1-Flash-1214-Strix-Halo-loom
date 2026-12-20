"""Runtime-token EXL3 dense linear for the trunk (%t is runtime): act -> mv (blocks of 4 tokens, K-split) -> epi.

  x3rt_act_k{K}(t)(x f32 [t][K] (row stride xs), suh f16 [K], xr f32 [t][K])
  x3rt_mv_n{N}_k{K}_s{S}(t)(xr, w trellis (one tensor, rate from args), k2 i32 arg, part f32 [S][t][N])
  x3rt_epi_n{N}_s{S}(t)(part, svh f16 [N], y f32 [t][N] (row stride ys, accumulate flag))
The weight's rate is an index launch arg (k2v); the mv dispatches to constant-shift loops (gen_gmv3._loop) per rate.
"""
import gen_exl3 as gx
import gen_gmv3 as g3
from gen_moe_x3 import _red4, NBW

MB = 4
DENSE = (10, 12)   # the rates of this quant's dense weights
WAVES = 8
CLASSES = (1, 2, 4, 6, 8)   # row counts with a tile loop of their own


def _head(name, args, grid):
    a = ", ".join(f"%{n}_arg: {ty}" for n, ty in args)
    bufs = [n for n, ty in args if ty == "buffer"]
    idxs = [n for n, ty in args if ty == "index" and n != "t"]
    asm = "".join(f"  %{n} = index.assume %{n}_arg [range(%{n}_arg, 0, 2147483646)] : index\n" for n in idxs)
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}(%t: index) {{
  %c1 = index.constant 1 : index %c3 = index.constant 3 : index %c4 = index.constant 4 : index %c7 = index.constant 7 : index
  %c8 = index.constant 8 : index %c256 = index.constant 256 : index
{grid}
}} launch({a}) {{
  {", ".join(f"%{n}" for n in bufs)} = buffer.assume.noalias {", ".join(f"%{n}_arg" for n in bufs)} : {", ".join(["buffer"] * len(bufs))}
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
{asm}{gx.CONSTS}"""


def act(k, f16=False):
    """f16: xr is stored as f16 (x3rt_act_k{K}_h, the input of the x3g big-tile GEMM)."""
    nb = k // 128
    name = f"x3rt_act_k{k}" + ("_h" if f16 else "")
    xt = "f16" if f16 else "f32"
    grid = f"""  %cnb = index.constant {nb} : index %tot = index.mul %t, %cnb : index %tp = index.add %tot, %c7 : index
  %wgs = index.div %tp, %c8 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index"""
    return _head(name, [("x", "buffer"), ("suh", "buffer"), ("xr", "buffer"), ("t", "index"), ("xs", "index"), ("xoff", "index")], grid) + f"""  %wg = kernel.workgroup.id<x> : index
  %blk_r = index.madd %wg, %c8, %wave : index
  %cnb = index.constant {nb} : index %tot = index.mul %t, %cnb : index
  %live = index.cmp ult, %blk_r, %tot : index
  scf.if %live {{
    %blk = index.assume %blk_r [range(%blk_r, 0, 1048575), lt(%blk_r, %tot)] : index
    %row_r = index.div %blk, %cnb : index %row = index.assume %row_r [range(%row_r, 0, 8191), lt(%row_r, %t)] : index
    %kb = index.rem %blk, %cnb : index
    %c128 = index.constant 128 : index %c4b = index.constant 4 : index
    %xo_q = index.mul %row, %xs : index %xo_r = index.add %xo_q, %xoff : index
    %xo = index.assume %xo_r [range(%xo_r, 0, 268435455)] : index
    %xbase = index.cast %xo : index to offset
    %o4 = index.constant 4 : offset
    %xb = index.scale %xo, %o4 : index, offset -> offset
    %xv = buffer.view %x[%xb] : buffer -> view<{nb}x32x4xf32>
    %sv = buffer.view %suh[%o0] : buffer -> view<{nb}x32x4xf16>
    %ov = buffer.view %xr[%o0] : buffer -> view<[%t]x{nb}x32x4x{xt}>
    %xin = vector.load %xv[%kb, %lane, %c0] : view<{nb}x32x4xf32> -> vector<4xf32>
    %s16 = vector.load %sv[%kb, %lane, %c0] : view<{nb}x32x4xf16> -> vector<4xf16>
    %s32 = vector.extf %s16 : vector<4xf16> to vector<4xf32>
    %xsc = vector.mulf %xin, %s32 : vector<4xf32>
{gx._h128("%xsc", "hx", "%lane")}{"    %hxh = vector.fptrunc %hx : vector<4xf32> to vector<4xf16>" + chr(10) if f16 else ""}    vector.store {"%hxh" if f16 else "%hx"}, %ov[%row, %kb, %lane, %c0] : vector<4x{xt}>, view<[%t]x{nb}x32x4x{xt}>
  }}
  kernel.return
}}
"""


def _rows(n, tk, tn, splits, rates, m):
    """The weight pass of a block's first m rows, its sums and stores."""
    loops = [(r, g3._loop(r, tk, tn, 8192, m, "    ")) for r in rates]
    tys = ", ".join(["vector<4xf32>"] * (2 * m))

    def names(r):
        return [x for q in range(m) for x in (f"%af{q}_{r}", f"%sf{q}_{r}")]

    def chain(i, ind):
        r, body = loops[i]
        if i == len(loops) - 1:
            return body, names(r)
        res = [f"%R{i}_{q}" for q in range(2 * m)]
        inner, inn = chain(i + 1, ind + "  ")
        return (f"{ind}%is{r} = scalar.cmpi eq, %k2v, %ir{r} : i32\n"
                f"{ind}{', '.join(res)} = scf.if %is{r} -> ({tys}) {{\n{body}{ind}  scf.yield {', '.join(names(r))} : {tys}\n"
                f"{ind}}} else {{\n{inner}{ind}  scf.yield {', '.join(inn)} : {tys}\n{ind}}}\n"), res

    ch, outs = chain(0, "  ")
    fin, stores = [], []
    for q in range(m):
        fin.append(f"""  %A{q} = vector.addf {outs[2 * q]}, %z4 : vector<4xf32> %SX{q} = vector.addf {outs[2 * q + 1]}, %z4 : vector<4xf32>
  %A{q}c0a = vector.extract %A{q}[%c0] : vector<4xf32> -> f32 %A{q}c0b = vector.extract %A{q}[%c1] : vector<4xf32> -> f32
  %A{q}c1a = vector.extract %A{q}[%c2] : vector<4xf32> -> f32 %A{q}c1b = vector.extract %A{q}[%c3] : vector<4xf32> -> f32
  %S{q}a = vector.extract %SX{q}[%c0] : vector<4xf32> -> f32 %S{q}b = vector.extract %SX{q}[%c1] : vector<4xf32> -> f32
  %c0s{q} = scalar.addf %A{q}c0a, %A{q}c0b : f32 %c1s{q} = scalar.addf %A{q}c1a, %A{q}c1b : f32 %sxs{q} = scalar.addf %S{q}a, %S{q}b : f32
{_red4(f"%c0s{q}", f"r0_{q}")}{_red4(f"%c1s{q}", f"r1_{q}")}{_red4(f"%sxs{q}", f"rs_{q}")}  %corr{q} = scalar.mulf %rs_{q}, %f1534 : f32
  %d0_{q} = scalar.subf %r0_{q}, %corr{q} : f32 %d1_{q} = scalar.subf %r1_{q}, %corr{q} : f32
  %y0_{q} = scalar.mulf %d0_{q}, %fkinv : f32 %y1_{q} = scalar.mulf %d1_{q}, %fkinv : f32""")
        stores.append(f"""    %ok{q} = index.cmp ult, %tr{q}, %t : index
    scf.if %ok{q} {{
      %trs{q} = index.assume %tr{q} [range(%tr{q}, 0, 8191), lt(%tr{q}, %t)] : index
      view.store %y0_{q}, %pv[%ks, %trs{q}, %pc0] : f32, view<{splits}x[%t]x{n}xf32>
      view.store %y1_{q}, %pv[%ks, %trs{q}, %pc1] : f32, view<{splits}x[%t]x{n}xf32>
    }}""")
    return f"""{ch}{chr(10).join(fin)}
  %w0l = index.cmp eq, %l4, %c0 : index
  scf.if %w0l {{
    %pv = buffer.view %part[%o0] : buffer -> view<{splits}x[%t]x{n}xf32>
    %cb = index.mul %nb, %c128 : index
    %pc0 = index.add %cb, %col0 : index %pc1 = index.add %cb, %col1 : index
{chr(10).join(stores)}
  }}
"""


UNROLLED = {(32768, 1280), (1024, 4096)}   # 2 to 5% faster unrolled; the other shapes are slower


def mv(n, k, splits, rates=DENSE, mb=MB, live=False):
    """grid (n/128, ceil(t/mb), splits); tokens mb b .. mb b + mb - 1 (clamped to t - 1, stores guarded). mb 8 (name _b8): one weight pass
    for 5 to 8 tokens. A block computes 1, 2, 4 or 8 rows, whatever covers the last live one (live, name _lv: %info word 2; else t)."""
    tk, tn = k // 16, n // 16
    per = (tk + splits - 1) // splits
    name = f"x3rt_mv_n{n}_k{k}_s{splits}" + ("" if mb == MB else f"_b{mb}") + ("_lv" if live else "")
    grid = f"""  %cn = index.constant {n // 128} : index %cs = index.constant {splits} : index
  %cmb = index.constant {mb} : index %cmb1 = index.constant {mb - 1} : index %tp = index.add %t, %cmb1 : index %nbk = index.div %tp, %cmb : index
  kernel.launch.config workgroups(%cn, %nbk, %cs) workgroup_size(%c256, %c1, %c1) : index"""
    rows = "".join(f"""  %tr{q} = index.madd %tb, %cmb, %cq{q} : index %trc{q} = index.min %tr{q}, %tlast : index
  %jrow{q} = index.assume %trc{q} [range(%trc{q}, 0, 8191), lt(%trc{q}, %t)] : index
""" for q in range(mb))
    classes = [m for m in CLASSES if m <= mb]
    pick = f"  %row0 = index.mul %tb, %cmb : index %some = index.cmp ult, %row0, %nlive : index\n  scf.if %some {{\n  %left = index.sub %nlive, %row0 : index\n"
    for m in classes[:-1]:
        pick += f"  %cls{m} = index.constant {m} : index %fit{m} = index.cmp ule, %left, %cls{m} : index\n  scf.if %fit{m} {{\n" + _rows(n, tk, tn, splits, rates, m) + "  } else {\n"
    pick += _rows(n, tk, tn, splits, rates, mb) + "  }\n" * len(classes)
    if live:
        count = f"""  %inv = buffer.view %info[%o0] : buffer -> view<[%t]x4xi32> %cw2 = index.constant 2 : index %ci0 = scalar.constant 0 : i32
  %nlive_r = scf.for %e = [%c0 to %t step %c1](%last = %c0 : index) -> (index) {{
    %eb = index.assume %e [lt(%e, %t)] : index %on32 = view.load %inv[%eb, %cw2] : view<[%t]x4xi32> -> i32 %on = scalar.cmpi ne, %on32, %ci0 : i32
    %nx = index.add %e, %c1 : index %ln = scf.select %on, %nx, %last : index
    scf.yield %ln : index
  }}
  %nlive = index.assume %nlive_r [range(%nlive_r, 0, 8192)] : index
"""
    else:
        count = "  %nlive = index.add %t, %c0 : index\n"
    body = f"""  %iffff = scalar.constant 65535 : i32 %i5 = scalar.constant 5 : i32 %i31 = scalar.constant 31 : i32
  {g3._shift_consts()}
  {" ".join(f"%ik{4 * r} = scalar.constant {4 * r} : i32 %if{r} = scalar.constant {r // 2 - 16 + 128 * r} : i32 %ir{r} = scalar.constant {r} : i32" for r in rates)}
  %vmul = vector.splati {gx.MUL1 - (1 << 32)} : vector<8xi32>
  %ones8 = vector.splati 1 : vector<32xi8> %v6400 = vector.splati 25600 : vector<8xi32>
  %onesh = vector.splatf 1.0 : vector<8xf16> %z4 = vector.splatf 0.0 : vector<4xf32>
  %f1534 = scalar.constant 1534.0 : f32 %fkinv = scalar.constant {gx.KINV!r} : f32
  {" ".join(f"%cq{q} = index.constant {q} : index" for q in range(mb))}
  %nb_r = kernel.workgroup.id<x> : index %nb = index.assume %nb_r [range(%nb_r, 0, {n // 128 - 1})] : index
  %cmb = index.constant {mb} : index %cmb1 = index.constant {mb - 1} : index %tp3 = index.add %t, %cmb1 : index %nbk = index.div %tp3, %cmb : index
  %tb_r = kernel.workgroup.id<y> : index %tb = index.assume %tb_r [lt(%tb_r, %nbk)] : index
  %ks_r = kernel.workgroup.id<z> : index %ks = index.assume %ks_r [range(%ks_r, 0, {splits - 1})] : index
  %tlast = index.sub %t, %c1 : index
{rows}{count}  %k2v = index.cast %k2 : index to i32
  %ofs = index.constant 0 : index
  %li = index.cast %lane : index to i32
  %nbw = index.constant {NBW} : index
  %bw0 = buffer.view %w[%o0] : buffer -> view<[%nbw]xi32> %wbuf = buffer.assume.noalias %w : buffer %c4o = index.constant 4 : offset %i65536 = scalar.constant 65536 : i32
  %l4 = index.rem %lane, %c4 : index %ld4 = index.div %lane, %c4 : index
  %r0 = index.mul %l4, %c2 : index %r2 = index.add %r0, %c8 : index
  %col0 = index.madd %wave, %c16, %ld4 : index %col1 = index.add %col0, %c8 : index
  %nt = index.madd %nb, %c8, %wave : index
  %ctn = index.constant {tn} : index %ctk = index.constant {tk} : index %cper = index.constant {per} : index
  %xv = buffer.view %xr[%o0] : buffer -> view<8192x{tk}x16xf32>
  %kt0 = index.mul %ks, %cper : index
  %kt1_r = index.add %kt0, %cper : index %kt1 = index.min %kt1_r, %ctk : index
{pick}  kernel.return
}}
"""
    return _head(name, [("xr", "buffer"), ("w", "buffer"), ("part", "buffer"), ("t", "index"), ("k2", "index")] + ([("info", "buffer")] if live else []), grid) + (body.replace("pipeline(%c2)", "pipeline(%c2) unroll(%c2)") if (n, k) in UNROLLED else body)


def epi(n, splits, half=False):
    """y[t][n] (row stride ys elements) = svh * H128(sum_s part[s][t]) / sqrt(128); acc != 0 adds into y. half: part is f16 (gen_x3gemm.gemm_big)."""
    nb = n // 128
    name = f"x3rt_epi_n{n}_s{splits}" + ("_h" if half else "")
    grid = f"""  %cnb = index.constant {nb} : index %tot = index.mul %t, %cnb : index %tp = index.add %tot, %c7 : index
  %wgs = index.div %tp, %c8 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index"""
    sums, cur = [], None
    ty = "f16" if half else "f32"
    for s in range(splits):
        sums.append(f"    %csp{s} = index.constant {s} : index %p{s}{'h' if half else ''} = vector.load %pv[%csp{s}, %row, %kb, %lane, %c0] : view<{splits}x[%t]x{nb}x32x4x{ty}> -> vector<4x{ty}>"
                    + (f" %p{s} = vector.extf %p{s}h : vector<4xf16> to vector<4xf32>" if half else ""))
        if cur is None:
            cur = f"%p{s}"
        else:
            sums.append(f"    %q{s} = vector.addf {cur}, %p{s} : vector<4xf32>")
            cur = f"%q{s}"
    return _head(name, [("part", "buffer"), ("svh", "buffer"), ("y", "buffer"), ("t", "index"), ("ys", "index"), ("acc", "index"), ("yoff", "index")], grid) + f"""  %wg = kernel.workgroup.id<x> : index
  %blk_r = index.madd %wg, %c8, %wave : index
  %cnb = index.constant {nb} : index %tot = index.mul %t, %cnb : index
  %live = index.cmp ult, %blk_r, %tot : index
  scf.if %live {{
    %blk = index.assume %blk_r [range(%blk_r, 0, 1048575), lt(%blk_r, %tot)] : index
    %row_r = index.div %blk, %cnb : index %row = index.assume %row_r [range(%row_r, 0, 8191), lt(%row_r, %t)] : index
    %kb = index.rem %blk, %cnb : index
    %pv = buffer.view %part[%o0] : buffer -> view<{splits}x[%t]x{nb}x32x4x{ty}>
{chr(10).join(sums)}
    %svv = buffer.view %svh[%o0] : buffer -> view<{nb}x32x4xf16>
    %sv16 = vector.load %svv[%kb, %lane, %c0] : view<{nb}x32x4xf16> -> vector<4xf16>
    %sv32 = vector.extf %sv16 : vector<4xf16> to vector<4xf32>
{gx._h128(cur, "ho", "%lane")}    %yo = vector.mulf %ho, %sv32 : vector<4xf32>
    %yo_q = index.mul %row, %ys : index %yo_r = index.add %yo_q, %yoff : index %yo_i = index.assume %yo_r [range(%yo_r, 0, 268435455)] : index
    %o4 = index.constant 4 : offset
    %yb = index.scale %yo_i, %o4 : index, offset -> offset
    %yv = buffer.view %y[%yb] : buffer -> view<{nb}x32x4xf32>
    %doacc = index.cmp ne, %acc, %c0 : index
    %prev = vector.load %yv[%kb, %lane, %c0] : view<{nb}x32x4xf32> -> vector<4xf32>
    %z4e = vector.splatf 0.0 : vector<4xf32>
    %base = scf.select %doacc, %prev, %z4e : vector<4xf32>
    %out = vector.addf %base, %yo : vector<4xf32>
    vector.store %out, %yv[%kb, %lane, %c0] : vector<4xf32>, view<{nb}x32x4xf32>
  }}
  kernel.return
}}
"""


def _rep(text, old, new):
    assert text.count(old) >= 1, old[:80]
    return text.replace(old, new)


def act_g(k, G):
    """act over G groups of rows: x rows g * t + tok (group-major), suh [G][k]; xr rows likewise ([G t][k])."""
    nb = k // 128
    s = act(k).replace(f"x3rt_act_k{k}", f"x3rt_act_k{k}_g{G}")
    s = _rep(s, "%tot = index.mul %t, %cnb : index %tp", f"%cg = index.constant {G} : index %tg = index.mul %t, %cg : index %tot = index.mul %tg, %cnb : index %tp")
    s = _rep(s, "  %cnb = index.constant {nb} : index %tot = index.mul %t, %cnb : index\n  %live".replace("{nb}", str(nb)),
             f"  %cnb = index.constant {nb} : index %cg = index.constant {G} : index %tg = index.mul %t, %cg : index %tot = index.mul %tg, %cnb : index\n  %live")
    s = _rep(s, "%row = index.assume %row_r [range(%row_r, 0, 8191), lt(%row_r, %t)] : index",
             "%row = index.assume %row_r [range(%row_r, 0, 8191), lt(%row_r, %tg)] : index %grp_r = index.div %row, %t : index "
             f"%grp = index.assume %grp_r [range(%grp_r, 0, {G - 1})] : index")
    s = _rep(s, f"%sv = buffer.view %suh[%o0] : buffer -> view<{nb}x32x4xf16>", f"%sv = buffer.view %suh[%o0] : buffer -> view<{G}x{nb}x32x4xf16>")
    s = _rep(s, f"vector.load %sv[%kb, %lane, %c0] : view<{nb}x32x4xf16>", f"vector.load %sv[%grp, %kb, %lane, %c0] : view<{G}x{nb}x32x4xf16>")
    s = s.replace(f"view<[%t]x{nb}x32x4xf32>", f"view<[%tg]x{nb}x32x4xf32>")
    return s


def mv_g(n, k, splits, G, rates=DENSE, mb=MB, live=False):
    """mv over G weight matrices stored back to back (trellis words grp * (k/16)(n/16) 4 k2 on): workgroup z = grp * splits + ks;
    x rows grp * t + tok; part [G * splits][t][n]."""
    tk, tn = k // 16, n // 16
    s = mv(n, k, splits, rates, mb, live).replace(f"x3rt_mv_n{n}_k{k}_s{splits}", f"x3rt_mv_n{n}_k{k}_s{splits}_g{G}")
    s = _rep(s, f"%cs = index.constant {splits} : index", f"%cs = index.constant {splits * G} : index")
    s = _rep(s, f"%ks_r = kernel.workgroup.id<z> : index %ks = index.assume %ks_r [range(%ks_r, 0, {splits - 1})] : index",
             f"%kz_r = kernel.workgroup.id<z> : index %kz = index.assume %kz_r [range(%kz_r, 0, {splits * G - 1})] : index "
             f"%csg = index.constant {splits} : index %ks_q = index.rem %kz, %csg : index %ks = index.assume %ks_q [range(%ks_q, 0, {splits - 1})] : index "
             f"%grp_q = index.div %kz, %csg : index %grp = index.assume %grp_q [range(%grp_q, 0, {G - 1})] : index")
    s = _rep(s, "  %ofs = index.constant 0 : index", f"  %cmw = index.constant {tk * tn * 4} : index %mw = index.mul %cmw, %k2 : index %ofs = index.mul %grp, %mw : index")
    for q in range(mb):
        s = _rep(s, f"%jrow{q} = index.assume %trc{q} [range(%trc{q}, 0, 8191), lt(%trc{q}, %t)] : index",
                 f"%jg{q} = index.madd %grp, %t, %trc{q} : index %jrow{q} = index.assume %jg{q} [range(%jg{q}, 0, 8191)] : index")
    s = s.replace(f"view<{splits}x[%t]x{n}xf32>", f"view<{splits * G}x[%t]x{n}xf32>")
    s = _rep(s, "%pv[%ks, ", "%pv[%kpart, ")
    s = _rep(s, "    %pv = buffer.view %part[%o0]", f"    %kpart = index.madd %grp, %csg, %ks : index\n    %pv = buffer.view %part[%o0]")
    return s


def epi_g(n, splits, G):
    """epi over G groups: y[tok][grp * n + c] (+ yoff, row stride ys) = svh[grp] * H128(sum_s part[grp * splits + s][tok])."""
    nb = n // 128
    s = epi(n, splits).replace(f"x3rt_epi_n{n}_s{splits}", f"x3rt_epi_n{n}_s{splits}_g{G}")
    s = _rep(s, "%tot = index.mul %t, %cnb : index %tp", f"%cg = index.constant {G} : index %tg = index.mul %t, %cg : index %tot = index.mul %tg, %cnb : index %tp")
    s = _rep(s, f"  %cnb = index.constant {nb} : index %tot = index.mul %t, %cnb : index\n  %live",
             f"  %cnb = index.constant {nb} : index %cg = index.constant {G} : index %tg = index.mul %t, %cg : index %tot = index.mul %tg, %cnb : index\n  %live")
    s = _rep(s, "%row_r = index.div %blk, %cnb : index %row = index.assume %row_r [range(%row_r, 0, 8191), lt(%row_r, %t)] : index",
             f"%gr_r = index.div %blk, %cnb : index %gr = index.assume %gr_r [range(%gr_r, 0, 8191), lt(%gr_r, %tg)] : index "
             f"%grp_q = index.div %gr, %t : index %grp = index.assume %grp_q [range(%grp_q, 0, {G - 1})] : index "
             f"%row_q = index.rem %gr, %t : index %row = index.assume %row_q [range(%row_q, 0, 8191), lt(%row_q, %t)] : index "
             f"%csg = index.constant {splits} : index %pbase = index.mul %grp, %csg : index")
    s = s.replace(f"view<{splits}x[%t]x{nb}x32x4xf32>", f"view<{splits * G}x[%t]x{nb}x32x4xf32>")
    for sp in range(splits):
        s = _rep(s, f"%p{sp} = vector.load %pv[%csp{sp}, ", f"%pi{sp} = index.add %pbase, %csp{sp} : index %p{sp} = vector.load %pv[%pi{sp}, ")
    s = _rep(s, f"%svv = buffer.view %svh[%o0] : buffer -> view<{nb}x32x4xf16>", f"%svv = buffer.view %svh[%o0] : buffer -> view<{G}x{nb}x32x4xf16>")
    s = _rep(s, f"vector.load %svv[%kb, %lane, %c0] : view<{nb}x32x4xf16>", f"vector.load %svv[%grp, %kb, %lane, %c0] : view<{G}x{nb}x32x4xf16>")
    s = _rep(s, "%yo_r = index.add %yo_q, %yoff : index", f"%cng = index.constant {n} : index %yog = index.madd %grp, %cng, %yoff : index %yo_r = index.add %yo_q, %yog : index")
    return s
