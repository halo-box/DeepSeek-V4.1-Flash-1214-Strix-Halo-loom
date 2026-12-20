"""EXL3 dense matvec for 5 to 63 rows on WMMA: a matrix instruction takes 16 rows at the price of one, so a wide decode step costs what its
weight read costs.

  x3m16_r{k2}_s{S}[_g{G}](t, n)(xr f32 [G t][k], w, part f32 [S][t16][n], t, k, n): workgroup (16-row tile, 256 columns, split) decodes
  its K range 64 at a time into LDS (gen_x3gemm's stage) and multiplies; t16 = t rounded up to 16 is part's row stride (epi below).
  _lv: %info (word 2 = live) as the last argument, tiles past the last live row only write zeros. _g{G}: G matrices stored back to back,
  x rows grp * t + row, part [G S][t16][n].
  x3rt_epi16_n{n}_s{S}[_g{G}]: gen_x3rt.epi / epi_g reading part with that stride.
"""
import re

import gen_exl3 as gx
import gen_x3gemm as xg
import gen_x3rt as rt

TN = 256


def _rep(s, old, new, n=1):
    assert s.count(old) == n, (s.count(old), old)
    return s.replace(old, new)


def fits(n, k):
    return n % TN == 0 and k % 64 == 0


def name(k2, S, G=1, live=False):
    return f"x3m16_r{k2}_s{S}" + (f"_g{G}" if G > 1 else "") + ("_lv" if live else "")


def rows16(t, out, ind="  "):
    """Lines that define the index out = t rounded up to 16."""
    o = out[1:]
    return (f"{ind}%{o}_15 = index.constant 15 : index %{o}_16 = index.constant 16 : index %{o}_u = index.add {t}, %{o}_15 : index "
            f"%{o}_d = index.div %{o}_u, %{o}_16 : index {out} = index.mul %{o}_d, %{o}_16 : index")


def matvec(k2, S, G=1, live=False):
    s = xg.gemm(k2, TN).replace(xg.name(k2, TN), name(k2, S, G, live))
    s = _rep(s, "  %c64 = index.constant 64 : index %ctnw = index.constant 256 : index\n  %c256 = index.constant 256 : index\n  %row_tiles = index.div %rows, %c64 : index",
             f"  %c16g = index.constant 16 : index %c15g = index.constant 15 : index %ctnw = index.constant 256 : index %csg = index.constant {S * G} : index\n"
             "  %c256 = index.constant 256 : index\n  %rows_up = index.add %rows, %c15g : index %row_tiles = index.div %rows_up, %c16g : index")
    s = _rep(s, "workgroups(%row_tiles, %out_tiles, %c1)", "workgroups(%row_tiles, %out_tiles, %csg)")
    s = _rep(s, "%rows = index.assume %rows_arg [range(%rows_arg, 64, 8192), multiple_of(%rows_arg, 64)] : index",
             "%rows = index.assume %rows_arg [range(%rows_arg, 1, 8192)] : index")
    s = _rep(s, "%row_tile_count = index.div %rows, %c64 : index",
             "%c15r = index.constant 15 : index %rows_u = index.add %rows, %c15r : index %row_tile_count = index.div %rows_u, %c16 : index %t16 = index.mul %row_tile_count, %c16 : index")
    s = _rep(s, "  %row_origin = index.mul %row_group, %c64 : index\n", "  %row_origin = index.mul %row_group, %c16 : index\n")
    s = _rep(s, "  %wave_row_u = index.mul %wave_row_group, %c16 : index\n", "  %wave_row_u = index.mul %wave_row_group, %c0 : index\n")
    s = _rep(s, "  %wave_col_u = index.mul %wave_out_group, %chalf : index\n  %wave_col = index.assume %wave_col_u [range(%wave_col_u, 0, 128)] : index",
             "  %c32w = index.constant 32 : index %wave_col_u = index.mul %wave, %c32w : index\n  %wave_col = index.assume %wave_col_u [range(%wave_col_u, 0, 224)] : index")
    s = _rep(s, "%x_bytes = index.constant 9216 : offset", "%x_bytes = index.constant 2304 : offset")
    s = s.replace("view<64x72xf16>", "view<16x72xf16>")
    s = _rep(s, "  %bx_row = index.assume %x_row [lt(%x_row, %rows)] : index",
             "  %rlast = index.sub %rows, %c1 : index %x_rowc = index.min %x_row, %rlast : index %bx_row = index.assume %x_rowc [range(%x_rowc, 0, 8191), lt(%x_rowc, %rows)] : index\n"
             "  %holds = index.cmp ult, %stage_row, %c16 : index")
    s = _rep(s, "    %x_col = index.add %k_origin, %stage_col : index\n", "    %x_col = index.add %k_origin, %stage_col : index\n    scf.if %holds {\n    %st_row = index.assume %stage_row [range(%stage_row, 0, 15)] : index\n")
    s = _rep(s, "vector.store %xh, %x_stage_view[%stage_row, %stage_col] : vector<16xf16>, view<16x72xf16>\n",
             "vector.store %xh, %x_stage_view[%st_row, %stage_col] : vector<16xf16>, view<16x72xf16>\n    }\n")
    s = _rep(s, "  %k_steps = index.div %k, %c64 : index\n",
             f"  %k_all = index.div %k, %c64 : index %csp = index.constant {S} : index %csp1 = index.constant {S - 1} : index %k_up = index.add %k_all, %csp1 : index %k_per = index.div %k_up, %csp : index\n"
             f"  %ks_r = kernel.workgroup.id<z> : index %ks = index.assume %ks_r [range(%ks_r, 0, {S - 1})] : index\n"
             "  %k_lo = index.mul %ks, %k_per : index %k_hi0 = index.add %k_lo, %k_per : index %k_hi = index.min %k_hi0, %k_all : index\n")
    s = _rep(s, "scf.for %step = [%c0 to %k_steps step %c1]", "scf.for %step_r = [%k_lo to %k_hi step %c1]")
    s = _rep(s, "    %k_origin = index.mul %step, %c64 : index\n", "    %step = index.assume %step_r [range(%step_r, 0, 1023), lt(%step_r, %k_all)] : index\n    %k_origin = index.mul %step, %c64 : index\n")
    s = _rep(s, "  %tile_first = index.madd %row_origin, %n, %out_origin : index\n",
             "  %ksp_r = kernel.workgroup.id<z> : index %prow0 = index.madd %ksp_r, %t16, %row_origin : index %tile_first = index.madd %prow0, %n, %out_origin : index\n")
    s = s.replace("view<64x256xf32, %y_layout>", "view<16x256xf32, %y_layout>")
    na = TN // 32
    for r in range(2, na):   # a wave owns 32 of the 256 columns: two accumulators
        s = re.sub(rf"  %ys{r} = .*\n  %yc{r}r = .*\n  vector\.fragment\.store<result> %ys{r}, .*\n", "", s)
    s = re.sub(r"(?m)^    %(?:rv|rhs|na)[2-7]_\d = .*\n", "", s)
    s = re.sub(r"(?m)^    %wcr[2-7] = .*\n", "", s)
    s = re.sub(r", %acc[2-7]_raw\b", "", s)
    s = re.sub(r", %a[2-7]_acc = %init", "", s)
    s = re.sub(r", %na[2-7]_3\b", "", s)
    s = s.replace(", ".join(["vector<8xf32>"] * na), ", ".join(["vector<8xf32>"] * 2))
    if live:
        s = _rep(s, "%y_arg: buffer) {", "%y_arg: buffer, %info_arg: buffer) {")
        s = _rep(s, "%x, %w, %y = buffer.assume.noalias %x_arg, %w_arg, %y_arg : buffer, buffer, buffer",
                 "%x, %w, %y, %info = buffer.assume.noalias %x_arg, %w_arg, %y_arg, %info_arg : buffer, buffer, buffer, buffer")
        s = _rep(s, "%k_hi = index.min %k_hi0, %k_all : index\n", """%k_hi1 = index.min %k_hi0, %k_all : index
  %inv = buffer.view %info[%o0] : buffer -> view<[%rows]x4xi32> %cw2 = index.constant 2 : index %ci0 = scalar.constant 0 : i32
  %row_end = index.add %row_origin, %c16 : index %row_stop = index.min %row_end, %rows : index
  %nlive = scf.for %e = [%row_origin to %row_stop step %c1](%seen = %c0 : index) -> (index) {
    %eb = index.assume %e [lt(%e, %rows)] : index %on32 = view.load %inv[%eb, %cw2] : view<[%rows]x4xi32> -> i32 %on = scalar.cmpi ne, %on32, %ci0 : i32
    %next = scf.select %on, %c1, %seen : index
    scf.yield %next : index
  }
  %tile_on = index.cmp ne, %nlive, %c0 : index %k_hi = scf.select %tile_on, %k_hi1, %k_lo : index
""")
    if G > 1:
        s = _rep(s, "  %row_group_id = kernel.workgroup.id<x> : index\n",
                 f"  %kz_r = kernel.workgroup.id<z> : index %kz = index.assume %kz_r [range(%kz_r, 0, {S * G - 1})] : index %cspg = index.constant {S} : index\n"
                 f"  %grp_q = index.div %kz, %cspg : index %grp = index.assume %grp_q [range(%grp_q, 0, {G - 1})] : index\n"
                 "  %row_group_id = kernel.workgroup.id<x> : index\n")
        s = _rep(s, f"%ks_r = kernel.workgroup.id<z> : index %ks = index.assume %ks_r [range(%ks_r, 0, {S - 1})] : index",
                 f"%ks_r = index.rem %kz, %cspg : index %ks = index.assume %ks_r [range(%ks_r, 0, {S - 1})] : index")
        s = _rep(s, "  %bw = buffer.view %w[%o0]", "  %gw = index.mul %grp, %nwords : index %go = index.scale %gw, %four : index, offset -> offset\n  %bw = buffer.view %w[%go]")
        s = _rep(s, "  %x_view = buffer.view %x[%o0]", "  %xgr = index.mul %grp, %rows : index %xge = index.mul %xgr, %k : index %xgo = index.scale %xge, %fourx : index, offset -> offset\n  %x_view = buffer.view %x[%xgo]")
        s = _rep(s, "  %xgr = ", "  %fourx = index.constant 4 : offset\n  %xgr = ")
    return s


def epi16(n, S, G=1):
    s = rt.epi_g(n, S, G) if G > 1 else rt.epi(n, S)
    nm = f"x3rt_epi_n{n}_s{S}"
    s = s.replace(nm, f"x3rt_epi16_n{n}_s{S}")
    S *= G
    nb = n // 128
    old = f"view<{S}x[%t]x{nb}x32x4xf32>"
    assert old in s
    s = s.replace(old, f"view<{S}x[%t16]x{nb}x32x4xf32>")
    s = s.replace(f", %row, %kb, %lane, %c0] : view<{S}x[%t16]", f", %prow, %kb, %lane, %c0] : view<{S}x[%t16]")
    assert s.count("%prow") == S * (1 if G == 1 else 0) + (S // G if G > 1 else 0), s.count("%prow")
    s = _rep(s, "    %pv = buffer.view %part", "    %prow = index.assume %row [lt(%row, %t16)] : index\n    %pv = buffer.view %part")
    i = s.index("  %t = index.assume %t_arg")
    j = s.index("\n", i) + 1
    return s[:j] + rows16("%t", "%t16") + "\n" + s[j:]


def narrow_name(n, k, S, G=1):
    return f"x3rt_mv_n{n}_k{k}_s{S}" + (f"_g{G}" if G > 1 else "") + "_lv16"


def narrow(n, k, S, G=1):
    """gen_x3rt's 4-row matvec with matvec's part stride (t16): the same step with at most 4 live rows reads the weights faster through it."""
    s = rt.mv_g(n, k, S, G, mb=4, live=True) if G > 1 else rt.mv(n, k, S, mb=4, live=True)
    old = f"view<{S * G}x[%t]x{n}xf32>"
    assert old in s
    s = s.replace(old, f"view<{S * G}x[%t16]x{n}xf32>").replace(narrow_name(n, k, S, G)[:-2], narrow_name(n, k, S, G))
    s = re.sub(r"(%trs\d+ = index\.assume [^\n]*lt\(%tr\d+, %t)\)", r"\g<1>16)", s)
    i = s.index("\n", s.index("  %t = index.assume %t_arg")) + 1
    return gx.to_w64(s[:i] + rows16("%t", "%t16") + "\n" + s[i:])


def live_grids():
    """The grid of narrow (t when no row past the 4th is live, else 0) and of matvec (the other way round)."""
    return "".join(f"""
func.def readonly inline @x3m16_{name}(%info: buffer, %t: index) -> (index) {{
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index %c4 = index.constant 4 : index %o0 = index.constant 0 : offset %i0 = scalar.constant 0 : i32
  %v = buffer.view %info[%o0] : buffer -> view<64x4xi32> %c64 = index.constant 64 : index %end = index.min %t, %c64 : index
  %n = scf.for %r = [%c4 to %end step %c1](%seen = %i0 : i32) -> (i32) {{
    %rb = index.assume %r [range(%r, 4, 63)] : index %on = view.load %v[%rb, %c2] : view<64x4xi32> -> i32 %next = scalar.ori %seen, %on : i32
    scf.yield %next : i32
  }}
  %is = scalar.cmpi {cmp}, %n, %i0 : i32 %g = scf.select %is, %t, %c0 : index
  func.return %g : index
}}
""" for name, cmp in (("narrow", "eq"), ("wide", "ne")))


def place_grids(text):
    """Defines %gnl and %gwl after the first launch that fills %info, in every program that uses them."""
    out = []
    for part in re.split(r"(?m)^(?=command\.def )", text):
        if "[%gnl]" in part:
            m = re.search(r"  kernel\.launch @g_token_info\[%t\]\([^\n]*, %info\)[^\n]*\n", part)
            part = part[:m.end()] + "".join(f"  %{g} = func.call readonly @x3m16_{n}(%info, %t) : (buffer, index) -> (index)\n" for g, n in (("gnl", "narrow"), ("gwl", "wide"))) + part[m.end():]
        out.append(part)
    return "".join(out)


def library(kernels):
    """The kernels of a Ctx.kernels set: ("mm16", k2, S, G, live) and ("epi16", n, S, G)."""
    return "".join([matvec(*k[1:]) for k in sorted(k for k in kernels if k[0] == "mm16")] + [epi16(*k[1:]) for k in sorted(k for k in kernels if k[0] == "epi16")]
                   + [narrow(*k[1:]) for k in sorted(k for k in kernels if k[0] == "mv16")] + ([live_grids()] if any(k[0] == "mv16" for k in kernels) else []))
