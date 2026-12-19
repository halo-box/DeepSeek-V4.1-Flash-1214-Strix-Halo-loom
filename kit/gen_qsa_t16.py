"""choice qsa.attend.tile16 (QSA_ATTEND_T16=1; needs QSA_ATTEND_PACK=4, QSA_ATTEND_KT=16): qsa_attend_tiles as one 16-wave
workgroup per (16-token tile, KV head) that gathers each union key of its four 4-token subtiles once per round.

  waves 4 s .. 4 s + 3   subtile s, laid out as the 4-wave kernel (head slot, dim half): Q, S, softmax, PV, O in registers.
  round                  every subtile whose next key tile (4 union entries of its own list, in its own order) starts at
                         or before the smallest last block of the live subtiles' next tiles advances, in priority order
                         from that subtile, while the round's distinct blocks fit CAP slots (4 keys each).
  plan                   lanes 0-15 of every wave hold the 16 candidate entries (subtile, entry): first-occurrence
                         dedupe over 15 xor shuffles, slots by an exclusive scan, duplicates take their first's slot.
                         The next round's entries are loaded during this round.
  staging                512 threads, (key slot, 32-dim segment): each distinct block's 4 keys are loaded once (K rows,
                         V^T); a subtile's S reads its K rows and its PV its V^T keys through the slot map.
  barriers               3 per round, as the 4-wave kernel per tile: staged | S partials | softmax + PV.

Arithmetic is the 4-wave kernel's, element by element: the same key tiles, S = (own half + partner half) * scale, masks,
maxnumf / expf<afn> / sums, f16 P, O * alpha then one WMMA per (dim tile, key tile), V of keys past the list or the subtile
zeroed, and the same gated epilogue."""
import os
import re

CAP = int(os.environ.get("QSA_T16_CAP", "10") or 10)


def t16_tiles(geo, t, pack, kt):
    assert pack == 4 and kt == 16 and geo.D == 256 and geo.G == 8, (pack, kt, geo.D, geo.G)
    C = CAP
    assert 4 <= C <= 11, C
    NK = 4 * C           # staged key rows
    VP = 4 * C + 4       # V^T pitch (f16)

    def rep(a, b):
        nonlocal t
        assert t.count(a) == 1, (a, t.count(a))
        t = t.replace(a, b)
    rep("  %cpkh = index.constant 4 : index\n", "  %cpkh = index.constant 16 : index\n")
    rep("  %clanes = index.constant 128 : index\n", "  %clanes = index.constant 512 : index\n")
    rep("[range(%workitem_id, 0, 127)]", "[range(%workitem_id, 0, 511)]")
    rep("[range(%wave_id, 0, 3)]", "[range(%wave_id, 0, 15)]")
    rep("  %head_in_group = index.div %wave, %c2 : index\n  %dim_half = index.rem %wave, %c2 : index\n",
        "  %c4w = index.constant 4 : index\n  %swave = index.rem %wave, %c4w : index\n"
        "  %head_in_group = index.div %swave, %c2 : index\n  %dim_half = index.rem %swave, %c2 : index\n")
    m = re.search(r"  %sub_id = kernel\.workgroup\.id<x> : index\n.*?  %sub_in = index\.rem %sub, %csub : index\n", t, re.S)
    t = t[:m.start()] + """  %tile_id = kernel.workgroup.id<x> : index
  %tile = index.assume %tile_id [lt(%tile_id, %tile_count)] : index
  %wave_id0 = kernel.subgroup.id : index
  %wave0 = index.assume %wave_id0 [range(%wave_id0, 0, 15)] : index
  %sub_in_v = index.div %wave0, %csub : index
  %sub_in = index.assume %sub_in_v [range(%sub_in_v, 0, 3)] : index
  %sub_v = index.madd %tile, %csub, %sub_in : index
  %sub = index.assume %sub_v [lt(%sub_v, %sub_count)] : index
""" + t[m.end():]
    i_lds = t.index("  %k_bytes = index.constant ")
    i_q = t.index("  %q_view = buffer.view %q[%origin]")
    i_z = t.index("  %zero8 = vector.splatf 0.0 : vector<8xf32>\n")
    head = t[:i_lds]
    qtext = t[i_q:i_z]
    US = int(re.search(r"view<\[%sub_count\]x(\d+)xi32>", t).group(1))
    UV = f"view<[%sub_count]x{US}xi32>"
    umax = int(re.search(r"%qsa_u = index\.assume %qsa_u_c \[range\(%qsa_u_c, 0, (\d+)\)\]", t).group(1))
    unmax = int(re.search(r"%qsa_un_b = scalar\.assume %qsa_un32 \[range\(%qsa_un32, 0, (\d+)\)\]", t).group(1))
    bmax = int(re.search(r"%qsa_ub_b = scalar\.assume %qsa_ub32 \[range\(%qsa_ub32, 0, (\d+)\)\]", t).group(1))
    scale_line = re.search(r"%scale = scalar\.constant [^\n]* : f32", t).group(0)
    tail = t[t.index("  // O^T / l"):]

    o = [head.rstrip("\n") + "\n"]
    a = o.append
    a(f"""
  %k_bytes = index.constant {NK * 264 * 2} : offset
  %k_tile = buffer.alloca<workgroup> align(16) %k_bytes : buffer
  %k_view = buffer.view %k_tile[%origin] : buffer -> view<{NK}x264xf16>
  %vt_bytes = index.constant {256 * VP * 2} : offset
  %vt_tile = buffer.alloca<workgroup> align(16) %vt_bytes : buffer
  %vt_view = buffer.view %vt_tile[%origin] : buffer -> view<256x{VP}xf16>
  // S^T partials: [wave * 16 + row][column] f32.
  %s_bytes = index.constant 16384 : offset
  %s_tile = buffer.alloca<workgroup> align(16) %s_bytes : buffer
  %s_view = buffer.view %s_tile[%origin] : buffer -> view<256x16xf32>
  // each wave's slot -> block table of the round (written and read by the same wave).
  %tab_bytes = index.constant 1024 : offset
  %tab_tile = buffer.alloca<workgroup> align(16) %tab_bytes : buffer
  %tab_view = buffer.view %tab_tile[%origin] : buffer -> view<16x16xi32>

""")
    a(qtext)
    a(f"""  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %zero_f = scalar.constant 0.0 : f32
  %neg_big = scalar.constant -3.0e38 : f32
  {scale_line}
  %scale_v = vector.splat %scale : vector<8xf32>
  %neg_v = vector.splat %neg_big : vector<8xf32>
  %exchange = scalar.constant 16 : i32
  %width = scalar.constant 32 : i32
  %one_i32 = scalar.constant 1 : i32
  %two_i32 = scalar.constant 2 : i32
  %three_i32 = scalar.constant 3 : i32
  %c4_i32 = scalar.constant 4 : i32
  %c15_i32 = scalar.constant 15 : i32
  %c16_i32 = scalar.constant 16 : i32
  %m1_i32 = scalar.constant -1 : i32
  %big_i32 = scalar.constant 2147483647 : i32
  %cap_i32 = scalar.constant {C} : i32
  %query_pos = index.add %pos0, %pk_t : index
  %qp32 = index.cast %query_pos : index to i32
  %qp_v = vector.splat %qp32 : vector<8xi32>
  %half32 = index.cast %lane_half : index to i32
  %qsa_lc32 = index.cast %pk_t : index to i32
  %qsa_zero_v = vector.splat %c0_i32 : vector<8xi32>
  %zero16h = vector.splatf 0.0 : vector<16xf16>
  %c3 = index.constant 3 : index
  %c8 = index.constant 8 : index
  %c64 = index.constant 64 : index
  %my_s = index.mul %wave, %c16 : index
  %partner_v = index.rem %wave, %c2 : index
  %partner_odd = index.cmp eq, %partner_v, %c0 : index
  %partner_add = scf.select %partner_odd, %c1, %c0 : index
  %partner_b = index.sub %wave, %partner_v : index
  %partner = index.add %partner_b, %partner_add : index
  %their_s_v = index.mul %partner, %c16 : index
  %their_s = index.assume %their_s_v [range(%their_s_v, 0, 240)] : index
  %pos_last32 = index.cast %pos_last : index to i32
  %pos_last_v16 = vector.splat %pos_last32 : vector<16xi32>
  // plan lanes: lane % 16 = (subtile ps, entry pi) of the round's candidate key tiles.
  %pl_ps = index.div %lane_col, %c4q : index
  %pl_pi = index.rem %lane_col, %c4q : index
  %pl_ps32 = index.cast %pl_ps : index to i32
  %pl_pi32 = index.cast %pl_pi : index to i32
  %lane_col32 = index.cast %lane_col : index to i32
  %pl_lo = index.cmp ult, %lane, %c16 : index
  %pl_sub_v = index.madd %tile, %csub, %pl_ps : index
  %pl_sub = index.assume %pl_sub_v [lt(%pl_sub_v, %sub_count)] : index
  %pl_un32 = view.load %ul_view[%pl_sub, %c0] : {UV} -> i32
  %pl_un_b = scalar.assume %pl_un32 [range(%pl_un32, 0, {unmax})] : i32
  %pl_un = index.cast %pl_un_b : i32 to index
  %pl_kt_r = index.add %pl_un, %c3 : index
  %pl_kt = index.div %pl_kt_r, %c4q : index
  %pl_entry_v = index.madd %pl_ps, %cpk, %entry_t : index
  %pl_entry = index.assume %pl_entry_v [range(%pl_entry_v, 0, 8191), lt(%pl_entry_v, %tokens)] : index
  %pl_pos32 = view.load %info_view[%pl_entry, %c1] : view<[%tokens]x4xi32> -> i32
  %pl_last32 = scalar.addi %pl_pos32, %three_i32 : i32
  %plx4, %plx4_u = kernel.subgroup.shuffle<xor> %pl_last32, %c4_i32, %width : i32, i32, i32
  %plm4 = scalar.maxsi %pl_last32, %plx4 : i32
  %c8_i32 = scalar.constant 8 : i32
  %plx8, %plx8_u = kernel.subgroup.shuffle<xor> %plm4, %c8_i32, %width : i32, i32, i32
  %tile_last32 = scalar.maxsi %plm4, %plx8 : i32
  %tile_last_b = scalar.assume %tile_last32 [range(%tile_last32, 0, 1048575)] : i32
  %tile_last = index.cast %tile_last_b : i32 to index
  // staging: key row = workitem % 64 (slot = row / 4), 32-dim segment = workitem / 64.
  %st_key = index.rem %workitem, %c64 : index
  %st_seg = index.div %workitem, %c64 : index
  %cseg_w = index.constant 32 : index
  %st_dim_v = index.mul %st_seg, %cseg_w : index
  %st_dim = index.assume %st_dim_v [range(%st_dim_v, 0, 224)] : index
  %st_slot_v = index.div %st_key, %c4q : index
  %st_slot = index.assume %st_slot_v [range(%st_slot_v, 0, 15)] : index
  %st_mem = index.rem %st_key, %c4q : index
  %st_slot32 = index.cast %st_slot : index to i32
  %plane_bytes_i = index.mul %pool, %c1 : index
  %pos_bytes = index.constant 1024 : offset
  %v_plane_delta = index.scale %plane_bytes_i, %pos_bytes : index, offset -> offset
  %kv_rstride = index.constant 40 : offset
  %kv_roff = index.scale %row, %kv_rstride : index, offset -> offset
  %kv_rec = buffer.view %origins[%kv_roff] : buffer -> view<5xi64>
  %kv_map64 = view.load %kv_rec[4] : view<5xi64> -> i64
  %kv_mapb = scalar.assume %kv_map64 [range(%kv_map64, 0, 9223372036854775807)] : i64
  %kv_mapo = index.cast %kv_mapb : i64 to offset
  %kv_map = buffer.view %origins[%kv_mapo] : buffer -> view<[%blocks]xi32>
  %kv_last = index.sub %blocks, %c1 : index
  // S / PV gather rows: lane row r = lane % 16 is key r of the tile, entry r / 4.
  %g_pi = index.div %lane_col, %c4q : index
  %g_mem = index.rem %lane_col, %c4q : index
  %g_e1 = index.cmp eq, %g_pi, %c1 : index
  %g_e2 = index.cmp eq, %g_pi, %c2 : index
  %g_e3 = index.cmp eq, %g_pi, %c3 : index
  %sub_in32 = index.cast %sub_in : index to i32
  %src_b = scalar.muli %sub_in32, %c4_i32 : i32
""")
    a("".join(f"  %e{i}x = index.constant {i} : index\n" for i in range(16)))
    a("".join(f"  %pic{p} = scalar.constant {p} : i32\n  %src{p} = scalar.addi %src_b, %pic{p} : i32\n" for p in range(4)))

    def eload(nx, s, ind):
        """lane (ps, pi)'s union entry of key tile NX of subtile ps: block %eb{s}, mask %em{s} (entry 0 past the list)."""
        return f"""{ind}%eu_v{s} = index.madd {nx}, %c4q, %pl_pi : index
{ind}%eu_in{s} = index.cmp ult, %eu_v{s}, %pl_un : index
{ind}%eu_c{s} = scf.select %eu_in{s}, %eu_v{s}, %c0 : index
{ind}%eu{s} = index.assume %eu_c{s} [range(%eu_c{s}, 0, {umax})] : index
{ind}%ee_v{s} = index.madd %eu{s}, %c2, %c2 : index
{ind}%ee{s} = index.assume %ee_v{s} [range(%ee_v{s}, 2, {US - 2})] : index
{ind}%eb{s} = view.load %ul_view[%pl_sub, %ee{s}] : {UV} -> i32
{ind}%ee1{s} = index.add %ee{s}, %c1 : index
{ind}%em{s} = view.load %ul_view[%pl_sub, %ee1{s}] : {UV} -> i32
"""

    def shx(v, d, name, ind, ty="i32"):
        return f"{ind}{name}, {name}_u = kernel.subgroup.shuffle<xor> {v}, %dx{d}, %width : {ty}, i32, i32\n"

    a("".join(f"  %dx{d} = scalar.constant {d} : i32\n" for d in range(1, 16)))
    a(eload("%c0", "_0", "  "))
    v8 = ", ".join(["vector<8xf32>"] * 8)
    accs = ", ".join(f"%a{i} = %init : vector<8xf32>" for i in range(8))
    accs_w = ", ".join(f"%w{i} = %a{i} : vector<8xf32>" for i in range(8))
    ind = "    "
    P = []
    p = P.append
    # ---- plan ----
    p(f"""{ind}%u_v = index.madd %nx, %c4q, %pl_pi : index
{ind}%in = index.cmp ult, %u_v, %pl_un : index
{ind}%live = index.cmp ult, %nx, %pl_kt : index
{ind}%v = scf.select %in, %pb, %big_i32 : i32
{ind}%vneg = scf.select %in, %pb, %m1_i32 : i32
""")
    p(shx("%v", 1, "%f1x", ind) + f"{ind}%f1 = scalar.minsi %v, %f1x : i32\n" + shx("%f1", 2, "%f2x", ind) + f"{ind}%first = scalar.minsi %f1, %f2x : i32\n")
    p(shx("%vneg", 1, "%g1x", ind) + f"{ind}%g1 = scalar.maxsi %vneg, %g1x : i32\n" + shx("%g1", 2, "%g2x", ind) + f"{ind}%last = scalar.maxsi %g1, %g2x : i32\n")
    p(f"""{ind}%key_a = scalar.muli %last, %c4_i32 : i32
{ind}%key_b = scalar.addi %key_a, %pl_ps32 : i32
{ind}%key = scf.select %live, %key_b, %big_i32 : i32
""" + shx("%key", 4, "%k4x", ind) + f"{ind}%k4 = scalar.minsi %key, %k4x : i32\n" + shx("%k4", 8, "%k8x", ind) + f"""{ind}%mkey = scalar.minsi %k4, %k8x : i32
{ind}%smin = scalar.andi %mkey, %three_i32 : i32
{ind}%mlast = scalar.shrsi %mkey, %two_i32 : i32
{ind}%fle = scalar.cmpi sle, %first, %mlast : i32
{ind}%cand = scalar.andi %live, %fle : i1
{ind}%rk_a = scalar.subi %pl_ps32, %smin : i32
{ind}%rk_b = scalar.addi %rk_a, %c4_i32 : i32
{ind}%rank = scalar.andi %rk_b, %three_i32 : i32
{ind}%o_a = scalar.muli %rank, %c4_i32 : i32
{ind}%ord = scalar.addi %o_a, %pl_pi32 : i32
{ind}%valid = scalar.andi %cand, %in : i1
{ind}%w = scf.select %valid, %v, %m1_i32 : i32
{ind}%dup0 = scalar.constant false : i1
""")
    prev = "%dup0"
    for d in range(1, 16):
        p(shx("%w", d, f"%wd{d}", ind) + f"""{ind}%le{d} = scalar.xori %lane_col32, %dx{d} : i32
{ind}%lps{d} = scalar.shrui %le{d}, %two_i32 : i32
{ind}%lpi{d} = scalar.andi %le{d}, %three_i32 : i32
{ind}%lrk_a{d} = scalar.subi %lps{d}, %smin : i32
{ind}%lrk_b{d} = scalar.addi %lrk_a{d}, %c4_i32 : i32
{ind}%lrk{d} = scalar.andi %lrk_b{d}, %three_i32 : i32
{ind}%lo_a{d} = scalar.muli %lrk{d}, %c4_i32 : i32
{ind}%lord{d} = scalar.addi %lo_a{d}, %lpi{d} : i32
{ind}%before{d} = scalar.cmpi slt, %lord{d}, %ord : i32
{ind}%same{d} = scalar.cmpi eq, %wd{d}, %w : i32
{ind}%dd{d} = scalar.andi %before{d}, %same{d} : i1
{ind}%dup{d} = scalar.ori {prev}, %dd{d} : i1
""")
        prev = f"%dup{d}"
    p(f"""{ind}%tru = scalar.constant true : i1
{ind}%ndup = scalar.xori {prev}, %tru : i1
{ind}%fe = scalar.andi %valid, %ndup : i1
{ind}%fe32 = scf.select %fe, %one_i32, %c0_i32 : i32
""" + shx("%fe32", 1, "%c1x", ind) + f"{ind}%cn1 = scalar.addi %fe32, %c1x : i32\n" + shx("%cn1", 2, "%c2x", ind) + f"{ind}%cnt = scalar.addi %cn1, %c2x : i32\n")
    prev = "%cnt"
    for x in (4, 8, 12):
        p(shx("%cnt", x, f"%cg{x}", ind) + f"""{ind}%gps{x} = scalar.xori %pl_ps32, %gq{x} : i32
{ind}%grk_a{x} = scalar.subi %gps{x}, %smin : i32
{ind}%grk_b{x} = scalar.addi %grk_a{x}, %c4_i32 : i32
{ind}%grk{x} = scalar.andi %grk_b{x}, %three_i32 : i32
{ind}%gbef{x} = scalar.cmpi slt, %grk{x}, %rank : i32
{ind}%gadd{x} = scf.select %gbef{x}, %cg{x}, %c0_i32 : i32
{ind}%cum{x} = scalar.addi {prev}, %gadd{x} : i32
""")
        prev = f"%cum{x}"
    p(f"""{ind}%fits = scalar.cmpi sle, {prev}, %cap_i32 : i32
{ind}%adv = scalar.andi %cand, %fits : i1
{ind}%fa = scalar.andi %fe, %adv : i1
{ind}%fal = scalar.andi %fa, %pl_lo : i1
{ind}%sc = scf.select %fal, %one_i32, %c0_i32 : i32
{ind}%slot = kernel.subgroup.scan<addi> %sc {{mode = exclusive, direction = forward}} : i32
{ind}%nd = kernel.subgroup.reduce<addi> %sc : i32
{ind}%wv16 = scalar.muli %v, %c16_i32 : i32
{ind}%wv = scalar.addi %wv16, %slot : i32
{ind}%W = scf.select %fa, %wv, %m1_i32 : i32
""")
    prev = "%slot"
    for d in range(1, 16):
        p(shx("%W", d, f"%Wd{d}", ind) + f"""{ind}%Wv{d} = scalar.shrsi %Wd{d}, %c4_i32 : i32
{ind}%Wm{d} = scalar.cmpi eq, %Wv{d}, %v : i32
{ind}%Wp{d} = scalar.cmpi sge, %Wd{d}, %c0_i32 : i32
{ind}%Wq{d} = scalar.andi %Wm{d}, %Wp{d} : i1
{ind}%Ws{d} = scalar.andi %Wd{d}, %c15_i32 : i32
{ind}%es{d} = scf.select %Wq{d}, %Ws{d}, {prev} : i32
""")
        prev = f"%es{d}"
    p(f"""{ind}%vadv = scalar.andi %valid, %adv : i1
{ind}%es = scf.select %vadv, {prev}, %c0_i32 : i32
{ind}%adv_i = scf.select %adv, %c1, %c0 : index
{ind}%nx_n = index.add %nx, %adv_i : index
{ind}%in32 = scf.select %in, %one_i32, %c0_i32 : i32
{ind}%adv32 = scf.select %adv, %one_i32, %c0_i32 : i32
{ind}scf.if %fal {{
{ind}  %tslot_i = index.cast %slot : i32 to index
{ind}  %tslot = index.assume %tslot_i [range(%tslot_i, 0, 15)] : index
{ind}  view.store %v, %tab_view[%wave, %tslot] : i32, view<16x16xi32>
{ind}}}
""")
    # the next round's entries, in flight across this round
    p(eload("%nx_n", "_n", ind))
    # this wave's subtile: its 4 entries (slot, block, mask, in list) and whether it advances
    for q in range(4):
        p(f"""{ind}%es{q}_s = kernel.subgroup.broadcast %es from %src{q} : i32, i32
{ind}%eb{q}_s = kernel.subgroup.broadcast %pb from %src{q} : i32, i32
{ind}%em{q}_s = kernel.subgroup.broadcast %pm from %src{q} : i32, i32
{ind}%ei{q}_s = kernel.subgroup.broadcast %in32 from %src{q} : i32, i32
""")
    p(f"""{ind}%act32 = kernel.subgroup.broadcast %adv32 from %src0 : i32, i32
{ind}%act = scalar.cmpi ne, %act32, %c0_i32 : i32
""")
    # ---- staging ----
    p(f"""{ind}%st_on = scalar.cmpi slt, %st_slot32, %nd : i32
{ind}scf.if %st_on {{
{ind}  %st_blk32 = view.load %tab_view[%wave, %st_slot] : view<16x16xi32> -> i32
{ind}  %st_blk_b = scalar.assume %st_blk32 [range(%st_blk32, 0, {bmax})] : i32
{ind}  %st_blk = index.cast %st_blk_b : i32 to index
{ind}  %st_pos = index.madd %st_blk, %c4q, %st_mem : index
{ind}  %st_ok = index.cmp ule, %st_pos, %tile_last : index
{ind}  %st_kpc = scf.select %st_ok, %st_pos, %c0 : index
{ind}  %st_kp = index.assume %st_kpc [range(%st_kpc, 0, 1048575)] : index
{ind}  %st_pg_v = index.div %st_kp, %c16 : index
{ind}  %st_pg = index.assume %st_pg_v [range(%st_pg_v, 0, %kv_last), lt(%st_pg_v, %blocks)] : index
{ind}  %st_ph32 = view.load %kv_map[%st_pg] : view<[%blocks]xi32> -> i32
{ind}  %st_phb = scalar.assume %st_ph32 [range(%st_ph32, 0, 134217727)] : i32
{ind}  %st_ph = index.cast %st_phb : i32 to index
{ind}  %st_pgb = index.mul %st_ph, %c16 : index
{ind}  %st_win = index.rem %st_kp, %c16 : index
{ind}  %st_sl = index.add %st_pgb, %st_win : index
{ind}  %st_psl = index.madd %k_plane, %pool, %st_sl : index
{ind}  %st_off = index.scale %st_psl, %pos_bytes : index, offset -> offset
{ind}  %st_voff = index.add %st_off, %v_plane_delta : offset
{ind}  %st_kc = buffer.view %arena[%st_off] : buffer -> view<2x256xf16>
{ind}  %st_vc = buffer.view %arena[%st_voff] : buffer -> view<2x256xf16>
{ind}  %st_kh = vector.load %st_kc[%kv, %st_dim] : view<2x256xf16> -> vector<32xf16>
{ind}  %st_vh = vector.load %st_vc[%kv, %st_dim] : view<2x256xf16> -> vector<32xf16>
{ind}  %st_row = index.assume %st_key [range(%st_key, 0, {NK - 1})] : index
{ind}  vector.store %st_kh, %k_view[%st_row, %st_dim] : vector<32xf16>, view<{NK}x264xf16>
{ind}  scf.for %j = [%c0 to %cseg_w step %c1] unroll {{
{ind}    %vj = vector.extract %st_vh[%j] : vector<32xf16> -> f16
{ind}    %vt_row_v = index.add %st_dim, %j : index
{ind}    %vt_row = index.assume %vt_row_v [range(%vt_row_v, 0, 255)] : index
{ind}    view.store %vj, %vt_view[%vt_row, %st_row] : f16, view<256x{VP}xf16>
{ind}  }}
{ind}}}
{ind}kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
""")
    # ---- S ----
    p(f"""{ind}%gs1 = scf.select %g_e1, %es1_s, %es0_s : i32
{ind}%gs2 = scf.select %g_e2, %es2_s, %gs1 : i32
{ind}%gs3 = scf.select %g_e3, %es3_s, %gs2 : i32
{ind}%gsl_b = scalar.assume %gs3 [range(%gs3, 0, {C - 1})] : i32
{ind}%gsl = index.cast %gsl_b : i32 to index
{ind}%krow_v = index.madd %gsl, %c4q, %g_mem : index
{ind}%krow = index.assume %krow_v [range(%krow_v, 0, {NK - 1})] : index
{ind}%sown = scf.if %act -> (vector<8xf32>) {{
""")
    prev = "%init"
    for f in range(8):
        p(f"""{ind}  %skc{f} = index.add %dim_base, %qd{f}_o : index
{ind}  %skh{f} = vector.load %k_view[%krow, %skc{f}] : view<{NK}x264xf16> -> vector<16xf16>
{ind}  %skl{f} = vector.fragment<lhs> %skh{f} shape [%c16, %c16] : vector<16xf16>
{ind}  %sacc{f} = vector.mma %skl{f}, %qf{f}, {prev} : vector<16xf16>, vector<16xf16>, vector<8xf32>
""")
        prev = f"%sacc{f}"
    p(f"""{ind}  vector.fragment.store<result> %sacc7, %s_view[%my_s, %c0] shape [%c16, %c16] : vector<8xf32>, view<256x16xf32>
{ind}  scf.yield %sacc7 : vector<8xf32>
{ind}}} else {{
{ind}  scf.yield %init : vector<8xf32>
{ind}}}
{ind}kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
""")
    # ---- softmax + PV ----
    q = ind + "  "
    p(f"""{ind}%m_n, %l_n, %n0, %n1, %n2, %n3, %n4, %n5, %n6, %n7 = scf.if %act -> (f32, f32, {v8}) {{
{q}%sp0 = vector.fragment.load<result> %s_view[%their_s, %c0] shape [%c16, %c16] : view<256x16xf32> -> vector<8xf32>
{q}%st0 = vector.addf %sown, %sp0 : vector<8xf32>
{q}%sc0 = vector.mulf %st0, %scale_v : vector<8xf32>
""")
    bl, mb = [], []
    for b in range(4):
        p(f"""{q}%mbb{b} = scalar.assume %eb{b}_s [range(%eb{b}_s, 0, {bmax})] : i32
{q}%mb4{b} = scalar.muli %mbb{b}, %c4_i32 : i32
{q}%mb4h{b} = scalar.addi %mb4{b}, %half32 : i32
{q}%mb4o{b} = scalar.addi %mb4h{b}, %two_i32 : i32
{q}%mii{b} = scalar.cmpi ne, %ei{b}_s, %c0_i32 : i32
{q}%mmk{b} = scf.select %mii{b}, %em{b}_s, %c0_i32 : i32
{q}%mms{b} = scalar.shrui %mmk{b}, %qsa_lc32 : i32
{q}%mbit{b} = scalar.andi %mms{b}, %one_i32 : i32
""")
        bl += [f"%mb4h{b}", f"%mb4o{b}"]
        mb += [f"%mbit{b}", f"%mbit{b}"]
    p(f"""{q}%kpos0 = vector.from_elements {', '.join(bl)} : vector<8xi32>
{q}%qk0_bits = vector.from_elements {', '.join(mb)} : vector<8xi32>
{q}%member0 = vector.cmpi ne, %qk0_bits, %qsa_zero_v : vector<8xi32> -> vector<8xi1>
{q}%causal0 = vector.cmpi sle, %kpos0, %qp_v : vector<8xi32> -> vector<8xi1>
{q}%valid0 = vector.andi %causal0, %member0 : vector<8xi1>
{q}%masked0 = vector.select %valid0, %sc0, %neg_v : vector<8xf32>
{q}%lmax0 = vector.reduce<maxnumf> %masked0, %neg_big : vector<8xf32>, f32
{q}%lmax = scalar.maxnumf %lmax0, %lmax0 : f32
{q}%omax, %omax_u = kernel.subgroup.shuffle<xor> %lmax, %exchange, %width : f32, i32, i32
{q}%tmax = scalar.maxnumf %lmax, %omax : f32
{q}%m_new = scalar.maxnumf %m, %tmax : f32
{q}%m_shift = scalar.subf %m, %m_new : f32
{q}%alpha = scalar.expf<afn> %m_shift : f32
{q}%m_new_v = vector.splat %m_new : vector<8xf32>
{q}%sh0 = vector.subf %masked0, %m_new_v : vector<8xf32>
{q}%pe0 = vector.expf<afn> %sh0 : vector<8xf32>
{q}%p0 = vector.select %valid0, %pe0, %zero8 : vector<8xf32>
{q}%ls0 = vector.reduce<addf> %p0, %zero_f : vector<8xf32>, f32
""")
    for i in range(8):
        p(f"""{q}%pi0_{i} = vector.extract %p0[%e{i}x] : vector<8xf32> -> f32
{q}%po0_{i}, %pu0_{i} = kernel.subgroup.shuffle<xor> %pi0_{i}, %exchange, %width : f32, i32, i32
""")
    p(f"""{q}%partner0 = vector.from_elements {', '.join(f'%po0_{i}' for i in range(8))} : vector<8xf32>
{q}%even0 = scf.select %hi_half, %partner0, %p0 : vector<8xf32>
{q}%odd0 = scf.select %hi_half, %p0, %partner0 : vector<8xf32>
{q}%pt0_f = vector.interleave<0> %even0, %odd0 : vector<8xf32>, vector<8xf32> -> vector<16xf32>
{q}%pt0_h = vector.fptrunc %pt0_f : vector<16xf32> to vector<16xf16>
{q}%pt0 = vector.fragment<rhs> %pt0_h shape [%c16, %c16] : vector<16xf16>
{q}%lsum = scalar.addf %ls0, %zero_f : f32
{q}%osum, %osum_u = kernel.subgroup.shuffle<xor> %lsum, %exchange, %width : f32, i32, i32
{q}%tsum = scalar.addf %lsum, %osum : f32
{q}%l_scaled = scalar.mulf %l, %alpha : f32
{q}%l_new = scalar.addf %l_scaled, %tsum : f32
{q}%alpha_v = vector.splat %alpha : vector<8xf32>
""")
    # V^T key columns of the 4 entries and the zero mask of keys past the list or the subtile
    kv = []
    for b in range(4):
        p(f"""{q}%vsb{b} = scalar.assume %es{b}_s [range(%es{b}_s, 0, {C - 1})] : i32
{q}%vsl{b} = index.cast %vsb{b} : i32 to index
{q}%vcol{b}_v = index.mul %vsl{b}, %c4q : index
{q}%vcol{b} = index.assume %vcol{b}_v [range(%vcol{b}_v, 0, {NK - 4})] : index
{q}%vin{b} = scalar.cmpi ne, %ei{b}_s, %c0_i32 : i32
{q}%vb4{b} = scalar.muli %eb{b}_s, %c4_i32 : i32
""")
        for mm in range(4):
            p(f"""{q}%vk{b}_{mm}a = scalar.addi %vb4{b}, %pic{mm} : i32
{q}%vk{b}_{mm} = scf.select %vin{b}, %vk{b}_{mm}a, %big_i32 : i32
""")
            kv.append(f"%vk{b}_{mm}")
    p(f"""{q}%vkp = vector.from_elements {', '.join(kv)} : vector<16xi32>
{q}%vmask = vector.cmpi sle, %vkp, %pos_last_v16 : vector<16xi32> -> vector<16xi1>
""")
    for f in range(8):
        p(f"""{q}%os{f} = vector.mulf %w{f}, %alpha_v : vector<8xf32>
{q}%vr{f}_v = index.add %dim_base, %qd{f}_o : index
{q}%vr{f}_r = index.add %vr{f}_v, %lane_col : index
{q}%vr{f} = index.assume %vr{f}_r [range(%vr{f}_r, 0, 255)] : index
""")
        for b in range(4):
            p(f"{q}%vq{f}_{b} = vector.load %vt_view[%vr{f}, %vcol{b}] : view<256x{VP}xf16> -> vector<4xf16>\n")
        p(f"""{q}%vc{f}_a = vector.concat<0> %vq{f}_0, %vq{f}_1 : vector<4xf16>, vector<4xf16> -> vector<8xf16>
{q}%vc{f}_b = vector.concat<0> %vq{f}_2, %vq{f}_3 : vector<4xf16>, vector<4xf16> -> vector<8xf16>
{q}%vc{f} = vector.concat<0> %vc{f}_a, %vc{f}_b : vector<8xf16>, vector<8xf16> -> vector<16xf16>
{q}%vs{f} = vector.select %vmask, %vc{f}, %zero16h : vector<16xf16>
{q}%vm{f} = vector.fragment<lhs> %vs{f} shape [%c16, %c16] : vector<16xf16>
{q}%pl{f} = vector.mma %vm{f}, %pt0, %os{f} : vector<16xf16>, vector<16xf16>, vector<8xf32>
""")
    p(f"""{q}scf.yield %m_new, %l_new, {', '.join(f'%pl{f}' for f in range(8))} : f32, f32, {v8}
{ind}}} else {{
{ind}  scf.yield %m, %l, {', '.join(f'%w{f}' for f in range(8))} : f32, f32, {v8}
{ind}}}
{ind}kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{ind}scf.yield %m_n, %l_n, {', '.join(f'%n{f}' for f in range(8))}, %nx_n, %eb_n, %em_n : f32, f32, {v8}, index, i32, i32
""")
    body = "".join(P)
    a("".join(f"  %gq{x} = scalar.constant {x // 4} : i32\n" for x in (4, 8, 12)))
    a(f"""  %m_final, %l_final, {', '.join(f'%o{i}' for i in range(8))}, %nx_f, %pb_f, %pm_f = scf.while(%m0 = %neg_big : f32, %l0 = %zero_f : f32, {accs}, %nx0 = %c0 : index, %pb0 = %eb_0 : i32, %pm0 = %em_0 : i32) -> (f32, f32, {v8}, index, i32, i32) {{
    %wlive = index.cmp ult, %nx0, %pl_kt : index
    %wlive_i = scf.select %wlive, %one_i32, %c0_i32 : i32
    %wcnt = kernel.workgroup.reduce<addi> %wlive_i : i32
    %wany = scalar.cmpi ne, %wcnt, %c0_i32 : i32
    scf.condition %wany, %m0, %l0, {', '.join(f'%a{i}' for i in range(8))}, %nx0, %pb0, %pm0 : i1, f32, f32, {v8}, index, i32, i32
  }} do(%m: f32, %l: f32, {', '.join(f'%w{i}: vector<8xf32>' for i in range(8))}, %nx: index, %pb: i32, %pm: i32) {{
{body}  }}
""")
    a(tail)
    return "".join(o)
