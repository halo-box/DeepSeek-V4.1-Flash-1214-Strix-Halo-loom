"""choice qsa.attend.wg8 (QSA_ATTEND_WG8=1; needs QSA_ATTEND_PACK=4, QSA_ATTEND_KT=16): qsa_attend_tiles as an
8-wave workgroup per (4-token subtile, KV head) with the phases split over the waves and pipelined one tile deep:

  waves 0-3  S: one per (head slot, dim half) as in the 4-wave kernel (8 chained WMMA), S^T partials to LDS.
  waves 4-5  softmax: one per head slot, once per (column, key) in the S^T fragment layout (lane = column, key half);
             running max and sum stay in their registers; P (f16, [column][key]) and the rescale factor go to LDS.
  waves 0-7  PV: wave w owns dim tiles w and w + 8 of both slots (4 WMMA), P from LDS as the rhs operand.
  staging    256 threads, one key and 16 dims each (one KV page lookup per thread per tile, K and V of a tile loaded
             together); V^T pairs keys (lane ^ 1 shuffle) and stores 32-bit key pairs.
  union      softmax lanes read the tile's four (block, mask) entries once (8 uniform loads), not 16 LDS loads.
  pipeline   per tile j, two barriers: [S(j+1) || PV(j)] | [softmax(j+1), V(j+1) and K(j+2) regs -> LDS, global
             loads of V(j+2), K(j+3)].

Arithmetic is the 4-wave kernel's, element by element: the same union order, S = (lo half + hi half) * scale, the same
masking, maxnumf / expf<afn> / sequential f32 sums of the same 8 keys per lane plus the xor-16 partner, l * alpha + sum,
f16 P, O * alpha then one WMMA per (dim tile, key tile), and the same gated per-element epilogue."""
import os
import re

# staging threads: every wave stages (16 dims of one key per thread); the code has no branch, so the global loads issued
# beside S and PV are only waited for at the stores after the barrier.
# QSA_WG8_ST=128: only waves 0-3 store (32 dims of a key per thread; waves 4-7 load the same rows, unused), so the
# softmax waves (4, 5) store nothing in their phase.
ST = int(os.environ.get("QSA_WG8_ST", "256") or 256)
# bench-only probes (wrong results): "load" drops S, softmax and PV (the K/V gather floor); "compute" reads every key
# from position 0 (cache-resident rows: the compute floor).
PROBE = os.environ.get("QSA_WG8_PROBE", "")
# which staged rows of keys past the list / subtile are zeroed (as the 4-wave kernel does): "kv", "v" or "" (none).
# (K rows of such keys only meet masked scores; V rows meet P = 0, but WMMA rounding still sees them: zero V.)
ZERO = os.environ.get("QSA_WG8_ZERO", "v")


def wg8_tiles(geo, t, pack, kt):
    assert pack == 4 and kt == 16 and geo.D == 256 and geo.G == 8, (pack, kt, geo.D, geo.G)
    QD = geo.QH * geo.D
    assert ST in (128, 256), ST
    NSEG = ST // 16
    DW = 256 // NSEG
    VT = f"vector<{DW}xf16>"
    VW = f"vector<{DW // 2}xi32>"

    def rep(a, b):
        nonlocal t
        assert t.count(a) == 1, (a, t.count(a))
        t = t.replace(a, b)
    rep("  %clanes = index.constant 128 : index\n", "  %clanes = index.constant 256 : index\n")
    rep("[range(%workitem_id, 0, 127)]", "[range(%workitem_id, 0, 255)]")
    rep("[range(%wave_id, 0, 3)]", "[range(%wave_id, 0, 7)]")
    rep("  %head_in_group = index.div %wave, %c2 : index\n  %dim_half = index.rem %wave, %c2 : index\n",
        "  %c4w = index.constant 4 : index\n  %swave = index.rem %wave, %c4w : index\n"
        "  %head_in_group = index.div %swave, %c2 : index\n  %dim_half = index.rem %swave, %c2 : index\n")
    i_lds = t.index("  %k_bytes = index.constant ")
    i_q = t.index("  %q_view = buffer.view %q[%origin]")
    i_z = t.index("  %zero8 = vector.splatf 0.0 : vector<8xf32>\n")
    head = t[:i_lds]
    qtext = t[i_q:i_z]
    US = int(re.search(r"view<\[%sub_count\]x(\d+)xi32>", t).group(1))
    UV = f"view<[%sub_count]x{US}xi32>"
    umax = int(re.search(r"%qsa_u = index\.assume %qsa_u_c \[range\(%qsa_u_c, 0, (\d+)\)\]", t).group(1))
    bmax = int(re.search(r"%qsa_ub_b = scalar\.assume %qsa_ub32 \[range\(%qsa_ub32, 0, (\d+)\)\]", t).group(1))
    kvcall = re.search(r"func\.call @qsa_kv_offset\(%origins, %row, %kp, %blocks, %k_plane, %pool\) : \([^)]*\) -> \(offset\)", t).group(0)
    scale_line = re.search(r"%scale = scalar\.constant [^\n]* : f32", t).group(0)
    j = t.index("  kernel.return", i_z)
    tail = t[j:]

    o = [head.rstrip("\n") + "\n"]
    a = o.append
    a("""
  %k_bytes = index.constant 8448 : offset
  %k_tile = buffer.alloca<workgroup> align(16) %k_bytes : buffer
  %k_view = buffer.view %k_tile[%origin] : buffer -> view<16x264xf16>
  %vt_bytes = index.constant 12288 : offset
  %vt_tile = buffer.alloca<workgroup> align(16) %vt_bytes : buffer
  %vt_view = buffer.view %vt_tile[%origin] : buffer -> view<256x24xf16>
  %vt32_view = buffer.view %vt_tile[%origin] : buffer -> view<256x12xi32>
  // S^T partials: [S wave * 32 + lane][fragment element] f32 (the result fragment, lane-major).
  %s_bytes = index.constant 4096 : offset
  %s_tile = buffer.alloca<workgroup> align(16) %s_bytes : buffer
  %s_view = buffer.view %s_tile[%origin] : buffer -> view<128x8xf32>
  // P: [slot * 16 + column][key] f16; rescale factor and final sum: [alpha | l][slot * 16 + column] f32.
  %p_bytes = index.constant 1536 : offset
  %p_tile = buffer.alloca<workgroup> align(16) %p_bytes : buffer
  %p_view = buffer.view %p_tile[%origin] : buffer -> view<32x24xf16>
  %al_bytes = index.constant 256 : offset
  %al_tile = buffer.alloca<workgroup> align(16) %al_bytes : buffer
  %al_view = buffer.view %al_tile[%origin] : buffer -> view<2x32xf32>
  // each staging thread's V-row flag, read back after the barrier so that the zeroing select (and its wait for the
  // V load) stays behind the barrier.
  // union entries of tile t in slot t % 4: [block][block index, mask, in list, 0], written by the staging threads of
  // keys 0, 4, 8, 12 two trips ahead of their softmax.
  %ring_bytes = index.constant 256 : offset
  %ring_tile = buffer.alloca<workgroup> align(16) %ring_bytes : buffer
  %ring_view = buffer.view %ring_tile[%origin] : buffer -> view<4x4x4xi32>
  %okf_bytes = index.constant 1024 : offset
  %okf_tile = buffer.alloca<workgroup> align(16) %okf_bytes : buffer
  %okf_view = buffer.view %okf_tile[%origin] : buffer -> view<256xi32>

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
  %c4_i32 = scalar.constant 4 : i32
  %query_pos = index.add %pos0, %pk_t : index
  %qp32 = index.cast %query_pos : index to i32
  %qp_v = vector.splat %qp32 : vector<8xi32>
  %half32 = index.cast %lane_half : index to i32
  %qsa_lc32 = index.cast %pk_t : index to i32
  %qsa_zero_v = vector.splat %c0_i32 : vector<8xi32>
  %c3 = index.constant 3 : index
  %c6 = index.constant 6 : index
  %c8 = index.constant 8 : index
  %is_s = index.cmp ult, %wave, %c4w : index
  %ge4 = index.cmp uge, %wave, %c4w : index
  %lt6 = index.cmp ult, %wave, %c6 : index
  %is_sm = scalar.andi %ge4, %lt6 : i1
  %sm_slot = index.rem %wave, %c2 : index
  %c64 = index.constant 64 : index
  %sm_b0 = index.mul %sm_slot, %c64 : index
  %sm_s0 = index.add %sm_b0, %lane : index
  %sm_s1 = index.add %sm_s0, %c32 : index
  %sm_col = index.madd %sm_slot, %c16, %lane_col : index
  %sm_pk = index.mul %lane_half, %c8 : index
  %my_s = index.madd %swave, %c32, %lane : index
  // Staging: key = workitem % 16 (lane ^ 1 = key pair partner), 16-dim segment = workitem / 16.
  %st_key = index.rem %workitem, %c16 : index
  %st_seg_v = index.div %workitem, %c16 : index
  %cnseg = index.constant {NSEG} : index
  %st_seg = index.rem %st_seg_v, %cnseg : index
  %cdw = index.constant {DW} : index
  %st_dim_value = index.mul %st_seg, %cdw : index
  %st_dim = index.assume %st_dim_value [range(%st_dim_value, 0, {256 - DW})] : index
  %qsa_su = index.div %st_key, %c4q : index
  %qsa_mem = index.rem %st_key, %c4q : index
  %st_odd_i = index.rem %st_key, %c2 : index
  %st_odd = index.cmp ne, %st_odd_i, %c0 : index
  %st_kp_v = index.sub %st_key, %st_odd_i : index
  %st_kp = index.assume %st_kp_v [range(%st_kp_v, 0, 14)] : index
  %zoff = index.constant 0 : offset
  %kz16 = vector.splatf 0.0 : vector<{DW}xf16>
  %st_kp2 = index.div %st_kp, %c2 : index
  %st_m0 = index.cmp eq, %qsa_mem, %c0 : index
  %st_w16 = index.cmp ult, %workitem, %c16 : index
  %st_ent = scalar.andi %st_m0, %st_w16 : i1
  %lo_mask = scalar.constant 65535 : i32
  %hi_mask = scalar.constant -65536 : i32
  %sh16 = scalar.constant 16 : i32
  %lo_mask_v = vector.splat %lo_mask : vector<{DW // 2}xi32>
  %hi_mask_v = vector.splat %hi_mask : vector<{DW // 2}xi32>
  %sh16_v = vector.splat %sh16 : vector<{DW // 2}xi32>
  %plane_bytes_i = index.mul %pool, %c1 : index
  %pos_bytes = index.constant 1024 : offset
  %v_plane_delta = index.scale %plane_bytes_i, %pos_bytes : index, offset -> offset
  // PV: dim tiles wave and wave + 8 of both slots.
  %pv_d0_v = index.mul %wave, %c16 : index
  %pv_d0 = index.assume %pv_d0_v [range(%pv_d0_v, 0, 112)] : index
  %c128 = index.constant 128 : index
  %pv_d1_v = index.add %pv_d0, %c128 : index
  %pv_d1 = index.assume %pv_d1_v [range(%pv_d1_v, 128, 240)] : index
  %pv_c1 = index.add %lane_col, %c16 : index
""")

    def uload(ktx, s, ind):
        """this thread's union entry for tile ktx: block %ub32{s} (a load) and %uin32{s} (1 if in the list)."""
        return f"""{ind}%u_v{s} = index.madd {ktx}, %c4q, %qsa_su : index
{ind}%u_in{s} = index.cmp ult, %u_v{s}, %qsa_un : index
{ind}%u_c{s} = scf.select %u_in{s}, %u_v{s}, %c0 : index
{ind}%u{s} = index.assume %u_c{s} [range(%u_c{s}, 0, {umax})] : index
{ind}%ue_v{s} = index.madd %u{s}, %c2, %c2 : index
{ind}%ue{s} = index.assume %ue_v{s} [range(%ue_v{s}, 2, {US - 2})] : index
{ind}%ub32{s} = view.load %ul_view[%sub, %ue{s}] : {UV} -> i32
{ind}%ue1{s} = index.add %ue{s}, %c1 : index
{ind}%um32{s} = view.load %ul_view[%sub, %ue1{s}] : {UV} -> i32
{ind}%uin32{s} = scf.select %u_in{s}, %one_i32, %c0_i32 : i32
"""

    def entst(ub, um, uin, ktx, s, ind):
        """keys 0, 4, 8, 12 of segment 0 store tile ktx's union entries in its ring slot."""
        return f"""{ind}%es_sl{s} = index.rem {ktx}, %c4w : index
{ind}%es_v{s} = vector.from_elements {ub}, {um}, {uin}, %c0_i32 : vector<4xi32>
{ind}scf.if %st_ent {{
{ind}  vector.store %es_v{s}, %ring_view[%es_sl{s}, %qsa_su, %c0] : vector<4xi32>, view<4x4x4xi32>
{ind}}}
"""

    def rfetch(ktx, ind):
        """tile ktx's union entries from its ring slot: [%fb{b}, %fm{b}, %fi{b}] x 4."""
        x = [f"{ind}%rf_sl = index.rem {ktx}, %c4w : index\n"]
        for b in range(4):
            x.append(f"""{ind}%rf_b{b} = index.constant {b} : index
{ind}%rf_v{b} = vector.load %ring_view[%rf_sl, %rf_b{b}, %c0] : view<4x4x4xi32> -> vector<4xi32>
{ind}%fb{b} = vector.extract %rf_v{b}[%e0] : vector<4xi32> -> i32
{ind}%fm{b} = vector.extract %rf_v{b}[%e1] : vector<4xi32> -> i32
{ind}%fi{b} = vector.extract %rf_v{b}[%e2] : vector<4xi32> -> i32
""")
        return "".join(x)

    def kaddr1(ub, uin, s, ind):
        """the key's position %kp{s} (position 0 for a key past the list or the subtile: a real row), %ok32{s}, and
        its physical page %ph32{s} (a load from the row's page map, hoisted out of qsa_kv_offset)."""
        return f"""{ind}%ub_b{s} = scalar.assume {ub} [range({ub}, 0, {bmax})] : i32
{ind}%ub{s} = index.cast %ub_b{s} : i32 to index
{ind}%kpos{s} = index.madd %ub{s}, %c4q, %qsa_mem : index
{ind}%le{s} = index.cmp ule, %kpos{s}, %pos_last : index
{ind}%uin{s} = scalar.cmpi ne, {uin}, %c0_i32 : i32
{ind}%ok{s} = scalar.andi %uin{s}, %le{s} : i1
{ind}%ok32{s} = scf.select %ok{s}, %one_i32, %c0_i32 : i32
{ind}%kpc{s} = scf.select %ok{s}, {"%c0" if PROBE == "compute" else f"%kpos{s}"}, %c0 : index
{ind}%kp{s} = index.assume %kpc{s} [range(%kpc{s}, 0, 1048575)] : index
{ind}%pg_v{s} = index.div %kp{s}, %c16 : index
{ind}%pg{s} = index.assume %pg_v{s} [range(%pg_v{s}, 0, %kv_last), lt(%pg_v{s}, %blocks)] : index
{ind}%ph32{s} = view.load %kv_map[%pg{s}] : view<[%blocks]xi32> -> i32
"""

    def kaddr2(ph32, kp, s, ind):
        """qsa_kv_offset's tail: the cache offset %off{s} of position KP on physical page PH32."""
        return f"""{ind}%phb{s} = scalar.assume {ph32} [range({ph32}, 0, 134217727)] : i32
{ind}%ph{s} = index.cast %phb{s} : i32 to index
{ind}%pgb{s} = index.mul %ph{s}, %c16 : index
{ind}%kpa{s} = index.assume {kp} [range({kp}, 0, 1048575)] : index
{ind}%win{s} = index.rem %kpa{s}, %c16 : index
{ind}%slot{s} = index.add %pgb{s}, %win{s} : index
{ind}%pslot{s} = index.madd %k_plane, %pool, %slot{s} : index
{ind}%off{s} = index.scale %pslot{s}, %pos_bytes : index, offset -> offset
"""

    def koff(ub, uin, s, ind):
        return kaddr1(ub, uin, s, ind) + kaddr2(f"%ph32{s}", f"%kp{s}", s, ind)

    def load(kind, off, s, ind):
        if kind == "k":
            return f"""{ind}%kc{s} = buffer.view %arena[{off}] : buffer -> view<2x256xf16>
{ind}%kr{s} = vector.load %kc{s}[%kv, %st_dim] : view<2x256xf16> -> {VT}
"""
        return f"""{ind}%vo{s} = index.add {off}, %v_plane_delta : offset
{ind}%vc{s} = buffer.view %arena[%vo{s}] : buffer -> view<2x256xf16>
{ind}%vr{s} = vector.load %vc{s}[%kv, %st_dim] : view<2x256xf16> -> {VT}
"""

    def zero(kind, r, ok32, s, ind):
        """R, zeroed unless OK32 (the 4-wave kernel stages zero rows for keys past the list or the subtile)."""
        if kind not in ZERO:
            return "", r
        return (f"""{ind}%zb{kind}{s} = scalar.cmpi ne, {ok32}, %c0_i32 : i32
{ind}%zv{kind}{s} = vector.splat %zb{kind}{s} : vector<{DW}xi1>
{ind}%z{kind}{s} = vector.select %zv{kind}{s}, {r}, %kz16 : {VT}
""", f"%z{kind}{s}")

    def store_k(kr, ok32, s, ind):
        t, r = zero("k", kr, ok32, s, ind)
        return t + f"{ind}vector.store {r}, %k_view[%st_key, %st_dim] : {VT}, view<16x264xf16>\n"

    def store_v(vr0, ok32, s, ind):
        """V^T: lanes key, key ^ 1 swap their dim segments; the even lane stores (key, key + 1) at even dims, the odd
        lane at odd dims, as 32-bit pairs."""
        zt, vr = zero("v", vr0, ok32, s, ind)
        x = [zt + f"""{ind}%vw{s} = vector.bitcast {vr} : {VT} to {VW}
{ind}%vpw{s}, %vpu{s} = kernel.subgroup.shuffle<xor> %vw{s}, %one_i32, %width : {VW}, i32, i32
"""]
        x.append(f"""{ind}%vlo_e{s} = vector.andi %vw{s}, %lo_mask_v : {VW}
{ind}%vhi_e{s} = vector.shli %vpw{s}, %sh16_v : {VW}
{ind}%vlo_o{s} = vector.shrui %vpw{s}, %sh16_v : {VW}
{ind}%vhi_o{s} = vector.andi %vw{s}, %hi_mask_v : {VW}
{ind}%vlo{s} = scf.select %st_odd, %vlo_o{s}, %vlo_e{s} : {VW}
{ind}%vhi{s} = scf.select %st_odd, %vhi_o{s}, %vhi_e{s} : {VW}
{ind}%vpr{s} = vector.ori %vlo{s}, %vhi{s} : {VW}
""")
        for w in range(DW // 2):
            x.append(f"""{ind}%vpe{s}_{w} = vector.extract %vpr{s}[%e{w}] : {VW} -> i32
{ind}%vrow{s}_{w}_v = index.add %st_dim, %vd{w} : index
{ind}%vrow{s}_{w}_o = index.add %vrow{s}_{w}_v, %st_odd_i : index
{ind}%vrow{s}_{w} = index.assume %vrow{s}_{w}_o [range(%vrow{s}_{w}_o, 0, 255)] : index
{ind}view.store %vpe{s}_{w}, %vt32_view[%vrow{s}_{w}, %st_kp2] : i32, view<256x12xi32>
""")
        return "".join(x)

    def s_phase(ind):
        x = []
        prev = "%init"
        for f in range(8):
            x.append(f"""{ind}%skc{f} = index.add %dim_base, %qd{f}_o : index
{ind}%skl{f} = vector.fragment.load<lhs> %k_view[%c0, %skc{f}] shape [%c16, %c16] : view<16x264xf16> -> vector<16xf16>
{ind}%sacc{f} = vector.mma %skl{f}, %qf{f}, {prev} : vector<16xf16>, vector<16xf16>, vector<8xf32>
""")
            prev = f"%sacc{f}"
        x.append(f"{ind}vector.store %sacc7, %s_view[%my_s, %c0] : vector<8xf32>, view<128x8xf32>\n")
        return "".join(x)

    def ufetch(ktx, ind):
        """tile ktx's four union entries: block (%fb{b}) and membership mask (%fm{b}, 0 past the list)."""
        x = []
        for b in range(4):
            x.append(f"""{ind}%mu_o{b} = index.constant {b} : index
{ind}%mu_v{b} = index.madd {ktx}, %c4q, %mu_o{b} : index
{ind}%mu_in{b} = index.cmp ult, %mu_v{b}, %qsa_un : index
{ind}%mu_c{b} = scf.select %mu_in{b}, %mu_v{b}, %c0 : index
{ind}%mu{b} = index.assume %mu_c{b} [range(%mu_c{b}, 0, {umax})] : index
{ind}%mue_v{b} = index.madd %mu{b}, %c2, %c2 : index
{ind}%mue{b} = index.assume %mue_v{b} [range(%mue_v{b}, 2, {US - 2})] : index
{ind}%mue1{b} = index.add %mue{b}, %c1 : index
{ind}%fb{b} = view.load %ul_view[%sub, %mue{b}] : {UV} -> i32
{ind}%fm{b} = view.load %ul_view[%sub, %mue1{b}] : {UV} -> i32
{ind}%fi{b} = scf.select %mu_in{b}, %one_i32, %c0_i32 : i32
""")
        return "".join(x)

    def softmax(ents, m, l, ind):
        """softmax on the S^T partials of slot %sm_slot (lane: column lane % 16, keys 2i + lane / 16); ENTS: the tile's
        [block, mask] x 4 union entries."""
        x = [f"""{ind}%sp0 = vector.load %s_view[%sm_s0, %c0] : view<128x8xf32> -> vector<8xf32>
{ind}%sp1 = vector.load %s_view[%sm_s1, %c0] : view<128x8xf32> -> vector<8xf32>
{ind}%st0 = vector.addf %sp0, %sp1 : vector<8xf32>
{ind}%sc0 = vector.mulf %st0, %scale_v : vector<8xf32>
"""]
        bl, mb = [], []
        for b in range(4):
            x.append(f"""{ind}%mbb{b} = scalar.assume {ents[3 * b]} [range({ents[3 * b]}, 0, {bmax})] : i32
{ind}%mb4{b} = scalar.muli %mbb{b}, %c4_i32 : i32
{ind}%mb4h{b} = scalar.addi %mb4{b}, %half32 : i32
{ind}%mb4o{b} = scalar.addi %mb4h{b}, %two_i32 : i32
{ind}%mii{b} = scalar.cmpi ne, {ents[3 * b + 2]}, %c0_i32 : i32
{ind}%mmk{b} = scf.select %mii{b}, {ents[3 * b + 1]}, %c0_i32 : i32
{ind}%mms{b} = scalar.shrui %mmk{b}, %qsa_lc32 : i32
{ind}%mbit{b} = scalar.andi %mms{b}, %one_i32 : i32
""")
            bl += [f"%mb4h{b}", f"%mb4o{b}"]
            mb += [f"%mbit{b}", f"%mbit{b}"]
        x.append(f"""{ind}%kpos0 = vector.from_elements {', '.join(bl)} : vector<8xi32>
{ind}%qk0_bits = vector.from_elements {', '.join(mb)} : vector<8xi32>
{ind}%member0 = vector.cmpi ne, %qk0_bits, %qsa_zero_v : vector<8xi32> -> vector<8xi1>
{ind}%causal0 = vector.cmpi sle, %kpos0, %qp_v : vector<8xi32> -> vector<8xi1>
{ind}%valid0 = vector.andi %causal0, %member0 : vector<8xi1>
{ind}%masked0 = vector.select %valid0, %sc0, %neg_v : vector<8xf32>
{ind}%lmax0 = vector.reduce<maxnumf> %masked0, %neg_big : vector<8xf32>, f32
{ind}%lmax = scalar.maxnumf %lmax0, %lmax0 : f32
{ind}%omax, %omax_u = kernel.subgroup.shuffle<xor> %lmax, %exchange, %width : f32, i32, i32
{ind}%tmax = scalar.maxnumf %lmax, %omax : f32
{ind}%m_new = scalar.maxnumf {m}, %tmax : f32
{ind}%m_shift = scalar.subf {m}, %m_new : f32
{ind}%alpha = scalar.expf<afn> %m_shift : f32
{ind}%m_new_v = vector.splat %m_new : vector<8xf32>
{ind}%sh0 = vector.subf %masked0, %m_new_v : vector<8xf32>
{ind}%pe0 = vector.expf<afn> %sh0 : vector<8xf32>
{ind}%p0 = vector.select %valid0, %pe0, %zero8 : vector<8xf32>
{ind}%ls0 = vector.reduce<addf> %p0, %zero_f : vector<8xf32>, f32
{ind}%lsum = scalar.addf %ls0, %zero_f : f32
{ind}%osum, %osum_u = kernel.subgroup.shuffle<xor> %lsum, %exchange, %width : f32, i32, i32
{ind}%tsum = scalar.addf %lsum, %osum : f32
{ind}%l_scaled = scalar.mulf {l}, %alpha : f32
{ind}%l_new = scalar.addf %l_scaled, %tsum : f32
{ind}// P to LDS: lane (c, h) holds keys 2i + h; the halves swap 4 keys so that h = 0 writes keys 0..7, h = 1 keys 8..15.
{ind}%ph = vector.fptrunc %p0 : vector<8xf32> to vector<8xf16>
{ind}%ph_lo = vector.slice %ph[0] : vector<8xf16> -> vector<4xf16>
{ind}%ph_hi = vector.slice %ph[4] : vector<8xf16> -> vector<4xf16>
{ind}%ph_send = scf.select %hi_half, %ph_lo, %ph_hi : vector<4xf16>
{ind}%ph_keep = scf.select %hi_half, %ph_hi, %ph_lo : vector<4xf16>
{ind}%ph_sw = vector.bitcast %ph_send : vector<4xf16> to vector<2xi32>
{ind}%ph_rw, %ph_ru = kernel.subgroup.shuffle<xor> %ph_sw, %exchange, %width : vector<2xi32>, i32, i32
{ind}%ph_recv = vector.bitcast %ph_rw : vector<2xi32> to vector<4xf16>
{ind}%ph_ev = scf.select %hi_half, %ph_recv, %ph_keep : vector<4xf16>
{ind}%ph_od = scf.select %hi_half, %ph_keep, %ph_recv : vector<4xf16>
{ind}%ph_out = vector.interleave<0> %ph_ev, %ph_od : vector<4xf16>, vector<4xf16> -> vector<8xf16>
{ind}vector.store %ph_out, %p_view[%sm_col, %sm_pk] : vector<8xf16>, view<32x24xf16>
{ind}view.store %alpha, %al_view[%c0, %sm_col] : f32, view<2x32xf32>
""")
        return "".join(x)

    def pv(accs, outs, ind):
        """PV(j) of this wave's 4 accumulators: [slot 0 tile w, slot 0 tile w + 8, slot 1 tile w, slot 1 tile w + 8]."""
        if PROBE == "load":
            return "".join(f"{ind}{o} = vector.addf {i}, %zero8 : vector<8xf32>\n" for i, o in zip(accs, outs))
        x = []
        for s, col in ((0, "%lane_col"), (1, "%pv_c1")):
            x.append(f"""{ind}%pal{s} = view.load %al_view[%c0, {col}] : view<2x32xf32> -> f32
{ind}%palv{s} = vector.splat %pal{s} : vector<8xf32>
{ind}%pph{s} = vector.load %p_view[{col}, %c0] : view<32x24xf16> -> vector<16xf16>
{ind}%ppf{s} = vector.fragment<rhs> %pph{s} shape [%c16, %c16] : vector<16xf16>
""")
        for tt, d in ((0, "%pv_d0"), (1, "%pv_d1")):
            x.append(f"{ind}%pvl{tt} = vector.fragment.load<lhs> %vt_view[{d}, %c0] shape [%c16, %c16] : view<256x24xf16> -> vector<16xf16>\n")
        for s in range(2):
            for tt in range(2):
                i = 2 * s + tt
                x.append(f"""{ind}%pos{i} = vector.mulf {accs[i]}, %palv{s} : vector<8xf32>
{ind}{outs[i]} = vector.mma %pvl{tt}, %ppf{s}, %pos{i} : vector<16xf16>, vector<16xf16>, vector<8xf32>
""")
        return "".join(x)

    def guard(x, ind):
        """X (stores only) on the storing waves."""
        if ST == 256:
            return x
        return f"{ind}scf.if %is_s {{\n" + "\n".join("  " + l if l else l for l in x.split("\n")) + f"{ind}}}\n"

    def uniq(x, s):
        """rename every value X defines (and its uses in X) to X_s."""
        names = set()
        for ln in x.split("\n"):
            if " = " in ln and ln.strip().startswith("%"):
                names |= {n.strip() for n in ln.split(" = ", 1)[0].split(",")}
        for n in sorted(names, key=len, reverse=True):
            x = re.sub(re.escape(n) + r"\b", n + s, x)
        return x

    a("".join(f"  %vd{w} = index.constant {2 * w} : index\n" for w in range(16)))
    a("".join(f"  %e{i} = index.constant {i} : index\n" for i in range(8, 16)))
    # prologue: tile 0 to LDS; S(0); softmax(0), K(1) to LDS. Every wave stages (16 dims of one key per thread).
    def ents(sx):
        return [f"%f{k}{b}{sx}" for b in range(4) for k in "bmi"]
    E = ", ".join(["i32"] * 8)
    a(f"""  %kv_rstride = index.constant 40 : offset
  %kv_roff = index.scale %row, %kv_rstride : index, offset -> offset
  %kv_rec = buffer.view %origins[%kv_roff] : buffer -> view<5xi64>
  %kv_map64 = view.load %kv_rec[4] : view<5xi64> -> i64
  %kv_mapb = scalar.assume %kv_map64 [range(%kv_map64, 0, 9223372036854775807)] : i64
  %kv_mapo = index.cast %kv_mapb : i64 to offset
  %kv_map = buffer.view %origins[%kv_mapo] : buffer -> view<[%blocks]xi32>
  %kv_last = index.sub %blocks, %c1 : index
""")
    a(uload("%c0", "_a", "  ") + koff("%ub32_a", "%uin32_a", "_a", "  ") + load("k", "%off_a", "_a", "  ") + load("v", "%off_a", "_a", "  "))
    a(uload("%c1", "_b", "  ") + koff("%ub32_b", "%uin32_b", "_b", "  ") + load("k", "%off_b", "_b", "  "))
    a(uload("%c2", "_c", "  ") + kaddr1("%ub32_c", "%uin32_c", "_c", "  ") + uload("%c3", "_d", "  "))
    a(guard(store_k("%kr_a", "%ok32_a", "_a", "  ") + store_v("%vr_a", "%ok32_a", "_a", "  "), "  "))
    a(entst("%ub32_a", "%um32_a", "%uin32_a", "%c0", "_ea", "  ") + entst("%ub32_b", "%um32_b", "%uin32_b", "%c1", "_eb", "  ")
      + entst("%ub32_c", "%um32_c", "%uin32_c", "%c2", "_ec", "  "))
    a("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n")
    a("  scf.if %is_s {\n" + uniq(s_phase("    "), "_p") + "  }\n")
    a("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n")
    a(f"  %m0, %l0 = scf.if %is_sm -> (f32, f32) {{\n"
      + uniq(rfetch("%c0", "    "), "_f0") + uniq(softmax(ents("_f0"), "%neg_big", "%zero_f", "    "), "_p")
      + f"    scf.yield %m_new_p, %l_new_p : f32, f32\n  }} else {{\n    scf.yield %neg_big, %zero_f : f32, f32\n  }}\n")
    a(guard(store_k("%kr_b", "%ok32_b", "_b", "  "), "  "))
    a("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n")
    v8 = ", ".join(["vector<8xf32>"] * 4)
    a(f"""  %m_final, %l_final, %o0, %o1, %o2, %o3, %off_f, %ok_f, %ph_f, %kp_f, %ok2_f, %ub_f, %uin_f, %um_f = scf.for %kt = [%c0 to %key_tiles step %c1](%m = %m0 : f32, %l = %l0 : f32, %a0 = %init : vector<8xf32>, %a1 = %init : vector<8xf32>, %a2 = %init : vector<8xf32>, %a3 = %init : vector<8xf32>, %coff = %off_b : offset, %cok = %ok32_b : i32, %cph = %ph32_c : i32, %ckp = %kp_c : index, %cok2 = %ok32_c : i32, %cub = %ub32_d : i32, %cuin = %uin32_d : i32, %cum = %um32_d : i32) -> (f32, f32, {v8}, offset, i32, i32, index, i32, i32, i32, i32) {{
    %kt1 = index.add %kt, %c1 : index
    %kt4 = index.add %kt, %c4w : index
    %has_next = index.cmp ult, %kt1, %key_tiles : index
    %do_s0 = scalar.andi %is_s, %has_next : i1
    %do_sm0 = scalar.andi %is_sm, %has_next : i1
    %probe_off = scalar.constant {"false" if PROBE == "load" else "true"} : i1
    %do_s = scalar.andi %do_s0, %probe_off : i1
    %do_sm = scalar.andi %do_sm0, %probe_off : i1
{kaddr2("%cph", "%ckp", "_k", "    ")}{load("k", "%off_k", "_k", "    ")}{load("v", "%coff", "_v", "    ")}    view.store %cok, %okf_view[%workitem] : i32, view<256xi32>
{kaddr1("%cub", "%cuin", "_m", "    ")}{uload("%kt4", "_n", "    ")}    scf.if %do_s {{
{uniq(s_phase("      "), "_l")}    }}
{pv(["%a0", "%a1", "%a2", "%a3"], ["%n0", "%n1", "%n2", "%n3"], "    ")}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %okf_v = view.load %okf_view[%workitem] : view<256xi32> -> i32
    %kt3 = index.add %kt, %c3 : index
{entst("%cub", "%cum", "%cuin", "%kt3", "_el", "    ")}{guard(store_v("%vr_v", "%okf_v", "_v", "    ") + store_k("%kr_k", "%cok2", "_k", "    "), "    ")}    %m_next, %l_next = scf.if %do_sm -> (f32, f32) {{
{uniq(rfetch("%kt1", "      "), "_f1")}{uniq(softmax(ents("_f1"), "%m", "%l", "      "), "_l")}      scf.yield %m_new_l, %l_new_l : f32, f32
    }} else {{
      scf.yield %m, %l : f32, f32
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield %m_next, %l_next, %n0, %n1, %n2, %n3, %off_k, %cok2, %ph32_m, %kp_m, %ok32_m, %ub32_n, %uin32_n, %um32_n : f32, f32, {v8}, offset, i32, i32, index, i32, i32, i32, i32
  }}
""")
    a(f"""  scf.if %is_sm {{
    view.store %l_final, %al_view[%c1, %sm_col] : f32, view<2x32xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  // O^T / l, gate, per-element stores: out[token, head * D + dim].
  %one_f = scalar.constant 1.0 : f32
  %pk_tok = index.assume %q_token [lt(%q_token, %tokens)] : index
  %pk_out = buffer.view %out[%origin] : buffer -> view<[%tokens]x{QD}xf32>
  %pk_gate = buffer.view %gate[%origin] : buffer -> view<[%tokens]x{QD}xf32>
  %cdim = index.constant {geo.D} : index
""")
    outs = ["%o0", "%o1", "%o2", "%o3"]
    for s, col in ((0, "%lane_col"), (1, "%pv_c1")):
        a(f"""  %lf{s} = view.load %al_view[%c1, {col}] : view<2x32xf32> -> f32
  %inv_l{s} = scalar.divf %one_f, %lf{s} : f32
  %inv_v{s} = vector.splat %inv_l{s} : vector<8xf32>
  %hs{s}_c = index.constant {s * 4} : index
  %hs{s}_a = index.add %pk_hl, %hs{s}_c : index
  %hs{s}_v = index.madd %kv, %cg, %hs{s}_a : index
  %hs{s} = index.assume %hs{s}_v [range(%hs{s}_v, 0, {geo.QH - 1})] : index
  %hc{s} = index.mul %hs{s}, %cdim : index
  %hcl{s} = index.add %hc{s}, %lane_half : index
""")
        for tt, d in ((0, "%pv_d0"), (1, "%pv_d1")):
            f = 2 * s + tt
            e = [f"  %ou{f} = vector.mulf {outs[f]}, %inv_v{s} : vector<8xf32>\n  %pkb{f} = index.add %hcl{s}, {d} : index\n"]
            for k in range(8):
                e.append(f"""  %pk{f}_cv{k} = index.add %pkb{f}, %vd{k} : index
  %pk{f}_c{k} = index.assume %pk{f}_cv{k} [range(%pk{f}_cv{k}, 0, {QD - 1})] : index
  %pk{f}_g{k} = view.load %pk_gate[%pk_tok, %pk{f}_c{k}] : view<[%tokens]x{QD}xf32> -> f32
""")
            e.append(f"  %gf{f} = vector.from_elements " + ", ".join(f"%pk{f}_g{k}" for k in range(8)) + " : vector<8xf32>\n")
            e.append(f"  %gs{f} = vector.logisticf<afn> %gf{f} : vector<8xf32>\n  %of{f} = vector.mulf %ou{f}, %gs{f} : vector<8xf32>\n")
            for k in range(8):
                e.append(f"""  %pk{f}_v{k} = vector.extract %of{f}[%e{k}] : vector<8xf32> -> f32
  view.store %pk{f}_v{k}, %pk_out[%pk_tok, %pk{f}_c{k}] : f32, view<[%tokens]x{QD}xf32>
""")
            a("".join(e))
    a("  }\n")
    a(tail)
    return "".join(o)
