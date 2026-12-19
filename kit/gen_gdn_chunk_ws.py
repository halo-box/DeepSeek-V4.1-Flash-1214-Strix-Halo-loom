"""gfx11 wave-specialised, software-pipelined chunked gated delta-net prefill: `g_gdn_chunk` (choice hybrid.gdn.chunk11_ws, env GDN_CHUNK11_WS).

The same WY chunk arithmetic as gen_gdn_chunk.chunk_kernel(arch="rdna3", cn=16, opts=("kbo",)) (plain form: no fuse, no gate), op for op, so its
outputs and final state are bit-identical to that kernel's. What changes is the schedule. chunk_kernel runs every phase of chunk c one after
the other between six workgroup barriers: staging (global loads), the g prefix sum, the K K^T / Q K^T tiles, the triangular solve and the
K^T exp(G - gc) staging (all independent of the state S), then the state products. Only the state products are serial in c.

Here a workgroup of 9 waves splits the roles (fla chunk_gated_delta_rule's split of the S-independent "prep" from the serial state pass, kept
in one launch so no intermediate crosses DRAM):
  - waves 0-7 (state): each step c runs chunk c's state products (K S, Q S, R, d = T R, O = exp(gc) Q S + P d, S <- exp(G) S + Kd^T d, the
    O stores) and issues the global loads of chunk c + 2's rows, which land while the products run; after a barrier they store those rows
    into the LDS buffer chunk c has just released;
  - wave 8 (prep): during the same step derives chunk c + 1 (prefix sum, both tiles, the solve, Kd^T) from rows staged one step earlier.
Two LDS buffer sets (chunk parity) hold the rows (K, Q f16, V f32, g, beta) and the derived operands (gc, exp(gc), P, T, Kd^T); A is prep-only.
Per step: two barriers instead of six, and the S-independent work overlaps the state products instead of preceding them.
prep2 (GDN_CHUNK11_WS=prep2): two prep waves (K K^T, A, solve | its own prefix sum, Q K^T -> P, Kd^T), 10 waves.
The O tile goes through LDS and is stored as rows in phase 2 (8 guarded scalar stores per lane cost ~5 %).
Exactness on the GPU: dead rows (past the span) load the chunk's first row, as chunk_kernel does. With another dead-row token the
outputs match but the final state of a span whose last chunk has one live row moved by 1 ulp on gfx1151 (the CPU interpreter
stays exact), so the dead-row operands reach the WMMA results there even though beta = 0 zeroes them.
Strix Halo, one 2048-token span: chunk_kernel 1160-1185 us per launch, 9 waves 841-877, prep2 + LDS-staged O 745-778.
"""

CN = 16
NW = 8            # state waves (16 value columns each)
NWG = NW + 1      # + the prep wave


def ws_kernel(G, NG, LB, guard_open="", guard_close="", dep=2, gate=False, eps=None, prep2=False):
    """gate: chunk_kernel's gated RMSNorm epilogue (out = rmsnorm(o) * w * silu(z) to %o; %out unwritten): phase 1 stages the O tile in LDS
    and loads the chunk's z rows, phase 2 normalizes rows 2 w, 2 w + 1 (lane l: value columns 4 l .. 4 l + 3) and stores them."""
    from gen_gdn import kh_line, _V_GROUPED
    NWG = NW + (2 if prep2 else 1)
    ostage = gate or "oscalar" not in __import__("os").environ.get("GDN_WS_ABL", "")   # O tile via LDS, stored as rows in phase 2   # prep2: wave 8 = scan, K K^T, A, solve; wave 9 = its own scan, Q K^T -> P, Kd^T
    chk_def = "" if _V_GROUPED[0] else f"%chk = index.constant {G['HK']} : index\n  "
    HK, HV, DK, DV, C, VD = G["HK"], G["HV"], G["DK"], G["DV"], G["C"], G["VD"]
    assert DK == 128 and DV == 128 and HV % HK == 0, "g_gdn_chunk (ws) is built for 128 x 128 heads (8 waves x 16 value columns)"
    NS = HV * DV * DK
    consts = set()

    def ci(n):
        consts.add(n)
        return f"%k{n}"
    vec8 = "vector<8xf32>"
    FH = "vector<16xf16>"
    SH = "shape [%k16, %k16]"
    KHS, QAS, PS, TS, KDS, VS = DK + 8, DK + 8, CN + 8, CN + 8, CN + 4, DV + 4
    SPT = 256 // CN          # staging threads per row (state threads only)
    W = DK // SPT            # columns per staging thread
    out = []
    P = out.append

    def bar():
        P("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")

    def to_rhs(n, src, ind):
        """%n = the rhs fragment (f16) of the f32 result fragment src (gfx11: exchange the other row parity with lane xor 16)."""
        P(f"{ind}%{n}_h = vector.fptrunc {src} : {vec8} to vector<8xf16>")
        P(f"{ind}%{n}_w = vector.bitcast %{n}_h : vector<8xf16> to vector<4xi32>")
        for j in range(4):
            P(f"{ind}%{n}_e{j} = vector.extract %{n}_w[{j}] : vector<4xi32> -> i32")
            if "noshuf" in __import__("os").environ.get("GDN_WS_ABL", ""):   # timing only
                P(f"{ind}%{n}_o{j} = scalar.addi %{n}_e{j}, %zero_i32 : i32")
                continue
            P(f"{ind}%{n}_o{j}, %{n}_u{j} = kernel.subgroup.shuffle<xor> %{n}_e{j}, %exchange, %width : i32, i32, i32")
        P(f"{ind}%{n}_pw = vector.from_elements {', '.join(f'%{n}_o{j}' for j in range(4))} : vector<4xi32>")
        P(f"{ind}%{n}_ph = vector.bitcast %{n}_pw : vector<4xi32> to vector<8xf16>")
        P(f"{ind}%{n}_ev = scf.select %hi_half, %{n}_ph, %{n}_h : vector<8xf16>")
        P(f"{ind}%{n}_od = scf.select %hi_half, %{n}_h, %{n}_ph : vector<8xf16>")
        P(f"{ind}%{n}_f = vector.interleave<0> %{n}_ev, %{n}_od : vector<8xf16>, vector<8xf16> -> vector<16xf16>")
        P(f"{ind}%{n} = vector.fragment<rhs> %{n}_f {SH} : vector<16xf16>")

    def rows8(n, view, base, ind):
        """%n = vector<8xf32> of the CN-entry LDS vector `view` at the 8 result rows base + 2 i (gfx11 result layout)."""
        for e in range(8):
            P(f"{ind}%{n}_a{e} = index.add {base}, {ci(2 * e)} : index")
            P(f"{ind}%{n}_{e} = view.load {view}[%{n}_a{e}] : view<{2 * CN}xf32> -> f32")
        P(f"{ind}%{n} = vector.from_elements {', '.join(f'%{n}_{e}' for e in range(8))} : {vec8}")

    def views(sfx, par, ind):
        """Row offsets of buffer set `par` (an index SSA value 0 / 1) in the double-height LDS views, names suffixed sfx."""
        P(f"{ind}%pr{sfx} = index.mul {par}, {ci(CN)} : index")
        P(f"{ind}%pd{sfx} = index.mul {par}, {ci(DK)} : index")
        P(f"{ind}%lhp{sfx} = index.add %lane_half, %pr{sfx} : index")

    def stage_load(t, j, ind):
        """State threads: global loads of chunk j's rows (j an index SSA value; chunks past the span load row %first, all dead)."""
        P(f"{ind}%{t}_c0 = index.mul {j}, {ci(CN)} : index")
        P(f"{ind}%{t}_in = index.cmp ult, {j}, %nchunks : index")
        P(f"{ind}%{t}_c0s = scf.select %{t}_in, %{t}_c0, %length : index")
        P(f"{ind}%{t}_rem = index.sub %length, %{t}_c0s : index")
        P(f"{ind}%{t}_m = index.min %{t}_rem, {ci(CN)} : index")
        P(f"{ind}%{t}_live = index.cmp ult, %srow, %{t}_m : index")
        P(f"{ind}%{t}_off = index.add %{t}_c0, %srow : index")
        P(f"{ind}%{t}_c0d = scf.select %{t}_in, %{t}_c0, %k0 : index")   # dead rows read the chunk's first row (chunk_kernel's choice)
        P(f"{ind}%{t}_tokc = scf.select %{t}_live, %{t}_off, %{t}_c0d : index")
        P(f"{ind}%{t}_abs_v = index.add %first, %{t}_tokc : index")
        P(f"{ind}%{t}_abs = index.assume %{t}_abs_v [lt(%{t}_abs_v, %tokens)] : index")
        P(f"{ind}%{t}_kinv0 = view.load %inv_view[%{t}_abs, %k_norm_index] : view<[%tokens]x{2 * HK}xf32> -> f32")
        P(f"{ind}%{t}_qinv0 = view.load %inv_view[%{t}_abs, %q_norm_index] : view<[%tokens]x{2 * HK}xf32> -> f32")
        P(f"{ind}%{t}_kr = vector.load %x_view[%{t}_abs, %kcol] : view<[%tokens]x{C}xf32> -> vector<{W}xf32>")
        P(f"{ind}%{t}_qr = vector.load %x_view[%{t}_abs, %qcol] : view<[%tokens]x{C}xf32> -> vector<{W}xf32>")
        P(f"{ind}%{t}_vr = vector.load %x_view[%{t}_abs, %vcol16] : view<[%tokens]x{C}xf32> -> vector<{W}xf32>")
        P(f"{ind}%{t}_al = view.load %alpha_view[%{t}_abs, %vh] : view<[%tokens]x{HV}xf32> -> f32")
        P(f"{ind}%{t}_be = view.load %beta_view[%{t}_abs, %vh] : view<[%tokens]x{HV}xf32> -> f32")
        return [f"%{t}_{x}" for x in ("kr", "qr", "vr", "kinv0", "qinv0", "al", "be", "live")]

    LTYS = [f"vector<{W}xf32>"] * 3 + ["f32"] * 4 + ["i1"] + (["vector<4xf32>"] * 2 if gate else [])

    def gate_rows(ind):
        """Rows nr = 2 w + rr of chunk %ci: liveness, token, and their z loads (state waves, phase 1)."""
        zs = []
        for rr in range(2):
            P(f"{ind}%nr{rr}_a = index.mul %swave, %k2 : index")
            P(f"{ind}%nr{rr}_b = index.add %nr{rr}_a, {ci(rr)} : index")
            P(f"{ind}%nr{rr} = index.assume %nr{rr}_b [range(%nr{rr}_b, 0, {CN - 1})] : index")
            P(f"{ind}%olive{rr} = index.cmp ult, %nr{rr}, %m : index")
            P(f"{ind}%otok{rr}_a = index.add %vbase_tok, %nr{rr} : index")
            P(f"{ind}%otok{rr}_c = scf.select %olive{rr}, %otok{rr}_a, %vbase_tok : index")
            P(f"{ind}%otok{rr} = index.assume %otok{rr}_c [lt(%otok{rr}_c, %tokens)] : index")
            P(f"{ind}%zv{rr} = vector.load %z_view[%otok{rr}, %zcol] : view<[%tokens]x{VD}xf32> -> vector<4xf32>")
            zs.append(f"%zv{rr}")
        return zs

    def gate_norm(zs, ind):
        """chunk_kernel's gate epilogue on the staged O rows (phase 2)."""
        for rr in range(2):
            P(f"{ind}%gnr{rr}_a = index.mul %swave, %k2 : index")
            P(f"{ind}%gnr{rr}_b = index.add %gnr{rr}_a, {ci(rr)} : index")
            P(f"{ind}%gnr{rr} = index.assume %gnr{rr}_b [range(%gnr{rr}_b, 0, {CN - 1})] : index")
            P(f"{ind}%golive{rr} = index.cmp ult, %gnr{rr}, %m : index")
            P(f"{ind}%gotok{rr}_a = index.add %vbase_tok, %gnr{rr} : index")
            P(f"{ind}%gotok{rr}_c = scf.select %golive{rr}, %gotok{rr}_a, %vbase_tok : index")
            P(f"{ind}%gotok{rr} = index.assume %gotok{rr}_c [lt(%gotok{rr}_c, %tokens)] : index")
            P(f"{ind}%gov{rr} = vector.load %ob_view[%gnr{rr}, %lc4] : view<{CN}x{VS}xf32> -> vector<4xf32>")
            P(f"{ind}%gosq{rr} = vector.mulf %gov{rr}, %gov{rr} : vector<4xf32>")
            P(f"{ind}%gosr{rr} = vector.reduce<addf> %gosq{rr}, %zero_f : vector<4xf32>, f32")
            P(f"{ind}%gosum{rr} = kernel.subgroup.reduce<addf> %gosr{rr} : f32")
            P(f"{ind}%gomean{rr} = scalar.divf %gosum{rr}, %gcount : f32")
            P(f"{ind}%gost{rr} = scalar.addf %gomean{rr}, %eps : f32")
            P(f"{ind}%goinv{rr} = scalar.rsqrtf %gost{rr} : f32")
            P(f"{ind}%goiv{rr} = vector.splat %goinv{rr} : vector<4xf32>")
            P(f"{ind}%gzs{rr} = vector.siluf<afn> {zs[rr]} : vector<4xf32>")
            P(f"{ind}%gon{rr}_a = vector.mulf %gov{rr}, %goiv{rr} : vector<4xf32>")
            P(f"{ind}%gon{rr}_b = vector.mulf %gon{rr}_a, %nwv : vector<4xf32>")
            P(f"{ind}%gon{rr} = vector.mulf %gon{rr}_b, %gzs{rr} : vector<4xf32>")
        for rr in range(2):
            P(f"{ind}scf.if %golive{rr} {{")
            P(f"{ind}  vector.store %gon{rr}, %o_view[%gotok{rr}, %zcol] : vector<4xf32>, view<[%tokens]x{VD}xf32>")
            P(f"{ind}}}")

    def out_rows(ind):
        """Plain form: the O tile staged in LDS by the state step, stored as rows (wave w: rows 2 w, 2 w + 1; lane l: columns 4 l .. 4 l + 3)."""
        for rr in range(2):
            P(f"{ind}%pnr{rr}_a = index.mul %swave, %k2 : index")
            P(f"{ind}%pnr{rr}_b = index.add %pnr{rr}_a, {ci(rr)} : index")
            P(f"{ind}%pnr{rr} = index.assume %pnr{rr}_b [range(%pnr{rr}_b, 0, {CN - 1})] : index")
            P(f"{ind}%polive{rr} = index.cmp ult, %pnr{rr}, %m : index")
            P(f"{ind}%potok{rr}_a = index.add %vbase_tok, %pnr{rr} : index")
            P(f"{ind}%potok{rr}_c = scf.select %polive{rr}, %potok{rr}_a, %vbase_tok : index")
            P(f"{ind}%potok{rr} = index.assume %potok{rr}_c [lt(%potok{rr}_c, %tokens)] : index")
            P(f"{ind}%pov{rr} = vector.load %ob_view[%pnr{rr}, %lc4] : view<{CN}x{VS}xf32> -> vector<4xf32>")
        for rr in range(2):
            P(f"{ind}scf.if %polive{rr} {{")
            P(f"{ind}  vector.store %pov{rr}, %out_view[%potok{rr}, %zcol] : vector<4xf32>, view<[%tokens]x{VD}xf32>")
            P(f"{ind}}}")

    def stage_store(t, vals, sfx, ind):
        """State threads: store chunk rows (stage_load's values) into buffer set sfx (chunk_kernel P0's arithmetic)."""
        kr, qr, vr, kinv0, qinv0, al, be, lv = vals
        t = t + "w"
        P(f"{ind}%{t}_r = index.add %srow, %pr{sfx} : index")
        P(f"{ind}%{t}_live = scalar.andi {lv}, {lv} : i1")
        P(f"{ind}%{t}_qinv1 = scalar.mulf {qinv0}, %qscale_c : f32")
        P(f"{ind}%{t}_kinv = scf.select %{t}_live, {kinv0}, %zero_f : f32")
        P(f"{ind}%{t}_qinv = scf.select %{t}_live, %{t}_qinv1, %zero_f : f32")
        P(f"{ind}%{t}_kinv_v = vector.splat %{t}_kinv : vector<{W}xf32>")
        P(f"{ind}%{t}_qinv_v = vector.splat %{t}_qinv : vector<{W}xf32>")
        P(f"{ind}%{t}_kn = vector.mulf {kr}, %{t}_kinv_v : vector<{W}xf32>")
        P(f"{ind}%{t}_qn = vector.mulf {qr}, %{t}_qinv_v : vector<{W}xf32>")
        P(f"{ind}%{t}_kh16 = vector.fptrunc %{t}_kn : vector<{W}xf32> to vector<{W}xf16>")
        P(f"{ind}%{t}_qh16 = vector.fptrunc %{t}_qn : vector<{W}xf32> to vector<{W}xf16>")
        P(f"{ind}vector.store %{t}_kh16, %kh_view[%{t}_r, %scol] : vector<{W}xf16>, view<{2 * CN}x{KHS}xf16>")
        P(f"{ind}vector.store %{t}_qh16, %q_view[%{t}_r, %scol] : vector<{W}xf16>, view<{2 * CN}x{QAS}xf16>")
        P(f"{ind}vector.store {vr}, %v_view[%{t}_r, %scol] : vector<{W}xf32>, view<{2 * CN}x{VS}xf32>")
        P(f"{ind}scf.if %is_p0 {{")
        P(f"{ind}  %{t}_al_b = scalar.addf {al}, %dt_bias_value : f32")
        P(f"{ind}  %{t}_al_p = scalar.softplusf<afn> %{t}_al_b : f32")
        P(f"{ind}  %{t}_gate = scalar.mulf %{t}_al_p, %a_value : f32")
        P(f"{ind}  %{t}_g_live = scf.select %{t}_live, %{t}_gate, %zero_f : f32")
        P(f"{ind}  %{t}_bt = scalar.logisticf<afn> {be} : f32")
        P(f"{ind}  %{t}_bt_live = scf.select %{t}_live, %{t}_bt, %zero_f : f32")
        P(f"{ind}  view.store %{t}_g_live, %g_s[%{t}_r] : f32, view<{2 * CN}xf32>")
        P(f"{ind}  view.store %{t}_bt_live, %beta_s[%{t}_r] : f32, view<{2 * CN}xf32>")
        P(f"{ind}}}")

    def derive(sfx, ind, role="ab"):
        n0 = len(out)
        _derive(sfx, ind, role)
        _uniq(n0, sfx + ("" if role == "ab" else role))

    def derive_all(sfx, ind):
        if not prep2:
            derive(sfx, ind)
            return
        P(f"{ind}scf.if %is_prep_a {{")
        derive(sfx, ind + "  ", "a")
        P(f"{ind}}} else {{")
        derive(sfx, ind + "  ", "b")
        P(f"{ind}}}")

    def _uniq(n0, sfx):
        """Suffix every SSA name defined in out[n0:] (derive runs twice: the prologue and the loop)."""
        import re
        txt = "\n".join(out[n0:])
        names = set()
        for l in out[n0:]:
            m = re.match(r"\s*((?:%[A-Za-z0-9_]+(?:, )?)+) = ", l)
            if m:
                names.update(re.findall(r"%[A-Za-z0-9_]+", m.group(1)))
            names.update(re.findall(r"scf\.for (%[A-Za-z0-9_]+) ", l))
            names.update(re.findall(r"\((%[A-Za-z0-9_]+) = ", l))
        txt = re.sub(r"%[A-Za-z0-9_]+\b", lambda mm: mm.group(0) + "_d" + sfx if mm.group(0) in names else mm.group(0), txt)
        out[n0:] = txt.split("\n")

    def _derive(sfx, ind, role):
        """Prep wave (lanes l): chunk_kernel P1 (prefix sum), P2's two tiles, P3 (solve; Kd^T) on buffer set sfx.
        role "ab": all of it; "a": scan (-> gc_s, eg_s), K K^T -> A, solve -> T; "b": scan (-> its own gc2_s, same sums), Q K^T -> P, Kd^T."""
        ra, rb = "a" in role, "b" in role
        gcv = "%gc_s" if ra else "%gc2_s"
        P(f"{ind}scf.if %lcn {{")
        P(f"{ind}  %tt1 = index.add %ll, %k1 : index")
        P(f"{ind}  %llp = index.add %ll, %pr{sfx} : index")
        P(f"{ind}  %gc = scf.for %j = [%k0 to %tt1 step %k1](%acc = %zero_f : f32) -> (f32) {{")
        P(f"{ind}    %jb = index.assume %j [range(%j, 0, {CN - 1})] : index")
        P(f"{ind}    %jbp = index.add %jb, %pr{sfx} : index")
        P(f"{ind}    %gj = view.load %g_s[%jbp] : view<{2 * CN}xf32> -> f32")
        P(f"{ind}    %acc_n = scalar.addf %acc, %gj : f32")
        P(f"{ind}    scf.yield %acc_n : f32")
        P(f"{ind}  }}")
        if ra:
            P(f"{ind}  %egv = scalar.expf<afn> %gc : f32")
        P(f"{ind}  view.store %gc, {gcv}[%llp] : f32, view<{2 * CN}xf32>")
        if ra:
            P(f"{ind}  view.store %egv, %eg_s[%llp] : f32, view<{2 * CN}xf32>")
        P(f"{ind}}}")
        P(f"{ind}kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)")   # gc / exp(gc) of every row, to the wave's lanes
        # both tiles of the chunk (chunk_kernel: waves 0-3 K K^T, waves 4-7 Q K^T, one 16 x 16 tile at CN 16)
        rows8("gci", gcv, f"%lhp{sfx}", ind)
        P(f"{ind}%lrp = index.add %lane_row, %pr{sfx} : index")
        P(f"{ind}%gcj_s = view.load {gcv}[%lrp] : view<{2 * CN}xf32> -> f32")
        P(f"{ind}%gcj = vector.splat %gcj_s : {vec8}")
        P(f"{ind}%dg = vector.subf %gci, %gcj : {vec8}")
        P(f"{ind}%dec = vector.expf<afn> %dg : {vec8}")
        for nm, lv, lsz in (("kk", "%kh_view", KHS),) * ra + (("qk", "%q_view", QAS),) * rb:
            prev = "%init"
            for kb in range(8):
                P(f"{ind}%{nm}l{kb} = vector.fragment.load<lhs> {lv}[%pr{sfx}, {ci(16 * kb)}] {SH} : view<{2 * CN}x{lsz}xf16> -> {FH}")
                P(f"{ind}%{nm}r{kb} = vector.fragment.load<rhs> %kh_t[{ci(16 * kb)}, %pr{sfx}] {SH} : view<{KHS}x{2 * CN}xf16, %kh_tl> -> {FH}")
                P(f"{ind}%{nm}{kb} = vector.mma %{nm}l{kb}, %{nm}r{kb}, {prev} : {FH}, {FH}, {vec8}")
                prev = f"%{nm}{kb}"
        if ra:
            _tile_a(sfx, ind)
        if rb:
            _tile_b(sfx, ind)
        if ra:
            _solve(sfx, ind)
        if rb:
            _kdt(sfx, ind, gcv)

    def _tile_a(sfx, ind):
        rows8("bti", "%beta_s", f"%lhp{sfx}", ind)
        P(f"{ind}%lts = vector.cmpi sgt, %rows, %colv : vector<8xi32> -> vector<8xi1>")
        P(f"{ind}%kkd = vector.mulf %kk7, %dec : {vec8}")
        P(f"{ind}%kkb = vector.mulf %kkd, %bti : {vec8}")
        P(f"{ind}%kkn = vector.subf %zero8, %kkb : {vec8}")
        P(f"{ind}%av = vector.select %lts, %kkn, %zero8 : {vec8}")
        P(f"{ind}vector.fragment.store<result> %av, %a_view[%k0, %k0] {SH} : {vec8}, view<{CN}x{CN}xf32>")

    def _tile_b(sfx, ind):
        P(f"{ind}%les = vector.cmpi sge, %rows, %colv : vector<8xi32> -> vector<8xi1>")
        P(f"{ind}%qkd = vector.mulf %qk7, %dec : {vec8}")
        P(f"{ind}%pv = vector.select %les, %qkd, %zero8 : {vec8}")
        P(f"{ind}vector.fragment.store<result> %pv, %p_view[%pr{sfx}, %k0] {SH} : {vec8}, view<{2 * CN}x{PS}xf16>")

    def _solve(sfx, ind):
        P(f"{ind}kernel.barrier<workgroup> scope(subgroup) ordering(acq_rel)")   # A, to the solve's lanes
        # T = (I + A)^-1, one lane per column (chunk_kernel P3, same loads and sum order)
        P(f"{ind}scf.if %lcn {{")
        P(f"{ind}  %cc = index.assume %ll [range(%ll, 0, {CN - 1})] : index")
        for i in range(CN):
            P(f"{ind}  %oh{i} = index.cmp eq, %cc, {ci(i)} : index")
            P(f"{ind}  %tv{i}_0 = scf.select %oh{i}, %one_f, %zero_f : f32")
            if i >= dep:
                P(f"{ind}  %db{i} = scalar.bitcast %T{i - dep} : f32 to i32")
                P(f"{ind}  %dz{i} = scalar.andi %db{i}, %zero_i32 : i32")
                P(f"{ind}  %dx{i} = index.cast %dz{i} : i32 to index")
                P(f"{ind}  %rv{i} = index.add {ci(i)}, %dx{i} : index")
                P(f"{ind}  %rw{i} = index.assume %rv{i} [range(%rv{i}, 0, {CN - 1})] : index")
                row = f"%rw{i}"
            else:
                row = ci(i)
            acc = f"%tv{i}_0"
            nfull = i // 4
            for g in range(nfull):
                P(f"{ind}  %ar{i}_{g} = vector.load %a_view[{row}, {ci(4 * g)}] : view<{CN}x{CN}xf32> -> vector<4xf32>")
                for e in range(4):
                    m_ = 4 * g + e
                    P(f"{ind}  %ae{i}_{m_} = vector.extract %ar{i}_{g}[{e}] : vector<4xf32> -> f32")
                    P(f"{ind}  %tf{i}_{m_} = scalar.fmaf %ae{i}_{m_}, %T{m_}, {acc} : f32")
                    acc = f"%tf{i}_{m_}"
            for m_ in range(4 * nfull, i):
                P(f"{ind}  %ae{i}_{m_} = view.load %a_view[{row}, {ci(m_)}] : view<{CN}x{CN}xf32> -> f32")
                P(f"{ind}  %tf{i}_{m_} = scalar.fmaf %ae{i}_{m_}, %T{m_}, {acc} : f32")
                acc = f"%tf{i}_{m_}"
            P(f"{ind}  %T{i} = scalar.addf {acc}, %zero_f : f32")
            P(f"{ind}  %T{i}h = scalar.fptrunc %T{i} : f32 to f16")
            P(f"{ind}  %trw{i} = index.add %pr{sfx}, {ci(i)} : index")
            P(f"{ind}  view.store %T{i}h, %t_view[%trw{i}, %cc] : f16, view<{2 * CN}x{TS}xf16>")
        P(f"{ind}}}")

    def _kdt(sfx, ind, gcv):
        # K^T exp(G - gc) as f16 [dk][t]: lane l takes key rows l + 32 r
        P(f"{ind}%glr = index.add %pr{sfx}, {ci(CN - 1)} : index")
        P(f"{ind}%gl = view.load {gcv}[%glr] : view<{2 * CN}xf32> -> f32")
        P(f"{ind}%glv = vector.splat %gl : {vec8}")
        for q4 in range(CN // 8):
            P(f"{ind}%gcr{q4} = index.add %pr{sfx}, {ci(8 * q4)} : index")
            P(f"{ind}%gcq{q4} = vector.load {gcv}[%gcr{q4}] : view<{2 * CN}xf32> -> {vec8}")
            P(f"{ind}%dgq{q4} = vector.subf %glv, %gcq{q4} : {vec8}")
            P(f"{ind}%ewq{q4} = vector.expf<afn> %dgq{q4} : {vec8}")
        for r in range(DK // 32):
            P(f"{ind}%kdk{r}_v = index.add %ll, {ci(32 * r)} : index")
            P(f"{ind}%kdk{r} = index.assume %kdk{r}_v [range(%kdk{r}_v, 0, {DK - 1})] : index")
            P(f"{ind}%kdp{r} = index.add %kdk{r}, %pd{sfx} : index")
            for q4 in range(CN // 8):
                els = []
                for e in range(8):
                    P(f"{ind}%kvr{r}_{q4}_{e} = index.add %pr{sfx}, {ci(8 * q4 + e)} : index")
                    P(f"{ind}%kv{r}_{q4}_{e} = view.load %kh_view[%kvr{r}_{q4}_{e}, %kdk{r}] : view<{2 * CN}x{KHS}xf16> -> f16")
                    els.append(f"%kv{r}_{q4}_{e}")
                P(f"{ind}%kvv{r}_{q4} = vector.from_elements {', '.join(els)} : vector<8xf16>")
                P(f"{ind}%kvf{r}_{q4} = vector.extf %kvv{r}_{q4} : vector<8xf16> to {vec8}")
                P(f"{ind}%kdv{r}_{q4}_f = vector.mulf %kvf{r}_{q4}, %ewq{q4} : {vec8}")
                P(f"{ind}%kdv{r}_{q4} = vector.fptrunc %kdv{r}_{q4}_f : {vec8} to vector<8xf16>")
                P(f"{ind}vector.store %kdv{r}_{q4}, %kdt_view[%kdp{r}, {ci(8 * q4)}] : vector<8xf16>, view<{2 * DK}x{KDS}xf16>")

    def state_step(ind):
        """State waves: chunk_kernel P2 (K S, Q S; kbo), P4, P5 and P6 of chunk %ci on the unsuffixed buffer set; returns the new state."""
        abl = __import__("os").environ.get("GDN_WS_ABL", "")
        for kb in range(1 if "nokq" in abl else 8):
            to_rhs(f"sf{kb}", f"%s{kb}", ind)
            for nmx, vw, sz in (("zk", "%kh_view", KHS), ("zq", "%q_view", QAS)):
                prev = "%init" if kb == 0 else f"%{nmx}0_{kb - 1}"
                P(f"{ind}%{nmx}l0_{kb} = vector.fragment.load<lhs> {vw}[%pr, {ci(16 * kb)}] {SH} : view<{2 * CN}x{sz}xf16> -> {FH}")
                P(f"{ind}%{nmx}0_{kb} = vector.mma %{nmx}l0_{kb}, %sf{kb}, {prev} : {FH}, {FH}, {vec8}")
        if "nokq" in abl:
            P(f"{ind}%zk0_7 = vector.addf %zk0_0, %zero8 : {vec8}")
            P(f"{ind}%zq0_7 = vector.addf %zq0_0, %zero8 : {vec8}")
        P(f"{ind}%ri0 = index.add %lane_half, %pr : index")
        rows8("bti_0", "%beta_s", "%ri0", ind)
        rows8("egi_0", "%eg_s", "%ri0", ind)
        els = []
        for e in range(8):
            P(f"{ind}%vt0_{e}_o = index.add %ri0, {ci(2 * e)} : index")
            P(f"{ind}%vv0_{e} = view.load %v_view[%vt0_{e}_o, %dv] : view<{2 * CN}x{VS}xf32> -> f32")
            els.append(f"%vv0_{e}")
        P(f"{ind}%vvec0 = vector.from_elements {', '.join(els)} : {vec8}")
        P(f"{ind}%ezk0 = vector.mulf %egi_0, %zk0_7 : {vec8}")
        P(f"{ind}%vmz0 = vector.subf %vvec0, %ezk0 : {vec8}")
        P(f"{ind}%rr0 = vector.mulf %bti_0, %vmz0 : {vec8}")
        to_rhs("rf0", "%rr0", ind)
        P(f"{ind}%tl0_0 = vector.fragment.load<lhs> %t_view[%pr, %k0] {SH} : view<{2 * CN}x{TS}xf16> -> {FH}")
        P(f"{ind}%dd0_0 = vector.mma %tl0_0, %rf0, %init : {FH}, {FH}, {vec8}")
        to_rhs("df0", "%dd0_0", ind)
        P(f"{ind}%oi0 = vector.mulf %egi_0, %zq0_7 : {vec8}")
        P(f"{ind}%pl0_0 = vector.fragment.load<lhs> %p_view[%pr, %k0] {SH} : view<{2 * CN}x{PS}xf16> -> {FH}")
        P(f"{ind}%oo0_0 = vector.mma %pl0_0, %df0, %oi0 : {FH}, {FH}, {vec8}")
        if ostage:
            P(f"{ind}vector.fragment.store<result> %oo0_0, %ob_view[%k0, %wcol] {SH} : {vec8}, view<{CN}x{VS}xf32>")
        for e in range(0 if ostage or "noout" in abl else 8):
            P(f"{ind}%olt0_{e}_r = index.add {ci(2 * e)}, %lane_half : index")
            P(f"{ind}%olt0_{e} = index.cmp ult, %olt0_{e}_r, %m : index")
            P(f"{ind}scf.if %olt0_{e} {{")
            P(f"{ind}  %ov0_{e} = vector.extract %oo0_0[{e}] : {vec8} -> f32")
            P(f"{ind}  %orw0_{e}_a = index.add %vbase_tok, %olt0_{e}_r : index")
            P(f"{ind}  %orw0_{e} = index.assume %orw0_{e}_a [lt(%orw0_{e}_a, %tokens)] : index")
            P(f"{ind}  view.store %ov0_{e}, %out_view[%orw0_{e}, %ocol_l] : f32, view<[%tokens]x{VD}xf32>")
            P(f"{ind}}}")
        P(f"{ind}%gl2r = index.add %pr, {ci(CN - 1)} : index")
        P(f"{ind}%gl2 = view.load %gc_s[%gl2r] : view<{2 * CN}xf32> -> f32")
        P(f"{ind}%eg_last = scalar.expf<afn> %gl2 : f32")
        P(f"{ind}%eg_v = vector.splat %eg_last : {vec8}")
        for kb in range(8):
            P(f"{ind}%sdv{kb} = vector.mulf %s{kb}, %eg_v : {vec8}")
            P(f"{ind}%sd{kb} = vector.fragment<init> %sdv{kb} {SH} : {vec8}")
            P(f"{ind}%ulr{kb} = index.add %pd, {ci(16 * kb)} : index")
            P(f"{ind}%ul{kb}_0 = vector.fragment.load<lhs> %kdt_view[%ulr{kb}, %k0] {SH} : view<{2 * DK}x{KDS}xf16> -> {FH}")
            if "noupd" in abl:
                P(f"{ind}%sn{kb} = vector.addf %sdv{kb}, %zero8 : {vec8}")
                continue
            P(f"{ind}%un{kb}_0 = vector.mma %ul{kb}_0, %df0, %sd{kb} : {FH}, {FH}, {vec8}")
            P(f"{ind}%sn{kb} = vector.addf %un{kb}_0, %zero8 : {vec8}")
        return [f"%sn{kb}" for kb in range(8)]

    # ---------------------------------------------------------------------------------------------------------------------------
    ST = [vec8] * 8
    S_IN = [f"%s{kb}" for kb in range(8)]
    # prologue: rows of chunks 0 and 1 (state threads), then chunk 0 derived (prep wave)
    P("  scf.if %is_state {")
    v0 = stage_load("p0", "%k0", "    ")
    v1 = stage_load("p1", "%k1", "    ")
    stage_store("p0", v0, "_a", "    ")
    stage_store("p1", v1, "_b", "    ")
    P("  }")
    bar()
    P("  scf.if %is_prep {")
    derive_all("_a", "    ")
    P("  }")
    bar()
    pro = out[:]
    out.clear()
    # one step: chunk %ci's state products || chunk %ci + 1 derived; rows of chunk %ci + 2 loaded, then stored into the released set
    P(f"    %c0tok = index.mul %ci, {ci(CN)} : index")
    P(f"    %rem = index.sub %length, %c0tok : index")
    P(f"    %m = index.min %rem, {ci(CN)} : index")
    P(f"    %vbase_tok = index.add %first, %c0tok : index")
    P(f"    %par = index.rem %ci, %k2 : index")
    P(f"    %npar = index.sub %k1, %par : index")
    P(f"    %cn1 = index.add %ci, %k1 : index")
    P(f"    %cn2 = index.add %ci, %k2 : index")
    views("", "%par", "    ")
    views("_n", "%npar", "    ")
    abl = __import__("os").environ.get("GDN_WS_ABL", "")   # timing-only ablations (never correct): noprep nostate noload nokq noupd noout
    res = [f"%ph{k}" for k in range(8 + len(LTYS))]
    P(f"    {', '.join(res)} = scf.if %is_state -> ({', '.join(ST + LTYS)}) {{")
    lv = (["%zero8w"] * 3 + ["%zero_f"] * 4 + ["%false"]) if "noload" in abl else stage_load("ld", "%cn2", "      ")
    if gate:
        lv += gate_rows("      ")
    sn = S_IN if "nostate" in abl else state_step("      ")
    P(f"      scf.yield {', '.join(sn + lv)} : {', '.join(ST + LTYS)}")
    P("    } else {")
    P("      %has_next = index.cmp ult, %cn1, %nchunks : index")
    P("      scf.if %has_next {")
    if "noprep" not in abl:
        derive_all("_n", "        ")
    P("      }")
    P(f"      scf.yield {', '.join(S_IN + ['%zero8w'] * 3 + ['%zero_f'] * 4 + ['%false'] + (['%zero4'] * 2 if gate else []))} : {', '.join(ST + LTYS)}")
    P("    }")
    P("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    P("    scf.if %is_state {")
    if gate:
        gate_norm(res[16:18], "      ")
    elif ostage and "noout" not in abl:
        out_rows("      ")
    stage_store("st", res[8:16], "", "      ")
    P("    }")
    P("    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
    P(f"    scf.yield {', '.join(res[:8])} : {', '.join(ST)}")
    body = out[:]
    out.clear()
    consts.update({0, 1, 2, 8, 16})
    cdefs = "\n".join(f"  %k{k} = index.constant {k} : index" for k in sorted(consts))
    GATE_HEAD = (f"  %z_view = buffer.view %z[%zero] : buffer -> view<[%tokens]x{VD}xf32>\n  %o_view = buffer.view %o[%zero] : buffer -> view<[%tokens]x{VD}xf32>\n"
                 f"  %nw_view = buffer.view %norm_w[%zero] : buffer -> view<{DV}xf32>\n  %gcount = scalar.constant {float(DV)!r} : f32\n"
                 f"  %eps = scalar.constant {eps!r} : f32\n  %zero4 = vector.splatf 0.0 : vector<4xf32>\n") if gate else ""
    GATE_LANE = ("  %lc4_c = index.constant 4 : index\n  %lc4_v = index.mul %lane, %lc4_c : index\n"
                 f"  %lc4 = index.assume %lc4_v [range(%lc4_v, 0, {DV - 4})] : index\n  %zcol = index.add %head_cols, %lc4 : index\n"
                 + (f"  %nwv = vector.load %nw_view[%lc4] : view<{DV}xf32> -> vector<4xf32>\n" if gate else "")) if ostage else ""
    head = f"""
kernel.def export("g_gdn_chunk") @g_gdn_chunk(%spans: index) {{
  %c1 = index.constant 1 : index
  %heads = index.constant {HV} : index
  %cwg = index.constant {32 * NWG} : index
  kernel.launch.config workgroups(%heads, %c1, %spans) workgroup_size(%cwg, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %x: buffer, %inverse: buffer, %alpha: buffer, %beta: buffer, %ssm_a: buffer, %dt_bias: buffer, %out: buffer{", %norm_w: buffer, %z: buffer, %o: buffer" if gate else ""}) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, {NG - 1})] : index
  %head_id = kernel.workgroup.id<x> : index
  %vh = index.assume %head_id [range(%head_id, 0, {HV - 1})] : index
  %span_id = kernel.workgroup.id<z> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, {32 * NWG - 1})] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, {NWG - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %one_f = scalar.constant 1.0 : f32
  %one_i32 = scalar.constant 1 : i32
  %false = scalar.cmpi ne, %one_i32, %one_i32 : i32
  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
  %k_min_len = index.constant 64 : index
  %in_class = index.cmp uge, %length, %k_min_len : index
  %mine = scalar.andi %active, %in_class : i1
  scf.if %mine {{
  %layer_stride = index.constant {LB} : offset
  %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
  %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{C}xf32>
  %inv_view = buffer.view %inverse[%zero] : buffer -> view<[%tokens]x{2 * HK}xf32>
  %alpha_view = buffer.view %alpha[%zero] : buffer -> view<[%tokens]x{HV}xf32>
  %beta_view = buffer.view %beta[%zero] : buffer -> view<[%tokens]x{HV}xf32>
  %a_view_g = buffer.view %ssm_a[%zero] : buffer -> view<{HV}xf32>
  %bias_view = buffer.view %dt_bias[%zero] : buffer -> view<{HV}xf32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{VD}xf32>
  %state_view = buffer.view %arena[%reader] : buffer -> view<{NS}xf32>
  %next_view = buffer.view %arena[%writer] : buffer -> view<{NS}xf32>
{GATE_HEAD}{cdefs}
  %k_dk = index.constant {DK} : index
  %k_dv = index.constant {DV} : index
  %a_value = view.load %a_view_g[%vh] : view<{HV}xf32> -> f32
  %dt_bias_value = view.load %bias_view[%vh] : view<{HV}xf32> -> f32
  %qscale_c = scalar.constant {DK ** -0.5!r} : f32
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %zero8w = vector.splatf 0.0 : vector<{W}xf32>
  %zero16 = vector.splati 0 : vector<16xi32>
  %init = vector.fragment<init> %zero8 {SH} : vector<8xf32>
  {chk_def}{kh_line()}
  %kh_off = index.mul %kh, %k_dk : index
  %kcol_base_v = index.constant {HK * DK} : index
  %kcol_base = index.add %kcol_base_v, %kh_off : index
  %qcol_base = index.add %kh_off, %k0 : index
  %c2i = index.constant 2 : index
  %q_norm_index = index.mul %kh, %c2i : index
  %k_norm_index = index.add %q_norm_index, %k1 : index
  %lane_row = index.rem %lane, %k16 : index
  %lane_half = index.div %lane, %k16 : index
  %is_state = index.cmp ult, %wave, {ci(NW)} : index
  %is_prep = index.cmp uge, %wave, {ci(NW)} : index
  %is_prep_a = index.cmp eq, %wave, {ci(NW)} : index
  %swave = index.min %wave, {ci(NW - 1)} : index
  %wcol = index.mul %swave, %k16 : index
  %dv_local = index.add %wcol, %lane_row : index
  %dv = index.assume %dv_local [range(%dv_local, 0, {DV - 1})] : index
  %head_cols = index.mul %vh, %k_dv : index
  %ocol_l = index.add %head_cols, %dv : index
  %vbase = index.constant {2 * HK * DK} : index
  %vcol_head = index.add %vbase, %head_cols : index
  %srow_dv = index.add %head_cols, %dv : index
  %sidx0 = index.mul %srow_dv, %k_dk : index
  %sidx_l = index.add %sidx0, %lane_half : index
  %hi_half = index.cmp ne, %lane_half, %k0 : index
  %exchange = scalar.constant 16 : i32
  %width = scalar.constant 32 : i32
  %two_i32 = scalar.constant 2 : i32
{GATE_LANE}  // staging map (state threads): row thread / {SPT}, columns {W} (thread % {SPT}) .. + {W - 1} of K, Q and V
  %sthread = index.min %thread, {ci(255)} : index
  %srow_v = index.div %sthread, {ci(SPT)} : index
  %srow = index.assume %srow_v [range(%srow_v, 0, {CN - 1})] : index
  %spart = index.rem %sthread, {ci(SPT)} : index
  %scol = index.mul %spart, {ci(W)} : index
  %is_p0 = index.cmp eq, %spart, %k0 : index
  %kcol = index.add %kcol_base, %scol : index
  %qcol = index.add %qcol_base, %scol : index
  %vcol16 = index.add %vcol_head, %scol : index
  // prep wave: lane %ll, the tile rows / column of its result fragments
  %ll = index.assume %lane [range(%lane, 0, 31)] : index
  %lcn = index.cmp ult, %lane, {ci(CN)} : index
  %rb_i = index.cast %lane_half : index to i32
  %cj_i = index.cast %lane_row : index to i32
  %rows = vector.iota %rb_i step %two_i32 : vector<8xi32>
  %colv = vector.splat %cj_i : vector<8xi32>
"""
    lds = f"""  %so0 = index.constant 0 : offset
  %so1 = index.constant 128 : offset
  %so2 = index.constant 256 : offset
  %so3 = index.constant 384 : offset
  %kh_bytes = index.constant {2 * CN * KHS * 2} : offset
  %kh_buf = buffer.alloca<workgroup> align(16) %kh_bytes : buffer
  %kh_tl = encoding.layout.strided [1, {KHS}] : encoding<layout>
  %q_bytes = index.constant {2 * CN * QAS * 2} : offset
  %q_buf = buffer.alloca<workgroup> align(16) %q_bytes : buffer
  %v_bytes = index.constant {2 * CN * VS * 4} : offset
  %v_buf = buffer.alloca<workgroup> align(16) %v_bytes : buffer
  %v_view = buffer.view %v_buf[%zero] : buffer -> view<{2 * CN}x{VS}xf32>
  %a_bytes = index.constant {CN * CN * 4} : offset
  %a_buf = buffer.alloca<workgroup> align(16) %a_bytes : buffer
  %a_view = buffer.view %a_buf[%zero] : buffer -> view<{CN}x{CN}xf32>
  %kh_view = buffer.view %kh_buf[%zero] : buffer -> view<{2 * CN}x{KHS}xf16>
  %kh_t = buffer.view %kh_buf[%zero] : buffer -> view<{KHS}x{2 * CN}xf16, %kh_tl>
  %q_view = buffer.view %q_buf[%zero] : buffer -> view<{2 * CN}x{QAS}xf16>
  %p_bytes = index.constant {2 * CN * PS * 2} : offset
  %p_buf = buffer.alloca<workgroup> align(16) %p_bytes : buffer
  %p_view = buffer.view %p_buf[%zero] : buffer -> view<{2 * CN}x{PS}xf16>
  %t_bytes = index.constant {2 * CN * TS * 2} : offset
  %t_buf = buffer.alloca<workgroup> align(16) %t_bytes : buffer
  %t_view = buffer.view %t_buf[%zero] : buffer -> view<{2 * CN}x{TS}xf16>
  %kdt_bytes = index.constant {2 * DK * KDS * 2} : offset
  %kdt_buf = buffer.alloca<workgroup> align(16) %kdt_bytes : buffer
  %kdt_view = buffer.view %kdt_buf[%zero] : buffer -> view<{2 * DK}x{KDS}xf16>
  %sc_bytes = index.constant 640 : offset
  %sc_buf = buffer.alloca<workgroup> align(16) %sc_bytes : buffer
  %g_s = buffer.view %sc_buf[%so0] : buffer -> view<{2 * CN}xf32>
  %gc_s = buffer.view %sc_buf[%so1] : buffer -> view<{2 * CN}xf32>
  %eg_s = buffer.view %sc_buf[%so2] : buffer -> view<{2 * CN}xf32>
  %beta_s = buffer.view %sc_buf[%so3] : buffer -> view<{2 * CN}xf32>
  %so4 = index.constant 512 : offset
  %gc2_s = buffer.view %sc_buf[%so4] : buffer -> view<{2 * CN}xf32>
{"  %ob_bytes = index.constant " + str(CN * VS * 4) + " : offset" + chr(10) + "  %ob_buf = buffer.alloca<workgroup> align(16) %ob_bytes : buffer" + chr(10) + "  %ob_view = buffer.view %ob_buf[%zero] : buffer -> view<" + str(CN) + "x" + str(VS) + "xf32>" + chr(10) if ostage else ""}  %z_bytes = index.constant 64 : offset
  %z_buf = buffer.alloca<workgroup> align(16) %z_bytes : buffer
  %zero_cell = buffer.view %z_buf[%zero] : buffer -> view<16xi32>
  %thread_is0 = index.cmp eq, %thread, %k0 : index
  scf.if %thread_is0 {{
    vector.store %zero16, %zero_cell[%k0] : vector<16xi32>, view<16xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %zero_i32 = view.load %zero_cell[%k0] : view<16xi32> -> i32
  %pa = index.constant 0 : index
  %pb = index.constant 1 : index
"""
    # buffer-set views of the prologue (sets 0 and 1)
    pv = []
    out.clear()
    views("_a", "%pa", "  ")
    views("_b", "%pb", "  ")
    pv = out[:]
    out.clear()
    init = []
    ys = ", ".join(f"%ist{kb}" for kb in range(8))
    init.append(f"  {ys} = scf.if %fresh -> ({', '.join([vec8] * 8)}) {{")
    init.append(f"    scf.yield {', '.join(['%zero8'] * 8)} : {', '.join([vec8] * 8)}")
    init.append("  } else {")
    for kb in range(8):
        for e in range(8):
            init.append(f"    %sk{kb}_{e} = index.add %sidx_l, {ci(16 * kb + 2 * e)} : index")
            init.append(f"    %sl{kb}_{e} = view.load %state_view[%sk{kb}_{e}] : view<{NS}xf32> -> f32")
        init.append(f"    %sl{kb} = vector.from_elements {', '.join(f'%sl{kb}_{e}' for e in range(8))} : {vec8}")
    init.append(f"    scf.yield {', '.join(f'%sl{kb}' for kb in range(8))} : {', '.join([vec8] * 8)}")
    init.append("  }")
    nch = [f"  %len_r = index.add %length, {ci(CN - 1)} : index", f"  %nchunks = index.div %len_r, {ci(CN)} : index"]
    carry = ", ".join(f"%s{kb} = %ist{kb} : {vec8}" for kb in range(8))
    outs = ", ".join(f"%fin{kb}" for kb in range(8))
    loop_head = f"  {outs} = scf.for %ci = [%k0 to %nchunks step %k1]({carry}) -> ({', '.join(ST)}) {{"
    stores = [f"    %so{kb}_{e} = index.add %sidx_l, {ci(16 * kb + 2 * e)} : index\n    %sov{kb}_{e} = vector.extract %fin{kb}[{e}] : {vec8} -> f32\n"
              f"    view.store %sov{kb}_{e}, %next_view[%so{kb}_{e}] : f32, view<{NS}xf32>" for kb in range(8) for e in range(8)]
    # constants first used after cdefs was built: rebuild it now that every ci() has run
    cdefs2 = "\n".join(f"  %k{k} = index.constant {k} : index" for k in sorted(consts))
    head = head.replace(cdefs, cdefs2)
    if "kq0" in abl:   # timing only: every workgroup reads key head 0's K and Q (L2-resident after the first reader)
        head = head.replace("%kcol_base = index.add %kcol_base_v, %kh_off", "%kcol_base = index.add %kcol_base_v, %k0").replace(
            "%qcol_base = index.add %kh_off, %k0", "%qcol_base = index.add %k0, %k0")
    if "v0" in abl:    # timing only: every workgroup reads value head 0's V
        head = head.replace("%vcol_head = index.add %vbase, %head_cols", "%vcol_head = index.add %vbase, %k0")
    text = (head + lds + "\n".join(pv) + "\n" + "\n".join(init) + "\n" + "\n".join(nch) + "\n" + "\n".join(pro) + "\n" + loop_head + "\n"
            + "\n".join(body) + "\n  }\n  scf.if %is_state {\n" + guard_open + "\n".join(stores) + "\n" + guard_close + "\n  }\n  }\n  kernel.return\n}\n")
    return text
