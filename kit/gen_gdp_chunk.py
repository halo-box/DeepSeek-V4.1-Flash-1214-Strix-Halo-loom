"""gfx11 chunked (WY) Gated DeltaProduct prefill kernel for NemoChonk-Nano: `g_nc_gdp_chunk`.

The GDP recurrence of a token (S *= exp(g); P = 3 delta updates; o = S q) is the gated delta rule over 3 sub-steps per token: sub-step
3t + p has key k_{t,p}, value v_{t,p}, beta_{t,p}, log decay g_t on p = 0 and 0 on p = 1, 2, and the output is read at p = 2 only. A chunk is
CT = 16 tokens = CN = 48 sub-steps (3 WMMA row tiles); per value head, with gc = cumsum(g) over the chunk's sub-steps and S = state^T [dk][dv]:
    A[i][j] = -beta_i exp(gc_i - gc_j) k_i.k_j  (j < i)          R = beta (v - exp(gc) K S)
    d = (I - A)^-1 R, by blocks of 16: d_i = T_ii (R_i + sum_{j<i} A_ij d_j), T_ii = (I - A_ii)^-1
    O_j = exp(gc_{3j+2}) q_j S + sum_c P[j][c] d_c,   P[j][c] = exp(gc_{3j+2} - gc_c) q_j.k_c  (c <= 3j + 2)
    S <- exp(G) S + (K exp(G - gc))^T d                          (G = gc of the chunk's last sub-step)

Workgroup = one value head of one span, 8 waves. Waves 0-3 hold the f32 state in registers as WMMA result tiles (wave w: value columns
[16w, 16w + 16), all 128 key rows) and run K S, Q S, R, d, O and the state update. Waves 4-7 stage V / beta and the gc prefix sum (wave 4:
subgroup scan), compute the K K^T / Q K^T tiles, invert the three diagonal blocks of I - A in registers (waves 4-6, one block each:
right-looking, rows broadcast with subgroup.broadcast), and during the state update load the next chunk and write its K / Q to LDS (K / Q
are not read there). K rows (48) and Q rows (16) share one f16 LDS buffer. Four barriers per chunk. Padding tokens of the last chunk have
beta = 0, g = 0 and zero K / Q rows. Spans shorter than SPAN_MIN are left to g_nc_gdp_recurrence. RDNA3 WMMA layouts (gen_gdn_chunk.py arch
"rdna3"): a result fragment's element e of lane l is row 2e + l/16, column l % 16; result -> rhs conversions exchange row parities with the
xor-16 partner lane. README.md has the measurements behind these choices.
"""

CT = 16
SPAN_MIN = 64


def chunk_kernel(G, gdn, abl=(), name="g_nc_gdp_chunk"):
    """abl: timing-only ablations (wrong results), abl_bench.py: "nostage" (no global loads of x), "notile", "nostate" (no state-side
    work), "noks" (no K S / Q S), "nosub" (no block substitution), "noout", "noupd", "nonext" (no next-chunk loads)."""
    HG, DK, DV, P = G["HG"], G["DK"], G["DV"], G["P"]
    assert DK == 128 and DV == 64 and P == 3 and HG % 1 == 0
    QW = HG * DK
    KW = P * QW
    VW = P * HG * DV
    C = QW + KW + VW
    R = (QW + KW) // DK
    VD = HG * DV
    NS = HG * DV * DK
    LB = gdn["layer_bytes"]
    CN = P * CT
    NT = CN // 16
    KHS, PS, TS, KDS, VS, ADS, AOS = DK + 8, CN + 8, CN + 8, CN + 4, DV + 4, 20, 24
    KQ = CN + CT
    vec8 = "vector<8xf32>"
    FH = "vector<16xf16>"
    SH = "shape [%k16, %k16]"
    consts = set()

    def ci(n):
        consts.add(n)
        return f"%k{n}"

    out = []
    E = out.append

    def bar(ind="    "):
        E(f"{ind}kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")

    def to_rhs(n, src, ind):
        E(f"{ind}%{n}_h = vector.fptrunc {src} : {vec8} to vector<8xf16>")
        E(f"{ind}%{n}_w = vector.bitcast %{n}_h : vector<8xf16> to vector<4xi32>")
        for j in range(4):
            E(f"{ind}%{n}_e{j} = vector.extract %{n}_w[{j}] : vector<4xi32> -> i32")
            E(f"{ind}%{n}_o{j}, %{n}_u{j} = kernel.subgroup.shuffle<xor> %{n}_e{j}, %exchange, %width : i32, i32, i32")
        E(f"{ind}%{n}_pw = vector.from_elements {', '.join(f'%{n}_o{j}' for j in range(4))} : vector<4xi32>")
        E(f"{ind}%{n}_ph = vector.bitcast %{n}_pw : vector<4xi32> to vector<8xf16>")
        E(f"{ind}%{n}_ev = scf.select %hi_half, %{n}_ph, %{n}_h : vector<8xf16>")
        E(f"{ind}%{n}_od = scf.select %hi_half, %{n}_h, %{n}_ph : vector<8xf16>")
        E(f"{ind}%{n}_f = vector.interleave<0> %{n}_ev, %{n}_od : vector<8xf16>, vector<8xf16> -> vector<16xf16>")
        E(f"{ind}%{n} = vector.fragment<rhs> %{n}_f {SH} : {FH}")

    def rows8(n, view, size, base, ind, step=2):
        for e in range(8):
            E(f"{ind}%{n}_a{e} = index.add {base}, {ci(step * e)} : index")
            E(f"{ind}%{n}_{e} = view.load {view}[%{n}_a{e}] : view<{size}xf32> -> f32")
        E(f"{ind}%{n} = vector.from_elements {', '.join(f'%{n}_{e}' for e in range(8))} : {vec8}")

    # ---- P0: waves 4-7 stage the chunk's V (f32), beta per sub-step and g per token from the rows they loaded during the previous chunk's
    # state update (carried %c_*; chunk 0's before the loop). Its K (48 sub-step rows) and Q (16 token rows) are already in LDS as f16:
    # waves 4-7 write them there during the previous chunk's state update too (K / Q are not read in P4-P6).
    I = "    "
    J = I + "  "
    H = []   # lines before the loop

    def h(line):
        H.append("  " + line)
    NKQ, NV = KQ * 8 // 128, 2
    CARRY = [(f"v{j}_x", "vector<16xf32>") for j in range(NV)] + [("ba_raw", "f32"), ("bb_raw", "f32"), ("ga_raw", "f32")]

    def index_math(x, idv, emit):
        """Staging indices of thread idv (0..127) of waves 4-7, named %<unit>{x}_<field>. Emitted where they are used (not hoisted
        out of the loop: inside it idv carries an LDS-loaded zero), so they hold no registers through the state update."""
        emit(f"%st{x}_cb = index.rem {idv}, {ci(8)} : index")
        emit(f"%st{x}_col = index.mul %st{x}_cb, {ci(16)} : index")
        emit(f"%st{x}_r8 = index.div {idv}, {ci(8)} : index")
        for j in range(NKQ):   # K/Q unit j: row 16 j + id / 8 (rows 48.. are Q rows 0..), 16 columns from 16 (id % 8)
            t = f"u{j}{x}"
            emit(f"%{t}_r = index.add %st{x}_r8, {ci(16 * j)} : index")
            if 16 * j < CN:
                emit(f"%{t}_tr = index.div %{t}_r, {ci(3)} : index")
                emit(f"%{t}_kp = index.rem %{t}_r, {ci(3)} : index")
                emit(f"%{t}_kxa = index.mul %{t}_kp, {ci(QW)} : index")
                emit(f"%{t}_xb = index.add %{t}_kxa, %kcol_h : index")
                emit(f"%{t}_kia = index.mul %{t}_kp, {ci(HG)} : index")
                emit(f"%{t}_ib = index.add %{t}_kia, %kinv_h : index")
            else:
                emit(f"%{t}_tr = index.add %st{x}_r8, %k0 : index")
                emit(f"%{t}_xb = index.add %qcol_h, %k0 : index")
                emit(f"%{t}_ib = index.add %h, %k0 : index")
            emit(f"%{t}_xc_v = index.add %{t}_xb, %st{x}_col : index")
            emit(f"%{t}_xc = index.assume %{t}_xc_v [range(%{t}_xc_v, 0, {QW + KW - 16})] : index")
            emit(f"%{t}_ic = index.assume %{t}_ib [range(%{t}_ib, 0, {R - 1})] : index")
            emit(f"%{t}_dst = index.assume %{t}_r [range(%{t}_r, 0, {KQ - 1})] : index")
        emit(f"%st{x}_vq = index.rem {idv}, {ci(4)} : index")
        emit(f"%st{x}_vc0 = index.mul %st{x}_vq, {ci(16)} : index")
        emit(f"%st{x}_vc = index.assume %st{x}_vc0 [range(%st{x}_vc0, 0, {DV - 16})] : index")
        emit(f"%st{x}_r4 = index.div {idv}, {ci(4)} : index")
        for j in range(NV):    # V unit j: row 32 j + id / 4 (unit 1 only for id < 64), 16 columns from 16 (id % 4)
            t = f"v{j}{x}"
            emit(f"%{t}_r0 = index.add %st{x}_r4, {ci(32 * j)} : index")
            emit(f"%{t}_r1 = index.min %{t}_r0, {ci(CN - 1)} : index")
            emit(f"%{t}_r = index.assume %{t}_r1 [range(%{t}_r1, 0, {CN - 1})] : index")
            emit(f"%{t}_tr = index.div %{t}_r, {ci(3)} : index")
            emit(f"%{t}_p = index.rem %{t}_r, {ci(3)} : index")
            emit(f"%{t}_xa = index.mul %{t}_p, {ci(HG * DV)} : index")
            emit(f"%{t}_xb = index.add %{t}_xa, %vcol_h : index")
            emit(f"%{t}_xc_v = index.add %{t}_xb, %st{x}_vc : index")
            emit(f"%{t}_xc = index.assume %{t}_xc_v [range(%{t}_xc_v, 0, {C - 16})] : index")
        emit(f"%v1{x}_go = index.cmp ult, {idv}, {ci(4 * CN - 128)} : index")
        # wave 4 lane l: beta of rows l and 32 + l % 16, alpha of token l % 16
        emit(f"%ga{x}_tr = index.rem {idv}, %k16 : index")
        for t, base, mod in (("ba", 0, 32), ("bb", 32, 16)):
            emit(f"%{t}{x}_m = index.rem {idv}, {ci(mod)} : index")
            emit(f"%{t}{x}_r0 = index.add %{t}{x}_m, {ci(base)} : index")
            emit(f"%{t}{x}_r = index.assume %{t}{x}_r0 [range(%{t}{x}_r0, 0, {CN - 1})] : index")
            emit(f"%{t}{x}_tr = index.div %{t}{x}_r, {ci(3)} : index")
            emit(f"%{t}{x}_p = index.rem %{t}{x}_r, {ci(3)} : index")
            emit(f"%{t}{x}_bi0 = index.mul %{t}{x}_p, {ci(HG)} : index")
            emit(f"%{t}{x}_bi1 = index.add %{t}{x}_bi0, %h : index")
            emit(f"%{t}{x}_bi = index.assume %{t}{x}_bi1 [range(%{t}{x}_bi1, 0, {P * HG - 1})] : index")

    def loop_id(x, emit):
        emit(f"%zl{x} = view.load %zero_cell[%k0] : view<16xi32> -> i32")
        emit(f"%zl{x}_i = index.cast %zl{x} : i32 to index")
        emit(f"%id{x}_v = index.add %st_id, %zl{x}_i : index")
        emit(f"%id{x} = index.assume %id{x}_v [range(%id{x}_v, 0, 127)] : index")
        index_math(x, f"%id{x}", emit)

    def kq_stage(pre, x, m, vbase, emit):
        """K / Q rows of one chunk (m live tokens from token vbase): load, scale by the inverse norm (0 past the span), f16 to LDS."""
        for j in range(NKQ):
            t, u = f"u{j}{x}", f"{pre}_u{j}"
            sc = "%one_f" if 16 * j < CN else "%qscale_c"
            emit(f"%{u}_live = index.cmp ult, %{t}_tr, {m} : index")
            emit(f"%{u}_off = scf.select %{u}_live, %{t}_tr, %k0 : index")
            emit(f"%{u}_abs = index.add {vbase}, %{u}_off : index")
            emit(f"%{u}_tok = index.assume %{u}_abs [lt(%{u}_abs, %tokens)] : index")
            if "nostage" in abl:
                emit(f"%{u}_x = vector.splat %a_value : vector<16xf32>")
            else:
                emit(f"%{u}_x = vector.load %x_view[%{u}_tok, %{t}_xc] : view<[%tokens]x{C}xf32> -> vector<16xf32>")
            emit(f"%{u}_inv = view.load %inv_view[%{u}_tok, %{t}_ic] : view<[%tokens]x{R}xf32> -> f32")
            emit(f"%{u}_s0 = scalar.mulf %{u}_inv, {sc} : f32")
            emit(f"%{u}_s = scf.select %{u}_live, %{u}_s0, %zero_f : f32")
            emit(f"%{u}_sv = vector.splat %{u}_s : vector<16xf32>")
            emit(f"%{u}_n = vector.mulf %{u}_x, %{u}_sv : vector<16xf32>")
            emit(f"%{u}_nh = vector.fptrunc %{u}_n : vector<16xf32> to vector<16xf16>")
            emit(f"vector.store %{u}_nh, %kq_view[%{t}_dst, %st{x}_col] : vector<16xf16>, view<{KQ}x{KHS}xf16>")

    def loads(pre, x, m, vbase, emit):
        """V / beta / alpha global loads of one chunk (m live tokens from token vbase) into %{pre}_<CARRY name>."""
        for t0 in [f"v{j}" for j in range(NV)] + ["ba", "bb", "ga"]:
            t, u = f"{t0}{x}", f"{pre}_{t0}"
            emit(f"%{u}_live = index.cmp ult, %{t}_tr, {m} : index")
            emit(f"%{u}_off = scf.select %{u}_live, %{t}_tr, %k0 : index")
            emit(f"%{u}_abs = index.add {vbase}, %{u}_off : index")
            emit(f"%{u}_tok = index.assume %{u}_abs [lt(%{u}_abs, %tokens)] : index")
            if t0 == "ga":
                emit(f"%{u}_raw = view.load %alpha_view[%{u}_tok, %h] : view<[%tokens]x{HG}xf32> -> f32")
            elif t0 in ("ba", "bb"):
                emit(f"%{u}_raw = view.load %beta_view[%{u}_tok, %{t}_bi] : view<[%tokens]x{P * HG}xf32> -> f32")
            else:
                if "nostage" in abl:
                    emit(f"%{u}_x = vector.splat %a_value : vector<16xf32>")
                else:
                    emit(f"%{u}_x = vector.load %x_view[%{u}_tok, %{t}_xc] : view<[%tokens]x{C}xf32> -> vector<16xf32>")
    index_math("_0", "%st_id", h)
    h(f"%m_first = index.min %length, {ci(CT)} : index")
    loads("i", "_0", "%m_first", "%first", h)
    h("scf.if %stw {")
    kq_stage("i", "_0", "%m_first", "%first", lambda line: h("  " + line))
    h("}")
    E(f"{I}%c0tok = index.mul %ci, {ci(CT)} : index")
    E(f"{I}%rem = index.sub %length, %c0tok : index")
    E(f"{I}%m = index.min %rem, {ci(CT)} : index")
    E(f"{I}%vbase_tok = index.add %first, %c0tok : index")
    E(f"{I}%ci_n0 = index.add %ci, %k1 : index")
    E(f"{I}%ci_n = index.min %ci_n0, %last_chunk : index")
    E(f"{I}%c0tok_n = index.mul %ci_n, {ci(CT)} : index")
    E(f"{I}%rem_n = index.sub %length, %c0tok_n : index")
    E(f"{I}%m_n = index.min %rem_n, {ci(CT)} : index")
    E(f"{I}%vbase_n = index.add %first, %c0tok_n : index")
    E(f"{I}scf.if %stw {{")
    loop_id("p", lambda line: E(J + line))
    E(f"{J}vector.store %c_v0_x, %v_view[%v0p_r, %stp_vc] : vector<16xf32>, view<{CN}x{VS}xf32>")
    E(f"{J}scf.if %v1p_go {{")
    E(f"{J}  vector.store %c_v1_x, %v_view[%v1p_r, %stp_vc] : vector<16xf32>, view<{CN}x{VS}xf32>")
    E(f"{J}}}")
    # wave 4: g per token (lanes < 16), its inclusive prefix sum over the chunk (subgroup scan), then per sub-step row: gc, exp(gc), beta;
    # per token: exp(gc) (the q rows)
    E(f"{J}%gw4 = index.cmp eq, %wave, {ci(4)} : index")
    E(f"{J}scf.if %gw4 {{")
    K_ = J + "  "
    E(f"{K_}%g_lo = index.cmp ult, %lane, %k16 : index")
    E(f"{K_}%g_tl = index.cmp ult, %gap_tr, %m : index")
    E(f"{K_}%g_on = scalar.andi %g_lo, %g_tl : i1")
    E(f"{K_}%al_b = scalar.addf %c_ga_raw, %dt_bias_value : f32")
    E(f"{K_}%al_p = scalar.softplusf<afn> %al_b : f32")
    E(f"{K_}%gate = scalar.mulf %al_p, %a_value : f32")
    E(f"{K_}%g_live = scf.select %g_on, %gate, %zero_f : f32")
    E(f"{K_}%gcs = kernel.subgroup.scan<addf> %g_live {{direction = forward, mode = inclusive}} : f32")
    E(f"{K_}%w32 = scalar.constant 32 : i32")
    for t in ("ba", "bb"):
        E(f"{K_}%{t}_ti = index.cast %{t}p_tr : index to i32")
        E(f"{K_}%{t}_gc, %{t}_ok = kernel.subgroup.shuffle<index> %gcs, %{t}_ti, %w32 : f32, i32, i32")
        E(f"{K_}%{t}_eg = scalar.expf<afn> %{t}_gc : f32")
        E(f"{K_}%{t}_live = index.cmp ult, %{t}p_tr, %m : index")
        E(f"{K_}%{t}_sig = scalar.logisticf<afn> %c_{t}_raw : f32")
        E(f"{K_}%{t}_b = scf.select %{t}_live, %{t}_sig, %zero_f : f32")
    for t in ("ba", "bb"):
        if t == "bb":
            E(f"{K_}scf.if %g_lo {{")
        L = K_ + ("  " if t == "bb" else "")
        E(f"{L}view.store %{t}_gc, %gc_s[%{t}p_r] : f32, view<{CN}xf32>")
        E(f"{L}view.store %{t}_eg, %eg_s[%{t}p_r] : f32, view<{CN}xf32>")
        E(f"{L}view.store %{t}_b, %beta_s[%{t}p_r] : f32, view<{CN}xf32>")
    E(f"{K_}  %egq_v = scalar.expf<afn> %gcs : f32")
    E(f"{K_}  %egq_t = index.assume %gap_tr [range(%gap_tr, 0, {CT - 1})] : index")
    E(f"{K_}  view.store %egq_v, %egq_s[%egq_t] : f32, view<{CT}xf32>")
    E(f"{K_}}}")
    E(f"{J}}}")
    E(f"{I}}}")
    bar()
    # ---- P2: waves 0-3: K S (3 row tiles) and Q S of their value columns; waves 4-7: the K K^T (lower 6) and Q K^T (3) tiles
    zs = [f"%zk{mt}" for mt in range(NT)] + ["%zq"]
    E(f"{I}{', '.join(zs)} = scf.if %sw -> ({', '.join([vec8] * 4)}) {{")
    p2_mark = len(out)
    for kb in range(0 if "noks" in abl else 8):
        to_rhs(f"sf{kb}", f"%s{kb}", J)
        for mt in range(NT + 1):
            nm = f"zk{mt}" if mt < NT else "zq"
            prev = "%init" if kb == 0 else f"%{nm}_{kb - 1}"
            E(f"{J}%{nm}l_{kb} = vector.fragment.load<lhs> %kq_view[{ci(16 * mt)}, {ci(16 * kb)}] {SH} : view<{KQ}x{KHS}xf16> -> {FH}")
            E(f"{J}%{nm}_{kb} = vector.mma %{nm}l_{kb}, %sf{kb}, {prev} : {FH}, {FH}, {vec8}")
    E(f"{J}scf.yield {', '.join(f'%zk{mt}_7' for mt in range(NT))}, %zq_7 : {', '.join([vec8] * 4)}")
    if "nostate" in abl or "noks" in abl:
        del out[p2_mark:]
        E(f"{J}scf.yield {', '.join(['%zero8'] * 4)} : {', '.join([vec8] * 4)}")
    E(f"{I}}} else {{")
    # tiles: (lhs row base, column tile, kind: 0 diagonal K K^T, 2 off-diagonal K K^T, 1 Q K^T); wave 4 + i takes rounds[r][i]
    tiles = [(0, 0, 0), (16, 0, 2), (16, 1, 0), (32, 0, 2), (32, 1, 2), (32, 2, 0), (48, 0, 1), (48, 1, 1), (48, 2, 1)]
    rounds = [[0, 1, 2, 3], [4, 5, 6, 7], [8]]
    E(f"{J}%tw = index.sub %wave, {ci(4)} : index")
    for rd, tl in enumerate([] if "notile" in abl else rounds):
        t = f"r{rd}"
        L = J
        if len(tl) < 4:
            E(f"{J}%{t}_go = index.cmp ult, %tw, {ci(len(tl))} : index")
            E(f"{J}scf.if %{t}_go {{")
            L = J + "  "

        def pick(field, name):
            vals = [tiles[x][field] for x in tl]
            if len(set(vals)) == 1:
                return ci(vals[0])
            cur = ci(vals[0])
            for i in range(1, len(vals)):
                E(f"{L}%{t}_{name}c{i} = index.cmp eq, %tw, {ci(i)} : index")
                E(f"{L}%{t}_{name}{i} = scf.select %{t}_{name}c{i}, {ci(vals[i])}, {cur} : index")
                cur = f"%{t}_{name}{i}"
            return cur
        tr = pick(0, "tr")
        ntv = pick(1, "nt")
        E(f"{L}%{t}_tc = index.mul {ntv}, %k16 : index")
        prev = "%init"
        for kb in range(8):
            E(f"{L}%{t}_l{kb} = vector.fragment.load<lhs> %kq_view[{tr}, {ci(16 * kb)}] {SH} : view<{KQ}x{KHS}xf16> -> {FH}")
            E(f"{L}%{t}_r{kb} = vector.fragment.load<rhs> %kq_t[{ci(16 * kb)}, %{t}_tc] {SH} : view<{KHS}x{KQ}xf16, %kq_tl> -> {FH}")
            E(f"{L}%{t}_m{kb} = vector.mma %{t}_l{kb}, %{t}_r{kb}, {prev} : {FH}, {FH}, {vec8}")
            prev = f"%{t}_m{kb}"
        kinds = {tiles[x][2] for x in tl}
        E(f"{L}%{t}_cj_v = index.add %{t}_tc, %lane_row : index")
        E(f"{L}%{t}_cj = index.assume %{t}_cj_v [range(%{t}_cj_v, 0, {CN - 1})] : index")
        E(f"{L}%{t}_cj_i = index.cast %{t}_cj : index to i32")
        E(f"{L}%{t}_colv = vector.splat %{t}_cj_i : vector<8xi32>")
        E(f"{L}%{t}_gcj_s = view.load %gc_s[%{t}_cj] : view<{CN}xf32> -> f32")
        E(f"{L}%{t}_gcj = vector.splat %{t}_gcj_s : {vec8}")

        def kk_epi(M, diag):
            u = f"{t}{'d' if diag else 'o'}"
            E(f"{M}%{u}_tr = index.assume {tr} [range({tr}, 0, {CN - 16})] : index")
            E(f"{M}%{u}_rb_v = index.add %{u}_tr, %lane_half : index")
            E(f"{M}%{u}_rb = index.assume %{u}_rb_v [range(%{u}_rb_v, 0, {CN - 15})] : index")
            E(f"{M}%{u}_rb_i = index.cast %{u}_rb : index to i32")
            E(f"{M}%{u}_rows = vector.iota %{u}_rb_i step %two_i32 : vector<8xi32>")
            rows8(f"{u}_gci", "%gc_s", CN, f"%{u}_rb", M)
            rows8(f"{u}_bti", "%beta_s", CN, f"%{u}_rb", M)
            E(f"{M}%{u}_dg = vector.subf %{u}_gci, %{t}_gcj : {vec8}")
            E(f"{M}%{u}_dec = vector.expf<afn> %{u}_dg : {vec8}")
            E(f"{M}%{u}_lts = vector.cmpi sgt, %{u}_rows, %{t}_colv : vector<8xi32> -> vector<8xi1>")
            E(f"{M}%{u}_kkd = vector.mulf {prev}, %{u}_dec : {vec8}")
            E(f"{M}%{u}_kkb = vector.mulf %{u}_kkd, %{u}_bti : {vec8}")
            E(f"{M}%{u}_kkn = vector.subf %zero8, %{u}_kkb : {vec8}")
            E(f"{M}%{u}_av = vector.select %{u}_lts, %{u}_kkn, %zero8 : {vec8}")
            if diag:   # f32 diagonal block, block-local columns
                E(f"{M}vector.fragment.store<result> %{u}_av, %ad_view[%{u}_tr, %k0] {SH} : {vec8}, view<{CN}x{ADS}xf32>")
            else:      # f16 off-diagonal block o = mt + nt - 1 at rows 16 o
                E(f"{M}%{u}_or0 = index.add %{u}_tr, %{t}_tc : index")
                E(f"{M}%{u}_or1 = index.sub %{u}_or0, %k16 : index")
                E(f"{M}%{u}_or = index.assume %{u}_or1 [range(%{u}_or1, 0, {CN - 16})] : index")
                E(f"{M}vector.fragment.store<result> %{u}_av, %ao_view[%{u}_or, %k0] {SH} : {vec8}, view<{CN}x{AOS}xf16>")

        def qk_epi(M):
            E(f"{M}%{t}_qa = index.assume %lane_half [range(%lane_half, 0, 1)] : index")
            E(f"{M}%{t}_q3 = index.mul %{t}_qa, {ci(3)} : index")
            E(f"{M}%{t}_q32 = index.add %{t}_q3, {ci(2)} : index")
            E(f"{M}%{t}_q32_i = index.cast %{t}_q32 : index to i32")
            E(f"{M}%{t}_six = scalar.constant 6 : i32")
            E(f"{M}%{t}_rows = vector.iota %{t}_q32_i step %{t}_six : vector<8xi32>")
            rows8(f"{t}_gqi", "%gc_s", CN, f"%{t}_q32", M, step=6)
            E(f"{M}%{t}_dg = vector.subf %{t}_gqi, %{t}_gcj : {vec8}")
            E(f"{M}%{t}_dec = vector.expf<afn> %{t}_dg : {vec8}")
            E(f"{M}%{t}_les = vector.cmpi sge, %{t}_rows, %{t}_colv : vector<8xi32> -> vector<8xi1>")
            E(f"{M}%{t}_qkd = vector.mulf {prev}, %{t}_dec : {vec8}")
            E(f"{M}%{t}_pv = vector.select %{t}_les, %{t}_qkd, %zero8 : {vec8}")
            E(f"{M}vector.fragment.store<result> %{t}_pv, %p_view[%k0, %{t}_tc] {SH} : {vec8}, view<{CT}x{PS}xf16>")

        def kk_any(M):
            if kinds - {1} == {0}:
                kk_epi(M, True)
            elif kinds - {1} == {2}:
                kk_epi(M, False)
            else:
                E(f"{M}%{t}_isd = index.cmp eq, {tr}, %{t}_tc : index")
                E(f"{M}scf.if %{t}_isd {{")
                kk_epi(M + "  ", True)
                E(f"{M}}} else {{")
                kk_epi(M + "  ", False)
                E(f"{M}}}")
        if 1 not in kinds:
            kk_any(L)
        elif kinds == {1}:
            qk_epi(L)
        else:
            E(f"{L}%{t}_isq = index.cmp uge, {tr}, {ci(CN)} : index")
            E(f"{L}scf.if %{t}_isq {{")
            qk_epi(L + "  ")
            E(f"{L}}} else {{")
            kk_any(L + "  ")
            E(f"{L}}}")
        if len(tl) < 4:
            E(f"{J}}}")
    E(f"{J}scf.yield {', '.join(['%zero8'] * 4)} : {', '.join([vec8] * 4)}")
    E(f"{I}}}")
    bar()
    # ---- P3: waves 0-3 stage K^T exp(G - gc) as f16 [dk][c]. Waves 4-6 invert the diagonal blocks of I - A (block = wave - 4): lane l
    # holds row l of the block (its A row and its T row, f32), right-looking: after row m is final, every row adds A[l][m] T[m][:], T[m][c]
    # broadcast from lane m (v_readlane). Rows go to LDS as f16.
    E(f"{I}scf.if %sw {{")
    E(f"{J}%kdk = index.assume %thread [range(%thread, 0, {DK - 1})] : index")
    E(f"{J}%gl = view.load %gc_s[{ci(CN - 1)}] : view<{CN}xf32> -> f32")
    E(f"{J}%glv = vector.splat %gl : {vec8}")
    for q8 in range(CN // 8):
        E(f"{J}%gcq{q8} = vector.load %gc_s[{ci(8 * q8)}] : view<{CN}xf32> -> {vec8}")
        E(f"{J}%dgq{q8} = vector.subf %glv, %gcq{q8} : {vec8}")
        E(f"{J}%ewq{q8} = vector.expf<afn> %dgq{q8} : {vec8}")
        for e in range(8):
            E(f"{J}%kv{q8}_{e} = view.load %kq_view[{ci(8 * q8 + e)}, %kdk] : view<{KQ}x{KHS}xf16> -> f16")
        E(f"{J}%kvv{q8} = vector.from_elements {', '.join(f'%kv{q8}_{e}' for e in range(8))} : vector<8xf16>")
        E(f"{J}%kvf{q8} = vector.extf %kvv{q8} : vector<8xf16> to {vec8}")
        E(f"{J}%kdv{q8}_f = vector.mulf %kvf{q8}, %ewq{q8} : {vec8}")
        E(f"{J}%kdv{q8} = vector.fptrunc %kdv{q8}_f : {vec8} to vector<8xf16>")
        E(f"{J}vector.store %kdv{q8}, %kdt_view[%kdk, {ci(8 * q8)}] : vector<8xf16>, view<{DK}x{KDS}xf16>")
    E(f"{I}}} else {{")
    E(f"{J}%db_w = index.sub %wave, {ci(4)} : index")
    E(f"{J}%db_go = index.cmp ult, %db_w, {ci(NT)} : index")
    E(f"{J}scf.if %db_go {{")
    M = J + "  "
    E(f"{M}%db_b = index.assume %db_w [range(%db_w, 0, {NT - 1})] : index")
    E(f"{M}%db_r0 = index.mul %db_b, %k16 : index")
    E(f"{M}%db_r_v = index.add %db_r0, %lane_row : index")
    E(f"{M}%db_r = index.assume %db_r_v [range(%db_r_v, 0, {CN - 1})] : index")
    for q4 in range(4):
        E(f"{M}%dba{q4} = vector.load %ad_view[%db_r, {ci(4 * q4)}] : view<{CN}x{ADS}xf32> -> vector<4xf32>")
        for e in range(4):
            E(f"{M}%dbe{4 * q4 + e} = vector.extract %dba{q4}[{e}] : vector<4xf32> -> f32")
    cur = ["%zero_f"] * 16   # row l of T - I: column m becomes A[l][m] at step m (T[m][m] = 1), earlier columns get A[l][m] (T - I)[m][c]
    for m_ in range(15):
        E(f"{M}%dbl{m_} = scalar.constant {m_} : i32")
        for c in range(m_):
            E(f"{M}%dbb{m_}_{c} = kernel.subgroup.broadcast {cur[c]} from %dbl{m_} : f32, i32")
        for c in range(m_):
            E(f"{M}%dbu{m_}_{c} = scalar.fmaf %dbe{m_}, %dbb{m_}_{c}, {cur[c]} : f32")
            cur[c] = f"%dbu{m_}_{c}"
        cur[m_] = f"%dbe{m_}"
    E(f"{M}%dbv = vector.from_elements {', '.join(cur)} : vector<16xf32>")
    E(f"{M}%dbh = vector.fptrunc %dbv : vector<16xf32> to vector<16xf16>")
    E(f"{M}%db_lo = index.cmp ult, %lane, %k16 : index")
    E(f"{M}scf.if %db_lo {{")
    E(f"{M}  %db_c = index.assume %db_r0 [range(%db_r0, 0, {CN - 16})] : index")
    E(f"{M}  vector.store %dbh, %t_view[%db_r, %db_c] : vector<16xf16>, view<{CN}x{TS}xf16>")
    E(f"{M}  view.store %one_h, %t_view[%db_r, %db_r] : f16, view<{CN}x{TS}xf16>")
    E(f"{M}}}")
    E(f"{J}}}")
    E(f"{I}}}")
    bar()
    # ---- P4-P6 (waves 0-3): R, d = (I - A)^-1 R, O, S update; waves 4-7 load the next chunk (K / Q straight to LDS)
    sn = [f"%sn{kb}" for kb in range(8)]
    CT_TYS = [ty for _, ty in CARRY]
    E(f"{I}{', '.join(sn + [f'%n_{n}' for n, _ in CARRY])} = scf.if %sw -> ({', '.join([vec8] * 8 + CT_TYS)}) {{")
    p4_mark = len(out)
    for mt in range(NT):
        E(f"{J}%ri{mt}_v = index.add {ci(16 * mt)}, %lane_half : index")
        E(f"{J}%ri{mt} = index.assume %ri{mt}_v [range(%ri{mt}_v, 0, {CN - 15})] : index")
        rows8(f"bti_{mt}", "%beta_s", CN, f"%ri{mt}", J)
        rows8(f"egi_{mt}", "%eg_s", CN, f"%ri{mt}", J)
        for e in range(8):
            E(f"{J}%vt{mt}_{e} = index.add %ri{mt}, {ci(2 * e)} : index")
            E(f"{J}%vv{mt}_{e} = view.load %v_view[%vt{mt}_{e}, %dv] : view<{CN}x{VS}xf32> -> f32")
        E(f"{J}%vvec{mt} = vector.from_elements {', '.join(f'%vv{mt}_{e}' for e in range(8))} : {vec8}")
        E(f"{J}%ezk{mt} = vector.mulf %egi_{mt}, %zk{mt} : {vec8}")
        E(f"{J}%vmz{mt} = vector.subf %vvec{mt}, %ezk{mt} : {vec8}")
        E(f"{J}%rr{mt} = vector.mulf %bti_{mt}, %vmz{mt} : {vec8}")
    # d = (I - A)^-1 R by block forward substitution: d_i = T_ii (R_i + sum_{j<i} A_ij d_j) (T_ii the inverted diagonal blocks)
    for mt in range(NT):
        if "nosub" in abl:
            to_rhs(f"df{mt}", f"%rr{mt}", J)
            E(f"{J}%dd{mt} = vector.addf %rr{mt}, %zero8 : {vec8}")
            continue
        if mt == 0:
            y = "%rr0"
        else:
            E(f"{J}%yi{mt} = vector.fragment<init> %rr{mt} {SH} : {vec8}")
            y = f"%yi{mt}"
            for kt in range(mt):
                o = mt * (mt - 1) // 2 + kt
                E(f"{J}%al{mt}_{kt} = vector.fragment.load<lhs> %ao_view[{ci(16 * o)}, %k0] {SH} : view<{CN}x{AOS}xf16> -> {FH}")
                E(f"{J}%ya{mt}_{kt} = vector.mma %al{mt}_{kt}, %df{kt}, {y} : {FH}, {FH}, {vec8}")
                y = f"%ya{mt}_{kt}"
        to_rhs(f"yf{mt}", y, J)
        E(f"{J}%tl{mt} = vector.fragment.load<lhs> %t_view[{ci(16 * mt)}, {ci(16 * mt)}] {SH} : view<{CN}x{TS}xf16> -> {FH}")
        E(f"{J}%dd{mt} = vector.mma %tl{mt}, %yf{mt}, %init : {FH}, {FH}, {vec8}")
        to_rhs(f"df{mt}", f"%dd{mt}", J)
    E(f"{J}%oq = index.assume %lane_half [range(%lane_half, 0, 1)] : index")
    rows8("egq", "%egq_s", CT, "%oq", J)
    E(f"{J}%oiv = vector.mulf %egq, %zq : {vec8}")
    E(f"{J}%oi = vector.fragment<init> %oiv {SH} : {vec8}")
    prev = "%oi"
    for kt in range(NT):
        E(f"{J}%pl{kt} = vector.fragment.load<lhs> %p_view[%k0, {ci(16 * kt)}] {SH} : view<{CT}x{PS}xf16> -> {FH}")
        E(f"{J}%oo{kt} = vector.mma %pl{kt}, %df{kt}, {prev} : {FH}, {FH}, {vec8}")
        prev = f"%oo{kt}"
    for e in range(0 if "noout" in abl else 8):
        E(f"{J}%olt{e}_r = index.add %oq, {ci(2 * e)} : index")
        E(f"{J}%olt{e} = index.cmp ult, %olt{e}_r, %m : index")
        E(f"{J}scf.if %olt{e} {{")
        E(f"{J}  %ov{e} = vector.extract {prev}[{e}] : {vec8} -> f32")
        E(f"{J}  %orw{e}_a = index.add %vbase_tok, %olt{e}_r : index")
        E(f"{J}  %orw{e} = index.assume %orw{e}_a [lt(%orw{e}_a, %tokens)] : index")
        E(f"{J}  view.store %ov{e}, %out_view[%orw{e}, %ocol] : f32, view<[%tokens]x{VD}xf32>")
        E(f"{J}}}")
    E(f"{J}%gl2 = view.load %gc_s[{ci(CN - 1)}] : view<{CN}xf32> -> f32")
    E(f"{J}%eg_last = scalar.expf<afn> %gl2 : f32")
    E(f"{J}%eg_v = vector.splat %eg_last : {vec8}")
    for kb in range(8):
        E(f"{J}%sdv{kb} = vector.mulf %s{kb}, %eg_v : {vec8}")
        E(f"{J}%sd{kb} = vector.fragment<init> %sdv{kb} {SH} : {vec8}")
        prev = f"%sd{kb}"
        for kt in range(0 if "noupd" in abl else NT):
            E(f"{J}%ul{kb}_{kt} = vector.fragment.load<lhs> %kdt_view[{ci(16 * kb)}, {ci(16 * kt)}] {SH} : view<{DK}x{KDS}xf16> -> {FH}")
            E(f"{J}%un{kb}_{kt} = vector.mma %ul{kb}_{kt}, %df{kt}, {prev} : {FH}, {FH}, {vec8}")
            prev = f"%un{kb}_{kt}"
        E(f"{J}%snv{kb} = vector.addf {prev}, %zero8 : {vec8}")
    dummy = ["%dz16" if ty == "vector<16xf32>" else "%zero_f" for ty in CT_TYS]
    E(f"{J}%dz16 = vector.splatf 0.0 : vector<16xf32>")
    E(f"{J}scf.yield {', '.join([f'%snv{kb}' for kb in range(8)] + dummy)} : {', '.join([vec8] * 8 + CT_TYS)}")
    if "nostate" in abl:
        del out[p4_mark:]
        E(f"{J}%dz16 = vector.splatf 0.0 : vector<16xf32>")
        E(f"{J}scf.yield {', '.join([f'%s{kb}' for kb in range(8)] + dummy)} : {', '.join([vec8] * 8 + CT_TYS)}")
    E(f"{I}}} else {{")
    loop_id("n", lambda line: E(J + line))
    if "nonext" in abl:   # timing only: the next chunk's rows are never loaded
        E(f"{J}%dz16n = vector.splatf 0.0 : vector<16xf32>")
        E(f"{J}scf.yield {', '.join([f'%s{kb}' for kb in range(8)] + [d.replace('dz16', 'dz16n') for d in dummy])} : {', '.join([vec8] * 8 + CT_TYS)}")
    else:
        kq_stage("n", "n", "%m_n", "%vbase_n", lambda line: E(J + line))
        loads("n", "n", "%m_n", "%vbase_n", lambda line: E(J + line))
        E(f"{J}scf.yield {', '.join([f'%s{kb}' for kb in range(8)] + [f'%n_{n}' for n, _ in CARRY])} : {', '.join([vec8] * 8 + CT_TYS)}")
    E(f"{I}}}")
    bar()
    E(f"{I}scf.yield {', '.join(sn + [f'%n_{n}' for n, _ in CARRY])} : {', '.join([vec8] * 8 + [ty for _, ty in CARRY])}")
    body = "\n".join(out)

    init = [f"  {', '.join(f'%ist{kb}' for kb in range(8))} = scf.if %fresh -> ({', '.join([vec8] * 8)}) {{",
            f"    scf.yield {', '.join(['%zero8'] * 8)} : {', '.join([vec8] * 8)}", "  } else {"]
    for kb in range(8):
        for e in range(8):
            init.append(f"    %sk{kb}_{e} = index.add %sidx, {ci(16 * kb + 2 * e)} : index")
            init.append(f"    %sl{kb}_{e} = view.load %state_view[%sk{kb}_{e}] : view<{NS}xf32> -> f32")
        init.append(f"    %sl{kb} = vector.from_elements {', '.join(f'%sl{kb}_{e}' for e in range(8))} : {vec8}")
    init += [f"    scf.yield {', '.join(f'%sl{kb}' for kb in range(8))} : {', '.join([vec8] * 8)}", "  }"]
    stores = ["  scf.if %sw {"]
    for kb in range(8):
        for e in range(8):
            stores.append(f"    %so{kb}_{e} = index.add %sidx, {ci(16 * kb + 2 * e)} : index")
            stores.append(f"    %sov{kb}_{e} = vector.extract %fin{kb}[{e}] : {vec8} -> f32")
            stores.append(f"    view.store %sov{kb}_{e}, %next_view[%so{kb}_{e}] : f32, view<{NS}xf32>")
    stores.append("  }")
    consts.update({0, 1, 2, 4, 8, 16, 128})
    loop = [f"  %len_r = index.add %length, {ci(CT - 1)} : index",
            f"  %nchunks = index.div %len_r, {ci(CT)} : index",
            "  %last_chunk = index.sub %nchunks, %k1 : index"] + H + [
            f"  {', '.join([f'%fin{kb}' for kb in range(8)] + [f'%f_{n}' for n, _ in CARRY])} = scf.for %ci = [%k0 to %nchunks step %k1]("
            + ", ".join([f"%s{kb} = %ist{kb} : {vec8}" for kb in range(8)] + [f"%c_{n} = %i_{n} : {ty}" for n, ty in CARRY])
            + f") -> ({', '.join([vec8] * 8 + [ty for _, ty in CARRY])}) {{",
            body, "  }"]
    cdefs = "\n".join(f"  %k{k} = index.constant {k} : index" for k in sorted(consts))
    return f"""
kernel.def export("{name}") @{name}(%spans: index) {{
  %c1 = index.constant 1 : index
  %heads = index.constant {HG} : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%heads, %c1, %spans) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %x: buffer, %inverse: buffer, %alpha: buffer, %beta: buffer, %ssm_a: buffer, %dt_bias: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 63)] : index
  %head_id = kernel.workgroup.id<x> : index
  %h = index.assume %head_id [range(%head_id, 0, {HG - 1})] : index
  %span_id = kernel.workgroup.id<z> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %one_f = scalar.constant 1.0 : f32
  %one_h = scalar.constant 1.0 : f16
  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
  %k_min_len = index.constant {SPAN_MIN} : index
  %in_class = index.cmp uge, %length, %k_min_len : index
  %mine = scalar.andi %active, %in_class : i1
  scf.if %mine {{
  %layer_stride = index.constant {LB} : offset
  %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
  %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{C}xf32>
  %inv_view = buffer.view %inverse[%zero] : buffer -> view<[%tokens]x{R}xf32>
  %alpha_view = buffer.view %alpha[%zero] : buffer -> view<[%tokens]x{HG}xf32>
  %beta_view = buffer.view %beta[%zero] : buffer -> view<[%tokens]x{P * HG}xf32>
  %a_view_g = buffer.view %ssm_a[%zero] : buffer -> view<{HG}xf32>
  %bias_view = buffer.view %dt_bias[%zero] : buffer -> view<{HG}xf32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{VD}xf32>
  %state_view = buffer.view %arena[%reader] : buffer -> view<{NS}xf32>
  %next_view = buffer.view %arena[%writer] : buffer -> view<{NS}xf32>
{cdefs}
  %a_value = view.load %a_view_g[%h] : view<{HG}xf32> -> f32
  %dt_bias_value = view.load %bias_view[%h] : view<{HG}xf32> -> f32
  %qscale_c = scalar.constant {DK ** -0.5!r} : f32
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 {SH} : vector<8xf32>
  %exchange = scalar.constant 16 : i32
  %width = scalar.constant 32 : i32
  %two_i32 = scalar.constant 2 : i32
  %k_dk = index.constant {DK} : index
  %k_dv = index.constant {DV} : index
  %kcol_h0 = index.mul %h, %k_dk : index
  %qcol_h = index.add %kcol_h0, %k0 : index
  %kcol_b = index.constant {QW} : index
  %kcol_h = index.add %kcol_b, %kcol_h0 : index
  %kinv_b = index.constant {HG} : index
  %kinv_h = index.add %kinv_b, %h : index
  %vcol_b = index.constant {QW + KW} : index
  %head_cols = index.mul %h, %k_dv : index
  %vcol_h = index.add %vcol_b, %head_cols : index
  %spart = index.rem %thread, %k8 : index
  %lane_row = index.rem %lane, %k16 : index
  %lane_half = index.div %lane, %k16 : index
  %hi_half = index.cmp ne, %lane_half, %k0 : index
  %sw = index.cmp ult, %wave, %k4 : index
  %stw = index.cmp uge, %wave, %k4 : index
  %st_id0 = index.rem %thread, %k128 : index
  %st_id = index.assume %st_id0 [range(%st_id0, 0, 127)] : index
  %wq = index.rem %wave, %k4 : index
  %wcol = index.mul %wq, %k16 : index
  %dv_local = index.add %wcol, %lane_row : index
  %dv = index.assume %dv_local [range(%dv_local, 0, {DV - 1})] : index
  %ocol = index.add %head_cols, %dv : index
  %srow_dv = index.add %head_cols, %dv : index
  %sidx0 = index.mul %srow_dv, %k_dk : index
  %sidx = index.add %sidx0, %lane_half : index
  %kq_bytes = index.constant {KQ * KHS * 2} : offset
  %kq_buf = buffer.alloca<workgroup> align(16) %kq_bytes : buffer
  %kq_view = buffer.view %kq_buf[%zero] : buffer -> view<{KQ}x{KHS}xf16>
  %kq_tl = encoding.layout.strided [1, {KHS}] : encoding<layout>
  %kq_t = buffer.view %kq_buf[%zero] : buffer -> view<{KHS}x{KQ}xf16, %kq_tl>
  %v_bytes = index.constant {CN * VS * 4} : offset
  %v_buf = buffer.alloca<workgroup> align(16) %v_bytes : buffer
  %v_view = buffer.view %v_buf[%zero] : buffer -> view<{CN}x{VS}xf32>
  %ad_bytes = index.constant {CN * ADS * 4} : offset
  %ad_buf = buffer.alloca<workgroup> align(16) %ad_bytes : buffer
  %ad_view = buffer.view %ad_buf[%zero] : buffer -> view<{CN}x{ADS}xf32>
  %ao_bytes = index.constant {CN * AOS * 2} : offset
  %ao_buf = buffer.alloca<workgroup> align(16) %ao_bytes : buffer
  %ao_view = buffer.view %ao_buf[%zero] : buffer -> view<{CN}x{AOS}xf16>
  %p_bytes = index.constant {CT * PS * 2} : offset
  %p_buf = buffer.alloca<workgroup> align(16) %p_bytes : buffer
  %p_view = buffer.view %p_buf[%zero] : buffer -> view<{CT}x{PS}xf16>
  %t_bytes = index.constant {CN * TS * 2} : offset
  %t_buf = buffer.alloca<workgroup> align(16) %t_bytes : buffer
  %t_view = buffer.view %t_buf[%zero] : buffer -> view<{CN}x{TS}xf16>
  %kdt_bytes = index.constant {DK * KDS * 2} : offset
  %kdt_buf = buffer.alloca<workgroup> align(16) %kdt_bytes : buffer
  %kdt_view = buffer.view %kdt_buf[%zero] : buffer -> view<{DK}x{KDS}xf16>
  %sc_bytes = index.constant 1024 : offset
  %sc_buf = buffer.alloca<workgroup> align(16) %sc_bytes : buffer
  %o1 = index.constant 192 : offset
  %o2 = index.constant 384 : offset
  %o4 = index.constant 640 : offset
  %gc_s = buffer.view %sc_buf[%zero] : buffer -> view<{CN}xf32>
  %eg_s = buffer.view %sc_buf[%o1] : buffer -> view<{CN}xf32>
  %beta_s = buffer.view %sc_buf[%o2] : buffer -> view<{CN}xf32>
  %egq_s = buffer.view %sc_buf[%o4] : buffer -> view<{CT}xf32>
  %o5 = index.constant 704 : offset
  %zero_cell = buffer.view %sc_buf[%o5] : buffer -> view<16xi32>
  %zero16 = vector.splati 0 : vector<16xi32>
  %thread_is0 = index.cmp eq, %thread, %k0 : index
  scf.if %thread_is0 {{
    vector.store %zero16, %zero_cell[%k0] : vector<16xi32>, view<16xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
""" + "\n".join(init) + "\n" + "\n".join(loop) + "\n" + "\n".join(stores) + "\n  }\n  kernel.return\n}\n"


if __name__ == "__main__":
    import json
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kit"))
    import gen_gdn
    import gen_nemochonk
    cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cfg.json")))
    sys.stdout.write(chunk_kernel(gen_nemochonk.geometry(cfg), gen_gdn.gdn_geometry(cfg)))
