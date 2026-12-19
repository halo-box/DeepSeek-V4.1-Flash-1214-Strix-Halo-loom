"""BF16 decode matvecs of the hyper-connection mixers (choice decode.hc.bf16_mv, HC_BF16_MV; hc.weights src keeps BF16 mixer
matrices). The generic BF16 matvec (gen_llm._mv) gives a K = 256 row 8 busy lanes of a 32-lane workgroup (the up matrix, 8192 x
256: 132 GB/s) and a K = 8192 row one 256-lane workgroup (the down matrix, 256 x 8192: 141 GB/s; Strix Halo kernel bench, 4
tokens, weights from DRAM). Here a team of TEAM lanes reads a row in contiguous 16-byte chunks (V = 8 BF16 values per lane):
the up matrix one wave per row (184 GB/s), the down matrix one 1024-lane workgroup per row (190 GB/s).

y[t, row] = sum_k w[row, k] x[t, k]: f32 activations [tokens] x K, BF16 rows of K values, f32 outputs through g_store_row
(same launch shape and arguments as the generic matvec: [n, tokens](n, tokens, accumulate, x, w, y), TG tokens per
workgroup column). Each lane accumulates its chunks per token in order, the team reduces (subgroup reduce, then the waves'
partials in order through LDS): results match the generic kernel to rounding, not bitwise.
"""


def pick(K):
    """(TEAM, V, RW) of a K: the down matrix (K >= 4096) the largest team up to 1024 lanes that tiles K, else one wave."""
    assert K % 256 == 0, f"gen_hc_mvb: K = {K} is not a multiple of 256 (32 lanes x 8 values)"
    team = 32
    if K >= 4096:   # the largest power-of-two team up to 1024 lanes whose chunks tile K
        while team < 1024 and K % (2 * team * 8) == 0:
            team *= 2
    return team, 8, 1


def name(K, TG):
    return f"g_mvb_bf16_k{K}" + (f"_t{TG}" if TG > 1 else "")


def kernel(K, TG, TEAM=None, V=8, RW=1, LANES=256):
    if TEAM is None:
        TEAM, V, RW = pick(K)
    LANES = max(LANES, TEAM)
    assert TEAM in (32, 64, 128, 256, 512, 1024) and K % (TEAM * V) == 0 and LANES % TEAM == 0
    teams = LANES // TEAM
    chunks = K // (TEAM * V)
    rows_wg = teams * RW
    nm = name(K, TG)
    L = [f"""kernel.def export("{nm}") @{nm}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {LANES} : index
  %rpw = index.constant {rows_wg} : index
  %tg = index.constant {TG} : index
  %tg_less = index.constant {TG - 1} : index
  %row_groups = index.div %n, %rpw : index
  %tg_pad = index.add %tokens, %tg_less : index
  %token_groups = index.div %tg_pad, %tg : index
  kernel.launch.config workgroups(%token_groups, %row_groups, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %accumulate: i32, %x: buffer, %w: buffer, %y: buffer) {{
  %n = index.assume %n_arg [range(%n_arg, {rows_wg}, 262144), multiple_of(%n_arg, {rows_wg})] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %group_id = kernel.workgroup.id<y> : index
  %tgroup_id = kernel.workgroup.id<x> : index
  %workitem_id = kernel.workitem.id<x> : index
  %workitem = index.assume %workitem_id [range(%workitem_id, 0, {LANES - 1})] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %zero_f = scalar.constant 0.0 : f32
  %cteam = index.constant {TEAM} : index
  %team_v = index.div %workitem, %cteam : index
  %team = index.assume %team_v [range(%team_v, 0, {teams - 1})] : index
  %tl_v = index.rem %workitem, %cteam : index
  %tl = index.assume %tl_v [range(%tl_v, 0, {TEAM - 1})] : index
  %crw = index.constant {rows_wg} : index
  %cr = index.constant {RW} : index
  %wg_row0 = index.mul %group_id, %crw : index
  %team_r = index.mul %team, %cr : index
  %rowb = index.add %wg_row0, %team_r : index
  %rows_per = index.constant {rows_wg} : index
  %row_base = index.add %wg_row0, %c0 : index
  %tgb = index.constant {TG} : index
  %token0 = index.mul %tgroup_id, %tgb : index
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{K // V}x{V}xf32>
  %row_bytes = index.constant {K * 2} : offset
  %vb = index.constant {V * 2} : offset
  %zv = vector.splatf 0.0 : vector<{V}xf32>
"""]
    for j in range(TG):
        L.append(f"  %cj{j} = index.constant {j} : index\n  %tok{j} = index.add %token0, %cj{j} : index\n"
                 f"  %live{j} = index.cmp ult, %tok{j}, %tokens : index\n")
    for r in range(RW):
        L.append(f"  %cr{r} = index.constant {r} : index\n  %row{r}_v = index.add %rowb, %cr{r} : index\n"
                 f"  %row{r} = index.assume %row{r}_v [lt(%row{r}_v, %n)] : index\n"
                 f"  %ro{r} = index.scale %row{r}, %row_bytes : index, offset -> offset\n")
    acc = {(r, j): "%zero_f" for r in range(RW) for j in range(TG)}
    for c in range(chunks):
        L.append(f"  %gv{c} = index.constant {c * TEAM} : index\n  %gr{c} = index.add %gv{c}, %tl : index\n"
                 f"  %gi{c} = index.assume %gr{c} [range(%gr{c}, 0, {K // V - 1})] : index\n"
                 f"  %wo{c} = index.scale %gi{c}, %vb : index, offset -> offset\n")
        for r in range(RW):
            L.append(f"  %wa{r}_{c} = index.add %ro{r}, %wo{c} : offset\n"
                     f"  %wvw{r}_{c} = buffer.view %w[%wa{r}_{c}] : buffer -> view<{V}xbf16>\n"
                     f"  %wr{r}_{c} = vector.load %wvw{r}_{c}[0] : view<{V}xbf16> -> vector<{V}xbf16>\n"
                     f"  %wf{r}_{c} = vector.extf %wr{r}_{c} : vector<{V}xbf16> to vector<{V}xf32>\n")
        for j in range(TG):
            L.append(f"""  %x{j}_{c} = scf.if %live{j} -> (vector<{V}xf32>) {{
    %tk = index.assume %tok{j} [lt(%tok{j}, %tokens)] : index
    %v = vector.load %x_view[%tk, %gi{c}, %c0] : view<[%tokens]x{K // V}x{V}xf32> -> vector<{V}xf32>
    scf.yield %v : vector<{V}xf32>
  }} else {{
    scf.yield %zv : vector<{V}xf32>
  }}
""")
            for r in range(RW):
                L.append(f"  %a{r}_{j}_{c} = vector.dotf<reassoc|contract> %wf{r}_{c}, %x{j}_{c}, {acc[r, j]} : vector<{V}xf32>, vector<{V}xf32>, f32\n")
                acc[r, j] = f"%a{r}_{j}_{c}"
    for r in range(RW):
        for j in range(TG):
            L.append(f"  %s{r}_{j} = kernel.subgroup.reduce<addf> {acc[r, j]} : f32\n")
    if TEAM == 32:
        L.append(f"  %first = index.cmp eq, %tl, %c0 : index\n  scf.if %first {{\n")
        for r in range(RW):
            for j in range(TG):
                L.append(f"    scf.if %live{j} {{\n      func.call @g_store_row(%y, %tokens, %n, %tok{j}, %row{r}, %s{r}_{j}, %accumulate) : (buffer, index, index, index, index, f32, i32)\n    }}\n")
    else:   # waves of a team: lane 0 of each wave -> LDS [team][wave][r][j]; lanes 0 .. RW*TG-1 of the team's first wave sum
        WPT = TEAM // 32
        nb = teams * WPT * RW * TG * 4
        L.append(f"  %pb = index.constant {nb} : offset\n  %parts = buffer.alloca<workgroup> align(16) %pb : buffer\n"
                 f"  %pv = buffer.view %parts[%zero] : buffer -> view<{teams}x{WPT}x{RW}x{TG}xf32>\n"
                 f"  %c32 = index.constant 32 : index\n  %wl_v = index.rem %tl, %c32 : index\n"
                 f"  %wl = index.assume %wl_v [range(%wl_v, 0, 31)] : index\n  %wv_v = index.div %tl, %c32 : index\n"
                 f"  %wv = index.assume %wv_v [range(%wv_v, 0, {WPT - 1})] : index\n"
                 f"  %l0 = index.cmp eq, %wl, %c0 : index\n  scf.if %l0 {{\n")
        for r in range(RW):
            for j in range(TG):
                L.append(f"    view.store %s{r}_{j}, %pv[%team, %wv, {r}, {j}] : f32, view<{teams}x{WPT}x{RW}x{TG}xf32>\n")
        L.append("  }\n  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n")
        L.append(f"  %nout = index.constant {RW * TG} : index\n  %dl = index.cmp ult, %tl, %nout : index\n  scf.if %dl {{\n"
                 f"    %oi = index.assume %tl [range(%tl, 0, {RW * TG - 1})] : index\n"
                 f"    %ctg = index.constant {TG} : index\n    %orr = index.div %oi, %ctg : index\n"
                 f"    %orb = index.assume %orr [range(%orr, 0, {RW - 1})] : index\n    %ojj = index.rem %oi, %ctg : index\n"
                 f"    %ojb = index.assume %ojj [range(%ojj, 0, {TG - 1})] : index\n")
        acc = "%zero_f"
        for wv in range(WPT):
            L.append(f"    %q{wv} = view.load %pv[%team, {wv}, %orb, %ojb] : view<{teams}x{WPT}x{RW}x{TG}xf32> -> f32\n"
                     f"    %u{wv} = scalar.addf {acc}, %q{wv} : f32\n")
            acc = f"%u{wv}"
        L.append(f"    %otok = index.add %token0, %ojb : index\n    %olive = index.cmp ult, %otok, %tokens : index\n"
                 f"    %orow = index.add %rowb, %orb : index\n    scf.if %olive {{\n"
                 f"      func.call @g_store_row(%y, %tokens, %n, %otok, %orow, {acc}, %accumulate) : (buffer, index, index, index, index, f32, i32)\n    }}\n")
    L.append("  }\n  kernel.return\n}\n")
    return "".join(L)
