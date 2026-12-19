"""DSpark drafter kernels (DeepSeek-V4.1 mtp.0 .. mtp.2; reference ds4/dspark_ref.py).

ds4_dsp_router(t)(h [t][H] f32, w f16 [128][H], b f32 [128], idx [t][KU] i32, wts [t][KU] f32)
    one workgroup per row: sqrt(softplus(h . w_e)) for the 128 experts, lane 0 picks the top 3 of score + bias (ties: lower
    index), weights score / sum * 1.5; slots 3 .. KU - 1 get -1 / 0 (the decode MoE kernels skip them).
"""
from gen_ds4k import H, KU, ROUTE_SCALE, _dot, _wave_sum

NE, K = 128, 3


def _pick(j):
    """Lane 0: the largest score + bias among rows not yet taken (ties: lower index) -> %bi{j}, %sc{j}."""
    if j:
        tk = " ".join(f"%tk{j}_{p} = index.cmp eq, %e, %bib{p} : index" for p in range(j))
        cur, ors = f"%tk{j}_0", []
        for p in range(1, j):
            ors.append(f"%to{j}_{p} = scalar.ori {cur}, %tk{j}_{p} : i1")
            cur = f"%to{j}_{p}"
        ok = f"        {tk} {' '.join(ors)}\n        %ok{j} = scalar.xori {cur}, %true1 : i1\n"
    else:
        ok = f"        %ok{j} = index.cmp eq, %c0, %c0 : index\n"
    return f"""    %bm{j}, %bi{j} = scf.for %e = [%c0 to %cne step %c1](%m = %ninf, %bi = %c0 : f32, index) -> (f32, index) {{
        %eb = index.assume %e [range(%e, 0, {NE - 1})] : index
        %s = view.load %sv[%eb] : view<{NE}xf32> -> f32 %bb = view.load %bv[%eb] : view<{NE}xf32> -> f32
        %sb = scalar.addf %s, %bb : f32
{ok}        %gt = scalar.cmpf ogt, %sb, %m : f32 %better = scalar.andi %gt, %ok{j} : i1
        %nm = scf.select %better, %sb, %m : f32 %nb = scf.select %better, %e, %bi : index
        scf.yield %nm, %nb : f32, index
    }}
    %bib{j} = index.assume %bi{j} [range(%bi{j}, 0, {NE - 1})] : index
    %sc{j} = view.load %sv[%bib{j}] : view<{NE}xf32> -> f32
"""


def router():
    per = H // 32
    sums, cur = [], "%sc0"
    for j in range(1, K):
        sums.append(f"    %sum{j} = scalar.addf {cur}, %sc{j} : f32")
        cur = f"%sum{j}"
    stores = []
    for j in range(KU):
        stores.append(f"    %cs{j} = index.constant {j} : index")
        if j < K:
            stores.append(f"""    %q{j} = scalar.divf %sc{j}, %den : f32 %w{j} = scalar.mulf %q{j}, %rsc : f32 %e{j}i = index.cast %bib{j} : index to i32
    view.store %e{j}i, %iv[%tok, %cs{j}] : i32, view<[%t]x{KU}xi32>
    view.store %w{j}, %wtv[%tok, %cs{j}] : f32, view<[%t]x{KU}xf32>""")
        else:
            stores.append(f"""    view.store %im1, %iv[%tok, %cs{j}] : i32, view<[%t]x{KU}xi32>
    view.store %zf, %wtv[%tok, %cs{j}] : f32, view<[%t]x{KU}xf32>""")
    ws = _wave_sum("%dd", "rs").replace("\n  %", "\n    %")
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_router") @ds4_dsp_router(%t: index) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%h_arg: buffer, %w_arg: buffer, %b_arg: buffer, %idx_arg: buffer, %wts_arg: buffer, %t_arg: index) {{
  %h, %w, %b, %idx, %wts = buffer.assume.noalias %h_arg, %w_arg, %b_arg, %idx_arg, %wts_arg : buffer, buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c8 = index.constant 8 : index %o0 = index.constant 0 : offset
  %cne = index.constant {NE} : index %crows = index.constant {NE // 8} : index %zf = scalar.constant 0.0 : f32
  %i0 = scalar.constant 0 : i32 %im1 = scalar.constant -1 : i32 %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32
  %i4 = scalar.constant 4 : i32 %i8 = scalar.constant 8 : i32 %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32
  %f1 = scalar.constant 1.0 : f32 %f20 = scalar.constant 20.0 : f32 %ninf = scalar.constant -3.0e38 : f32
  %rsc = scalar.constant {ROUTE_SCALE!r} : f32 %eps = scalar.constant 1.0e-20 : f32
  %true1 = index.cmp eq, %c0, %c0 : index
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, 7)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %ol = index.constant {NE * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %sv = buffer.view %lds[%o0] : buffer -> view<{NE}xf32>
  %hv = buffer.view %h[%o0] : buffer -> view<[%t]x32x{per}xf32>
  %xx = vector.load %hv[%tok, %lane, %c0] : view<[%t]x32x{per}xf32> -> vector<{per}xf32>
  %wv = buffer.view %w[%o0] : buffer -> view<{NE}x32x{per}xf16>
  scf.for %rr = [%c0 to %crows step %c1] {{
    %row_r = index.madd %rr, %c8, %wave : index %row = index.assume %row_r [range(%row_r, 0, {NE - 1})] : index
    %wr16 = vector.load %wv[%row, %lane, %c0] : view<{NE}x32x{per}xf16> -> vector<{per}xf16>
    %wr = vector.extf %wr16 : vector<{per}xf16> to vector<{per}xf32>
{_dot("%wr", "%xx", per, "dd", "    ")}  {ws}    %big = scalar.cmpf ogt, %rs, %f20 : f32
    %ex = scalar.expf<afn> %rs : f32 %ex1 = scalar.addf %ex, %f1 : f32 %sp0 = scalar.logf<afn> %ex1 : f32
    %sp = scf.select %big, %rs, %sp0 : f32
    %sq = scalar.sqrtf %sp : f32
    %l0 = index.cmp eq, %lane, %c0 : index
    scf.if %l0 {{
      view.store %sq, %sv[%row] : f32, view<{NE}xf32>
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %li_r = kernel.workitem.id<x> : index
  %first = index.cmp eq, %li_r, %c0 : index
  scf.if %first {{
    %bv = buffer.view %b[%o0] : buffer -> view<{NE}xf32>
{"".join(_pick(j) for j in range(K))}{chr(10).join(sums)}
    %den = scalar.addf {cur}, %eps : f32
    %iv = buffer.view %idx[%o0] : buffer -> view<[%t]x{KU}xi32>
    %wtv = buffer.view %wts[%o0] : buffer -> view<[%t]x{KU}xf32>
{chr(10).join(stores)}
  }}
  kernel.return
}}
"""


def library():
    return router()


V, RANK, BLOCK = 129280, 256, 5
MROWS = 512                     # vocabulary rows per workgroup (2 per thread)
NBLK = -(-V // MROWS)


def markov():
    """ds4_dsp_markov(spans)(logits [t][V] f32 (row 5 s + step), m1 bf16 [V][256], m2 f16 [V][256], toks i32 [spans][8]
    (toks[s][0] = anchor, [s][1 + i] = draft i), part f32 [spans][NBLK][2], step): workgroup (blk, s) scores its 512 rows
    logits[5 s + step][v] + m2[v] . m1[toks[s][step]] and writes its (max, lowest argmax as f32 bits)."""
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_markov") @ds4_dsp_markov(%spans: index) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index %cnb = index.constant {NBLK} : index
  kernel.launch.config workgroups(%cnb, %spans, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%lg_arg: buffer, %m1_arg: buffer, %m2_arg: buffer, %toks_arg: buffer, %part_arg: buffer, %spans_arg: index, %step_arg: index) {{
  %lg, %m1, %m2, %toks, %part = buffer.assume.noalias %lg_arg, %m1_arg, %m2_arg, %toks_arg, %part_arg : buffer, buffer, buffer, buffer, buffer
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 1024)] : index
  %step = index.assume %step_arg [range(%step_arg, 0, {BLOCK - 1})] : index
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index %c5 = index.constant {BLOCK} : index
  %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32 %ninf = scalar.constant -3.0e38 : f32
  %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32 %i4 = scalar.constant 4 : i32 %i8 = scalar.constant 8 : i32
  %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32 %bigi = scalar.constant 2147483647 : i32
  %blk_r = kernel.workgroup.id<x> : index %blk = index.assume %blk_r [range(%blk_r, 0, {NBLK - 1})] : index
  %sp_r = kernel.workgroup.id<y> : index %sp = index.assume %sp_r [lt(%sp_r, %spans)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, 7)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %tv = buffer.view %toks[%o0] : buffer -> view<[%spans]x8xi32>
  %prev32 = view.load %tv[%sp, %step] : view<[%spans]x8xi32> -> i32
  %prevc = scalar.maxsi %prev32, %bigi : i32
  %prevr = index.cast %prev32 : i32 to index %prev = index.assume %prevr [range(%prevr, 0, {V - 1})] : index
  %m1v = buffer.view %m1[%o0] : buffer -> view<{V}x{RANK}xbf16>
  %e16 = vector.load %m1v[%prev, %c0] : view<{V}x{RANK}xbf16> -> vector<{RANK}xbf16>
  %ev = vector.extf %e16 : vector<{RANK}xbf16> to vector<{RANK}xf32>
  %row5 = index.madd %sp, %c5, %step : index
  %nrow = index.mul %spans, %c5 : index
  %lgr = index.assume %row5 [lt(%row5, %nrow)] : index
  %lgv = buffer.view %lg[%o0] : buffer -> view<[%nrow]x{V}xf32>
  %m2v = buffer.view %m2[%o0] : buffer -> view<{V}x{RANK}xf16>
  %bm, %bi = scf.for %q = [%c0 to %c2 step %c1](%m = %ninf, %ib = %bigi : f32, i32) -> (f32, i32) {{
    %vrow_a = index.madd %blk, %c2, %q : index
    %c256r = index.constant 256 : index
    %vrow_b = index.mul %vrow_a, %c256r : index
    %v_r = index.add %vrow_b, %li : index
    %inv = index.cmp ult, %v_r, %cV : index
    %res_m, %res_i = scf.if %inv -> (f32, i32) {{
      %v = index.assume %v_r [range(%v_r, 0, {V - 1})] : index
      %r16 = vector.load %m2v[%v, %c0] : view<{V}x{RANK}xf16> -> vector<{RANK}xf16>
      %rf = vector.extf %r16 : vector<{RANK}xf16> to vector<{RANK}xf32>
{_dot("%rf", "%ev", RANK, "bd", "      ")}      %l = view.load %lgv[%lgr, %v] : view<[%nrow]x{V}xf32> -> f32
      %sc = scalar.addf %l, %bd : f32
      %vi = index.cast %v : index to i32
      %gt = scalar.cmpf ogt, %sc, %m : f32
      %nm = scf.select %gt, %sc, %m : f32 %ni = scf.select %gt, %vi, %ib : i32
      scf.yield %nm, %ni : f32, i32
    }} else {{
      scf.yield %m, %ib : f32, i32
    }}
    scf.yield %res_m, %res_i : f32, i32
  }}
{_argmax_wave("%bm", "%bi", "w")}  %ol = index.constant 64 : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %lm = buffer.view %lds[%o0] : buffer -> view<8xf32>
  %o32 = index.constant 32 : offset
  %lx = buffer.view %lds[%o32] : buffer -> view<8xi32>
  %l0 = index.cmp eq, %lane, %c0 : index
  scf.if %l0 {{
    view.store %w_m, %lm[%wave] : f32, view<8xf32>
    view.store %w_i, %lx[%wave] : i32, view<8xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %first = index.cmp eq, %li, %c0 : index
  scf.if %first {{
    %c8 = index.constant 8 : index
    %fm, %fi = scf.for %wv = [%c0 to %c8 step %c1](%m = %ninf, %ib = %bigi : f32, i32) -> (f32, i32) {{
      %wm = view.load %lm[%wv] : view<8xf32> -> f32 %wi = view.load %lx[%wv] : view<8xi32> -> i32
{_better("%wm", "%wi", "%m", "%ib", "u", "      ")}      scf.yield %u_m, %u_i : f32, i32
    }}
    %pv = buffer.view %part[%o0] : buffer -> view<[%spans]x{NBLK}x2xf32>
    %fib = scalar.bitcast %fi : i32 to f32
    view.store %fm, %pv[%sp, %blk, %c0] : f32, view<[%spans]x{NBLK}x2xf32>
    view.store %fib, %pv[%sp, %blk, %c1] : f32, view<[%spans]x{NBLK}x2xf32>
  }}
  kernel.return
}}
""".replace("  %prevc = scalar.maxsi %prev32, %bigi : i32\n", "").replace("%lgr = index.assume", f"%cV = index.constant {V} : index %lgr = index.assume")


def _better(cm, ci, m, i, out, ind):
    """(%{out}_m, %{out}_i) = the larger of (cm, ci) and (m, i); equal values keep the lower index."""
    return f"""{ind}%{out}_gt = scalar.cmpf ogt, {cm}, {m} : f32 %{out}_eq = scalar.cmpf oeq, {cm}, {m} : f32
{ind}%{out}_lt = scalar.cmpi slt, {ci}, {i} : i32 %{out}_el = scalar.andi %{out}_eq, %{out}_lt : i1 %{out}_tk = scalar.ori %{out}_gt, %{out}_el : i1
{ind}%{out}_m = scf.select %{out}_tk, {cm}, {m} : f32 %{out}_i = scf.select %{out}_tk, {ci}, {i} : i32
"""


def _argmax_wave(m, i, out):
    s, cm, ci = "", m, i
    for k in (1, 2, 4, 8, 16):
        s += f"""  %{out}{k}_om, %{out}{k}_u = kernel.subgroup.shuffle<xor> {cm}, %i{k}, %i32w : f32, i32, i32
  %{out}{k}_oi, %{out}{k}_v = kernel.subgroup.shuffle<xor> {ci}, %i{k}, %i32w : i32, i32, i32
{_better(f"%{out}{k}_om", f"%{out}{k}_oi", cm, ci, f"{out}{k}r", "  ")}"""
        cm, ci = f"%{out}{k}r_m", f"%{out}{k}r_i"
    return s + f"  %{out}_m = scalar.addf {cm}, %zf : f32 %{out}_i = scalar.addi {ci}, %i0x : i32\n"


def pick():
    """ds4_dsp_pick(spans)(part [spans][NBLK][2], toks [spans][8], step): toks[s][step + 1] = argmax over the blocks."""
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_pick") @ds4_dsp_pick(%spans: index) {{
  %c1 = index.constant 1 : index %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%part_arg: buffer, %toks_arg: buffer, %spans_arg: index, %step_arg: index) {{
  %part, %toks = buffer.assume.noalias %part_arg, %toks_arg : buffer, buffer
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 1024)] : index
  %step = index.assume %step_arg [range(%step_arg, 0, {BLOCK - 1})] : index
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c32 = index.constant 32 : index %cnb = index.constant {NBLK} : index
  %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32 %ninf = scalar.constant -3.0e38 : f32 %i0x = scalar.constant 0 : i32
  %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32 %i4 = scalar.constant 4 : i32 %i8 = scalar.constant 8 : i32
  %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32 %bigi = scalar.constant 2147483647 : i32
  %sp_r = kernel.workgroup.id<x> : index %sp = index.assume %sp_r [lt(%sp_r, %spans)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %pv = buffer.view %part[%o0] : buffer -> view<[%spans]x{NBLK}x2xf32>
  %bm, %bi = scf.for %q = [%lane to %cnb step %c32](%m = %ninf, %ib = %bigi : f32, i32) -> (f32, i32) {{
    %qb = index.assume %q [range(%q, 0, {NBLK - 1})] : index
    %pm = view.load %pv[%sp, %qb, %c0] : view<[%spans]x{NBLK}x2xf32> -> f32
    %pf = view.load %pv[%sp, %qb, %c1] : view<[%spans]x{NBLK}x2xf32> -> f32
    %pi = scalar.bitcast %pf : f32 to i32
{_better("%pm", "%pi", "%m", "%ib", "c", "    ")}    scf.yield %c_m, %c_i : f32, i32
  }}
{_argmax_wave("%bm", "%bi", "w")}  %l0 = index.cmp eq, %lane, %c0 : index
  scf.if %l0 {{
    %tv = buffer.view %toks[%o0] : buffer -> view<[%spans]x8xi32>
    %nx = index.add %step, %c1 : index
    view.store %w_i, %tv[%sp, %nx] : i32, view<[%spans]x8xi32>
  }}
  kernel.return
}}
"""


def library():
    return router() + markov().replace("%i32w = scalar.constant 32 : i32 %bigi", "%i32w = scalar.constant 32 : i32 %i0x = scalar.constant 0 : i32 %bigi") + pick()
