"""Prefill form (epochs of 64+ tokens) of ds4_idx_select_r{ratio}: same arguments and result (the exact top-512 of
s_j = sum_h relu(q_h . k_j) w_h, ties: lowest j first, ascending, -1 padded).

  ds4_idx_select_mm_r{ratio}

Scores: wave w of the token's workgroup takes key blocks w, w + 8, ... of 16 keys; C = Q K^T over the 32 heads by WMMA, the
keys read straight into registers (the page of the block after next is looked up one step ahead, the next block's keys are
loaded during the current one), q split as f16 hi + lo so the products keep 22 bits of it. Selection: 8-bit radix passes as in
gen_ds4attn.idx_select, the digit search and the ascending output as workgroup prefix scans.

Packed KV (gen_ds4kv.py) splits it in launches over strips of rows, so the scores need no more than one strip of scratch, and
quantizes the queries as the official indexer does (FP4, one E8M0 scale per 32 values):
  ds4_idx_score_r{ratio}[rows, parts]      order-preserving score keys of rows first .. first + rows - 1 -> scr[row][j]
  ds4_idx_cand[rows]                       (candidate source, layer 20) the 2048 best blocks of 8 entries, the newest block always in
  ds4_idx_pick_r{ratio}[rows]              the exact top-512, as above
  ds4_idx_score_r1_c / ds4_idx_pick_r1_c   layers 24 .. 36: the same over the entries of the row's candidate blocks only
Rows with at most 512 visible entries select all of them without scores; up to 16,384 the candidates are every entry.
"""
import gen_ds4kv as kv
from gen_ds4attn import PACKED, _head
from gen_ds4attn_pf2 import _both, V8, VH

QS = 136


def idx_select_mm(ratio):
    args = [(n, "buffer") for n in ("qi", "wts", "info", "origins", "arena", "sel", "scr")] + \
        [(n, "index") for n in ("t", "plane", "byteoff", "blocks", "pool", "nmax")]

    def page(n, b, ind):
        """%{n}: physical page (i32) of the lane's key in block b."""
        return f"""{ind}%{n}j0 = index.madd {b}, %c16, %lane16 : index %{n}j1 = index.min %{n}j0, %nlast : index
{ind}%{n}j = index.assume %{n}j1 [range(%{n}j1, 0, 262143)] : index
{ind}%{n}cp = index.madd %{n}j, %cr, %crm1 : index %{n}pg = index.div %{n}cp, %c16 : index
{ind}%{n}pa = index.assume %{n}pg [range(%{n}pg, 0, %blast), lt(%{n}pg, %blocks)] : index
{ind}%{n} = view.load %map[%{n}pa] : view<[%blocks]xi32> -> i32
"""

    def keys(n, b, ph, ind):
        """%{n}0 .. 7: the lane's half (8 of 16) of each 16-dim chunk of its key in block b, physical page ph."""
        return f"""{ind}%{n}j0 = index.madd {b}, %c16, %lane16 : index %{n}j1 = index.min %{n}j0, %nlast : index
{ind}%{n}j = index.assume %{n}j1 [range(%{n}j1, 0, 262143)] : index
{ind}%{n}cp = index.madd %{n}j, %cr, %crm1 : index %{n}in = index.rem %{n}cp, %c16 : index
{ind}%{n}pb = scalar.assume {ph} [range({ph}, 0, 134217727)] : i32 %{n}pi = index.cast %{n}pb : i32 to index
{ind}%{n}sl = index.madd %{n}pi, %c16, %{n}in : index %{n}ps = index.madd %plane, %pool, %{n}sl : index
{ind}%{n}b0 = index.scale %{n}ps, %posb : index, offset -> offset %{n}b1 = index.add %{n}b0, %bo : offset %{n}b2 = index.add %{n}b1, %halfb : offset
{ind}%{n}v = buffer.view %arena[%{n}b2] : buffer -> view<128xf16>
""" + "".join(f"{ind}%{n}{c} = vector.load %{n}v[%cd{c}] : view<128xf16> -> vector<8xf16>\n" for c in range(8))

    body, acc = [], ["%init", "%init"]
    for c in range(8):
        body.append(_both(f"kc{c}", f"kf{c}", "      ") + f"      %kr{c} = vector.fragment<rhs> %kf{c} shape [%c16, %c16] : {VH}\n")
        for g in range(2):
            for p in ("lo", "hi"):
                q = f"{p}{g}{c}"
                body.append(f"      %qy{q} = vector.load %q{p}{g}[%cd{c}] : view<128xf16> -> vector<8xf16>\n" + _both(f"qy{q}", f"qf{q}", "      ")
                            + f"      %ql{q} = vector.fragment<lhs> %qf{q} shape [%c16, %c16] : {VH}\n"
                            f"      %m{q} = vector.mma %ql{q}, %kr{c}, {acc[g]} : {VH}, {VH}, {V8}\n")
                acc[g] = f"%m{q}"
    ktys = ", ".join(["vector<8xf16>"] * 8 + ["i32"])
    return _head(f"ds4_idx_select_mm_r{ratio}", args) + f"""  %sv = buffer.view %sel[%o0] : buffer -> view<[%t]x512xi32>
  %cr = index.constant {ratio} : index %crm1 = index.constant {ratio - 1} : index
  %c512 = index.constant 512 : index %c256 = index.constant 256 : index %c255 = index.constant 255 : index %im1 = scalar.constant -1 : i32
  %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
  %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
  %p1 = index.add %pos, %c1 : index %nv_r = index.div %p1, %cr : index
  %nv = index.min %nv_r, %nmax : index
  %few = index.cmp ule, %nv, %c512 : index
  scf.if %few {{
    scf.for %j = [%li to %c512 step %c256] {{
      %vis = index.cmp ult, %j, %nv : index %j32 = index.cast %j : index to i32
      %v = scf.select %vis, %j32, %im1 : i32
      view.store %v, %sv[%tok, %j] : i32, view<[%t]x512xi32>
    }}
  }} else {{
    %lane16 = index.rem %lane, %c16 : index %lhalf = index.div %lane, %c16 : index %half8 = index.mul %lhalf, %c8 : index
    %two = index.constant 2 : offset %halfb = index.scale %half8, %two : index, offset -> offset
    %qbytes = index.constant {2 * 32 * QS * 2} : offset %qst = buffer.alloca<workgroup> align(16) %qbytes : buffer
    %oql = index.constant {32 * QS * 2} : offset
    %qhv = buffer.view %qst[%o0] : buffer -> view<32x{QS}xf16> %qlv = buffer.view %qst[%oql] : buffer -> view<32x{QS}xf16>
    %hbytes = index.constant 1088 : offset %hst = buffer.alloca<workgroup> align(16) %hbytes : buffer
    %hist = buffer.view %hst[%o0] : buffer -> view<256xi32> %osh = index.constant 1024 : offset %shv = buffer.view %hst[%osh] : buffer -> view<16xi32>
    %qv = buffer.view %qi[%o0] : buffer -> view<[%t]x32x128xf32>
    %qrow = index.div %li, %c8 : index %qs8 = index.rem %li, %c8 : index %qcol = index.mul %qs8, %c16 : index
    %qe = vector.load %qv[%tok, %qrow, %qcol] : view<[%t]x32x128xf32> -> vector<16xf32>
    %qeh = vector.fptrunc %qe : vector<16xf32> to {VH} %qehf = vector.extf %qeh : {VH} to vector<16xf32>
    %qer = vector.subf %qe, %qehf : vector<16xf32> %qel = vector.fptrunc %qer : vector<16xf32> to {VH}
    vector.store %qeh, %qhv[%qrow, %qcol] : {VH}, view<32x{QS}xf16>
    vector.store %qel, %qlv[%qrow, %qcol] : {VH}, view<32x{QS}xf16>
    %wv = buffer.view %wts[%o0] : buffer -> view<[%t]x2x8x2xf32>
{"".join(f"    %ce{e} = index.constant {e} : index{chr(10)}" for e in range(8))}{"".join(f"    %we{g}{e} = view.load %wv[%tok, %ce{g}, %ce{e}, %lhalf] : view<[%t]x2x8x2xf32> -> f32{chr(10)}" for g in range(2) for e in range(8))}{"".join(f"    %wf{g} = vector.from_elements {', '.join(f'%we{g}{e}' for e in range(8))} : {V8}{chr(10)}" for g in range(2))}    %cqs = index.constant {QS} : index
{"".join(f"    %qrc{g} = index.constant {16 * g} : index %qr{g} = index.add %lane16, %qrc{g} : index %qo{g} = index.madd %qr{g}, %cqs, %half8 : index %qob{g} = index.scale %qo{g}, %two : index, offset -> offset{chr(10)}"
         f"    %qlob{g} = index.add %qob{g}, %oql : offset %qhi{g} = buffer.view %qst[%qob{g}] : buffer -> view<128xf16> %qlo{g} = buffer.view %qst[%qlob{g}] : buffer -> view<128xf16>{chr(10)}" for g in range(2))}{"".join(f"    %cd{c} = index.constant {16 * c} : index{chr(10)}" for c in range(8))}    %scv = buffer.view %scr[%o0] : buffer -> view<[%t]x[%nmax]xi32>
    %bo_b = index.assume %byteoff [range(%byteoff, 0, 1023)] : index %bo = index.cast %bo_b : index to offset
    %posb = index.constant 1024 : offset %recb = index.constant 40 : offset
    %reco = index.scale %row, %recb : index, offset -> offset %rec = buffer.view %origins[%reco] : buffer -> view<5xi64>
    %map64 = view.load %rec[%c4] : view<5xi64> -> i64 %mapb = scalar.assume %map64 [range(%map64, 0, 9223372036854775807)] : i64
    %mapo = index.cast %mapb : i64 to offset %map = buffer.view %origins[%mapo] : buffer -> view<[%blocks]xi32>
    %blast = index.sub %blocks, %c1 : index %nlast = index.sub %nv, %c1 : index
    %c15 = index.constant 15 : index %nvp = index.add %nv, %c15 : index %nblk = index.div %nvp, %c16 : index
    %zero8 = vector.splatf 0.0 : {V8} %init = vector.fragment<init> %zero8 shape [%c16, %c16] : {V8}
    %wb1 = index.add %wave, %c8 : index
{page("p0", "%wave", "    ")}{page("p1", "%wb1", "    ")}{keys("k0", "%wave", "%p0", "    ")}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    {", ".join(f"%ku{c}" for c in range(8))}, %pu = scf.for %b = [%wave to %nblk step %c8]({", ".join(f"%kc{c} = %k0{c}" for c in range(8))}, %pn = %p1 : {ktys}) -> ({ktys}) {{
      %b1 = index.add %b, %c8 : index %b2 = index.add %b1, %c8 : index
{keys("kn", "%b1", "%pn", "      ")}{page("pm", "%b2", "      ")}{"".join(body)}      %r0 = vector.maxnumf {acc[0]}, %zero8 : {V8} %r1 = vector.maxnumf {acc[1]}, %zero8 : {V8}
      %d0 = vector.dotf<reassoc|contract> %r0, %wf0, %zf : {V8}, {V8}, f32 %d1 = vector.dotf<reassoc|contract> %r1, %wf1, %d0 : {V8}, {V8}, f32
      %dp, %dpu = kernel.subgroup.shuffle<xor> %d1, %i16, %i32w : f32, i32, i32 %sc = scalar.addf %d1, %dp : f32
      %bits = scalar.bitcast %sc : f32 to i32 %negb = scalar.cmpi slt, %bits, %i0 : i32 %flipn = scalar.xori %bits, %im1 : i32
      %sgn = scalar.constant -2147483648 : i32 %flipp = scalar.xori %bits, %sgn : i32 %key = scf.select %negb, %flipn, %flipp : i32
      %jr = index.madd %b, %c16, %lane16 : index %jin = index.cmp ult, %jr, %nv : index %low = index.cmp ult, %lane, %c16 : index
      %put = scalar.andi %jin, %low : i1
      scf.if %put {{
        %jb = index.assume %jr [range(%jr, 0, 1048575), lt(%jr, %nmax)] : index
        view.store %key, %scv[%tok, %jb] : i32, view<[%t]x[%nmax]xi32>
      }}
      scf.yield {", ".join(f"%kn{c}" for c in range(8))}, %pm : {ktys}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %i255 = scalar.constant 255 : i32 %i24 = scalar.constant 24 : i32 %need0 = scalar.constant 512 : i32
    %pref_f, %need_f = scf.for %pass = [%c0 to %c4 step %c1](%pref = %i0, %need = %need0 : i32, i32) -> (i32, i32) {{
      view.store %i0, %hist[%li] : i32, view<256xi32>
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %p32 = index.cast %pass : index to i32
      %sh8 = scalar.muli %p32, %i8 : i32 %shift = scalar.subi %i24, %sh8 : i32 %hs = scalar.addi %shift, %i8 : i32
      %pref_bits = scalar.shrui %pref, %hs : i32 %top0 = index.cmp eq, %pass, %c0 : index
      scf.for %j = [%li to %nv step %c256] {{
        %jb = index.assume %j [range(%j, 0, 1048575), lt(%j, %nmax)] : index
        %k = view.load %scv[%tok, %jb] : view<[%t]x[%nmax]xi32> -> i32
        %hi_bits = scalar.shrui %k, %hs : i32 %match_r = scalar.cmpi eq, %hi_bits, %pref_bits : i32
        %match = scalar.ori %match_r, %top0 : i1
        scf.if %match {{
          %dig0 = scalar.shrui %k, %shift : i32 %dig = scalar.andi %dig0, %i255 : i32
          %di = index.cast %dig : i32 to index %dib = index.assume %di [range(%di, 0, 255)] : index
          %old = view.atomic.rmw<addi> %i1, %hist[%dib] {{ordering = relaxed, scope = workgroup}} : i32, view<256xi32> -> i32
        }}
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      // thread l holds digit 255 - l; the digit whose running count from the top first reaches need
      %bix = index.sub %c255, %li : index
      %cnt = view.load %hist[%bix] : view<256xi32> -> i32
      %above = kernel.workgroup.scan<addi> %cnt {{direction = forward, mode = exclusive}} : i32
      %upto = scalar.addi %above, %cnt : i32
      %lo_ok = scalar.cmpi slt, %above, %need : i32 %hi_ok = scalar.cmpi sge, %upto, %need : i32 %hit = scalar.andi %lo_ok, %hi_ok : i1
      scf.if %hit {{
        %bix32 = index.cast %bix : index to i32 %ds = scalar.shli %bix32, %shift : i32 %np = scalar.ori %pref, %ds : i32
        %nn = scalar.subi %need, %above : i32
        view.store %np, %shv[%c0] : i32, view<16xi32>
        view.store %nn, %shv[%c1] : i32, view<16xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %np2 = view.load %shv[%c0] : view<16xi32> -> i32 %nn2 = view.load %shv[%c1] : view<16xi32> -> i32
      scf.yield %np2, %nn2 : i32, i32
    }}
    // thread l emits the taken keys of its run of ceil(nv / 256) consecutive ones behind those of the lower threads
    %nvq = index.add %nv, %c255 : index %run = index.div %nvq, %c256 : index
    %ja0 = index.mul %li, %run : index %ja = index.min %ja0, %nv : index %je0 = index.add %ja, %run : index %je = index.min %je0, %nv : index
    %ngt, %neq = scf.for %j = [%ja to %je step %c1](%a = %i0, %e = %i0 : i32, i32) -> (i32, i32) {{
      %jb = index.assume %j [range(%j, 0, 1048575), lt(%j, %nmax)] : index
      %k = view.load %scv[%tok, %jb] : view<[%t]x[%nmax]xi32> -> i32
      %gt = scalar.cmpi ugt, %k, %pref_f : i32 %eq = scalar.cmpi eq, %k, %pref_f : i32
      %gi = scalar.extui %gt : i1 to i32 %ei = scalar.extui %eq : i1 to i32
      %an = scalar.addi %a, %gi : i32 %en = scalar.addi %e, %ei : i32
      scf.yield %an, %en : i32, i32
    }}
    %gt0 = kernel.workgroup.scan<addi> %ngt {{direction = forward, mode = exclusive}} : i32
    %eq0 = kernel.workgroup.scan<addi> %neq {{direction = forward, mode = exclusive}} : i32
    %gtu, %equ = scf.for %j = [%ja to %je step %c1](%a = %gt0, %e = %eq0 : i32, i32) -> (i32, i32) {{
      %jb = index.assume %j [range(%j, 0, 1048575), lt(%j, %nmax)] : index
      %k = view.load %scv[%tok, %jb] : view<[%t]x[%nmax]xi32> -> i32
      %gt = scalar.cmpi ugt, %k, %pref_f : i32 %eq = scalar.cmpi eq, %k, %pref_f : i32
      %room = scalar.cmpi slt, %e, %need_f : i32 %eqok = scalar.andi %eq, %room : i1 %take = scalar.ori %gt, %eqok : i1
      scf.if %take {{
        %ec = scalar.minsi %e, %need_f : i32 %at32 = scalar.addi %a, %ec : i32
        %at = index.cast %at32 : i32 to index %atb = index.assume %at [range(%at, 0, 511)] : index
        %j32 = index.cast %j : index to i32
        view.store %j32, %sv[%tok, %atb] : i32, view<[%t]x512xi32>
      }}
      %gi = scalar.extui %gt : i1 to i32 %ei = scalar.extui %eq : i1 to i32
      %an = scalar.addi %a, %gi : i32 %en = scalar.addi %e, %ei : i32
      scf.yield %an, %en : i32, i32
    }}
  }}
  kernel.return
}}
"""


CAND_BLOCKS, CAND_SIZE = 2048, 8
CAND_KEYS = CAND_BLOCKS * CAND_SIZE
TOPK = 512


def _strip_head(name, args, grid2=""):
    """One 256-thread workgroup per row of the strip [first, first + rows); %tok is the epoch row, %sr the strip row, %nv its
    visible entries, %scv its keys in scr; grid2: the second grid dimension."""
    bufs = [n for n, ty in args if ty == "buffer"]
    idxs = [n for n, ty in args if ty == "index"]
    asm = "".join(f"  %{n} = index.assume %{n}_arg [range(%{n}_arg, 0, 2147483646)] : index\n" for n in idxs if n != "t")
    two = f", %{grid2}: index" if grid2 else ""
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}(%rows: index{two}) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rows, {"%" + grid2 if grid2 else "%c1"}, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch({", ".join(f"%{n}_arg: {ty}" for n, ty in args)}) {{
  {", ".join("%" + n for n in bufs)} = buffer.assume.noalias {", ".join(f"%{n}_arg" for n in bufs)} : {", ".join(["buffer"] * len(bufs))}
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
{asm}  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index %c4 = index.constant 4 : index %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index %c32 = index.constant 32 : index %c255 = index.constant 255 : index %c256 = index.constant 256 : index %c512 = index.constant {TOPK} : index
  %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32 %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32 %i8 = scalar.constant 8 : i32
  %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32 %im1 = scalar.constant -1 : i32
  %sr_r = kernel.workgroup.id<x> : index %c8191 = index.constant 8191 : index %sr = index.min %sr_r, %c8191 : index
  %tok_r = index.add %first, %sr : index %tok = index.assume %tok_r [range(%tok_r, 0, 8191), lt(%tok_r, %t)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, 7)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %iv = buffer.view %info[%o0] : buffer -> view<[%t]x4xi32>
  %row32 = view.load %iv[%tok, %c0] : view<[%t]x4xi32> -> i32 %row_m = scalar.maxsi %row32, %i0 : i32
  %row_r = index.cast %row_m : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
  %pos32 = view.load %iv[%tok, %c1] : view<[%t]x4xi32> -> i32
  %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
  %live32 = view.load %iv[%tok, %c2] : view<[%t]x4xi32> -> i32 %live = scalar.cmpi ne, %live32, %i0 : i32
  %cr = index.constant RATIO : index %p1 = index.add %pos, %c1 : index %nv_r = index.div %p1, %cr : index %nv = index.min %nv_r, %nmax : index
  %scw = index.constant 4 : offset %scrow = index.scale %nmax, %scw : index, offset -> offset %scat = index.scale %sr, %scrow : index, offset -> offset
  %scv = buffer.view %scr[%scat] : buffer -> view<[%nmax]xi32>
"""


def _cand_view(cand, ind="    "):
    """%ns: the row's scored slots; with candidates slot s is entry cand[s / 8] * 8 + s % 8 once more than CAND_KEYS are visible."""
    if not cand:
        return f"{ind}%ns = index.add %nv, %c0 : index\n"
    return (f"{ind}%ckeys = index.constant {CAND_KEYS} : index %usec = index.cmp ugt, %nv, %ckeys : index %ns = index.min %nv, %ckeys : index\n"
            f"{ind}%cav = buffer.view %cand[%o0] : buffer -> view<[%t]x{CAND_BLOCKS}xi32>\n")


def _entry(out, slot, cand, ind):
    """%{out}: the compressed entry of slot %slot (< %ns)."""
    if not cand:
        return f"{ind}%{out} = index.assume {slot} [range({slot}, 0, 1048575)] : index\n"
    return f"""{ind}%{out}q = index.div {slot}, %c8 : index %{out}i = index.rem {slot}, %c8 : index
{ind}%{out}s = scf.if %usec -> (index) {{
{ind}  %{out}qb = index.assume %{out}q [range(%{out}q, 0, {CAND_BLOCKS - 1})] : index
{ind}  %{out}c32 = view.load %cav[%tok, %{out}qb] : view<[%t]x{CAND_BLOCKS}xi32> -> i32 %{out}cb = scalar.assume %{out}c32 [range(%{out}c32, 0, 131071)] : i32
{ind}  %{out}ci = index.cast %{out}cb : i32 to index %{out}e = index.madd %{out}ci, %c8, %{out}i : index
{ind}  scf.yield %{out}e : index
{ind}}} else {{
{ind}  scf.yield {slot} : index
{ind}}}
{ind}%{out} = index.assume %{out}s [range(%{out}s, 0, 1048575)] : index
"""


def idx_score(ratio, cand=False):
    """scr[row][slot]: order-preserving u32 keys of s_j = sum_h relu(q_h . k_j) w_h / 8. Wave w of part p takes key blocks
    w + 8 p, + 8 parts, ... of 16 keys; C = Q K^T over the 32 heads by WMMA. FP4 values are exact in f16, so each product is.
    The K operand is read as one half row (64 values) per lane, so chunk c is values 8 c .. + 7 and 64 + 8 c .. + 7; the
    query stage has the same order. The address of the block after next and the keys of the next one are read ahead."""
    name = f"ds4_idx_score_r{ratio}" + ("_c" if cand else "")
    args = [(n, "buffer") for n in ("qi", "wts", "info", "origins", "arena", "scr")] + ([("cand", "buffer")] if cand else []) + \
        [(n, "index") for n in ("first", "nparts", "t", "base", "blocks", "nmax")]

    def where(n, b, ind):
        """%{n}: pool row (page * per page + slot) of the lane's key in block b, as i32."""
        return (f"{ind}%{n}s0 = index.madd {b}, %c16, %lane16 : index %{n}s = index.min %{n}s0, %nlast : index\n" + _entry(f"{n}e0", f"%{n}s", cand, ind)
                + f"""{ind}%{n}e = index.min %{n}e0, %elast : index %{n}pg = index.div %{n}e, %per : index %{n}in = index.rem %{n}e, %per : index
{ind}%{n}ph = func.call @ds4_page_of(%origins, %map, %{n}pg, %blocks) : (buffer, offset, index, index) -> (index)
{ind}%{n}i = index.madd %{n}ph, %per, %{n}in : index %{n} = index.cast %{n}i : index to i32
""")

    def keys(n, at, ind):
        """%{n}0 .. 7: the lane's half (8 of 16 values) of each chunk of the key at pool row %at."""
        s = f"""{ind}%{n}ab = scalar.assume {at} [range({at}, 0, 2147483646)] : i32 %{n}ai = index.cast %{n}ab : i32 to index
{ind}%{n}pg = index.div %{n}ai, %per : index %{n}in = index.rem %{n}ai, %per : index
{ind}%{n}b0 = index.scale %{n}pg, %blockb : index, offset -> offset %{n}b1 = index.scale %{n}in, %keyb : index, offset -> offset
{ind}%{n}b2 = index.add %{n}b0, %{n}b1 : offset %{n}b3 = index.add %{n}b2, %baseo : offset %{n}b4 = index.add %{n}b3, %halfb : offset
{ind}%{n}sv = buffer.view %arena[%{n}b3] : buffer -> view<17xi32> %{n}wv = buffer.view %arena[%{n}b4] : buffer -> view<8xi32>
{ind}%{n}w = vector.load %{n}wv[%c0] : view<8xi32> -> vector<8xi32> %{n}sw = view.load %{n}sv[16] : view<17xi32> -> i32
"""
        for g in range(2):
            s += (f"{ind}%{n}sh{g} = scalar.addi %halfsh, %gsh{g} : i32 %{n}sr{g} = scalar.shrui %{n}sw, %{n}sh{g} : i32 %{n}se{g} = scalar.andi %{n}sr{g}, %i255 : i32 "
                  f"%{n}sf{g} = func.call @ds4_pow2_f16(%{n}se{g}, %ebias) : (i32, i32) -> (f16) %{n}sp{g} = vector.splat %{n}sf{g} : vector<8xf16>\n")
        for c in range(8):
            s += (f"{ind}%{n}w{c} = vector.extract %{n}w[{c}] : vector<8xi32> -> i32 %{n}r{c} = func.call @ds4_fp4_raw(%{n}w{c}) : (i32) -> (vector<8xf16>) "
                  f"%{n}{c} = vector.mulf %{n}r{c}, %{n}sp{c // 4} : vector<8xf16>\n")
        return s

    body, acc = [], ["%init", "%init"]
    for c in range(8):
        body.append(_both(f"kc{c}", f"kf{c}", "      ") + f"      %kr{c} = vector.fragment<rhs> %kf{c} shape [%c16, %c16] : {VH}\n")
        for g in range(2):
            body.append(f"      %qy{g}{c} = vector.load %qh{g}[%cd{c}] : view<128xf16> -> vector<8xf16>\n" + _both(f"qy{g}{c}", f"qf{g}{c}", "      ")
                        + f"      %ql{g}{c} = vector.fragment<lhs> %qf{g}{c} shape [%c16, %c16] : {VH}\n"
                        f"      %m{g}{c} = vector.mma %ql{g}{c}, %kr{c}, {acc[g]} : {VH}, {VH}, {V8}\n")
            acc[g] = f"%m{g}{c}"
    ktys = ", ".join(["vector<8xf16>"] * 8 + ["i32"])
    qcodes = "".join(f"    %qe{j} = vector.extract %qe[{j}] : vector<16xf32> -> f32 %qx{j} = scalar.mulf %qe{j}, %qrcp : f32 %qc{j} = func.call @ds4_fp4_code(%qx{j}) : (f32) -> (i32)\n" for j in range(16))
    return _strip_head(name, args, "parts").replace("RATIO", str(ratio)) + f"""  %part_r = kernel.workgroup.id<y> : index %part = index.min %part_r, %c255 : index
  %many = index.cmp ugt, %nv, %c512 : index %go = scalar.andi %many, %live : i1
  scf.if %go {{
{_cand_view(cand)}    %lane16 = index.rem %lane, %c16 : index %lhalf = index.div %lane, %c16 : index %half8 = index.mul %lhalf, %c8 : index
    %two = index.constant 2 : offset
    %qbytes = index.constant {32 * QS * 2} : offset %qst = buffer.alloca<workgroup> align(16) %qbytes : buffer
    %qsv = buffer.view %qst[%o0] : buffer -> view<32x{QS}xf16>
    %qv = buffer.view %qi[%o0] : buffer -> view<[%t]x32x128xf32>
    %qrow = index.div %li, %c8 : index %qs8 = index.rem %li, %c8 : index %qcol = index.mul %qs8, %c16 : index
    %qe = vector.load %qv[%tok, %qrow, %qcol] : view<[%t]x32x128xf32> -> vector<16xf32>
    %qabs = vector.absf %qe : vector<16xf32> %qm0 = vector.reduce<maxnumf> %qabs, %zf : vector<16xf32>, f32
    %qmo, %qmu = kernel.subgroup.shuffle<xor> %qm0, %i1, %i32w : f32, i32, i32 %qm = scalar.maxnumf %qm0, %qmo : f32
    %qfloor = scalar.constant {6 * 2.0 ** -126!r} : f32 %qinv = scalar.constant {1 / 6!r} : f32
    %qb, %qrcp = func.call @ds4_pow2_scale(%qm, %qfloor, %qinv) : (f32, f32, f32) -> (i32, f32)
    %k23 = scalar.constant 23 : i32 %qsb = scalar.shli %qb, %k23 : i32 %qsc = scalar.bitcast %qsb : i32 to f32
    %qup = scalar.constant 16384.0 : f32 %qs = scalar.mulf %qsc, %qup : f32 %qsp = vector.splat %qs : vector<8xf32>
{qcodes}{kv.pack([f"%qc{j}" for j in range(8)], "qw0", "    ")}{kv.pack([f"%qc{j}" for j in range(8, 16)], "qw1", "    ")}    %qhalf = index.div %qs8, %c4 : index %qin = index.rem %qs8, %c4 : index %qin32 = index.mul %qin, %c32 : index %qat0 = index.madd %qhalf, %c8, %qin32 : index %qat1 = index.add %qat0, %c16 : index
{"".join(f"    %qr{g} = func.call @ds4_fp4_raw(%qw{g}) : (i32) -> (vector<8xf16>) %qrf{g} = vector.extf %qr{g} : vector<8xf16> to {V8} %qrs{g} = vector.mulf %qrf{g}, %qsp : {V8} %qrh{g} = vector.fptrunc %qrs{g} : {V8} to vector<8xf16>{chr(10)}    vector.store %qrh{g}, %qsv[%qrow, %qat{g}] : vector<8xf16>, view<32x{QS}xf16>{chr(10)}" for g in range(2))}    %wv = buffer.view %wts[%o0] : buffer -> view<[%t]x2x8x2xf32>
{"".join(f"    %ce{e} = index.constant {e} : index{chr(10)}" for e in range(8))}{"".join(f"    %we{g}{e} = view.load %wv[%tok, %ce{g}, %ce{e}, %lhalf] : view<[%t]x2x8x2xf32> -> f32{chr(10)}" for g in range(2) for e in range(8))}{"".join(f"    %wf{g} = vector.from_elements {', '.join(f'%we{g}{e}' for e in range(8))} : {V8}{chr(10)}" for g in range(2))}    %cqs = index.constant {QS} : index
{"".join(f"    %qrc{g} = index.constant {16 * g} : index %qrr{g} = index.add %lane16, %qrc{g} : index %qo{g} = index.madd %qrr{g}, %cqs, %half8 : index %qob{g} = index.scale %qo{g}, %two : index, offset -> offset %qh{g} = buffer.view %qst[%qob{g}] : buffer -> view<128xf16>{chr(10)}" for g in range(2))}{"".join(f"    %cd{c} = index.constant {16 * c} : index{chr(10)}" for c in range(8))}    %per = index.constant {kv.PAGE // ratio} : index %blockb = index.constant {kv.BLOCK_BYTES} : offset %keyb = index.constant {kv.KEY_ROW} : offset
    %baseb = index.assume %base [range(%base, 0, {kv.BLOCK_BYTES - 1})] : index %baseo = index.cast %baseb : index to offset
    %c32o = index.constant 32 : offset %halfb = index.scale %lhalf, %c32o : index, offset -> offset %lh32 = index.cast %lhalf : index to i32 %halfsh = scalar.muli %lh32, %i16 : i32
    %gsh0 = scalar.constant 0 : i32 %gsh1 = scalar.constant 8 : i32 %i255 = scalar.constant 255 : i32 %ebias = scalar.constant 101 : i32
    %map = func.call @ds4_row_map(%origins, %row) : (buffer, index) -> (offset)
    %nlast = index.sub %ns, %c1 : index %elast = index.sub %nv, %c1 : index
    %c15 = index.constant 15 : index %nsp = index.add %ns, %c15 : index %nblk = index.div %nsp, %c16 : index
    %zero8 = vector.splatf 0.0 : {V8} %init = vector.fragment<init> %zero8 shape [%c16, %c16] : {V8}
    %np_b = index.assume %nparts [range(%nparts, 1, 256)] : index %step = index.mul %np_b, %c8 : index %wb0 = index.madd %part, %c8, %wave : index %wb1 = index.add %wb0, %step : index
{where("p0", "%wb0", "    ")}{where("p1", "%wb1", "    ")}{keys("k0", "%p0", "    ")}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    {", ".join(f"%ku{c}" for c in range(8))}, %pu = scf.for %b = [%wb0 to %nblk step %step]({", ".join(f"%kc{c} = %k0{c}" for c in range(8))}, %pn = %p1 : {ktys}) -> ({ktys}) {{
      %b1 = index.add %b, %step : index %b2 = index.add %b1, %step : index
{keys("kn", "%pn", "      ")}{where("pm", "%b2", "      ")}{"".join(body)}      %r0 = vector.maxnumf {acc[0]}, %zero8 : {V8} %r1 = vector.maxnumf {acc[1]}, %zero8 : {V8}
      %d0 = vector.dotf<reassoc|contract> %r0, %wf0, %zf : {V8}, {V8}, f32 %d1 = vector.dotf<reassoc|contract> %r1, %wf1, %d0 : {V8}, {V8}, f32
      %dp, %dpu = kernel.subgroup.shuffle<xor> %d1, %i16, %i32w : f32, i32, i32 %sc = scalar.addf %d1, %dp : f32
      %bits = scalar.bitcast %sc : f32 to i32 %negb = scalar.cmpi slt, %bits, %i0 : i32 %flipn = scalar.xori %bits, %im1 : i32
      %sgn = scalar.constant -2147483648 : i32 %flipp = scalar.xori %bits, %sgn : i32 %key0 = scf.select %negb, %flipn, %flipp : i32
      %jr = index.madd %b, %c16, %lane16 : index %jin = index.cmp ult, %jr, %ns : index %low = index.cmp ult, %lane, %c16 : index
      %put = scalar.andi %jin, %low : i1
      scf.if %put {{
        %jb = index.assume %jr [range(%jr, 0, 1048575), lt(%jr, %nmax)] : index
{_entry("je", "%jb", cand, "        ")}        %seen = index.cmp ult, %je, %nv : index %key = scf.select %seen, %key0, %i0 : i32
        view.store %key, %scv[%jb] : i32, view<[%nmax]xi32>
      }}
      scf.yield {", ".join(f"%kn{c}" for c in range(8))}, %pm : {ktys}
    }}
  }}
  kernel.return
}}
"""


def _pick(load, count, need, emit, ind="    "):
    """The %need largest of `count` u32 keys, ties to the lowest index, `emit`ted in ascending order at %atb: 8-bit radix passes over
    the keys that share the prefix found so far, then prefix scans over 256 runs of consecutive keys. load(ind) sets %k from %j."""
    loop = lambda body: "".join(ind + ln + "\n" for ln in body.strip("\n").split("\n"))
    return loop(f"""%hbytes = index.constant 1088 : offset %hst = buffer.alloca<workgroup> align(16) %hbytes : buffer
%hist = buffer.view %hst[%o0] : buffer -> view<256xi32> %osh = index.constant 1024 : offset %shv = buffer.view %hst[%osh] : buffer -> view<16xi32>
%i255 = scalar.constant 255 : i32 %i24 = scalar.constant 24 : i32 %need0 = scalar.constant {need} : i32
%pref_f, %need_f = scf.for %pass = [%c0 to %c4 step %c1](%pref = %i0, %need = %need0 : i32, i32) -> (i32, i32) {{
  view.store %i0, %hist[%li] : i32, view<256xi32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %p32 = index.cast %pass : index to i32
  %sh8 = scalar.muli %p32, %i8 : i32 %shift = scalar.subi %i24, %sh8 : i32 %hs = scalar.addi %shift, %i8 : i32
  %pref_bits = scalar.shrui %pref, %hs : i32 %top0 = index.cmp eq, %pass, %c0 : index
  scf.for %j = [%li to {count} step %c256] {{
{load("    ")}    %hi_bits = scalar.shrui %k, %hs : i32 %match_r = scalar.cmpi eq, %hi_bits, %pref_bits : i32
    %match = scalar.ori %match_r, %top0 : i1
    scf.if %match {{
      %dig0 = scalar.shrui %k, %shift : i32 %dig = scalar.andi %dig0, %i255 : i32
      %di = index.cast %dig : i32 to index %dib = index.assume %di [range(%di, 0, 255)] : index
      %old = view.atomic.rmw<addi> %i1, %hist[%dib] {{ordering = relaxed, scope = workgroup}} : i32, view<256xi32> -> i32
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %bix = index.sub %c255, %li : index
  %cnt = view.load %hist[%bix] : view<256xi32> -> i32
  %above = kernel.workgroup.scan<addi> %cnt {{direction = forward, mode = exclusive}} : i32
  %upto = scalar.addi %above, %cnt : i32
  %lo_ok = scalar.cmpi slt, %above, %need : i32 %hi_ok = scalar.cmpi sge, %upto, %need : i32 %hit = scalar.andi %lo_ok, %hi_ok : i1
  scf.if %hit {{
    %bix32 = index.cast %bix : index to i32 %ds = scalar.shli %bix32, %shift : i32 %np = scalar.ori %pref, %ds : i32
    %nn = scalar.subi %need, %above : i32
    view.store %np, %shv[%c0] : i32, view<16xi32>
    view.store %nn, %shv[%c1] : i32, view<16xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %np2 = view.load %shv[%c0] : view<16xi32> -> i32 %nn2 = view.load %shv[%c1] : view<16xi32> -> i32
  scf.yield %np2, %nn2 : i32, i32
}}
%nvq = index.add {count}, %c255 : index %run = index.div %nvq, %c256 : index
%ja0 = index.mul %li, %run : index %ja = index.min %ja0, {count} : index %je0 = index.add %ja, %run : index %je = index.min %je0, {count} : index
%ngt, %neq = scf.for %j = [%ja to %je step %c1](%a = %i0, %e = %i0 : i32, i32) -> (i32, i32) {{
{load("  ")}  %gt = scalar.cmpi ugt, %k, %pref_f : i32 %eq = scalar.cmpi eq, %k, %pref_f : i32
  %gi = scalar.extui %gt : i1 to i32 %ei = scalar.extui %eq : i1 to i32
  %an = scalar.addi %a, %gi : i32 %en = scalar.addi %e, %ei : i32
  scf.yield %an, %en : i32, i32
}}
%gt0 = kernel.workgroup.scan<addi> %ngt {{direction = forward, mode = exclusive}} : i32
%eq0 = kernel.workgroup.scan<addi> %neq {{direction = forward, mode = exclusive}} : i32
%gtu, %equ = scf.for %j = [%ja to %je step %c1](%a = %gt0, %e = %eq0 : i32, i32) -> (i32, i32) {{
{load("  ")}  %gt = scalar.cmpi ugt, %k, %pref_f : i32 %eq = scalar.cmpi eq, %k, %pref_f : i32
  %room = scalar.cmpi slt, %e, %need_f : i32 %eqok = scalar.andi %eq, %room : i1 %take = scalar.ori %gt, %eqok : i1
  scf.if %take {{
    %ec = scalar.minsi %e, %need_f : i32 %at32 = scalar.addi %a, %ec : i32
    %at = index.cast %at32 : i32 to index %atb = index.assume %at [range(%at, 0, {need - 1})] : index
{emit("    ")}  }}
  %gi = scalar.extui %gt : i1 to i32 %ei = scalar.extui %eq : i1 to i32
  %an = scalar.addi %a, %gi : i32 %en = scalar.addi %e, %ei : i32
  scf.yield %an, %en : i32, i32
}}""")


def idx_pick(ratio, cand=False):
    """sel[tok][512] from the strip's score keys; a row with at most 512 visible entries takes them all."""
    args = [(n, "buffer") for n in ("info", "scr", "sel")] + ([("cand", "buffer")] if cand else []) + [(n, "index") for n in ("first", "t", "nmax")]
    load = lambda ind: f"{ind}%jb = index.assume %j [range(%j, 0, 1048575), lt(%j, %nmax)] : index %k = view.load %scv[%jb] : view<[%nmax]xi32> -> i32\n"
    emit = lambda ind: _entry("je", "%jb", cand, ind).replace("%je", "%ent") + f"{ind}%j32 = index.cast %ent : index to i32 view.store %j32, %sv[%tok, %atb] : i32, view<[%t]x{TOPK}xi32>\n"
    return _strip_head(f"ds4_idx_pick_r{ratio}" + ("_c" if cand else ""), args).replace("RATIO", str(ratio)) + f"""  %sv = buffer.view %sel[%o0] : buffer -> view<[%t]x{TOPK}xi32>
  %few = index.cmp ule, %nv, %c512 : index
  scf.if %few {{
    scf.for %j = [%li to %c512 step %c256] {{
      %vis = index.cmp ult, %j, %nv : index %j32 = index.cast %j : index to i32
      %v = scf.select %vis, %j32, %im1 : i32
      view.store %v, %sv[%tok, %j] : i32, view<[%t]x{TOPK}xi32>
    }}
  }} else {{
    scf.if %live {{
{_cand_view(cand, "      ")}{_pick(load, "%ns", TOPK, emit, "      ")}    }}
  }}
  kernel.return
}}
"""


def idx_cand():
    """cand[tok][2048], ascending: select_candidate_blocks of the reference for rows that see more than CAND_KEYS entries."""
    args = [(n, "buffer") for n in ("info", "scr", "cand")] + [(n, "index") for n in ("first", "t", "nmax")]
    load = lambda ind: f"""{ind}%newest = index.cmp eq, %j, %blast : index
{ind}%k = scf.if %newest -> (i32) {{
{ind}  scf.yield %im1 : i32
{ind}}} else {{
{ind}  %jb = index.assume %j [range(%j, 0, 131071), lt(%j, %full)] : index
{ind}  %k8 = vector.load %sc8[%jb, %c0] : view<[%full]x8xi32> -> vector<8xi32> %kmax = vector.reduce<maxui> %k8, %i0 : vector<8xi32>, i32
{ind}  scf.yield %kmax : i32
{ind}}}
"""
    emit = lambda ind: f"{ind}%j32 = index.cast %j : index to i32 view.store %j32, %cav[%tok, %atb] : i32, view<[%t]x{CAND_BLOCKS}xi32>\n"
    return _strip_head("ds4_idx_cand", args).replace("RATIO", "1") + f"""  %ckeys = index.constant {CAND_KEYS} : index %many = index.cmp ugt, %nv, %ckeys : index %go = scalar.andi %many, %live : i1
  scf.if %go {{
    %cav = buffer.view %cand[%o0] : buffer -> view<[%t]x{CAND_BLOCKS}xi32>
    %c7 = index.constant 7 : index %nb7 = index.add %nv, %c7 : index %nb = index.div %nb7, %c8 : index %blast = index.sub %nb, %c1 : index
    %full = index.div %nmax, %c8 : index %sc8 = buffer.view %scr[%scat] : buffer -> view<[%full]x8xi32>
{_pick(load, "%nb", CAND_BLOCKS, emit)}  }}
  kernel.return
}}
"""


def library():
    if PACKED:
        return idx_score(1) + idx_score(2) + idx_score(1, True) + idx_cand() + idx_pick(1) + idx_pick(2) + idx_pick(1, True)
    return idx_select_mm(1) + idx_select_mm(2)
