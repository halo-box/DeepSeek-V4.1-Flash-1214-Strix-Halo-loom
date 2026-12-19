"""DS4 prefill attention on WMMA (epochs of 64+ tokens); same results as gen_ds4attn.attn(ratio) up to f16 operands.

ds4_attn_pf_r{ratio}: grid (t, 4); workgroup (token, g) computes heads 16 g .. 16 g + 15 of one token, wave w owning latent
dims 64 w .. 64 w + 63. Keys go in blocks of 32 (window keys first, then the token's selected compressed entries), staged
as f16 [32][520] in LDS (zeros past the last key). S^T = K Q^T per wave over its dims (Q^T in registers), the 8 partials
summed through LDS; each wave then runs the same online softmax (flash2 transposed form: lane column = head) and adds
its dims of O^T += K^T P^T, K^T read through a transposed strided view of the same stage (K = V). The sink-corrected
result goes to ot [t][64][512] (f32 scratch); ds4_attn_fin applies the inverse RoPE of the last 64 dims and writes
o [8][t][8][512] as ds4_attn_r* does.
"""
import gen_ds4kv as kv
from gen_ds4attn import HD, NH, WIN, RING, RING_ROW, PACKED, _inv_tail

KB = 32
KS = HD + 8


def attn_pf(ratio):
    comp = ratio > 0
    name = f"ds4_attn_pf_r{ratio}"
    comp_load = kv.comp_at("coff", "%sjb", max(ratio, 1), "          ") + (
        f"          %cc0, %cc1, %cc2, %cc3 = func.call @ds4_load_comp4(%arena, %coff, %st_seg) : (buffer, offset, index) -> ({', '.join(['vector<16xf16>'] * 4)})\n") if PACKED else f"""          %cpos = index.madd %sjb, %cratio, %crm1 : index
          %coff = func.call @ds4_kv_offset(%origins, %row, %cpos, %blocks, %plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
          %cvw = buffer.view %arena[%coff] : buffer -> view<{HD}xf16>
{''.join(f"          %cc{j} = vector.load %cvw[%sd{j}] : view<{HD}xf16> -> vector<16xf16>{chr(10)}" for j in range(4))}"""
    ring_load = "          %rseg = index.mul %st_seg, %c4 : index\n" + "".join(
        f"          %rch{j} = index.add %rseg, %ce{j} : index\n" + kv.load("window", f"rk{j}", "%roff", f"%rch{j}", "          ") for j in range(4)) if PACKED else f"""          %rv = buffer.view %arena[%roff] : buffer -> view<{HD}xf16>
{''.join(f"          %rk{j} = vector.load %rv[%sd{j}] : view<{HD}xf16> -> vector<16xf16>{chr(10)}" for j in range(4))}"""
    comp_src = f"""          %ci_r = index.sub %kidx, %nwin : index %ci = index.assume %ci_r [range(%ci_r, 0, 511)] : index
          %sj = view.load %selv[%tok, %ci] : view<[%t]x512xi32> -> i32
          %sjr = index.cast %sj : i32 to index %sjb = index.assume %sjr [range(%sjr, 0, 1048575)] : index
{comp_load}          scf.yield {", ".join(f"%cc{j}" for j in range(4))} : {", ".join(["vector<16xf16>"] * 4)}""" if comp else \
        f"          scf.yield {', '.join(['%zh'] * 4)} : {', '.join(['vector<16xf16>'] * 4)}"
    count = f"""  %selv = buffer.view %sel[%o0] : buffer -> view<[%t]x512xi32>
  %sa = index.mul %li, %c2 : index %sb = index.add %sa, %c1 : index
  %sva = view.load %selv[%tok, %sa] : view<[%t]x512xi32> -> i32 %svb = view.load %selv[%tok, %sb] : view<[%t]x512xi32> -> i32
  %oka = scalar.cmpi sge, %sva, %i0 : i32 %okb = scalar.cmpi sge, %svb, %i0 : i32
  %oka32 = scalar.extui %oka : i1 to i32 %okb32 = scalar.extui %okb : i1 to i32 %okab = scalar.addi %oka32, %okb32 : i32
  %nc32 = kernel.workgroup.reduce<addi> %okab : i32
  %nc32b = scalar.assume %nc32 [range(%nc32, 0, 512)] : i32 %ncomp = index.cast %nc32b : i32 to index
""" if comp else "  %ncomp = index.constant 0 : index\n"
    q_load = "".join(f"""  %qd{c} = index.madd %wave, %c64, %cq{c} : index
  %qraw{c} = vector.load %qv[%tok, %qhead, %qd{c}] : view<[%t]x{NH}x{HD}xf32> -> vector<16xf32>
  %qh{c} = vector.fptrunc %qraw{c} : vector<16xf32> to vector<16xf16>
  %qf{c} = vector.fragment<rhs> %qh{c} shape [%c16, %c16] : vector<16xf16>
""" for c in range(4))
    smma = []
    for kt in range(2):
        acc = "%init"
        for c in range(4):
            smma.append(f"""    %kl{kt}_{c} = vector.fragment.load<lhs> %kview[%kr{kt}, %qd{c}] shape [%c16, %c16] : view<{KB}x{KS}xf16> -> vector<16xf16>
    %s{kt}_{c} = vector.mma %kl{kt}_{c}, %qf{c}, {acc} : vector<16xf16>, vector<16xf16>, vector<8xf32>
""")
            acc = f"%s{kt}_{c}"
        smma.append(f"    vector.fragment.store<result> %s{kt}_3, %pview[%kr{kt}, %c0] shape [%c16, %c16] : vector<8xf32>, view<{KB}x16xf32>\n")
    soft = []
    for kt in range(2):
        soft.append(f"""    %sf{kt} = vector.fragment.load<result> %sfull[%kr{kt}, %c0] shape [%c16, %c16] : view<{KB}x16xf32> -> vector<8xf32>
    %lm{kt} = vector.reduce<maxnumf> %sf{kt}, %neg_big : vector<8xf32>, f32
""")
    soft.append("""    %lmax = scalar.maxnumf %lm0, %lm1 : f32
    %omax, %omax_u = kernel.subgroup.shuffle<xor> %lmax, %i16, %i32w : f32, i32, i32
    %tmax = scalar.maxnumf %lmax, %omax : f32
    %m_new = scalar.maxnumf %m, %tmax : f32
    %m_shift = scalar.subf %m, %m_new : f32
    %alpha = scalar.expf<afn> %m_shift : f32
    %m_new_v = vector.splat %m_new : vector<8xf32>
""")
    for kt in range(2):
        soft.append(f"""    %sh{kt} = vector.subf %sf{kt}, %m_new_v : vector<8xf32>
    %p{kt} = vector.expf<afn> %sh{kt} : vector<8xf32>
    %ls{kt} = vector.reduce<addf> %p{kt}, %zf : vector<8xf32>, f32
""")
        for i in range(8):
            soft.append(f"""    %pi{kt}_{i} = vector.extract %p{kt}[%ce{i}] : vector<8xf32> -> f32
    %po{kt}_{i}, %pu{kt}_{i} = kernel.subgroup.shuffle<xor> %pi{kt}_{i}, %i16, %i32w : f32, i32, i32
""")
        soft.append(f"""    %partner{kt} = vector.from_elements {", ".join(f"%po{kt}_{i}" for i in range(8))} : vector<8xf32>
    %even{kt} = scf.select %hi_half, %partner{kt}, %p{kt} : vector<8xf32>
    %odd{kt} = scf.select %hi_half, %p{kt}, %partner{kt} : vector<8xf32>
    %pt{kt}_f = vector.interleave<0> %even{kt}, %odd{kt} : vector<8xf32>, vector<8xf32> -> vector<16xf32>
    %pt{kt}_h = vector.fptrunc %pt{kt}_f : vector<16xf32> to vector<16xf16>
    %pt{kt} = vector.fragment<rhs> %pt{kt}_h shape [%c16, %c16] : vector<16xf16>
""")
    soft.append("""    %lsum = scalar.addf %ls0, %ls1 : f32
    %osum, %osum_u = kernel.subgroup.shuffle<xor> %lsum, %i16, %i32w : f32, i32, i32
    %tsum = scalar.addf %lsum, %osum : f32
    %l_scaled = scalar.mulf %l, %alpha : f32
    %l_new = scalar.addf %l_scaled, %tsum : f32
    %alpha_v = vector.splat %alpha : vector<8xf32>
""")
    pv = []
    for d in range(4):
        pv.append(f"    %os{d} = vector.mulf %a{d}, %alpha_v : vector<8xf32>\n")
        cur = f"%os{d}"
        for kt in range(2):
            pv.append(f"""    %vl{d}_{kt} = vector.fragment.load<lhs> %ktv[%qd{d}, %kr{kt}] shape [%c16, %c16] : view<{HD}x{KB}xf16, %tl> -> vector<16xf16>
    %pn{d}_{kt} = vector.mma %vl{d}_{kt}, %pt{kt}, {cur} : vector<16xf16>, vector<16xf16>, vector<8xf32>
""")
            cur = f"%pn{d}_{kt}"
    accs = ", ".join(f"%a{d} = %init" for d in range(4))
    accty = ", ".join(["vector<8xf32>"] * 4)
    stores = "".join(f"""  %of{d} = vector.mulf %af{d}, %facv : vector<8xf32>
  vector.fragment.store<result> %of{d}, %otv[%qd{d}, %c0] shape [%c16, %c16] : vector<8xf32>, view<{HD}x16xf32, %ol>
""" for d in range(4))
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}(%t: index) {{
  %c1 = index.constant 1 : index %c4 = index.constant 4 : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%t, %c4, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%q_arg: buffer, %kvc_arg: buffer, %info_arg: buffer, %meta_arg: buffer, %origins_arg: buffer, %arena_arg: buffer, %sel_arg: buffer, %sink_arg: buffer, %ot_arg: buffer, %t_arg: index, %layer_arg: index, %plane_arg: index, %ringoff_arg: index, %blocks_arg: index, %pool_arg: index) {{
  %q, %kvc, %info, %meta, %origins, %arena, %sel, %sink, %ot = buffer.assume.noalias %q_arg, %kvc_arg, %info_arg, %meta_arg, %origins_arg, %arena_arg, %sel_arg, %sink_arg, %ot_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 2147483646)] : index
  %plane = index.assume %plane_arg [range(%plane_arg, 0, 2147483646)] : index
  %ringoff = index.assume %ringoff_arg [range(%ringoff_arg, 0, 2147483646)] : index
  %blocks = index.assume %blocks_arg [range(%blocks_arg, 0, 2147483646)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 0, 2147483646)] : index
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index %c8 = index.constant 8 : index %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index %c64 = index.constant 64 : index %c128 = index.constant {WIN} : index %cring = index.constant {RING} : index %c1024i = index.constant {RING_ROW} : index
  {" ".join(f"%cq{c} = index.constant {16 * c} : index" for c in range(4))} {" ".join(f"%ce{i} = index.constant {i} : index" for i in range(8))}
  %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32 %i0 = scalar.constant 0 : i32
  %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32
  %neg_big = scalar.constant -1.0e30 : f32 %scale = scalar.constant {HD ** -0.5!r} : f32
  %cratio = index.constant {max(ratio, 1)} : index %crm1 = index.constant {max(ratio, 1) - 1} : index
  %zh = vector.splatf 0.0 : vector<16xf16>
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %hg_r = kernel.workgroup.id<y> : index %hg = index.assume %hg_r [range(%hg_r, 0, 3)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, 7)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %iv = buffer.view %info[%o0] : buffer -> view<[%t]x4xi32>
  %row32 = view.load %iv[%tok, %c0] : view<[%t]x4xi32> -> i32
  %pos32 = view.load %iv[%tok, %c1] : view<[%t]x4xi32> -> i32
  %live32 = view.load %iv[%tok, %c2] : view<[%t]x4xi32> -> i32
  %span32 = view.load %iv[%tok, %c3] : view<[%t]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %i0 : i32
{count}  scf.if %live {{
  %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
  %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
  %span_r = index.cast %span32 : i32 to index %span = index.assume %span_r [range(%span_r, 0, 8191)] : index
  %ohdr = index.constant 16 : offset
  %mv = buffer.view %meta[%ohdr] : buffer -> view<8192x9xi32>
  %st32 = view.load %mv[%span, %c1] : view<8192x9xi32> -> i32 %f032 = view.load %mv[%span, %c4] : view<8192x9xi32> -> i32
  %s0 = index.cast %st32 : i32 to index %f0 = index.cast %f032 : i32 to index
  %pos1 = index.add %pos, %c1 : index
  %nwin = index.min %pos1, %c128 : index
  %wlo = index.sub %pos1, %nwin : index
  %ntot = index.add %nwin, %ncomp : index
  %slot = func.call @ds4_slot_base(%origins, %row) : (buffer, index) -> (offset)
  %rbase0 = index.mul %layer, %cring : index
  %kcv = buffer.view %kvc[%o0] : buffer -> view<[%t]x{HD}xf32>
  %qv = buffer.view %q[%o0] : buffer -> view<[%t]x{NH}x{HD}xf32>
  %lane16 = index.rem %lane, %c16 : index
  %hg16 = index.mul %hg, %c16 : index
  %qhead_r = index.add %hg16, %lane16 : index %qhead = index.assume %qhead_r [range(%qhead_r, 0, {NH - 1})] : index
{q_load}  %kb_bytes = index.constant {KB * KS * 2} : offset
  %kst = buffer.alloca<workgroup> align(16) %kb_bytes : buffer
  %kview = buffer.view %kst[%o0] : buffer -> view<{KB}x{KS}xf16>
  %cks = index.constant {KS} : index
  %tl = encoding.layout.strided [%c1, %cks] : encoding<layout>
  %ktv = buffer.view %kst[%o0] : buffer -> view<{HD}x{KB}xf16, %tl>
  %pb_bytes = index.constant {8 * KB * 16 * 4} : offset
  %pst = buffer.alloca<workgroup> align(16) %pb_bytes : buffer
  %pwo_i = index.mul %wave, %c512b : index
  %pwo = index.cast %pwo_i : index to offset
  %pview = buffer.view %pst[%pwo] : buffer -> view<{KB}x16xf32>
  %pall = buffer.view %pst[%o0] : buffer -> view<8x{KB * 16}xf32>
  %sf_bytes = index.constant {KB * 16 * 4} : offset
  %sst = buffer.alloca<workgroup> align(16) %sf_bytes : buffer
  %sfull = buffer.view %sst[%o0] : buffer -> view<{KB}x16xf32>
  %sflat = buffer.view %sst[%o0] : buffer -> view<{KB * 16}xf32>
  %kr0 = index.constant 0 : index %kr1 = index.constant 16 : index
  %hi_half = index.cmp uge, %lane, %c16 : index
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %st_key_r = index.div %li, %c8 : index %st_key = index.assume %st_key_r [range(%st_key_r, 0, {KB - 1})] : index
  %st_seg = index.rem %li, %c8 : index %st_dim = index.mul %st_seg, %c64 : index
  {" ".join(f"%sd{j}_r = index.madd %ce{j}, %c16, %st_dim : index %sd{j} = index.assume %sd{j}_r [range(%sd{j}_r, 0, {HD - 16})] : index" for j in range(4))}
  %e0 = index.mul %li, %c2 : index %e1 = index.add %e0, %c1 : index
  %ntp = index.add %ntot, %c31x : index %nblk = index.div %ntp, %c32 : index
  %m_f, %l_f, %af0, %af1, %af2, %af3 = scf.for %kb = [%c0 to %nblk step %c1](%m = %neg_big, %l = %zf, {accs} : f32, f32, {accty}) -> (f32, f32, {accty}) {{
    %kidx = index.madd %kb, %c32, %st_key : index
    %kvalid = index.cmp ult, %kidx, %ntot : index
    %kv0, %kv1, %kv2, %kv3 = scf.if %kvalid -> ({", ".join(["vector<16xf16>"] * 4)}) {{
      %isw = index.cmp ult, %kidx, %nwin : index
      %w0, %w1, %w2, %w3 = scf.if %isw -> ({", ".join(["vector<16xf16>"] * 4)}) {{
        %w_r = index.add %wlo, %kidx : index %w = index.assume %w_r [range(%w_r, 0, 1048575)] : index
        %inchunk = index.cmp uge, %w, %s0 : index
        %x0, %x1, %x2, %x3 = scf.if %inchunk -> ({", ".join(["vector<16xf16>"] * 4)}) {{
          %dw = index.sub %w, %s0 : index %ti = index.add %f0, %dw : index
          %tib = index.assume %ti [range(%ti, 0, 8191), lt(%ti, %t)] : index
{''.join(f"          %kf{j} = vector.load %kcv[%tib, %sd{j}] : view<[%t]x{HD}xf32> -> vector<16xf32> %kh{j} = vector.fptrunc %kf{j} : vector<16xf32> to vector<16xf16>{chr(10)}" for j in range(4))}          scf.yield %kh0, %kh1, %kh2, %kh3 : {", ".join(["vector<16xf16>"] * 4)}
        }} else {{
          %wr = index.rem %w, %cring : index
          %ri = index.add %rbase0, %wr : index
          %rofs_i = index.madd %ri, %c1024i, %ringoff : index
          %rofs_b = index.assume %rofs_i [range(%rofs_i, 0, 1073741823)] : index %rofs = index.cast %rofs_b : index to offset
          %roff = index.add %slot, %rofs : offset
{ring_load}          scf.yield %rk0, %rk1, %rk2, %rk3 : {", ".join(["vector<16xf16>"] * 4)}
        }}
        scf.yield %x0, %x1, %x2, %x3 : {", ".join(["vector<16xf16>"] * 4)}
      }} else {{
{comp_src}
      }}
      scf.yield %w0, %w1, %w2, %w3 : {", ".join(["vector<16xf16>"] * 4)}
    }} else {{
      scf.yield %zh, %zh, %zh, %zh : {", ".join(["vector<16xf16>"] * 4)}
    }}
{''.join(f"    vector.store %kv{j}, %kview[%st_key, %sd{j}] : vector<16xf16>, view<{KB}x{KS}xf16>{chr(10)}" for j in range(4))}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{''.join(smma)}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %kbase = index.mul %kb, %c32 : index
{''.join(f'''    %ps{e} = scf.for %pw = [%c0 to %c8 step %c1](%pa = %zf : f32) -> (f32) {{
      %pvl = view.load %pall[%pw, %e{e}] : view<8x{KB * 16}xf32> -> f32
      %pna = scalar.addf %pa, %pvl : f32
      scf.yield %pna : f32
    }}
    %pss{e} = scalar.mulf %ps{e}, %scale : f32
    %ekey{e} = index.div %e{e}, %c16 : index %ekk{e} = index.add %kbase, %ekey{e} : index
    %eok{e} = index.cmp ult, %ekk{e}, %ntot : index
    %psm{e} = scf.select %eok{e}, %pss{e}, %neg_big : f32
    view.store %psm{e}, %sflat[%e{e}] : f32, view<{KB * 16}xf32>
''' for e in range(2))}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{''.join(soft)}{''.join(pv)}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield %m_new, %l_new, %pn0_1, %pn1_1, %pn2_1, %pn3_1 : f32, f32, {accty}
  }}
  %skv = buffer.view %sink[%o0] : buffer -> view<{NH}xf32>
  %sk = view.load %skv[%qhead] : view<{NH}xf32> -> f32
  %mf = scalar.maxnumf %m_f, %sk : f32
  %d1 = scalar.subf %m_f, %mf : f32 %a1 = scalar.expf<afn> %d1 : f32
  %d2 = scalar.subf %sk, %mf : f32 %a2 = scalar.expf<afn> %d2 : f32
  %lsc = scalar.mulf %l_f, %a1 : f32 %den = scalar.addf %lsc, %a2 : f32
  %fac = scalar.divf %a1, %den : f32
  %facv = vector.splat %fac : vector<8xf32>
  %chd = index.constant {HD} : index
  %ol = encoding.layout.strided [%c1, %chd] : encoding<layout>
  %orow = index.madd %tok, %c64, %hg16 : index
  %oel = index.mul %orow, %chd : index
  %four = index.constant 4 : offset
  %oofs = index.scale %oel, %four : index, offset -> offset
  %otv = buffer.view %ot[%oofs] : buffer -> view<{HD}x16xf32, %ol>
{stores}  }}
  kernel.return
}}
""".replace("%c512b", "%c512bb").replace("  %pwo_i = index.mul %wave, %c512bb", f"  %c512bb = index.constant {KB * 16 * 4} : index\n  %pwo_i = index.mul %wave, %c512bb").replace("%c31x", "%c31xx").replace("  %ntp = index.add %ntot, %c31xx", "  %c31xx = index.constant 31 : index\n  %ntp = index.add %ntot, %c31xx")


def attn_fin():
    """grid (t, 8): wave w of workgroup (t, g) = head 8 g + w; lane = 16 dims: o[g][t][w] = ot[t][8 g + w], with the
    inverse RoPE at the token's position on the last 64 dims (as ds4_attn_r*)."""
    return f"""
kernel.def target(@x3_w32) export("ds4_attn_fin") @ds4_attn_fin(%t: index) {{
  %c1 = index.constant 1 : index %c8 = index.constant 8 : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%t, %c8, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%ot_arg: buffer, %info_arg: buffer, %hi_arg: buffer, %lo_arg: buffer, %o_arg: buffer, %t_arg: index) {{
  %ot, %info, %hi, %lo, %o = buffer.assume.noalias %ot_arg, %info_arg, %hi_arg, %lo_arg, %o_arg : buffer, buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c8 = index.constant 8 : index %o0 = index.constant 0 : offset
  %i0 = scalar.constant 0 : i32
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %grp_r = kernel.workgroup.id<y> : index %grp = index.assume %grp_r [range(%grp_r, 0, 7)] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, 7)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %iv = buffer.view %info[%o0] : buffer -> view<[%t]x4xi32>
  %pos32 = view.load %iv[%tok, %c1] : view<[%t]x4xi32> -> i32
  %live32 = view.load %iv[%tok, %c2x] : view<[%t]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %i0 : i32
  scf.if %live {{
    %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
    %head = index.madd %grp, %c8, %wave : index
    %otv = buffer.view %ot[%o0] : buffer -> view<[%t]x{NH}x32x16xf32>
    %out0 = vector.load %otv[%tok, %head, %lane, %c0] : view<[%t]x{NH}x32x16xf32> -> vector<16xf32>
    %c28 = index.constant 28 : index
    %istail = index.cmp uge, %lane, %c28 : index
    %out = scf.if %istail -> (vector<16xf32>) {{
      %c1024 = index.constant 1024 : index
      %pa = index.div %pos, %c1024 : index %pb = index.rem %pos, %c1024 : index
      %hv = buffer.view %hi[%o0] : buffer -> view<1024x32x2xf32>
      %lv = buffer.view %lo[%o0] : buffer -> view<1024x32x2xf32>
      %lt = index.sub %lane, %c28 : index
      %fb = index.mul %lt, %c8 : index
{_inv_tail()}      scf.yield %rot : vector<16xf32>
    }} else {{
      scf.yield %out0 : vector<16xf32>
    }}
    %ov = buffer.view %o[%o0] : buffer -> view<8x[%t]x8x32x16xf32>
    vector.store %out, %ov[%grp, %tok, %wave, %lane, %c0] : vector<16xf32>, view<8x[%t]x8x32x16xf32>
  }}
  kernel.return
}}
""".replace("%c2x]", "%c2f]").replace("  %i0 = scalar.constant 0 : i32\n  %tok_r", "  %i0 = scalar.constant 0 : i32 %c2f = index.constant 2 : index\n  %tok_r")


def library():
    return attn_pf(0) + attn_pf(1) + attn_pf(2) + attn_fin() + attn_dsp()


def attn_dsp(block=5):
    """DSpark drafter attention (ref/ds-inference DSparkAttention): every row of a span's block (positions P .. P + block - 1,
    P = the span's start) sees the drafter's window ring of positions max(0, P - WIN) .. P - 1 (ring base %ringoff in the row
    slot, layer %layer's 256 slots, pos % 256) and the whole block from the current epoch's kv rows (no causal mask, no compressed keys).
    Same arguments and outputs as ds4_attn_pf_r0."""
    s = attn_pf(0).replace('"ds4_attn_pf_r0"', '"ds4_attn_dsp"').replace("@ds4_attn_pf_r0(", "@ds4_attn_dsp(")
    old = """  %pos1 = index.add %pos, %c1 : index
  %nwin = index.min %pos1, %c128 : index
  %wlo = index.sub %pos1, %nwin : index"""
    assert s.count(old) == 1
    s = s.replace("%s0 = index.cast %st32 : i32 to index", "%s0r = index.cast %st32 : i32 to index %s0 = index.assume %s0r [range(%s0r, 0, 1048575)] : index")
    return s.replace(old, f"""  %cblk = index.constant {block} : index
  %pos1 = index.add %s0, %cblk : index
  %nwin0 = index.min %s0, %c128 : index
  %nwin = index.add %nwin0, %cblk : index
  %wlo = index.sub %pos1, %nwin : index""")
