"""DS4 prefill attention chain (epochs of 64+ tokens) without f32 round trips: wq_b GEMM output -> ds4_q_fin -> f16 q ->
ds4_attn_px_r* -> the f16 wo_a GEMM inputs. Same math as x3rt_epi_n32768_s1 + ds4_rope_64x512_* + ds4_attn_pf_r* +
ds4_attn_fin + 8 x3rt_act_k4096_h.

  ds4_q_fin(t)(part f16 [t][32768], svh f16, info, hi, lo, q f16 [t][64][512])
  ds4_attn_px_r{ratio}(t)(q, kvc, info, meta, origins, arena, sel, sink, hi, lo, suh f16 [8][4096], x0 .. x7 f16 [t][4096], ...)
      the t tokens may be a strip of the epoch: q, info, sel and x0 .. x7 hold the strip, kvc all the epoch's rows.

ds4_attn_px_r*: one 512-thread workgroup per token, wave w = head group w / 4 (16 heads) x dims 128 (w % 4) .. + 127 (the
1-workgroup-per-token 4 x 4 split of @ds41_csa2_attention_wmma_pf_v5_1wg512_c4). Keys go in blocks of 16, wave w loading key w
of the next block during the current one, staged as f16 [16][KS] and transposed [32][16][16] (16-dim
chunks KT values apart, partials PL words per lane: 128-bit LDS accesses aligned and spread over the banks). S^T = K Q^T over the wave's dims, the
4 partials summed from LDS by each wave of the head group, then the online softmax and O^T += K^T P^T. The wave's O^T part is
one 128-block of each of its heads, so the sink correction, the inverse RoPE of the last 64 dims and the wo_a input transform
(H128(o * suh) / sqrt(128), f16) happen in its registers.
"""
import gen_exl3 as gx
import gen_ds4kv as kv
from gen_ds4attn import HD, NH, WIN, RING, RING_ROW, PACKED, _head

KB = 16
KS = HD + 8
KT = 16 * 16 + 8
PL = 12
RING_STRIDE = "%cringb" if PACKED else "%c1024"
V8, VH = "vector<8xf32>", "vector<16xf16>"


def _both(v, out, ind="    "):
    """%{out} (vector<16xf16>) = [%{v}, the %{v} of lane xor 16]: a WMMA operand row whose K half 8 (lane / 16) .. + 7 each lane
    loaded itself. Lanes 16 .. 31 hold the K halves swapped, so the other operand must be in the same order (_swapped)."""
    s = f"{ind}%{out}_i = vector.bitcast %{v} : vector<8xf16> to vector<4xi32>\n"
    for j in range(4):
        s += (f"{ind}%{out}_e{j} = vector.extract %{out}_i[{j}] : vector<4xi32> -> i32 "
              f"%{out}_x{j}, %{out}_u{j} = kernel.subgroup.shuffle<xor> %{out}_e{j}, %i16, %i32w : i32, i32, i32\n")
    return s + (f"{ind}%{out}_oi = vector.from_elements {', '.join(f'%{out}_x{j}' for j in range(4))} : vector<4xi32> "
                f"%{out}_o = vector.bitcast %{out}_oi : vector<4xi32> to vector<8xf16>\n"
                f"{ind}%{out} = vector.concat<0> %{v}, %{out}_o : vector<8xf16>, vector<8xf16> -> {VH}\n")


def _swapped(v, out, ind="  "):
    """%{out}: %{v} (vector<16xf16>) with its two halves swapped on lanes 16 .. 31."""
    return (f"{ind}%{out}_a = vector.slice %{v}[0] : {VH} -> vector<8xf16> %{out}_b = vector.slice %{v}[8] : {VH} -> vector<8xf16>\n"
            f"{ind}%{out}_s = vector.concat<0> %{out}_b, %{out}_a : vector<8xf16>, vector<8xf16> -> {VH} "
            f"%{out} = scf.select %hi_half, %{out}_s, %{v} : {VH}\n")


def q_fin():
    """grid (t, 8): wave = head; lane l holds values 4 l .. 4 l + 3 of the head's four 128-blocks. q = svh * H128(part) / sqrt(128),
    the last 64 dims rotated by the token's position, as f16."""
    args = [("part", "buffer"), ("svh", "buffer"), ("info", "buffer"), ("hi", "buffer"), ("lo", "buffer"), ("q", "buffer"), ("t", "index")]
    V = "vector<4xf32>"
    s = []
    for b in range(4):
        s.append(f"""  %b{b} = index.constant {b} : index %ph{b} = vector.load %pv[%tok, %head, %b{b}, %lane, %c0] : view<[%t]x{NH}x4x32x4xf16> -> vector<4xf16> %p{b} = vector.extf %ph{b} : vector<4xf16> to {V}
  %sh{b} = vector.load %svv[%head, %b{b}, %lane, %c0] : view<{NH}x4x32x4xf16> -> vector<4xf16> %sf{b} = vector.extf %sh{b} : vector<4xf16> to {V}
""")
    for b in range(4):
        s.append(gx._h128(f"%p{b}", f"ho{b}", "%lane") + f"  %y{b} = vector.mulf %ho{b}, %sf{b} : {V}\n")
    rot = []
    for i in range(2):
        rot.append(f"""    %fr{i} = index.add %fb, %c{i} : index %fi{i} = index.assume %fr{i} [range(%fr{i}, 0, 31)] : index
    %ha{i} = view.load %hv[%pa, %fi{i}, %c0] : view<1024x32x2xf32> -> f32 %hb{i} = view.load %hv[%pa, %fi{i}, %c1] : view<1024x32x2xf32> -> f32
    %la{i} = view.load %lv[%pb, %fi{i}, %c0] : view<1024x32x2xf32> -> f32 %lb{i} = view.load %lv[%pb, %fi{i}, %c1] : view<1024x32x2xf32> -> f32
    %cr0{i} = scalar.mulf %ha{i}, %la{i} : f32 %cr1{i} = scalar.mulf %hb{i}, %lb{i} : f32 %cr{i} = scalar.subf %cr0{i}, %cr1{i} : f32
    %ci0{i} = scalar.mulf %ha{i}, %lb{i} : f32 %ci1{i} = scalar.mulf %hb{i}, %la{i} : f32 %ci{i} = scalar.addf %ci0{i}, %ci1{i} : f32
    %xr{i} = vector.extract %y3[{2 * i}] : {V} -> f32 %xi{i} = vector.extract %y3[{2 * i + 1}] : {V} -> f32
    %r0{i} = scalar.mulf %xr{i}, %cr{i} : f32 %r1{i} = scalar.mulf %xi{i}, %ci{i} : f32 %yr{i} = scalar.subf %r0{i}, %r1{i} : f32
    %s0{i} = scalar.mulf %xr{i}, %ci{i} : f32 %s1{i} = scalar.mulf %xi{i}, %cr{i} : f32 %yi{i} = scalar.addf %s0{i}, %s1{i} : f32
""")
    stores = "".join(f"  %q{b} = vector.fptrunc {'%yt' if b == 3 else f'%y{b}'} : {V} to vector<4xf16>\n"
                     f"  vector.store %q{b}, %qv[%tok, %head, %b{b}, %lane, %c0] : vector<4xf16>, view<[%t]x{NH}x4x32x4xf16>\n" for b in range(4))
    return _head("ds4_q_fin", args, grid="workgroups(%t, %c8, %c1)") + f"""  %grp_r = kernel.workgroup.id<y> : index %grp = index.assume %grp_r [range(%grp_r, 0, 7)] : index
  %head = index.madd %grp, %c8, %wave : index
  %pv = buffer.view %part[%o0] : buffer -> view<[%t]x{NH}x4x32x4xf16>
  %svv = buffer.view %svh[%o0] : buffer -> view<{NH}x4x32x4xf16>
  %qv = buffer.view %q[%o0] : buffer -> view<[%t]x{NH}x4x32x4xf16>
{"".join(s)}  %istail = index.cmp uge, %lane, %c16 : index
  %rotate = scalar.andi %istail, %live : i1
  %yt = scf.if %rotate -> ({V}) {{
    %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
    %c1024 = index.constant 1024 : index %pa = index.div %pos, %c1024 : index %pb = index.rem %pos, %c1024 : index
    %hv = buffer.view %hi[%o0] : buffer -> view<1024x32x2xf32> %lv = buffer.view %lo[%o0] : buffer -> view<1024x32x2xf32>
    %lt = index.sub %lane, %c16 : index %fb = index.mul %lt, %c2 : index
{"".join(rot)}    %rt = vector.from_elements %yr0, %yi0, %yr1, %yi1 : {V}
    scf.yield %rt : {V}
  }} else {{
    scf.yield %y3 : {V}
  }}
{stores}  kernel.return
}}
"""


def _comp_table(ratio):
    """%tab (LDS i64 [512]): arena byte offset of each selected key, resolved by thread li for entry li, so the key loop has no
    dependent global loads (entries past the last point at key 0)."""
    at = kv.comp_at("co", "%sjb", ratio, "  ") if PACKED else """  %cp = index.madd %sjb, %cratio, %crm1 : index
  %co = func.call @ds4_kv_offset(%origins, %row, %cp, %blocks, %plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
"""
    return f"""  %tabb = index.constant 4096 : offset %tabst = buffer.alloca<workgroup> align(16) %tabb : buffer
  %tab = buffer.view %tabst[%o0] : buffer -> view<512xi64>
  %sj = scalar.maxsi %sva, %i0 : i32
  %sjr = index.cast %sj : i32 to index %sjb = index.assume %sjr [range(%sjr, 0, 1048575)] : index
{at}  %co64 = index.cast %co : offset to i64
  view.store %co64, %tab[%li] : i64, view<512xi64>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
"""


def _comp_key(n, kb, ind):
    """%{n} (vector<16xf16>): the lane's 16 values of selected key kb * 16 + wave, clamped to the last one."""
    read = kv.load("comp", n, f"%{n}so", "%lane", ind) if PACKED else f"""{ind}%{n}cv = buffer.view %arena[%{n}so] : buffer -> view<32x16xf16>
{ind}%{n} = vector.load %{n}cv[%lane, %c0] : view<32x16xf16> -> {VH}
"""
    return f"""{ind}%{n}ix = index.madd {kb}, %c16, %wave : index %{n}im = index.min %{n}ix, %clast : index
{ind}%{n}ib = index.assume %{n}im [range(%{n}im, 0, 511)] : index
{ind}%{n}s = view.load %tab[%{n}ib] : view<512xi64> -> i64
{ind}%{n}sb = scalar.assume %{n}s [range(%{n}s, 0, 9223372036854775807)] : i64 %{n}so = index.cast %{n}sb : i64 to offset
{read}"""


def _win_key(n, kb, ind):
    """%{n} (vector<16xf16>): the lane's 16 values of window key kb * 16 + wave, clamped to the last one."""
    read = kv.load("window", f"{n}rk", f"%{n}rof", "%lane", ind + "  ") if PACKED else f"""{ind}  %{n}rv = buffer.view %arena[%{n}rof] : buffer -> view<32x16xf16>
{ind}  %{n}rk = vector.load %{n}rv[%lane, %c0] : view<32x16xf16> -> {VH}
"""
    return f"""{ind}%{n}ix = index.madd {kb}, %c16, %wave : index %{n}im = index.min %{n}ix, %wlast : index
{ind}%{n}wr = index.add %wlo, %{n}im : index %{n}w = index.assume %{n}wr [range(%{n}wr, 0, 1048575)] : index
{ind}%{n}inc = index.cmp uge, %{n}w, %s0 : index
{ind}%{n} = scf.if %{n}inc -> ({VH}) {{
{ind}  %{n}dw = index.sub %{n}w, %s0 : index %{n}ti = index.add %f0, %{n}dw : index
{ind}  %{n}tib = index.assume %{n}ti [range(%{n}ti, 0, 8191)] : index
{ind}  %{n}kf = vector.load %kcv[%{n}tib, %lane, %c0] : view<8192x32x16xf32> -> vector<16xf32>
{ind}  %{n}kh = vector.fptrunc %{n}kf : vector<16xf32> to {VH}
{ind}  scf.yield %{n}kh : {VH}
{ind}}} else {{
{ind}  %{n}rs = index.rem %{n}w, %cring : index %{n}ri = index.add %rbase0, %{n}rs : index
{ind}  %{n}roi = index.madd %{n}ri, {RING_STRIDE}, %ringoff : index
{ind}  %{n}rob = index.assume %{n}roi [range(%{n}roi, 0, 1073741823)] : index %{n}roo = index.cast %{n}rob : index to offset
{ind}  %{n}rof = index.add %slot, %{n}roo : offset
{read}{ind}  scf.yield %{n}rk : {VH}
{ind}}}
"""


def _key_loop(sfx, key, limit, init):
    """The online attention over keys 0 .. limit - 1 of one source (key loads them), from the state init to
    (%m{sfx}, %l{sfx}, %a{sfx}0 .. 7). One block of 16 keys per step; the next block is loaded before the current WMMAs."""
    smma, acc = [], "%init"
    for c in range(8):
        smma.append(f"    %ky{c} = vector.load %kdv[%dc{c}] : view<{HD // 4}xf16> -> vector<8xf16>\n" + _both(f"ky{c}", f"kz{c}")
                    + f"    %kl{c} = vector.fragment<lhs> %kz{c} shape [%c16, %c16] : {VH}\n"
                    f"    %s{c} = vector.mma %kl{c}, %qf{c}, {acc} : {VH}, {VH}, {V8}\n")
        acc = f"%s{c}"
    ssum, cur = [], None
    for j in range(4):
        ssum.append(f"    %sp{j} = vector.load %pr{j}[%c0] : view<8xf32> -> {V8}\n")
        if cur:
            ssum.append(f"    %ss{j} = vector.addf {cur}, %sp{j} : {V8}\n")
        cur = f"%ss{j}" if cur else f"%sp{j}"
    mask = []
    for e in range(8):
        mask.append(f"    %ke{e}c = index.constant {2 * e} : index %ke{e}r = index.add %kbase, %ke{e}c : index %kok{e} = index.cmp ult, %ke{e}r, {limit} : index\n"
                    f"    %se{e}x = vector.extract {cur}[{e}] : {V8} -> f32 %sc{e}x = scalar.mulf %se{e}x, %scale : f32 %sk{e}x = scf.select %kok{e}, %sc{e}x, %neg_big : f32\n")
    omma = []
    for c in range(8):
        omma.append(f"    %tc{c} = index.constant {KT * c} : index %vy{c} = vector.load %tdv[%tc{c}] : view<{KT * 8}xf16> -> vector<8xf16>\n" + _both(f"vy{c}", f"vk{c}")
                    + f"    %vl{c} = vector.fragment<lhs> %vk{c} shape [%c16, %c16] : {VH}\n"
                    f"    %n{c} = vector.mma %vl{c}, %pt, %os{c} : {VH}, {VH}, {V8}\n")
    # the running output is rescaled only when a lane of the wave saw a new maximum: alpha is then exactly 1 elsewhere (exp(0)), and x * 1 = x
    rescale = (f"    %grew = scalar.cmpf one, %alpha, %one_f : f32 %any_grew = kernel.subgroup.vote.any %grew : i1\n"
               f"    {', '.join(f'%os{c}' for c in range(8))} = scf.if %any_grew -> ({', '.join([V8] * 8)}) {{\n"
               + "".join(f"      %r{c} = vector.mulf %a{c}, %alpha_v : {V8}\n" for c in range(8))
               + f"      scf.yield {', '.join(f'%r{c}' for c in range(8))} : {', '.join([V8] * 8)}\n    }} else {{\n"
               f"      scf.yield {', '.join(f'%a{c}' for c in range(8))} : {', '.join([V8] * 8)}\n    }}\n")
    tys = ", ".join(["f32", "f32", VH] + [V8] * 8)
    m0, l0, a0 = init
    tstore = "".join(f"    %kx{j} = vector.extract %kc[{j}] : {VH} -> f16 view.store %kx{j}, %ktv[%lane, %kdc{j}, %wave] : f16, view<32x16x{KB}xf16, %tlay>\n"
                     for j in range(16))
    res = (f"%m{sfx}", f"%l{sfx}", [f"%a{sfx}{c}" for c in range(8)])
    return f"""  %np{sfx} = index.add {limit}, %c15 : index %nblk{sfx} = index.div %np{sfx}, %c16 : index
{key(f"k{sfx}", "%c0", "  ")}  {res[0]}, {res[1]}, %ku{sfx}, {", ".join(res[2])} = scf.for %kb = [%c0 to %nblk{sfx} step %c1](%m = {m0}, %l = {l0}, %kc = %k{sfx}, {", ".join(f"%a{c} = {a0[c]}" for c in range(8))} : {tys}) -> ({tys}) {{
    vector.store %kc, %kview[%wave, %kdim] : {VH}, view<{KB}x{KS}xf16>
{tstore}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %kbn = index.add %kb, %c1 : index
{key("kn", "%kbn", "    ")}{"".join(smma)}    vector.store {acc}, %pw[%c0] : {V8}, view<8xf32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %kb16 = index.mul %kb, %c16 : index %kbase = index.add %kb16, %lhalf : index
{"".join(ssum)}{"".join(mask)}    %sm = vector.from_elements {", ".join(f"%sk{e}x" for e in range(8))} : {V8}
{_softmax()}{rescale}{"".join(omma)}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield %m_new, %l_new, %kn, {", ".join(f"%n{c}" for c in range(8))} : {tys}
  }}
""", res


def _softmax():
    """%pt (rhs fragment [16 keys][16 heads] of f16 p), %m_new, %l_new, %alpha from the masked scores %sm."""
    s = [f"""    %lmax = vector.reduce<maxnumf> %sm, %neg_big : {V8}, f32
    %omax, %omax_u = kernel.subgroup.shuffle<xor> %lmax, %i16, %i32w : f32, i32, i32
    %tmax = scalar.maxnumf %lmax, %omax : f32 %m_new = scalar.maxnumf %m, %tmax : f32
    %m_shift = scalar.subf %m, %m_new : f32 %alpha = scalar.expf<afn> %m_shift : f32
    %m_new_v = vector.splat %m_new : {V8} %shf = vector.subf %sm, %m_new_v : {V8} %p = vector.expf<afn> %shf : {V8}
    %lsum = vector.reduce<addf> %p, %zf : {V8}, f32
"""]
    s.append(f"""    %ph = vector.fptrunc %p : {V8} to vector<8xf16> %phi = vector.bitcast %ph : vector<8xf16> to vector<4xi32>
{"".join(f"    %pi{j} = vector.extract %phi[{j}] : vector<4xi32> -> i32 %po{j}, %pu{j} = kernel.subgroup.shuffle<xor> %pi{j}, %i16, %i32w : i32, i32, i32{chr(10)}" for j in range(4))}    %pqi = vector.from_elements %po0, %po1, %po2, %po3 : vector<4xi32>
    %evi = scf.select %hi_half, %pqi, %phi : vector<4xi32> %odi = scf.select %hi_half, %phi, %pqi : vector<4xi32>
    %evh = vector.bitcast %evi : vector<4xi32> to vector<8xf16> %odh = vector.bitcast %odi : vector<4xi32> to vector<8xf16>
    %pt_h = vector.interleave<0> %evh, %odh : vector<8xf16>, vector<8xf16> -> {VH}
{_swapped("pt_h", "pt_s", "    ")}    %pt = vector.fragment<rhs> %pt_s shape [%c16, %c16] : {VH}
    %osum, %osum_u = kernel.subgroup.shuffle<xor> %lsum, %i16, %i32w : f32, i32, i32 %tsum = scalar.addf %lsum, %osum : f32
    %l_scaled = scalar.mulf %l, %alpha : f32 %l_new = scalar.addf %l_scaled, %tsum : f32
    %alpha_v = vector.splat %alpha : {V8}
""")
    return "".join(s)


def _finish(acc):
    """O^T parts acc (value e of part c: dim 16 c + 2 e + lane / 16 of the wave's 128, head = lane % 16) -> sink factor,
    inverse RoPE of dims 448 .. 511 (wave % 4 = 3), * suh, H128 / sqrt(128), f16 [t][4096] of the head's wo_a slice."""
    s = [f"  %g{c} = vector.mulf {acc[c]}, %facv : {V8}\n" for c in range(8)]
    rot = []
    for c in range(4, 8):
        a = [f"      %tb{c} = index.constant {16 * (c - 4)} : index %th{c} = vector.load %hrv[%tb{c}] : view<64xf32> -> vector<16xf32> %tl{c} = vector.load %lrv[%tb{c}] : view<64xf32> -> vector<16xf32>\n"]
        out = []
        for e in range(8):
            q = f"{c}_{e}"
            a.append(f"""      %ha{q} = vector.extract %th{c}[{2 * e}] : vector<16xf32> -> f32 %hb{q} = vector.extract %th{c}[{2 * e + 1}] : vector<16xf32> -> f32
      %la{q} = vector.extract %tl{c}[{2 * e}] : vector<16xf32> -> f32 %lb{q} = vector.extract %tl{c}[{2 * e + 1}] : vector<16xf32> -> f32
      %cra{q} = scalar.mulf %ha{q}, %la{q} : f32 %crb{q} = scalar.mulf %hb{q}, %lb{q} : f32 %cr{q} = scalar.subf %cra{q}, %crb{q} : f32
      %cia{q} = scalar.mulf %ha{q}, %lb{q} : f32 %cib{q} = scalar.mulf %hb{q}, %la{q} : f32 %cic{q} = scalar.addf %cia{q}, %cib{q} : f32
      %ci{q} = scalar.mulf %cic{q}, %hsign : f32
      %ow{q} = vector.extract %g{c}[{e}] : {V8} -> f32 %ot{q}, %otu{q} = kernel.subgroup.shuffle<xor> %ow{q}, %i16, %i32w : f32, i32, i32
      %ra{q} = scalar.mulf %ow{q}, %cr{q} : f32 %rb{q} = scalar.mulf %ot{q}, %ci{q} : f32 %rr{q} = scalar.addf %ra{q}, %rb{q} : f32
""")
            out.append(f"%rr{q}")
        a.append(f"      %rv{c} = vector.from_elements {', '.join(out)} : {V8}\n")
        rot.append("".join(a))
    v4 = ", ".join([V8] * 4)
    s.append(f"""  %tailw = index.cmp eq, %dq, %c3 : index
  %r4, %r5, %r6, %r7 = scf.if %tailw -> ({v4}) {{
      %pa = index.div %pos, %c1024 : index %pb = index.rem %pos, %c1024 : index
      %hvv = buffer.view %hi[%o0] : buffer -> view<1024x64xf32> %lvv = buffer.view %lo[%o0] : buffer -> view<1024x64xf32>
      %fone = scalar.constant 1.0 : f32 %fneg1 = scalar.constant -1.0 : f32 %hsign = scf.select %hi_half, %fneg1, %fone : f32
{"".join(rot).replace("%hrv[", "%hvv[%pa, ").replace("%lrv[", "%lvv[%pb, ").replace("view<64xf32>", "view<1024x64xf32>")}      scf.yield %rv4, %rv5, %rv6, %rv7 : {v4}
  }} else {{
      scf.yield %g4, %g5, %g6, %g7 : {v4}
  }}
  %hin = index.rem %qhead, %c8 : index %hgrp = index.div %qhead, %c8 : index
  %kc0_q = index.mul %hin, %c512 : index %kc0_r = index.add %kc0_q, %dim0 : index %kc0 = index.assume %kc0_r [range(%kc0_r, 0, 3968)] : index
  %suv = buffer.view %suh[%o0] : buffer -> view<8x4096xf16>
""")
    cur = []
    for c in range(8):
        src = f"%g{c}" if c < 4 else f"%r{c}"
        s.append(f"  %sc{c} = index.add %kc0, %dc{c} : index %sh{c} = vector.load %suv[%hgrp, %sc{c}] : view<8x4096xf16> -> {VH} %sf{c} = vector.extf %sh{c} : {VH} to vector<16xf32>\n")
        for e in range(8):
            s.append(f"  %se{c}_{e} = vector.extract %sf{c}[{2 * e}] : vector<16xf32> -> f32 %so{c}_{e} = vector.extract %sf{c}[{2 * e + 1}] : vector<16xf32> -> f32 "
                     f"%su{c}_{e} = scf.select %hi_half, %so{c}_{e}, %se{c}_{e} : f32\n"
                     f"  %v{c}_{e}a = vector.extract {src}[{e}] : {V8} -> f32 %w{c}_{e}_0 = scalar.mulf %v{c}_{e}a, %su{c}_{e} : f32\n"
                     f"  %wp{c}_{e}, %wu{c}_{e} = kernel.subgroup.shuffle<xor> %w{c}_{e}_0, %i16, %i32w : f32, i32, i32\n"
                     f"  %wa{c}_{e} = scalar.addf %w{c}_{e}_0, %wp{c}_{e} : f32 %wb{c}_{e} = scalar.subf %wp{c}_{e}, %w{c}_{e}_0 : f32 "
                     f"%w{c}_{e}_1 = scf.select %hi_half, %wb{c}_{e}, %wa{c}_{e} : f32\n")
            cur.append(f"%w{c}_{e}_1")
    for st, m in enumerate((1, 2, 4, 8, 16, 32)):
        nxt = list(cur)
        for i in range(64):
            if i & m:
                continue
            a, b = f"%h{st}_{i}", f"%h{st}_{i | m}"
            s.append(f"  {a} = scalar.addf {cur[i]}, {cur[i | m]} : f32 {b} = scalar.subf {cur[i]}, {cur[i | m]} : f32\n")
            nxt[i], nxt[i | m] = a, b
        cur = nxt
    s.append(f"  %had = vector.splatf {gx.HAD!r} : {V8}\n")
    for c in range(8):
        s.append(f"  %hf{c} = vector.from_elements {', '.join(cur[8 * c:8 * c + 8])} : {V8} %hs{c} = vector.mulf %hf{c}, %had : {V8} "
                 f"%hh{c} = vector.fptrunc %hs{c} : {V8} to vector<8xf16> %hi{c}v = vector.bitcast %hh{c} : vector<8xf16> to vector<4xi32>\n")
    for c in range(4):
        d = c + 4
        for j in range(4):
            s.append(f"  %lo{c}_{j} = vector.extract %hi{c}v[{j}] : vector<4xi32> -> i32 %up{c}_{j} = vector.extract %hi{d}v[{j}] : vector<4xi32> -> i32 "
                     f"%sd{c}_{j} = scf.select %hi_half, %lo{c}_{j}, %up{c}_{j} : i32 %kp{c}_{j} = scf.select %hi_half, %up{c}_{j}, %lo{c}_{j} : i32\n"
                     f"  %rc{c}_{j}, %rcu{c}_{j} = kernel.subgroup.shuffle<xor> %sd{c}_{j}, %i16, %i32w : i32, i32, i32\n")
        s.append(f"""  %kv{c}i = vector.from_elements {", ".join(f"%kp{c}_{j}" for j in range(4))} : vector<4xi32> %rv{c}i = vector.from_elements {", ".join(f"%rc{c}_{j}" for j in range(4))} : vector<4xi32>
  %ev{c}i = scf.select %hi_half, %rv{c}i, %kv{c}i : vector<4xi32> %od{c}i = scf.select %hi_half, %kv{c}i, %rv{c}i : vector<4xi32>
  %ev{c} = vector.bitcast %ev{c}i : vector<4xi32> to vector<8xf16> %od{c} = vector.bitcast %od{c}i : vector<4xi32> to vector<8xf16>
  %xo{c} = vector.interleave<0> %ev{c}, %od{c} : vector<8xf16>, vector<8xf16> -> {VH}
""")
    s.append("  %half = index.div %lane, %c16 : index %xkb = index.madd %half, %c64, %kc0 : index\n"
             + "".join(f"  %xkr{c} = index.add %xkb, %dc{c} : index %xk{c} = index.assume %xkr{c} [range(%xkr{c}, 0, 4080)] : index\n" for c in range(4)))
    for g in range(8):
        s.append(f"  %gi{g} = index.constant {g} : index %is{g} = index.cmp eq, %hgrp, %gi{g} : index\n  scf.if %is{g} {{\n    %xv{g} = buffer.view %x{g}[%o0] : buffer -> view<[%t]x4096xf16>\n"
                 + "".join(f"    vector.store %xo{c}, %xv{g}[%tok, %xk{c}] : {VH}, view<[%t]x4096xf16>\n" for c in range(4)) + "  }\n")
    return "".join(s)


def attn_px(ratio):
    args = [(n, "buffer") for n in ("q", "kvc", "info", "meta", "origins", "arena", "sel", "sink", "hi", "lo", "suh")] + \
        [(f"x{g}", "buffer") for g in range(8)] + [(n, "index") for n in ("t", "layer", "plane", "ringoff", "blocks", "pool")]
    count = """  %selv = buffer.view %sel[%o0] : buffer -> view<[%t]x512xi32>
  %sva = view.load %selv[%tok, %li] : view<[%t]x512xi32> -> i32 %oka = scalar.cmpi sge, %sva, %i0 : i32 %oka32 = scalar.extui %oka : i1 to i32
  %nc32 = kernel.workgroup.reduce<addi> %oka32 : i32
  %nc32b = scalar.assume %nc32 [range(%nc32, 0, 512)] : i32 %ncomp = index.cast %nc32b : i32 to index
""" if ratio else ""
    qload = "".join(f"""  %dc{c} = index.constant {16 * c} : index %qd{c}r = index.add %dim0, %dc{c} : index %qd{c} = index.assume %qd{c}r [range(%qd{c}r, 0, {HD - 16})] : index
  %qb{c}c = index.constant {c} : index %qb{c} = index.madd %dq, %c8, %qb{c}c : index
  %qh{c} = vector.load %qv[%tok, %qhead, %qd{c}] : view<[%t]x{NH}x{HD}xf16> -> {VH} %kq{c} = index.add %qd{c}, %half8 : index
{_swapped(f"qh{c}", f"qs{c}")}  %qf{c} = vector.fragment<rhs> %qs{c} shape [%c16, %c16] : {VH}
""" for c in range(8))
    loops, state = _key_loop("w", _win_key, "%nwin", ("%neg_big", "%zf", ["%init"] * 8))
    if ratio:
        comp, state = _key_loop("c", _comp_key, "%ncomp", state)
        loops += _comp_table(ratio) + "  %clast0 = index.max %ncomp, %c1 : index %clast = index.sub %clast0, %c1 : index\n" + comp
    body = _head(f"ds4_attn_px_r{ratio}", args, wg=512)
    return body + f"""  %c512 = index.constant 512 : index %c64 = index.constant 64 : index %c128 = index.constant {WIN} : index %cring = index.constant {RING} : index
  %c1024 = index.constant 1024 : index{f" {RING_STRIDE} = index.constant {RING_ROW} : index" if PACKED else ""} %c15 = index.constant 15 : index
  %neg_big = scalar.constant -1.0e30 : f32 %one_f = scalar.constant 1.0 : f32 %scale = scalar.constant {HD ** -0.5!r} : f32 %zh = vector.splatf 0.0 : {VH}
  %cratio = index.constant {max(ratio, 1)} : index %crm1 = index.constant {max(ratio, 1) - 1} : index
{count}  scf.if %live {{
  %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
  %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
  %span_r = index.cast %span32 : i32 to index %span = index.assume %span_r [range(%span_r, 0, 8191)] : index
  %ohdr = index.constant 16 : offset
  %mv = buffer.view %meta[%ohdr] : buffer -> view<8192x9xi32>
  %st32 = view.load %mv[%span, %c1] : view<8192x9xi32> -> i32 %f032 = view.load %mv[%span, %c4] : view<8192x9xi32> -> i32
  %s0 = index.cast %st32 : i32 to index %f0 = index.cast %f032 : i32 to index
  %pos1 = index.add %pos, %c1 : index %nwin = index.min %pos1, %c128 : index %wlo = index.sub %pos1, %nwin : index
  %slot = func.call @ds4_slot_base(%origins, %row) : (buffer, index) -> (offset)
  %rbase0 = index.mul %layer, %cring : index
  %kcv = buffer.view %kvc[%o0] : buffer -> view<8192x32x16xf32>
  %qv = buffer.view %q[%o0] : buffer -> view<[%t]x{NH}x{HD}xf16>
  %lane16 = index.rem %lane, %c16 : index %hi_half = index.cmp uge, %lane, %c16 : index %lhalf = index.div %lane, %c16 : index %half8 = index.mul %lhalf, %c8 : index
  %hg = index.div %wave, %c4 : index %dq = index.rem %wave, %c4 : index
  %qhead_r = index.madd %hg, %c16, %lane16 : index %qhead = index.assume %qhead_r [range(%qhead_r, 0, {NH - 1})] : index
  %dim0_r = index.mul %dq, %c128 : index %dim0 = index.assume %dim0_r [range(%dim0_r, 0, 384)] : index
{qload}  %kbytes = index.constant {KB * KS * 2} : offset %kst = buffer.alloca<workgroup> align(16) %kbytes : buffer
  %kview = buffer.view %kst[%o0] : buffer -> view<{KB}x{KS}xf16>
  %tbytes = index.constant {32 * KT * 2} : offset %tst = buffer.alloca<workgroup> align(16) %tbytes : buffer
  %ckt = index.constant {KT} : index  %tlay = encoding.layout.strided [%ckt, %c16, %c1] : encoding<layout>
  %ktv = buffer.view %tst[%o0] : buffer -> view<32x16x{KB}xf16, %tlay>
  %pbytes = index.constant {16 * 32 * PL * 4} : offset %pst = buffer.alloca<workgroup> align(16) %pbytes : buffer
  %pone = index.constant {32 * PL * 4} : offset %plane32 = index.constant {PL * 4} : offset
  %plo = index.scale %lane, %plane32 : index, offset -> offset
  %pwb = index.scale %wave, %pone : index, offset -> offset %pwo = index.add %pwb, %plo : offset
  %pw = buffer.view %pst[%pwo] : buffer -> view<8xf32>
  %hg4 = index.mul %hg, %c4 : index
{"".join(f"  %pj{j} = index.constant {j} : index %pi{j}x = index.add %hg4, %pj{j} : index %pob{j} = index.scale %pi{j}x, %pone : index, offset -> offset %pof{j} = index.add %pob{j}, %plo : offset %pr{j} = buffer.view %pst[%pof{j}] : buffer -> view<8xf32>{chr(10)}" for j in range(4))}  %kdim = index.mul %lane, %c16 : index
  %cks = index.constant {KS} : index %two = index.constant 2 : offset %kdr = index.mul %lane16, %cks : index %kdb = index.add %dim0, %half8 : index %kde = index.add %kdr, %kdb : index
  %kdo = index.scale %kde, %two : index, offset -> offset %kdv = buffer.view %kst[%kdo] : buffer -> view<{HD // 4}xf16>
  %dq8 = index.mul %dq, %c8 : index %tdr = index.mul %dq8, %ckt : index %tdl = index.madd %lane16, %c16, %half8 : index %tde = index.add %tdr, %tdl : index
  %tdo = index.scale %tde, %two : index, offset -> offset %tdv = buffer.view %tst[%tdo] : buffer -> view<{KT * 8}xf16>
{"".join(f"  %kdc{j} = index.constant {j} : index{chr(10)}" for j in range(16))}  %zero8 = vector.splatf 0.0 : {V8} %init = vector.fragment<init> %zero8 shape [%c16, %c16] : {V8}
  %wlast = index.sub %nwin, %c1 : index
{loops}  %skv = buffer.view %sink[%o0] : buffer -> view<{NH}xf32>
  %sk = view.load %skv[%qhead] : view<{NH}xf32> -> f32
  %mf = scalar.maxnumf {state[0]}, %sk : f32
  %d1 = scalar.subf {state[0]}, %mf : f32 %a1x = scalar.expf<afn> %d1 : f32
  %d2 = scalar.subf %sk, %mf : f32 %a2x = scalar.expf<afn> %d2 : f32
  %lsc = scalar.mulf {state[1]}, %a1x : f32 %den = scalar.addf %lsc, %a2x : f32
  %fac = scalar.divf %a1x, %den : f32 %facv = vector.splat %fac : {V8}
{_finish(state[2])}  }}
  kernel.return
}}
"""


def attn_px_tail(ratio):
    """attn_px over packed span tails (gen_ds4tail.py): the window starts at the record's word 7."""
    n = f"ds4_attn_px_r{ratio}"
    s = attn_px(ratio).replace(f'"{n}"', f'"{n}_tail"').replace(f"@{n}(", f"@{n}_tail(")
    old = "%nwin = index.min %pos1, %c128 : index"
    assert s.count(old) == 1
    return s.replace(old, "%low32 = view.load %mv[%span, 7] : view<8192x9xi32> -> i32 %low_r = index.cast %low32 : i32 to index "
                          "%low_m = index.min %low_r, %pos : index %low = index.assume %low_m [range(%low_m, 0, 1048575)] : index "
                          "%seen = index.sub %pos1, %low : index %nwin_m = index.min %seen, %c128 : index %nwin = index.assume %nwin_m [range(%nwin_m, 1, 128)] : index")


def library():
    return q_fin() + attn_px(0) + attn_px(1) + attn_px(2) + attn_px_tail(1)
