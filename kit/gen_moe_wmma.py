"""choice moe.decode.wmma (MOE_WMMA, opt-in, gfx11 program sets only): the decode expert matvecs as f16 WMMA over the routed rows.

Port of the hand-built UD-XL package's routed-expert decode kernels (sawansri; their headers credit Gufo for the zero-shuffle WMMA
pairs and the inline dedup). Per workgroup 64 lanes; every lane owns one output row of the expert's weight (one column of the
WMMA B operand: the 16 weights of its row at k..k+15, dequantized in registers to f16 with the format's f16 scale and offset),
the A operand is the routed activation rows staged in LDS as f16. A gfx11 wave32 WMMA takes B per half-wave, so lanes 16-31 hold
16 other rows: one wave covers 32 rows of the weight with no shuffle, and the A row of lane l is activation row (l % 16) / 2, so
accumulator element i is activation row i's dot product in both halves (4 rows per WMMA for gate/up, 8 for down).

  g_moe_wgu_<fmt>_k<K>: wave 0 the gate rows, wave 1 the same up rows; act[a, r] = silu(gate) * up (f32), workgroups
                        (N / 32, assignments).
  g_moe_wdn_<fmt>_k<K>: both waves down rows (64 per workgroup); ys[a, r] (f32), workgroups (N / 64, assignments).

Assignments that share an expert run once per weight read: gen_moe.dd_scan's dedup (MOE_DD_M per owner), padding rows of the
verify epoch (%info word 2 = 0) own nothing (moe.decode.dedup_live). Inputs: gate/up the f32 hidden rows %h (no int8 quantize),
down the f32 gate/up output %act. Numerics move against the int8 path (f16 weights and activations, f32 accumulation in
k-ascending 16-wide WMMA steps). Formats: q4_k, q5_k, q6_k, q8_0 (8 blocks of f16 d + 32 int8 per 256 values; the codes are
only 2-byte aligned, read as view<16xi8> like gen_gemm's iq4_nl). MOE_WMMA=1: every such kernel; else a comma list of modes or
mode:format entries (gu, dn, gu:q5_k)."""
import os

import gen_moe as GM

FMTS = ("q4_k", "q5_k", "q6_k", "q8_0")
SBB = {"q4_k": 144, "q5_k": 176, "q6_k": 210, "q8_0": 272}   # bytes per 256 values (q8_0: 8 blocks of 34)
ROWS = {"gu": 4, "dn": 8}   # activation rows per WMMA pass


def on(mode, fmt, act=None):
    """Whether expert matvec (mode 'gu' / 'dn', weight format fmt) runs as the WMMA kernel. act: the experts' activation
    (None / "silu", "gelu", or cfg moe.act); the gate/up kernel computes silu(gate) * up only."""
    import gen_gemm_rdna4
    v = os.environ.get("MOE_WMMA", "0").strip().lower()
    if v in ("", "0", "false", "no", "off") or fmt not in FMTS or gen_gemm_rdna4.enabled():   # the gfx11 half-wave B layout only
        return False
    if v not in ("1", "true", "yes", "on"):
        items = {x.strip() for x in v.split(",")}
        if mode not in items and f"{mode}:{fmt}" not in items:
            return False
    assert mode != "gu" or act in (None, "silu"), \
        f"MOE_WMMA's gate/up kernel computes silu(gate) * up only; this model's expert activation is {act!r} (unset MOE_WMMA or use dn)"
    # the dedup scan (gen_moe.dd_scan) covers DEDUP_T tokens: NO_GEMM keeps larger epochs on the matvecs, whose later tokens would go unwritten
    assert not os.environ.get("NO_GEMM"), "MOE_WMMA needs the GEMM epochs at 64+ tokens (unset NO_GEMM or MOE_WMMA)"
    return True


def name(mode, fmt, K):
    return f"g_moe_w{mode}_{fmt}_k{K}"


def _wmma(rows, K, xr, k, w, acc, out):
    """acc + A(rows of the LDS activations at k..k+15, row xr) x B(w)."""
    return f"""  %{out}_a = vector.load %xv[{xr}, {k}] : view<{rows}x{K}xf16> -> vector<16xf16>
  %{out}_l = vector.fragment<lhs> %{out}_a shape [%c16, %c16] : vector<16xf16>
  %{out}_r = vector.fragment<rhs> {w} shape [%c16, %c16] : vector<16xf16>
  %{out}_i = vector.fragment<init> {acc} shape [%c16, %c16] : vector<8xf32>
  %{out} = vector.mma %{out}_l, %{out}_r, %{out}_i : vector<16xf16>, vector<16xf16>, vector<8xf32>
"""


def sblk(fmt, rows, K):
    """func @g_wm_<fmt>_r<rows>_k<K>(x_lds, xr, w, origin of the row's superblock sb, sb, acc) -> acc: one superblock's 16 WMMA steps."""
    fn = f"g_wm_{fmt}_r{rows}_k{K}"
    head = f"""func.def inline @{fn}(%x_lds: buffer, %xr: index, %w: buffer, %bo: offset, %sb: index, %acc: vector<8xf32>) -> (vector<8xf32>) {{
  %o0 = index.constant 0 : offset
  %xv = buffer.view %x_lds[%o0] : buffer -> view<{rows}x{K}xf16>
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %c16 = index.constant 16 : index
  %c64 = index.constant 64 : index
  %c256 = index.constant 256 : index
  %k_sb = index.mul %sb, %c256 : index
"""
    if fmt in ("q4_k", "q5_k"):
        q5 = fmt == "q5_k"
        qs0 = 48 if q5 else 16
        L = [head, f"""  %b16 = index.constant 16 : offset
  %b32 = index.constant 32 : offset
  %bqs = index.constant {qs0} : offset
  %hv = buffer.view %w[%bo] : buffer -> view<4xi32>
  %hdr = vector.load %hv[0] : view<4xi32> -> vector<4xi32>
  %nmask = vector.splati 252645135 : vector<4xi32>
  %four = vector.splati 4 : vector<4xi32>
"""]
        if q5:
            L.append("""  %ho0 = index.add %bo, %b16 : offset
  %ho1 = index.add %bo, %b32 : offset
  %hv0 = buffer.view %w[%ho0] : buffer -> view<4xi32>
  %hv1 = buffer.view %w[%ho1] : buffer -> view<4xi32>
  %qh0 = vector.load %hv0[0] : view<4xi32> -> vector<4xi32>
  %qh1 = vector.load %hv1[0] : view<4xi32> -> vector<4xi32>
  %omask = vector.splati 16843009 : vector<4xi32>
""")
        L.append("""  %qs_base = index.add %bo, %bqs : offset
  %res = scf.for %pg = [%c0 to %c4 step %c1](%pa = %acc : vector<8xf32>) -> (vector<8xf32>) pipeline(%c2) {
    %poff = index.scale %pg, %b32 : index, offset -> offset
    %p0o = index.add %qs_base, %poff : offset
    %p1o = index.add %p0o, %b16 : offset
    %v0 = buffer.view %w[%p0o] : buffer -> view<4xi32>
    %v1 = buffer.view %w[%p1o] : buffer -> view<4xi32>
    %q0 = vector.load %v0[0] : view<4xi32> -> vector<4xi32>
    %q1 = vector.load %v1[0] : view<4xi32> -> vector<4xi32>
    %g_ev = index.mul %pg, %c2 : index
    %g_od = index.add %g_ev, %c1 : index
    %kp = index.madd %pg, %c64, %k_sb : index
""")
        body = []
        for j, (q, part, g) in enumerate((("q0", 0, "ev"), ("q1", 0, "ev"), ("q0", 1, "od"), ("q1", 1, "od"))):
            if j in (0, 2):
                body.append(f"""  %s_{g}, %m_{g} = func.call @g_k_metadata(%hdr, %g_{g}) : (vector<4xi32>, index) -> (f32, f32)
  %b_{g} = scalar.negf %m_{g} : f32
  %sh_{g} = scalar.fptrunc %s_{g} : f32 to f16
  %bh_{g} = scalar.fptrunc %b_{g} : f32 to f16
  %sv_{g} = vector.splat %sh_{g} : vector<16xf16>
  %bv_{g} = vector.splat %bh_{g} : vector<16xf16>
""")
            src = f"%{q}"
            if part:
                body.append(f"  %sh{j} = vector.shrui {src}, %four : vector<4xi32>\n")
                src = f"%sh{j}"
            body.append(f"  %lo{j} = vector.andi {src}, %nmask : vector<4xi32>\n")
            wd = f"%lo{j}"
            if q5:   # high bit of group g: bit g of qh bytes 0..15 (first 16 values) / 16..31
                body.append(f"""  %gi{j} = index.cast %g_{g} : index to i32
  %gv{j} = vector.splat %gi{j} : vector<4xi32>
  %hs{j} = vector.shrui %qh{j % 2}, %gv{j} : vector<4xi32>
  %hb{j} = vector.andi %hs{j}, %omask : vector<4xi32>
  %hh{j} = vector.shli %hb{j}, %four : vector<4xi32>
  %cw{j} = vector.ori %lo{j}, %hh{j} : vector<4xi32>
""")
                wd = f"%cw{j}"
            body.append(f"""  %by{j} = vector.bitcast {wd} : vector<4xi32> to vector<16xi8>
  %cf{j} = vector.uitofp %by{j} : vector<16xi8> to vector<16xf16>
  %w{j} = vector.fmaf %cf{j}, %sv_{g}, %bv_{g} : vector<16xf16>
  %k{j} = index.add %kp, %c{16 * j if j else 0}_k : index
""")
            body.append(_wmma(rows, K, "%xr", f"%k{j}", f"%w{j}", "%pa" if j == 0 else f"%d{j - 1}", f"d{j}"))
        consts = "".join(f"  %c{16 * j}_k = index.constant {16 * j} : index\n" for j in range(1, 4)) + "  %c0_k = index.constant 0 : index\n"
        L.append("\n".join("  " + ln if ln else ln for ln in (consts + "".join(body)).split("\n")))
        L.append("""    scf.yield %d3 : vector<8xf32>
  }
  func.return %res : vector<8xf32>
}
""")
        return "".join(L)
    if fmt == "q8_0":   # 8 blocks [d f16, 32 x i8]; block b, half h: values 32b + 16h .. +15, codes at 34b + 2 + 16h
        L = [head, """  %b2 = index.constant 2 : offset
  %b18 = index.constant 18 : offset
  %b34 = index.constant 34 : offset
  %c8 = index.constant 8 : index
  %c32 = index.constant 32 : index
  %res = scf.for %bk = [%c0 to %c8 step %c1](%sa = %acc : vector<8xf32>) -> (vector<8xf32>) unroll schedule(linear) {
    %bk_add = index.scale %bk, %b34 : index, offset -> offset
    %bk_o = index.add %bo, %bk_add : offset
    %q0_o = index.add %bk_o, %b2 : offset
    %q1_o = index.add %bk_o, %b18 : offset
    %dv = buffer.view %w[%bk_o] : buffer -> view<1xf16>
    %vq0 = buffer.view %w[%q0_o] : buffer -> view<16xi8>
    %vq1 = buffer.view %w[%q1_o] : buffer -> view<16xi8>
    %dh = view.load %dv[0] : view<1xf16> -> f16
    %q0 = vector.load %vq0[0] : view<16xi8> -> vector<16xi8>
    %q1 = vector.load %vq1[0] : view<16xi8> -> vector<16xi8>
    %dsv = vector.splat %dh : vector<16xf16>
    %kb = index.madd %bk, %c32, %k_sb : index
    %k1 = index.add %kb, %c16 : index
    %cf0 = vector.sitofp %q0 : vector<16xi8> to vector<16xf16>
    %cf1 = vector.sitofp %q1 : vector<16xi8> to vector<16xf16>
    %w0 = vector.mulf %cf0, %dsv : vector<16xf16>
    %w1 = vector.mulf %cf1, %dsv : vector<16xf16>
"""]
        body = _wmma(rows, K, "%xr", "%kb", "%w0", "%sa", "d0") + _wmma(rows, K, "%xr", "%k1", "%w1", "%d0", "d1")
        L.append("\n".join("  " + ln if ln else ln for ln in body.split("\n")))
        L.append("""    scf.yield %d1 : vector<8xf32>
  }
  func.return %res : vector<8xf32>
}
""")
        return "".join(L)
    # q6_k: ql[128], qh[64], scales[16] i8, d f16; two halves of 128 values, 8 steps each (live UD-XL order)
    L = [head, """  %b16 = index.constant 16 : offset
  %b32 = index.constant 32 : offset
  %b48 = index.constant 48 : offset
  %b64 = index.constant 64 : offset
  %b128 = index.constant 128 : offset
  %b192 = index.constant 192 : offset
  %b208 = index.constant 208 : offset
  %c128 = index.constant 128 : index
  %c8 = index.constant 8 : index
  %sc_o = index.add %bo, %b192 : offset
  %d_o = index.add %bo, %b208 : offset
  %scv = buffer.view %w[%sc_o] : buffer -> view<4xi32>
  %scw = vector.load %scv[0] : view<4xi32> -> vector<4xi32>
  %scs = vector.bitcast %scw : vector<4xi32> to vector<16xi8>
  %dv = buffer.view %w[%d_o] : buffer -> view<1xf16>
  %dh = view.load %dv[0] : view<1xf16> -> f16
  %d = scalar.extf %dh : f16 to f32
  %qh_root = index.add %bo, %b128 : offset
  %m15 = vector.splati 252645135 : vector<4xi32>
  %m3 = vector.splati 50529027 : vector<4xi32>
  %four = vector.splati 4 : vector<4xi32>
  %n32 = scalar.constant -32.0 : f32
  %res = scf.for %hf = [%c0 to %c2 step %c1](%sa = %acc : vector<8xf32>) -> (vector<8xf32>) unroll schedule(linear) {
    %ql_add = index.scale %hf, %b64 : index, offset -> offset
    %ql_h = index.add %bo, %ql_add : offset
    %qh_add = index.scale %hf, %b32 : index, offset -> offset
    %qh_h = index.add %qh_root, %qh_add : offset
    %ql1_o = index.add %ql_h, %b16 : offset
    %ql2_o = index.add %ql_h, %b32 : offset
    %ql3_o = index.add %ql_h, %b48 : offset
    %qh1_o = index.add %qh_h, %b16 : offset
    %vql0 = buffer.view %w[%ql_h] : buffer -> view<4xi32>
    %vql1 = buffer.view %w[%ql1_o] : buffer -> view<4xi32>
    %vql2 = buffer.view %w[%ql2_o] : buffer -> view<4xi32>
    %vql3 = buffer.view %w[%ql3_o] : buffer -> view<4xi32>
    %vqh0 = buffer.view %w[%qh_h] : buffer -> view<4xi32>
    %vqh1 = buffer.view %w[%qh1_o] : buffer -> view<4xi32>
    %ql0 = vector.load %vql0[0] : view<4xi32> -> vector<4xi32>
    %ql1 = vector.load %vql1[0] : view<4xi32> -> vector<4xi32>
    %ql2 = vector.load %vql2[0] : view<4xi32> -> vector<4xi32>
    %ql3 = vector.load %vql3[0] : view<4xi32> -> vector<4xi32>
    %qh0 = vector.load %vqh0[0] : view<4xi32> -> vector<4xi32>
    %qh1 = vector.load %vqh1[0] : view<4xi32> -> vector<4xi32>
    %kh = index.madd %hf, %c128, %k_sb : index
    %scb = index.mul %hf, %c8 : index
"""]
    body = []
    # step j: values j*16..j*16+15 of the half: ql word set, low shift, qh word set, high shift (ggml dequantize_row_q6_K)
    for j, (ql, shl, qh, shh) in enumerate(((0, 0, 0, 0), (1, 0, 1, 0), (2, 0, 0, 2), (3, 0, 1, 2), (0, 4, 0, 4), (1, 4, 1, 4), (2, 4, 0, 6), (3, 4, 1, 6))):
        body.append(f"""  %sci{j}_c = index.constant {j} : index
  %sci{j} = index.add %scb, %sci{j}_c : index
  %sc{j} = vector.extract %scs[%sci{j}] : vector<16xi8> -> i8
  %scf{j} = scalar.sitofp %sc{j} : i8 to f32
  %sf{j} = scalar.mulf %scf{j}, %d : f32
  %bf{j} = scalar.mulf %sf{j}, %n32 : f32
  %sh{j} = scalar.fptrunc %sf{j} : f32 to f16
  %bh{j} = scalar.fptrunc %bf{j} : f32 to f16
  %sv{j} = vector.splat %sh{j} : vector<16xf16>
  %bv{j} = vector.splat %bh{j} : vector<16xf16>
""")
        lo = f"%ql{ql}"
        if shl:
            body.append(f"  %qls{j} = vector.shrui %ql{ql}, %four : vector<4xi32>\n")
            lo = f"%qls{j}"
        hi = f"%qh{qh}"
        if shh:
            body.append(f"""  %shh{j} = vector.splati {shh} : vector<4xi32>
  %qhs{j} = vector.shrui %qh{qh}, %shh{j} : vector<4xi32>
""")
            hi = f"%qhs{j}"
        body.append(f"""  %lo{j} = vector.andi {lo}, %m15 : vector<4xi32>
  %h2{j} = vector.andi {hi}, %m3 : vector<4xi32>
  %hi{j} = vector.shli %h2{j}, %four : vector<4xi32>
  %cw{j} = vector.ori %lo{j}, %hi{j} : vector<4xi32>
  %by{j} = vector.bitcast %cw{j} : vector<4xi32> to vector<16xi8>
  %cf{j} = vector.uitofp %by{j} : vector<16xi8> to vector<16xf16>
  %w{j} = vector.fmaf %cf{j}, %sv{j}, %bv{j} : vector<16xf16>
  %k{j}_c = index.constant {16 * j} : index
  %k{j} = index.add %kh, %k{j}_c : index
""")
        body.append(_wmma(rows, K, "%xr", f"%k{j}", f"%w{j}", "%sa" if j == 0 else f"%d{j - 1}", f"d{j}"))
    L.append("\n".join("  " + ln if ln else ln for ln in "".join(body).split("\n")))
    L.append("""    scf.yield %d7 : vector<8xf32>
  }
  func.return %res : vector<8xf32>
}
""")
    return "".join(L)


DYN = os.environ.get("MOE_WMMA_DYN", "0") == "1"   # choice moe.decode.wmma_dyn (opt-in)


def kernel(fmt, K, N, E, KU, mode):
    """g_moe_wgu_<fmt>_k<K> (mode gu: K = hidden, N = ffn) or g_moe_wdn_<fmt>_k<K> (mode dn: K = ffn, N = hidden); launch
    [%n, %tokens](%n, %tokens = assignments, %ids, %x f32 rows, %w (, %w2), %y f32 [assignments, N], %info)."""
    assert fmt in FMTS and K % 256 == 0
    R = ROWS[mode]
    MM = GM.DEDUP_M
    cols = 32 if mode == "gu" else 64   # weight rows per workgroup
    assert N % cols == 0
    nm = name(mode, fmt, K)
    rb = SBB[fmt] * (K // 256)
    xrows = "%ntok" if mode == "gu" else "%tokens"   # gate/up: the token's hidden row; down: the assignment's act row
    wargs = "%wg: buffer, %wu: buffer" if mode == "gu" else "%w: buffer"
    L = [f"""
kernel.def export("{nm}") @{nm}(%n: index, %tokens: index) {{
  %c1 = index.constant 1 : index
  %c64 = index.constant 64 : index
  %ccols = index.constant {cols} : index
  %blocks = index.div %n, %ccols : index
  kernel.launch.config workgroups(%blocks, %tokens, %c1) workgroup_size(%c64, %c1, %c1) : index
}} launch(%n_arg: index, %tokens_arg: index, %ids: buffer, %x: buffer, {wargs}, %y: buffer, %info: buffer) {{
  %n = index.assume %n_arg [range(%n_arg, {cols}, 262144), multiple_of(%n_arg, {cols})] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 65536)] : index
  %blk = kernel.workgroup.id<x> : index
  %a_id = kernel.workgroup.id<y> : index
  %a = index.assume %a_id [lt(%a_id, %tokens)] : index
  %tid_v = kernel.workitem.id<x> : index
  %tid = index.assume %tid_v [range(%tid_v, 0, 63)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 1)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c8 = index.constant 8 : index
  %ccols = index.constant {cols} : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %cR = index.constant {R} : index
  %cKU = index.constant {KU} : index
  %cMM = index.constant {MM} : index
  %c0_i32 = scalar.constant 0 : i32
  %cE1_i32 = scalar.constant {E - 1} : i32
  %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]xi32>
  %eid = view.load %ids_view[%a] : view<[%tokens]xi32> -> i32
  %elo = scalar.maxsi %eid, %c0_i32 : i32
  %ehi = scalar.minsi %elo, %cE1_i32 : i32
  %eb32 = scalar.assume %ehi [range(%ehi, 0, {E - 1})] : i32
  %e = index.cast %eb32 : i32 to index
  %lst_bytes = index.constant {MM * 4} : offset
  %lst = buffer.alloca<workgroup> align(16) %lst_bytes : buffer
  %lv = buffer.view %lst[%zero] : buffer -> view<{MM}xi32>
  %ntok_v = index.div %tokens, %cKU : index
  %ntok = index.assume %ntok_v [range(%ntok_v, 0, 8191)] : index
  %my_tok = index.div %a, %cKU : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%ntok]x4xi32>
  %my_tokb = index.assume %my_tok [lt(%my_tok, %ntok)] : index
  %my_lw = view.load %info_view[%my_tokb, 2] : view<[%ntok]x4xi32> -> i32
  %my_live = scalar.cmpi ne, %my_lw, %c0_i32 : i32
  %wave0 = index.cmp eq, %wave, %c0 : index
  %cm1_i32 = scalar.constant -1 : i32
  %c1_i32 = scalar.constant 1 : i32
  %cMM_i32 = scalar.constant {MM} : i32"""]
    L += GM.dd_scan(MM, True)
    xb = R * K * 2
    if DYN:   # moe.decode.wmma_dyn: %mcount broadcast through workgroup memory; the chunk loop runs ceil(mcount / R) passes
        L.append("""  %mcs_bytes = index.constant 16 : offset
  %mcs = buffer.alloca<workgroup> align(16) %mcs_bytes : buffer
  %mcs_v = buffer.view %mcs[%zero] : buffer -> view<4xi32>
  %mcs_t0 = index.cmp eq, %tid, %c0 : index
  scf.if %mcs_t0 {
    %mcs_w = index.cast %mcount : index to i32
    view.store %mcs_w, %mcs_v[0] : i32, view<4xi32>
  }
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %mcu32 = view.load %mcs_v[0] : view<4xi32> -> i32
  %mcu_b = scalar.assume %mcu32 [range(%mcu32, 0, 64)] : i32
  %mcu = index.cast %mcu_b : i32 to index""")
    L.append(f"""  // every workgroup runs the chunk loop (its barriers need uniform control); a chunk past %mcount does no work
    %x_bytes = index.constant {xb} : offset
    %x_lds = buffer.alloca<workgroup> align(16) %x_bytes : buffer
    %xv16 = buffer.view %x_lds[%zero] : buffer -> view<{R}x{K}xf16>
    %lid = index.rem %lane, %c16 : index
    %xr_v = index.div %lid, %c2 : index
    %xr_in = index.cmp ult, %xr_v, %cR : index
    %xr_s = scf.select %xr_in, %xr_v, %c0 : index
    %xr = index.assume %xr_s [range(%xr_s, 0, {R - 1})] : index
    %row_base = index.mul %blk, %ccols : index""")
    if mode == "gu":
        L.append(f"""    %row_v = index.add %row_base, %lane : index
    %w_buf = scf.select %wave0, %wg, %wu : buffer""")
    else:
        L.append("""    %wrow = index.madd %wave, %c32, %row_base : index
    %row_v = index.add %wrow, %lane : index""")
    L.append(f"""    %row = index.assume %row_v [lt(%row_v, %n)] : index
    %erow = index.madd %e, %n, %row : index
    %row_bytes = index.constant {rb} : offset
    %w_orig = index.scale %erow, %row_bytes : index, offset -> offset
    %x_view = buffer.view %x[%zero] : buffer -> view<[{xrows}]x{K}xf32>
    %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x[%n]xf32>
    %z8 = vector.splatf 0.0 : vector<8xf32>
    %k_start = index.mul %tid, %c8 : index
    %k_step = index.constant 512 : index
    %sbs = index.constant {K // 256} : index
    %sb_bytes = index.constant {SBB[fmt]} : offset
    scf.for %cb = [%c0 to {'%mcu' if DYN else '%cMM'} step %cR] {{
      %has = index.cmp ult, %cb, %mcount : index
      %mc_hi = index.max %mcount, %cb : index
      %crem = index.sub %mc_hi, %cb : index
      %chunk = index.min %crem, %cR : index
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.for %ri = [%c0 to %chunk step %c1] {{
        %li_v = index.add %cb, %ri : index
        %li = index.assume %li_v [range(%li_v, 0, {MM - 1})] : index
        %ar32 = view.load %lv[%li] : view<{MM}xi32> -> i32
        %ar_i = index.cast %ar32 : i32 to index
        %ar = index.assume %ar_i [range(%ar_i, 0, 65535), lt(%ar_i, %tokens)] : index""")
    if mode == "gu":
        L.append("""        %xt_v = index.div %ar, %cKU : index
        %xt = index.assume %xt_v [lt(%xt_v, %ntok)] : index""")
    else:
        L.append("        %xt = index.assume %ar [lt(%ar, %tokens)] : index")
    L.append(f"""        %rib = index.assume %ri [range(%ri, 0, {R - 1})] : index
        scf.for %k = [%k_start to %c{K}_k step %k_step] {{
          %kb = index.assume %k [range(%k, 0, {K - 8}), multiple_of(%k, 8)] : index
          %vf = vector.load %x_view[%xt, %kb] : view<[{xrows}]x{K}xf32> -> vector<8xf32>
          %vh = vector.fptrunc %vf : vector<8xf32> to vector<8xf16>
          vector.store %vh, %xv16[%rib, %kb] : vector<8xf16>, view<{R}x{K}xf16>
        }}
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %acc = scf.if %has -> (vector<8xf32>) {{
      %acc_k = scf.for %sb = [%c0 to %sbs step %c1](%sa = %z8 : vector<8xf32>) -> (vector<8xf32>) {{
        %sbo = index.scale %sb, %sb_bytes : index, offset -> offset
        %bo = index.add %w_orig, %sbo : offset
        %na = func.call @g_wm_{fmt}_r{R}_k{K}(%x_lds, %xr, {"%w_buf" if mode == "gu" else "%w"}, %bo, %sb, %sa) : (buffer, index, buffer, offset, index, vector<8xf32>) -> (vector<8xf32>)
        scf.yield %na : vector<8xf32>
      }}
      scf.yield %acc_k : vector<8xf32>
      }} else {{
        scf.yield %z8 : vector<8xf32>
      }}""")
    if mode == "gu":   # up rows (wave 1) handed to wave 0 through the (now free) activation LDS
        L.append(f"""      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %up_v = buffer.view %x_lds[%zero] : buffer -> view<{R}x32xf32>
      %wave1 = index.cmp eq, %wave, %c1 : index
      scf.if %wave1 {{
        scf.for %ri = [%c0 to %cR step %c1] unroll schedule(linear) {{
          %rr = index.assume %ri [range(%ri, 0, {R - 1})] : index
          %uv = vector.extract %acc[%rr] : vector<8xf32> -> f32
          view.store %uv, %up_v[%rr, %lane] : f32, view<{R}x32xf32>
        }}
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)""")
    L.append(f"""      scf.if {"%wave0" if mode == "gu" else "%c1_i1"} {{
        scf.for %ri = [%c0 to %cR step %c1] unroll schedule(linear) {{
          %ok = index.cmp ult, %ri, %chunk : index
          scf.if %ok {{
            %rr = index.assume %ri [range(%ri, 0, {R - 1})] : index
            %oi_v = index.add %cb, %ri : index
            %oi = index.assume %oi_v [range(%oi_v, 0, {MM - 1})] : index
            %oa32 = view.load %lv[%oi] : view<{MM}xi32> -> i32
            %oa_i = index.cast %oa32 : i32 to index
            %oa = index.assume %oa_i [range(%oa_i, 0, 65535), lt(%oa_i, %tokens)] : index
            %t0 = vector.extract %acc[%rr] : vector<8xf32> -> f32""")
    if mode == "gu":
        L.append(f"""            %t1 = view.load %up_v[%rr, %lane] : view<{R}x32xf32> -> f32
            %silu = scalar.siluf<afn> %t0 : f32
            %value = scalar.mulf %silu, %t1 : f32""")
    else:
        L.append("            %value = scalar.addf %t0, %zero_f : f32")
    L.append("""            view.store %value, %y_view[%oa, %row] : f32, view<[%tokens]x[%n]xf32>
          }
        }
      }
    }
  kernel.return
}
""")
    t = "\n".join(L)
    t = t.replace(f"%c{K}_k", f"%cK_end")
    t = t.replace("    %sb_bytes = ", f"    %cK_end = index.constant {K} : index\n    %sb_bytes = ", 1)
    if mode == "dn":
        t = t.replace("  %cMM_i32 = scalar.constant", "  %c1_i1 = scalar.constant true : i1\n  %zero_f = scalar.constant 0.0 : f32\n  %cMM_i32 = scalar.constant", 1)
    return t


def kernels(used, E, KU):
    """The WMMA expert kernels for USED (fmt, K, N, mode) and their per-format superblock helpers."""
    parts, fns = [], set()
    for fmt, K, N, mode in sorted(used):
        fns.add((fmt, ROWS[mode], K))
        parts.append(kernel(fmt, K, N, E, KU, mode))
    return "".join(sblk(f, r, K) + "\n" for f, r, K in sorted(fns)) + "".join(parts)
