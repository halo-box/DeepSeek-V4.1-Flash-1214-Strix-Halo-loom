"""Weight-stationary routed-expert prefill (choice moe.prefill.ws128, MOE_WS128, opt-in; needs moe.prefill.f16_chain).

Three kernels replace g_moe_bucket + g_moe_ggu_*_f16o + g_moe_gdn_*_f16o of the GEMM epochs:
- g_moe_ws_records: the live assignments a = t*KU + k bucketed into records of up to 128 routes of one expert
  ([expert, live, route ids...]; header word 0 = record count) and pos[a] = a (live) or -1 (padding token), so
  g_moe_combine_sorted16 reads the expert rows in route order.
- g_moe_wsgu_<fmt>_k<H>: one workgroup per (record, 64 output columns): 128 routes x (64 gate + 64 up) columns, each
  wave owning 8 gate + 8 up weight rows as one 16-column WMMA operand. The weight superblocks are streamed from memory
  straight into registers (no weight LDS): each half-wave decodes the 16 values of a 32-group it reads and a xor-16
  shuffle hands the other half-wave its 16 (both half-waves of a wave32 WMMA operand hold the same values). Only the
  activations are staged in LDS (one K64 panel of 128 gathered f16 rows, [8 chunks][129 rows][8], prefetched one panel
  ahead). Epilogue silu(g * inv) * (u * inv) rounded to f16, written to act16[route].
- g_moe_wsdn_<fmt>_k<FE>: 128 routes x 128 hidden columns per workgroup (8 waves x 16 weight rows), Q4_K / Q6_K
  superblocks in registers, the f16 expert rows written to ys16[route].
Each expert's weights are read once per record (<= 128 routes) instead of once per 64-row tile; empty 16-row fragments
of a partial record skip their MMAs.

Numerics: the same as the f16 chain's grouped GEMMs, bit for bit: the weights are decoded to f16 by gen_gemm.dequant16's
formulas (Q4_K: fma(code, f16(d*sc), f16(-dmin*m)); Q6_K: fma(code, f16(d*sc), f16(-32*d*sc))), the A operand is the same
f16 row, every output element is one f32 WMMA accumulator chain over K ascending in 16-steps (A = activation rows, B =
weight rows, as the 64x64 tile), and the epilogue is the same operations. Within a record the route order follows the
LDS atomics (rows are independent: it changes no value).

Ported from the UD-XL hand-built Loom package (sawansri: q4_expert_routes, q4_moe_gate_f16_qk, q4_moe_down_q6k /
q4_moe_down_q5k; their record layout, K64 activation panel and xor-16 fragment pairing), with this generator's dequant
formulas and epilogue.
"""
import os
import re

REC = 128          # routes per record
RW = REC + 4       # record stride in i32 words: [expert, live, pad, pad, route ids...] (16-byte aligned rows)
HDR = 16           # bytes before the first record (word 0 = record count)
FMT_B = {"q4_k": 144, "q6_k": 210, "q5_k": 176, "q8_0": 272}   # bytes per 256 values (Q8_0: eight 34-byte blocks)
PF_FMTS = {"q4_k", "q6_k"}   # formats with the weight_prefetch register forms


def enabled():
    return os.environ.get("MOE_WS128", "0").strip().lower() not in ("", "0", "false", "no", "off")


def down_combine():
    """choice moe.prefill.ws128.down_combine (MOE_WS_DNCMB, opt-in): the MoE combine in the down kernel's epilogue (g_moe_wsdc_*):
    after a route's f16 row slice is stored, its workgroup adds 1 to a per-(token, 128-column tile) arrival counter; the 8th
    arriver of a token sums the token's 8 slices in route order k = 0..7 exactly as g_moe_combine_sorted16 (gated form:
    y = sg * y + sum_k w_k ys_k, f32 fma chain) and writes y. The DRAM-bound combine pass runs inside the compute-bound down grid
    and its launch goes away. Counters are zeroed by g_moe_ws_records_z. Bit-identical to wsdn + combine."""
    return os.environ.get("MOE_WS_DNCMB", "0").strip().lower() not in ("", "0", "false", "no", "off")


def weight_prefetch():
    """choice moe.prefill.ws128.weight_prefetch (MOE_WS_PF, opt-in): the ws128 gate/up and down K loops load superblock sb+1's
    weight registers at the top of iteration sb (software pipeline, one superblock ahead; the last iteration reloads its own),
    so the weight stream's DRAM latency overlaps the decode and MMAs of sb. Same loads, same math: bit-identical.
    =1 (full): all of sb+1's registers at the top (one extra superblock of live registers); =2 (roll): each stage's packet of
    sb+1 is loaded right after the same stage of sb is decoded, into the registers it frees (register-neutral)."""
    v = os.environ.get("MOE_WS_PF", "0").strip().lower()
    return "" if v in ("", "0", "false", "no", "off") else ("roll" if v in ("2", "roll") else "full")


def lane_parity():
    """choice moe.prefill.ws128.lane_parity (MOE_WS_PAR, opt-in): the weight (B) fragment of a gfx11 WMMA is read for column c
    from lane c when c is even and lane c+16 when c is odd; the other copy is ignored. So the lane pair (c, c+16) decodes the two
    16-value halves of a 32-group with the half chosen by (half-wave xor column parity), swaps once, and keeps (own, peer) as
    (values 0-15, values 16-31) with no select: the read lane always holds them in order, the ignored lane holds them swapped.
    Same decode, same products: bit-identical when the hardware reads as described (the kernel tests check it)."""
    return os.environ.get("MOE_WS_PAR", "0").strip().lower() not in ("", "0", "false", "no", "off")


def down_slab():
    """choice moe.prefill.ws128.down_combine_order (MOE_WS_DNCMB_ORDER=slab, opt-in, with down_combine): g_moe_wsdcs_*, the
    combining down launched record-fastest (grid x = record, y = 128-column tile) instead of tile-fastest, so the workgroups in
    flight cover one column slab of every record: a token's 8 route slices of that slab (T x 8 x 256 B, 4.5 MB at 2208 tokens)
    are written close together in time and the last arriver reads them from the 32 MB MALL instead of DRAM. Same math."""
    return os.environ.get("MOE_WS_DNCMB_ORDER", "").strip().lower() == "slab"


def more_formats():
    """choice moe.prefill.ws128.formats (MOE_WS_FMTS, opt-in): Q5_K and Q8_0 expert weights (gate/up and down) take the
    weight-stationary kernels too; off, those layers keep the f16 chain's grouped GEMMs (as before)."""
    return os.environ.get("MOE_WS_FMTS", "0").strip().lower() not in ("", "0", "false", "no", "off")


def supports(gu_fmt, dn_fmts, H, FE, E):
    fmts = set(FMT_B) if more_formats() else {"q4_k", "q6_k"}
    gus = fmts if more_formats() else {"q4_k"}
    return gu_fmt in gus and set(dn_fmts) <= fmts and H % 256 == 0 and FE % 256 == 0 and E <= 256 and H % 128 == 0


def rcap_expr(E, H=None):
    """Command-program lines computing %ws_rcap = E + t*KU/128 (an upper bound of the record count) and the records buffer
    (down_combine: also %ws_cnt, the [t] x H/128 i32 arrival counters of g_moe_wsdc_*)."""
    cnt = f"""  %ws_cnt_b = index.constant {(H // 128) * 4} : offset
  %ws_cnt_sz = index.scale %t, %ws_cnt_b : index, offset -> offset
  %ws_cnt = buffer.alloca<global> align(256) %ws_cnt_sz : buffer
""" if down_combine() and H else ""
    return cnt + f"""  %ws_c128 = index.constant {REC} : index
  %ws_full = index.div %ta, %ws_c128 : index
  %ws_cE = index.constant {E} : index
  %ws_rcap = index.add %ws_full, %ws_cE : index
  %ws_rb = index.constant {RW * 4} : offset
  %ws_rsz0 = index.scale %ws_rcap, %ws_rb : index, offset -> offset
  %ws_hdr = index.constant {HDR} : offset
  %ws_rsz = index.add %ws_rsz0, %ws_hdr : offset
  %ws_recs = buffer.alloca<global> align(256) %ws_rsz : buffer
"""


def max_rcap(E, KU):
    return 8192 * KU // REC + E


_FRAG_PAR = """// lane-parity pair (MOE_WS_PAR): the lane that the WMMA reads already decoded values 0-15; the peer brings 16-31.
func.def inline @g_ws_frag_par(%own: vector<8xi32>) -> (vector<8xi32>, vector<8xi32>) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %xor16 = scalar.constant 16 : i32
  %w32 = scalar.constant 32 : i32
  %z = vector.splati 0 : vector<8xi32>
  %peer = scf.for %i = [%c0 to %c8 step %c1](%acc = %z : vector<8xi32>) -> (vector<8xi32>) unroll schedule(linear) {
    %v = vector.extract %own[%i] : vector<8xi32> -> i32
    %p, %pok = kernel.subgroup.shuffle<xor> %v, %xor16, %w32 : i32, i32, i32
    %u = vector.insert %p into %acc[%i] : i32, vector<8xi32>
    scf.yield %u : vector<8xi32>
  }
  func.return %own, %peer : vector<8xi32>, vector<8xi32>
}

"""


_Q5K = """
// One Q5_K superblock (176 B) of a weight row, the half-wave's half: header, the 16 qh bytes of values 16h..16h+15 (bit g of
// byte l = the fifth bit of value l of group g) and 4 x 16 code bytes (as Q4_K's, from byte 48).
func.def inline @g_ws_q5k_load(%w: buffer, %row_origin: offset, %sb: index, %half: index) -> (vector<4xi32>, vector<4xi32>, vector<4x4xi32>) {
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %b176 = index.constant 176 : offset
  %b16 = index.constant 16 : offset
  %b32 = index.constant 32 : offset
  %b48 = index.constant 48 : offset
  %rel = index.scale %sb, %b176 : index, offset -> offset
  %bo = index.add %row_origin, %rel : offset
  %hv = buffer.view %w[%bo] : buffer -> view<4xi32>
  %hdr = vector.load %hv[0] : view<4xi32> -> vector<4xi32>
  %half_b = index.scale %half, %b16 : index, offset -> offset
  %qh0 = index.add %bo, %b16 : offset
  %qh_o = index.add %qh0, %half_b : offset
  %qhv = buffer.view %w[%qh_o] : buffer -> view<4xi32>
  %qh = vector.load %qhv[0] : view<4xi32> -> vector<4xi32>
  %q0 = index.add %bo, %b48 : offset
  %q_base = index.add %q0, %half_b : offset
  %seed = vector.splati 0 : vector<4x4xi32>
  %pkts = scf.for %st = [%c0 to %c4 step %c1](%acc = %seed : vector<4x4xi32>) -> (vector<4x4xi32>) unroll schedule(linear) {
    %so = index.scale %st, %b32 : index, offset -> offset
    %po = index.add %q_base, %so : offset
    %qv = buffer.view %w[%po] : buffer -> view<4xi32>
    %qw = vector.load %qv[0] : view<4xi32> -> vector<4xi32>
    %nu = vector.insert %qw into %acc[%st] : vector<4xi32>, vector<4x4xi32>
    scf.yield %nu : vector<4x4xi32>
  }
  func.return %hdr, %qh, %pkts : vector<4xi32>, vector<4xi32>, vector<4x4xi32>
}

// 16 f16 weights: group 2*stage+part, the half-wave's half (gen_gemm.dequant16 Q5_K formula).
func.def inline @g_ws_q5k_dec(%hdr: vector<4xi32>, %qh: vector<4xi32>, %pkts: vector<4x4xi32>, %stage: index, %part: index) -> (vector<16xf16>) {
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %grp_v = index.madd %stage, %c2, %part : index
  %grp = index.assume %grp_v [range(%grp_v, 0, 7)] : index
  %scale, %minimum = func.call @g_k_metadata(%hdr, %grp) : (vector<4xi32>, index) -> (f32, f32)
  %packed = vector.extract %pkts[%stage] : vector<4x4xi32> -> vector<4xi32>
  %shift_bits = index.mul %part, %c4 : index
  %shift_i32 = index.cast %shift_bits : index to i32
  %shift = vector.splat %shift_i32 : vector<4xi32>
  %nibble_mask = vector.splati 252645135 : vector<4xi32>
  %shifted = vector.shrui %packed, %shift : vector<4xi32>
  %low = vector.andi %shifted, %nibble_mask : vector<4xi32>
  %g32 = index.cast %grp : index to i32
  %gv = vector.splat %g32 : vector<4xi32>
  %one = vector.splati 16843009 : vector<4xi32>
  %four = vector.splati 4 : vector<4xi32>
  %hb_s = vector.shrui %qh, %gv : vector<4xi32>
  %hb = vector.andi %hb_s, %one : vector<4xi32>
  %hi = vector.shli %hb, %four : vector<4xi32>
  %bw = vector.ori %low, %hi : vector<4xi32>
  %bytes = vector.bitcast %bw : vector<4xi32> to vector<16xi8>
  %codes = vector.uitofp %bytes : vector<16xi8> to vector<16xf16>
  %scale_h = scalar.fptrunc %scale : f32 to f16
  %neg_min = scalar.negf %minimum : f32
  %neg_min_h = scalar.fptrunc %neg_min : f32 to f16
  %scales = vector.splat %scale_h : vector<16xf16>
  %minima = vector.splat %neg_min_h : vector<16xf16>
  %out = vector.fmaf %codes, %scales, %minima : vector<16xf16>
  func.return %out : vector<16xf16>
}

"""

_Q80 = """
// One Q8_0 block (34 B) of a weight row, the half-wave's half: d and the 16 codes of values 16h..16h+15.
func.def inline @g_ws_q80_load(%w: buffer, %row_origin: offset, %sb: index, %blk: index, %half: index) -> (f16, vector<16xi8>) {
  %b272 = index.constant 272 : offset
  %b34 = index.constant 34 : offset
  %b16 = index.constant 16 : offset
  %b2 = index.constant 2 : offset
  %rel = index.scale %sb, %b272 : index, offset -> offset
  %so = index.add %row_origin, %rel : offset
  %brel = index.scale %blk, %b34 : index, offset -> offset
  %bo = index.add %so, %brel : offset
  %dv = buffer.view %w[%bo] : buffer -> view<1xf16>
  %d = view.load %dv[0] : view<1xf16> -> f16
  %half_b = index.scale %half, %b16 : index, offset -> offset
  %c0o = index.add %bo, %b2 : offset
  %co = index.add %c0o, %half_b : offset
  %cv = buffer.view %w[%co] : buffer -> view<16xi8>
  %codes = vector.load %cv[0] : view<16xi8> -> vector<16xi8>
  func.return %d, %codes : f16, vector<16xi8>
}

// 16 f16 weights of a Q8_0 half block (gen_gemm.dequant16 Q8_0 formula: one f16 multiply, exact as f32 math + fptrunc).
func.def inline @g_ws_q80_dec(%d: f16, %codes: vector<16xi8>) -> (vector<16xf16>) {
  %values = vector.sitofp %codes : vector<16xi8> to vector<16xf16>
  %scales = vector.splat %d : vector<16xf16>
  %out = vector.mulf %values, %scales : vector<16xf16>
  func.return %out : vector<16xf16>
}

"""


def helpers(fmts=("q4_k", "q6_k")):
    """Shared funcs: the xor-16 fragment pair, the Q4_K / Q6_K register loaders and 16-value decoders (+ Q5_K / Q8_0 when used)."""
    assert set(fmts) <= set(FMT_B), f"gen_moe_ws128: no weight-stationary decode for {sorted(set(fmts) - set(FMT_B))}"
    extra = (_Q5K if "q5_k" in fmts else "") + (_Q80 if "q8_0" in fmts else "")
    return _helpers() + extra


def _helpers():
    return f"""
// xor-16 pair: lanes 0-15 decoded values 0-15 of a 32-group, lanes 16-31 values 16-31; both half-waves get both halves.
func.def inline @g_ws_frag_pair(%own: vector<8xi32>, %second_half: i1) -> (vector<8xi32>, vector<8xi32>) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %xor16 = scalar.constant 16 : i32
  %w32 = scalar.constant 32 : i32
  %z = vector.splati 0 : vector<8xi32>
  %peer = scf.for %i = [%c0 to %c8 step %c1](%acc = %z : vector<8xi32>) -> (vector<8xi32>) unroll schedule(linear) {{
    %v = vector.extract %own[%i] : vector<8xi32> -> i32
    %p, %pok = kernel.subgroup.shuffle<xor> %v, %xor16, %w32 : i32, i32, i32
    %u = vector.insert %p into %acc[%i] : i32, vector<8xi32>
    scf.yield %u : vector<8xi32>
  }}
  %sel = vector.splat %second_half : vector<8xi1>
  %w0 = vector.select %sel, %peer, %own : vector<8xi32>
  %w1 = vector.select %sel, %own, %peer : vector<8xi32>
  func.return %w0, %w1 : vector<8xi32>, vector<8xi32>
}}

""" + (_FRAG_PAR if lane_parity() else "") + f"""// One Q4_K superblock (144 B) of a weight row, the half-wave's half: header + 4 x 16 code bytes (values 16h..16h+15 of each
// 32-byte page).
func.def inline @g_ws_q4k_load(%w: buffer, %row_origin: offset, %sb: index, %half: index) -> (vector<4xi32>, vector<4x4xi32>) {{
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c4 = index.constant 4 : index
  %b144 = index.constant 144 : offset
  %b16 = index.constant 16 : offset
  %b32 = index.constant 32 : offset
  %rel = index.scale %sb, %b144 : index, offset -> offset
  %bo = index.add %row_origin, %rel : offset
  %hv = buffer.view %w[%bo] : buffer -> view<4xi32>
  %hdr = vector.load %hv[0] : view<4xi32> -> vector<4xi32>
  %half_b = index.scale %half, %b16 : index, offset -> offset
  %q0 = index.add %bo, %b16 : offset
  %q_base = index.add %q0, %half_b : offset
  %seed = vector.splati 0 : vector<4x4xi32>
  %pkts = scf.for %st = [%c0 to %c4 step %c1](%acc = %seed : vector<4x4xi32>) -> (vector<4x4xi32>) unroll schedule(linear) {{
    %so = index.scale %st, %b32 : index, offset -> offset
    %po = index.add %q_base, %so : offset
    %qv = buffer.view %w[%po] : buffer -> view<4xi32>
    %qw = vector.load %qv[0] : view<4xi32> -> vector<4xi32>
    %nu = vector.insert %qw into %acc[%st] : vector<4xi32>, vector<4x4xi32>
    scf.yield %nu : vector<4x4xi32>
  }}
  func.return %hdr, %pkts : vector<4xi32>, vector<4x4xi32>
}}

// 16 f16 weights: group 2*stage+part, the half-wave's half (gen_gemm.dequant16 Q4_K formula).
func.def inline @g_ws_q4k_dec(%hdr: vector<4xi32>, %pkts: vector<4x4xi32>, %stage: index, %part: index) -> (vector<16xf16>) {{
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %grp_v = index.madd %stage, %c2, %part : index
  %grp = index.assume %grp_v [range(%grp_v, 0, 7)] : index
  %scale, %minimum = func.call @g_k_metadata(%hdr, %grp) : (vector<4xi32>, index) -> (f32, f32)
  %packed = vector.extract %pkts[%stage] : vector<4x4xi32> -> vector<4xi32>
  %shift_bits = index.mul %part, %c4 : index
  %shift_i32 = index.cast %shift_bits : index to i32
  %shift = vector.splat %shift_i32 : vector<4xi32>
  %nibble_mask = vector.splati 252645135 : vector<4xi32>
  %shifted = vector.shrui %packed, %shift : vector<4xi32>
  %masked = vector.andi %shifted, %nibble_mask : vector<4xi32>
  %bytes = vector.bitcast %masked : vector<4xi32> to vector<16xi8>
  %codes = vector.uitofp %bytes : vector<16xi8> to vector<16xf16>
  %scale_h = scalar.fptrunc %scale : f32 to f16
  %neg_min = scalar.negf %minimum : f32
  %neg_min_h = scalar.fptrunc %neg_min : f32 to f16
  %scales = vector.splat %scale_h : vector<16xf16>
  %minima = vector.splat %neg_min_h : vector<16xf16>
  %out = vector.fmaf %codes, %scales, %minima : vector<16xf16>
  func.return %out : vector<16xf16>
}}

// One 128-value half (h128) of a Q6_K superblock (210 B), the half-wave's half: ql (2 x 16 B), qh (16 B), the 8 scales, d.
func.def inline @g_ws_q6k_load(%w: buffer, %sb_orig: offset, %h128: index, %half: index) -> (vector<2x4xi32>, vector<4xi32>, vector<8xi8>, f16) {{
  %b8 = index.constant 8 : offset
  %b16 = index.constant 16 : offset
  %b32 = index.constant 32 : offset
  %b64 = index.constant 64 : offset
  %b128 = index.constant 128 : offset
  %b192 = index.constant 192 : offset
  %b208 = index.constant 208 : offset
  %half_b = index.scale %half, %b16 : index, offset -> offset
  %ql_h = index.scale %h128, %b64 : index, offset -> offset
  %ql_b0 = index.add %sb_orig, %ql_h : offset
  %ql_b = index.add %ql_b0, %half_b : offset
  %ql0_v = buffer.view %w[%ql_b] : buffer -> view<4xi32>
  %ql1_o = index.add %ql_b, %b32 : offset
  %ql1_v = buffer.view %w[%ql1_o] : buffer -> view<4xi32>
  %q0 = vector.load %ql0_v[0] : view<4xi32> -> vector<4xi32>
  %q1 = vector.load %ql1_v[0] : view<4xi32> -> vector<4xi32>
  %qseed = vector.splati 0 : vector<2x4xi32>
  %qt0 = vector.insert %q0 into %qseed[0] : vector<4xi32>, vector<2x4xi32>
  %ql2 = vector.insert %q1 into %qt0[1] : vector<4xi32>, vector<2x4xi32>
  %qh_h = index.scale %h128, %b32 : index, offset -> offset
  %qh_0 = index.add %sb_orig, %b128 : offset
  %qh_1 = index.add %qh_0, %qh_h : offset
  %qh_o = index.add %qh_1, %half_b : offset
  %qh_v = buffer.view %w[%qh_o] : buffer -> view<4xi32>
  %qh = vector.load %qh_v[0] : view<4xi32> -> vector<4xi32>
  %sc_h = index.scale %h128, %b8 : index, offset -> offset
  %sc_0 = index.add %sb_orig, %b192 : offset
  %sc_o = index.add %sc_0, %sc_h : offset
  %sc_v = buffer.view %w[%sc_o] : buffer -> view<8xi8>
  %sc8 = vector.load %sc_v[0] : view<8xi8> -> vector<8xi8>
  %d_o = index.add %sb_orig, %b208 : offset
  %d_v = buffer.view %w[%d_o] : buffer -> view<1xf16>
  %dh = view.load %d_v[0] : view<1xf16> -> f16
  func.return %ql2, %qh, %sc8, %dh : vector<2x4xi32>, vector<4xi32>, vector<8xi8>, f16
}}

// 16 f16 weights of 32-group j (0-3) of the h128 half, the half-wave's half (gen_gemm.dequant16 Q6_K formula).
func.def inline @g_ws_q6k_dec(%ql2: vector<2x4xi32>, %qh: vector<4xi32>, %sc8: vector<8xi8>, %dh: f16, %j: index, %half: index) -> (vector<16xf16>) {{
  %c2 = index.constant 2 : index
  %c4 = index.constant 4 : index
  %jl = index.rem %j, %c2 : index
  %jh = index.div %j, %c2 : index
  %ql = vector.extract %ql2[%jl] : vector<2x4xi32> -> vector<4xi32>
  %s1 = index.mul %jh, %c4 : index
  %s2 = index.mul %j, %c2 : index
  %s1_32 = index.cast %s1 : index to i32
  %s2_32 = index.cast %s2 : index to i32
  %s1_v = vector.splat %s1_32 : vector<4xi32>
  %s2_v = vector.splat %s2_32 : vector<4xi32>
  %m15 = vector.splati 252645135 : vector<4xi32>
  %m3 = vector.splati 50529027 : vector<4xi32>
  %f4 = vector.splati 4 : vector<4xi32>
  %lo_s = vector.shrui %ql, %s1_v : vector<4xi32>
  %lo = vector.andi %lo_s, %m15 : vector<4xi32>
  %hi_s = vector.shrui %qh, %s2_v : vector<4xi32>
  %hi_m = vector.andi %hi_s, %m3 : vector<4xi32>
  %hi = vector.shli %hi_m, %f4 : vector<4xi32>
  %qw = vector.ori %lo, %hi : vector<4xi32>
  %q = vector.bitcast %qw : vector<4xi32> to vector<16xi8>
  %codes = vector.uitofp %q : vector<16xi8> to vector<16xf16>
  %sc_i = index.madd %j, %c2, %half : index
  %sc = vector.extract %sc8[%sc_i] : vector<8xi8> -> i8
  %d = scalar.extf %dh : f16 to f32
  %scf = scalar.sitofp %sc : i8 to f32
  %scale = scalar.mulf %d, %scf : f32
  %bias32 = scalar.constant -32.0 : f32
  %offset = scalar.mulf %scale, %bias32 : f32
  %scale_h = scalar.fptrunc %scale : f32 to f16
  %offset_h = scalar.fptrunc %offset : f32 to f16
  %scales = vector.splat %scale_h : vector<16xf16>
  %offsets = vector.splat %offset_h : vector<16xf16>
  %out = vector.fmaf %codes, %scales, %offsets : vector<16xf16>
  func.return %out : vector<16xf16>
}}
"""


def records(E, KU, info_words=4, live_word=2, zero_tiles=0):
    """g_moe_ws_records: one workgroup of 256 lanes (one per expert). zero_tiles > 0: g_moe_ws_records_z, which also zeroes the
    [tokens] x zero_tiles i32 arrival counters of g_moe_wsdc_* (extra last argument %cnt)."""
    assert E <= 256
    nm = "g_moe_ws_records_z" if zero_tiles else "g_moe_ws_records"
    zarg = ", %cnt: buffer" if zero_tiles else ""
    zcode = f"""  %cnt_words = index.constant {zero_tiles} : index
  %cnt_n0 = index.mul %tokens, %cnt_words : index
  %c4z = index.constant 4 : index
  %cnt_q = index.div %cnt_n0, %c4z : index
  %cnt_v = buffer.view %cnt[%zero] : buffer -> view<[%cnt_q]x4xi32>
  %zero4i = vector.splati 0 : vector<4xi32>
  scf.for %zq = [%lane to %cnt_q step %c256] {{
    %zqb = index.assume %zq [lt(%zq, %cnt_q)] : index
    vector.store %zero4i, %cnt_v[%zqb, 0] : vector<4xi32>, view<[%cnt_q]x4xi32>
  }}
""" if zero_tiles else ""
    assert zero_tiles % 4 == 0
    return f"""
kernel.def export("{nm}") @{nm}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %rcap_arg: index, %info: buffer, %ids: buffer, %recs: buffer, %pos: buffer{zarg}) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %rcap = index.assume %rcap_arg [range(%rcap_arg, 1, {max_rcap(E, KU)})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %hdr_b = index.constant {HDR} : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %cKU = index.constant {KU} : index
  %c256 = index.constant 256 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %c127_i32 = scalar.constant 127 : i32
  %c7_i32 = scalar.constant 7 : i32
  %minus_one = scalar.constant -1 : i32
  %cEm1 = scalar.constant {E - 1} : i32
  %cE = index.constant {E} : index
  %lane32 = index.cast %lane : index to i32
  %assignments = index.mul %tokens, %cKU : index
  %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]x{KU}xi32>
  %token_info = buffer.view %info[%zero] : buffer -> view<[%tokens]x{info_words}xi32>
  %pos_view = buffer.view %pos[%zero] : buffer -> view<[%assignments]xi32>
  %head_view = buffer.view %recs[%zero] : buffer -> view<1xi32>
  %rec_view = buffer.view %recs[%hdr_b] : buffer -> view<[%rcap]x{RW}xi32>
  %lds_bytes = index.constant 3072 : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %count_view = buffer.view %lds[%zero] : buffer -> view<256xi32>
  %cur_o = index.constant 1024 : offset
  %cursor_view = buffer.view %lds[%cur_o] : buffer -> view<256xi32>
  %base_o = index.constant 2048 : offset
  %base_view = buffer.view %lds[%base_o] : buffer -> view<256xi32>
{zcode}  view.store %c0_i32, %count_view[%lane] : i32, view<256xi32>
  view.store %c0_i32, %cursor_view[%lane] : i32, view<256xi32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.for %a = [%lane to %assignments step %c256] {{
    %t_value = index.div %a, %cKU : index
    %t = index.assume %t_value [lt(%t_value, %tokens)] : index
    %s_value = index.rem %a, %cKU : index
    %s = index.assume %s_value [range(%s_value, 0, {KU - 1})] : index
    %id = view.load %ids_view[%t, %s] : view<[%tokens]x{KU}xi32> -> i32
    %low = scalar.maxsi %id, %c0_i32 : i32
    %clamped = scalar.minsi %low, %cEm1 : i32
    %bounded = scalar.assume %clamped [range(%clamped, 0, {E - 1})] : i32
    %e = index.cast %bounded : i32 to index
    %live32 = view.load %token_info[%t, {live_word}] : view<[%tokens]x{info_words}xi32> -> i32
    %live = scalar.cmpi ne, %live32, %c0_i32 : i32
    %ba = index.assume %a [lt(%a, %assignments)] : index
    %a32 = index.cast %a : index to i32
    %pv = scf.select %live, %a32, %minus_one : i32
    view.store %pv, %pos_view[%ba] : i32, view<[%assignments]xi32>
    scf.if %live {{
      %old = view.atomic.rmw<addi> %c1_i32, %count_view[%e] {{ordering = relaxed, scope = workgroup}} : i32, view<256xi32> -> i32
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %count32 = view.load %count_view[%lane] : view<256xi32> -> i32
  %padded = scalar.addi %count32, %c127_i32 : i32
  %nrec32 = scalar.shrui %padded, %c7_i32 : i32
  %base32 = kernel.workgroup.scan<addi> %nrec32 {{direction = forward, mode = exclusive}} : i32
  %total32 = kernel.workgroup.reduce<addi> %nrec32 : i32
  view.store %base32, %base_view[%lane] : i32, view<256xi32>
  %is0 = index.cmp eq, %lane, %c0 : index
  scf.if %is0 {{
    view.store %total32, %head_view[0] : i32, view<1xi32>
  }}
  %base_b = scalar.assume %base32 [range(%base32, 0, {max_rcap(E, KU)})] : i32
  %base = index.cast %base_b : i32 to index
  %nrec_b = scalar.assume %nrec32 [range(%nrec32, 0, {max_rcap(E, KU)})] : i32
  %nrec = index.cast %nrec_b : i32 to index
  %count_b = scalar.assume %count32 [range(%count32, 0, {8192 * KU})] : i32
  %count = index.cast %count_b : i32 to index
  %cREC = index.constant {REC} : index
  scf.for %j = [%c0 to %nrec step %c1] {{
    %r_v = index.add %base, %j : index
    %r = index.assume %r_v [lt(%r_v, %rcap)] : index
    %first = index.mul %j, %cREC : index
    %rem = index.sub %count, %first : index
    %lv = index.min %rem, %cREC : index
    %lv32 = index.cast %lv : index to i32
    view.store %lane32, %rec_view[%r, 0] : i32, view<[%rcap]x{RW}xi32>
    view.store %lv32, %rec_view[%r, 1] : i32, view<[%rcap]x{RW}xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.for %a = [%lane to %assignments step %c256] {{
    %t_value = index.div %a, %cKU : index
    %t = index.assume %t_value [lt(%t_value, %tokens)] : index
    %s_value = index.rem %a, %cKU : index
    %s = index.assume %s_value [range(%s_value, 0, {KU - 1})] : index
    %id = view.load %ids_view[%t, %s] : view<[%tokens]x{KU}xi32> -> i32
    %low = scalar.maxsi %id, %c0_i32 : i32
    %clamped = scalar.minsi %low, %cEm1 : i32
    %bounded = scalar.assume %clamped [range(%clamped, 0, {E - 1})] : i32
    %e = index.cast %bounded : i32 to index
    %live32 = view.load %token_info[%t, {live_word}] : view<[%tokens]x{info_words}xi32> -> i32
    %live = scalar.cmpi ne, %live32, %c0_i32 : i32
    scf.if %live {{
      %slot32 = view.atomic.rmw<addi> %c1_i32, %cursor_view[%e] {{ordering = relaxed, scope = workgroup}} : i32, view<256xi32> -> i32
      %eb32 = view.load %base_view[%e] : view<256xi32> -> i32
      %ro32 = scalar.shrui %slot32, %c7_i32 : i32
      %in32 = scalar.andi %slot32, %c127_i32 : i32
      %r32 = scalar.addi %eb32, %ro32 : i32
      %r_b = scalar.assume %r32 [range(%r32, 0, {max_rcap(E, KU)})] : i32
      %r_v = index.cast %r_b : i32 to index
      %r = index.assume %r_v [lt(%r_v, %rcap)] : index
      %in_b = scalar.assume %in32 [range(%in32, 0, 127)] : i32
      %in_i = index.cast %in_b : i32 to index
      %c4 = index.constant 4 : index
      %slot = index.add %in_i, %c4 : index
      %a32 = index.cast %a : index to i32
      view.store %a32, %rec_view[%r, %slot] : i32, view<[%rcap]x{RW}xi32>
    }}
  }}
  kernel.return
}}
"""


def _kloop(fmt, K, groups, in_rows, in_view, in_ty, tid_vec, flip=False):
    """The K loop: K64 activation panels in LDS (prefetched one panel ahead), weights in registers. groups: one (weight buffer,
    row origin) per 16-column weight group of the wave (each A fragment read from LDS feeds every group's MMAs). Yields
    %accumulators (one group) or %accumulators_<g>."""
    NG = len(groups)
    head = f"""    %fi = scf.for %rd = [%c0 to %c4 step %c1](%bk = %in_seed : vector<4x8xf16>) -> (vector<4x8xf16>) unroll schedule(linear) {{
      %tw = vector.extract %{tid_vec}[%rd] : vector<4xi32> -> i32
      %tv = index.cast %tw : i32 to index
      %tr = index.assume %tv [lt(%tv, %{in_rows})] : index
      %kb = index.assume %local_k [range(%local_k, 0, 56)] : index
      %pk = vector.load %{in_view}[%tr, %kb] : {in_ty} -> vector<8xf16>
      %u = vector.insert %pk into %bk[%rd] : vector<8xf16>, vector<4x8xf16>
      scf.yield %u : vector<4x8xf16>
    }}
"""
    fence = "        scf.schedule.fence\n" if os.environ.get("MOE_WS_FENCE", "1") not in ("", "0") else ""
    A8 = "vector<8x8xf32>"

    PF = weight_prefetch()
    PAR = flip  # lane-parity decode with the weights as the A (lhs) operand (gate/up only)
    WF, AF = ("lhs", "rhs") if PAR else ("rhs", "lhs")

    def mm_ops(a, w):
        return f"{w}, {a}" if PAR else f"{a}, {w}"

    def pair_call(qg):
        if PAR:
            return f"func.call @g_ws_frag_par(%{qg}_pck) : (vector<8xi32>) -> (vector<8xi32>, vector<8xi32>)"
        return f"func.call @g_ws_frag_pair(%{qg}_pck, %second_half) : (vector<8xi32>, i1) -> (vector<8xi32>, vector<8xi32>)"

    assert fmt in FMT_B, f"gen_moe_ws128: no weight-stationary decode for {fmt}"
    assert not PF or fmt in PF_FMTS, f"gen_moe_ws128: weight_prefetch has no {fmt} register form"

    def load(g, sb="%sb", sfx=""):
        wb, wo = groups[g]
        if fmt == "q5_k":
            return f"""      %hdr{g}{sfx}, %qh{g}{sfx}, %pkts{g}{sfx} = func.call @g_ws_q5k_load(%{wb}, %{wo}, {sb}, %half) : (buffer, offset, index, index) -> (vector<4xi32>, vector<4xi32>, vector<4x4xi32>)
"""
        if fmt == "q8_0":
            return "".join(f"""      %cb{b}g{g}{sfx} = index.constant {b} : index
      %d8_{b}g{g}{sfx}, %q8_{b}g{g}{sfx} = func.call @g_ws_q80_load(%{wb}, %{wo}, {sb}, %cb{b}g{g}{sfx}, %half) : (buffer, offset, index, index, index) -> (f16, vector<16xi8>)
""" for b in range(8))
        if fmt == "q4_k":
            return f"""      %hdr{g}{sfx}, %pkts{g}{sfx} = func.call @g_ws_q4k_load(%{wb}, %{wo}, {sb}, %half) : (buffer, offset, index, index) -> (vector<4xi32>, vector<4x4xi32>)
"""
        return f"""      %sb_rel{g}{sfx} = index.scale {sb}, %b210 : index, offset -> offset
      %sb_orig{g}{sfx} = index.add %{wo}, %sb_rel{g}{sfx} : offset
      %ql2a{g}{sfx}, %qha{g}{sfx}, %sc8a{g}{sfx}, %dha{g}{sfx} = func.call @g_ws_q6k_load(%{wb}, %sb_orig{g}{sfx}, %c0, %half) : (buffer, offset, index, index) -> (vector<2x4xi32>, vector<4xi32>, vector<8xi8>, f16)
      %ql2b{g}{sfx}, %qhb{g}{sfx}, %sc8b{g}{sfx}, %dhb{g}{sfx} = func.call @g_ws_q6k_load(%{wb}, %sb_orig{g}{sfx}, %c1, %half) : (buffer, offset, index, index) -> (vector<2x4xi32>, vector<4xi32>, vector<8xi8>, f16)
"""

    def wvals(g, sfx=""):   # (name, type) of one group's loaded superblock registers
        if fmt == "q4_k":
            return [(f"%hdr{g}{sfx}", "vector<4xi32>"), (f"%pkts{g}{sfx}", "vector<4x4xi32>")]
        return [(f"%{n}{h}{g}{sfx}", t) for h in "ab" for n, t in (("ql2", "vector<2x4xi32>"), ("qh", "vector<4xi32>"),
                                                                    ("sc8", "vector<8xi8>"), ("dh", "f16"))]

    def dec(g, stage, part):
        if fmt == "q5_k":
            return f"func.call @g_ws_q5k_dec(%hdr{g}, %qh{g}, %pkts{g}, %cs{stage}, %c{part}) : (vector<4xi32>, vector<4xi32>, vector<4x4xi32>, index, index) -> (vector<16xf16>)"
        if fmt == "q8_0":
            b = 2 * stage + part
            return f"func.call @g_ws_q80_dec(%d8_{b}g{g}, %q8_{b}g{g}) : (f16, vector<16xi8>) -> (vector<16xf16>)"
        if fmt == "q4_k":
            return f"func.call @g_ws_q4k_dec(%hdr{g}, %pkts{g}, %cs{stage}, %c{part}) : (vector<4xi32>, vector<4x4xi32>, index, index) -> (vector<16xf16>)"
        hv = "a" if stage < 2 else "b"
        j = (stage % 2) * 2 + part
        return (f"func.call @g_ws_q6k_dec(%ql2{hv}{g}, %qh{hv}{g}, %sc8{hv}{g}, %dh{hv}{g}, %cj{j}, %half) : "
                "(vector<2x4xi32>, vector<4xi32>, vector<8xi8>, f16, index, index) -> (vector<16xf16>)")

    outs = "%accumulators" if NG == 1 else ", ".join(f"%accumulators_{g}" for g in range(NG))
    accs0 = ", ".join(f"%o_acc{g} = %acc_seed : {A8}" for g in range(NG))
    atys = ", ".join(A8 for _ in range(NG))
    def roll(stage):   # PF roll: sb+1's registers of this stage, into the ones its decode just freed
        t = ""
        for g in range(NG):
            wb, wo = groups[g]
            if fmt == "q4_k":
                t += f"""      %rl{g}_{stage}_o0 = index.scale %sb_n, %b144r : index, offset -> offset
      %rl{g}_{stage}_o1 = index.add %{wo}, %rl{g}_{stage}_o0 : offset
      %rl{g}_{stage}_o2 = index.add %rl{g}_{stage}_o1, %rl_q{stage} : offset
      %rl{g}_{stage}_o3 = index.add %rl{g}_{stage}_o2, %rl_hh : offset
      %rl{g}_{stage}_v = buffer.view %{wb}[%rl{g}_{stage}_o3] : buffer -> view<4xi32>
      %rl{g}_{stage} = vector.load %rl{g}_{stage}_v[0] : view<4xi32> -> vector<4xi32>
"""
                if stage == 3:
                    t += f"""      %rlh{g}_v = buffer.view %{wb}[%rl{g}_{stage}_o1] : buffer -> view<4xi32>
      %hdr{g}_nx = vector.load %rlh{g}_v[0] : view<4xi32> -> vector<4xi32>
      %pk{g}_a = vector.insert %rl{g}_0 into %pkts{g}[0] : vector<4xi32>, vector<4x4xi32>
      %pk{g}_b = vector.insert %rl{g}_1 into %pk{g}_a[1] : vector<4xi32>, vector<4x4xi32>
      %pk{g}_c = vector.insert %rl{g}_2 into %pk{g}_b[2] : vector<4xi32>, vector<4x4xi32>
      %pkts{g}_nx = vector.insert %rl{g}_3 into %pk{g}_c[3] : vector<4xi32>, vector<4x4xi32>
"""
            elif stage in (1, 3):
                h = "a" if stage == 1 else "b"
                t += f"""      %rl{g}_{stage}_o0 = index.scale %sb_n, %b210 : index, offset -> offset
      %rl{g}_{stage}_o1 = index.add %{wo}, %rl{g}_{stage}_o0 : offset
      %ql2{h}{g}_nx, %qh{h}{g}_nx, %sc8{h}{g}_nx, %dh{h}{g}_nx = func.call @g_ws_q6k_load(%{wb}, %rl{g}_{stage}_o1, %c{0 if h == "a" else 1}, %half) : (buffer, offset, index, index) -> (vector<2x4xi32>, vector<4xi32>, vector<8xi8>, f16)
"""
        return t

    if PF:   # choice moe.prefill.ws128.weight_prefetch: superblock sb+1's weight registers load while sb is decoded and multiplied
        wv = [v for g in range(NG) for v in wvals(g)]
        pre = "".join(load(g, "%c0", "_p0") for g in range(NG))
        wcar = "".join(f", {n} = {n}_p0 : {t}" for n, t in wv)
        wres = "".join(f", {n}_unused" for n, _ in wv)
        wtys = "".join(f", {t}" for _, t in wv)
        nxt = ("""      %sb_n0 = index.add %sb, %c1 : index
      %sb_nh = index.cmp ult, %sb_n0, %c_sbs : index
      %sb_n = scf.select %sb_nh, %sb_n0, %sb : index
""" + ("".join(load(g, "%sb_n", "_nx") for g in range(NG)) if PF == "full" else
       "      %b144r = index.constant 144 : offset\n" + "".join(
           f"      %rl_q{st} = index.constant {16 + 32 * st} : offset\n" for st in range(4))
       + "      %rl_hb = index.constant 16 : offset\n      %rl_hh = index.scale %half, %rl_hb : index, offset -> offset\n"))
        body = [head + pre, f"""    {outs}, %acc_in_unused{wres} = scf.for %sb = [%c0 to %c_sbs step %c1]({accs0}, %o_in = %fi : vector<4x8xf16>{wcar}) -> ({atys}, vector<4x8xf16>{wtys}) {{
""" + nxt + """      %st_base = index.mul %sb, %c4 : index
"""]
        wyield = "".join(f", {n}_nx" for n, _ in wv)
    else:
        wtys = wyield = ""
        body = [head, f"""    {outs}, %acc_in_unused = scf.for %sb = [%c0 to %c_sbs step %c1]({accs0}, %o_in = %fi : vector<4x8xf16>) -> ({atys}, vector<4x8xf16>) {{
""" + "".join(load(g) for g in range(NG)) + """      %st_base = index.mul %sb, %c4 : index
"""]
    cur = [f"%o_acc{g}" for g in range(NG)]
    cur_in = "%o_in"
    for stage in range(4):
        p = f"p{stage}"
        body.append(f"""      scf.for %rd = [%c0 to %c4 step %c1] unroll schedule(linear) {{
        %rb = index.mul %rd, %c32 : index
        %rl = index.cmp ult, %rb, %live : index
        scf.if %rl {{
          %row = index.add %rb, %row_base : index
          %pk = vector.extract {cur_in}[%rd] : vector<4x8xf16> -> vector<8xf16>
          vector.store %pk, %op_v[%chunk, %row, 0] : vector<8xf16>, view<8x129x8xf16>
        }}
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %{p}_grp = index.add %st_base, %cs{stage} : index
      %{p}_ngrp = index.add %{p}_grp, %c1 : index
      %{p}_has = index.cmp ult, %{p}_ngrp, %c_panels : index
      %{p}_sg = scf.select %{p}_has, %{p}_ngrp, %c0 : index
      %{p}_nk0 = index.madd %{p}_sg, %c64, %local_k : index
      %{p}_nkb = index.assume %{p}_nk0 [range(%{p}_nk0, 0, {K - 8}), multiple_of(%{p}_nk0, 8)] : index
""" + "".join(f"      %{p}_g{g}_n0 = {dec(g, stage, 0)}\n" for g in range(NG)) + f"""      %{p}_in = scf.if %{p}_has -> (vector<4x8xf16>) {{
        %rf = scf.for %rd = [%c0 to %c4 step %c1](%bk = %in_seed : vector<4x8xf16>) -> (vector<4x8xf16>) unroll schedule(linear) {{
          %rb = index.mul %rd, %c32 : index
          %rl = index.cmp ult, %rb, %live : index
          %nx = scf.if %rl -> (vector<4x8xf16>) {{
            %tw = vector.extract %{tid_vec}[%rd] : vector<4xi32> -> i32
            %tv = index.cast %tw : i32 to index
            %tr = index.assume %tv [lt(%tv, %{in_rows})] : index
            %pk = vector.load %{in_view}[%tr, %{p}_nkb] : {in_ty} -> vector<8xf16>
            %u = vector.insert %pk into %bk[%rd] : vector<8xf16>, vector<4x8xf16>
            scf.yield %u : vector<4x8xf16>
          }} else {{
            scf.yield %bk : vector<4x8xf16>
          }}
          scf.yield %nx : vector<4x8xf16>
        }}
        scf.yield %rf : vector<4x8xf16>
      }} else {{
        scf.yield %in_seed : vector<4x8xf16>
      }}
""" + "".join(f"      %{p}_g{g}_n1 = {dec(g, stage, 1)}\n" for g in range(NG)) + (roll(stage) if PF == "roll" else ""))
        for part in range(2):
            q = f"{p}{part}"
            for g in range(NG):
                qg = f"{q}g{g}"
                body.append(f"""      %{qg}_pck = vector.bitcast %{p}_g{g}_n{part} : vector<16xf16> to vector<8xi32>
      %{qg}_w0, %{qg}_w1 = {pair_call(qg)}
      %{qg}_h0 = vector.bitcast %{qg}_w0 : vector<8xi32> to vector<16xf16>
      %{qg}_h1 = vector.bitcast %{qg}_w1 : vector<8xi32> to vector<16xf16>
      %{qg}_r0 = vector.fragment<{WF}> %{qg}_h0 shape [%c16, %c16] : vector<16xf16>
      %{qg}_r1 = vector.fragment<{WF}> %{qg}_h1 shape [%c16, %c16] : vector<16xf16>""")
            res = ", ".join(f"%{q}_acc{g}" for g in range(NG))
            iters = ", ".join(f"%tl{g} = {cur[g]} : {A8}" for g in range(NG))
            olds = "".join(f"        %old{g} = vector.extract %tl{g}[%frag] : {A8} -> vector<8xf32>\n" for g in range(NG))
            mm = "".join(f"""          %pr{g} = vector.fragment<init> %old{g} shape [%c16, %c16] : vector<8xf32>
          %d0g{g} = vector.mma {mm_ops("%l0", f"%{q}g{g}_r0")}, %pr{g} : vector<16xf16>, vector<16xf16>, vector<8xf32>
          %d1g{g} = vector.mma {mm_ops("%l1", f"%{q}g{g}_r1")}, %d0g{g} : vector<16xf16>, vector<16xf16>, vector<8xf32>
""" for g in range(NG))
            vt = ", ".join("vector<8xf32>" for _ in range(NG))
            nws = ", ".join(f"%nw{g}" for g in range(NG))
            body.append(f"""      {res} = scf.for %frag = [%c0 to %c8 step %c1]({iters}) -> ({atys}) unroll schedule(linear) {{
{fence}        %rbf = index.mul %frag, %c16 : index
        %act = index.cmp ult, %rbf, %live : index
{olds}        {nws} = scf.if %act -> ({vt}) {{
          %row = index.add %rbf, %lane_col : index
          %q0 = vector.load %op_v[%cf{part}0, %row, 0] : view<8x129x8xf16> -> vector<8xf16>
          %q1 = vector.load %op_v[%cf{part}1, %row, 0] : view<8x129x8xf16> -> vector<8xf16>
          %q2 = vector.load %op_v[%cf{part}2, %row, 0] : view<8x129x8xf16> -> vector<8xf16>
          %q3 = vector.load %op_v[%cf{part}3, %row, 0] : view<8x129x8xf16> -> vector<8xf16>
          %i0 = vector.concat<0> %q0, %q1 : vector<8xf16>, vector<8xf16> -> vector<16xf16>
          %i1 = vector.concat<0> %q2, %q3 : vector<8xf16>, vector<8xf16> -> vector<16xf16>
          %l0 = vector.fragment<{AF}> %i0 shape [%c16, %c16] : vector<16xf16>
          %l1 = vector.fragment<{AF}> %i1 shape [%c16, %c16] : vector<16xf16>
{mm}          scf.yield {", ".join(f"%d1g{g}" for g in range(NG))} : {vt}
        }} else {{
          scf.yield {", ".join(f"%old{g}" for g in range(NG))} : {vt}
        }}
""" + "".join(f"        %it{g} = vector.insert %nw{g} into %tl{g}[%frag] : vector<8xf32>, {A8}\n" for g in range(NG)) + f"""        scf.yield {", ".join(f"%it{g}" for g in range(NG))} : {atys}
      }}""")
            cur = [f"%{q}_acc{g}" for g in range(NG)]
        body.append("      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)")
        cur_in = f"%{p}_in"
    body.append(f"      scf.yield {', '.join(cur)}, {cur_in}{wyield} : {atys}, vector<4x8xf16>{wtys}\n    }}")
    out = "\n".join(body) + "\n"
    return re.sub(r"%half\b", "%dhalf", out) if PAR else out


def _common(K, tiles_name, ctiles, E, KU, slab=False):
    consts = "".join(f"  %c{v} = index.constant {v} : index\n" for v in (0, 1, 2, 3, 4, 8, 16, 32, 64, 128))
    return consts + f"""  %cs0 = index.constant 0 : index
  %cs1 = index.constant 1 : index
  %cs2 = index.constant 2 : index
  %cs3 = index.constant 3 : index
  %cj0 = index.constant 0 : index
  %cj1 = index.constant 1 : index
  %cj2 = index.constant 2 : index
  %cj3 = index.constant 3 : index
  %cf00 = index.constant 0 : index
  %cf01 = index.constant 1 : index
  %cf02 = index.constant 2 : index
  %cf03 = index.constant 3 : index
  %cf10 = index.constant 4 : index
  %cf11 = index.constant 5 : index
  %cf12 = index.constant 6 : index
  %cf13 = index.constant 7 : index
  %c_sbs = index.constant {K // 256} : index
  %c_panels = index.constant {K // 64} : index
  %b210 = index.constant 210 : offset
  %origin = index.constant 0 : offset
  %hdr_b = index.constant {HDR} : offset
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %rcap = index.assume %rcap_arg [range(%rcap_arg, 1, {max_rcap(E, KU)})] : index
  %cKU = index.constant {KU} : index
  %ta = index.mul %tokens, %cKU : index
  %tile_id = kernel.workgroup.id<{"y" if slab else "x"}> : index
  %tile = index.assume %tile_id [range(%tile_id, 0, {ctiles - 1})] : index
  %rec_id = kernel.workgroup.id<{"x" if slab else "y"}> : index
  %rec = index.assume %rec_id [lt(%rec_id, %rcap)] : index
  %head_view = buffer.view %recs[%origin] : buffer -> view<1xi32>
  %count32 = view.load %head_view[0] : view<1xi32> -> i32
  %count_b = scalar.assume %count32 [range(%count32, 0, {max_rcap(E, KU)})] : i32
  %count = index.cast %count_b : i32 to index
  %active_rec = index.cmp ult, %rec, %count : index
  scf.if %active_rec {{
  %records = buffer.view %recs[%hdr_b] : buffer -> view<[%rcap]x{RW}xi32>
  %ew = view.load %records[%rec, 0] : view<[%rcap]x{RW}xi32> -> i32
  %lw = view.load %records[%rec, 1] : view<[%rcap]x{RW}xi32> -> i32
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %cEm1 = scalar.constant {E - 1} : i32
  %c128_i32 = scalar.constant 128 : i32
  %e_lo = scalar.maxsi %ew, %c0_i32 : i32
  %e_hi = scalar.minsi %e_lo, %cEm1 : i32
  %e_b = scalar.assume %e_hi [range(%e_hi, 0, {E - 1})] : i32
  %expert = index.cast %e_b : i32 to index
  %l_lo = scalar.maxsi %lw, %c1_i32 : i32
  %l_hi = scalar.minsi %l_lo, %c128_i32 : i32
  %l_b = scalar.assume %l_hi [range(%l_hi, 1, 128)] : i32
  %live = index.cast %l_b : i32 to index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %lane_col = index.rem %lane, %c16 : index
  %half = index.div %lane, %c16 : index
  %second_half = index.cmp ne, %half, %c0 : index
""" + ("""  %lpar = index.rem %lane_col, %c2 : index
  %lhp = index.add %half, %lpar : index
  %dhalf = index.rem %lhp, %c2 : index
""" if lane_parity() else "") + f"""  %row_base = index.div %thread, %c8 : index
  %chunk = index.rem %thread, %c8 : index
  %local_k = index.mul %chunk, %c8 : index
  %ids_seed = vector.splati 0 : vector<4xi32>
  %acc_seed = vector.splatf 0.0 : vector<8x8xf32>
  %in_seed = vector.splatf 0.0 : vector<4x8xf16>
  // the record's route ids of the rows this thread stages (rows row_base + 32 rd; rows past live repeat row 0)
  %rids = scf.for %rd = [%c0 to %c4 step %c1](%ids = %ids_seed : vector<4xi32>) -> (vector<4xi32>) unroll schedule(linear) {{
    %row = index.madd %rd, %c32, %row_base : index
    %ok = index.cmp ult, %row, %live : index
    %sr = scf.select %ok, %row, %c0 : index
    %slot_v = index.add %sr, %c4 : index
    %slot = index.assume %slot_v [range(%slot_v, 4, {RW - 1})] : index
    %rw = view.load %records[%rec, %slot] : view<[%rcap]x{RW}xi32> -> i32
    %rw_lo = scalar.maxsi %rw, %c0_i32 : i32
    %nids = vector.insert %rw_lo into %ids[%rd] : i32, vector<4xi32>
    scf.yield %nids : vector<4xi32>
  }}
"""


def _ng():
    """MOE_WS_NG (1 or 2): 16-column weight groups per wave (2: each A fragment read from LDS feeds two groups' MMAs; the workgroup
    covers twice the columns)."""
    return int(os.environ.get("MOE_WS_NG", "1"))


def gate_up(fmt, H, FE, E, KU):
    """g_moe_wsgu_<fmt>_k<H>: f16 SwiGLU rows act16[route] (f16 chain form: silu(g * inv) * (u * inv), inv = 1 / row scale)."""
    assert fmt in FMT_B, f"gen_moe_ws128: no weight-stationary gate/up for {fmt}"
    NG = _ng()
    PARG = lane_parity()
    assert not (PARG and NG != 1)
    rb = H // 256 * FMT_B[fmt]
    ctiles = FE // (64 * NG)
    name = f"g_moe_wsgu_{fmt}_k{H}"
    acc = (lambda g: "%accumulators") if NG == 1 else (lambda g: f"%accumulators_{g}")
    worig = f"""  %c_tw = index.constant {64 * NG} : index
""" + "".join(f"""  %ch_base{g}_0 = index.mul %tile, %c_tw : index
  %ch_off{g} = index.constant {64 * g} : index
  %ch_base{g} = index.add %ch_base{g}_0, %ch_off{g} : index
  %ch_w{g} = index.add %ch_base{g}, %w_base : index
  %row_ch{g} = index.add %ch_w{g}, %ch_in_w : index
  %w_row{g} = index.add %e_rows, %row_ch{g} : index
  %w_orig{g} = index.scale %w_row{g}, %row_bytes : index, offset -> offset
""" for g in range(NG))
    epi = []
    for g in range(NG):
        if PARG:  # D[weight column 2v+half][token lane_col]: gate v, up v+4 in the same lane
            epi.append(f"""  scf.for %frag = [%c0 to %c8 step %c1] unroll schedule(linear) {{
    %rbf = index.mul %frag, %c16 : index
    %act = index.cmp ult, %rbf, %live : index
    scf.if %act {{
      %dv = vector.extract {acc(g)}[%frag] : vector<8x8xf32> -> vector<8xf32>
      %prow_v = index.add %rbf, %lane_col : index
      %prow = index.assume %prow_v [range(%prow_v, 0, 127)] : index
      %iv = view.load %inv_v[%prow] : view<128xf32> -> f32
      scf.for %v = [%c0 to %c4 step %c1] unroll schedule(linear) {{
        %vu = index.add %v, %c4 : index
        %gv = vector.extract %dv[%v] : vector<8xf32> -> f32
        %uv = vector.extract %dv[%vu] : vector<8xf32> -> f32
        %g0 = scalar.mulf %gv, %iv : f32
        %u0 = scalar.mulf %uv, %iv : f32
        %gvec = vector.splat %g0 : vector<1xf32>
        %sgv = vector.siluf<afn> %gvec : vector<1xf32>
        %sg0 = vector.extract %sgv[%c0] : vector<1xf32> -> f32
        %a0 = scalar.mulf %sg0, %u0 : f32
        %ah = scalar.fptrunc %a0 : f32 to f16
        %pc0 = index.madd %v, %c2, %half : index
        %pc = index.add %w_base, %pc0 : index
        view.store %ah, %res_v[%prow, %pc] : f16, view<128x72xf16>
      }}
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %ocol0_{g} = index.add %ch_base{g}, %oco : index
  %ocol{g} = index.assume %ocol0_{g} [range(%ocol0_{g}, 0, {FE - 8}), multiple_of(%ocol0_{g}, 8)] : index
  scf.for %rd = [%c0 to %c4 step %c1] unroll schedule(linear) {{
    %row = index.madd %rd, %c32, %row_base : index
    %ok = index.cmp ult, %row, %live : index
    scf.if %ok {{
      %rw = vector.extract %rids[%rd] : vector<4xi32> -> i32
      %rv = index.cast %rw : i32 to index
      %rt = index.assume %rv [lt(%rv, %ta)] : index
      %pk = vector.load %res_v[%row, %oco] : view<128x72xf16> -> vector<8xf16>
      vector.store %pk, %out_v[%rt, %ocol{g}] : vector<8xf16>, view<[%ta]x{FE}xf16>
    }}
  }}
""")
            continue
        epi.append(f"""  scf.for %frag = [%c0 to %c8 step %c1] unroll schedule(linear) {{
    %rbf = index.mul %frag, %c16 : index
    %act = index.cmp ult, %rbf, %live : index
    scf.if %act {{
      %g_raw = vector.extract {acc(g)}[%frag] : vector<8x8xf32> -> vector<8xf32>
      %u_raw, %inv_frag = scf.for %el = [%c0 to %c8 step %c1](%uacc = %zero8 : vector<8xf32>, %iacc = %zero8 : vector<8xf32>) -> (vector<8xf32>, vector<8xf32>) unroll schedule(linear) {{
        %ro = index.madd %el, %c2, %half : index
        %row_v = index.add %rbf, %ro : index
        %row = index.assume %row_v [range(%row_v, 0, 127)] : index
        %gv = vector.extract %g_raw[%el] : vector<8xf32> -> f32
        %uv, %uok = kernel.subgroup.shuffle<xor> %gv, %xor8, %sw32 : f32, i32, i32
        %iv = view.load %inv_v[%row] : view<128xf32> -> f32
        %u2 = vector.insert %uv into %uacc[%el] : f32, vector<8xf32>
        %i2 = vector.insert %iv into %iacc[%el] : f32, vector<8xf32>
        scf.yield %u2, %i2 : vector<8xf32>, vector<8xf32>
      }}
      %g0 = vector.mulf %g_raw, %inv_frag : vector<8xf32>
      %u0 = vector.mulf %u_raw, %inv_frag : vector<8xf32>
      %sg0 = vector.siluf<afn> %g0 : vector<8xf32>
      %act0 = vector.mulf %sg0, %u0 : vector<8xf32>
      %act0_h = vector.fptrunc %act0 : vector<8xf32> to vector<8xf16>
      scf.if %gate_lane {{
        scf.for %el = [%c0 to %c8 step %c1] unroll schedule(linear) {{
          %ro = index.madd %el, %c2, %half : index
          %row_v = index.add %rbf, %ro : index
          %row = index.assume %row_v [range(%row_v, 0, 127)] : index
          %hv = vector.extract %act0_h[%el] : vector<8xf16> -> f16
          view.store %hv, %res_v[%row, %ch_loc] : f16, view<128x72xf16>
        }}
      }}
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %ocol0_{g} = index.add %ch_base{g}, %oco : index
  %ocol{g} = index.assume %ocol0_{g} [range(%ocol0_{g}, 0, {FE - 8}), multiple_of(%ocol0_{g}, 8)] : index
  scf.for %rd = [%c0 to %c4 step %c1] unroll schedule(linear) {{
    %row = index.madd %rd, %c32, %row_base : index
    %ok = index.cmp ult, %row, %live : index
    scf.if %ok {{
      %rw = vector.extract %rids[%rd] : vector<4xi32> -> i32
      %rv = index.cast %rw : i32 to index
      %rt = index.assume %rv [lt(%rv, %ta)] : index
      %pk = vector.load %res_v[%row, %oco] : view<128x72xf16> -> vector<8xf16>
      vector.store %pk, %out_v[%rt, %ocol{g}] : vector<8xf16>, view<[%ta]x{FE}xf16>
    }}
  }}
""" + ("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n" if g + 1 < NG else ""))
    return f"""
kernel.def export("{name}") @{name}(%rcap: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %ct = index.constant {ctiles} : index
  kernel.launch.config workgroups(%ct, %rcap, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %rcap_arg: index, %x: buffer, %scales: buffer, %recs: buffer, %wg: buffer, %wu: buffer, %y: buffer) {{
""" + _common(H, "ctiles", ctiles, E, KU) + f"""  %arena_bytes = index.constant 18432 : offset
  %arena = buffer.alloca<workgroup> align(16) %arena_bytes : buffer
  %inv_bytes = index.constant 512 : offset
  %inv_lds = buffer.alloca<workgroup> align(16) %inv_bytes : buffer
  %inv_v = buffer.view %inv_lds[%origin] : buffer -> view<128xf32>
  %op_v = buffer.view %arena[%origin] : buffer -> view<8x129x8xf16>
  %res_v = buffer.view %arena[%origin] : buffer -> view<128x72xf16>
  %in_v = buffer.view %x[%origin] : buffer -> view<[%tokens]x{H}xf16>
  %s_view = buffer.view %scales[%origin] : buffer -> view<[%tokens]x2xf32>
  %out_v = buffer.view %y[%origin] : buffer -> view<[%ta]x{FE}xf16>
  %cKU32 = scalar.constant {KU} : i32
  %tids = scf.for %rd = [%c0 to %c4 step %c1](%ids = %ids_seed : vector<4xi32>) -> (vector<4xi32>) unroll schedule(linear) {{
    %rw = vector.extract %rids[%rd] : vector<4xi32> -> i32
    %tw = scalar.divui %rw, %cKU32 : i32
    %nids = vector.insert %tw into %ids[%rd] : i32, vector<4xi32>
    scf.yield %nids : vector<4xi32>
  }}
  // the inverse row scales of the record's 128 rows (lanes 0-127; rows past live: row 0's)
  %inv_writer = index.cmp ult, %thread, %c128 : index
  scf.if %inv_writer {{
    %ir = index.assume %thread [range(%thread, 0, 127)] : index
    %iok = index.cmp ult, %ir, %live : index
    %isr = scf.select %iok, %ir, %c0 : index
    %islot_v = index.add %isr, %c4 : index
    %islot = index.assume %islot_v [range(%islot_v, 4, {RW - 1})] : index
    %irw = view.load %records[%rec, %islot] : view<[%rcap]x{RW}xi32> -> i32
    %irw_lo = scalar.maxsi %irw, %c0_i32 : i32
    %itw = scalar.divui %irw_lo, %cKU32 : i32
    %itv = index.cast %itw : i32 to index
    %itr = index.assume %itv [lt(%itv, %tokens)] : index
    %inverse = view.load %s_view[%itr, %c1] : view<[%tokens]x2xf32> -> f32
    view.store %inverse, %inv_v[%ir] : f32, view<128xf32>
  }}
  %ch_in_w = index.rem %lane_col, %c8 : index
  %gate_lane = index.cmp ult, %lane_col, %c8 : index
  %wsel = scf.select %gate_lane, %wg, %wu : buffer
  %w_base = index.mul %wave, %c8 : index
  %cFE = index.constant {FE} : index
  %e_rows = index.mul %expert, %cFE : index
  %row_bytes = index.constant {rb} : offset
{worig}""" + _kloop(fmt, H, [("wsel", f"w_orig{g}") for g in range(NG)], "tokens", "in_v", f"view<[%tokens]x{H}xf16>", "tids", flip=PARG) + f"""  %xor8 = scalar.constant 8 : i32
  %sw32 = scalar.constant 32 : i32
  %ch_loc = index.add %w_base, %ch_in_w : index
  %zero8 = vector.splatf 0.0 : vector<8xf32>
  %oco = index.mul %chunk, %c8 : index
""" + "".join(epi) + """  }
  kernel.return
}
"""


def _combine_tail(H, KU, g):
    """g_moe_wsdc_* epilogue after a 64-row half's slice stores (64 routes x 128 columns): one release fence, one relaxed
    device-scope arrival per (row's token, column tile) by 64 lanes at once (one row each), the 8th arrivers' tokens appended
    to an LDS list, one barrier and acquire fence, then the listed tokens combined 16 at a time (16 lanes x 8 columns per
    token, the same op order as g_moe_combine_sorted16 gated): one load latency chain per half instead of one per row group."""
    ks = []
    for k in range(KU):
        ks.append(f"""            %w{k} = view.load %w_view[%tk, {k}] : view<[%tokens]x{KU}xf32> -> f32
            %p{k} = view.load %pos_view[%tk, {k}] : view<[%tokens]x{KU}xi32> -> i32
            %okk{k} = scalar.cmpi sge, %p{k}, %c0_i32 : i32
            %wv{k} = vector.splat %w{k} : vector<8xf32>
            %pc{k} = scalar.maxsi %p{k}, %c0_i32 : i32
            %pb{k} = scalar.assume %pc{k} [range(%pc{k}, 0, 1048575)] : i32
            %pi{k} = index.cast %pb{k} : i32 to index
            %pr{k} = index.assume %pi{k} [lt(%pi{k}, %ta)] : index
            %vh{k} = vector.load %out_v[%pr{k}, %ocol{g}] : view<[%ta]x{H}xf16> -> vector<8xf16>
            %vx{k} = vector.extf %vh{k} : vector<8xf16> to vector<8xf32>
            %vf{k} = scf.select %okk{k}, %vx{k}, %zero8f : vector<8xf32>
            %a{k} = vector.fmaf %wv{k}, %vf{k}, {"%ys0" if k == 0 else f"%a{k - 1}"} : vector<8xf32>
""")
    return f"""      buffer.fence scope(device) ordering(release)
      %arow = index.add %hrb, %thread : index
      %a64 = index.cmp ult, %thread, %c64 : index
      %alv = index.cmp ult, %arow, %live : index
      %lead = scalar.andi %a64, %alv : i1
      scf.if %lead {{
        %slot_v = index.add %arow, %c4 : index
        %slot = index.assume %slot_v [range(%slot_v, 4, {RW - 1})] : index
        %rw = view.load %records[%rec, %slot] : view<[%rcap]x{RW}xi32> -> i32
        %rw_lo = scalar.maxsi %rw, %c0_i32 : i32
        %tk32 = scalar.divui %rw_lo, %cKU32 : i32
        %tkv = index.cast %tk32 : i32 to index
        %tk = index.assume %tkv [lt(%tkv, %tokens)] : index
        %o = view.atomic.rmw<addi> %c1_i32, %cnt_v[%tk, %tile] {{ordering = relaxed, scope = device}} : i32, view<[%tokens]x{H // 128}xi32> -> i32
        %om = scalar.andi %o, %c7_i32 : i32
        %last = scalar.cmpi eq, %om, %c7_i32 : i32
        scf.if %last {{
          %li = view.atomic.rmw<addi> %c1_i32, %cl_cnt[%ho] {{ordering = relaxed, scope = workgroup}} : i32, view<2xi32> -> i32
          %liv = index.cast %li : i32 to index
          %lix = index.assume %liv [range(%liv, 0, 63)] : index
          view.store %tk32, %cl_list[%ho, %lix] : i32, view<2x64xi32>
        }}
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %ncl32 = view.load %cl_cnt[%ho] : view<2xi32> -> i32
      %ncl_v = index.cast %ncl32 : i32 to index
      %ncl = index.assume %ncl_v [range(%ncl_v, 0, 64)] : index
      %any_cl = index.cmp ugt, %ncl, %c0 : index
      scf.if %any_cl {{
        buffer.fence scope(device) ordering(acquire)
        %ncl15 = index.add %ncl, %c15 : index
        %npass = index.div %ncl15, %c16 : index
        scf.for %ps = [%c0 to %npass step %c1] {{
          %it = index.madd %ps, %c16, %orb : index
          %itok = index.cmp ult, %it, %ncl : index
          scf.if %itok {{
            %itx = index.assume %it [range(%it, 0, 63)] : index
            %tl32 = view.load %cl_list[%ho, %itx] : view<2x64xi32> -> i32
            %tk32 = scalar.maxsi %tl32, %c0_i32 : i32
            %tkv = index.cast %tk32 : i32 to index
            %tk = index.assume %tkv [lt(%tkv, %tokens)] : index
            %sg_t = view.load %sg_view[%tk] : view<[%tokens]xf32> -> f32
            %sg_v = vector.splat %sg_t : vector<8xf32>
            %yo = vector.load %y_view[%tk, %ocol{g}] : view<[%tokens]x{H}xf32> -> vector<8xf32>
            %ys0 = vector.mulf %yo, %sg_v : vector<8xf32>
""" + "".join(ks) + f"""            vector.store %a{KU - 1}, %y_view[%tk, %ocol{g}] : vector<8xf32>, view<[%tokens]x{H}xf32>
          }}
        }}
      }}
"""


def down(fmt, FE, H, E, KU, cmb=False, slab=False):
    """g_moe_wsdn_<fmt>_k<FE>: f16 expert rows ys16[route] = f16(act16[route] . W_e^T) (the f16 chain's down GEMM).
    cmb: g_moe_wsdc_<fmt>_k<FE> (choice moe.prefill.ws128.down_combine): the same rows, then the gated combine into y (_combine_tail)."""
    NG = _ng()
    assert not cmb or NG == 1
    rb = FE // 256 * FMT_B[fmt]
    ctiles = H // (128 * NG)
    assert cmb or not slab
    name = f"g_moe_wsdc{'s' if slab else ''}_{fmt}_k{FE}" if cmb else f"g_moe_wsdn_{fmt}_k{FE}"
    acc = (lambda g: "%accumulators") if NG == 1 else (lambda g: f"%accumulators_{g}")
    worig = f"""  %c_tw = index.constant {128 * NG} : index
""" + "".join(f"""  %col_base{g}_0 = index.mul %tile, %c_tw : index
  %col_off{g} = index.constant {128 * g} : index
  %col_base{g} = index.add %col_base{g}_0, %col_off{g} : index
  %col0_{g} = index.add %col_base{g}, %w_base : index
  %row_col{g} = index.add %col0_{g}, %lane_col : index
  %w_row{g} = index.add %e_rows, %row_col{g} : index
  %w_orig{g} = index.scale %w_row{g}, %row_bytes : index, offset -> offset
""" for g in range(NG))
    epi = []
    for g in range(NG):
        epi.append(f"""  %ocol0_{g} = index.add %col_base{g}, %oco : index
  %ocol{g} = index.assume %ocol0_{g} [range(%ocol0_{g}, 0, {H - 8}), multiple_of(%ocol0_{g}, 8)] : index
  scf.for %ho = [%c0 to %c2 step %c1] unroll schedule(linear) {{
    %hrb = index.mul %ho, %c64 : index
    %ha = index.cmp ult, %hrb, %live : index
    scf.if %ha {{
      %ff = index.mul %ho, %c4 : index
      scf.for %sub = [%c0 to %c4 step %c1] unroll schedule(linear) {{
        %frag = index.add %ff, %sub : index
        %frb = index.mul %frag, %c16 : index
        %fa = index.cmp ult, %frb, %live : index
        scf.if %fa {{
          %vals = vector.extract {acc(g)}[%frag] : vector<8x8xf32> -> vector<8xf32>
          %vh = vector.fptrunc %vals : vector<8xf32> to vector<8xf16>
          %lb = index.mul %sub, %c16 : index
          scf.for %el = [%c0 to %c8 step %c1] unroll schedule(linear) {{
            %lr = index.madd %el, %c2, %half : index
            %sr_v = index.add %lb, %lr : index
            %sr = index.assume %sr_v [range(%sr_v, 0, 63)] : index
            %hv = vector.extract %vh[%el] : vector<8xf16> -> f16
            view.store %hv, %st_v[%sr, %cl] : f16, view<64x136xf16>
          }}
        }}
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.for %rd = [%c0 to %c4 step %c1] unroll schedule(linear) {{
        %sr_v = index.madd %rd, %c16, %orb : index
        %sr = index.assume %sr_v [range(%sr_v, 0, 63)] : index
        %row = index.add %hrb, %sr : index
        %ok = index.cmp ult, %row, %live : index
        scf.if %ok {{
          %slot_v = index.add %row, %c4 : index
          %slot = index.assume %slot_v [range(%slot_v, 4, {RW - 1})] : index
          %rw = view.load %records[%rec, %slot] : view<[%rcap]x{RW}xi32> -> i32
          %rw_lo = scalar.maxsi %rw, %c0_i32 : i32
          %rv = index.cast %rw_lo : i32 to index
          %rt = index.assume %rv [lt(%rv, %ta)] : index
          %pk = vector.load %st_v[%sr, %oco] : view<64x136xf16> -> vector<8xf16>
          vector.store %pk, %out_v[%rt, %ocol{g}] : vector<8xf16>, view<[%ta]x{H}xf16>
        }}
      }}
""" + (_combine_tail(H, KU, g) if cmb else "") + f"""      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    }}
  }}
""")
    cargs = ", %pos: buffer, %wts: buffer, %sg: buffer, %yc: buffer, %cnt: buffer" if cmb else ""
    cpro = f"""  %pos_view = buffer.view %pos[%origin] : buffer -> view<[%tokens]x{KU}xi32>
  %w_view = buffer.view %wts[%origin] : buffer -> view<[%tokens]x{KU}xf32>
  %sg_view = buffer.view %sg[%origin] : buffer -> view<[%tokens]xf32>
  %y_view = buffer.view %yc[%origin] : buffer -> view<[%tokens]x{H}xf32>
  %cnt_v = buffer.view %cnt[%origin] : buffer -> view<[%tokens]x{H // 128}xi32>
  %cKU32 = scalar.constant {KU} : i32
  %c7_i32 = scalar.constant 7 : i32
  %c1s = scalar.constant 1 : i32
  %c2s = scalar.constant 2 : i32
  %c4s = scalar.constant 4 : i32
  %c8s = scalar.constant 8 : i32
  %sw32 = scalar.constant 32 : i32
  %zero8f = vector.splatf 0.0 : vector<8xf32>
  %c15 = index.constant 15 : index
  %cl_bytes = index.constant 528 : offset
  %cl_arena = buffer.alloca<workgroup> align(16) %cl_bytes : buffer
  %cl_list_off = index.constant 16 : offset
  %cl_cnt = buffer.view %cl_arena[%origin] : buffer -> view<2xi32>
  %cl_list = buffer.view %cl_arena[%cl_list_off] : buffer -> view<2x64xi32>
  %cl_z = index.cmp ult, %thread, %c2 : index
  scf.if %cl_z {{
    view.store %c0_i32, %cl_cnt[%thread] : i32, view<2xi32>
  }}
""" if cmb else ""
    return f"""
kernel.def export("{name}") @{name}(%rcap: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %ct = index.constant {ctiles} : index
  kernel.launch.config workgroups({"%rcap, %ct" if slab else "%ct, %rcap"}, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %rcap_arg: index, %x: buffer, %recs: buffer, %w: buffer, %y: buffer{cargs}) {{
""" + _common(FE, "ctiles", ctiles, E, KU, slab) + cpro + f"""  %arena_bytes = index.constant 17408 : offset
  %arena = buffer.alloca<workgroup> align(16) %arena_bytes : buffer
  %op_v = buffer.view %arena[%origin] : buffer -> view<8x129x8xf16>
  %st_v = buffer.view %arena[%origin] : buffer -> view<64x136xf16>
  %in_v = buffer.view %x[%origin] : buffer -> view<[%ta]x{FE}xf16>
  %out_v = buffer.view %y[%origin] : buffer -> view<[%ta]x{H}xf16>
  %w_base = index.mul %wave, %c16 : index
  %cH = index.constant {H} : index
  %e_rows = index.mul %expert, %cH : index
  %row_bytes = index.constant {rb} : offset
{worig}""" + _kloop(fmt, FE, [("w", f"w_orig{g}") for g in range(NG)], "ta", "in_v", f"view<[%ta]x{FE}xf16>", "rids") + f"""  %och = index.rem %thread, %c16 : index
  %orb = index.div %thread, %c16 : index
  %oco = index.mul %och, %c8 : index
  %cl = index.add %w_base, %lane_col : index
""" + "".join(epi) + """  }
  kernel.return
}
"""


def kernels(gu_fmt, dn_fmts, H, FE, E, KU, dncmb=None, slabs=None):
    """gu_fmt: one gate/up format or a list of them (a checkpoint with mixed expert formats)."""
    dncmb = down_combine() if dncmb is None else dncmb
    slabs = (down_slab(),) if slabs is None else slabs
    gus = sorted({gu_fmt} if isinstance(gu_fmt, str) else set(gu_fmt))
    t = (helpers(set(gus) | set(dn_fmts)) + records(E, KU) + "".join(gate_up(g, H, FE, E, KU) for g in gus)
         + "".join(down(f, FE, H, E, KU) for f in sorted(set(dn_fmts))))
    if dncmb:   # choice moe.prefill.ws128.down_combine: the records kernel that zeroes the arrival counters + the combining down
        t += records(E, KU, zero_tiles=H // 128) + "".join(down(f, FE, H, E, KU, cmb=True, slab=sl) for sl in slabs
                                                           for f in sorted(set(dn_fmts)))
    return t
