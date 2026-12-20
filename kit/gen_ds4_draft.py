"""DSpark drafter for DS4 (DeepSeek-V4.1 mtp.0 .. mtp.2) on the kit's speculative path (docs/KIT_DRAFT_CONTRACT.md):
DRAFT kind "dflash" with DRAFT["arch"] = True, so the trunk's verify / accept / warm glue is reused and this module supplies
the two drafter command programs and their kernels. Reference: ds4/dspark_ref.py (ref/ds-inference DSparkBlock).

Features: the target writes the 4-stream mean of the residual at the input of layers 37, 38, 39 (ds4_feat_tap, called from
gen_ds4.layer_text) into the residual allocation at element FB + (tok * 3 + k) * 5120, FB = align256(t * 12672) / 4 (the
Engram staging rows come first). Prefill epochs (t >= 64): the rows are the packed tails (gen_ds4tail), whose records follow the features.
Warm (@llm_dflash_warm, per epoch): main_x = main_norm(main_proj(features)); per draft layer j the latent
rope(kv_norm(wkv_j(main_x))) goes to the drafter's window ring in the row slot (WINDOW_AT, the target's FP8 ring format: the
window is 128 positions, so no latent is kept per position; the programs also get the target's origins and state). With DS4_KV=f16 it is
stored at the token's position in draft-cache plane j (1024 B per position, f16 512).
Propose (@llm_dflash_propose): every PROPOSE span gets a block [anchor, noise x 4] at positions P .. P + 4 (always the trained
block of 5 rows, whatever the verified depth); three DS4 blocks whose attention sees the draft cache's window
[max(0, P - 128), P) plus the whole block; final hc_pre + mtp.2.norm; the target's EXL3 head over block rows 0 .. depth - 1;
the Markov chain picks draft j = argmax(logits[j] + m2 . m1[draft j - 1]) (draft -1 = the anchor); published into the
verifier's token slots cursor + 1 + j.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
X3K = os.path.join(os.path.dirname(HERE), "x3k")
if X3K not in sys.path:
    sys.path.insert(0, X3K)

import ds4_block  # noqa: E402
import gen_ds4attn  # noqa: E402
import gen_ds4attn_pf  # noqa: E402
import gen_ds4tail  # noqa: E402
import gen_dspark  # noqa: E402
from gen_ds4kv import PACKED  # noqa: E402
import gen_dspcopy  # noqa: E402
import gen_x3mm16  # noqa: E402
from gen_ds4k import TGT  # noqa: E402

BLOCK, NOISE, TARGETS, LAYERS, TAPS = 5, 128799, (37, 38, 39), 3, 3
H, V, ROW = 5120, 129280, 12672
POS_BYTES = gen_dspcopy.POS_BYTES
DEPTH = max(1, min(BLOCK, int(os.environ.get("DSP_DEPTH", "3"))))   # DSpark's drafts a round; copies go up to the verifier's width
WINDOW_AT = (gen_ds4tail.STASHOFF + gen_ds4tail.STASH_BYTES + 255) // 256 * 256   # the row slot's window ring of the drafter (packed KV)
WINDOW_BYTES = LAYERS * gen_ds4attn.RING * gen_ds4attn.RING_ROW


def config():
    return dict(arch=True, level_cap=4, propose_roots=PROPOSE_ROOTS, warm_roots=WARM_ROOTS, files=["mtp-dense.safetensors", "mtp-native.safetensors", "ds4-mtp.safetensors"], layers=LAYERS, kv_heads=1, head_dim=512, taps=TAPS, block_size=BLOCK, pos_bytes=POS_BYTES,
                planes=gen_dspcopy.PLANES, slot_window=PACKED, state_at=gen_dspcopy.STATE_AT, state_bytes=gen_dspcopy.STATE_BYTES, target_layers=list(TARGETS))


def fb_lines(t="%t", out="%dsp_fb"):
    """%dsp_fb (index, f32 elements): the features' base in the residual allocation for an epoch of t tokens."""
    return (f"  %dsp_rowb = index.constant {ROW} : index %dsp_255 = index.constant 255 : index %dsp_256 = index.constant 256 : index\n"
            f"  %dsp_a = index.mul {t}, %dsp_rowb : index %dsp_b = index.add %dsp_a, %dsp_255 : index %dsp_c = index.div %dsp_b, %dsp_256 : index\n"
            f"  %dsp_d = index.mul %dsp_c, %dsp_256 : index %dsp_4 = index.constant 4 : index {out} = index.div %dsp_d, %dsp_4 : index\n")


# ---------------------------------------------------------------------------------------------------- kernels

def k_feat_tap():
    """grid (t, 5120 / 1024): feats[fb + (tok * 3 + k) * 5120 + c] = mean_s x[tok][s][c]."""
    return f"""
kernel.def target(@x3_w32) export("ds4_feat_tap") @ds4_feat_tap(%t: index) {{
  %c1 = index.constant 1 : index %c5 = index.constant 5 : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%t, %c5, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%x_arg: buffer, %f_arg: buffer, %t_arg: index, %fb_arg: index, %k_arg: index) {{
  %x, %f = buffer.assume.noalias %x_arg, %f_arg : buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %fb = index.assume %fb_arg [range(%fb_arg, 0, 268435455)] : index
  %k = index.assume %k_arg [range(%k_arg, 0, {TAPS - 1})] : index
  %c0 = index.constant 0 : index %c3 = index.constant {TAPS} : index %c4 = index.constant 4 : index %c1024 = index.constant 1024 : index
  %o0 = index.constant 0 : offset %quarter = vector.splatf 0.25 : vector<4xf32>
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %blk_r = kernel.workgroup.id<y> : index %blk = index.assume %blk_r [range(%blk_r, 0, 4)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %cb = index.madd %blk, %c1024, %c0 : index %c_r = index.madd %li, %c4, %cb : index
  %col = index.assume %c_r [range(%c_r, 0, {H - 4})] : index
  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x4x{H}xf32>
  %s0 = index.constant 0 : index %s1 = index.constant 1 : index %s2 = index.constant 2 : index %s3 = index.constant 3 : index
  %a = vector.load %xv[%tok, %s0, %col] : view<[%t]x4x{H}xf32> -> vector<4xf32>
  %b = vector.load %xv[%tok, %s1, %col] : view<[%t]x4x{H}xf32> -> vector<4xf32>
  %c = vector.load %xv[%tok, %s2, %col] : view<[%t]x4x{H}xf32> -> vector<4xf32>
  %d = vector.load %xv[%tok, %s3, %col] : view<[%t]x4x{H}xf32> -> vector<4xf32>
  %ab = vector.addf %a, %b : vector<4xf32> %cd = vector.addf %c, %d : vector<4xf32> %sm = vector.addf %ab, %cd : vector<4xf32>
  %mean = vector.mulf %sm, %quarter : vector<4xf32>
  %row = index.madd %tok, %c3, %k : index
  %e0 = index.mul %row, %c5120x : index %e1 = index.add %e0, %fb : index %e2 = index.add %e1, %col : index
  %e = index.assume %e2 [range(%e2, 0, 268435455)] : index
  %fo = index.constant 4 : offset %eb = index.scale %e, %fo : index, offset -> offset
  %fv = buffer.view %f[%eb] : buffer -> view<4xf32>
  vector.store %mean, %fv[%c0] : vector<4xf32>, view<4xf32>
  kernel.return
}}
""".replace("%c5120x", "%c5120f").replace("  %o0 = index.constant 0 : offset %quarter", f"  %c5120f = index.constant {H} : index\n  %o0 = index.constant 0 : offset %quarter")


def k_prepare():
    """One thread: PROPOSE spans of the epoch packet -> blocks (record copy, length 5, temperature 0, cursor 5 b, flags 1),
    block ids [anchor, noise x 4], each block's verifier slot (the span's cursor). Header word 0 = block count."""
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_prepare") @ds4_dsp_prepare() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%spans_arg: index, %blocks_arg: index, %tokens_arg: index, %metadata: buffer, %ids: buffer, %draft: buffer, %draft_ids: buffer, %slots: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %blocks = index.assume %blocks_arg [range(%blocks_arg, 1, 1024)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %zero = index.constant 0 : offset %c16 = index.constant 16 : offset
  %c0 = index.constant 0 : index %c1i = index.constant 1 : index %c8 = index.constant 8 : index %c9 = index.constant 9 : index
  %bs = index.constant {BLOCK} : index
  %c0_i32 = scalar.constant 0 : i32 %c1_i32 = scalar.constant 1 : i32 %c2_i32 = scalar.constant 2 : i32 %bs_i32 = scalar.constant {BLOCK} : i32
  %noise = scalar.constant {NOISE} : i32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %eos = view.load %header[1] : view<4xi32> -> i32
  %mixed_word = view.load %header[2] : view<4xi32> -> i32
  %mixed = scalar.cmpi ne, %mixed_word, %c0_i32 : i32
  %id_stride = scf.select %mixed, %c8, %c1i : index
  %n_ids = index.mul %tokens, %id_stride : index
  %ids_flat = buffer.view %ids[%zero] : buffer -> view<[%n_ids]xi32>
  %count_b = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count_v = index.cast %count_b : i32 to index
  %count = index.min %count_v, %spans : index
  %records = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
  %out = buffer.view %draft[%c16] : buffer -> view<[%blocks]x9xi32>
  %dt = index.mul %blocks, %bs : index
  %dids = buffer.view %draft_ids[%zero] : buffer -> view<[%dt]xi32>
  %slot_v = buffer.view %slots[%zero] : buffer -> view<[%blocks]xi32>
  scf.for %i = [%c0 to %dt step %c1i] {{
    %ib = index.assume %i [range(%i, 0, 8191), lt(%i, %dt)] : index
    view.store %noise, %dids[%ib] : i32, view<[%dt]xi32>
  }}
  %total = scf.for %s = [%c0 to %count step %c1i](%k = %c0 : index) -> (index) {{
    %sb = index.assume %s [range(%s, 0, 8191), lt(%s, %spans)] : index
    %flags = view.load %records[%sb, 6] : view<[%spans]x9xi32> -> i32
    %prop_bits = scalar.andi %flags, %c2_i32 : i32
    %proposes = scalar.cmpi ne, %prop_bits, %c0_i32 : i32
    %fits = index.cmp ult, %k, %blocks : index
    %take = scalar.andi %proposes, %fits : i1
    scf.if %take {{
      %kb = index.assume %k [range(%k, 0, 1023), lt(%k, %blocks)] : index
      scf.for %w = [%c0 to %c9 step %c1i] {{
        %wb = index.assume %w [range(%w, 0, 8)] : index
        %v = view.load %records[%sb, %wb] : view<[%spans]x9xi32> -> i32
        view.store %v, %out[%kb, %wb] : i32, view<[%blocks]x9xi32>
      }}
      %base = index.mul %kb, %bs : index
      %base32 = index.cast %base : index to i32
      view.store %bs_i32, %out[%kb, 0] : i32, view<[%blocks]x9xi32>
      view.store %c0_i32, %out[%kb, 2] : i32, view<[%blocks]x9xi32>
      view.store %base32, %out[%kb, 4] : i32, view<[%blocks]x9xi32>
      view.store %c1_i32, %out[%kb, 6] : i32, view<[%blocks]x9xi32>
      %cursor32 = view.load %records[%sb, 4] : view<[%spans]x9xi32> -> i32
      %cursor_b = scalar.assume %cursor32 [range(%cursor32, 0, 8191)] : i32
      %cursor = index.cast %cursor_b : i32 to index
      %ae0 = index.mul %cursor, %id_stride : index
      %ae = index.assume %ae0 [range(%ae0, 0, 65535), lt(%ae0, %n_ids)] : index
      %anchor = view.load %ids_flat[%ae] : view<[%n_ids]xi32> -> i32
      %bb = index.assume %base [range(%base, 0, 8191), lt(%base, %dt)] : index
      view.store %anchor, %dids[%bb] : i32, view<[%dt]xi32>
      view.store %cursor32, %slot_v[%kb] : i32, view<[%blocks]xi32>
    }}
    %inc = scf.select %take, %c1i, %c0 : index
    %kn = index.add %k, %inc : index
    scf.yield %kn : index
  }}
  %total32 = index.cast %total : index to i32
  %dh = buffer.view %draft[%zero] : buffer -> view<4xi32>
  view.store %total32, %dh[0] : i32, view<4xi32>
  view.store %eos, %dh[1] : i32, view<4xi32>
  view.store %c0_i32, %dh[2] : i32, view<4xi32>
  view.store %c0_i32, %dh[3] : i32, view<4xi32>
  kernel.return
}}
"""


def k_conf():
    """grid (blocks): conf[b][j] = sigmoid(w . [h[b depth + j] ; m1[token before draft j]]) (DSparkConfidenceHead)."""
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_conf") @ds4_dsp_conf(%b: index) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%b, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%h_arg: buffer, %w_arg: buffer, %m1_arg: buffer, %dids_arg: buffer, %prop_arg: buffer, %conf_arg: buffer, %b_arg: index, %depth_arg: index) {{
  %h, %w, %m1, %dids, %prop, %conf = buffer.assume.noalias %h_arg, %w_arg, %m1_arg, %dids_arg, %prop_arg, %conf_arg : buffer, buffer, buffer, buffer, buffer, buffer
  %b = index.assume %b_arg [range(%b_arg, 1, 1024)] : index %depth = index.assume %depth_arg [range(%depth_arg, 1, 7)] : index
  %c0 = index.constant 0 : index %c1i = index.constant 1 : index %c4 = index.constant 4 : index %c5 = index.constant {BLOCK} : index %c1280 = index.constant 1280 : index
  %c256i = index.constant 256 : index %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32 %one = scalar.constant 1.0 : f32
  %bi_r = kernel.workgroup.id<x> : index %bi = index.assume %bi_r [lt(%bi_r, %b)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %rc = index.mul %b, %depth : index %nb = index.mul %b, %c5 : index
  %hv = buffer.view %h[%o0] : buffer -> view<[%rc]x1280x4xf32> %wv = buffer.view %w[%o0] : buffer -> view<1280x4xf16>
  %wmo = index.constant {H * 2} : offset %wmv = buffer.view %w[%wmo] : buffer -> view<256xf16>
  %mv = buffer.view %m1[%o0] : buffer -> view<{V}x256xbf16>
  %dv = buffer.view %dids[%o0] : buffer -> view<[%nb]xi32> %pv = buffer.view %prop[%o0] : buffer -> view<[%rc]xi32>
  %cv = buffer.view %conf[%o0] : buffer -> view<[%rc]xf32>
  scf.for %j = [%c0 to %depth step %c1i] {{
    %r_r = index.madd %bi, %depth, %j : index %r = index.assume %r_r [lt(%r_r, %rc)] : index
    %first = index.cmp eq, %j, %c0 : index
    %prev32 = scf.if %first -> (i32) {{
      %a_r = index.mul %bi, %c5 : index %a = index.assume %a_r [lt(%a_r, %nb)] : index
      %v = view.load %dv[%a] : view<[%nb]xi32> -> i32
      scf.yield %v : i32
    }} else {{
      %q_r = index.sub %r, %c1i : index %q = index.assume %q_r [range(%q_r, 0, 8191), lt(%q_r, %rc)] : index
      %v = view.load %pv[%q] : view<[%rc]xi32> -> i32
      scf.yield %v : i32
    }}
    %prev_r = index.cast %prev32 : i32 to index %prev = index.assume %prev_r [range(%prev_r, 0, {V - 1})] : index
    %s = scf.for %k = [%li to %c1280 step %c256i](%acc = %zf : f32) -> (f32) {{
      %kb = index.assume %k [range(%k, 0, 1279)] : index
      %x = vector.load %hv[%r, %kb, %c0] : view<[%rc]x1280x4xf32> -> vector<4xf32>
      %wh = vector.load %wv[%kb, %c0] : view<1280x4xf16> -> vector<4xf16> %wf = vector.extf %wh : vector<4xf16> to vector<4xf32>
      %xw = vector.mulf %x, %wf : vector<4xf32>
      %n = vector.reduce<addf> %xw, %acc : vector<4xf32>, f32
      scf.yield %n : f32
    }}
    %mh = view.load %mv[%prev, %li] : view<{V}x256xbf16> -> bf16 %mf = scalar.extf %mh : bf16 to f32
    %wmh = view.load %wmv[%li] : view<256xf16> -> f16 %wmf = scalar.extf %wmh : f16 to f32
    %mp = scalar.mulf %mf, %wmf : f32 %part = scalar.addf %s, %mp : f32
    %sum = kernel.workgroup.reduce<addf> %part : f32
    %lead = index.cmp eq, %li, %c0 : index
    scf.if %lead {{
      %neg = scalar.subf %zf, %sum : f32 %e = scalar.expf<afn> %neg : f32 %den = scalar.addf %one, %e : f32
      %p = scalar.divf %one, %den : f32
      view.store %p, %cv[%r] : f32, view<[%rc]xf32>
    }}
  }}
  kernel.return
}}
"""


# ms of a whole drafted round whose verify step has 1, 2, 3, ... live rows over all streams (DSP_COST overrides; the last slope goes on).
# 1 .. 4: measured on the served model. 5 .. 16: those plus the dense reads' growth (x3k/bench_step.py) and 7 ms of experts a row, an
# estimate to replace by a measurement. Past 16: one more weight pass each 8 rows.
ROUND_MS = [float(x) for x in os.environ.get("DSP_COST", "48,55,63,72,87,94,112,119,152,160,174,181,198,205,223,230").split(",")]
while 16 <= len(ROUND_MS) < 32:
    ROUND_MS.append(ROUND_MS[-8] + ROUND_MS[15] - ROUND_MS[7])


SURE = float(os.environ.get("DSP_SKIP", "0") or 0)   # > 0: no DSpark pass in a round where every stream copies with at least this kept chance


def k_plan():
    import gen_ds4
    return gen_dspcopy.library(ROUND_MS, sure=SURE or 2.0, image=gen_ds4.VISION, calib=os.environ.get("DSP_CALIB", "1") == "1", compact=os.environ.get("DSP_COMPACT", "1") == "1")


def k_gather():
    """grid (blocks * depth): hg[b * depth + j] = h[b * 5 + j] (the head rows; row j proposes draft j)."""
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_gather") @ds4_dsp_gather(%rc: index) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rc, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%h_arg: buffer, %hg_arg: buffer, %rc_arg: index, %depth_arg: index, %tb_arg: index) {{
  %h, %hg = buffer.assume.noalias %h_arg, %hg_arg : buffer, buffer
  %rc = index.assume %rc_arg [range(%rc_arg, 1, 8192)] : index
  %depth = index.assume %depth_arg [range(%depth_arg, 1, 7)] : index
  %tb = index.assume %tb_arg [range(%tb_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c5 = index.constant {BLOCK} : index %o0 = index.constant 0 : offset
  %r_r = kernel.workgroup.id<x> : index %r = index.assume %r_r [lt(%r_r, %rc)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %b = index.div %r, %depth : index %j = index.rem %r, %depth : index
  %src_r = index.madd %b, %c5, %j : index %src = index.assume %src_r [lt(%src_r, %tb)] : index
  %hv = buffer.view %h[%o0] : buffer -> view<[%tb]x256x20xf32>
  %gv = buffer.view %hg[%o0] : buffer -> view<[%rc]x256x20xf32>
  %v = vector.load %hv[%src, %li, %c0] : view<[%tb]x256x20xf32> -> vector<20xf32>
  vector.store %v, %gv[%r, %li, %c0] : vector<20xf32>, view<[%rc]x256x20xf32>
  kernel.return
}}
"""


def k_store():
    """grid (t): the latent kv[tok] (f32 512) of every live token -> f16 at its position in draft-cache plane %plane."""
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_store") @ds4_dsp_store(%t: index) {{
  %c1 = index.constant 1 : index %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%kv_arg: buffer, %info_arg: buffer, %origins_arg: buffer, %arena_arg: buffer, %t_arg: index, %plane_arg: index, %blocks_arg: index, %pool_arg: index) {{
  %kv, %info, %origins, %arena = buffer.assume.noalias %kv_arg, %info_arg, %origins_arg, %arena_arg : buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %plane = index.assume %plane_arg [range(%plane_arg, 0, {LAYERS - 1})] : index
  %blocks = index.assume %blocks_arg [range(%blocks_arg, 0, 2147483646)] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 0, 2147483646)] : index
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index %o0 = index.constant 0 : offset
  %i0 = scalar.constant 0 : i32
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %iv = buffer.view %info[%o0] : buffer -> view<[%t]x4xi32>
  %row32 = view.load %iv[%tok, %c0] : view<[%t]x4xi32> -> i32
  %pos32 = view.load %iv[%tok, %c1] : view<[%t]x4xi32> -> i32
  %live32 = view.load %iv[%tok, %c2] : view<[%t]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %i0 : i32
  scf.if %live {{
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
    %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
    %off = func.call @ds4_dsp_offset(%origins, %row, %pos, %blocks, %plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
    %kvv = buffer.view %kv[%o0] : buffer -> view<[%t]x32x16xf32>
    %v = vector.load %kvv[%tok, %lane, %c0] : view<[%t]x32x16xf32> -> vector<16xf32>
    %vh = vector.fptrunc %v : vector<16xf32> to vector<16xf16>
    %dv = buffer.view %arena[%off] : buffer -> view<32x16xf16>
    vector.store %vh, %dv[%lane, %c0] : vector<16xf16>, view<32x16xf16>
  }}
  kernel.return
}}
"""


def k_attn():
    """The drafter attention reading its window (positions < P) from the row slot's ring, or from draft-cache plane %plane, and the
    block from kvc. Proposals run before the epoch's fork copy, so a span at its row's fork position reads the reader slot."""
    s = gen_ds4attn_pf.attn_dsp(BLOCK).replace('"ds4_attn_dsp"', '"ds4_attn_dspc"').replace("@ds4_attn_dsp(", "@ds4_attn_dspc(")
    if PACKED:
        own = "func.call @ds4_slot_base(%origins, %row) : (buffer, index) -> (offset)"
        assert s.count(own) == 1
        return s.replace(own, "func.call @ds4_window_base(%origins, %row, %s0) : (buffer, index, index) -> (offset)")
    a = s.index("          %wr = index.rem %w, %cring : index")
    b = s.index("          scf.yield %rk0, %rk1, %rk2, %rk3", a)
    page = """          %wbp = index.assume %w [range(%w, 0, 1048575)] : index
          %poff = func.call @ds4_dsp_offset(%origins, %row, %wbp, %blocks, %plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
          %rv = buffer.view %arena[%poff] : buffer -> view<512xf16>
""" + "".join(f"          %rk{j} = vector.load %rv[%sd{j}] : view<512xf16> -> vector<16xf16>\n" for j in range(4))
    return s[:a] + page + s[b:]


MARGIN = 20.0   # a word whose logit is further below the row's best cannot win in practice (the Markov bias spans ~40 around -10)


def k_lmax():
    """grid (rows): lmax[r] = max over the vocabulary of logits[r]."""
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_lmax") @ds4_dsp_lmax(%rc: index) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%rc, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%lg_arg: buffer, %mx_arg: buffer, %rc_arg: index) {{
  %lg, %mx = buffer.assume.noalias %lg_arg, %mx_arg : buffer, buffer
  %rc = index.assume %rc_arg [range(%rc_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %cq = index.constant {V // 4} : index %c256i = index.constant 256 : index %o0 = index.constant 0 : offset %ninf = scalar.constant -3.0e38 : f32
  %r_r = kernel.workgroup.id<x> : index %r = index.assume %r_r [lt(%r_r, %rc)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %lv = buffer.view %lg[%o0] : buffer -> view<[%rc]x{V // 4}x4xf32>
  %m = scf.for %q_r = [%li to %cq step %c256i](%a = %ninf : f32) -> (f32) {{
    %q = index.assume %q_r [range(%q_r, 0, {V // 4 - 1})] : index
    %x = vector.load %lv[%r, %q, %c0] : view<[%rc]x{V // 4}x4xf32> -> vector<4xf32>
    %b = vector.reduce<maxnumf> %x, %a : vector<4xf32>, f32
    scf.yield %b : f32
  }}
  %top = kernel.workgroup.reduce<maxnumf> %m : f32
  %lead = index.cmp eq, %li, %c0 : index
  scf.if %lead {{
    %mv = buffer.view %mx[%o0] : buffer -> view<[%rc]xf32>
    view.store %top, %mv[%r] : f32, view<[%rc]xf32>
  }}
  kernel.return
}}
"""


def markov():
    """Markov steps on the block layout: logits rows b * depth + step, prev = block anchor (step 0) or proposals[b depth + step - 1];
    writes proposals[b * depth + step] (ds4_dsp_mk / ds4_dsp_mpick, same math as gen_dspark.markov / pick)."""
    mk = gen_dspark.markov().replace('"ds4_dsp_markov"', '"ds4_dsp_mk"').replace("@ds4_dsp_markov(", "@ds4_dsp_mk(")
    mk = mk.replace("%i32w = scalar.constant 32 : i32 %bigi", "%i32w = scalar.constant 32 : i32 %i0x = scalar.constant 0 : i32 %bigi")
    old_prev = """  %tv = buffer.view %toks[%o0] : buffer -> view<[%spans]x8xi32>
  %prev32 = view.load %tv[%sp, %step] : view<[%spans]x8xi32> -> i32"""
    assert old_prev in mk
    mk = mk.replace(old_prev, """  %c5d = index.constant 5 : index %rcap = index.mul %spans, %depth : index %nblk = index.mul %spans, %c5d : index
  %dv_ = buffer.view %dids[%o0] : buffer -> view<[%nblk]xi32>
  %pv_ = buffer.view %toks[%o0] : buffer -> view<[%rcap]xi32>
  %isf = index.cmp eq, %step, %c0 : index
  %prev32 = scf.if %isf -> (i32) {
    %ab_r = index.mul %sp, %c5d : index %ab = index.assume %ab_r [lt(%ab_r, %nblk)] : index
    %anc = view.load %dv_[%ab] : view<[%nblk]xi32> -> i32
    scf.yield %anc : i32
  } else {
    %stp = index.assume %step [range(%step, 1, 4)] : index
    %pr_r = index.madd %sp, %depth, %stp : index %pr_s = index.sub %pr_r, %c1 : index
    %pri = index.assume %pr_s [lt(%pr_s, %rcap)] : index
    %prp = view.load %pv_[%pri] : view<[%rcap]xi32> -> i32
    scf.yield %prp : i32
  }""")
    mk = mk.replace("%row5 = index.madd %sp, %c5, %step : index\n  %nrow = index.mul %spans, %c5 : index",
                    "%row5 = index.madd %sp, %depth, %step : index\n  %nrow = index.mul %spans, %depth : index")
    mk = mk.replace("launch(%lg_arg: buffer, %m1_arg: buffer, %m2_arg: buffer, %toks_arg: buffer, %part_arg: buffer, %spans_arg: index, %step_arg: index)",
                    "launch(%lg_arg: buffer, %m1_arg: buffer, %m2_arg: buffer, %dids_arg: buffer, %toks_arg: buffer, %part_arg: buffer, %spans_arg: index, %step_arg: index, %depth_arg: index)")
    mk = mk.replace("%lg, %m1, %m2, %toks, %part = buffer.assume.noalias %lg_arg, %m1_arg, %m2_arg, %toks_arg, %part_arg : buffer, buffer, buffer, buffer, buffer",
                    "%lg, %m1, %m2, %dids, %toks, %part = buffer.assume.noalias %lg_arg, %m1_arg, %m2_arg, %dids_arg, %toks_arg, %part_arg : buffer, buffer, buffer, buffer, buffer, buffer\n"
                    "  %depth = index.assume %depth_arg [range(%depth_arg, 1, 7)] : index")
    a = mk.index("      %r16 = vector.load %m2v[%v, %c0]")
    b = mk.index("      %l = view.load %lgv[%lgr, %v]")
    c = mk.index("      %vi = index.cast %v : index to i32")
    d = mk.index("      scf.yield %nm, %ni : f32, i32", a)
    load = mk[b:mk.index("\n", b) + 1]
    body = mk[a:b] + mk[b + len(load):c] + mk[c:d]
    mk = (mk[:a] + load + "      %hot = scalar.cmpf ogt, %l, %floor : f32\n      %nm_h, %ni_h = scf.if %hot -> (f32, i32) {\n" + body
          + "        scf.yield %nm, %ni : f32, i32\n      } else {\n        scf.yield %m, %ib : f32, i32\n      }\n"
          + "      scf.yield %nm_h, %ni_h : f32, i32" + mk[d + len("      scf.yield %nm, %ni : f32, i32"):])
    e = mk.index("  %bm, %bi = scf.for %q")
    mk = (mk[:e] + "  %lxv = buffer.view %lmax_arg[%o0] : buffer -> view<[%nrow]xf32> %lx0 = view.load %lxv[%lgr] : view<[%nrow]xf32> -> f32\n"
          f"  %margin = scalar.constant {MARGIN!r} : f32 %floor = scalar.subf %lx0, %margin : f32\n" + mk[e:])
    mk = mk.replace("%depth_arg: index)", "%depth_arg: index, %lmax_arg: buffer)", 1)
    pk = gen_dspark.pick().replace('"ds4_dsp_pick"', '"ds4_dsp_mpick"').replace("@ds4_dsp_pick(", "@ds4_dsp_mpick(")
    old_st = """    %tv = buffer.view %toks[%o0] : buffer -> view<[%spans]x8xi32>
    %nx = index.add %step, %c1 : index
    view.store %w_i, %tv[%sp, %nx] : i32, view<[%spans]x8xi32>"""
    assert old_st in pk
    pk = pk.replace(old_st, """    %rcap = index.mul %spans, %depth : index
    %tv = buffer.view %toks[%o0] : buffer -> view<[%rcap]xi32>
    %pr_r = index.madd %sp, %depth, %step : index %pri = index.assume %pr_r [lt(%pr_r, %rcap)] : index
    view.store %w_i, %tv[%pri] : i32, view<[%rcap]xi32>""")
    pk = pk.replace("launch(%part_arg: buffer, %toks_arg: buffer, %spans_arg: index, %step_arg: index)",
                    "launch(%part_arg: buffer, %toks_arg: buffer, %spans_arg: index, %step_arg: index, %depth_arg: index)")
    pk = pk.replace("%step = index.assume %step_arg [range(%step_arg, 0, 4)] : index",
                    "%step = index.assume %step_arg [range(%step_arg, 0, 4)] : index\n  %depth = index.assume %depth_arg [range(%depth_arg, 1, 7)] : index")
    return mk + pk


# ---------------------------------------------------------------------------------------------------- programs

_DKS = set()
_SRC = {}
WARM_ROOTS = ["model"] * 2 + ["draft"] * 16
SLOT_ARGS = ", %torigins: buffer, %tstate: buffer" if PACKED else ""
PROPOSE_ROOTS = ["model"] * 6 + ["draft"]


class _Prog:
    """Parameter / scratch / constant bookkeeping for one drafter command program (root %w: the model's parameters)."""

    def __init__(self, tens, gemm, single):
        self.tens, self.params, self.lines, self.allocs, self.single = tens, {}, [], [], single
        self.ctx = ds4_block.Ctx(self.W, self.TY, self.k2_of, None, gemm=gemm)
        self.ctx.lines = self.lines

    def W(self, name):
        v = "%p_" + re.sub(r"[^A-Za-z0-9]", "_", name)
        self.params.setdefault(v, (name, self.tens[name]["bytes"]))
        return v

    def TY(self, v):
        if v in self.params:
            return f"view<{self.params[v][1]}xi8>"
        if re.fullmatch(r"%(t|tb|rc|spans|depth|c\d+x|k2_\d+|plane\d+|layer\d+|blocks|pool|og\d+|dsp_fb|dsp_win|cpl\d+|dstep\d+)", v):
            return "index"
        return "buffer"

    def k2_of(self, name):
        return int(self.tens[name + ".trellis"]["shape"][0]) // 8

    def launch(self, kern, grid, args):
        self.ctx.launch(kern, grid, args)

    def alloc(self, name, row_bytes, rows="%t"):
        self.allocs.append(f"  %{name}_rb = index.constant {row_bytes} : offset %{name}_sz = index.scale {rows}, %{name}_rb : index, offset -> offset\n"
                           f"  %{name} = buffer.alloca<global> align(256) %{name}_sz : buffer\n")

    def finish(self):
        _DKS.update(self.ctx.kernels)
        consts = sorted({k[1] for k in self.ctx.kernels if k[0] == "const"} | {0, 1, 512, 1280, 4096, 5120, 8192, 15360, 32768})
        k2s = sorted({self.k2_of(n[: -len(".trellis")]) for n, _ in self.params.values() if n.endswith(".trellis")})
        pre = [f"  %c{v}x = index.constant {v} : index" for v in consts] + [f"  %k2_{k} = index.constant {k} : index" for k in k2s]
        roots, srcs, par = [], [], []
        for v, (n, b) in sorted(self.params.items(), key=lambda kv: kv[1][0].startswith(("mtp.", "ds4.moe.mtp"))):
            mine = n.startswith(("mtp.", "ds4.moe.mtp"))
            if mine and not self.single:
                r = "%wd"
                if r not in roots:
                    roots.append(r)
                    srcs.append("draft")
            else:
                r = f"%wr{len(roots)}"
                roots.append(r)
                srcs.append("draft" if mine else "model")
            par.append(f'  {v} = command.parameter {r}, "{n}" : view<{b}xi8>')
        self.roots, self.sources = roots, srcs
        return "\n".join(pre + par) + "\n" + "".join(self.allocs) + "\n".join(self.lines) + "\n"


def _common(t_expr):
    return f"""  %spans = config.get @llm.spans : index
{t_expr}  %context = config.get @llm.context : index
  %pool = config.get @llm.pool : index
  %c15b = index.constant 15 : index %c16b = index.constant 16 : index
  %ctx15 = index.add %context, %c15b : index %blocks = index.div %ctx15, %c16b : index
  %o0 = index.constant 0 : offset{f" %dsp_win = index.constant {WINDOW_AT} : index" if PACKED else ""}
  %g63 = index.constant 63 : index %g64 = index.constant 64 : index %gt63 = index.add %t, %g63 : index
  %gtb = index.div %gt63, %g64 : index %t64 = index.mul %gtb, %g64 : index %gbig = index.cmp uge, %t, %g64 : index
  %gb8_from = index.constant 5 : index %gb8 = index.cmp uge, %t, %gb8_from : index
{gen_x3mm16.rows16("%t", "%t16")}
  %info_rb = index.constant 16 : offset %info_sz = index.scale %t, %info_rb : index, offset -> offset
  %info = buffer.alloca<global> align(256) %info_sz : buffer
"""


def warm_program(tens):
    P = _Prog(tens, gemm=True, single=True)
    import gen_ds4
    views, at = {}, 0
    P.allocs.append(gen_x3mm16.rows16("%twarm", "%tw16") + "\n")
    for n, row in (("xr", 15360 * 4), ("part", 4 * 5120 * 4)):   # the target is done: on its scratch
        P.allocs.append(f"  %{n}_rb = index.constant {row} : offset %{n}_sz = index.scale {'%tw16' if n == 'part' else '%twarm'}, %{n}_rb : index, offset -> offset\n")
        lines, views["%" + n] = gen_ds4.after_scratch("%" + n, f"%{n}_sz", at, "%features")
        P.allocs.append(lines)
        at += (int(os.environ["DS4_PREFILL"]) + 63) // 64 * 64 * row
    assert at <= gen_ds4.scratch_place()[1], at
    for n, b in (("mx", H * 4), ("mxn", H * 4), ("kvr", 512 * 4), ("kv", 512 * 4)):
        P.alloc(n, b)
    c, W = P.ctx, P.W
    c.linear("mtp.0.main_proj", "%features", 15360, 5120, "%mx", xs="%c15360x", xoff="%dsp_fb")
    P.launch("ds4_rmsnorm_5120", "%t", ["%mx", W("mtp.0.main_norm.weight"), "%mxn", "%info", "%t", "%c5120x", "%c5120x"])
    for j in range(LAYERS):
        p = f"mtp.{j}.attn"
        c.linear(p + ".wkv", "%mxn", 5120, 512, "%kvr")
        P.launch("ds4_rmsnorm_512", "%t", ["%kvr", W(p + ".kv_norm.weight"), "%kv", "%info", "%t", "%c512x", "%c512x"])
        P.launch("ds4_rope_1x512_plain", "%t", ["%kv", "%info", W("rope.plain.hi"), W("rope.plain.lo"), "%t"])
        P.lines.append(f"  %cpl{j} = index.constant {j} : index")
        if PACKED:
            P.launch("ds4_kv_fp8", "%t", ["%kv", "%info", "%t"])
            P.launch("ds4_ring_store", "%t", ["%kv", "%info", "%recs", "%torigins", "%tstate", "%t", f"%cpl{j}", "%dsp_win"])
        else:
            P.launch("ds4_dsp_store", "%t", ["%kv", "%info", "%origins", "%arena", "%t", f"%cpl{j}", "%blocks", "%pool"])
    plain = list(P.lines)
    tail = [ln.replace("[%t](", "[%td](").replace("[%t64, ", "[%td64, ") for ln in plain]
    if PACKED:
        tail = [ln.replace("%recs", "%tmeta").replace("(buffer, buffer, buffer,", "(buffer, buffer, view<[%tmeta_n]xi8>,") if "%recs" in ln else ln for ln in tail]
        plain = [ln.replace("%recs", "%metadata") for ln in plain]
    P.lines[:] = (gen_ds4tail.residual_lines("%features", TAPS * H * 4)
                  + ["  scf.if %gbig {", "  kernel.launch @g_token_info[%t](%t, %spans, %tmeta, %info) : [index](index, index, view<[%tmeta_n]xi8>, buffer)",
                     "  %td = func.call readonly @ds4_tail_count(%features, %tcnt_o, %t) : (buffer, offset, index) -> (index)",
                     "  %td64 = func.call readonly @ds4_tail_count64(%features, %tcnt_o, %t64) : (buffer, offset, index) -> (index)"]
                  + tail + ["  } else {", "  kernel.launch @g_token_info[%t](%t, %spans, %metadata, %info) : [index](index, index, buffer, buffer)"] + plain + ["  }"])
    P.alloc("infoh", 16)
    P.lines.append("  kernel.launch @g_token_info[%t](%t, %spans, %metadata, %infoh) : [index](index, index, buffer, buffer)")
    P.launch("ds4_dsp_hist", "%t", ["%metadata", "%infoh", "%tokens", "%origins", "%arena", "%t", "%blocks"])
    P.lines.append("  kernel.launch @ds4_dsp_learn(%metadata, %origins, %spans, %pool) : (buffer, buffer, index, index)")
    P.lines[:] = [gen_ds4.retype(ln, views) for text in P.lines for ln in text.split("\n")]
    body = P.finish()
    _SRC["warm"] = P.sources
    return f"""
// DSpark catch-up: the drafter's per-position latent K (= V) of every committed token, from the target's features
command.def public @llm_dflash_warm() launch({"".join(r + ": buffer, " for r in P.roots)} %features: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %tokens: buffer{SLOT_ARGS}) {{
{_common("  %t = config.get @llm.tokens : index" + chr(10))}  %tw_c = index.constant {gen_ds4tail.TAIL} : index %tw_s = index.mul %spans, %tw_c : index %tw_m = index.min %t64, %tw_s : index %twarm = scf.select %gbig, %tw_m, %t64 : index
{fb_lines()}{body}  command.return
}}
"""


def propose_program(tens):
    P = _Prog(tens, gemm=False, single=False)
    c, W = P.ctx, P.W
    c.live = True
    rows = [("x", 4 * H * 4), ("h", H * 4), ("y", H * 4), ("qa", 1280 * 4), ("qr", 1280 * 4), ("q", 32768 * 4), ("kvr", 512 * 4),
            ("kv", 512 * 4), ("o", 32768 * 4), ("ya", 8192 * 4), ("xr", 8192 * 4), ("part", 4 * 32768 * 4), ("sel", 512 * 4),
            ("mixa", 32 * 4), ("mixf", 32 * 4), ("mixid", 32 * 4), ("hdots", 4 * 32 * 4), ("ridx", 6 * 4), ("rwts", 6 * 4),
            ("mxr", 2 * 7 * 5120 * 4), ("mp1", 4 * 2 * 7 * 2304 * 4), ("mxr2", 7 * 2304 * 4), ("mp2", 2 * 7 * 5120 * 4),
            ("items", 6 * 6 * 4), ("shg", 2304 * 4), ("shu", 2304 * 4), ("sha", 2304 * 4)]
    for n, b in rows:
        P.alloc(n, b, "%t16" if n == "part" else "%t")
    L = P.lines
    L.append(f"""  kernel.launch @ds4_dsp_prepare(%epoch_spans, %spans, %epoch_tokens, %epoch, %target_tokens, %dmeta, %dids, %slots) : (index, index, index, buffer, buffer, buffer, buffer, buffer)""")
    L.append("  kernel.launch @g_token_info[%t](%t, %spans, %dmeta, %info) : [index](index, index, buffer, buffer)")
    P.alloc("keys", 4 * gen_dspcopy.SCAN_WGS, "%spans")
    P.alloc("copies", 4 * (gen_dspcopy.MAX_DRAFTS + 2), "%spans")
    P.alloc("gate", 16, "%spans")
    P.launch("ds4_dsp_scan", "%spans", ["%dmeta", "%dids", "%origins", "%arena", "%keys", "%spans", "%blocks"])
    P.launch("ds4_dsp_copy", "%spans", ["%dmeta", "%dids", "%origins", "%arena", "%keys", "%copies", "%spans", "%blocks"])
    L.append("  kernel.launch @ds4_dsp_gate(%dmeta, %copies, %origins, %gate, %spans, %pool) : (buffer, buffer, buffer, buffer, index, index)")
    own = len(L)
    P.launch("ds4_embed", "%t", ["%dids", W("embed.weight"), "%x", "%t"])
    P.launch("ds4_mix_identity", "%t", ["%mixid", "%t"])
    for j in range(LAYERS):
        p = f"mtp.{j}"
        a = p + ".attn"
        P.launch("ds4_hc_dots_c4", "%t", ["%x", W(p + ".hc_attn_fn"), "%hdots", "%t"])
        P.launch("ds4_hc_sinkhorn_wc4", "%t", ["%hdots", W(p + ".hc_attn_scale"), W(p + ".hc_attn_base"), "%mixa", "%t"])
        P.launch("ds4_hc_pre", "%t", ["%x", "%mixid" if j == 0 else "%mixf", W(p + ".attn_norm.weight"), "%h", "%t"])
        c.linear(a + ".wq_a", "%h", 5120, 1280, "%qa")
        P.launch("ds4_rmsnorm_1280", "%t", ["%qa", W(a + ".q_norm.weight"), "%qr", "%info", "%t", "%c1280x", "%c1280x"])
        c.linear(a + ".wq_b", "%qr", 1280, 32768, "%q")
        P.launch("ds4_rope_64x512_plain", "%t", ["%q", "%info", W("rope.plain.hi"), W("rope.plain.lo"), "%t"])
        c.linear(a + ".wkv", "%h", 5120, 512, "%kvr")
        P.launch("ds4_rmsnorm_512", "%t", ["%kvr", W(a + ".kv_norm.weight"), "%kv", "%info", "%t", "%c512x", "%c512x"])
        P.launch("ds4_rope_1x512_plain", "%t", ["%kv", "%info", W("rope.plain.hi"), W("rope.plain.lo"), "%t"])
        L.append(f"  %cpl{j} = index.constant {j} : index")
        if PACKED:
            P.launch("ds4_kv_fp8", "%t", ["%kv", "%info", "%t"])
        P.launch("ds4_attn_dspc", "%t", ["%q", "%kv", "%info", "%dmeta", *(("%torigins", "%tstate") if PACKED else ("%origins", "%arena")), "%sel", W(a + ".attn_sink"), "%part", "%t",
                                         *([f"%cpl{j}", "%c0x", "%dsp_win"] if PACKED else ["%c0x", f"%cpl{j}", "%c0x"]), "%blocks", "%pool"])
        P.launch("ds4_attn_fin", "%t", ["%part", "%info", W("rope.plain.hi"), W("rope.plain.lo"), "%o", "%t"])
        for g in range(8):
            c.consts(g * 4096, g * 1024)
            if j == 0:
                L.append(f"  %og{g} = index.mul %t, %c{g * 4096}x : index")
            c.linear(f"{a}.wo_a.slice.{g}", "%o", 4096, 1024, "%ya", xs="%c4096x", xoff=f"%og{g}", ys="%c8192x", yoff=f"%c{g * 1024}x")
        c.linear(a + ".wo_b", "%ya", 8192, 5120, "%y")
        P.launch("ds4_hc_post", "%t", ["%x", "%y", "%mixa", "%t"])
        P.launch("ds4_hc_dots_c4", "%t", ["%x", W(p + ".hc_ffn_fn"), "%hdots", "%t"])
        P.launch("ds4_hc_sinkhorn_wc4", "%t", ["%hdots", W(p + ".hc_ffn_scale"), W(p + ".hc_ffn_base"), "%mixf", "%t"])
        P.launch("ds4_hc_pre", "%t", ["%x", "%mixa", W(p + ".ffn_norm.weight"), "%h", "%t"])
        P.launch("ds4_dsp_router", "%t", ["%h", W(p + ".ffn.gate.weight"), W(p + ".ffn.gate.bias"), "%ridx", "%rwts", "%t"])
        P.launch("ds4_route_mask", "%t", ["%ridx", "%info", "%t"])
        m = f"ds4.moe.mtp{j}"
        P.launch("x3mr_rot13_ns_q", "%t", ["%h", "%ridx", W(m + ".suh13"), "%mxr", "%t"])
        P.launch("x3ms_group", "%t", ["%ridx", "%items", "%t"])
        P.launch("x3ms_gmv_gu_s4", "%t", ["%mxr", "%items", W(m + ".blob"), W(m + ".table"), "%mp1", "%t"])
        P.launch("x3mr_act_ns_q_s4", "%t", ["%mp1", "%ridx", "%rwts", W(m + ".svh13"), W(m + ".suh2"), "%mxr2", "%t"])
        P.launch("x3ms_gmv_dn_s2", "%t", ["%mxr2", "%items", W(m + ".blob"), W(m + ".table"), "%mp2", "%t"])
        P.launch("x3mr_out_ns_s2", "%t", ["%mp2", "%ridx", W(m + ".svh2"), "%y", "%t"])
        se = p + ".ffn.shared_experts"
        c.linear(se + ".w1", "%h", 5120, 2304, "%shg")
        c.linear(se + ".w3", "%h", 5120, 2304, "%shu")
        P.launch("ds4_swiglu", "%t", ["%shg", "%shu", "%sha", "%t"])
        c.linear(se + ".w2", "%sha", 2304, 5120, "%y", acc="%c1x")
        P.launch("ds4_hc_post", "%t", ["%x", "%y", "%mixf", "%t"])
    P.launch("ds4_hc_pre", "%t", ["%x", "%mixf", W("mtp.2.norm.weight"), "%h", "%t"])
    # head over block rows 0 .. depth - 1 (row j proposes draft j), then the Markov chain and publication
    P.alloc("hg", H * 4, "%rc")
    P.alloc("hxr", H * 4, "%rc")
    P.alloc("hpart", 4 * V * 4, "%rc16")
    P.alloc("logits", V * 4, "%rc")
    P.alloc("prop", 8 * 4, "%spans")
    P.alloc("mpart", gen_dspark.NBLK * 8, "%spans")
    L.append("  kernel.launch @ds4_dsp_gather[%rc](%h, %hg, %rc, %depth, %t) : [index](buffer, buffer, index, index, index)")
    hs, hv = W("head.suh"), W("head.svh")
    ht = W("head.trellis")
    L.append(f"  kernel.launch @x3rt_act_k5120[%rc](%hg, {hs}, %hxr, %rc, %c5120x, %c0x) : [index](buffer, {P.TY(hs)}, buffer, index, index, index)")
    P.alloc("hlive", 16, "%rc")
    L.append("  kernel.launch @ds4_rows_live[%rc](%dmeta, %hlive, %rc, %depth) : [index](buffer, buffer, index, index)")
    L.append("  %h8f = index.constant 5 : index %h8 = index.cmp uge, %rc, %h8f : index\n  scf.if %h8 {")
    epi = lambda v: f"  kernel.launch @x3rt_{v}_n{V}_s4[%rc](%hpart, {hv}, %logits, %rc, %c{V}x, %c0x, %c0x) : [index](buffer, {P.TY(hv)}, buffer, index, index, index, index)"
    k2 = P.k2_of("head")
    L += [f"  kernel.launch @{gen_x3mm16.name(k2, 4, live=True)}[%rc, %c{V}x](%rc, %c5120x, %c{V}x, %hxr, {ht}, %hpart, %hlive) : [index, index](index, index, index, buffer, {P.TY(ht)}, buffer, buffer)",
          epi("epi16"), "  } else {",
          f"  kernel.launch @x3rt_mv_n{V}_k5120_s4_lv[%rc](%hxr, {ht}, %hpart, %rc, %k2_{k2}, %hlive) : [index](buffer, {P.TY(ht)}, buffer, index, index, buffer)",
          epi("epi"), "  }"]
    c.consts(V)
    m1, m2 = W("mtp.2.markov_head.markov_w1.weight"), W("mtp.2.markov_head.markov_w2.weight")
    P.alloc("lmax", 4, "%rc")
    L.append("  kernel.launch @ds4_dsp_lmax[%rc](%logits, %lmax, %rc) : [index](buffer, buffer, index)")
    for s in range(BLOCK):
        L.append(f"""  %dstep{s} = index.constant {s} : index %don{s} = index.cmp ult, %dstep{s}, %depth : index
  scf.if %don{s} {{
    kernel.launch @ds4_dsp_mk[%spans](%logits, {m1}, {m2}, %dids, %prop, %mpart, %spans, %dstep{s}, %depth, %lmax) : [index](buffer, {P.TY(m1)}, {P.TY(m2)}, buffer, buffer, buffer, index, index, index, buffer)
    kernel.launch @ds4_dsp_mpick[%spans](%mpart, %prop, %spans, %dstep{s}, %depth) : [index](buffer, buffer, index, index, index)
  }}""")
    wc = W("mtp.2.confidence_head.proj.weight")
    P.alloc("conf", 8 * 4, "%spans")
    L.append(f"  kernel.launch @ds4_dsp_conf[%spans](%hg, {wc}, {m1}, %dids, %prop, %conf, %spans, %depth) : [index](buffer, {P.TY(wc)}, {P.TY(m1)}, buffer, buffer, buffer, index, index)")
    if SURE:
        L[own:] = [f"  %{n}_open = func.call readonly @ds4_dsp_open(%gate, %{n}) : (buffer, index) -> (index)" for n in ("t", "spans", "rc")] + [
            re.sub(r"(kernel\.launch @\w+)\[%(t|spans|rc)\]", r"\1[%\2_open]", ln) for ln in L[own:]]
    L.append("  kernel.launch @ds4_dsp_plan(%epoch, %target_tokens, %dmeta, %slots, %prop, %conf, %copies, %origins, %gate, %spans, %epoch_spans, %epoch_tokens, %depth, %pool) : "
             "(buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, index, index, index, index, index)")
    body = P.finish()
    _SRC["propose"] = P.sources
    head = _common(f"""  %width = config.get @llm.width : index
  %c1w = index.constant 1 : index %drafts = index.sub %width, %c1w : index %cdd = index.constant {DEPTH} : index %depth = index.min %drafts, %cdd : index
  %c5w = index.constant {BLOCK} : index %t = index.mul %spans, %c5w : index %rc = index.mul %spans, %depth : index
{gen_x3mm16.rows16("%rc", "%rc16")}
""")
    return f"""
// DSpark proposals: one 5-row block per PROPOSE span through the three drafter layers, the EXL3 head and the Markov chain
command.def public @llm_dflash_propose() launch({"".join(r + ": buffer, " for r in P.roots)} %epoch: buffer, %target_tokens: buffer, %origins: buffer, %arena: buffer{SLOT_ARGS}) {{
  %epoch_spans = config.get @llm.epoch_spans : index
  %epoch_tokens = config.get @llm.epoch_tokens : index
{head}  %dmeta_b = index.constant {16 + 36 * 1024} : offset
  %dmeta = buffer.alloca<global> align(256) %dmeta_b : buffer
  %c4o = index.constant 4 : offset
  %dids_sz = index.scale %t, %c4o : index, offset -> offset
  %dids = buffer.alloca<global> align(256) %dids_sz : buffer
  %slots_sz = index.scale %spans, %c4o : index, offset -> offset
  %slots = buffer.alloca<global> align(256) %slots_sz : buffer
{body}  command.return
}}
""".replace(", %target_tokens_unused", "")


def programs(tens):
    w, p = warm_program(tens), propose_program(tens)
    assert _SRC["warm"] == WARM_ROOTS and _SRC["propose"] == PROPOSE_ROOTS, _SRC
    decls = ("config.decl @llm.epoch_spans : %value: index where [range(%value, 1, 8192)]\n\n"
             "config.decl @llm.epoch_tokens : %value: index where [range(%value, 1, 8192)]\n")
    return decls + w + p


def kernel_text():
    """The drafter's own kernels (its EXL3 linear shapes join the trunk's kernel set through _DKS)."""
    return (k_feat_tap() + k_prepare() + k_gather() + k_conf() + k_plan() + ("" if PACKED else k_store()) + k_attn() + k_lmax() + markov() + gen_dspark.router()
            + gen_ds4attn.rmsnorm(H))
