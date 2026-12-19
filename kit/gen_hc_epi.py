"""Exact epilogue fusion of the decode hyper-connection mixer (choice decode.hc.fused = 4, HC_DECODE_FUSED=4): the chain's
five launches (g_hc_pp[_post]_q8_x16, the Q8_0 down matvec, g_hc_act_q8, the Q8_0 up matvec, g_hc_mix_q8) become three, and
every output is bit-identical to the chain:

  g_hc_pp[_post]_q8_x16   unchanged
  g_hc_dna_q8             the 4-token down matvec (its text) + g_hc_act_q8 as a last-arriver epilogue per 32 rank columns
  g_hc_upm_q8             the 4-token up matvec (its text) + g_hc_mix_q8 as a last-arriver epilogue per 32 hidden features

Last arriver: after its outputs are stored, a workgroup releases them (device fence), and its lane 0 adds 1 to the counter of
its column group (acq_rel atomic); the workgroup that brings the counter to the group's arrival count subtracts it again (the
counter is 0 for the next launch), acquires, and runs the small kernel's arithmetic for that group (lane = 8 token + k:
columns 32 g + 4 k .. + 3, the same 8-lanes-per-int8-group layout and xor shuffles as the chain's kernels; max and code sums
do not depend on the order). Nothing waits for another workgroup, so no co-residency is needed (unlike gen_hc_exact).
Packets of at most 4 tokens (one token group of the 4-token matvecs); the counters are %sync[0 .. 63], zeroed once per command
execution by g_hc_fd_zero. The scratch the chain writes and nobody reads on this path (hd f32) is not written.

BF16 mixer matrices (hc.weights src of a BF16 checkpoint): the same three launches over the BF16 matvecs the chain launches
(gen_hc_mvb.py, f32 activations): g_hc_dna_bf16 (BF16 down; the act epilogue writes the f32 hd the BF16 up matvec reads),
g_hc_dna_q8_f32o (Q8_0 down from the int8 rows, f32 hd for a BF16 up), g_hc_upm_bf16 (BF16 up from f32 hd + the mix epilogue).

Kernel tests (make_kernel_tests.py 7c, HC_DECODE_FUSED=4) compare every output bitwise against the chain on a real mixer;
the negative control's act epilogue reads its neighbour lane's columns (a group-mapping bug) and must FAIL.
"""
import re

import gen_hc
import mv_rows

TMAX = 4


def names():
    return ["g_hc_fd_zero", "g_hc_dna_q8", "g_hc_upm_q8", "g_hc_dna_bf16", "g_hc_dna_q8_f32o", "g_hc_upm_bf16"]


def dna_name(fdn, fup):
    """The fused down kernel of a mixer with down format FDN and up format FUP (None: no fused form)."""
    return {("q8_0", "q8_0"): "g_hc_dna_q8", ("q8_0", "bf16"): "g_hc_dna_q8_f32o", ("bf16", "bf16"): "g_hc_dna_bf16"}.get((fdn, fup))


def upm_name(fup):
    return {"q8_0": "g_hc_upm_q8", "bf16": "g_hc_upm_bf16"}[fup]


def _retext(src, name, extra):
    old = re.search(r'kernel\.def export\("([^"]+)"\)', src).group(1)
    t = src.replace(f'export("{old}") @{old}(', f'export("{name}") @{name}(', 1)
    sig = "%x: buffer, %w: buffer, %y: buffer) {\n"
    assert t.count(sig) == 1, name
    t = t.replace(sig, f"%x: buffer, %w: buffer, %y: buffer, {extra}) {{\n", 1)
    end = "  kernel.return\n}\n"
    assert t.endswith(end) and t.count("kernel.return") == 1, name
    return t[:-len(end)], end


def _arrive(cg, n):
    """Release, count, and branch on being the group's last arriver (returns the text up to the open scf.if)."""
    return ("  // ---- last-arriver epilogue (gen_hc_epi)\n"
            "  buffer.fence scope(device) ordering(release)\n"
            "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
            "  %E_flb = index.constant 16 : offset\n  %E_fl = buffer.alloca<workgroup> align(16) %E_flb : buffer\n"
            "  %E_fv = buffer.view %E_fl[%zero] : buffer -> view<4xi32>\n"
            f"{cg}"
            "  %E_l0 = index.cmp eq, %workitem, %c0 : index\n"
            "  scf.if %E_l0 {\n"
            "    %E_sv = buffer.view %e_sync[%zero] : buffer -> view<64xi32>\n"
            "    %E_one = scalar.constant 1 : i32\n"
            "    %E_old = view.atomic.rmw<addi> %E_one, %E_sv[%E_cg] {ordering = acq_rel, scope = device} : i32, view<64xi32> -> i32\n"
            f"    %E_nm1 = scalar.constant {n - 1} : i32\n"
            "    %E_last = scalar.cmpi eq, %E_old, %E_nm1 : i32\n"
            "    scf.if %E_last {\n"
            f"      %E_mn = scalar.constant {-n} : i32\n"
            "      %E_rs = view.atomic.rmw<addi> %E_mn, %E_sv[%E_cg] {ordering = relaxed, scope = device} : i32, view<64xi32> -> i32\n"
            "      view.store %E_one, %E_fv[%c0] : i32, view<4xi32>\n"
            "    } else {\n"
            "      %E_z = scalar.constant 0 : i32\n"
            "      view.store %E_z, %E_fv[%c0] : i32, view<4xi32>\n"
            "    }\n"
            "  }\n"
            "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
            "  %E_f = view.load %E_fv[%c0] : view<4xi32> -> i32\n"
            "  %E_zi = scalar.constant 0 : i32\n"
            "  %E_go = scalar.cmpi ne, %E_f, %E_zi : i32\n"
            "  %E_c8 = index.constant 8 : index\n  %E_c4 = index.constant 4 : index\n  %E_c32 = index.constant 32 : index\n"
            "  %E_tk = index.div %workitem, %E_c8 : index\n  %E_k = index.rem %workitem, %E_c8 : index\n"
            "  %E_in = index.cmp ult, %workitem, %E_c32 : index\n  %E_tl = index.cmp ult, %E_tk, %tokens : index\n"
            "  %E_lv = scalar.andi %E_in, %E_tl : i1\n  %E_run = scalar.andi %E_go, %E_lv : i1\n"
            "  scf.if %E_go {\n    buffer.fence scope(device) ordering(acquire)\n  }\n"
            "  scf.if %E_run {\n"
            "    %E_tok = index.assume %E_tk [range(%E_tk, 0, 3)] : index\n"
            "    %E_k4 = index.mul %E_k, %E_c4 : index\n    %E_f0 = index.mul %E_cg, %E_c32 : index\n"
            "    %E_col = index.add %E_f0, %E_k4 : index\n")


def _q8(p, v, idx, W, out):
    q = gen_hc._q8_lines(p, v, idx, W, "    ")
    return re.sub(r"%token\b", "%E_tok", q).replace("%q8_codes", f"%{p}_cdv").replace("%q8_meta", f"%{p}_mtv"), (
        f"  %{p}_mb = index.constant {W} : offset\n  %{p}_moff = index.scale %tokens, %{p}_mb : index, offset -> offset\n"
        f"  %{p}_cdv = buffer.view {out}[%zero] : buffer -> view<[%tokens]x{W // 32}x8xi32>\n"
        f"  %{p}_mtv = buffer.view {out}[%{p}_moff] : buffer -> view<[%tokens]x{W // 32}x2xf32>\n")


def _consts():
    """gen_hc._q8_consts without its views (they name %hq)."""
    return gen_hc._q8_consts(32).split("  %q8_mbytes")[0]


def emit_dna(geo, mv_src, neg=False, wfmt="q8_0", f32o=False, mvb_src=None):
    """Down matvec (rank rows of K = HC * hidden) + g_hc_act_q8 per 32 rank columns: hdr as the chain, hd16q (int8 rows), or
    with F32O hd (f32, for a BF16 up matvec). WFMT bf16: the down matvec is mvb_src(K) (gen_hc_mvb, f32 hn rows)."""
    H, HC, R = int(geo["hidden"]), int(geo["hc"]), int(geo["rank"])
    src = mvb_src(HC * H) if wfmt == "bf16" else mv_src(HC * H, mv_rows.iq_r(R, HC * H, 4))
    rows = int(re.search(r"%rows_per = index\.constant (\d+) : index", src).group(1))
    assert 32 % rows == 0
    name = ("g_hc_dna_bf16" if wfmt == "bf16" else "g_hc_dna_q8_f32o" if f32o else "g_hc_dna_q8") + ("_negrev" if neg else "")
    t, end = _retext(src, name, "%e_hq: buffer, %e_sync: buffer")
    cg = "  %E_cgd = index.div %row_base, %E_c32a : index\n  %E_cg = index.assume %E_cgd [range(%E_cgd, 0, 63)] : index\n"
    t += _arrive("  %E_c32a = index.constant 32 : index\n" + cg, 32 // rows)
    q, views = _q8("Eq", "%E_o", "%E_cc", R, "%e_hq")
    act = (f"    %E_cc = index.assume %E_col [range(%E_col, 0, {R - 4}), multiple_of(%E_col, 4)] : index\n"
           f"    %E_dr = buffer.view %y[%zero] : buffer -> view<[%tokens]x{R}xf32>\n"
           f"    %E_v = vector.load %E_dr[%E_tok, %E_cc] : view<[%tokens]x{R}xf32> -> vector<4xf32>\n"
           f"    %E_scale = vector.splatf {1.0 / HC!r} : vector<4xf32>\n"
           "    %E_g = vector.mulf %E_v, %E_scale : vector<4xf32>\n"
           "    %E_sg = vector.logisticf<afn> %E_g : vector<4xf32>\n")
    act += "    %E_o = vector.mulf %E_g, %E_sg : vector<4xf32>\n"
    if neg:   # a group-mapping bug: each lane reads the next lane's 4 columns (k + 1 mod 8)
        act = act.replace("[%E_tok, %E_cc]", "[%E_tok, %E_ncc]", 1).replace(
            "    %E_dr = ", "    %E_c1n = index.constant 1 : index\n    %E_kn0 = index.add %E_k, %E_c1n : index\n"
            "    %E_kn = index.rem %E_kn0, %E_c8 : index\n    %E_kn4 = index.mul %E_kn, %E_c4 : index\n"
            "    %E_nc0 = index.add %E_f0, %E_kn4 : index\n"
            f"    %E_ncc = index.assume %E_nc0 [range(%E_nc0, 0, {R - 4}), multiple_of(%E_nc0, 4)] : index\n    %E_dr = ", 1)
    if f32o or wfmt == "bf16":   # g_hc_act_q8's f32 hd (the BF16 up matvec's input), no int8 rows
        act += (f"    %E_hdv = buffer.view %e_hq[%zero] : buffer -> view<[%tokens]x{R}xf32>\n"
                f"    vector.store %E_o, %E_hdv[%E_tok, %E_cc] : vector<4xf32>, view<[%tokens]x{R}xf32>\n")
        return t + act + "  }\n" + end
    return t.replace("  // ---- last-arriver epilogue", _consts() + views + "  // ---- last-arriver epilogue", 1) + act + q + "  }\n" + end


def emit_upm(geo, mv_src, wfmt="q8_0", mvb_src=None):
    """Up matvec (HC * hidden rows of K = rank) + g_hc_mix_q8 per 32 hidden features: hm as the chain, h f32, h16q.
    WFMT bf16: the up matvec is mvb_src(K) (gen_hc_mvb, f32 hd rows)."""
    H, HC, R = int(geo["hidden"]), int(geo["hc"]), int(geo["rank"])
    W = HC * H
    src = mvb_src(R) if wfmt == "bf16" else mv_src(R, mv_rows.iq_r(W, R, 4))
    rows = int(re.search(r"%rows_per = index\.constant (\d+) : index", src).group(1))
    assert 32 % rows == 0
    t, end = _retext(src, "g_hc_upm_bf16" if wfmt == "bf16" else "g_hc_upm_q8", "%e_hn: buffer, %e_h: buffer, %e_hq: buffer, %e_sync: buffer")
    cg = (f"  %E_cH = index.constant {H} : index\n  %E_fr = index.rem %row_base, %E_cH : index\n"
          "  %E_cgd = index.div %E_fr, %E_c32a : index\n  %E_cg = index.assume %E_cgd [range(%E_cgd, 0, 63)] : index\n")
    assert H // 32 <= 64
    t += _arrive("  %E_c32a = index.constant 32 : index\n" + cg, HC * 32 // rows)
    q, views = _q8("Em", "%E_o", "%E_cc", H, "%e_hq")
    mix = (f"    %E_cc = index.assume %E_col [range(%E_col, 0, {H - 4}), multiple_of(%E_col, 4)] : index\n"
           f"    %E_mv = buffer.view %y[%zero] : buffer -> view<[%tokens]x{W}xf32>\n"
           f"    %E_hnv = buffer.view %e_hn[%zero] : buffer -> view<[%tokens]x{W}xf32>\n"
           f"    %E_hv = buffer.view %e_h[%zero] : buffer -> view<[%tokens]x{H}xf32>\n"
           f"    %E_scale = vector.splatf {1.0 / HC!r} : vector<4xf32>\n    %E_zero4 = vector.splatf 0.0 : vector<4xf32>\n")
    acc = "%E_zero4"
    for s in range(HC):
        mix += (f"    %E_off{s} = index.constant {s * H} : index\n    %E_cs{s}_raw = index.add %E_cc, %E_off{s} : index\n"
                f"    %E_cs{s} = index.assume %E_cs{s}_raw [range(%E_cs{s}_raw, {s * H}, {s * H + H - 4}), multiple_of(%E_cs{s}_raw, 4)] : index\n"
                f"    %E_m{s} = vector.load %E_mv[%E_tok, %E_cs{s}] : view<[%tokens]x{W}xf32> -> vector<4xf32>\n"
                f"    %E_h{s} = vector.load %E_hnv[%E_tok, %E_cs{s}] : view<[%tokens]x{W}xf32> -> vector<4xf32>\n"
                f"    %E_sg{s} = vector.logisticf<afn> %E_m{s} : vector<4xf32>\n"
                f"    %E_p{s} = vector.mulf %E_sg{s}, %E_h{s} : vector<4xf32>\n"
                f"    %E_a{s} = vector.addf {acc}, %E_p{s} : vector<4xf32>\n")
        acc = f"%E_a{s}"
    mix += (f"    %E_o = vector.mulf {acc}, %E_scale : vector<4xf32>\n"
            f"    vector.store %E_o, %E_hv[%E_tok, %E_cc] : vector<4xf32>, view<[%tokens]x{H}xf32>\n")
    return t.replace("  // ---- last-arriver epilogue", _consts() + views + "  // ---- last-arriver epilogue", 1) + mix + q + "  }\n" + end


def emit(name, geo, mv_src, mvb_src=None):
    """mv_src(K, R): the build's 4-token int8 Q8_0 matvec text with R rows per workgroup (mv_rows.iq_r, as the chain);
    mvb_src(K): its 4-token BF16 matvec text (gen_hc_mvb)."""
    base = name[:-len("_negrev")] if name.endswith("_negrev") else name
    if base in ("g_hc_dna_q8", "g_hc_dna_q8_f32o", "g_hc_dna_bf16"):
        return emit_dna(geo, mv_src, neg=base != name, wfmt="bf16" if "bf16" in base else "q8_0",
                        f32o=base.endswith("_f32o"), mvb_src=mvb_src)
    if name in ("g_hc_upm_q8", "g_hc_upm_bf16"):
        return emit_upm(geo, mv_src, wfmt="bf16" if "bf16" in name else "q8_0", mvb_src=mvb_src)
    raise KeyError(name)
