"""Kernel-test cases for the %huge HC prefill mixer chain of choice prefill.hc.rebuild (hc_llm.py, make_kernel_tests.py), added
only when the package under test has its kernels:

    g_hc_pp_post_inv_live_x16 -> g_hcks_<fmt>_m256_ks4_xr -> g_hc_act_ks_f16_lv -> g_hcmx_<fmt>_m256_xr

on real mixer weights (the first layer's FFN down/inject/up, quantized to the package's hc.weights format) at serving shapes:
a 256-row tile with 1 / 63 / 64 / 65 live rows (the rest dead), 512 rows with a dead gap and a partial live tile, and 4096
rows of three spans at scattered positions with a dead gap and a dead last tile. Each case checks the combined f16 residual
(padded rows), the per-stream inject partials, the mixed row (f32 and its f16 operand) and its row scales against a float64
reference of llama.cpp's math on the same quantized weights.

hc_xr_ab_<t>: the old chain (g_hc_pp_post_h16_live_kt_x16 as a kt_ copy -> g_hcks_*_kt -> act -> g_hcmx_*_kt ->
g_row_scale_f16_live_lv) against the new one on the same input: inject partials bit-equal, the mixed row within the GEMM
tolerance, row scales bit-equal. hc_xr_t512_partial_negcontrol: the new chain fed the
unpadded residual (a row-stride error) must fail."""
import re
import os

import numpy as np

import gen_hc
import gen_hc_gemm
import gen_hc_mvb
import hc_llm


def _q8_0(m):
    b = m.reshape(m.shape[0], -1, 32).astype(np.float32)
    d = np.abs(b).max(-1) / 127
    idv = np.where(d > 0, 1 / np.where(d > 0, d, 1), 0)
    v = b * idv[..., None]
    q = np.clip(np.trunc(v + np.copysign(0.5, v)), -127, 127).astype(np.int8)
    blk = np.zeros(b.shape[:2] + (34,), np.uint8)
    blk[..., :2] = d.astype(np.float16)[..., None].view(np.uint8)
    blk[..., 2:] = q.view(np.uint8)
    return blk.reshape(-1).view(np.int8)


def _q4_0(m):
    b = m.reshape(m.shape[0], -1, 32).astype(np.float32)
    i = np.abs(b).argmax(-1)
    mx = np.take_along_axis(b, i[..., None], -1)[..., 0]
    d = mx / -8
    idv = np.where(d != 0, 1 / np.where(d != 0, d, 1), 0)
    q = np.minimum(15, np.trunc(b * idv[..., None] + 8.5)).astype(np.uint8)
    blk = np.zeros(b.shape[:2] + (18,), np.uint8)
    blk[..., :2] = d.astype(np.float16)[..., None].view(np.uint8)
    blk[..., 2:] = q[..., :16] | (q[..., 16:] << 4)
    return blk.reshape(-1).view(np.int8)


def _bf16(m):
    """f32 -> BF16 bit patterns (round to nearest even), as int8 bytes: hc.weights src's BF16 mixer matrices."""
    u = np.ascontiguousarray(m, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).reshape(-1).view(np.int8)


def _has(k, lib, cases):
    """Kernel K is defined: exported by the package (LIB) or already appended to CASES (a second appender must not redefine it)."""
    return f'export("{k}")' in lib or any(f'export("{k}")' in c for c in cases)


_QZ = {"q8_0": _q8_0, "q4_0": _q4_0, "bf16": _bf16}   # the mixer matrix formats (hc.weights; src: bf16 or q8_0 per matrix)


def _lib_fmts(lib, pat):
    """The weight formats of the package's kernels matching PAT (a regex with one format group), sorted."""
    return sorted(set(re.findall(pat, lib)))


def _ty(shape, t):
    return "tensor<" + "x".join(map(str, shape)) + f"x{t}>"


def _info(t, live, spans=None):
    """[t]x4 i32 token records: row (-1 dead), position, live, span."""
    info = np.zeros((t, 4), np.int32)
    info[:, 0] = np.arange(t)
    info[:, 1] = np.arange(t) if spans is None else spans[1]
    info[:, 2] = live
    info[:, 3] = 0 if spans is None else spans[0]
    info[live == 0, 0] = -1
    return info


def _shapes():
    """(tag, t, live mask, spans or None)."""
    out = []
    for n in (1, 63, 64, 65):
        lv = np.zeros(256, np.int32); lv[:n] = 1
        out.append((f"t256_live{n}", 256, lv, None))
    lv = np.zeros(512, np.int32); lv[:300] = 1; lv[100:109] = 0
    out.append(("t512_partial", 512, lv, None))
    t = 4096
    lv = np.ones(t, np.int32); lv[1500:1509] = 0; lv[t - 256:] = 0
    span = np.zeros(t, np.int32); span[1300:2900] = 1; span[2900:] = 2
    pos = np.arange(t, dtype=np.int32); pos[1300:2900] = 77 + np.arange(1600); pos[2900:] = 40000 + np.arange(t - 2900)
    out.append(("t4096_spans", t, lv, (span, pos)))
    return out


def kernel_cases(cfg, cases, out, T, ks="", lib=None):
    hc = hc_llm.HC(cfg)
    fmt, geo = hc.fmt, hc.ggeo
    pad = geo.get("x16_pad", 0)
    if not lib or ks or not hc.rebuild or f'export("g_hcmx_{fmt}_m256_xr")' not in lib:
        return cases
    H, HC, R, eps = hc.H, hc.HC, hc.R, cfg["rms_eps"]
    W, XS = H * HC, H * HC + pad
    L = next(i for i in range(cfg["layers"]) if f"blk.{i}.hc_ffn_up.weight" in T)
    def f32(name):   # BF16 / F32 GGUF tensor -> f32 [rows, cols] (1-D for vectors)
        t = T[name]; a = np.asarray(t.data)
        if t.tensor_type.name == "BF16":   # raw bytes
            a = (a.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(a.shape[0], -1)
        return a.astype(np.float32).reshape(a.shape[0], -1) if a.ndim == 2 else a.astype(np.float32).reshape(-1)
    di = f32(f"blk.{L}.hc_ffn_down_inject.weight") if f"blk.{L}.hc_ffn_down_inject.weight" in T else None
    if di is None or di.shape[0] < R + HC:
        return cases
    up, gam = f32(f"blk.{L}.hc_ffn_up.weight"), f32(f"blk.{L}.hc_ffn_norm.weight")
    qz = _q8_0 if fmt == "q8_0" else _q4_0
    wd, wu, iw = qz(di[:R]), qz(up), di[R:R + HC].reshape(-1).copy()
    deq = gen_hc_gemm.dequant_q8_0 if fmt == "q8_0" else gen_hc_gemm.dequant_q4_0
    Wd, Wu = deq(wd, R, W).astype(np.float64), deq(wu, W, R).astype(np.float64)
    pre = "hcxr_"
    for n, a in (("wd", wd), ("wu", wu), ("iw", iw), ("gam", gam)):
        np.save(os.path.join(out, f"{pre}{n}.npy"), a)
    WB = len(wd)
    # the old chain: its pre kernel as a kt_ copy (unpadded residual; the package no longer emits it), its _kt GEMMs from the
    # package (they stay for the other mixers). Only the one copy: more kernels in the combined module overflow its value ids.
    old = {"pp": "g_hc_pp_post_h16_live_kt_x16", "ks": f"g_hcks_{fmt}_m256_ks{gen_hc_gemm.KS}_kt", "mx": f"g_hcmx_{fmt}_m256_kt"}
    pp_old = "kt_" + old["pp"]
    cases.append(gen_hc.emit(old["pp"], dict(hc.geo, x16_pad=0)).replace(f"@{old['pp']}(", f"@{pp_old}(")
                 .replace(f'export("{old["pp"]}")', f'export("{pp_old}")'))
    new_ks, new_mx = f"g_hcks_{fmt}_m256_ks{gen_hc_gemm.KS}_xr", f"g_hcmx_{fmt}_m256_xr"
    for tag, t, live, spans in _shapes():
        rng = np.random.default_rng(t + int(live.sum()))
        info = _info(t, live, spans)
        x = (rng.standard_normal((t, W)) * rng.uniform(0.2, 6, (t, 1))).astype(np.float16)
        y = (rng.standard_normal((t, H)) * 0.7).astype(np.float32)
        pin = rng.standard_normal((t, HC, HC)).astype(np.float32)
        xp = np.zeros((t, XS), np.float16); xp[:, :W] = x
        gv = 2 / (1 + np.exp(-(pin.astype(np.float64).sum(1) / HC)))
        xc = (x.astype(np.float32).reshape(t, HC, H) + y[:, None, :] * gv[:, :, None].astype(np.float32)).astype(np.float32)
        dead = live == 0
        x16n = np.zeros((t, XS), np.float16); x16n[:, :W] = xc.reshape(t, W).astype(np.float16)   # every row combined (dead too)
        xs = xc.astype(np.float64)
        hn = (xs / np.sqrt((xs ** 2).mean(-1, keepdims=True) + eps)).reshape(t, W) * gam
        lo = hn @ Wd.T / HC
        gate = (lo / (1 + np.exp(-lo))) @ Wu.T
        hmix = ((1 / (1 + np.exp(-gate))) * hn).reshape(t, HC, H).sum(1) / HC
        live_t = np.array([not dead[i:i + 256].all() for i in range(0, t, 256)]).repeat(256)
        href = np.where((live_t & ~dead)[:, None], hmix, 0).astype(np.float32)
        injr = np.einsum("tsk,jsk->tsj", hn.reshape(t, HC, H), iw.astype(np.float64).reshape(HC, HC, H)).astype(np.float32)
        shr = np.repeat((~dead).astype(np.float32)[:, None], 2, 1)
        for n, a in (("x", x), ("xp", xp), ("y", y), ("pin", pin), ("info", info), ("x16n", x16n), ("href", href),
                     ("h16r", href.astype(np.float16)), ("injr", injr), ("shr", shr)):
            np.save(os.path.join(out, f"{pre}{n}_{tag}.npy"), a)
        tx, txp, th, tp, ti = _ty((t, W), "f16"), _ty((t, XS), "f16"), _ty((t, H), "f32"), _ty((t, HC, HC), "f32"), _ty((t, 4), "i32")
        t2, tr, tw, tg, tiw = _ty((t, 2), "f32"), _ty((t, R), "f16"), _ty((WB,), "i8"), _ty((W,), "f32"), _ty((HC * W,), "f32")
        th16, tir, tdp = _ty((t, H), "f16"), _ty((t, HC), "f32"), _ty((t, 4 * R), "f32")
        rd = lambda v, n, typ: f'  %{v} = check.file.read.npy path("{pre}{n}_{tag}.npy") : {typ}\n'
        rw = lambda v, n, typ: f'  %{v} = check.file.read.npy path("{pre}{n}.npy") : {typ}\n'
        z = lambda v, typ: f"  %{v} = check.generate.fill value(0.0) : {typ}\n"
        decl = (f"  %t = check.literal value({t}) : index\n  %nW = check.literal value({W}) : index\n"
                f"  %nR = check.literal value({R}) : index\n  %nH = check.literal value({H}) : index\n"
                + rd("y", "y", th) + rd("pin", "pin", tp) + rd("info", "info", ti) + rw("gam", "gam", tg) + rw("iw", "iw", tiw)
                + rw("wd", "wd", tw) + rw("wu", "wu", tw))
        def new(xin="xp"):
            return (rd("xn", xin, txp) + z("irn", tir) + z("ijn", tp) + z("hdpn", tdp) + z("shdn", t2) + z("hd16n", tr) + z("hn", th)
                    + z("h16n", th16) + z("shn", t2)
                    + f"  kernel.launch @g_hc_pp_post_inv_live_x16[%t](%t, %y, %pin, %xn, %gam, %iw, %irn, %ijn, %info) : [index](index, {th}, {tp}, {txp}, {tg}, {tiw}, {tir}, {tp}, {ti})\n"
                    f"  kernel.launch @{new_ks}[%t, %nR](%t, %nW, %nR, %xn, %irn, %gam, %wd, %hdpn) : [index, index](index, index, index, {txp}, {tir}, {tg}, {tw}, {tdp})\n"
                    f"  kernel.launch @g_hc_act_ks_f16_lv[%t](%t, %hdpn, %shdn, %hd16n, %info) : [index](index, {tdp}, {t2}, {tr}, {ti})\n"
                    f"  kernel.launch @{new_mx}[%t, %nW](%t, %nR, %nW, %hd16n, %shdn, %wu, %xn, %irn, %gam, %hn, %h16n, %shn) : [index, index](index, index, index, {tr}, {t2}, {tw}, {txp}, {tir}, {tg}, {th}, {th16}, {t2})\n")
        E = lambda a, b, typ, at, rt: f"  check.expect.close actual(%{a}) expected(%{b}) atol({at}) rtol({rt}) nan(different) : {typ}\n"
        refs = rd("x16n", "x16n", txp) + rd("href", "href", th) + rd("h16r", "h16r", th16) + rd("injr", "injr", tp) + rd("shr", "shr", t2)
        cases.append(f"check.case public @hc_xr_{tag} {{\n{decl}{new()}{refs}"
                     + E("xn", "x16n", txp, "1.0e-3", "2.0e-3") + E("ijn", "injr", tp, "1.0e-4", "1.0e-4")
                     + E("hn", "href", th, "2.0e-3", "1.0e-2") + E("h16n", "h16r", th16, "2.0e-3", "1.0e-2")
                     + E("shn", "shr", t2, "0.0", "0.0") + "  check.return\n}\n")
        if tag in ("t256_live65", "t4096_spans"):
            oldc = (rd("xo", "x", tx) + z("hn16", tx) + z("shno", t2) + z("ijo", tp) + z("hdpo", tdp) + z("shdo", t2) + z("hd16o", tr)
                    + z("ho", th) + z("h16o", th16) + z("sho", t2)
                    + f"  kernel.launch @{pp_old}[%t](%t, %y, %pin, %xo, %gam, %iw, %hn16, %ijo, %shno, %info) : [index](index, {th}, {tp}, {tx}, {tg}, {tiw}, {tx}, {tp}, {t2}, {ti})\n"
                    f"  kernel.launch @{old['ks']}[%t, %nR](%t, %nW, %nR, %hn16, %shno, %wd, %hdpo) : [index, index](index, index, index, {tx}, {t2}, {tw}, {tdp})\n"
                    f"  kernel.launch @g_hc_act_ks_f16_lv[%t](%t, %hdpo, %shdo, %hd16o, %info) : [index](index, {tdp}, {t2}, {tr}, {ti})\n"
                    f"  kernel.launch @{old['mx']}[%t, %nW](%t, %nR, %nW, %hd16o, %shdo, %wu, %hn16, %ho) : [index, index](index, index, index, {tr}, {t2}, {tw}, {tx}, {th})\n"
                    f"  kernel.launch @g_row_scale_f16_live_lv[%t](%t, %info, %nH, %ho, %sho, %h16o) : [index](index, {ti}, index, {th}, {t2}, {th16})\n")
            cases.append(f"check.case public @hc_xr_ab_{tag} {{\n  // ktest: gfx11-only\n{decl}{new()}{oldc}"
                         + E("ijn", "ijo", tp, "0.0", "0.0") + E("hn", "ho", th, "2.0e-3", "1.0e-2")
                         + E("h16n", "h16o", th16, "2.0e-3", "1.0e-2") + E("shn", "sho", t2, "0.0", "0.0") + "  check.return\n}\n")
        if tag == "t512_partial":   # the unpadded residual in the padded kernels: a row-stride error the checks must see
            np.save(os.path.join(out, f"{pre}xu_{tag}.npy"), np.concatenate([x.reshape(-1), np.zeros(t * pad, np.float16)]).reshape(t, XS))
            cases.append(f"check.case public @hc_xr_{tag}_negcontrol {{\n{decl}{new('xu')}" + rd("href", "href", th)
                         + E("hn", "href", th, "2.0e-3", "1.0e-2") + "  check.return\n}\n")
    return cases


def cmb_cases(cfg, cases, out, lib=None):
    """choice moe.prefill.hc_combine: hc_cmb_<var>_<t> runs the package's g_moe_combine_sorted16_lv + g_hc_pp_post_<var>_live_x16
    against g_hc_pp_post_cmb_<var>_live_x16 on the same serving-shaped input (t = 300 and 2209 rows, dead rows in the middle and at
    the end, a dead assignment, f16 expert rows at scattered positions): the f16 residual, the inject partials and the 1/rms (inv)
    or the normalized f16 row and its scales (h16) bit-equal. hc_cmb_inv_300_negcontrol: the folded kernel fed another shared gate
    must fail."""
    if not lib or 'export("g_hc_pp_post_cmb_inv_live_x16")' not in lib or 'export("g_moe_combine_sorted16_lv")' not in lib:
        return cases
    hc = hc_llm.HC(cfg)
    H, HC, KU = hc.H, hc.HC, cfg["moe"]["used"]
    _k = lib[lib.index('export("g_hc_pp_post_cmb_inv_live_x16")'):]
    _m = re.search(r"%x_view = .*?\[%tokens\]x(\d+)xf16>", _k[:_k.find("\nkernel.def", 10)])
    XW = int(_m.group(1)) if _m else H * HC + hc.geo.get("x16_pad", 0)   # the package's residual row stride (x16_pad when built)
    for t in (300, 2209):
        rng = np.random.default_rng(t)
        rows = t * KU + 256
        dead = np.zeros(t, bool); dead[t // 3: t // 3 + 7] = True; dead[-3:] = True
        info = _info(t, (~dead).astype(np.int32))
        pos = rng.permutation(rows)[:t * KU].astype(np.int32).reshape(t, KU); pos[dead] = -1; pos[1, KU // 2] = -1
        arrs = dict(y=rng.standard_normal((t, H)).astype(np.float32), pin=(rng.standard_normal((t, HC, HC)) * 0.3).astype(np.float32),
                    x=rng.standard_normal((t, XW)).astype(np.float16), w=(1 + 0.1 * rng.standard_normal(HC * H)).astype(np.float32),
                    iw=(0.05 * rng.standard_normal((HC, HC * H))).astype(np.float32), info=info, ys=rng.standard_normal((rows, H)).astype(np.float16),
                    pos=pos, wts=rng.random((t, KU)).astype(np.float32), sg=rng.random(t).astype(np.float32), sg2=(rng.random(t) + 2).astype(np.float32))
        ty = dict(y=_ty((t, H), "f32"), pin=_ty((t, HC, HC), "f32"), x=_ty((t, XW), "f16"), w=_ty((HC * H,), "f32"), iw=_ty((HC, HC * H), "f32"),
                  info=_ty((t, 4), "i32"), ys=_ty((rows, H), "f16"), pos=_ty((t, KU), "i32"), wts=_ty((t, KU), "f32"), sg=_ty((t,), "f32"), sg2=_ty((t,), "f32"))
        for n, a in arrs.items():
            np.save(os.path.join(out, f"hccmb_{n}{t}.npy"), a)
        for var in ("inv", "h16"):
            for neg in ((False, True) if (var == "inv" and t == 300) else (False,)):
                L = [f"  %t = check.literal value({t}) : index", f"  %rows = check.literal value({rows}) : index"]
                L += [f'  %{n} = check.file.read.npy path("hccmb_{n}{t}.npy") : {ty[n]}' for n in ("pin", "w", "iw", "info", "ys", "pos", "wts", "sg", "sg2")]
                tp = _ty((t, HC, HC), "f32")
                mt = _ty((t, HC), "f32") if var == "inv" else _ty((t, HC * H), "f16")
                for s in ("o", "n"):
                    L += [f'  %y{s} = check.file.read.npy path("hccmb_y{t}.npy") : {ty["y"]}',
                          f'  %x{s} = check.file.read.npy path("hccmb_x{t}.npy") : {ty["x"]}',
                          f"  %po{s} = check.generate.fill value(0.0) : {tp}",
                          f"  %m{s} = check.generate.fill value(0.0) : {mt}"]
                    if var == "h16":
                        L.append(f"  %sc{s} = check.generate.fill value(0.0) : {_ty((t, 2), 'f32')}")
                sc, sct = ("", "") if var == "inv" else (", %sc{s}", ", " + _ty((t, 2), "f32"))
                args = "(%t, %y{s}, %pin, %x{s}, %w, %iw, %m{s}, %po{s}" + sc + ", %info"
                tys = f"[index](index, {ty['y']}, {ty['pin']}, {ty['x']}, {ty['w']}, {ty['iw']}, {mt}, {tp}{sct}, {ty['info']}"
                L.append(f"  kernel.launch @g_moe_combine_sorted16_lv[%t](%t, %rows, %ys, %pos, %wts, %sg, %yo, %info) : "
                         f"[index](index, index, {ty['ys']}, {ty['pos']}, {ty['wts']}, {ty['sg']}, {ty['y']}, {ty['info']})")
                L.append(f"  kernel.launch @g_hc_pp_post_{var}_live_x16[%t]" + args.format(s="o") + ") : " + tys + ")")
                L.append(f"  kernel.launch @g_hc_pp_post_cmb_{var}_live_x16[%t]" + args.format(s="n") + f", %rows, %ys, %pos, %wts, {'%sg2' if neg else '%sg'}) : "
                         + tys + f", index, {ty['ys']}, {ty['pos']}, {ty['wts']}, {ty['sg']})")
                for n, tt in [("x", ty["x"]), ("po", tp), ("m", mt)] + ([("sc", _ty((t, 2), "f32"))] if var == "h16" else []):
                    L.append(f"  check.expect.approximate actual(%{n}n) expected(%{n}o) atol(0.0) rtol(0.0) nan(different) : {tt}, {tt}")
                cases.append(f"check.case public @hc_cmb_{var}_{t}{'_negcontrol' if neg else ''} {{\n" + "\n".join(L) + "\n  check.return\n}\n")
    return cases


def pt_cases(cfg, cases, out, lib=None):
    """choice prefill.hc.post_tok: hc_pt_inv_<t> runs the package's g_hc_pp_post_inv_live_x16 (one workgroup per token and stream)
    against g_hc_pt_post_inv_live_x16 (one per token), and with moe.prefill.hc_combine hc_pt_cmb_<t> runs g_moe_combine_sorted16_lv
    + g_hc_pp_post_inv_live_x16 against g_hc_pt_post_cmb_inv_live_x16, on serving-shaped input (t = 300 and 2209 rows, dead rows in
    the middle and at the end, a dead assignment, scattered f16 expert rows): the f16 residual, the per-stream 1/rms and the inject
    partials bit-equal. hc_pt_inv_300_negcontrol: the per-token kernel fed a 1 % different HC partial must fail."""
    if not lib or 'export("g_hc_pt_post_inv_live_x16")' not in lib:
        return cases
    cmb = 'export("g_hc_pt_post_cmb_inv_live_x16")' in lib and 'export("g_moe_combine_sorted16_lv")' in lib
    hc = hc_llm.HC(cfg)
    H, HC, KU = hc.H, hc.HC, cfg["moe"]["used"] if cfg.get("moe") else 8
    _k = lib[lib.index('export("g_hc_pt_post_inv_live_x16")'):]
    _m = re.search(r"%x_view = .*?\[%tokens\]x(\d+)xf16>", _k[:_k.find("\nkernel.def", 10)])
    XW = int(_m.group(1)) if _m else H * HC + hc.geo.get("x16_pad", 0)
    if 'export("g_hc_pp_post_inv_live_x16")' not in lib:   # every launch moved to the per-token kernel: the reference comes from the generator
        cases.append(gen_hc.emit("g_hc_pp_post_inv_live_x16", dict(hc.geo, x16_pad=XW - H * HC)))
    for t in (300, 2209):
        rng = np.random.default_rng(t + 7)
        rows = t * KU + 256
        dead = np.zeros(t, bool); dead[t // 3: t // 3 + 7] = True; dead[-3:] = True
        pos = rng.permutation(rows)[:t * KU].astype(np.int32).reshape(t, KU); pos[dead] = -1; pos[1, KU // 2] = -1
        pin = (rng.standard_normal((t, HC, HC)) * 0.3).astype(np.float32)
        arrs = dict(y=rng.standard_normal((t, H)).astype(np.float32), pin=pin, pin2=(pin * 1.01).astype(np.float32),
                    x=rng.standard_normal((t, XW)).astype(np.float16), w=(1 + 0.1 * rng.standard_normal(HC * H)).astype(np.float32),
                    iw=(0.05 * rng.standard_normal((HC, HC * H))).astype(np.float32), info=_info(t, (~dead).astype(np.int32)),
                    ys=rng.standard_normal((rows, H)).astype(np.float16), pos=pos, wts=rng.random((t, KU)).astype(np.float32),
                    sg=rng.random(t).astype(np.float32))
        ty = dict(y=_ty((t, H), "f32"), pin=_ty((t, HC, HC), "f32"), pin2=_ty((t, HC, HC), "f32"), x=_ty((t, XW), "f16"),
                  w=_ty((HC * H,), "f32"), iw=_ty((HC, HC * H), "f32"), info=_ty((t, 4), "i32"), ys=_ty((rows, H), "f16"),
                  pos=_ty((t, KU), "i32"), wts=_ty((t, KU), "f32"), sg=_ty((t,), "f32"))
        for n, a in arrs.items():
            np.save(os.path.join(out, f"hcpt_{n}{t}.npy"), a)
        tp, mt = _ty((t, HC, HC), "f32"), _ty((t, HC), "f32")
        tys = f"[index](index, {ty['y']}, {ty['pin']}, {ty['x']}, {ty['w']}, {ty['iw']}, {mt}, {tp}, {ty['info']}"
        for var in ("inv",) + (("cmb",) if cmb else ()):
            for neg in ((False, True) if (var == "inv" and t == 300) else (False,)):
                L = [f"  %t = check.literal value({t}) : index", f"  %rows = check.literal value({rows}) : index"]
                L += [f'  %{n} = check.file.read.npy path("hcpt_{n}{t}.npy") : {ty[n]}' for n in ("pin", "pin2", "w", "iw", "info", "ys", "pos", "wts", "sg")]
                for s in ("o", "n"):
                    L += [f'  %y{s} = check.file.read.npy path("hcpt_y{t}.npy") : {ty["y"]}',
                          f'  %x{s} = check.file.read.npy path("hcpt_x{t}.npy") : {ty["x"]}',
                          f"  %po{s} = check.generate.fill value(0.0) : {tp}", f"  %m{s} = check.generate.fill value(0.0) : {mt}"]
                if var == "cmb":
                    L.append(f"  kernel.launch @g_moe_combine_sorted16_lv[%t](%t, %rows, %ys, %pos, %wts, %sg, %yo, %info) : "
                             f"[index](index, index, {ty['ys']}, {ty['pos']}, {ty['wts']}, {ty['sg']}, {ty['y']}, {ty['info']})")
                L.append(f"  kernel.launch @g_hc_pp_post_inv_live_x16[%t](%t, %yo, %pin, %xo, %w, %iw, %mo, %poo, %info) : " + tys + ")")
                pn = "%pin2" if neg else "%pin"
                if var == "cmb":
                    L.append(f"  kernel.launch @g_hc_pt_post_cmb_inv_live_x16[%t](%t, %yn, {pn}, %xn, %w, %iw, %mn, %pon, %info, %rows, %ys, %pos, %wts, %sg) : "
                             + tys + f", index, {ty['ys']}, {ty['pos']}, {ty['wts']}, {ty['sg']})")
                else:
                    L.append(f"  kernel.launch @g_hc_pt_post_inv_live_x16[%t](%t, %yn, {pn}, %xn, %w, %iw, %mn, %pon, %info) : " + tys + ")")
                for n, tt in (("x", ty["x"]), ("po", tp), ("m", mt)):
                    L.append(f"  check.expect.approximate actual(%{n}n) expected(%{n}o) atol(0.0) rtol(0.0) nan(different) : {tt}, {tt}")
                cases.append(f"check.case public @hc_pt_{var}_{t}{'_negcontrol' if neg else ''} {{\n" + "\n".join(L) + "\n  check.return\n}\n")
    return cases


def dsk_cases(cfg, cases, out, lib=None):
    """choice prefill.hc.post_skip: hc_dsk_<form>_<t> runs the reference inv post kernel (g_hc_pp_post_inv_live_x16, with
    moe.prefill.hc_combine g_moe_combine_sorted16_lv first) against each `_dsk` kernel the package exports (the per-(token,
    stream) and per-token forms, plain and combine-folded) on serving-shaped input with padding rows in the middle and at the
    end. Padding rows carry x = 0 and y = 0, where the full kernel's results (x unchanged, 1/rms 0, zero inject partials) are what
    the early-out writes, so the residual, 1/rms and inject partials compare bit-equal over every row.
    hc_dsk_*_300_negcontrol: the skip kernel fed a 1 % different HC partial must fail."""
    cases = _dsk_h16_cases(cfg, cases, out, lib)
    forms = [n for n in ("g_hc_pp_post_inv_live_dsk_x16", "g_hc_pp_post_cmb_inv_live_dsk_x16",
                         "g_hc_pt_post_inv_live_dsk_x16", "g_hc_pt_post_cmb_inv_live_dsk_x16") if lib and f'export("{n}")' in lib]
    if not forms:
        return cases
    hc = hc_llm.HC(cfg)
    H, HC, KU = hc.H, hc.HC, cfg["moe"]["used"] if cfg.get("moe") else 8
    _k = lib[lib.index(f'export("{forms[0]}")'):]
    _m = re.search(r"%x_view = .*?\[%tokens\]x(\d+)xf16>", _k[:_k.find("\nkernel.def", 10)])
    XW = int(_m.group(1))
    if 'export("g_hc_pp_post_inv_live_x16")' not in lib:
        cases.append(gen_hc.emit("g_hc_pp_post_inv_live_x16", dict(hc.geo, x16_pad=XW - H * HC)))
    cmb_ok = 'export("g_moe_combine_sorted16_lv")' in lib
    for t in (300, 2209):
        rng = np.random.default_rng(t + 11)
        rows = t * KU + 256
        dead = np.zeros(t, bool); dead[t // 3: t // 3 + 7] = True; dead[-40:] = True
        pos = rng.permutation(rows)[:t * KU].astype(np.int32).reshape(t, KU); pos[dead] = -1; pos[1, KU // 2] = -1
        pin = (rng.standard_normal((t, HC, HC)) * 0.3).astype(np.float32)
        x = rng.standard_normal((t, XW)).astype(np.float16); x[dead] = 0
        y = rng.standard_normal((t, H)).astype(np.float32); y[dead] = 0
        arrs = dict(y=y, pin=pin, pin2=(pin * 1.01).astype(np.float32), x=x, w=(1 + 0.1 * rng.standard_normal(HC * H)).astype(np.float32),
                    iw=(0.05 * rng.standard_normal((HC, HC * H))).astype(np.float32), info=_info(t, (~dead).astype(np.int32)),
                    ys=rng.standard_normal((rows, H)).astype(np.float16), pos=pos, wts=rng.random((t, KU)).astype(np.float32),
                    sg=rng.random(t).astype(np.float32))
        ty = dict(y=_ty((t, H), "f32"), pin=_ty((t, HC, HC), "f32"), pin2=_ty((t, HC, HC), "f32"), x=_ty((t, XW), "f16"),
                  w=_ty((HC * H,), "f32"), iw=_ty((HC, HC * H), "f32"), info=_ty((t, 4), "i32"), ys=_ty((rows, H), "f16"),
                  pos=_ty((t, KU), "i32"), wts=_ty((t, KU), "f32"), sg=_ty((t,), "f32"))
        for n, a in arrs.items():
            np.save(os.path.join(out, f"hcdsk_{n}{t}.npy"), a)
        tp, mt = _ty((t, HC, HC), "f32"), _ty((t, HC), "f32")
        tys = f"[index](index, {ty['y']}, {ty['pin']}, {ty['x']}, {ty['w']}, {ty['iw']}, {mt}, {tp}, {ty['info']}"
        for f in forms:
            cmb = "_cmb_" in f
            if cmb and not cmb_ok:
                continue
            tag = ("pt" if f.startswith("g_hc_pt") else "pp") + ("_cmb" if cmb else "")
            for neg in ((False, True) if t == 300 else (False,)):
                L = [f"  %t = check.literal value({t}) : index", f"  %rows = check.literal value({rows}) : index"]
                L += [f'  %{n} = check.file.read.npy path("hcdsk_{n}{t}.npy") : {ty[n]}' for n in ("pin", "pin2", "w", "iw", "info", "ys", "pos", "wts", "sg")]
                for s in ("o", "n"):
                    L += [f'  %y{s} = check.file.read.npy path("hcdsk_y{t}.npy") : {ty["y"]}',
                          f'  %x{s} = check.file.read.npy path("hcdsk_x{t}.npy") : {ty["x"]}',
                          f"  %po{s} = check.generate.fill value(0.0) : {tp}", f"  %m{s} = check.generate.fill value(0.0) : {mt}"]
                if cmb:
                    L.append(f"  kernel.launch @g_moe_combine_sorted16_lv[%t](%t, %rows, %ys, %pos, %wts, %sg, %yo, %info) : "
                             f"[index](index, index, {ty['ys']}, {ty['pos']}, {ty['wts']}, {ty['sg']}, {ty['y']}, {ty['info']})")
                L.append(f"  kernel.launch @g_hc_pp_post_inv_live_x16[%t](%t, %yo, %pin, %xo, %w, %iw, %mo, %poo, %info) : " + tys + ")")
                pn = "%pin2" if neg else "%pin"
                extra = (", %rows, %ys, %pos, %wts, %sg", f", index, {ty['ys']}, {ty['pos']}, {ty['wts']}, {ty['sg']}") if cmb else ("", "")
                L.append(f"  kernel.launch @{f}[%t](%t, %yn, {pn}, %xn, %w, %iw, %mn, %pon, %info{extra[0]}) : " + tys + extra[1] + ")")
                for n, tt in (("x", ty["x"]), ("po", tp), ("m", mt)):
                    L.append(f"  check.expect.approximate actual(%{n}n) expected(%{n}o) atol(0.0) rtol(0.0) nan(different) : {tt}, {tt}")
                cases.append(f"check.case public @hc_dsk_{tag}_{t}{'_negcontrol' if neg else ''} {{\n" + "\n".join(L) + "\n  check.return\n}\n")
    return cases


def _dsk_h16_cases(cfg, cases, out, lib):
    """choice prefill.hc.post_skip without prefill.hc.rebuild: hc_dsk_h16[_kt]_<t> runs the h16 live post kernel
    (g_hc_pp_post_h16_live[_kt]_x16) against its `_dsk` form on serving-shaped input with padding rows in the middle and at the
    end (x = 0, y = 0 there, where the full kernel writes what the early-out writes: x unchanged, a zero hn row, row scales 0,
    zero inject partials). The residual, hn, scales and inject partials compare bit-equal over every row (hn starts as a
    non-zero fill, so a dead row's zero store is checked). hc_dsk_h16*_300_negcontrol: a 1 % different HC partial must fail."""
    forms = [n for n in ("g_hc_pp_post_h16_live_dsk_x16", "g_hc_pp_post_h16_live_kt_dsk_x16") if lib and f'export("{n}")' in lib]
    if not forms:
        return cases
    hc = hc_llm.HC(cfg)
    H, HC = hc.H, hc.HC
    W = H * HC
    for f in forms:
        ref = f.replace("_dsk_", "_", 1)
        _k = lib[lib.index(f'export("{f}")'):]
        _m = re.search(r"%x_view = .*?\[%tokens\]x(\d+)xf16>", _k[:_k.find("\nkernel.def", 10)])
        XW = int(_m.group(1))
        if f'export("{ref}")' not in lib:
            cases.append(gen_hc.emit(ref, dict(hc.geo, x16_pad=XW - W)))
        kt = "_kt_" in f
        tag = "h16_kt" if kt else "h16"
        for t in (300, 2209):
            rng = np.random.default_rng(t + 23)
            dead = np.zeros(t, bool); dead[t // 3: t // 3 + 7] = True; dead[-40:] = True
            pin = (rng.standard_normal((t, HC, HC)) * 0.3).astype(np.float32)
            x = rng.standard_normal((t, XW)).astype(np.float16); x[dead] = 0
            y = rng.standard_normal((t, H)).astype(np.float32); y[dead] = 0
            hshape = (W // gen_hc.KT, t, gen_hc.KT) if kt else (t, W)
            arrs = dict(y=y, pin=pin, pin2=(pin * 1.01).astype(np.float32), x=x, w=(1 + 0.1 * rng.standard_normal(W)).astype(np.float32),
                        iw=(0.05 * rng.standard_normal((HC, W))).astype(np.float32), info=_info(t, (~dead).astype(np.int32)))
            ty = dict(y=_ty((t, H), "f32"), pin=_ty((t, HC, HC), "f32"), pin2=_ty((t, HC, HC), "f32"), x=_ty((t, XW), "f16"),
                      w=_ty((W,), "f32"), iw=_ty((HC, W), "f32"), info=_ty((t, 4), "i32"))
            for n, a in arrs.items():
                np.save(os.path.join(out, f"hcdsk16_{n}{t}.npy"), a)
            th, tp, tsc = _ty(hshape, "f16"), _ty((t, HC, HC), "f32"), _ty((t, 2), "f32")
            tys = f"[index](index, {ty['y']}, {ty['pin']}, {ty['x']}, {ty['w']}, {ty['iw']}, {th}, {tp}, {tsc}, {ty['info']})"
            for neg in ((False, True) if t == 300 else (False,)):
                L = [f"  %t = check.literal value({t}) : index"]
                L += [f'  %{n} = check.file.read.npy path("hcdsk16_{n}{t}.npy") : {ty[n]}' for n in ("pin", "pin2", "w", "iw", "info")]
                for s_ in ("o", "n"):
                    L += [f'  %y{s_} = check.file.read.npy path("hcdsk16_y{t}.npy") : {ty["y"]}',
                          f'  %x{s_} = check.file.read.npy path("hcdsk16_x{t}.npy") : {ty["x"]}',
                          f"  %h{s_} = check.generate.fill value(0.5) : {th}",
                          f"  %po{s_} = check.generate.fill value(0.0) : {tp}", f"  %sc{s_} = check.generate.fill value(7.0) : {tsc}"]
                L.append(f"  kernel.launch @{ref}[%t](%t, %yo, %pin, %xo, %w, %iw, %ho, %poo, %sco, %info) : " + tys)
                pn = "%pin2" if neg else "%pin"
                L.append(f"  kernel.launch @{f}[%t](%t, %yn, {pn}, %xn, %w, %iw, %hn, %pon, %scn, %info) : " + tys)
                for n, tt in (("x", ty["x"]), ("h", th), ("po", tp), ("sc", tsc)):
                    L.append(f"  check.expect.approximate actual(%{n}n) expected(%{n}o) atol(0.0) rtol(0.0) nan(different) : {tt}, {tt}")
                cases.append(f"check.case public @hc_dsk_{tag}_{t}{'_negcontrol' if neg else ''} {{\n" + "\n".join(L) + "\n  check.return\n}\n")
    return cases


def kl_cases(cfg, cases, out, lib=None):
    """choice prefill.hc.mix_tail: hc_kl_<t> runs the old tail (g_hcmx_<fmt>_m256_kt -> g_row_scale_f16_live_lv) against the
    new one (g_hcmx_<fmt>_m256_kl -> g_hc_fx16) on the same inputs and compares the mixed row h (f32), its f16 operand h16
    and the row scales bit-equal over every row. Serving shapes: 256 rows with 65 live (a partial live tile), 512 rows with
    a dead gap and a dead last tile, 4096 rows with 2209 live. Three live rows carry hn near f16 range (|h| >= 2^14: the
    g_row_scale_f16 scale != 1, g_hc_fx16's slow path). hc_kl_256_negcontrol: the new tail without g_hc_fx16 (the flagged
    rows keep h16 = f16(h) and a fill as scales) must fail. hc_kl128_*: the same with the m128 _kl (prefill.hc.mix_tile128);
    its 256-row case has a padding 128-row tile inside a live 256-row tile."""
    if not lib or 'export("g_hc_fx16")' not in lib:
        return cases
    hc = hc_llm.HC(cfg)
    for fmt in _lib_fmts(lib, r'export\("g_hcmx_(\w+?)_m(?:256|128)_klz?"\)'):   # hc.weights src: the up format(s) the package has
        cases = _kl_cases_fmt(hc, fmt, cases, out, lib)
    return cases


def _kl_cases_fmt(hc, fmt, cases, out, lib):
    H, HC, R = hc.H, hc.HC, hc.R
    W, KT = H * HC, gen_hc_gemm.KT
    kt = f"g_hcmx_{fmt}_m256_kt"
    sfx = "" if fmt == hc.fmt else f"_{fmt}"   # case and file names of a second format
    # the m256 _kl (prefill.hc.mix_tail) and/or the m128 _kl (prefill.hc.mix_tile128): whichever the package has. A padding
    # 128-row tile of the m128 kernel writes nothing where the m256 kernel's live 256-row tile writes h = 0: the m128 side's h
    # starts at 0 on the rows of live 256-row tiles, at the old side's fill elsewhere
    kls = [(tag, k) for tag, k in (("", f"g_hcmx_{fmt}_m256_kl"), ("128", f"g_hcmx_{fmt}_m128_kl"), ("z", f"g_hcmx_{fmt}_m256_klz"),
                                   ("z128", f"g_hcmx_{fmt}_m128_klz")) if f'export("{k}")' in lib]
    assert 'export("g_row_scale_f16_live_lv")' in lib, "hc_ktest kl: the package has no g_row_scale_f16_live_lv"
    if not _has(kt, lib, cases):   # hc.weights src: the package launches only the _kl form of this format; the reference is the generator's _kt
        cases.append(re.sub(r"kernel\.def target\(@\w+\) ", "kernel.def ", gen_hc_gemm._kernel(kt, hc.ggeo), count=1))
    rng = np.random.default_rng(97)
    wq = _QZ[fmt]((0.05 * rng.standard_normal((W, R))).astype(np.float32))
    np.save(os.path.join(out, f"hckl{sfx}_w.npy"), wq)
    tw = _ty((wq.size,), "i8")
    for tag, kl in kls:
        for t in (256, 512, 4096):
            rng = np.random.default_rng(t + 5)
            live = np.ones(t, bool)
            if t == 256:
                live[65:] = False
            elif t == 512:
                live[100:140] = False; live[300:] = False
            else:
                live[2209:] = False
            hd = (rng.standard_normal((t, R)) * 0.5).astype(np.float16); hd[~live] = 0
            sc = np.repeat(live[:, None], 2, 1).astype(np.float32)
            hn = (rng.standard_normal((t, W)) * 2).astype(np.float16); hn[~live] = 0
            big = [3, 17, 64]
            hn[big] = (rng.standard_normal((len(big), W)) * 30000).clip(-65000, 65000).astype(np.float16)
            arrs = dict(hd=hd, sc=sc, hn=hn.reshape(t, W // KT, KT).transpose(1, 0, 2).copy(), info=_info(t, live.astype(np.int32)))
            T = dict(hd=_ty((t, R), "f16"), sc=_ty((t, 2), "f32"), hn=_ty((W // KT, t, KT), "f16"), info=_ty((t, 4), "i32"),
                     h=_ty((t, H), "f32"), h16=_ty((t, H), "f16"), fl=_ty((t, H // 32), "i32"))
            if tag.endswith("128"):   # rows of live 256-row tiles 0 (the m256 kernel writes h = 0 on their padding rows), others 3 (both skip)
                lt = np.repeat(live.reshape(-1, 256).any(1), 256)
                np.save(os.path.join(out, f"hckl128_h0_{t}.npy"), np.repeat(np.where(lt, 0.0, 3.0).astype(np.float32)[:, None], H, 1))
            for n, a in arrs.items():
                np.save(os.path.join(out, f"hckl_{n}{t}.npy"), a)
            for neg in ((False, True) if t == 256 else (False,)):
                L = [f"  %t = check.literal value({t}) : index", f"  %nW = check.literal value({W}) : index",
                     f"  %nR = check.literal value({R}) : index", f"  %nH = check.literal value({H}) : index",
                     f'  %w = check.file.read.npy path("hckl{sfx}_w.npy") : {tw}']
                L += [f'  %{"hin" if n == "hn" else n} = check.file.read.npy path("hckl_{n}{t}.npy") : {T[n]}' for n in arrs]   # %hn: the new h
                for s_ in ("o", "n"):
                    L += [(f'  %h{s_} = check.file.read.npy path("hckl128_h0_{t}.npy") : {T["h"]}' if tag.endswith("128") and s_ == "n" else f"  %h{s_} = check.generate.fill value(3.0) : {T['h']}"), f"  %h16{s_} = check.generate.fill value(5.0) : {T['h16']}",
                          f"  %sh{s_} = check.generate.fill value(7.0) : {T['sc']}"]
                L.append(f"  %fl = check.generate.fill value(9) : {T['fl']}")
                L.append(f"  kernel.launch @{kt}[%t, %nW](%t, %nR, %nW, %hd, %sc, %w, %hin, %ho) : [index, index](index, index, index, "
                         f"{T['hd']}, {T['sc']}, {tw}, {T['hn']}, {T['h']})")
                L.append(f"  kernel.launch @g_row_scale_f16_live_lv[%t](%t, %info, %nH, %ho, %sho, %h16o) : [index](index, {T['info']}, index, "
                         f"{T['h']}, {T['sc']}, {T['h16']})")
                L.append(f"  kernel.launch @{kl}[%t, %nW](%t, %nR, %nW, %hd, %sc, %w, %hin, %hn, %info, %h16n, %fl) : [index, index](index, index, "
                         f"index, {T['hd']}, {T['sc']}, {tw}, {T['hn']}, {T['h']}, {T['info']}, {T['h16']}, {T['fl']})")
                if not neg:
                    L.append(f"  kernel.launch @g_hc_fx16[%t, %nH](%t, %nH, %info, %fl, %hn, %shn, %h16n) : [index, index](index, index, "
                             f"{T['info']}, {T['fl']}, {T['h']}, {T['sc']}, {T['h16']})")
                for n, tt in (("h", T["h"]), ("h16", T["h16"]), ("sh", T["sc"])):
                    L.append(f"  check.expect.approximate actual(%{n}n) expected(%{n}o) atol(0.0) rtol(0.0) nan(different) : {tt}, {tt}")
                body = "\n".join(L)
                cases.append(f"check.case public @hc_kl{tag}{sfx}_{t}{'_negcontrol' if neg else ''} {{\n" + body + "\n  check.return\n}\n")
    return cases


def dfr_cases(cfg, cases, out, lib=None):
    """choice prefill.hc.defer_res: hc_dfr_<t> runs one trunk layer's two post kernels as shipped without it (the attention
    mixer's g_hc_pp_post_h16_live_kt_dsk_x16 on the MoE output, then the FFN mixer's on the attention output) against the
    deferred pair (_nox_dsk: no residual store, writes its inject weights; _dfr_dsk: redoes that update from the kept MoE output,
    then its own) on serving-shaped input with dead rows in the middle and at the end. The residual after the pair, both
    mixers' hn rows, row scales and inject partials compare bit-equal over every row. hc_dfr_300_negcontrol: the _dfr kernel
    fed the attention output as the deferred update's y (a swapped buffer) must fail."""
    # the dead-row forms the package launches: _dsk, or _dskt with prefill.hc.dead_tile (then the reference is the plain _dskt)
    sk = "dskt" if lib and 'export("g_hc_pp_post_h16_live_kt_nox_dskt_x16")' in lib else "dsk"
    nox, dfr = f"g_hc_pp_post_h16_live_kt_nox_{sk}_x16", f"g_hc_pp_post_h16_live_kt_dfr_{sk}_x16"
    if not lib or f'export("{nox}")' not in lib or f'export("{dfr}")' not in lib:
        return cases
    hc = hc_llm.HC(cfg)
    H, HC = hc.H, hc.HC
    W = H * HC
    ref = f"g_hc_pp_post_h16_live_kt_{sk}_x16"
    _k = lib[lib.index(f'export("{nox}")'):]
    XW = int(re.search(r"%x_view = .*?\[%tokens\]x(\d+)xf16>", _k[:_k.find("\nkernel.def", 10)]).group(1))
    if f'export("{ref}")' not in lib:
        cases.append(gen_hc.emit(ref, dict(hc.geo, x16_pad=XW - W)))
    for t in (300, 2209):
        rng = np.random.default_rng(t + 41)
        dead = np.zeros(t, bool); dead[t // 3: t // 3 + 7] = True; dead[-40:] = True
        x = rng.standard_normal((t, XW)).astype(np.float16); x[dead] = 0
        arrs = dict(pin=(rng.standard_normal((t, HC, HC)) * 0.3).astype(np.float32), x=x,
                    ym=rng.standard_normal((t, H)).astype(np.float32), ya=rng.standard_normal((t, H)).astype(np.float32),
                    w1=(1 + 0.1 * rng.standard_normal(W)).astype(np.float32), w2=(1 + 0.1 * rng.standard_normal(W)).astype(np.float32),
                    iw1=(0.05 * rng.standard_normal((HC, W))).astype(np.float32), iw2=(0.05 * rng.standard_normal((HC, W))).astype(np.float32),
                    info=_info(t, (~dead).astype(np.int32)))
        arrs["ym"][dead] = 0; arrs["ya"][dead] = 0
        ty = dict(pin=_ty((t, HC, HC), "f32"), x=_ty((t, XW), "f16"), ym=_ty((t, H), "f32"), ya=_ty((t, H), "f32"),
                  w1=_ty((W,), "f32"), w2=_ty((W,), "f32"), iw1=_ty((HC, W), "f32"), iw2=_ty((HC, W), "f32"), info=_ty((t, 4), "i32"))
        for n, a in arrs.items():
            np.save(os.path.join(out, f"hcdfr_{n}{t}.npy"), a)
        th, tp, tsc, tg = _ty((W // gen_hc.KT, t, gen_hc.KT), "f16"), _ty((t, HC, HC), "f32"), _ty((t, 2), "f32"), _ty((t, HC), "f32")
        base = f"(index, {ty['ym']}, {tp}, {ty['x']}, {ty['w1']}, {ty['iw1']}, {th}, {tp}, {tsc}, {ty['info']}"
        for neg in ((False, True) if t == 300 else (False,)):
            L = [f"  %t = check.literal value({t}) : index"]
            L += [f'  %{n} = check.file.read.npy path("hcdfr_{n}{t}.npy") : {ty[n]}' for n in ("pin", "ym", "ya", "w1", "w2", "iw1", "iw2", "info")]
            for s_ in ("o", "n"):
                L += [f'  %x{s_} = check.file.read.npy path("hcdfr_x{t}.npy") : {ty["x"]}']
                for m in ("A", "B"):
                    L += [f"  %h{m}{s_} = check.generate.fill value(0.5) : {th}", f"  %p{m}{s_} = check.generate.fill value(0.0) : {tp}",
                          f"  %s{m}{s_} = check.generate.fill value(7.0) : {tsc}"]
            L.append(f"  %g = check.generate.fill value(0.0) : {tg}")
            L.append(f"  kernel.launch @{ref}[%t](%t, %ym, %pin, %xo, %w1, %iw1, %hAo, %pAo, %sAo, %info) : [index]{base})")
            L.append(f"  kernel.launch @{ref}[%t](%t, %ya, %pAo, %xo, %w2, %iw2, %hBo, %pBo, %sBo, %info) : [index]{base})")
            L.append(f"  kernel.launch @{nox}[%t](%t, %ym, %pin, %xn, %w1, %iw1, %hAn, %pAn, %sAn, %info, %g) : [index]{base}, {tg})")
            y2 = "%ya" if neg else "%ym"
            L.append(f"  kernel.launch @{dfr}[%t](%t, %ya, %pAn, %xn, %w2, %iw2, %hBn, %pBn, %sBn, %info, {y2}, %g) : [index]{base}, {ty['ym']}, {tg})")
            for n, tt in (("x", ty["x"]), ("hA", th), ("hB", th), ("pA", tp), ("pB", tp), ("sA", tsc), ("sB", tsc)):
                L.append(f"  check.expect.approximate actual(%{n}n) expected(%{n}o) atol(0.0) rtol(0.0) nan(different) : {tt}, {tt}")
            cases.append(f"check.case public @hc_dfr_{t}{'_negcontrol' if neg else ''} {{\n" + "\n".join(L) + "\n  check.return\n}\n")
    return cases


def dskt_cases(cfg, cases, out, lib=None):
    """choice prefill.hc.dead_tile: hc_dskt_<t> runs the %huge mixer chain (post kernel -> g_hcks_*_kt -> g_hc_act_ks_f16_lv ->
    the package's _klz up GEMM + mix tail -> g_hc_fx16) with the dead-row post kernel g_hc_pp_post_h16_live_kt_dsk_x16 against its
    _dskt form, which stores no hn row inside a 256-row tile without a live row. hn starts as NaN on both sides, so a skipped
    row any kernel reads shows up in the outputs: residual, inject partials, hn row scales, the mixed row h, its f16 operand
    and row scales compare bit-equal over every row. Rows: 4096 with 2209 live and a dead gap inside a live tile; 512 with a
    dead gap and the rows from 300 dead (a live tile with dead rows). hc_dskt_512_negcontrol: a _dskt kernel that never stores the zero rows
    (the tile test always false: the down GEMM reads the dead rows of a live tile) must fail."""
    f, ref = "g_hc_pp_post_h16_live_kt_dskt_x16", "g_hc_pp_post_h16_live_kt_dsk_x16"
    if not lib or f'export("{f}")' not in lib:
        return cases
    hc = hc_llm.HC(cfg)
    H, HC, R = hc.H, hc.HC, hc.R
    W, KT, KS = H * HC, gen_hc_gemm.KT, gen_hc_gemm.KS
    # the trunk mixers' down / up formats (hc.weights src: a down and an up format may differ, e.g. Q8_0 down, BF16 up)
    fdn = _lib_fmts(lib, rf'export\("g_hcks_(\w+?)_m256_ks{KS}_kt"\)')[0]
    fup = _lib_fmts(lib, r'export\("g_hcmx_(\w+?)_m(?:128|256)_klz"\)')[0]
    ks, act = f"g_hcks_{fdn}_m256_ks{KS}_kt", "g_hc_act_ks_f16_lv"
    mx = next(k for k in (f"g_hcmx_{fup}_m128_klz", f"g_hcmx_{fup}_m256_klz") if f'export("{k}")' in lib)
    for k in (ks, act, "g_hc_fx16"):
        assert f'export("{k}")' in lib, f"hc_ktest dskt: the package has no {k}"
    start = lib.rfind("kernel.def", 0, lib.index(f'export("{f}")'))
    end = lib.find("\nkernel.def", start + 10)
    body = lib[start:end + 1 if end > 0 else len(lib)]
    XW = int(re.search(r"%x_view = .*?\[%tokens\]x(\d+)xf16>", body).group(1))
    if f'export("{ref}")' not in lib:   # the package launches _dskt only: the reference is the generator's _dsk
        cases.append(gen_hc.emit(ref, dict(hc.geo, x16_pad=XW - W)))
    mxo = mx.replace("_klz", "_kl")   # the reference chain's mix tail (reads every hn row it mixes)
    if f'export("{mxo}")' not in lib:
        cases.append(re.sub(r"kernel\.def target\(@\w+\) ", "kernel.def ", gen_hc_gemm._kernel(mxo, hc.ggeo), count=1))
    nk = body.replace(f, f + "_negc").replace("%dt_live = scalar.cmpi ne, %dt_sum, %ds_i0", "%dt_live = scalar.cmpi ne, %dt_sum, %dt_sum")
    assert nk != body.replace(f, f + "_negc")
    cases.append(re.sub(r"kernel\.def target\(@\w+\) ", "kernel.def ", nk, count=1))
    rng = np.random.default_rng(131)
    wd = _QZ[fdn]((0.05 * rng.standard_normal((R, W))).astype(np.float32))
    wu = _QZ[fup]((0.05 * rng.standard_normal((W, R))).astype(np.float32))
    np.save(os.path.join(out, "hcdskt_wd.npy"), wd); np.save(os.path.join(out, "hcdskt_wu.npy"), wu)
    tw, twu = _ty((wd.size,), "i8"), _ty((wu.size,), "i8")
    for t in (512, 4096):
        rng = np.random.default_rng(t + 61)
        dead = np.zeros(t, bool)
        if t == 512:
            dead[100:107] = True; dead[300:] = True
        else:
            dead[700:709] = True; dead[2209:] = True
        x = rng.standard_normal((t, XW)).astype(np.float16); x[dead] = 0
        y = rng.standard_normal((t, H)).astype(np.float32); y[dead] = 0
        arrs = dict(y=y, pin=(rng.standard_normal((t, HC, HC)) * 0.3).astype(np.float32), x=x,
                    w=(1 + 0.1 * rng.standard_normal(W)).astype(np.float32), iw=(0.05 * rng.standard_normal((HC, W))).astype(np.float32),
                    info=_info(t, (~dead).astype(np.int32)), hn0=np.full((W // KT, t, KT), np.nan, np.float16))
        T = dict(y=_ty((t, H), "f32"), pin=_ty((t, HC, HC), "f32"), x=_ty((t, XW), "f16"), w=_ty((W,), "f32"), iw=_ty((HC, W), "f32"),
                 info=_ty((t, 4), "i32"), hn0=_ty((W // KT, t, KT), "f16"), sc=_ty((t, 2), "f32"), hdp=_ty((t, KS * R), "f32"),
                 hd16=_ty((t, R), "f16"), h=_ty((t, H), "f32"), h16=_ty((t, H), "f16"), fl=_ty((t, H // 32), "i32"))
        for n, a in arrs.items():
            np.save(os.path.join(out, f"hcdskt_{n}{t}.npy"), a)
        for neg in ((False, True) if t == 512 else (False,)):
            L = [f"  %t = check.literal value({t}) : index", f"  %nW = check.literal value({W}) : index",
                 f"  %nR = check.literal value({R}) : index", f"  %nH = check.literal value({H}) : index",
                 f'  %wd = check.file.read.npy path("hcdskt_wd.npy") : {tw}', f'  %wu = check.file.read.npy path("hcdskt_wu.npy") : {twu}']
            L += [f'  %{n} = check.file.read.npy path("hcdskt_{n}{t}.npy") : {T[n]}' for n in ("y", "pin", "w", "iw", "info")]
            for s_ in ("o", "n"):
                L += [f'  %x{s_} = check.file.read.npy path("hcdskt_x{t}.npy") : {T["x"]}',
                      f'  %hn{s_} = check.file.read.npy path("hcdskt_hn0{t}.npy") : {T["hn0"]}',
                      f"  %po{s_} = check.generate.fill value(0.0) : {_ty((t, HC, HC), 'f32')}",
                      f"  %sn{s_} = check.generate.fill value(7.0) : {T['sc']}", f"  %hdp{s_} = check.generate.fill value(1.0) : {T['hdp']}",
                      f"  %sd{s_} = check.generate.fill value(7.0) : {T['sc']}", f"  %hd{s_} = check.generate.fill value(1.0) : {T['hd16']}",
                      f"  %h{s_} = check.generate.fill value(3.0) : {T['h']}", f"  %h16{s_} = check.generate.fill value(5.0) : {T['h16']}",
                      f"  %sh{s_} = check.generate.fill value(7.0) : {T['sc']}", f"  %fl{s_} = check.generate.fill value(9) : {T['fl']}"]
            tp = _ty((t, HC, HC), "f32")
            for s_, k, mk in (("o", ref, mxo), ("n", f + "_negc" if neg else f, mx)):
                L.append(f"  kernel.launch @{k}[%t](%t, %y, %pin, %x{s_}, %w, %iw, %hn{s_}, %po{s_}, %sn{s_}, %info) : [index](index, "
                         f"{T['y']}, {tp}, {T['x']}, {T['w']}, {T['iw']}, {T['hn0']}, {tp}, {T['sc']}, {T['info']})")
                L.append(f"  kernel.launch @{ks}[%t, %nR](%t, %nW, %nR, %hn{s_}, %sn{s_}, %wd, %hdp{s_}) : [index, index](index, index, index, "
                         f"{T['hn0']}, {T['sc']}, {tw}, {T['hdp']})")
                L.append(f"  kernel.launch @{act}[%t](%t, %hdp{s_}, %sd{s_}, %hd{s_}, %info) : [index](index, {T['hdp']}, {T['sc']}, {T['hd16']}, {T['info']})")
                L.append(f"  kernel.launch @{mk}[%t, %nW](%t, %nR, %nW, %hd{s_}, %sd{s_}, %wu, %hn{s_}, %h{s_}, %info, %h16{s_}, %fl{s_}) : [index, index]"
                         f"(index, index, index, {T['hd16']}, {T['sc']}, {twu}, {T['hn0']}, {T['h']}, {T['info']}, {T['h16']}, {T['fl']})")
                L.append(f"  kernel.launch @g_hc_fx16[%t, %nH](%t, %nH, %info, %fl{s_}, %h{s_}, %sh{s_}, %h16{s_}) : [index, index](index, index, "
                         f"{T['info']}, {T['fl']}, {T['h']}, {T['sc']}, {T['h16']})")
            for n, tt in (("x", T["x"]), ("po", tp), ("sn", T["sc"]), ("hdp", T["hdp"]), ("hd", T["hd16"]), ("sd", T["sc"]),
                          ("h", T["h"]), ("h16", T["h16"]), ("sh", T["sc"])):
                L.append(f"  check.expect.approximate actual(%{n}n) expected(%{n}o) atol(0.0) rtol(0.0) nan(different) : {tt}, {tt}")
            cases.append(f"check.case public @hc_dskt_{t}{'_negcontrol' if neg else ''} {{\n" + "\n".join(L) + "\n  check.return\n}\n")
    return cases


def src_cases(cfg, cases, out, lib=None):
    """choice hc.weights src: the mixer matrices the GGUF stores in BF16 stay BF16 (hc_llm.HC.fmt_of). hc_src_ks_<t> /
    hc_src_mx_<t> run g_hcks_bf16_m256_ks4_kt (down, k-split partials) and g_hcmx_bf16_m256_kt (up + mix) on BF16 weights
    against gen_hc_gemm's float64 references (ref_g_hcks_* / ref_g_hcmx_*, fmt bf16) at 512 rows with a dead 256-row tile
    (its outputs keep their fill). The package's _kl / _klz tails are checked against these _kt kernels by kl_cases /
    dskt_cases. hc_src_mx_negcontrol: the up GEMM fed the weight rows in reverse order must fail. hc_src_prep: g_prep_bf16c_bf16
    (the load-time row copy) returns its input bytes."""
    if not lib or not re.search(r'export\("g_hc(?:ks|mx)_bf16_', lib):
        return cases
    hc = hc_llm.HC(cfg)
    H, HC, R = hc.H, hc.HC, hc.R
    W, KT, KS = H * HC, gen_hc_gemm.KT, gen_hc_gemm.KS
    ks, mx = f"g_hcks_bf16_m256_ks{KS}_kt", "g_hcmx_bf16_m256_kt"
    for k in (ks, mx):
        if not _has(k, lib, cases):
            cases.append(re.sub(r"kernel\.def target\(@\w+\) ", "kernel.def ", gen_hc_gemm._kernel(k, hc.ggeo), count=1))
    rng = np.random.default_rng(173)
    t = 512
    live = np.ones(t, bool); live[256:] = False
    sc = np.stack([live.astype(np.float32), np.where(live, 1.0, 0.0).astype(np.float32)], 1)
    wd = _bf16((0.05 * rng.standard_normal((R, W))).astype(np.float32))
    wu = _bf16((0.05 * rng.standard_normal((W, R))).astype(np.float32))
    wun = wu[::-1].copy()
    hn = (rng.standard_normal((t, W)) * 2).astype(np.float16); hn[~live] = 0
    hnk = hn.reshape(t, W // KT, KT).transpose(1, 0, 2).copy()
    hd = (rng.standard_normal((t, R)) * 0.5).astype(np.float16); hd[~live] = 0
    eks = gen_hc_gemm.ref_g_hcks_q4_0_m256_ks4(hnk, sc, wd.view(np.uint8), t, W, R, kt=True, y=np.full((t, KS, R), 1.0, np.float32), fmt="bf16")
    emx = gen_hc_gemm.ref_g_hcmx_q4_0_m256(hd, sc, wu.view(np.uint8), hnk, t, R, W, hc=HC, kt=True, y=np.full((t, H), 3.0, np.float32), fmt="bf16")
    for n, a in dict(wd=wd, wu=wu, wun=wun, hn=hnk, hd=hd, sc=sc, eks=eks.reshape(t, KS * R), emx=emx).items():
        np.save(os.path.join(out, f"hcsrc_{n}.npy"), a)
    T = dict(wd=_ty((wd.size,), "i8"), wu=_ty((wu.size,), "i8"), hn=_ty((W // KT, t, KT), "f16"), hd=_ty((t, R), "f16"),
             sc=_ty((t, 2), "f32"), ks=_ty((t, KS * R), "f32"), mx=_ty((t, H), "f32"))
    rd = lambda v, f, ty_: f'  %{v} = check.file.read.npy path("hcsrc_{f}.npy") : {ty_}'
    head = [f"  %t = check.literal value({t}) : index", f"  %nW = check.literal value({W}) : index", f"  %nR = check.literal value({R}) : index"]
    L = head + [rd("w", "wd", T["wd"]), rd("hn", "hn", T["hn"]), rd("sc", "sc", T["sc"]), rd("e", "eks", T["ks"]),
                f"  %y = check.generate.fill value(1.0) : {T['ks']}",
                f"  kernel.launch @{ks}[%t, %nR](%t, %nW, %nR, %hn, %sc, %w, %y) : [index, index](index, index, index, {T['hn']}, {T['sc']}, {T['wd']}, {T['ks']})",
                f"  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : {T['ks']}"]
    cases.append("check.case public @hc_src_ks_512 {\n" + "\n".join(L) + "\n  check.return\n}\n")
    for neg in (False, True):
        L = head + [rd("w", "wun" if neg else "wu", T["wu"]), rd("hd", "hd", T["hd"]), rd("hn", "hn", T["hn"]), rd("sc", "sc", T["sc"]),
                    rd("e", "emx", T["mx"]), f"  %y = check.generate.fill value(3.0) : {T['mx']}",
                    f"  kernel.launch @{mx}[%t, %nW](%t, %nR, %nW, %hd, %sc, %w, %hn, %y) : [index, index](index, index, index, {T['hd']}, {T['sc']}, {T['wu']}, {T['hn']}, {T['mx']})",
                    f"  check.expect.close actual(%y) expected(%e) atol(2.0e-3) rtol(2.0e-3) nan(different) : {T['mx']}"]
        cases.append(f"check.case public @hc_src_mx_512{'_negcontrol' if neg else ''} {{\n" + "\n".join(L) + "\n  check.return\n}\n")
    if 'export("g_prep_bf16c_bf16")' in lib:
        b = 64
        src = rng.integers(-128, 128, (b + 3) * 64, dtype=np.int8)
        np.save(os.path.join(out, "hcsrc_prep.npy"), src)
        np.save(os.path.join(out, "hcsrc_prep_e.npy"), src[3 * 64:].copy())
        L = [f"  %b = check.literal value({b}) : index", "  %o = check.literal value(192) : i64",
             f'  %s = check.file.read.npy path("hcsrc_prep.npy") : {_ty((src.size,), "i8")}',
             f'  %e = check.file.read.npy path("hcsrc_prep_e.npy") : {_ty((b * 64,), "i8")}',
             f"  %y = check.generate.fill value(0) : {_ty((b * 64,), 'i8')}",
             f"  kernel.launch @g_prep_bf16c_bf16[%b](%b, %o, %y, %s) : [index](index, i64, {_ty((b * 64,), 'i8')}, {_ty((src.size,), 'i8')})",
             f"  check.expect.bitwise actual(%y) expected(%e) : {_ty((b * 64,), 'i8')}"]
        cases.append("check.case public @hc_src_prep {\n" + "\n".join(L) + "\n  check.return\n}\n")
    return cases


def mvb_cases(cfg, cases, out, lib=None):
    """choice decode.hc.bf16_mv: every g_mvb_bf16_k<K>[_t4] the package exports (gen_hc_mvb.py) on random BF16 rows at the
    mixer's shape (K = 256: 8192 rows, else 256 rows) against a float64 matvec of the same BF16 values, at 1 token (the
    1-token kernel), 3, 4 and 6 tokens (the 4-token kernel: a partial group, a full one, two groups); outputs start at a fill
    every row must overwrite. hc_mvb_<K>_negcontrol: the 4-token kernel fed the rows in reverse order must fail."""
    if not lib:
        return cases
    for K in sorted({int(k) for k in re.findall(r'export\("g_mvb_bf16_k(\d+)(?:_t4)?"\)', lib)}):
        n = 8192 if K <= 256 else 256
        rng = np.random.default_rng(K + 11)
        w = (0.05 * rng.standard_normal((n, K))).astype(np.float32)
        wb = _bf16(w)
        wf = (wb.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(n, K).astype(np.float64)
        np.save(os.path.join(out, f"hcmvb{K}_w.npy"), wb)
        np.save(os.path.join(out, f"hcmvb{K}_wneg.npy"), _bf16(w[::-1].copy()))
        tw = _ty((wb.size,), "i8")
        for t in (1, 3, 4, 6):
            k = gen_hc_mvb.name(K, 1 if t == 1 else 4)
            if f'export("{k}")' not in lib:
                continue
            x = rng.standard_normal((t, K)).astype(np.float32)
            np.save(os.path.join(out, f"hcmvb{K}_x{t}.npy"), x)
            np.save(os.path.join(out, f"hcmvb{K}_e{t}.npy"), (x.astype(np.float64) @ wf.T).astype(np.float32))
            ty, tx = _ty((t, n), "f32"), _ty((t, K), "f32")
            for neg in ((False, True) if t == 4 else (False,)):
                cname = f"hc_mvb_{K}_t{t}" + ("_negcontrol" if neg else "")
                cases.append(f"""check.case public @{cname} {{
  %t = check.literal value({t}) : index
  %n = check.literal value({n}) : index
  %acc = check.literal value(0) : i32
  %x = check.file.read.npy path("hcmvb{K}_x{t}.npy") : {tx}
  %w = check.file.read.npy path("hcmvb{K}_w{'neg' if neg else ''}.npy") : {tw}
  %e = check.file.read.npy path("hcmvb{K}_e{t}.npy") : {ty}
  %y = check.generate.fill value(7.0) : {ty}
  kernel.launch @{k}[%n, %t](%n, %t, %acc, %x, %w, %y) : [index, index](index, index, i32, {tx}, {tw}, {ty})
  check.expect.approximate actual(%y) expected(%e) atol(1.0e-4) rtol(1.0e-4) nan(different) : {ty}, {ty}
  check.return
}}
""")
    return cases


def epi_bf16_cases(cfg, cases, out, lib=None):
    """decode.hc.fused 4 over BF16 mixer matrices (gen_hc_epi: g_hc_dna_bf16 / g_hc_dna_q8_f32o + g_hc_upm_bf16): the chain as the
    package launches it (pre kernel g_hc_pp_q8_x16, the down matvec: g_mvb_bf16 on the f32 hn or the Q8_0 int8 one on hn's int8
    rows, g_hc_act_q8, g_mvb_bf16 up on the f32 hd, g_hc_mix_q8) and the fused pair on the same inputs (random weights in the
    package's formats, f16 residual with outlier channels), 1 / 2 / 3 / 4 tokens: hdr, hd, hm, h and h's int8 rows bitwise equal.
    hc_epib_negrev_negcontrol: the down kernel's act epilogue reads its neighbour lane's columns and must FAIL."""
    if not lib:
        return cases
    m = re.search(r'export\("(g_hc_dna_(?:bf16|q8_f32o))"\)', lib)
    if not m or 'export("g_hc_upm_bf16")' not in lib:
        return cases
    dna = m.group(1)
    hc = hc_llm.HC(cfg)
    H, HC, R = hc.H, hc.HC, hc.R
    W = H * HC
    fdn = "bf16" if dna == "g_hc_dna_bf16" else "q8_0"
    _k = lib[lib.index('export("g_hc_pp_q8_x16")'):]
    _m = re.search(r"%x_view = .*?\[%tokens\]x(\d+)xf16>", _k[:_k.find("\nkernel.def", 10)])
    XS = int(_m.group(1)) if _m else W + hc.geo.get("x16_pad", 0)   # the package's residual row stride
    def mvd(t):
        if fdn == "bf16":
            return gen_hc_mvb.name(W, 1 if t == 1 else 4)
        pat = r"@(g_mv_q8_0_k" + str(W) + (r"_q8(?:_r\d+)?" if t == 1 else r"_t4_q8(?:_r\d+)?") + r")\["
        ks = sorted(set(re.findall(pat, lib)))
        assert len(ks) == 1, f"epi_bf16: Q8_0 down matvecs {ks}"
        return ks[0]
    import gen_hc_epi
    def kdef(n):
        return re.search(r'^kernel\.def export\("' + n + r'"\)(?:.|\n)*?^\}\n', lib, re.M).group(0)
    cases.append(gen_hc_epi.emit(dna + "_negrev", hc.geo, lambda K, Rw: kdef(mvd(4)), lambda K: gen_hc_mvb.kernel(K, 4)))
    rng = np.random.default_rng(613)
    wd = _QZ[fdn]((0.05 * rng.standard_normal((R, W))).astype(np.float32))
    wu = _bf16((0.05 * rng.standard_normal((W, R))).astype(np.float32))
    nm = (1.0 + 0.1 * rng.standard_normal(W)).astype(np.float32)
    iw = (0.05 * rng.standard_normal(HC * W)).astype(np.float32)
    for n_, a_ in (("wd", wd), ("wu", wu), ("norm", nm), ("iw", iw)):
        np.save(os.path.join(out, f"hcepib_{n_}.npy"), a_)
    TW, TU, TN, TI = _ty((wd.size,), "i8"), _ty((wu.size,), "i8"), _ty((W,), "f32"), _ty((HC * W,), "f32")
    for t in (1, 2, 3, 4):
        r2 = np.random.default_rng(6130 + t)
        x = (r2.standard_normal((t, W)) * 0.6).astype(np.float16)
        x[:, r2.integers(0, W, 12)] = np.float16(9.0)
        xs = np.zeros((t, XS), np.float16)
        xs[:, :W] = x
        np.save(os.path.join(out, f"hcepib_x{t}.npy"), xs)
        TX, THN, TQW, TDR, TY = _ty((t, XS), "f16"), _ty((t, W), "f32"), _ty((t * W * 2,), "i8"), _ty((t, R), "f32"), _ty((t, H), "f32")
        TQR, TQH, TP = _ty((t * R * 2,), "i8"), _ty((t * H * 2,), "i8"), _ty((t, HC, HC), "f32")
        decl = (f"  %t = check.literal value({t}) : index\n  %nRD = check.literal value({R}) : index\n  %nW = check.literal value({W}) : index\n"
                "  %acc = check.literal value(0) : i32\n"
                f'  %wd = check.file.read.npy path("hcepib_wd.npy") : {TW}\n  %wu = check.file.read.npy path("hcepib_wu.npy") : {TU}\n'
                f'  %w = check.file.read.npy path("hcepib_norm.npy") : {TN}\n  %iw = check.file.read.npy path("hcepib_iw.npy") : {TI}\n'
                f'  %x = check.file.read.npy path("hcepib_x{t}.npy") : {TX}\n'
                f"  %sync = check.generate.fill value(0) : tensor<64xi32>\n  %hdq = check.generate.fill value(0) : {TQR}\n"
                + "".join(f"  %{n}_{sd} = check.generate.fill value({'0' if 'i8' in tt else '0.0'}) : {tt}\n"
                          for sd in "on" for n, tt in (("hn", THN), ("hq", TQW), ("p", TP), ("hdr", TDR), ("hd", TDR), ("hm", THN), ("h", TY), ("hh", TQH))))
        def pre(sd):
            return (f"  kernel.launch @g_hc_pp_q8_x16[%t](%t, %x, %w, %iw, %hn_{sd}, %hq_{sd}, %p_{sd}) : "
                    f"[index](index, {TX}, {TN}, {TI}, {THN}, {TQW}, {TP})\n")
        xin, txin = ("%hn_o", THN) if fdn == "bf16" else ("%hq_o", TQW)
        old = (pre("o")
               + f"  kernel.launch @{mvd(t)}[%nRD, %t](%nRD, %t, %acc, {xin}, %wd, %hdr_o) : [index, index](index, index, i32, {txin}, {TW}, {TDR})\n"
               f"  kernel.launch @g_hc_act_q8[%t](%t, %hdr_o, %hd_o, %hdq) : [index](index, {TDR}, {TDR}, {TQR})\n"
               f"  kernel.launch @{gen_hc_mvb.name(R, 1 if t == 1 else 4)}[%nW, %t](%nW, %t, %acc, %hd_o, %wu, %hm_o) : [index, index](index, index, i32, {TDR}, {TU}, {THN})\n"
               f"  kernel.launch @g_hc_mix_q8[%t](%t, %hm_o, %hn_o, %h_o, %hh_o) : [index](index, {THN}, {THN}, {TY}, {TQH})\n")
        xn = xin.replace("_o", "_n")
        new = (pre("n") + "  kernel.launch @g_hc_fd_zero[%t](%t, %sync) : [index](index, tensor<64xi32>)\n"
               f"  kernel.launch @{dna}[%nRD, %t](%nRD, %t, %acc, {xn}, %wd, %hdr_n, %hd_n, %sync) : [index, index](index, index, i32, {txin}, {TW}, {TDR}, {TDR}, tensor<64xi32>)\n"
               f"  kernel.launch @g_hc_upm_bf16[%nW, %t](%nW, %t, %acc, %hd_n, %wu, %hm_n, %hn_n, %h_n, %hh_n, %sync) : [index, index](index, index, i32, {TDR}, {TU}, {THN}, {THN}, {TY}, {TQH}, tensor<64xi32>)\n")
        chk = "".join(f"  check.expect.bitwise actual(%{n}_n) expected(%{n}_o) : {tt}\n"
                      for n, tt in (("hdr", TDR), ("hd", TDR), ("hm", THN), ("h", TY), ("hh", TQH)))
        cases.append(f"check.case public @hc_epib_t{t} {{\n{decl}{old}{new}{chk}  check.return\n}}\n")
        if t == 4:
            cases.append(f"check.case public @hc_epib_negrev_negcontrol {{\n{decl}{old}{new.replace('@' + dna + '[', '@' + dna + '_negrev[')}"
                         f"  check.expect.bitwise actual(%hd_n) expected(%hd_o) : {TDR}\n  check.return\n}}\n")
    return cases
