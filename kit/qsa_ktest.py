"""Kernel-test cases for gen_qsa.py's opt-in QSA kernels (make_kernel_tests.py), each added only when the package under test
has the kernels:

- qsa_cache_compact (choice qsa.cache.compact): qsa_index_k + qsa_index_pool on the compact cache layout, over two passes whose
  second closes a block the first opened (its closing raw key from that pass's closing-key scratch), against numpy: the raw keys
  of every block's first KP - 1 members, the opener's (t, h, w), the pooled key (mean, RMSNorm, RoPE at the first position) in
  each closed block's group of a target-arena compact plane at a permuted page map; nothing written anywhere else (a padding
  token included). Relative tolerance only: zeros stay zero and the opener's i32 words (F16 subnormals) must match exactly.
- qsa_select_split, qsa_select_split_long (choice qsa.select.split, gfx12): qsa_score_tiles_split_rdna4 +
  qsa_select_scored_tiles_rdna4 in cohorts of SPLIT_COHORT tiles, as index_launches emits them, select exactly the blocks
  qsa_select_tiles_rdna4 selects (same queries, pooled keys and tiles; ascending, earliest ties): the coarse and the windowed
  histogram, both edge retries of the window, duplicated keys and all-tied rows (split_case).
- qsa_attend_pack (choice qsa.attend.pack < 16, gfx11): the package's qsa_union + qsa_attend_tiles (PACK-token subtiles x all
  heads of a KV head) against the 16-token-tile pair (generated here), same inputs: two rows with permuted page maps, tiles of
  unrelated, identical and half-shared selections (pack_case). Outputs close (the union differs: masked keys rescale the
  online softmax in another order).
- qsa_proj_tile64 (choice qsa.proj.tile64, gfx11): the package's qsa_index_k + qsa_index_q (64 x 64 tiles) against the 32 x 32
  pair (generated here) on the same inputs: 2207 tokens over two rows (consecutive positions from 37) (block openers in both halves of a 64-token tile, a dead
  token; M-RoPE metadata when the model has it) and 1357 listed queries in a permuted order, then the GEMV path (5 tokens).
  Bit-identical cache rows and queries (proj_case)."""
import os
import re

import numpy as np

import gen_qsa
import ktest_variants


def _thw_args(geo, t, sfx):
    """M-RoPE kernels' metadata (one ordinary span, offset 0: rotary position = KV position) and input records."""
    if not geo.MROPE:
        return "", "", ""
    return (f'  %meta{sfx} = check.file.read.npy path("qk_meta.npy") : tensor<16xi32>\n'
            f"  %ids{sfx} = check.generate.fill value(0) : tensor<{t * 8}xi32>\n",
            f", %meta{sfx}, %ids{sfx}", f", tensor<16xi32>, tensor<{t * 8}xi32>")


def compact_case(cfg, out, ks):
    geo = gen_qsa.Geo(cfg)
    ID, KP, H = geo.ID, geo.KP, geo.H
    rng = np.random.default_rng(11)
    ctx = pool = 256
    pages = rng.permutation(pool // 16).astype(np.int32)
    orig = np.zeros(10 + ctx // 16, np.int32)
    orig[8] = 40                      # row 0's record: word 4 (i64) = byte offset of its page map
    orig[10:] = pages
    iplane, ihalf = geo.KV_PLANES + 1, 1          # the target arena's compact plane of QSA layer 3
    layer = (iplane - geo.KV_PLANES) * 2 + ihalf
    base = geo.KV_PLANES * pool * geo.POS_BYTES + layer * pool * geo.QPOS
    nbytes = base + pool * geo.QPOS
    # small integers: the projection is exact in f32 and its F16 rounding is numpy's
    w = rng.integers(-2, 3, (ID, H)).astype(np.float32)
    wb = (w.view(np.uint32) >> 16).astype(np.uint16).view(np.int8).reshape(-1)
    kn = rng.uniform(0.5, 1.5, ID).astype(np.float32)
    passes = [list(range(100, 137)) + [None], list(range(137, 143))]   # None: a padding token (live 0, position 0)
    xs, infos = [], []
    for ps in passes:
        xs.append(rng.integers(-2, 3, (len(ps), H)).astype(np.float32))
        infos.append(np.array([[0, p or 0, int(p is not None), 0] for p in ps], np.int32))
    exp = np.zeros(nbytes, np.uint8)
    raw = {}
    for ps, x in zip(passes, xs):
        r = (x.astype(np.float64) @ w.T.astype(np.float64)).astype(np.float16)
        for i, p in enumerate(ps):
            if p is not None:
                raw[p] = r[i]
    def group(p):
        slot = int(pages[p // 16]) * 16 + p % 16
        return base + slot // KP * geo.GROUP
    inv = np.array(geo.inv_freq(), np.float32)
    for p, r in raw.items():
        g, ph = group(p), p % KP
        if ph < KP - 1:
            exp[g + ph * 2 * ID:g + (ph + 1) * 2 * ID] = r.view(np.uint8)
        if ph == 0 and geo.MROPE:
            exp[g + KP * 2 * ID:g + KP * 2 * ID + 12] = np.array([p, p, p], np.int32).view(np.uint8)
        if ph == KP - 1:
            first = p - (KP - 1)
            m = sum(raw[first + j].astype(np.float32) for j in range(KP)) * np.float32(1.0 / KP)
            n = m.astype(np.float64) / np.sqrt((m.astype(np.float64) ** 2).mean() + geo.EPS) * kn
            ang = (np.float32(first) * inv).astype(np.float64)
            h = geo.RD // 2
            o = n.copy()
            o[:h] = n[:h] * np.cos(ang) - n[h:2 * h] * np.sin(ang)
            o[h:2 * h] = n[h:2 * h] * np.cos(ang) + n[:h] * np.sin(ang)
            pk = g + (KP - 1) * 2 * ID
            exp[pk:pk + 2 * ID] = o.astype(np.float16).view(np.uint8)
    na = nbytes // 2
    sv = lambda n, a: np.save(os.path.join(out, n + ks + ".npy"), a)
    sv("qk_orig", orig); sv("qk_w", wb); sv("qk_kn", kn); sv("qk_exp", exp.view(np.float16))
    if geo.MROPE:
        sv("qk_meta", np.array([1] + [0] * 15, np.int32))
    body = []
    for j, (x, info) in enumerate(zip(xs, infos)):
        t = len(x)
        sv(f"qk_x{j}", x); sv(f"qk_info{j}", info)
        decl, args, types = _thw_args(geo, t, str(j))
        decl = decl.replace('"qk_meta.npy"', f'"qk_meta{ks}.npy"')
        body.append(f"""  %t{j} = check.literal value({t}) : index
  %x{j} = check.file.read.npy path("qk_x{j}{ks}.npy") : tensor<{t}x{H}xf32>
  %info{j} = check.file.read.npy path("qk_info{j}{ks}.npy") : tensor<{t}x4xi32>
  %keys{j} = check.generate.fill value(0.0) : tensor<{t * ID}xf16>
{decl}  kernel.launch @qsa_index_k[%t{j}](%t{j}, %ctx, %pool, %iplane, %ihalf, %x{j}, %w, %info{j}, %orig, %arena{args}, %keys{j}) : [index](index, index, index, index, index, tensor<{t}x{H}xf32>, tensor<{ID * H * 2}xi8>, tensor<{t}x4xi32>, tensor<{orig.size}xi32>, tensor<{na}xf16>{types}, tensor<{t * ID}xf16>)
  kernel.launch @qsa_index_pool[%t{j}](%t{j}, %ctx, %pool, %iplane, %ihalf, %kn, %info{j}, %orig, %arena{args}, %keys{j}) : [index](index, index, index, index, index, tensor<{ID}xf32>, tensor<{t}x4xi32>, tensor<{orig.size}xi32>, tensor<{na}xf16>{types}, tensor<{t * ID}xf16>)
""")
    return f"""check.case public @qsa_cache_compact {{
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %iplane = check.literal value({iplane}) : index
  %ihalf = check.literal value({ihalf}) : index
  %w = check.file.read.npy path("qk_w{ks}.npy") : tensor<{ID * H * 2}xi8>
  %kn = check.file.read.npy path("qk_kn{ks}.npy") : tensor<{ID}xf32>
  %orig = check.file.read.npy path("qk_orig{ks}.npy") : tensor<{orig.size}xi32>
  %arena = check.generate.fill value(0.0) : tensor<{na}xf16>
  %expect = check.file.read.npy path("qk_exp{ks}.npy") : tensor<{na}xf16>
{"".join(body)}  check.expect.close actual(%arena) expected(%expect) atol(0.0) rtol(4.0e-3) nan(different) : tensor<{na}xf16>
  check.return
}}
"""


def gemv_case(cfg, out, ks):
    """qsa_index_k's GEMV path (passes of at most GT rows: decode, verify; choice qsa.decode.gemv_unroll) on the plane layout:
    passes of 1, 4 and GT rows (one padding token, live 0) at a permuted page map; random F32 activations and BF16 weights (the
    projection's summation order is the kernel's: relative tolerance of the F16 store), each live token's raw key in its row of
    the indexer plane, an opener's (t, h, w) at the start of its pooled slot (M-RoPE), nothing else written."""
    geo = gen_qsa.Geo(cfg)
    ID, KP, H, GT = geo.ID, geo.KP, geo.H, gen_qsa.GT
    rng = np.random.default_rng(17)
    ctx = pool = 64
    pages = rng.permutation(pool // 16).astype(np.int32)
    orig = np.zeros(10 + ctx // 16, np.int32)
    orig[8] = 40
    orig[10:] = pages
    iplane, ihalf = 1, 1
    nbytes = 2 * pool * geo.POS_BYTES
    w = rng.standard_normal((ID, H)).astype(np.float32)
    wb16 = (w.view(np.uint32) >> 16).astype(np.uint16)
    wr = (wb16.astype(np.uint32) << 16).view(np.float32)            # the BF16 weights as F32
    passes = [[10], [11, 12, None, 13], list(range(14, 14 + GT - 1)) + [None]]
    exp = np.zeros(nbytes, np.uint8)
    body = []
    sv = lambda n, a: np.save(os.path.join(out, n + ks + ".npy"), a)
    for j, ps in enumerate(passes):
        t = len(ps)
        x = rng.standard_normal((t, H)).astype(np.float32)
        info = np.array([[0, p or 0, int(p is not None), 0] for p in ps], np.int32)
        r = (x.astype(np.float64) @ wr.T.astype(np.float64)).astype(np.float16)
        for i, p in enumerate(ps):
            if p is None:
                continue
            row = (iplane * pool + int(pages[p // 16]) * 16 + p % 16) * geo.POS_BYTES + ihalf * geo.IROW
            exp[row:row + 2 * ID] = r[i].view(np.uint8)
            if geo.MROPE and p % KP == 0:
                exp[row + 2 * ID:row + 2 * ID + 12] = np.array([p, p, p], np.int32).view(np.uint8)
        sv(f"qg_x{j}", x); sv(f"qg_info{j}", info)
        decl, args, types = _thw_args(geo, t, str(j))
        decl = decl.replace('"qk_meta.npy"', f'"qg_meta{ks}.npy"')
        body.append(f"""  %t{j} = check.literal value({t}) : index
  %x{j} = check.file.read.npy path("qg_x{j}{ks}.npy") : tensor<{t}x{H}xf32>
  %info{j} = check.file.read.npy path("qg_info{j}{ks}.npy") : tensor<{t}x4xi32>
{decl}  kernel.launch @qsa_index_k[%t{j}](%t{j}, %ctx, %pool, %iplane, %ihalf, %x{j}, %w, %info{j}, %orig, %arena{args}) : [index](index, index, index, index, index, tensor<{t}x{H}xf32>, tensor<{ID * H * 2}xi8>, tensor<{t}x4xi32>, tensor<{orig.size}xi32>, tensor<{nbytes // 2}xf16>{types})
""")
    sv("qg_orig", orig); sv("qg_w", wb16.view(np.int8).reshape(-1)); sv("qg_exp", exp.view(np.float16))
    if geo.MROPE:
        sv("qg_meta", np.array([1] + [0] * 15, np.int32))
    na = nbytes // 2
    return f"""check.case public @qsa_index_k_gemv {{
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %iplane = check.literal value({iplane}) : index
  %ihalf = check.literal value({ihalf}) : index
  %w = check.file.read.npy path("qg_w{ks}.npy") : tensor<{ID * H * 2}xi8>
  %orig = check.file.read.npy path("qg_orig{ks}.npy") : tensor<{orig.size}xi32>
  %arena = check.generate.fill value(0.0) : tensor<{na}xf16>
  %expect = check.file.read.npy path("qg_exp{ks}.npy") : tensor<{na}xf16>
{"".join(body)}  check.expect.close actual(%arena) expected(%expect) atol(0.0) rtol(4.0e-3) nan(different) : tensor<{na}xf16>
  check.return
}}
"""


def gemv_lds_case(cfg, out, ks):
    """qsa_index_k_gl (choice qsa.decode.gemv_lds: the GEMV path with every weight load issued first and the pass's x rows staged
    in LDS) against the package's qsa_index_k (its GEMV path) on the same inputs: passes of 1, 3 (one padding token, live 0) and
    GL rows at a permuted page map, M-RoPE metadata when the model has it. Bit-identical arenas (atol 0, rtol 0); the
    _negcontrol case expects the new kernel's arena to equal its zero fill (it must fail)."""
    geo = gen_qsa.Geo(cfg)
    ID, H, GL = geo.ID, geo.H, gen_qsa.GL
    rng = np.random.default_rng(23)
    ctx = pool = 64
    pages = rng.permutation(pool // 16).astype(np.int32)
    orig = np.zeros(10 + ctx // 16, np.int32)
    orig[8] = 40
    orig[10:] = pages
    nbytes = 2 * pool * geo.POS_BYTES
    w = rng.standard_normal((ID, H)).astype(np.float32)
    wb16 = (w.view(np.uint32) >> 16).astype(np.uint16)
    passes = [[12], [20, 21, None], list(range(32, 32 + GL))]
    sv = lambda n, a: np.save(os.path.join(out, n + ks + ".npy"), a)
    body = []
    for j, ps in enumerate(passes):
        t = len(ps)
        sv(f"ql_x{j}", rng.standard_normal((t, H)).astype(np.float32))
        sv(f"ql_info{j}", np.array([[0, p or 0, int(p is not None), 0] for p in ps], np.int32))
        decl, args, types = _thw_args(geo, t, str(j))
        decl = decl.replace('"qk_meta.npy"', f'"ql_meta{ks}.npy"')
        sig = (f"[index](index, index, index, index, index, tensor<{t}x{H}xf32>, tensor<{ID * H * 2}xi8>, tensor<{t}x4xi32>, "
               f"tensor<{orig.size}xi32>, tensor<{nbytes // 2}xf16>{types})")
        body.append(f"""  %t{j} = check.literal value({t}) : index
  %x{j} = check.file.read.npy path("ql_x{j}{ks}.npy") : tensor<{t}x{H}xf32>
  %info{j} = check.file.read.npy path("ql_info{j}{ks}.npy") : tensor<{t}x4xi32>
{decl}  kernel.launch @qsa_index_k[%t{j}](%t{j}, %ctx, %pool, %iplane, %ihalf, %x{j}, %w, %info{j}, %orig, %a_old{args}) : {sig}
  kernel.launch @qsa_index_k_gl[%t{j}](%t{j}, %ctx, %pool, %iplane, %ihalf, %x{j}, %w, %info{j}, %orig, %a_new{args}) : {sig}
""")
    sv("ql_orig", orig); sv("ql_w", wb16.view(np.int8).reshape(-1))
    if geo.MROPE:
        sv("ql_meta", np.array([1] + [0] * 15, np.int32))
    na = nbytes // 2

    def one(name, expect):
        return f"""check.case public @{name} {{
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %iplane = check.literal value(1) : index
  %ihalf = check.literal value(1) : index
  %w = check.file.read.npy path("ql_w{ks}.npy") : tensor<{ID * H * 2}xi8>
  %orig = check.file.read.npy path("ql_orig{ks}.npy") : tensor<{orig.size}xi32>
  %a_old = check.generate.fill value(0.0) : tensor<{na}xf16>
  %a_new = check.generate.fill value(0.0) : tensor<{na}xf16>
  %a_zero = check.generate.fill value(0.0) : tensor<{na}xf16>
{"".join(body)}  check.expect.close actual(%a_new) expected({expect}) atol(0.0) rtol(0.0) nan(different) : tensor<{na}xf16>
  check.return
}}
"""
    return [one("qsa_index_k_gemv_lds", "%a_old"), one("qsa_index_k_gemv_lds_negcontrol", "%a_zero")]


def _count_copy(lib, name):
    """kt_NAME: a copy of a (%count_buffer, %context_h) kernel taking the count as an index."""
    t = ktest_variants.kernel_text(lib, name)
    if not t:
        return None
    t2 = re.sub(r"\(%count_buffer: buffer, %context_h: index\) \{\n  %origin_c = .*?\n  %count = index\.cast %bounded : i32 to index\n",
                "(%count: index, %context_h: index) {\n", t, count=1, flags=re.S)
    t2 = re.sub(r"  %counts8_c = .*?%span_cx = index\.cast %span_b_cx : i32 to index\n",
                "  %span_cx = index.min %context_h, %context_h : index\n", t2, count=1, flags=re.S)   # qsa.decode.chunk_span
    return ktest_variants._as_copy(t2, name) if t2 != t else None


def score_sh_case(cfg, out, ks, lib):
    """qsa_score_sh (choice qsa.decode.score_shared) against the package's qsa_score_chunk on the same inputs: passes of 4 tokens
    of one row (a drafted verification), of 3 tokens over two rows with permuted page maps (2 on the split list, 1 on the whole
    list) and of 1 token, past NSEL, a context of 2400 positions (partial last page, nv not a multiple of the page's blocks).
    Every score row equal (bit-identical); the _negcontrol case expects the new scores to equal their -1 fill (it must fail)."""
    geo = gen_qsa.Geo(cfg)
    a, b = _count_copy(lib, "qsa_score_chunk"), _count_copy(lib, "qsa_score_sh")
    if not (a and b):
        return []
    KP, NQ, GSEL = geo.KP, geo.IH * geo.ID, gen_qsa.GSEL
    rng = np.random.default_rng(29)
    ctx, pool = 2400, 4096
    nrow = 2
    maps = [rng.permutation(pool // 16)[:(ctx + 15) // 16].astype(np.int32) for _ in range(nrow)]
    orig = np.zeros(10 * nrow + nrow * ((ctx + 15) // 16), np.int32)
    for r, m in enumerate(maps):
        at = 10 * nrow + r * ((ctx + 15) // 16)
        orig[10 * r + 8] = 4 * at
        orig[at:at + m.size] = m
    arena = (0.5 * rng.standard_normal(pool * geo.POS_BYTES // 2)).astype(np.float16)
    nbm = ctx // KP + 1
    passes = [([(0, 2390 + i) for i in range(4)], 4), ([(0, 2101), (1, 2399), (1, 2060)], 2), ([(1, 2222)], 1)]
    sv = lambda n, x: np.save(os.path.join(out, n + ks + ".npy"), x)
    sv("ssh_orig", orig); sv("ssh_arena", arena)
    body = []
    for j, (toks, n1) in enumerate(passes):
        t = len(toks)
        info = np.array([[r, p, 1, 0] for r, p in toks], np.int32)
        lists = np.zeros((3, t), np.int32)
        lists[1, :n1] = np.arange(n1)
        lists[2, :t - n1] = np.arange(n1, t)
        counts = np.array([t, n1, t - n1, 0], np.int32)
        for n, x in [("info", info), ("lists", lists.reshape(-1)), ("counts", counts), ("q", rng.standard_normal((t, NQ)).astype(np.float32))]:
            sv(f"ssh_{n}{j}", x)
        sig = (f"[index, index](index, index, index, index, index, tensor<4xi32>, tensor<{3 * t}xi32>, tensor<{t}x{NQ}xf32>, tensor<{t}x4xi32>, "
               f"tensor<{orig.size}xi32>, tensor<{arena.size}xf16>, tensor<{GSEL * nbm}xi32>)")
        f = lambda n: f'path("ssh_{n}{j}{ks}.npy")'
        body.append(f"""  %t{j} = check.literal value({t}) : index
  %counts{j} = check.file.read.npy {f("counts")} : tensor<4xi32>
  %lists{j} = check.file.read.npy {f("lists")} : tensor<{3 * t}xi32>
  %q{j} = check.file.read.npy {f("q")} : tensor<{t}x{NQ}xf32>
  %info{j} = check.file.read.npy {f("info")} : tensor<{t}x4xi32>
  %so{j} = check.generate.fill value(-1) : tensor<{GSEL * nbm}xi32>
  %sn{j} = check.generate.fill value(-1) : tensor<{GSEL * nbm}xi32>
  %sf{j} = check.generate.fill value(-1) : tensor<{GSEL * nbm}xi32>
  kernel.launch @kt_qsa_score_chunk[%t{j}, %ctx](%t{j}, %ctx, %pool, %iplane, %ihalf, %counts{j}, %lists{j}, %q{j}, %info{j}, %orig, %arena, %so{j}) : {sig}
  kernel.launch @kt_qsa_score_sh[%t{j}, %ctx](%t{j}, %ctx, %pool, %iplane, %ihalf, %counts{j}, %lists{j}, %q{j}, %info{j}, %orig, %arena, %sn{j}) : {sig}
""")

    def one(name, neg):
        checks = "".join(f"  check.expect.equal actual(%sn{j}) expected(%{'sf' if neg else 'so'}{j}) : tensor<{GSEL * nbm}xi32>\n"
                         for j in range(len(passes)))
        return f"""check.case public @{name} {{
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %iplane = check.literal value(0) : index
  %ihalf = check.literal value(1) : index
  %orig = check.file.read.npy path("ssh_orig{ks}.npy") : tensor<{orig.size}xi32>
  %arena = check.file.read.npy path("ssh_arena{ks}.npy") : tensor<{arena.size}xf16>
{"".join(body)}{checks}  check.return
}}
"""
    return [a, b, one("qsa_score_shared", False), one("qsa_score_shared_negcontrol", True)]


def attend_table_case(cfg, out, ks, lib, name="qsa_attend_table", fx=False):
    """qsa_attend_split with its unit lookups in an LDS table (choice qsa.decode.attend_table) or its K/V rows staged once per
    workgroup in LDS (qsa.decode.attend_kvonce; NAME qsa_attend_kvonce): the package's kernel against the kernel without either (generated here, ref_*) on the same inputs: 6 split-list tokens over two rows with permuted page maps (a
    4-token verification at 2400..2403, positions whose tail is empty / 1 / 2 / 3 keys), random ascending selections. Every
    partial (acc, m, l) bit-identical; the _negcontrol case expects the new partials to equal their zero fill (it must fail)."""
    geo = gen_qsa.Geo(cfg)
    pre = "afx" if fx else "atab"
    rn = "ref_fx_qsa_attend_split" if fx else "ref_qsa_attend_split"
    # fx (qsa.decode.fixed_grid): the package's qsa_attend_split_fx launched on a grid of every token with the split count 2 below
    # it (the last two workgroups must store nothing)
    new = "" if fx else ktest_variants.listed_copy(lib, "qsa_attend_split")
    if not (new or fx):
        return []
    keep = gen_qsa.ATT_TAB, gen_qsa.ATT_KV1
    gen_qsa.ATT_TAB = gen_qsa.ATT_KV1 = False
    try:
        ref = gen_qsa.k_attend(geo, True, False).replace('export("qsa_attend_split_kt") @qsa_attend_split_kt(',
                                                        f'export("{rn}") @{rn}(', 1)
    finally:
        gen_qsa.ATT_TAB, gen_qsa.ATT_KV1 = keep
    QH, DL, TOPB, KP, S = geo.QH, geo.DL, geo.TOPB, geo.KP, gen_qsa.SPLITS
    rng = np.random.default_rng(31)
    ctx, pool, nrow = 3072, 4096, 2
    maps = [rng.permutation(pool // 16)[:ctx // 16].astype(np.int32) for _ in range(nrow)]
    orig = np.zeros(10 * nrow + nrow * (ctx // 16), np.int32)
    for r, m in enumerate(maps):
        at = 10 * nrow + r * (ctx // 16)
        orig[10 * r + 8] = 4 * at
        orig[at:at + m.size] = m
    arena = (0.5 * rng.standard_normal(2 * pool * geo.POS_BYTES // 2)).astype(np.float16)
    toks = [(0, 2400), (0, 2401), (0, 2402), (0, 2403), (1, 3071), (1, 2101)]
    t = len(toks)
    info = np.array([[r, p, 1, 0] for r, p in toks], np.int32)
    sel = np.stack([np.sort(rng.choice((p + 1) // KP, TOPB, replace=False)) for _, p in toks]).astype(np.int32)
    lists = np.zeros((3, t), np.int32)
    lists[1] = np.arange(t)
    counts = np.array([t, t - 2 if fx else t, 0, 0], np.int32)
    q = rng.standard_normal((t, QH * 32 * DL)).astype(np.float32)
    sv = lambda n, x: np.save(os.path.join(out, n + ks + ".npy"), x)
    for n, x in [("orig", orig), ("arena", arena), ("info", info), ("sel", sel), ("lists", lists.reshape(-1)), ("counts", counts), ("q", q)]:
        sv(f"{pre}_{n}", x)
    NA, NM = t * QH * S * 32 * DL, t * QH * S * 2
    sig = (f"[index](index, index, index, index, tensor<4xi32>, tensor<{3 * t}xi32>, tensor<{t}x{TOPB}xi32>, tensor<{t}x{QH * 32 * DL}xf32>, "
           f"tensor<{t}x4xi32>, tensor<{orig.size}xi32>, tensor<{arena.size}xf16>, tensor<{NA}xf32>, tensor<{NM}xf32>)")
    f = lambda n: f'path("{pre}_{n}{ks}.npy")'

    def one(name, neg):
        return f"""check.case public @{name} {{
  %t = check.literal value({t}) : index
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %layer = check.literal value(0) : index
  %counts = check.file.read.npy {f("counts")} : tensor<4xi32>
  %lists = check.file.read.npy {f("lists")} : tensor<{3 * t}xi32>
  %sel = check.file.read.npy {f("sel")} : tensor<{t}x{TOPB}xi32>
  %q = check.file.read.npy {f("q")} : tensor<{t}x{QH * 32 * DL}xf32>
  %info = check.file.read.npy {f("info")} : tensor<{t}x4xi32>
  %orig = check.file.read.npy {f("orig")} : tensor<{orig.size}xi32>
  %arena = check.file.read.npy {f("arena")} : tensor<{arena.size}xf16>
  %ra = check.generate.fill value(0.0) : tensor<{NA}xf32>
  %rm = check.generate.fill value(0.0) : tensor<{NM}xf32>
  %na = check.generate.fill value(0.0) : tensor<{NA}xf32>
  %nm = check.generate.fill value(0.0) : tensor<{NM}xf32>
  %za = check.generate.fill value(0.0) : tensor<{NA}xf32>
  kernel.launch @{rn}[%t](%t, %ctx, %pool, %layer, %counts, %lists, %sel, %q, %info, %orig, %arena, %ra, %rm) : {sig}
  kernel.launch @{"qsa_attend_split_fx" if fx else "kt_qsa_attend_split"}[%t](%t, %ctx, %pool, %layer, %counts, %lists, %sel, %q, %info, %orig, %arena, %na, %nm) : {sig}
  check.expect.close actual(%na) expected({"%za" if neg else "%ra"}) atol(0.0) rtol(0.0) nan(different) : tensor<{NA}xf32>
  check.expect.close actual(%nm) expected(%rm) atol(0.0) rtol(0.0) nan(different) : tensor<{NM}xf32>
  check.return
}}
"""
    return [x for x in (new, ref) if x] + [one(name, False), one(name + "_negcontrol", True)]


def _split(geo, out, ks, name, ctx, pool, maps, arena_plane, tiles, compact, sfx="_rdna4"):
    """One split-selection case: MAPS (a page map per row), ARENA_PLANE (the random F16 indexer plane), TILES [(row, first position,
    zero queries)]. The split pair in cohorts of SPLIT_COHORT tiles as index_launches emits them vs kt_qsa_select_tiles_rdna4."""
    KP, TOPB, NQ = geo.KP, geo.TOPB, geo.IH * geo.ID
    rng = np.random.default_rng(13)
    nrow, ntile = len(maps), len(tiles)
    t = 16 * ntile
    orig = np.zeros(10 * nrow + nrow * (ctx // 16), np.int32)
    for r, m in enumerate(maps):
        at = 10 * nrow + r * (ctx // 16)
        orig[10 * r + 8] = 4 * at                  # row r's record: word 4 (i64) = byte offset of its page map
        orig[at:at + ctx // 16] = m
    # the drafter arena's first compact plane (compact cache), else the first indexer plane: the given F16 keys, the rest zero
    iplane = geo.DRAFT_KV_PLANES if compact else 0
    lo = iplane * pool * geo.POS_BYTES     # qsa_cache_base of the drafter's plane, or qsa_kv_offset of plane 0
    arena = np.concatenate([np.zeros(lo // 2, np.float16), arena_plane])
    info = np.array([[r, p + i, 1, 0] for r, p, _ in tiles for i in range(16)], np.int32)
    tl = np.zeros(t, np.int32)
    tl[0] = ntile
    tl[1:ntile + 1] = 16 * np.arange(ntile)
    counts = np.array([0, 0, 0, ntile], np.int32)
    qraw = rng.standard_normal((t, NQ)).astype(np.float32)
    for s_, (_, _, zero) in enumerate(tiles):
        if zero:   # every score 0: the earliest TOPB blocks, all tied
            qraw[16 * s_:16 * s_ + 16] = 0
    sv = lambda n, a: np.save(os.path.join(out, n + ks + ".npy"), a)
    for n, a in [("orig", orig), ("arena", arena), ("info", info), ("tiles", tl), ("counts", counts), ("q", qraw)]:
        sv(f"{name}_{n}", a)
    coh = gen_qsa.SPLIT_COHORT if sfx else gen_qsa.SPLIT_COHORT11
    rows = 16 * coh * (ctx // KP)
    common = (f"tensor<4xi32>, tensor<{t}xi32>, tensor<{t}x{NQ}xf32>, tensor<{t}x4xi32>, tensor<{orig.size}xi32>, "
              f"tensor<{arena.size}xf16>")
    launches = []
    for b in range(0, ntile, coh):
        n = min(coh, ntile - b)
        launches.append(f"""  %b{b} = check.literal value({b}) : index
  %n{b} = check.literal value({n}) : index
  kernel.launch @qsa_score_tiles_split{sfx}[%n{b}, %ctx](%t, %ctx, %pool, %iplane, %ihalf, %counts, %tiles, %q, %info, %orig, %arena, %scores, %b{b}, %n{b}) : [index, index](index, index, index, index, index, {common}, tensor<{rows}xi32>, index, index)
  kernel.launch @qsa_select_scored_tiles{sfx}[%n{b}](%t, %ctx, %counts, %tiles, %info, %scores, %sel_split, %b{b}) : [index](index, index, tensor<4xi32>, tensor<{t}xi32>, tensor<{t}x4xi32>, tensor<{rows}xi32>, tensor<{t}x{TOPB}xi32>, index)
""")
    f = lambda n: f'path("{name}_{n}{ks}.npy")'
    return f"""check.case public @{name} {{
  %t = check.literal value({t}) : index
  %nt = check.literal value({ntile}) : index
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %iplane = check.literal value({iplane}) : index
  %ihalf = check.literal value(0) : index
  %counts = check.file.read.npy {f("counts")} : tensor<4xi32>
  %tiles = check.file.read.npy {f("tiles")} : tensor<{t}xi32>
  %q = check.file.read.npy {f("q")} : tensor<{t}x{NQ}xf32>
  %info = check.file.read.npy {f("info")} : tensor<{t}x4xi32>
  %orig = check.file.read.npy {f("orig")} : tensor<{orig.size}xi32>
  %arena = check.file.read.npy {f("arena")} : tensor<{arena.size}xf16>
  %scores = check.generate.fill value(0) : tensor<{rows}xi32>
  %sel = check.generate.fill value(-1) : tensor<{t}x{TOPB}xi32>
  %sel_split = check.generate.fill value(-1) : tensor<{t}x{TOPB}xi32>
  kernel.launch @kt_qsa_select_tiles{sfx}[%nt](%t, %ctx, %pool, %iplane, %ihalf, %counts, %tiles, %q, %info, %orig, %arena, %sel) : [index](index, index, index, index, index, {common}, tensor<{t}x{TOPB}xi32>)
{"".join(launches)}  check.expect.equal actual(%sel_split) expected(%sel) : tensor<{t}x{TOPB}xi32>
  check.return
}}
"""


def split_case(cfg, out, ks, lib, sfx="_rdna4"):
    """Two cases. qsa_select_split: context 8192, positions past NSEL (fewer than 4096 visible blocks: the coarse histogram), 10 tiles
    (a full cohort and a partial one), the last with zero queries. qsa_select_split_long: context 32768, positions past 16383 (the
    windowed 4096-bin histogram, placed from the first 256 blocks) in three rows over one arena: row 0 has 640 blocks of 1000x keys
    after its first 256 (the winning bin above the window: the upper-edge retry), row 1 has 256 of them first and no others (the
    winning bin below it: the lower-edge retry), row 2 is plain random with 100 duplicated pages (equal nonzero scores) and a tile of
    zero queries (every block tied)."""
    geo = gen_qsa.Geo(cfg)
    kt = ktest_variants.listed_copy(lib, "qsa_select_tiles" + sfx)
    if not kt:
        return []
    compact = "@qsa_cache_group" in lib
    plane = geo.QPOS if compact else geo.POS_BYTES     # bytes per position of the plane the selection reads
    rng = np.random.default_rng(12)
    cases = [kt]
    ctx = pool = 8192
    keys = rng.standard_normal(pool * plane // 2).astype(np.float16)
    pages = rng.permutation(pool // 16).astype(np.int32)
    ntile = (gen_qsa.SPLIT_COHORT if sfx else gen_qsa.SPLIT_COHORT11) + 2
    cases.append(_split(geo, out, ks, "qsa_select_split" + ("" if sfx else "_g11"), ctx, pool, [pages], keys,
                        [(0, 5000 + 16 * s_, s_ == ntile - 1) for s_ in range(ntile)], compact, sfx))
    ctx = pool = 32768
    npage, hot = pool // 16, 160
    keys = rng.standard_normal((npage, 16 * plane // 2)).astype(np.float16)
    keys[:hot] = (keys[:hot].astype(np.float32) * 1000).astype(np.float16)
    keys[1900:2000] = keys[200:300]
    i = np.arange(ctx // 16)
    row0 = np.where(i < 600, hot + i, np.where(i < 600 + hot, i - 600, i))
    row1 = np.where(i < 64, i, hot + (i - 64) % (npage - hot))
    row2 = hot + rng.permutation(npage - hot)[i % (npage - hot)]
    cases.append(_split(geo, out, ks, "qsa_select_split_long" + ("" if sfx else "_g11"), ctx, pool, [m.astype(np.int32) for m in (row0, row1, row2)],
                        keys.reshape(-1), [(0, 20000, False), (1, 24000, False), (2, 28000, False), (2, 28016, True)], compact, sfx))
    return cases


def plan_span_case(cfg, out, ks):
    """qsa_plan with choice qsa.decode.chunk_span: qsa_counts word 4 = the pass's largest sparse position + 1 (the span
    qsa_score_chunk's grid covers). A pass of 6 tokens: three of a verification past NSEL, one below NSEL (dense), one not live
    at a larger position, one of another row past NSEL; counts [4, 4, 0, 0, 3334, 0, 0, 0]. The _negcontrol case expects word 4
    to stay 0 (it must fail)."""
    geo = gen_qsa.Geo(cfg)
    toks = [(0, 2400, 1), (0, 2401, 1), (0, 2402, 1), (1, 1000, 1), (2, 5000, 0), (1, 3333, 1)]
    assert geo.NSEL <= 2400 and geo.NSEL > 1000
    t = len(toks)
    info = np.array([[r, p, lv, 0] for r, p, lv in toks], np.int32)
    np.save(os.path.join(out, "pspan_info" + ks + ".npy"), info)
    sig = f"[index](index, tensor<{t}x4xi32>, tensor<{t}x4xi32>, tensor<{3 * t}xi32>, tensor<8xi32>, tensor<{t}xi32>)"

    def one(name, neg):
        np.save(os.path.join(out, f"pspan_want{int(neg)}{ks}.npy"), np.array([4, 4, 0, 0, 0 if neg else 3334, 0, 0, 0], np.int32))
        return f"""check.case public @{name} {{
  %t = check.literal value({t}) : index
  %info = check.file.read.npy path("pspan_info{ks}.npy") : tensor<{t}x4xi32>
  %qinfo = check.generate.fill value(0) : tensor<{t}x4xi32>
  %lists = check.generate.fill value(0) : tensor<{3 * t}xi32>
  %counts = check.generate.fill value(0) : tensor<8xi32>
  %tiles = check.generate.fill value(0) : tensor<{t}xi32>
  kernel.launch @qsa_plan[%t](%t, %info, %qinfo, %lists, %counts, %tiles) : {sig}
  %want = check.file.read.npy path("pspan_want{int(neg)}{ks}.npy") : tensor<8xi32>
  check.expect.equal actual(%counts) expected(%want) : tensor<8xi32>
  check.return
}}
"""
    return [one("qsa_chunk_span", False), one("qsa_chunk_span_negcontrol", True)]


def plan_fill_case(cfg, out, ks, lib=""):
    """qsa_plan's tiles buffer: [count, the listed tiles' first tokens..., then token 0 through entry ntile + 1]. qsa_attend_tiles
    reads its tile's entry (and that token's info) before its listed check, and packed (qsa.attend.pack P < 16: tokens / P
    workgroups, tile = workgroup / (16 / P)) a pass of 16 k + r tokens, r >= P, reaches tile k = ntile, so entries 1 .. ntile + 1 must
    hold a valid token (0), never what the buffer held before (a stale or never-written index faulted the GPU). A pass of 72 tokens
    (ntile 4, r 8): tile 0 has a dead token, tile 1 a position below NSEL, tile 2 qualifies (16 live tokens of one row at
    consecutive positions past NSEL; its entry 32 is not the fill value), tile 3 a row change, then 8 tokens of a partial tile;
    the buffer starts filled with a poison index. Expected [1, 32, 0, 0, 0, 0, poison...]. Two _negcontrol cases must fail: the
    poison left at entry ntile + 1 (a fill that stops at ntile), and the listed entry 0 instead of 32."""
    geo = gen_qsa.Geo(cfg)
    p0, t = geo.NSEL + 1000, 72
    ntile = t // 16
    m = re.search(r"%cpkh = index\.constant (\d+) : index", ktest_variants.kernel_text(lib, "qsa_attend_tiles") or "")
    pack = int(m.group(1)) if m else 16
    read_max = (t // pack - 1) // (16 // pack) + 1   # the last entry the generated qsa_attend_tiles grid reads
    assert read_max <= ntile + 1, (pack, read_max)
    rows = []
    for k in range(ntile + 1):
        for i in range(16 if k < ntile else t - 16 * ntile):
            r, p, lv = 0, p0 + 16 * k + i, 1
            if k == 0 and i == 5:
                lv = 0
            if k == 1 and i == 0:
                p = geo.NSEL - 8
            if k == 3 and i == 9:
                r = 1
            rows.append([r, p, lv, 0])
    np.save(os.path.join(out, "pfill_info" + ks + ".npy"), np.array(rows, np.int32))
    poison = 0x3FFFFFF0
    sig = f"[index](index, tensor<{t}x4xi32>, tensor<{t}x4xi32>, tensor<{3 * t}xi32>, tensor<8xi32>, tensor<{t}xi32>)"

    def one(name, neg):
        want = np.full(t, poison, np.int32)
        want[:ntile + 2] = [1, 32] + [0] * ntile
        if neg == "last":
            want[ntile + 1] = poison
        if neg == "listed":
            want[1] = 0
        np.save(os.path.join(out, f"pfill_want_{neg or 'ok'}{ks}.npy"), want)
        return f"""check.case public @{name} {{
  %t = check.literal value({t}) : index
  %info = check.file.read.npy path("pfill_info{ks}.npy") : tensor<{t}x4xi32>
  %qinfo = check.generate.fill value(0) : tensor<{t}x4xi32>
  %lists = check.generate.fill value(0) : tensor<{3 * t}xi32>
  %counts = check.generate.fill value(0) : tensor<8xi32>
  %tiles = check.generate.fill value({poison}) : tensor<{t}xi32>
  kernel.launch @qsa_plan[%t](%t, %info, %qinfo, %lists, %counts, %tiles) : {sig}
  %want = check.file.read.npy path("pfill_want_{neg or 'ok'}{ks}.npy") : tensor<{t}xi32>
  check.expect.equal actual(%tiles) expected(%want) : tensor<{t}xi32>
  check.return
}}
"""
    return [one("qsa_plan_fill", None), one("qsa_plan_fill_last_negcontrol", "last"), one("qsa_plan_fill_listed_negcontrol", "listed")]


def kernel_cases(cfg, cases, out, ks="", lib=None):
    """The cases above for the kernels LIB (the package's llm.loom text) has."""
    lib = lib or ""
    if 'export("qsa_index_k")' in lib and "@qsa_cache_group" in lib:
        cases = cases + [compact_case(cfg, out, ks)]
    if 'export("qsa_index_k")' in lib and "@qsa_cache_group" not in lib and "%gstep = index.constant" in lib:   # qsa.decode.gemv_unroll
        cases = cases + [gemv_case(cfg, out, ks)]
    if 'export("qsa_index_k_gl")' in lib and "@qsa_cache_group" not in lib:   # qsa.decode.gemv_lds
        cases = cases + gemv_lds_case(cfg, out, ks)
    if "%tab_kb" in (ktest_variants.kernel_text(lib, "qsa_attend_split") or ""):   # qsa.decode.attend_table
        cases = cases + attend_table_case(cfg, out, ks, lib)
    elif "%kvs = " in (ktest_variants.kernel_text(lib, "qsa_attend_split") or ""):   # qsa.decode.attend_kvonce
        cases = cases + attend_table_case(cfg, out, ks, lib, "qsa_attend_kvonce")
    if 'export("qsa_plan")' in lib and 'export("qsa_attend_tiles")' in lib:   # the tile list qsa_attend_tiles reads past its count
        cases = cases + plan_fill_case(cfg, out, ks, lib)
    if "view.atomic.rmw<maxsi> %pos1_32" in lib:   # qsa.decode.chunk_span
        cases = cases + plan_span_case(cfg, out, ks)
    if 'export("qsa_attend_split_fx")' in lib:   # qsa.decode.fixed_grid
        cases = cases + attend_table_case(cfg, out, ks, lib, "qsa_fixed_grid", fx=True)
    if 'export("qsa_score_sh")' in lib and "@qsa_cache_group" not in lib:   # qsa.decode.score_shared
        cases = cases + score_sh_case(cfg, out, ks, lib)
    if 'export("qsa_score_tiles_split_rdna4")' in lib:
        cases = cases + split_case(cfg, out, ks, lib)
    if 'export("qsa_score_tiles_split")' in lib:   # the gfx11 pair (a gfx11-only program set)
        cases = cases + split_case(cfg, out, ks, lib, "")
    if "%c32 = index.constant 64 : index" in (ktest_variants.kernel_text(lib, "qsa_index_k") or ""):   # qsa.proj.tile64
        cases = cases + proj_case(cfg, out, ks, lib)
    if "kernel.barrier<global>" in (ktest_variants.kernel_text(lib, "qsa_union") or ""):   # qsa.sync.global_barrier
        cases = cases + union_sync_case(cfg, out, ks, lib)
    if "%sub_count" in (ktest_variants.kernel_text(lib, "qsa_attend_tiles") or ""):   # choice qsa.attend.pack < 16
        cases = cases + pack_case(cfg, out, ks, lib)
    return cases


def union_sync_case(cfg, out, ks, lib):
    """qsa_union_sync (choice qsa.sync.global_barrier): the package's qsa_union over 4 tiles of 2 rows (context 8192; one
    persistent workgroup per tile) against the numpy union: per tile the
    ascending blocks its 16 tokens select or end inside (tail), with the token masks, [U, 0, (block, mask) x U]. Its mask row
    is zeroed by plain stores and ORed by atomics in global memory, so the interpreter's race check (rung 2: barrier<workgroup>
    orders LDS only) is the test. QSA_KTEST_NEG=1 adds _negcontrol: the same kernel with kernel.barrier<workgroup> (the default
    build), which must FAIL there (a race on the scratch row); on the GPU it may pass (the race is timing-dependent). Off by
    default so a plain test run passes."""
    geo = gen_qsa.Geo(cfg)
    ku = ktest_variants.listed_copy(lib, "qsa_union")
    if not ku or gen_qsa.PACK != 16 or "%cpk = index.constant" in ku:   # a packed union (the package's, not this process's env)
        return []
    KP, TOPB = geo.KP, geo.TOPB
    rng = np.random.default_rng(21)
    ctx = 8192
    tiles = [(0, 5000), (0, 6001), (1, 7000), (1, 8100)]
    t = 16 * len(tiles)
    info = np.array([[r, p + i, 0, 0] for r, p in tiles for i in range(16)], np.int32)
    tl = np.zeros(t, np.int32)
    tl[0] = len(tiles)
    tl[1:len(tiles) + 1] = 16 * np.arange(len(tiles))
    counts = np.array([t, 0, 0, len(tiles)], np.int32)
    sel = np.zeros((t, TOPB), np.int32)
    for s_, (_, p) in enumerate(tiles):   # tokens 0-7 of a tile share one selection (colliding atomics), 8-15 their own
        shared = np.sort(rng.choice((p + 1) // KP, TOPB, replace=False))
        for i in range(16):
            sel[16 * s_ + i] = shared if i < 8 else np.sort(rng.choice((p + i + 1) // KP, TOPB, replace=False))
    US = gen_qsa.ustride(geo)
    nb_max = ctx // KP + 1
    exp = np.zeros((t // 16, US), np.int32)
    for s_, (_, p0) in enumerate(tiles):
        masks = {}
        for i in range(16):
            for b in sel[16 * s_ + i]:
                masks[int(b)] = masks.get(int(b), 0) | (1 << i)
            if (p0 + i + 1) % KP:
                tb = (p0 + i + 1) // KP
                masks[tb] = masks.get(tb, 0) | (1 << i)
        nbu = min((p0 + 16) // KP + 1, nb_max)
        bl = sorted(b for b in masks if b < nbu)
        exp[s_, 0] = len(bl)
        for u, b in enumerate(bl):
            exp[s_, 2 + 2 * u], exp[s_, 3 + 2 * u] = b, np.int32(np.uint32(masks[b]))
    sv = lambda n, a: np.save(os.path.join(out, "us_" + n + ks + ".npy"), a)
    for n, a in [("info", info), ("tiles", tl), ("counts", counts), ("sel", sel), ("exp", exp.reshape(-1))]:
        sv(n, a)
    f = lambda n: f'path("us_{n}{ks}.npy")'
    nsc = gen_qsa.GSEL * nb_max
    nul = exp.size
    ty = (f"index, index, tensor<4xi32>, tensor<{t}xi32>, tensor<{t}x4xi32>, tensor<{t}x{TOPB}xi32>, tensor<{nsc}xi32>, "
          f"tensor<{nul}xi32>")
    neg = ku.replace("kernel.barrier<global> scope(workgroup)", "kernel.barrier<workgroup> scope(workgroup)")
    neg = neg.replace('export("kt_qsa_union") @kt_qsa_union(', 'export("kt_qsa_union_wg") @kt_qsa_union_wg(', 1)
    negc = os.environ.get("QSA_KTEST_NEG") == "1"
    cases = []
    for nm, k in (("qsa_union_sync", "kt_qsa_union"), ("qsa_union_sync_negcontrol", "kt_qsa_union_wg"))[:2 if negc else 1]:
        cases.append(f"""check.case public @{nm} {{
  %t = check.literal value({t}) : index
  %nt = check.literal value({len(tiles)}) : index
  %ctx = check.literal value({ctx}) : index
  %counts = check.file.read.npy {f("counts")} : tensor<4xi32>
  %tiles = check.file.read.npy {f("tiles")} : tensor<{t}xi32>
  %info = check.file.read.npy {f("info")} : tensor<{t}x4xi32>
  %sel = check.file.read.npy {f("sel")} : tensor<{t}x{TOPB}xi32>
  %scores = check.generate.fill value(-1) : tensor<{nsc}xi32>
  %ul = check.generate.fill value(0) : tensor<{nul}xi32>
  %exp = check.file.read.npy {f("exp")} : tensor<{nul}xi32>
  kernel.launch @{k}[%nt](%t, %ctx, %counts, %tiles, %info, %sel, %scores, %ul) : [index]({ty})
  check.expect.equal actual(%ul) expected(%exp) : tensor<{nul}xi32>
  check.return
}}
""")
    return [ku] + ([neg] if negc else []) + cases


def _ref16(geo):
    """qsa_union_kt + qsa_attend_tiles at 16-token tiles (PACK 16), renamed ref_*."""
    pk = gen_qsa.PACK
    gen_qsa.PACK = 16
    try:
        u, a = gen_qsa.k_union(geo, False), gen_qsa.flash_tiles(geo, "rdna3")
    finally:
        gen_qsa.PACK = pk
    return [u.replace('export("qsa_union_kt") @qsa_union_kt(', 'export("ref_qsa_union_kt") @ref_qsa_union_kt(', 1),
            a.replace('export("qsa_attend_tiles") @qsa_attend_tiles(', 'export("ref_qsa_attend_tiles") @ref_qsa_attend_tiles(', 1)]


def pack_case(cfg, out, ks, lib):
    """qsa_attend_pack: 6 tiles over two rows (context 4096, positions 2400..4095): tile kinds random (16 unrelated
    selections), coherent (one selection), half (the first PACK tokens share one, the rest unrelated), across a block
    boundary of the tail."""
    geo = gen_qsa.Geo(cfg)
    ku = ktest_variants.listed_copy(lib, "qsa_union")
    if not ku:
        return []
    pack = int(re.search(r"%cpk = index.constant (\d+) : index", ku).group(1))
    KP, TOPB, QD, HALF = geo.KP, geo.TOPB, geo.QH * geo.D, geo.POS_BYTES // 2
    rng = np.random.default_rng(14)
    ctx, rows = 4096, 2
    pool = rows * ctx
    pages = rng.permutation(pool // 16).astype(np.int32)
    orig = np.zeros(10 * rows + rows * (ctx // 16), np.int32)
    for r in range(rows):
        at = 10 * rows + r * (ctx // 16)
        orig[10 * r + 8] = 4 * at
        orig[at:at + ctx // 16] = pages[r * (ctx // 16):(r + 1) * (ctx // 16)]
    arena = rng.uniform(-1, 1, 3 * pool * HALF).astype(np.float16)   # layer 0: K plane 0, V plane 1 (plane 2 unread)
    tiles = [(0, 2400, "random"), (0, 2416, "coherent"), (0, 3001, "half"), (1, 3500, "random"), (1, 4000, "half"),
             (1, 4080, "coherent")]
    t = 16 * len(tiles)
    info = np.array([[r, p + i, 0, 0] for r, p, _ in tiles for i in range(16)], np.int32)   # qsa_plan's: sparse tokens not live
    tl = np.zeros(t, np.int32)
    tl[0] = len(tiles)
    tl[1:len(tiles) + 1] = 16 * np.arange(len(tiles))
    counts = np.array([t, 0, 0, len(tiles)], np.int32)
    sel = np.full((t, TOPB), -1, np.int32)

    def pick(pos):
        return np.sort(rng.choice((pos + 1) // KP, TOPB, replace=False)).astype(np.int32)
    for s_, (_, p, kind) in enumerate(tiles):
        shared = pick(p)
        for i in range(16):
            same = kind == "coherent" or (kind == "half" and i < pack)
            sel[16 * s_ + i] = shared if same else pick(p + i)
    q = (rng.uniform(-1, 1, (t, QD)) * 4).astype(np.float32)
    gate = rng.standard_normal((t, QD)).astype(np.float32)
    sv = lambda n, a: np.save(os.path.join(out, "pk_" + n + ks + ".npy"), a)
    for n, a in [("orig", orig), ("arena", arena), ("info", info), ("tiles", tl), ("counts", counts), ("sel", sel), ("q", q),
                 ("gate", gate)]:
        sv(n, a)
    f = lambda n: f'path("pk_{n}{ks}.npy")'
    pk = gen_qsa.PACK
    gen_qsa.PACK = 16
    us16 = gen_qsa.ustride(geo)
    gen_qsa.PACK = pack
    usp = gen_qsa.ustride(geo)
    gen_qsa.PACK = pk
    nsc = gen_qsa.GSEL * (ctx // KP + 1)
    ty = lambda n: (f"index, index, tensor<4xi32>, tensor<{t}xi32>, tensor<{t}x4xi32>, tensor<{t}x{TOPB}xi32>, tensor<{nsc}xi32>, "
                    f"tensor<{n}xi32>")
    ta = lambda n: (f"index, index, i32, index, index, tensor<{t}x{QD}xf32>, tensor<{t}x{QD}xf32>, tensor<{t}x4xi32>, tensor<{t}xi32>, "
                    f"tensor<{n}xi32>, tensor<{orig.size}xi32>, tensor<{arena.size}xf16>, tensor<{t}x{QD}xf32>")
    n16, npk = t // 16 * us16, t // pack * usp
    case = f"""check.case public @qsa_attend_pack {{
  %t = check.literal value({t}) : index
  %nt = check.literal value({len(tiles)}) : index
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %layer = check.literal value(0) : index
  %sliding = check.literal value(0) : i32
  %counts = check.file.read.npy {f("counts")} : tensor<4xi32>
  %tiles = check.file.read.npy {f("tiles")} : tensor<{t}xi32>
  %info = check.file.read.npy {f("info")} : tensor<{t}x4xi32>
  %sel = check.file.read.npy {f("sel")} : tensor<{t}x{TOPB}xi32>
  %q = check.file.read.npy {f("q")} : tensor<{t}x{QD}xf32>
  %gate = check.file.read.npy {f("gate")} : tensor<{t}x{QD}xf32>
  %orig = check.file.read.npy {f("orig")} : tensor<{orig.size}xi32>
  %arena = check.file.read.npy {f("arena")} : tensor<{arena.size}xf16>
  %scores = check.generate.fill value(0) : tensor<{nsc}xi32>
  %scores16 = check.generate.fill value(0) : tensor<{nsc}xi32>
  %ul = check.generate.fill value(0) : tensor<{npk}xi32>
  %ul16 = check.generate.fill value(0) : tensor<{n16}xi32>
  %o = check.generate.fill value(0.0) : tensor<{t}x{QD}xf32>
  %o16 = check.generate.fill value(0.0) : tensor<{t}x{QD}xf32>
  kernel.launch @ref_qsa_union_kt[%nt](%t, %ctx, %counts, %tiles, %info, %sel, %scores16, %ul16) : [index]({ty(n16)})
  kernel.launch @ref_qsa_attend_tiles[%t](%t, %layer, %sliding, %ctx, %pool, %q, %gate, %info, %tiles, %ul16, %orig, %arena, %o16) : [index]({ta(n16)})
  kernel.launch @kt_qsa_union[%nt](%t, %ctx, %counts, %tiles, %info, %sel, %scores, %ul) : [index]({ty(npk)})
  kernel.launch @qsa_attend_tiles[%t](%t, %layer, %sliding, %ctx, %pool, %q, %gate, %info, %tiles, %ul, %orig, %arena, %o) : [index]({ta(npk)})
  check.expect.close actual(%o) expected(%o16) atol(5.0e-5) rtol(2.0e-3) nan(different) : tensor<{t}x{QD}xf32>
  check.return
}}
"""
    return [ku, *_ref16(geo), case]


def proj_case(cfg, out, ks, lib):
    """qsa_proj_tile64 (see the module doc); skipped with the compact cache (qsa.cache.compact: another qsa_index_k ABI)."""
    geo = gen_qsa.Geo(cfg)
    if "@qsa_cache_group" in lib:
        return []
    kq = ktest_variants.listed_copy(lib, "qsa_index_q")
    p64 = gen_qsa.PROJ64
    gen_qsa.PROJ64 = False
    try:
        rk, rq = gen_qsa.k_proj(geo, "k", True), gen_qsa.k_proj(geo, "q", False)
    finally:
        gen_qsa.PROJ64 = p64
    rk = rk.replace('export("qsa_index_k") @qsa_index_k(', 'export("ref_qsa_index_k") @ref_qsa_index_k(', 1)
    rq = rq.replace('export("qsa_index_q_kt") @qsa_index_q_kt(', 'export("ref_qsa_index_q_kt") @ref_qsa_index_q_kt(', 1)
    H, ID, NQ = geo.H, geo.ID, geo.IH * geo.ID
    rng = np.random.default_rng(15)
    ctx, rows = 4096, 2
    pool = rows * ctx
    pages = rng.permutation(pool // 16).astype(np.int32)
    orig = np.zeros(10 * rows + rows * (ctx // 16), np.int32)
    for r in range(rows):
        at = 10 * rows + r * (ctx // 16)
        orig[10 * r + 8] = 4 * at
        orig[at:at + ctx // 16] = pages[r * (ctx // 16):(r + 1) * (ctx // 16)]
    nbytes = 3 * pool * geo.POS_BYTES   # planes 0, 1 (KV, unread) and indexer plane 2 (both QSA halves)
    sv = lambda n, a: np.save(os.path.join(out, "pj_" + n + ks + ".npy"), a)
    bf = lambda a: (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.int8).reshape(-1)
    sv("wk", bf(rng.standard_normal((ID, H)))); sv("wq", bf(rng.standard_normal((NQ, H))))
    sv("orig", orig)
    body = []
    for j, (t, nq) in enumerate(((2207, 1357), (5, 5))):
        rr = [i * rows // t for i in range(t)]
        info = np.array([[r, 37 + 500 * j + i - rr.index(r), 1, 0] for i, r in enumerate(rr)], np.int32)   # positions < ctx
        if t > 8:
            info[t // 3, 2] = 0
        lst = np.full((3, t), -1, np.int32)
        lst[0, :nq] = rng.permutation(t)[:nq]
        sv(f"x{j}", rng.standard_normal((t, H)).astype(np.float32)); sv(f"info{j}", info); sv(f"lists{j}", lst)
        sv(f"counts{j}", np.array([nq, 0, 0, 0], np.int32))
        decl, args, types = _thw_args(geo, t, f"p{j}")
        decl = decl.replace('"qk_meta.npy"', f'"pj_meta{ks}.npy"')
        f = lambda n: f'path("pj_{n}{j}{ks}.npy")'
        kt = (f"index, index, index, index, index, tensor<{t}x{H}xf32>, tensor<{ID * H * 2}xi8>, tensor<{t}x4xi32>, "
              f"tensor<{orig.size}xi32>, tensor<{nbytes // 2}xf16>{types}")
        qt = f"index, tensor<4xi32>, tensor<3x{t}xi32>, tensor<{t}x{H}xf32>, tensor<{NQ * H * 2}xi8>, tensor<{t}x{NQ}xf32>"
        body.append(f"""  %t{j} = check.literal value({t}) : index
  %n{j} = check.literal value({nq}) : index
  %x{j} = check.file.read.npy {f("x")} : tensor<{t}x{H}xf32>
  %info{j} = check.file.read.npy {f("info")} : tensor<{t}x4xi32>
  %lists{j} = check.file.read.npy {f("lists")} : tensor<3x{t}xi32>
  %counts{j} = check.file.read.npy {f("counts")} : tensor<4xi32>
  %q{j} = check.generate.fill value(0.0) : tensor<{t}x{NQ}xf32>
  %q16_{j} = check.generate.fill value(0.0) : tensor<{t}x{NQ}xf32>
{decl}  kernel.launch @ref_qsa_index_k[%t{j}](%t{j}, %ctx, %pool, %ip, %ih, %x{j}, %wk, %info{j}, %orig, %a32{args}) : [index]({kt})
  kernel.launch @qsa_index_k[%t{j}](%t{j}, %ctx, %pool, %ip, %ih, %x{j}, %wk, %info{j}, %orig, %a64{args}) : [index]({kt})
  kernel.launch @ref_qsa_index_q_kt[%n{j}](%t{j}, %counts{j}, %lists{j}, %x{j}, %wq, %q16_{j}) : [index]({qt})
  kernel.launch @kt_qsa_index_q[%n{j}](%t{j}, %counts{j}, %lists{j}, %x{j}, %wq, %q{j}) : [index]({qt})
  check.expect.equal actual(%q{j}) expected(%q16_{j}) : tensor<{t}x{NQ}xf32>
""")
    if geo.MROPE:
        sv("meta", np.array([1] + [0] * 15, np.int32))
    case = f"""check.case public @qsa_proj_tile64 {{
  %ctx = check.literal value({ctx}) : index
  %pool = check.literal value({pool}) : index
  %ip = check.literal value(2) : index
  %ih = check.literal value(1) : index
  %wk = check.file.read.npy path("pj_wk{ks}.npy") : tensor<{ID * H * 2}xi8>
  %wq = check.file.read.npy path("pj_wq{ks}.npy") : tensor<{NQ * H * 2}xi8>
  %orig = check.file.read.npy path("pj_orig{ks}.npy") : tensor<{orig.size}xi32>
  %a32 = check.generate.fill value(0.0) : tensor<{nbytes // 2}xf16>
  %a64 = check.generate.fill value(0.0) : tensor<{nbytes // 2}xf16>
{"".join(body)}  check.expect.equal actual(%a64) expected(%a32) : tensor<{nbytes // 2}xf16>
  check.return
}}
"""
    return [kq, rk, rq, case]
