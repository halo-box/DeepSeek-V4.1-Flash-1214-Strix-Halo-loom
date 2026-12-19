"""Exact fused decode hyper-connection mixer (choice decode.hc.fused = 2, HC_DECODE_FUSED=2): the five launches of a decode-shaped
trunk mixer (g_hc_pp[_post]_q8_x16, the Q8_0 down matvec, g_hc_act_q8, the Q8_0 up matvec, g_hc_mix_q8) as ONE launch that is
bit-identical to them. Same launch structure as gen_hc_fused.py (HC_DECODE_FUSED=1: NWG = rank / 4 resident workgroups of 256
lanes, two split grid barriers, the next phase's weights loaded into registers while the grid arrives), but every output
element is computed with the source kernels' arithmetic in their order:

  phase A  every workgroup loads its 4 down rows' Q8_0 blocks (row 4w + j, lane = block, as the down matvec's lanes do);
           workgroups w < 4 t run g_hc_pp[_post]_q8_x16's body (its text, inlined; virtual workgroup w = token * HC + stream):
           combine, per-stream rmsnorm, hn (f32 + int8 rows), inject partials.
  barrier 1 (arrive drains the down loads: the release fence waits for every outstanding load)
  phase B  the down matvec's body (its text, inlined) for rows 4w .. 4w + 3, the block loads replaced by the registers of
           phase A; hdr [t, rank] f32 to global memory.
  barrier 1 arrive, then the lane's 4 up blocks (rows j H + 32 w + lane / 8, block lane % 8), then the wait
  phase C  g_hc_act_q8's arithmetic on all of hdr (every workgroup, into LDS: codes + (f16 d, code sum) per 32), the up rows of
           the workgroup's 32 features x 4 streams with every lane busy (per token 8 dot4 steps from 0, sitofp,
           (scale * act scale) * dot, the xor 4 / 2 / 1 tree over the 8 blocks, (0 + sum) + 0: the same bits as the one-wave
           g_mv_q8_0_k256 kernels, whose xor 16 / 8 partners are zero lanes), the gate rows into LDS, then g_hc_mix_q8's
           arithmetic for the 32 features (h f32 + its int8 group).
The scratch the chain writes and nobody else reads (hd, its int8 rows, hm) is not written.

Kernel tests (make_kernel_tests.py 7c) compare every output with check.expect.bitwise against the chain on a real mixer.
"""
import re

import gen_hc
import gen_hc_fused as F

WG = 256
TMAX = 4
Q8B = 34


def geo_ok(geo):
    return F.geo_ok(geo) and int(geo["rank"]) == 256


def names():
    return ["g_hc_fd_zero", "g_hc_fx_q8_post_x16", "g_hc_fx_q8_pp_x16"]


def _split(text):
    """kernel text -> ([(param, type)], body without the trailing kernel.return)."""
    i = text.index("} launch(")
    j = text.index(") {\n", i)
    params = [tuple(p.strip().split(": ")) for p in text[i + len("} launch("):j].split(",")]
    body = text[j + 4:]
    k = body.rindex("  kernel.return\n")
    body = body[:k]
    assert "kernel.return" not in body
    return params, body


def _inline(text, pfx, binds, ids):
    """The launch body of `text` with every SSA name prefixed (pfx), the launch parameters bound (binds: param -> SSA name of
    this kernel), hardware ids replaced (ids: op text -> SSA expression), LDS allocations kept (renamed)."""
    params, body = _split(text)
    for p, _ in params:
        assert p[1:] in binds, (p, sorted(binds))
    def sub(m):
        n = m.group(1)
        return binds[n] if n in binds else f"%{pfx}{n}"
    body = re.sub(r"%([A-Za-z_][A-Za-z0-9_]*)", sub, body)
    for op, val in ids.items():   # after the renaming: the replacements name this kernel's values
        assert op in body, op
        body = body.replace(op, val)
    return body


def _ind(body, n):
    return "".join((" " * n + ln) if ln.strip() else ln for ln in body.splitlines(True))


def _down_prefetch(R, K):
    """Lane = block (the down matvec's g = workitem: one 34-B block per lane per row), rows 4 w + j."""
    rb = K // 32 * Q8B
    t = f"  %X_rb = index.constant {rb} : offset\n  %X_bb = index.constant {Q8B} : offset\n  %X_ba = index.scale %lane, %X_bb : index, offset -> offset\n"
    for j in range(4):
        t += (f"  %X_r{j}a = index.mul %wg, %c4x : index\n  %X_r{j} = index.add %X_r{j}a, %c{j}x : index\n"
              f"  %X_ro{j} = index.scale %X_r{j}, %X_rb : index, offset -> offset\n  %X_o{j} = index.add %X_ro{j}, %X_ba : offset\n"
              f"  %X_q{j}, %X_s{j} = func.call @g_q8_0_icodes(%wd, %X_o{j}, %c0x) : (buffer, offset, index) -> (vector<32xi8>, f32)\n")
    return t


def _down_phase(src, R, neg=False, merge=False, heads=False):
    """Four copies of the down matvec body (rows 4 w + j); its in-loop block load is replaced by the phase-A registers.
    neg (kernel-test negative control only): the 8 wave partials of each row are summed in reverse order (a reordering bug).
    merge: the four copies' partial sums first, ONE workgroup barrier, then the four wave sums (each copy keeps its own LDS).
    heads: return (heads, rest): every copy's statements before its partial-sum LDS (its activation loads) separately, so they
    can be issued before other loads are queued."""
    t, posts, hd = "", "", ""
    for j in range(4):
        b = _inline(src, f"D{j}_", {"n_arg": "%X_n", "tokens_arg": "%tokens_arg", "accumulate": "%X_acc", "x": "%hq", "w": "%wd", "y": "%hdr"},
                    {"kernel.workgroup.id<y> : index": f"index.add %X_r{j}, %c0x : index",
                     "kernel.workgroup.id<x> : index": "index.add %c0x, %c0x : index"})
        call = re.search(r"      (%\S+), (%\S+) = func\.call @g_q8_0_icodes\([^\n]*\n", b)
        assert call and b.count("func.call @g_q8_0_icodes") == 1, "gen_hc_exact: one block load per row in the down body"
        v, a = call.group(1), call.group(2)
        b = b.replace(call.group(0), "")
        b = b.replace(f"scf.yield {v}, {a} : vector<32xi8>, f32", f"scf.yield %X_q{j}, %X_s{j} : vector<32xi8>, f32", 1)
        if neg:
            ww = re.search(rf"(%D{j}_bw) = index\.assume (%D{j}_ww) \[range\((%D{j}_ww), 0, 7\)\] : index\n", b)
            assert ww, "gen_hc_exact: the down body's wave-sum loop"
            b = b.replace(ww.group(0), f"%D{j}_wwr = index.sub %c7x, {ww.group(2)} : index\n"
                          f"        {ww.group(1)} = index.assume %D{j}_wwr [range(%D{j}_wwr, 0, 7)] : index\n")
        if heads:
            k = b.index(f"  %D{j}_part_bytes = ")
            h, b = b[:k], b[k:]
            if j:   # the activation loads are copy 0's (same tokens, same lane block): drop copy j's, read copy 0's values
                blk = re.findall(rf"  %D{j}_q(\d+), %D{j}_da\1, %D{j}_xs\1 = scf\.if [^\n]*\n(?:    [^\n]*\n)*  \}} else \{{\n(?:    [^\n]*\n)*  \}}\n", h)
                for m in re.finditer(rf"  %D{j}_q(\d+), %D{j}_da\1, %D{j}_xs\1 = scf\.if [^\n]*\n(?:    [^\n]*\n)*  \}} else \{{\n(?:    [^\n]*\n)*  \}}\n", h):
                    h = h.replace(m.group(0), "")
                assert len(blk) == 4, (j, len(blk))
                for tk in range(4):
                    for v in ("q", "da", "xs"):
                        b = re.sub(rf"%D{j}_{v}{tk}\b", f"%D0_{v}{tk}", b)
                        assert not re.search(rf"%D{j}_{v}{tk}\b", h)
            hd += h
        if merge:
            bar = "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
            assert b.count(bar) == 1, "gen_hc_exact: one workgroup barrier in the down body"
            b, post = b.split(bar)
            posts += post
        t += f"  // ---- down rows 4 w + {j} (the down matvec's body)\n" + b
    if merge:
        t += "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n" + posts
    pre = "  %X_n = index.constant " + str(R) + " : index\n  %X_acc = scalar.constant 0 : i32\n"
    if heads:
        return pre + hd, t
    return pre + t


def _up_prefetch(H, R):
    """Lane l: row j H + 32 w + l / 8 of stream j (j < 4), block l % 8."""
    t = ("  %U_rl = index.div %lane, %c8x : index\n  %U_g = index.rem %lane, %c8x : index\n"
         f"  %U_rbytes = index.constant {R // 32 * Q8B} : offset\n  %U_bbytes = index.constant {Q8B} : offset\n"
         "  %U_ba = index.scale %U_g, %U_bbytes : index, offset -> offset\n  %U_wf = index.mul %wg, %c32x : index\n"
         "  %U_rw = index.add %U_wf, %U_rl : index\n")
    for j in range(4):
        t += (f"  %U_sb{j} = index.constant {j * H} : index\n  %U_row{j} = index.add %U_rw, %U_sb{j} : index\n"
              f"  %U_ro{j} = index.scale %U_row{j}, %U_rbytes : index, offset -> offset\n  %U_o{j} = index.add %U_ro{j}, %U_ba : offset\n"
              f"  %U_wq{j}, %U_sc{j} = func.call @g_q8_0_icodes(%wu, %U_o{j}, %c0x) : (buffer, offset, index) -> (vector<32xi8>, f32)\n")
    return t


def _act_phase(H, HC, R):
    """g_hc_act_q8's arithmetic for every token (lane = 64 token + c, columns 4c .. 4c + 3) into LDS %A_l: [t][R/32][8] i32 codes,
    then [t][R/32][2] f32 (f16-rounded d, code sum) at byte t * R, the layout the up matvecs read."""
    G = R // 32
    t = (f"  %A_lb = index.constant {TMAX * R + TMAX * G * 8} : offset\n  %A_l = buffer.alloca<workgroup> align(16) %A_lb : buffer\n"
         f"  %q8_codes = buffer.view %A_l[%zero] : buffer -> view<[%tokens]x{G}x8xi32>\n"
         f"  %q8_mb = index.constant {R} : offset\n  %q8_moff = index.scale %tokens, %q8_mb : index, offset -> offset\n"
         f"  %q8_meta = buffer.view %A_l[%q8_moff] : buffer -> view<[%tokens]x{G}x2xf32>\n"
         f"  %A_dr = buffer.view %hdr[%zero] : buffer -> view<[%tokens]x{R}xf32>\n"
         f"  %A_scale = vector.splatf {1.0 / HC!r} : vector<4xf32>\n"
         "  %A_tk = index.div %lane, %c64x : index\n  %A_c = index.rem %lane, %c64x : index\n"
         "  %A_live = index.cmp ult, %A_tk, %tokens : index\n"
         "  scf.if %A_live {\n"
         "    %token = index.assume %A_tk [lt(%A_tk, %tokens)] : index\n"
         "    %A_cc0 = index.mul %A_c, %c4x : index\n"
         f"    %cc = index.assume %A_cc0 [range(%A_cc0, 0, {R - 4}), multiple_of(%A_cc0, 4)] : index\n"
         f"    %v = vector.load %A_dr[%token, %cc] : view<[%tokens]x{R}xf32> -> vector<4xf32>\n"
         "    %g = vector.mulf %v, %A_scale : vector<4xf32>\n"
         "    %sg = vector.logisticf<afn> %g : vector<4xf32>\n"
         "    %o = vector.mulf %g, %sg : vector<4xf32>\n")
    assert R == 64 * 4, "gen_hc_exact: one act pass (rank 256)"
    t += gen_hc._q8_lines("q8a", "%o", "%cc", R, "    ")
    return t + "  }\n  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"


def _up_phase(H, R):
    """Every lane: 4 rows (stream j) x 1 block; per token the up matvec's arithmetic; gate[t][32 j + lane / 8] into LDS."""
    G = R // 32
    t = (f"  %U_xq = buffer.view %A_l[%zero] : buffer -> view<[%tokens]x{G}x8xi32>\n"
         f"  %U_xm = buffer.view %A_l[%q8_moff] : buffer -> view<[%tokens]x{G}x2xf32>\n"
         "  %U_zf = scalar.constant 0.0 : f32\n  %U_z1 = vector.splati 0 : vector<1xi32>\n  %U_z32 = vector.splati 0 : vector<32xi8>\n"
         "  %U_w32 = scalar.constant 32 : i32\n  %U_d4 = scalar.constant 4 : i32\n  %U_d2 = scalar.constant 2 : i32\n"
         "  %U_d1 = scalar.constant 1 : i32\n  %U_g0 = index.cmp eq, %U_g, %c0x : index\n"
         f"  %U_glb = index.constant {TMAX * 128 * 4} : offset\n  %U_gl = buffer.alloca<workgroup> align(16) %U_glb : buffer\n"
         f"  %U_gv = buffer.view %U_gl[%zero] : buffer -> view<{TMAX}x128xf32>\n"
         f"  %U_gb = index.assume %U_g [range(%U_g, 0, {G - 1})] : index\n")
    for tk in range(TMAX):
        t += (f"  %U_tc{tk} = index.constant {tk} : index\n  %U_live{tk} = index.cmp ult, %U_tc{tk}, %tokens : index\n"
              f"  %U_q{tk}, %U_da{tk} = scf.if %U_live{tk} -> (vector<32xi8>, f32) {{\n"
              f"    %U_tk{tk} = index.assume %U_tc{tk} [lt(%U_tc{tk}, %tokens)] : index\n"
              f"    %U_cw{tk} = vector.load %U_xq[%U_tk{tk}, %U_gb, %c0x] : view<[%tokens]x{G}x8xi32> -> vector<8xi32>\n"
              f"    %U_cb{tk} = vector.bitcast %U_cw{tk} : vector<8xi32> to vector<32xi8>\n"
              f"    %U_mt{tk} = vector.load %U_xm[%U_tk{tk}, %U_gb, %c0x] : view<[%tokens]x{G}x2xf32> -> vector<2xf32>\n"
              f"    %U_m{tk} = vector.extract %U_mt{tk}[0] : vector<2xf32> -> f32\n"
              f"    scf.yield %U_cb{tk}, %U_m{tk} : vector<32xi8>, f32\n  }} else {{\n    scf.yield %U_z32, %U_zf : vector<32xi8>, f32\n  }}\n"
              f"  %U_st{tk} = scalar.andi %U_g0, %U_live{tk} : i1\n")
    for j in range(4):
        t += "".join(f"  %U_wk{j}_{c} = vector.slice %U_wq{j}[{4 * c}] : vector<32xi8> -> vector<4xi8>\n" for c in range(8))
        t += (f"  %U_qo{j} = index.constant {32 * j} : index\n  %U_qr{j} = index.add %U_rl, %U_qo{j} : index\n"
              f"  %U_qi{j} = index.assume %U_qr{j} [range(%U_qr{j}, 0, 127)] : index\n")
        for tk in range(TMAX):
            x = f"{j}_{tk}"
            prev = "%U_z1"
            for c in range(8):
                t += (f"  %U_qk{x}_{c} = vector.slice %U_q{tk}[{4 * c}] : vector<32xi8> -> vector<4xi8>\n"
                      f"  %U_ac{x}_{c} = vector.dot4i<s8s8> %U_wk{j}_{c}, %U_qk{x}_{c}, {prev} : vector<4xi8>, vector<4xi8>, vector<1xi32>\n")
                prev = f"%U_ac{x}_{c}"
            t += (f"  %U_ie{x} = vector.extract {prev}[0] : vector<1xi32> -> i32\n  %U_df{x} = scalar.sitofp %U_ie{x} : i32 to f32\n"
                  f"  %U_wd{x} = scalar.mulf %U_sc{j}, %U_da{tk} : f32\n  %U_pa{x} = scalar.mulf %U_wd{x}, %U_df{x} : f32\n")
            v = f"%U_pa{x}"
            for d in (4, 2, 1):
                t += (f"  %U_r{x}_{d}, %U_u{x}_{d} = kernel.subgroup.shuffle<xor> {v}, %U_d{d}, %U_w32 : f32, i32, i32\n"
                      f"  %U_s{x}_{d} = scalar.addf {v}, %U_r{x}_{d} : f32\n")
                v = f"%U_s{x}_{d}"
            t += (f"  %U_t{x} = scalar.addf %U_zf, {v} : f32\n  %U_v{x} = scalar.addf %U_t{x}, %U_zf : f32\n"
                  f"  scf.if %U_st{tk} {{\n    view.store %U_v{x}, %U_gv[%U_tc{tk}, %U_qi{j}] : f32, view<{TMAX}x128xf32>\n  }}\n")
    return t + "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"


def _mix_prefetch(H, HC, W):
    """The mix lanes' hn vectors (4 streams), loaded into registers right after barrier 1 (pp wrote hn before it), so the
    mix after barrier 2 makes no global round trip for them."""
    t = ("  %M_tk = index.div %lane, %c8x : index\n  %M_k = index.rem %lane, %c8x : index\n"
         "  %M_in = index.cmp ult, %lane, %c32x : index\n  %M_tl = index.cmp ult, %M_tk, %tokens : index\n"
         "  %M_live = scalar.andi %M_in, %M_tl : i1\n  %MP_z4 = vector.splatf 0.0 : vector<4xf32>\n"
         f"  %MP_hn = buffer.view %hn[%zero] : buffer -> view<[%tokens]x{W}xf32>\n"
         + "  " + ", ".join(f"%MPh{s}" for s in range(HC)) + " = scf.if %M_live -> (" + ", ".join(["vector<4xf32>"] * HC) + ") {\n"
         "    %MP_token = index.assume %M_tk [lt(%M_tk, %tokens)] : index\n"
         "    %MP_k4 = index.mul %M_k, %c4x : index\n    %MP_f0 = index.mul %wg, %c32x : index\n    %MP_f = index.add %MP_f0, %MP_k4 : index\n"
         f"    %MP_cc = index.assume %MP_f [range(%MP_f, 0, {H - 4}), multiple_of(%MP_f, 4)] : index\n")
    for s in range(HC):
        t += (f"    %MP_off{s} = index.constant {s * H} : index\n    %MP_cs{s}_raw = index.add %MP_cc, %MP_off{s} : index\n"
              f"    %MP_cs{s} = index.assume %MP_cs{s}_raw [range(%MP_cs{s}_raw, {s * H}, {s * H + H - 4}), multiple_of(%MP_cs{s}_raw, 4)] : index\n"
              f"    %MP_hv{s} = vector.load %MP_hn[%MP_token, %MP_cs{s}] : view<[%tokens]x{W}xf32> -> vector<4xf32>\n")
    t += ("    scf.yield " + ", ".join(f"%MP_hv{s}" for s in range(HC)) + " : " + ", ".join(["vector<4xf32>"] * HC) + "\n  } else {\n"
          "    scf.yield " + ", ".join(["%MP_z4"] * HC) + " : " + ", ".join(["vector<4xf32>"] * HC) + "\n  }\n")
    return t


def _mix_phase_pre(H, HC, W):
    """_mix_phase with hn from _mix_prefetch's registers."""
    t = _mix_phase(H, HC, W)
    head = ("  %M_tk = index.div %lane, %c8x : index\n  %M_k = index.rem %lane, %c8x : index\n"
            "  %M_in = index.cmp ult, %lane, %c32x : index\n  %M_tl = index.cmp ult, %M_tk, %tokens : index\n"
            "  %M_live = scalar.andi %M_in, %M_tl : i1\n")
    assert t.startswith(head)
    t = t[len(head):]
    for s in range(HC):
        ld = re.search(rf"    %hv{s} = vector\.load %m_hn\[[^\n]*\n", t)
        assert ld, s
        t = t.replace(ld.group(0), "").replace(f"%hv{s}", f"%MPh{s}")
    return t


def _mix_phase(H, HC, W):
    """g_hc_mix_q8's arithmetic for features 32 w .. 32 w + 31 (lane = 8 token + k: features 32 w + 4 k .. + 3): gate from LDS,
    hn from global memory; h f32 and its int8 group (the chain's _q8_lines on the same lanes-per-group layout)."""
    G = H // 32
    t = ("  %M_tk = index.div %lane, %c8x : index\n  %M_k = index.rem %lane, %c8x : index\n"
         "  %M_in = index.cmp ult, %lane, %c32x : index\n  %M_tl = index.cmp ult, %M_tk, %tokens : index\n"
         "  %M_live = scalar.andi %M_in, %M_tl : i1\n"
         f"  %m_hn = buffer.view %hn[%zero] : buffer -> view<[%tokens]x{W}xf32>\n"
         f"  %m_h = buffer.view %h[%zero] : buffer -> view<[%tokens]x{H}xf32>\n"
         f"  %q8h_mb = index.constant {H} : offset\n  %q8h_moff = index.scale %tokens, %q8h_mb : index, offset -> offset\n"
         f"  %q8h_codes = buffer.view %hq16[%zero] : buffer -> view<[%tokens]x{G}x8xi32>\n"
         f"  %q8h_meta = buffer.view %hq16[%q8h_moff] : buffer -> view<[%tokens]x{G}x2xf32>\n"
         f"  %M_scale = vector.splatf {1.0 / HC!r} : vector<4xf32>\n  %M_zero4 = vector.splatf 0.0 : vector<4xf32>\n"
         "  scf.if %M_live {\n"
         "    %token = index.assume %M_tk [lt(%M_tk, %tokens)] : index\n"
         "    %M_mt = index.assume %M_tk [range(%M_tk, 0, 3)] : index\n"
         "    %M_k4 = index.mul %M_k, %c4x : index\n    %M_f0 = index.mul %wg, %c32x : index\n    %M_f = index.add %M_f0, %M_k4 : index\n"
         f"    %cc = index.assume %M_f [range(%M_f, 0, {H - 4}), multiple_of(%M_f, 4)] : index\n")
    acc = "%M_zero4"
    for s in range(HC):
        t += (f"    %M_go{s} = index.constant {32 * s} : index\n    %M_gi{s}_r = index.add %M_k4, %M_go{s} : index\n"
              f"    %M_gi{s} = index.assume %M_gi{s}_r [range(%M_gi{s}_r, 0, 124), multiple_of(%M_gi{s}_r, 4)] : index\n"
              f"    %mv{s} = vector.load %U_gv[%M_mt, %M_gi{s}] : view<{TMAX}x128xf32> -> vector<4xf32>\n"
              f"    %off{s} = index.constant {s * H} : index\n    %cs{s}_raw = index.add %cc, %off{s} : index\n"
              f"    %cs{s} = index.assume %cs{s}_raw [range(%cs{s}_raw, {s * H}, {s * H + H - 4}), multiple_of(%cs{s}_raw, 4)] : index\n"
              f"    %hv{s} = vector.load %m_hn[%token, %cs{s}] : view<[%tokens]x{W}xf32> -> vector<4xf32>\n"
              f"    %sg{s} = vector.logisticf<afn> %mv{s} : vector<4xf32>\n"
              f"    %p{s} = vector.mulf %sg{s}, %hv{s} : vector<4xf32>\n"
              f"    %acc{s} = vector.addf {acc}, %p{s} : vector<4xf32>\n")
        acc = f"%acc{s}"
    t += (f"    %o = vector.mulf {acc}, %M_scale : vector<4xf32>\n"
          f"    vector.store %o, %m_h[%token, %cc] : vector<4xf32>, view<[%tokens]x{H}xf32>\n")
    q = gen_hc._q8_lines("q8m", "%o", "%cc", H, "    ").replace("%q8_codes", "%q8h_codes").replace("%q8_meta", "%q8h_meta")
    return re.sub(r"%(token|cc|o)\b", r"%m\1", t + q) + "  }\n"


def _arrive(k, slot, nwg, fence=True):
    """Split grid barrier, first half, on counter %sync[slot] with nwg arrivals per generation (lane 0 keeps the target).
    fence=False: a workgroup that published nothing adds itself without the release fence (which would wait for its
    outstanding weight loads)."""
    t = ("  buffer.fence scope(device) ordering(release)\n" if fence else "") + "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n"
    order = "acq_rel" if fence else "relaxed"
    return t + (f"  %gb{k}_l0 = index.cmp eq, %lane, %c0 : index\n"
                f"  %gtgt{k} = scf.if %gb{k}_l0 -> (i32) {{\n"
                f"    %sync_v{k} = buffer.view %sync[%zero] : buffer -> view<64xi32>\n    %gone{k} = scalar.constant 1 : i32\n"
                f"    %gold{k} = view.atomic.rmw<addi> %gone{k}, %sync_v{k}[{slot}] {{ordering = {order}, scope = device}} : i32, view<64xi32> -> i32\n"
                f"    %gnwg{k} = scalar.constant {nwg} : i32\n    %gq{k} = scalar.divsi %gold{k}, %gnwg{k} : i32\n"
                f"    %gq1{k} = scalar.addi %gq{k}, %gone{k} : i32\n    %gt{k} = scalar.muli %gq1{k}, %gnwg{k} : i32\n"
                f"    scf.yield %gt{k} : i32\n  }} else {{\n    scf.yield %zi : i32\n  }}\n")


def _wait(k, slot):
    """Split grid barrier, second half, on counter %sync[slot] (gen_hc_fused's wait: lane 0 spins on acquire loads). Polling
    with relaxed loads and one acquire fence measured the same (34.6-34.8 vs 34.5-35.1 us per mixer) and the CPU
    interpreter's race model does not credit a fence-acquire after a relaxed poll."""
    w = F._grid_wait(None, k)
    assert w.count(f"%sync_w{k}[0]") == 1
    return w.replace(f"%sync_w{k}[0]", f"%sync_w{k}[{slot}]")


def emit(name, geo, mv_src, neg=False, layout=None):
    """mv_src(K, R): text of the build's 4-token Q8_0 int8 matvec g_mv_q8_0_k{K}_t4_q8_r{R} (gen_llm.mv).
    neg: the kernel-test negative control (named NAME_negrev): the down phase sums its wave partials in reverse order.
    layout (the same bits in every layout; the launch shape and the load schedule differ):
      "a"  rank/4 workgroups; pp in workgroups w < 4 t after the down loads; up loads after barrier 2 arrives
      "u"  as "a", but the up loads are issued right after barrier 1 (they stream under the down compute and barrier 2)
      "s"  rank/4 + 4 TMAX workgroups: the last 4 TMAX run only pp (publish, arrive, exit); the first rank/4 load their down rows
           at once, arrive without a fence (they publish nothing yet), wait for the pp workgroups, load their up rows, then
           down, barrier 2 (their own counter), act, up, mix. pp leaves the down workgroups' critical path.
      "c"  2 rank/4 workgroups, two concurrent weight streams: the first rank/4 ("down") load their down rows, run pp (w < 4 t),
           barrier 1 among themselves, the down rows, then arrive at barrier 2 and exit; the other rank/4 ("up") load their up
           rows at once, arrive at barrier 2 without a fence, wait for the down workgroups, then act, up, mix. Barrier 1,
           pp and the down compute run under the up stream.
      "m"  as "a", plus: the mix lanes load their hn vectors right after barrier 1, and the four down rows share one
           workgroup barrier between their partial sums and their wave sums.
      "v"  as "m", and after barrier 1 the order is: the down rows' activation loads, the mix lanes' hn, then the up rows'
           weights (streaming under the down compute and barrier 2), then the down compute: no dependent load waits
           behind the up stream."""
    if name == "g_hc_fd_zero":
        return F.emit(name, geo)
    layout = layout or "a"
    assert layout in ("a", "u", "s", "c", "m", "v"), layout
    m = re.fullmatch(r"g_hc_fx_q8_(post|pp)_x16", name)
    assert m, name
    post = m.group(1) == "post"
    H, HC, R, _ = F._g(geo)
    W = HC * H
    nwg = R // 4
    nall = nwg + (4 * TMAX if layout == "s" else nwg if layout == "c" else 0)
    ppn = "g_hc_pp_post_q8_x16" if post else "g_hc_pp_q8_x16"
    pp_src = gen_hc.emit(ppn, geo)
    dn_src = mv_src(W, 1)
    params = (("%y: buffer, %pin: buffer, " if post else "") + "%x: buffer, %w: buffer, %iw: buffer, %hn: buffer, %hq: buffer, "
              "%pout: buffer, %wd: buffer, %hdr: buffer, %wu: buffer, %h: buffer, %hq16: buffer, %sync: buffer")
    t = F._head(name, params, nall)
    t += ("  %zero = index.constant 0 : offset\n  %c0 = index.constant 0 : index\n  %zi = scalar.constant 0 : i32\n"
          "  %wg_id = kernel.workgroup.id<x> : index\n"
          f"  %wg = index.assume %wg_id [range(%wg_id, 0, {nall - 1})] : index\n"
          "  %lane_id = kernel.workitem.id<x> : index\n"
          f"  %lane = index.assume %lane_id [range(%lane_id, 0, {WG - 1})] : index\n")
    t += gen_hc._q8_consts(R).split("  %q8_mbytes")[0]   # the int8-row constants (%q8_*), not its global views
    binds = {"tokens_arg": "%tokens_arg", "x": "%x", "w": "%w", "iw": "%iw", "hn": "%hn", "hq": "%hq", "pout": "%pout"}
    if post:
        binds.update(y="%y", pin="%pin")
    if layout == "c":
        pp = _inline(pp_src, "P_", binds, {"kernel.workgroup.id<x> : index": "index.add %wg, %c0x : index"})
        t += f"  %C_up = index.cmp uge, %wg, %c{nwg}x : index\n  scf.if %C_up {{\n    %wgu = index.sub %wg, %c{nwg}x : index\n"
        ub = _up_prefetch(H, R) + _arrive(4, 16, nall, fence=False) + _wait(4, 16) + _act_phase(H, HC, R) + _up_phase(H, R) + _mix_phase(H, HC, W)
        t += _ind(re.sub(r"%wg\b", "%wgu", ub), 2) + "  } else {\n"
        db = _down_prefetch(R, W) + ("  %P_n = index.mul %tokens, %c4x : index\n  %P_on = index.cmp ult, %wg, %P_n : index\n"
                                     "  scf.if %P_on {\n" + _ind(pp, 2) + "  }\n")
        db += _arrive(1, 0, nwg) + _wait(1, 0) + _down_phase(dn_src, R, neg) + _arrive(2, 16, nall)
        t += _ind(db, 2) + "  }\n"
    elif layout == "s":
        pp = _inline(pp_src, "P_", binds, {"kernel.workgroup.id<x> : index": "index.sub %wg, %c" + str(nwg) + "x : index"})
        t += (f"  %S_pp = index.cmp uge, %wg, %c{nwg}x : index\n  scf.if %S_pp {{\n"
              f"    %P_n0 = index.mul %tokens, %c4x : index\n    %P_n = index.add %P_n0, %c{nwg}x : index\n"
              "    %P_on = index.cmp ult, %wg, %P_n : index\n    scf.if %P_on {\n" + _ind(pp, 4) + "    }\n"
              + _ind(_arrive(1, 0, nall), 2) + "  } else {\n")
        body = _down_prefetch(R, W) + _arrive(3, 0, nall, fence=False) + _wait(3, 0) + _up_prefetch(H, R)
        body += _down_phase(dn_src, R, neg) + _arrive(2, 16, nwg) + _wait(2, 16)
        body += _act_phase(H, HC, R) + _up_phase(H, R) + _mix_phase(H, HC, W)
        t += _ind(body, 2) + "  }\n"
    else:
        t += _down_prefetch(R, W)
        pp = _inline(pp_src, "P_", binds, {"kernel.workgroup.id<x> : index": "index.add %wg, %c0x : index"})
        t += ("  %P_n = index.mul %tokens, %c4x : index\n  %P_on = index.cmp ult, %wg, %P_n : index\n"
              "  scf.if %P_on {\n" + _ind(pp, 2) + "  }\n")
        t += F._grid_arrive(geo, 1) + _wait(1, 0)
        if layout == "v":
            hd, dn = _down_phase(dn_src, R, neg, merge=True, heads=True)
            t += hd + _mix_prefetch(H, HC, W) + _up_prefetch(H, R) + dn + F._grid_arrive(geo, 2) + _wait(2, 0)
            t += _act_phase(H, HC, R) + _up_phase(H, R) + _mix_phase_pre(H, HC, W)
            t += "  kernel.return\n}\n"
            if neg:
                t = t.replace(f'export("{name}") @{name}(', f'export("{name}_negrev") @{name}_negrev(', 1)
            return F._fix(t, geo)
        if layout == "m":
            t += _mix_prefetch(H, HC, W) + _down_phase(dn_src, R, neg, merge=True) + F._grid_arrive(geo, 2) + _up_prefetch(H, R) + _wait(2, 0)
            t += _act_phase(H, HC, R) + _up_phase(H, R) + _mix_phase_pre(H, HC, W)
            t += "  kernel.return\n}\n"
            if neg:
                t = t.replace(f'export("{name}") @{name}(', f'export("{name}_negrev") @{name}_negrev(', 1)
            return F._fix(t, geo)
        if layout == "u":
            t += _up_prefetch(H, R) + _down_phase(dn_src, R, neg) + F._grid_arrive(geo, 2) + _wait(2, 0)
        else:
            t += _down_phase(dn_src, R, neg) + F._grid_arrive(geo, 2) + _up_prefetch(H, R) + _wait(2, 0)
        t += _act_phase(H, HC, R) + _up_phase(H, R) + _mix_phase(H, HC, W)
    t += "  kernel.return\n}\n"
    if neg:
        t = t.replace(f'export("{name}") @{name}(', f'export("{name}_negrev") @{name}_negrev(', 1)
    return F._fix(t, geo)
