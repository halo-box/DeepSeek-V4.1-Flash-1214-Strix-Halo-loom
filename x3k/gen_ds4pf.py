"""Prefill (epochs of 64+ tokens) replacements of the ds4k pointwise kernels; same results as the decode kernels.

bf16 operands of a WMMA are split: an f32 value v = hi + lo, hi = v cut to bf16, lo = v - hi rounded to bf16 (relative error
at most 2^-16), one WMMA per part, f32 accumulators.

  ds4_router_scores_mm(t)(h f32 [t][5120], w bf16 [384][5120], scores f32 [t][384])   = ds4_router_scores
  ds4_hc_boundary(t)(x f32 [t][4][5120], y, mix, fn f32 [24][20480], w bf16 [5120], dots f32 [t][32], h f32 [t][5120])
      = ds4_hc_post(x, y, mix); ds4_hc_dots1(x, fn, dots); ds4_hc_pre(x, mix, w, h), x read once
  ds4_hc_boundary_{fb|bb|bf}, ds4_hc_post_b: the streams in bf16 on the way in and / or out (b), as in the official model and
      TensorFold. A bf16 stream lies in the first half of its f32 row, so rows never overlap. dots and h come from the rounded streams.
"""
from gen_ds4k import E, EPS_NORM, H, HC, MIXN, WG, _k, _wave_sum


def split_bf16(v, n, hi, lo, ind="    "):
    """%{hi}, %{lo} (vector<n x bf16>) with v ~ hi + lo; needs split_consts(n)."""
    return f"""{ind}%{hi}_i = vector.bitcast {v} : vector<{n}xf32> to vector<{n}xi32>
{ind}%{hi}_m = vector.andi %{hi}_i, %hmask_{n} : vector<{n}xi32>
{ind}%{hi}_f = vector.bitcast %{hi}_m : vector<{n}xi32> to vector<{n}xf32>
{ind}%{lo}_r = vector.subf {v}, %{hi}_f : vector<{n}xf32>
{ind}%{lo}_i = vector.bitcast %{lo}_r : vector<{n}xf32> to vector<{n}xi32>
{ind}%{lo}_a = vector.addi %{lo}_i, %hround_{n} : vector<{n}xi32>
{ind}%{lo}_m = vector.andi %{lo}_a, %hmask_{n} : vector<{n}xi32>
{ind}%{lo}_f = vector.bitcast %{lo}_m : vector<{n}xi32> to vector<{n}xf32>
{ind}%{hi} = vector.fptrunc %{hi}_f : vector<{n}xf32> to vector<{n}xbf16>
{ind}%{lo} = vector.fptrunc %{lo}_f : vector<{n}xf32> to vector<{n}xbf16>
"""


def split_consts(n):
    return f"  %hmask_{n} = vector.splati -65536 : vector<{n}xi32> %hround_{n} = vector.splati 32768 : vector<{n}xi32>\n"


def router_scores_mm(m=32):
    """grid ceil(t / m): a workgroup scores m tokens x 384 experts, wave w experts 48 w .. 48 w + 47.
    K advances 64 per stage: h split into bf16 hi / lo stages in LDS, the gate rows read straight into registers; the next
    stage's h is loaded before the stage's WMMAs. Scores leave as sqrt(softplus)."""
    nr, sw = m // 16, m // 4
    body, cur = [], {(r, c): f"%a{r}{c}" for r in range(nr) for c in range(3)}
    for kk in range(4):
        body.append(f"    %fc{kk} = index.constant {16 * kk} : index %kw{kk} = index.add %k_origin, %fc{kk} : index\n")
        for c in range(3):
            body.append(f"    %gw{c}_{kk} = vector.load %wv[%erow{c}, %kw{kk}] : view<{E}x{H}xbf16> -> vector<16xbf16>\n"
                        f"    %rhs{c}_{kk} = vector.fragment<rhs> %gw{c}_{kk} shape [%c16, %c16] : vector<16xbf16>\n")
        for p in ("lo", "hi"):
            for r in range(nr):
                body.append(f"    %l{p}{r}_{kk} = vector.fragment.load<lhs> %{p}_view[%trow{r}, %fc{kk}] shape [%c16, %c16] : view<{m}x72xbf16> -> vector<16xbf16>\n")
                for c in range(3):
                    body.append(f"    %m{p}{r}{c}_{kk} = vector.mma %l{p}{r}_{kk}, %rhs{c}_{kk}, {cur[r, c]} : vector<16xbf16>, vector<16xbf16>, vector<8xf32>\n")
                    cur[r, c] = f"%m{p}{r}{c}_{kk}"
    keys = [(r, c) for r in range(nr) for c in range(3)]
    tys = ", ".join(["vector<8xf32>"] * (3 * nr) + [f"vector<{sw}xf32>"])
    out = []
    for r, c in keys:
        q = f"{r}{c}"
        out.append(f"""  %big{q} = vector.cmpf ogt, %o{q}, %v20 : vector<8xf32> -> vector<8xi1>
  %ex{q} = vector.expf<afn> %o{q} : vector<8xf32> %ep{q} = vector.addf %ex{q}, %v1 : vector<8xf32> %lg{q} = vector.logf<afn> %ep{q} : vector<8xf32>
  %sp{q} = vector.select %big{q}, %o{q}, %lg{q} : vector<8xf32>
  %sq{q} = vector.sqrtf %sp{q} : vector<8xf32>
""")
        for e in range(8):
            out.append(f"""  %te{q}_{e}c = index.constant {16 * r + 2 * e} : index %te{q}_{e}s = index.add %te{q}_{e}c, %lhalf : index %te{q}_{e} = index.add %tok0, %te{q}_{e}s : index
  %ok{q}_{e} = index.cmp ult, %te{q}_{e}, %t : index
  scf.if %ok{q}_{e} {{
    %tr{q}_{e} = index.assume %te{q}_{e} [range(%te{q}_{e}, 0, 8191), lt(%te{q}_{e}, %t)] : index
    %sx{q}_{e} = vector.extract %sq{q}[{e}] : vector<8xf32> -> f32
    view.store %sx{q}_{e}, %sv[%tr{q}_{e}, %erow{c}] : f32, view<[%t]x{E}xf32>
  }}
""")
    return f"""
kernel.def target(@x3_w32) export("ds4_router_scores_mm") @ds4_router_scores_mm(%t: index) {{
  %c1 = index.constant 1 : index %c63 = index.constant {m - 1} : index %c64 = index.constant {m} : index %cwg = index.constant 256 : index
  %tp = index.add %t, %c63 : index %wgs = index.div %tp, %c64 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%cwg, %c1, %c1) : index
}} launch(%h_arg: buffer, %w_arg: buffer, %sc_arg: buffer, %t_arg: index) {{
  %h, %w, %sc = buffer.assume.noalias %h_arg, %w_arg, %sc_arg : buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c4 = index.constant 4 : index %c16 = index.constant 16 : index
  %c48 = index.constant 48 : index %cm = index.constant {m} : index %cm1 = index.constant {m - 1} : index %c64 = index.constant 64 : index %o0 = index.constant 0 : offset
{split_consts(sw)}  %tp = index.add %t, %cm1 : index %wgs = index.div %tp, %cm : index
  %wg_r = kernel.workgroup.id<x> : index %wg = index.assume %wg_r [lt(%wg_r, %wgs)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, 7)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %l16 = index.rem %lane, %c16 : index %lhalf = index.div %lane, %c16 : index
  %tok0_r = index.mul %wg, %cm : index %tok0 = index.assume %tok0_r [range(%tok0_r, 0, {8192 - m})] : index %tlast = index.sub %t, %c1 : index
  %csw = index.constant {sw} : index %csp = index.constant {256 // m} : index %srow = index.div %li, %csp : index %sq4 = index.rem %li, %csp : index %scol = index.mul %sq4, %csw : index
  %hr_r = index.add %tok0, %srow : index %hr_m = index.min %hr_r, %tlast : index %hrow = index.assume %hr_m [range(%hr_m, 0, 8191), lt(%hr_m, %t)] : index
  %e0 = index.madd %wave, %c48, %l16 : index
{"".join(f"  %ec{c} = index.constant {16 * c} : index %er{c} = index.add %e0, %ec{c} : index %erow{c} = index.assume %er{c} [range(%er{c}, 0, {E - 1})] : index{chr(10)}" for c in range(3))}{"".join(f"  %trow{r} = index.constant {16 * r} : index{chr(10)}" for r in range(nr))}  %st_bytes = index.constant {m * 144} : offset
  %hi_st = buffer.alloca<workgroup> align(16) %st_bytes : buffer %hi_view = buffer.view %hi_st[%o0] : buffer -> view<{m}x72xbf16>
  %lo_st = buffer.alloca<workgroup> align(16) %st_bytes : buffer %lo_view = buffer.view %lo_st[%o0] : buffer -> view<{m}x72xbf16>
  %hv = buffer.view %h[%o0] : buffer -> view<[%t]x{H}xf32>
  %wv = buffer.view %w[%o0] : buffer -> view<{E}x{H}xbf16>
  %sv = buffer.view %sc[%o0] : buffer -> view<[%t]x{E}xf32>
  %zero8 = vector.splatf 0.0 : vector<8xf32> %v1 = vector.splatf 1.0 : vector<8xf32> %v20 = vector.splatf 20.0 : vector<8xf32>
  %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
  %steps = index.constant {H // 64} : index %slast = index.constant {H // 64 - 1} : index
  %hp = vector.load %hv[%hrow, %scol] : view<[%t]x{H}xf32> -> vector<{sw}xf32>
  {", ".join(f"%o{r}{c}" for r, c in keys)}, %hu = scf.for %s = [%c0 to %steps step %c1]({", ".join(f"%a{r}{c} = %init" for r, c in keys)}, %hc = %hp : {tys}) -> ({tys}) {{
{split_bf16("%hc", sw, "hb", "lb")}    vector.store %hb, %hi_view[%srow, %scol] : vector<{sw}xbf16>, view<{m}x72xbf16>
    vector.store %lb, %lo_view[%srow, %scol] : vector<{sw}xbf16>, view<{m}x72xbf16>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %k_origin = index.mul %s, %c64 : index
    %sn_r = index.add %s, %c1 : index %sn = index.min %sn_r, %slast : index
    %kn0 = index.madd %sn, %c64, %scol : index %kn = index.assume %kn0 [range(%kn0, 0, {H - sw})] : index
    %hn = vector.load %hv[%hrow, %kn] : view<[%t]x{H}xf32> -> vector<{sw}xf32>
{"".join(body)}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield {", ".join(cur[k] for k in keys)}, %hn : {tys}
  }}
{"".join(out)}  kernel.return
}}
"""


def _streams(per, fmt):
    """View type of the residual streams and the index before the lane."""
    return (f"view<[%t]x{HC}x2x{WG}x{per}xbf16>", "%c0, ") if fmt == "b" else (f"view<[%t]x{HC}x{WG}x{per}xf32>", "")


def _stream_load(j, per, fmt):
    vt, at = _streams(per, fmt)
    if fmt == "f":
        return f"  %x{j} = vector.load %xv[%tok, %mc{j}, {at}%li, %c0] : {vt} -> vector<{per}xf32>\n"
    return (f"  %x{j}b = vector.load %xv[%tok, %mc{j}, {at}%li, %c0] : {vt} -> vector<{per}xbf16>\n"
            f"  %x{j} = vector.extf %x{j}b : vector<{per}xbf16> to vector<{per}xf32>\n")


def _round_bf16(v, out, per):
    """{out}: v rounded to the nearest bf16, ties to even, still f32."""
    t, o = f"vector<{per}xi32>", out[1:]
    return (f"  %{o}_i = vector.bitcast {v} : vector<{per}xf32> to {t} %{o}_s = vector.shrui %{o}_i, %rsh : {t} %{o}_l = vector.andi %{o}_s, %rone : {t}\n"
            f"  %{o}_h = vector.addi %{o}_i, %rhalf : {t} %{o}_a = vector.addi %{o}_h, %{o}_l : {t} %{o}_m = vector.andi %{o}_a, %rmask : {t}\n"
            f"  {out} = vector.bitcast %{o}_m : {t} to vector<{per}xf32>\n")


def _round_consts(per):
    return "".join(f"  %{n} = vector.splati {v} : vector<{per}xi32>\n" for n, v in (("rsh", 16), ("rone", 1), ("rhalf", 32767), ("rmask", -65536)))


def hc_post_b():
    """ds4_hc_post of bf16 streams; the result is f32."""
    import gen_ds4k
    per = H // WG
    s = gen_ds4k.hc_post().replace("ds4_hc_post", "ds4_hc_post_b")
    vt, at = _streams(per, "b")
    for j in range(HC):
        old = f"%x{j} = vector.load %xv[%tok, %cx{j}, %li, %c0] : view<[%t]x{HC}x{WG}x{per}xf32> -> vector<{per}xf32>\n"
        assert s.count(old) == 1
        s = s.replace(old, f"%x{j}b = vector.load %xb[%tok, %cx{j}, {at}%li, %c0] : {vt} -> vector<{per}xbf16>\n  %x{j} = vector.extf %x{j}b : vector<{per}xbf16> to vector<{per}xf32>\n")
    head = "  %xv = buffer.view %x[%o0]"
    assert s.count(head) == 1
    first = s.index("  vector.store %nx0")
    s = s[:first] + "  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)\n" + s[first:]
    return s.replace(head, f"  %xb = buffer.view %x[%o0] : buffer -> {vt}\n" + head)


def hc_boundary(fin="f", fout="f"):
    """Per token: hc_post, then hc_dots1 and hc_pre of the new residual (pre from the same mix), x read once.
    grid (t), 256 threads, 20 dims per thread; f32 throughout."""
    per, waves = H // WG, WG // 32
    V, XV = f"vector<{per}xf32>", f"view<[%t]x{HC}x{WG}x{per}xf32>"
    s = []
    for c in range(2 * HC + HC * HC):
        s.append(f"  %mc{c} = index.constant {c} : index %m{c} = view.load %mxv[%tok, %mc{c}] : view<[%t]x32xf32> -> f32 %v{c} = vector.splat %m{c} : {V}\n")
    for j in range(HC):
        s.append(_stream_load(j, per, fin))
    for k in range(HC):
        cur = f"%n{k}a"
        s.append(f"  {cur} = vector.mulf %yy, %v{HC + k} : {V}\n")
        for j in range(HC):
            s.append(f"  %n{k}{j} = vector.fmaf %x{j}, %v{2 * HC + j * HC + k}, {cur} : {V}\n")
            cur = f"%n{k}{j}"
        if fout == "b":
            s.append(_round_bf16(cur, f"%nb{k}", per))
            cur = f"%nb{k}"
        s.append(f"  %u{k} = vector.mulf {cur}, %v{k} : {V}\n" if k == 0 else f"  %u{k} = vector.fmaf {cur}, %v{k}, %u{k - 1} : {V}\n")
    new = [f"%nb{k}" if fout == "b" else f"%n{k}{HC - 1}" for k in range(HC)]
    # in place and of another width: written once every lane has read its streams (after the barrier)
    if fout == "b":
        vt, at = _streams(per, "b")
        put = [f"  %o{k}b = vector.fptrunc {new[k]} : {V} to vector<{per}xbf16>\n  vector.store %o{k}b, %xo[%tok, %mc{k}, {at}%li, %c0] : vector<{per}xbf16>, {vt}\n" for k in range(HC)]
    else:
        put = [f"  vector.store {new[k]}, %xo[%tok, %mc{k}, %li, %c0] : {V}, {XV}\n" for k in range(HC)]
    stores = []
    for r in range(MIXN + 2):
        s.append(f"  %rc{r} = index.constant {r} : index\n")
        if r < MIXN:
            s.append("".join(f"  %f{r}_{k} = vector.load %fv[%rc{r}, %mc{k}, %li, %c0] : view<{MIXN}x{HC}x{WG}x{per}xf32> -> {V}\n" for k in range(HC)))
        pairs = [(f"%f{r}_{k}", new[k]) for k in range(HC)] if r < MIXN else [(n, n) for n in new] if r == MIXN else [(f"%u{HC - 1}", f"%u{HC - 1}")]
        acc = "%zf"
        for n, (p, q) in enumerate(pairs):
            s.append(f"  %d{r}_{n} = vector.dotf<reassoc|contract> {p}, {q}, {acc} : {V}, {V}, f32\n")
            acc = f"%d{r}_{n}"
        s.append(_wave_sum(acc, f"ws{r}"))
        stores.append(f"    view.store %ws{r}, %lv[%wave, %rc{r}] : f32, view<{waves}x32xf32>\n")
    args = [(n, "buffer") for n in ("x", "yb", "mix", "fn", "w", "dots", "h")] + [("t", "index")]
    name = "ds4_hc_boundary" + ("" if fin + fout == "ff" else f"_{fin}{fout}")
    return _k(name, args, f"""  %c1 = index.constant 1 : index
  %xv = buffer.view %x[%o0] : buffer -> {_streams(per, fin)[0]}
  %xo = buffer.view %x[%o0] : buffer -> {_streams(per, fout)[0]}
{_round_consts(per) if fout == "b" else ""}  %mxv = buffer.view %mix[%o0] : buffer -> view<[%t]x32xf32>
  %yv = buffer.view %yb[%o0] : buffer -> view<[%t]x{WG}x{per}xf32>
  %fv = buffer.view %fn[%o0] : buffer -> view<{MIXN}x{HC}x{WG}x{per}xf32>
  %yy = vector.load %yv[%tok, %li, %c0] : view<[%t]x{WG}x{per}xf32> -> {V}
{"".join(s)}  %bytes = index.constant {waves * 32 * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %bytes : buffer
  %lv = buffer.view %lds[%o0] : buffer -> view<{waves}x32xf32>
  %l0 = index.cmp eq, %lane, %c0 : index
  scf.if %l0 {{
{"".join(stores)}  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{"".join(put)}  %tot = scf.for %i = [%c0 to %c8 step %c1](%acc = %zf : f32) -> (f32) {{
    %p = view.load %lv[%i, %rc{MIXN + 1}] : view<{waves}x32xf32> -> f32 %na = scalar.addf %acc, %p : f32
    scf.yield %na : f32
  }}
  %cH = scalar.constant {float(H)!r} : f32 %eps = scalar.constant {EPS_NORM!r} : f32
  %ms = scalar.divf %tot, %cH : f32 %mse = scalar.addf %ms, %eps : f32 %rs = scalar.rsqrtf %mse : f32 %rv = vector.splat %rs : {V}
  %wv = buffer.view %w[%o0] : buffer -> view<{WG}x{per}xbf16>
  %w16 = vector.load %wv[%li, %c0] : view<{WG}x{per}xbf16> -> vector<{per}xbf16> %wf = vector.extf %w16 : vector<{per}xbf16> to {V}
  %hn = vector.mulf %u{HC - 1}, %rv : {V} %ho = vector.mulf %hn, %wf : {V}
  %hv = buffer.view %h[%o0] : buffer -> view<[%t]x{WG}x{per}xf32>
  vector.store %ho, %hv[%tok, %li, %c0] : {V}, view<[%t]x{WG}x{per}xf32>
  %fin = index.cmp ule, %li, %c24 : index
  scf.if %fin {{
    %r = index.assume %li [range(%li, 0, {MIXN})] : index
    %sum = scf.for %i = [%c0 to %c8 step %c1](%acc = %zf : f32) -> (f32) {{
      %p = view.load %lv[%i, %r] : view<{waves}x32xf32> -> f32 %na = scalar.addf %acc, %p : f32
      scf.yield %na : f32
    }}
    %dv = buffer.view %dots[%o0] : buffer -> view<[%t]x32xf32>
    view.store %sum, %dv[%tok, %r] : f32, view<[%t]x32xf32>
  }}
""")


def library():
    return router_scores_mm() + "".join(hc_boundary(*f) for f in ("ff", "fb", "bb", "bf")) + hc_post_b()
