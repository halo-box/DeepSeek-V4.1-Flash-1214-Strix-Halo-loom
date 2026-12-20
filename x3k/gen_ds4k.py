"""DeepSeek-V4.1 pointwise / small kernels for Loom (gfx1151). Runtime token count %t (grid from %t), f32 math.

Residual: x [t][HC][H] f32 (HC = 4 streams). Mixer coefficients per token: mix [t][32] f32 = pre[4] | post[4] | comb[16] | pad.

  ds4_embed(t)(tokens i32 [t], table bf16 [V][H], x)                  x[t][s] = table[token] for every stream s
  ds4_hc_mix(t)(x, fn f32 [24][HC*H], scale f32 [3], base f32 [24], mix)   mixes = fn . x * rsqrt(mean(x^2) + eps) -> Sinkhorn
  ds4_hc_pre(t)(x, mix, which i32 (0: this mix's pre), w bf16 [H], h f32 [t][H])   h = rmsnorm(sum_s pre_s x_s) * w
  ds4_hc_post(t)(x, y f32 [t][H], mix, x)                             x_k = post_k y + sum_j comb[j][k] x_j (in place)
"""
import gen_exl3 as gx

H, HC, MIXN = 5120, 4, 24
EPS_NORM = 1e-20
HC_EPS = 1e-6
SINKHORN = 20
WG = 256

TGT = "amdgpu.target<gfx11-generic> @x3_w32 {subgroup_size = 32}\n"


def _k(name, launch_args, body, grid_x="%t"):
    a = ", ".join(f"%{n}_arg: {ty}" for n, ty in launch_args)
    bufs = [n for n, ty in launch_args if ty == "buffer"]
    na = ", ".join(f"%{n}" for n in bufs)
    nb = ", ".join(f"%{n}_arg" for n in bufs)
    others = "".join(f"  %{n} = index.assume %{n}_arg [range(%{n}_arg, 1, 8192)] : index\n" for n, ty in launch_args if ty == "index")
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}(%t: index) {{
  %c1 = index.constant 1 : index %cwg = index.constant {WG} : index
  kernel.launch.config workgroups({grid_x}, %c1, %c1) workgroup_size(%cwg, %c1, %c1) : index
}} launch({a}) {{
  {na} = buffer.assume.noalias {nb} : {", ".join(["buffer"] * len(bufs))}
{others}  %c0 = index.constant 0 : index %c2 = index.constant 2 : index %c3 = index.constant 3 : index %c4 = index.constant 4 : index
  %c8 = index.constant 8 : index %c16 = index.constant 16 : index %c24 = index.constant 24 : index %c32 = index.constant 32 : index
  %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32
  %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32 %i4 = scalar.constant 4 : i32 %i8 = scalar.constant 8 : i32
  %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32 %i0 = scalar.constant 0 : i32
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, {WG - 1})] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, {WG // 32 - 1})] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
{body}  kernel.return
}}
"""


def _wave_sum(v, out):
    s = ""
    cur = v
    for m in (1, 2, 4, 8, 16):
        s += f"  %{out}_q{m}, %{out}__{m} = kernel.subgroup.shuffle<xor> {cur}, %i{m if m != 32 else 16}, %i32w : f32, i32, i32\n"
        s += f"  %{out}_s{m} = scalar.addf {cur}, %{out}_q{m} : f32\n"
        cur = f"%{out}_s{m}"
    return s + f"  %{out} = scalar.addf {cur}, %zf : f32\n"


def _dot(a, b, n, out, ind="  "):
    """%out = dot of vector<n> a, b (f32) as 16-wide dotf pieces (n % 4 == 0)."""
    lines, acc = [], "%zf"
    pos, q = 0, 0
    while pos < n:
        w = 16 if n - pos >= 16 else n - pos
        lines.append(f"{ind}%{out}_a{q} = vector.slice {a}[{pos}] : vector<{n}xf32> -> vector<{w}xf32>")
        lines.append(f"{ind}%{out}_b{q} = vector.slice {b}[{pos}] : vector<{n}xf32> -> vector<{w}xf32>")
        lines.append(f"{ind}%{out}_d{q} = vector.dotf<reassoc|contract> %{out}_a{q}, %{out}_b{q}, {acc} : vector<{w}xf32>, vector<{w}xf32>, f32")
        acc = f"%{out}_d{q}"
        pos += w
        q += 1
    lines.append(f"{ind}%{out} = scalar.addf {acc}, %zf : f32")
    return "\n".join(lines) + "\n"


def embed():
    per = H // WG  # 20 values per lane
    return _k("ds4_embed", [("tokens", "buffer"), ("table", "buffer"), ("x", "buffer"), ("t", "index")], f"""  %tv = buffer.view %tokens[%o0] : buffer -> view<[%t]xi32>
  %id32 = view.load %tv[%tok] : view<[%t]xi32> -> i32
  %idr = index.cast %id32 : i32 to index %id = index.assume %idr [range(%idr, 0, 129279)] : index
  %ev = buffer.view %table[%o0] : buffer -> view<129280x{WG}x{per}xbf16>
  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x{HC}x{WG}x{per}xf32>
  %e16 = vector.load %ev[%id, %li, %c0] : view<129280x{WG}x{per}xbf16> -> vector<{per}xbf16>
  %e = vector.extf %e16 : vector<{per}xbf16> to vector<{per}xf32>
  vector.store %e, %xv[%tok, %c0, %li, %c0] : vector<{per}xf32>, view<[%t]x{HC}x{WG}x{per}xf32>
  %c1x = index.constant 1 : index
  vector.store %e, %xv[%tok, %c1x, %li, %c0] : vector<{per}xf32>, view<[%t]x{HC}x{WG}x{per}xf32>
  vector.store %e, %xv[%tok, %c2, %li, %c0] : vector<{per}xf32>, view<[%t]x{HC}x{WG}x{per}xf32>
  vector.store %e, %xv[%tok, %c3, %li, %c0] : vector<{per}xf32>, view<[%t]x{HC}x{WG}x{per}xf32>
""")


def hc_mix():
    """One workgroup per token; lane l holds x[l*80 .. l*80+80) of the flat HC*H stream, 24 dot accumulators + sum sq."""
    W = HC * H
    per = W // WG  # 80
    dots = []
    for r in range(MIXN):
        dots.append(f"  %fr{r} = vector.load %fv[%cr{r}, %li, %c0] : view<{MIXN}x{WG}x{per}xf32> -> vector<{per}xf32>")
        dots.append(_dot(f"%fr{r}", "%xx", per, f"d{r}").rstrip("\n"))
    wsum = "".join(_wave_sum(f"%d{r}", f"w{r}") for r in range(MIXN)) + _wave_sum("%sq", "wsq")
    stores = "".join(f"    view.store %w{r}, %lw[%wave, %cr{r}] : f32, view<8x{MIXN + 1}xf32>\n" for r in range(MIXN))
    stores += f"    view.store %wsq, %lw[%wave, %cr{MIXN}] : f32, view<8x{MIXN + 1}xf32>\n"
    crs = " ".join(f"%cr{r} = index.constant {r} : index" for r in range(MIXN + 1))
    # lane r < 25 of wave 0 sums the 8 wave partials of value r
    fin = "".join(f"""      %pp{w} = view.load %lw[%cw{w}, %lane] : view<8x{MIXN + 1}xf32> -> f32
""" + (f"      %acc{w} = scalar.addf %acc{w - 1}, %pp{w} : f32\n" if w else "      %acc0 = scalar.addf %pp0, %zf : f32\n") for w in range(8))
    cws = " ".join(f"%cw{w} = index.constant {w} : index" for w in range(8))
    return _k("ds4_hc_mix", [("x", "buffer"), ("fn", "buffer"), ("scale", "buffer"), ("base", "buffer"), ("mix", "buffer"),
                             ("t", "index")], f"""  {crs} {cws}
  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x{WG}x{per}xf32>
  %fv = buffer.view %fn[%o0] : buffer -> view<{MIXN}x{WG}x{per}xf32>
  %xx = vector.load %xv[%tok, %li, %c0] : view<[%t]x{WG}x{per}xf32> -> vector<{per}xf32>
{_dot("%xx", "%xx", per, "sq")}{chr(10).join(dots)}
{wsum}  %ol = index.constant {8 * (MIXN + 1) * 4 + 32 * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %lw = buffer.view %lds[%o0] : buffer -> view<8x{MIXN + 1}xf32>
  %ofs2 = index.constant {8 * (MIXN + 1) * 4} : offset
  %lr = buffer.view %lds[%ofs2] : buffer -> view<32xf32>
  %l0 = index.cmp eq, %lane, %c0 : index
  scf.if %l0 {{
{stores}  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %iw0 = index.cmp eq, %wave, %c0 : index
  scf.if %iw0 {{
    %cnr = index.constant {MIXN + 1} : index
    %has = index.cmp ult, %lane, %cnr : index
    scf.if %has {{
{fin}      view.store %acc7, %lr[%lane] : f32, view<32xf32>
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %first = index.cmp eq, %li, %c0 : index
  scf.if %first {{
{_sinkhorn()}  }}
""")


def _sinkhorn():
    """Lane 0: read the 24 sums + sum sq from %lr, write pre/post/comb to %mix[tok]."""
    s = [f"    %ssq = view.load %lr[%cr{MIXN}] : view<32xf32> -> f32",
         f"    %cW = scalar.constant {float(HC * H)!r} : f32 %eps = scalar.constant {EPS_NORM!r} : f32",
         "    %ms = scalar.divf %ssq, %cW : f32 %mse = scalar.addf %ms, %eps : f32 %rs = scalar.rsqrtf %mse : f32",
         "    %scv = buffer.view %scale[%o0] : buffer -> view<3xf32> %bv = buffer.view %base[%o0] : buffer -> view<24xf32>",
         "    %sc0 = view.load %scv[%c0] : view<3xf32> -> f32",
         "    %c1y = index.constant 1 : index %sc1 = view.load %scv[%c1y] : view<3xf32> -> f32",
         "    %sc2 = view.load %scv[%c2] : view<3xf32> -> f32",
         f"    %heps = scalar.constant {HC_EPS!r} : f32 %one = scalar.constant 1.0 : f32 %two = scalar.constant 2.0 : f32",
         f"    %mxv = buffer.view %mix[%o0] : buffer -> view<[%t]x32xf32>"]
    for r in range(MIXN):
        s.append(f"    %m{r}a = view.load %lr[%cr{r}] : view<32xf32> -> f32 %m{r} = scalar.mulf %m{r}a, %rs : f32")
        s.append(f"    %b{r} = view.load %bv[%cr{r}] : view<24xf32> -> f32")
    for j in range(HC):
        s.append(f"    %pa{j} = scalar.mulf %m{j}, %sc0 : f32 %pb{j} = scalar.addf %pa{j}, %b{j} : f32 %ps{j} = scalar.logisticf<afn> %pb{j} : f32")
        s.append(f"    %pre{j} = scalar.addf %ps{j}, %heps : f32")
        s.append(f"    view.store %pre{j}, %mxv[%tok, %cr{j}] : f32, view<[%t]x32xf32>")
        s.append(f"    %qa{j} = scalar.mulf %m{HC + j}, %sc1 : f32 %qb{j} = scalar.addf %qa{j}, %b{HC + j} : f32 %qs{j} = scalar.logisticf<afn> %qb{j} : f32")
        s.append(f"    %post{j} = scalar.mulf %qs{j}, %two : f32")
        s.append(f"    view.store %post{j}, %mxv[%tok, %cr{HC + j}] : f32, view<[%t]x32xf32>")
    # comb logits, softmax over rows, + eps, column normalize, then (iters - 1) row/col normalizations
    for j in range(HC):
        for k in range(HC):
            i = 2 * HC + j * HC + k
            s.append(f"    %ca{j}{k} = scalar.mulf %m{i}, %sc2 : f32 %cl{j}{k} = scalar.addf %ca{j}{k}, %b{i} : f32")
        s.append(f"    %rm{j}a = scalar.maxnumf %cl{j}0, %cl{j}1 : f32 %rm{j}b = scalar.maxnumf %cl{j}2, %cl{j}3 : f32 %rm{j} = scalar.maxnumf %rm{j}a, %rm{j}b : f32")
        for k in range(HC):
            s.append(f"    %cd{j}{k} = scalar.subf %cl{j}{k}, %rm{j} : f32 %ce{j}{k} = scalar.expf<afn> %cd{j}{k} : f32")
        s.append(f"    %rsa{j} = scalar.addf %ce{j}0, %ce{j}1 : f32 %rsb{j} = scalar.addf %ce{j}2, %ce{j}3 : f32 %rsum{j} = scalar.addf %rsa{j}, %rsb{j} : f32")
        for k in range(HC):
            s.append(f"    %cq{j}{k} = scalar.divf %ce{j}{k}, %rsum{j} : f32 %c_0_{j}{k} = scalar.addf %cq{j}{k}, %heps : f32")
    cur = "c_0_"
    step = 0

    def colnorm(src, dst):
        out = []
        for k in range(HC):
            out.append(f"    %cs{dst}{k}a = scalar.addf %{src}0{k}, %{src}1{k} : f32 %cs{dst}{k}b = scalar.addf %{src}2{k}, %{src}3{k} : f32")
            out.append(f"    %cs{dst}{k}c = scalar.addf %cs{dst}{k}a, %cs{dst}{k}b : f32 %cs{dst}{k} = scalar.addf %cs{dst}{k}c, %heps : f32")
            for j in range(HC):
                out.append(f"    %{dst}{j}{k} = scalar.divf %{src}{j}{k}, %cs{dst}{k} : f32")
        return out

    def rownorm(src, dst):
        out = []
        for j in range(HC):
            out.append(f"    %rs{dst}{j}a = scalar.addf %{src}{j}0, %{src}{j}1 : f32 %rs{dst}{j}b = scalar.addf %{src}{j}2, %{src}{j}3 : f32")
            out.append(f"    %rs{dst}{j}c = scalar.addf %rs{dst}{j}a, %rs{dst}{j}b : f32 %rs{dst}{j} = scalar.addf %rs{dst}{j}c, %heps : f32")
            for k in range(HC):
                out.append(f"    %{dst}{j}{k} = scalar.divf %{src}{j}{k}, %rs{dst}{j} : f32")
        return out

    s += colnorm(cur, "k0_")
    cur = "k0_"
    for it in range(SINKHORN - 1):
        s += rownorm(cur, f"r{it}_")
        s += colnorm(f"r{it}_", f"k{it + 1}_")
        cur = f"k{it + 1}_"
    for j in range(HC):
        for k in range(HC):
            s.append(f"    view.store %{cur}{j}{k}, %mxv[%tok, %cr{2 * HC + j * HC + k}] : f32, view<[%t]x32xf32>")
    return "\n".join(s) + "\n"


def hc_pre():
    """h = rmsnorm(sum_s mix[pre_s] x_s) * w; pre at mix column `col` (0: pre of this mix record)."""
    per = H // WG
    return _k("ds4_hc_pre", [("x", "buffer"), ("mix", "buffer"), ("w", "buffer"), ("h", "buffer"), ("t", "index")], f"""  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x{HC}x{WG}x{per}xf32>
  %mxv = buffer.view %mix[%o0] : buffer -> view<[%t]x32xf32>
  %c1y = index.constant 1 : index
  %p0 = view.load %mxv[%tok, %c0] : view<[%t]x32xf32> -> f32 %p1 = view.load %mxv[%tok, %c1y] : view<[%t]x32xf32> -> f32
  %p2 = view.load %mxv[%tok, %c2] : view<[%t]x32xf32> -> f32 %p3 = view.load %mxv[%tok, %c3] : view<[%t]x32xf32> -> f32
  %x0 = vector.load %xv[%tok, %c0, %li, %c0] : view<[%t]x{HC}x{WG}x{per}xf32> -> vector<{per}xf32>
  %x1 = vector.load %xv[%tok, %c1y, %li, %c0] : view<[%t]x{HC}x{WG}x{per}xf32> -> vector<{per}xf32>
  %x2 = vector.load %xv[%tok, %c2, %li, %c0] : view<[%t]x{HC}x{WG}x{per}xf32> -> vector<{per}xf32>
  %x3 = vector.load %xv[%tok, %c3, %li, %c0] : view<[%t]x{HC}x{WG}x{per}xf32> -> vector<{per}xf32>
  %v0 = vector.splat %p0 : vector<{per}xf32> %v1 = vector.splat %p1 : vector<{per}xf32>
  %v2 = vector.splat %p2 : vector<{per}xf32> %v3 = vector.splat %p3 : vector<{per}xf32>
  %a0 = vector.mulf %x0, %v0 : vector<{per}xf32>
  %a1 = vector.fmaf %x1, %v1, %a0 : vector<{per}xf32>
  %a2 = vector.fmaf %x2, %v2, %a1 : vector<{per}xf32>
  %a3 = vector.fmaf %x3, %v3, %a2 : vector<{per}xf32>
{_dot("%a3", "%a3", per, "sq").rstrip(chr(10))}
{_wave_sum("%sq", "wsq")}  %ol = index.constant 64 : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %lw = buffer.view %lds[%o0] : buffer -> view<8xf32>
  %l0 = index.cmp eq, %lane, %c0 : index
  scf.if %l0 {{
    view.store %wsq, %lw[%wave] : f32, view<8xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %all = vector.load %lw[%c0] : view<8xf32> -> vector<8xf32>
  %tot = vector.reduce<addf> %all, %zf : vector<8xf32>, f32
  %cH = scalar.constant {float(H)!r} : f32 %eps = scalar.constant {EPS_NORM!r} : f32
  %ms = scalar.divf %tot, %cH : f32 %mse = scalar.addf %ms, %eps : f32 %rs = scalar.rsqrtf %mse : f32
  %rv = vector.splat %rs : vector<{per}xf32>
  %wv = buffer.view %w[%o0] : buffer -> view<{WG}x{per}xbf16>
  %w16 = vector.load %wv[%li, %c0] : view<{WG}x{per}xbf16> -> vector<{per}xbf16>
  %wf = vector.extf %w16 : vector<{per}xbf16> to vector<{per}xf32>
  %n = vector.mulf %a3, %rv : vector<{per}xf32>
  %o = vector.mulf %n, %wf : vector<{per}xf32>
  %hv = buffer.view %h[%o0] : buffer -> view<[%t]x{WG}x{per}xf32>
  vector.store %o, %hv[%tok, %li, %c0] : vector<{per}xf32>, view<[%t]x{WG}x{per}xf32>
""")


def hc_post():
    per = H // WG
    lines = []
    for k in range(HC):
        lines.append(f"  %ck{k} = index.constant {k} : index %pk{k} = index.constant {HC + k} : index")
        lines.append(f"  %post{k} = view.load %mxv[%tok, %pk{k}] : view<[%t]x32xf32> -> f32 %vp{k} = vector.splat %post{k} : vector<{per}xf32>")
        acc = f"%yp{k}"
        lines.append(f"  %yp{k} = vector.mulf %y, %vp{k} : vector<{per}xf32>")
        for j in range(HC):
            lines.append(f"  %cc{j}{k} = index.constant {2 * HC + j * HC + k} : index")
            lines.append(f"  %cm{j}{k} = view.load %mxv[%tok, %cc{j}{k}] : view<[%t]x32xf32> -> f32 %vc{j}{k} = vector.splat %cm{j}{k} : vector<{per}xf32>")
            lines.append(f"  %ac{j}{k} = vector.fmaf %x{j}, %vc{j}{k}, {acc} : vector<{per}xf32>")
            acc = f"%ac{j}{k}"
        lines.append(f"  %nx{k} = vector.addf {acc}, %zv : vector<{per}xf32>")
    stores = "".join(f"  vector.store %nx{k}, %xv[%tok, %ck{k}, %li, %c0] : vector<{per}xf32>, view<[%t]x{HC}x{WG}x{per}xf32>\n" for k in range(HC))
    loads = "".join(f"  %cx{j} = index.constant {j} : index %x{j} = vector.load %xv[%tok, %cx{j}, %li, %c0] : view<[%t]x{HC}x{WG}x{per}xf32> -> vector<{per}xf32>\n" for j in range(HC))
    return _k("ds4_hc_post", [("x", "buffer"), ("yb", "buffer"), ("mix", "buffer"), ("t", "index")], f"""  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x{HC}x{WG}x{per}xf32>
  %mxv = buffer.view %mix[%o0] : buffer -> view<[%t]x32xf32>
  %yv = buffer.view %yb[%o0] : buffer -> view<[%t]x{WG}x{per}xf32>
  %y = vector.load %yv[%tok, %li, %c0] : view<[%t]x{WG}x{per}xf32> -> vector<{per}xf32>
  %zv = vector.splatf 0.0 : vector<{per}xf32>
{loads}{chr(10).join(lines)}
{stores}""")


E, KU, ROUTE_SCALE, TOPP, MIN_K = 384, 6, 1.5, 0.85, 3


def router(topp=TOPP):
    """One workgroup per token. Wave w scores rows w, w+8, ...: dot(bf16 W[r], h) split over lanes (160 values each).
    Lane 0: sqrt(softplus), top-6 of score + bias (ties: lower index), weights = score / sum * 1.5, then TensorFold's
    expert top-p prune (keep exclusive cumulative share < topp or rank < MIN_K, renormalize to 1.5); pruned slots get
    idx -1 and weight 0. topp None: no prune."""
    per = H // 32
    nck = per // 16
    rows_per_wave = E // 8
    body = [f"""  %hv = buffer.view %h[%o0] : buffer -> view<[%t]x32x{per}xf32>
  %xx = vector.load %hv[%tok, %lane, %c0] : view<[%t]x32x{per}xf32> -> vector<{per}xf32>
  %wv = buffer.view %w[%o0] : buffer -> view<{E}x32x{per}xbf16>
  %ol = index.constant {2 * E * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %sv = buffer.view %lds[%o0] : buffer -> view<{E}xf32>
  %osb = index.constant {E * 4} : offset
  %sbv = buffer.view %lds[%osb] : buffer -> view<{E}xf32>
  %crw = index.constant {rows_per_wave} : index
  scf.for %ri = [%c0 to %crw step %c1y] {{
    %r = index.madd %ri, %c8, %wave : index
    %wr16 = vector.load %wv[%r, %lane, %c0] : view<{E}x32x{per}xbf16> -> vector<{per}xbf16>
    %wr = vector.extf %wr16 : vector<{per}xbf16> to vector<{per}xf32>
{_dot("%wr", "%xx", per, "dd", "    ")}{_indent(_wave_sum("%dd", "rs"), "  ")}    %l0 = index.cmp eq, %lane, %c0 : index
    scf.if %l0 {{
      view.store %rs, %sv[%r] : f32, view<{E}xf32>
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %first = index.cmp eq, %li, %c0 : index
  scf.if %first {{
    %bv = buffer.view %bias[%o0] : buffer -> view<{E}xf32>
    %iv = buffer.view %idx[%o0] : buffer -> view<[%t]x{KU}xi32>
    %wtv = buffer.view %wts[%o0] : buffer -> view<[%t]x{KU}xf32>
    %f1 = scalar.constant 1.0 : f32 %ninf = scalar.constant -3.0e38 : f32 %cE = index.constant {E} : index
    %f20 = scalar.constant 20.0 : f32
"""]
    # scores -> sqrt(softplus) in place, then 6 rounds of argmax over (score + bias) excluding picked ones
    body.append(f"""    scf.for %e = [%c0 to %cE step %c1y] {{
      %lg = view.load %sv[%e] : view<{E}xf32> -> f32
{gx.softplus("%lg", "%sp", "      ")}      %sq = scalar.sqrtf %sp : f32
      view.store %sq, %sv[%e] : f32, view<{E}xf32>
      %bb = view.load %bv[%e] : view<{E}xf32> -> f32 %sqb = scalar.addf %sq, %bb : f32
      view.store %sqb, %sbv[%e] : f32, view<{E}xf32>
    }}
""")
    for k in range(KU):
        body.append(f"""    %bm{k}, %bi{k} = scf.for %e = [%c0 to %cE step %c1y](%m = %ninf, %bi = %c0 : f32, index) -> (f32, index) {{
      %sb = view.load %sbv[%e] : view<{E}xf32> -> f32
      %gt = scalar.cmpf ogt, %sb, %m : f32
      %nm = scf.select %gt, %sb, %m : f32 %nb = scf.select %gt, %e, %bi : index
      scf.yield %nm, %nb : f32, index
    }}
    %pk{k} = index.add %bi{k}, %c0 : index
    %sc{k} = view.load %sv[%pk{k}] : view<{E}xf32> -> f32
    view.store %ninf, %sbv[%pk{k}] : f32, view<{E}xf32>
""")
    sums = "%sc0" if KU == 1 else None
    body.append("    %t01 = scalar.addf %sc0, %sc1 : f32 %t23 = scalar.addf %sc2, %sc3 : f32 %t45 = scalar.addf %sc4, %sc5 : f32\n"
                "    %t03 = scalar.addf %t01, %t23 : f32 %tot = scalar.addf %t03, %t45 : f32\n"
                "    %teps = scalar.constant 1.0e-20 : f32 %tote = scalar.addf %tot, %teps : f32\n"
                f"    %rsc = scalar.constant {ROUTE_SCALE!r} : f32\n")
    for k in range(KU):
        body.append(f"    %wq{k} = scalar.divf %sc{k}, %tote : f32 %w{k} = scalar.mulf %wq{k}, %rsc : f32\n")
    if topp is None:
        for k in range(KU):
            body.append(f"    %ck{k} = index.constant {k} : index %e32_{k} = index.cast %pk{k} : index to i32\n"
                        f"    view.store %e32_{k}, %iv[%tok, %ck{k}] : i32, view<[%t]x{KU}xi32>\n"
                        f"    view.store %w{k}, %wtv[%tok, %ck{k}] : f32, view<[%t]x{KU}xf32>\n")
    else:
        # weights come out of selection in descending (score + bias) order, not share order: rank by share with an
        # exact O(K^2) count (ties: lower slot first), exclusive cumulative share = sum of shares ranked before
        body.append(f"    %tp = scalar.constant {topp!r} : f32 %wsum0 = scalar.addf %w0, %w1 : f32 %wsum1 = scalar.addf %w2, %w3 : f32\n"
                    "    %wsum2 = scalar.addf %w4, %w5 : f32 %wsum3 = scalar.addf %wsum0, %wsum1 : f32 %wtot = scalar.addf %wsum3, %wsum2 : f32\n")
        for i in range(KU):
            body.append(f"    %fs{i} = scalar.divf %w{i}, %wtot : f32\n")
        for i in range(KU):
            ex = "%zf"
            rk = "%i0"
            for j in range(KU):
                if j == i:
                    continue
                cond = f"%gt{i}_{j}"
                body.append(f"    %gt{i}_{j}a = scalar.cmpf ogt, %fs{j}, %fs{i} : f32 %eq{i}_{j} = scalar.cmpf oeq, %fs{j}, %fs{i} : f32\n")
                if j < i:
                    body.append(f"    {cond} = scalar.ori %gt{i}_{j}a, %eq{i}_{j} : i1\n")
                else:
                    body.append(f"    {cond} = scalar.andi %gt{i}_{j}a, %gt{i}_{j}a : i1\n")
                body.append(f"    %ad{i}_{j} = scf.select {cond}, %fs{j}, %zf : f32 %ex{i}_{j} = scalar.addf {ex}, %ad{i}_{j} : f32\n"
                            f"    %ri{i}_{j} = scf.select {cond}, %i1, %i0 : i32 %rk{i}_{j} = scalar.addi {rk}, %ri{i}_{j} : i32\n")
                ex, rk = f"%ex{i}_{j}", f"%rk{i}_{j}"
            body.append(f"    %c1p{i} = scalar.cmpf olt, {ex}, %tp : f32 %imk{i} = scalar.constant {MIN_K} : i32\n"
                        f"    %c2p{i} = scalar.cmpi slt, {rk}, %imk{i} : i32 %keep{i} = scalar.ori %c1p{i}, %c2p{i} : i1\n"
                        f"    %kw{i} = scf.select %keep{i}, %w{i}, %zf : f32\n")
        body.append("    %ks0 = scalar.addf %kw0, %kw1 : f32 %ks1 = scalar.addf %kw2, %kw3 : f32 %ks2 = scalar.addf %kw4, %kw5 : f32\n"
                    "    %ks3 = scalar.addf %ks0, %ks1 : f32 %kst = scalar.addf %ks3, %ks2 : f32\n")
        for k in range(KU):
            body.append(f"    %rn{k}a = scalar.divf %kw{k}, %kst : f32 %rn{k} = scalar.mulf %rn{k}a, %rsc : f32\n"
                        f"    %ck{k} = index.constant {k} : index %e32_{k}a = index.cast %pk{k} : index to i32 %im1 = scalar.constant -1 : i32\n"
                        .replace("%im1 = scalar.constant", f"%im1_{k} = scalar.constant") +
                        f"    %e32_{k} = scf.select %keep{k}, %e32_{k}a, %im1_{k} : i32\n"
                        f"    view.store %e32_{k}, %iv[%tok, %ck{k}] : i32, view<[%t]x{KU}xi32>\n"
                        f"    view.store %rn{k}, %wtv[%tok, %ck{k}] : f32, view<[%t]x{KU}xf32>\n")
    body.append("  }\n")
    name = "ds4_router" if topp is None else "ds4_router_topp"
    return _k(name, [("h", "buffer"), ("w", "buffer"), ("bias", "buffer"), ("idx", "buffer"), ("wts", "buffer"), ("t", "index")],
              "  %c1y = index.constant 1 : index\n" + "".join(body))


def _indent(text, ind):
    return "".join(ind + ln + "\n" if ln.strip() else "\n" for ln in text.rstrip("\n").split("\n"))


def hc_dots():
    """grid (t, 25): workgroup (t, r < 24) = dot(fn[r], x[t]) over HC*H; r = 24: sum of squares. -> dots [t][32]."""
    W = HC * H
    per = W // WG
    return f"""
kernel.def target(@x3_w32) export("ds4_hc_dots") @ds4_hc_dots(%t: index) {{
  %c1 = index.constant 1 : index %c25 = index.constant 25 : index %cwg = index.constant {WG} : index
  kernel.launch.config workgroups(%t, %c25, %c1) workgroup_size(%cwg, %c1, %c1) : index
}} launch(%x_arg: buffer, %fn_arg: buffer, %dots_arg: buffer, %t_arg: index) {{
  %x, %fn, %dots = buffer.assume.noalias %x_arg, %fn_arg, %dots_arg : buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c24 = index.constant 24 : index %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32
  %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32 %i4 = scalar.constant 4 : i32 %i8 = scalar.constant 8 : i32
  %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %r_r = kernel.workgroup.id<y> : index %r = index.assume %r_r [range(%r_r, 0, 24)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, {WG - 1})] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, {WG // 32 - 1})] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x{WG}x{per}xf32>
  %fv = buffer.view %fn[%o0] : buffer -> view<{MIXN}x{WG}x{per}xf32>
  %xx = vector.load %xv[%tok, %li, %c0] : view<[%t]x{WG}x{per}xf32> -> vector<{per}xf32>
  %issq = index.cmp eq, %r, %c24 : index
  %rc = index.min %r, %c23x : index
  %fr = vector.load %fv[%rc, %li, %c0] : view<{MIXN}x{WG}x{per}xf32> -> vector<{per}xf32>
  %other = vector.mulf %fr, %xx : vector<{per}xf32>
  %sq = vector.mulf %xx, %xx : vector<{per}xf32>
  %pv = scf.select %issq, %sq, %other : vector<{per}xf32>
  %d = vector.reduce<addf> %pv, %zf : vector<{per}xf32>, f32
{_wave_sum("%d", "ws")}  %ol = index.constant 64 : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %lw = buffer.view %lds[%o0] : buffer -> view<8xf32>
  %l0 = index.cmp eq, %lane, %c0 : index
  scf.if %l0 {{
    view.store %ws, %lw[%wave] : f32, view<8xf32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %first = index.cmp eq, %li, %c0 : index
  scf.if %first {{
    %all = vector.load %lw[%c0] : view<8xf32> -> vector<8xf32>
    %tot = vector.reduce<addf> %all, %zf : vector<8xf32>, f32
    %dv = buffer.view %dots[%o0] : buffer -> view<[%t]x32xf32>
    view.store %tot, %dv[%tok, %r] : f32, view<[%t]x32xf32>
  }}
  kernel.return
}}
""".replace("%rc = index.min %r, %c23x : index", "%c23x = index.constant 23 : index %rc = index.min %r, %c23x : index")


def hc_dots_c(ch=4):
    """hc_dots split over ch chunks of the HC*H inner dimension: grid (t, 25, ch) -> partial dots [t][ch][32]
    (more workgroups for small t; ds4_hc_sinkhorn_wc sums the chunks)."""
    W = HC * H
    per = W // (WG * ch)
    s = hc_dots().replace('"ds4_hc_dots"', f'"ds4_hc_dots_c{ch}"').replace("@ds4_hc_dots(", f"@ds4_hc_dots_c{ch}(")
    s = s.replace("kernel.launch.config workgroups(%t, %c25, %c1)", f"%cch = index.constant {ch} : index\n  kernel.launch.config workgroups(%t, %c25, %cch)")
    s = s.replace(f"view<[%t]x{WG}x{W // WG}xf32>", f"view<[%t]x{ch}x{WG}x{per}xf32>").replace(f"view<{MIXN}x{WG}x{W // WG}xf32>", f"view<{MIXN}x{ch}x{WG}x{per}xf32>")
    s = s.replace(f"vector<{W // WG}xf32>", f"vector<{per}xf32>")
    s = s.replace("%xv[%tok, %li, %c0]", "%xv[%tok, %chk, %li, %c0]").replace("%fv[%rc, %li, %c0]", "%fv[%rc, %chk, %li, %c0]")
    s = s.replace("  %li_r = kernel.workitem.id<x>", f"  %chk_r = kernel.workgroup.id<z> : index %chk = index.assume %chk_r [range(%chk_r, 0, {ch - 1})] : index\n  %li_r = kernel.workitem.id<x>", 1)
    s = s.replace("%dv = buffer.view %dots[%o0] : buffer -> view<[%t]x32xf32>\n    view.store %tot, %dv[%tok, %r] : f32, view<[%t]x32xf32>",
                  f"%dv = buffer.view %dots[%o0] : buffer -> view<[%t]x{ch}x32xf32>\n    view.store %tot, %dv[%tok, %chk, %r] : f32, view<[%t]x{ch}x32xf32>")
    assert "%chk, %r]" in s and f"x{ch}x{WG}x{per}" in s
    return s


def hc_sinkhorn_wc(ch=4):
    """ds4_hc_sinkhorn_w over ds4_hc_dots_c partials [t][ch][32]."""
    s = hc_sinkhorn_w().replace('"ds4_hc_sinkhorn_w"', f'"ds4_hc_sinkhorn_wc{ch}"').replace("@ds4_hc_sinkhorn_w(", f"@ds4_hc_sinkhorn_wc{ch}(")
    s = s.replace("%dv = buffer.view %dots[%o0] : buffer -> view<[%t]x32xf32>", f"%dv = buffer.view %dots[%o0] : buffer -> view<[%t]x{ch}x32xf32>")
    for name, idx in (("ssq", "%c24"), ("d", "%lane"), ("dc", "%ci")):
        old = f"%{name} = view.load %dv[%tok, {idx}] : view<[%t]x32xf32> -> f32"
        assert old in s, old
        loads = " ".join(f"%{name}_k{k} = view.load %dv[%tok, %ck{k}, {idx}] : view<[%t]x{ch}x32xf32> -> f32" for k in range(ch))
        adds, cur = [], f"%{name}_k0"
        for k in range(1, ch):
            adds.append(f"%{name}_a{k} = scalar.addf {cur}, %{name}_k{k} : f32")
            cur = f"%{name}_a{k}"
        s = s.replace(old, f"{loads} {' '.join(adds)} %{name} = scalar.addf {cur}, %zf0 : f32")
    s = s.replace("  %tok_r = kernel.workgroup.id<x>", "  " + " ".join(f"%ck{k} = index.constant {k} : index" for k in range(ch)) + " %zf0 = scalar.constant 0.0 : f32\n  %tok_r = kernel.workgroup.id<x>", 1)
    return s


def hc_dots1():
    """grid (t): one workgroup per token reads x[t] once; dots[t][r] = dot(fn[r], x[t]) (r < 24), dots[t][24] = sum x^2."""
    W = HC * H
    per = W // WG
    parts = []
    for r in range(MIXN + 1):
        if r < MIXN:
            parts.append(f"""  %cr{r} = index.constant {r} : index
  %fr{r} = vector.load %fv[%cr{r}, %li, %c0] : view<{MIXN}x{WG}x{per}xf32> -> vector<{per}xf32>
{_dot(f"%fr{r}", "%xx", per, f"d{r}")}""")
        else:
            parts.append(_dot("%xx", "%xx", per, f"d{r}"))
        parts.append(_wave_sum(f"%d{r}", f"w{r}"))
    stores = "".join(f"    view.store %w{r}, %lw[%wave, %cr{r}] : f32, view<8x32xf32>\n" for r in range(MIXN)) + \
        f"    %cr{MIXN} = index.constant {MIXN} : index\n    view.store %w{MIXN}, %lw[%wave, %cr{MIXN}] : f32, view<8x32xf32>\n"
    return f"""
kernel.def target(@x3_w32) export("ds4_hc_dots1") @ds4_hc_dots1(%t: index) {{
  %c1 = index.constant 1 : index %cwg = index.constant {WG} : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%cwg, %c1, %c1) : index
}} launch(%x_arg: buffer, %fn_arg: buffer, %dots_arg: buffer, %t_arg: index) {{
  %x, %fn, %dots = buffer.assume.noalias %x_arg, %fn_arg, %dots_arg : buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c8 = index.constant 8 : index %c1 = index.constant 1 : index %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32
  %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32 %i4 = scalar.constant 4 : i32 %i8 = scalar.constant 8 : i32
  %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, {WG - 1})] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, {WG // 32 - 1})] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x{WG}x{per}xf32>
  %fv = buffer.view %fn[%o0] : buffer -> view<{MIXN}x{WG}x{per}xf32>
  %xx = vector.load %xv[%tok, %li, %c0] : view<[%t]x{WG}x{per}xf32> -> vector<{per}xf32>
{"".join(parts)}  %ol = index.constant 1024 : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %lw = buffer.view %lds[%o0] : buffer -> view<8x32xf32>
  %l0 = index.cmp eq, %lane, %c0 : index
  scf.if %l0 {{
{stores}  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %c25 = index.constant {MIXN + 1} : index
  %fin = index.cmp ult, %li, %c25 : index
  scf.if %fin {{
    %lic = index.assume %li [range(%li, 0, {MIXN})] : index
    %tot = scf.for %wv = [%c0 to %c8 step %c1](%acc = %zf : f32) -> (f32) {{
      %v = view.load %lw[%wv, %lic] : view<8x32xf32> -> f32
      %na = scalar.addf %acc, %v : f32
      scf.yield %na : f32
    }}
    %dv = buffer.view %dots[%o0] : buffer -> view<[%t]x32xf32>
    view.store %tot, %dv[%tok, %lic] : f32, view<[%t]x32xf32>
  }}
  kernel.return
}}
"""


def hc_sinkhorn():
    """One wave per token: the 24 dots + sum sq of ds4_hc_dots -> pre / post / comb (same math as hc_mix)."""
    body = _sinkhorn().replace("view.load %lr[", "view.load %dvv[%tok, ").replace(" : view<32xf32> -> f32", " : view<[%t]x32xf32> -> f32")
    crs = " ".join(f"%cr{r} = index.constant {r} : index" for r in range(MIXN + 1))
    return f"""
kernel.def target(@x3_w32) export("ds4_hc_sinkhorn") @ds4_hc_sinkhorn(%t: index) {{
  %c1 = index.constant 1 : index %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%dots_arg: buffer, %scale_arg: buffer, %base_arg: buffer, %mix_arg: buffer, %t_arg: index) {{
  %dots, %scale, %base, %mix = buffer.assume.noalias %dots_arg, %scale_arg, %base_arg, %mix_arg : buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c2 = index.constant 2 : index %o0 = index.constant 0 : offset
  {crs}
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %dvv = buffer.view %dots[%o0] : buffer -> view<[%t]x32xf32>
  %l0 = index.cmp eq, %lane, %c0 : index
  scf.if %l0 {{
{body}  }}
  kernel.return
}}
"""


def _xs(v, m, out, ty="f32"):
    return f"  %{out}, %{out}_v = kernel.subgroup.shuffle<xor> {v}, %i{m}, %i32w : {ty}, i32, i32\n"


def hc_sinkhorn_w():
    """One wave per token, lane l < 16 holds comb[l / 4][l % 4]; lanes 0..3 pre, 4..7 post."""
    s = [f"""
kernel.def target(@x3_w32) export("ds4_hc_sinkhorn_w") @ds4_hc_sinkhorn_w(%t: index) {{
  %c1 = index.constant 1 : index %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%dots_arg: buffer, %scale_arg: buffer, %base_arg: buffer, %mix_arg: buffer, %t_arg: index) {{
  %dots, %scale, %base, %mix = buffer.assume.noalias %dots_arg, %scale_arg, %base_arg, %mix_arg : buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index %c4 = index.constant 4 : index %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index %c24 = index.constant 24 : index %o0 = index.constant 0 : offset
  %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32 %i4 = scalar.constant 4 : i32 %i8 = scalar.constant 8 : i32 %i32w = scalar.constant 32 : i32
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %dv = buffer.view %dots[%o0] : buffer -> view<[%t]x32xf32>
  %scv = buffer.view %scale[%o0] : buffer -> view<3xf32> %bv = buffer.view %base[%o0] : buffer -> view<24xf32>
  %mxv = buffer.view %mix[%o0] : buffer -> view<[%t]x32xf32>
  %ssq = view.load %dv[%tok, %c24] : view<[%t]x32xf32> -> f32
  %cW = scalar.constant {float(HC * H)!r} : f32 %eps = scalar.constant {EPS_NORM!r} : f32
  %ms = scalar.divf %ssq, %cW : f32 %mse = scalar.addf %ms, %eps : f32 %rs = scalar.rsqrtf %mse : f32
  %heps = scalar.constant {HC_EPS!r} : f32 %one = scalar.constant 1.0 : f32 %two = scalar.constant 2.0 : f32
  // pre (lanes 0..3) and post (lanes 4..7)
  %l8 = index.cmp ult, %lane, %c8 : index
  scf.if %l8 {{
    %ispre = index.cmp ult, %lane, %c4 : index
    %d = view.load %dv[%tok, %lane] : view<[%t]x32xf32> -> f32 %dm = scalar.mulf %d, %rs : f32
    %si = scf.select %ispre, %c0, %c1 : index
    %sc = view.load %scv[%si] : view<3xf32> -> f32 %b = view.load %bv[%lane] : view<24xf32> -> f32
    %a = scalar.mulf %dm, %sc : f32 %ab = scalar.addf %a, %b : f32 %sg = scalar.logisticf<afn> %ab : f32
    %pre = scalar.addf %sg, %heps : f32 %post = scalar.mulf %sg, %two : f32
    %v = scf.select %ispre, %pre, %post : f32
    view.store %v, %mxv[%tok, %lane] : f32, view<[%t]x32xf32>
  }}
  // comb: lane l < 16 is element (l / 4, l % 4) of mixes[8 + l]
  %lc = index.min %lane, %c16 : index %l15 = index.constant 15 : index %lc2 = index.min %lc, %l15 : index
  %ci = index.add %lc2, %c8 : index
  %dc = view.load %dv[%tok, %ci] : view<[%t]x32xf32> -> f32 %dcm = scalar.mulf %dc, %rs : f32
  %sc2 = view.load %scv[%c2] : view<3xf32> -> f32 %bc = view.load %bv[%ci] : view<24xf32> -> f32
  %ca = scalar.mulf %dcm, %sc2 : f32 %cl = scalar.addf %ca, %bc : f32
"""]
    s.append(_xs("%cl", 1, "m1") + "  %mx1 = scalar.maxnumf %cl, %m1 : f32\n" + _xs("%mx1", 2, "m2") + "  %rmax = scalar.maxnumf %mx1, %m2 : f32\n")
    s.append("  %cd = scalar.subf %cl, %rmax : f32 %ce = scalar.expf<afn> %cd : f32\n")
    s.append(_xs("%ce", 1, "e1") + "  %es1 = scalar.addf %ce, %e1 : f32\n" + _xs("%es1", 2, "e2") + "  %rsum = scalar.addf %es1, %e2 : f32\n")
    s.append("  %cq = scalar.divf %ce, %rsum : f32 %c_0 = scalar.addf %cq, %heps : f32\n")

    def col(src, dst):
        return (_xs(src, 4, f"{dst}a") + f"  %{dst}s1 = scalar.addf {src}, %{dst}a : f32\n" + _xs(f"%{dst}s1", 8, f"{dst}b")
                + f"  %{dst}s2 = scalar.addf %{dst}s1, %{dst}b : f32 %{dst}se = scalar.addf %{dst}s2, %heps : f32 %{dst} = scalar.divf {src}, %{dst}se : f32\n")

    def row(src, dst):
        return (_xs(src, 1, f"{dst}a") + f"  %{dst}s1 = scalar.addf {src}, %{dst}a : f32\n" + _xs(f"%{dst}s1", 2, f"{dst}b")
                + f"  %{dst}s2 = scalar.addf %{dst}s1, %{dst}b : f32 %{dst}se = scalar.addf %{dst}s2, %heps : f32 %{dst} = scalar.divf {src}, %{dst}se : f32\n")
    s.append(col("%c_0", "k0"))
    cur = "%k0"
    for it in range(SINKHORN - 1):
        s.append(row(cur, f"r{it}"))
        s.append(col(f"%r{it}", f"k{it + 1}"))
        cur = f"%k{it + 1}"
    s.append(f"""  %l16 = index.cmp ult, %lane, %c16 : index
  scf.if %l16 {{
    view.store {cur}, %mxv[%tok, %ci] : f32, view<[%t]x32xf32>
  }}
  kernel.return
}}
""")
    return "".join(s)


def router_select_w(topp=TOPP):
    """One wave per token over precomputed scores: 6 rounds of a lane-parallel argmax of score + bias (ties: lower index),
    then lane 0 normalizes and prunes exactly as router()."""
    base = router(topp)
    i = base.index("    %t01 = scalar.addf %sc0, %sc1")
    j = base.index("  kernel.return", i)
    tail = base[i:j].replace("\n  }\n", "\n")
    rounds = []
    for k in range(KU):
        rounds.append(f"""  %bm{k}, %bi{k} = scf.for %q = [%c0 to %c12 step %c1y](%m = %ninf, %bi = %ce0 : f32, index) -> (f32, index) {{
    %e = index.madd %q, %c32, %lane : index
    %sb = view.load %sbv[%e] : view<{E}xf32> -> f32
    %gt = scalar.cmpf ogt, %sb, %m : f32
    %nm = scf.select %gt, %sb, %m : f32 %nb = scf.select %gt, %e, %bi : index
    scf.yield %nm, %nb : f32, index
  }}
  %bi{k}i = index.cast %bi{k} : index to i32
""" + "".join(f"""  %om{k}_{m}, %om{k}_{m}v = kernel.subgroup.shuffle<xor> {"%bm" + str(k) if m == 1 else f"%rm{k}_{m // 2}"}, %i{m}, %i32w : f32, i32, i32
  %oi{k}_{m}, %oi{k}_{m}v = kernel.subgroup.shuffle<xor> {"%bi" + str(k) + "i" if m == 1 else f"%ri{k}_{m // 2}"}, %i{m}, %i32w : i32, i32, i32
  %gtm{k}_{m} = scalar.cmpf ogt, %om{k}_{m}, {"%bm" + str(k) if m == 1 else f"%rm{k}_{m // 2}"} : f32
  %eqm{k}_{m} = scalar.cmpf oeq, %om{k}_{m}, {"%bm" + str(k) if m == 1 else f"%rm{k}_{m // 2}"} : f32
  %lti{k}_{m} = scalar.cmpi slt, %oi{k}_{m}, {"%bi" + str(k) + "i" if m == 1 else f"%ri{k}_{m // 2}"} : i32
  %eqlt{k}_{m} = scalar.andi %eqm{k}_{m}, %lti{k}_{m} : i1 %tk{k}_{m} = scalar.ori %gtm{k}_{m}, %eqlt{k}_{m} : i1
  %rm{k}_{m} = scf.select %tk{k}_{m}, %om{k}_{m}, {"%bm" + str(k) if m == 1 else f"%rm{k}_{m // 2}"} : f32
  %ri{k}_{m} = scf.select %tk{k}_{m}, %oi{k}_{m}, {"%bi" + str(k) + "i" if m == 1 else f"%ri{k}_{m // 2}"} : i32
""" for m in (1, 2, 4, 8, 16)) + f"""  %pk{k}r = index.cast %ri{k}_16 : i32 to index %pk{k} = index.assume %pk{k}r [range(%pk{k}r, 0, {E - 1})] : index
  %sc{k} = view.load %sv[%pk{k}] : view<{E}xf32> -> f32
  %l0r{k} = index.cmp eq, %lane, %c0 : index
  scf.if %l0r{k} {{
    view.store %ninf, %sbv[%pk{k}] : f32, view<{E}xf32>
  }}
""")
    return f"""
kernel.def target(@x3_w32) export("ds4_router_select_w") @ds4_router_select_w(%t: index) {{
  %c1 = index.constant 1 : index %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%scores_arg: buffer, %bias_arg: buffer, %idx_arg: buffer, %wts_arg: buffer, %t_arg: index) {{
  %scores, %bias, %idx, %wts = buffer.assume.noalias %scores_arg, %bias_arg, %idx_arg, %wts_arg : buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c1y = index.constant 1 : index %c12 = index.constant 12 : index %c32 = index.constant 32 : index
  %ce0 = index.constant 0 : index %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32
  %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32 %i4 = scalar.constant 4 : i32
  %i8 = scalar.constant 8 : i32 %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32
  %ninf = scalar.constant -3.0e38 : f32
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %ol = index.constant {2 * E * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %sv = buffer.view %lds[%o0] : buffer -> view<{E}xf32>
  %osb = index.constant {E * 4} : offset %sbv = buffer.view %lds[%osb] : buffer -> view<{E}xf32>
  %scg = buffer.view %scores[%o0] : buffer -> view<[%t]x{E}xf32>
  %bv = buffer.view %bias[%o0] : buffer -> view<{E}xf32>
  scf.for %q = [%c0 to %c12 step %c1y] {{
    %e = index.madd %q, %c32, %lane : index
    %sx = view.load %scg[%tok, %e] : view<[%t]x{E}xf32> -> f32 %bb = view.load %bv[%e] : view<{E}xf32> -> f32
    %sbx = scalar.addf %sx, %bb : f32
    view.store %sx, %sv[%e] : f32, view<{E}xf32>
    view.store %sbx, %sbv[%e] : f32, view<{E}xf32>
  }}
{"".join(rounds)}  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    %iv = buffer.view %idx[%o0] : buffer -> view<[%t]x{KU}xi32>
    %wtv = buffer.view %wts[%o0] : buffer -> view<[%t]x{KU}xf32>
{tail}  }}
  kernel.return
}}
"""


def add():
    """ds4_add(t)(y f32 [t][H], s f32 [t][H], t): y += s."""
    return _k("ds4_add", [("y", "buffer"), ("s", "buffer"), ("t", "index")], f"""  %yv = buffer.view %y[%o0] : buffer -> view<[%t]x{WG}x{H // WG}xf32> %sv = buffer.view %s[%o0] : buffer -> view<[%t]x{WG}x{H // WG}xf32>
  %a = vector.load %yv[%tok, %li, %c0] : view<[%t]x{WG}x{H // WG}xf32> -> vector<{H // WG}xf32> %b = vector.load %sv[%tok, %li, %c0] : view<[%t]x{WG}x{H // WG}xf32> -> vector<{H // WG}xf32>
  %r = vector.addf %a, %b : vector<{H // WG}xf32>
  vector.store %r, %yv[%tok, %li, %c0] : vector<{H // WG}xf32>, view<[%t]x{WG}x{H // WG}xf32>
""")


def swiglu():
    """Shared-expert activation: a[t][2304] = silu(min(g, L)) * clamp(u, -L, L) (gen_moert act's math without the routing
    weight and rotations). grid ceil(t * 2304 / 1024), 4 elements per thread."""
    from gen_moe_x3 import LIMIT, I
    return f"""
kernel.def target(@x3_w32) export("ds4_swiglu") @ds4_swiglu(%t: index) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index %cpb = index.constant {I // 4} : index
  %tot = index.mul %t, %cpb : index %c255 = index.constant 255 : index %tp = index.add %tot, %c255 : index
  %wgs = index.div %tp, %c256 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%g_arg: buffer, %u_arg: buffer, %a_arg: buffer, %t_arg: index) {{
  %g, %u, %a = buffer.assume.noalias %g_arg, %u_arg, %a_arg : buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c256 = index.constant 256 : index %c4 = index.constant 4 : index %o0 = index.constant 0 : offset
  %cpb = index.constant {I // 4} : index %tot = index.mul %t, %cpb : index
  %wg = kernel.workgroup.id<x> : index %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %q_r = index.madd %wg, %c256, %li : index
  %live = index.cmp ult, %q_r, %tot : index
  scf.if %live {{
    %q = index.assume %q_r [lt(%q_r, %tot)] : index
    %e = index.mul %q, %c4 : index
    %n = index.mul %tot, %c4 : index
    %gv = buffer.view %g[%o0] : buffer -> view<[%n]xf32> %uv = buffer.view %u[%o0] : buffer -> view<[%n]xf32>
    %av = buffer.view %a[%o0] : buffer -> view<[%n]xf32>
    %eb = index.assume %e [range(%e, 0, 67108860)] : index
    %gg = vector.load %gv[%eb] : view<[%n]xf32> -> vector<4xf32>
    %uu = vector.load %uv[%eb] : view<[%n]xf32> -> vector<4xf32>
    %lim = vector.splatf {LIMIT!r} : vector<4xf32> %nlim = vector.splatf {-LIMIT!r} : vector<4xf32>
    %gc = vector.minnumf %gg, %lim : vector<4xf32>
    %uc0 = vector.maxnumf %uu, %nlim : vector<4xf32> %uc = vector.minnumf %uc0, %lim : vector<4xf32>
    %sg = vector.logisticf<afn> %gc : vector<4xf32>
    %sl = vector.mulf %gc, %sg : vector<4xf32>
    %av4 = vector.mulf %sl, %uc : vector<4xf32>
    vector.store %av4, %av[%eb] : vector<4xf32>, view<[%n]xf32>
  }}
  kernel.return
}}
"""


def touch(n):
    """A launch that only names n buffers (one workgroup, returns at once): keeps a parameter in every stage's set when the
    stage itself takes a path that does not read it."""
    args = ", ".join(f"%b{i}: buffer" for i in range(n))
    return f"""
kernel.def target(@x3_w32) export("ds4_touch{n}") @ds4_touch{n}(%t: index) {{
  %c1 = index.constant 1 : index %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch({args}, %t_arg: index) {{
  kernel.return
}}
"""


def router_scores():
    """grid (t, 48): workgroup (t, g) scores rows 8 g .. 8 g + 7 (one per wave) -> sqrt(softplus) into scores [t][384]."""
    per = H // 32
    return f"""
kernel.def target(@x3_w32) export("ds4_router_scores") @ds4_router_scores(%t: index) {{
  %c1 = index.constant 1 : index %c48 = index.constant 48 : index %cwg = index.constant {WG} : index
  kernel.launch.config workgroups(%t, %c48, %c1) workgroup_size(%cwg, %c1, %c1) : index
}} launch(%h_arg: buffer, %w_arg: buffer, %sc_arg: buffer, %t_arg: index) {{
  %h, %w, %sc = buffer.assume.noalias %h_arg, %w_arg, %sc_arg : buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c8 = index.constant 8 : index %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32
  %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32 %i4 = scalar.constant 4 : i32 %i8 = scalar.constant 8 : i32
  %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %g_r = kernel.workgroup.id<y> : index %g = index.assume %g_r [range(%g_r, 0, 47)] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, 7)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %row = index.madd %g, %c8, %wave : index
  %hv = buffer.view %h[%o0] : buffer -> view<[%t]x32x{per}xf32>
  %xx = vector.load %hv[%tok, %lane, %c0] : view<[%t]x32x{per}xf32> -> vector<{per}xf32>
  %wv = buffer.view %w[%o0] : buffer -> view<{E}x32x{per}xbf16>
  %wr16 = vector.load %wv[%row, %lane, %c0] : view<{E}x32x{per}xbf16> -> vector<{per}xbf16>
  %wr = vector.extf %wr16 : vector<{per}xbf16> to vector<{per}xf32>
{_dot("%wr", "%xx", per, "dd")}{_wave_sum("%dd", "rs")}  %f1 = scalar.constant 1.0 : f32 %f20 = scalar.constant 20.0 : f32
{gx.softplus("%rs", "%sp")}  %sq = scalar.sqrtf %sp : f32
  %l0 = index.cmp eq, %lane, %c0 : index
  scf.if %l0 {{
    %sv = buffer.view %sc[%o0] : buffer -> view<[%t]x{E}xf32>
    view.store %sq, %sv[%tok, %row] : f32, view<[%t]x{E}xf32>
  }}
  kernel.return
}}
"""


def router_select_k(topp=TOPP):
    """Per token: router()'s selection over precomputed sqrt(softplus) scores (ds4_router_scores) instead of its own GEMV."""
    import re as _re
    src = router(topp).replace('"ds4_router_topp"', '"ds4_router_select"').replace("@ds4_router_topp(", "@ds4_router_select(")
    src = src.replace('"ds4_router"', '"ds4_router_select"').replace("@ds4_router(", "@ds4_router_select(")
    a = src.index("  scf.for %ri = [%c0 to %crw step %c1y] {")
    b = src.index("  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)", a)
    copy = f"""  %scg = buffer.view %w[%o0] : buffer -> view<[%t]x{E}xf32>
  %cEc = index.constant {E} : index %c256c = index.constant 256 : index
  scf.for %ei = [%li to %cEc step %c256c] {{
    %sx = view.load %scg[%tok, %ei] : view<[%t]x{E}xf32> -> f32
    view.store %sx, %sv[%ei] : f32, view<{E}xf32>
  }}
"""
    src = src[:a] + copy + src[b:]
    # scores are already sqrt(softplus): keep them, only form score + bias
    src = _re.sub(r"      %big = scalar\.cmpf ogt, %lg, %f20 : f32\n.*?      view\.store %sq, %sv\[%e\] : f32, view<\d+xf32>\n",
                  "      %sq = scalar.addf %lg, %zf : f32\n", src, flags=_re.S)
    return src


def library():
    return TGT + embed() + hc_mix() + hc_pre() + hc_post() + router(None) + router() + hc_dots() + hc_dots1() + hc_sinkhorn() + router_scores() + \
        router_select_k(TOPP) + hc_sinkhorn_w() + router_select_w() + hc_dots_c() + hc_sinkhorn_wc() + swiglu() + add() + touch(1) + touch(9) + touch(16)
