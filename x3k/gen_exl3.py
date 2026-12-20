"""EXL3 mul1 kernels for gfx1151 (hrx-loom 0.3.0).

Format (exllamav3, verified in ds4/check_exl3.py): weight [K, N] in 16x16 tiles, trellis [K/16][N/16][8*k2] u16,
k2 = 2 * bits (+1 at a half-integer rate). Tile t-th state = the 16 bits of the tile's big-endian bit ring that end at
((t + 1) * k2 >> 1) + 128 * k2; value = (bytesum(state * 0x83DCD12D) - 510) * fp16(0x1eee); storage order t maps to tile
(row, col) through the tensor-core permutation. y = svh * H128(H128(x * suh) @ W) / 128, H128 unnormalized Sylvester.

Kernels (static N, K, k2, M = tokens):
  x3_act_k{K}_m{M}(x f32 [M][K], suh f16 [K], xr f32 [M][K])                     x' = H128(x * suh) / sqrt(128)
  x3_mv_n{N}_k{K}_r{k2}_m{M}_s{S}(xr, w trellis, svh f16 [N], y f32 [M][N] | part f32 [S][M][N])
  x3_epi_n{N}_m{M}_s{S}(part, svh, y)                                            y = svh * H128(sum_s part) / sqrt(128)
Lane L of the wave owning n-tile nt decodes storage values 8L..8L+7: rows (L%4)*2 + {0, 1, 8, 9}, columns L/4 and L/4 + 8.
"""

HAD = 0.088388347648
KINV = 0.00676727294921875  # fp16 0x1eee
MUL1 = 0x83DCD12D
WAVES = 8


def target():
    return "amdgpu.target<gfx11-generic> @x3_w32 {subgroup_size = 32}\n"


def target64():
    return "amdgpu.target<gfx11-generic> @x3_w64 {subgroup_size = 64}\n"


def to_w64(text):
    """A wave32 kernel text run on wave64 hardware waves: each 64-lane wave is two virtual 32-lane waves (lanes and
    waves numbered as in wave32; the kernels shuffle only within 32 lanes)."""
    assert CONSTS in text
    return text.replace("kernel.def target(@x3_w32)", "kernel.def target(@x3_w64)").replace("@x3_hash32(", "@x3_hash64(").replace(CONSTS, CONSTS64)


def softplus(x, out, ind="  ", ty="f32"):
    """%out = log(1 + exp(x)). Below -4 its series in exp(x): 1 + exp(x) rounds to 1 from -17 on, and expert weights that are all 0 normalize to NaN.
    Never 0: at least 1e-36."""
    v, o = ty != "f32", out[1:]
    d = "vector" if v else "scalar"
    k = lambda n, c: f"%{o}_{n} = " + (f"vector.splatf {c!r} : {ty}" if v else f"scalar.constant {c!r} : f32")
    m = f" -> {ty.replace('f32', 'i1')}" if v else ""
    sel = "vector.select" if v else "scf.select"
    return (f"{ind}{k('one', 1.0)} {k('half', 0.5)} {k('third', 1 / 3)} {k('hi', 20.0)} {k('lo', -4.0)} {k('tiny', 1e-36)}\n"
            f"{ind}%{o}_e = {d}.expf<afn> {x} : {ty} %{o}_e1 = {d}.addf %{o}_e, %{o}_one : {ty} %{o}_l = {d}.logf<afn> %{o}_e1 : {ty}\n"
            f"{ind}%{o}_s0 = {d}.mulf %{o}_e, %{o}_third : {ty} %{o}_s1 = {d}.subf %{o}_half, %{o}_s0 : {ty} %{o}_s2 = {d}.mulf %{o}_e, %{o}_s1 : {ty}\n"
            f"{ind}%{o}_s3 = {d}.subf %{o}_one, %{o}_s2 : {ty} %{o}_s4 = {d}.mulf %{o}_e, %{o}_s3 : {ty}\n"
            f"{ind}%{o}_big = {d}.cmpf ogt, {x}, %{o}_hi : {ty}{m} %{o}_neg = {d}.cmpf olt, {x}, %{o}_lo : {ty}{m}\n"
            f"{ind}%{o}_a = {sel} %{o}_big, {x}, %{o}_l : {ty} %{o}_b = {sel} %{o}_neg, %{o}_s4, %{o}_a : {ty} {out} = {d}.maxnumf %{o}_b, %{o}_tiny : {ty}\n")


def _h128(v, out, lane):
    """%out = H128 of the wave's 128 values (lane holds 4 consecutive: %v vector<4xf32>), times 1/sqrt(128)."""
    t = "vector<4xf32>"
    s = f"""  %{out}_e0 = vector.extract {v}[%c0] : {t} -> f32 %{out}_e1 = vector.extract {v}[%c1] : {t} -> f32
  %{out}_e2 = vector.extract {v}[%c2] : {t} -> f32 %{out}_e3 = vector.extract {v}[%c3] : {t} -> f32
  %{out}_a0 = scalar.addf %{out}_e0, %{out}_e1 : f32 %{out}_a1 = scalar.subf %{out}_e0, %{out}_e1 : f32
  %{out}_a2 = scalar.addf %{out}_e2, %{out}_e3 : f32 %{out}_a3 = scalar.subf %{out}_e2, %{out}_e3 : f32
  %{out}_b0 = scalar.addf %{out}_a0, %{out}_a2 : f32 %{out}_b2 = scalar.subf %{out}_a0, %{out}_a2 : f32
  %{out}_b1 = scalar.addf %{out}_a1, %{out}_a3 : f32 %{out}_b3 = scalar.subf %{out}_a1, %{out}_a3 : f32
  %{out}_v0 = vector.from_elements %{out}_b0, %{out}_b1, %{out}_b2, %{out}_b3 : {t}
  %{out}_l32 = index.cast {lane} : index to i32
"""
    cur = f"%{out}_v0"
    for i, m in enumerate((1, 2, 4, 8, 16)):
        s += f"""  %{out}_p{m}, %{out}__{m} = kernel.subgroup.shuffle<xor> {cur}, %i{m}, %i32w : {t}, i32, i32
  %{out}_k{m} = scalar.andi %{out}_l32, %i{m} : i32 %{out}_h{m} = scalar.cmpi ne, %{out}_k{m}, %i0 : i32
  %{out}_s{m} = vector.splat %{out}_h{m} : vector<4xi1>
  %{out}_ua{m} = vector.addf {cur}, %{out}_p{m} : {t} %{out}_ub{m} = vector.subf %{out}_p{m}, {cur} : {t}
  %{out}_v{i + 1} = vector.select %{out}_s{m}, %{out}_ub{m}, %{out}_ua{m} : {t}
"""
        cur = f"%{out}_v{i + 1}"
    s += f"""  %{out}_hs = vector.splatf {HAD!r} : {t}
  %{out} = vector.mulf {cur}, %{out}_hs : {t}
"""
    return s


CONSTS = """  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index %c4 = index.constant 4 : index %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index %c32 = index.constant 32 : index %c128 = index.constant 128 : index
  %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32 %i4 = scalar.constant 4 : i32
  %i8 = scalar.constant 8 : i32 %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32
  %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, 7)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
"""
CONSTS64 = CONSTS.replace("""  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, 7)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
""", """  %hw_r = kernel.subgroup.id : index %hw = index.assume %hw_r [range(%hw_r, 0, 3)] : index
  %hl_r = kernel.subgroup.lane.id : index %hl = index.assume %hl_r [range(%hl_r, 0, 63)] : index
  %hl_h = index.div %hl, %c32 : index %wave_v = index.madd %hw, %c2, %hl_h : index
  %wave = index.assume %wave_v [range(%wave_v, 0, 7)] : index
  %lane_v = index.rem %hl, %c32 : index %lane = index.assume %lane_v [range(%lane_v, 0, 31)] : index
""")


def act(k, m):
    blocks = m * k // 128
    wgs = (blocks + WAVES - 1) // WAVES
    name = f"x3_act_k{k}_m{m}"
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}() {{
  %c1 = index.constant 1 : index %cw = index.constant {wgs} : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%cw, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%x_arg: buffer, %suh_arg: buffer, %xr_arg: buffer) {{
  %x, %suh, %xr = buffer.assume.noalias %x_arg, %suh_arg, %xr_arg : buffer, buffer, buffer
{CONSTS}  %wg = kernel.workgroup.id<x> : index
  %blk_r = index.madd %wg, %c8, %wave : index
  %cb = index.constant {blocks} : index
  %live = index.cmp ult, %blk_r, %cb : index
  scf.if %live {{
    %blk = index.assume %blk_r [ge(%blk_r, 0), lt(%blk_r, {blocks})] : index
    %ckb = index.constant {k // 128} : index
    %kb = index.rem %blk, %ckb : index
    %xv = buffer.view %x[%o0] : buffer -> view<{blocks}x32x4xf32>
    %sv = buffer.view %suh[%o0] : buffer -> view<{k // 128}x32x4xf16>
    %ov = buffer.view %xr[%o0] : buffer -> view<{blocks}x32x4xf32>
    %xin = vector.load %xv[%blk, %lane, %c0] : view<{blocks}x32x4xf32> -> vector<4xf32>
    %s16 = vector.load %sv[%kb, %lane, %c0] : view<{k // 128}x32x4xf16> -> vector<4xf16>
    %s32 = vector.extf %s16 : vector<4xf16> to vector<4xf32>
    %xs = vector.mulf %xin, %s32 : vector<4xf32>
{_h128("%xs", "hx", "%lane")}    vector.store %hx, %ov[%blk, %lane, %c0] : vector<4xf32>, view<{blocks}x32x4xf32>
  }}
  kernel.return
}}
"""


def _dj(k2, j):
    return (j * k2 + (j & 1)) // 2


def _decode8(k2, ind):
    """States and values of the lane's 8 tile values from words %w0..%w2 at bit offset %off (i32)."""
    s = [f"{ind}%a64h = scalar.extui %w0 : i32 to i64 %a64l = scalar.extui %w1 : i32 to i64 %b64l = scalar.extui %w2 : i32 to i64",
         f"{ind}%a64s = scalar.shli %a64h, %l32 : i64 %A = scalar.ori %a64s, %a64l : i64",
         f"{ind}%b64s = scalar.shli %a64l, %l32 : i64 %B = scalar.ori %b64s, %b64l : i64"]
    for j in range(8):
        d = _dj(k2, j)
        s.append(f"{ind}%sp{j} = scalar.addi %off, %d{d} : i32")
        s.append(f"{ind}%useb{j} = scalar.cmpi sgt, %sp{j}, %i48 : i32")
        s.append(f"{ind}%sha{j} = scalar.subi %i48, %sp{j} : i32 %shb{j} = scalar.subi %i80, %sp{j} : i32")
        s.append(f"{ind}%sha64_{j} = scalar.extui %sha{j} : i32 to i64 %shb64_{j} = scalar.extui %shb{j} : i32 to i64")
        s.append(f"{ind}%ra{j} = scalar.shrui %A, %sha64_{j} : i64 %rb{j} = scalar.shrui %B, %shb64_{j} : i64")
        s.append(f"{ind}%rr{j} = scf.select %useb{j}, %rb{j}, %ra{j} : i64")
        s.append(f"{ind}%t{j} = scalar.trunci %rr{j} : i64 to i32 %st{j} = scalar.andi %t{j}, %iffff : i32")
        s.append(f"{ind}%h{j} = scalar.muli %st{j}, %imul : i32")
    s.append(f"{ind}%hv = vector.from_elements %h0, %h1, %h2, %h3, %h4, %h5, %h6, %h7 : vector<8xi32>")
    s.append(f"{ind}%hb = vector.bitcast %hv : vector<8xi32> to vector<32xi8>")
    s.append(f"{ind}%bs = vector.dot4i<u8u8> %hb, %ones8, %zi8 : vector<32xi8>, vector<32xi8>, vector<8xi32>")
    s.append(f"{ind}%bsf = vector.sitofp %bs : vector<8xi32> to vector<8xf32>")
    s.append(f"{ind}%bsc = vector.subf %bsf, %v510 : vector<8xf32>")
    s.append(f"{ind}%val = vector.mulf %bsc, %vkinv : vector<8xf32>")
    return "\n".join(s) + "\n"


def mv(n, k, k2, m, splits=1, pipe=""):
    assert n % 128 == 0 and k % 16 == 0
    tk, tn, tw = k // 16, n // 16, 4 * k2
    per = (tk + splits - 1) // splits
    name = f"x3_mv_n{n}_k{k}_r{k2}_m{m}_s{splits}"
    out_t = f"view<{m}x{n}xf32>" if splits == 1 else f"view<{splits}x{m}x{n}xf32>"
    accs = ", ".join(f"%ia{t}_0 = %zf, %ia{t}_1 = %zf" for t in range(m))
    acct = ", ".join(["f32"] * (2 * m))
    body = []
    for t in range(m):
        body.append(f"""        %xa{t} = vector.load %xv[%c{t}k, %kt, %r0] : view<{m}x{tk}x16xf32> -> vector<2xf32>
        %xb{t} = vector.load %xv[%c{t}k, %kt, %r2] : view<{m}x{tk}x16xf32> -> vector<2xf32>
        %xq{t} = vector.concat<0> %xa{t}, %xb{t} : vector<2xf32>, vector<2xf32> -> vector<4xf32>
        %xx{t} = vector.concat<0> %xq{t}, %xq{t} : vector<4xf32>, vector<4xf32> -> vector<8xf32>
        %pr{t} = vector.mulf %xx{t}, %val : vector<8xf32>
        %plo{t} = vector.slice %pr{t}[0] : vector<8xf32> -> vector<4xf32>
        %phi{t} = vector.slice %pr{t}[4] : vector<8xf32> -> vector<4xf32>
        %slo{t} = vector.reduce<addf> %plo{t}, %ia{t}_0 : vector<4xf32>, f32
        %shi{t} = vector.reduce<addf> %phi{t}, %ia{t}_1 : vector<4xf32>, f32""")
    yields = ", ".join(f"%slo{t}, %shi{t}" for t in range(m))
    res = ", ".join(f"%acc{t}_0, %acc{t}_1" for t in range(m))
    red = []
    for t in range(m):
        for c in (0, 1):
            a = f"%acc{t}_{c}"
            for sh in (1, 2):
                red.append(f"  %q{t}_{c}_{sh}, %_q{t}_{c}_{sh} = kernel.subgroup.shuffle<xor> {a}, %i{sh}, %i32w : f32, i32, i32")
                red.append(f"  %s{t}_{c}_{sh} = scalar.addf {a}, %q{t}_{c}_{sh} : f32")
                a = f"%s{t}_{c}_{sh}"
            red.append(f"  %fin{t}_{c} = scalar.addf {a}, %zf : f32")
    stores = []
    for t in range(m):
        stores.append(f"    view.store %fin{t}_0, %lv[%c{t}k, %col0] : f32, view<{m}x128xf32>")
        stores.append(f"    view.store %fin{t}_1, %lv[%c{t}k, %col1] : f32, view<{m}x128xf32>")
    tconsts = " ".join(f"%c{t}k = index.constant {t} : index" for t in range(m))
    epi = ""
    if splits == 1:
        epi = f"""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %ep = index.cmp ult, %wave, %cm : index
  scf.if %ep {{
    %e4 = vector.load %lv4[%wave, %lane, %c0] : view<{m}x32x4xf32> -> vector<4xf32>
    %svv = buffer.view %svh[%o0] : buffer -> view<{n // 128}x32x4xf16>
    %sv16 = vector.load %svv[%nb, %lane, %c0] : view<{n // 128}x32x4xf16> -> vector<4xf16>
    %sv32 = vector.extf %sv16 : vector<4xf16> to vector<4xf32>
{_h128("%e4", "ho", "%lane")}    %yo = vector.mulf %ho, %sv32 : vector<4xf32>
    %yv = buffer.view %y[%o0] : buffer -> view<{m}x{n // 128}x32x4xf32>
    vector.store %yo, %yv[%wave, %nb, %lane, %c0] : vector<4xf32>, view<{m}x{n // 128}x32x4xf32>
  }}
"""
    else:
        epi = f"""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %ep = index.cmp ult, %wave, %cm : index
  scf.if %ep {{
    %e4 = vector.load %lv4[%wave, %lane, %c0] : view<{m}x32x4xf32> -> vector<4xf32>
    %pv = buffer.view %y[%o0] : buffer -> view<{splits}x{m}x{n // 128}x32x4xf32>
    vector.store %e4, %pv[%ks, %wave, %nb, %lane, %c0] : vector<4xf32>, view<{splits}x{m}x{n // 128}x32x4xf32>
  }}
"""
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}() {{
  %c1 = index.constant 1 : index %cn = index.constant {n // 128} : index %cs = index.constant {splits} : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%cn, %cs, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%xr_arg: buffer, %w_arg: buffer, %svh_arg: buffer, %y_arg: buffer) {{
  %xr, %w, %svh, %y = buffer.assume.noalias %xr_arg, %w_arg, %svh_arg, %y_arg : buffer, buffer, buffer, buffer
{CONSTS}  {tconsts} %cm = index.constant {m} : index
  %i48 = scalar.constant 48 : i32 %i80 = scalar.constant 80 : i32 %iffff = scalar.constant 65535 : i32
  %imul = scalar.constant {MUL1 - (1 << 32)} : i32 %l32 = scalar.constant 32 : i64
  %ones8 = vector.splati 1 : vector<32xi8> %zi8 = vector.splati 0 : vector<8xi32>
  %v510 = vector.splatf 510.0 : vector<8xf32> %vkinv = vector.splatf {KINV!r} : vector<8xf32>
{chr(10).join(f"  %d{d} = scalar.constant {d} : i32" for d in sorted({_dj(k2, j) for j in range(8)}))}
  %nb_r = kernel.workgroup.id<x> : index %nb = index.assume %nb_r [range(%nb_r, 0, {n // 128 - 1})] : index
  %ks_r = kernel.workgroup.id<y> : index %ks = index.assume %ks_r [range(%ks_r, 0, {splits - 1})] : index
  %nt = index.madd %nb, %c8, %wave : index
  %l4 = index.rem %lane, %c4 : index %ld4 = index.div %lane, %c4 : index
  %r0 = index.mul %l4, %c2 : index %r2 = index.add %r0, %c8 : index
  %col0 = index.madd %wave, %c16, %ld4 : index %col1 = index.add %col0, %c8 : index
  %li = index.cast %lane : index to i32
  %first_a = scalar.muli %li, %ik2x4 : i32
  %first = scalar.addi %first_a, %ifirst0 : i32
  %wd = scalar.shrui %first, %i5 : i32 %off = scalar.andi %first, %i31 : i32
  %wdi = index.cast %wd : i32 to index
  %wo0 = index.rem %wdi, %ctw : index %wo1p = index.add %wdi, %c1 : index %wo1 = index.rem %wo1p, %ctw : index
  %wo2p = index.add %wdi, %c2 : index %wo2 = index.rem %wo2p, %ctw : index
  %wv = buffer.view %w[%o0] : buffer -> view<{tk}x{tn}x{tw}xi32>
  %xv = buffer.view %xr[%o0] : buffer -> view<{m}x{tk}x16xf32>
  %kt0 = index.mul %ks, %cper : index
  %kt1_r = index.add %kt0, %cper : index %kt1 = index.min %kt1_r, %ctk : index
  {res} = scf.for %kt_r = [%kt0 to %kt1 step %c1]({accs} : {acct}) -> ({acct}){pipe} {{
        %kt = index.assume %kt_r [range(%kt_r, 0, {tk - 1})] : index
        %w0 = view.load %wv[%kt, %nt, %wo0] : view<{tk}x{tn}x{tw}xi32> -> i32
        %w1 = view.load %wv[%kt, %nt, %wo1] : view<{tk}x{tn}x{tw}xi32> -> i32
        %w2 = view.load %wv[%kt, %nt, %wo2] : view<{tk}x{tn}x{tw}xi32> -> i32
{_decode8(k2, "        ")}{chr(10).join(body)}
        scf.yield {yields} : {acct}
  }}
{chr(10).join(red)}
  %ol = index.constant {m * 128 * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %lv = buffer.view %lds[%o0] : buffer -> view<{m}x128xf32>
  %lv4 = buffer.view %lds[%o0] : buffer -> view<{m}x32x4xf32>
  %w0l = index.cmp eq, %l4, %c0 : index
  scf.if %w0l {{
{chr(10).join(stores)}
  }}
{epi}  kernel.return
}}
""".replace("%ik2x4", f"%ik2x4").replace(
        "  %nb_r", f"  %ik2x4 = scalar.constant {4 * k2} : i32 %ifirst0 = scalar.constant {k2 // 2 - 16 + 128 * k2} : i32\n"
        f"  %i5 = scalar.constant 5 : i32 %i31 = scalar.constant 31 : i32 %ctw = index.constant {tw} : index\n"
        f"  %cper = index.constant {per} : index %ctk = index.constant {tk} : index\n  %nb_r", 1)


C_HI, C_LO = MUL1 >> 16, MUL1 & 0xFFFF


def _window(d, ind, j):
    """%st{j} = stream bits [d, d + 16) (MSB first) of %hi:%mid:%lo (i32 each), d a constant."""
    m = "%iffff"
    if d <= 16:
        return f"{ind}%ws{j} = scalar.shrui %hi, %ic{16 - d} : i32 %st{j} = scalar.andi %ws{j}, {m} : i32\n"
    if d < 32:
        return (f"{ind}%wa{j} = scalar.shli %hi, %ic{d - 16} : i32 %wb{j} = scalar.shrui %mid, %ic{48 - d} : i32\n"
                f"{ind}%wc{j} = scalar.ori %wa{j}, %wb{j} : i32 %st{j} = scalar.andi %wc{j}, {m} : i32\n")
    if d <= 48:
        return f"{ind}%ws{j} = scalar.shrui %mid, %ic{48 - d} : i32 %st{j} = scalar.andi %ws{j}, {m} : i32\n"
    if d < 64:
        return (f"{ind}%wa{j} = scalar.shli %mid, %ic{d - 48} : i32 %wb{j} = scalar.shrui %lo, %ic{80 - d} : i32\n"
                f"{ind}%wc{j} = scalar.ori %wa{j}, %wb{j} : i32 %st{j} = scalar.andi %wc{j}, {m} : i32\n")
    return f"{ind}%ws{j} = scalar.shrui %lo, %ic{80 - d} : i32 %st{j} = scalar.andi %ws{j}, {m} : i32\n"


def _shift_consts(k2):
    need = set()
    for j in range(8):
        d = _dj(k2, j)
        if d <= 16:
            need.add(16 - d)
        elif d < 32:
            need |= {d - 16, 48 - d}
        elif d <= 48:
            need.add(48 - d)
        elif d < 64:
            need |= {d - 48, 80 - d}
        else:
            need.add(80 - d)
    return " ".join(f"%ic{c} = scalar.constant {c} : i32" for c in sorted(need))


def _decode8_v2(k2, ind):
    """%sum: vector<8xf32> byte sums (0..1020) of the lane's 8 values from words %w0..2 aligned by %off (i64)."""
    s = [f"{ind}%a64h = scalar.extui %w0 : i32 to i64 %a64l = scalar.extui %w1 : i32 to i64 %b64l = scalar.extui %w2 : i32 to i64",
         f"{ind}%a64s = scalar.shli %a64h, %l32 : i64 %A = scalar.ori %a64s, %a64l : i64",
         f"{ind}%b64s = scalar.shli %a64l, %l32 : i64 %B = scalar.ori %b64s, %b64l : i64",
         f"{ind}%As = scalar.shli %A, %off64 : i64 %Bs = scalar.shli %B, %off64 : i64",
         f"{ind}%Ah = scalar.shrui %As, %l32 : i64 %Bh = scalar.shrui %Bs, %l32 : i64",
         f"{ind}%hi = scalar.trunci %Ah : i64 to i32 %mid = scalar.trunci %Bh : i64 to i32 %lo = scalar.shli %w2, %off : i32"]
    out = "\n".join(s) + "\n"
    for j in range(8):
        out += _window(_dj(k2, j), ind, j)
        out += (f"{ind}%mh{j} = scalar.muli %st{j}, %chi : i32 %ml{j} = scalar.muli %st{j}, %clo : i32\n"
                f"{ind}%mhs{j} = scalar.shli %mh{j}, %ic16x : i32 %h{j} = scalar.addi %mhs{j}, %ml{j} : i32\n")
    out += "\n".join([
        f"{ind}%hv = vector.from_elements %h0, %h1, %h2, %h3, %h4, %h5, %h6, %h7 : vector<8xi32>",
        f"{ind}%hb = vector.bitcast %hv : vector<8xi32> to vector<32xi8>",
        f"{ind}%bs = vector.dot4i<u8u8> %hb, %ones8, %zi8 : vector<32xi8>, vector<32xi8>, vector<8xi32>",
        f"{ind}%val = vector.sitofp %bs : vector<8xi32> to vector<8xf32>"]) + "\n"
    return out


def mv2(n, k, k2, m, splits=1):
    """mv with the v2 decode (one funnel shift per tile, constant windows, 24-bit multiplies, offset folded out):
    y'_c = K_INV * (sum_k x_k s_kc - 510 sum_k x_k). Same name pattern with _v2; same args and outputs as mv."""
    src = mv(n, k, k2, m, splits)
    name = f"x3_mv_n{n}_k{k}_r{k2}_m{m}_s{splits}"
    src = src.replace(f'"{name}"', f'"{name}_v2"').replace(f"@{name}(", f"@{name}_v2(")
    a = src.index("        %a64h = scalar.extui")
    b = src.index("        %val = vector.mulf %bsc, %vkinv : vector<8xf32>\n") + len("        %val = vector.mulf %bsc, %vkinv : vector<8xf32>\n")
    src = src[:a] + _decode8_v2(k2, "        ") + src[b:]
    consts = (f"  {_shift_consts(k2)} %ic16x = scalar.constant 16 : i32\n"
              f"  %chi = scalar.constant {C_HI} : i32 %clo = scalar.constant {C_LO} : i32\n"
              f"  %off64 = scalar.extui %off : i32 to i64\n")
    src = src.replace("  %wdi = index.cast %wd : i32 to index\n", "  %wdi = index.cast %wd : i32 to index\n" + consts, 1)
    # per-token running sum of x over the lane's 4 rows, reduced like the column sums, folds out the -510 offset
    for t in range(m):
        src = src.replace(f"%ia{t}_0 = %zf, %ia{t}_1 = %zf", f"%ia{t}_0 = %zf, %ia{t}_1 = %zf, %ix{t} = %zf", 1)
        src = src.replace(f"        %shi{t} = vector.reduce<addf> %phi{t}, %ia{t}_1 : vector<4xf32>, f32",
                          f"        %shi{t} = vector.reduce<addf> %phi{t}, %ia{t}_1 : vector<4xf32>, f32\n"
                          f"        %sx{t} = vector.reduce<addf> %xq{t}, %ix{t} : vector<4xf32>, f32", 1)
        src = src.replace(f"%slo{t}, %shi{t}", f"%slo{t}, %shi{t}, %sx{t}", 1)
        src = src.replace(f"%acc{t}_0, %acc{t}_1", f"%acc{t}_0, %acc{t}_1, %accx{t}", 1)
    acct = ", ".join(["f32"] * (2 * m))
    t3 = ", ".join(["f32"] * (3 * m))
    src = src.replace(f": {acct}) -> ({acct})", f": {t3}) -> ({t3})", 1)
    src = src.replace(f"scf.yield {', '.join(f'%slo{t}, %shi{t}, %sx{t}' for t in range(m))} : {acct}",
                      f"scf.yield {', '.join(f'%slo{t}, %shi{t}, %sx{t}' for t in range(m))} : {', '.join(['f32'] * (3 * m))}", 1)
    fix = []
    for t in range(m):
        a_ = f"%accx{t}"
        for sh in (1, 2):
            fix.append(f"  %qx{t}_{sh}, %_qx{t}_{sh} = kernel.subgroup.shuffle<xor> {a_}, %i{sh}, %i32w : f32, i32, i32")
            fix.append(f"  %sxr{t}_{sh} = scalar.addf {a_}, %qx{t}_{sh} : f32")
            a_ = f"%sxr{t}_{sh}"
        fix.append(f"  %off{t} = scalar.mulf {a_}, %f510 : f32")
        for c in (0, 1):
            fix.append(f"  %fd{t}_{c} = scalar.subf %fin{t}_{c}, %off{t} : f32 %fk{t}_{c} = scalar.mulf %fd{t}_{c}, %fkinv : f32")
            src = src.replace(f"view.store %fin{t}_{c}, %lv", f"view.store %fk{t}_{c}, %lv", 1)
    fix.insert(0, f"  %f510 = scalar.constant 510.0 : f32 %fkinv = scalar.constant {KINV!r} : f32")
    src = src.replace("  %ol = index.constant", "\n".join(fix) + "\n  %ol = index.constant", 1)
    return src


def epi(n, m, splits):
    name = f"x3_epi_n{n}_m{m}_s{splits}"
    nb = n // 128
    blocks = m * nb
    wgs = (blocks + WAVES - 1) // WAVES
    sums = []
    cur = "%p0"
    for s in range(splits):
        sums.append(f"    %p{s} = vector.load %pv[%c{s}s, %blk, %lane, %c0] : view<{splits}x{blocks}x32x4xf32> -> vector<4xf32>")
        if s:
            sums.append(f"    %acc{s} = vector.addf {cur}, %p{s} : vector<4xf32>")
            cur = f"%acc{s}"
    sconsts = " ".join(f"%c{s}s = index.constant {s} : index" for s in range(splits))
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}() {{
  %c1 = index.constant 1 : index %cw = index.constant {wgs} : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%cw, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%part_arg: buffer, %svh_arg: buffer, %y_arg: buffer) {{
  %part, %svh, %y = buffer.assume.noalias %part_arg, %svh_arg, %y_arg : buffer, buffer, buffer
{CONSTS}  {sconsts}
  %wg = kernel.workgroup.id<x> : index
  %blk_r = index.madd %wg, %c8, %wave : index
  %cb = index.constant {blocks} : index
  %live = index.cmp ult, %blk_r, %cb : index
  scf.if %live {{
    %blk = index.assume %blk_r [ge(%blk_r, 0), lt(%blk_r, {blocks})] : index
    %cnb = index.constant {nb} : index
    %nbi = index.rem %blk, %cnb : index
    %pv = buffer.view %part[%o0] : buffer -> view<{splits}x{blocks}x32x4xf32>
{chr(10).join(sums)}
    %svv = buffer.view %svh[%o0] : buffer -> view<{nb}x32x4xf16>
    %sv16 = vector.load %svv[%nbi, %lane, %c0] : view<{nb}x32x4xf16> -> vector<4xf16>
    %sv32 = vector.extf %sv16 : vector<4xf16> to vector<4xf32>
{_h128(cur, "ho", "%lane")}    %yo = vector.mulf %ho, %sv32 : vector<4xf32>
    %yv = buffer.view %y[%o0] : buffer -> view<{blocks}x32x4xf32>
    vector.store %yo, %yv[%blk, %lane, %c0] : vector<4xf32>, view<{blocks}x32x4xf32>
  }}
  kernel.return
}}
"""
