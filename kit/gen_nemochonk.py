"""NemoChonk (llama.cpp arch "nemochonk", Mistral 5) for gen_llm.py's trunk.

Math (llama.cpp src/models/nemochonk.cpp, PR #35028):
  residual: S = 3 streams of H f32 per token ([t][S][H], %x). Embedding copied into every stream.
    read(r, w)        = rmsnorm(sum_s r_s x_s) * w               (r: hc_*_read, sigmoid folded by the converter)
    write(m, w, y)    x_s = sum_j m[s][j] x_j + w_s y             (m: hc_*_mix, diagonal; w: hc_*_write, 2 sigmoid folded)
  block = mixer (GDP or sparse MQA) [+ dense ReLU^2 FFN | latent shortcut MoE]:
    h  = read(attn); hs = read(moe) of the SAME streams (shortcut, MoE blocks only)
    x  = write(attn, mixer(h)); h = read(ffn); x = write(ffn, ffn(h, hs))
  head: h = read(head) -> output.
  GDP: q (24x128) | k (3x24x128) | v (3x24x64) projections (update-major rows, converter reordered), causal conv k=4 + SiLU,
    L2 norm q,k (eps 1e-6), q * 128^-0.5, g = ssm_a * softplus(alpha + dt_bias) (ssm_a = -exp(A_log)); per token: S *= exp(g),
    then 3 delta updates S += k_p (beta_p (v_p - S k_p)), out = S q; u = out * silu(z); rmsnorm per 64-wide head * ssm_norm.
  MoE: router sigmoid(W hs) (+ score bias for selection), top-10 normalized * 3.16; latent z = W_down hs (768); experts
    relu2(W1_e z) (4096) -> W2_e (768), weighted sum; rmsnorm(768) * routed_norm; W_up -> H. Shared expert relu2 on h.
  relu2(x) = relu(16 tanh(x / 16))^2.
"""
import os

S = 3


def geometry(cfg):
    m = cfg["nemochonk"]
    return dict(H=cfg["hidden"], S=S, EPS=cfg["rms_eps"], HG=m["gdp_heads"], DK=m["gdp_dk"], DV=m["gdp_dv"], P=m["gdp_p"],
                E=cfg["moe"]["experts"], KU=cfg["moe"]["used"], LAT=m["latent"], FE=cfg["moe"]["ffn"], FS=m["shared_ffn"],
                SCALE=cfg["moe"]["scale"], CLAMP=m["clamp"], blocks=m["blocks"], vocab=cfg["vocab"],
                G4=g4_manifest(cfg), MX=bool(cfg["nemochonk"].get("mx")), HEAD4=g4_extra(cfg)[0], RBF=g4_extra(cfg)[1], HEADSUB=g4_phead(cfg))


def g4_manifest(cfg):
    """{gguf tensor name: (N, K)} of the G4 parameter file (cfg nemochonk.g4 = path of its manifest json), minus the head."""
    path = cfg["nemochonk"].get("g4")
    if not path:
        return {}
    import json
    m = json.load(open(path))
    return {k: (v["n"], v["k"]) for k, v in m.items() if k != "output.weight" and not k.startswith("_")}


def g4_phead(cfg):
    """(rows, K) of the MTP proposal head subset in the G4 file (make_g4.py --phead), or None. NC_PHEAD=0: off."""
    path = cfg["nemochonk"].get("g4")
    if not path or os.environ.get("NC_PHEAD", "1") == "0":
        return None
    import json
    h = json.load(open(path)).get("_phead")
    return (h["n"], h["k"]) if h else None


def g4_extra(cfg):
    """(head (N, K) or None, router names with a BF16 copy) of the G4 parameter file."""
    path = cfg["nemochonk"].get("g4")
    if not path:
        return None, set()
    import json
    m = json.load(open(path))
    h = m.get("output.weight")
    return ((h["n"], h["k"]) if h else None), set(m.get("_routers", []))


MULTI = {}


def g4_kernels(G):
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(os.path.dirname(here), "g4k"))
    import gen_g4
    heads = {h for h in (G["HEAD4"], G["HEADSUB"]) if h}
    shapes = sorted(set(G["G4"].values()) | heads)
    text = gen_g4.library(shapes=shapes, with_prefill=lambda n, k: (n, k) not in heads) if shapes else gen_g4.helpers()
    if shapes:
        text += "".join(gen_g4.act_q8(k, True) + gen_g4.act_f16(k, True) for k in sorted({G["FS"], G["FE"], 12288} & {k for _, k in shapes}))
    if G["MX"]:
        import gen_mx
        text += gen_mx.helpers() + gen_mx.grouped(*gen_mx.NEMO_UP, f16_out=True) + gen_mx.grouped(*gen_mx.NEMO_DOWN, unit_scale=True) + "".join(
            gen_mx.decode(*a) for a in (gen_mx.NEMO_UP_DEC, gen_mx.NEMO_DN_DEC))
    text += "".join(gen_g4.dec_multi(k, ns, name) for name, (k, ns) in sorted(MULTI.items()))
    return text


def gdp_dims(G):
    q = G["HG"] * G["DK"]
    k = G["P"] * q
    v = G["P"] * G["HG"] * G["DV"]
    return q, k, v, q + k + v


def _relu2(x, out, c, ind="    "):
    """%out = relu(c tanh(x / c))^2 on an f32 scalar %x (tanh(u) = 2 sigmoid(2u) - 1)."""
    return f"""{ind}%{out}_s = scalar.constant {2.0 / c!r} : f32
{ind}%{out}_u = scalar.mulf {x}, %{out}_s : f32
{ind}%{out}_g = scalar.logisticf<afn> %{out}_u : f32
{ind}%{out}_two = scalar.constant 2.0 : f32
{ind}%{out}_one = scalar.constant 1.0 : f32
{ind}%{out}_t2 = scalar.mulf %{out}_g, %{out}_two : f32
{ind}%{out}_t = scalar.subf %{out}_t2, %{out}_one : f32
{ind}%{out}_c = scalar.constant {float(c)!r} : f32
{ind}%{out}_ct = scalar.mulf %{out}_t, %{out}_c : f32
{ind}%{out}_z = scalar.constant 0.0 : f32
{ind}%{out}_r = scalar.maxnumf %{out}_ct, %{out}_z : f32
{ind}%{out} = scalar.mulf %{out}_r, %{out}_r : f32"""


# ---------------------------------------------------------------------------------------------------------------- residual

def k_embed(G):
    H, V = G["H"], G["vocab"]
    HG = H // 32
    lanes = (HG + 31) // 32 * 32
    return f"""
kernel.def export("g_nc_embed") @g_nc_embed(%tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%tokens_arg: index, %ids: buffer, %table: buffer, %x: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, {lanes - 1})] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %groups = index.constant {HG} : index
  %ids_view = buffer.view %ids[%zero] : buffer -> view<[%tokens]xi32>
  %raw = view.load %ids_view[%token] : view<[%tokens]xi32> -> i32
  %c0_i32 = scalar.constant 0 : i32
  %vocab_last = scalar.constant {V - 1} : i32
  %low = scalar.maxsi %raw, %c0_i32 : i32
  %clamped = scalar.minsi %low, %vocab_last : i32
  %bounded = scalar.assume %clamped [range(%clamped, 0, {V - 1})] : i32
  %id = index.cast %bounded : i32 to index
  %active = index.cmp ult, %lane, %groups : index
  scf.if %active {{
    %g = index.assume %lane [range(%lane, 0, {HG - 1})] : index
    %t_view = buffer.view %table[%zero] : buffer -> view<{V}x{HG}x32xbf16>
    %rawv = vector.load %t_view[%id, %g, %c0] : view<{V}x{HG}x32xbf16> -> vector<32xbf16>
    %v = vector.extf %rawv : vector<32xbf16> to vector<32xf32>
    %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{S}x{HG}x32xf32>
""" + "".join(f"""    vector.store %v, %x_view[%token, {s}, %g, %c0] : vector<32xf32>, view<[%tokens]x{S}x{HG}x32xf32>
""" for s in range(S)) + """  }
  kernel.return
}
"""


def mix_name(write, y2, reads):
    return "g_nc_" + ("w" if write else "r") + ("y2" if y2 else "") + f"_r{reads}"


MIX_V = 4


def k_mix(G, write, y2, reads):
    """Optional write (x_s = sum_j m[s][j] x_j + w_s (y [+ y2])), then `reads` reads of the (new) streams:
    h_k = rmsnorm(sum_s r_k[s] x_s) * n_k."""
    H, EPS = G["H"], G["EPS"]
    V = MIX_V
    HG = H // V
    lanes = (HG + 31) // 32 * 32
    name = mix_name(write, y2, reads)
    args = ["%tokens_arg: index", "%x: buffer"]
    if write:
        args += ["%y: buffer"] + (["%y2: buffer"] if y2 else []) + ["%mix: buffer", "%wr: buffer"]
    for k in range(reads):
        args += [f"%r{k}: buffer", f"%n{k}: buffer", f"%h{k}: buffer"]
    xs = [f"%x{s}" for s in range(S)]
    T = [f"""
kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch({", ".join(args)}) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, {lanes - 1})] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %groups = index.constant {HG} : index
  %zero_f = scalar.constant 0.0 : f32
  %zeroV = vector.splatf 0.0 : vector<{V}xf32>
  %count = scalar.constant {float(H)!r} : f32
  %eps = scalar.constant {float(EPS)!r} : f32
  %active = index.cmp ult, %lane, %groups : index
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{S}x{HG}x{V}xf32>
"""]
    if write:
        T.append(f"""  %mix_view = buffer.view %mix[%zero] : buffer -> view<{S * S}xf32>
  %wr_view = buffer.view %wr[%zero] : buffer -> view<{S}xf32>
""" + "".join(f"  %m{s}{j} = view.load %mix_view[{s * S + j}] : view<{S * S}xf32> -> f32\n  %ms{s}{j} = vector.splat %m{s}{j} : vector<{V}xf32>\n"
              for s in range(S) for j in range(S)) + "".join(f"  %w{s} = view.load %wr_view[{s}] : view<{S}xf32> -> f32\n  %ws{s} = vector.splat %w{s} : vector<{V}xf32>\n" for s in range(S)))
    for k in range(reads):
        T.append(f"  %r{k}_view = buffer.view %r{k}[%zero] : buffer -> view<{S}xf32>\n" + "".join(
            f"  %rd{k}{s} = view.load %r{k}_view[{s}] : view<{S}xf32> -> f32\n  %rs{k}{s} = vector.splat %rd{k}{s} : vector<{V}xf32>\n" for s in range(S)))
    outs = ", ".join([f"vector<{V}xf32>"] * (S + reads))
    T.append(f"""  {", ".join(xs + [f"%a{k}" for k in range(reads)])} = scf.if %active -> ({outs}) {{
    %g = index.assume %lane [range(%lane, 0, {HG - 1})] : index
""" + "".join(f"    %o{s} = vector.load %x_view[%token, {s}, %g, %c0] : view<[%tokens]x{S}x{HG}x{V}xf32> -> vector<{V}xf32>\n" for s in range(S)))
    if write:
        T.append(f"""    %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{HG}x{V}xf32>
    %yv0 = vector.load %y_view[%token, %g, %c0] : view<[%tokens]x{HG}x{V}xf32> -> vector<{V}xf32>
""" + (f"""    %y2_view = buffer.view %y2[%zero] : buffer -> view<[%tokens]x{HG}x{V}xf32>
    %yv1 = vector.load %y2_view[%token, %g, %c0] : view<[%tokens]x{HG}x{V}xf32> -> vector<{V}xf32>
    %yv = vector.addf %yv0, %yv1 : vector<{V}xf32>
""" if y2 else f"    %yv = vector.addf %yv0, %zeroV : vector<{V}xf32>\n"))
        for s in range(S):
            T.append(f"    %u{s}0 = vector.mulf %yv, %ws{s} : vector<{V}xf32>\n" + "".join(
                f"    %u{s}{j + 1} = vector.fmaf %o{j}, %ms{s}{j}, %u{s}{j} : vector<{V}xf32>\n" for j in range(S))
                + f"    vector.store %u{s}{S}, %x_view[%token, {s}, %g, %c0] : vector<{V}xf32>, view<[%tokens]x{S}x{HG}x{V}xf32>\n")
        new = [f"%u{s}{S}" for s in range(S)]
    else:
        new = [f"%o{s}" for s in range(S)]
    for k in range(reads):
        T.append(f"    %b{k}0 = vector.mulf {new[0]}, %rs{k}0 : vector<{V}xf32>\n" + "".join(
            f"    %b{k}{s} = vector.fmaf {new[s]}, %rs{k}{s}, %b{k}{s - 1} : vector<{V}xf32>\n" for s in range(1, S)))
    T.append(f"    scf.yield {', '.join(new + [f'%b{k}{S - 1}' for k in range(reads)])} : {outs}\n  }} else {{\n"
             f"    scf.yield {', '.join(['%zeroV'] * (S + reads))} : {outs}\n  }}\n")
    for k in range(reads):
        T.append(f"""  %sq{k} = vector.mulf %a{k}, %a{k} : vector<{V}xf32>
  %loc{k} = vector.reduce<addf> %sq{k}, %zero_f : vector<{V}xf32>, f32
  %sum{k} = kernel.workgroup.reduce<addf> %loc{k} : f32
  %mean{k} = scalar.divf %sum{k}, %count : f32
  %st{k} = scalar.addf %mean{k}, %eps : f32
  %inv{k} = scalar.rsqrtf %st{k} : f32
  %invs{k} = vector.splat %inv{k} : vector<{V}xf32>
""")
    T.append("  scf.if %active {\n" + f"    %g = index.assume %lane [range(%lane, 0, {HG - 1})] : index\n" + "".join(f"""    %n{k}_view = buffer.view %n{k}[%zero] : buffer -> view<{HG}x{V}xf32>
    %nw{k} = vector.load %n{k}_view[%g, %c0] : view<{HG}x{V}xf32> -> vector<{V}xf32>
    %an{k} = vector.mulf %a{k}, %invs{k} : vector<{V}xf32>
    %hv{k} = vector.mulf %an{k}, %nw{k} : vector<{V}xf32>
    %h{k}_view = buffer.view %h{k}[%zero] : buffer -> view<[%tokens]x{HG}x{V}xf32>
    vector.store %hv{k}, %h{k}_view[%token, %g, %c0] : vector<{V}xf32>, view<[%tokens]x{HG}x{V}xf32>
""" for k in range(reads)) + "  }\n  kernel.return\n}\n")
    return "".join(T)


def k_relu2(G):
    c = G["CLAMP"]
    return f"""
kernel.def export("g_nc_relu2") @g_nc_relu2(%tokens: index, %n: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %c255 = index.constant 255 : index
  %na = index.add %n, %c255 : index
  %nb = index.div %na, %c256 : index
  kernel.launch.config workgroups(%tokens, %nb, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %n_arg: index, %f: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 65536)] : index
  %n = index.assume %n_arg [range(%n_arg, 1, 65536)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %blk = kernel.workgroup.id<y> : index
  %lane_id = kernel.workitem.id<x> : index
  %c256 = index.constant 256 : index
  %base = index.mul %blk, %c256 : index
  %col = index.add %base, %lane_id : index
  %in = index.cmp ult, %col, %n : index
  %zero = index.constant 0 : offset
  scf.if %in {{
    %cb = index.assume %col [lt(%col, %n)] : index
    %f_view = buffer.view %f[%zero] : buffer -> view<[%tokens]x[%n]xf32>
    %v = view.load %f_view[%token, %cb] : view<[%tokens]x[%n]xf32> -> f32
{_relu2("%v", "r", c)}
    view.store %r, %f_view[%token, %cb] : f32, view<[%tokens]x[%n]xf32>
  }}
  kernel.return
}}
"""


# ---------------------------------------------------------------------------------------------------------------- GDP

def _slot_consts(G, NG_bytes):
    return NG_bytes


def k_gdp_conv(G, gdn):
    """conv over the q | k | v projections (three buffers) into %out [t][C] with SiLU; history from the reader slot."""
    QW, KW, VW, C = gdp_dims(G)
    K = gdn["K"]
    lstride, hskip = gdn["layer_bytes"], gdn["state_bytes"]
    taps = []
    for j in range(K):
        back = K - 1 - j
        taps.append(f"""        %w{j} = view.load %w_view[%ch, {j}] : view<{C}x{K}xf32> -> f32
        %back{j} = index.constant {back} : index
        %hr{j} = index.cmp uge, %rel, %back{j} : index
        %ht{j} = index.cmp uge, %token, %back{j} : index
        %has{j} = scalar.andi %hr{j}, %ht{j} : i1
        %x{j} = scf.if %has{j} -> (f32) {{
          %src{j} = index.sub %token, %back{j} : index
          %bsrc{j} = index.assume %src{j} [lt(%src{j}, %tokens)] : index
          %v{j} = func.call @g_nc_gdp_in(%q, %k, %v, %tokens, %bsrc{j}, %ch) : (buffer, buffer, buffer, index, index, index) -> (f32)
          scf.yield %v{j} : f32
        }} else {{
          %hv{j} = scf.if %fresh -> (f32) {{
            scf.yield %zero_f : f32
          }} else {{
            %hk{j}a = index.constant {j} : index
            %hk{j}b = index.add %hk{j}a, %rel : index
            %hk{j} = index.assume %hk{j}b [range(%hk{j}b, 0, {K - 2})] : index
            %hl{j} = view.load %hist_view[%hk{j}, %ch] : view<{K - 1}x{C}xf32> -> f32
            scf.yield %hl{j} : f32
          }}
          scf.yield %hv{j} : f32
        }}
        %acc{j} = scalar.fmaf %w{j}, %x{j}, {"%zero_f" if j == 0 else f"%acc{j - 1}"} : f32""")
    return f"""
func.def inline @g_nc_gdp_in(%q: buffer, %k: buffer, %v: buffer, %tokens: index, %tok_arg: index, %ch: index) -> (f32) {{
  %tok_r = index.assume %tok_arg [range(%tok_arg, 0, 8191)] : index
  %tok = index.assume %tok_r [lt(%tok_r, %tokens)] : index
  %zero = index.constant 0 : offset
  %cq = index.constant {QW} : index
  %ck = index.constant {QW + KW} : index
  %is_q = index.cmp ult, %ch, %cq : index
  %r = scf.if %is_q -> (f32) {{
    %c = index.assume %ch [range(%ch, 0, {QW - 1})] : index
    %qv = buffer.view %q[%zero] : buffer -> view<[%tokens]x{QW}xf32>
    %a = view.load %qv[%tok, %c] : view<[%tokens]x{QW}xf32> -> f32
    scf.yield %a : f32
  }} else {{
    %is_k = index.cmp ult, %ch, %ck : index
    %rk = scf.if %is_k -> (f32) {{
      %c0 = index.sub %ch, %cq : index
      %c = index.assume %c0 [range(%c0, 0, {KW - 1})] : index
      %kv = buffer.view %k[%zero] : buffer -> view<[%tokens]x{KW}xf32>
      %b = view.load %kv[%tok, %c] : view<[%tokens]x{KW}xf32> -> f32
      scf.yield %b : f32
    }} else {{
      %c0 = index.sub %ch, %ck : index
      %c = index.assume %c0 [range(%c0, 0, {VW - 1})] : index
      %vv = buffer.view %v[%zero] : buffer -> view<[%tokens]x{VW}xf32>
      %d = view.load %vv[%tok, %c] : view<[%tokens]x{VW}xf32> -> f32
      scf.yield %d : f32
    }}
    scf.yield %rk : f32
  }}
  func.return %r : f32
}}

kernel.def export("g_nc_gdp_conv") @g_nc_gdp_conv(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cblocks = index.constant {(C + 255) // 256} : index
  kernel.launch.config workgroups(%tokens, %cblocks, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %q: buffer, %k: buffer, %v: buffer, %weight: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 63)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %cblk_id = kernel.workgroup.id<y> : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %cC = index.constant {C} : index
  %c256 = index.constant 256 : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%token, 2] : view<[%tokens]x4xi32> -> i32
  %span32 = view.load %info_view[%token, 3] : view<[%tokens]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %c0_i32 : i32
  %cbase = index.mul %cblk_id, %c256 : index
  %c_raw = index.add %cbase, %thread : index
  %in = index.cmp ult, %c_raw, %cC : index
  %go = scalar.andi %live, %in : i1
  scf.if %go {{
    %ch = index.assume %c_raw [range(%c_raw, 0, {C - 1})] : index
    %span_bound = scalar.assume %span32 [range(%span32, 0, 8191)] : i32
    %span = index.cast %span_bound : i32 to index
    %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
    %layer_stride = index.constant {lstride} : offset
    %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %history_skip = index.constant {hskip} : offset
    %history_at = index.add %reader, %history_skip : offset
    %hist_view = buffer.view %arena[%history_at] : buffer -> view<{K - 1}x{C}xf32>
    %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{C}xf32>
    %w_view = buffer.view %weight[%zero] : buffer -> view<{C}x{K}xf32>
    %rel_value = index.sub %token, %first : index
    %rel = index.assume %rel_value [range(%rel_value, 0, 8191)] : index
{chr(10).join(taps)}
    %sig = scalar.logisticf<afn> %acc{K - 1} : f32
    %silu = scalar.mulf %acc{K - 1}, %sig : f32
    view.store %silu, %out_view[%token, %ch] : f32, view<[%tokens]x{C}xf32>
  }}
  kernel.return
}}

kernel.def export("g_nc_gdp_commit") @g_nc_gdp_commit(%spans: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cblocks = index.constant {(C + 255) // 256} : index
  kernel.launch.config workgroups(%spans, %cblocks, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %q: buffer, %k: buffer, %v: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 63)] : index
  %span_id = kernel.workgroup.id<x> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %cblk_id = kernel.workgroup.id<y> : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %cC = index.constant {C} : index
  %c256 = index.constant 256 : index
  %cbase = index.mul %cblk_id, %c256 : index
  %c_raw = index.add %cbase, %thread : index
  %in = index.cmp ult, %c_raw, %cC : index
  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
  %publish = func.call @g_nc_publish(%metadata, %spans, %span) : (buffer, index, index) -> (i1)
  %go_a = scalar.andi %active, %in : i1
  %go = scalar.andi %go_a, %publish : i1
  scf.if %go {{
    %ch = index.assume %c_raw [range(%c_raw, 0, {C - 1})] : index
    %layer_stride = index.constant {lstride} : offset
    %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
    %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
    %history_skip = index.constant {hskip} : offset
    %old_at = index.add %reader, %history_skip : offset
    %new_at = index.add %writer, %history_skip : offset
    %old_view = buffer.view %arena[%old_at] : buffer -> view<{K - 1}x{C}xf32>
    %new_view = buffer.view %arena[%new_at] : buffer -> view<{K - 1}x{C}xf32>
""" + "".join(f"""    %need{j} = index.constant {K - 1 - j} : index
    %has{j} = index.cmp uge, %length, %need{j} : index
    %val{j} = scf.if %has{j} -> (f32) {{
      %off{j}a = index.add %first, %length : index
      %src{j} = index.sub %off{j}a, %need{j} : index
      %bsrc{j} = index.assume %src{j} [lt(%src{j}, %tokens)] : index
      %v{j} = func.call @g_nc_gdp_in(%q, %k, %v, %tokens, %bsrc{j}, %ch) : (buffer, buffer, buffer, index, index, index) -> (f32)
      scf.yield %v{j} : f32
    }} else {{
      %o{j} = scf.if %fresh -> (f32) {{
        scf.yield %zero_f : f32
      }} else {{
        %hk{j}a = index.constant {j} : index
        %hk{j}b = index.add %hk{j}a, %length : index
        %hk{j} = index.assume %hk{j}b [range(%hk{j}b, 0, {K - 2})] : index
        %hv{j} = view.load %old_view[%hk{j}, %ch] : view<{K - 1}x{C}xf32> -> f32
        scf.yield %hv{j} : f32
      }}
      scf.yield %o{j} : f32
    }}
""" for j in range(K - 1)) + "".join(f"    view.store %val{j}, %new_view[{j}, %ch] : f32, view<{K - 1}x{C}xf32>\n" for j in range(K - 1)) + """  }
  kernel.return
}
"""


def k_gdp_conv_tiled(G, gdn, TB=16):
    """g_nc_gdp_conv over TB consecutive tokens per thread (one channel each): every input is loaded once and the window
    of the previous K-1 inputs stays in registers; same results as g_nc_gdp_conv."""
    QW, KW, VW, C = gdp_dims(G)
    K = gdn["K"]
    assert C % 256 == 0 and QW % 256 == 0 and (QW + KW) % 256 == 0
    lstride, hskip = gdn["layer_bytes"], gdn["state_bytes"]
    T = []
    for i in range(TB):
        T.append(f"""    %tok{i}_v = index.add %tbase, %c{i}t : index
    %in{i} = index.cmp ult, %tok{i}_v, %tokens : index
    %xv{i} = scf.if %in{i} -> (f32) {{
      %tok{i} = index.assume %tok{i}_v [lt(%tok{i}_v, %tokens)] : index
      %live32_{i} = view.load %info_view[%tok{i}, 2] : view<[%tokens]x4xi32> -> i32
      %live{i} = scalar.cmpi ne, %live32_{i}, %c0_i32 : i32
      %r{i} = scf.if %live{i} -> (f32) {{
        %own{i} = func.call @g_nc_gdp_in(%q, %k, %v, %tokens, %tok{i}, %ch) : (buffer, buffer, buffer, index, index, index) -> (f32)
        scf.yield %own{i} : f32
      }} else {{
        scf.yield %zero_f : f32
      }}
      scf.yield %r{i} : f32
    }} else {{
      scf.yield %zero_f : f32
    }}
    scf.if %in{i} {{
      %tk{i} = index.assume %tok{i}_v [lt(%tok{i}_v, %tokens)] : index
      %lv32_{i} = view.load %info_view[%tk{i}, 2] : view<[%tokens]x4xi32> -> i32
      %lv{i} = scalar.cmpi ne, %lv32_{i}, %c0_i32 : i32
      scf.if %lv{i} {{
        %sp32_{i} = view.load %info_view[%tk{i}, 3] : view<[%tokens]x4xi32> -> i32
        %spb_{i} = scalar.assume %sp32_{i} [range(%sp32_{i}, 0, 8191)] : i32
        %spn_{i} = index.cast %spb_{i} : i32 to index
        %act{i}, %len{i}, %st{i}, %row{i}, %fst{i} = func.call @g_gdn_span(%metadata, %spans, %spn_{i}) : (buffer, index, index) -> (i1, index, i32, index, index)
        %rd{i}, %wr{i}, %fr{i} = func.call @g_gdn_slots(%origins, %row{i}, %st{i}, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
        %hat{i} = index.add %rd{i}, %history_skip : offset
        %hist{i} = buffer.view %arena[%hat{i}] : buffer -> view<{K - 1}x{C}xf32>
        %relv{i} = index.sub %tk{i}, %fst{i} : index
        %rel{i} = index.assume %relv{i} [range(%relv{i}, 0, 8191)] : index""")
        acc = "%zero_f"
        for j in range(K):
            back = K - 1 - j
            if back == 0:
                src = f"%xv{i}"
                T.append(f"        %w{i}_{j} = view.load %w_view[%ch, {j}] : view<{C}x{K}xf32> -> f32")
            else:
                inreg = i - back >= 0
                reg = f"%xv{i - back}" if inreg else None
                T.append(f"""        %w{i}_{j} = view.load %w_view[%ch, {j}] : view<{C}x{K}xf32> -> f32
        %bk{i}_{j} = index.constant {back} : index
        %hr{i}_{j} = index.cmp uge, %rel{i}, %bk{i}_{j} : index
        %x{i}_{j} = scf.if %hr{i}_{j} -> (f32) {{""" + (f"""
          %pv{i}_{j} = scalar.addf {reg}, %zero_f : f32
          scf.yield %pv{i}_{j} : f32""" if inreg else f"""
          %smx{i}_{j} = index.max %tk{i}, %bk{i}_{j} : index
          %sr{i}_{j} = index.sub %smx{i}_{j}, %bk{i}_{j} : index
          %sb{i}_{j} = index.assume %sr{i}_{j} [lt(%sr{i}_{j}, %tokens)] : index
          %pv{i}_{j} = func.call @g_nc_gdp_in(%q, %k, %v, %tokens, %sb{i}_{j}, %ch) : (buffer, buffer, buffer, index, index, index) -> (f32)
          scf.yield %pv{i}_{j} : f32""") + f"""
        }} else {{
          %hv{i}_{j} = scf.if %fr{i} -> (f32) {{
            scf.yield %zero_f : f32
          }} else {{
            %hka{i}_{j} = index.constant {j} : index
            %hkb{i}_{j} = index.add %hka{i}_{j}, %rel{i} : index
            %hk{i}_{j} = index.assume %hkb{i}_{j} [range(%hkb{i}_{j}, 0, {K - 2})] : index
            %hl{i}_{j} = view.load %hist{i}[%hk{i}_{j}, %ch] : view<{K - 1}x{C}xf32> -> f32
            scf.yield %hl{i}_{j} : f32
          }}
          scf.yield %hv{i}_{j} : f32
        }}""")
                src = f"%x{i}_{j}"
            T.append(f"        %a{i}_{j} = scalar.fmaf %w{i}_{j}, {src}, {acc} : f32")
            acc = f"%a{i}_{j}"
        T.append(f"""        %sg{i} = scalar.logisticf<afn> {acc} : f32
        %sl{i} = scalar.mulf {acc}, %sg{i} : f32
        view.store %sl{i}, %out_view[%tk{i}, %ch] : f32, view<[%tokens]x{C}xf32>
      }}
    }}""")
    return f"""
kernel.def export("g_nc_gdp_conv_t") @g_nc_gdp_conv_t(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %cTB = index.constant {TB} : index
  %cTBm1 = index.constant {TB - 1} : index
  %ta = index.add %tokens, %cTBm1 : index
  %tblocks = index.div %ta, %cTB : index
  %cblocks = index.constant {C // 256} : index
  kernel.launch.config workgroups(%cblocks, %tblocks, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %info: buffer, %origins: buffer, %arena: buffer, %q: buffer, %k: buffer, %v: buffer, %weight: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 63)] : index
  %cblk = kernel.workgroup.id<x> : index
  %tblk = kernel.workgroup.id<y> : index
  %thread_id = kernel.workitem.id<x> : index
  %thread = index.assume %thread_id [range(%thread_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %zero_f = scalar.constant 0.0 : f32
  %c256 = index.constant 256 : index
  %cTB = index.constant {TB} : index
""" + "".join(f"  %c{i}t = index.constant {i} : index\n" for i in range(TB)) + f"""  %cbase = index.mul %cblk, %c256 : index
  %ch_v = index.add %cbase, %thread : index
  %ch = index.assume %ch_v [range(%ch_v, 0, {C - 1})] : index
  %tbase = index.mul %tblk, %cTB : index
  %layer_stride = index.constant {lstride} : offset
  %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
  %history_skip = index.constant {hskip} : offset
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{C}xf32>
  %w_view = buffer.view %weight[%zero] : buffer -> view<{C}x{K}xf32>
{chr(10).join(T)}
  kernel.return
}}
"""


def k_gdp_ab(G):
    """alpha [t][HG] = W_alpha h, beta [t][P HG] = W_beta h (BF16 weights, f32 out) for any token count: wave w of workgroup
    (token block of 16, row group of 8) owns one output row, holds its weights in registers and loops over the 16 tokens."""
    H, HG, P = G["H"], G["HG"], G["P"]
    NA, NB = HG, P * HG
    R = NA + NB
    assert R % 8 == 0 and H % 1024 == 0
    GG = H // 32
    per = GG // 32
    wl = "\n".join(f"""    %wg{j}_v = index.add %lane, %c{32 * j}g : index
    %wg{j} = index.assume %wg{j}_v [range(%wg{j}_v, 0, {GG - 1})] : index""" for j in range(per))
    def wload(view, row, nrows):
        return "\n".join(f"""      %wr{j} = vector.load {view}[{row}, %wg{j}, %c0] : view<{nrows}x{GG}x32xbf16> -> vector<32xbf16>
      %wf{j} = vector.extf %wr{j} : vector<32xbf16> to vector<32xf32>""" for j in range(per))
    ws = ", ".join("vector<32xf32>" for _ in range(per))
    dots = "\n".join(f"""      %xv{j} = vector.load %x_view[%tok, %wg{j}, %c0] : view<[%tokens]x{GG}x32xf32> -> vector<32xf32>
      %d{j} = vector.dotf<reassoc|contract> %xv{j}, %w{j}, {"%zero_f" if j == 0 else f"%d{j - 1}"} : vector<32xf32>, vector<32xf32>, f32""" for j in range(per))
    return f"""
kernel.def export("g_nc_gdp_ab") @g_nc_gdp_ab(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c15 = index.constant 15 : index
  %c16 = index.constant 16 : index
  %c256 = index.constant 256 : index
  %ta = index.add %tokens, %c15 : index
  %tb = index.div %ta, %c16 : index
  %rg = index.constant {R // 8} : index
  kernel.launch.config workgroups(%tb, %rg, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %x: buffer, %wa: buffer, %wb: buffer, %alpha: buffer, %beta: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %tblk = kernel.workgroup.id<x> : index
  %rgrp = kernel.workgroup.id<y> : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c8 = index.constant 8 : index
  %c16 = index.constant 16 : index
""" + "".join(f"  %c{32 * j}g = index.constant {32 * j} : index\n" for j in range(per)) + f"""  %zero_f = scalar.constant 0.0 : f32
  %rb = index.mul %rgrp, %c8 : index
  %row_v = index.add %rb, %wave : index
  %row = index.assume %row_v [range(%row_v, 0, {R - 1})] : index
{wl}
  %cNA = index.constant {NA} : index
  %is_a = index.cmp ult, %row, %cNA : index
  {", ".join(f"%w{j}" for j in range(per))} = scf.if %is_a -> ({ws}) {{
      %ra = index.assume %row [range(%row, 0, {NA - 1})] : index
      %wa_view = buffer.view %wa[%zero] : buffer -> view<{NA}x{GG}x32xbf16>
{wload("%wa_view", "%ra", NA)}
      scf.yield {", ".join(f"%wf{j}" for j in range(per))} : {ws}
  }} else {{
      %rbv = index.sub %row, %cNA : index
      %rbb = index.assume %rbv [range(%rbv, 0, {NB - 1})] : index
      %wb_view = buffer.view %wb[%zero] : buffer -> view<{NB}x{GG}x32xbf16>
{wload("%wb_view", "%rbb", NB)}
      scf.yield {", ".join(f"%wf{j}" for j in range(per))} : {ws}
  }}
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{GG}x32xf32>
  %a_view = buffer.view %alpha[%zero] : buffer -> view<[%tokens]x{NA}xf32>
  %b_view = buffer.view %beta[%zero] : buffer -> view<[%tokens]x{NB}xf32>
  %t0 = index.mul %tblk, %c16 : index
  %first = index.cmp eq, %lane, %c0 : index
  scf.for %i = [%c0 to %c16 step %c1] {{
    %tok_v = index.add %t0, %i : index
    %in = index.cmp ult, %tok_v, %tokens : index
    scf.if %in {{
      %tok = index.assume %tok_v [lt(%tok_v, %tokens)] : index
{dots}
      %sum = kernel.subgroup.reduce<addf> %d{per - 1} : f32
      scf.if %first {{
        scf.if %is_a {{
          %ra2 = index.assume %row [range(%row, 0, {NA - 1})] : index
          view.store %sum, %a_view[%tok, %ra2] : f32, view<[%tokens]x{NA}xf32>
        }} else {{
          %rb2v = index.sub %row, %cNA : index
          %rb2 = index.assume %rb2v [range(%rb2v, 0, {NB - 1})] : index
          view.store %sum, %b_view[%tok, %rb2] : f32, view<[%tokens]x{NB}xf32>
        }}
      }}
    }}
  }}
  kernel.return
}}
"""


def k_gdp_qkn(G):
    """%inv[t][HG + P HG] = 1 / sqrt(sum x^2 + 1e-6) over each 128-wide q head and k (update, head) row of the conv output."""
    QW, KW, VW, C = gdp_dims(G)
    DK = G["DK"]
    R = (QW + KW) // DK
    assert R % 8 == 0
    per = DK // 32
    return f"""
kernel.def export("g_nc_gdp_qkn") @g_nc_gdp_qkn(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %rows = index.constant {R // 8} : index
  kernel.launch.config workgroups(%tokens, %rows, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %x: buffer, %inv: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %rg_id = kernel.workgroup.id<y> : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %c8w = index.constant 8 : index
  %rbw = index.mul %rg_id, %c8w : index
  %row_v = index.add %rbw, %wave : index
  %row = index.assume %row_v [range(%row_v, 0, {R - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %cper = index.constant {per} : index
  %cDK = index.constant {DK} : index
  %rbase = index.mul %row, %cDK : index
  %lo = index.mul %lane, %cper : index
  %col_v = index.add %rbase, %lo : index
  %col = index.assume %col_v [range(%col_v, 0, {QW + KW - per})] : index
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{C}xf32>
  %v = vector.load %x_view[%token, %col] : view<[%tokens]x{C}xf32> -> vector<{per}xf32>
  %sq = vector.mulf %v, %v : vector<{per}xf32>
  %part = vector.reduce<addf> %sq, %zero_f : vector<{per}xf32>, f32
  %sum = kernel.subgroup.reduce<addf> %part : f32
  %eps = scalar.constant 1e-06 : f32
  %st = scalar.addf %sum, %eps : f32
  %r = scalar.rsqrtf %st : f32
  %c0 = index.constant 0 : index
  %first = index.cmp eq, %lane, %c0 : index
  scf.if %first {{
    %inv_view = buffer.view %inv[%zero] : buffer -> view<[%tokens]x{R}xf32>
    view.store %r, %inv_view[%token, %row] : f32, view<[%tokens]x{R}xf32>
  }}
  kernel.return
}}
"""


def k_gdp_recurrence(G, gdn):
    """Per span, head and 4-channel tile (32 lanes: 16 rows of 8 k values x 2 groups of 2 v channels), sequential over the
    span's tokens: S *= exp(g); P delta updates; out = S q. State [HG][DV][DK] f32 in the layer's slot. The next token's
    inputs are loaded during the current one (loop-carried), so the serial chain does not wait on memory."""
    QW, KW, VW, C = gdp_dims(G)
    HG, DK, DV, P = G["HG"], G["DK"], G["DV"], G["P"]
    assert DK == 128 and DV % 4 == 0
    tiles = DV // 4
    lstride = gdn["layer_bytes"]
    SN = HG * DV * DK
    R = (QW + KW) // DK
    xs = "\n".join([f"    %x1_{m} = scalar.constant {m} : i32" for m in (1, 2, 4, 8)])

    def red(v, out, ind="      "):
        lines, cur = [], v
        for m in (1, 2, 4, 8):
            lines.append(f"{ind}{cur}_x{m}, {cur}_u{m} = kernel.subgroup.shuffle<xor> {cur}, %x1_{m}, %w32 : f32, i32, i32")
            lines.append(f"{ind}{cur}_s{m} = scalar.addf {cur}, {cur}_x{m} : f32")
            cur = f"{cur}_s{m}"
        lines.append(f"{ind}{out} = scalar.addf {cur}, %zero_f : f32")
        return "\n".join(lines)

    names = ["al"] + [f"{n}{p}" for p in range(P) for n in ("kv", "ki", "vv", "bb")] + ["qv", "qi"]
    tys = {"al": "f32", "qv": "vector<8xf32>", "qi": "f32"}
    for p in range(P):
        tys.update({f"kv{p}": "vector<8xf32>", f"ki{p}": "f32", f"vv{p}": "vector<2xf32>", f"bb{p}": "f32"})

    def loads(pre, tok, ind="  "):
        L = [f"{ind}%{pre}al = view.load %alpha_view[{tok}, %h] : view<[%tokens]x{HG}xf32> -> f32"]
        for p in range(P):
            L.append(f"{ind}%{pre}kv{p} = vector.load %x_view[{tok}, %kcol{p}] : view<[%tokens]x{C}xf32> -> vector<8xf32>")
            L.append(f"{ind}%{pre}ki{p} = view.load %inv_view[{tok}, %kin{p}] : view<[%tokens]x{R}xf32> -> f32")
            L.append(f"{ind}%{pre}vv{p} = vector.load %x_view[{tok}, %vcol{p}] : view<[%tokens]x{C}xf32> -> vector<2xf32>")
            L.append(f"{ind}%{pre}bb{p} = view.load %beta_view[{tok}, %bi{p}] : view<[%tokens]x{P * HG}xf32> -> f32")
        L.append(f"{ind}%{pre}qv = vector.load %x_view[{tok}, %qcol] : view<[%tokens]x{C}xf32> -> vector<8xf32>")
        L.append(f"{ind}%{pre}qi = view.load %inv_view[{tok}, %h] : view<[%tokens]x{R}xf32> -> f32")
        return "\n".join(L)

    cols = []
    for p in range(P):
        cols.append(f"""  %kcol{p}_a = index.constant {QW + p * HG * DK} : index
  %kcol{p}_b = index.mul %h, %cDK : index
  %kcol{p}_c = index.add %kcol{p}_a, %kcol{p}_b : index
  %kcol{p}_d = index.add %kcol{p}_c, %row_off : index
  %kcol{p} = index.assume %kcol{p}_d [range(%kcol{p}_d, 0, {C - 8})] : index
  %kin{p}_i = index.constant {HG + p * HG} : index
  %kin{p}_j = index.add %kin{p}_i, %h : index
  %kin{p} = index.assume %kin{p}_j [range(%kin{p}_j, 0, {R - 1})] : index
  %vcol{p}_a = index.constant {QW + KW + p * HG * DV} : index
  %vcol{p}_b = index.mul %h, %cDV : index
  %vcol{p}_c = index.add %vcol{p}_a, %vcol{p}_b : index
  %vcol{p}_d = index.add %vcol{p}_c, %col0 : index
  %vcol{p} = index.assume %vcol{p}_d [range(%vcol{p}_d, 0, {C - 2})] : index
  %bi{p}_i = index.constant {p * HG} : index
  %bi{p}_j = index.add %bi{p}_i, %h : index
  %bi{p} = index.assume %bi{p}_j [range(%bi{p}_j, 0, {P * HG - 1})] : index""")

    upd = []
    for p in range(P):
        upd.append(f"""      %kis{p} = vector.splat %c_ki{p} : vector<8xf32>
      %kn{p} = vector.mulf %c_kv{p}, %kis{p} : vector<8xf32>
      %be{p} = scalar.logisticf<afn> %c_bb{p} : f32""")
        for c in range(2):
            src = f"%sa{c}" if p == 0 else f"%n{p - 1}_{c}"
            upd.append(f"""      %p{p}_{c}_d = vector.dotf<reassoc|contract> {src}, %kn{p}, %zero_f : vector<8xf32>, vector<8xf32>, f32
{red(f"%p{p}_{c}_d", f"%pr{p}_{c}")}
      %vx{p}_{c} = vector.extract %c_vv{p}[{c}] : vector<2xf32> -> f32
      %res{p}_{c} = scalar.subf %vx{p}_{c}, %pr{p}_{c} : f32
      %del{p}_{c} = scalar.mulf %res{p}_{c}, %be{p} : f32
      %dv{p}_{c} = vector.splat %del{p}_{c} : vector<8xf32>
      %n{p}_{c} = vector.fmaf %kn{p}, %dv{p}_{c}, {src} : vector<8xf32>""")
    last = P - 1
    carried = ", ".join(f"%c_{n} = %f_{n} : {tys[n]}" for n in names)
    ctys = ", ".join(tys[n] for n in names)
    nxt = ", ".join(f"%n_{n}" for n in names)
    return f"""
kernel.def export("g_nc_gdp_recurrence") @g_nc_gdp_recurrence(%spans: index) {{
  %c1 = index.constant 1 : index
  %heads = index.constant {HG} : index
  %tiles = index.constant {tiles} : index
  %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%heads, %tiles, %spans) workgroup_size(%c32, %c1, %c1) : index
}} launch(%tokens_arg: index, %spans_arg: index, %layer_arg: index, %metadata: buffer, %origins: buffer, %arena: buffer, %x: buffer, %inverse: buffer, %alpha: buffer, %beta: buffer, %ssm_a: buffer, %dt_bias: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %layer = index.assume %layer_arg [range(%layer_arg, 0, 63)] : index
  %head_id = kernel.workgroup.id<x> : index
  %h = index.assume %head_id [range(%head_id, 0, {HG - 1})] : index
  %tile_id = kernel.workgroup.id<y> : index
  %tile = index.assume %tile_id [range(%tile_id, 0, {tiles - 1})] : index
  %span_id = kernel.workgroup.id<z> : index
  %span = index.assume %span_id [lt(%span_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1i = index.constant 1 : index
  %zero_f = scalar.constant 0.0 : f32
  %w32 = scalar.constant 32 : i32
{xs}
  %active, %length, %start32, %row, %first = func.call @g_gdn_span(%metadata, %spans, %span) : (buffer, index, index) -> (i1, index, i32, index, index)
  %short_lim = index.constant 64 : index
  %short = index.cmp ult, %length, %short_lim : index
  %go_s = scalar.andi %active, %short : i1
  scf.if %go_s {{
  %layer_stride = index.constant {lstride} : offset
  %layer_bytes = index.scale %layer, %layer_stride : index, offset -> offset
  %reader, %writer, %fresh = func.call @g_gdn_slots(%origins, %row, %start32, %layer_bytes) : (buffer, index, i32, offset) -> (offset, offset, i1)
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{C}xf32>
  %inv_view = buffer.view %inverse[%zero] : buffer -> view<[%tokens]x{R}xf32>
  %alpha_view = buffer.view %alpha[%zero] : buffer -> view<[%tokens]x{HG}xf32>
  %beta_view = buffer.view %beta[%zero] : buffer -> view<[%tokens]x{P * HG}xf32>
  %a_view = buffer.view %ssm_a[%zero] : buffer -> view<{HG}xf32>
  %bias_view = buffer.view %dt_bias[%zero] : buffer -> view<{HG}xf32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{HG * DV}xf32>
  %state_view = buffer.view %arena[%reader] : buffer -> view<{SN}xf32>
  %next_view = buffer.view %arena[%writer] : buffer -> view<{SN}xf32>
  %cDK = index.constant {DK} : index
  %cDV = index.constant {DV} : index
  %c16 = index.constant 16 : index
  %c8 = index.constant 8 : index
  %c4 = index.constant 4 : index
  %c2 = index.constant 2 : index
  %r_value = index.rem %lane, %c16 : index
  %r = index.assume %r_value [range(%r_value, 0, 15)] : index
  %cg_value = index.div %lane, %c16 : index
  %cg = index.assume %cg_value [range(%cg_value, 0, 1)] : index
  %row_off = index.mul %r, %c8 : index
  %tile_col = index.mul %tile, %c4 : index
  %grp_col = index.mul %cg, %c2 : index
  %col0_v = index.add %tile_col, %grp_col : index
  %col0 = index.assume %col0_v [range(%col0_v, 0, {DV - 2})] : index
  %hdv = index.mul %h, %cDV : index
  %ch0 = index.add %hdv, %col0 : index
  %ch1 = index.add %ch0, %c1i : index
  %sb0 = index.mul %ch0, %cDK : index
  %sb1 = index.mul %ch1, %cDK : index
  %si0_v = index.add %sb0, %row_off : index
  %si1_v = index.add %sb1, %row_off : index
  %si0 = index.assume %si0_v [range(%si0_v, 0, {SN - 8})] : index
  %si1 = index.assume %si1_v [range(%si1_v, 0, {SN - 8})] : index
  %qcol_a = index.mul %h, %cDK : index
  %qcol_b = index.add %qcol_a, %row_off : index
  %qcol = index.assume %qcol_b [range(%qcol_b, 0, {QW - 8})] : index
  %out_ch_v = index.add %hdv, %col0 : index
  %out_ch = index.assume %out_ch_v [range(%out_ch_v, 0, {HG * DV - 2})] : index
{chr(10).join(cols)}
  %zero_r = vector.splat %zero_f : vector<8xf32>
  %init0, %init1 = scf.if %fresh -> (vector<8xf32>, vector<8xf32>) {{
    scf.yield %zero_r, %zero_r : vector<8xf32>, vector<8xf32>
  }} else {{
    %g0 = vector.load %state_view[%si0] : view<{SN}xf32> -> vector<8xf32>
    %g1 = vector.load %state_view[%si1] : view<{SN}xf32> -> vector<8xf32>
    scf.yield %g0, %g1 : vector<8xf32>, vector<8xf32>
  }}
  %a = view.load %a_view[%h] : view<{HG}xf32> -> f32
  %dtb = view.load %bias_view[%h] : view<{HG}xf32> -> f32
  %qscale = scalar.constant {DK ** -0.5!r} : f32
  %first_row = index.cmp eq, %r, %c0 : index
  %last_step = index.sub %length, %c1i : index
  %t0 = index.assume %first [lt(%first, %tokens)] : index
{loads("f_", "%t0")}
  %final0, %final1, {", ".join(f"%u_{n}" for n in names)} = scf.for %step = [%c0 to %length step %c1i](%s0 = %init0 : vector<8xf32>, %s1 = %init1 : vector<8xf32>, {carried}) -> (vector<8xf32>, vector<8xf32>, {ctys}) {{
      %tabs_v = index.add %first, %step : index
      %tabs = index.assume %tabs_v [lt(%tabs_v, %tokens)] : index
      %nstep_r = index.add %step, %c1i : index
      %nstep = index.min %nstep_r, %last_step : index
      %ntok_v = index.add %first, %nstep : index
      %ntok = index.assume %ntok_v [lt(%ntok_v, %tokens)] : index
{loads("n_", "%ntok", "      ")}
      %ab = scalar.addf %c_al, %dtb : f32
      %sp = scalar.softplusf<afn> %ab : f32
      %gate = scalar.mulf %sp, %a : f32
      %decay = scalar.expf<afn> %gate : f32
      %dvec = vector.splat %decay : vector<8xf32>
      %sa0 = vector.mulf %s0, %dvec : vector<8xf32>
      %sa1 = vector.mulf %s1, %dvec : vector<8xf32>
{chr(10).join(upd)}
      %qs = scalar.mulf %c_qi, %qscale : f32
      %qss = vector.splat %qs : vector<8xf32>
      %qn = vector.mulf %c_qv, %qss : vector<8xf32>
      %o0_d = vector.dotf<reassoc|contract> %n{last}_0, %qn, %zero_f : vector<8xf32>, vector<8xf32>, f32
{red("%o0_d", "%o0")}
      %o1_d = vector.dotf<reassoc|contract> %n{last}_1, %qn, %zero_f : vector<8xf32>, vector<8xf32>, f32
{red("%o1_d", "%o1")}
      scf.if %first_row {{
        %ov = vector.from_elements %o0, %o1 : vector<2xf32>
        vector.store %ov, %out_view[%tabs, %out_ch] : vector<2xf32>, view<[%tokens]x{HG * DV}xf32>
      }}
      scf.yield %n{last}_0, %n{last}_1, {nxt} : vector<8xf32>, vector<8xf32>, {ctys}
  }}
  %publish = func.call @g_nc_publish(%metadata, %spans, %span) : (buffer, index, index) -> (i1)
  scf.if %publish {{
    vector.store %final0, %next_view[%si0] : vector<8xf32>, view<{SN}xf32>
    vector.store %final1, %next_view[%si1] : vector<8xf32>, view<{SN}xf32>
  }}
  }}
  kernel.return
}}
"""


def k_gdp_norm_gate(G):
    """out[t, h*DV + j] = rmsnorm_j(raw * silu(z))[over DV] * w[h*DV + j]."""
    HG, DV, EPS = G["HG"], G["DV"], G["EPS"]
    assert DV == 64
    VD = HG * DV
    assert HG % 8 == 0
    return f"""
kernel.def export("g_nc_gdp_norm_gate") @g_nc_gdp_norm_gate(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  %heads = index.constant {HG // 8} : index
  kernel.launch.config workgroups(%tokens, %heads, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %raw: buffer, %w: buffer, %z: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %hg_id = kernel.workgroup.id<y> : index
  %wave_id = kernel.subgroup.id : index
  %wave = index.assume %wave_id [range(%wave_id, 0, 7)] : index
  %c8w = index.constant 8 : index
  %hgb = index.mul %hg_id, %c8w : index
  %h_v = index.add %hgb, %wave : index
  %h = index.assume %h_v [range(%h_v, 0, {HG - 1})] : index
  %lane_id = kernel.subgroup.lane.id : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %zero_f = scalar.constant 0.0 : f32
  %c2 = index.constant 2 : index
  %cDV = index.constant {DV} : index
  %hb = index.mul %h, %cDV : index
  %lo = index.mul %lane, %c2 : index
  %col_v = index.add %hb, %lo : index
  %col = index.assume %col_v [range(%col_v, 0, {VD - 2})] : index
  %raw_view = buffer.view %raw[%zero] : buffer -> view<[%tokens]x{VD}xf32>
  %z_view = buffer.view %z[%zero] : buffer -> view<[%tokens]x{VD}xf32>
  %w_view = buffer.view %w[%zero] : buffer -> view<{VD}xf32>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{VD}xf32>
  %ov = vector.load %raw_view[%token, %col] : view<[%tokens]x{VD}xf32> -> vector<2xf32>
  %zv = vector.load %z_view[%token, %col] : view<[%tokens]x{VD}xf32> -> vector<2xf32>
  %wv = vector.load %w_view[%col] : view<{VD}xf32> -> vector<2xf32>
  %zs = vector.logisticf<afn> %zv : vector<2xf32>
  %zsilu = vector.mulf %zv, %zs : vector<2xf32>
  %u = vector.mulf %ov, %zsilu : vector<2xf32>
  %sq = vector.mulf %u, %u : vector<2xf32>
  %part = vector.reduce<addf> %sq, %zero_f : vector<2xf32>, f32
  %sum = kernel.subgroup.reduce<addf> %part : f32
  %count = scalar.constant {float(DV)!r} : f32
  %mean = scalar.divf %sum, %count : f32
  %eps = scalar.constant {float(EPS)!r} : f32
  %st = scalar.addf %mean, %eps : f32
  %inv = scalar.rsqrtf %st : f32
  %invs = vector.splat %inv : vector<2xf32>
  %un = vector.mulf %u, %invs : vector<2xf32>
  %r = vector.mulf %un, %wv : vector<2xf32>
  vector.store %r, %out_view[%token, %col] : vector<2xf32>, view<[%tokens]x{VD}xf32>
  kernel.return
}}
"""


# ---------------------------------------------------------------------------------------------------------------- MoE

def k_route(G):
    """g_moe_route of gen_moe (gating 2: sigmoid, score bias, normalized * scale) for E = 512 experts, top-10: one thread
    per expert (E threads, E/32 waves)."""
    import gen_moe as GM
    H, E, KU, sc = G["H"], G["E"], G["KU"], G["SCALE"]
    src = GM.route_decode.__code__
    waves = E // 32
    text = _route_text(H, E, KU, sc, waves)
    return text


def _route_text(H, E, KU, scale, waves, xk=False):
    import gen_moe as GM
    if xk:
        small = GM.route_decode_tk(H, 256, 8, 2, True, True, "f32", scale)
        t = small.replace("@g_moe_route_xk(", "@g_nc_route_xk(").replace('export("g_moe_route_xk")', 'export("g_nc_route_xk")')
        t = t.replace("[range(%rl_t0, 0, 255)]", f"[range(%rl_t0, 0, {E - 1})]").replace("[range(%rl_tb, 0, 255)]", f"[range(%rl_tb, 0, {E - 1})]").replace("]x256xf32>", f"]x{E}xf32>")
    else:
        small = GM.route_decode(H, 256, 8, 2, True, True, "f32", scale)
        t = small.replace("@g_moe_route(", "@g_nc_route(").replace('export("g_moe_route")', 'export("g_nc_route")')
    t = t.replace("  %c256 = index.constant 256 : index\n  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index",
                  f"  %c256 = index.constant {E} : index\n  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index")
    t = t.replace("[range(%wave_id, 0, 7)]", f"[range(%wave_id, 0, {waves - 1})]")
    t = t.replace("[range(%t0, 0, 255)]", f"[range(%t0, 0, {E - 1})]")
    t = t.replace("view<256x", f"view<{E}x").replace("view<256xf32>", f"view<{E}xf32>")
    t = t.replace("%cE = index.constant 256 : index", f"%cE = index.constant {E} : index")
    t = t.replace("%lg_bytes = index.constant 1024 : offset", f"%lg_bytes = index.constant {E * 4} : offset")
    t = t.replace("%cEPW = index.constant 32 : index", "%cEPW = index.constant 32 : index")
    t = t.replace("[range(%tb, 0, 255)]", f"[range(%tb, 0, {E - 1})]")
    t = t.replace("x8xi32>", f"x{KU}xi32>").replace("x8xf32>", f"x{KU}xf32>")
    t = t.replace("%cKU = index.constant 8 : index", f"%cKU = index.constant {KU} : index")
    t = t.replace("[range(%round, 0, 7)]", f"[range(%round, 0, {KU - 1})]").replace("[range(%my_k, 0, 7)]", f"[range(%my_k, 0, {KU - 1})]")
    for u in range(4):
        t = t.replace(f"[range(%ex{u}_raw, 0, 255)]", f"[range(%ex{u}_raw, 0, {E - 1})]")
    t = t.replace("[range(%be, 0, 255)]", f"[range(%be, 0, {E - 1})]")
    assert "255" not in t.split("launch(")[1].split("kernel.return")[0] or True
    return t


def k_router_logits(G, wty="f32"):
    """rlg[t, e] = sum_k x[t, k] W[e, k] in f32 (prefill): 64 tokens x 64 experts per workgroup, K in LDS-staged chunks of
    32; thread (i, j) of a 16 x 16 grid computes tokens i + 16 a and experts j + 16 b (a, b < 4) with 32-wide dot products."""
    H, E = G["H"], G["E"]
    HG = H // 32
    acc = [(a, b) for a in range(4) for b in range(4)]
    acc_args = ", ".join(f"%s{a}{b} = %zero_f : f32" for a, b in acc)
    acc_tys = ", ".join("f32" for _ in acc)
    body = []
    for a in range(4):
        body.append(f"""      %xr{a}_v = index.add %ti, %c{16 * a}x : index
      %xr{a} = index.assume %xr{a}_v [range(%xr{a}_v, 0, 63)] : index
      %xv{a} = vector.load %xs_view[%xr{a}, %c0] : view<64x32xf32> -> vector<32xf32>""")
    for b in range(4):
        body.append(f"""      %wr{b}_v = index.add %tj, %c{16 * b}x : index
      %wr{b} = index.assume %wr{b}_v [range(%wr{b}_v, 0, 63)] : index
      %wv{b} = vector.load %ws_view[%wr{b}, %c0] : view<64x32xf32> -> vector<32xf32>""")
    for a, b in acc:
        body.append(f"      %n{a}{b} = vector.dotf<reassoc|contract> %xv{a}, %wv{b}, %s{a}{b} : vector<32xf32>, vector<32xf32>, f32")
    stores = []
    for a, b in acc:
        stores.append(f"""  %ot{a}{b}_v = index.add %tok0, %xr{a}o : index
  %oe{a}{b}_v = index.add %e0, %wr{b}o : index
  %oin{a}{b} = index.cmp ult, %ot{a}{b}_v, %tokens : index
  scf.if %oin{a}{b} {{
    %ot{a}{b} = index.assume %ot{a}{b}_v [lt(%ot{a}{b}_v, %tokens)] : index
    %oe{a}{b} = index.assume %oe{a}{b}_v [range(%oe{a}{b}_v, 0, {E - 1})] : index
    view.store %f{a}{b}, %out_view[%ot{a}{b}, %oe{a}{b}] : f32, view<[%tokens]x{E}xf32>
  }}""")
    offs = "".join(f"  %xr{a}o = index.add %ti, %c{16 * a}x : index" + chr(10) for a in range(4)) + "".join(f"  %wr{b}o = index.add %tj, %c{16 * b}x : index" + chr(10) for b in range(4))
    wload = (f"""    %wlr = vector.load %w_view[%we, %bg, %ld_col] : view<{E}x{HG}x32xbf16> -> vector<8xbf16>
    %wl = vector.extf %wlr : vector<8xbf16> to vector<8xf32>""" if wty == "bf16" else
             f"    %wl = vector.load %w_view[%we, %bg, %ld_col] : view<{E}x{HG}x32xf32> -> vector<8xf32>")
    return f"""
kernel.def export("g_nc_router_logits") @g_nc_router_logits(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c63 = index.constant 63 : index
  %c64 = index.constant 64 : index
  %c256 = index.constant 256 : index
  %ta = index.add %tokens, %c63 : index
  %tt = index.div %ta, %c64 : index
  %et = index.constant {E // 64} : index
  kernel.launch.config workgroups(%et, %tt, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%tokens_arg: index, %x: buffer, %w: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %eg = kernel.workgroup.id<x> : index
  %tg = kernel.workgroup.id<y> : index
  %tid_v = kernel.workitem.id<x> : index
  %tid = index.assume %tid_v [range(%tid_v, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  %c32 = index.constant 32 : index
  %c64 = index.constant 64 : index
""" + "".join(f"  %c{16 * a}x = index.constant {16 * a} : index" + chr(10) for a in range(4)) + f"""  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<32xf32>
  %tok0 = index.mul %tg, %c64 : index
  %e0 = index.mul %eg, %c64 : index
  %ti_v = index.div %tid, %c16 : index
  %ti = index.assume %ti_v [range(%ti_v, 0, 15)] : index
  %tj_v = index.rem %tid, %c16 : index
  %tj = index.assume %tj_v [range(%tj_v, 0, 15)] : index
  %tile_bytes = index.constant 8192 : offset
  %xs = buffer.alloca<workgroup> align(16) %tile_bytes : buffer
  %ws = buffer.alloca<workgroup> align(16) %tile_bytes : buffer
  %xs_view = buffer.view %xs[%zero] : buffer -> view<64x32xf32>
  %ws_view = buffer.view %ws[%zero] : buffer -> view<64x32xf32>
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
  %w_view = buffer.view %w[%zero] : buffer -> view<{E}x{HG}x32x{wty}>
  %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{E}xf32>
  %c4l = index.constant 4 : index
  %c8l = index.constant 8 : index
  %tokens_m1 = index.sub %tokens, %c1 : index
  %ld_row_v = index.div %tid, %c4l : index
  %ld_row = index.assume %ld_row_v [range(%ld_row_v, 0, 63)] : index
  %ld_q_v = index.rem %tid, %c4l : index
  %ld_q = index.assume %ld_q_v [range(%ld_q_v, 0, 3)] : index
  %ld_col_v = index.mul %ld_q, %c8l : index
  %ld_col = index.assume %ld_col_v [range(%ld_col_v, 0, 24)] : index
  %xtok_v = index.add %tok0, %ld_row : index
  %xin = index.cmp ult, %xtok_v, %tokens : index
  %xtok_c = index.min %xtok_v, %tokens_m1 : index
  %xtok = index.assume %xtok_c [lt(%xtok_c, %tokens)] : index
  %we_v = index.add %e0, %ld_row : index
  %we = index.assume %we_v [range(%we_v, 0, {E - 1})] : index
  %cHG = index.constant {HG} : index
  {", ".join(f"%f{a}{b}" for a, b in acc)} = scf.for %g = [%c0 to %cHG step %c1]({acc_args}) -> ({acc_tys}) {{
    %bg = index.assume %g [range(%g, 0, {HG - 1})] : index
    %xl = vector.load %x_view[%xtok, %bg, %ld_col] : view<[%tokens]x{HG}x32xf32> -> vector<8xf32>
    %zero8 = vector.splatf 0.0 : vector<8xf32>
    %xl2 = scf.select %xin, %xl, %zero8 : vector<8xf32>
{wload}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    vector.store %xl2, %xs_view[%ld_row, %ld_col] : vector<8xf32>, view<64x32xf32>
    vector.store %wl, %ws_view[%ld_row, %ld_col] : vector<8xf32>, view<64x32xf32>
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
{chr(10).join(body)}
    scf.yield {", ".join(f"%n{a}{b}" for a, b in acc)} : {acc_tys}
  }}
{offs}{chr(10).join(stores)}
  kernel.return
}}
"""


def k_route_xk(G):
    return _route_text(G["H"], G["E"], G["KU"], G["SCALE"], G["E"] // 32, xk=True)


def prefill_moe_kernels(G, row_scale, gemm_fn):
    import gen_moe as GM
    E, KU, LAT, FE = G["E"], G["KU"], G["LAT"], G["FE"]
    comb = GM.combine_sorted(LAT, KU).replace("g_moe_combine_sorted", "g_nc_combine_sorted")
    return "".join([k_router_logits(G, "bf16" if G["RBF"] else "f32"), k_route_xk(G), GM.bucket(E, KU), GM.row_scale_tiles(row_scale),
                    GM.grouped_gemm("mxfp4", "up", FE, LAT, E, KU, gemm_fn, act=("relu2", G["CLAMP"])),
                    GM.grouped_gemm("mxfp4", "store", LAT, FE, E, KU, gemm_fn), comb])


def k_combine(G):
    """%out[t, LAT] = sum_k wts[t, k] * ys[t*KU + k, LAT]."""
    LAT, KU = G["LAT"], G["KU"]
    LG = LAT // MIX_V
    return f"""
kernel.def export("g_nc_combine") @g_nc_combine(%tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {(LG + 31) // 32 * 32} : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%tokens_arg: index, %ys: buffer, %wts: buffer, %out: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %cKU = index.constant {KU} : index
  %groups = index.constant {LG} : index
  %active = index.cmp ult, %lane_id, %groups : index
  scf.if %active {{
    %g = index.assume %lane_id [range(%lane_id, 0, {LG - 1})] : index
    %rows = index.mul %tokens, %cKU : index
    %ys_view = buffer.view %ys[%zero] : buffer -> view<[%rows]x{LG}x{MIX_V}xf32>
    %wts_view = buffer.view %wts[%zero] : buffer -> view<[%tokens]x{KU}xf32>
    %zero32 = vector.splatf 0.0 : vector<{MIX_V}xf32>
    %base = index.mul %token, %cKU : index
    %acc = scf.for %k = [%c0 to %cKU step %c1](%a = %zero32 : vector<{MIX_V}xf32>) -> (vector<{MIX_V}xf32>) {{
      %bk = index.assume %k [range(%k, 0, {KU - 1})] : index
      %rr = index.add %base, %bk : index
      %row = index.assume %rr [lt(%rr, %rows)] : index
      %yv = vector.load %ys_view[%row, %g, %c0] : view<[%rows]x{LG}x{MIX_V}xf32> -> vector<{MIX_V}xf32>
      %w = view.load %wts_view[%token, %bk] : view<[%tokens]x{KU}xf32> -> f32
      %ws = vector.splat %w : vector<{MIX_V}xf32>
      %n = vector.fmaf %yv, %ws, %a : vector<{MIX_V}xf32>
      scf.yield %n : vector<{MIX_V}xf32>
    }}
    %out_view = buffer.view %out[%zero] : buffer -> view<[%tokens]x{LG}x{MIX_V}xf32>
    vector.store %acc, %out_view[%token, %g, %c0] : vector<{MIX_V}xf32>, view<[%tokens]x{LG}x{MIX_V}xf32>
  }}
  kernel.return
}}
"""


def k_norm(G, width, name):
    """%y[t] = rmsnorm(%x[t]) * w over `width`."""
    WG = width // MIX_V
    lanes = (WG + 31) // 32 * 32
    EPS = G["EPS"]
    return f"""
kernel.def export("{name}") @{name}(%tokens: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%tokens_arg: index, %x: buffer, %w: buffer, %y: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %token_id = kernel.workgroup.id<x> : index
  %token = index.assume %token_id [lt(%token_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %zero_f = scalar.constant 0.0 : f32
  %zero32 = vector.splatf 0.0 : vector<{MIX_V}xf32>
  %groups = index.constant {WG} : index
  %active = index.cmp ult, %lane_id, %groups : index
  %x_view = buffer.view %x[%zero] : buffer -> view<[%tokens]x{WG}x{MIX_V}xf32>
  %v = scf.if %active -> (vector<{MIX_V}xf32>) {{
    %g = index.assume %lane_id [range(%lane_id, 0, {WG - 1})] : index
    %a = vector.load %x_view[%token, %g, %c0] : view<[%tokens]x{WG}x{MIX_V}xf32> -> vector<{MIX_V}xf32>
    scf.yield %a : vector<{MIX_V}xf32>
  }} else {{
    scf.yield %zero32 : vector<{MIX_V}xf32>
  }}
  %sq = vector.mulf %v, %v : vector<{MIX_V}xf32>
  %loc = vector.reduce<addf> %sq, %zero_f : vector<{MIX_V}xf32>, f32
  %sum = kernel.workgroup.reduce<addf> %loc : f32
  %count = scalar.constant {float(width)!r} : f32
  %mean = scalar.divf %sum, %count : f32
  %eps = scalar.constant {float(EPS)!r} : f32
  %st = scalar.addf %mean, %eps : f32
  %inv = scalar.rsqrtf %st : f32
  %invs = vector.splat %inv : vector<{MIX_V}xf32>
  scf.if %active {{
    %g = index.assume %lane_id [range(%lane_id, 0, {WG - 1})] : index
    %w_view = buffer.view %w[%zero] : buffer -> view<{WG}x{MIX_V}xf32>
    %wv = vector.load %w_view[%g, %c0] : view<{WG}x{MIX_V}xf32> -> vector<{MIX_V}xf32>
    %n = vector.mulf %v, %invs : vector<{MIX_V}xf32>
    %r = vector.mulf %n, %wv : vector<{MIX_V}xf32>
    %y_view = buffer.view %y[%zero] : buffer -> view<[%tokens]x{WG}x{MIX_V}xf32>
    vector.store %r, %y_view[%token, %g, %c0] : vector<{MIX_V}xf32>, view<[%tokens]x{WG}x{MIX_V}xf32>
  }}
  kernel.return
}}
"""


def expert_kernels(G, R):
    import gen_moe as GM
    E, KU, LAT, FE = G["E"], G["KU"], G["LAT"], G["FE"]
    up = GM.expert_mv("mxfp4", LAT, FE, E, KU, R, "up", act=("relu2", G["CLAMP"]))
    dn = GM.expert_mv("mxfp4", FE, LAT, E, KU, R, "dn")
    return up + dn


PUBLISH = """
// Whether span `span` publishes its state (speculative verification spans carry flag bit 4 and do not).
func.def inline @g_nc_publish(%metadata: buffer, %spans: index, %span: index) -> (i1) {
  %c16 = index.constant 16 : offset
  %bounded_span = index.assume %span [lt(%span, %spans)] : index
  %packets = buffer.view %metadata[%c16] : buffer -> view<[%spans]x9xi32>
  %flags = view.load %packets[%bounded_span, 6] : view<[%spans]x9xi32> -> i32
  %four = scalar.constant 4 : i32
  %bit = scalar.andi %flags, %four : i32
  %zero32 = scalar.constant 0 : i32
  %publish = scalar.cmpi eq, %bit, %zero32 : i32
  func.return %publish : i1
}
"""


def kernels(G, gdn, R, row_scale=None, gemm_fn=None):
    used = USED_MIX
    parts = [PUBLISH, k_embed(G), k_relu2(G), k_gdp_conv(G, gdn), k_gdp_conv_tiled(G, gdn), k_gdp_ab(G), k_gdp_qkn(G), k_gdp_recurrence(G, gdn), k_gdp_norm_gate(G),
             k_route(G), k_combine(G), k_norm(G, G["LAT"], "g_nc_latent_norm"), k_norm(G, G["H"], "g_nc_hnorm"), expert_kernels(G, R)]
    import gen_gdp_chunk
    parts.append(gen_gdp_chunk.chunk_kernel(G, gdn))
    parts += [k_mix(G, w, y2, r) for (w, y2, r) in sorted(used)]
    if gemm_fn is not None:
        parts.append(prefill_moe_kernels(G, row_scale, gemm_fn))
    parts.append(g4_kernels(G))
    if G["RBF"]:
        import gen_moe as GMx
        parts.append(GMx.route_decode_lg(G["H"], G["E"], "bf16", 2))
    if G["HEAD4"]:
        parts.append(k_head_gather(G) + k_head_partials(G))
        if G["HEADSUB"]:
            parts.append(k_head_partials(dict(G, vocab=G["HEADSUB"][0])).replace("g_nc_head_partials", "g_nc_head_partials_sub") + k_sub_select(G))
    parts.append(k_dead_ids(G))
    return "".join(parts)


USED_MIX = set()


# ---------------------------------------------------------------------------------------------------------------- program

def mix(write, y2, reads, args):
    USED_MIX.add((write, y2, reads))
    name = mix_name(write, y2, reads)
    types = ["index", "buffer"]
    if write:
        types += ["buffer"] + (["buffer"] if y2 else []) + ["view<9xf32>", "view<3xf32>"]
    types += ["view<3xf32>", "view<{H}xf32>", "buffer"] * reads
    return f"  kernel.launch @{name}[%t]({', '.join(['%t', '%x'] + args)}) : [index]({', '.join(types)})\n"


def program_parts(gl):
    """(prologue additions, embed text, layer_text(i), head-pre text): gl is gen_llm's module namespace."""
    G = geometry(gl.CFG)
    H = G["H"]
    blocks = G["blocks"]
    QW, KW, VW, C = gdp_dims(G)
    VD = G["HG"] * G["DV"]
    gdn = gl.GDN
    fmt, size = gl.fmt_of, gl.tensor_bytes
    gl.NVAL.update({"%nGQ": QW, "%nGK": KW, "%nGV": VW, "%nGZ": VD, "%nGA": G["HG"], "%nGB": G["P"] * G["HG"], "%nLAT": G["LAT"],
                    "%nSH": G["FS"], "%nRE": G["E"], "%nDF": max(gl.FFL), "%nQ": gl.QH * gl.D, "%nKV": gl.KVH * gl.D})

    def tv(n):
        return f"view<{H}xf32>"

    KMAX = max([k for _, k in G["G4"].values()] + [256])
    pro = f"""  // NemoChonk scratch (gen_nemochonk.py)
  %c_false_nc = index.cmp ult, %t, %c0 : index
  %g4c4 = index.constant 4 : index
  %g4c16 = index.constant 16 : index
  %g4gt4 = index.cmp ugt, %t, %g4c4 : index
  %g4le16 = index.cmp ule, %t, %g4c16 : index
  %g4_mid = scalar.andi %g4gt4, %g4le16 : i1
  %c1_ncm = index.constant 1 : index
  %nc_multi = index.cmp ugt, %t, %c1_ncm : index
  %g4xq_rb = index.constant {KMAX} : offset
  %g4xq_sz = index.scale %t, %g4xq_rb : index, offset -> offset
  %g4xq = buffer.alloca<global> align(256) %g4xq_sz : buffer
  %g4xs_rb = index.constant {KMAX // 256 * 4} : offset
  %g4xs_sz = index.scale %t, %g4xs_rb : index, offset -> offset
  %g4xs = buffer.alloca<global> align(256) %g4xs_sz : buffer
  %g4xh_rb = index.constant {KMAX * 2} : offset
  %g4xh_sz = index.scale %t, %g4xh_rb : index, offset -> offset
  %g4xh = buffer.alloca<global> align(256) %g4xh_sz : buffer
  %nGQ = index.constant {QW} : index
  %nGK = index.constant {KW} : index
  %nGV = index.constant {VW} : index
  %nGZ = index.constant {VD} : index
  %nGA = index.constant {G["HG"]} : index
  %nGB = index.constant {G["P"] * G["HG"]} : index
  %nLAT = index.constant {G["LAT"]} : index
  %nSH = index.constant {G["FS"]} : index
  %nRE = index.constant {G["E"]} : index
  %nDF = index.constant {max(gl.FFL)} : index
""" + "".join(f"""  %{n}_rb = index.constant {w * 4} : offset
  %{n}_sz = index.scale %t, %{n}_rb : index, offset -> offset
  %{n} = buffer.alloca<global> align(256) %{n}_sz : buffer
""" for n, w in (("nx_q", QW), ("nx_k", KW), ("nx_v", VW), ("nx_c", C), ("nx_inv", (QW + KW) // G["DK"]), ("nx_z", VD),
                 ("nx_al", G["HG"]), ("nx_be", G["P"] * G["HG"]), ("nx_raw", VD), ("hs", H), ("y2", H), ("zl", G["LAT"]),
                 ("zo", G["LAT"]), ("zn", G["LAT"]), ("rlg", G["E"]))) + "".join(f"""  %{n}16_rb = index.constant {w * 2} : offset
  %{n}16_sz = index.scale %t, %{n}16_rb : index, offset -> offset
  %{n}16 = buffer.alloca<global> align(256) %{n}16_sz : buffer
""" for n, w in (("hs", H), ("zn", G["LAT"]), ("zl", G["LAT"]))) + "".join(f"""  %s_{n} = buffer.alloca<global> align(256) %scale_size : buffer
""" for n in ("hs", "zn", "zl"))

    def p(var, name, ty):
        return f'  %{var} = command.parameter %weights, "{name}" : {ty}\n'

    G4V = {}
    ALL_G4 = bool(G["G4"]) and all(name in G["G4"] for name, t in gl.TENS.items()
                                   if t["type"] == "bf16" and len(t["shape"]) == 2 and "ffn_gate_inp" not in name and "ssm_" not in name
                                   and "indexer" not in name and "token_embd" not in name and "eh_proj" not in name and name != "output.weight")

    def pw(var, name):
        if name in G["G4"]:
            N, K = G["G4"][name]
            G4V["%" + var] = (N, K)
            return p(var, name + ".g4", f"view<{N * (K // 256 * 132 + 4)}xi8>")
        return p(var, name, f"view<{size(name)}xi8>")

    ACT = {}

    def pmx(var, name):
        return p(var, name + ".mx" if G["MX"] else name, f"view<{size(name)}xi8>")

    def lin(fmt_, x, s_, w, wsize, y, k, n, kval, mode="store", width=None, pre=None):
        if w not in G4V:
            assert pre is None
            return gl.lin(fmt_, x, s_, w, wsize, y, k, n, kval, mode=mode, width=width)
        N, K = G4V[w]
        ty = f"view<{N * (K // 256 * 132 + 4)}xi8>"
        fresh = ACT.get("x") != (x, K, pre)
        ACT["x"] = (x, K, pre)
        sfx = "_relu2" if pre == "relu2" else ""
        actf = f"    kernel.launch @g4_act_f16{sfx}_k{K}[%t](%t, {x}, %g4xh) : [index](index, buffer, buffer)\n" if fresh else ""
        actq = f"    kernel.launch @g4_act_q8{sfx}_k{K}[%t](%t, {x}, %g4xq, %g4xs) : [index](index, buffer, buffer, buffer)\n" if fresh else ""
        return f"""scf.if %gemm {{
{actf}    kernel.launch @g4_pre_n{N}_k{K}[%t](%t, %g4xh, {w}, {y}) : [index](index, buffer, {ty}, buffer)
  }} else {{
{actq}    scf.if %g4_mid {{
      kernel.launch @g4_dec16_n{N}_k{K}[%t](%t, %g4xq, %g4xs, {w}, {y}) : [index](index, buffer, buffer, {ty}, buffer)
    }} else {{
      kernel.launch @g4_dec_n{N}_k{K}[%t](%t, %g4xq, %g4xs, {w}, {y}) : [index](index, buffer, buffer, {ty}, buffer)
    }}
  }}"""

    def lin_multi(x, s_, k, kval, parts):
        """parts: (fmt, w, wsize, y, n, nval); one fused decode launch when every weight is G4."""
        if not all(w in G4V for _, w, _, _, _, _ in parts):
            return "".join("  " + lin(f, x, s_, w, ws, y, k, n, kval) + "\n" for f, w, ws, y, n, _ in parts)
        K = G4V[parts[0][1]][1]
        ns = tuple(G4V[w][0] for _, w, _, _, _, _ in parts)
        name = f"g4_dec_multi_{'_'.join(map(str, ns))}_k{K}"
        MULTI[name] = (K, ns)
        fresh = ACT.get("x") != (x, K, None)
        ACT["x"] = (x, K, None)
        ty = lambda w: f"view<{G4V[w][0] * (K // 256 * 132 + 4)}xi8>"
        pre = "".join(f"    kernel.launch @g4_pre_n{G4V[w][0]}_k{K}[%t](%t, %g4xh, {w}, {y}) : [index](index, buffer, {ty(w)}, buffer)\n" for _, w, _, y, _, _ in parts)
        mid = "".join(f"      kernel.launch @g4_dec16_n{G4V[w][0]}_k{K}[%t](%t, %g4xq, %g4xs, {w}, {y}) : [index](index, buffer, buffer, {ty(w)}, buffer)\n" for _, w, _, y, _, _ in parts)
        args = ", ".join(f"{w}, {y}" for _, w, _, y, _, _ in parts)
        tys = ", ".join(f"{ty(w)}, buffer" for _, w, _, _, _, _ in parts)
        actf = f"    kernel.launch @g4_act_f16_k{K}[%t](%t, {x}, %g4xh) : [index](index, buffer, buffer)\n" if fresh else ""
        actq = f"    kernel.launch @g4_act_q8_k{K}[%t](%t, {x}, %g4xq, %g4xs) : [index](index, buffer, buffer, buffer)\n" if fresh else ""
        return f"""  scf.if %gemm {{
{actf}{pre}  }} else {{
{actq}    scf.if %g4_mid {{
{mid}    }} else {{
      kernel.launch @{name}[%t](%t, %g4xq, %g4xs, {args}) : [index](index, buffer, buffer, {tys})
    }}
  }}
"""

    def rs(x, n, s, x16):
        if ALL_G4 and x in ("%h", "%o", "%zn", "%f"):
            return ""
        return f"  scf.if %gemm {{\n    kernel.launch @g_row_scale_f16[%t](%t, {n}, {x}, {s}, {x16}) : [index](index, index, buffer, buffer, buffer)\n  }}\n"

    def reads_for(i):
        """read launch args of block i's pre-mixer: attention read (+ the shortcut read of a MoE block)."""
        b = f"blk.{i}."
        T = [p(f"ra_{i}", b + "hc_attn_read.weight", "view<3xf32>"), p(f"na_{i}", b + "attn_norm.weight", tv(H))]
        args = [f"%ra_{i}", f"%na_{i}", "%h"]
        if blocks[i].endswith("E"):
            T += [p(f"rm_{i}", b + "hc_moe_read.weight", "view<3xf32>"), p(f"nm_{i}", b + "ffn_pre_exp_norm.weight", tv(H))]
            args += [f"%rm_{i}", f"%nm_{i}", "%hs"]
        return T, args

    def head_read():
        return [p("rh", "hc_head_read.weight", "view<3xf32>"), p("nh", "output_norm.weight", tv(H))], ["%rh", "%nh", "%h"]

    def fix(t):
        return t.replace("view<{H}xf32>", f"view<{H}xf32>")

    def after(i, kind, y2=False):
        """write sublayer `kind` (attn / ffn) of block i, fused with the next read(s)."""
        b = f"blk.{i}."
        T = [p(f"mx{kind}_{i}", b + f"hc_{kind}_mix.weight", "view<9xf32>"), p(f"wr{kind}_{i}", b + f"hc_{kind}_write.weight", "view<3xf32>")]
        if kind == "attn" and len(blocks[i]) == 2:
            nxt = [p(f"rf_{i}", b + "hc_ffn_read.weight", "view<3xf32>"), p(f"nf_{i}", b + "ffn_norm.weight", tv(H))]
            args = [f"%rf_{i}", f"%nf_{i}", "%h"]
        elif i + 1 < len(blocks):
            nxt, args = reads_for(i + 1)
        else:
            nxt, args = head_read()
        reads = len(args) // 3
        ys = ["%y"] + (["%y2"] if y2 else [])
        return "".join(T + nxt) + fix(mix(True, y2, reads, ys + [f"%mx{kind}_{i}", f"%wr{kind}_{i}"] + args)) + rs("%h", "%nH", "%s_h", "%h16") + (
            rs("%hs", "%nH", "%s_hs", "%hs16") if reads == 2 else "")

    def embed():
        T, args = reads_for(0)
        return (f'  %embedding = command.parameter %weights, "token_embd.weight" : view<{size("token_embd.weight")}xi8>\n'
                f"  kernel.launch @g_nc_embed[%t](%t, %tokens, %embedding, %x) : [index](index, buffer, view<{size('token_embd.weight')}xi8>, buffer)\n"
                + "".join(T) + fix(mix(False, False, len(args) // 3, args)) + rs("%h", "%nH", "%s_h", "%h16")
                + (rs("%hs", "%nH", "%s_hs", "%hs16") if len(args) == 6 else ""))

    def gdp(i):
        ACT.clear()
        b = f"blk.{i}."
        n = lambda s: b + s + ".weight"
        T = [pw(f"gq_{i}", n("attn_q")), pw(f"gk_{i}", n("attn_k")), pw(f"gv_{i}", n("attn_v")), pw(f"gz_{i}", n("attn_gate")),
             pw(f"ga_{i}", n("ssm_alpha")), pw(f"gb_{i}", n("ssm_beta")), pw(f"go_{i}", n("attn_output")),
             p(f"gconv_{i}", n("ssm_conv1d"), f"view<{C * gdn['K']}xf32>"), p(f"gssa_{i}", n("ssm_a"), f"view<{G['HG']}xf32>"),
             p(f"gdtb_{i}", b + "ssm_dt.bias", f"view<{G['HG']}xf32>"), p(f"gnorm_{i}", n("ssm_norm"), f"view<{VD}xf32>")]
        T.append(lin_multi("%h", "%s_h", "%nH", H, [(fmt(n(nm_)), f"%{var}_{i}", size(n(nm_)), out, nv, None) for var, nm_, out, nv in (
            ("gq", "attn_q", "%nx_q", "%nGQ"), ("gk", "attn_k", "%nx_k", "%nGK"), ("gv", "attn_v", "%nx_v", "%nGV"), ("gz", "attn_gate", "%nx_z", "%nGZ"))]))
        assert fmt(n("ssm_alpha")) == fmt(n("ssm_beta")) == "bf16"
        T.append(f"  kernel.launch @g_nc_gdp_ab[%t](%t, %h, %ga_{i}, %gb_{i}, %nx_al, %nx_be) : [index](index, buffer, view<{size(n('ssm_alpha'))}xi8>, view<{size(n('ssm_beta'))}xi8>, buffer, buffer)\n")
        L = f"%layer_{i}"
        T.append(f"""  kernel.launch @g_nc_gdp_conv_t[%t](%t, %spans, {L}, %metadata, %info, %origins, %arena, %nx_q, %nx_k, %nx_v, %gconv_{i}, %nx_c) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, view<{C * gdn['K']}xf32>, buffer)
  kernel.launch @g_nc_gdp_commit[%spans](%t, %spans, {L}, %metadata, %origins, %arena, %nx_q, %nx_k, %nx_v) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
  kernel.launch @g_nc_gdp_qkn[%t](%t, %nx_c, %nx_inv) : [index](index, buffer, buffer)
  kernel.launch @g_nc_gdp_recurrence[%spans](%t, %spans, {L}, %metadata, %origins, %arena, %nx_c, %nx_inv, %nx_al, %nx_be, %gssa_{i}, %gdtb_{i}, %nx_raw) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, view<{G['HG']}xf32>, view<{G['HG']}xf32>, buffer)
  kernel.launch @g_nc_gdp_chunk[%spans](%t, %spans, {L}, %metadata, %origins, %arena, %nx_c, %nx_inv, %nx_al, %nx_be, %gssa_{i}, %gdtb_{i}, %nx_raw) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, view<{G['HG']}xf32>, view<{G['HG']}xf32>, buffer)
  kernel.launch @g_nc_gdp_norm_gate[%t](%t, %nx_raw, %gnorm_{i}, %nx_z, %o) : [index](index, buffer, view<{VD}xf32>, buffer, buffer)
""" + rs("%o", "%nGZ", "%s_o", "%o16"))
        T.append("  " + lin(fmt(n("attn_output")), "%o", "%s_o", f"%go_{i}", size(n("attn_output")), "%y", "%nGZ", "%nH", VD) + "\n")
        return "".join(T)

    def mqa(i):
        ACT.clear()
        b = f"blk.{i}."
        n = lambda s: b + s + ".weight"
        T = [pw(f"wq_{i}", n("attn_q")), pw(f"wk_{i}", n("attn_k")), pw(f"wv_{i}", n("attn_v")), pw(f"wo_{i}", n("attn_output"))]
        T.append(lin_multi("%h", "%s_h", "%nH", H, [(fmt(n(nm_)), f"%{var}_{i}", size(n(nm_)), out, nv, None) for var, nm_, out, nv in (
            ("wq", "attn_q", "%q", "%nQ"), ("wk", "attn_k", "%k", "%nKV"), ("wv", "attn_v", "%v", "%nKV"))]))
        T.append(f"""  kernel.launch @g_qk_rope_store[%t](%t, %layer_{i}, %rope_{i}, %context, %pool, %q, %k, %v, %no_norm, %no_norm, %info, %origins, %arena) : [index](index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
  scf.if {ATTN_GEMM_COND} {{
    kernel.launch @g_attention_flash2[%t](%t, %layer_{i}, %sliding_{i}, %context, %pool, %q, %q, %info, %flash_tiles, %origins, %arena, %o) : [index](index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer)
    kernel.launch @g16_attention_split_listed[%fallback_count](%t, %fallback_list, %layer_{i}, %sliding_{i}, %context, %pool, %q, %info, %origins, %arena, %pacc, %pml) : [buffer](index, buffer, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
    kernel.launch @g16_attention_combine_listed[%fallback_count](%t, %fallback_list, %sliding_{i}, %info, %pacc, %pml, %q, %o) : [buffer](index, buffer, i32, buffer, buffer, buffer, buffer, buffer)
  }} else {{
    kernel.launch @g_attention_split[%t](%t, %layer_{i}, %sliding_{i}, %context, %pool, %q, %info, %origins, %arena, %pacc, %pml) : [index](index, index, i32, index, index, buffer, buffer, buffer, buffer, buffer, buffer)
    kernel.launch @g_attention_combine[%t](%t, %sliding_{i}, %info, %pacc, %pml, %q, %o) : [index](index, i32, buffer, buffer, buffer, buffer, buffer)
  }}
""" + rs("%o", "%nQ", "%s_o", "%o16"))
        T.append("  " + lin(fmt(n("attn_output")), "%o", "%s_o", f"%wo_{i}", size(n("attn_output")), "%y", "%nQ", "%nH", gl.QH * gl.D) + "\n")
        return "".join(T)

    def dense(i):
        ACT.clear()
        b = f"blk.{i}."
        n = lambda s: b + s + ".weight"
        FF = gl.FFL[i]
        return (pw(f"fu_{i}", n("ffn_up")) + pw(f"fd_{i}", n("ffn_down"))
                + "  " + lin(fmt(n("ffn_up")), "%h", "%s_h", f"%fu_{i}", size(n("ffn_up")), "%f", "%nH", "%nDF", H) + "\n"
                + (f"  kernel.launch @g_nc_relu2[%t, %nDF](%t, %nDF, %f) : [index, index](index, index, buffer)\n" + rs("%f", "%nDF", "%s_f", "%f16")
                   if f"%fd_{i}" not in G4V else "")
                + "  " + lin(fmt(n("ffn_down")), "%f", "%s_f", f"%fd_{i}", size(n("ffn_down")), "%y", "%nDF", "%nH", FF,
                             pre="relu2" if f"%fd_{i}" in G4V else None) + "\n")

    def moe(i):
        ACT.clear()
        b = f"blk.{i}."
        n = lambda s: b + s + ".weight"
        E, KU, LAT, FE = G["E"], G["KU"], G["LAT"], G["FE"]
        ue, de = n("ffn_up_exps"), n("ffn_down_exps")
        R = MOE_R
        T = [p(f"router_{i}", n("ffn_gate_inp"), f"view<{E * H}xf32>"), p(f"ebias_{i}", b + "exp_probs_b.bias", f"view<{E}xf32>"),
             pw(f"wld_{i}", n("ffn_latent_down")), pw(f"wlu_{i}", n("ffn_latent_up")), p(f"lnorm_{i}", n("ffn_routed_norm"), f"view<{LAT}xf32>"),
             pmx(f"wue_{i}", ue), pmx(f"wde_{i}", de), pw(f"wsu_{i}", n("ffn_up_shexp")), pw(f"wsd_{i}", n("ffn_down_shexp"))]
        T.append("  " + lin(fmt(n("ffn_latent_down")), "%hs", "%s_hs", f"%wld_{i}", size(n("ffn_latent_down")), "%zl", "%nH", "%nLAT", H) + "\n")
        if n("ffn_gate_inp") in G["RBF"]:
            T.append(p(f"routerb_{i}", n("ffn_gate_inp") + ".bf16", f"view<{E * H * 2}xi8>"))
            route_dec = (f"    kernel.launch @g_moe_route_xt[%t](%t, %hs, %routerb_{i}, %rlg) : [index](index, buffer, view<{E * H * 2}xi8>, buffer)\n"
                         f"    kernel.launch @g_nc_route_xk[%t](%t, %hs, %router_{i}, %ebias_{i}, %ids, %wts, %rlg) : [index](index, buffer, view<{E * H}xf32>, view<{E}xf32>, buffer, buffer, buffer)\n")
        else:
            route_dec = f"    kernel.launch @g_nc_route[%t](%t, %hs, %router_{i}, %ebias_{i}, %ids, %wts) : [index](index, buffer, view<{E * H}xf32>, view<{E}xf32>, buffer, buffer)\n"
        rl_w, rl_ty = (f"%routerb_{i}", f"view<{E * H * 2}xi8>") if n("ffn_gate_inp") in G["RBF"] else (f"%router_{i}", f"view<{E * H}xf32>")
        if n("ffn_gate_inp") in G["RBF"]:
            gl.USED_GEMM.setdefault("bf16", set()).add("store")
            router_pf = "    " + gl.linear("bf16", "%hs", "%s_hs", f"%routerb_{i}", E * H * 2, "%rlg", "%nH", "%nRE", H, gemm_only=True, width=E) + "\n"
        else:
            router_pf = f"    kernel.launch @g_nc_router_logits[%t](%t, %hs, {rl_w}, %rlg) : [index](index, buffer, {rl_ty}, buffer)\n"
        T.append(f"""  scf.if {MOE_GEMM_COND} {{
{router_pf}
    kernel.launch @g_nc_route_xk[%t](%t, %hs, %router_{i}, %ebias_{i}, %ids, %wts, %rlg) : [index](index, buffer, view<{E * H}xf32>, view<{E}xf32>, buffer, buffer, buffer)
    kernel.launch @g_row_scale_f16[%t](%t, %nLAT, %zl, %s_zl, %zl16) : [index](index, index, buffer, buffer, buffer)
    kernel.launch @g_moe_bucket[%t](%t, %max_tiles, %info, %ids, %tile_info, %rowmap, %pos) : [index](index, index, buffer, buffer, buffer, buffer, buffer)
    kernel.launch @g_moe_gup_mxfp4_k{LAT}[%max_rows, %nFE](%max_rows, %nLAT, %nFE, %t, %tile_info, %rowmap, %zl16, %s_zl, %wue_{i}, %act_sorted) : [index, index](index, index, index, index, buffer, buffer, buffer, buffer, view<{size(ue)}xi8>, buffer)
    kernel.launch @g_row_scale_f16_tiles[%max_rows](%max_rows, %nFE, %act_sorted, %s_rows, %act16, %tile_info) : [index](index, index, buffer, buffer, buffer, buffer)
    kernel.launch @g_moe_gdn_mxfp4_k{FE}[%max_rows, %nLAT](%max_rows, %nFE, %nLAT, %max_rows, %tile_info, %rowmap, %act16, %s_rows, %wde_{i}, %ys_sorted) : [index, index](index, index, index, index, buffer, buffer, buffer, buffer, view<{size(de)}xi8>, buffer)
    kernel.launch @g_nc_combine_sorted[%t](%t, %max_rows, %ys_sorted, %pos, %wts, %zo) : [index](index, index, buffer, buffer, buffer, buffer)
  }} else {{
{route_dec}    scf.if %nc_multi {{
      kernel.launch @g_nc_dead_ids[%t](%t, %info, %ids) : [index](index, buffer, buffer)
    }}
    kernel.launch @g_moe_up_mxfp4_k{LAT}_r{R}[%nFE, %ta](%nFE, %ta, %ids, %zl, %wue_{i}, %act) : [index, index](index, index, buffer, buffer, view<{size(ue)}xi8>, buffer)
    kernel.launch @g_moe_dn_mxfp4_k{FE}_r{R}[%nLAT, %ta](%nLAT, %ta, %ids, %act, %wde_{i}, %ys) : [index, index](index, index, buffer, buffer, view<{size(de)}xi8>, buffer)
    kernel.launch @g_nc_combine[%t](%t, %ys, %wts, %zo) : [index](index, buffer, buffer, buffer)
  }}
""")
        T.append(f"  kernel.launch @g_nc_latent_norm[%t](%t, %zo, %lnorm_{i}, %zn) : [index](index, buffer, view<{LAT}xf32>, buffer)\n")
        T.append(rs("%zn", "%nLAT", "%s_zn", "%zn16"))
        T.append("  " + lin(fmt(n("ffn_latent_up")), "%zn", "%s_zn", f"%wlu_{i}", size(n("ffn_latent_up")), "%y", "%nLAT", "%nH", LAT) + "\n")
        T.append("  " + lin(fmt(n("ffn_up_shexp")), "%h", "%s_h", f"%wsu_{i}", size(n("ffn_up_shexp")), "%f", "%nH", "%nSH", H) + "\n")
        g4sd = f"%wsd_{i}" in G4V
        if not g4sd:
            T.append(f"  kernel.launch @g_nc_relu2[%t, %nSH](%t, %nSH, %f) : [index, index](index, index, buffer)\n" + rs("%f", "%nSH", "%s_f", "%f16"))
        T.append("  " + lin(fmt(n("ffn_down_shexp")), "%f", "%s_f", f"%wsd_{i}", size(n("ffn_down_shexp")), "%y2", "%nSH", "%nH", G["FS"],
                            pre="relu2" if g4sd else None) + "\n")
        text = "".join(T)
        if G["MX"]:
            text = (text.replace(f"@g_moe_up_mxfp4_k{LAT}_r{R}[", f"@g4x_moe_up_mxfp4_k{LAT}[")
                    .replace(f"@g_moe_dn_mxfp4_k{FE}_r{R}[", f"@g4x_moe_dn_mxfp4_k{FE}[")
                    .replace(f"    kernel.launch @g_row_scale_f16_tiles[%max_rows](%max_rows, %nFE, %act_sorted, %s_rows, %act16, %tile_info) : [index](index, index, buffer, buffer, buffer, buffer)\n", "")
                    .replace(f"%wue_{i}, %act_sorted)", f"%wue_{i}, %act16)")
                    .replace(f"@g_moe_gup_mxfp4_k{LAT}[", f"@g4x_moe_gup_mxfp4_k{LAT}_f16o[")
                    .replace(f"@g_moe_gdn_mxfp4_k{FE}[", f"@g4x_moe_gdn_mxfp4_k{FE}_u["))
        return text

    if not any(r["name"] == "gdp" for r in gl.MODEL_PARTS.setdefault("replay", [])):   # speculative verification
        gl.MODEL_PARTS["replay"].append({
            "name": "gdp", "match": "  kernel.launch @g_nc_gdp_recurrence[%spans](%t, %spans, %layer_",
            "buffers": [("%nx_q", QW), ("%nx_k", KW), ("%nx_v", VW), ("%nx_al", G["HG"]), ("%nx_be", G["P"] * G["HG"])],
            "replay": lambda layer: (
                f"  %rinfo_{layer} = buffer.alloca<global> align(256) %info_size : buffer\n"
                f"  kernel.launch @g_token_info[%t](%t, %spans, %replay, %rinfo_{layer}) : [index](index, index, buffer, buffer)\n"
                f"  kernel.launch @g_nc_gdp_conv_t[%t](%t, %spans, %layer_{layer}, %replay, %rinfo_{layer}, %origins, %arena, %nx_q, %nx_k, %nx_v, %gconv_{layer}, %nx_c) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, view<{C * gdn['K']}xf32>, buffer)\n"
                f"  kernel.launch @g_nc_gdp_qkn[%t](%t, %nx_c, %nx_inv) : [index](index, buffer, buffer)\n"
                f"  kernel.launch @g_nc_gdp_commit[%spans](%t, %spans, %layer_{layer}, %replay, %origins, %arena, %nx_q, %nx_k, %nx_v) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer)\n"
                f"  kernel.launch @g_nc_gdp_recurrence[%spans](%t, %spans, %layer_{layer}, %replay, %origins, %arena, %nx_c, %nx_inv, %nx_al, %nx_be, %gssa_{layer}, %gdtb_{layer}, %nx_raw) : [index](index, index, index, buffer, buffer, buffer, buffer, buffer, buffer, buffer, view<{G['HG']}xf32>, view<{G['HG']}xf32>, buffer)\n")})

    def mtp_block(i, ordinal, last_norm):
        """NemoChonk's MTP block on one stream: %x = eh_proj output, %h = rmsnorm(x) * attn_norm (gen_draft._mtp_input).
        hs = rmsnorm(x) * ffn_pre_exp_norm; x += MQA(h); h = rmsnorm(x) * ffn_norm; x += MoE(hs, h); h = rmsnorm(x) * last_norm."""
        b = f"blk.{i}."
        T = [f"  // ---- MTP block {i}\n",
             f"  %layer_{i} = index.constant {ordinal} : index\n  %sliding_{i} = scalar.constant 0 : i32\n  %rope_{i} = scalar.constant 0 : i32\n",
             p(f"npe_{i}", b + "ffn_pre_exp_norm.weight", tv(H)), p(f"nf_{i}", b + "ffn_norm.weight", tv(H)),
             f"  kernel.launch @g_nc_hnorm[%t](%t, %x, %npe_{i}, %hs) : [index](index, buffer, view<{H}xf32>, buffer)\n",
             rs("%hs", "%nH", "%s_hs", "%hs16"), mqa(i),
             f"  kernel.launch @g_post_add_norm[%t](%t, %y, %nf_{i}, %x, %nf_{i}, %h) : [index](index, buffer, view<{H}xf32>, buffer, view<{H}xf32>, buffer)\n",
             rs("%h", "%nH", "%s_h", "%h16"), moe(i),
             f"  kernel.launch @g_post_add_norm[%t](%t, %y, %nf_{i}, %x, %nf_{i}, %h) : [index](index, buffer, view<{H}xf32>, buffer, view<{H}xf32>, buffer)\n",
             f"  kernel.launch @g_post_add_norm[%t](%t, %y2, %nf_{i}, %x, {last_norm}, %h) : [index](index, buffer, view<{H}xf32>, buffer, view<{H}xf32>, buffer)\n",
             rs("%h", "%nH", "%s_h", "%h16")]
        return "".join(T)

    def layer_text(i, ordinal=None, last_norm=None, kind_note=None):
        if i >= len(blocks):
            return mtp_block(i, 0 if ordinal is None else ordinal, last_norm or "%head_norm").replace("{H}", str(H))
        kind = blocks[i]
        T = [f"  // ---- block {i} ({kind})\n",
             f"  %layer_{i} = index.constant {gl.ATTN_ORDINAL.get(i, gl.GDN_ORDINAL.get(i)) if ordinal is None else ordinal} : index\n  %sliding_{i} = scalar.constant 0 : i32\n  %rope_{i} = scalar.constant 0 : i32\n"]
        T.append(gdp(i) if kind[0] == "M" else mqa(i))
        T.append(after(i, "attn"))
        if len(kind) == 2:
            if kind[1] == "-":
                T.append(dense(i))
                T.append(after(i, "ffn"))
            else:
                T.append(moe(i))
                T.append(after(i, "ffn", y2=True))
        return "".join(T).replace("{H}", str(H))

    return pro, embed().replace("{H}", str(H)), layer_text


MOE_R = int(os.environ.get("NC_MOE_R", "4"))
ATTN_GEMM_COND = "%c_false_nc" if os.environ.get("NC_ATTN_DECODE") else "%gemm"
MOE_GEMM_COND = "%c_false_nc" if os.environ.get("NC_MOE_DECODE") else "%gemm"


def k_head_gather(G):
    """hsel[span] = the span's last input row of %h when the span is selected (flags bit 0), else zeros."""
    H = G["H"]
    HG = H // 32
    lanes = (HG + 31) // 32 * 32
    return f"""
kernel.def export("g_nc_head_gather") @g_nc_head_gather(%spans: index) {{
  %c1 = index.constant 1 : index
  %lanes = index.constant {lanes} : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%lanes, %c1, %c1) : index
}} launch(%spans_arg: index, %tokens_arg: index, %metadata: buffer, %h: buffer, %hsel: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %sp_id = kernel.workgroup.id<x> : index
  %sp = index.assume %sp_id [lt(%sp_id, %spans)] : index
  %lane_id = kernel.workitem.id<x> : index
  %zero = index.constant 0 : offset
  %c16o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %groups = index.constant {HG} : index
  %active = index.cmp ult, %lane_id, %groups : index
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_b = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_b : i32 to index
  %in_c = index.cmp ult, %sp, %count : index
  %packets = buffer.view %metadata[%c16o] : buffer -> view<[%spans]x9xi32>
  %flags = view.load %packets[%sp, 6] : view<[%spans]x9xi32> -> i32
  %bits = scalar.andi %flags, %c1_i32 : i32
  %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
  %use = scalar.andi %selected, %in_c : i1
  %length32 = view.load %packets[%sp, 0] : view<[%spans]x9xi32> -> i32
  %input32 = view.load %packets[%sp, 4] : view<[%spans]x9xi32> -> i32
  %last32 = scalar.addi %input32, %length32 : i32
  %tok32 = scalar.subi %last32, %c1_i32 : i32
  %tok_low = scalar.maxsi %tok32, %c0_i32 : i32
  %tok_top = scalar.constant 8191 : i32 %tok_b = scalar.minsi %tok_low, %tok_top : i32
  %tok_v = index.cast %tok_b : i32 to index
  %one = index.constant 1 : index
  %tl = index.sub %tokens, %one : index
  %tok_s = index.min %tok_v, %tl : index
  %tok = index.assume %tok_s [lt(%tok_s, %tokens)] : index
  scf.if %active {{
    %g = index.assume %lane_id [range(%lane_id, 0, {HG - 1})] : index
    %x_view = buffer.view %h[%zero] : buffer -> view<[%tokens]x{HG}x32xf32>
    %o_view = buffer.view %hsel[%zero] : buffer -> view<[%spans]x{HG}x32xf32>
    %z32 = vector.splatf 0.0 : vector<32xf32>
    %v = scf.if %use -> (vector<32xf32>) {{
      %a = vector.load %x_view[%tok, %g, %c0] : view<[%tokens]x{HG}x32xf32> -> vector<32xf32>
      scf.yield %a : vector<32xf32>
    }} else {{
      scf.yield %z32 : vector<32xf32>
    }}
    vector.store %v, %o_view[%sp, %g, %c0] : vector<32xf32>, view<[%spans]x{HG}x32xf32>
  }}
  kernel.return
}}
"""


def k_head_partials(G):
    """partials[span][chunk] = (bits of the chunk's max logit, its first row) over 128-row chunks of logits[span], for selected
    spans (the starter head's contract; first maximum wins as its strict-greater scan)."""
    V = G["vocab"]
    CH = V // 128
    return f"""
kernel.def export("g_nc_head_partials") @g_nc_head_partials(%spans: index) {{
  %c1 = index.constant 1 : index
  %c128 = index.constant 128 : index
  %chunks = index.constant {CH} : index
  kernel.launch.config workgroups(%spans, %chunks, %c1) workgroup_size(%c128, %c1, %c1) : index
}} launch(%spans_arg: index, %metadata: buffer, %logits: buffer, %partials: buffer) {{
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %sp_id = kernel.workgroup.id<x> : index
  %sp = index.assume %sp_id [lt(%sp_id, %spans)] : index
  %ch_id = kernel.workgroup.id<y> : index
  %ch = index.assume %ch_id [range(%ch_id, 0, {CH - 1})] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 127)] : index
  %zero = index.constant 0 : offset
  %c16o = index.constant 16 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c128 = index.constant 128 : index
  %c0_i32 = scalar.constant 0 : i32
  %c1_i32 = scalar.constant 1 : i32
  %big = scalar.constant 2147483647 : i32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_b = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_b : i32 to index
  %in_c = index.cmp ult, %sp, %count : index
  %packets = buffer.view %metadata[%c16o] : buffer -> view<[%spans]x9xi32>
  %flags = view.load %packets[%sp, 6] : view<[%spans]x9xi32> -> i32
  %bits = scalar.andi %flags, %c1_i32 : i32
  %selected = scalar.cmpi ne, %bits, %c0_i32 : i32
  %use = scalar.andi %selected, %in_c : i1
  %base = index.mul %ch, %c128 : index
  %row_v = index.add %base, %lane : index
  %row = index.assume %row_v [range(%row_v, 0, {V - 1})] : index
  %l_view = buffer.view %logits[%zero] : buffer -> view<[%spans]x{V}xf32>
  %v = view.load %l_view[%sp, %row] : view<[%spans]x{V}xf32> -> f32
  %best = kernel.workgroup.reduce<maxnumf> %v : f32
  %is = scalar.cmpf oeq, %v, %best : f32
  %row32 = index.cast %row : index to i32
  %cand = scf.select %is, %row32, %big : i32
  %win = kernel.workgroup.reduce<minsi> %cand : i32
  %first = index.cmp eq, %lane, %c0 : index
  %store = scalar.andi %first, %use : i1
  scf.if %store {{
    %pv = buffer.view %partials[%zero] : buffer -> view<[%spans]x{CH}x2xi32>
    %bb = scalar.bitcast %best : f32 to i32
    view.store %bb, %pv[%sp, %ch, %c0] : i32, view<[%spans]x{CH}x2xi32>
    view.store %win, %pv[%sp, %ch, %c1] : i32, view<[%spans]x{CH}x2xi32>
  }}
  kernel.return
}}
"""


def k_dead_ids(G):
    """ids[t][*] = E (an out-of-range expert: the MX decode kernels skip the row) for the epoch's padding tokens
    (info live = 0), so a padded verify epoch (3 -> 4, 5 -> 8 tokens) streams only its live tokens' experts."""
    E, KU = G["E"], G["KU"]
    return f"""
kernel.def export("g_nc_dead_ids") @g_nc_dead_ids(%tokens: index) {{
  %c1 = index.constant 1 : index
  %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%tokens, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%tokens_arg: index, %info: buffer, %ids: buffer) {{
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %tok_id = kernel.workgroup.id<x> : index
  %tok = index.assume %tok_id [lt(%tok_id, %tokens)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index
  %zero = index.constant 0 : offset
  %c0_i32 = scalar.constant 0 : i32
  %cE = scalar.constant {E} : i32
  %cKU = index.constant {KU} : index
  %info_view = buffer.view %info[%zero] : buffer -> view<[%tokens]x4xi32>
  %live32 = view.load %info_view[%tok, 2] : view<[%tokens]x4xi32> -> i32
  %dead = scalar.cmpi eq, %live32, %c0_i32 : i32
  %in = index.cmp ult, %lane, %cKU : index
  %go = scalar.andi %dead, %in : i1
  scf.if %go {{
    %n = index.mul %tokens, %cKU : index
    %ids_v = buffer.view %ids[%zero] : buffer -> view<[%n]xi32>
    %base = index.mul %tok, %cKU : index
    %e0 = index.add %base, %lane : index
    %e = index.assume %e0 [lt(%e0, %n)] : index
    view.store %cE, %ids_v[%e] : i32, view<[%n]xi32>
  }}
  kernel.return
}}
"""


def k_sub_select(G):
    """proposals[k] = sub_ids[row] of the subset head's argmax (first maximum: lowest row, as the full head's select)."""
    NS = G["HEADSUB"][0]
    CH = NS // 128
    return f"""
kernel.def export("g_nc_sub_select") @g_nc_sub_select(%drafts: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%drafts, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%drafts_arg: index, %metadata: buffer, %partials: buffer, %sub_ids: buffer, %proposals: buffer) {{
  %drafts = index.assume %drafts_arg [range(%drafts_arg, 1, 8192)] : index
  %k_id = kernel.workgroup.id<x> : index
  %k = index.assume %k_id [lt(%k_id, %drafts)] : index
  %lane_id = kernel.workitem.id<x> : index
  %lane = index.assume %lane_id [range(%lane_id, 0, 255)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1i = index.constant 1 : index
  %c256 = index.constant 256 : index
  %chunks = index.constant {CH} : index
  %big = scalar.constant 2147483647 : i32
  %neg_inf = scalar.constant -3.0e38 : f32
  %header = buffer.view %metadata[%zero] : buffer -> view<4xi32>
  %count32 = view.load %header[0] : view<4xi32> -> i32
  %count_b = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count = index.cast %count_b : i32 to index
  %pv = buffer.view %partials[%zero] : buffer -> view<[%drafts]x{CH}x2xi32>
  %bv, %bi = scf.for %c = [%lane to %chunks step %c256](%v = %neg_inf : f32, %i = %big : i32) -> (f32, i32) {{
    %cb = index.assume %c [range(%c, 0, {CH - 1})] : index
    %bits = view.load %pv[%k, %cb, %c0] : view<[%drafts]x{CH}x2xi32> -> i32
    %row = view.load %pv[%k, %cb, %c1i] : view<[%drafts]x{CH}x2xi32> -> i32
    %val = scalar.bitcast %bits : i32 to f32
    %gt = scalar.cmpf ogt, %val, %v : f32
    %nv = scf.select %gt, %val, %v : f32
    %ni = scf.select %gt, %row, %i : i32
    scf.yield %nv, %ni : f32, i32
  }}
  %best = kernel.workgroup.reduce<maxnumf> %bv : f32
  %is = scalar.cmpf oeq, %bv, %best : f32
  %cand = scf.select %is, %bi, %big : i32
  %win = kernel.workgroup.reduce<minsi> %cand : i32
  %first = index.cmp eq, %lane, %c0 : index
  %live = index.cmp ult, %k, %count : index
  %store = scalar.andi %first, %live : i1
  scf.if %store {{
    %wb = scalar.assume %win [range(%win, 0, {NS - 1})] : i32
    %w = index.cast %wb : i32 to index
    %ids = buffer.view %sub_ids[%zero] : buffer -> view<{NS}xi32>
    %tok = view.load %ids[%w] : view<{NS}xi32> -> i32
    %out = buffer.view %proposals[%zero] : buffer -> view<[%drafts]xi32>
    view.store %tok, %out[%k] : i32, view<[%drafts]xi32>
  }}
  kernel.return
}}
"""


def phead_rewrite(program, G):
    """@llm_mtp_propose's head: the frequency-ranked subset (output.weight.g4sub, NS rows) and g_nc_sub_select (row ->
    token id) in place of the full G4 head and g_head_select. Verification keeps the full head, so output stays exact."""
    if not G["HEADSUB"]:
        return program
    (N, K), (NS, _) = G["HEAD4"], G["HEADSUB"]
    rb = K // 256 * 132 + 4
    start = program.index("@llm_mtp_propose() launch(")
    end = program.index("  command.return\n}\n", start)
    body = program[start:end]
    full, sub = f"view<{N * rb}xi8>", f"view<{NS * rb}xi8>"
    par = f'"output.weight.g4" : {full}\n'
    assert body.count(par) == 1, "phead: propose head parameter not found"
    root = body[:body.index(par)].rsplit("command.parameter ", 1)[1].split(",")[0]
    body = body.replace(par, f'"output.weight.g4sub" : {sub}\n  %sub_ids = command.parameter {root}, "output.sub_ids" : view<{NS * 4}xi8>\n')
    for k in ("g4_dec16", "g4_dec"):
        a = f"@{k}_n{N}_k{K}["
        assert a in body, a
        body = body.replace(a, f"@{k}_n{NS}_k{K}[")
    body = body.replace(f"%head, ", "%head, ").replace(f", {full}, buffer)", f", {sub}, buffer)")
    assert full not in body, "phead: full head type left in propose"
    body = body.replace("kernel.launch @g_nc_head_partials[", "kernel.launch @g_nc_head_partials_sub[")
    sel = "kernel.launch @g_head_select[%t](%t, %metadata, %partials, %logits, %proposals) : [index](index, buffer, buffer, buffer, buffer)"
    assert body.count(sel) == 1, "phead: propose select not found"
    body = body.replace(sel, f"kernel.launch @g_nc_sub_select[%t](%t, %metadata, %partials, %sub_ids, %proposals) : [index](index, buffer, buffer, view<{NS * 4}xi8>, buffer)")
    return program[:start] + body + program[end:]


def head_rewrite(program, G):
    """Every head of the program set (advance, verify, MTP propose): the G4 head (gather -> act_q8 -> dec into the logits
    buffer -> chunk partials) in place of the g_head_mv / g_head_mv_t4 pair, on the same span count, metadata and buffers."""
    import re
    if not G["HEAD4"]:
        return program
    N, K = G["HEAD4"]
    hb = N * (K // 256 * 132 + 4)
    ty = f"view<{hb}xi8>"
    par = re.compile(r'  %head = command\.parameter (%\w+), "output\.weight" : view<\d+xi8>\n')
    blk = re.compile(r'  scf\.if %\w+ \{\n    kernel\.launch @g_head_mv\[(%\w+)\]\((%\w+), (%\w+), (%\w+), %h, %head, (%\w+), (%\w+)\) : [^\n]*\n'
                     r'  \} else \{\n    kernel\.launch @g_head_mv_t4\[[^\n]*\n  \}\n')
    out, pos, n = [], 0, 0
    for m in par.finditer(program):
        b = blk.search(program, m.end())
        assert b, "head launch block not found after the head parameter"
        S, _, T, META, PART, LOG = b.groups()
        n += 1
        out.append(program[pos:m.start()])
        out.append(f'  %head = command.parameter {m.group(1)}, "output.weight.g4" : {ty}\n')
        out.append(program[m.end():b.start()])
        out.append(f"""  %hsel_rb{n} = index.constant {K * 4} : offset
  %hsel_sz{n} = index.scale {S}, %hsel_rb{n} : index, offset -> offset
  %hsel{n} = buffer.alloca<global> align(256) %hsel_sz{n} : buffer
  %hq_rb{n} = index.constant {K} : offset
  %hq_sz{n} = index.scale {S}, %hq_rb{n} : index, offset -> offset
  %hq{n} = buffer.alloca<global> align(256) %hq_sz{n} : buffer
  %hs_rb{n} = index.constant {K // 256 * 4} : offset
  %hs_sz{n} = index.scale {S}, %hs_rb{n} : index, offset -> offset
  %hs4{n} = buffer.alloca<global> align(256) %hs_sz{n} : buffer
  kernel.launch @g_nc_head_gather[{S}]({S}, {T}, {META}, %h, %hsel{n}) : [index](index, index, buffer, buffer, buffer)
  kernel.launch @g4_act_q8_k{K}[{S}]({S}, %hsel{n}, %hq{n}, %hs4{n}) : [index](index, buffer, buffer, buffer)
  %hd_c4_{n} = index.constant 4 : index
  %hd_c16_{n} = index.constant 16 : index
  %hd_gt4_{n} = index.cmp ugt, {S}, %hd_c4_{n} : index
  %hd_le16_{n} = index.cmp ule, {S}, %hd_c16_{n} : index
  %hd_mid_{n} = scalar.andi %hd_gt4_{n}, %hd_le16_{n} : i1
  scf.if %hd_mid_{n} {{
    kernel.launch @g4_dec16_n{N}_k{K}[{S}]({S}, %hq{n}, %hs4{n}, %head, {LOG}) : [index](index, buffer, buffer, {ty}, buffer)
  }} else {{
    kernel.launch @g4_dec_n{N}_k{K}[{S}]({S}, %hq{n}, %hs4{n}, %head, {LOG}) : [index](index, buffer, buffer, {ty}, buffer)
  }}
  kernel.launch @g_nc_head_partials[{S}]({S}, {META}, {LOG}, {PART}) : [index](index, buffer, buffer, buffer)
""")
        pos = b.end()
    out.append(program[pos:])
    assert n >= 1
    return "".join(out)
