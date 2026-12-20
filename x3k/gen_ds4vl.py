"""Kernels of a build with image input: an image row of the epoch's tokens is -(byte offset of its feature row / 16), the f32 rows follow
the ids in the same buffer (kit/vision/deepseek.py). Such a position gets the feature row in place of an embedding, is routed with
gate.bias_vl, gets nothing from Engram and ends every n-gram that reaches it (gen_engram's vl forms).
  ds4_embed_vl(t)(tokens, info, table, x, t)                  ds4_embed; rows past the epoch's tokens take id 0
  ds4_router_select_vl(t)(scores, bias, bias_vl, flags, idx, wts, t)   ds4_router_select_w with the bias of the row's kind; flags[t] < 0: image
  ds4_engram_gate_vl(t)(x, kv, qw, kw, tokens, t)             ds4_engram_gate that leaves image rows as they are
  ds4_tail_kinds(n)(map, meta, tokens, flags, t, origins, arena)       flags[i] of the packed tail's rows (gen_ds4tail), from the epoch or a stash
  ds4_tail_kinds_stash(spans)(tmeta, meta, tokens, spans, t, origins, arena)   a deferred span's last 128 flags, bytes at STASHOFF + KINDS_AT"""
import gen_ds4k
import gen_engram
from gen_ds4k import H, HC, WG
from gen_ds4tail import STASH_HEAD, STASHOFF, TAIL

KINDS_AT = STASH_HEAD - TAIL
assert KINDS_AT >= 8


def _swap(src, *pairs):
    for old, new in pairs:
        assert src.count(old) == 1, (src.count(old), old)
        src = src.replace(old, new)
    return src


def embed():
    per = H // WG
    store = "\n".join(f"  %cs{s} = index.constant {s} : index\n  vector.store %e, %xv[%tok, %cs{s}, %li, %c0] : vector<{per}xf32>, view<[%t]x{HC}x{WG}x{per}xf32>" for s in range(HC))
    return gen_ds4k._k("ds4_embed_vl", [("tokens", "buffer"), ("info", "buffer"), ("table", "buffer"), ("x", "buffer"), ("t", "index")], f"""  %tv = buffer.view %tokens[%o0] : buffer -> view<[%t]xi32> %iv = buffer.view %info[%o0] : buffer -> view<[%t]x4xi32>
  %raw32 = view.load %tv[%tok] : view<[%t]xi32> -> i32 %live32 = view.load %iv[%tok, %c2] : view<[%t]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %i0 : i32 %id32 = scf.select %live, %raw32, %i0 : i32 %image = scalar.cmpi slt, %id32, %i0 : i32
  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x{HC}x{WG}x{per}xf32>
  %e16 = scf.if %image -> (vector<{per}xbf16>) {{
    %at32 = scalar.subi %i0, %id32 : i32 %at_b = scalar.assume %at32 [range(%at32, 1, 134217727)] : i32 %at_i = index.cast %at_b : i32 to index
    %o16 = index.constant 16 : offset %at = index.scale %at_i, %o16 : index, offset -> offset
    %fv = buffer.view %tokens[%at] : buffer -> view<{WG}x{per}xf32>
    %f = vector.load %fv[%li, %c0] : view<{WG}x{per}xf32> -> vector<{per}xf32>
    %fh = vector.fptrunc %f : vector<{per}xf32> to vector<{per}xbf16>
    scf.yield %fh : vector<{per}xbf16>
  }} else {{
    %id_c = scalar.maxsi %id32, %i0 : i32 %idr = index.cast %id_c : i32 to index %id = index.assume %idr [range(%idr, 0, 129279)] : index
    %ev = buffer.view %table[%o0] : buffer -> view<129280x{WG}x{per}xbf16>
    %w = vector.load %ev[%id, %li, %c0] : view<129280x{WG}x{per}xbf16> -> vector<{per}xbf16>
    scf.yield %w : vector<{per}xbf16>
  }}
  %e = vector.extf %e16 : vector<{per}xbf16> to vector<{per}xf32>
{store}
""")


def router_select():
    E = gen_ds4k.E
    return _swap(gen_ds4k.router_select_w(),
                 ('export("ds4_router_select_w") @ds4_router_select_w(', 'export("ds4_router_select_vl") @ds4_router_select_vl('),
                 ("launch(%scores_arg: buffer, %bias_arg: buffer, ", "launch(%scores_arg: buffer, %bias_arg: buffer, %bias_vl_arg: buffer, %flags_arg: buffer, "),
                 ("  %scores, %bias, %idx, %wts = buffer.assume.noalias %scores_arg, %bias_arg, %idx_arg, %wts_arg : buffer, buffer, buffer, buffer\n",
                  "  %scores, %bias, %bias_vl, %flags, %idx, %wts = buffer.assume.noalias %scores_arg, %bias_arg, %bias_vl_arg, %flags_arg, %idx_arg, %wts_arg : buffer, buffer, buffer, buffer, buffer, buffer\n"),
                 (f"  %bv = buffer.view %bias[%o0] : buffer -> view<{E}xf32>\n",
                  f"  %bv = buffer.view %bias[%o0] : buffer -> view<{E}xf32> %bvl = buffer.view %bias_vl[%o0] : buffer -> view<{E}xf32>\n"
                  "  %flv = buffer.view %flags[%o0] : buffer -> view<[%t]xi32> %flag = view.load %flv[%tok] : view<[%t]xi32> -> i32 %image = scalar.cmpi slt, %flag, %i0 : i32\n"),
                 (f"%bb = view.load %bv[%e] : view<{E}xf32> -> f32\n",
                  f"%bt = view.load %bv[%e] : view<{E}xf32> -> f32 %bi = view.load %bvl[%e] : view<{E}xf32> -> f32 %bb = scf.select %image, %bi, %bt : f32\n"))


def engram_gate():
    per = H // 256
    src = _swap(gen_engram.gate(), ('export("ds4_engram_gate") @ds4_engram_gate(', 'export("ds4_engram_gate_vl") @ds4_engram_gate_vl('),
                ("%kw_arg: buffer, %t_arg: index) {", "%kw_arg: buffer, %tokens_arg: buffer, %t_arg: index) {"),
                ("  %x, %kv, %qw, %kw = buffer.assume.noalias %x_arg, %kv_arg, %qw_arg, %kw_arg : buffer, buffer, buffer, buffer\n",
                 "  %x, %kv, %qw, %kw, %tokens = buffer.assume.noalias %x_arg, %kv_arg, %qw_arg, %kw_arg, %tokens_arg : buffer, buffer, buffer, buffer, buffer\n"),
                (f"  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x4x256x{per}xf32>\n",
                 f"  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x4x256x{per}xf32>\n  %i0v = scalar.constant 0 : i32 %tkv = buffer.view %tokens[%o0] : buffer -> view<[%t]xi32>\n"
                 "  %tid = view.load %tkv[%tok] : view<[%t]xi32> -> i32 %image = scalar.cmpi slt, %tid, %i0v : i32\n"))
    for s in range(HC):
        src = _swap(src, (f"  %nx{s} = vector.addf %xs{s}, %add{s} : vector<{per}xf32>\n",
                          f"  %na{s} = vector.addf %xs{s}, %add{s} : vector<{per}xf32> %nx{s} = scf.select %image, %xs{s}, %na{s} : vector<{per}xf32>\n"))
    return src


KIND_SLOT = f"""    %row_r = view.load %rec[%sp, %c3] : view<8192x9xi32> -> i32 %row_m = scalar.maxsi %row_r, %i0 : i32
    %row_v = index.cast %row_m : i32 to index %row = index.assume %row_v [range(%row_v, 0, 1023)] : index
    %slot = func.call @ds4_slot_base(%origins, %row) : (buffer, index) -> (offset)
    %kb = index.constant {STASHOFF + KINDS_AT} : offset %ko = index.add %slot, %kb : offset %kv = buffer.view %arena[%ko] : buffer -> view<{TAIL}xi8>
"""


def _tail(name, size, args, body):
    bufs = [a for a in args if a not in ("spans", "t")]
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}(%n: index) {{
  %c1 = index.constant 1 : index %cs = index.constant {size} : index
  kernel.launch.config workgroups(%n, %c1, %c1) workgroup_size(%cs, %c1, %c1) : index
}} launch({", ".join(f"%{a}_arg: {'buffer' if a in bufs else 'index'}" for a in args)}) {{
  {", ".join("%" + a for a in bufs)} = buffer.assume.noalias {", ".join(f"%{a}_arg" for a in bufs)} : {", ".join(["buffer"] * len(bufs))}
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index %o0 = index.constant 0 : offset %o16 = index.constant 16 : offset
  %c0 = index.constant 0 : index %c3 = index.constant 3 : index %c4 = index.constant 4 : index %c128 = index.constant {TAIL} : index
  %i0 = scalar.constant 0 : i32 %im1 = scalar.constant -1 : i32 %i1 = scalar.constant 1 : i32
  %rec = buffer.view %meta[%o16] : buffer -> view<8192x9xi32> %tv = buffer.view %tokens[%o0] : buffer -> view<[%t]xi32>
{body}  kernel.return
}}
"""


TOKEN_KIND = """    %src_r = index.cast %src_c : i32 to index %src = index.assume %src_r [range(%src_r, 0, 8191), lt(%src_r, %t)] : index
    %id = view.load %tv[%src] : view<[%t]xi32> -> i32
"""


def tail_kinds():
    return _tail("ds4_tail_kinds", 1, ("map", "meta", "tokens", "flags", "t", "origins", "arena"), f"""  %i_r = kernel.workgroup.id<x> : index %i = index.assume %i_r [lt(%i_r, %t)] : index
  %mv = buffer.view %map[%o0] : buffer -> view<[%t]xi32> %m32 = view.load %mv[%i] : view<[%t]xi32> -> i32 %own = scalar.cmpi sge, %m32, %i0 : i32
  %kind = scf.if %own -> (i32) {{
    %src_c = scalar.maxsi %m32, %i0 : i32
{TOKEN_KIND}    scf.yield %id : i32
  }} else {{
    %code32 = scalar.subi %im1, %m32 : i32 %code_c = scalar.maxsi %code32, %i0 : i32 %code = index.cast %code_c : i32 to index
    %sp_r = index.div %code, %c128 : index %sp = index.assume %sp_r [range(%sp_r, 0, 8191)] : index %k_r = index.rem %code, %c128 : index %k = index.assume %k_r [range(%k_r, 0, {TAIL - 1})] : index
{KIND_SLOT}    %b = view.load %kv[%k] : view<{TAIL}xi8> -> i8 %b32 = scalar.extui %b : i8 to i32 %neg = scalar.subi %i0, %b32 : i32
    scf.yield %neg : i32
  }}
  %fv = buffer.view %flags[%o0] : buffer -> view<[%t]xi32>
  view.store %kind, %fv[%i] : i32, view<[%t]xi32>
""")


def tail_kinds_stash():
    return _tail("ds4_tail_kinds_stash", TAIL, ("tmeta", "meta", "tokens", "spans", "t", "origins", "arena"), f"""  %sp_r = kernel.workgroup.id<x> : index %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index %sp = index.assume %sp_r [lt(%sp_r, %spans)] : index
  %k_r = kernel.workitem.id<x> : index %k = index.assume %k_r [range(%k_r, 0, {TAIL - 1})] : index
  %hv = buffer.view %meta[%o0] : buffer -> view<4xi32> %n32 = view.load %hv[0] : view<4xi32> -> i32 %sp32 = index.cast %sp : index to i32 %in = scalar.cmpi slt, %sp32, %n32 : i32
  scf.if %in {{
  %trec = buffer.view %tmeta[%o16] : buffer -> view<8192x9xi32> %c8w = index.constant 8 : index %d32 = view.load %trec[%sp, %c8w] : view<8192x9xi32> -> i32 %defers = scalar.cmpi eq, %d32, %i1 : i32
  scf.if %defers {{
{KIND_SLOT}    %len32 = view.load %rec[%sp, %c0] : view<8192x9xi32> -> i32 %cur32 = view.load %rec[%sp, %c4] : view<8192x9xi32> -> i32
    %it = scalar.constant {TAIL} : i32 %k32 = index.cast %k : index to i32 %e32 = scalar.addi %cur32, %len32 : i32 %f32i = scalar.subi %e32, %it : i32
    %s32 = scalar.addi %f32i, %k32 : i32 %src_c = scalar.maxsi %s32, %i0 : i32
{TOKEN_KIND}    %image = scalar.cmpi slt, %id, %i0 : i32 %b32 = scalar.extui %image : i1 to i32 %b = scalar.trunci %b32 : i32 to i8
    view.store %b, %kv[%k] : i8, view<{TAIL}xi8>
  }}
  }}
""")


def library():
    return embed() + router_select() + engram_gate() + tail_kinds() + tail_kinds_stash()
