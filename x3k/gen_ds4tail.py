"""Decoder tail of a prefill epoch (the CED replay of TensorFold's ced.zig, 128 rows): layers past the last KV source only feed the
128-token window rings and the last token, so they run on the last 128 tokens of every span, and once a prompt: a span that does not
end its prompt and has 128 tokens or more leaves them out (it is deferred) and puts layer 20's input of its last 128 tokens, the
stash, into its row slot (TensorFold's s.ced, loom-fun's carry_enter / carry_exit). The next span of the sequence starts its tail from
those rows if it is shorter than 128 tokens. The stash is in the row slot, so forks and the prefix cache carry it.
Slot region at STASHOFF: i32 {end position, valid}, then at STASH_HEAD bytes 128 rows of x f32 [4][5120] and mixf f32 [32].
  ds4_tail_plan()(meta, tmeta, map, cnt, spans, t, origins, arena, defer): tmeta = the packed tails' records (length, position, cursor;
    word 7 = the first position the window may read, 0 if the rings hold the tokens before the span; word 8 = 1 for a deferred span),
    map[i] = source row of packed row i, or -1 - (span * 128 + stash row), cnt = [rows, rows up to 64], and the slots' stash headers.
  ds4_tail_stash(spans)(tmeta, meta, x, mixf, spans, t, origins, arena): the deferred spans' stash rows.
  ds4_tail_gather(n)(x, mixf, tx, tmix, map, meta, t, origins, arena): tx[i], tmix[i] = row map[i] of the epoch or of a stash.
  ds4_tail_move(n)(src, dst, map, t, quads, mode): row copies of `quads` vec4, dst[map[i]] = src[i] (mode 1) or dst[i] = src[i] (2).
  ds4_tail_count / ds4_tail_count64(cnt, at, t): the row counts (at byte `at` of cnt) as launch grids, 0 when every span is deferred."""
from gen_ds4attn import PEND, RING, RING_ROW

TAIL = 128
HISTOFF = 40 * RING * RING_ROW + 4 * PEND * 4096
STASHOFF = (HISTOFF + 64 + 255) // 256 * 256
STASH_HEAD = 256
XROW, MROW = 4 * 5120 * 4, 32 * 4
STASH_BYTES = STASH_HEAD + TAIL * (XROW + MROW)


# Residual allocation of an epoch of t tokens: the staged Engram rows, the drafter's features (feats bytes a token), then what the
# programs of the target hand on (gen_ds4.PARTS): the residual stream, the last layer's mix, and for the drafter's catch-up the
# tails' records and counts.
CARRIED = (("ax", XROW), ("mixf", MROW))
CARRY_ROW = XROW + MROW
CARRY_FIXED = (("tmeta", (16 + 36 * 8192 + 255) // 256 * 256), ("tcnt", 256))
CARRY_BYTES = sum(b for _, b in CARRY_FIXED)


def residual_lines(root, feats, row=12672):
    """%NAME (a view, its bytes %NAME_n) at %NAME_o of the residual allocation `root`, for CARRIED and CARRY_FIXED."""
    out = [f"  %cr_255 = index.constant 255 : index %cr_256 = index.constant 256 : index %cr_r = index.constant {row} : index %cr_a = index.mul %t, %cr_r : index %cr_b = index.add %cr_a, %cr_255 : index "
           f"%cr_c = index.div %cr_b, %cr_256 : index %cr_d = index.mul %cr_c, %cr_256 : index %cr_f = index.constant {feats} : index %cr_g = index.mul %t, %cr_f : index %ax_at = index.add %cr_d, %cr_g : index"]
    names = [*(n for n, _ in CARRIED), *(n for n, _ in CARRY_FIXED), "cr_end"]
    for (n, b), after in zip((*CARRIED, *CARRY_FIXED), names[1:]):
        size = f"index.mul %t, %{n}_r" if (n, b) in CARRIED else f"index.max %{n}_r, %cr_255"
        out.append(f"  %{n}_r = index.constant {b} : index %{n}_n = {size} : index %{after}_at = index.add %{n}_at, %{n}_n : index "
                   f"%{n}_o = index.cast %{n}_at : index to offset %{n} = buffer.view {root}[%{n}_o] : buffer -> view<[%{n}_n]xi8>")
    return out


def counts():
    return "".join(f"""
func.def readonly inline @ds4_tail_count{sfx}(%cnt: buffer, %at: offset, %cap: index) -> (index) {{
  %v = buffer.view %cnt[%at] : buffer -> view<4xi32>
  %n32 = view.load %v[{w}] : view<4xi32> -> i32
  %n_r = index.cast %n32 : i32 to index %n = index.assume %n_r [range(%n_r, 0, 8192)] : index %r = index.min %n, %cap : index
  func.return %r : index
}}
""" for sfx, w in (("", 0), ("64", 1)))


def plan():
    return f"""
kernel.def target(@x3_w32) export("ds4_tail_plan") @ds4_tail_plan() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%meta_arg: buffer, %tmeta_arg: buffer, %map_arg: buffer, %cnt_arg: buffer, %spans_arg: index, %t_arg: index, %origins_arg: buffer, %arena_arg: buffer, %defer_arg: index) {{
  %meta, %tmeta, %map, %cnt, %origins, %arena = buffer.assume.noalias %meta_arg, %tmeta_arg, %map_arg, %cnt_arg, %origins_arg, %arena_arg : buffer, buffer, buffer, buffer, buffer, buffer
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %o0 = index.constant 0 : offset %o16 = index.constant 16 : offset
  %c0 = index.constant 0 : index %c1i = index.constant 1 : index %c4 = index.constant 4 : index %c9 = index.constant 9 : index
  %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32 %tail = scalar.constant {TAIL} : i32 %i63 = scalar.constant 63 : i32 %im64 = scalar.constant -64 : i32
  %hv = buffer.view %meta[%o0] : buffer -> view<4xi32> %thv = buffer.view %tmeta[%o0] : buffer -> view<4xi32>
  scf.for %w = [%c0 to %c4 step %c1i] {{
    %wb = index.assume %w [range(%w, 0, 3)] : index
    %v = view.load %hv[%wb] : view<4xi32> -> i32
    view.store %v, %thv[%wb] : i32, view<4xi32>
  }}
  %count32 = view.load %hv[0] : view<4xi32> -> i32
  %count_b = scalar.assume %count32 [range(%count32, 0, 8192)] : i32
  %count_v = index.cast %count_b : i32 to index %count = index.min %count_v, %spans : index
  %rv = buffer.view %meta[%o16] : buffer -> view<[%spans]x9xi32> %tv = buffer.view %tmeta[%o16] : buffer -> view<[%spans]x9xi32>
  %mv = buffer.view %map[%o0] : buffer -> view<[%t]xi32>
  %may_defer = index.cmp ne, %defer_arg, %c0 : index %i4 = scalar.constant 4 : i32 %i5 = scalar.constant 5 : i32 %hdrb = index.constant {STASHOFF} : offset
  %t32 = index.cast %t : index to i32
  %base = scf.for %s = [%c0 to %count step %c1i](%sum = %i0 : i32) -> (i32) {{
    %sb = index.assume %s [range(%s, 0, 8191), lt(%s, %spans)] : index
    %len_r = view.load %rv[%sb, 0] : view<[%spans]x9xi32> -> i32 %len = scalar.maxsi %len_r, %i0 : i32 %n = scalar.minsi %len, %tail : i32
    %next = scalar.addi %sum, %n : i32
    scf.yield %next : i32
  }}
  %room0 = scalar.subi %t32, %base : i32
  %total, %room_left = scf.for %s = [%c0 to %count step %c1i](%at = %i0 : i32, %room = %room0 : i32) -> (i32, i32) {{
    %sb = index.assume %s [range(%s, 0, 8191), lt(%s, %spans)] : index
    scf.for %w = [%c0 to %c9 step %c1i] {{
      %wb = index.assume %w [range(%w, 0, 8)] : index
      %v = view.load %rv[%sb, %wb] : view<[%spans]x9xi32> -> i32
      view.store %v, %tv[%sb, %wb] : i32, view<[%spans]x9xi32>
    }}
    %len_r = view.load %rv[%sb, 0] : view<[%spans]x9xi32> -> i32 %len = scalar.maxsi %len_r, %i0 : i32
    %pos = view.load %rv[%sb, 1] : view<[%spans]x9xi32> -> i32
    %cur = view.load %rv[%sb, 4] : view<[%spans]x9xi32> -> i32
    %row_r = view.load %rv[%sb, 3] : view<[%spans]x9xi32> -> i32 %row_m = scalar.maxsi %row_r, %i0 : i32
    %row_v = index.cast %row_m : i32 to index %row = index.assume %row_v [range(%row_v, 0, 1023)] : index
    %slot = func.call @ds4_slot_base(%origins, %row) : (buffer, index) -> (offset)
    %ho = index.add %slot, %hdrb : offset %hv2 = buffer.view %arena[%ho] : buffer -> view<2xi32>
    %end = view.load %hv2[0] : view<2xi32> -> i32 %valid = view.load %hv2[1] : view<2xi32> -> i32
    %has_row = scalar.cmpi sge, %row_r, %i0 : i32 %nonempty = scalar.cmpi sgt, %len, %i0 : i32 %real = scalar.andi %has_row, %nonempty : i1
    %v_set = scalar.cmpi eq, %valid, %i1 : i32 %at_end = scalar.cmpi eq, %end, %pos : i32 %st0 = scalar.andi %v_set, %at_end : i1 %stashed = scalar.andi %st0, %real : i1
    %flags = view.load %rv[%sb, 6] : view<[%spans]x9xi32> -> i32
    %ends = scalar.andi %flags, %i5 : i32 %inner = scalar.cmpi eq, %ends, %i0 : i32 %long = scalar.cmpi sge, %len, %tail : i32
    %d0 = scalar.andi %inner, %long : i1 %d1 = scalar.andi %d0, %real : i1 %defers = scalar.andi %d1, %may_defer : i1
    %own = scalar.minsi %len, %tail : i32 %miss = scalar.subi %tail, %own : i32 %fits = scalar.cmpi sle, %miss, %room : i32 %carry = scalar.andi %stashed, %fits : i1
    %ex = scf.select %carry, %miss, %i0 : i32 %n_kept = scalar.addi %own, %ex : i32 %n = scf.select %defers, %i0, %n_kept : i32
    %cut = scalar.subi %len, %n_kept : i32 %npos = scalar.addi %pos, %cut : i32 %src0 = scalar.addi %cur, %cut : i32
    %is_cut0 = scalar.cmpi sgt, %cut, %i0 : i32 %is_cut = scalar.ori %is_cut0, %stashed : i1 %low = scf.select %is_cut, %npos, %i0 : i32
    %d32 = scalar.extui %defers : i1 to i32
    scf.if %real {{
      %nend = scalar.addi %pos, %len : i32
      view.store %nend, %hv2[0] : i32, view<2xi32>
      view.store %d32, %hv2[1] : i32, view<2xi32>
    }}
    view.store %d32, %tv[%sb, 8] : i32, view<[%spans]x9xi32>
    view.store %n, %tv[%sb, 0] : i32, view<[%spans]x9xi32>
    view.store %npos, %tv[%sb, 1] : i32, view<[%spans]x9xi32>
    view.store %at, %tv[%sb, 4] : i32, view<[%spans]x9xi32>
    view.store %low, %tv[%sb, 7] : i32, view<[%spans]x9xi32>
    %nb = scalar.assume %n [range(%n, 0, {TAIL})] : i32 %ni = index.cast %nb : i32 to index
    scf.for %j = [%c0 to %ni step %c1i] {{
      %j32 = index.cast %j : index to i32 %dst32 = scalar.addi %at, %j32 : i32 %own32 = scalar.addi %src0, %j32 : i32
      %sb32 = index.cast %sb : index to i32 %sb128 = scalar.muli %sb32, %tail : i32 %sk0 = scalar.subi %tail, %ex : i32 %sk1 = scalar.addi %sk0, %j32 : i32
      %sk = scalar.addi %sb128, %sk1 : i32 %im1 = scalar.constant -1 : i32 %neg = scalar.subi %im1, %sk : i32 %old = scalar.cmpi slt, %j32, %ex : i32
      %s32 = scf.select %old, %neg, %own32 : i32
      %d_r = index.cast %dst32 : i32 to index %in = index.cmp ult, %d_r, %t : index
      scf.if %in {{
        %d = index.assume %d_r [range(%d_r, 0, 8191), lt(%d_r, %t)] : index
        view.store %s32, %mv[%d] : i32, view<[%t]xi32>
      }}
    }}
    %next = scalar.addi %at, %n : i32 %room_n = scalar.subi %room, %ex : i32
    scf.yield %next, %room_n : i32, i32
  }}
  %cv = buffer.view %cnt[%o0] : buffer -> view<4xi32>
  %u0 = scalar.addi %total, %i63 : i32 %u = scalar.andi %u0, %im64 : i32
  view.store %total, %cv[0] : i32, view<4xi32>
  view.store %u, %cv[1] : i32, view<4xi32>
  kernel.return
}}
"""


def move():
    return """
kernel.def target(@x3_w32) export("ds4_tail_move") @ds4_tail_move(%n: index) {
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%n, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%src_arg: buffer, %dst_arg: buffer, %map_arg: buffer, %t_arg: index, %quads_arg: index, %mode_arg: index) {
  %src, %dst, %map = buffer.assume.noalias %src_arg, %dst_arg, %map_arg : buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index %quads = index.assume %quads_arg [range(%quads_arg, 1, 8192)] : index
  %mode = index.assume %mode_arg [range(%mode_arg, 0, 2)] : index
  %c0 = index.constant 0 : index %c1i = index.constant 1 : index %c2 = index.constant 2 : index %c256i = index.constant 256 : index %o0 = index.constant 0 : offset
  %i_r = kernel.workgroup.id<x> : index %i = index.assume %i_r [lt(%i_r, %t)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %mv = buffer.view %map[%o0] : buffer -> view<[%t]xi32>
  %m32 = view.load %mv[%i] : view<[%t]xi32> -> i32 %i0 = scalar.constant 0 : i32 %own = scalar.cmpi sge, %m32, %i0 : i32 %m_c = scalar.maxsi %m32, %i0 : i32
  %m_r = index.cast %m_c : i32 to index %m = index.assume %m_r [range(%m_r, 0, 8191), lt(%m_r, %t)] : index
  %scatter = index.cmp eq, %mode, %c1i : index %plain = index.cmp ne, %mode, %c1i : index
  %to_s = scf.select %scatter, %m, %i : index
  %to = index.assume %to_s [range(%to_s, 0, 8191), lt(%to_s, %t)] : index %go = scalar.ori %plain, %own : i1
  scf.if %go {
  %sv = buffer.view %src[%o0] : buffer -> view<[%t]x[%quads]x4xf32> %dv = buffer.view %dst[%o0] : buffer -> view<[%t]x[%quads]x4xf32>
  scf.for %q_r = [%li to %quads step %c256i] {
    %q = index.assume %q_r [range(%q_r, 0, 8191), lt(%q_r, %quads)] : index
    %v = vector.load %sv[%i, %q, %c0] : view<[%t]x[%quads]x4xf32> -> vector<4xf32>
    vector.store %v, %dv[%to, %q, %c0] : vector<4xf32>, view<[%t]x[%quads]x4xf32>
  }
  }
  kernel.return
}
"""


def _rows(name, args, grid, body):
    """A workgroup of 256 threads per row: the 5120 vec4 of x in 20 steps, the 8 of mixf by the first threads."""
    bufs = [a for a in args if a not in ("spans", "t")]
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}({grid[0]}) {{
  %c1 = index.constant 1 : index %c128 = index.constant {TAIL} : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups({grid[1]}, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch({", ".join(f"%{a}_arg: {'buffer' if a in bufs else 'index'}" for a in args)}) {{
  {", ".join("%" + a for a in bufs)} = buffer.assume.noalias {", ".join(f"%{a}_arg" for a in bufs)} : {", ".join(["buffer"] * len(bufs))}
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c3 = index.constant 3 : index %c4 = index.constant 4 : index %c8 = index.constant 8 : index %c128 = index.constant {TAIL} : index
  %c256 = index.constant 256 : index %cq = index.constant 5120 : index %o0 = index.constant 0 : offset %o16 = index.constant 16 : offset %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32
  %xrow = index.constant {XROW} : offset %mrow = index.constant {MROW} : offset
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %rec = buffer.view %meta[%o16] : buffer -> view<8192x9xi32>
{body}  kernel.return
}}
"""


SLOT = f"""    %row_r = view.load %rec[%sp, %c3] : view<8192x9xi32> -> i32 %row_m = scalar.maxsi %row_r, %i0 : i32
    %row_v = index.cast %row_m : i32 to index %row = index.assume %row_v [range(%row_v, 0, 1023)] : index
    %slot = func.call @ds4_slot_base(%origins, %row) : (buffer, index) -> (offset)
    %xb = index.constant {STASHOFF + STASH_HEAD} : offset %mb = index.constant {STASHOFF + STASH_HEAD + TAIL * XROW} : offset
    %x0 = index.add %slot, %xb : offset %m0 = index.add %slot, %mb : offset
    %xk = index.scale %k, %xrow : index, offset -> offset %mk = index.scale %k, %mrow : index, offset -> offset
    %sxo = index.add %x0, %xk : offset %smo = index.add %m0, %mk : offset
"""


def _copy(src, dst, quads, ind="    "):
    return f"""{ind}scf.for %q_r = [%li to {quads} step %c256] {{
{ind}  %q = index.assume %q_r [range(%q_r, 0, 5119)] : index
{ind}  %v = vector.load {src}[%q, %c0] : view<5120x4xf32> -> vector<4xf32>
{ind}  vector.store %v, {dst}[%q, %c0] : vector<4xf32>, view<5120x4xf32>
{ind}}}
"""


def _at(v, buf, base, row, rows):
    return f"    %{v}r = index.scale {row}, {rows} : index, offset -> offset %{v}o = index.add {base}, %{v}r : offset %{v} = buffer.view {buf}[%{v}o] : buffer -> view<5120x4xf32>\n"


def stash():
    body = f"""  %sp_r = kernel.workgroup.id<x> : index %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index %sp = index.assume %sp_r [lt(%sp_r, %spans)] : index
  %k_r = kernel.workgroup.id<y> : index %k = index.assume %k_r [range(%k_r, 0, {TAIL - 1})] : index
  %hv = buffer.view %meta[%o0] : buffer -> view<4xi32> %n32 = view.load %hv[0] : view<4xi32> -> i32 %sp32 = index.cast %sp : index to i32
  %in = scalar.cmpi slt, %sp32, %n32 : i32
  scf.if %in {{
  %trec = buffer.view %tmeta[%o16] : buffer -> view<8192x9xi32> %c8w = index.constant 8 : index %d32 = view.load %trec[%sp, %c8w] : view<8192x9xi32> -> i32
  %defers = scalar.cmpi eq, %d32, %i1 : i32
  scf.if %defers {{
{SLOT}    %len32 = view.load %rec[%sp, %c0] : view<8192x9xi32> -> i32 %cur32 = view.load %rec[%sp, %c4] : view<8192x9xi32> -> i32
    %it = scalar.constant {TAIL} : i32 %k32 = index.cast %k : index to i32
    %e32 = scalar.addi %cur32, %len32 : i32 %f32i = scalar.subi %e32, %it : i32 %s32 = scalar.addi %f32i, %k32 : i32 %s_c = scalar.maxsi %s32, %i0 : i32
    %s_r = index.cast %s_c : i32 to index %src = index.assume %s_r [range(%s_r, 0, 8191)] : index
{_at("xs", "%x", "%o0", "%src", "%xrow")}{_at("ms", "%mixf", "%o0", "%src", "%mrow")}    %xd = buffer.view %arena[%sxo] : buffer -> view<5120x4xf32> %md = buffer.view %arena[%smo] : buffer -> view<5120x4xf32>
{_copy("%xs", "%xd", "%cq")}{_copy("%ms", "%md", "%c8")}  }}
  }}
"""
    return _rows("ds4_tail_stash", ("tmeta", "meta", "x", "mixf", "spans", "t", "origins", "arena"), ("%spans: index", "%spans, %c128"), body)


def gather():
    body = f"""  %i_r = kernel.workgroup.id<x> : index %i = index.assume %i_r [lt(%i_r, %t)] : index
  %mv = buffer.view %map[%o0] : buffer -> view<8192xi32> %m32 = view.load %mv[%i] : view<8192xi32> -> i32 %own = scalar.cmpi sge, %m32, %i0 : i32
{_at("xd", "%tx", "%o0", "%i", "%xrow")}{_at("md", "%tmix", "%o0", "%i", "%mrow")}  scf.if %own {{
    %s_c = scalar.maxsi %m32, %i0 : i32 %s_r = index.cast %s_c : i32 to index %src = index.assume %s_r [range(%s_r, 0, 8191)] : index
{_at("xs", "%x", "%o0", "%src", "%xrow")}{_at("ms", "%mixf", "%o0", "%src", "%mrow")}{_copy("%xs", "%xd", "%cq")}{_copy("%ms", "%md", "%c8")}  }} else {{
    %im1 = scalar.constant -1 : i32 %code32 = scalar.subi %im1, %m32 : i32 %code_c = scalar.maxsi %code32, %i0 : i32 %code = index.cast %code_c : i32 to index
    %sp_r = index.div %code, %c128 : index %sp = index.assume %sp_r [range(%sp_r, 0, 8191)] : index %k_r = index.rem %code, %c128 : index %k = index.assume %k_r [range(%k_r, 0, {TAIL - 1})] : index
{SLOT}    %xs = buffer.view %arena[%sxo] : buffer -> view<5120x4xf32> %ms = buffer.view %arena[%smo] : buffer -> view<5120x4xf32>
{_copy("%xs", "%xd", "%cq")}{_copy("%ms", "%md", "%c8")}  }}
"""
    return _rows("ds4_tail_gather", ("x", "mixf", "tx", "tmix", "map", "meta", "t", "origins", "arena"), ("%n: index", "%n, %c1"), body)


def library():
    return counts() + plan() + move() + stash() + gather()
