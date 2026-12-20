"""Routed EXL3 experts of a prefill epoch (t >= 64) in strips of STRIP rows, so the scratch stops growing with the epoch.

A row is one kept (token, slot) pair; rows are ordered by expert and cut into tiles of up to TILE rows of one expert (tile starts
are multiples of 16 rows). Tiles come in size classes with a GEMM each (small groups get small tiles, after loom-fun's
ds41_moe_bucket128_dyn). Strip s holds the experts whose rows lie in [s STRIP, (s + 1) STRIP): an expert that would cross the end starts the
next strip. Which of its pairs takes which row is a race, so a split expert would change the order a token's slots are summed in from run to run.
Two buffers of CAP rows x 20,480 B carry a strip: a = rotated inputs of w1 / w3, then of w2; b = partials of w1 / w3, then of w2.
  x3mq_sort[1](idx [t][KU] i32, tiles [maxT][4], rows [maxR], inv [t][KU], plan i32 [64], t)
      tiles: expert, first row in the strip, rows; rows: pair (token KU + slot) or -1; inv: strip << 16 | row in the strip, or -1;
      plan: [0] rows in all, [2 + 2 q], [3 + 2 q] first tile and tiles of q = strip * classes + class.
  x3mq_rot[rows](x, idx, rows, plan, suh13, a [2][CAP][H] f16, t, strip)
  x3mq_{gu|dn}_c{C}[n / BN, tiles](a, tiles, plan, blob, table, b, t, strip)      gu: tile index 2 i + w
  x3mq_act[rows](b [2][CAP][I] f16, idx, wts, rows, plan, svh13, suh2, a [CAP][I] f16, t, strip)
  x3mq_out[t](b [CAP][H] f16, idx, inv, svh2, y, t, strip)                        strip 0 sets y, the others add
"""
import os

import gen_exl3 as gx
import gen_gmv3 as g3
import gen_moes as ms
import gen_x3gemm as xg
from gen_moe_x3 import NBW, H, I, E, KU, LIMIT

RATES = (2, 3, 4, 5)
STRIP = int(os.environ.get("MOEQ_STRIP", 15168))
TILE = 128
CAP = STRIP + TILE
ROW_BYTES = 4 * H
CLASSES = ((4, 128, 0, 0), (16, 128, 16, 16), (32, 256, 16, 64), (64, 256, 32, 64), (128, 128, 32, 64))   # rows, columns, a wave's rows, columns; class 0: small()
NC = len(CLASSES)
KEYS = 31
ST = {"gu": (H, I), "dn": (I, H)}


def max_rows(t):
    return KU * t + 15 * E


def strips(t):
    """Strips an epoch can need: every strip but the last may end with a gap shorter than one expert's rows."""
    return -(-max_rows(t) // (STRIP - (t + 15) // 16 * 16))


def max_tiles(t):
    return KU * t // TILE + E + 1


def grids():
    """Launch grids from the plan at byte %at0 of a buffer: a strip's rows, the tiles of one of its classes (times mats); at least 1."""
    return f"""
func.def readonly inline @x3mq_rows(%plan: buffer, %at0: offset, %strip: index) -> (index) {{
  %c1 = index.constant 1 : index %cs = index.constant {STRIP} : index %cap = index.constant {CAP} : index
  %v = buffer.view %plan[%at0] : buffer -> view<64xi32>
  %n32 = view.load %v[0] : view<64xi32> -> i32 %n_r = index.cast %n32 : i32 to index %n = index.assume %n_r [range(%n_r, 0, 65536)] : index
  %from = index.mul %strip, %cs : index %hi = index.max %n, %from : index %left = index.sub %hi, %from : index
  %m = index.min %left, %cap : index %g = index.max %m, %c1 : index
  func.return %g : index
}}

func.def readonly inline @x3mq_tiles(%plan: buffer, %at0: offset, %strip: index, %cls: index, %mats: index) -> (index) {{
  %c1 = index.constant 1 : index %c2 = index.constant 2 : index %c3 = index.constant 3 : index %nc = index.constant {NC} : index
  %v = buffer.view %plan[%at0] : buffer -> view<64xi32>
  %q = index.madd %strip, %nc, %cls : index %at_r = index.madd %q, %c2, %c3 : index %at = index.assume %at_r [range(%at_r, 0, 63)] : index
  %n32 = view.load %v[%at] : view<64xi32> -> i32 %n_r = index.cast %n32 : i32 to index %n_b = index.assume %n_r [range(%n_r, 0, 8191)] : index
  %n = index.mul %n_b, %mats : index %g = index.max %n, %c1 : index
  func.return %g : index
}}
"""


def sort():
    """A split expert's last tile never goes to class 0: which pairs land in it is a race, and small() rounds unlike the GEMMs."""
    cls = (f"    %cl0 = scalar.constant 0 : i32 %above = scalar.constant {CLASSES[0][0] + 1} : i32 %split = scalar.cmpi sgt, %n, %itile : i32 "
           "%mup = scalar.maxsi %m, %above : i32 %mc = scf.select %split, %mup, %m : i32\n")
    for c in range(NC - 1):
        cls += (f"    %lim{c} = scalar.constant {CLASSES[c][0]} : i32 %ov{c} = scalar.cmpi sgt, %mc, %lim{c} : i32 %up{c} = scf.select %ov{c}, %i1, %i0 : i32 "
                f"%cl{c + 1} = scalar.addi %cl{c}, %up{c} : i32\n")
    tile = f"""    %j32 = index.cast %j : index to i32 %jr = scalar.muli %j32, %itile : i32 %s0 = scalar.addi %base, %jr : i32 %left = scalar.subi %n, %jr : i32
    %m = scalar.minsi %left, %itile : i32
{cls}    %strip = scalar.divui %s0, %istrip : i32 %sn = scalar.muli %strip, %inc : i32 %key32 = scalar.addi %sn, %cl{NC - 1} : i32
    %key_b = scalar.assume %key32 [range(%key32, 0, {KEYS - 1})] : i32 %key = index.cast %key_b : i32 to index
"""
    pair = f"""    %u = index.assume %u_r [lt(%u_r, %P)] : index
    %eid32 = view.load %idv[%u] : view<[%P]xi32> -> i32 %keep = scalar.cmpi sge, %eid32, %i0 : i32
    %eidc = scalar.maxsi %eid32, %i0 : i32 %eidr = index.cast %eidc : i32 to index %e = index.assume %eidr [range(%eidr, 0, {E - 1})] : index
"""
    return f"""
kernel.def target(@x3_w32) export("x3mq_sort") @x3mq_sort(%one: index) {{
  %c1 = index.constant 1 : index %c1024 = index.constant 1024 : index
  kernel.launch.config workgroups(%one, %c1, %c1) workgroup_size(%c1024, %c1, %c1) : index
}} launch(%idx_arg: buffer, %tiles_arg: buffer, %rows_arg: buffer, %inv_arg: buffer, %plan_arg: buffer, %t_arg: index) {{
  %idx, %tiles, %rows, %inv, %plan = buffer.assume.noalias %idx_arg, %tiles_arg, %rows_arg, %inv_arg, %plan_arg : buffer, buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %o0 = index.constant 0 : offset
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index %c3 = index.constant 3 : index %c1024 = index.constant 1024 : index %cku = index.constant {KU} : index
  %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32 %im1 = scalar.constant -1 : i32 %i15 = scalar.constant 15 : i32 %im16 = scalar.constant -16 : i32
  %itile = scalar.constant {TILE} : i32 %itile1 = scalar.constant {TILE - 1} : i32 %istrip = scalar.constant {STRIP} : i32 %inc = scalar.constant {NC} : i32 %i16 = scalar.constant 16 : i32
  %P = index.mul %t, %cku : index
  %c16x = index.constant 16 : index %c1023 = index.constant 1023 : index %cexp = index.constant {E} : index
  %lid = kernel.workitem.id<x> : index %lane = index.assume %lid [range(%lid, 0, 1023)] : index
  %idv = buffer.view %idx[%o0] : buffer -> view<[%P]xi32> %ivv = buffer.view %inv[%o0] : buffer -> view<[%P]xi32>
  %rv = buffer.view %rows[%o0] : buffer -> view<65536xi32> %tv = buffer.view %tiles[%o0] : buffer -> view<1024x4xi32>
  %pv = buffer.view %plan[%o0] : buffer -> view<64xi32>
  %cb = index.constant {4 * (3 * 1024 + 32 + 32)} : offset %lds = buffer.alloca<workgroup> align(16) %cb : buffer
  %co1 = index.constant 4096 : offset %co2 = index.constant 8192 : offset %co3 = index.constant 12288 : offset
  %cnt = buffer.view %lds[%o0] : buffer -> view<1024xi32> %cur = buffer.view %lds[%co1] : buffer -> view<1024xi32>
  %st = buffer.view %lds[%co2] : buffer -> view<1024xi32> %kv = buffer.view %lds[%co3] : buffer -> view<32xi32>
  %co4 = index.constant 12416 : offset %gap = buffer.view %lds[%co4] : buffer -> view<32xi32>
  %ck = index.constant 32 : index %iskey = index.cmp ult, %lane, %ck : index %klane_m = index.rem %lane, %ck : index %klane = index.assume %klane_m [range(%klane_m, 0, 31)] : index
  view.store %i0, %cnt[%lane] : i32, view<1024xi32>
  scf.if %iskey {{
    view.store %i0, %kv[%klane] : i32, view<32xi32>
    view.store %i0, %gap[%klane] : i32, view<32xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.for %u_r = [%lane to %P step %c1024] {{
{pair}    scf.if %keep {{
      %old = view.atomic.rmw<addi> %i1, %cnt[%e] {{ordering = relaxed, scope = workgroup}} : i32, view<1024xi32> -> i32
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %n_r = view.load %cnt[%lane] : view<1024xi32> -> i32 %n = scalar.assume %n_r [range(%n_r, 0, 49152)] : i32
  %pad0 = scalar.addi %n, %i15 : i32 %pad = scalar.andi %pad0, %im16 : i32
  view.store %pad, %cur[%lane] : i32, view<1024xi32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %lead = index.cmp eq, %lane, %c0 : index
  scf.if %lead {{
    %ce = index.constant {E} : index
    %all = scf.for %x = [%c0 to %ce step %c1](%at_x = %i0 : i32) -> (i32) {{
      %xb = index.assume %x [range(%x, 0, {E - 1})] : index %need = view.load %cur[%xb] : view<1024xi32> -> i32
      %in = scalar.divui %at_x, %istrip : i32 %end = scalar.addi %at_x, %need : i32 %next = scalar.addi %in, %i1 : i32 %edge = scalar.muli %next, %istrip : i32
      %cross = scalar.cmpi sgt, %end, %edge : i32 %start = scf.select %cross, %edge, %at_x : i32
      scf.if %cross {{
        %in_c = scalar.minsi %in, %i15 : i32 %gi_r = index.cast %in_c : i32 to index %gi = index.assume %gi_r [range(%gi_r, 0, 15)] : index %gj = index.add %gi, %c16x : index
        view.store %at_x, %gap[%gi] : i32, view<32xi32>
        view.store %edge, %gap[%gj] : i32, view<32xi32>
      }}
      view.store %start, %st[%xb] : i32, view<1024xi32>
      %after = scalar.addi %start, %need : i32
      scf.yield %after : i32
    }}
    view.store %all, %st[%c1023] : i32, view<1024xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %base_l = view.load %st[%lane] : view<1024xi32> -> i32 %isexp = index.cmp ult, %lane, %cexp : index %base_r = scf.select %isexp, %base_l, %i0 : i32
  %base = scalar.assume %base_r [range(%base_r, 0, 65535)] : i32
  %total = view.load %st[%c1023] : view<1024xi32> -> i32
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  view.store %base, %cur[%lane] : i32, view<1024xi32>
  %cgaps = index.constant 16 : index
  scf.for %g = [%c0 to %cgaps step %c1] {{
    %gb = index.assume %g [range(%g, 0, 15)] : index %ge = index.add %gb, %c16x : index
    %from32 = view.load %gap[%gb] : view<32xi32> -> i32 %to32 = view.load %gap[%ge] : view<32xi32> -> i32
    %from = index.cast %from32 : i32 to index %to = index.cast %to32 : i32 to index %from_l = index.add %from, %lane : index
    scf.for %r = [%from_l to %to step %c1024] {{
      %rb = index.assume %r [range(%r, 0, 65535)] : index
      view.store %im1, %rv[%rb] : i32, view<65536xi32>
    }}
  }}
  %nt0 = scalar.addi %n, %itile1 : i32 %nt1 = scalar.divui %nt0, %itile : i32 %nt = index.cast %nt1 : i32 to index
  scf.for %j = [%c0 to %nt step %c1] {{
{tile}    %old = view.atomic.rmw<addi> %i1, %kv[%key] {{ordering = relaxed, scope = workgroup}} : i32, view<32xi32> -> i32
  }}
  %baseI = index.cast %base : i32 to index %nI = index.cast %n : i32 to index %padI = index.cast %pad : i32 to index
  scf.for %r = [%nI to %padI step %c1] {{
    %rb0 = index.add %baseI, %r : index %rb = index.assume %rb0 [range(%rb0, 0, 65535)] : index
    view.store %im1, %rv[%rb] : i32, view<65536xi32>
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %kn_l = view.load %kv[%klane] : view<32xi32> -> i32 %kn = scf.select %iskey, %kn_l, %i0 : i32
  %first = kernel.workgroup.scan<addi> %kn {{direction = forward, mode = exclusive}} : i32
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.if %iskey {{
    view.store %first, %kv[%klane] : i32, view<32xi32>
    %ckeys = index.constant {KEYS} : index %inkey = index.cmp ult, %klane, %ckeys : index
    scf.if %inkey {{
      %kl = index.assume %klane [range(%klane, 0, {KEYS - 1})] : index
      %pa = index.madd %kl, %c2, %c2 : index %pb = index.add %pa, %c1 : index
      view.store %first, %pv[%pa] : i32, view<64xi32>
      view.store %kn, %pv[%pb] : i32, view<64xi32>
    }} else {{
      view.store %total, %pv[0] : i32, view<64xi32>
    }}
  }}
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  scf.for %j = [%c0 to %nt step %c1] {{
{tile}    %at32 = view.atomic.rmw<addi> %i1, %kv[%key] {{ordering = relaxed, scope = workgroup}} : i32, view<32xi32> -> i32
    %at_b = scalar.assume %at32 [range(%at32, 0, 1023)] : i32 %at = index.cast %at_b : i32 to index
    %sbase = scalar.muli %strip, %istrip : i32 %local = scalar.subi %s0, %sbase : i32 %lane32 = index.cast %lane : index to i32
    view.store %lane32, %tv[%at, %c0] : i32, view<1024x4xi32>
    view.store %local, %tv[%at, %c1] : i32, view<1024x4xi32>
    view.store %m, %tv[%at, %c2] : i32, view<1024x4xi32>
  }}
  scf.for %u_r = [%lane to %P step %c1024] {{
{pair}    %where = scf.if %keep -> (i32) {{
      %pos_r = view.atomic.rmw<addi> %i1, %cur[%e] {{ordering = relaxed, scope = workgroup}} : i32, view<1024xi32> -> i32
      %pos = scalar.assume %pos_r [range(%pos_r, 0, 65535)] : i32 %posi = index.cast %pos : i32 to index
      %s = view.load %st[%e] : view<1024xi32> -> i32
      %d = scalar.subi %pos, %s : i32 %dt = scalar.divui %d, %itile : i32 %dr = scalar.muli %dt, %itile : i32 %s0 = scalar.addi %s, %dr : i32
      %strip = scalar.divui %s0, %istrip : i32 %sbase = scalar.muli %strip, %istrip : i32 %local = scalar.subi %pos, %sbase : i32
      %u32 = index.cast %u : index to i32
      view.store %u32, %rv[%posi] : i32, view<65536xi32>
      %hi = scalar.shli %strip, %i16 : i32 %w = scalar.ori %hi, %local : i32
      scf.yield %w : i32
    }} else {{
      scf.yield %im1 : i32
    }}
    view.store %where, %ivv[%u] : i32, view<[%P]xi32>
  }}
  kernel.return
}}
"""


def _head(name, args, per):
    """One wave per 128-block: `per` blocks a row over a grid of %n rows."""
    a = ", ".join(f"%{n}_arg: {ty}" for n, ty in args)
    bufs = [n for n, ty in args if ty == "buffer"]
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}(%n: index) {{
  %c1 = index.constant 1 : index %c7 = index.constant 7 : index %c8 = index.constant 8 : index %c256 = index.constant 256 : index
  %cu = index.constant {per} : index %tot = index.mul %n, %cu : index %tp = index.add %tot, %c7 : index %wgs = index.div %tp, %c8 : index
  kernel.launch.config workgroups(%wgs, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch({a}) {{
  {", ".join(f"%{n}" for n in bufs)} = buffer.assume.noalias {", ".join(f"%{n}_arg" for n in bufs)} : {", ".join(["buffer"] * len(bufs))}
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index %strip = index.assume %strip_arg [range(%strip_arg, 0, 7)] : index
{gx.CONSTS}  %c5 = index.constant 5 : index %cku = index.constant {KU} : index %cu = index.constant {per} : index
  %wg = kernel.workgroup.id<x> : index %gw = index.madd %wg, %c8, %wave : index
  %unit = index.div %gw, %cu : index %ub = index.rem %gw, %cu : index
"""


ROW = f"""  %cstrip = index.constant {STRIP} : index %ccap = index.constant {CAP} : index %from = index.mul %strip, %cstrip : index %row_g = index.add %from, %unit : index
  %plv = buffer.view %plan[%o0] : buffer -> view<64xi32> %tot32 = view.load %plv[0] : view<64xi32> -> i32 %tot_r = index.cast %tot32 : i32 to index
  %in0 = index.cmp ult, %row_g, %tot_r : index %in1 = index.cmp ult, %unit, %ccap : index %in = scalar.andi %in0, %in1 : i1
  scf.if %in {{
  %row_b = index.assume %row_g [range(%row_g, 0, 65535)] : index %row = index.assume %unit [range(%unit, 0, {CAP - 1})] : index
  %rwv = buffer.view %rows[%o0] : buffer -> view<65536xi32> %pair32 = view.load %rwv[%row_b] : view<65536xi32> -> i32 %real = scalar.cmpi sge, %pair32, %i0 : i32
  scf.if %real {{
  %pair_c = scalar.maxsi %pair32, %i0 : i32 %pair_r = index.cast %pair_c : i32 to index
  %tok_r = index.div %pair_r, %cku : index %tok = index.assume %tok_r [range(%tok_r, 0, 8191), lt(%tok_r, %t)] : index
  %slot_r = index.rem %pair_r, %cku : index %slot = index.assume %slot_r [range(%slot_r, 0, {KU - 1})] : index
  %idv = buffer.view %idx[%o0] : buffer -> view<[%t]x{KU}xi32> %eid32 = view.load %idv[%tok, %slot] : view<[%t]x{KU}xi32> -> i32
  %eidc = scalar.maxsi %eid32, %i0 : i32 %eidr = index.cast %eidc : i32 to index %eid = index.assume %eidr [range(%eidr, 0, {E - 1})] : index
"""


def rot():
    nb = H // 128
    args = [(n, "buffer") for n in ("x", "idx", "rows", "plan", "suh", "a")] + [("t", "index"), ("strip", "index")]
    return _head("x3mq_rot", args, 2 * nb) + ROW + f"""  %cnb = index.constant {nb} : index %w = index.div %ub, %cnb : index %blk = index.rem %ub, %cnb : index
  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x{nb}x32x4xf32> %sv = buffer.view %suh[%o0] : buffer -> view<{E + 1}x2x{nb}x32x4xf16>
  %xi = vector.load %xv[%tok, %blk, %lane, %c0] : view<[%t]x{nb}x32x4xf32> -> vector<4xf32>
  %s16 = vector.load %sv[%eid, %w, %blk, %lane, %c0] : view<{E + 1}x2x{nb}x32x4xf16> -> vector<4xf16> %s32 = vector.extf %s16 : vector<4xf16> to vector<4xf32>
  %xs = vector.mulf %xi, %s32 : vector<4xf32>
{gx._h128("%xs", "hr", "%lane")}  %hr16 = vector.fptrunc %hr : vector<4xf32> to vector<4xf16>
  %ov = buffer.view %a[%o0] : buffer -> view<2x{CAP}x{nb}x32x4xf16>
  vector.store %hr16, %ov[%w, %row, %blk, %lane, %c0] : vector<4xf16>, view<2x{CAP}x{nb}x32x4xf16>
  }}
  }}
  kernel.return
}}
"""


def act():
    nb = I // 128
    args = [(n, "buffer") for n in ("b", "idx", "wts", "rows", "plan", "svh13", "suh2", "a")] + [("t", "index"), ("strip", "index")]
    return _head("x3mq_act", args, nb) + ROW + f"""  %blk = index.add %ub, %c0 : index
  %pv = buffer.view %b[%o0] : buffer -> view<2x{CAP}x{nb}x32x4xf16>
  %p0h = vector.load %pv[%c0, %row, %blk, %lane, %c0] : view<2x{CAP}x{nb}x32x4xf16> -> vector<4xf16> %p1h = vector.load %pv[%c1, %row, %blk, %lane, %c0] : view<2x{CAP}x{nb}x32x4xf16> -> vector<4xf16>
  %p0 = vector.extf %p0h : vector<4xf16> to vector<4xf32> %p1 = vector.extf %p1h : vector<4xf16> to vector<4xf32>
  %svv = buffer.view %svh13[%o0] : buffer -> view<{E + 1}x2x{nb}x32x4xf16>
  %svg16 = vector.load %svv[%eid, %c0, %blk, %lane, %c0] : view<{E + 1}x2x{nb}x32x4xf16> -> vector<4xf16> %svg = vector.extf %svg16 : vector<4xf16> to vector<4xf32>
  %svu16 = vector.load %svv[%eid, %c1, %blk, %lane, %c0] : view<{E + 1}x2x{nb}x32x4xf16> -> vector<4xf16> %svu = vector.extf %svu16 : vector<4xf16> to vector<4xf32>
{gx._h128("%p0", "hg", "%lane")}{gx._h128("%p1", "hu", "%lane")}  %g = vector.mulf %hg, %svg : vector<4xf32> %u = vector.mulf %hu, %svu : vector<4xf32>
  %lim = vector.splatf {LIMIT!r} : vector<4xf32> %nlim = vector.splatf {-LIMIT!r} : vector<4xf32>
  %gc = vector.minnumf %g, %lim : vector<4xf32> %uc0 = vector.maxnumf %u, %nlim : vector<4xf32> %uc = vector.minnumf %uc0, %lim : vector<4xf32>
  %sg = vector.logisticf<afn> %gc : vector<4xf32> %sl = vector.mulf %gc, %sg : vector<4xf32> %actv = vector.mulf %sl, %uc : vector<4xf32>
  %wtv = buffer.view %wts[%o0] : buffer -> view<[%t]x{KU}xf32> %wr = view.load %wtv[%tok, %slot] : view<[%t]x{KU}xf32> -> f32
  %wsv = vector.splat %wr : vector<4xf32> %hh = vector.mulf %actv, %wsv : vector<4xf32>
  %s2v = buffer.view %suh2[%o0] : buffer -> view<{E + 1}x{nb}x32x4xf16>
  %s216 = vector.load %s2v[%eid, %blk, %lane, %c0] : view<{E + 1}x{nb}x32x4xf16> -> vector<4xf16> %s2 = vector.extf %s216 : vector<4xf16> to vector<4xf32>
  %hs = vector.mulf %hh, %s2 : vector<4xf32>
{gx._h128("%hs", "hr", "%lane")}  %hr16 = vector.fptrunc %hr : vector<4xf32> to vector<4xf16>
  %ov = buffer.view %a[%o0] : buffer -> view<{CAP}x{nb}x32x4xf16>
  vector.store %hr16, %ov[%row, %blk, %lane, %c0] : vector<4xf16>, view<{CAP}x{nb}x32x4xf16>
  }}
  }}
  kernel.return
}}
"""


def out():
    nb = H // 128
    args = [(n, "buffer") for n in ("b", "idx", "inv", "svh2", "y")] + [("t", "index"), ("strip", "index")]
    body, acc, any_ = [], "%zv", "%no"
    for s in range(KU):
        body.append(f"""  %iv{s} = view.load %ivv[%tok, %cs{s}] : view<[%t]x{KU}xi32> -> i32 %st{s} = scalar.shrsi %iv{s}, %i16 : i32 %hit{s} = scalar.cmpi eq, %st{s}, %strip32 : i32
  %acc{s} = scf.if %hit{s} -> (vector<4xf32>) {{
    %lo{s} = scalar.andi %iv{s}, %iffff : i32 %rr{s} = index.cast %lo{s} : i32 to index %rw{s} = index.assume %rr{s} [range(%rr{s}, 0, {CAP - 1})] : index
    %ei{s} = view.load %idv[%tok, %cs{s}] : view<[%t]x{KU}xi32> -> i32 %ec{s} = scalar.maxsi %ei{s}, %i0 : i32 %er{s} = index.cast %ec{s} : i32 to index %e{s} = index.assume %er{s} [range(%er{s}, 0, {E - 1})] : index
    %ph{s} = vector.load %pv[%rw{s}, %ub, %lane, %c0] : view<{CAP}x{nb}x32x4xf16> -> vector<4xf16> %p{s} = vector.extf %ph{s} : vector<4xf16> to vector<4xf32>
    %sh{s} = vector.load %svv[%e{s}, %ub, %lane, %c0] : view<{E + 1}x{nb}x32x4xf16> -> vector<4xf16> %sf{s} = vector.extf %sh{s} : vector<4xf16> to vector<4xf32>
{gx._h128(f"%p{s}", f"ho{s}", "%lane")}    %yy{s} = vector.mulf %ho{s}, %sf{s} : vector<4xf32> %an{s} = vector.addf {acc}, %yy{s} : vector<4xf32>
    scf.yield %an{s} : vector<4xf32>
  }} else {{
    scf.yield {acc} : vector<4xf32>
  }}
  %any{s} = scalar.ori {any_}, %hit{s} : i1
""")
        acc, any_ = f"%acc{s}", f"%any{s}"
    return _head("x3mq_out", args, nb) + f"""  %in = index.cmp ult, %unit, %t : index
  scf.if %in {{
  %tok = index.assume %unit [range(%unit, 0, 8191), lt(%unit, %t)] : index
  {" ".join(f"%cs{s} = index.constant {s} : index" for s in range(KU))} %zv = vector.splatf 0.0 : vector<4xf32> %iffff = scalar.constant 65535 : i32
  %strip32 = index.cast %strip : index to i32 %start = scalar.cmpi eq, %strip32, %i0 : i32 %no = scalar.cmpi ne, %i0, %i0 : i32
  %pv = buffer.view %b[%o0] : buffer -> view<{CAP}x{nb}x32x4xf16> %svv = buffer.view %svh2[%o0] : buffer -> view<{E + 1}x{nb}x32x4xf16>
  %idv = buffer.view %idx[%o0] : buffer -> view<[%t]x{KU}xi32> %ivv = buffer.view %inv[%o0] : buffer -> view<[%t]x{KU}xi32>
{"".join(body)}  %yv = buffer.view %y[%o0] : buffer -> view<[%t]x{nb}x32x4xf32>
  %write = scalar.ori %start, {any_} : i1
  scf.if %write {{
    %base = scf.if %start -> (vector<4xf32>) {{
      scf.yield %zv : vector<4xf32>
    }} else {{
      %old = vector.load %yv[%tok, %ub, %lane, %c0] : view<[%t]x{nb}x32x4xf32> -> vector<4xf32>
      scf.yield %old : vector<4xf32>
    }}
    %new = vector.addf %base, {acc} : vector<4xf32>
    vector.store %new, %yv[%tok, %ub, %lane, %c0] : vector<4xf32>, view<[%t]x{nb}x32x4xf32>
  }}
  }}
  kernel.return
}}
"""


def _setup(bm, bn, wr, wc):
    """Geometry of a bm x bn tile: 8 waves of wr x wc; thread / lane maps of the activation and trellis stages."""
    cg, nt, vl = bn // wc, bn // 32, bm // 4
    per = 64 // vl
    return f"""  %workitem_id = kernel.workitem.id<x> : index %workitem = index.assume %workitem_id [range(%workitem_id, 0, 255)] : index
  %subgroup = kernel.subgroup.id : index %wave = index.assume %subgroup [range(%subgroup, 0, 7)] : index
  %lane_id = kernel.subgroup.lane.id : index %lane = index.assume %lane_id [range(%lane_id, 0, 31)] : index %lane_row = index.rem %lane, %c16 : index
  %ccg = index.constant {cg} : index %wave_rg = index.div %wave, %ccg : index %wave_cg = index.rem %wave, %ccg : index
  %cwr = index.constant {wr} : index %wave_row_u = index.mul %wave_rg, %cwr : index %wave_row = index.assume %wave_row_u [range(%wave_row_u, 0, {bm - wr})] : index
  %cwc = index.constant {wc} : index %wave_col_u = index.mul %wave_cg, %cwc : index %wave_col = index.assume %wave_col_u [range(%wave_col_u, 0, {bn - wc})] : index
{"".join(f"  %wr{r}c = index.constant {16 * r} : index %wave_row{r} = index.add %wave_row, %wr{r}c : index{chr(10)}" for r in range(wr // 16))}  %cbn = index.constant {bn} : index %out_origin = index.mul %out_group, %cbn : index
  %x_bytes = index.constant {bm * 144} : offset %x_stage = buffer.alloca<workgroup> align(16) %x_bytes : buffer
  %x_stage_view = buffer.view %x_stage[%o0] : buffer -> view<{bm}x72xf16>
  %w_bytes = index.constant {bn * 144} : offset %w_stage = buffer.alloca<workgroup> align(16) %w_bytes : buffer
  %w_stage_view = buffer.view %w_stage[%o0] : buffer -> view<{bn}x72xf16> %w_stage_i32 = buffer.view %w_stage[%o0] : buffer -> view<{bn}x36xi32>
  %cper = index.constant {per} : index %cvl = index.constant {vl} : index
  %xs_row = index.div %workitem, %cper : index %xs_part = index.rem %workitem, %cper : index %xs_col = index.mul %xs_part, %cvl : index
  %xg_r = index.add %first, %xs_row : index %xg_row = index.assume %xg_r [range(%xg_r, 0, {CAP - 1})] : index
  %ktl = index.rem %wave, %c4 : index %ntq = index.div %wave, %c4 : index
  %cntw = index.constant {nt} : index %ntl_base = index.mul %ntq, %cntw : index
  %cotn = index.constant {bn // 16} : index %ot_base = index.mul %out_group, %cotn : index
{"".join(f"  %cnl{i} = index.constant {i} : index %ntl{i} = index.add %ntl_base, %cnl{i} : index{chr(10)}" for i in range(nt))}  %l4 = index.rem %lane, %c4 : index %ld4 = index.div %lane, %c4 : index
  %ktl8 = index.mul %ktl, %c8 : index %kh0 = index.add %ktl8, %l4 : index %kh2 = index.add %kh0, %c4 : index
  %cl0 = index.add %ld4, %c0 : index %cl1 = index.add %ld4, %c8 : index
  %li = index.cast %lane : index to i32
"""


def _loop(st, r, bm, bn, wr, wc):
    """The K loop of one rate: the next stage's activations and trellis words are read before the stage's WMMAs."""
    k, _ = ST[st]
    sfx, nt, vl = f"_r{r}", bn // 32, bm // 4
    ra, ca = wr // 16, wc // 16
    xt, xview = f"vector<{vl}xf16>", f"view<{CAP}x{k}xf16>"
    accn = [f"{i}_{c}" for i in range(ra) for c in range(ca)]
    ty = ", ".join(["vector<8xf32>"] * len(accn))
    def products(rows):
        """The stage's WMMAs of a wave's first 16-row blocks: (text, the accumulators after it); the other blocks keep theirs."""
        mma = [f"      %wbr{c} = index.constant {16 * c} : index %wbc{c} = index.add %wave_col, %wbr{c} : index %wb_row{c} = index.add %wbc{c}, %lane_row : index\n" for c in range(ca)]
        cur = {a: f"%a{a}" for a in accn}
        for kk in range(4):
            mma.append(f"      %fc{kk} = index.constant {kk * 16} : index\n")
            for i in range(rows):
                mma.append(f"      %lhs{i}_{kk} = vector.fragment.load<lhs> %x_stage_view[%wave_row{i}, %fc{kk}] shape [%c16, %c16] : view<{bm}x72xf16> -> vector<16xf16>\n")
            for c in range(ca):
                mma.append(f"      %rv{c}_{kk} = vector.load %w_stage_view[%wb_row{c}, %fc{kk}] : view<{bn}x72xf16> -> vector<16xf16>\n"
                           f"      %rhs{c}_{kk} = vector.fragment<rhs> %rv{c}_{kk} shape [%c16, %c16] : vector<16xf16>\n")
                for i in range(rows):
                    a = f"{i}_{c}"
                    mma.append(f"      %m{a}_{kk} = vector.mma %lhs{i}_{kk}, %rhs{c}_{kk}, {cur[a]} : vector<16xf16>, vector<16xf16>, vector<8xf32>\n")
                    cur[a] = f"%m{a}_{kk}"
        return "".join(mma) + f"      scf.yield {', '.join(cur[a] for a in accn)} : {ty}\n"
    full = products(ra)
    if ra == 2:
        half = xg._uniq(products(1), "h")
        full = (f"      {', '.join(f'%in{a}' for a in accn)} = scf.if %both_live -> ({ty}) {{\n{full}      }} else {{\n{half}      }}\n"
                f"      scf.yield {', '.join(f'%in{a}' for a in accn)} : {ty}\n")
    words = [(v, i) for i in range(nt) for v in range(3)]
    dstore = xg.dec_store(r, bn, sfx, tag="c")
    for v, i in words:
        dstore = xg.re.sub(rf"%w{v}_{i}{sfx}c(?![A-Za-z0-9_])", f"%cw{v}_{i}", dstore)
    wty = ", ".join(["i32"] * len(words))
    res = ", ".join([f"%acc{a}" for a in accn] + ["%ux"] + [f"%uw{v}_{i}" for v, i in words])
    ini = ", ".join([f"%a{a} = %init" for a in accn] + ["%cx = %xhp"] + [f"%cw{v}_{i} = %w{v}_{i}{sfx}p" for v, i in words])
    text = f"""  %ktp = index.add %ktl, %c0 : index
  %xhp = vector.load %x_view[%xg_row, %xs_col] : {xview} -> {xt}
{xg.dec_load(r, bn, sfx, "%wbase", "%nbw", kt="%ktp", tag="p", ind="  ")}  %k_last = index.sub %k_steps, %c1 : index
  {res} = scf.for %step = [%c0 to %k_steps step %c1]({ini} : {ty}, {xt}, {wty}) -> ({ty}, {xt}, {wty}) {{
    vector.store %cx, %x_stage_view[%xs_row, %xs_col] : {xt}, view<{bm}x72xf16>
{dstore}    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %step_nr = index.add %step, %c1 : index %step_n = index.min %step_nr, %k_last : index
    %kn_origin = index.mul %step_n, %c64 : index %xn_colr = index.add %kn_origin, %xs_col : index %xn_col = index.assume %xn_colr [range(%xn_colr, 0, {k - vl})] : index
    %xhn = vector.load %x_view[%xg_row, %xn_col] : {xview} -> {xt}
{xg.dec_next(r, bn, sfx, "%nbw", "%blob", "%o0")}    {", ".join(f"%am{a}" for a in accn)} = scf.if %slab_live -> ({ty}) {{
{full}    }} else {{
      scf.yield {", ".join(f"%a{a}" for a in accn)} : {ty}
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    scf.yield {", ".join([f"%am{a}" for a in accn] + ["%xhn"] + [f"%w{v}_{i}{sfx}n" for v, i in words])} : {ty}, {xt}, {wty}
  }}
"""
    return xg._uniq(text, f"_q{r}"), [f"%acc{a}_q{r}" for a in accn], ty


def gemm(st, c, geom=None):
    """Class c: one workgroup per (bn columns, tile): KINV * a[rows of the tile] . Wint(the tile's matrix) -> b."""
    k, n = ST[st]
    bm, bn, wr, wc = geom or CLASSES[c]
    name, gu = f"x3mq_{st}_c{c}", st == "gu"
    mats = 2 if gu else 1
    ra, ca = wr // 16, wc // 16

    def chain(i, res):
        text, fin, ty = _loop(st, RATES[i], bm, bn, wr, wc)
        if i == len(RATES) - 1:
            return text, fin
        inner, ifin = chain(i + 1, [f"%R{i}_{q}" for q in range(ra * ca)])
        return (f"  %isr{i}_c = scalar.constant {RATES[i]} : i32 %isr{i} = scalar.cmpi eq, %k2v, %isr{i}_c : i32\n  {', '.join(res)} = scf.if %isr{i} -> ({ty}) {{\n"
                + text + f"  scf.yield {', '.join(fin)} : {ty}\n  }} else {{\n" + inner + f"  scf.yield {', '.join(ifin)} : {ty}\n  }}\n"), res
    loop, acc = chain(0, [f"%T_{q}" for q in range(ra * ca)])
    stores = "".join(f"    %has{i} = index.cmp ult, %wave_row{i}, %rows : index\n    scf.if %has{i} {{\n" + "".join(f"""    %ys{i}_{j} = vector.mulf {acc[i * ca + j]}, %kinv : vector<8xf32>
    %yc{i}_{j}r = index.constant {16 * j} : index %yc{i}_{j} = index.add %wave_col, %yc{i}_{j}r : index
    %yh{i}_{j} = vector.fptrunc %ys{i}_{j} : vector<8xf32> to vector<8xf16>
    vector.fragment.store<result> %yh{i}_{j}, %y_view[%wave_row{i}, %yc{i}_{j}] shape [%c16, %c16] : vector<8xf16>, view<{bm}x{bn}xf16, %y_layout>
""" for j in range(ca)) + "    }\n" for i in range(ra))
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}(%n: index) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index %cnt = index.constant {n // bn} : index
  kernel.launch.config workgroups(%cnt, %n, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%a_arg: buffer, %tiles_arg: buffer, %plan_arg: buffer, %blob_arg: buffer, %table_arg: buffer, %b_arg: buffer, %strip_arg: index) {{
  %a, %tiles, %plan, %blob, %table, %b = buffer.assume.noalias %a_arg, %tiles_arg, %plan_arg, %blob_arg, %table_arg, %b_arg : buffer, buffer, buffer, buffer, buffer, buffer
  %strip = index.assume %strip_arg [range(%strip_arg, 0, 7)] : index
  %o0 = index.constant 0 : offset
{xg.consts()}  %kinv = vector.splatf {gx.KINV!r} : vector<8xf32>
  %og_id = kernel.workgroup.id<x> : index %out_group = index.assume %og_id [range(%og_id, 0, {n // bn - 1})] : index
  %gy = kernel.workgroup.id<y> : index %cm = index.constant {mats} : index %ti = index.div %gy, %cm : index %w_r = index.rem %gy, %cm : index %w = index.assume %w_r [range(%w_r, 0, {mats - 1})] : index
  %plv = buffer.view %plan[%o0] : buffer -> view<64xi32> %cnc = index.constant {NC} : index %ccls = index.constant {c} : index
  %q = index.madd %strip, %cnc, %ccls : index %qa_r = index.madd %q, %c2, %c2 : index %qa = index.assume %qa_r [range(%qa_r, 0, 62)] : index %qb = index.add %qa, %c1 : index
  %t0 = view.load %plv[%qa] : view<64xi32> -> i32 %tn32 = view.load %plv[%qb] : view<64xi32> -> i32
  %ti32 = index.cast %ti : index to i32 %live = scalar.cmpi slt, %ti32, %tn32 : i32
  scf.if %live {{
  %at32 = scalar.addi %t0, %ti32 : i32 %at_b = scalar.assume %at32 [range(%at32, 0, 1023)] : i32 %at = index.cast %at_b : i32 to index
  %tv = buffer.view %tiles[%o0] : buffer -> view<1024x4xi32>
  %e32 = view.load %tv[%at, %c0] : view<1024x4xi32> -> i32 %f32v = view.load %tv[%at, %c1] : view<1024x4xi32> -> i32 %m32 = view.load %tv[%at, %c2] : view<1024x4xi32> -> i32
  %e_b = scalar.assume %e32 [range(%e32, 0, {E - 1})] : i32 %eid = index.cast %e_b : i32 to index
  %f_b = scalar.assume %f32v [range(%f32v, 0, {STRIP - 1})] : i32 %first = index.cast %f_b : i32 to index %rows = index.cast %m32 : i32 to index
  %col0 = index.constant {0 if gu else 4} : index %colo = index.madd %w, %c2, %col0 : index %colk = index.add %colo, %c1 : index
  %tbv = buffer.view %table[%o0] : buffer -> view<{E + 1}x8xi32>
  %of32 = view.load %tbv[%eid, %colo] : view<{E + 1}x8xi32> -> i32 %k2v = view.load %tbv[%eid, %colk] : view<{E + 1}x8xi32> -> i32
  %of_b = scalar.assume %of32 [range(%of32, 0, {NBW - 1})] : i32 %wbase = index.cast %of_b : i32 to index
  %nbw = index.constant {NBW} : index %bw = buffer.view %blob[%o0] : buffer -> view<[%nbw]xi32>
{_setup(bm, bn, wr, wc)}  %mat_b = index.constant {CAP * k * 2} : offset %mat_o = index.scale %w, %mat_b : index, offset -> offset
  %x_view = buffer.view %a[%mat_o] : buffer -> view<{CAP}x{k}xf16>
  %tn = index.constant {n // 16} : index %k_steps = index.constant {k // 64} : index
  %slab_live = index.cmp ult, %wave_row, %rows : index
{"  %both_live = index.cmp ult, %wave_row1, %rows : index" + chr(10) if wr == 32 else ""}{"".join(xg.lane_consts(r, f"_r{r}") for r in RATES)}  %zero8 = vector.splatf 0.0 : vector<8xf32> %init = vector.fragment<init> %zero8 shape [%c16, %c16] : vector<8xf32>
{loop}  scf.if %slab_live {{
    %cn = index.constant {n} : index %ccap = index.constant {CAP} : index %y_row = index.madd %w, %ccap, %first : index
    %y_layout = encoding.layout.strided [%cn, %c1] : encoding<layout>
    %y_first = index.madd %y_row, %cn, %out_origin : index %two_b = index.constant 2 : offset %y_off = index.scale %y_first, %two_b : index, offset -> offset
    %y_view = buffer.view %b[%y_off] : buffer -> view<{bm}x{bn}xf16, %y_layout>
{stores}  }}
  }}
  kernel.return
}}
"""


def small(st):
    """Class 0, tiles of up to 4 rows: gen_moes' loops, which decode a matrix into registers, not into workgroup memory; one workgroup per
    (128 columns, tile), on wave64. Needs gen_exl3.target64() and gen_gmv3.hash_fn()."""
    k, n = ST[st]
    tk, tn, gu = k // 16, n // 16, st == "gu"
    mats = 2 if gu else 1

    def member(q):
        return (f"    %cq{q} = index.constant {q} : index %pl{q} = index.cmp ult, %cq{q}, %rows : index %jr{q} = index.add %first, %cq{q} : index "
                f"%jrow{q} = index.assume %jr{q} [range(%jr{q}, 0, {CAP - 1})] : index\n")

    def store(q):
        return "".join(f"      %yh{c}_{q} = scalar.fptrunc %y{c}_{q} : f32 to f16 view.store %yh{c}_{q}, %pv[%jrow{q}, %pc{c}] : f16, view<{CAP}x{n}xf16>\n" for c in range(2))
    body = None
    for m in reversed(ms.ROWS):
        rows = ms._rows(st, 1, m, RATES, member, store, CAP, quads=False)
        body = rows if body is None else (f"    %fits{m}c = index.constant {m} : index %fits{m} = index.cmp ule, %rows, %fits{m}c : index\n"
                                          f"    scf.if %fits{m} {{\n{rows}    }} else {{\n{body}    }}\n")
    return gx.to_w64(f"""
kernel.def target(@x3_w32) export("x3mq_{st}_c0") @x3mq_{st}_c0(%n: index) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index %cnt = index.constant {n // 128} : index
  kernel.launch.config workgroups(%cnt, %n, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%a_arg: buffer, %tiles_arg: buffer, %plan_arg: buffer, %blob_arg: buffer, %table_arg: buffer, %b_arg: buffer, %strip_arg: index) {{
  %a, %tiles, %plan, %blob, %table, %b = buffer.assume.noalias %a_arg, %tiles_arg, %plan_arg, %blob_arg, %table_arg, %b_arg : buffer, buffer, buffer, buffer, buffer, buffer
  %strip = index.assume %strip_arg [range(%strip_arg, 0, 7)] : index
{gx.CONSTS}  %iffff = scalar.constant 65535 : i32 %i5 = scalar.constant 5 : i32 %i31 = scalar.constant 31 : i32
  {g3._shift_consts()}
  {" ".join(f"%ik{4 * r} = scalar.constant {4 * r} : i32 %if{r} = scalar.constant {r // 2 - 16 + 128 * r} : i32 %ir{r} = scalar.constant {r} : i32" for r in RATES)}
  %ones8 = vector.splati 1 : vector<32xi8> %v6400 = vector.splati 25600 : vector<8xi32> %z4 = vector.splatf 0.0 : vector<4xf32>
  %f1534 = scalar.constant 1534.0 : f32 %fkinv = scalar.constant {gx.KINV!r} : f32 %zf1 = scalar.constant 0.0 : f32
  %nb_r = kernel.workgroup.id<x> : index %nb = index.assume %nb_r [range(%nb_r, 0, {n // 128 - 1})] : index
  %gy = kernel.workgroup.id<y> : index %cm = index.constant {mats} : index %ti = index.div %gy, %cm : index %w_r = index.rem %gy, %cm : index %w = index.assume %w_r [range(%w_r, 0, {mats - 1})] : index
  %plv = buffer.view %plan[%o0] : buffer -> view<64xi32> %cnc = index.constant {NC} : index
  %q = index.mul %strip, %cnc : index %qa_r = index.madd %q, %c2, %c2 : index %qa = index.assume %qa_r [range(%qa_r, 0, 62)] : index %qb = index.add %qa, %c1 : index
  %t0 = view.load %plv[%qa] : view<64xi32> -> i32 %tn32 = view.load %plv[%qb] : view<64xi32> -> i32
  %ti32 = index.cast %ti : index to i32 %live = scalar.cmpi slt, %ti32, %tn32 : i32
  scf.if %live {{
    %at32 = scalar.addi %t0, %ti32 : i32 %at_b = scalar.assume %at32 [range(%at32, 0, 1023)] : i32 %at = index.cast %at_b : i32 to index
    %tv = buffer.view %tiles[%o0] : buffer -> view<1024x4xi32>
    %e32 = view.load %tv[%at, %c0] : view<1024x4xi32> -> i32 %f32v = view.load %tv[%at, %c1] : view<1024x4xi32> -> i32 %m32 = view.load %tv[%at, %c2] : view<1024x4xi32> -> i32
    %e_b = scalar.assume %e32 [range(%e32, 0, {E - 1})] : i32 %eid = index.cast %e_b : i32 to index
    %f_b = scalar.assume %f32v [range(%f32v, 0, {STRIP - 1})] : i32 %first = index.cast %f_b : i32 to index %rows = index.cast %m32 : i32 to index
    %col0w = index.constant {0 if gu else 4} : index %colo = index.madd %w, %c2, %col0w : index %colk = index.add %colo, %c1 : index
    %tbv = buffer.view %table[%o0] : buffer -> view<{E + 1}x8xi32>
    %of32 = view.load %tbv[%eid, %colo] : view<{E + 1}x8xi32> -> i32 %k2v = view.load %tbv[%eid, %colk] : view<{E + 1}x8xi32> -> i32
    %of_b = scalar.assume %of32 [range(%of32, 0, {NBW - 1})] : i32 %ofs = index.cast %of_b : i32 to index
    %li = index.cast %lane : index to i32 %nbw = index.constant {NBW} : index
    %wbuf = buffer.assume.noalias %blob : buffer %c4o = index.constant 4 : offset %i65536 = scalar.constant 65536 : i32
    %l4 = index.rem %lane, %c4 : index %ld4 = index.div %lane, %c4 : index
    %r0 = index.mul %l4, %c2 : index %r2 = index.add %r0, %c8 : index
    %col0 = index.madd %wave, %c16, %ld4 : index %col1 = index.add %col0, %c8 : index
    %nt = index.madd %nb, %c8, %wave : index
    %ctn = index.constant {tn} : index %kt0 = index.constant 0 : index %kt1 = index.constant {tk} : index
    %mat_x = index.constant {CAP * k * 2} : offset %mat_xo = index.scale %w, %mat_x : index, offset -> offset
    %xv = buffer.view %a[%mat_xo] : buffer -> view<{CAP}x{tk}x16xf16>
    %mat_y = index.constant {CAP * n * 2} : offset %mat_yo = index.scale %w, %mat_y : index, offset -> offset
    %pv = buffer.view %b[%mat_yo] : buffer -> view<{CAP}x{n}xf16>
    %w0l = index.cmp eq, %l4, %c0 : index
    %cb = index.mul %nb, %c128 : index
    %pc0 = index.add %cb, %col0 : index %pc1 = index.add %cb, %col1 : index
{body}  }}
  kernel.return
}}
""")


def library():
    return grids() + sort() + rot() + act() + out() + "".join(gemm(st, c) if c else small(st) for st in ST for c in range(NC))


def launches(launch, grid, w, strips, x="%h", idx="%ridx", wts="%rwts", y="%y", a="%mqa", b="%mqb", emit=lambda line: None):
    """The routed experts of one layer, y = sum of the kept experts. launch(kernel, grid, args) emits a launch; strips(body) calls
    body(strip SSA name, strip id for grid) per strip; grid(id) / grid(id, stage, class) give the SSA names of a strip's rows / tiles;
    w: SSA names of the layer's packed weights. The classes of a stage write tiles of their own: emit puts them side by side."""
    T, R, V, P = "%mqt", "%mqr", "%mqi", "%mqp"
    launch("x3mq_sort", "%c1x", [idx, T, R, V, P, "%t"])

    def body(sv, s):
        launch("x3mq_rot", grid(s), [x, idx, R, P, w["suh13"], a, "%t", sv])
        emit("  command.concurrent {")
        for c in range(NC):
            launch(f"x3mq_gu_c{c}", grid(s, "gu", c), [a, T, P, w["blob"], w["table"], b, sv])
        emit("  }")
        launch("x3mq_act", grid(s), [b, idx, wts, R, P, w["svh13"], w["suh2"], a, "%t", sv])
        emit("  command.concurrent {")
        for c in range(NC):
            launch(f"x3mq_dn_c{c}", grid(s, "dn", c), [a, T, P, w["blob"], w["table"], b, sv])
        emit("  }")
        launch("x3mq_out", "%t", [b, idx, V, w["svh2"], y, "%t", sv])
    strips(body)
