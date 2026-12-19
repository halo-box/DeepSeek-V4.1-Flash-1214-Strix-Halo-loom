"""DeepSeek-V4.1 attention kernels (decode-first, correct for any span layout). Runtime %t, f32 math, f16 storage.

Per token t: info [t][4] i32 = (row, position, live, span); metadata span record (+16 + 36 s) = 9 i32, [1] start
position, [4] first input token index. Keys of a query at position p (span start s0, first index f0):
  window w in [max(0, p - 127), p]: w >= s0 -> chunk kv [f0 + w - s0] (f32, this epoch), else the row's ring
  (arena writer slot + RING_OFF + layer * 256 KiB + (w % 256) * 1 KiB, f16 x 512; 256 slots for a 128 window, so a rejected
  speculative position P + k only overwrites P + k - 256, which no later window reads before it is rewritten);
  compressed: sel [t][512] i32 ascending, -1 padded; entry j -> plane `plane` at position j * ratio + ratio - 1 (f16 x 512).
Scores q_h . k / sqrt(512) with an attention sink per head; o_h = sum p k (K = V).

  ds4_rope_{n}x{d}_{set}{_inv}(t)(x [t][n][d] f32, info, hi, lo)        rotate the last 64 of each d-vector in place
  ds4_attn_r{ratio}(t)(q, kvc, info, meta, origins, arena, sel, sink, o)  grid (t, 8): wave = head of group
  ds4_ring_store(t)(kvc, info, meta, origins, arena)                      last <= 128 positions of each span -> ring
  ds4_comp_r{1,2}(t) / ds4_pend_store(t)                                 compressor pooling / ratio-2 pending ring (8 pairs)
Layer index / plane / ring offset are launch args (index).
DS4_KV (gen_ds4kv.py): by default rings, compressed rows and indexer keys are in the model's packed formats; DS4_KV=f16: as above.
"""
import gen_ds4kv as kv
from gen_ds4kv import PACKED

POS_BYTES = 1024
HD, NH, RD = 512, 64, 64
WIN = 128
RING = 256
PEND = 8
RING_ROW = kv.RING_ROW if PACKED else POS_BYTES

TGT = "amdgpu.target<gfx11-generic> @x3_w32 {subgroup_size = 32}\n"

KV_OFFSET = f"""
func.def inline @ds4_kv_offset(%origins: buffer, %row: index, %position: index, %blocks: index, %plane: index, %pool: index) -> (offset) {{
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  %record_stride = index.constant 40 : offset
  %position_bytes = index.constant {POS_BYTES} : offset
  %bounded_row = index.assume %row [range(%row, 0, 2147483646)] : index
  %bounded_position = index.assume %position [range(%position, 0, 262143)] : index
  %record_offset = index.scale %bounded_row, %record_stride : index, offset -> offset
  %records = buffer.view %origins[%record_offset] : buffer -> view<5xi64>
  %map64 = view.load %records[4] : view<5xi64> -> i64
  %map_bound = scalar.assume %map64 [range(%map64, 0, 9223372036854775807)] : i64
  %map_origin = index.cast %map_bound : i64 to offset
  %page_value = index.div %bounded_position, %c16 : index
  %last = index.sub %blocks, %c1 : index
  %page = index.assume %page_value [range(%page_value, 0, %last), lt(%page_value, %blocks)] : index
  %map = buffer.view %origins[%map_origin] : buffer -> view<[%blocks]xi32>
  %physical32 = view.load %map[%page] : view<[%blocks]xi32> -> i32
  %bounded_physical = scalar.assume %physical32 [range(%physical32, 0, 134217727)] : i32
  %physical = index.cast %bounded_physical : i32 to index
  %page_base = index.mul %physical, %c16 : index
  %within = index.rem %bounded_position, %c16 : index
  %slot = index.add %page_base, %within : index
  %plane_slot = index.madd %plane, %pool, %slot : index
  %bytes = index.scale %plane_slot, %position_bytes : index, offset -> offset
  func.return %bytes : offset
}}

func.def inline @ds4_slot_base(%origins: buffer, %row: index) -> (offset) {{
  %record_stride = index.constant 40 : offset
  %bounded_row = index.assume %row [range(%row, 0, 2147483646)] : index
  %record_offset = index.scale %bounded_row, %record_stride : index, offset -> offset
  %records = buffer.view %origins[%record_offset] : buffer -> view<5xi64>
  %w64 = view.load %records[1] : view<5xi64> -> i64
  %wb = scalar.assume %w64 [range(%w64, 0, 9223372036854775807)] : i64
  %w = index.cast %wb : i64 to offset
  func.return %w : offset
}}
"""


def _head(name, args, grid="workgroups(%t, %c1, %c1)", wg=256, extra_grid=""):
    a = ", ".join(f"%{n}_arg: {ty}" for n, ty in args)
    bufs = [n for n, ty in args if ty == "buffer"]
    idxs = [n for n, ty in args if ty == "index"]
    na = ", ".join(f"%{n}" for n in bufs)
    nb = ", ".join(f"%{n}_arg" for n in bufs)
    asm = "".join(f"  %{n} = index.assume %{n}_arg [range(%{n}_arg, 0, 2147483646)] : index\n" for n in idxs if n != "t")
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}(%t: index) {{
  %c1 = index.constant 1 : index %c8 = index.constant 8 : index %cwg = index.constant {wg} : index{extra_grid}
  kernel.launch.config {grid} workgroup_size(%cwg, %c1, %c1) : index
}} launch({a}) {{
  {na} = buffer.assume.noalias {nb} : {", ".join(["buffer"] * len(bufs))}
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
{asm}  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index %c8 = index.constant 8 : index %c16 = index.constant 16 : index %c32 = index.constant 32 : index
  %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32
  %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32 %i4 = scalar.constant 4 : i32 %i8 = scalar.constant 8 : i32
  %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32 %i0 = scalar.constant 0 : i32
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, {wg - 1})] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, {wg // 32 - 1})] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %iv = buffer.view %info[%o0] : buffer -> view<[%t]x4xi32>
  %row32 = view.load %iv[%tok, %c0] : view<[%t]x4xi32> -> i32
  %pos32 = view.load %iv[%tok, %c1] : view<[%t]x4xi32> -> i32
  %live32 = view.load %iv[%tok, %c2] : view<[%t]x4xi32> -> i32
  %span32 = view.load %iv[%tok, %c3] : view<[%t]x4xi32> -> i32
  %live = scalar.cmpi ne, %live32, %i0 : i32
"""


def _wave_sum(v, out, ind="  "):
    s, cur = "", v
    for m in (1, 2, 4, 8, 16):
        s += f"{ind}%{out}_q{m}, %{out}__{m} = kernel.subgroup.shuffle<xor> {cur}, %i{m}, %i32w : f32, i32, i32\n"
        s += f"{ind}%{out}_s{m} = scalar.addf {cur}, %{out}_q{m} : f32\n"
        cur = f"%{out}_s{m}"
    return s + f"{ind}%{out} = scalar.addf {cur}, %zf : f32\n"


def rope(n, d, table, inverse=False, poff=0):
    """Lane l of the workgroup rotates pairs; one workgroup per token; n*32 pairs per token."""
    pairs = n * (RD // 2)
    name = f"ds4_rope_{n}x{d}_{table}{'_inv' if inverse else ''}{f'_off{poff}' if poff else ''}"
    sgn = "%fneg1" if inverse else "%fone"
    return _head(name, [("x", "buffer"), ("info", "buffer"), ("hi", "buffer"), ("lo", "buffer"), ("t", "index")]) + f"""  %fone = scalar.constant 1.0 : f32 %fneg1 = scalar.constant -1.0 : f32 %cpoff = index.constant {poff} : index
  %pos_q0 = index.cast %pos32 : i32 to index %pos_q = index.max %pos_q0, %cpoff : index %pos_r = index.sub %pos_q, %cpoff : index
  %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
  %c1024 = index.constant 1024 : index
  %pa = index.div %pos, %c1024 : index %pb = index.rem %pos, %c1024 : index
  %hv = buffer.view %hi[%o0] : buffer -> view<1024x32x2xf32>
  %lv = buffer.view %lo[%o0] : buffer -> view<1024x32x2xf32>
  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x{n}x{d // 2}x2xf32>
  %cpairs = index.constant {pairs} : index %c256 = index.constant 256 : index
  scf.if %live {{
    scf.for %pi = [%li to %cpairs step %c256] {{
      %vec = index.div %pi, %c16 : index %vec2 = index.div %vec, %c2 : index
      %fi = index.rem %pi, %c32 : index
      %vi = index.div %pi, %c32 : index
      %pr = index.add %fi, %c{(d - RD) // 2}p : index
      %ha = view.load %hv[%pa, %fi, %c0] : view<1024x32x2xf32> -> f32 %hb = view.load %hv[%pa, %fi, %c1] : view<1024x32x2xf32> -> f32
      %la = view.load %lv[%pb, %fi, %c0] : view<1024x32x2xf32> -> f32 %lb = view.load %lv[%pb, %fi, %c1] : view<1024x32x2xf32> -> f32
      %cr0 = scalar.mulf %ha, %la : f32 %cr1 = scalar.mulf %hb, %lb : f32 %cr = scalar.subf %cr0, %cr1 : f32
      %ci0 = scalar.mulf %ha, %lb : f32 %ci1 = scalar.mulf %hb, %la : f32 %cia = scalar.addf %ci0, %ci1 : f32
      %ci = scalar.mulf %cia, {sgn} : f32
      %xr = view.load %xv[%tok, %vi, %pr, %c0] : view<[%t]x{n}x{d // 2}x2xf32> -> f32
      %xi = view.load %xv[%tok, %vi, %pr, %c1] : view<[%t]x{n}x{d // 2}x2xf32> -> f32
      %r0 = scalar.mulf %xr, %cr : f32 %r1 = scalar.mulf %xi, %ci : f32 %yr = scalar.subf %r0, %r1 : f32
      %i0a = scalar.mulf %xr, %ci : f32 %i1a = scalar.mulf %xi, %cr : f32 %yi = scalar.addf %i0a, %i1a : f32
      view.store %yr, %xv[%tok, %vi, %pr, %c0] : f32, view<[%t]x{n}x{d // 2}x2xf32>
      view.store %yi, %xv[%tok, %vi, %pr, %c1] : f32, view<[%t]x{n}x{d // 2}x2xf32>
    }}
  }}
  kernel.return
}}
""".replace("%c16 : index %vec2", "%c16 : index %vec2").replace(f"%c{(d - RD) // 2}p", f"%cpr0").replace(
        "  %cpairs = index.constant", f"  %cpr0 = index.constant {(d - RD) // 2} : index\n  %cpairs = index.constant", 1)


def attn(ratio):
    """grid (t, 8): wave w of workgroup (t, g) = head 8 g + w; lane holds 16 of the 512 dims (lane*16 ..)."""
    name = f"ds4_attn_r{ratio}"
    comp = ratio > 0
    args = [("q", "buffer"), ("kvc", "buffer"), ("info", "buffer"), ("meta", "buffer"), ("origins", "buffer"), ("arena", "buffer"),
            ("sel", "buffer"), ("sink", "buffer"), ("hi", "buffer"), ("lo", "buffer"), ("o", "buffer"), ("t", "index"), ("layer", "index"), ("plane", "index"),
            ("ringoff", "index"), ("blocks", "index"), ("pool", "index")]
    sel_count = ""
    if comp:
        sel_count = """    %sv = buffer.view %sel[%o0] : buffer -> view<[%t]x512xi32>
    %c512 = index.constant 512 : index
    %ncomp = scf.for %si = [%c0 to %c512 step %c1](%cnt = %c0 : index) -> (index) {
      %sj = view.load %sv[%tok, %si] : view<[%t]x512xi32> -> i32
      %ok = scalar.cmpi sge, %sj, %i0 : i32
      %inc = index.add %cnt, %c1 : index
      %nc = scf.select %ok, %inc, %cnt : index
      scf.yield %nc : index
    }
"""
    else:
        sel_count = "    %ncomp = index.constant 0 : index\n"
    comp_f16 = kv.comp_at("coff", "%sjb", max(ratio, 1), "        ") + kv.load("comp", "ck16", "%coff", "%lane", "        ") if PACKED else """        %cpos = index.madd %sjb, %cratio, %crm1 : index
        %coff = func.call @ds4_kv_offset(%origins, %row, %cpos, %blocks, %plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
        %cvw = buffer.view %arena[%coff] : buffer -> view<32x16xf16>
        %ck16 = vector.load %cvw[%lane, %c0] : view<32x16xf16> -> vector<16xf16>
"""
    ring_f16 = kv.load("window", "rk16", "%roff", "%lane", "          ") if PACKED else """          %rv = buffer.view %arena[%roff] : buffer -> view<32x16xf16>
          %rk16 = vector.load %rv[%lane, %c0] : view<32x16xf16> -> vector<16xf16>
"""
    comp_key = f"""        %ci_r = index.sub %k, %nwin : index %ci = index.assume %ci_r [range(%ci_r, 0, 511)] : index
        %sj = view.load %sv[%tok, %ci] : view<[%t]x512xi32> -> i32
        %sjr = index.cast %sj : i32 to index %sjb = index.assume %sjr [range(%sjr, 0, 1048575)] : index
{comp_f16}        %ckf = vector.extf %ck16 : vector<16xf16> to vector<16xf32>
        scf.yield %ckf : vector<16xf32>""" if comp else "        scf.yield %zv : vector<16xf32>"
    return _head(name, args, grid="workgroups(%t, %c8, %c1)") + f"""  %grp_r = kernel.workgroup.id<y> : index %grp = index.assume %grp_r [range(%grp_r, 0, 7)] : index
  %head = index.madd %grp, %c8, %wave : index
  %zv = vector.splatf 0.0 : vector<16xf32>
  %cratio = index.constant {max(ratio, 1)} : index %crm1 = index.constant {max(ratio, 1) - 1} : index
  %scale = scalar.constant {HD ** -0.5!r} : f32 %ninf = scalar.constant -1.0e30 : f32
  scf.if %live {{
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
    %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
    %span_r = index.cast %span32 : i32 to index %span = index.assume %span_r [range(%span_r, 0, 8191)] : index
    %ohdr = index.constant 16 : offset
    %mv = buffer.view %meta[%ohdr] : buffer -> view<8192x9xi32>
    %st32 = view.load %mv[%span, %c1] : view<8192x9xi32> -> i32 %f032 = view.load %mv[%span, %c4] : view<8192x9xi32> -> i32
    %s0 = index.cast %st32 : i32 to index %f0 = index.cast %f032 : i32 to index
    %qv = buffer.view %q[%o0] : buffer -> view<[%t]x{NH}x32x16xf32>
    %qq = vector.load %qv[%tok, %head, %lane, %c0] : view<[%t]x{NH}x32x16xf32> -> vector<16xf32>
    %pos1 = index.add %pos, %c1 : index %c128 = index.constant {WIN} : index %cring = index.constant {RING} : index
    %nwin = index.min %pos1, %c128 : index
    %wlo = index.sub %pos1, %nwin : index
{sel_count}    %ntot = index.add %nwin, %ncomp : index
    %slot = func.call @ds4_slot_base(%origins, %row) : (buffer, index) -> (offset)
    %rbase0 = index.mul %layer, %cring : index
    %kcv = buffer.view %kvc[%o0] : buffer -> view<[%t]x32x16xf32>
    %m_f, %l_f, %acc_f = scf.for %k = [%c0 to %ntot step %c1](%m = %ninf, %l = %zf, %acc = %zv : f32, f32, vector<16xf32>) -> (f32, f32, vector<16xf32>) {{
      %isw = index.cmp ult, %k, %nwin : index
      %key = scf.if %isw -> (vector<16xf32>) {{
        %w_r = index.add %wlo, %k : index %w = index.assume %w_r [range(%w_r, 0, 1048575)] : index
        %inchunk = index.cmp uge, %w, %s0 : index
        %kk = scf.if %inchunk -> (vector<16xf32>) {{
          %dw = index.sub %w, %s0 : index %ti = index.add %f0, %dw : index
          %tib = index.assume %ti [range(%ti, 0, 8191), lt(%ti, %t)] : index
          %kf = vector.load %kcv[%tib, %lane, %c0] : view<[%t]x32x16xf32> -> vector<16xf32>
          scf.yield %kf : vector<16xf32>
        }} else {{
          %wr = index.rem %w, %cring : index
          %ri = index.add %rbase0, %wr : index
          %rofs_i = index.madd %ri, %c1024i, %ringoff : index
          %rofs_b = index.assume %rofs_i [range(%rofs_i, 0, 1073741823)] : index %rofs = index.cast %rofs_b : index to offset
          %roff = index.add %slot, %rofs : offset
{ring_f16}          %rkf = vector.extf %rk16 : vector<16xf16> to vector<16xf32>
          scf.yield %rkf : vector<16xf32>
        }}
        scf.yield %kk : vector<16xf32>
      }} else {{
{comp_key}
      }}
      %pr = vector.mulf %qq, %key : vector<16xf32>
      %ds = vector.reduce<addf> %pr, %zf : vector<16xf32>, f32
{_wave_sum("%ds", "sc", "      ")}      %s = scalar.mulf %sc, %scale : f32
      %mn = scalar.maxnumf %m, %s : f32
      %dm = scalar.subf %m, %mn : f32 %al = scalar.expf<afn> %dm : f32
      %ds2 = scalar.subf %s, %mn : f32 %p = scalar.expf<afn> %ds2 : f32
      %la = scalar.mulf %l, %al : f32 %ln = scalar.addf %la, %p : f32
      %alv = vector.splat %al : vector<16xf32> %pv = vector.splat %p : vector<16xf32>
      %acca = vector.mulf %acc, %alv : vector<16xf32>
      %pk = vector.mulf %key, %pv : vector<16xf32>
      %accn = vector.addf %acca, %pk : vector<16xf32>
      scf.yield %mn, %ln, %accn : f32, f32, vector<16xf32>
    }}
    %skv = buffer.view %sink[%o0] : buffer -> view<{NH}xf32>
    %sk = view.load %skv[%head] : view<{NH}xf32> -> f32
    %mf = scalar.maxnumf %m_f, %sk : f32
    %d1 = scalar.subf %m_f, %mf : f32 %a1 = scalar.expf<afn> %d1 : f32
    %d2 = scalar.subf %sk, %mf : f32 %a2 = scalar.expf<afn> %d2 : f32
    %lsc = scalar.mulf %l_f, %a1 : f32 %den = scalar.addf %lsc, %a2 : f32
    %fac = scalar.divf %a1, %den : f32
    %facv = vector.splat %fac : vector<16xf32>
    %out0 = vector.mulf %acc_f, %facv : vector<16xf32>
    %c28 = index.constant 28 : index
    %istail = index.cmp uge, %lane, %c28 : index
    %out = scf.if %istail -> (vector<16xf32>) {{
      %c1024 = index.constant 1024 : index
      %pa = index.div %pos, %c1024 : index %pb = index.rem %pos, %c1024 : index
      %hv = buffer.view %hi[%o0] : buffer -> view<1024x32x2xf32>
      %lv = buffer.view %lo[%o0] : buffer -> view<1024x32x2xf32>
      %lt = index.sub %lane, %c28 : index
      %fb = index.mul %lt, %c8 : index
{_inv_tail()}      scf.yield %rot : vector<16xf32>
    }} else {{
      scf.yield %out0 : vector<16xf32>
    }}
    %ov = buffer.view %o[%o0] : buffer -> view<8x[%t]x8x32x16xf32>
    vector.store %out, %ov[%grp, %tok, %wave, %lane, %c0] : vector<16xf32>, view<8x[%t]x8x32x16xf32>
  }}
  kernel.return
}}
""".replace("  %scale = scalar.constant", f"  %c1024i = index.constant {RING_ROW} : index\n  %scale = scalar.constant", 1)


def _inv_tail():
    """%rot = %out0 with its 8 pairs rotated by the inverse rotation at %pos (table pairs %fb .. %fb + 7)."""
    s = []
    elems = []
    for i in range(8):
        s.append(f"      %fi{i} = index.add %fb, %c{i}x : index")
        s.append(f"      %ha{i} = view.load %hv[%pa, %fi{i}, %c0] : view<1024x32x2xf32> -> f32 %hb{i} = view.load %hv[%pa, %fi{i}, %c1] : view<1024x32x2xf32> -> f32")
        s.append(f"      %la{i} = view.load %lv[%pb, %fi{i}, %c0] : view<1024x32x2xf32> -> f32 %lb{i} = view.load %lv[%pb, %fi{i}, %c1] : view<1024x32x2xf32> -> f32")
        s.append(f"      %cr0_{i} = scalar.mulf %ha{i}, %la{i} : f32 %cr1_{i} = scalar.mulf %hb{i}, %lb{i} : f32 %cr{i} = scalar.subf %cr0_{i}, %cr1_{i} : f32")
        s.append(f"      %ci0_{i} = scalar.mulf %ha{i}, %lb{i} : f32 %ci1_{i} = scalar.mulf %hb{i}, %la{i} : f32 %ci{i} = scalar.addf %ci0_{i}, %ci1_{i} : f32")
        s.append(f"      %xr{i} = vector.extract %out0[%c{2 * i}x] : vector<16xf32> -> f32 %xi{i} = vector.extract %out0[%c{2 * i + 1}x] : vector<16xf32> -> f32")
        s.append(f"      %r0_{i} = scalar.mulf %xr{i}, %cr{i} : f32 %r1_{i} = scalar.mulf %xi{i}, %ci{i} : f32 %yr{i} = scalar.addf %r0_{i}, %r1_{i} : f32")
        s.append(f"      %i0_{i} = scalar.mulf %xi{i}, %cr{i} : f32 %i1_{i} = scalar.mulf %xr{i}, %ci{i} : f32 %yi{i} = scalar.subf %i0_{i}, %i1_{i} : f32")
        elems += [f"%yr{i}", f"%yi{i}"]
    consts = "      " + " ".join(f"%c{j}x = index.constant {j} : index" for j in range(16)) + "\n"
    return consts + "\n".join(s) + f"\n      %rot = vector.from_elements {', '.join(elems)} : vector<16xf32>\n"


def rmsnorm(w):
    """One wave per token: y[t][w] = x[t][w] (row stride xs) * rsqrt(mean sq + 1e-20) * weight (bf16)."""
    per = w // 32
    name = f"ds4_rmsnorm_{w}"
    args = [("x", "buffer"), ("weight", "buffer"), ("y", "buffer"), ("info", "buffer"), ("t", "index"), ("xs", "index"), ("ys", "index")]
    return _head(name, args, wg=32) + f"""  %o4 = index.constant 4 : offset
  %xo_q = index.mul %tok, %xs : index %xo_b = index.assume %xo_q [range(%xo_q, 0, 268435455)] : index
  %xb = index.scale %xo_b, %o4 : index, offset -> offset
  %yo_q = index.mul %tok, %ys : index %yo_b = index.assume %yo_q [range(%yo_q, 0, 268435455)] : index
  %yb = index.scale %yo_b, %o4 : index, offset -> offset
  %xv = buffer.view %x[%xb] : buffer -> view<32x{per}xf32>
  %yv = buffer.view %y[%yb] : buffer -> view<32x{per}xf32>
  %xx = vector.load %xv[%lane, %c0] : view<32x{per}xf32> -> vector<{per}xf32>
  %sq2 = vector.mulf %xx, %xx : vector<{per}xf32>
  %sq = vector.reduce<addf> %sq2, %zf : vector<{per}xf32>, f32
{_wave_sum("%sq", "ws")}  %cw = scalar.constant {float(w)!r} : f32 %eps = scalar.constant 1.0e-20 : f32
  %ms = scalar.divf %ws, %cw : f32 %mse = scalar.addf %ms, %eps : f32 %rs = scalar.rsqrtf %mse : f32
  %rv = vector.splat %rs : vector<{per}xf32>
  %wv = buffer.view %weight[%o0] : buffer -> view<32x{per}xbf16>
  %w16 = vector.load %wv[%lane, %c0] : view<32x{per}xbf16> -> vector<{per}xbf16>
  %wf = vector.extf %w16 : vector<{per}xbf16> to vector<{per}xf32>
  %n = vector.mulf %xx, %rv : vector<{per}xf32> %o = vector.mulf %n, %wf : vector<{per}xf32>
  vector.store %o, %yv[%lane, %c0] : vector<{per}xf32>, view<32x{per}xf32>
  kernel.return
}}
"""


def wproj():
    """Indexer head weights: out[t][32] = (bf16 W [32][5120] . h[t]) * 128^-0.5 * 32^-0.5. Wave w: rows 4w .. 4w + 3."""
    per = 160
    args = [("h", "buffer"), ("wp", "buffer"), ("out", "buffer"), ("info", "buffer"), ("t", "index")]
    rows = []
    for r in range(4):
        rows.append(f"""  %r{r} = index.madd %wave, %c4, %cr{r} : index
  %w{r}16 = vector.load %wv[%r{r}, %lane, %c0] : view<32x32x{per}xbf16> -> vector<{per}xbf16>
  %w{r} = vector.extf %w{r}16 : vector<{per}xbf16> to vector<{per}xf32>
  %p{r} = vector.mulf %w{r}, %xx : vector<{per}xf32>
  %d{r} = vector.reduce<addf> %p{r}, %zf : vector<{per}xf32>, f32
{_wave_sum(f"%d{r}", f"s{r}")}  %sc{r} = scalar.mulf %s{r}, %scale : f32
  scf.if %l0 {{
    view.store %sc{r}, %ov[%tok, %r{r}] : f32, view<[%t]x32xf32>
  }}""")
    return _head("ds4_wproj", args) + f"""  %cr0 = index.constant 0 : index %cr1 = index.constant 1 : index %cr2 = index.constant 2 : index %cr3 = index.constant 3 : index
  %scale = scalar.constant {(128 ** -0.5) * (32 ** -0.5)!r} : f32
  %hv = buffer.view %h[%o0] : buffer -> view<[%t]x32x{per}xf32>
  %xx = vector.load %hv[%tok, %lane, %c0] : view<[%t]x32x{per}xf32> -> vector<{per}xf32>
  %wv = buffer.view %wp[%o0] : buffer -> view<32x32x{per}xbf16>
  %ov = buffer.view %out[%o0] : buffer -> view<[%t]x32xf32>
  %l0 = index.cmp eq, %lane, %c0 : index
{chr(10).join(rows)}
  kernel.return
}}
"""


def _fp8_codes(vec, ind):
    """%code0 .. 15 and %sbyte: the FP8 codes of a lane's 16 values and their group's scale byte; lanes 2 g and 2 g + 1 share group g."""
    return f"""{ind}%qabs = vector.absf {vec} : vector<16xf32> %qmax0 = vector.reduce<maxnumf> %qabs, %zf : vector<16xf32>, f32
{ind}%qmaxo, %qmaxu = kernel.subgroup.shuffle<xor> %qmax0, %i1, %i32w : f32, i32, i32 %qmax = scalar.maxnumf %qmax0, %qmaxo : f32
{ind}%qfloor = scalar.constant 1.0e-4 : f32 %qinv = scalar.constant {1 / 448!r} : f32 %i24 = scalar.constant 24 : i32
{ind}%sbyte, %srcp = func.call @ds4_pow2_scale(%qmax, %qfloor, %qinv) : (f32, f32, f32) -> (i32, f32)
""" + "".join(f"{ind}%qe{j} = vector.extract {vec}[{j}] : vector<16xf32> -> f32 %qq{j} = scalar.mulf %qe{j}, %srcp : f32 %code{j} = func.call @ds4_fp8_code(%qq{j}) : (f32) -> (i32)\n" for j in range(16))


def kv_fp8():
    """kv[t][512] quantized in place (act_quant of ref/ds-inference, inplace): the window keys every reader of this epoch sees
    are the values the ring keeps."""
    vals = "".join(f"  %dq{j} = func.call @ds4_fp8_value(%code{j}) : (i32) -> (f32) %dv{j} = scalar.mulf %dq{j}, %sval : f32\n" for j in range(16))
    return _head("ds4_kv_fp8", [("kv", "buffer"), ("info", "buffer"), ("t", "index")], wg=32) + f"""  %kvv = buffer.view %kv[%o0] : buffer -> view<[%t]x32x16xf32>
  %kf = vector.load %kvv[%tok, %lane, %c0] : view<[%t]x32x16xf32> -> vector<16xf32>
{_fp8_codes("%kf", "  ")}  %k23 = scalar.constant 23 : i32 %sbits = scalar.shli %sbyte, %k23 : i32 %sval = scalar.bitcast %sbits : i32 to f32
{vals}  %kq = vector.from_elements {", ".join(f"%dv{j}" for j in range(16))} : vector<16xf32>
  vector.store %kq, %kvv[%tok, %lane, %c0] : vector<16xf32>, view<[%t]x32x16xf32>
  kernel.return
}}
"""


def comp_store(ratio):
    """Compressed latent src[t] (after RoPE) -> its source's packed row of entry pos / ratio, for tokens completing a group."""
    args = [("src", "buffer"), ("info", "buffer"), ("origins", "buffer"), ("arena", "buffer"), ("t", "index"), ("plane", "index"), ("blocks", "index")]
    codes = "".join(f"      %e{j} = vector.extract %x[{j}] : vector<16xf32> -> f32 %q{j} = scalar.divf %e{j}, %s : f32 %code{j} = func.call @ds4_fp4_code(%q{j}) : (f32) -> (i32)\n" for j in range(16))
    return _store_head(f"ds4_comp_store_r{ratio}", args, ratio) + f"""{kv.comp_at("at", "%j", ratio, "      ")}      %sv = buffer.view %src[%o0] : buffer -> view<[%t]x32x16xf32>
      %x = vector.load %sv[%tok, %lane, %c0] : view<[%t]x32x16xf32> -> vector<16xf32>
      %xa = vector.absf %x : vector<16xf32> %am0 = vector.reduce<maxnumf> %xa, %zf : vector<16xf32>, f32
      %floor = scalar.constant {6 * 2.0 ** -9!r} : f32 %six = scalar.constant 6.0 : f32 %am = scalar.maxnumf %am0, %floor : f32 %sr = scalar.divf %am, %six : f32
      %sbyte = func.call @ds4_fp8_code(%sr) : (f32) -> (i32) %s = func.call @ds4_fp8_value(%sbyte) : (i32) -> (f32)
{codes}{kv.pack([f"%code{j}" for j in range(8)], "w0", "      ")}{kv.pack([f"%code{j}" for j in range(8, 16)], "w1", "      ")}      %words = vector.from_elements %w0, %w1 : vector<2xi32>
      %dw = buffer.view %arena[%at] : buffer -> view<36x2xi32> %db = buffer.view %arena[%at] : buffer -> view<{kv.COMP_ROW}xi8>
      vector.store %words, %dw[%lane, %c0] : vector<2xi32>, view<36x2xi32>
      %c256 = index.constant 256 : index %sat = index.add %lane, %c256 : index %sb8 = scalar.trunci %sbyte : i32 to i8
      view.store %sb8, %db[%sat] : i8, view<{kv.COMP_ROW}xi8>
    }}
  }}
  kernel.return
}}
"""


def key_store(ratio):
    """Indexer key src[t] (128 values after RoPE) -> its packed row; lanes 0 .. 15 hold one word each, four lanes a scale group."""
    args = [("src", "buffer"), ("info", "buffer"), ("origins", "buffer"), ("arena", "buffer"), ("t", "index"), ("plane", "index"), ("blocks", "index")]
    codes = "".join(f"      %e{j} = vector.extract %x[{j}] : vector<8xf32> -> f32 %q{j} = scalar.mulf %e{j}, %rcp : f32 %code{j} = func.call @ds4_fp4_code(%q{j}) : (f32) -> (i32)\n" for j in range(8))
    return _store_head(f"ds4_key_store_r{ratio}", args, ratio) + f"""      %per = index.constant {kv.PAGE // ratio} : index %rowb = index.constant {kv.KEY_ROW} : offset
      %at = func.call @ds4_packed_at(%origins, %row, %j, %blocks, %plane, %per, %rowb) : (buffer, index, index, index, index, index, offset) -> (offset)
      %sv = buffer.view %src[%o0] : buffer -> view<[%t]x16x8xf32> %w = index.rem %lane, %c16 : index
      %x = vector.load %sv[%tok, %w, %c0] : view<[%t]x16x8xf32> -> vector<8xf32>
      %xa = vector.absf %x : vector<8xf32> %am0 = vector.reduce<maxnumf> %xa, %zf : vector<8xf32>, f32
      %am0o, %am0u = kernel.subgroup.shuffle<xor> %am0, %i1, %i32w : f32, i32, i32 %am1 = scalar.maxnumf %am0, %am0o : f32
      %am1o, %am1u = kernel.subgroup.shuffle<xor> %am1, %i2, %i32w : f32, i32, i32 %am = scalar.maxnumf %am1, %am1o : f32
      %floor = scalar.constant {6 * 2.0 ** -126!r} : f32 %inv = scalar.constant {1 / 6!r} : f32
      %sbyte, %rcp = func.call @ds4_pow2_scale(%am, %floor, %inv) : (f32, f32, f32) -> (i32, f32)
{codes}{kv.pack([f"%code{j}" for j in range(8)], "word", "      ")}      %low = index.cmp ult, %lane, %c16 : index
      scf.if %low {{
        %dw = buffer.view %arena[%at] : buffer -> view<17xi32> %db = buffer.view %arena[%at] : buffer -> view<{kv.KEY_ROW}xi8>
        view.store %word, %dw[%w] : i32, view<17xi32>
        %grp = index.div %w, %c4 : index %grem = index.rem %w, %c4 : index %glead = index.cmp eq, %grem, %c0 : index
        scf.if %glead {{
          %c64 = index.constant 64 : index %sat = index.add %grp, %c64 : index %sb8 = scalar.trunci %sbyte : i32 to i8
          view.store %sb8, %db[%sat] : i8, view<{kv.KEY_ROW}xi8>
        }}
      }}
    }}
  }}
  kernel.return
}}
"""


def _store_head(name, args, ratio):
    """Opens the scope of a live token that completes compressed entry %j = pos / ratio."""
    return _head(name, args, wg=32) + f"""  scf.if %live {{
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
    %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
    %cr = index.constant {ratio} : index %p1 = index.add %pos, %c1 : index %pm = index.rem %p1, %cr : index %j = index.div %pos, %cr : index
    %done = index.cmp eq, %pm, %c0 : index
    scf.if %done {{
"""


def ring_store():
    """One workgroup per token: if pos >= span_start + len - 128, ring[row][layer][pos % 256] = f16(kvc[t])."""
    args = [("kvc", "buffer"), ("info", "buffer"), ("meta", "buffer"), ("origins", "buffer"), ("arena", "buffer"),
            ("t", "index"), ("layer", "index"), ("ringoff", "index")]
    store = f"""      %kcv = buffer.view %kvc[%o0] : buffer -> view<[%t]x32x16xf32>
      %kf = vector.load %kcv[%tok, %lane, %c0] : view<[%t]x32x16xf32> -> vector<16xf32>
{_fp8_codes("%kf", "      ")}{"".join(f"""      %wb{w} = scalar.shli %code{4 * w + 2}, %i8 : i32 %wc{w} = scalar.shli %code{4 * w + 1}, %i16 : i32 %wd{w} = scalar.shli %code{4 * w + 3}, %i24 : i32
      %we{w} = scalar.ori %code{4 * w}, %wb{w} : i32 %wf{w} = scalar.ori %wc{w}, %wd{w} : i32 %word{w} = scalar.ori %we{w}, %wf{w} : i32
""" for w in range(4))}      %words = vector.from_elements %word0, %word1, %word2, %word3 : vector<4xi32>
      %rwv = buffer.view %arena[%roff] : buffer -> view<33x4xi32> %rbv = buffer.view %arena[%roff] : buffer -> view<{RING_ROW}xi8>
      vector.store %words, %rwv[%lane, %c0] : vector<4xi32>, view<33x4xi32>
      %grp = index.div %lane, %c2 : index %grem = index.rem %lane, %c2 : index %glead = index.cmp eq, %grem, %c0 : index
      scf.if %glead {{
        %c512 = index.constant 512 : index %sat = index.add %grp, %c512 : index %sb8 = scalar.trunci %sbyte : i32 to i8
        view.store %sb8, %rbv[%sat] : i8, view<{RING_ROW}xi8>
      }}
""" if PACKED else """      %rv = buffer.view %arena[%roff] : buffer -> view<32x16xf16>
      %kcv = buffer.view %kvc[%o0] : buffer -> view<[%t]x32x16xf32>
      %kf = vector.load %kcv[%tok, %lane, %c0] : view<[%t]x32x16xf32> -> vector<16xf32>
      %kh = vector.fptrunc %kf : vector<16xf32> to vector<16xf16>
      vector.store %kh, %rv[%lane, %c0] : vector<16xf16>, view<32x16xf16>
"""
    return _head("ds4_ring_store", args, wg=32) + f"""  scf.if %live {{
    %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
    %span_r = index.cast %span32 : i32 to index %span = index.assume %span_r [range(%span_r, 0, 8191)] : index
    %ohdr = index.constant 16 : offset
    %mv = buffer.view %meta[%ohdr] : buffer -> view<8192x9xi32>
    %len32 = view.load %mv[%span, %c0] : view<8192x9xi32> -> i32 %st32 = view.load %mv[%span, %c1] : view<8192x9xi32> -> i32
    %end32 = scalar.addi %st32, %len32 : i32 %i128 = scalar.constant {WIN} : i32
    %lim = scalar.subi %end32, %i128 : i32
    %keep = scalar.cmpi sge, %pos32, %lim : i32
    scf.if %keep {{
      %cring = index.constant {RING} : index %c1024i = index.constant {RING_ROW} : index
      %slot = func.call @ds4_slot_base(%origins, %row) : (buffer, index) -> (offset)
      %wr = index.rem %pos, %cring : index
      %ri = index.madd %layer, %cring, %wr : index
      %rofs_i = index.madd %ri, %c1024i, %ringoff : index
      %rofs_b = index.assume %rofs_i [range(%rofs_i, 0, 1073741823)] : index %rofs = index.cast %rofs_b : index to offset
      %roff = index.add %slot, %rofs : offset
{store}    }}
  }}
  kernel.return
}}
"""


def comp(ratio):
    """Pooled latent per completing token (unroped, normed) -> lat [t][512]. Ratio 2: an odd position whose even partner is
    before its span reads the partner's raw kv / score from the row's pending ring (see pend_store)."""
    name = f"ds4_comp_r{ratio}"
    args = [("kraw", "buffer"), ("sraw", "buffer"), ("normw", "buffer"), ("info", "buffer"), ("meta", "buffer"), ("origins", "buffer"),
            ("arena", "buffer"), ("lat", "buffer"), ("t", "index"), ("pendoff", "index")]
    if ratio == 1:
        pool = """    %ka = vector.load %kv[%tok, %li, %c0] : view<[%t]x256x2xf32> -> vector<2xf32>
    %pooled = vector.addf %ka, %z2 : vector<2xf32>
    %done = scalar.cmpi eq, %i0, %i0 : i32
"""
    else:
        pool = """    %pmod = index.rem %pos, %c2 : index
    %odd = index.cmp eq, %pmod, %c1 : index
    %ka = vector.load %kv[%tok, %li, %c0] : view<[%t]x256x2xf32> -> vector<2xf32>
    %sa = vector.load %sv[%tok, %li, %c0] : view<[%t]x256x2xf32> -> vector<2xf32>
    %slot = func.call @ds4_slot_base(%origins, %row) : (buffer, index) -> (offset)
    %pofs_b = index.assume %pendoff [range(%pendoff, 0, 1073741823)] : index
    %pofs = index.cast %pofs_b : index to offset
    %pbase = index.add %slot, %pofs : offset
    %pkv = buffer.view %arena[%pbase] : buffer -> view<{PEND}x2x256x2xf32>
    %pair = index.div %pos, %c2 : index %cpend = index.constant {PEND} : index %pent_r = index.rem %pair, %cpend : index %pent = index.assume %pent_r [range(%pent_r, 0, {PEND1})] : index
    %posm1_r = index.sub %pos, %c1 : index
    %prev_in = index.cmp uge, %posm1_r, %s0 : index
    %prev_ok = scalar.andi %prev_in, %odd : i1
    %kb, %sb = scf.if %prev_ok -> (vector<2xf32>, vector<2xf32>) {
      %tok1 = index.max %tok, %c1 : index %tp_r = index.sub %tok1, %c1 : index %tp = index.assume %tp_r [range(%tp_r, 0, 8191), lt(%tp_r, %t)] : index
      %kp = vector.load %kv[%tp, %li, %c0] : view<[%t]x256x2xf32> -> vector<2xf32>
      %sp = vector.load %sv[%tp, %li, %c0] : view<[%t]x256x2xf32> -> vector<2xf32>
      scf.yield %kp, %sp : vector<2xf32>, vector<2xf32>
    } else {
      %kp = vector.load %pkv[%pent, %c0, %li, %c0] : view<{PEND}x2x256x2xf32> -> vector<2xf32>
      %sp = vector.load %pkv[%pent, %c1, %li, %c0] : view<{PEND}x2x256x2xf32> -> vector<2xf32>
      scf.yield %kp, %sp : vector<2xf32>, vector<2xf32>
    }
    %mx = vector.maxnumf %sb, %sa : vector<2xf32>
    %e1a = vector.subf %sb, %mx : vector<2xf32> %e1 = vector.expf<afn> %e1a : vector<2xf32>
    %e2a = vector.subf %sa, %mx : vector<2xf32> %e2 = vector.expf<afn> %e2a : vector<2xf32>
    %den = vector.addf %e1, %e2 : vector<2xf32>
    %n1 = vector.mulf %kb, %e1 : vector<2xf32> %n2 = vector.mulf %ka, %e2 : vector<2xf32>
    %nn = vector.addf %n1, %n2 : vector<2xf32>
    %pooled = vector.divf %nn, %den : vector<2xf32>
    %done = scalar.andi %odd, %odd : i1
""".replace("{PEND}", str(PEND)).replace("{PEND1}", str(PEND - 1))
    return _head(name, args) + f"""  %z2 = vector.splatf 0.0 : vector<2xf32>
  scf.if %live {{
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
    %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
    %span_r = index.cast %span32 : i32 to index %span = index.assume %span_r [range(%span_r, 0, 8191)] : index
    %ohdr = index.constant 16 : offset
    %mv = buffer.view %meta[%ohdr] : buffer -> view<8192x9xi32>
    %st32 = view.load %mv[%span, %c1] : view<8192x9xi32> -> i32
    %s0 = index.cast %st32 : i32 to index
    %kv = buffer.view %kraw[%o0] : buffer -> view<[%t]x256x2xf32>
    %sv = buffer.view %sraw[%o0] : buffer -> view<[%t]x256x2xf32>
{pool}    %sq2 = vector.mulf %pooled, %pooled : vector<2xf32>
    %sq = vector.reduce<addf> %sq2, %zf : vector<2xf32>, f32
{_wave_sum("%sq", "wsq", "    ")}    %ol = index.constant 64 : offset
    %lds = buffer.alloca<workgroup> align(16) %ol : buffer
    %lw = buffer.view %lds[%o0] : buffer -> view<8xf32>
    %l0 = index.cmp eq, %lane, %c0 : index
    scf.if %l0 {{
      view.store %wsq, %lw[%wave] : f32, view<8xf32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %all = vector.load %lw[%c0] : view<8xf32> -> vector<8xf32>
    %tot = vector.reduce<addf> %all, %zf : vector<8xf32>, f32
    %c512f = scalar.constant 512.0 : f32 %eps = scalar.constant 1.0e-20 : f32
    %ms = scalar.divf %tot, %c512f : f32 %mse = scalar.addf %ms, %eps : f32 %rs = scalar.rsqrtf %mse : f32
    %rv = vector.splat %rs : vector<2xf32>
    %wv = buffer.view %normw[%o0] : buffer -> view<256x2xbf16>
    %w16 = vector.load %wv[%li, %c0] : view<256x2xbf16> -> vector<2xbf16>
    %wf = vector.extf %w16 : vector<2xbf16> to vector<2xf32>
    %nrm = vector.mulf %pooled, %rv : vector<2xf32> %out = vector.mulf %nrm, %wf : vector<2xf32>
    scf.if %done {{
      %lv = buffer.view %lat[%o0] : buffer -> view<[%t]x256x2xf32>
      vector.store %out, %lv[%tok, %li, %c0] : vector<2xf32>, view<[%t]x256x2xf32>
    }}
  }}
  kernel.return
}}
"""


def pend_store():
    """Ratio 2, one workgroup per token: an even position in the last PEND of its span stashes its raw kv / score into the row's
    pending ring entry (pos / 2) % PEND (pendoff + entry * 4096 bytes: kv f32 x 512 then score f32 x 512). It runs after
    ds4_comp_r2, so a span's first token reads its partner's entry before this epoch overwrites any entry. A speculative span
    has at most PEND tokens and the next span starts at an accepted F, so the entry of F - 1 holds F - 1; a rejected position
    only overwrites the entry of a position at least 2 * PEND older."""
    args = [("kraw", "buffer"), ("sraw", "buffer"), ("info", "buffer"), ("meta", "buffer"), ("origins", "buffer"),
            ("arena", "buffer"), ("t", "index"), ("pendoff", "index")]
    return _head("ds4_pend_store", args) + f"""  scf.if %live {{
    %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
    %span_r = index.cast %span32 : i32 to index %span = index.assume %span_r [range(%span_r, 0, 8191)] : index
    %ohdr = index.constant 16 : offset
    %mv = buffer.view %meta[%ohdr] : buffer -> view<8192x9xi32>
    %len32 = view.load %mv[%span, %c0] : view<8192x9xi32> -> i32 %st32 = view.load %mv[%span, %c1] : view<8192x9xi32> -> i32
    %end32 = scalar.addi %st32, %len32 : i32 %ipend = scalar.constant {PEND} : i32
    %lim = scalar.subi %end32, %ipend : i32
    %tail = scalar.cmpi sge, %pos32, %lim : i32
    %pbit = scalar.andi %pos32, %i1 : i32
    %even = scalar.cmpi eq, %pbit, %i0 : i32
    %keep = scalar.andi %tail, %even : i1
    scf.if %keep {{
      %slot = func.call @ds4_slot_base(%origins, %row) : (buffer, index) -> (offset)
      %pofs_b = index.assume %pendoff [range(%pendoff, 0, 1073741823)] : index
      %pofs = index.cast %pofs_b : index to offset
      %pbase = index.add %slot, %pofs : offset
      %pkv = buffer.view %arena[%pbase] : buffer -> view<{PEND}x2x256x2xf32>
      %cpend = index.constant {PEND} : index
      %pair = index.div %pos, %c2 : index %pent_r = index.rem %pair, %cpend : index
      %pent = index.assume %pent_r [range(%pent_r, 0, {PEND - 1})] : index
      %kv = buffer.view %kraw[%o0] : buffer -> view<[%t]x256x2xf32>
      %sv = buffer.view %sraw[%o0] : buffer -> view<[%t]x256x2xf32>
      %ka = vector.load %kv[%tok, %li, %c0] : view<[%t]x256x2xf32> -> vector<2xf32>
      %sa = vector.load %sv[%tok, %li, %c0] : view<[%t]x256x2xf32> -> vector<2xf32>
      vector.store %ka, %pkv[%pent, %c0, %li, %c0] : vector<2xf32>, view<{PEND}x2x256x2xf32>
      vector.store %sa, %pkv[%pent, %c1, %li, %c0] : vector<2xf32>, view<{PEND}x2x256x2xf32>
    }}
  }}
  kernel.return
}}
"""


def plane_store(d, ratio):
    """f16(src[t]) -> plane `plane` at the token's position (+ byteoff), for tokens with (pos + 1) % ratio == 0."""
    name = f"ds4_plane_store_{d}_r{ratio}"
    args = [("src", "buffer"), ("info", "buffer"), ("origins", "buffer"), ("arena", "buffer"), ("t", "index"), ("plane", "index"),
            ("byteoff", "index"), ("blocks", "index"), ("pool", "index")]
    per = d // 32
    return _head(name, args, wg=32) + f"""  scf.if %live {{
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
    %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
    %cr = index.constant {ratio} : index
    %p1 = index.add %pos, %c1 : index %pm = index.rem %p1, %cr : index
    %done = index.cmp eq, %pm, %c0 : index
    scf.if %done {{
      %off = func.call @ds4_kv_offset(%origins, %row, %pos, %blocks, %plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
      %bo_b = index.assume %byteoff [range(%byteoff, 0, 1023)] : index
      %bo = index.cast %bo_b : index to offset
      %off2 = index.add %off, %bo : offset
      %dv = buffer.view %arena[%off2] : buffer -> view<32x{per}xf16>
      %sv = buffer.view %src[%o0] : buffer -> view<[%t]x32x{per}xf32>
      %x = vector.load %sv[%tok, %lane, %c0] : view<[%t]x32x{per}xf32> -> vector<{per}xf32>
      %h = vector.fptrunc %x : vector<{per}xf32> to vector<{per}xf16>
      vector.store %h, %dv[%lane, %c0] : vector<{per}xf16>, view<32x{per}xf16>
    }}
  }}
  kernel.return
}}
"""


def select_all(ratio):
    """Short-context selection: every visible compressed entry (j < (pos + 1) / ratio), when at most 512 are visible.
    Returns -1 padding; tokens with more than 512 visible entries get flag[t] = 1 (long path needed)."""
    name = f"ds4_select_all_r{ratio}"
    args = [("info", "buffer"), ("sel", "buffer"), ("flag", "buffer"), ("t", "index")]
    return _head(name, args, wg=32) + f"""  %sv = buffer.view %sel[%o0] : buffer -> view<[%t]x512xi32>
  %fv = buffer.view %flag[%o0] : buffer -> view<[%t]xi32>
  %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
  %cr = index.constant {ratio} : index %c512 = index.constant 512 : index %im1 = scalar.constant -1 : i32
  %p1 = index.add %pos, %c1 : index %nvis = index.div %p1, %cr : index
  %over = index.cmp ugt, %nvis, %c512 : index
  %fl = scf.select %over, %i1, %i0 : i32
  %l0 = index.cmp eq, %lane, %c0 : index
  scf.if %l0 {{
    view.store %fl, %fv[%tok] : i32, view<[%t]xi32>
  }}
  scf.for %j = [%lane to %c512 step %c32] {{
    %vis = index.cmp ult, %j, %nvis : index
    %j32 = index.cast %j : index to i32
    %v = scf.select %vis, %j32, %im1 : i32
    view.store %v, %sv[%tok, %j] : i32, view<[%t]x512xi32>
  }}
  kernel.return
}}
"""


def idx_select(ratio):
    """Per token: visible n = (pos + 1) / ratio. n <= 512: all. Else scores s_j = sum_h relu(q_h . k_j) w_h (keys f16 x 128
    from plane `plane` + byteoff at position j * ratio + ratio - 1) into scratch [t][nmax], then the exact top-512 by an
    8-bit radix select over order-preserving score keys (ties: lowest j first), written ascending; -1 padding."""
    name = f"ds4_idx_select_r{ratio}"
    args = [("qi", "buffer"), ("wts", "buffer"), ("info", "buffer"), ("origins", "buffer"), ("arena", "buffer"), ("sel", "buffer"),
            ("scr", "buffer"), ("t", "index"), ("plane", "index"), ("byteoff", "index"), ("blocks", "index"), ("pool", "index"),
            ("nmax", "index")]
    return _head(name, args) + f"""  %sv = buffer.view %sel[%o0] : buffer -> view<[%t]x512xi32>
  %cr = index.constant {ratio} : index %c512 = index.constant 512 : index %c256 = index.constant 256 : index
  %im1 = scalar.constant -1 : i32
  %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
  %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
  %p1 = index.add %pos, %c1 : index %nv_r = index.div %p1, %cr : index
  %nv = index.min %nv_r, %nmax : index
  %few = index.cmp ule, %nv, %c512 : index
  %ol = index.constant {32 * 128 * 4 + 32 * 4 + 256 * 4 + 64} : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %ql = buffer.view %lds[%o0] : buffer -> view<32x128xf32>
  %oq = index.constant {32 * 128 * 4} : offset %wl = buffer.view %lds[%oq] : buffer -> view<32xf32>
  %oh = index.constant {32 * 128 * 4 + 32 * 4} : offset %hist = buffer.view %lds[%oh] : buffer -> view<256xi32>
  %os = index.constant {32 * 128 * 4 + 32 * 4 + 256 * 4} : offset %shv = buffer.view %lds[%os] : buffer -> view<16xi32>
  scf.if %few {{
    scf.for %j = [%li to %c512 step %c256] {{
      %vis = index.cmp ult, %j, %nv : index
      %j32 = index.cast %j : index to i32
      %v = scf.select %vis, %j32, %im1 : i32
      view.store %v, %sv[%tok, %j] : i32, view<[%t]x512xi32>
    }}
  }} else {{
    %qv = buffer.view %qi[%o0] : buffer -> view<[%t]x32x128xf32>
    %c4096 = index.constant 4096 : index %c128 = index.constant 128 : index
    scf.for %e = [%li to %c4096 step %c256] {{
      %hh = index.div %e, %c128 : index %dd = index.rem %e, %c128 : index
      %qe = view.load %qv[%tok, %hh, %dd] : view<[%t]x32x128xf32> -> f32
      view.store %qe, %ql[%hh, %dd] : f32, view<32x128xf32>
    }}
    %c32b = index.constant 32 : index
    %wv = buffer.view %wts[%o0] : buffer -> view<[%t]x32xf32>
    %inw = index.cmp ult, %li, %c32b : index
    scf.if %inw {{
      %wq = view.load %wv[%tok, %li] : view<[%t]x32xf32> -> f32
      view.store %wq, %wl[%li] : f32, view<32xf32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %scv = buffer.view %scr[%o0] : buffer -> view<[%t]x[%nmax]xi32>
    %bo_b = index.assume %byteoff [range(%byteoff, 0, 1023)] : index
    %bo = index.cast %bo_b : index to offset
    %crm1 = index.constant {ratio - 1} : index
    // scores as order-preserving u32 keys (larger score -> larger key)
    scf.for %j = [%li to %nv step %c256] {{
      %jb = index.assume %j [range(%j, 0, 1048575), lt(%j, %nmax)] : index
      %cp = index.madd %jb, %cr, %crm1 : index
      %ko = func.call @ds4_kv_offset(%origins, %row, %cp, %blocks, %plane, %pool) : (buffer, index, index, index, index, index) -> (offset)
      %ko2 = index.add %ko, %bo : offset
      %kv = buffer.view %arena[%ko2] : buffer -> view<8x16xf16>
      %sc = scf.for %h = [%c0 to %c32b step %c1](%acc = %zf : f32) -> (f32) {{
        %dot = scf.for %kc = [%c0 to %c8 step %c1](%da = %zf : f32) -> (f32) {{
          %k16 = vector.load %kv[%kc, %c0] : view<8x16xf16> -> vector<16xf16>
          %kf = vector.extf %k16 : vector<16xf16> to vector<16xf32>
          %qo = index.mul %kc, %c16 : index
          %qq = vector.load %ql[%h, %qo] : view<32x128xf32> -> vector<16xf32>
          %pr = vector.mulf %kf, %qq : vector<16xf32>
          %ps = vector.reduce<addf> %pr, %da : vector<16xf32>, f32
          scf.yield %ps : f32
        }}
        %rl = scalar.maxnumf %dot, %zf : f32
        %wh = view.load %wl[%h] : view<32xf32> -> f32
        %na = scalar.fmaf %rl, %wh, %acc : f32
        scf.yield %na : f32
      }}
      %bits = scalar.bitcast %sc : f32 to i32
      %negb = scalar.cmpi slt, %bits, %i0 : i32
      %flipn = scalar.xori %bits, %im1 : i32
      %sgn = scalar.constant -2147483648 : i32
      %flipp = scalar.xori %bits, %sgn : i32
      %key = scf.select %negb, %flipn, %flipp : i32
      view.store %key, %scv[%tok, %jb] : i32, view<[%t]x[%nmax]xi32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    // radix select: find the 512th largest key, 8 bits at a time (prefix, need)
    %i255 = scalar.constant 255 : i32 %i24 = scalar.constant 24 : i32
    %need0 = scalar.constant 512 : i32
    %pref_f, %need_f = scf.for %pass = [%c0 to %c4 step %c1](%pref = %i0, %need = %need0 : i32, i32) -> (i32, i32) {{
      scf.for %b = [%li to %c256 step %c256] {{
        view.store %i0, %hist[%b] : i32, view<256xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %p32 = index.cast %pass : index to i32
      %sh8 = scalar.muli %p32, %i8 : i32 %shift = scalar.subi %i24, %sh8 : i32
      %hs = scalar.addi %shift, %i8 : i32
      scf.for %j = [%li to %nv step %c256] {{
        %jb = index.assume %j [range(%j, 0, 1048575), lt(%j, %nmax)] : index
        %k = view.load %scv[%tok, %jb] : view<[%t]x[%nmax]xi32> -> i32
        %hi_bits = scalar.shrui %k, %hs : i32
        %pref_bits = scalar.shrui %pref, %hs : i32
        %top0 = index.cmp eq, %pass, %c0 : index
        %match_r = scalar.cmpi eq, %hi_bits, %pref_bits : i32
        %match = scalar.ori %match_r, %top0 : i1
        scf.if %match {{
          %dig0 = scalar.shrui %k, %shift : i32 %dig = scalar.andi %dig0, %i255 : i32
          %di = index.cast %dig : i32 to index %dib = index.assume %di [range(%di, 0, 255)] : index
          %old = view.atomic.rmw<addi> %i1, %hist[%dib] {{ordering = relaxed, scope = workgroup}} : i32, view<256xi32> -> i32
        }}
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %first = index.cmp eq, %li, %c0 : index
      scf.if %first {{
        %c255 = index.constant 255 : index
        %db, %nn, %fnd = scf.for %bi = [%c0 to %c256 step %c1](%d = %i0, %nd = %need, %done = %i0 : i32, i32, i32) -> (i32, i32, i32) {{
          %bix = index.sub %c255, %bi : index
          %cnt = view.load %hist[%bix] : view<256xi32> -> i32
          %isd = scalar.cmpi ne, %done, %i0 : i32
          %fits = scalar.cmpi sge, %cnt, %nd : i32
          %takeb = scalar.xori %isd, %i1x : i1
          %hit = scalar.andi %fits, %takeb : i1
          %bix32 = index.cast %bix : index to i32
          %nd2 = scalar.subi %nd, %cnt : i32
          %ndn0 = scf.select %takeb, %nd2, %nd : i32
          %ndn = scf.select %hit, %nd, %ndn0 : i32
          %dn = scf.select %hit, %bix32, %d : i32
          %don = scf.select %hit, %i1, %done : i32
          scf.yield %dn, %ndn, %don : i32, i32, i32
        }}
        %ds = scalar.shli %db, %shift : i32 %np = scalar.ori %pref, %ds : i32
        view.store %np, %shv[%c0] : i32, view<16xi32>
        view.store %nn, %shv[%c1] : i32, view<16xi32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      %np2 = view.load %shv[%c0] : view<16xi32> -> i32 %nn2 = view.load %shv[%c1] : view<16xi32> -> i32
      scf.yield %np2, %nn2 : i32, i32
    }}
    // emit ascending: keys > threshold, plus the first need_f keys == threshold (lowest j first); one lane, in order
    %first2 = index.cmp eq, %li, %c0 : index
    scf.if %first2 {{
      %cntf, %eqf = scf.for %j = [%c0 to %nv step %c1](%cnt = %c0, %eqs = %i0 : index, i32) -> (index, i32) {{
        %jb = index.assume %j [range(%j, 0, 1048575), lt(%j, %nmax)] : index
        %k = view.load %scv[%tok, %jb] : view<[%t]x[%nmax]xi32> -> i32
        %gt = scalar.cmpi ugt, %k, %pref_f : i32
        %eq = scalar.cmpi eq, %k, %pref_f : i32
        %room = scalar.cmpi slt, %eqs, %need_f : i32
        %eqok = scalar.andi %eq, %room : i1
        %take = scalar.ori %gt, %eqok : i1
        %cntb = index.assume %cnt [range(%cnt, 0, 511)] : index
        scf.if %take {{
          %j32 = index.cast %j : index to i32
          view.store %j32, %sv[%tok, %cntb] : i32, view<[%t]x512xi32>
        }}
        %c1n = index.add %cnt, %c1 : index
        %cnt2 = scf.select %take, %c1n, %cnt : index
        %e1 = scalar.addi %eqs, %i1 : i32
        %eqs2 = scf.select %eqok, %e1, %eqs : i32
        scf.yield %cnt2, %eqs2 : index, i32
      }}
    }}
  }}
  kernel.return
}}
""".replace("%takeb = scalar.xori %isd, %i1x : i1", "%tru = index.cmp eq, %c0, %c0 : index %takeb = scalar.xori %isd, %tru : i1")


def offsets():
    """The inline address (and, packed, codec) functions every kernel module here relies on."""
    return KV_OFFSET + (kv.CODECS if PACKED else "")


def library():
    return TGT + offsets() + rope(NH, HD, "yarn") + rope(NH, HD, "plain") + rope(NH, HD, "yarn", True) + \
        rope(NH, HD, "plain", True) + rope(1, HD, "yarn") + rope(1, HD, "plain") + attn(0) + attn(1) + attn(2) + ring_store() + pend_store() + \
        rope(1, HD, "yarn", poff=1) + rope(1, 128, "yarn") + rope(1, 128, "yarn", poff=1) + rope(32, 128, "yarn") + comp(1) + comp(2) + \
        (kv_fp8() + comp_store(1) + comp_store(2) + key_store(1) + key_store(2) if PACKED else
         plane_store(512, 1) + plane_store(512, 2) + plane_store(128, 1) + plane_store(128, 2)) + select_all(1) + select_all(2) + \
        rmsnorm(1280) + rmsnorm(512) + rmsnorm(128) + wproj() + ("" if PACKED else idx_select(1) + idx_select(2))
