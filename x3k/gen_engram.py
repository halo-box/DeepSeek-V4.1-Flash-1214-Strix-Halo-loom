"""DeepSeek-V4.1 Engram kernels (layers 1, 14). Hash constants baked from ds4/engram_hash.py (verified against the
reference table sizes).

Staging (in the residual allocation, from byte 0): per token ROW bytes = per layer li: 24 FP8 rows x 256 B, then 24 E8M0
scale rows x 8 B. History in the row slot at HISTOFF: i32 x 4 = compressed ids of positions s-1, s-2, s-3 before the
row's next span, and a valid flag.

  ds4_engram_req(t)(residual, meta, origins, arena, tokens, req0, req1, tmap, t, ipad, histoff)   request stage (own program), one record list a layer
  ds4_engram_ahead(t)(meta, origins, arena, tokens, req0, req1, tmap, t, ipad, histoff)     the same rows as 8-byte reads into AHEAD_ROW bytes a token: page cache only
  ds4_engram_hist(spans)(meta, tokens, tmap, origins, arena, spans, histoff)                target stage, after fork copy
  ds4_engram_emb(t)(residual, emb f32 [t][6144], t, li)                                     dequant staged rows of layer li
  ds4_engram_gate(t)(x [t][4][5120], kv f32 [t][25600], qw bf16 [4][5120], kw bf16 [4][5120], t)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ds4"))

NCOL = 24
WROW, SROW = 256, 8
LROW = NCOL * (WROW + SROW)          # 6336
ROW = 2 * LROW                        # 12672
NREC = NCOL * 2                       # 48 records per token and layer
AHEAD_ROW = 2 * NREC * SROW           # 768
H, HC, D = 5120, 4, 256
TGT = "amdgpu.target<gfx11-generic> @x3_w32 {subgroup_size = 32}\n"


def constants():
    import engram_hash as eh
    cfg = json.loads((ROOT / "ref/ds-inference/config.json").read_text())
    primes = eh.layout_primes(cfg)
    flat = primes.reshape(2, -1)
    offsets = np.concatenate([np.zeros((2, 1), np.int64), np.cumsum(flat, 1)[:, :-1]], 1)
    mult = eh.multipliers(cfg["engram_layer_ids"], cfg["engram_max_ngram_size"], cfg["engram_compressed_vocab_size"])
    return primes, offsets, mult


def tmap(tokenizer_path):
    import engram_hash as eh
    cfg = json.loads((ROOT / "ref/ds-inference/config.json").read_text())
    lookup, vocab = eh.compressed_token_map(tokenizer_path)
    assert vocab == cfg["engram_compressed_vocab_size"]
    return lookup.astype(np.int32), int(lookup[cfg["engram_pad_id"]])


SPAN_SCAN = """  %hdr = buffer.view %meta[%o0] : buffer -> view<4xi32>
  %cnt32 = view.load %hdr[%c0] : view<4xi32> -> i32
  %cnt_c = scalar.maxsi %cnt32, %i0 : i32
  %cnt_r = index.cast %cnt_c : i32 to index %cnt = index.min %cnt_r, %c8191 : index
  %o16 = index.constant 16 : offset
  %pk = buffer.view %meta[%o16] : buffer -> view<8192x9xi32>
  %tok32 = index.cast %tok : index to i32
  // the span holding this token slot: first <= tok < first + len
  %sp_f, %fnd = scf.for %s = [%c0 to %cnt step %c1](%acc = %c0, %got = %i0 : index, i32) -> (index, i32) {
    %ln = view.load %pk[%s, %c0] : view<8192x9xi32> -> i32
    %fi = view.load %pk[%s, %c4] : view<8192x9xi32> -> i32
    %en = scalar.addi %fi, %ln : i32
    %a1 = scalar.cmpi sge, %tok32, %fi : i32 %a2 = scalar.cmpi slt, %tok32, %en : i32
    %in = scalar.andi %a1, %a2 : i1
    %nacc = scf.select %in, %s, %acc : index
    %ng = scf.select %in, %i1, %got : i32
    scf.yield %nacc, %ng : index, i32
  }
  %spn = index.assume %sp_f [range(%sp_f, 0, 8191)] : index
  %live = scalar.cmpi ne, %fnd, %i0 : i32
  %st32 = view.load %pk[%spn, %c1] : view<8192x9xi32> -> i32
  %fi32 = view.load %pk[%spn, %c4] : view<8192x9xi32> -> i32
  %rw32 = view.load %pk[%spn, %c3] : view<8192x9xi32> -> i32
"""


def _slot(which):
    """%hbase (offset) = row slot base: reader slot when the span starts at the row's fork position (> 0), else writer;
    `which` = 'read' picks that rule, 'write' always the writer."""
    s = """    %rwc = scalar.maxsi %rw32, %i0 : i32
    %row_r = index.cast %rwc : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
    %stride = index.constant 40 : offset
    %ro = index.scale %row, %stride : index, offset -> offset
    %rec = buffer.view %origins[%ro] : buffer -> view<5xi64>
    %rd64 = view.load %rec[%c0] : view<5xi64> -> i64 %wr64 = view.load %rec[%c1] : view<5xi64> -> i64
    %fk64 = view.load %rec[%c3] : view<5xi64> -> i64
    %st64 = scalar.extsi %st32 : i32 to i64 %z64b = scalar.constant 0 : i64
    %atf = scalar.cmpi eq, %st64, %fk64 : i64 %posf = scalar.cmpi sgt, %st64, %z64b : i64 %usefork = scalar.andi %atf, %posf : i1
"""
    if which == "read":
        s += "    %sb64 = scf.select %usefork, %rd64, %wr64 : i64\n"
    else:
        s += "    %sb64 = scalar.addi %wr64, %z64b : i64\n"
    s += """    %sbb = scalar.assume %sb64 [range(%sb64, 0, 9223372036854775807)] : i64
    %sbo = index.cast %sbb : i64 to offset
    %hob = index.assume %histoff [range(%histoff, 0, 1073741823)] : index
    %hoo = index.cast %hob : index to offset
    %hbase = index.add %sbo, %hoo : offset
    %histv = buffer.view %arena[%hbase] : buffer -> view<4xi32>
"""
    return s


def _cid(k, ind="    ", vl=False):
    """%c{k} (i64): compressed id of position pos - k; from this epoch's tokens, else the slot history, else pad. vl (after _cid(k - 1)): an
    image row (id < 0) and every position before it count as pad, and a history that holds pads from there on says the same later."""
    image = f"\n  %image{k} = scalar.cmpi slt, %id{k}, %i0 : i32 %im1_{k} = scalar.constant -1 : i32 %mt{k} = scf.select %image{k}, %im1_{k}, %m{k} : i32" if vl else ""
    past = f"\n%here{k} = scalar.cmpi slt, %cf{k}, %i0 : i32 %dead{k} = scalar.ori %here{k}, {f'%dead{k - 1}' if k else f'%here{k}'} : i1 %cl{k} = scf.select %dead{k}, %ipad, %cf{k} : i32" if vl else ""
    body = f"""%pk{k}_ok = index.cmp uge, %pos, %ck{k} : index
%pk{k}_s = index.sub %pos, %ck{k} : index %pk{k} = scf.select %pk{k}_ok, %pk{k}_s, %c0 : index
%inch{k}a = index.cmp uge, %pk{k}, %s0 : index %inch{k} = scalar.andi %inch{k}a, %pk{k}_ok : i1
%cv{k} = scf.if %inch{k} -> (i32) {{
  %dk{k} = index.sub %pk{k}, %s0 : index %tk{k}_r = index.add %f0, %dk{k} : index
  %tl{k} = index.sub %t, %c1 : index %tkm{k} = index.max %tk{k}_r, %c0 : index %tkc{k} = index.min %tkm{k}, %tl{k} : index
  %tk{k} = index.assume %tkc{k} [range(%tkc{k}, 0, 8191), lt(%tkc{k}, %t)] : index
  %id{k} = view.load %tv[%tk{k}] : view<[%t]xi32> -> i32
  %idc{k} = scalar.maxsi %id{k}, %i0 : i32
  %idr{k} = index.cast %idc{k} : i32 to index %idb{k} = index.assume %idr{k} [range(%idr{k}, 0, 129279)] : index
  %m{k} = view.load %mv[%idb{k}] : view<129280xi32> -> i32{image}
  scf.yield %m{"t" if vl else ""}{k} : i32
}} else {{
  %hd{k} = index.sub %s0, %pk{k} : index %hdm{k} = index.sub %hd{k}, %c1 : index %hiu{k} = index.min %hdm{k}, %c2 : index %hi{k}m = index.max %hiu{k}, %c0 : index %hi{k} = index.assume %hi{k}m [range(%hi{k}m, 0, 2)] : index
  %hv{k} = view.load %histv[%hi{k}] : view<4xi32> -> i32
  %hval{k} = view.load %histv[%c3] : view<4xi32> -> i32
  %hok{k}a = scalar.cmpi ne, %hval{k}, %i0 : i32 %hok{k} = scalar.andi %hok{k}a, %pk{k}_ok : i1
  %hs{k} = scf.select %hok{k}, %hv{k}, %ipad : i32
  scf.yield %hs{k} : i32
}}
%cf{k} = scf.select %pk{k}_ok, %cv{k}, %ipad : i32{past}
%cid{k} = scalar.extsi {f"%cl{k}" if vl else f"%cf{k}"} : i32 to i64"""
    return "".join(ind + ln + "\n" for ln in body.split("\n"))


def req(ahead=False, vl=False):
    """vl: image rows (id < 0) read nothing. `ahead`: @ds4_engram_ahead. Same file rows, but 8 bytes of each, side by side: the read only brings the page into the cache. The weight
    records keep the offset row * 256; the caller's file window is shifted so that the 8 bytes straddle the page boundary a row can hold."""
    name, row = ("ds4_engram_ahead", AHEAD_ROW) if ahead else ("ds4_engram_req", ROW)
    place = (lambda li, r: (li * NREC + r) * SROW) if ahead else (lambda li, r: li * LROW + (NCOL * WROW + r // 2 * SROW if r % 2 else r // 2 * WROW))
    primes, offsets, mult = constants()
    consts = []
    for li in range(2):
        consts.append(" ".join(f"%mu{li}_{k} = scalar.constant {int(mult[li][k])} : i64" for k in range(4)))
        for n in range(3):
            for h in range(8):
                col = n * 8 + h
                consts.append(f"%pm{li}_{col} = scalar.constant {int(primes[li][n][h])} : i64 %of{li}_{col} = scalar.constant {int(offsets[li][col])} : i64")
        for col in range(NCOL):
            consts.append(f"%cw{li}_{col} = scalar.constant {place(li, 2 * col)} : i64 %cs{li}_{col} = scalar.constant {place(li, 2 * col + 1)} : i64")
    consts.append(" ".join(f"%cr{i} = index.constant {i} : index" for i in range(NREC)))
    consts.append(" ".join(f"%bind{b} = scalar.constant {b << 48} : i64" for b in range(4)))
    hashes = []
    for li in range(2):
        hashes.append(f"%pr{li}_0 = scalar.muli %cid0, %mu{li}_0 : i64")
        prev = f"%pr{li}_0"
        for n in range(1, 4):
            hashes.append(f"%pr{li}_{n} = scalar.muli %cid{n}, %mu{li}_{n} : i64 %roll{li}_{n} = scalar.xori {prev}, %pr{li}_{n} : i64")
            prev = f"%roll{li}_{n}"
            for h in range(8):
                col = (n - 1) * 8 + h
                hashes.append(f"%rm{li}_{col} = scalar.remui {prev}, %pm{li}_{col} : i64 %rid{li}_{col} = scalar.addi %rm{li}_{col}, %of{li}_{col} : i64")
    recs = []
    for li in range(2):
        for col in range(NCOL):
            r = li * NCOL + col
            recs.append(f"""%fw{r} = scalar.muli %rid{li}_{col}, %c256l : i64 %fs{r} = scalar.muli %rid{li}_{col}, %c8l : i64
%fwb{r} = scalar.ori %fw{r}, %bind{2 * li} : i64 %fsb{r} = scalar.ori %fs{r}, %bind{2 * li + 1} : i64
%bw{r} = scalar.addi %sbase, %cw{li}_{col} : i64 %bs{r} = scalar.addi %sbase, %cs{li}_{col} : i64
%rw{r} = index.madd %tok, %cnr, %cr{2 * col} : index %rs{r} = index.madd %tok, %cnr, %cr{2 * col + 1} : index
view.store %fwb{r}, %rv{li}[%rw{r}, %c0] : i64, view<[%nrec]x8xi64>
view.store %bw{r}, %rv{li}[%rw{r}, %c1] : i64, view<[%nrec]x8xi64>
view.store {"%c8l" if ahead else "%c256l"}, %rv{li}[%rw{r}, %c2] : i64, view<[%nrec]x8xi64>
view.store %fsb{r}, %rv{li}[%rs{r}, %c0] : i64, view<[%nrec]x8xi64>
view.store %bs{r}, %rv{li}[%rs{r}, %c1] : i64, view<[%nrec]x8xi64>
view.store %c8l, %rv{li}[%rs{r}, %c2] : i64, view<[%nrec]x8xi64>""")
    ind = "      "
    body = "".join(ind + ln + "\n" for ln in "\n".join(hashes + recs).split("\n"))
    zero_recs = "".join(f"{ind}%zr{r} = index.madd %tok, %cnr, %cr{r} : index\n" + "".join(f"{ind}view.store %z64, %rv{li}[%zr{r}, %c2] : i64, view<[%nrec]x8xi64>\n" for li in range(2))
                        for r in range(NREC))
    return f"""
kernel.def target(@x3_w32) export("{name}") @{name}(%t: index) {{
  %c1 = index.constant 1 : index %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch({"" if ahead else "%residual_arg: buffer, "}%meta_arg: buffer, %origins_arg: buffer, %arena_arg: buffer, %tokens_arg: buffer, %req0_arg: buffer, %req1_arg: buffer, %tmap_arg: buffer, %t_arg: index, %ipad_arg: index, %histoff_arg: index) {{
  {"" if ahead else "%residual, "}%meta, %origins, %arena, %tokens, %req0, %req1, %tmap = buffer.assume.noalias {"" if ahead else "%residual_arg, "}%meta_arg, %origins_arg, %arena_arg, %tokens_arg, %req0_arg, %req1_arg, %tmap_arg : {"" if ahead else "buffer, "}buffer, buffer, buffer, buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %ipadx = index.assume %ipad_arg [range(%ipad_arg, 0, 129279)] : index %ipad = index.cast %ipadx : index to i32
  %histoff = index.assume %histoff_arg [range(%histoff_arg, 0, 1073741823)] : index
  %c0 = index.constant 0 : index %c2 = index.constant 2 : index %c3 = index.constant 3 : index %c4 = index.constant 4 : index
  %cnr = index.constant {NREC} : index %c8191 = index.constant 8191 : index %c1 = index.constant 1 : index
  %ck0 = index.constant 0 : index %ck1 = index.constant 1 : index %ck2 = index.constant 2 : index %ck3 = index.constant 3 : index
  %o0 = index.constant 0 : offset %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32 %z64 = scalar.constant 0 : i64
  %c256l = scalar.constant 256 : i64 %c8l = scalar.constant 8 : i64 %crow = scalar.constant {row} : i64
{"".join("  " + c + chr(10) for c in consts)}  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %lead = index.cmp eq, %lane, %c0 : index
  %nrec = index.mul %t, %cnr : index
  %o64 = index.constant 64 : offset
  %rv0 = buffer.view %req0[%o64] : buffer -> view<[%nrec]x8xi64> %rv1 = buffer.view %req1[%o64] : buffer -> view<[%nrec]x8xi64>
  %tv = buffer.view %tokens[%o0] : buffer -> view<[%t]xi32>
  %mv = buffer.view %tmap[%o0] : buffer -> view<129280xi32>
  scf.if %lead {{
    %first = index.cmp eq, %tok, %c0 : index
    scf.if %first {{
      %cv0 = buffer.view %req0[%o0] : buffer -> view<1xi64> %cv1 = buffer.view %req1[%o0] : buffer -> view<1xi64>
      %n64 = index.cast %nrec : index to i64
      view.store %n64, %cv0[%c0] : i64, view<1xi64>
      view.store %n64, %cv1[%c0] : i64, view<1xi64>
    }}
{"".join("    " + ln + chr(10) for ln in SPAN_SCAN.strip(chr(10)).split(chr(10)))}{"    %own = view.load %tv[%tok] : view<[%t]xi32> -> i32 %text = scalar.cmpi sge, %own, %i0 : i32 %reads = scalar.andi %live, %text : i1" + chr(10) if vl else ""}    scf.if {"%reads" if vl else "%live"} {{
{_slot("read")}      %s0_r = index.cast %st32 : i32 to index %s0 = index.assume %s0_r [range(%s0_r, 0, 1048575)] : index
      %f0_r = index.cast %fi32 : i32 to index %f0 = index.assume %f0_r [range(%f0_r, 0, 8191)] : index
      %dt = index.sub %tok, %f0 : index %pos = index.add %s0, %dt : index
{"".join(_cid(k, "      ", vl) for k in range(4))}      %tok64 = index.cast %tok : index to i64 %sbase = scalar.muli %tok64, %crow : i64
{body}    }} else {{
{zero_recs}    }}
  }}
  kernel.return
}}
"""


def hist(vl=False):
    """One wave per span: the compressed ids of the span's last 3 positions (falling back to the old history for positions
    before the span) into the writer slot's history; runs after the fork copy and the request stage. Speculative spans
    (flags bit 4) are skipped: a drafted verify program re-runs this kernel on its %replay packet (accepted lengths)."""
    return f"""
kernel.def target(@x3_w32) export("ds4_engram_hist") @ds4_engram_hist(%spans: index) {{
  %c1 = index.constant 1 : index %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%spans, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
}} launch(%meta_arg: buffer, %tokens_arg: buffer, %tmap_arg: buffer, %origins_arg: buffer, %arena_arg: buffer, %spans_arg: index, %t_arg: index, %ipad_arg: index, %histoff_arg: index) {{
  %meta, %tokens, %tmap, %origins, %arena = buffer.assume.noalias %meta_arg, %tokens_arg, %tmap_arg, %origins_arg, %arena_arg : buffer, buffer, buffer, buffer, buffer
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %ipadx = index.assume %ipad_arg [range(%ipad_arg, 0, 129279)] : index %ipad = index.cast %ipadx : index to i32
  %histoff = index.assume %histoff_arg [range(%histoff_arg, 0, 1073741823)] : index
  %c0 = index.constant 0 : index %c2 = index.constant 2 : index %c3 = index.constant 3 : index %c4 = index.constant 4 : index %c1 = index.constant 1 : index
  %ck0 = index.constant 0 : index %ck1 = index.constant 1 : index %ck2 = index.constant 2 : index %ck3 = index.constant 3 : index
  %o0 = index.constant 0 : offset %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32
  %sp_r = kernel.workgroup.id<x> : index %spn = index.assume %sp_r [lt(%sp_r, %spans)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %lead = index.cmp eq, %lane, %c0 : index
  %tv = buffer.view %tokens[%o0] : buffer -> view<[%t]xi32>
  %mv = buffer.view %tmap[%o0] : buffer -> view<129280xi32>
  %hdr = buffer.view %meta[%o0] : buffer -> view<4xi32>
  %cnt32 = view.load %hdr[%c0] : view<4xi32> -> i32
  %sp32 = index.cast %spn : index to i32
  %inr = scalar.cmpi slt, %sp32, %cnt32 : i32
  %o16 = index.constant 16 : offset
  %pk = buffer.view %meta[%o16] : buffer -> view<[%spans]x9xi32>
  %ln32 = view.load %pk[%spn, %c0] : view<[%spans]x9xi32> -> i32
  %st32 = view.load %pk[%spn, %c1] : view<[%spans]x9xi32> -> i32
  %rw32 = view.load %pk[%spn, %c3] : view<[%spans]x9xi32> -> i32
  %fi32 = view.load %pk[%spn, %c4] : view<[%spans]x9xi32> -> i32
  %c6 = index.constant 6 : index %i4 = scalar.constant 4 : i32
  %fl32 = view.load %pk[%spn, %c6] : view<[%spans]x9xi32> -> i32
  %spb = scalar.andi %fl32, %i4 : i32 %nspec = scalar.cmpi eq, %spb, %i0 : i32
  %lv = scalar.cmpi sgt, %ln32, %i0 : i32 %okr = scalar.cmpi sge, %rw32, %i0 : i32
  %ok0 = scalar.andi %inr, %lv : i1 %ok1 = scalar.andi %ok0, %okr : i1 %ok = scalar.andi %ok1, %nspec : i1
  %go = scalar.andi %ok, %lead : i1
  scf.if %go {{
{_slot("write")}    %s0_r = index.cast %st32 : i32 to index %s0 = index.assume %s0_r [range(%s0_r, 0, 1048575)] : index
    %f0_r = index.cast %fi32 : i32 to index %f0 = index.assume %f0_r [range(%f0_r, 0, 8191)] : index
    %ln_r = index.cast %ln32 : i32 to index
    %end = index.add %s0, %ln_r : index %pos = index.sub %end, %c1 : index
{"".join(_cid(k, "    ", vl) for k in range(3))}    %n0 = scalar.trunci %cid0 : i64 to i32 %n1 = scalar.trunci %cid1 : i64 to i32 %n2 = scalar.trunci %cid2 : i64 to i32
    view.store %n0, %histv[%c0] : i32, view<4xi32>
    view.store %n1, %histv[%c1] : i32, view<4xi32>
    view.store %n2, %histv[%c2] : i32, view<4xi32>
    view.store %i1, %histv[%c3] : i32, view<4xi32>
  }}
  kernel.return
}}
"""


def emb():
    """One workgroup (256 lanes) per token: 24 rows x 256 FP8 E4M3 (FN) values x E8M0 block-32 scales -> bf16-rounded f32."""
    return f"""
kernel.def target(@x3_w32) export("ds4_engram_emb") @ds4_engram_emb(%t: index) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%residual_arg: buffer, %emb_arg: buffer, %t_arg: index, %li_arg: index) {{
  %residual, %emb = buffer.assume.noalias %residual_arg, %emb_arg : buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %li = index.assume %li_arg [range(%li_arg, 0, 1)] : index
  %c0 = index.constant 0 : index %c24 = index.constant 24 : index %c256x = index.constant 256 : index %c1 = index.constant 1 : index
  %o0 = index.constant 0 : offset
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %ln_r = kernel.workitem.id<x> : index %ln = index.assume %ln_r [range(%ln_r, 0, 255)] : index
  %rowb = index.constant {ROW} : index %lrow = index.constant {LROW} : index
  %b0 = index.mul %tok, %rowb : index %b1 = index.madd %li, %lrow, %b0 : index
  %bb = index.assume %b1 [range(%b1, 0, 268435455)] : index
  %bo = index.cast %bb : index to offset
  %wv = buffer.view %residual[%bo] : buffer -> view<24x256xi8>
  %so = index.constant {NCOL * WROW} : offset %sbo = index.add %bo, %so : offset
  %sv = buffer.view %residual[%sbo] : buffer -> view<24x8xi8>
  %ev = buffer.view %emb[%o0] : buffer -> view<[%t]x24x256xf32>
  %c32 = index.constant 32 : index
  %blk = index.div %ln, %c32 : index
  %i255 = scalar.constant 255 : i32 %i7 = scalar.constant 7 : i32 %i15 = scalar.constant 15 : i32 %i0 = scalar.constant 0 : i32
  %i23 = scalar.constant 23 : i32 %i20 = scalar.constant 20 : i32 %i3 = scalar.constant 3 : i32 %i31 = scalar.constant 31 : i32
  %i120 = scalar.constant 120 : i32 %i128 = scalar.constant 128 : i32
  %fsub = scalar.constant 0.001953125 : f32
  %rmask = scalar.constant -65536 : i32 %rbias = scalar.constant 32767 : i32 %i16 = scalar.constant 16 : i32 %i1 = scalar.constant 1 : i32
  scf.for %c = [%c0 to %c24 step %c1] {{
    %b8 = view.load %wv[%c, %ln] : view<24x256xi8> -> i8
    %b = scalar.extui %b8 : i8 to i32
    %sgn = scalar.shrui %b, %i7 : i32 %ex = scalar.shrui %b, %i3 : i32 %e = scalar.andi %ex, %i15 : i32 %mt = scalar.andi %b, %i7 : i32
    %isn = scalar.cmpi eq, %e, %i0 : i32
    %eb = scalar.addi %e, %i120 : i32 %ebs = scalar.shli %eb, %i23 : i32 %mts = scalar.shli %mt, %i20 : i32
    %sgs = scalar.shli %sgn, %i31 : i32
    %nb0 = scalar.ori %ebs, %mts : i32 %nb = scalar.ori %nb0, %sgs : i32
    %nf = scalar.bitcast %nb : i32 to f32
    %mf = scalar.uitofp %mt : i32 to f32 %sf0 = scalar.mulf %mf, %fsub : f32
    %neg = scalar.cmpi ne, %sgn, %i0 : i32 %sfn = scalar.negf %sf0 : f32 %sf = scf.select %neg, %sfn, %sf0 : f32
    %v = scf.select %isn, %sf, %nf : f32
    %s8 = view.load %sv[%c, %blk] : view<24x8xi8> -> i8
    %su = scalar.extui %s8 : i8 to i32 %sbits = scalar.shli %su, %i23 : i32 %scale = scalar.bitcast %sbits : i32 to f32
    %x = scalar.mulf %v, %scale : f32
    // round to bf16 (nearest even), as the reference casts the dequantized rows
    %xb = scalar.bitcast %x : f32 to i32
    %lsb0 = scalar.shrui %xb, %i16 : i32 %lsb = scalar.andi %lsb0, %i1 : i32
    %rb = scalar.addi %rbias, %lsb : i32 %xr = scalar.addi %xb, %rb : i32 %xm = scalar.andi %xr, %rmask : i32
    %y = scalar.bitcast %xm : i32 to f32
    view.store %y, %ev[%tok, %c, %ln] : f32, view<[%t]x24x256xf32>
  }}
  kernel.return
}}
"""


def gate():
    """x[t][s] += sigmoid(signed sqrt(dot)) * value; dot = sum_d x_s * (qw*kw)_s * key_s * rsqrt(ms(x_s)) * rsqrt(ms(key_s)) / sqrt(H).
    One workgroup per token, 256 lanes x 20 values; kv [t][4*H key | H value]."""
    per = H // 256
    return f"""
kernel.def target(@x3_w32) export("ds4_engram_gate") @ds4_engram_gate(%t: index) {{
  %c1 = index.constant 1 : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%x_arg: buffer, %kv_arg: buffer, %qw_arg: buffer, %kw_arg: buffer, %t_arg: index) {{
  %x, %kv, %qw, %kw = buffer.assume.noalias %x_arg, %kv_arg, %qw_arg, %kw_arg : buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c0 = index.constant 0 : index %c4 = index.constant 4 : index %o0 = index.constant 0 : offset %zf = scalar.constant 0.0 : f32
  %c8y = index.constant 8 : index %c1y = index.constant 1 : index
  %i1 = scalar.constant 1 : i32 %i2 = scalar.constant 2 : i32 %i4 = scalar.constant 4 : i32 %i8 = scalar.constant 8 : i32
  %i16 = scalar.constant 16 : i32 %i32w = scalar.constant 32 : i32
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %wave_r = kernel.subgroup.id : index %wave = index.assume %wave_r [range(%wave_r, 0, 7)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %xv = buffer.view %x[%o0] : buffer -> view<[%t]x4x256x{per}xf32>
  %kvv = buffer.view %kv[%o0] : buffer -> view<[%t]x5x256x{per}xf32>
  %qwv = buffer.view %qw[%o0] : buffer -> view<4x256x{per}xbf16>
  %kwv = buffer.view %kw[%o0] : buffer -> view<4x256x{per}xbf16>
  %ol = index.constant {8 * 12 * 4} : offset
  %lds = buffer.alloca<workgroup> align(16) %ol : buffer
  %lw = buffer.view %lds[%o0] : buffer -> view<8x12xf32>
  %c4v = index.constant 4 : index
  %val = vector.load %kvv[%tok, %c4v, %li, %c0] : view<[%t]x5x256x{per}xf32> -> vector<{per}xf32>
  %l0 = index.cmp eq, %lane, %c0 : index
""" + "".join(f"""  %cs{s} = index.constant {s} : index
  %xs{s} = vector.load %xv[%tok, %cs{s}, %li, %c0] : view<[%t]x4x256x{per}xf32> -> vector<{per}xf32>
  %ks{s} = vector.load %kvv[%tok, %cs{s}, %li, %c0] : view<[%t]x5x256x{per}xf32> -> vector<{per}xf32>
  %q{s}h = vector.load %qwv[%cs{s}, %li, %c0] : view<4x256x{per}xbf16> -> vector<{per}xbf16>
  %k{s}h = vector.load %kwv[%cs{s}, %li, %c0] : view<4x256x{per}xbf16> -> vector<{per}xbf16>
  %q{s}f = vector.extf %q{s}h : vector<{per}xbf16> to vector<{per}xf32> %k{s}f = vector.extf %k{s}h : vector<{per}xbf16> to vector<{per}xf32>
  %w{s} = vector.mulf %q{s}f, %k{s}f : vector<{per}xf32>
  %xw{s} = vector.mulf %xs{s}, %w{s} : vector<{per}xf32> %p{s} = vector.mulf %xw{s}, %ks{s} : vector<{per}xf32>
  %dp{s} = vector.reduce<addf> %p{s}, %zf : vector<{per}xf32>, f32
  %xx{s} = vector.mulf %xs{s}, %xs{s} : vector<{per}xf32> %dx{s} = vector.reduce<addf> %xx{s}, %zf : vector<{per}xf32>, f32
  %kk{s} = vector.mulf %ks{s}, %ks{s} : vector<{per}xf32> %dk{s} = vector.reduce<addf> %kk{s}, %zf : vector<{per}xf32>, f32
""" + "".join(f"""  %{n}{s}_q{m}, %{n}{s}__{m} = kernel.subgroup.shuffle<xor> {cur}, %i{m}, %i32w : f32, i32, i32
  %{n}{s}_s{m} = scalar.addf {cur}, %{n}{s}_q{m} : f32
""" for n in ("dp", "dx", "dk") for m, cur in zip((1, 2, 4, 8, 16), [f"%{n}{s}"] + [f"%{n}{s}_s{mm}" for mm in (1, 2, 4, 8)])) + f"""  %cq{s}a = index.constant {3 * s} : index %cq{s}b = index.constant {3 * s + 1} : index %cq{s}c = index.constant {3 * s + 2} : index
  scf.if %l0 {{
    view.store %dp{s}_s16, %lw[%wave, %cq{s}a] : f32, view<8x12xf32>
    view.store %dx{s}_s16, %lw[%wave, %cq{s}b] : f32, view<8x12xf32>
    view.store %dk{s}_s16, %lw[%wave, %cq{s}c] : f32, view<8x12xf32>
  }}
""" for s in range(HC)) + f"""  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  %cH = scalar.constant {float(H)!r} : f32 %eps = scalar.constant 1.0e-20 : f32 %isq = scalar.constant {H ** -0.5!r} : f32
  %cl = scalar.constant 1.0e-6 : f32
""" + "".join(f"""  %t{s}p, %t{s}x, %t{s}k = scf.for %wi = [%c0 to %c8y step %c1y](%ap = %zf, %ax = %zf, %ak = %zf : f32, f32, f32) -> (f32, f32, f32) {{
    %vp = view.load %lw[%wi, %cq{s}a] : view<8x12xf32> -> f32 %vx = view.load %lw[%wi, %cq{s}b] : view<8x12xf32> -> f32
    %vk = view.load %lw[%wi, %cq{s}c] : view<8x12xf32> -> f32
    %np = scalar.addf %ap, %vp : f32 %nx = scalar.addf %ax, %vx : f32 %nk = scalar.addf %ak, %vk : f32
    scf.yield %np, %nx, %nk : f32, f32, f32
  }}
  %mx{s} = scalar.divf %t{s}x, %cH : f32 %mx{s}e = scalar.addf %mx{s}, %eps : f32 %rx{s} = scalar.rsqrtf %mx{s}e : f32
  %mk{s} = scalar.divf %t{s}k, %cH : f32 %mk{s}e = scalar.addf %mk{s}, %eps : f32 %rk{s} = scalar.rsqrtf %mk{s}e : f32
  %r{s} = scalar.mulf %rx{s}, %rk{s} : f32 %d{s}a = scalar.mulf %t{s}p, %r{s} : f32 %d{s} = scalar.mulf %d{s}a, %isq : f32
  %ab{s} = scalar.absf %d{s} : f32 %abc{s} = scalar.maxnumf %ab{s}, %cl : f32 %sq{s} = scalar.sqrtf %abc{s} : f32
  %sg{s} = scalar.copysignf %sq{s}, %d{s} : f32 %g{s} = scalar.logisticf<afn> %sg{s} : f32
  %gv{s} = vector.splat %g{s} : vector<{per}xf32> %add{s} = vector.mulf %gv{s}, %val : vector<{per}xf32>
  %nx{s} = vector.addf %xs{s}, %add{s} : vector<{per}xf32>
  vector.store %nx{s}, %xv[%tok, %cs{s}, %li, %c0] : vector<{per}xf32>, view<[%t]x4x256x{per}xf32>
""" for s in range(HC)) + """  kernel.return
}
"""


def library(vl=False):
    return req(vl=vl) + hist(vl) + emb() + gate()
