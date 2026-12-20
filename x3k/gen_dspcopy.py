"""Copy drafting and the choice of a round's drafts for the DS4 drafter (kit/gen_ds4_draft.py).

Draft cache (allocation 9), per 16-position page: 16 x 4 B token ids, the row's history; with DS4_KV=f16 (gen_ds4kv.py) three planes of
16 x 1024 B latents before 16 x 4 B (plane 0: the history). Pages keep the server's copies, forks and prefix resumes valid. State:
  header  [0] MAGIC, [1 .. 5] kept, [6 .. 10] summed confidence per DSpark draft position (f32, decayed)
  row r   64 + 128 r: [0] MAGIC, [1] anchor position, [2] drafts verified, [3] 1 = copied, [4] band, [5 .. 9] confidences, [10] 1 = a
          round is open, [11] the position the next round starts at, [12 .. 15] kept and [16 .. 19] tried copies per band (f32, decayed)
  ds4_dsp_hist(t)      ids of the committed tokens -> history (accepted tokens only, so a rejected draft never enters it)
  ds4_dsp_scan(b, 8)   longest match (4 .. 63 tokens, ties to the newest) of a block's suffix in its row's whole history
  ds4_dsp_copy(b)      the tokens after the match; a match that reaches the anchor goes on with its own output
  ds4_dsp_gate()       0 when every block has a sure copy: the DSpark pass is skipped
  ds4_dsp_plan()       per block DSpark or copied drafts, depths chosen together (most expected tokens per ms by total rows), tokens
                       into the verifier's slots, then the packet's spans packed together so the step's live rows are a prefix
  ds4_dsp_learn()      after the verification: confidence correction per position, copy evidence per row and band
Sources: TensorFold draft/{lookup,joint,calib}.zig (bands, priors, decays, joint scan), loom-fun dspark/kernel/lookup.loom and
ds41_igpu_dspark_compact_target (paged history scan, packed target)."""
import os

from gen_ds4kv import PACKED

POS_BYTES, PLANES = (4, 1) if PACKED else (1028, 3)
PAGE = 16 * POS_BYTES
HIST_AT = 16 * (POS_BYTES - 4)
ROWS = 1024
ROW_BYTES = 128
STATE_AT = 1 << 24
STATE_BYTES = 64 + ROWS * ROW_BYTES
MAGIC = 0x44533431
SCAN_WGS, LANES, MAX_LEN = 8, 256, 63
MIN_LEN = int(os.environ.get("DSP_COPY_MIN", "4"))   # the shortest match that is copied; 64 turns copies off
MAX_DRAFTS, BLOCK, MAX_BLOCKS = 7, 5, 8
BANDS = ((0, 0.45), (8, 0.7), (16, 0.8), (32, 0.9))
COPY_DECAY, CAL_DECAY, PRIOR = 0.85, 0.97, 2.0
COMPACT_ROWS = 64
VOCAB = 129280


def offsets():
    return f"""
func.def inline @ds4_dsp_page(%origins: buffer, %row: index, %page_value: index, %blocks: index) -> (offset) {{
  %stride = index.constant 40 : offset %row_b = index.assume %row [range(%row, 0, {ROWS - 1})] : index
  %rec_at = index.scale %row_b, %stride : index, offset -> offset
  %rec = buffer.view %origins[%rec_at] : buffer -> view<5xi64> %map64 = view.load %rec[4] : view<5xi64> -> i64
  %map_b = scalar.assume %map64 [range(%map64, 0, 9223372036854775807)] : i64 %map_at = index.cast %map_b : i64 to offset
  %page = index.assume %page_value [range(%page_value, 0, 65535), lt(%page_value, %blocks)] : index
  %map = buffer.view %origins[%map_at] : buffer -> view<[%blocks]xi32> %phys32 = view.load %map[%page] : view<[%blocks]xi32> -> i32
  %phys_b = scalar.assume %phys32 [range(%phys32, 0, 134217727)] : i32 %phys = index.cast %phys_b : i32 to index
  %page_bytes = index.constant {PAGE} : offset %at = index.scale %phys, %page_bytes : index, offset -> offset
  func.return %at : offset
}}

func.def inline @ds4_dsp_offset(%origins: buffer, %row: index, %position: index, %blocks: index, %plane: index, %pool: index) -> (offset) {{
  %c16 = index.constant 16 : index %pos = index.assume %position [range(%position, 0, 1048575)] : index %pg = index.div %pos, %c16 : index %in = index.rem %pos, %c16 : index
  %base = func.call @ds4_dsp_page(%origins, %row, %pg, %blocks) : (buffer, index, index, index) -> (offset)
  %posb = index.constant {POS_BYTES} : offset %latb = index.constant 1024 : offset
  %slots = index.mul %plane, %pool : index %pat = index.scale %slots, %posb : index, offset -> offset
  %lat = index.scale %in, %latb : index, offset -> offset %a = index.add %base, %pat : offset %b = index.add %a, %lat : offset
  func.return %b : offset
}}

func.def inline @ds4_dsp_hist_at(%origins: buffer, %row: index, %position: index, %blocks: index) -> (offset) {{
  %c16 = index.constant 16 : index %pos = index.assume %position [range(%position, 0, 1048575)] : index %pg = index.div %pos, %c16 : index %in = index.rem %pos, %c16 : index
  %base = func.call @ds4_dsp_page(%origins, %row, %pg, %blocks) : (buffer, index, index, index) -> (offset)
  %hat = index.constant {HIST_AT} : offset %wb = index.constant 4 : offset
  %w = index.scale %in, %wb : index, offset -> offset %a = index.add %base, %hat : offset %b = index.add %a, %w : offset
  func.return %b : offset
}}

func.def inline @ds4_dsp_hist_load(%origins: buffer, %arena: buffer, %row: index, %position: index, %blocks: index) -> (i32) {{
  %at = func.call @ds4_dsp_hist_at(%origins, %row, %position, %blocks) : (buffer, index, index, index) -> (offset)
  %v = buffer.view %arena[%at] : buffer -> view<1xi32> %id = view.load %v[0] : view<1xi32> -> i32
  func.return %id : i32
}}
"""


def hist(image=None):
    """image: the id that stands for an image row (id < 0) in the history."""
    row = f" %image32 = scalar.constant {image} : i32 %is_image = scalar.cmpi slt, %id_r, %i0 : i32 %id = scf.select %is_image, %image32, %id_r : i32" if image else ""
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_hist") @ds4_dsp_hist(%t: index) {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%meta_arg: buffer, %info_arg: buffer, %ids_arg: buffer, %origins_arg: buffer, %arena_arg: buffer, %t_arg: index, %blocks_arg: index) {{
  %meta, %info, %ids, %origins, %arena = buffer.assume.noalias %meta_arg, %info_arg, %ids_arg, %origins_arg, %arena_arg : buffer, buffer, buffer, buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index %blocks = index.assume %blocks_arg [range(%blocks_arg, 1, 65536)] : index
  %o0 = index.constant 0 : offset %i0 = scalar.constant 0 : i32 %c1i = index.constant 1 : index %c8 = index.constant 8 : index
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %iv = buffer.view %info[%o0] : buffer -> view<[%t]x4xi32>
  %live32 = view.load %iv[%tok, 2] : view<[%t]x4xi32> -> i32 %live = scalar.cmpi ne, %live32, %i0 : i32
  scf.if %live {{
    %row32 = view.load %iv[%tok, 0] : view<[%t]x4xi32> -> i32 %pos32 = view.load %iv[%tok, 1] : view<[%t]x4xi32> -> i32
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, {ROWS - 1})] : index
    %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
    %hv = buffer.view %meta[%o0] : buffer -> view<4xi32> %mixed32 = view.load %hv[2] : view<4xi32> -> i32
    %mixed = scalar.cmpi ne, %mixed32, %i0 : i32 %stride = scf.select %mixed, %c8, %c1i : index
    %n_ids = index.mul %t, %stride : index %tv = buffer.view %ids[%o0] : buffer -> view<[%n_ids]xi32>
    %e_r = index.mul %tok, %stride : index %e = index.assume %e_r [range(%e_r, 0, 65535), lt(%e_r, %n_ids)] : index
    %id{"_r" if image else ""} = view.load %tv[%e] : view<[%n_ids]xi32> -> i32{row}
    %at = func.call @ds4_dsp_hist_at(%origins, %row, %pos, %blocks) : (buffer, index, index, index) -> (offset)
    %dv = buffer.view %arena[%at] : buffer -> view<1xi32>
    view.store %id, %dv[0] : i32, view<1xi32>
  }}
  kernel.return
}}
"""


def _block_head():
    """Block %bi of the drafter packet: %on (it drafts), %row, %pos (the anchor's position), %anchor."""
    return """  %hdr = buffer.view %dmeta[%o0] : buffer -> view<4xi32> %n32 = view.load %hdr[0] : view<4xi32> -> i32
  %bi32 = index.cast %bi : index to i32 %on = scalar.cmpi slt, %bi32, %n32 : i32
  %rv = buffer.view %dmeta[%o16] : buffer -> view<[%b]x9xi32>
"""


_BLOCK_POS = """    %row32 = view.load %rv[%bi, 3] : view<[%b]x9xi32> -> i32 %pos32 = view.load %rv[%bi, 1] : view<[%b]x9xi32> -> i32
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
    %pos_r = index.cast %pos32 : i32 to index %pos = index.assume %pos_r [range(%pos_r, 0, 1048575)] : index
    %c5 = index.constant 5 : index %nb = index.mul %b, %c5 : index %dv = buffer.view %dids[%o0] : buffer -> view<[%nb]xi32>
    %a_r = index.mul %bi, %c5 : index %a = index.assume %a_r [lt(%a_r, %nb)] : index %anchor = view.load %dv[%a] : view<[%nb]xi32> -> i32
"""


def scan():
    """grid (blocks, SCAN_WGS): a lane takes every 2048th page of the history; keys[b][g] = match length << 20 | its last position."""
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_scan") @ds4_dsp_scan(%b: index) {{
  %c1 = index.constant 1 : index %cg = index.constant {SCAN_WGS} : index %cl = index.constant {LANES} : index
  kernel.launch.config workgroups(%b, %cg, %c1) workgroup_size(%cl, %c1, %c1) : index
}} launch(%dmeta_arg: buffer, %dids_arg: buffer, %origins_arg: buffer, %arena_arg: buffer, %keys_arg: buffer, %b_arg: index, %blocks_arg: index) {{
  %dmeta, %dids, %origins, %arena, %keys = buffer.assume.noalias %dmeta_arg, %dids_arg, %origins_arg, %arena_arg, %keys_arg : buffer, buffer, buffer, buffer, buffer
  %b = index.assume %b_arg [range(%b_arg, 1, 1024)] : index %blocks = index.assume %blocks_arg [range(%blocks_arg, 1, 65536)] : index
  %o0 = index.constant 0 : offset %o16 = index.constant 16 : offset %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32
  %c0 = index.constant 0 : index %c1i = index.constant 1 : index %c16 = index.constant 16 : index %c15 = index.constant 15 : index
  %cg = index.constant {SCAN_WGS} : index %cl = index.constant {LANES} : index %clen = index.constant {MAX_LEN} : index %none = scalar.constant -1 : i32 %true = scalar.constant true : i1 %false = scalar.constant false : i1
  %bi_r = kernel.workgroup.id<x> : index %bi = index.assume %bi_r [lt(%bi_r, %b)] : index
  %g_r = kernel.workgroup.id<y> : index %g = index.assume %g_r [range(%g_r, 0, {SCAN_WGS - 1})] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, {LANES - 1})] : index
{_block_head()}  %best = scf.if %on -> (i32) {{
{_BLOCK_POS}    %qb = index.constant {4 * (MAX_LEN + 1)} : offset %lds = buffer.alloca<workgroup> align(16) %qb : buffer
    %qv = buffer.view %lds[%o0] : buffer -> view<{MAX_LEN + 1}xi32>
    %mine = index.cmp ult, %li, %clen : index
    scf.if %mine {{
      %sl = index.assume %li [range(%li, 0, {MAX_LEN - 1})] : index %back = index.add %sl, %c1i : index %has = index.cmp uge, %pos, %back : index
      %id = scf.if %has -> (i32) {{
        %p = index.sub %pos, %back : index
        %x = func.call @ds4_dsp_hist_load(%origins, %arena, %row, %p, %blocks) : (buffer, buffer, index, index, index) -> (i32)
        scf.yield %x : i32
      }} else {{
        scf.yield %none : i32
      }}
      view.store %id, %qv[%sl] : i32, view<{MAX_LEN + 1}xi32>
    }}
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %prev = view.load %qv[0] : view<{MAX_LEN + 1}xi32> -> i32
    %pr = index.add %pos, %c15 : index %pages = index.div %pr, %c16 : index
    %lg = index.madd %g, %cl, %li : index %step = index.mul %cg, %cl : index
    %hat = index.constant {HIST_AT} : offset
    %far = scf.for %pg = [%lg to %pages step %step](%acc = %i0 : i32) -> (i32) {{
      %base = func.call @ds4_dsp_page(%origins, %row, %pg, %blocks) : (buffer, index, index, index) -> (offset)
      %hat_p = index.add %base, %hat : offset %pv = buffer.view %arena[%hat_p] : buffer -> view<16xi32>
      %last0 = scalar.constant -2 : i32
      %pbest, %plast = scf.for %s = [%c0 to %c16 step %c1i](%ac = %acc : i32, %before = %last0 : i32) -> (i32, i32) {{
        %sb = index.assume %s [range(%s, 0, 15)] : index %q = index.madd %pg, %c16, %sb : index
        %id = view.load %pv[%sb] : view<16xi32> -> i32
        %same = scalar.cmpi eq, %id, %anchor : i32 %past = index.cmp ult, %q, %pos : index %hit0 = scalar.andi %same, %past : i1
        %first = index.cmp eq, %sb, %c0 : index %pair = scalar.cmpi eq, %before, %prev : i32 %maybe = scalar.ori %first, %pair : i1
        %hit = scalar.andi %hit0, %maybe : i1
        %key = scf.if %hit -> (i32) {{
          %lim = index.min %q, %clen : index
          %len, %alive = scf.for %j = [%c0 to %clen step %c1i](%n = %i1 : i32, %al = %true : i1) -> (i32, i1) {{
            %in = index.cmp ult, %j, %lim : index %go = scalar.andi %al, %in : i1
            %nn, %na = scf.if %go -> (i32, i1) {{
              %jb = index.assume %j [range(%j, 0, {MAX_LEN - 1})] : index %jn = index.add %jb, %c1i : index %qp = index.sub %q, %jn : index
              %want = view.load %qv[%jb] : view<{MAX_LEN + 1}xi32> -> i32
              %have = func.call @ds4_dsp_hist_load(%origins, %arena, %row, %qp, %blocks) : (buffer, buffer, index, index, index) -> (i32)
              %eq = scalar.cmpi eq, %want, %have : i32 %inc = scalar.extui %eq : i1 to i32 %n1 = scalar.addi %n, %inc : i32
              scf.yield %n1, %eq : i32, i1
            }} else {{
              scf.yield %n, %false : i32, i1
            }}
            scf.yield %nn, %na : i32, i1
          }}
          %maxl = scalar.constant {MAX_LEN} : i32 %lenc = scalar.minsi %len, %maxl : i32
          %i20 = scalar.constant 20 : i32 %lb = scalar.shli %lenc, %i20 : i32 %q32 = index.cast %q : index to i32 %k = scalar.ori %lb, %q32 : i32
          scf.yield %k : i32
        }} else {{
          scf.yield %i0 : i32
        }}
        %nb_ = scalar.maxui %ac, %key : i32
        scf.yield %nb_, %id : i32, i32
      }}
      scf.yield %pbest : i32
    }}
    scf.yield %far : i32
  }} else {{
    scf.yield %i0 : i32
  }}
  %top = kernel.workgroup.reduce<maxui> %best : i32
  %lead = index.cmp eq, %li, %c0 : index
  scf.if %lead {{
    %kv = buffer.view %keys[%o0] : buffer -> view<[%b]x{SCAN_WGS}xi32>
    view.store %top, %kv[%bi, %g] : i32, view<[%b]x{SCAN_WGS}xi32>
  }}
  kernel.return
}}
"""


def copy():
    """grid (blocks): copies[b] = [match length, drafts, token x 7]."""
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_copy") @ds4_dsp_copy(%b: index) {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%b, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%dmeta_arg: buffer, %dids_arg: buffer, %origins_arg: buffer, %arena_arg: buffer, %keys_arg: buffer, %copies_arg: buffer, %b_arg: index, %blocks_arg: index) {{
  %dmeta, %dids, %origins, %arena, %keys, %copies = buffer.assume.noalias %dmeta_arg, %dids_arg, %origins_arg, %arena_arg, %keys_arg, %copies_arg : buffer, buffer, buffer, buffer, buffer, buffer
  %b = index.assume %b_arg [range(%b_arg, 1, 1024)] : index %blocks = index.assume %blocks_arg [range(%blocks_arg, 1, 65536)] : index
  %o0 = index.constant 0 : offset %o16 = index.constant 16 : offset %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32
  %c0 = index.constant 0 : index %c1i = index.constant 1 : index %c2 = index.constant 2 : index %cg = index.constant {SCAN_WGS} : index %cd = index.constant {MAX_DRAFTS} : index
  %true = scalar.constant true : i1 %false = scalar.constant false : i1 %vocab = scalar.constant {VOCAB} : i32
  %bi_r = kernel.workgroup.id<x> : index %bi = index.assume %bi_r [lt(%bi_r, %b)] : index
  %cv = buffer.view %copies[%o0] : buffer -> view<[%b]x{MAX_DRAFTS + 2}xi32>
{_block_head()}  %len, %n = scf.if %on -> (i32, i32) {{
{_BLOCK_POS}    %kv = buffer.view %keys[%o0] : buffer -> view<[%b]x{SCAN_WGS}xi32>
    %key = scf.for %g = [%c0 to %cg step %c1i](%acc = %i0 : i32) -> (i32) {{
      %gb = index.assume %g [range(%g, 0, {SCAN_WGS - 1})] : index %k = view.load %kv[%bi, %gb] : view<[%b]x{SCAN_WGS}xi32> -> i32
      %m = scalar.maxui %acc, %k : i32
      scf.yield %m : i32
    }}
    %i20 = scalar.constant 20 : i32 %qm = scalar.constant 1048575 : i32 %least = scalar.constant {MIN_LEN} : i32
    %mlen = scalar.shrui %key, %i20 : i32 %q32 = scalar.andi %key, %qm : i32 %q_r = index.cast %q32 : i32 to index %q = index.assume %q_r [range(%q_r, 0, 1048575)] : index
    %long = scalar.cmpi uge, %mlen, %least : i32
    %drafts, %end = scf.for %j = [%c0 to %cd step %c1i](%cnt = %i0 : i32, %al = %long : i1) -> (i32, i1) {{
      %nc, %na = scf.if %al -> (i32, i1) {{
        %jb = index.assume %j [range(%j, 0, {MAX_DRAFTS - 1})] : index %jn = index.add %jb, %c1i : index %x = index.add %q, %jn : index
        %old = index.cmp ult, %x, %pos : index %isa = index.cmp eq, %x, %pos : index
        %id = scf.if %old -> (i32) {{
          %h = func.call @ds4_dsp_hist_load(%origins, %arena, %row, %x, %blocks) : (buffer, buffer, index, index, index) -> (i32)
          scf.yield %h : i32
        }} else {{
          %o = scf.if %isa -> (i32) {{
            scf.yield %anchor : i32
          }} else {{
            %rel = index.sub %x, %pos : index %at_r = index.add %rel, %c1i : index %at = index.assume %at_r [range(%at_r, 2, {MAX_DRAFTS + 1})] : index
            %own = view.load %cv[%bi, %at] : view<[%b]x{MAX_DRAFTS + 2}xi32> -> i32
            scf.yield %own : i32
          }}
          scf.yield %o : i32
        }}
        %ok = scalar.cmpi ult, %id, %vocab : i32 %safe = scf.select %ok, %id, %i0 : i32
        %to = index.add %jb, %c2 : index
        view.store %safe, %cv[%bi, %to] : i32, view<[%b]x{MAX_DRAFTS + 2}xi32>
        %inc = scalar.extui %ok : i1 to i32 %c = scalar.addi %cnt, %inc : i32
        scf.yield %c, %ok : i32, i1
      }} else {{
        scf.yield %cnt, %false : i32, i1
      }}
      scf.yield %nc, %na : i32, i1
    }}
    scf.yield %mlen, %drafts : i32, i32
  }} else {{
    scf.yield %i0, %i0 : i32, i32
  }}
  view.store %len, %cv[%bi, 0] : i32, view<[%b]x{MAX_DRAFTS + 2}xi32>
  view.store %n, %cv[%bi, 1] : i32, view<[%b]x{MAX_DRAFTS + 2}xi32>
  kernel.return
}}
"""


def _state(arena="%arena"):
    """%gv: the state header's words, %sbase: the state's byte offset. Row words come from @ds4_dsp_row_at."""
    return f"""  %sbase = index.constant {STATE_AT} : offset
  %gv = buffer.view {arena}[%sbase] : buffer -> view<16xi32> %gm = view.load %gv[0] : view<16xi32> -> i32
  %magic = scalar.constant {MAGIC} : i32 %gok = scalar.cmpi eq, %gm, %magic : i32
"""


def row_at():
    return f"""
func.def inline @ds4_dsp_row_at(%sbase: offset, %row: index) -> (offset) {{
  %rb = index.constant {ROW_BYTES} : offset %hb = index.constant 64 : offset %row_b = index.assume %row [range(%row, 0, {ROWS - 1})] : index
  %r = index.scale %row_b, %rb : index, offset -> offset %a = index.add %sbase, %r : offset %b = index.add %a, %hb : offset
  func.return %b : offset
}}
"""


def _band(length, out, ind):
    """{out} (i32): the band of a match length."""
    s, cur = "", "%i0"
    for i, (least, _) in enumerate(BANDS[1:], 1):
        s += f"{ind}%bl{i} = scalar.constant {least} : i32 %bs{i} = scalar.constant {i} : i32 %bg{i} = scalar.cmpi sge, {length}, %bl{i} : i32 %bn{i} = scf.select %bg{i}, %bs{i}, {cur} : i32\n"
        cur = f"%bn{i}"
    return s + f"{ind}{out} = scalar.addi {cur}, %i0 : i32\n"


def copy_p():
    """(kept chance of a copied draft, band) of a match length, from the row state at %ra (evidence of another request counts nothing)."""
    priors = "\n".join(f"  %pb{i} = scalar.constant {i} : i32 %pp{i} = scalar.constant {p!r} : f32 %pe{i} = scalar.cmpi eq, %band, %pb{i} : i32 %pr{i} = scf.select %pe{i}, %pp{i}, {'%zf' if i == 0 else f'%pr{i - 1}'} : f32"
                       for i, (_, p) in enumerate(BANDS))
    return f"""
func.def inline @ds4_dsp_copy_p(%arena: buffer, %ra: offset, %pos32: i32, %mlen: i32) -> (f32, i32) {{
  %i0 = scalar.constant 0 : i32 %zf = scalar.constant 0.0 : f32 %two = scalar.constant {PRIOR!r} : f32 %qmax = scalar.constant 0.995 : f32 %magic = scalar.constant {MAGIC} : i32
  %st = buffer.view %arena[%ra] : buffer -> view<32xi32> %stf = buffer.view %arena[%ra] : buffer -> view<32xf32>
  %rm = view.load %st[0] : view<32xi32> -> i32 %next = view.load %st[11] : view<32xi32> -> i32
  %rok = scalar.cmpi eq, %rm, %magic : i32 %follows = scalar.cmpi eq, %next, %pos32 : i32 %keep = scalar.andi %rok, %follows : i1
{_band("%mlen", "%band", "  ")}  %bandi_r = index.cast %band : i32 to index %bandi = index.assume %bandi_r [range(%bandi_r, 0, 3)] : index
  %c12 = index.constant 12 : index %c16 = index.constant 16 : index %acc_at = index.add %bandi, %c12 : index %tri_at = index.add %bandi, %c16 : index
  %acc_r = view.load %stf[%acc_at] : view<32xf32> -> f32 %tri_r = view.load %stf[%tri_at] : view<32xf32> -> f32
  %acc = scf.select %keep, %acc_r, %zf : f32 %tri = scf.select %keep, %tri_r, %zf : f32
{priors}
  %pw = scalar.mulf %pr{len(BANDS) - 1}, %two : f32 %num = scalar.addf %acc, %pw : f32 %den = scalar.addf %tri, %two : f32 %p0 = scalar.divf %num, %den : f32 %p = scalar.minnumf %p0, %qmax : f32
  func.return %p, %band : f32, i32
}}
"""


def gate(sure):
    """gate[0] = 0 when every block of the packet copies 7 drafts with a kept chance of at least `sure`, else 1: the drafter's
    own pass (its grids go through ds4_dsp_open) is then not run and the plan takes no DSpark draft."""
    return f"""
func.def readonly inline @ds4_dsp_open(%gate: buffer, %n: index) -> (index) {{
  %o0 = index.constant 0 : offset %i0 = scalar.constant 0 : i32 %c0 = index.constant 0 : index
  %v = buffer.view %gate[%o0] : buffer -> view<1xi32> %g = view.load %v[0] : view<1xi32> -> i32 %on = scalar.cmpi ne, %g, %i0 : i32
  %r = scf.select %on, %n, %c0 : index
  func.return %r : index
}}

kernel.def target(@x3_w32) export("ds4_dsp_gate") @ds4_dsp_gate() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%dmeta_arg: buffer, %copies_arg: buffer, %arena_arg: buffer, %gate_arg: buffer, %b_arg: index, %pool_arg: index) {{
  %dmeta, %copies, %arena, %gate = buffer.assume.noalias %dmeta_arg, %copies_arg, %arena_arg, %gate_arg : buffer, buffer, buffer, buffer
  %b = index.assume %b_arg [range(%b_arg, 1, {MAX_BLOCKS})] : index %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %o0 = index.constant 0 : offset %o16 = index.constant 16 : offset %i0 = scalar.constant 0 : i32 %c0 = index.constant 0 : index %c1i = index.constant 1 : index
  %true = scalar.constant true : i1 %full = scalar.constant {MAX_DRAFTS} : i32 %sure = scalar.constant {float(sure)!r} : f32
  %hv = buffer.view %dmeta[%o0] : buffer -> view<4xi32> %n32 = view.load %hv[0] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {MAX_BLOCKS})] : i32 %n_v = index.cast %n_b : i32 to index %n = index.min %n_v, %b : index
  %drv = buffer.view %dmeta[%o16] : buffer -> view<[%b]x9xi32> %cpv = buffer.view %copies[%o0] : buffer -> view<[%b]x{MAX_DRAFTS + 2}xi32>
{_state()}  %all = scf.for %i = [%c0 to %n step %c1i](%acc = %true : i1) -> (i1) {{
    %ib = index.assume %i [range(%i, 0, {MAX_BLOCKS - 1}), lt(%i, %b)] : index
    %row32 = view.load %drv[%ib, 3] : view<[%b]x9xi32> -> i32 %pos32 = view.load %drv[%ib, 1] : view<[%b]x9xi32> -> i32
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, {ROWS - 1})] : index
    %ra = func.call @ds4_dsp_row_at(%sbase, %row) : (offset, index) -> (offset)
    %mlen = view.load %cpv[%ib, 0] : view<[%b]x{MAX_DRAFTS + 2}xi32> -> i32 %cn = view.load %cpv[%ib, 1] : view<[%b]x{MAX_DRAFTS + 2}xi32> -> i32
    %p, %band = func.call @ds4_dsp_copy_p(%arena, %ra, %pos32, %mlen) : (buffer, offset, i32, i32) -> (f32, i32)
    %a = scalar.cmpf oge, %p, %sure : f32 %c = scalar.cmpi eq, %cn, %full : i32 %ac = scalar.andi %a, %c : i1 %next = scalar.andi %acc, %ac : i1
    scf.yield %next : i1
  }}
  %open = scalar.xori %all, %true : i1 %v = scalar.extui %open : i1 to i32 %gv_ = buffer.view %gate[%o0] : buffer -> view<1xi32>
  view.store %v, %gv_[0] : i32, view<1xi32>
  kernel.return
}}
"""


def plan(cost, calib=True, compact=True):
    """cost[r - 1]: ms of a drafted round whose verify step has r live rows (the last slope goes on past the table). The rows of
    the packet's other spans count; every drafting span keeps its anchor. Lengths, cursors and ids of the packet are rewritten."""
    nc = len(cost)
    table = "\n".join(f"  %tc{i} = scalar.constant {float(c)!r} : f32 %ti{i} = index.constant {i} : index\n  view.store %tc{i}, %tab[%ti{i}] : f32, view<{nc}xf32>" for i, c in enumerate(cost))
    N, D = MAX_BLOCKS, MAX_DRAFTS
    return f"""
func.def inline @ds4_dsp_cost(%tab: view<{nc}xf32>, %rows: index) -> (f32) {{
  %c1 = index.constant 1 : index %top = index.constant {nc - 1} : index %c0 = index.constant 0 : index
  %r1 = index.max %rows, %c1 : index %i = index.sub %r1, %c1 : index %ic_r = index.min %i, %top : index %ic = index.assume %ic_r [range(%ic_r, 0, {nc - 1})] : index
  %c = view.load %tab[%ic] : view<{nc}xf32> -> f32 %over = index.sub %i, %ic : index %o32 = index.cast %over : index to i32 %of = scalar.sitofp %o32 : i32 to f32
  %slope = scalar.constant {max(0.0, float(cost[-1]) - float(cost[-2]))!r} : f32 %x = scalar.mulf %of, %slope : f32 %ms = scalar.addf %c, %x : f32
  func.return %ms : f32
}}

kernel.def target(@x3_w32) export("ds4_dsp_plan") @ds4_dsp_plan() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%meta_arg: buffer, %ids_arg: buffer, %dmeta_arg: buffer, %slots_arg: buffer, %prop_arg: buffer, %conf_arg: buffer, %copies_arg: buffer, %arena_arg: buffer, %gate_arg: buffer, %b_arg: index, %spans_arg: index, %tokens_arg: index, %depth_arg: index, %pool_arg: index) {{
  %meta, %ids, %dmeta, %slots, %prop, %conf, %copies, %arena, %gate = buffer.assume.noalias %meta_arg, %ids_arg, %dmeta_arg, %slots_arg, %prop_arg, %conf_arg, %copies_arg, %arena_arg, %gate_arg : buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer
  %b = index.assume %b_arg [range(%b_arg, 1, {N})] : index %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index %depth = index.assume %depth_arg [range(%depth_arg, 1, {BLOCK})] : index
  %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %o0 = index.constant 0 : offset %o16 = index.constant 16 : offset %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32
  %c0 = index.constant 0 : index %c1i = index.constant 1 : index %c2 = index.constant 2 : index %c5i = index.constant 5 : index %c8 = index.constant 8 : index %cd = index.constant {D} : index %c6i = index.constant 6 : index
  %c12 = index.constant 12 : index %c16i = index.constant 16 : index %c4i = index.constant 4 : index %c20 = index.constant 20 : index
  %zf = scalar.constant 0.0 : f32 %one = scalar.constant 1.0 : f32 %two = scalar.constant {PRIOR!r} : f32 %qmax = scalar.constant 0.995 : f32 %true = scalar.constant true : i1
  %fmin = scalar.constant 0.2 : f32 %fmax = scalar.constant 3.0 : f32 %neg1 = scalar.constant -1.0 : f32 %fade = scalar.constant {CAL_DECAY!r} : f32
  %tabb = index.constant {4 * nc} : offset %tabs = buffer.alloca<workgroup> align(16) %tabb : buffer %tab = buffer.view %tabs[%o0] : buffer -> view<{nc}xf32>
  %gb_ = index.constant {8 * N * D} : offset %gbuf = buffer.alloca<workgroup> align(16) %gb_ : buffer %gain = buffer.view %gbuf[%o0] : buffer -> view<2x{N}x{D}xf32>
  %kb_ = index.constant {4 * N * 4} : offset %kbuf = buffer.alloca<workgroup> align(16) %kb_ : buffer %kv = buffer.view %kbuf[%o0] : buffer -> view<{N}x4xi32>
  %sb_ = index.constant {4 * N * D} : offset %sbuf = buffer.alloca<workgroup> align(16) %sb_ : buffer %seq = buffer.view %sbuf[%o0] : buffer -> view<{N * D}xi32>
{table}
  %hv = buffer.view %dmeta[%o0] : buffer -> view<4xi32> %n32 = view.load %hv[0] : view<4xi32> -> i32
  %n_b = scalar.assume %n32 [range(%n32, 0, {N})] : i32 %n_v = index.cast %n_b : i32 to index %n = index.min %n_v, %b : index
  %mh = buffer.view %meta[%o0] : buffer -> view<4xi32> %m32 = view.load %mh[0] : view<4xi32> -> i32
  %m_b = scalar.assume %m32 [range(%m32, 0, 8192)] : i32 %m_v = index.cast %m_b : i32 to index %m = index.min %m_v, %spans : index
  %mixed32 = view.load %mh[2] : view<4xi32> -> i32 %mixed = scalar.cmpi ne, %mixed32, %i0 : i32 %stride = scf.select %mixed, %c8, %c1i : index
  %n_ids = index.mul %tokens, %stride : index %tv = buffer.view %ids[%o0] : buffer -> view<[%n_ids]xi32>
  %rv = buffer.view %meta[%o16] : buffer -> view<[%spans]x9xi32> %drv = buffer.view %dmeta[%o16] : buffer -> view<[%b]x9xi32> %sv = buffer.view %slots[%o0] : buffer -> view<[%b]xi32>
  %rc = index.mul %b, %depth : index %cfv = buffer.view %conf[%o0] : buffer -> view<[%rc]xf32> %pv = buffer.view %prop[%o0] : buffer -> view<[%rc]xi32>
  %cpv = buffer.view %copies[%o0] : buffer -> view<[%b]x{D + 2}xi32>
{_state()}  %gfv = buffer.view %arena[%sbase] : buffer -> view<16xf32>
  %switch = scalar.constant {"true" if calib else "false"} : i1 %corrects = scalar.andi %gok, %switch : i1
  %gav = buffer.view %gate[%o0] : buffer -> view<1xi32> %g32 = view.load %gav[0] : view<1xi32> -> i32 %ran = scalar.cmpi ne, %g32, %i0 : i32 %own = scf.select %ran, %depth, %c0 : index
  %base, %found = scf.for %q = [%c0 to %m step %c1i](%acc = %c0 : index, %i = %c0 : index) -> (index, index) {{
    %qb = index.assume %q [range(%q, 0, 8191), lt(%q, %spans)] : index
    %len32 = view.load %rv[%qb, 0] : view<[%spans]x9xi32> -> i32 %cur = view.load %rv[%qb, 4] : view<[%spans]x9xi32> -> i32
    %len_b = scalar.assume %len32 [range(%len32, 0, 8192)] : i32 %len = index.cast %len_b : i32 to index
    %open = index.cmp ult, %i, %n : index
    %mine = scf.if %open -> (i1) {{
      %ib = index.assume %i [range(%i, 0, {N - 1}), lt(%i, %b)] : index %slot = view.load %sv[%ib] : view<[%b]xi32> -> i32 %e = scalar.cmpi eq, %slot, %cur : i32
      scf.if %e {{
        %q32 = index.cast %qb : index to i32
        view.store %q32, %kv[%ib, 0] : i32, view<{N}x4xi32>
      }}
      scf.yield %e : i1
    }} else {{
      %no = scalar.constant false : i1
      scf.yield %no : i1
    }}
    %add = scf.select %mine, %c1i, %len : index %nacc = index.add %acc, %add : index %inc = scf.select %mine, %c1i, %c0 : index %ni = index.add %i, %inc : index
    scf.yield %nacc, %ni : index, index
  }}
  // every block's source, drafts at most and their gains
  scf.for %i = [%c0 to %n step %c1i] {{
    %ib = index.assume %i [range(%i, 0, {N - 1}), lt(%i, %b)] : index
    %q32 = view.load %kv[%ib, 0] : view<{N}x4xi32> -> i32 %q_r = index.cast %q32 : i32 to index %qb = index.assume %q_r [range(%q_r, 0, 8191), lt(%q_r, %spans)] : index
    %len32 = view.load %rv[%qb, 0] : view<[%spans]x9xi32> -> i32 %room32 = scalar.subi %len32, %i1 : i32 %room_b = scalar.assume %room32 [range(%room32, 0, {D})] : i32 %room = index.cast %room_b : i32 to index
    %row32 = view.load %drv[%ib, 3] : view<[%b]x9xi32> -> i32 %pos32 = view.load %drv[%ib, 1] : view<[%b]x9xi32> -> i32
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, {ROWS - 1})] : index
    %ra = func.call @ds4_dsp_row_at(%sbase, %row) : (offset, index) -> (offset)
    %st = buffer.view %arena[%ra] : buffer -> view<32xi32> %stf = buffer.view %arena[%ra] : buffer -> view<32xf32>
    %rm = view.load %st[0] : view<32xi32> -> i32 %next = view.load %st[11] : view<32xi32> -> i32
    %rok = scalar.cmpi eq, %rm, %magic : i32 %follows = scalar.cmpi eq, %next, %pos32 : i32 %keep = scalar.andi %rok, %follows : i1
    %fresh = scalar.xori %keep, %true : i1
    scf.if %fresh {{
      scf.for %w = [%c12 to %c20 step %c1i] {{
        %wb = index.assume %w [range(%w, 12, 19)] : index
        view.store %zf, %stf[%wb] : f32, view<32xf32>
      }}
    }}
    %mlen = view.load %cpv[%ib, 0] : view<[%b]x{D + 2}xi32> -> i32 %cn32 = view.load %cpv[%ib, 1] : view<[%b]x{D + 2}xi32> -> i32
    %pcopy, %band = func.call @ds4_dsp_copy_p(%arena, %ra, %pos32, %mlen) : (buffer, offset, i32, i32) -> (f32, i32)
    %bandi_r = index.cast %band : i32 to index %bandi = index.assume %bandi_r [range(%bandi_r, 0, 3)] : index
    %acc_at = index.add %bandi, %c12 : index %tri_at = index.add %bandi, %c16i : index
    %acc = view.load %stf[%acc_at] : view<32xf32> -> f32 %tri = view.load %stf[%tri_at] : view<32xf32> -> f32
    %cn_b = scalar.assume %cn32 [range(%cn32, 0, {D})] : i32 %cn_v = index.cast %cn_b : i32 to index %cn = index.min %cn_v, %room : index
    %dn = index.min %own, %room : index
    // the rates of both sources as if this block drafted alone beside the others' anchors
    %rows0 = index.add %base, %c0 : index
    %rd, %rcp, %e1, %e2, %g1, %g2, %agree = scf.for %j = [%c0 to %cd step %c1i](%bd = %neg1, %bc = %neg1, %ed = %one, %ec = %one, %sd = %one, %sc = %one, %ag = %true : f32, f32, f32, f32, f32, f32, i1) -> (f32, f32, f32, f32, f32, f32, i1) {{
      %jb = index.assume %j [range(%j, 0, {D - 1})] : index %jn = index.add %jb, %c1i : index %rows = index.add %rows0, %jn : index
      %ms = func.call @ds4_dsp_cost(%tab, %rows) : (view<{nc}xf32>, index) -> (f32)
      %isd = index.cmp ult, %jb, %dn : index %isc = index.cmp ult, %jb, %cn : index %jc = index.add %jb, %c2 : index
      %q, %dtok = scf.if %isd -> (f32, i32) {{
        %r_r = index.madd %ib, %depth, %jb : index %r = index.assume %r_r [lt(%r_r, %rc)] : index %p = view.load %cfv[%r] : view<[%rc]xf32> -> f32
        %tk = view.load %pv[%r] : view<[%rc]xi32> -> i32
        %ka_r = index.add %jb, %c1i : index %ka = index.assume %ka_r [range(%ka_r, 1, 5)] : index %pa = index.add %ka, %c5i : index
        %kept = view.load %gfv[%ka] : view<16xf32> -> f32 %sum = view.load %gfv[%pa] : view<16xf32> -> f32
        %fa = scalar.addf %kept, %two : f32 %fb = scalar.addf %sum, %two : f32 %f0 = scalar.divf %fa, %fb : f32 %f1 = scalar.maxnumf %f0, %fmin : f32 %f2 = scalar.minnumf %f1, %fmax : f32
        %f = scf.select %corrects, %f2, %one : f32
        %pf = scalar.mulf %p, %f : f32 %pq = scalar.minnumf %pf, %qmax : f32
        scf.yield %pq, %tk : f32, i32
      }} else {{
        %nt = scalar.constant -1 : i32
        scf.yield %zf, %nt : f32, i32
      }}
      %ctok = view.load %cpv[%ib, %jc] : view<[%b]x{D + 2}xi32> -> i32 %eqt = scalar.cmpi eq, %ctok, %dtok : i32 %an = scalar.andi %ag, %eqt : i1
      %both = scalar.maxnumf %q, %pcopy : f32 %qc0 = scf.select %an, %both, %pcopy : f32 %qc = scf.select %isc, %qc0, %zf : f32
      %sdn = scalar.mulf %sd, %q : f32 %scn = scalar.mulf %sc, %qc : f32 %edn = scalar.addf %ed, %sdn : f32 %ecn = scalar.addf %ec, %scn : f32
      %td = scalar.divf %edn, %ms : f32 %tc = scalar.divf %ecn, %ms : f32
      %td1 = scf.select %isd, %td, %neg1 : f32 %tc1 = scf.select %isc, %tc, %neg1 : f32
      %bdn = scalar.maxnumf %bd, %td1 : f32 %bcn = scalar.maxnumf %bc, %tc1 : f32
      view.store %sdn, %gain[%c0, %ib, %jb] : f32, view<2x{N}x{D}xf32>
      view.store %scn, %gain[%c1i, %ib, %jb] : f32, view<2x{N}x{D}xf32>
      scf.yield %bdn, %bcn, %edn, %ecn, %sdn, %scn, %an : f32, f32, f32, f32, f32, f32, i1
    }}
    %copied = scalar.cmpf ogt, %rcp, %rd : f32
    %had = scalar.cmpi sgt, %cn32, %i0 : i32 %lost = scalar.cmpf ole, %rcp, %rd : f32 %unused = scalar.andi %had, %lost : i1
    scf.if %unused {{
      %af = scalar.mulf %acc, %fade : f32 %tf = scalar.mulf %tri, %fade : f32
      view.store %af, %stf[%acc_at] : f32, view<32xf32>
      view.store %tf, %stf[%tri_at] : f32, view<32xf32>
    }}
    %top = scf.select %copied, %cn, %dn : index %top32 = index.cast %top : index to i32 %src32 = scalar.extui %copied : i1 to i32
    view.store %i0, %kv[%ib, 1] : i32, view<{N}x4xi32>
    view.store %top32, %kv[%ib, 2] : i32, view<{N}x4xi32>
    view.store %src32, %kv[%ib, 3] : i32, view<{N}x4xi32>
    view.store %magic, %st[0] : i32, view<32xi32>
    view.store %pos32, %st[1] : i32, view<32xi32>
    view.store %src32, %st[3] : i32, view<32xi32>
    view.store %band, %st[4] : i32, view<32xi32>
    view.store %i1, %st[10] : i32, view<32xi32>
    view.store %pos32, %st[11] : i32, view<32xi32>
    scf.for %j = [%c0 to %depth step %c1i] {{
      %jb = index.assume %j [range(%j, 0, {BLOCK - 1})] : index %r_r = index.madd %ib, %depth, %jb : index %r = index.assume %r_r [lt(%r_r, %rc)] : index
      %p = view.load %cfv[%r] : view<[%rc]xf32> -> f32 %w = index.add %jb, %c5i : index
      view.store %p, %stf[%w] : f32, view<32xf32>
    }}
  }}
  // the best gains first, scanned against the cost of the packet's rows
  %m_i = index.cast %m : index to i32 %tok0 = scalar.sitofp %m_i : i32 to f32 %ms0 = func.call @ds4_dsp_cost(%tab, %base) : (view<{nc}xf32>, index) -> (f32) %rate0 = scalar.divf %tok0, %ms0 : f32
  %most = index.mul %n, %cd : index
  %tk_, %rate_, %take = scf.for %s = [%c0 to %most step %c1i](%tok = %tok0, %rate = %rate0, %bests = %c0 : f32, f32, index) -> (f32, f32, index) {{
    %sb = index.assume %s [range(%s, 0, {N * D - 1})] : index
    %who, %gw = scf.for %i = [%c0 to %n step %c1i](%w = %i0, %gm_ = %zf : i32, f32) -> (i32, f32) {{
      %ib = index.assume %i [range(%i, 0, {N - 1})] : index %k32 = view.load %kv[%ib, 1] : view<{N}x4xi32> -> i32 %t32 = view.load %kv[%ib, 2] : view<{N}x4xi32> -> i32 %more = scalar.cmpi slt, %k32, %t32 : i32
      %gv_ = scf.if %more -> (f32) {{
        %k_r = index.cast %k32 : i32 to index %k = index.assume %k_r [range(%k_r, 0, {D - 1})] : index %src_ = view.load %kv[%ib, 3] : view<{N}x4xi32> -> i32 %src_r = index.cast %src_ : i32 to index %src = index.assume %src_r [range(%src_r, 0, 1)] : index %x = view.load %gain[%src, %ib, %k] : view<2x{N}x{D}xf32> -> f32
        scf.yield %x : f32
      }} else {{
        scf.yield %zf : f32
      }}
      %up = scalar.cmpf ogt, %gv_, %gm_ : f32 %i32_ = index.cast %ib : index to i32 %wn = scf.select %up, %i32_, %w : i32 %gn = scf.select %up, %gv_, %gm_ : f32
      scf.yield %wn, %gn : i32, f32
    }}
    %some = scalar.cmpf ogt, %gw, %zf : f32
    %nt, %nr, %nb_ = scf.if %some -> (f32, f32, index) {{
      %w_r = index.cast %who : i32 to index %w = index.assume %w_r [range(%w_r, 0, {N - 1})] : index %k32 = view.load %kv[%w, 1] : view<{N}x4xi32> -> i32 %k1 = scalar.addi %k32, %i1 : i32
      view.store %k1, %kv[%w, 1] : i32, view<{N}x4xi32>
      view.store %who, %seq[%sb] : i32, view<{N * D}xi32>
      %sn = index.add %sb, %c1i : index %rows = index.add %base, %sn : index %ms = func.call @ds4_dsp_cost(%tab, %rows) : (view<{nc}xf32>, index) -> (f32)
      %t1 = scalar.addf %tok, %gw : f32 %r1 = scalar.divf %t1, %ms : f32 %up = scalar.cmpf ogt, %r1, %rate : f32
      %rn = scf.select %up, %r1, %rate : f32 %bn = scf.select %up, %sn, %bests : index
      scf.yield %t1, %rn, %bn : f32, f32, index
    }} else {{
      scf.yield %tok, %rate, %bests : f32, f32, index
    }}
    scf.yield %nt, %nr, %nb_ : f32, f32, index
  }}
  scf.for %i = [%c0 to %n step %c1i] {{
    %ib = index.assume %i [range(%i, 0, {N - 1}), lt(%i, %b)] : index %me = index.cast %ib : index to i32
    %k32 = scf.for %s = [%c0 to %take step %c1i](%acc = %i0 : i32) -> (i32) {{
      %sb = index.assume %s [range(%s, 0, {N * D - 1})] : index %w = view.load %seq[%sb] : view<{N * D}xi32> -> i32 %e = scalar.cmpi eq, %w, %me : i32 %inc = scalar.extui %e : i1 to i32 %a = scalar.addi %acc, %inc : i32
      scf.yield %a : i32
    }}
    %k_b = scalar.assume %k32 [range(%k32, 0, {D})] : i32 %k = index.cast %k_b : i32 to index
    %q32 = view.load %kv[%ib, 0] : view<{N}x4xi32> -> i32 %q_r = index.cast %q32 : i32 to index %qb = index.assume %q_r [range(%q_r, 0, 8191), lt(%q_r, %spans)] : index
    %src32 = view.load %kv[%ib, 3] : view<{N}x4xi32> -> i32 %copied = scalar.cmpi ne, %src32, %i0 : i32
    %len = scalar.addi %k_b, %i1 : i32
    view.store %len, %rv[%qb, 0] : i32, view<[%spans]x9xi32>
    %cur32 = view.load %rv[%qb, 4] : view<[%spans]x9xi32> -> i32 %cur_b = scalar.assume %cur32 [range(%cur32, 0, 8191)] : i32 %cur = index.cast %cur_b : i32 to index
    scf.for %j = [%c0 to %k step %c1i] {{
      %jb = index.assume %j [range(%j, 0, {D - 1})] : index
      %id = scf.if %copied -> (i32) {{
        %jc = index.add %jb, %c2 : index %x = view.load %cpv[%ib, %jc] : view<[%b]x{D + 2}xi32> -> i32
        scf.yield %x : i32
      }} else {{
        %r_r = index.madd %ib, %depth, %jb : index %r = index.assume %r_r [range(%r_r, 0, 8191), lt(%r_r, %rc)] : index %x = view.load %pv[%r] : view<[%rc]xi32> -> i32
        scf.yield %x : i32
      }}
      %t0 = index.add %cur, %jb : index %t1 = index.add %t0, %c1i : index %e0 = index.mul %t1, %stride : index %e = index.assume %e0 [range(%e0, 0, 65535), lt(%e0, %n_ids)] : index
      view.store %id, %tv[%e] : i32, view<[%n_ids]xi32>
    }}
    %row32 = view.load %drv[%ib, 3] : view<[%b]x9xi32> -> i32 %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, {ROWS - 1})] : index
    %ra = func.call @ds4_dsp_row_at(%sbase, %row) : (offset, index) -> (offset) %st = buffer.view %arena[%ra] : buffer -> view<32xi32>
    view.store %k_b, %st[2] : i32, view<32xi32>
  }}
{_COMPACT.format(limit=COMPACT_ROWS) if compact else ""}  kernel.return
}}
"""


_COMPACT = """  // small packets: every span moves down to the end of the one before it
  %total = scf.for %q = [%c0 to %m step %c1i](%acc = %c0 : index) -> (index) {{
    %qb = index.assume %q [range(%q, 0, 8191), lt(%q, %spans)] : index %l32 = view.load %rv[%qb, 0] : view<[%spans]x9xi32> -> i32 %l_b = scalar.assume %l32 [range(%l32, 0, 8192)] : i32 %l = index.cast %l_b : i32 to index %a = index.add %acc, %l : index
    scf.yield %a : index
  }}
  %clim = index.constant {limit} : index %small = index.cmp ule, %total, %clim : index
  scf.if %small {{
    %end = scf.for %q = [%c0 to %m step %c1i](%at = %c0 : index) -> (index) {{
      %qb = index.assume %q [range(%q, 0, 8191), lt(%q, %spans)] : index
      %l32 = view.load %rv[%qb, 0] : view<[%spans]x9xi32> -> i32 %l_b = scalar.assume %l32 [range(%l32, 0, 8192)] : i32 %l = index.cast %l_b : i32 to index
      %c32 = view.load %rv[%qb, 4] : view<[%spans]x9xi32> -> i32 %c_b = scalar.assume %c32 [range(%c32, 0, 8191)] : i32 %from = index.cast %c_b : i32 to index
      %moves = index.cmp ult, %at, %from : index
      scf.if %moves {{
        %words = index.mul %l, %stride : index %src0 = index.mul %from, %stride : index %dst0 = index.mul %at, %stride : index
        scf.for %w = [%c0 to %words step %c1i] {{
          %s_r = index.add %src0, %w : index %d_r = index.add %dst0, %w : index
          %s = index.assume %s_r [range(%s_r, 0, 65535), lt(%s_r, %n_ids)] : index %d = index.assume %d_r [range(%d_r, 0, 65535), lt(%d_r, %n_ids)] : index
          %x = view.load %tv[%s] : view<[%n_ids]xi32> -> i32
          view.store %x, %tv[%d] : i32, view<[%n_ids]xi32>
        }}
        %at32 = index.cast %at : index to i32
        view.store %at32, %rv[%qb, 4] : i32, view<[%spans]x9xi32>
      }}
      %nx = index.add %at, %l : index
      scf.yield %nx : index
    }}
  }}
"""


def learn():
    """One thread, after the verification: the committed packet's spans that have an open round in the state."""
    return f"""
kernel.def target(@x3_w32) export("ds4_dsp_learn") @ds4_dsp_learn() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%meta_arg: buffer, %arena_arg: buffer, %spans_arg: index, %pool_arg: index) {{
  %meta, %arena = buffer.assume.noalias %meta_arg, %arena_arg : buffer, buffer
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index %pool = index.assume %pool_arg [range(%pool_arg, 16, 2147483584)] : index
  %o0 = index.constant 0 : offset %o16 = index.constant 16 : offset %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32 %zf = scalar.constant 0.0 : f32 %one = scalar.constant 1.0 : f32
  %c0 = index.constant 0 : index %c1i = index.constant 1 : index %c5i = index.constant 5 : index %c11 = index.constant 11 : index %c12 = index.constant 12 : index %c16i = index.constant 16 : index
  %cdec = scalar.constant {COPY_DECAY!r} : f32 %kdec = scalar.constant {CAL_DECAY!r} : f32
  %mh = buffer.view %meta[%o0] : buffer -> view<4xi32> %m32 = view.load %mh[0] : view<4xi32> -> i32
  %m_b = scalar.assume %m32 [range(%m32, 0, 8192)] : i32 %m_v = index.cast %m_b : i32 to index %m = index.min %m_v, %spans : index
  %rv = buffer.view %meta[%o16] : buffer -> view<[%spans]x9xi32>
{_state()}  %gfv = buffer.view %arena[%sbase] : buffer -> view<16xf32>
  %gnew = scalar.cmpi ne, %gm, %magic : i32
  scf.if %gnew {{
    scf.for %w = [%c1i to %c11 step %c1i] {{
      %wb = index.assume %w [range(%w, 1, 10)] : index
      view.store %zf, %gfv[%wb] : f32, view<16xf32>
    }}
    view.store %magic, %gv[0] : i32, view<16xi32>
  }}
  scf.for %q = [%c0 to %m step %c1i] {{
    %qb = index.assume %q [range(%q, 0, 8191), lt(%q, %spans)] : index
    %used = view.load %rv[%qb, 0] : view<[%spans]x9xi32> -> i32 %pos32 = view.load %rv[%qb, 1] : view<[%spans]x9xi32> -> i32 %row32 = view.load %rv[%qb, 3] : view<[%spans]x9xi32> -> i32
    %row_r = index.cast %row32 : i32 to index %row = index.assume %row_r [range(%row_r, 0, {ROWS - 1})] : index
    %ra = func.call @ds4_dsp_row_at(%sbase, %row) : (offset, index) -> (offset)
    %st = buffer.view %arena[%ra] : buffer -> view<32xi32> %stf = buffer.view %arena[%ra] : buffer -> view<32xf32>
    %rm = view.load %st[0] : view<32xi32> -> i32 %at = view.load %st[1] : view<32xi32> -> i32 %open = view.load %st[10] : view<32xi32> -> i32
    %a0 = scalar.cmpi eq, %rm, %magic : i32 %a1 = scalar.cmpi eq, %at, %pos32 : i32 %a2 = scalar.cmpi eq, %open, %i1 : i32 %a3 = scalar.andi %a0, %a1 : i1 %go = scalar.andi %a3, %a2 : i1
    scf.if %go {{
      %next = scalar.addi %pos32, %used : i32
      view.store %i0, %st[10] : i32, view<32xi32>
      view.store %next, %st[11] : i32, view<32xi32>
      %k32 = view.load %st[2] : view<32xi32> -> i32 %kept_r = scalar.subi %used, %i1 : i32 %kept0 = scalar.maxsi %kept_r, %i0 : i32 %kept = scalar.minsi %kept0, %k32 : i32
      %src = view.load %st[3] : view<32xi32> -> i32 %copied = scalar.cmpi ne, %src, %i0 : i32 %some = scalar.cmpi sgt, %k32, %i0 : i32
      scf.if %some {{
        scf.if %copied {{
          %band = view.load %st[4] : view<32xi32> -> i32 %b_r = index.cast %band : i32 to index %b = index.assume %b_r [range(%b_r, 0, 3)] : index
          %aw = index.add %b, %c12 : index %tw = index.add %b, %c16i : index
          %acc = view.load %stf[%aw] : view<32xf32> -> f32 %tri = view.load %stf[%tw] : view<32xf32> -> f32
          %kf = scalar.sitofp %kept : i32 to f32 %miss = scalar.cmpi slt, %kept, %k32 : i32 %mf = scf.select %miss, %one, %zf : f32
          %ad = scalar.mulf %acc, %cdec : f32 %td = scalar.mulf %tri, %cdec : f32 %an = scalar.addf %ad, %kf : f32 %t0 = scalar.addf %td, %kf : f32 %tn = scalar.addf %t0, %mf : f32
          view.store %an, %stf[%aw] : f32, view<32xf32>
          view.store %tn, %stf[%tw] : f32, view<32xf32>
        }} else {{
          scf.for %j = [%c0 to %c5i step %c1i] {{
            %jb = index.assume %j [range(%j, 0, 4)] : index %j32 = index.cast %jb : index to i32
            %r0 = scalar.cmpi slt, %j32, %k32 : i32 %r1 = scalar.cmpi sle, %j32, %kept : i32 %reached = scalar.andi %r0, %r1 : i1
            scf.if %reached {{
              %kw = index.add %jb, %c1i : index %pw = index.add %kw, %c5i : index %cw = index.add %jb, %c5i : index
              %p = view.load %stf[%cw] : view<32xf32> -> f32 %ko = view.load %gfv[%kw] : view<16xf32> -> f32 %po = view.load %gfv[%pw] : view<16xf32> -> f32
              %hit = scalar.cmpi slt, %j32, %kept : i32 %hf = scf.select %hit, %one, %zf : f32
              %kd = scalar.mulf %ko, %kdec : f32 %pd = scalar.mulf %po, %kdec : f32 %kn = scalar.addf %kd, %hf : f32 %pn = scalar.addf %pd, %p : f32
              view.store %kn, %gfv[%kw] : f32, view<16xf32>
              view.store %pn, %gfv[%pw] : f32, view<16xf32>
            }}
          }}
        }}
      }}
    }}
  }}
  kernel.return
}}
"""


def library(cost, sure=2.0, image=None, **switches):
    return offsets() + row_at() + copy_p() + hist(image) + scan() + copy() + gate(sure) + plan(cost, **switches) + learn()
