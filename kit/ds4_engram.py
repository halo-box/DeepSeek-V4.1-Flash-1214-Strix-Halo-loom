"""DS4 Engram streaming: patch a built package (program/llm.loom, prepare.loom, control.loom, storage.loom) so every epoch
reads each token's Engram rows (layers 1 and 14, FP8 + E8M0) from the checkpoint files into the residual allocation while the
layers before them run (hrx-loom experimental.hal.file read_indirect, after kit/ple_stream.py's pattern; the two reads and their
joins between the target's parts follow loom-fun's ds41_engram_control.loom and TensorFold).

Request stage per packing shape: @llm_ds4_engram_requests (x3k/gen_engram.py ds4_engram_req) writes 48 64-byte records per
token slot and Engram layer into two host-storage request roots (u64 count at 0, records from byte 64). The target reads the
staged rows from %residual (gen_ds4 layer text) and is cut in three (gen_ds4.split_parts): @llm_ds4_part0 (embedding, layer 0),
@llm_ds4_part1 (layers 1 .. 13) and @llm_advance / @llm_verify (layers 14 .. 39, head); the residual carries the state between them.
An epoch runs: requests, read of layer 1's rows, then of layer 14's, part 0, join 1, part 1, join 14, target.
Environment: DS4_ENGRAM_OVERLAP=0 joins both reads before part 0.
Stage ids (Layout): a block of words {checkpoint source, two request-root ordinals} and one table per stage kind (requests, part 0,
part 1), a word per shape.
  plain: the stage table grows from 128 to STAGE_SLOTS slots; request stage of shape i at slot 128 + i, the words from 256, parts at
    384 + i and 512 + i.
  drafted (build_draft patched control, "@plain_epoch("): build_draft owns the header [0, 2048); this block is a view at
    byte 2048: the words at 0, request stage of shape i at 16 + i, parts at 144 + i and 272 + i, then the shape count, {tokens, spans}
    per shape, and 8,192 bits: position mod 8,192 of every deferred tail. The sampling records move from 2048 to DRAFT_HEADER. The residual allocation holds the staged rows (maximum * ROW), the drafter features (maximum * hidden_row), the
    state between the parts (maximum * gen_ds4tail.CARRY_ROW) and 4096 bytes. The reads are issued in the drafted @epoch after the proposal.
Decoder tail once a prompt (gen_ds4tail; drafted packages, DS4_TAIL_ONCE): @encode_epoch marks the end position of every span whose
tail the target will defer. A span of fewer than 128 prompt tokens that starts at a marked position may need the stashed rows: its epoch
runs in the smallest prefill shape with room for 128 rows a span (gate_tail, through build_draft's shape override).
Read ahead (drafted packages, DS4_ENGRAM_AHEAD; 0 = the program without it): model.json asks for continuation_epochs 2, so the host hands
@encode_epoch the plan and the tokens of the epoch that would follow. That plan is only a hint here: it is never executed, and
@publish_epoch reports the first plan alone, which the host contract allows (the next turn plans the rest again). Its prompt tokens go
behind this epoch's tokens (AHEAD_META bytes of plan, then the ids); @llm_ds4_engram_ahead writes their read records and, after this epoch's
own reads, 8 bytes of every row are read into a sink nobody reads. So the next epoch finds its rows in the page cache, and a wrong hint costs time only.
The epoch joins those reads at its end, because the next one writes the same record lists.
usage: ds4_engram.py PACKAGE TOKENIZER
"""
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "x3k"))
import gen_engram  # noqa: E402
import gen_x3mm16  # noqa: E402
import gen_ds4tail  # noqa: E402
import gen_ds4  # noqa: E402

KEYS = ("layers.1.engram.embed.weight", "layers.1.engram.embed.scale", "layers.14.engram.embed.weight", "layers.14.engram.embed.scale")
PART_ROOTS = ("llm_ds4_part0", "llm_ds4_part1")
REQ_SLOT, CKPT_SLOT, PART_SLOTS = 128, 256, (384, 512)
STAGE_SLOTS = 640
HEADER = 128 + 4 * STAGE_SLOTS
DRAFT_SLOTS = 400 + 1 + 256 + 256
DRAFT_HEADER_OLD, DRAFT_HEADER, DRAFT_AT = 2048, (2048 + 4 * DRAFT_SLOTS + 63) // 64 * 64, 2048
SHAPES_AT, MARKS_AT = DRAFT_AT + 4 * 400, DRAFT_AT + 4 * (400 + 1 + 256)
AHEAD = os.environ.get("DS4_ENGRAM_AHEAD", "1") != "0"
AHEAD_META, AHEAD_SPANS, AHEAD_MIN = 1024, 28, 64
AHEAD_PLAN = (DRAFT_AT + 4 * DRAFT_SLOTS + 7) // 8 * 8   # 3 transfer records, then words {stage, two request-root ordinals, sink ordinal, verify, hinted tokens}
AHEAD_AT = AHEAD_PLAN + 3 * 40
if AHEAD:
    DRAFT_HEADER = (AHEAD_AT + 4 * 6 + 63) // 64 * 64


class Layout:
    """Where the Engram stage block lives: `at` None = the stage table itself (plain), else a view at that control byte."""

    def __init__(self, drafted):
        self.drafted = drafted
        if drafted:
            self.at, self.slots, self.req, self.ck, self.parts = DRAFT_AT, DRAFT_SLOTS, 16, 0, (144, 272)
        else:
            self.at, self.slots, self.req, self.ck, self.parts = None, STAGE_SLOTS, REQ_SLOT, CKPT_SLOT, PART_SLOTS

    def view(self, buf, plain_origin, indent="  "):
        if self.at is None:
            return f"{indent}%eng_slots = buffer.view {buf}[{plain_origin}] : buffer -> view<{self.slots}xi32>\n"
        return (f"{indent}%eng_at = index.constant {self.at} : offset\n"
                f"{indent}%eng_slots = buffer.view {buf}[%eng_at] : buffer -> view<{self.slots}xi32>\n")


def sub1(text, old, new, what):
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"ds4_engram: {what}: expected one match, found {n}")
    return text.replace(old, new)


def patch_llm(llm, tmap_bytes, ipad, ahead):
    shared = None
    for root in ("llm_advance", "llm_verify"):
        m = re.search(r"command\.def public @" + root + r"\(\).*?\n}\n", llm, re.S)
        if not m:
            continue
        *front, last = gen_ds4.split_parts(m.group(0), PART_ROOTS)
        if shared not in (None, front):
            raise SystemExit("ds4_engram: the advance and verify programs differ before layer 14")
        llm = llm[:m.start()] + ("" if shared else "\n".join(front) + "\n") + last + llm[m.end():]
        shared = front
    return llm + f'''
// DS4 Engram: the epoch's file-read requests (a list per Engram layer), consumed by experimental.hal.file read_indirect.
command.def public @llm_ds4_engram_requests() launch(%weights: buffer, %residual: buffer, %metadata: buffer, %origins: buffer, %arena: buffer, %tokens: buffer, %requests0: buffer, %requests1: buffer) {{
  %t = config.get @llm.tokens : index
  %tmap = command.parameter %weights, "engram.tmap" : view<{tmap_bytes}xi8>
  %ipad = index.constant {ipad} : index
  %histoff = index.constant {gen_ds4.HISTOFF} : index
  kernel.launch @ds4_engram_req[%t](%residual, %metadata, %origins, %arena, %tokens, %requests0, %requests1, %tmap, %t, %ipad, %histoff) : [index](buffer, buffer, buffer, buffer, buffer, buffer, buffer, view<{tmap_bytes}xi8>, index, index, index)
  command.return
}}
''' + (ahead_llm(tmap_bytes, ipad) if ahead else "")


def ahead_llm(tmap_bytes, ipad):
    return gen_engram.req(ahead=True) + f'''
// DS4 Engram read ahead: the same requests for the hinted tokens, which follow this epoch's token slots.
command.def public @llm_ds4_engram_ahead() launch(%weights: buffer, %origins: buffer, %arena: buffer, %tokens: buffer, %requests0: buffer, %requests1: buffer) {{
  %t = config.get @llm.tokens : index
  %tmap = command.parameter %weights, "engram.tmap" : view<{tmap_bytes}xi8>
  %ipad = index.constant {ipad} : index
  %histoff = index.constant {gen_ds4.HISTOFF} : index
  %word = index.constant 4 : offset %meta_bytes = index.constant {AHEAD_META} : offset
  %meta_at = index.scale %t, %word : index, offset -> offset
  %ids_at = index.add %meta_at, %meta_bytes : offset
  %meta = buffer.view %tokens[%meta_at] : buffer -> view<{AHEAD_META}xi8>
  %ids = buffer.view %tokens[%ids_at] : buffer -> view<[%t]xi32>
  kernel.launch @ds4_engram_ahead[%t](%meta, %origins, %arena, %ids, %requests0, %requests1, %tmap, %t, %ipad, %histoff) : [index](view<{AHEAD_META}xi8>, buffer, buffer, view<[%t]xi32>, buffer, buffer, view<{tmap_bytes}xi8>, index, index, index)
  command.return
}}
'''


def patch_storage(storage, lay):
    gen_ds4.DRAFTED = lay.drafted
    place = f"  %eng_scratch = scalar.constant {sum(gen_ds4.scratch_place())} : i64\n"
    if lay.drafted:
        old = "  %residual_bytes = scalar.muli %maximum, %hidden_row : i64\n"
        new = (f"  %eng_row = scalar.constant {gen_engram.ROW + gen_ds4tail.CARRY_ROW} : i64\n  %eng_staged = scalar.addi %hidden_row, %eng_row : i64\n"
               f"  %eng_main = scalar.muli %maximum, %eng_staged : i64\n  %eng_pad = scalar.constant {4096 + gen_ds4tail.CARRY_BYTES} : i64\n"
               "  %eng_own = scalar.addi %eng_main, %eng_pad : i64\n" + place + "  %residual_bytes = scalar.maxui %eng_own, %eng_scratch : i64\n")
        storage = sub1(storage, old, new, "drafted residual size")
        if AHEAD:
            storage = sub1(storage, "  func.call @allocation(%allocations, %c4, %token_bytes, %c0_i64) : (buffer, index, i64, i64)\n",
                           f"  %eng_hint = scalar.constant {AHEAD_META} : i64\n  %eng_ids = scalar.addi %token_bytes, %token_bytes : i64\n  %eng_tokens = scalar.addi %eng_ids, %eng_hint : i64\n"
                           "  func.call @allocation(%allocations, %c4, %eng_tokens, %c0_i64) : (buffer, index, i64, i64)\n", "token allocation")
        return storage
    old = "  func.call @allocation(%allocations, %c0, %residual_bytes, %c0_i64) : (buffer, index, i64, i64)\n"
    new = (f"  %eng_row = scalar.constant {gen_engram.ROW + gen_ds4tail.CARRY_ROW} : i64\n  %eng_bytes0 = scalar.muli %maximum, %eng_row : i64\n"
           f"  %eng_pad = scalar.constant {4096 + gen_ds4tail.CARRY_BYTES} : i64\n  %eng_own = scalar.addi %eng_bytes0, %eng_pad : i64\n" + place + "  %eng_bytes = scalar.maxui %eng_own, %eng_scratch : i64\n"
           "  func.call @allocation(%allocations, %c0, %eng_bytes, %c0_i64) : (buffer, index, i64, i64)\n")
    return sub1(storage, old, new, "residual allocation")


def patch_prepare(prep, lay):
    if lay.drafted:
        prep = sub1(prep, f"  %control_bytes = index.constant {DRAFT_HEADER_OLD} : offset\n",
                    f"  %control_bytes = index.constant {DRAFT_HEADER} : offset\n", "control header size")
    else:
        prep = sub1(prep, "  %stage_slots = index.constant 128 : index\n", f"  %stage_slots = index.constant {STAGE_SLOTS} : index\n",
                    "stage table size")
    prep = sub1(prep, 'func.decl import("prepare") @source_scope(%scope: buffer) -> (i32)\n',
                'func.decl import("prepare") @source_scope(%scope: buffer) -> (i32)\n\n'
                'func.decl import("prepare", "host_storage") @eng_declare_requests(%bytes: i64, %alignment: i64) -> (i32)\n\n'
                '// "llm_ds4_engram_requests", then the front parts of the target\nglobal.rodata.def @eng_root = bytes("' + b"llm_ds4_engram_requests".hex() + '")\n'
                + "".join(f'global.rodata.def @eng_{r[-5:]} = bytes("{r.encode().hex()}")\n' for r in PART_ROOTS + (("llm_ds4_engram_ahead",) if lay.drafted and AHEAD else ())),
                "prepare imports")
    old = "  %smaller = scalar.cmpi ult, %maximum, %prefill : i64\n"
    where = "stage slot" if lay.at is None else f"control byte {lay.at} slot"
    stages = [f"""    %eng_root{k} = global.load @eng_{name} : buffer
    %tag_off{k} = scalar.constant {1000 * (k + 1)} : i64 %etag{k} = scalar.addi %tag0, %tag_off{k} : i64
    %rstage{k} = func.call @stage(%eng_root{k}, %etag{k}) : (buffer, i64) -> (i32)
""" + "".join(f"    func.call @config_i64(%rstage{k}, %{key}_key, %{key}) : (i32, buffer, i64)\n" for key in ("context", "pool", "tokens", "spans"))
              + f"""    func.call @parameter(%rstage{k}, %c0_i32, %c0_source, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)
    %eng_base{k} = index.constant {at} : index %slot{k} = index.add %eng_base{k}, %i : index
    view.store %rstage{k}, %eng_slots[%slot{k}] : i32, view<{lay.slots}xi32>
""" for k, (name, at) in enumerate((("root", lay.req), ("part0", lay.parts[0]), ("part1", lay.parts[1])))]
    shapes = ""
    if lay.drafted:
        shapes = f"""    %eng_sh_t = scalar.trunci %tokens : i64 to i32 %eng_sh_s = scalar.trunci %spans : i64 to i32
    %eng_sh_b = index.constant {(SHAPES_AT - DRAFT_AT) // 4 + 1} : index %eng_sh_2 = index.constant 2 : index %eng_sh_i = index.madd %i, %eng_sh_2, %eng_sh_b : index %eng_sh_j = index.add %eng_sh_i, %c1 : index
    view.store %eng_sh_t, %eng_slots[%eng_sh_i] : i32, view<{lay.slots}xi32>
    view.store %eng_sh_s, %eng_slots[%eng_sh_j] : i32, view<{lay.slots}xi32>
    %eng_sh_n = index.add %i, %c1 : index %eng_sh_n32 = index.cast %eng_sh_n : index to i32
    view.store %eng_sh_n32, %eng_slots[{(SHAPES_AT - DRAFT_AT) // 4}] : i32, view<{lay.slots}xi32>
"""
    new = f'''  // DS4 Engram: per packing shape a request stage at {where} {lay.req} + i and the front parts of the target; checkpoint, request roots
  // from slot {lay.ck}
{lay.view("%state", "%header_bytes").rstrip(chr(10))}
  scf.for %i = [%c0 to %count step %c1] {{
    %tokens = view.load %shape_view[%i, 0] : view<[%count]x2xi64> -> i64
    %spans = view.load %shape_view[%i, 1] : view<[%count]x2xi64> -> i64
    %tag0 = index.cast %i : index to i64
{"".join(stages)}{shapes}  }}
  %eng_record = scalar.constant 64 : i64
  %eng_per_token = scalar.constant {gen_engram.NREC * 64} : i64
  %eng_records = scalar.muli %maximum, %eng_per_token : i64
  %eng_bytes = scalar.addi %eng_records, %eng_record : i64
  %eng_ordinal0 = func.call @eng_declare_requests(%eng_bytes, %eng_record) : (i64, i64) -> (i32)
  %eng_ordinal1 = func.call @eng_declare_requests(%eng_bytes, %eng_record) : (i64, i64) -> (i32)
  view.store %checkpoint, %eng_slots[{lay.ck}] : i32, view<{lay.slots}xi32>
  view.store %eng_ordinal0, %eng_slots[{lay.ck + 1}] : i32, view<{lay.slots}xi32>
  view.store %eng_ordinal1, %eng_slots[{lay.ck + 2}] : i32, view<{lay.slots}xi32>
'''
    if lay.drafted and AHEAD:
        new += f'''  // read ahead: one request stage of the largest shape, its two request roots and the sink
  %eng_aroot = global.load @eng_ahead : buffer
  %eng_atag = scalar.constant 4000 : i64
  %eng_astage = func.call @stage(%eng_aroot, %eng_atag) : (buffer, i64) -> (i32)
  func.call @config_i64(%eng_astage, %context_key, %context) : (i32, buffer, i64)
  func.call @config_i64(%eng_astage, %pool_key, %pool) : (i32, buffer, i64)
  func.call @config_i64(%eng_astage, %tokens_key, %maximum) : (i32, buffer, i64)
  func.call @config_i64(%eng_astage, %spans_key, %span_capacity) : (i32, buffer, i64)
  func.call @parameter(%eng_astage, %c0_i32, %c0_source, %checkpoint, %policy) : (i32, i32, i32, i32, buffer)
  %eng_sink_row = scalar.constant {gen_engram.AHEAD_ROW} : i64
  %eng_sink_bytes = scalar.muli %maximum, %eng_sink_row : i64
  %eng_aordinal0 = func.call @eng_declare_requests(%eng_bytes, %eng_record) : (i64, i64) -> (i32)
  %eng_aordinal1 = func.call @eng_declare_requests(%eng_bytes, %eng_record) : (i64, i64) -> (i32)
  %eng_sink = func.call @eng_declare_requests(%eng_sink_bytes, %eng_record) : (i64, i64) -> (i32)
  %eng_ahead_at = index.constant {AHEAD_AT} : offset
  %eng_ahead = buffer.view %state[%eng_ahead_at] : buffer -> view<6xi32>
  view.store %eng_astage, %eng_ahead[0] : i32, view<6xi32>
  view.store %eng_aordinal0, %eng_ahead[1] : i32, view<6xi32>
  view.store %eng_aordinal1, %eng_ahead[2] : i32, view<6xi32>
  view.store %eng_sink, %eng_ahead[3] : i32, view<6xi32>
'''
    return sub1(prep, old, new + old, "prepare request stages")


DECLS = '''type.decl import("hal", "buffer") @HalBuffer
type.decl import("hal", "fence") @HalFence
type.decl import("hal", "file") @HalFile
'''


def gate_tail():
    """Text of @ds4_tail_shape: marks the tails this epoch defers and returns the override word (shape + 1 | verify stage << 8) of an epoch
    that needs the stash of an earlier one, 0 for none."""
    return f'''
func.def @ds4_tail_shape(%control_state: buffer, %plan: buffer, %spans: index) -> (i32) {{
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %c2 = index.constant 2 : index %o0 = index.constant 0 : offset
  %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32 %i5 = scalar.constant 5 : i32 %i8 = scalar.constant 8 : i32 %i31 = scalar.constant 31 : i32
  %tail = scalar.constant {gen_ds4tail.TAIL} : i32 %mod = scalar.constant 8191 : i32 %i64 = scalar.constant 64 : i32
  %extent = func.call @plan_capacity(%plan) : (buffer) -> (index)
  %records = buffer.view %plan[%o0] : buffer -> view<[%extent]x9xi32>
  %marks_at = index.constant {MARKS_AT} : offset %marks = buffer.view %control_state[%marks_at] : buffer -> view<256xi32>
  %rows, %need = scf.for %s = [%c0 to %spans step %c1](%sum = %i0 : i32, %any = %i0 : i32) -> (i32, i32) {{
    %sb = index.assume %s [lt(%s, %extent)] : index
    %len = view.load %records[%sb, 0] : view<[%extent]x9xi32> -> i32 %pos = view.load %records[%sb, 1] : view<[%extent]x9xi32> -> i32
    %flags = view.load %records[%sb, 6] : view<[%extent]x9xi32> -> i32 %credit = view.load %records[%sb, 7] : view<[%extent]x9xi32> -> i32
    %pw = scalar.andi %pos, %mod : i32 %pq = scalar.shrui %pw, %i5 : i32 %pi_b = scalar.assume %pq [range(%pq, 0, 255)] : i32 %pi = index.cast %pi_b : i32 to index
    %pb = scalar.andi %pw, %i31 : i32 %word = view.load %marks[%pi] : view<256xi32> -> i32 %bit = scalar.shrui %word, %pb : i32 %set1 = scalar.andi %bit, %i1 : i32
    %marked = scalar.cmpi ne, %set1, %i0 : i32 %short = scalar.cmpi slt, %len, %tail : i32 %later = scalar.cmpi sgt, %pos, %i0 : i32 %prompt = scalar.cmpi eq, %credit, %i0 : i32
    %n0 = scalar.andi %marked, %short : i1 %n1 = scalar.andi %n0, %later : i1 %wants = scalar.andi %n1, %prompt : i1
    %own = scalar.minsi %len, %tail : i32 %mine = scf.select %wants, %tail, %own : i32 %sum_n = scalar.addi %sum, %mine : i32
    %w32 = scalar.extui %wants : i1 to i32 %any_n = scalar.ori %any, %w32 : i32
    %sel = scalar.andi %flags, %i1 : i32 %inner = scalar.cmpi eq, %sel, %i0 : i32 %long = scalar.cmpi sge, %len, %tail : i32
    %d0 = scalar.andi %inner, %long : i1 %defers = scalar.andi %d0, %prompt : i1
    scf.if %defers {{
      %end = scalar.addi %pos, %len : i32 %ew = scalar.andi %end, %mod : i32 %eq = scalar.shrui %ew, %i5 : i32 %ei_b = scalar.assume %eq [range(%eq, 0, 255)] : i32 %ei = index.cast %ei_b : i32 to index
      %eb = scalar.andi %ew, %i31 : i32 %em = scalar.shli %i1, %eb : i32 %eo = view.load %marks[%ei] : view<256xi32> -> i32 %en = scalar.ori %eo, %em : i32
      view.store %en, %marks[%ei] : i32, view<256xi32>
    }}
    scf.yield %sum_n, %any_n : i32, i32
  }}
  %needs = scalar.cmpi ne, %need, %i0 : i32
  %word = scf.if %needs -> (i32) {{
    %total = scf.for %s = [%c0 to %spans step %c1](%sum = %i0 : i32) -> (i32) {{
      %sb = index.assume %s [lt(%s, %extent)] : index %len = view.load %records[%sb, 0] : view<[%extent]x9xi32> -> i32 %sum_n = scalar.addi %sum, %len : i32
      scf.yield %sum_n : i32
    }}
    %floor0 = scalar.maxsi %rows, %total : i32 %floor = scalar.maxsi %floor0, %i64 : i32 %spans32 = index.cast %spans : index to i32
    %count_at = index.constant {SHAPES_AT} : offset %count_v = buffer.view %control_state[%count_at] : buffer -> view<1xi32> %count32 = view.load %count_v[0] : view<1xi32> -> i32
    %count_b = scalar.assume %count32 [range(%count32, 0, 128)] : i32 %count = index.cast %count_b : i32 to index
    %shapes_at = index.constant {SHAPES_AT + 4} : offset %shapes = buffer.view %control_state[%shapes_at] : buffer -> view<128x2xi32>
    %best, %size = scf.for %i = [%c0 to %count step %c1](%b = %i0 : i32, %z = %i0 : i32) -> (i32, i32) {{
      %ib = index.assume %i [range(%i, 0, 127)] : index
      %st = view.load %shapes[%ib, 0] : view<128x2xi32> -> i32 %ss = view.load %shapes[%ib, 1] : view<128x2xi32> -> i32
      %f0 = scalar.cmpi sge, %st, %floor : i32 %f1 = scalar.cmpi sge, %ss, %spans32 : i32 %fits = scalar.andi %f0, %f1 : i1
      %none = scalar.cmpi eq, %b, %i0 : i32 %less = scalar.cmpi slt, %st, %z : i32 %better = scalar.ori %none, %less : i1 %take = scalar.andi %fits, %better : i1
      %n = index.add %i, %c1 : index %n32 = index.cast %n : index to i32
      %b_n = scf.select %take, %n32, %b : i32 %z_n = scf.select %take, %st, %z : i32
      scf.yield %b_n, %z_n : i32, i32
    }}
    %found = scalar.cmpi ne, %best, %i0 : i32
    %tag = scf.if %found -> (i32) {{
      %bi0 = scalar.subi %best, %i1 : i32 %bi_b = scalar.assume %bi0 [range(%bi0, 0, 127)] : i32 %bi = index.cast %bi_b : i32 to index
      %verify_at = index.constant 640 : offset %verify = buffer.view %control_state[%verify_at] : buffer -> view<128xi32> %stage = view.load %verify[%bi] : view<128xi32> -> i32
      %high = scalar.shli %stage, %i8 : i32 %w = scalar.ori %high, %best : i32
      scf.yield %w : i32
    }} else {{
      scf.yield %i0 : i32
    }}
    scf.yield %tag : i32
  }} else {{
    scf.yield %i0 : i32
  }}
  func.return %word : i32
}}

'''


def ahead_hint():
    """Text of @ds4_first_plan (known inputs and whether any span verifies, of the first plan alone) and @ds4_ahead_hint (the hinted prompt
    tokens behind the epoch's own, and the transfer plan that uploads them)."""
    return f'''
func.def @ds4_first_plan(%plan: buffer, %count: i32) -> (i32, i32) {{
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %o0 = index.constant 0 : offset %i0 = scalar.constant 0 : i32
  %extent = func.call @plan_capacity(%plan) : (buffer) -> (index)
  %records = buffer.view %plan[%o0] : buffer -> view<[%extent]x9xi32>
  %count_b = scalar.assume %count [range(%count, 1, 8192)] : i32 %spans = index.cast %count_b : i32 to index
  %known, %verify = scf.for %s = [%c0 to %spans step %c1](%sum = %i0 : i32, %any = %i0 : i32) -> (i32, i32) {{
    %sb = index.assume %s [lt(%s, %extent)] : index
    %n = view.load %records[%sb, 5] : view<[%extent]x9xi32> -> i32 %credit = view.load %records[%sb, 7] : view<[%extent]x9xi32> -> i32
    %sum_n = scalar.addi %sum, %n : i32 %any_n = scalar.ori %any, %credit : i32
    scf.yield %sum_n, %any_n : i32, i32
  }}
  func.return %known, %verify : i32, i32
}}

func.def @ds4_ahead_hint(%control_state: buffer, %plan: buffer, %inputs: buffer, %first_count: i32, %next_count: i32, %tokens: buffer) -> (i32) {{
  %c0 = index.constant 0 : index %c1 = index.constant 1 : index %o0 = index.constant 0 : offset
  %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32 %word = index.constant 4 : offset
  %layout_at = index.constant 88 : offset %layout = buffer.view %control_state[%layout_at] : buffer -> view<5xi64>
  %maximum64 = view.load %layout[0] : view<5xi64> -> i64 %maximum = index.cast %maximum64 : i64 to index
  %meta_at = index.scale %maximum, %word : index, offset -> offset
  %meta_bytes = index.constant {AHEAD_META} : offset %ids_at = index.add %meta_at, %meta_bytes : offset
  buffer.fill %i0, %tokens[%meta_at], %meta_bytes : i32
  %head = buffer.view %tokens[%meta_at] : buffer -> view<4xi32>
  %o16 = index.constant 16 : offset %hints_at = index.add %meta_at, %o16 : offset
  %hints = buffer.view %tokens[%hints_at] : buffer -> view<{AHEAD_SPANS}x9xi32>
  %extent = func.call @plan_capacity(%plan) : (buffer) -> (index)
  %records = buffer.view %plan[%o0] : buffer -> view<[%extent]x9xi32>
  %first_b = scalar.assume %first_count [range(%first_count, 1, 8192)] : i32 %first = index.cast %first_b : i32 to index
  %next_b = scalar.assume %next_count [range(%next_count, 0, 8192)] : i32 %next = index.cast %next_b : i32 to index
  %total, %kept = scf.for %s = [%c0 to %next step %c1](%sum = %i0 : i32, %at = %i0 : i32) -> (i32, i32) {{
    %r0 = index.add %first, %s : index %r = index.assume %r0 [lt(%r0, %extent)] : index
    %n = view.load %records[%r, 5] : view<[%extent]x9xi32> -> i32 %credit = view.load %records[%r, 7] : view<[%extent]x9xi32> -> i32
    %limit = scalar.constant {AHEAD_SPANS} : i32
    %k0 = scalar.cmpi sgt, %n, %i0 : i32 %k1 = scalar.cmpi eq, %credit, %i0 : i32 %k2 = scalar.cmpi slt, %at, %limit : i32
    %k3 = scalar.andi %k0, %k1 : i1 %keep = scalar.andi %k3, %k2 : i1
    %sum_n, %at_n = scf.if %keep -> (i32, i32) {{
      %pos = view.load %records[%r, 1] : view<[%extent]x9xi32> -> i32 %row = view.load %records[%r, 3] : view<[%extent]x9xi32> -> i32
      %begin = view.load %records[%r, 4] : view<[%extent]x9xi32> -> i32 %owner = view.load %records[%r, 8] : view<[%extent]x9xi32> -> i32
      %owner_b = scalar.assume %owner [range(%owner, 0, 8191)] : i32 %owner_i = index.cast %owner_b : i32 to index
      %o = index.assume %owner_i [lt(%owner_i, %extent)] : index
      %before = view.load %records[%o, 0] : view<[%extent]x9xi32> -> i32 %start = scalar.addi %pos, %before : i32
      %h_b = scalar.assume %at [range(%at, 0, {AHEAD_SPANS - 1})] : i32 %h = index.cast %h_b : i32 to index
      view.store %n, %hints[%h, 0] : i32, view<{AHEAD_SPANS}x9xi32>
      view.store %start, %hints[%h, 1] : i32, view<{AHEAD_SPANS}x9xi32>
      view.store %row, %hints[%h, 3] : i32, view<{AHEAD_SPANS}x9xi32>
      view.store %sum, %hints[%h, 4] : i32, view<{AHEAD_SPANS}x9xi32>
      %begin_b = scalar.assume %begin [range(%begin, 0, 16384)] : i32 %begin_i = index.cast %begin_b : i32 to index %from = index.scale %begin_i, %word : index, offset -> offset
      %sum_b = scalar.assume %sum [range(%sum, 0, 8192)] : i32 %sum_i = index.cast %sum_b : i32 to index %to0 = index.scale %sum_i, %word : index, offset -> offset
      %to = index.add %ids_at, %to0 : offset
      %n_b = scalar.assume %n [range(%n, 1, 8192)] : i32 %n_i = index.cast %n_b : i32 to index %bytes = index.scale %n_i, %word : index, offset -> offset
      buffer.copy %inputs[%from], %tokens[%to], %bytes
      %sum_k = scalar.addi %sum, %n : i32 %at_k = scalar.addi %at, %i1 : i32
      scf.yield %sum_k, %at_k : i32, i32
    }} else {{
      scf.yield %sum, %at : i32, i32
    }}
    scf.yield %sum_n, %at_n : i32, i32
  }}
  view.store %kept, %head[0] : i32, view<4xi32>
  %least = scalar.constant {AHEAD_MIN} : i32 %worth = scalar.cmpi sge, %total, %least : i32
  %hinted = scf.select %worth, %total, %i0 : i32
  scf.if %worth {{
    %plan_at = index.constant {AHEAD_PLAN} : offset %own_at = index.constant 8 : offset %own_bytes = index.constant 80 : offset
    buffer.copy %control_state[%own_at], %control_state[%plan_at], %own_bytes
    %transfers = buffer.view %control_state[%plan_at] : buffer -> view<3x5xi64>
    %input = scalar.constant 1 : i64 %four = scalar.constant 4 : i64 %meta64 = scalar.constant {AHEAD_META} : i64
    %at64 = scalar.muli %maximum64, %four : i64 %total64 = scalar.extui %total : i32 to i64 %ids64 = scalar.muli %total64, %four : i64 %length = scalar.addi %ids64, %meta64 : i64
    view.store %input, %transfers[2, 0] : i64, view<3x5xi64>
    view.store %at64, %transfers[2, 1] : i64, view<3x5xi64>
    view.store %input, %transfers[2, 2] : i64, view<3x5xi64>
    view.store %at64, %transfers[2, 3] : i64, view<3x5xi64>
    view.store %length, %transfers[2, 4] : i64, view<3x5xi64>
  }}
  func.return %hinted : i32
}}

'''


ENCODE_ARGS = ("%control_state: buffer, %plan: buffer, %inputs: buffer, %media_plan: buffer, %first_count: i32, %next_count: i32, %input_count: i32, "
               "%first_media_count: i32, %next_media_count: i32, %first_packet_capacity: i32, %next_packet_capacity: i32, %eos: i32, %metadata: buffer, %tokens: buffer")


def ahead_control(control):
    """The first plan alone goes through the drafted @encode_epoch, as without a continuation; the host's verify operand and its output credit
    (both widened by the continuation) are taken back from the plan."""
    control = sub1(control, "func.def public @encode_epoch(", ahead_hint() + "func.def @ds4_encode_epoch(", "encode_epoch")
    control = sub1(control, "    %credit_bits = scalar.shli %credit, %c8_i32 : i32\n",
                   "    %credit_width = view.load %requests[%sr, 0] : view<[%plan_extent]x9xi32> -> i32\n    %credit_own = scalar.minsi %credit, %credit_width : i32\n"
                   "    %credit_bits = scalar.shli %credit_own, %c8_i32 : i32\n", "output credit")
    control = sub1(control, "  %verify = scalar.cmpi ne, %verifies, %c0 : i32\n",
                   f"""  %eng_ahead_at = index.constant {AHEAD_AT} : offset
  %eng_ahead = buffer.view %control_state[%eng_ahead_at] : buffer -> view<6xi32>
  %eng_verifies = view.load %eng_ahead[4] : view<6xi32> -> i32
  %verify = scalar.cmpi ne, %eng_verifies, %c0 : i32
""", "epoch verify")
    for name, zero in (("verifies", "%c0_i32"), ("ver_pc", "%c0_pc")):
        control = sub1(control, f"  %{name} = scalar.cmpi ne, %verified, {zero} : i32\n",
                       f"""  %eng_ahead_at = index.constant {AHEAD_AT} : offset
  %eng_ahead = buffer.view %control_state[%eng_ahead_at] : buffer -> view<6xi32>
  %eng_verified = view.load %eng_ahead[4] : view<6xi32> -> i32
  %{name} = scalar.cmpi ne, %eng_verified, {zero} : i32
""", "publish verify")
    return control + f"""
// DS4 Engram read ahead: the continuation plan is a hint, the epoch is the first plan.
func.def public @encode_epoch({ENCODE_ARGS}) -> (i32, buffer, i64, i64) {{
  %known, %verify = func.call @ds4_first_plan(%plan, %first_count) : (buffer, i32) -> (i32, i32)
  %i0 = scalar.constant 0 : i32
  %count, %state, %begin, %length = func.call @ds4_encode_epoch(%control_state, %plan, %inputs, %media_plan, %first_count, %i0, %known, %first_media_count, %i0, %first_packet_capacity, %i0, %eos, %metadata, %tokens) : (buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, buffer, buffer) -> (i32, buffer, i64, i64)
  %continues = scalar.cmpi ne, %next_count, %i0 : i32
  %hinted = scf.if %continues -> (i32) {{
    %n = func.call @ds4_ahead_hint(%control_state, %plan, %inputs, %first_count, %next_count, %tokens) : (buffer, buffer, buffer, i32, i32, buffer) -> (i32)
    scf.yield %n : i32
  }} else {{
    scf.yield %i0 : i32
  }}
  %ahead_at = index.constant {AHEAD_AT} : offset
  %ahead = buffer.view %control_state[%ahead_at] : buffer -> view<6xi32>
  view.store %verify, %ahead[4] : i32, view<6xi32>
  view.store %hinted, %ahead[5] : i32, view<6xi32>
  %hints = scalar.cmpi ne, %hinted, %i0 : i32
  %plan_at = scalar.constant {AHEAD_PLAN} : i64 %plan_bytes = scalar.constant 120 : i64
  %own_begin = scf.select %hints, %plan_at, %begin : i64
  %own_length = scf.select %hints, %plan_bytes, %length : i64
  func.return %count, %control_state, %own_begin, %own_length : i32, buffer, i64, i64
}}
"""


def ahead_epoch(issue):
    """(after the request stage, after the epoch's reads, before the return) of the drafted @epoch."""
    stage = """  %eng_hinted = view.load %eng_ahead[5] : view<6xi32> -> i32
  %eng_hints = scalar.cmpi ne, %eng_hinted, %c0 : i32
  %eng_aordinal0 = view.load %eng_ahead[1] : view<6xi32> -> i32
  %eng_aordinal1 = view.load %eng_ahead[2] : view<6xi32> -> i32
  %eng_last = scf.if %eng_hints -> (i64) {
    %eng_astage = view.load %eng_ahead[0] : view<6xi32> -> i32
    %eng_aroot0 = func.call @eng_request_storage(%eng_aordinal0) : (i32) -> (ref<@HalBuffer>)
    %eng_aroot1 = func.call @eng_request_storage(%eng_aordinal1) : (i32) -> (ref<@HalBuffer>)
    %eng_areq0 = ref.borrow %eng_aroot0 : ref<@HalBuffer> -> ptr<@HalBuffer>
    %eng_areq1 = ref.borrow %eng_aroot1 : ref<@HalBuffer> -> ptr<@HalBuffer>
    %eng_awork = func.call @eng_execute_5(%eng_astage, %origins, %state, %tokens, %eng_areq0, %eng_areq1) : (i32, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>) -> (i64)
    ref.release %eng_aroot0 : ref<@HalBuffer>
    ref.release %eng_aroot1 : ref<@HalBuffer>
    scf.yield %eng_awork : i64
  } else {
    scf.yield %eng_work : i64
  }
"""
    shift = "".join(f"""    %eng_skew{k} = scalar.remui %eng_off{k}, %eng_c256 : i64 %eng_to{k} = scalar.subi %eng_c252, %eng_skew{k} : i64 %eng_shift{k} = scalar.minsi %eng_to{k}, %eng_c248 : i64
    %eng_aoff{k} = scalar.addi %eng_off{k}, %eng_shift{k} : i64 %eng_alen{k} = scalar.subi %eng_len{k}, %eng_shift{k} : i64
    view.store %eng_aoff{k}, %eng_fw[{2 * k}] : i64, view<8xi64>
    view.store %eng_alen{k}, %eng_fw[{2 * k + 1}] : i64, view<8xi64>
""" for k in (0, 2))
    reads = f"""  %eng_ahead_ready = scf.if %eng_hints -> (ref<@HalFence>) {{
    %eng_c256 = scalar.constant 256 : i64 %eng_c252 = scalar.constant 252 : i64 %eng_c248 = scalar.constant 248 : i64
{shift}    %eng_asink_at = view.load %eng_ahead[3] : view<6xi32> -> i32
    %eng_asink = func.call @eng_request_storage(%eng_asink_at) : (i32) -> (ref<@HalBuffer>)
    %eng_req2_root = func.call @eng_request_storage(%eng_aordinal0) : (i32) -> (ref<@HalBuffer>)
    %eng_req3_root = func.call @eng_request_storage(%eng_aordinal1) : (i32) -> (ref<@HalBuffer>)
    %eng_req2 = ref.borrow %eng_req2_root : ref<@HalBuffer> -> ptr<@HalBuffer>
    %eng_req3 = ref.borrow %eng_req3_root : ref<@HalBuffer> -> ptr<@HalBuffer>
    %eng_asink_ptr = ref.borrow %eng_asink : ref<@HalBuffer> -> ptr<@HalBuffer>
    view.store %eng_asink_ptr, %eng_bufs[0] : ptr<@HalBuffer>, view<1xptr<@HalBuffer>>
{issue(2, "%eng_ready1_ptr")}{issue(3, "%eng_ready2_ptr")}    ref.release %eng_ready2 : ref<@HalFence>
    ref.release %eng_asink : ref<@HalBuffer>
    ref.release %eng_req2_root : ref<@HalBuffer>
    ref.release %eng_req3_root : ref<@HalBuffer>
    scf.yield %eng_ready3 : ref<@HalFence>
  }} else {{
    %eng_none = ref.null : ref<@HalFence>
    scf.yield %eng_none : ref<@HalFence>
  }}
"""
    end = """  scf.if %eng_hints {
    %eng_ahead_ptr = ref.borrow %eng_ahead_ready : ref<@HalFence> -> ptr<@HalFence>
    func.call @eng_join(%eng_ahead_ptr) : (ptr<@HalFence>)
  }
  ref.release %eng_ahead_ready : ref<@HalFence>
"""
    return stage, reads, end


def patch_control(control, lay, vision=False):
    ahead = lay.drafted and AHEAD
    if lay.drafted and gen_ds4.TAIL_ONCE:
        old = "  view.store %flag_value, %flag_view[0] : i32, view<1xi32>\n"
        control = sub1(control, old, """  %tail_word = scf.if %gate -> (i32) {
    scf.yield %flag_value : i32
  } else {
    %tail_shape = func.call @ds4_tail_shape(%control_state, %plan, %spans) : (buffer, buffer, index) -> (i32)
    scf.yield %tail_shape : i32
  }
  view.store %tail_word, %flag_view[0] : i32, view<1xi32>
""", "shape override")
        control = sub1(control, "func.def public @encode_epoch(", gate_tail() + "func.def public @encode_epoch(", "encode_epoch")
    if ahead:
        control = ahead_control(control)
    if vision:
        sys.path.insert(0, str(HERE / "vision"))
        import deepseek
        control = deepseek.media_epoch(control, ENCODE_ARGS)
    control = DECLS + control.replace("hal.buffer", "ptr<@HalBuffer>")
    if lay.drafted:
        for name, want in (("header", 2), ("sampling_header", 1)):
            old = f"  %{name} = index.constant {DRAFT_HEADER_OLD} : offset\n"
            if control.count(old) != want:
                raise SystemExit(f"ds4_engram: drafted control: expected {want} x %{name} = {DRAFT_HEADER_OLD}, found {control.count(old)}")
            control = control.replace(old, f"  %{name} = index.constant {DRAFT_HEADER} : offset\n")
    else:
        n = control.count("index.constant 640 : offset")
        if n != 3:
            raise SystemExit(f"ds4_engram: control header: expected 3 sampling-header constants, found {n}")
        control = control.replace("index.constant 640 : offset", f"index.constant {HEADER} : offset")
        control = control.replace("follow the 640-byte control header", f"follow the {HEADER}-byte control header")
    control = sub1(control, 'func.decl import("runner") @execute_6(',
                   'func.decl import("runner", "fence") @eng_fence(%work: i64) -> (ref<@HalFence>)\n\n'
                   'func.decl import("runner", "join") @eng_join(%ready: ptr<@HalFence>)\n\n'
                   'func.decl import("runner", "execute_5") @eng_execute_5(%stage: i32, %b0: ptr<@HalBuffer>, %b1: ptr<@HalBuffer>, %b2: ptr<@HalBuffer>, %b3: ptr<@HalBuffer>, %b4: ptr<@HalBuffer>) -> (i64)\n\n'
                   'func.decl import("runner", "execute_7") @eng_execute_7(%stage: i32, %b0: ptr<@HalBuffer>, %b1: ptr<@HalBuffer>, %b2: ptr<@HalBuffer>, %b3: ptr<@HalBuffer>, %b4: ptr<@HalBuffer>, %b5: ptr<@HalBuffer>, %b6: ptr<@HalBuffer>) -> (i64)\n\n'
                   'func.decl import("storage", "buffer") @eng_request_storage(%ordinal: i32) -> (ref<@HalBuffer>)\n\n'
                   'func.decl import("parameters", "file") @eng_parameter_file(%source: i32, %key: buffer) -> (ref<@HalFile>, i64, i64)\n\n'
                   'func.decl import("experimental.hal.file", "read_indirect") @eng_read_indirect(%files: view<4xptr<@HalFile>> {access = read}, %file_windows: view<8xi64> {access = read}, %buffers: view<1xptr<@HalBuffer>> {access = read}, %buffer_windows: view<2xi64> {access = read}, %wait: ptr<@HalFence>, %records: ptr<@HalBuffer>, %records_offset: i64, %records_length: i64, %count: ptr<@HalBuffer>, %count_offset: i64) -> (ref<@HalFence>)\n\n'
                   'func.decl import("runner") @execute_6(', "control imports")
    if lay.drafted:
        anchor = "  %target = scf.if %verify -> (i64) {\n"
        m = re.search(r"func\.def public @epoch\(.*?\n" + re.escape(anchor), control, re.S)
        if not m:
            raise SystemExit("ds4_engram: no drafted @epoch target dispatch")
        shape = "%eff_index" if "  %eff_index = " in m.group(0) else "%shape_index"
        at = m.end() - len(anchor)
    else:
        anchor = "  %completion = func.call @execute_6(%stage, %residual, %metadata, %origins, %state, %tokens, %outputs)"
        shape, at = "%shape_index", control.index(anchor)
    files = []
    for k, key in enumerate(KEYS):
        files.append(f'''  %eng_key{k} = buffer.constant utf8("{key}") : buffer
  %eng_file{k}, %eng_off{k}, %eng_len{k} = func.call @eng_parameter_file(%eng_source, %eng_key{k}) : (i32, buffer) -> (ref<@HalFile>, i64, i64)
  %eng_fp{k} = ref.borrow %eng_file{k} : ref<@HalFile> -> ptr<@HalFile>
  view.store %eng_fp{k}, %eng_files[{k}] : ptr<@HalFile>, view<4xptr<@HalFile>>
  view.store %eng_off{k}, %eng_fw[{2 * k}] : i64, view<8xi64>
  view.store %eng_len{k}, %eng_fw[{2 * k + 1}] : i64, view<8xi64>''')
    rel = "\n".join(f"  ref.release %eng_file{k} : ref<@HalFile>" for k in range(len(KEYS)))
    words = f"view<{lay.slots}xi32>"

    def stage(name, at):
        return (f"  %eng_{name}_b = index.constant {at} : index %eng_{name}_i = index.add %eng_{name}_b, {shape} : index "
                f"%eng_{name} = view.load %eng_stages[%eng_{name}_i] : {words} -> i32\n")

    def part(k):
        return (f"  %eng_done{k} = func.call @eng_execute_5(%eng_part{k}, %residual, %metadata, %origins, %state, %tokens) : "
                "(i32, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>) -> (i64)\n")

    def issue(li, wait):
        return f"""  %eng_ready{li} = func.call @eng_read_indirect(%eng_files, %eng_fw, %eng_bufs, %eng_bw, {wait}, %eng_req{li}, %eng_rec, %eng_rlen, %eng_req{li}, %eng_c0) : (view<4xptr<@HalFile>>, view<8xi64>, view<1xptr<@HalBuffer>>, view<2xi64>, ptr<@HalFence>, ptr<@HalBuffer>, i64, i64, ptr<@HalBuffer>, i64) -> (ref<@HalFence>)
  %eng_ready{li}_ptr = ref.borrow %eng_ready{li} : ref<@HalFence> -> ptr<@HalFence>
"""

    def join(li):
        return f"""  func.call @eng_join(%eng_ready{li}_ptr) : (ptr<@HalFence>)
  ref.release %eng_ready{li} : ref<@HalFence>
"""
    astage, areads, aend = ahead_epoch(issue) if ahead else ("", "", "")
    if ahead:
        done = "  func.return %done : i64\n"
        if control.count(done, at) != 1:
            raise SystemExit("ds4_engram: no single return of the drafted @epoch")
        control = control[:at] + control[at:].replace(done, aend + done)
    order = part(0) + join(0) + part(1) + join(1) if os.environ.get("DS4_ENGRAM_OVERLAP", "1") != "0" else join(0) + join(1) + part(0) + part(1)
    read = f'''  // DS4 Engram: request records for this epoch's token slots, then one file read per Engram layer into the residual staging
  // region, joined before the part of the target that starts with that layer.
{lay.view("%control_state", "%stage_origin").replace("%eng_slots", "%eng_stages").rstrip(chr(10))}
{stage("stage", lay.req)}{stage("part0", lay.parts[0])}{stage("part1", lay.parts[1])}  %eng_source = view.load %eng_stages[{lay.ck}] : {words} -> i32
  %eng_ordinal0 = view.load %eng_stages[{lay.ck + 1}] : {words} -> i32
  %eng_ordinal1 = view.load %eng_stages[{lay.ck + 2}] : {words} -> i32
  %eng_requests0 = func.call @eng_request_storage(%eng_ordinal0) : (i32) -> (ref<@HalBuffer>)
  %eng_requests1 = func.call @eng_request_storage(%eng_ordinal1) : (i32) -> (ref<@HalBuffer>)
  %eng_req0 = ref.borrow %eng_requests0 : ref<@HalBuffer> -> ptr<@HalBuffer>
  %eng_req1 = ref.borrow %eng_requests1 : ref<@HalBuffer> -> ptr<@HalBuffer>
  %eng_work = func.call @eng_execute_7(%eng_stage, %residual, %metadata, %origins, %state, %tokens, %eng_req0, %eng_req1) : (i32, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>, ptr<@HalBuffer>) -> (i64)
{astage}  %eng_produced = func.call @eng_fence({"%eng_last" if ahead else "%eng_work"}) : (i64) -> (ref<@HalFence>)
  %eng_wait = ref.borrow %eng_produced : ref<@HalFence> -> ptr<@HalFence>
  %eng_files = view.alloca<private> : view<4xptr<@HalFile>>
  %eng_fw = view.alloca<private> : view<8xi64>
  %eng_bufs = view.alloca<private> : view<1xptr<@HalBuffer>>
  %eng_bw = view.alloca<private> : view<2xi64>
{chr(10).join(files)}
  view.store %residual, %eng_bufs[0] : ptr<@HalBuffer>, view<1xptr<@HalBuffer>>
  %eng_c0 = scalar.constant 0 : i64
  %eng_rest = scalar.constant -1 : i64
  view.store %eng_c0, %eng_bw[0] : i64, view<2xi64>
  view.store %eng_rest, %eng_bw[1] : i64, view<2xi64>
  %eng_layout_at = index.constant 88 : offset
  %eng_layout = buffer.view %control_state[%eng_layout_at] : buffer -> view<5xi64>
  %eng_maximum = view.load %eng_layout[0] : view<5xi64> -> i64
  %eng_rec = scalar.constant 64 : i64
  %eng_pt = scalar.constant {gen_engram.NREC * 64} : i64
  %eng_rlen = scalar.muli %eng_maximum, %eng_pt : i64
{issue(0, "%eng_wait")}{issue(1, "%eng_ready0_ptr")}{areads}  ref.release %eng_produced : ref<@HalFence>
{rel}
  ref.release %eng_requests0 : ref<@HalBuffer>
  ref.release %eng_requests1 : ref<@HalBuffer>
{order}'''
    return control[:at] + read + control[at:]


def main(pkg, tokenizer):
    p = Path(pkg) / "program"
    tm, ipad = gen_engram.tmap(tokenizer)
    llm = (p / "llm.loom").read_text()
    control = (p / "control.loom").read_text()
    lay = Layout("@plain_epoch(" in control)
    (p / "llm.loom").write_text(gen_x3mm16.place_grids(patch_llm(llm, tm.nbytes, ipad, lay.drafted and AHEAD)))
    (p / "storage.loom").write_text(patch_storage((p / "storage.loom").read_text(), lay))
    (p / "prepare.loom").write_text(patch_prepare((p / "prepare.loom").read_text(), lay))
    (p / "control.loom").write_text(patch_control(control, lay, (p / "vision_control.loom").exists()))
    for n in ("service.loom", "vision_control.loom"):
        if (p / n).exists():
            (p / n).write_text(DECLS + (p / n).read_text().replace("hal.buffer", "ptr<@HalBuffer>"))
    if lay.drafted and AHEAD:
        card = json.loads((Path(pkg) / "model.json").read_text())
        for preset in card["presets"].values():
            preset["execution"]["continuation_epochs"] = 2
        (Path(pkg) / "model.json").write_text(json.dumps(card, indent=1))
    print("ds4_engram: patched", pkg + (" (drafted)" if lay.drafted else ""))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
