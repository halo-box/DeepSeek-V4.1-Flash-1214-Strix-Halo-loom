"""DeepSeek-V4.1-Flash (arch "ds4") for gen_llm.py's trunk, plugged in through the NemoChonk hooks (gen_llm imports this
module as gen_nemochonk when cfg arch == "ds4"). Kernels live in ../x3k (EXL3 linears, MoE, attention, pointwise).

Residual: %x = [t][4][5120] f32 (S = 4 hyper-connection streams). Per layer:
  mixa = hc_mix(x, hc_attn); h = hc_pre(x, prev mixf | identity) * attn_norm; y = attention(h); x = hc_post(x, y, mixa)
  mixf = hc_mix(x, hc_ffn);  h = hc_pre(x, mixa) * ffn_norm; router; y = moe(h); x = hc_post(x, y, mixf)
Head: h = hc_pre(x, last mixf) * norm -> EXL3 head (6 bpw) into the trunk's logits / partials (head_rewrite).
Weights: Mia's EXL3 quant files + ds4-moe.safetensors (packed experts) + ds4-aux.safetensors (RoPE tables), tensors by name;
cfg["tensors"][name]["bytes"] gives each parameter's byte size.
Per-row slot (trunk recurrent slot): window ring 40 x 256 x RING_ROW at RINGOFF (pos % 256, window 128), compressor pending
rings (8 pairs per source) at PENDOFF, Engram history at HISTOFF, the tail's stash (gen_ds4tail.STASHOFF), the drafter's window ring
(gen_ds4_draft.WINDOW_AT).
Not yet: Engram (layers 1, 14), fork copy of the row slot, indexer long path (> 512 visible entries), DSpark.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
X3K = os.path.join(os.path.dirname(HERE), "x3k")
if X3K not in sys.path:
    sys.path.insert(0, X3K)

import ds4_block  # noqa: E402
import gen_ds4_draft  # noqa: E402
import gen_ds4tail  # noqa: E402
import gen_ds4vl  # noqa: E402
import gen_engram  # noqa: E402
import gen_moeq  # noqa: E402

DRAFTED = False
VISION = None   # the id that stands for an image row (cfg["vision"]["image_token"]) in a build with image input (x3k/gen_ds4vl.py)
_TENS = None
from gen_ds4attn import PACKED, PEND, RING, RING_ROW  # noqa: E402
import gen_ds4kv  # noqa: E402

S = 4
MOE_R = None
H, V = 5120, 129280
RINGOFF = 0
PENDOFF = 40 * RING * RING_ROW
HISTOFF = PENDOFF + 4 * PEND * 4096
TAIL_ONCE = os.environ.get("DS4_TAIL_ONCE", "1") != "0"   # the decoder tail once a prompt (gen_ds4tail's stash), not once an epoch
assert HISTOFF == gen_ds4tail.HISTOFF
SLOT_BYTES = ((gen_ds4_draft.WINDOW_AT + gen_ds4_draft.WINDOW_BYTES if PACKED else gen_ds4tail.STASHOFF + gen_ds4tail.STASH_BYTES if TAIL_ONCE else HISTOFF + 64) + 65535) // 65536 * 65536
DECODER = 20   # the last KV source: from its attention on, prefill epochs run the spans' tails only (gen_ds4tail.py)
PLANE_OF = gen_ds4kv.COMP_AT if PACKED else {2: 1, 8: 2, 14: 3, 20: 0}
KEY_OF = gen_ds4kv.KEY_AT if PACKED else {s: j * 256 for j, s in enumerate((2, 8, 14, 20))}
# cache pages: one plane of packed pages (gen_ds4kv.py), or six planes of 1,024 B a position
CACHE_BYTES, CACHE_PLANES = (gen_ds4kv.POSITION_BYTES, 1) if PACKED else (1024, 6)
ENGRAM_ROW = 12672
MOE_ROWB = gen_moeq.CAP * gen_moeq.ROW_BYTES
AT = ds4_block.STRIP
# Scratch of the prefill shapes (t >= 64): phases of one allocation that are never live together, each a list of
# (buffer, bytes an epoch row, bytes a strip row, bytes); a row count is rounded up to 64, a strip has at most AT rows.
LINEAR = [("xr", 0, 8192 * 2, 0), ("part", 0, 32768 * 4, 0)]
# The state between two layers lives in the residual allocation, after the staged Engram rows and the drafter's features: the target is
# three command programs (PARTS, ds4_engram.py) that each have their own scratch. Layout: gen_ds4tail.residual_lines.
PARTS = (1, 14)        # layers that start a program: the Engram rows of these layers are read while the programs before them run
KEPT = [("sel", 512 * 4, 0, 0), ("mixa", 32 * 4, 0, 0), ("mixid", 32 * 4, 0, 0), ("hdots", 4 * 32 * 4, 0, 0), ("rsc", 384 * 4, 0, 0),
        ("ridx", 6 * 4, 0, 0), ("rwts", 6 * 4, 0, 0)]
PHASES = {"attn": LINEAR + [("qa", 1280 * 4, 0, 0), ("qr", 1280 * 4, 0, 0), ("kvr", 512 * 4, 0, 0), ("kv", 512 * 4, 0, 0), ("kraw", 512 * 4, 0, 0), ("sraw", 512 * 4, 0, 0),
                            ("lat", 512 * 4, 0, 0), ("ikr", 128 * 4, 0, 0), ("ik", 128 * 4, 0, 0), ("iw", 32 * 4, 0, 0),
                            ("aq", 0, 32768 * 2, 0), *((f"xo{g}", 0, 4096 * 2, 0) for g in range(8)), ("ya", 0, 8192 * 4, 0)],
          "engram": LINEAR + [("emb", 0, 6144 * 4, 0), ("ekv", 0, 25600 * 4, 0)],
          "experts": [("mqa", 0, 0, MOE_ROWB), ("mqb", 0, 0, MOE_ROWB), ("mqt", 0, 0, 1024 * 16), ("mqr", 0, 0, 65536 * 4), ("mqi", 6 * 4, 0, 0), ("mqp", 0, 0, 256)],
          "shared": LINEAR + [("shg", 0, 2304 * 4, 0), ("shu", 0, 2304 * 4, 0), ("sha", 0, 2304 * 4, 0)],
          "tail": [("tx", 4 * 5120 * 4, 0, 0), ("tmix", 32 * 4, 0, 0), ("th", 5120 * 4, 0, 0)]}
SLICE_ROW = 1024 * 2   # bytes a strip row of a wo_a slice's partials
ALIAS = {"iq": ("aq", 4096 * 4)}                        # prefill: the indexer's queries (bytes a row) are dead before the wide chain starts
SMALL = [("qa", 1280 * 4), ("qr", 1280 * 4), ("kvr", 512 * 4), ("kv", 512 * 4), ("kraw", 512 * 4), ("sraw", 512 * 4), ("lat", 512 * 4), ("sel", 512 * 4),
         ("ya", 8192 * 4), ("xr", 8 * 4096 * 4), ("part", 4 * 32768 * 4), ("mixa", 32 * 4), ("hdots", 4 * 32 * 4), ("rsc", 384 * 4), ("mixid", 32 * 4),
         ("ridx", 6 * 4), ("rwts", 6 * 4), ("emb", 6144 * 4), ("ikr", 128 * 4), ("ik", 128 * 4), ("iq", 4096 * 4), ("iw", 32 * 4), ("mxr", 2 * 7 * 5120 * 4),
         ("mp1", 4 * 2 * 7 * 2304 * 4), ("mxr2", 7 * 2304 * 4), ("mp2", 2 * 7 * 5120 * 4), ("shg", 2304 * 4), ("shu", 2304 * 4), ("sha", 2304 * 4), ("mgr", 6 * 6 * 4), ("ysh", 5120 * 4)]
SCORE_BYTES = 64 << 20   # packed KV: the score keys of a strip of index rows in the decode shapes; one row of 1,048,576 entries is 4 MiB
if PACKED:               # the candidate blocks of layer 20's rows, which layers 24 .. 36 rank
    KEPT.append(("cand", 2048 * 4, 0, 0))
    SMALL.append(("cand", 2048 * 4))
SMALL_ALIAS = {"aq": "mxr", "ao": "mp2", "ekv": "mp1", "xk": "mxr2", "pk": "mp1"}    # t < 64: attention / Engram scratch on the experts' buffers


def resident_bytes(cfg):
    """Weight bytes of the tensors the programs bind; the Engram tables stay on disk, token_embd / output.weight are stand-ins."""
    return sum(t["bytes"] for n, t in cfg["tensors"].items() if ".engram.embed." not in n and n not in ("token_embd.weight", "output.weight"))


def geometry(cfg):
    return {"H": H, "vocab": V, "cfg": cfg}


def _sanitize(name):
    return "%p_" + re.sub(r"[^A-Za-z0-9]", "_", name)


TAIL_GRID = ("  %td = func.call readonly @ds4_tail_count(%residual, %tcnt_o, %t) : (buffer, offset, index) -> (index)\n"
             "  %td64 = func.call readonly @ds4_tail_count64(%residual, %tcnt_o, %t64) : (buffer, offset, index) -> (index)")


def tail_move(src, dst, quads, mode):
    return [f"  kernel.launch @ds4_tail_move[%td]({src}, {dst}, %tmap, %t, %c{quads}x, %c{mode}x) : [index](buffer, buffer, buffer, index, index, index)"]


def scratch_place():
    """(byte, bytes) of the scratch in the residual allocation. The three programs of a step are queued together: scratch of their own was
    held three times, and once more whenever the shape changed."""
    cap = int(os.environ["DS4_PREFILL"])
    staged = gen_engram.ROW + gen_ds4tail.CARRY_ROW + (gen_ds4_draft.TAPS * H * 4 if DRAFTED else 0)
    at = (cap * staged + 4096 + gen_ds4tail.CARRY_BYTES + 255) // 256 * 256
    up = lambda x: (x + 255) // 256 * 256
    small = sum(up(64 * row) for _, row in SMALL) + (SCORE_BYTES if PACKED else 0)
    t = (cap + 63) // 64 * 64
    size = lambda es: sum(max(t * row, min(t, AT) * strip) if row or strip else fixed for _, row, strip, fixed in es)
    head = 256 * 4 * V * 4   # the head's partials, up to 256 rows
    warm = t * (15360 + 4 * 5120) * 4 if DRAFTED else 0   # the drafter's catch-up (gen_ds4_draft.warm_program: xr, part)
    return at, up(max(small, head, warm, size(KEPT) + max(size(ph) for ph in PHASES.values())))


def retype(line, views):
    """A launch line whose arguments named in views (SSA name -> type) are views instead of whole buffers."""
    m = re.match(r"(\s*kernel\.launch @\w+(?:\[[^\]]*\])?\()(.*?)(\) : (?:\[[^\]]*\])?\()(.*)(\))$", line)
    if not m or not any(re.search(re.escape(v) + r"\b", m[2]) for v in views):
        return line
    args = [a.strip() for a in m[2].split(",")]
    types = re.split(r", (?![^<]*>)", m[4])
    assert len(args) == len(types), line
    return m[1] + m[2] + m[3] + ", ".join(views.get(a, t) for a, t in zip(args, types)) + m[5]


def after_scratch(name, size, at, residual="%residual"):
    """`name` (size: an offset SSA name) on the step's scratch, for stages that start when the layers are done. Returns (lines, type)."""
    v = name[1:]
    return (f"  {name}_ab = index.constant {scratch_place()[0] + at} : offset {name}_ni = index.cast {size} : offset to index\n"
            f"  {name} = buffer.view {residual}[{name}_ab] : buffer -> view<[%{v}_ni]xi8>\n", f"view<[%{v}_ni]xi8>")


def scratch_lines():
    """The step's scratch (scratch_place, in the residual allocation) and its buffers: %NAME (a view, its bytes %NAME_n) at byte %NAME_at. The prefill shapes lay PHASES
    over each other after KEPT, the decode shapes put the buffers of SMALL after each other."""
    import gen_x3mm16
    out = [gen_x3mm16.rows16("%t", "%sc_t16"), f"  %sc_cap = index.constant {AT} : index %sc_s = index.min %t64, %sc_cap : index %sc_0 = index.constant 0 : index %sc_255 = index.constant 255 : index %sc_256 = index.constant 256 : index"]
    at, size = {"big": {}, "small": {}}, {"big": {}, "small": {}}

    def put(mode, entries, start):
        for n, row, strip, fixed in entries:
            q = f"%sc_{mode[0]}{len(out)}"
            if mode == "small":
                out.append(f"  {q}r = index.constant {row} : index {q}m = index.mul {'%sc_t16' if n == 'part' else '%t'}, {q}r : index {q}p = index.add {q}m, %sc_255 : index {q}d = index.div {q}p, %sc_256 : index {q}z = index.mul {q}d, %sc_256 : index")
            elif row and strip:
                out.append(f"  {q}r = index.constant {row} : index {q}c = index.constant {strip} : index {q}m = index.mul %t64, {q}r : index {q}k = index.mul %sc_s, {q}c : index {q}z = index.max {q}m, {q}k : index")
            elif row or strip:
                out.append(f"  {q}r = index.constant {row or strip} : index {q}z = index.mul {'%t64' if row else '%sc_s'}, {q}r : index")
            else:
                out.append(f"  {q}z = index.constant {fixed} : index")
            at[mode].setdefault(n, start)
            size[mode].setdefault(n, q + "z")
            out.append(f"  {q}e = index.add {start}, {q}z : index")
            start = q + "e"
        return start
    base = put("big", KEPT, "%sc_0")
    top = base
    for phase in PHASES.values():
        end = put("big", phase, base)
        out.append(f"  %sc_top{len(out)} = index.max {top}, {end} : index")
        top = out[-1].split()[0]
    end = put("small", [(n, b, 0, 0) for n, b in SMALL], "%sc_0")
    if PACKED:
        at["big"]["scr"], size["big"]["scr"], at["small"]["scr"], size["small"]["scr"] = at["big"][LINEAR[0][0]], "%ix_szb", end, "%ix_szs"
        out.append(f"  %sc_ends = index.add {end}, %ix_szs : index")
        end = "%sc_ends"
    for n, host in SMALL_ALIAS.items():
        at["small"][n], size["small"][n] = at["small"][host], size["small"][host]
    for n, (host, row) in ALIAS.items():
        attn = PHASES["attn"]
        assert 8192 // AT * row <= sum(e[2] for e in attn[[e[0] for e in attn].index(host):]), n
        out.append(f"  %sc_{n}r = index.constant {row} : index %sc_{n}z = index.mul %t64, %sc_{n}r : index")
        at["big"][n], size["big"][n] = at["big"][host], f"%sc_{n}z"
    for g in range(8):   # prefill: the wo_a partials lie over the queries, dead once the attention has run
        assert 8 * SLICE_ROW <= next(e[2] for e in PHASES["attn"] if e[0] == "aq")
        out.append(f"  %sc_wp{g}r = index.constant {SLICE_ROW} : index %sc_wp{g}z = index.mul %sc_s, %sc_wp{g}r : index %sc_wp{g}k = index.constant {g} : index "
                   f"%sc_wp{g}a = index.madd %sc_wp{g}z, %sc_wp{g}k, {at['big']['aq']} : index")
        at["big"][f"wp{g}"], size["big"][f"wp{g}"] = f"%sc_wp{g}a", f"%sc_wp{g}z"
    out.append(f"  %ov_i = scf.select %gbig, {top}, {end} : index %ov_1 = index.constant 1 : offset %ov_sz = index.scale %ov_i, %ov_1 : index, offset -> offset")
    out.append(f"  %ov_at = index.constant {scratch_place()[0]} : offset")
    for n in scratch_names():
        a, z = ([d[m].get(n, dflt) for m in ("big", "small")] for d, dflt in ((at, "%sc_0"), (size, "%sc_256")))
        out.append(f"  %{n}_at = scf.select %gbig, {a[0]}, {a[1]} : index %{n}_n = scf.select %gbig, {z[0]}, {z[1]} : index "
                   f"%{n}_oi = index.cast %{n}_at : index to offset %{n}_o = index.add %ov_at, %{n}_oi : offset %{n} = buffer.view %residual[%{n}_o] : buffer -> view<[%{n}_n]xi8>")
    out.append(f"  %ov_ati = index.constant {scratch_place()[0]} : index %sel_abs = index.add %sel_at, %ov_ati : index")
    out += gen_ds4tail.residual_lines("%residual", gen_ds4_draft.TAPS * H * 4 if DRAFTED else 0)
    return out


def view_names():
    return {*scratch_names(), *(n for n, _ in (*gen_ds4tail.CARRIED, *gen_ds4tail.CARRY_FIXED))}


def scratch_names():
    return sorted({e[0] for ph in (KEPT, *PHASES.values()) for e in ph} | {n for n, _ in SMALL} | set(ALIAS) | set(SMALL_ALIAS) | {f"wp{g}" for g in range(8)} | ({"scr"} if PACKED else set()))


def typed(line):
    """The launch line with the scratch buffers' view types."""
    m = re.match(r"(\s*kernel\.launch @\w+(?:\[[^\]]*\])?\()(.*?)(\) : (?:\[[^\]]*\])?\()(.*)\)$", line)
    if not m:
        return line
    args, tys = m[2].split(", "), m[4].split(", ")
    names = {"%" + n for n in view_names()}
    return m[1] + m[2] + m[3] + ", ".join(f"view<[{a}_n]xi8>" if a in names else ty for a, ty in zip(args, tys, strict=True)) + ")"


def tail_lines(lines):
    """The layer's launches over the packed tails: live rows as the grid, the tails' records, token infos and (image input) row kinds."""
    out = []
    for ln in lines:
        m = re.search(r"kernel\.launch @(\w+)", ln)
        if m and not m.group(1).startswith(("ds4_touch", "ds4_route_mask")):
            ln = ln.replace("[%t](", "[%td](").replace("[%t64, ", "[%td64, ")
        ln = ln.replace("[%c0x to %t step %ixr", "[%c0x to %ttop step %ixr").replace("= index.max %t, %ixs", "= index.max %td, %ixs")
        ln = ln.replace("%gs_rows = index.add %t,", "%gs_rows = index.add %td,").replace("%gs64_rows = index.add %t64,", "%gs64_rows = index.add %td64,")
        ln = ln.replace("scf.for %r0 = [%c0x to %t step", "scf.for %r0 = [%c0x to %ttop step").replace("scf.if %mq_has", "scf.if %mq_tail")
        ln = re.sub(r"%tokens\b", "%tkind", re.sub(r"%info\b", "%tinfo", re.sub(r"%meta\b", "%tmeta", ln))).replace("@ds4_attn_px_r1[", "@ds4_attn_px_r1_tail[")
        out.append(ln)
    return out


def index_scratch():
    """Packed KV, per compression ratio: %ixn the entries a context holds, %ixr the rows of a score strip, %ixp the workgroups a
    row's scores are split over; %ix_szb / %ix_szs the bytes of the prefill / decode score scratch %scr. In prefill it lies over the
    strip buffers %xr and %part, idle while an index layer ranks."""
    out = [f"  %ix_c1 = index.constant 1 : index %ix_c4 = index.constant 4 : index %ix_c15 = index.constant 15 : index %ix_c16 = index.constant 16 : index %ix_c128 = index.constant 128 : index %ix_c1k = index.constant 1024 : index",
           f"  %ix_at = index.constant {AT} : index %ix_rows = index.min %t64, %ix_at : index %ix_rb = index.constant {sum(e[2] for e in LINEAR)} : index %ix_szb = index.mul %ix_rows, %ix_rb : index",
           f"  %ix_small = index.constant {SCORE_BYTES} : index %ix_room = scf.select %gbig, %ix_szb, %ix_small : index"]
    for r in (1, 2):
        out += [f"  %ixa{r} = index.constant {r} : index %ixb{r} = index.div %context, %ixa{r} : index",
                f"  %ixc{r} = index.add %ixb{r}, %ix_c15 : index %ixd{r} = index.div %ixc{r}, %ix_c16 : index %ixn{r} = index.mul %ixd{r}, %ix_c16 : index",
                f"  %ixf{r} = index.mul %ixn{r}, %ix_c4 : index %ixg{r} = index.div %ix_room, %ixf{r} : index",
                f"  %ixr{r} = index.min %t, %ixg{r} : index",
                f"  %ixi{r} = index.div %ix_c128, %ixr{r} : index %ixj{r} = index.div %ixn{r}, %ix_c1k : index",
                f"  %ixk{r} = index.min %ixi{r}, %ixj{r} : index %ixm{r} = index.min %ixk{r}, %ix_c16 : index",
                f"  %ixp{r} = index.max %ixm{r}, %ix_c1 : index"]
    return out + ["  %ix_s1 = index.mul %ixr1, %ixf1 : index %ix_s2 = index.mul %ixr2, %ixf2 : index %ix_szs = index.max %ix_s1, %ix_s2 : index"]


def program_parts(gl):
    cfg = gl.CFG
    tens = cfg["tensors"]
    global DRAFTED, VISION, _TENS
    DRAFTED = bool(gl.gen_draft.DRAFT and gl.gen_draft.DRAFT.get("arch"))
    VISION = (cfg.get("vision") or {}).get("image_token")
    _TENS = tens
    params = {}

    def W(name):
        v = _sanitize(name)
        if v not in params:
            params[v] = (name, tens[name]["bytes"])
        return v

    def TY(v):
        if v in params:
            return f"view<{params[v][1]}xi8>"
        if v[1:] in NAMES:
            return f"view<[{v}_n]xi8>"
        if v in STRIP_VIEWS:
            return f"view<[{v}_len]xi8>"
        if re.fullmatch(r"%(t|spans|c\d+x|k2_\d+|plane\d+|pendoff\d+|ringoff|layer\d+|blocks|pool|pidx|ibo\d+|nmax\d|ix[nrpsw]\d+|dsp_fb|fslot\d+|ts|ts64|l[xy]_\d+|mg\d\w*)", v):
            return "index"
        return "buffer"

    def k2_of(name):
        return int(tens[name + ".trellis"]["shape"][0]) // 8

    def ctx():
        c = ds4_block.Ctx(W, TY, k2_of, None, gemm=True)
        c.live = c.strip_linear = True
        c.narrow = DRAFTED
        return c

    NAMES = view_names()
    STRIP_VIEWS = {"%info_s", "%sel_s", "%res_s", "%x_s", "%tok_s"}
    KS = set()
    pro_ctx = ctx()
    used_layers = []

    def flush_params(lines_before):
        out = []
        for v, (name, nb) in list(params.items()):
            if v not in emitted:
                out.append(f'  {v} = command.parameter %weights, "{name}" : view<{nb}xi8>')
                emitted.add(v)
        return out + lines_before

    emitted = set()

    def launch(c, kern, grid, args):
        c.launch(kern, grid, args)

    def layer_text(i, ordinal=None, last_norm=None, kind_note=None):
        if i < DECODER:
            cut = [f"  // ds4:part {1 + PARTS.index(i)}"] if i in PARTS else []
            if cut and i == PARTS[-1] and DRAFTED:
                cut.append(f"  kernel.launch @ds4_touch1[%t](%p_tmap, %t) : [index](view<{tens['engram.tmap']['bytes']}xi8>, index)")
            return finish_layer(cut + layer_lines(i))
        full = tail = layer_lines(i)
        lines = ["  scf.if %gbig {"]
        if i == DECODER:
            c = ctx()
            ds4_block.compressor(c, i)
            KS.update(c.kernels)
            lines += c.lines + [f"  kernel.launch @ds4_tail_plan(%metadata, %tmeta, %tmap, %tcnt, %spans, %t, %origins, %arena, %c{int(TAIL_ONCE and DRAFTED)}x) : (buffer, buffer, buffer, buffer, index, index, buffer, buffer, index)",
                                "  kernel.launch @g_token_info[%t](%t, %spans, %tmeta, %tinfo) : [index](index, index, buffer, buffer)", TAIL_GRID]
            if TAIL_ONCE and DRAFTED:
                lines.append("  kernel.launch @ds4_tail_stash[%spans](%tmeta, %metadata, %x, %mixf, %spans, %t, %origins, %arena) : [index](buffer, buffer, buffer, buffer, index, index, buffer, buffer)")
                if VISION:
                    lines.append("  kernel.launch @ds4_tail_kinds_stash[%spans](%tmeta, %metadata, %tokens, %spans, %t, %origins, %arena) : [index](buffer, buffer, buffer, index, index, buffer, buffer)")
            if VISION:
                lines.append("  kernel.launch @ds4_tail_kinds[%td](%tmap, %metadata, %tokens, %tkind, %t, %origins, %arena) : [index](buffer, buffer, buffer, buffer, index, buffer, buffer)")
            lines.append("  kernel.launch @ds4_tail_gather[%td](%x, %mixf, %tx, %tmix, %tmap, %metadata, %t, %origins, %arena) : [index](buffer, buffer, buffer, buffer, buffer, buffer, index, buffer, buffer)")
            lines += tail_move("%tx", "%x", 5120, 2) + tail_move("%tmix", "%mixf", 8, 2)
            c = ctx()
            launch(c, "ds4_hc_dots1", "%td", ["%x", W(f"layers.{i}.hc_attn_fn"), "%hdots", "%t"])
            launch(c, "ds4_hc_pre", "%td", ["%x", "%mixf", W(f"layers.{i}.attn_norm.weight"), "%h", "%t"])
            lines += c.lines
            tail = layer_lines(i, compress=False)
        else:
            lines.append(TAIL_GRID)
        lines += tail_lines(tail)
        if i == cfg["layers"] - 1:
            lines += tail_move("%h", "%th", 1280, 2) + tail_move("%th", "%h", 1280, 1)
        return finish_layer(lines + ["  } else {"] + full + ["  }"])

    after_taps = gen_ds4_draft.TARGETS if DRAFTED else ()

    def layer_lines(i, compress=True):
        c = ctx()
        p = f"layers.{i}"
        first_pre = "%mixid" if i == 0 else "%mixf"
        if DRAFTED and i in gen_ds4_draft.TARGETS:
            c.emit(f"  %fslot{i} = index.constant {gen_ds4_draft.TARGETS.index(i)} : index")
            launch(c, "ds4_feat_tap", "%t", ["%x", "%residual", "%t", "%dsp_fb", f"%fslot{i}"])
        if i in (1, 14):
            e = f"{p}.engram"
            li = f"%c{(1, 14).index(i)}x"
            gate = "ds4_engram_gate" + ("_vl" if VISION else "")

            def engram_strip():
                launch(c, "ds4_engram_emb", "%gs", ["%res_s", "%emb", "%ts", li])
                c.linear_strip(e + ".wkv", "%emb", 6144, 25600, "%ekv")
                launch(c, gate, "%gs", ["%x_s", "%ekv", W(e + ".q_weight"), W(e + ".k_weight"), *(["%tok_s"] if VISION else []), "%ts"])
            c.emit("  scf.if %gbig {")
            c.strips({"res_s": ("%residual", None, ENGRAM_ROW), "x_s": ("%residual", "%ax_at", S * H * 4), **({"tok_s": ("%tokens", None, 4)} if VISION else {})}, engram_strip)
            c.emit("  } else {")
            launch(c, "ds4_engram_emb", "%t", ["%residual", "%emb", "%t", li])
            c.linear(e + ".wkv", "%emb", 6144, 25600, "%ekv", small=True)
            launch(c, gate, "%t", ["%x", "%ekv", W(e + ".q_weight"), W(e + ".k_weight"), *(["%tokens"] if VISION else []), "%t"])
            c.emit("  }")
        entered = i > 0 and i not in (1, 14)  # the previous layer's last boundary left this layer's %hdots and %h
        sink = lambda half, mix, sfx: launch(c, "ds4_hc_sinkhorn_w" + sfx, "%t", ["%hdots", W(f"{p}.hc_{half}_scale"), W(f"{p}.hc_{half}_base"), mix, "%t"])
        c.emit("  scf.if %gbig {")
        if not entered:
            launch(c, "ds4_hc_dots1", "%t", ["%x", W(p + ".hc_attn_fn"), "%hdots", "%t"])
            launch(c, "ds4_hc_pre", "%t", ["%x", first_pre, W(p + ".attn_norm.weight"), "%h", "%t"])
        sink("attn", "%mixa", "")
        c.emit("  } else {")
        launch(c, "ds4_hc_pre", "%t", ["%x", first_pre, W(p + ".attn_norm.weight"), "%h", "%t"])
        c.emit("  }")

        def mixing(half, mix):
            """Small steps: a half's mixing weights, read only after it: beside it, %x stays as it is until then."""
            c.emit("  command.serial {")
            launch(c, "ds4_hc_dots_c4", "%t", ["%x", W(f"{p}.hc_{half}_fn"), "%hdots", "%t"])
            sink(half, mix, "c4")
            c.emit("  }")
        c.emit("  command.concurrent {")
        c.emit("  command.serial {")
        ds4_block.attention(c, i, compress)
        c.emit("  }")
        c.emit("  scf.if %gbig {")
        c.emit("  } else {")
        mixing("attn", "%mixa")
        c.emit("  }")
        c.emit("  }")
        held = i < DECODER   # prefill keeps the streams in bf16 from one boundary to the next
        fin = "b" if held and i not in (0, 1, 14, *after_taps) else "f"
        c.emit("  scf.if %gbig {")
        launch(c, "ds4_hc_boundary" + (f"_{fin}b" if held else ""), "%t", ["%x", "%y", "%mixa", W(p + ".hc_ffn_fn"), W(p + ".ffn_norm.weight"), "%hdots", "%h", "%t"])
        sink("ffn", "%mixf", "")
        launch(c, "ds4_router_scores_mm", "%t", ["%h", W(p + ".ffn.gate.weight"), "%rsc", "%t"])
        c.emit("  } else {")
        launch(c, "ds4_hc_post", "%t", ["%x", "%y", "%mixa", "%t"])
        launch(c, "ds4_hc_pre", "%t", ["%x", "%mixa", W(p + ".ffn_norm.weight"), "%h", "%t"])
        c.emit("  }")

        def select():
            if VISION:
                launch(c, "ds4_router_select_vl", "%t", ["%rsc", W(p + ".ffn.gate.bias"), W(p + ".ffn.gate.bias_vl"), "%tokens", "%ridx", "%rwts", "%t"])
            else:
                launch(c, "ds4_router_select_w", "%t", ["%rsc", W(p + ".ffn.gate.bias"), "%ridx", "%rwts", "%t"])
            launch(c, "ds4_route_mask", "%t", ["%ridx", "%info", "%t"])

        def route():
            launch(c, "ds4_router_scores", "%t", ["%h", W(p + ".ffn.gate.weight"), "%rsc", "%t"])
            select()
        m = f"ds4.moe.{i}"
        se = f"{p}.ffn.shared_experts"

        def shared_strip():
            c.linear_strip(se + ".w1", "%h", 5120, 2304, "%shg", ("%c5120x", "%c0x"))
            c.linear_strip(se + ".w3", "%h", 5120, 2304, "%shu", ("%c5120x", "%c0x"))
            launch(c, "ds4_swiglu", "%gs", ["%shg", "%shu", "%sha", "%ts"])
            c.linear_strip(se + ".w2", "%sha", 2304, 5120, "%y", None, ("%c5120x", "%c0x"), "%c1x")
        c.emit("  scf.if %gbig {")
        select()
        gen_moeq.launches(lambda *a: launch(c, *a), lambda k, st="", q="": f"%mg{k}{st}{q}", {k: W(f"{m}.{k}") for k in ("suh13", "svh13", "suh2", "svh2", "blob", "table")},
                          lambda body: moe_strips(c, body), emit=c.emit)
        c.strips({}, shared_strip)
        sh = [W(f"{se}.{wn}.{part}") for wn in ("w1", "w2", "w3") for part in ("trellis", "suh", "svh")]
        c.emit("  } else {")
        c.emit("  scf.if %gone {")
        c.emit("  command.concurrent {")
        mixing("ffn", "%mixf")
        c.emit("  command.serial {")
        route()
        launch(c, "x3mr_rot13", "%t", ["%h", "%ridx", W(m + ".suh13"), "%mxr", "%t"])
        launch(c, "x3mr_gmv64s_gu_s4", "%t", ["%mxr", "%ridx", W(m + ".blob"), W(m + ".table"), "%mp1", "%t"])
        launch(c, "x3mr_act_s4", "%t", ["%mp1", "%ridx", "%rwts", W(m + ".svh13"), W(m + ".suh2"), "%mxr2", "%t"])
        launch(c, "x3mr_gmv64s_dn_s2", "%t", ["%mxr2", "%ridx", W(m + ".blob"), W(m + ".table"), "%mp2", "%t"])
        launch(c, "x3mr_out_s2", "%t", ["%mp2", "%ridx", W(m + ".svh2"), "%y", "%t"])
        launch(c, "ds4_touch9", "%t", sh + ["%t"])
        c.emit("  }")
        c.emit("  }")
        c.emit("  } else {")
        # the routed experts (compute) beside the shared one (memory): they share no scratch, %y and %ysh are added after both
        c.emit("  command.concurrent {")
        mixing("ffn", "%mixf")
        c.emit("  command.serial {")
        route()
        launch(c, "x3mr_rot13_ns_q", "%t", ["%h", "%ridx", W(m + ".suh13"), "%mxr", "%t"])
        launch(c, "x3ms_group", "%t", ["%ridx", "%mgr", "%t"])
        launch(c, "x3ms_gmv_gu_s4", "%t", ["%mxr", "%mgr", W(m + ".blob"), W(m + ".table"), "%mp1", "%t"])
        launch(c, "x3mr_act_ns_q_s4", "%t", ["%mp1", "%ridx", "%rwts", W(m + ".svh13"), W(m + ".suh2"), "%mxr2", "%t"])
        launch(c, "x3ms_gmv_dn_s2", "%t", ["%mxr2", "%mgr", W(m + ".blob"), W(m + ".table"), "%mp2", "%t"])
        launch(c, "x3mr_out_ns_s2", "%t", ["%mp2", "%ridx", W(m + ".svh2"), "%y", "%t"])
        c.emit("  }")
        c.emit("  command.serial {")
        c.linear(se + ".w1", "%h", 5120, 2304, "%shg", small=True)
        c.linear(se + ".w3", "%h", 5120, 2304, "%shu", small=True)
        launch(c, "ds4_swiglu", "%t", ["%shg", "%shu", "%sha", "%t"])
        c.linear(se + ".w2", "%sha", 2304, 5120, "%ysh", small=True)
        c.emit("  }")
        c.emit("  }")
        launch(c, "ds4_add", "%t", ["%y", "%ysh", "%t"])
        c.emit("  }")
        c.emit("  }")
        post = lambda: launch(c, "ds4_hc_post", "%t", ["%x", "%y", "%mixf", "%t"])
        if i + 1 in (1, 14, cfg["layers"]):
            if held:
                c.emit("  scf.if %gbig {")
                launch(c, "ds4_hc_post_b", "%t", ["%x", "%y", "%mixf", "%t"])
                c.emit("  } else {")
            post()
            if held:
                c.emit("  }")
        else:
            q = f"layers.{i + 1}"
            c.emit("  scf.if %gbig {")
            launch(c, "ds4_hc_boundary" + (("_bf" if i + 1 in after_taps or i + 1 == DECODER else "_bb") if held else ""), "%t", ["%x", "%y", "%mixf", W(q + ".hc_attn_fn"), W(q + ".attn_norm.weight"), "%hdots", "%h", "%t"])
            c.emit("  } else {")
            post()
            c.emit("  }")
        if i == cfg["layers"] - 1:
            launch(c, "ds4_hc_pre", "%t", ["%x", "%mixf", W("norm.weight"), "%h", "%t"])
        KS.update(c.kernels)
        return c.lines

    def moe_strips(c, body):
        """All the launch grids are read from the plan right after the sort (one count dispatch), then the strips this shape can need."""
        for k in range(gen_moeq.strips(int(os.environ["DS4_PREFILL"]))):
            c.emit(f"  %mg{k} = func.call readonly @x3mq_rows(%residual, %mqp_o, %c{k}x) : (buffer, offset, index) -> (index)")
            for st, mats in (("gu", 2), ("dn", 1)):
                for q in range(gen_moeq.NC):
                    c.emit(f"  %mg{k}{st}{q} = func.call readonly @x3mq_tiles(%residual, %mqp_o, %c{k}x, %c{q}x, %c{mats}x) : (buffer, offset, index, index, index) -> (index)")
        for k in range(gen_moeq.strips(int(os.environ["DS4_PREFILL"]))):
            c.emit(f"  scf.if %mq_has{k} {{")
            body(f"%c{k}x", k)
            c.emit("  }")

    def finish_layer(body):
        body = [typed(re.sub(r"%([qox])\b", r"%a\1", ln)) for ln in body]   # %q, %o and %x are names of the trunk
        body = [re.sub(r"%meta\b", "%metadata", ln) for ln in body]
        return "\n".join(flush_params(body)) + "\n"

    # every layer's constants must exist in the prologue: dry-run the layer texts' kernel sets
    for i in range(cfg["layers"]):
        c = ctx()
        ds4_block.attention(c, i)
        if i in (1, 14):
            c.linear(f"layers.{i}.engram.wkv", "%emb", 6144, 25600, "%ekv")
        for wn, k, n in (("w1", 5120, 2304), ("w3", 5120, 2304), ("w2", 2304, 5120)):
            c.linear(f"layers.{i}.ffn.shared_experts.{wn}", "%h", k, n, "%y")
        KS.update(c.kernels)
    consts = sorted({k[1] for k in KS if k[0] == "const"} | set(range(9)) | {128, 1024, 1280, 5120, 6144, 25600})
    k2s = sorted({int(t["shape"][0]) // 8 for n, t in tens.items() if n.endswith(".trellis")})
    pro = ["  // DS4 scratch + constants (gen_ds4.py)"]
    pro += [f"  %c{v}x = index.constant {v} : index" for v in consts]
    pro += [f"  %k2_{k} = index.constant {k} : index" for k in k2s]
    pro += [f"  %plane{s} = index.constant {p} : index" for s, p in PLANE_OF.items()]
    pro += [f"  %pendoff{s} = index.constant {PENDOFF + j * PEND * 4096} : index" for j, s in enumerate((2, 8, 14, 20))]
    pro += [f"  %ringoff = index.constant {RINGOFF} : index", "  %pidx = index.constant 4 : index"]
    pro += [f"  %ibo{s} = index.constant {p} : index" for s, p in KEY_OF.items()]
    pro += ["  %nmax1 = index.add %context, %c0x : index", "  %c2b = index.constant 2 : index %nmax2 = index.div %context, %c2b : index"]
    pro += ["  %g63 = index.constant 63 : index %g64 = index.constant 64 : index %gt63 = index.add %t, %g63 : index",
            "  %gtb = index.div %gt63, %g64 : index %t64 = index.mul %gtb, %g64 : index %gbig = index.cmp uge, %t, %g64 : index %g1all = index.constant 1 : index %gone = index.cmp eq, %t, %g1all : index"]
    pro += ["  %gb8_from = index.constant 5 : index %gb8 = index.cmp uge, %t, %gb8_from : index"]
    pro += [f"  %layer{i} = index.constant {i} : index" for i in range(cfg["layers"])]
    pro += ["  %c15b = index.constant 15 : index %c16b = index.constant 16 : index",
            "  %ctx15 = index.add %context, %c15b : index %blocks = index.div %ctx15, %c16b : index"]
    if PACKED:
        pro += index_scratch()
    else:
        pro += ["  %scr_c4 = index.constant 4 : index %scr_b = index.mul %context, %scr_c4 : index",
                "  %scr_bo = index.cast %scr_b : index to offset %scr_sz = index.scale %t, %scr_bo : index, offset -> offset",
                "  %scr = buffer.alloca<global> align(256) %scr_sz : buffer"]
    pro += scratch_lines()
    pro += [f"  %mq_c6 = index.constant 6 : index %mq_pad = index.constant {15 * gen_moeq.E} : index %mq_c15 = index.constant 15 : index %mq_c1 = index.constant 1 : index %mq_strip = index.constant {gen_moeq.STRIP} : index",
            f"  %ttop_c = index.constant {gen_ds4tail.TAIL} : index %ttop_s = index.mul %spans, %ttop_c : index %ttop = index.min %t, %ttop_s : index"]
    # gen_moeq.strips of the rows: (6 t + padding) over what a strip surely holds, rounded up
    pro += [f"  %{n}_a = index.mul {t}, %mq_c6 : index %{n}_b = index.add %{n}_a, %mq_pad : index %{n}_c = index.add {t}, %mq_c15 : index %{n}_d = index.sub %mq_strip, %{n}_c : index\n"
            f"  %{n}_e = index.add %{n}_b, %{n}_d : index %{n}_g = index.sub %{n}_e, %mq_c1 : index %{n} = index.div %{n}_g, %{n}_d : index" for n, t in (("mq_n", "%t"), ("mq_ntail", "%ttop"))]
    pro += [f"  %mq_{has}{k} = index.cmp ult, %c{k}x, %{n} : index" for has, n in (("has", "mq_n"), ("tail", "mq_ntail")) for k in range(gen_moeq.strips(int(os.environ["DS4_PREFILL"])))]
    pro += ["  %tl4 = index.constant 4 : offset %tl16 = index.constant 16 : offset",
            "  %tmap_sz = index.scale %t, %tl4 : index, offset -> offset %tmap = buffer.alloca<global> align(256) %tmap_sz : buffer",
            "  %tinfo_sz = index.scale %t, %tl16 : index, offset -> offset %tinfo = buffer.alloca<global> align(256) %tinfo_sz : buffer",
]
    if VISION:
        pro += ["  %tkind = buffer.alloca<global> align(256) %tmap_sz : buffer"]
    if DRAFTED:
        pro.append(gen_ds4_draft.fb_lines())
    # one operation a line: kit/build.py folds the scratch size from this text
    prologue = re.sub(r"( : (?:index|offset|buffer|index, offset -> offset)) +(?=%\w+ = )", r"\1\n  ", "\n".join(pro)) + "\n"
    hist = ("  kernel.launch @ds4_engram_hist[%spans]({meta}, %tokens, %p_tmap, %origins, %arena, %spans, %t, %eng_ipad, %eng_hist) : "
            f"[index](buffer, buffer, view<{tens['engram.tmap']['bytes']}xi8>, buffer, buffer, index, index, index, index)")
    if gl.gen_draft.enabled():
        gl.MODEL_PARTS.setdefault("replay", []).append(
            {"name": "ds4hist", "match": "  kernel.launch @ds4_engram_hist[%spans]", "buffers": [],
             "replay": lambda k: hist.format(meta="%replay") + "\n"})
    embed = "\n".join(flush_params([]) + [
        "  // ds4:part 0",
        "  kernel.launch @ds4_fork_copy[%spans](%metadata, %origins, %arena, %spans) : [index](buffer, buffer, buffer, index)",
        f'  %p_tmap = command.parameter %weights, "engram.tmap" : view<{tens["engram.tmap"]["bytes"]}xi8>',
        f"  %eng_ipad = index.constant {cfg['ds4']['engram_pad']} : index %eng_hist = index.constant {HISTOFF} : index",
        hist.format(meta="%metadata"),
        f'  %p_embed = command.parameter %weights, "embed.weight" : view<{tens["embed.weight"]["bytes"]}xi8>',
        typed(f"  kernel.launch @ds4_embed_vl[%t](%tokens, %info, %p_embed, %ax, %t) : [index](buffer, buffer, view<{tens['embed.weight']['bytes']}xi8>, buffer, index)" if VISION else
              f"  kernel.launch @ds4_embed[%t](%tokens, %p_embed, %ax, %t) : [index](buffer, view<{tens['embed.weight']['bytes']}xi8>, buffer, index)"),
        typed("  kernel.launch @ds4_mix_identity[%t](%mixid, %t) : [index](buffer, index)")]) + "\n"
    KS |= {("mm16", int(tens["head.trellis"]["shape"][0]) // 8, 4, 1, True), ("epi16", V, 4, 1)}
    globals()["_KS"] = KS
    return prologue, embed, layer_text


def kernels(G, gdn, R, row_scale, gemm_fn):
    import gen_ds4k
    import gen_ds4attn
    import gen_moert
    import gen_x3rt
    import gen_nemochonk
    KS = globals()["_KS"] | gen_ds4_draft._DKS | {("act", 5120), ("mv", V, 5120, 4), ("epi", V, 4), ("act", 6144), ("mv", 25600, 6144, 2), ("epi", 25600, 2)}
    import gen_exl3
    import gen_gmv3
    out = [gen_ds4k.TGT, gen_exl3.target64(), gen_gmv3.hash_fn(32)]
    import gen_x3gemm
    for _, k2, bm, bn in sorted(k for k in KS if k[0] == "x3gbg"):
        out.append(gen_x3gemm.gemm_big_grp(k2, bm, bn))
    for _, k2, bm, bn in sorted(k for k in KS if k[0] == "x3gb"):
        out.append(gen_x3gemm.gemm_big(k2, bm, bn))
    KS = {k for k in KS if k[0] != "touch"}
    import gen_x3mm16
    out.append(gen_x3mm16.library(KS))
    for kd in sorted(k for k in KS if k[0] in ("act_g", "mv_g", "epi_g")):
        out.append({"act_g": lambda k: gen_x3rt.act_g(k[1], k[2]), "mv_g": lambda k: "".join(gen_exl3.to_w64(gen_x3rt.mv_g(k[1], k[2], k[3], k[4], mb=mb, live=lv)) for mb in (4, 8) for lv in (False, True)),
                    "epi_g": lambda k: gen_x3rt.epi_g(k[1], k[2], k[3])}[kd[0]](kd))
    for kd in sorted(k for k in KS if k[0] in ("act", "act_h", "mv", "epi", "epih")):
        out.append({"act": lambda k: gen_x3rt.act(k[1]), "act_h": lambda k: gen_x3rt.act(k[1], True),
                    "mv": lambda k: "".join(gen_exl3.to_w64(gen_x3rt.mv(k[1], k[2], k[3], mb=mb, live=lv)) for mb in (4, 8) for lv in (False, True)),
                    "epi": lambda k: gen_x3rt.epi(k[1], k[2]), "epih": lambda k: gen_x3rt.epi(k[1], 1, half=True)}[kd[0]](kd))
    lib = gen_ds4k.library()
    out.append(lib[len(gen_ds4k.TGT):])
    import gen_ds4pf
    out.append(gen_ds4pf.library())
    out.append(mix_identity())
    out.append(route_mask())
    out.append(rows_live())
    out.append(fork_copy())
    lib = gen_ds4attn.library()
    out.append(lib[len(gen_ds4attn.TGT):])
    out.append(gen_moert.library())
    out.append(gen_moert.rot13(shared=False) + gen_moert.out(2, shared=False))
    import gen_moes
    out.append(gen_moes.library())
    out.append(gen_moert.library_w64_shared())
    out.append(gen_moeq.library())
    import gen_ds4attn_pf
    out.append(gen_ds4attn_pf.library())
    import gen_ds4attn_pf2
    out.append(gen_ds4attn_pf2.library())
    import gen_ds4idx
    out.append(gen_ds4idx.library())
    out.append(gen_ds4tail.library())
    import gen_engram
    out.append(gen_engram.library(bool(VISION)))
    if VISION:
        out.append(gen_ds4vl.library())
    out.append(gen_nemochonk.k_head_gather(G))
    out.append(gen_nemochonk.k_head_partials(G))
    return "".join(out)


def route_mask():
    """Padding rows of an epoch (%info word 2 = 0) route to no expert: idx[tok][*] = -1."""
    return """
kernel.def target(@x3_w32) export("ds4_route_mask") @ds4_route_mask(%t: index) {
  %c1 = index.constant 1 : index %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
} launch(%idx_arg: buffer, %info_arg: buffer, %t_arg: index) {
  %idx, %info = buffer.assume.noalias %idx_arg, %info_arg : buffer, buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %c2 = index.constant 2 : index %c6 = index.constant 6 : index %o0 = index.constant 0 : offset
  %i0 = scalar.constant 0 : i32 %im1 = scalar.constant -1 : i32
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %iv = buffer.view %info[%o0] : buffer -> view<[%t]x4xi32>
  %live32 = view.load %iv[%tok, %c2] : view<[%t]x4xi32> -> i32
  %dead = scalar.cmpi eq, %live32, %i0 : i32
  %mine = index.cmp ult, %lane, %c6 : index
  %go = scalar.andi %dead, %mine : i1
  scf.if %go {
    %dv = buffer.view %idx[%o0] : buffer -> view<[%t]x6xi32>
    view.store %im1, %dv[%tok, %lane] : i32, view<[%t]x6xi32>
  }
  kernel.return
}
"""


def rows_live():
    """live[r] = [0, 0, r < packet count * per, 0]: the token-info form the _lv matvecs read, for head rows."""
    return """
kernel.def target(@x3_w32) export("ds4_rows_live") @ds4_rows_live(%n: index) {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%n, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch(%meta_arg: buffer, %live_arg: buffer, %n_arg: index, %per_arg: index) {
  %meta, %live = buffer.assume.noalias %meta_arg, %live_arg : buffer, buffer
  %n = index.assume %n_arg [range(%n_arg, 1, 65536)] : index %per = index.assume %per_arg [range(%per_arg, 1, 8)] : index
  %o0 = index.constant 0 : offset %i0 = scalar.constant 0 : i32 %i1 = scalar.constant 1 : i32
  %r_r = kernel.workgroup.id<x> : index %r = index.assume %r_r [lt(%r_r, %n)] : index
  %hv = buffer.view %meta[%o0] : buffer -> view<4xi32> %count32 = view.load %hv[0] : view<4xi32> -> i32
  %per32 = index.cast %per : index to i32 %rows = scalar.muli %count32, %per32 : i32 %r32 = index.cast %r : index to i32
  %in = scalar.cmpi slt, %r32, %rows : i32 %on = scf.select %in, %i1, %i0 : i32
  %lv = buffer.view %live[%o0] : buffer -> view<[%n]x4xi32>
  view.store %on, %lv[%r, 2] : i32, view<[%n]x4xi32>
  kernel.return
}
"""


def mix_identity():
    return """
kernel.def target(@x3_w32) export("ds4_mix_identity") @ds4_mix_identity(%t: index) {
  %c1 = index.constant 1 : index %c32 = index.constant 32 : index
  kernel.launch.config workgroups(%t, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
} launch(%mix_arg: buffer, %t_arg: index) {
  %mix = buffer.assume.noalias %mix_arg : buffer
  %t = index.assume %t_arg [range(%t_arg, 1, 8192)] : index
  %tok_r = kernel.workgroup.id<x> : index %tok = index.assume %tok_r [lt(%tok_r, %t)] : index
  %lane_r = kernel.subgroup.lane.id : index %lane = index.assume %lane_r [range(%lane_r, 0, 31)] : index
  %o0 = index.constant 0 : offset %c0 = index.constant 0 : index
  %mv = buffer.view %mix[%o0] : buffer -> view<[%t]x32xf32>
  %one = scalar.constant 1.0 : f32 %zero = scalar.constant 0.0 : f32
  %first = index.cmp eq, %lane, %c0 : index
  %v = scf.select %first, %one, %zero : f32
  view.store %v, %mv[%tok, %lane] : f32, view<[%t]x32xf32>
  kernel.return
}
"""


CHUNK = 65536


def fork_copy():
    """Per span: a sequence's first span clears the slot's stash flag (gen_ds4tail). If it starts at its row's fork position (> 0) and the reader slot differs from the writer slot, copy the whole
    DS4 slot (rings + pending pairs) reader -> writer, so every kernel can read history from the writer. 64 KiB per workgroup."""
    nch = (SLOT_BYTES + CHUNK - 1) // CHUNK
    return f"""
kernel.def target(@x3_w32) export("ds4_fork_copy") @ds4_fork_copy(%spans: index) {{
  %c1 = index.constant 1 : index %cn = index.constant {nch} : index %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%spans, %cn, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%meta_arg: buffer, %origins_arg: buffer, %arena_arg: buffer, %spans_arg: index) {{
  %meta, %origins, %arena = buffer.assume.noalias %meta_arg, %origins_arg, %arena_arg : buffer, buffer, buffer
  %spans = index.assume %spans_arg [range(%spans_arg, 1, 8192)] : index
  %sp_r = kernel.workgroup.id<x> : index %sp = index.assume %sp_r [lt(%sp_r, %spans)] : index
  %ch_r = kernel.workgroup.id<y> : index %ch = index.assume %ch_r [range(%ch_r, 0, {nch - 1})] : index
  %li_r = kernel.workitem.id<x> : index %li = index.assume %li_r [range(%li_r, 0, 255)] : index
  %o0 = index.constant 0 : offset %c16o = index.constant 16 : offset %c0 = index.constant 0 : index
  %i0 = scalar.constant 0 : i32
  %hdr = buffer.view %meta[%o0] : buffer -> view<4xi32>
  %cnt32 = view.load %hdr[%c0] : view<4xi32> -> i32
  %sp32 = index.cast %sp : index to i32
  %inr = scalar.cmpi slt, %sp32, %cnt32 : i32
  %pk = buffer.view %meta[%c16o] : buffer -> view<[%spans]x9xi32>
  %c1x = index.constant 1 : index %c3x = index.constant 3 : index %c0y = index.constant 0 : index
  %len32 = view.load %pk[%sp, %c0y] : view<[%spans]x9xi32> -> i32
  %st32 = view.load %pk[%sp, %c1x] : view<[%spans]x9xi32> -> i32
  %row32 = view.load %pk[%sp, %c3x] : view<[%spans]x9xi32> -> i32
  %live = scalar.cmpi sgt, %len32, %i0 : i32
  %ok0 = scalar.andi %inr, %live : i1
  %rowok = scalar.cmpi sge, %row32, %i0 : i32
  %ok1 = scalar.andi %ok0, %rowok : i1
  %first = scalar.cmpi eq, %st32, %i0 : i32 %fresh = scalar.andi %ok1, %first : i1
  scf.if %fresh {{
    %none = scalar.constant 0 : i32 %rowf = scalar.maxsi %row32, %i0 : i32 %rowf_r = index.cast %rowf : i32 to index %rowx = index.assume %rowf_r [range(%rowf_r, 0, 1023)] : index
    %wslot = func.call @ds4_slot_base(%origins, %rowx) : (buffer, index) -> (offset)
    %vbit = index.constant {gen_ds4tail.STASHOFF + 4 if TAIL_ONCE else HISTOFF + 60} : offset %vo = index.add %wslot, %vbit : offset %vv = buffer.view %arena[%vo] : buffer -> view<1xi32>
    view.store %none, %vv[%c0] : i32, view<1xi32>
  }}
  scf.if %ok1 {{
    %rowc = scalar.maxsi %row32, %i0 : i32
    %row_r = index.cast %rowc : i32 to index %row = index.assume %row_r [range(%row_r, 0, 1023)] : index
    %stride = index.constant 40 : offset
    %ro = index.scale %row, %stride : index, offset -> offset
    %rec = buffer.view %origins[%ro] : buffer -> view<5xi64>
    %c4x = index.constant 4 : index
    %rd64 = view.load %rec[%c0] : view<5xi64> -> i64 %wr64 = view.load %rec[%c1x] : view<5xi64> -> i64
    %fk64 = view.load %rec[%c3x] : view<5xi64> -> i64
    %st64 = scalar.extsi %st32 : i32 to i64
    %z64 = scalar.constant 0 : i64
    %atfork = scalar.cmpi eq, %st64, %fk64 : i64
    %pos = scalar.cmpi sgt, %st64, %z64 : i64
    %differ = scalar.cmpi ne, %rd64, %wr64 : i64
    %a1 = scalar.andi %atfork, %pos : i1 %go = scalar.andi %a1, %differ : i1
    scf.if %go {{
      %rdb = scalar.assume %rd64 [range(%rd64, 0, 9223372036854775807)] : i64
      %wrb = scalar.assume %wr64 [range(%wr64, 0, 9223372036854775807)] : i64
      %rdo = index.cast %rdb : i64 to offset %wro = index.cast %wrb : i64 to offset
      %cb = index.constant {CHUNK} : offset
      %co = index.scale %ch, %cb : index, offset -> offset
      %src0 = index.add %rdo, %co : offset %dst0 = index.add %wro, %co : offset
      %lb = index.constant 256 : offset
      %lo = index.scale %li, %lb : index, offset -> offset
      %src = index.add %src0, %lo : offset %dst = index.add %dst0, %lo : offset
      %sv = buffer.view %arena[%src] : buffer -> view<64xi32>
      %dv = buffer.view %arena[%dst] : buffer -> view<64xi32>
      %v = vector.load %sv[%c0] : view<64xi32> -> vector<64xi32>
      vector.store %v, %dv[%c0] : vector<64xi32>, view<64xi32>
    }}
  }}
  kernel.return
}}
"""


def head_rewrite(program, G):
    """The trunk head (g_head_mv pair on "output.weight") -> gather -> EXL3 act/mv/epi into the logits -> chunk partials."""
    import gen_x3mm16
    tens = G["cfg"]["tensors"]
    par = re.compile(r'  %head = command\.parameter (%\w+), "(?:output|embed)\.weight" : view<\d+xi8>\n')
    blk = re.compile(r'  scf\.if %\w+ \{\n    kernel\.launch @g_head_mv\[(%\w+)\]\((%\w+), (%\w+), (%\w+), %h, %head, (%\w+), (%\w+)\) : [^\n]*\n'
                     r'  \} else \{\n    kernel\.launch @g_head_mv_t4\[[^\n]*\n  \}\n')
    hb = {n: tens[f"head.{n}"]["bytes"] for n in ("trellis", "suh", "svh")}
    k2 = int(tens["head.trellis"]["shape"][0]) // 8
    out, pos, n = [], 0, 0
    for m in par.finditer(program):
        b = blk.search(program, m.end())
        assert b, "head launch block not found after the head parameter"
        Sv, _, T, META, PART, LOG = b.groups()
        n += 1
        root = m.group(1)
        out.append(program[pos:m.start()])
        out.append("".join(f'  %head_{k}{n} = command.parameter {root}, "head.{k}" : view<{hb[k]}xi8>\n' for k in hb))
        out.append(program[m.end():b.start()])
        tv, sv, vv = (f"view<{hb[k]}xi8>" for k in ("trellis", "suh", "svh"))
        hp_lines, hp_type = after_scratch(f"%hpart{n}", f"%hp_sz{n}", 0)
        text = (f"""  %hsel_rb{n} = index.constant {H * 4} : offset
  %hsel_sz{n} = index.scale {Sv}, %hsel_rb{n} : index, offset -> offset
  %hsel{n} = buffer.alloca<global> align(256) %hsel_sz{n} : buffer
  %hxr{n} = buffer.alloca<global> align(256) %hsel_sz{n} : buffer
  %hp_rb{n} = index.constant {4 * V * 4} : offset
{gen_x3mm16.rows16(Sv, f"%hp16_{n}")}
  %hp_sz{n} = index.scale %hp16_{n}, %hp_rb{n} : index, offset -> offset
{hp_lines}  %hk{n} = index.constant {H} : index %hz{n} = index.constant 0 : index %hv{n} = index.constant {V} : index
  %hk2_{n} = index.constant {k2} : index
  kernel.launch @g_nc_head_gather[{Sv}]({Sv}, {T}, {META}, %h, %hsel{n}) : [index](index, index, buffer, buffer, buffer)
  kernel.launch @x3rt_act_k{H}[{Sv}](%hsel{n}, %head_suh{n}, %hxr{n}, {Sv}, %hk{n}, %hz{n}) : [index](buffer, {sv}, buffer, index, index, index)
  %hl_rb{n} = index.constant 16 : offset %hl_sz{n} = index.scale {Sv}, %hl_rb{n} : index, offset -> offset
  %hlive{n} = buffer.alloca<global> align(256) %hl_sz{n} : buffer %hone{n} = index.constant 1 : index
  kernel.launch @ds4_rows_live[{Sv}]({META}, %hlive{n}, {Sv}, %hone{n}) : [index](buffer, buffer, index, index)
  %h8f{n} = index.constant 5 : index %h8{n} = index.cmp uge, {Sv}, %h8f{n} : index
  scf.if %h8{n} {{
  kernel.launch @{gen_x3mm16.name(k2, 4, live=True)}[{Sv}, %hv{n}]({Sv}, %hk{n}, %hv{n}, %hxr{n}, %head_trellis{n}, %hpart{n}, %hlive{n}) : [index, index](index, index, index, buffer, {tv}, buffer, buffer)
  kernel.launch @x3rt_epi16_n{V}_s4[{Sv}](%hpart{n}, %head_svh{n}, {LOG}, {Sv}, %hv{n}, %hz{n}, %hz{n}) : [index](buffer, {vv}, buffer, index, index, index, index)
  }} else {{
  kernel.launch @x3rt_mv_n{V}_k{H}_s4_lv[{Sv}](%hxr{n}, %head_trellis{n}, %hpart{n}, {Sv}, %hk2_{n}, %hlive{n}) : [index](buffer, {tv}, buffer, index, index, buffer)
  kernel.launch @x3rt_epi_n{V}_s4[{Sv}](%hpart{n}, %head_svh{n}, {LOG}, {Sv}, %hv{n}, %hz{n}, %hz{n}) : [index](buffer, {vv}, buffer, index, index, index, index)
  }}
  kernel.launch @g_nc_head_partials[{Sv}]({Sv}, {META}, {LOG}, {PART}) : [index](index, buffer, buffer, buffer)
""")
        out.append("\n".join(retype(ln, {f"%hpart{n}": hp_type}) for ln in text.split("\n")))
        pos = b.end()
    out.append(program[pos:])
    assert n >= 1
    return "".join(out)


def phead_rewrite(program, G):
    return program


def strip_dead_scratch(text):
    """Drops the trunk's generic scratch buffers that no DS4 launch reads or writes (the server charges for every alloca)."""
    def program(m):
        body = m.group(0)
        for name in re.findall(r"(%\w+) = buffer\.alloca<global>", body):
            if len(re.findall(re.escape(name) + r"\b", body)) == 1:
                body = re.sub(r" *" + re.escape(name) + r" = buffer\.alloca<global> align\(\d+\) %\w+ : buffer", "", body)
        return body
    return re.sub(r"command\.def public @\w+\(\).*?\n}\n", program, text, flags=re.S)


PART_COPIES = {1: ("rope.plain.hi", "rope.plain.lo"), 2: ("rope.yarn.hi", "rope.yarn.lo", "engram.tmap")}   # ds4/make_aux_parts.py


def split_parts(program, names):
    """A target program's text cut at its "// ds4:part k" lines into one program per part (names[k] = its export name, the last part
    keeps the program's own). Every part repeats the pure text before it (constants, parameters, scratch) that it still needs and the
    trunk's launches before part 0 (the token records)."""
    head, body = program[:program.index("{\n") + 2], program[program.index("{\n") + 2:program.rindex("}")]
    cuts = re.split(r"  // ds4:part \d+\n", body)
    flat = lambda text: re.sub(r"( : [^\n:=]*?) +(?=%\w+ = (?:index|buffer|scf\.select|command))", r"\1\n  ", text)
    parts = []
    for k in range(1, len(cuts)):
        pure, depth = [], 0
        for ln in "".join(cuts[1:k]).split("\n"):
            if not depth and "{" not in ln and "kernel.launch" not in ln and ln.strip() and not ln.strip().startswith("//") and ln.strip() != "}":
                pure.append(ln)
            depth += ln.count("{") - ln.count("}")
        text = (cuts[0] + "\n".join(pure) + "\n" + cuts[k] + ("" if k == len(cuts) - 1 else "  command.return\n")).split("\n")
        text = [x for ln in text for x in (flat(ln).split("\n") if "{" not in ln and "kernel.launch" not in ln else [ln])]
        while True:
            uses = {}
            for ln in text:
                for v in re.findall(r"%\w+", ln):
                    uses[v] = uses.get(v, 0) + 1
            keep = [ln for ln in text if not ((m := re.match(r"\s*(%\w+) = (?:index\.|buffer\.(?:view|alloca)|command\.parameter|scf\.select|scalar\.constant|config\.get|func\.call readonly)", ln))
                                              and "{" not in ln and uses[m[1]] == 1)]
            if len(keep) == len(text):
                break
            text = keep
        h = head if k == len(cuts) - 1 else re.sub(r"public @\w+\(\) launch\((.*?%tokens: buffer).*?\) \{", rf"public @{names[k - 1]}() launch(\1) {{", head)
        part = h + "\n".join(ln for ln in text if ln.strip()) + "\n}\n"
        for n in PART_COPIES.get(k - 1, ()):
            part = part.replace(f'command.parameter %weights, "{n}"', f'command.parameter %weights, "{n}.p{k - 1}"')
        parts.append(part)
    return parts


def draft_config():
    return gen_ds4_draft.config()


def draft_facts(cfg, g):
    return {}


def draft_programs(g):
    return gen_ds4_draft.programs(_TENS)


def draft_kernels(g):
    return gen_ds4_draft.kernel_text()
