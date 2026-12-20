"""Command text of one DeepSeek-V4.1 attention block, shared by the block test and the kit arch module.

The caller supplies:
  W(name) -> SSA value of tensor `name` (quant / aux key), and TY(value) -> its type text in a launch list;
  scratch buffers (SSA names fixed below) and the per-epoch values %t, %info, %meta, %origins, %arena, %blocks, %pool.
Scratch (f32 unless noted): %h [t][5120] (attention input, normed), %qa [t][1280], %qr [t][1280], %q [t][32768],
%kvr [t][512], %kv [t][512], %kraw / %sraw / %lat [t][512], %sel [t][512] i32, %selflag [t] i32, %o [8][t][4096],
%ya [t][8192], %y [t][5120], %xr [t][8192] (rotated input), %part [S][t][32768].
Prefill (gemm) runs the wide chain wq_b -> attention -> wo_a -> wo_b in strips of STRIP rows (after loom-fun's *_strip kernels): %q [STRIP][32768] f16,
%xo0 .. %xo7 [STRIP][4096] f16 (the wo_a GEMM inputs), %wp0 .. %wp7 [STRIP][1024] f16 (their partials, over the dead %q), %ya, %xr and %part hold one strip, %sel_abs (index) is %sel's byte in %residual.
Constants: %c0x (index 0), %ringoff (index, byte offset of the ring in the row slot), %pendoff.
"""
import gen_x3gemm as xg
import gen_x3mm16 as m16
from gen_ds4kv import PACKED

CFG = None
STRIP = 1024   # rows: a strip's activations and partials stay in the 32 MB cache (wo_b at 4,096 rows: 20.5 ms in one piece, 3.2 ms per 1,536 rows)


def splits(n, k):
    """K splits of the decode matvec: the power of two at or below what gives (n / 128) * splits >= 192 workgroups, in
    [2, 16] and at most k / 128 (measured: uneven or single splits of the large matrices are slower)."""
    want = min(-(-192 // (n // 128)), 16, k // 128)
    p = 1
    while p * 2 <= want:
        p *= 2
    return max(2, p) if k >= 256 else 1


def cfg():
    global CFG
    if CFG is None:
        import json
        from pathlib import Path
        CFG = json.loads((Path(__file__).resolve().parent.parent / "ref/ds-inference/config.json").read_text())
    return CFG


class Ctx:
    live = False
    narrow = False
    strip_linear = False   # linear runs its act -> GEMM -> epi chain in strips
    strip_count = 0

    def __init__(self, W, TY, k2_of, planes, gemm=False):
        self.W, self.TY, self.k2_of, self.planes, self.gemm = W, TY, k2_of, planes, gemm
        self.kernels = set()   # (kind, args) needed
        self.lines = []

    def emit(self, s):
        self.lines.append(s)

    def launch(self, kern, grid, args):
        vals = ", ".join(args)
        tys = ", ".join(self.TY(a) for a in args)
        self.emit(f"  kernel.launch @{kern}[{grid}]({vals}) : [index]({tys})")

    def linear(self, name, x, k, n, y, xs=None, xoff="%c0x", ys=None, yoff="%c0x", acc="%c0x", small=False, big=False, scratch=("%xr", "%part")):
        """small, big: only the decode-shaped or the prefill path (the caller has its own %gbig branch). scratch: the decode path's inputs and partials."""
        s = splits(n, k)
        self.kernels |= {("act", k), ("mv", n, k, s), ("epi", n, s)}
        xs = xs or f"%c{k}x"
        ys = ys or f"%c{n}x"
        self.consts(k, n)
        k2 = self.k2_of(name)
        tile = self.gemm and not small and k % 64 == 0 and xg.big_tile(n, k)
        if tile:
            bm, bn = tile
            self.kernels |= {("act_h", k), ("x3gb", k2, bm, bn), ("epih", n)}
            if not big:
                self.emit("  scf.if %gbig {")
            if self.strip_linear:
                self.strips({}, lambda: self.linear_strip(name, x, k, n, y, (xs, xoff), (ys, yoff), acc))
            else:
                self.launch(f"x3rt_act_k{k}_h", "%t", [x, self.W(name + ".suh"), "%xr", "%t", xs, xoff])
                self.gemm_tile(name, k, n, "%xr")
                self.launch(f"x3rt_epi_n{n}_s1_h", "%t", ["%part", self.W(name + ".svh"), y, "%t", ys, acc, yoff])
            if big:
                return
            self.emit("  } else {")
        xr, part = scratch
        self.launch(f"x3rt_act_k{k}", "%t", [x, self.W(name + ".suh"), xr, "%t", xs, xoff])
        self.matvec(n, k, s, k2, [xr, self.W(name + ".trellis"), part], [self.W(name + ".svh"), y, "%t", ys, acc, yoff])
        if tile:
            self.emit("  }")

    def gemm_tile(self, name, k, n, xr, grid="%t64", rows="%t64"):
        """The big-tile GEMM alone: f16 rows xr [rows][k] -> %part f16 [rows][n]."""
        k2 = self.k2_of(name)
        bm, bn = xg.big_tile(n, k)
        self.consts(k, n)
        self.kernels.add(("x3gb", k2, bm, bn))
        tr = self.W(name + ".trellis")
        self.emit(f"  kernel.launch @{xg.big_name(k2, bm, bn)}[{grid}, %c{n}x]({rows}, %c{k}x, %c{n}x, {xr}, {tr}, %part) : "
                  f"[index, index](index, index, index, buffer, {self.TY(tr)}, buffer)")

    def strips(self, views, body):
        """body() once per strip of STRIP rows from %r0 on: %ts rows (%ts64 for the GEMMs) of which %gs (%gs64) are launched: tails
        (gen_ds4.tail_lines) have fewer live rows than the epoch. views: {name: (buffer, base byte offset or None, bytes a row)}."""
        self.consts(STRIP)
        self.emit(f"  scf.for %r0 = [%c0x to %t step %c{STRIP}x] unroll {{")
        self.emit(f"  %ts_left = index.sub %t, %r0 : index %ts = index.min %ts_left, %c{STRIP}x : index %ts64_left = index.sub %t64, %r0 : index %ts64 = index.min %ts64_left, %c{STRIP}x : index")
        self.emit("  %gs_rows = index.add %t, %c0x : index")
        self.emit("  %gs64_rows = index.add %t64, %c0x : index")
        for g in ("gs", "gs64"):
            self.emit(f"  %{g}_hi = index.max %{g}_rows, %r0 : index %{g}_left = index.sub %{g}_hi, %r0 : index %{g} = index.min %{g}_left, %c{STRIP}x : index")
        for n, (buf, base, row) in views.items():
            self.emit(f"  %{n}_rb = index.constant {row} : offset %{n}_ro = index.scale %r0, %{n}_rb : index, offset -> offset %{n}_rz = index.scale %ts, %{n}_rb : index, offset -> offset %{n}_len = index.cast %{n}_rz : offset to index")
            at = f"%{n}_ro"
            if base:
                self.emit(f"  %{n}_bo = index.cast {base} : index to offset %{n}_o = index.add %{n}_bo, %{n}_ro : offset")
                at = f"%{n}_o"
            self.emit(f"  %{n} = buffer.view {buf}[{at}] : buffer -> view<[%{n}_len]xi8>")
        body()
        self.emit("  }")

    def linear_strip(self, name, x, k, n, y, xw=None, yw=None, acc="%c0x"):
        """The big-tile path of linear over one strip. xw / yw: (row stride, offset) of x / y when they hold the epoch's rows, None when they
        hold the strip's; y None: the result stays in %part."""
        self.kernels |= {("act_h", k), ("epih", n)}
        self.consts(k, n)
        self.strip_count += 1
        at = []
        for v, w, dflt in (("lx", xw, k), ("ly", yw, n)):
            if w:
                self.emit(f"  %{v}_{self.strip_count} = index.madd %r0, {w[0]}, {w[1]} : index")
            at.append((w[0], f"%{v}_{self.strip_count}") if w else (f"%c{dflt}x", "%c0x"))
        self.launch(f"x3rt_act_k{k}_h", "%gs", [x, self.W(name + ".suh"), "%xr", "%ts", *at[0]])
        self.gemm_tile(name, k, n, "%xr", "%gs64", "%ts64")
        if y:
            self.launch(f"x3rt_epi_n{n}_s1_h", "%gs", ["%part", self.W(name + ".svh"), y, "%ts", at[1][0], acc, at[1][1]])

    def matvec(self, n, k, s, k2, bufs, out, G=1):
        """Matvec and epilogue. One weight pass per 4 rows; from 5 rows on one per 16 (per 8 for shapes off the 256 x 64 tile). live: rows
        past the epoch's last live one are not computed. narrow: at most 4 live rows take the 4-row loops, whatever the epoch's shape (%gnl, %gwl). bufs: xr, trellis, part; out: the epilogue's arguments after part."""
        info = ["%info"] if self.live else []
        sfx = "_lv" if self.live else ""
        g = f"_g{G}" if G > 1 else ""
        kern, args = f"x3rt_mv_n{n}_k{k}_s{s}{g}", [*bufs, "%t", f"%k2_{k2}", *info]
        wide = m16.fits(n, k)
        epi = lambda v: self.launch(f"x3rt_{v}_n{n}_s{s}{g}", "%t", [bufs[2], *out])
        self.emit("  scf.if %gb8 {")
        if wide:
            self.consts(k, n)
            self.kernels |= {("mm16", k2, s, G, self.live), ("epi16", n, s, G)}
            vals = ["%t", f"%c{k}x", f"%c{n}x", *bufs, *info]
            grid = "%t"
            if self.narrow:
                grid = "%gwl"
                self.kernels.add(("mv16", n, k, s, G))
                self.launch(m16.narrow_name(n, k, s, G), "%gnl", args)
            self.emit(f"  kernel.launch @{m16.name(k2, s, G, self.live)}[{grid}, %c{n}x]({', '.join(vals)}) : [index, index]({', '.join(self.TY(v) for v in vals)})")
            epi("epi16")
        else:
            self.launch(kern + "_b8" + sfx, "%t", args)
        self.emit("  } else {")
        self.launch(kern + sfx, "%t", args)
        if wide:
            epi("epi")
        self.emit("  }")
        if not wide:
            epi("epi")

    def consts(self, *vals):
        for v in vals:
            self.kernels.add(("const", v))


def compressor(ctx, L):
    """KV source layer L: the pooled latent and the indexer key of every token of %h, stored on their planes."""
    c = cfg()
    p = f"layers.{L}.attn"
    ratio, src, plane, W = c["compress_ratios"][L], L, f"%plane{L}", ctx.W
    cp = p + ".compressor"
    ctx.linear(cp + ".wkv", "%h", 5120, 512, "%kraw")
    if ratio > 1:
        ctx.linear(cp + ".wgate", "%h", 5120, 512, "%sraw")
    ctx.launch(f"ds4_comp_r{ratio}", "%t", ["%kraw", "%sraw" if ratio > 1 else "%kraw", W(cp + ".norm.weight"), "%info",
                                            "%meta", "%origins", "%arena", "%lat", "%t", f"%pendoff{src}"])
    if ratio > 1:
        ctx.launch("ds4_pend_store", "%t", ["%kraw", "%sraw", "%info", "%meta", "%origins", "%arena", "%t", f"%pendoff{src}"])
    rp = f"_off{ratio - 1}" if ratio > 1 else ""
    ip = p + ".indexer"
    ctx.linear(ip + ".wk", "%lat", 512, 128, "%ikr")
    ctx.launch("ds4_rmsnorm_128", "%t", ["%ikr", W(ip + ".k_norm.weight"), "%ik", "%info", "%t", "%c128x", "%c128x"])
    ctx.launch(f"ds4_rope_1x128_yarn{rp}", "%t", ["%ik", "%info", W("rope.yarn.hi"), W("rope.yarn.lo"), "%t"])
    if PACKED:
        ctx.launch(f"ds4_key_store_r{ratio}", "%t", ["%ik", "%info", "%origins", "%arena", "%t", f"%ibo{src}", "%blocks"])
    else:
        ctx.launch(f"ds4_plane_store_128_r{ratio}", "%t", ["%ik", "%info", "%origins", "%arena", "%t", "%pidx", f"%ibo{src}",
                                                          "%blocks", "%pool"])
    ctx.launch(f"ds4_rope_1x512_yarn{rp}", "%t", ["%lat", "%info", W("rope.yarn.hi"), W("rope.yarn.lo"), "%t"])
    if PACKED:
        ctx.launch(f"ds4_comp_store_r{ratio}", "%t", ["%lat", "%info", "%origins", "%arena", "%t", plane, "%blocks"])
    else:
        ctx.launch(f"ds4_plane_store_512_r{ratio}", "%t", ["%lat", "%info", "%origins", "%arena", "%t", plane, "%c0x",
                                                          "%blocks", "%pool"])


def index_strips(ctx, L, src, ratio):
    """Packed KV: the selection of %t rows into %sel over strips of %ixr{ratio} rows (one strip of score scratch), the scores of a row
    split over %ixp{ratio} workgroups. Layer 20 also leaves its candidate blocks in %cand for the index layers after it."""
    cands = cfg()["candidate_source_layer"]
    sfx, extra = ("_c", ["%cand"]) if L > cands else ("", [])
    at, rows, nmax = f"%ixs{L}", f"%ixw{L}", f"%ixn{ratio}"
    ctx.emit(f"  scf.for {at} = [%c0x to %t step %ixr{ratio}] unroll {{")
    ctx.emit(f"  %ixe{L} = index.max %t, {at} : index %ixl{L} = index.sub %ixe{L}, {at} : index {rows} = index.min %ixl{L}, %ixr{ratio} : index")
    args = ["%iq", "%iw", "%info", "%origins", "%arena", "%scr", *extra, at, f"%ixp{ratio}", "%t", f"%ibo{src}", "%blocks", nmax]
    ctx.emit(f"  kernel.launch @ds4_idx_score_r{ratio}{sfx}[{rows}, %ixp{ratio}]({', '.join(args)}) : [index, index]({', '.join(ctx.TY(a) for a in args)})")
    if L == cands:
        ctx.launch("ds4_idx_cand", rows, ["%info", "%scr", "%cand", at, "%t", nmax])
    ctx.launch(f"ds4_idx_pick_r{ratio}{sfx}", rows, ["%info", "%scr", "%sel", *extra, at, "%t", nmax])
    ctx.emit("  }")


def attention(ctx, L, compress=True):
    c = cfg()
    p = f"layers.{L}.attn"
    ratio = c["compress_ratios"][L]
    tab = "yarn" if ratio else "plain"
    W = ctx.W
    ctx.consts(1280, 32768, 512, 8192, 4096, 1024, 5120, 128)

    def query(**path):
        ctx.linear(p + ".wq_a", "%h", 5120, 1280, "%qa", **path)
        ctx.launch("ds4_rmsnorm_1280", "%t", ["%qa", W(p + ".q_norm.weight"), "%qr", "%info", "%t", "%c1280x", "%c1280x"])

    def keys(**path):
        ctx.linear(p + ".wkv", "%h", 5120, 512, "%kvr", **path)
        ctx.launch("ds4_rmsnorm_512", "%t", ["%kvr", W(p + ".kv_norm.weight"), "%kv", "%info", "%t", "%c512x", "%c512x"])
        ctx.launch(f"ds4_rope_1x512_{tab}", "%t", ["%kv", "%info", W(f"rope.{tab}.hi"), W(f"rope.{tab}.lo"), "%t"])
        if PACKED:
            ctx.launch("ds4_kv_fp8", "%t", ["%kv", "%info", "%t"])
    if ctx.gemm:
        ctx.emit("  scf.if %gbig {")
        query(big=True)
        keys(big=True)
        ctx.emit("  } else {")
        ctx.emit("  command.concurrent {")
        ctx.emit("  command.serial {")
        query(small=True)
        ctx.emit("  }")
        ctx.emit("  command.serial {")
        keys(small=True, scratch=("%xk", "%pk"))
        ctx.emit("  }")
        ctx.emit("  }")
        ctx.emit("  }")
    else:
        query()
        keys()
    rope = [W(f"rope.{tab}.hi"), W(f"rope.{tab}.lo")]
    if not ctx.gemm:
        ctx.linear(p + ".wq_b", "%qr", 1280, 32768, "%q", small=True)
        ctx.launch(f"ds4_rope_64x512_{tab}", "%t", ["%q", "%info", *rope, "%t"])
    plane = "%c0x"
    if ratio:
        src = max(s for s in c["kv_source_layers"] if s <= L)
        plane = f"%plane{src}"
        if L == src and compress:
            compressor(ctx, L)
        if L in c["index_source_layers"]:
            ip = p + ".indexer"
            ctx.linear(ip + ".wq_b", "%qr", 1280, 4096, "%iq")
            ctx.launch("ds4_rope_32x128_yarn", "%t", ["%iq", "%info", W("rope.yarn.hi"), W("rope.yarn.lo"), "%t"])
            ctx.launch("ds4_wproj", "%t", ["%h", W(ip + ".weights_proj.weight"), "%iw", "%info", "%t"])
            pick = ["%iq", "%iw", "%info", "%origins", "%arena", "%sel", "%scr", "%t", "%pidx", f"%ibo{src}", "%blocks", "%pool", f"%nmax{ratio}"]
            if PACKED:
                index_strips(ctx, L, src, ratio)
            else:
                if ctx.gemm:
                    ctx.emit("  scf.if %gbig {")
                    ctx.launch(f"ds4_idx_select_mm_r{ratio}", "%t", pick)
                    ctx.emit("  } else {")
                ctx.launch(f"ds4_idx_select_r{ratio}", "%t", pick)
                if ctx.gemm:
                    ctx.emit("  }")
    wn = f"ds4.woa.{L}"
    att = ["%q", "%kv", "%info", "%meta", "%origins", "%arena", "%sel", W(p + ".attn_sink")]
    where = ["%t", f"%layer{L}", plane, "%ringoff", "%blocks", "%pool"]
    G = c["o_groups"]
    ctx.consts(*(g for g in range(G)), *(g * 1024 for g in range(G)))
    if ctx.gemm:
        k2, (bm, bn) = ctx.k2_of(f"{p}.wo_a.slice.0"), xg.big_tile(1024, 4096)
        tr, suh, svh = (W(f"{wn}.{part}") for part in ("trellis", "suh", "svh"))
        sl = [W(f"{p}.wo_a.slice.{g}.{part}") for g in range(G) for part in ("suh", "svh")]
        s = splits(1024, 4096)
        ctx.kernels |= {("x3gbg", k2, bm, bn), ("epih", 1024), ("touch", 1 + G), ("touch", len(sl)), ("attn_pf",),
                        ("act_g", 4096, G), ("mv_g", 1024, 4096, s, G), ("epi_g", 1024, s, G)}

        def strip():
            ctx.linear_strip(p + ".wq_b", "%qr", 1280, 32768, None, ("%c1280x", "%c0x"))
            ctx.launch("ds4_q_fin", "%gs", ["%part", W(p + ".wq_b.svh"), "%info_s", *rope, "%q", "%ts"])
            ctx.launch(f"ds4_attn_px_r{ratio}", "%gs", ["%q", "%kv", "%info_s", *att[3:6], "%sel_s", att[7], *rope, suh, *(f"%xo{g}" for g in range(8)), "%ts", *where[1:]])
            # a slice alone has fewer workgroups than the chip has compute units
            ctx.emit("  command.concurrent {")
            for g in range(G):
                ctx.emit(f"  kernel.launch @{xg.big_name(k2, bm, bn)}_grp[%gs64, %c1024x](%ts64, %c4096x, %c1024x, %xo{g}, {tr}, %wp{g}, %c{g}x) : "
                         f"[index, index](index, index, index, buffer, {ctx.TY(tr)}, buffer, index)")
            ctx.emit("  }")
            ctx.emit("  command.concurrent {")
            for g in range(G):
                ctx.launch("x3rt_epi_n1024_s1_h", "%gs", [f"%wp{g}", sl[2 * g + 1], "%ya", "%ts", "%c8192x", "%c0x", f"%c{g * 1024}x"])
            ctx.emit("  }")
            ctx.linear_strip(p + ".wo_b", "%ya", 8192, 5120, "%y", None, ("%c5120x", "%c0x"))
        ctx.emit("  scf.if %gbig {")
        ctx.strips({"info_s": ("%info", None, 16), "sel_s": ("%residual", "%sel_abs", 2048)}, strip)
        ctx.launch(f"ds4_touch{1 + G}", "%t", [svh, *sl[::2], "%t"])
        ctx.emit("  } else {")
        ctx.linear(p + ".wq_b", "%qr", 1280, 32768, "%q", small=True)
        ctx.launch(f"ds4_rope_64x512_{tab}", "%t", ["%q", "%info", *rope, "%t"])
        ctx.launch(f"ds4_attn_pf_r{ratio}", "%t", [*att, "%part", *where])
        ctx.launch("ds4_attn_fin", "%t", ["%part", "%info", *rope, "%o", "%t"])
        ctx.launch(f"x3rt_act_k4096_g{G}", "%t", ["%o", suh, "%xr", "%t", "%c4096x", "%c0x"])
        ctx.matvec(1024, 4096, s, k2, ["%xr", tr, "%part"], [svh, "%ya", "%t", "%c8192x", "%c0x", "%c0x"], G)
        ctx.launch(f"ds4_touch{len(sl)}", "%t", sl + ["%t"])
        ctx.linear(p + ".wo_b", "%ya", 8192, 5120, "%y", small=True)
        ctx.emit("  }")
    else:
        ctx.launch(f"ds4_attn_r{ratio}", "%t", [*att, *rope, "%o", *where])
        for g in range(G):
            ctx.consts(g * 4096)
            ctx.emit(f"  %og{g} = index.mul %t, %c{g * 4096}x : index")
            ctx.linear(f"{p}.wo_a.slice.{g}", "%o", 4096, 1024, "%ya", xs="%c4096x", xoff=f"%og{g}", ys="%c8192x", yoff=f"%c{g * 1024}x")
        ctx.linear(p + ".wo_b", "%ya", 8192, 5120, "%y")
    ctx.launch("ds4_ring_store", "%t", ["%kv", "%info", "%meta", "%origins", "%arena", "%t", f"%layer{L}", "%ringoff"])


def kernels_text(ctx):
    import gen_exl3
    import gen_x3rt as rt
    import gen_ds4attn as A
    out = [gen_exl3.target(), A.offsets()]
    for kd in sorted(k for k in ctx.kernels if k[0] in ("act", "act_h", "mv", "epi", "epih")):
        out.append({"act": lambda k: rt.act(k[1]), "act_h": lambda k: rt.act(k[1], True), "mv": lambda k: rt.mv(k[1], k[2], k[3]),
                    "epi": lambda k: rt.epi(k[1], k[2]), "epih": lambda k: rt.epi(k[1], 1, half=True)}[kd[0]](kd))
    out.append(m16.library(ctx.kernels))
    for _, k2, bm, bn in sorted(k for k in ctx.kernels if k[0] == "x3gb"):
        out.append(xg.gemm_big(k2, bm, bn))
    for _, k2, bm, bn in sorted(k for k in ctx.kernels if k[0] == "x3gbg"):
        out.append(xg.gemm_big_grp(k2, bm, bn))
    lib = A.library()
    out.append(lib[lib.index(A.offsets()) + len(A.offsets()):])
    return "".join(out)


def const_text(ctx, extra=()):
    vals = sorted({v for k, *v in [(k[0], *k[1:]) for k in ctx.kernels] if k == "const" for v in v} | set(extra))
    return "".join(f"  %c{v}x = index.constant {v} : index\n" for v in vals)
