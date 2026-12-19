"""Hyper-connection (mHC) wiring of gen_llm.py's trunk for GGUF arch qwen4exp (generic path: Qwen4-35B-A3B and any other geometry
gen_qwen4exp.generic() configures; Qwen3.8-Flash-Next keeps its template package).

Math (llama.cpp src/models/qwen4exp.cpp): the residual is HC streams of H values per token, kept in F16 (%x16, [t][HC*H]).
Each attention / FFN block and the head reads them through a mixer:
    hn_s  = rmsnorm(x_s) * norm_s                     (per stream s; g_hc_pp*: "pre")
    lo    = down @ hn / HC,  inj = inject @ hn / HC   (down: rank x HC*H Q4_0, inject: HC x HC*H F32, folded into the pre kernel)
    gate  = up @ silu(lo)                            (up: HC*H x rank Q4_0; g_hc_act* then a GEMM / matvec)
    h     = 1/HC * sum_s sigmoid(gate_s) * hn_s       (g_hc_mix*, or the fused g_hcmx GEMM)
and the block output y returns to every stream: x_s += y * 2 sigmoid(inj_s) (fused into the next mixer's pre kernel, "post").
The head mixer has no inject ("ni") and writes the f32 streams (%x, the MTP drafter's carried hidden: x16o).

Kernels: gen_hc.py (pointwise), gen_hc_gemm.py (fused prefill GEMMs, %huge epochs: rows a multiple of 256), gen_ple.py (n-gram
per-layer embedding). Prepared weights (draft/prep_weights.hc_prep_entries): the BF16 down_inject / up / ssm_beta_alpha tensors
become copies at load: the mixers in the hc.weights format (HC_WEIGHTS: src, q8_0 or q4_0), the inject vectors and ssm_beta / alpha F32.

`%hc_mm` in the emitted text is the epoch-shape condition of the mixers' GEMM path: gen_llm replaces it with %mm when the drafting
programs define it (gen_draft.small_gemm), else %gemm.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "draft"))
import gen_hc  # noqa: E402
import gen_hc_gemm  # noqa: E402
import gen_hc_fused  # noqa: E402
import gen_hc_exact  # noqa: E402
import gen_hc_epi  # noqa: E402

QK, Q4B, Q8B = 32, 18, 34


class HC:
    """Geometry + text helpers. cfg: llm_config dict with "hc" (gen_qwen4exp.generic)."""

    def __init__(self, cfg):
        hc = cfg["hc"]
        self.cfg = cfg
        self.H, self.HC, self.R = cfg["hidden"], int(hc["count"]), int(hc["rank"])
        self.W = self.HC * self.H
        g = cfg.get("gdn") or {}
        self.geo = dict(hidden=self.H, hc=self.HC, rank=self.R, eps=cfg["rms_eps"], ks=gen_hc_gemm.KS,
                        ssm_state=g.get("head_k", 128), ssm_groups=g.get("k_heads", 16), ssm_inner=g.get("inner", 4096))
        # choice hc.weights (HC_WEIGHTS): the format of the prepared mixer matrices (down / up). src (default): each matrix keeps its
        # GGUF format (BF16 rows copied as BF16, Q8_0 rows byte for byte), no re-rounding of the checkpoint's values; self.src
        # (gen_llm: GGUF name -> type) says which, and self.fmt stays q8_0 for the Q8_0-only kernels (decode.hc.fused runs only
        # when both of a mixer's matrices are Q8_0). q8_0 / q4_0: every matrix re-quantized (fallback values; q4_0 is the
        # hand-built package's form). The fused prefill GEMMs (gen_hc_gemm.py) exist for all three; HC_FUSED_GEMM=0 turns them off
        self.fmt = os.environ.get("HC_WEIGHTS", "src")
        assert self.fmt in ("q4_0", "q8_0", "src"), f"HC_WEIGHTS={self.fmt}: src, q8_0 or q4_0"
        self.src_mode = self.fmt == "src"
        if self.src_mode:
            self.fmt = "q8_0"
        self.src = {}
        try:   # the fused prefill GEMMs need HC = 4 and whole tiles (gen_hc_gemm._check)
            gen_hc_gemm._check(self.geo)
            self.fused = os.environ.get("HC_FUSED_GEMM", "1") != "0"
        except AssertionError:
            self.fused = False
        # choice prefill.hc.rebuild (HC_PF_REBUILD): the %huge mixer stores no normalized rows. The pre kernel writes the combined
        # residual and its per-stream 1/rms only (g_hc_pp*_inv), the down GEMM rebuilds rmsnorm(x) * w from the f16 residual (w folded
        # into its weight tile, 1/rms into its per-split row scale: g_hcks_*_xr), the up GEMM's mix epilogue rebuilds it in f32 and
        # also writes the block input's f16 operand + row scales (g_hcmx_*_xr: no g_row_scale_f16 after it). The residual's rows get
        # a 64-value pad (x16_pad: a 16 KiB row stride was 2.4x slower in the GEMM's 256-row reads). Trunk mixers only (not the
        # head's x16o mixer, nor the MTP block's f32 one).
        self.rebuild = self.fused and os.environ.get("HC_PF_REBUILD", "0") not in ("", "0")
        if self.rebuild:
            self.geo["x16_pad"] = gen_hc.X16_PAD
        # choice prefill.hc.mix_tail (HC_PF_MIXTAIL): the %huge trunk mixer's up GEMM + mix (g_hcmx_*_kl) also writes the block
        # input's f16 operand and per-tile range flags, and g_hc_fx16 writes its row scales (redoing g_row_scale_f16 only on a
        # flagged row) instead of g_row_scale_f16 re-reading the f32 row; the mix epilogue loads hn 16 bytes at a time through
        # LDS. Same values in the same order as g_hcmx_*_kt + g_row_scale_f16_live (bit-exact). Not with prefill.hc.rebuild.
        self.mixtail = self.fused and not self.rebuild and os.environ.get("HC_PF_MIXTAIL", "0") not in ("", "0")
        # choice prefill.hc.mix_tile128 (HC_PF_MIX128): with prefill.hc.mix_tail, g_hcmx_*_m128_kl (128-row tiles, 36 KiB of LDS:
        # 3 workgroups per WGP, so one workgroup's DRAM-bound mix epilogue overlaps another's GEMM) instead of the m256 _kl
        self.mixtile = "m128" if self.mixtail and os.environ.get("HC_PF_MIX128", "0") not in ("", "0") else "m256"
        # choice prefill.hc.defer_res (HC_PF_DEFER): in %huge epochs the residual is stored once per trunk layer. The attention
        # mixer's post kernel (_nox) skips its x16 store and writes its inject weights (%hgx); the FFN mixer's (_dfr) redoes that
        # update from the MoE output it kept (%ym: the FFN block writes %ym instead of %y) before its own. Bit-exact (same f32
        # values rounded to f16 at the same points); -16 KiB of residual writes per row and layer, +8 KiB of y reads.
        self.defer = self.fused and not self.rebuild and os.environ.get("HC_PF_DEFER", "0") not in ("", "0")
        self._dfr_next = None
        # choice prefill.hc.dead_tile (HC_PF_DTILE, gen_llm swaps the post kernels to _dskt): the up GEMM + mix tail is the _klz
        # form, which mixes 0 for a dead row's hn instead of reading the zero row the post kernel no longer stores in a dead tile
        self.dtile = self.mixtail and os.environ.get("HC_PF_DTILE", "0") not in ("", "0")
        self.ggeo = dict(self.geo, prove_bounds=True)   # hrx-loom 0.3.0 compiles the k-split GEMM only with the extra assumes
        # choice decode.hc.fused (HC_DECODE_FUSED): the decode-shaped mixers of the trunk (packets of at most 4 tokens, f16
        # streams, not the head) as one launch with grid barriers (1) or three launches (3) of gen_hc_fused.py, or as
        # gen_hc_exact.py's one launch bit-identical to the chain (2), or gen_hc_epi.py's three launches bit-identical to it (4: act and
        # mix as last-arriver epilogues of the down / up matvecs); 0: five launches
        self.dfused = int(os.environ.get("HC_DECODE_FUSED", "0") or 0)
        assert self.dfused in (0, 1, 2, 3, 4), f"HC_DECODE_FUSED={self.dfused}: 0, 1, 2, 3 or 4"
        if self.dfused and not (gen_hc_exact.geo_ok(self.geo) if self.dfused in (2, 4) else gen_hc_fused.geo_ok(self.geo)):
            self.dfused = 0
        self.mvb_src = None   # gen_llm sets it with decode.hc.bf16_mv: K -> the 4-token BF16 mixer matvec text (gen_hc_mvb): fused BF16 mixers
        self.mv_src = None   # gen_llm sets it (K, R) -> its 4-token int8 Q8_0 matvec text: gen_hc_exact inlines the down matvec

    _SRC_NAME = ((re.compile(r"^(blk\.\d+\.hc_(?:attn|ffn))_down\.weight$"), r"\1_down_inject.weight"),
                 (re.compile(r"^(blk\.\d+\.hc_(?:attn|ffn))_up\.weight$"), r"\1_up.weight"),
                 (re.compile(r"^hc_out_(down|up)\.weight$"), r"output_hc_\1.weight"),
                 (re.compile(r"^(blk\.\d+\.nextn)\.hc_out_(down|up)\.weight$"), r"\1.hc_head_\2.weight"))

    def fmt_of(self, name):
        """The format of the prepared mixer matrix NAME: hc.weights, or with hc.weights src its GGUF source's (bf16 or q8_0)."""
        if not self.src_mode:
            return self.fmt
        for pat, rep in self._SRC_NAME:
            if pat.match(name):
                return "bf16" if self.src.get(pat.sub(rep, name), "bf16") == "bf16" else "q8_0"
        raise KeyError(f"hc.weights src: {name} is not a mixer matrix")

    # ------------------------------------------------------------------ tensors
    def tensors(self, layers, mtp_layers, recurrent, hv):
        """{name: {"type", "shape"}} of the prepared tensors the programs read (gen_llm adds them to TENS)."""
        H, W, R, HC = self.H, self.W, self.R, self.HC
        T = {}
        for L in list(range(layers)) + list(mtp_layers):
            for p in ("attn", "ffn"):
                T[f"blk.{L}.hc_{p}_down.weight"] = {"type": self.fmt_of(f"blk.{L}.hc_{p}_down.weight"), "shape": [W, R]}
                T[f"blk.{L}.hc_{p}_inject.weight"] = {"type": "f32", "shape": [W, HC]}
                T[f"blk.{L}.hc_{p}_up.weight"] = {"type": self.fmt_of(f"blk.{L}.hc_{p}_up.weight"), "shape": [R, W]}
            if L in recurrent:
                T[f"blk.{L}.ssm_alpha.weight"] = {"type": "f32", "shape": [H, hv]}   # the GGUF's BF16 values, exact
                T[f"blk.{L}.ssm_beta.weight"] = {"type": "f32", "shape": [H, hv]}
        for io in ("down", "up"):
            T[f"hc_out_{io}.weight"] = {"type": self.fmt_of(f"hc_out_{io}.weight"), "shape": [W, R] if io == "down" else [R, W]}
            for L in mtp_layers:
                T[f"blk.{L}.nextn.hc_out_{io}.weight"] = {"type": self.fmt_of(f"blk.{L}.nextn.hc_out_{io}.weight"), "shape": [W, R] if io == "down" else [R, W]}
        return T

    def bytes_of(self, fmt, n):
        return n * 4 if fmt == "f32" else n * 2 if fmt == "bf16" else n // QK * {"q4_0": Q4B, "q8_0": Q8B}[fmt]

    # ------------------------------------------------------------------ prologue
    def prologue(self):
        """Scratch of the mixers (after gen_llm's own allocations; %x is allocated HC*H wide by gen_llm)."""
        H, W, R, HC = self.H, self.W, self.R, self.HC
        return (f"  %nW = index.constant {W} : index\n  %nRP = index.constant {R} : index\n  %nRD = index.constant {R} : index\n"
                f"  %xw_bytes = index.constant {W * 4} : offset\n  %xw_size = index.scale %t, %xw_bytes : index, offset -> offset\n"
                f"  %xw16_bytes = index.constant {W * 2} : offset\n  %xw16_size = index.scale %t, %xw16_bytes : index, offset -> offset\n"
                f"  %rp_bytes = index.constant {R * 4} : offset\n  %rp_size = index.scale %t, %rp_bytes : index, offset -> offset\n"
                f"  %rp16_bytes = index.constant {R * 2} : offset\n  %rp16_size = index.scale %t, %rp16_bytes : index, offset -> offset\n"
                "  %hn = buffer.alloca<global> align(256) %xw_size : buffer\n"
                "  %hm = buffer.alloca<global> align(256) %xw_size : buffer\n"
                "  %hn16 = buffer.alloca<global> align(256) %xw16_size : buffer\n"
                + ("  %x16 = buffer.alloca<global> align(256) %xw16_size : buffer\n" if not self.rebuild else
                   f"  %xs16_bytes = index.constant {(W + self.geo['x16_pad']) * 2} : offset\n"
                   "  %xs16_size = index.scale %t, %xs16_bytes : index, offset -> offset\n"
                   "  %x16 = buffer.alloca<global> align(256) %xs16_size : buffer\n"
                   f"  %hir_bytes = index.constant {HC * 4} : offset\n  %hir_size = index.scale %t, %hir_bytes : index, offset -> offset\n"
                   "  %hir = buffer.alloca<global> align(256) %hir_size : buffer\n") +
                "  %s_hn = buffer.alloca<global> align(256) %scale_size : buffer\n"
                "  %hd = buffer.alloca<global> align(256) %rp_size : buffer\n"
                f"  %hdp_bytes = index.constant {gen_hc_gemm.KS * R * 4} : offset\n"
                "  %hdp_size = index.scale %t, %hdp_bytes : index, offset -> offset\n"
                "  %hdp = buffer.alloca<global> align(256) %hdp_size : buffer\n"
                "  %hdr = buffer.alloca<global> align(256) %rp_size : buffer\n"
                "  %hd16 = buffer.alloca<global> align(256) %rp16_size : buffer\n"
                "  %s_hd = buffer.alloca<global> align(256) %scale_size : buffer\n"
                "  %xe = buffer.alloca<global> align(256) %x_size : buffer\n"
                f"  %pp_bytes = index.constant {HC * HC * 4} : offset\n"
                "  %pp_size = index.scale %t, %pp_bytes : index, offset -> offset\n"
                "  %injA = buffer.alloca<global> align(256) %pp_size : buffer\n"
                "  %injB = buffer.alloca<global> align(256) %pp_size : buffer\n"
                + ("  %ym = buffer.alloca<global> align(256) %x_size : buffer\n"
                   f"  %hgx_bytes = index.constant {HC * 4} : offset\n  %hgx_size = index.scale %t, %hgx_bytes : index, offset -> offset\n"
                   "  %hgx = buffer.alloca<global> align(256) %hgx_size : buffer\n" if self.defer else "")
                + (f"  %hfl_bytes = index.constant {H // 32 * 4} : offset\n  %hfl_size = index.scale %t, %hfl_bytes : index, offset -> offset\n"
                   "  %hfl = buffer.alloca<global> align(256) %hfl_size : buffer\n"
                   "  %hfl_c0 = index.constant 0 : index\n  %hfl_t = index.cmp eq, %hfl_c0, %hfl_c0 : index\n"
                   "  %hfl_f = index.cmp ne, %hfl_c0, %hfl_c0 : index\n  %hfl_nh = scf.select %huge, %hfl_f, %hfl_t : i1\n" if self.mixtail else "")
                + self._dfused_prologue())

    def _dfused_prologue(self):
        if not self.dfused:
            return ""
        xq, part, lo, sync = gen_hc_fused.scratch_bytes(self.geo)
        t = "  %hfd_c4 = index.constant 4 : index\n  %hfd_on = index.cmp ule, %t, %hfd_c4 : index\n"
        bufs = (("sync", sync),) if self.dfused in (2, 4) else (("xq", xq), ("part", part), ("lo", lo)) + (
            (("sync", sync),) if self.dfused == 1 else (("xwb", gen_hc_fused.TMAX * self.W * 4),))
        for n, b in bufs:
            t += f"  %hfd_{n}_b = index.constant {b} : offset\n  %hfd_{n} = buffer.alloca<global> align(256) %hfd_{n}_b : buffer\n"
        if self.dfused in (1, 2, 4):   # the grid-barrier (4: last-arriver) counters starts at 0 in every command execution
            t += "  kernel.launch @g_hc_fd_zero[%t](%t, %hfd_sync) : [index](index, buffer)\n"
        return t

    def embed(self, esize, vision):
        """g_embed into %xe (its h output is unused: no first norm, %y stands in for the weight), then the HC copies."""
        vis, vty = (", %metadata, %info", ", buffer, buffer") if vision else ("", "")
        return (f"  kernel.launch @g_embed[%t](%t, %tokens{vis}, %embedding, %y, %xe, %h) : [index](index, buffer{vty}, view<{esize}xi8>, buffer, buffer, buffer)\n"
                "  kernel.launch @g_hc_spread_x16[%t](%t, %xe, %x16) : [index](index, buffer, buffer)\n")

    # ------------------------------------------------------------------ mixers
    def mixer(self, tag, names, pre, lin, head=False, comment="", f32=False):
        """One mixer. tag: SSA prefix (hca_3, hcf_3, hco). names: (norm, down, up, inject or None). pre: ("pp", None, out_inj)
        | ("post", in_inj, out_inj) | ("ni", in_inj, None) for the head (x16o: writes the f32 streams %x). lin: gen_llm.lin.
        f32: the MTP NextN block's form: the streams are the f32 %x (eh_proj's output), updated in place by the head's pre kernel;
        no live-row variants (the drafter's rows are all computed)."""
        res = "%x" if f32 else "%x16"
        H, W, R, HC = self.H, self.W, self.R, self.HC
        norm, down, up, inj = names
        fdn, fup = self.fmt_of(down), self.fmt_of(up)   # hc.weights src: a mixer's down and up may differ (UD-Q8: Q8_0 down, BF16 up)
        wbd, wbu = self.bytes_of(fdn, W * R), self.bytes_of(fup, W * R)
        wb = wbd
        vn, vi = f"view<{W}xf32>", f"view<{W * HC}xf32>"
        T = [f"  // ---- {comment}\n" if comment else "",
             f'  %{tag}_norm = command.parameter %weights, "{norm}" : {vn}\n',
             f'  %{tag}_down = command.parameter %weights, "{down}" : view<{wbd}xi8>\n',
             f'  %{tag}_up = command.parameter %weights, "{up}" : view<{wbu}xi8>\n']
        if inj:
            T.append(f'  %{tag}_inj = command.parameter %weights, "{inj}" : {vi}\n')
        kind, a, b = pre
        # prefill.hc.defer_res: the MoE output is %ym (read by the next attention mixer and the trunk's head mixer); the
        # attention mixer of a post layer defers its residual store to the same layer's FFN mixer (%huge epochs)
        yin = "%ym" if self.defer and not f32 and (tag.startswith("hca") or tag == "hco") else "%y"
        dmode = None
        if self.defer and not f32 and not head and kind == "post" and tag.startswith("hca"):
            dmode, self._dfr_next = "nox", "hcf" + tag[3:]
        elif self.defer and not f32 and not head and kind == "post" and tag == self._dfr_next:
            dmode, self._dfr_next = "dfr", None
        elif tag.startswith("hca"):
            self._dfr_next = None
        # the fused decode mixer: every decode.hc.fused form for an all-Q8_0 mixer; form 4 also for BF16 up matrices (Q8_0 or
        # BF16 down) over the BF16 mixer matvecs (decode.hc.bf16_mv)
        fd = bool(self.dfused) and not f32 and not head and kind in ("pp", "post") and (
            fdn == fup == self.fmt or (self.dfused == 4 and self.mvb_src is not None and gen_hc_epi.dna_name(fdn, fup) is not None))

        def pp(var, d=None):   # var: "h16_live", "h16_live_kt", "q8"; d: prefill.hc.defer_res form ("nox" / "dfr")
            q8 = var == "q8"
            if kind == "pp":
                nm, args, tys = "g_hc_pp", [res, f"%{tag}_norm", f"%{tag}_inj"], ["buffer", vn, vi]
            elif kind == "post":
                nm, args, tys = "g_hc_pp_post", [yin, a, res, f"%{tag}_norm", f"%{tag}_inj"], ["buffer", "buffer", "buffer", vn, vi]
            else:
                nm, args, tys = "g_hc_pp_post_ni", [yin, a] + (["%x"] if f32 else ["%x16", "%x"]) + [f"%{tag}_norm"], ["buffer"] * (3 if f32 else 4) + [vn]
            if f32:
                var = var.replace("_live", "")
            else:
                nm += "_" + var + (f"_{d}" if d else "") + ("_x16o" if kind == "ni" else "_x16")
            if f32:
                nm += "_" + var
            if q8:
                args += ["%hn", "%hn16q"]
                tys += ["buffer", "buffer"]
            else:
                args += ["%hn16"]
                tys += ["buffer"]
            if kind != "ni":
                args.append(b)
                tys.append("buffer")
            if not q8:
                args += ["%s_hn"] if f32 else ["%s_hn", "%info"]
                tys += ["buffer"] if f32 else ["buffer", "buffer"]
            if d:
                ex = ["%hgx"] if d == "nox" else ["%ym", "%hgx"]
                args += ex
                tys += ["buffer"] * len(ex)
            return f"kernel.launch @{nm}[%t](%t, {', '.join(args)}) : [index](index, {', '.join(tys)})"

        if fd:   # the fused decode mixer for packets of at most 4 tokens; the five-launch text below stays the else branch
            T.append("  scf.if %hfd_on {\n" + (f"    {pp('q8')}\n" if self.dfused == 4 else "")
                     + self._dfused_launch(tag, kind, a, b, wb, vn, vi, fdn, fup, wbu) + "  } else {\n")
            mark = len(T)
        xr = self.rebuild and not f32 and kind != "ni"
        if xr:   # prefill.hc.rebuild: [combine] + 1/rms + inject partials only (no normalized row)
            iargs = (["%y", a, res] if kind == "post" else [res]) + [f"%{tag}_norm", f"%{tag}_inj", "%hir", b, "%info"]
            ityps = (["buffer"] * 3 if kind == "post" else ["buffer"]) + [vn, vi, "buffer", "buffer", "buffer"]
            pinv = (f"kernel.launch @g_hc_pp{'_post' if kind == 'post' else ''}_inv_live_x16[%t](%t, {', '.join(iargs)}) : "
                    f"[index](index, {', '.join(ityps)})")
            T.append(f"  scf.if %hc_mm {{\n    scf.if %huge {{\n      {pinv}\n    }} else {{\n      {pp('h16_live')}\n    }}\n"
                     f"  }} else {{\n    {pp('q8')}\n  }}\n")
        elif self.fused:
            T.append(f"  scf.if %hc_mm {{\n    scf.if %huge {{\n      {pp('h16_live_kt', dmode)}\n    }} else {{\n      {pp('h16_live')}\n    }}\n"
                     f"  }} else {{\n    {pp('q8')}\n  }}\n")
        else:
            T.append(f"  scf.if %hc_mm {{\n    {pp('h16_live')}\n  }} else {{\n    {pp('q8')}\n  }}\n")
        dn = (lin(fdn, "%hn", "%s_hn", f"%{tag}_down", wbd, "%hdr", "%nW", "%nRD", W) + "\n"
              "  scf.if %hc_mm {\n    kernel.launch @g_hc_act[%t](%t, %hdr, %hd) : [index](index, buffer, buffer)\n  } else {\n"
              "    kernel.launch @g_hc_act_q8[%t](%t, %hdr, %hd, %hd16q) : [index](index, buffer, buffer, buffer)\n  }")
        rs = "kernel.launch @g_row_scale_f16[%t](%t, %nRP, %hd, %s_hd, %hd16) : [index](index, index, buffer, buffer, buffer)"
        mix_dec = ("kernel.launch @g_hc_mix[%t](%t, %hm, %hn, %h) : [index](index, buffer, buffer, buffer)" if head else
                   "kernel.launch @g_hc_mix_q8[%t](%t, %hm, %hn, %h, %h16q) : [index](index, buffer, buffer, buffer, buffer)")
        upl = (lin(fup, "%hd", "%s_hd", f"%{tag}_up", wbu, "%hm", "%nRP", "%nW", R) + "\n"
               "  scf.if %hc_mm {\n    kernel.launch @g_hc_mix_h16[%t](%t, %hm, %hn16, %h) : [index](index, buffer, buffer, buffer)\n"
               f"  }} else {{\n    {mix_dec}\n  }}")
        ind = lambda t: "\n".join(("  " + l) if l.strip() else l for l in t.split("\n"))
        if self.fused:
            wv, wvu = f"view<{wbd}xi8>", f"view<{wbu}xi8>"
            act = ("    kernel.launch @g_hc_act_ks[%t](%t, %hdp, %hd) : [index](index, buffer, buffer)\n" if f32 else
                   "    kernel.launch @g_hc_act_ks_f16[%t](%t, %hdp, %s_hd, %hd16, %info) : [index](index, buffer, buffer, buffer, buffer)\n")
            ks = (f"    kernel.launch @g_hcks_{fdn}_m256_ks{gen_hc_gemm.KS}_xr[%t, %nRD](%t, %nW, %nRD, %x16, %hir, %{tag}_norm, %{tag}_down, %hdp) : [index, index](index, index, index, buffer, buffer, {vn}, {wv}, buffer)\n"
                  if xr else
                  f"    kernel.launch @g_hcks_{fdn}_m256_ks{gen_hc_gemm.KS}_kt[%t, %nRD](%t, %nW, %nRD, %hn16, %s_hn, %{tag}_down, %hdp) : [index, index](index, index, index, buffer, buffer, {wv}, buffer)\n")
            T.append(f"  scf.if %huge {{\n" + ks + act + f"  }} else {{\n{ind('  ' + dn)}\n  }}\n")
            if f32:
                T.append(f"  scf.if %hc_mm {{\n    {rs}\n  }} else {{\n  }}\n")
            else:
                T.append(f"  scf.if %hc_mm {{\n    scf.if %huge {{\n    }} else {{\n      {rs}\n    }}\n  }}\n")
            mx = (f"    kernel.launch @g_hcmx_{fup}_m256_xr[%t, %nW](%t, %nRP, %nW, %hd16, %s_hd, %{tag}_up, %x16, %hir, %{tag}_norm, %h, %h16, %s_h) : [index, index](index, index, index, buffer, buffer, {wvu}, buffer, buffer, {vn}, buffer, buffer, buffer)\n"
                  if xr else
                  f"    kernel.launch @g_hcmx_{fup}_{self.mixtile}_{'klz' if self.dtile else 'kl'}[%t, %nW](%t, %nRP, %nW, %hd16, %s_hd, %{tag}_up, %hn16, %h, %info, %h16, %hfl) : [index, index](index, index, index, buffer, buffer, {wvu}, buffer, buffer, buffer, buffer, buffer)\n"
                  if self.mixtail and not f32 and not head else
                  f"    kernel.launch @g_hcmx_{fup}_m256_kt[%t, %nW](%t, %nRP, %nW, %hd16, %s_hd, %{tag}_up, %hn16, %h) : [index, index](index, index, index, buffer, buffer, {wvu}, buffer, buffer)\n")
            T.append(f"  scf.if %huge {{\n" + mx + f"  }} else {{\n{ind('  ' + upl)}\n  }}\n")
        else:
            T.append("  " + dn + "\n")
            T.append(f"  scf.if %hc_mm {{\n    {rs}\n  }}\n")
            T.append("  " + upl + "\n")
        if fd:
            T[mark:] = ["".join(("  " + ln) if ln.strip() else ln for ln in "".join(T[mark:]).splitlines(True))]
            T.append("  }\n")
        # the mixed row's f16 operand (the block's GEMMs); its int8 copy came from g_hc_mix_q8 (quant_wiring adds none: the else exists)
        if not head and xr:   # the %huge mix wrote h16 and its scales
            T.append("  scf.if %hc_mm {\n    scf.if %huge {\n    } else {\n"
                     "      kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)\n"
                     "    }\n  } else {\n  }\n")
        elif not head and self.mixtail and self.fused and not f32:   # prefill.hc.mix_tail: the %huge mix wrote h16; row scales here
            T.append("  scf.if %hc_mm {\n    scf.if %huge {\n"
                     "      kernel.launch @g_hc_fx16[%t, %nH](%t, %nH, %info, %hfl, %h, %s_h, %h16) : [index, index](index, index, buffer, buffer, buffer, buffer, buffer)\n"
                     "    } else {\n    }\n    scf.if %hfl_nh {\n"
                     "      kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)\n"
                     "    } else {\n    }\n  } else {\n  }\n")
        elif not head:
            T.append("  scf.if %hc_mm {\n    kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)\n"
                     "  } else {\n  }\n")
        return "".join(T)

    def _dfused_launch(self, tag, kind, a, b, wb, vn, vi, fdn="q8_0", fup="q8_0", wbu=None):
        post = kind == "post"
        pa, pt = (["%ym" if self.defer and tag.startswith("hca") else "%y", a], ["buffer", "buffer"]) if post else ([], [])
        wv = f"view<{wb}xi8>"
        sfx = "post" if post else "pp"
        if self.dfused == 4:   # bit-identical to the five launches: the chain's pre kernel (emitted by mixer), then two
            # (BF16 matrices: the down reads the f32 hn and / or the up the f32 hd, as the chain's BF16 matvecs do)
            wvu = f"view<{wbu if wbu is not None else wb}xi8>"
            xd = "%hn" if fdn == "bf16" else "%hn16q"
            hd = "%hd" if fup == "bf16" else "%hd16q"
            return (f"    kernel.launch @{gen_hc_epi.dna_name(fdn, fup)}[%nRD, %t](%nRD, %t, %zero_i32, {xd}, %{tag}_down, %hdr, {hd}, %hfd_sync) : "
                    f"[index, index](index, index, i32, buffer, {wv}, buffer, buffer, buffer)\n"
                    f"    kernel.launch @{gen_hc_epi.upm_name(fup)}[%nW, %t](%nW, %t, %zero_i32, {hd}, %{tag}_up, %hm, %hn, %h, %h16q, %hfd_sync) : "
                    f"[index, index](index, index, i32, buffer, {wvu}, buffer, buffer, buffer, buffer, buffer)\n")
        if self.dfused == 2:   # bit-identical to the five launches: same scratch outputs (hn, its int8 rows, hdr) except hd / hm
            args = pa + ["%x16", f"%{tag}_norm", f"%{tag}_inj", "%hn", "%hn16q", b, f"%{tag}_down", "%hdr", f"%{tag}_up", "%h", "%h16q", "%hfd_sync"]
            tys = pt + ["buffer", vn, vi, "buffer", "buffer", "buffer", wv, "buffer", wv, "buffer", "buffer", "buffer"]
            return f"    kernel.launch @g_hc_fx_q8_{sfx}_x16[%t](%t, {', '.join(args)}) : [index](index, {', '.join(tys)})\n"
        if self.dfused == 1:
            args = pa + ["%x16", f"%{tag}_norm", f"%{tag}_inj", f"%{tag}_down", f"%{tag}_up", "%h", "%h16q", b,
                         "%hfd_xq", "%hfd_part", "%hfd_lo", "%hfd_sync"]
            tys = pt + ["buffer", vn, vi, wv, wv] + ["buffer"] * 7
            return f"    kernel.launch @g_hc_fd_q8_{sfx}_x16[%t](%t, {', '.join(args)}) : [index](index, {', '.join(tys)})\n"
        a1 = pa + ["%x16", f"%{tag}_norm", f"%{tag}_inj", "%hfd_xq", "%hfd_part", "%hfd_xwb"]
        t1 = pt + ["buffer", vn, vi, "buffer", "buffer", "buffer"]
        return (f"    kernel.launch @g_hc_fd1_q8_{sfx}_x16[%t](%t, {', '.join(a1)}) : [index](index, {', '.join(t1)})\n"
                f"    kernel.launch @g_hc_fd2_q8[%t](%t, %{tag}_down, {b}, %hfd_xq, %hfd_part, %hfd_lo) : [index](index, {wv}, buffer, buffer, buffer, buffer)\n"
                f"    kernel.launch @g_hc_fd3_q8[%t](%t, %{tag}_up, %h, %h16q, %hfd_xq, %hfd_part, %hfd_lo, %hfd_xwb) : [index](index, {wv}, buffer, buffer, buffer, buffer, buffer, buffer)\n")

    def block(self, i, part, pre, lin, f32=False):
        p = "hca" if part == "attn" else "hcf"
        b = f"blk.{i}.hc_{part}_"
        return self.mixer(f"{p}_{i}", (b + "norm.weight", b + "down.weight", b + "up.weight", b + "inject.weight"), pre, lin,
                          comment=f"layer {i} hyper-connection ({'attention' if part == 'attn' else 'FFN'})", f32=f32)

    def ple(self, i, lin, fmt, size, stream=False):
        """Layer i's n-gram per-layer embedding (after the previous block's output joined the streams, g_hc_post_pin_x16):
        emb -> key (HC*H) / value (H) projections -> gate / norm -> x_s += gv + silu(conv(gvn)) -> history commit (gen_ple.py).
        stream: the table is never bound; the epoch's rows were read into the residual allocation %x by the controller before
        this stage (cfg ple_ngram.stream, gen_ple.stream_commands), and g_ple_embed reads them from there."""
        H, W = self.H, self.W
        b = f"blk.{i}."
        tb = size("per_layer_token_embd.weight")
        kn, vn = b + "ple_key.weight", b + "ple_value.weight"
        vw = f"view<{W}xf32>"
        cw = size(b + "ple_conv1d.weight") // 4
        return (f"  // ---- layer {i} PLE (n-gram per-layer embedding)\n"
                f"  kernel.launch @g_hc_post_pin_x16[%t](%t, {'%ym' if self.defer else '%y'}, %injB, %x16) : [index](index, buffer, buffer, buffer)\n"
                + ("" if stream else f'  %ple_tbl_{i} = command.parameter %weights, "per_layer_token_embd.weight" : view<{tb}xi8>\n')
                + f'  %ple_kp_{i} = command.parameter %weights, "{kn}" : view<{size(kn)}xi8>\n'
                f'  %ple_vp_{i} = command.parameter %weights, "{vn}" : view<{size(vn)}xi8>\n'
                f'  %ple_nk_{i} = command.parameter %weights, "{b}ple_norm_key.weight" : {vw}\n'
                f'  %ple_nq_{i} = command.parameter %weights, "{b}ple_norm_query.weight" : {vw}\n'
                f'  %ple_nc_{i} = command.parameter %weights, "{b}ple_norm_conv.weight" : {vw}\n'
                f'  %ple_cw_{i} = command.parameter %weights, "{b}ple_conv1d.weight" : view<{cw}xf32>\n'
                f"  %ple_gv_{i} = buffer.alloca<global> align(256) %xw_size : buffer\n"
                f"  %ple_gvn_{i} = buffer.alloca<global> align(256) %xw_size : buffer\n"
                + ("  kernel.launch @g_ple_embed[%t](%t, %info, %x, %h) : [index](index, buffer, buffer, buffer)\n" if stream else
                 f"  kernel.launch @g_ple_embed[%t](%t, %spans, %metadata, %info, %origins, %arena, %tokens, %ple_tbl_{i}, %h) : [index](index, index, buffer, buffer, buffer, buffer, buffer, view<{tb}xi8>, buffer)\n")
                + "  scf.if %gemm {\n    kernel.launch @g_row_scale_f16[%t](%t, %nH, %h, %s_h, %h16) : [index](index, index, buffer, buffer, buffer)\n  }\n"
                "  " + lin(fmt(kn), "%h", "%s_h", f"%ple_kp_{i}", size(kn), "%hn", "%nH", "%nW", H) + "\n"
                "  " + lin(fmt(vn), "%h", "%s_h", f"%ple_vp_{i}", size(vn), "%y", "%nH", "%nH", H) + "\n"
                f"  kernel.launch @g_ple_gate_norm_x16[%t](%t, %hn, %y, %x16, %ple_nk_{i}, %ple_nq_{i}, %ple_nc_{i}, %ple_gv_{i}, %ple_gvn_{i}) : [index](index, buffer, buffer, buffer, {vw}, {vw}, {vw}, buffer, buffer)\n"
                f"  kernel.launch @g_ple_conv_add_x16[%t](%t, %spans, %metadata, %info, %origins, %arena, %ple_gv_{i}, %ple_gvn_{i}, %ple_cw_{i}, %x16) : [index](index, index, buffer, buffer, buffer, buffer, buffer, buffer, view<{cw}xf32>, buffer)\n"
                f"  kernel.launch @g_ple_commit[%spans](%t, %spans, %metadata, %origins, %arena, %tokens, %ple_gvn_{i}) : [index](index, index, buffer, buffer, buffer, buffer, buffer)\n")

    def head_mixer(self, lin, prefix="", in_inj="%injB"):
        """The final mixer (no inject; writes the f32 streams %x): h = mix(rmsnorm(x_s) * output_hc_norm). prefix: the MTP
        block's own (blk.M.nextn.: hc_head_norm, prepared hc_out_down / up), on its f32 streams."""
        if prefix:
            names = (prefix + "hc_head_norm.weight", prefix + "hc_out_down.weight", prefix + "hc_out_up.weight", None)
        else:
            names = ("output_hc_norm.weight", "hc_out_down.weight", "hc_out_up.weight", None)
        return self.mixer("hcmo" if prefix else "hco", names, ("ni", in_inj, None), lin, head=True, f32=bool(prefix),
                          comment="MTP block hyper-connection head mixer" if prefix else "final hyper-connection mixer")

    def mtp_input(self, M, prev, lin, fmt, size):
        """The NextN block's input streams (llama.cpp qwen4exp MTP): per stream s, x_s = eh_proj [enorm(emb) | hnorm_s(prev_s)]
        (one eh_proj row per token and stream: t*HC rows of 2H), into the f32 %x. %h holds rmsnorm(emb) * enorm (g_embed)."""
        H, W, HC = self.H, self.W, self.HC
        eh = f"blk.{M}.nextn.eh_proj.weight"
        rows = "\n".join(l for l in lin(fmt(eh), "%cat", "%s_cat", "%w_eh", size(eh), "%x", "%n2H", "%nH", 2 * H).split("\n"))
        rows = re.sub(r"%(t|gemm|single|big|huge)\b", r"%\g<1>4", rows)
        return (f'  %hnorm = command.parameter %weights, "blk.{M}.nextn.hnorm.weight" : view<{W}xf32>\n'
                f'  %w_eh = command.parameter %weights, "{eh}" : view<{size(eh)}xi8>\n'
                f"  %c_ns = index.constant {HC} : index\n  %t4 = index.mul %t, %c_ns : index\n"
                "  %c64_4 = index.constant 64 : index\n  %c128_4 = index.constant 128 : index\n  %c256_4 = index.constant 256 : index\n"
                "  %gemm4 = index.cmp uge, %t4, %c64_4 : index\n  %single4 = index.cmp eq, %t4, %c1 : index\n"
                "  %big4 = index.cmp uge, %t4, %c128_4 : index\n  %t4_rem = index.rem %t4, %c256_4 : index\n"
                "  %t4_full = index.cmp eq, %t4_rem, %c0 : index\n  %t4_ge = index.cmp uge, %t4, %c256_4 : index\n"
                "  %huge4 = scalar.andi %t4_full, %t4_ge : i1\n"
                f"  %mh_bytes = index.constant {W * 4} : offset\n  %mh_size = index.scale %t, %mh_bytes : index, offset -> offset\n"
                "  %mh = buffer.alloca<global> align(256) %mh_size : buffer\n"
                f"  %cat_bytes = index.constant {W * 8} : offset\n  %cat_size = index.scale %t, %cat_bytes : index, offset -> offset\n"
                "  %cat = buffer.alloca<global> align(256) %cat_size : buffer\n"
                f"  %cat16_bytes = index.constant {W * 4} : offset\n  %cat16_size = index.scale %t, %cat16_bytes : index, offset -> offset\n"
                "  %cat16 = buffer.alloca<global> align(256) %cat16_size : buffer\n"
                "  %s4_entry = index.constant 8 : offset\n  %s4_size = index.scale %t4, %s4_entry : index, offset -> offset\n"
                "  %s_cat = buffer.alloca<global> align(256) %s4_size : buffer\n"
                f"  %n2H = index.constant {2 * H} : index\n"
                f"  kernel.launch @g_hc_pp_ni[%t](%t, {prev}, %hnorm, %mh) : [index](index, buffer, view<{W}xf32>, buffer)\n"
                "  kernel.launch @g_mtp_hc_concat[%t](%t, %h, %mh, %cat) : [index](index, buffer, buffer, buffer)\n"
                "  scf.if %gemm4 {\n    kernel.launch @g_row_scale_f16[%t4](%t4, %n2H, %cat, %s_cat, %cat16) : [index](index, index, buffer, buffer, buffer)\n  }\n"
                f"  {rows}\n")

    # ------------------------------------------------------------------ kernels
    def kernels(self, text, rdna4):
        """Kernel defs of every g_hc_* / g_hcks / g_hcmx / g_split_qkv_gate / g_mtp_hc_* launch in TEXT (base names: live_row_skip
        makes the _lv copies), the fused GEMMs with their gfx12 twins when RDNA4 twins are on."""
        used = set(re.findall(r"@(g_hc_\w+|g_split_qkv_gate|g_mtp_hc_\w+|g_spec_rmsnorm_w)\[", text))
        out = [gen_hc_exact.emit(n, self.geo, self.mv_src) if n.startswith("g_hc_fx_") else
               gen_hc_epi.emit(n, self.geo, self.mv_src, self.mvb_src) if n.startswith(("g_hc_dna", "g_hc_upm")) else
               gen_hc_fused.emit(n, self.geo) if n.startswith("g_hc_fd") else gen_hc.emit(n, self.geo) for n in sorted(used)]
        for n in sorted(set(re.findall(r"@(g_hc(?:ks|mx)_\w+)\[", text))):
            k = gen_hc_gemm.emit(n, self.ggeo)
            if rdna4:
                out += [k, gen_hc_gemm.emit(n + "_rdna4", self.ggeo)]
            else:
                out.append(k.replace(f"kernel.def target(@{gen_hc_gemm._dual.BASE}) ", "kernel.def ", 1))
        return "\n".join(out) + "\n"


def mm_cond(text):
    """%hc_mm -> %mm where small_gemm defined it, else %gemm (per command program)."""
    parts = re.split(r"(?m)^(?=command\.def )", text)
    return "".join(p.replace("%hc_mm", "%mm" if "  %mm = index.cmp uge, %t, %c5_mm : index\n" in p else "%gemm") for p in parts)
