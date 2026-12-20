"""Reference forward of DeepSeek-V4.1-Flash-1214 over Mia's EXL3 quant (prefill, teacher-forced logits).

Follows ref/ds-inference/model.py at start_pos = 0, with its activation quantization emulated (fp8 window KV,
fp4 compressed KV and index keys/queries, fp8 attention output). EXL3 tensors are decoded on the GPU on use.
"""
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from exl3_torch import Exl3Linear
from engram_hash import NgramHasher

QUANT = Path.home() / "models/ds41-1214/DeepSeek-V4.1-Flash-1214-One-DGX-Spark"
ENGRAM = Path.home() / "models/ds41-1214/DeepSeek-V4.1-Flash-1214"
CFG = json.loads((Path(__file__).parent.parent / "ref/ds-inference/config.json").read_text())
DEV = "cuda"
FP4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)


class Weights:
    def __init__(self, root=QUANT):
        self.root = root
        self.map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}

    def has(self, name):
        return name in self.map

    def get(self, name, dev=DEV):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(self.root / f, "pt")
        return self.files[f].get_tensor(name).to(dev)

    def lin(self, prefix):
        return Exl3Linear(self.get(prefix + ".trellis"), self.get(prefix + ".suh"), self.get(prefix + ".svh"))


class EngramTable:
    """Row gathers from the FP8 engram table kept in the original checkpoint shard."""

    def __init__(self, path, name):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        self.mm = np.memmap(path, np.uint8, "r")
        base = 8 + n
        w, s = hdr[name + ".weight"], hdr[name + ".scale"]
        self.rows, self.dim = w["shape"]
        self.w_off = base + w["data_offsets"][0]
        self.s_off = base + s["data_offsets"][0]
        self.sdim = s["shape"][1]
        assert w["dtype"] == "F8_E4M3" and s["dtype"] == "F8_E8M0", (w["dtype"], s["dtype"])

    def __call__(self, idx):
        flat = idx.reshape(-1).cpu().numpy().astype(np.int64)
        w = self.mm[self.w_off + flat[:, None] * self.dim + np.arange(self.dim)]
        s = self.mm[self.s_off + flat[:, None] * self.sdim + np.arange(self.sdim)]
        w = torch.from_numpy(np.ascontiguousarray(w)).view(torch.float8_e4m3fn).float()
        e = torch.from_numpy(s.astype(np.int32) - 127)
        s = torch.ldexp(torch.ones(e.shape), e)
        v = (w.view(-1, self.sdim, self.dim // self.sdim) * s.unsqueeze(-1)).reshape(-1, self.dim)
        return v.to(torch.bfloat16).float().view(*idx.shape, self.dim).to(DEV)


def rms(x, w=None, eps=CFG["norm_eps"]):
    x = x.float()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y if w is None else y * w.float()


EMULATE_QUANT = __import__("os").environ.get("DS4_EMUQ", "0") == "1"


def fp8_qdq(x, block=32):
    if not EMULATE_QUANT:
        return x.float()
    shp = x.shape
    v = x.float().reshape(-1, block)
    amax = v.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    s = torch.pow(2.0, torch.ceil(torch.log2(amax / 448.0)))
    q = (v / s).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * s).reshape(shp)


def _fp4_round(v):
    a = v.abs().clamp(max=6.0)
    grid = FP4.to(v.device)
    d = (a.unsqueeze(-1) - grid).abs()
    best = d.argmin(-1)
    mind = d.gather(-1, best.unsqueeze(-1)).squeeze(-1)
    ties = (d == mind.unsqueeze(-1))
    even = ties & (torch.arange(8, device=v.device) % 2 == 0)
    pick = torch.where(ties.sum(-1) > 1, even.float().argmax(-1), best)
    return torch.copysign(grid[pick], v)


def fp4_qdq(x, block=32, e4m3_scale=False):
    if not EMULATE_QUANT:
        return x.float()
    shp = x.shape
    v = x.float().reshape(-1, block)
    amax = v.abs().amax(-1, keepdim=True)
    if e4m3_scale:
        s = (amax.clamp_min(6 * 2 ** -9) / 6.0).to(torch.float8_e4m3fn).float()
    else:
        s = torch.pow(2.0, torch.ceil(torch.log2(amax.clamp_min(6 * 2 ** -126) / 6.0)))
    return (_fp4_round((v / s).clamp(-6, 6)) * s).reshape(shp)


def freqs(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow):
    f = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corr(rot):
            return dim * math.log(original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corr(beta_fast)), 0)
        high = min(math.ceil(corr(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        f = f / factor * (1 - smooth) + f * smooth
    ang = torch.outer(torch.arange(seqlen, dtype=torch.float32), f)
    return torch.polar(torch.ones_like(ang), ang).to(DEV)


def rope(x, fc, inverse=False):
    """Rotate the trailing rope dims of x [..., s, (h,) d] in adjacent pairs; fc [s, d/2]."""
    rd = fc.shape[-1] * 2
    tail = torch.view_as_complex(x[..., -rd:].float().reshape(*x.shape[:-1], -1, 2).contiguous())
    if inverse:
        fc = fc.conj()
    if tail.ndim == 3:
        fc = fc.view(fc.shape[0], 1, fc.shape[1])
    out = x.float().clone()
    out[..., -rd:] = torch.view_as_real(tail * fc).flatten(-2)
    return out


def sinkhorn(mixes, scale, base, hc, iters, eps):
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (mixes[..., 2 * hc:] * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


class Model:
    def __init__(self, tokenizer_path, expert_topp=None):
        self.c = CFG
        self.expert_topp = expert_topp
        self.w = Weights()
        self.hasher = NgramHasher(CFG, tokenizer_path)
        self.engram = {}
        for li, shard in zip(CFG["engram_layer_ids"], ("model-00047-of-00048.safetensors",
                                                         "model-00048-of-00048.safetensors")):
            self.engram[li] = EngramTable(ENGRAM / shard, f"layers.{li}.engram.embed")

    def layer_freqs(self, layer, seqlen):
        c = self.c
        if c["compress_ratios"][layer]:
            return freqs(c["rope_head_dim"], seqlen, c["original_seq_len"], c["compress_rope_theta"],
                         c["rope_factor"], c["beta_fast"], c["beta_slow"])
        return freqs(c["rope_head_dim"], seqlen, 0, c["rope_theta"], c["rope_factor"], c["beta_fast"], c["beta_slow"])

    def compressor(self, p, x, ratio):
        w = self.w
        if ratio == 1:
            return rms(w.lin(p + ".wkv")(x), w.get(p + ".norm.weight"))
        s = x.shape[0]
        cut = s - s % ratio
        kv = w.lin(p + ".wkv")(x)[:cut].unflatten(0, (-1, ratio))
        sc = w.lin(p + ".wgate")(x)[:cut].unflatten(0, (-1, ratio))
        lat = (kv * sc.softmax(dim=1)).sum(1)
        return rms(lat, w.get(p + ".norm.weight"))

    def indexer(self, i, p, x, qr, fc, ratio, st):
        c, w, s = self.c, self.w, x.shape[0]
        if i in c["kv_source_layers"]:
            lat = st["latent_raw"]
            k = rms(w.lin(p + ".wk")(lat), w.get(p + ".k_norm.weight"))
            k = rope(k, fc[: s - s % ratio: ratio])
            st["index_k"] = fp4_qdq(k, 32)
        nh, hd = c["index_n_heads"], c["index_head_dim"]
        q = w.lin(p + ".wq_b")(qr).unflatten(-1, (nh, hd))
        q = fp4_qdq(rope(q, fc), 32)
        wts = F.linear(x.float(), w.get(p + ".weights_proj.weight").float()) * (hd ** -0.5 * nh ** -0.5)
        k = st["index_k"]
        score = torch.einsum("shd,td->sht", q, k).relu_()
        score = (score * wts.unsqueeze(-1)).sum(1)
        lens = (torch.arange(1, s + 1, device=DEV) // ratio).unsqueeze(-1)
        score.masked_fill_(torch.arange(k.shape[0], device=DEV) >= lens, -torch.inf)
        if i == c["candidate_source_layer"]:
            st["candidates"] = candidate_blocks(score, lens, c["candidate_topk_blocks"], c["candidate_block_size"])
        elif 0 <= c["candidate_source_layer"] < i:
            score = score.masked_fill(~st["candidates"], -torch.inf)
        topk = min(c["index_topk"], s // ratio)
        idx = score.topk(topk, dim=-1, sorted=False).indices.sort(-1).values
        return torch.where(idx < lens, idx, -1)

    def attention(self, i, x, st):
        c, w = self.c, self.w
        p = f"layers.{i}.attn"
        s = x.shape[0]
        fc = self.layer_freqs(i, s)
        nh, hd, rd = c["n_heads"], c["head_dim"], c["rope_head_dim"]
        qr = rms(w.lin(p + ".wq_a")(x), w.get(p + ".q_norm.weight"))
        q = rope(w.lin(p + ".wq_b")(qr).unflatten(-1, (nh, hd)), fc)
        kv = fp8_qdq(rope(rms(w.lin(p + ".wkv")(x), w.get(p + ".kv_norm.weight")), fc))
        D = getattr(self, "dump", None)
        if D is not None:
            D.update(x=x, qr=qr, q=q, kv=kv)
        pos = torch.arange(s, device=DEV)
        allow = (pos[None, :] <= pos[:, None]) & (pos[None, :] > pos[:, None] - c["window_size"])
        keys = kv
        ratio = c["compress_ratios"][i]
        if ratio:
            if i in c["kv_source_layers"]:
                st["latent_raw"] = self.compressor(p + ".compressor", x, ratio)
            if i in c["index_source_layers"]:
                n_comp = s // ratio
                st["topk"] = self.indexer(i, p + ".indexer", x, qr, fc, ratio, st) if n_comp else None
            if i in c["kv_source_layers"]:
                lat = rope(st["latent_raw"], fc[: s - s % ratio: ratio])
                st["compress_kv"] = fp4_qdq(lat, 16, e4m3_scale=True)
            comp = st["compress_kv"]
            if comp.shape[0]:
                n_c = comp.shape[0]
                t = st["topk"].long()
                sel = torch.zeros(s, n_c + 1, dtype=torch.bool, device=DEV)
                sel.scatter_(1, torch.where(t >= 0, t, n_c), True)
                sel = sel[:, :n_c]
                rule = getattr(self, "pool_rule", None)
                if rule == "strict":
                    sel &= torch.arange(comp.shape[0], device=DEV)[None, :] < (pos[:, None] // ratio)
                elif rule == "none":
                    sel[:] = False
                keys = torch.cat([kv, comp], 0)
                allow = torch.cat([allow, sel], 1)
        sc = torch.einsum("shd,td->sht", q, keys) * hd ** -0.5
        sc = sc.masked_fill(~allow.unsqueeze(1), -torch.inf)
        sink = w.get(p + ".attn_sink").float()
        m = torch.maximum(sc.amax(-1), sink.unsqueeze(0))
        e = torch.exp(sc - m.unsqueeze(-1))
        den = e.sum(-1) + torch.exp(sink.unsqueeze(0) - m)
        o = torch.einsum("sht,td->shd", e, keys) / den.unsqueeze(-1)
        if D is not None:
            D.update(o_rot=o, keys=keys, allow=allow, topk=st.get("topk"), comp=st.get("compress_kv"),
                     index_k=st.get("index_k"))
        o = rope(o, fc, inverse=True)
        g = c["o_groups"]
        o = fp8_qdq(o.reshape(s, g, -1))
        oa = torch.cat([w.lin(f"{p}.wo_a.slice.{j}")(o[:, j]) for j in range(g)], -1)
        y = w.lin(p + ".wo_b")(oa)
        if D is not None:
            D.update(o=o, oa=oa, y=y)
        return y

    def moe(self, i, x, image_mask=None):
        c, w = self.c, self.w
        p = f"layers.{i}.ffn"
        sc = F.softplus(F.linear(x.float(), w.get(p + ".gate.weight").float())).sqrt()
        bias = w.get(p + ".gate.bias").float()
        if image_mask is not None:
            bias = torch.where(image_mask.unsqueeze(-1), w.get(p + ".gate.bias_vl").float(), bias)
        idx = (sc + bias).topk(c["n_activated_experts"], -1).indices
        wt = sc.gather(1, idx)
        wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * c["route_scale"]
        if self.expert_topp is not None:
            wt = expert_topp_prune(wt, self.expert_topp, c["route_scale"])
        y = torch.zeros_like(x, dtype=torch.float32)
        for e in idx.unique().tolist():
            rows, slot = torch.where((idx == e) & (wt > 0))
            if rows.numel():
                y[rows] += self.expert(f"{p}.experts.{e}", x[rows], wt[rows, slot, None])
        return y + self.expert(p + ".shared_experts", x)

    def expert(self, p, x, wt=None):
        lim = self.c["swiglu_limit"]
        g = self.w.lin(p + ".w1")(x).clamp(max=lim)
        u = self.w.lin(p + ".w3")(x).clamp(-lim, lim)
        h = F.silu(g) * u
        if wt is not None:
            h = h * wt
        return self.w.lin(p + ".w2")(h)

    def engram_apply(self, li, h, hashes):
        w, hc, d = self.w, self.c["hc_mult"], self.c["dim"]
        p = f"layers.{li}.engram"
        emb = self.engram[li](hashes)
        kv = w.lin(p + ".wkv")(emb.flatten(-2))
        key, val = kv.split([hc * d, d], -1)
        key = key.unflatten(-1, (hc, d))
        wt = w.get(p + ".q_weight").float() * w.get(p + ".k_weight").float()
        eps = self.c["norm_eps"]
        rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
        dot = (h * wt * key).sum(-1) * rstd * d ** -0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        return h + gate.unsqueeze(-1) * val.unsqueeze(-2)

    def hc_mixes(self, x, p):
        c = self.c
        xf = x.flatten(-2).float()
        r = torch.rsqrt(xf.square().mean(-1, keepdim=True) + c["norm_eps"])
        mixes = F.linear(xf, self.w.get(p + "_fn").float()) * r
        return sinkhorn(mixes, self.w.get(p + "_scale").float(), self.w.get(p + "_base").float(),
                        c["hc_mult"], c["hc_sinkhorn_iters"], c["hc_eps"])

    @staticmethod
    def hc_pre(x, pre):
        return (pre.unsqueeze(-1) * x).sum(-2)

    @staticmethod
    def hc_post(y, res, post, comb):
        return post.unsqueeze(-1) * y.unsqueeze(-2) + (comb.unsqueeze(-1) * res.unsqueeze(-2)).sum(-3)

    @torch.inference_mode()
    def forward(self, ids, layers=None, trace=None, image=None):
        """image: (mask [s] bool, rows [image tokens][dim]): the image tokens' embeddings; they take no part in n-grams and route with bias_vl."""
        c, w = self.c, self.w
        ids = torch.as_tensor(ids, device=DEV)
        s, hc = ids.shape[0], c["hc_mult"]
        mask = None if image is None else image[0].to(DEV)
        hashes = self.hasher(ids.cpu().numpy(), None if image is None else image[0].cpu().numpy())
        h = w.get("embed.weight")[ids].float()
        if image is not None:
            h[mask] = image[1].to(DEV).float()
        h = h.unsqueeze(1).repeat(1, hc, 1)
        pre = torch.zeros(s, hc, device=DEV)
        pre[:, 0] = 1
        st = {}
        n = c["n_layers"] if layers is None else layers
        for i in range(n):
            if i in self.engram:
                g = self.engram_apply(i, h, torch.from_numpy(hashes[:, c["engram_layer_ids"].index(i)]))
                h = g if image is None else torch.where(mask[:, None, None], h, g)
            ap, apo, acomb = self.hc_mixes(h, f"layers.{i}.hc_attn")
            y = self.attention(i, rms(self.hc_pre(h, pre), w.get(f"layers.{i}.attn_norm.weight")), st)
            h = self.hc_post(y, h, apo, acomb)
            fp, fpo, fcomb = self.hc_mixes(h, f"layers.{i}.hc_ffn")
            y = self.moe(i, rms(self.hc_pre(h, ap), w.get(f"layers.{i}.ffn_norm.weight")), mask)
            h = self.hc_post(y, h, fpo, fcomb)
            pre = fp
            w.files.clear()
            torch.cuda.empty_cache()
            if trace is not None:
                trace.append(h.clone())
        x = rms(self.hc_pre(h, pre), w.get("norm.weight"))
        return w.lin("head")(x)


def expert_topp_prune(w, topp, scale, min_k=3):
    """TensorFold TF_DSV41_EXPERT_TOPP (router_gemv.cu prune_row, min_w 0): keep an expert whose exclusive cumulative share
    (shares sorted descending, earlier index first on ties) is below topp, or whose rank is below min_k; kept weights are
    renormalized to sum to scale, the rest get 0."""
    f = w / w.sum(-1, keepdim=True)
    order = torch.argsort(-f, dim=-1, stable=True)
    fs = f.gather(-1, order)
    excl = torch.cumsum(fs, -1) - fs
    rank = torch.arange(w.shape[-1], device=w.device).expand_as(w)
    keep_sorted = (excl < topp) | (rank < min_k)
    keep = torch.zeros_like(keep_sorted).scatter(-1, order, keep_sorted)
    ks = (w * keep).sum(-1, keepdim=True)
    return torch.where(keep, scale * w / ks, torch.zeros_like(w))


def candidate_blocks(logits, lens, topk_blocks, block):
    width = logits.shape[-1]
    sc = F.pad(logits, (0, -width % block), value=-torch.inf).unflatten(-1, (-1, block)).amax(-1)
    nb = sc.shape[-1]
    last = (lens - 1) // block
    sc = sc.masked_fill(torch.arange(nb, device=logits.device) == last, torch.inf)
    top = sc.topk(min(topk_blocks, nb), -1)
    keep = torch.zeros_like(sc, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block, -1)[..., :width]
