"""Run ref_model layers 0..L on a golden prompt with attention variants and compare each to exllamav3's trace."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import golden  # noqa: E402
import ref_model as R  # noqa: E402


def run(m, ids, upto):
    c, w = m.c, m.w
    ids = torch.as_tensor(ids, device=R.DEV)
    s, hc = ids.shape[0], c["hc_mult"]
    hashes = m.hasher(ids.cpu().numpy())
    h = w.get("embed.weight")[ids].float().unsqueeze(1).repeat(1, hc, 1)
    pre = torch.zeros(s, hc, device=R.DEV)
    pre[:, 0] = 1
    st, outs = {}, []
    for i in range(upto + 1):
        if i in m.engram:
            h = m.engram_apply(i, h, torch.from_numpy(hashes[:, c["engram_layer_ids"].index(i)]))
        ap, apo, acomb = m.hc_mixes(h, f"layers.{i}.hc_attn")
        y = m.attention(i, R.rms(m.hc_pre(h, pre), w.get(f"layers.{i}.attn_norm.weight")), st)
        h = m.hc_post(y, h, apo, acomb)
        fp, fpo, fcomb = m.hc_mixes(h, f"layers.{i}.hc_ffn")
        y = m.moe(i, R.rms(m.hc_pre(h, ap), w.get(f"layers.{i}.ffn_norm.weight")))
        h = m.hc_post(y, h, fpo, fcomb)
        pre = fp
        outs.append(h.float().cpu())
    return outs


def main(name, upto, variants):
    g = json.loads((golden.GOLD / f"{name}.json").read_text())
    x3 = [t[0] for n, t in torch.load(golden.GOLD / f"{name}_x3trace.pt") if t.dim() == 4][1:]
    x3_after = {0: x3[0], 1: x3[2], 2: x3[3], 3: x3[4], 4: x3[5]}
    m = R.Model(ROOT.parent / "ref/tokenizer.json")
    orig_rope, orig_fp4 = R.rope, R.fp4_qdq
    for v in variants:
        R.fp4_qdq = orig_fp4
        R.CFG["window_size"] = 128
        if v == "no_fp4":
            R.fp4_qdq = lambda x, block=32, e4m3_scale=False: x.float()
        if v == "window_only":
            ratios = list(R.CFG["compress_ratios"])
            R.CFG["compress_ratios"] = [0] * len(ratios)
        outs = run(m, g["full_ids"][:-1], upto)
        if v == "window_only":
            R.CFG["compress_ratios"] = ratios
        for i in range(upto + 1):
            a, b = outs[i], x3_after[i]
            e = lambda sl: ((a[sl] - b[sl]).norm() / b[sl].norm()).item()
            print(f"{v:12s} layer {i}: early {e(slice(0, 9)):.3f} late {e(slice(9, None)):.3f}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])


def variants_main(name, upto, names):
    g = json.loads((golden.GOLD / f"{name}.json").read_text())
    x3 = [t[0] for n, t in torch.load(golden.GOLD / f"{name}_x3trace.pt") if t.dim() == 4][1:]
    x3_after = {0: x3[0], 1: x3[2], 2: x3[3], 3: x3[4], 4: x3[5]}
    m = R.Model(ROOT.parent / "ref/tokenizer.json")
    base_attn, base_freqs = R.Model.attention, R.Model.layer_freqs
    c = R.CFG

    def plain(self, layer, seqlen):
        return R.freqs(c["rope_head_dim"], seqlen, 0, c["rope_theta"], 1, 32, 1)

    for v in names:
        R.Model.attention, R.Model.layer_freqs = base_attn, base_freqs
        orig_rope = R.rope
        if v == "plain_rope":
            R.Model.layer_freqs = plain
        if v == "comp_last":
            def rope_shift(x, fc, inverse=False, _o=orig_rope):
                return _o(x, fc, inverse)
            def attn(self, i, x, st, _b=base_attn):
                ratio = c["compress_ratios"][i]
                if ratio > 1:
                    s = x.shape[0]
                    full = self.layer_freqs(i, s + ratio)
                    self._shift = full
                return _b(self, i, x, st)
            R.Model.attention = attn
        outs = run(m, g["full_ids"][:-1], upto)
        for i in range(upto + 1):
            a, b = outs[i], x3_after[i]
            e = lambda sl: ((a[sl] - b[sl]).norm() / b[sl].norm()).item()
            print(f"{v:12s} layer {i}: early {e(slice(0, 9)):.3f} late {e(slice(9, None)):.3f}", flush=True)
        torch.cuda.empty_cache()
