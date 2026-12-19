"""DSpark speculative decoding reference (ref/ds-inference/model.py DSparkBlock / forward_spec) on the reference model.

Greedy rounds: the target has run positions < P and sampled the anchor (token P). The drafter's window holds
kv_norm(wkv_j(main_x)) of the last <= 128 committed positions (main_x = main_norm(main_proj(mean-over-streams hidden at the
input of target layers 37, 38, 39))); the block [anchor, noise x 4] at positions P .. P + 4 attends the window and the
whole block (no causal mask) through the 3 mtp layers; the head plus the Markov bias picks drafts d1 .. d5 one after
another. The target then runs anchor + drafts; the longest prefix it agrees with is kept, plus its own next token.
usage: dspark_ref.py "prompt" [N]   (prints tokens per round and checks the result against plain greedy decoding)
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref_model as R  # noqa: E402

DEV = R.DEV
BLOCK, NOISE, TARGETS, WIN = 5, 128799, (37, 38, 39), 128


class Ref(R.Model):
    def features_forward(self, ids):
        """Target forward over ids: logits [s, V] and features [s, 3 * dim] (mean over streams at the input of 37-39)."""
        c, w = self.c, self.w
        ids_t = torch.as_tensor(ids, device=DEV)
        s, hc = ids_t.shape[0], c["hc_mult"]
        hashes = self.hasher(ids_t.cpu().numpy())
        h = w.get("embed.weight")[ids_t].float().unsqueeze(1).repeat(1, hc, 1)
        pre = torch.zeros(s, hc, device=DEV)
        pre[:, 0] = 1
        st, feats = {}, []
        for i in range(c["n_layers"]):
            if i in self.engram:
                h = self.engram_apply(i, h, torch.from_numpy(hashes[:, c["engram_layer_ids"].index(i)]))
            if i in TARGETS:
                feats.append(h.mean(1))
            ap, apo, acomb = self.hc_mixes(h, f"layers.{i}.hc_attn")
            y = self.attention(i, R.rms(self.hc_pre(h, pre), w.get(f"layers.{i}.attn_norm.weight")), st)
            h = self.hc_post(y, h, apo, acomb)
            fp, fpo, fcomb = self.hc_mixes(h, f"layers.{i}.hc_ffn")
            y = self.moe(i, R.rms(self.hc_pre(h, ap), w.get(f"layers.{i}.ffn_norm.weight")))
            h = self.hc_post(y, h, fpo, fcomb)
            pre = fp
            torch.cuda.empty_cache()
        x = R.rms(self.hc_pre(h, pre), w.get("norm.weight"))
        return w.lin("head")(x).float(), torch.cat(feats, -1)

    def plain_freqs(self, n):
        c = self.c
        return R.freqs(c["rope_head_dim"], n, 0, c["rope_theta"], c["rope_factor"], c["beta_fast"], c["beta_slow"])

    def window_kv(self, j, main_x, fc):
        """Drafter layer j's window keys for the committed positions of main_x ([n, dim] at positions 0 .. n - 1)."""
        p, w = f"mtp.{j}.attn", self.w
        return R.fp8_qdq(R.rope(R.rms(w.lin(p + ".wkv")(main_x), w.get(p + ".kv_norm.weight")), fc[: main_x.shape[0]]))

    def draft_attention(self, j, x, P, win_keys, fc):
        c, w = self.c, self.w
        p = f"mtp.{j}.attn"
        nh, hd = c["n_heads"], c["head_dim"]
        bf = fc[P: P + BLOCK]
        qr = R.rms(w.lin(p + ".wq_a")(x), w.get(p + ".q_norm.weight"))
        q = R.rope(w.lin(p + ".wq_b")(qr).unflatten(-1, (nh, hd)), bf)
        kv = R.fp8_qdq(R.rope(R.rms(w.lin(p + ".wkv")(x), w.get(p + ".kv_norm.weight")), bf))
        keys = torch.cat([win_keys, kv], 0)
        sc = torch.einsum("shd,td->sht", q, keys) * hd ** -0.5
        sink = w.get(p + ".attn_sink").float()
        m = torch.maximum(sc.amax(-1), sink.unsqueeze(0))
        e = torch.exp(sc - m.unsqueeze(-1))
        den = e.sum(-1) + torch.exp(sink.unsqueeze(0) - m)
        o = torch.einsum("sht,td->shd", e, keys) / den.unsqueeze(-1)
        o = R.rope(o, bf, inverse=True)
        g = c["o_groups"]
        o = R.fp8_qdq(o.reshape(BLOCK, g, -1))
        oa = torch.cat([w.lin(f"{p}.wo_a.slice.{k}")(o[:, k]) for k in range(g)], -1)
        return w.lin(p + ".wo_b")(oa)

    def draft_moe(self, j, x):
        c, w = self.c, self.w
        p = f"mtp.{j}.ffn"
        sc = F.softplus(F.linear(x.float(), w.get(p + ".gate.weight").float())).sqrt()
        idx = (sc + w.get(p + ".gate.bias").float()).topk(c["dspark_n_activated_experts"], -1).indices
        wt = sc.gather(1, idx)
        wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * c["route_scale"]
        y = torch.zeros_like(x, dtype=torch.float32)
        for e in idx.unique().tolist():
            rows, slot = torch.where(idx == e)
            y[rows] += self.expert(f"{p}.experts.{e}", x[rows], wt[rows, slot, None])
        return y + self.expert(p + ".shared_experts", x)

    def propose(self, anchor, P, feats):
        """Drafts d1 .. d5 for an anchor at position P, given features of positions 0 .. P - 1."""
        c, w = self.c, self.w
        fc = self.plain_freqs(P + BLOCK + 1)
        main_x = R.rms(w.lin("mtp.0.main_proj")(feats[:P]), w.get("mtp.0.main_norm.weight"))
        lo = max(0, P - WIN)
        ids = torch.tensor([anchor] + [NOISE] * (BLOCK - 1), device=DEV)
        hc = c["hc_mult"]
        h = w.get("embed.weight")[ids].float().unsqueeze(1).repeat(1, hc, 1)
        pre = torch.zeros(BLOCK, hc, device=DEV)
        pre[:, 0] = 1
        for j in range(c["n_mtp_layers"]):
            win = self.window_kv(j, main_x, fc)[lo:P]
            ap, apo, acomb = self.hc_mixes(h, f"mtp.{j}.hc_attn")
            y = self.draft_attention(j, R.rms(self.hc_pre(h, pre), w.get(f"mtp.{j}.attn_norm.weight")), P, win, fc)
            h = self.hc_post(y, h, apo, acomb)
            fp, fpo, fcomb = self.hc_mixes(h, f"mtp.{j}.hc_ffn")
            y = self.draft_moe(j, R.rms(self.hc_pre(h, ap), w.get(f"mtp.{j}.ffn_norm.weight")))
            h = self.hc_post(y, h, fpo, fcomb)
            pre = fp
        x = R.rms(self.hc_pre(h, pre), w.get("mtp.2.norm.weight"))
        logits = w.lin("head")(x).float()
        m1 = w.get("mtp.2.markov_head.markov_w1.weight").float()
        m2 = w.get("mtp.2.markov_head.markov_w2.weight").float()
        out, prev = [], anchor
        for i in range(BLOCK):
            tok = int((logits[i] + m2 @ m1[prev]).argmax())
            out.append(tok)
            prev = tok
        return out


def main(prompt, n=48):
    from tokenizers import Tokenizer
    root = Path(__file__).resolve().parent.parent
    tok = Tokenizer.from_file(str(root / "ref/tokenizer.json"))
    ids = tok.encode(f"<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>", add_special_tokens=False).ids
    m = Ref(root / "ref/tokenizer.json", 0.85)
    logits, feats = m.features_forward(ids)
    seq = list(ids)
    anchor = int(logits[-1].argmax())
    rounds, start = [], len(seq)
    while len(seq) - start < n:
        P = len(seq)
        drafts = m.propose(anchor, P, feats)
        logits, feats = m.features_forward(seq + [anchor] + drafts)
        tgt = logits[P:].argmax(-1).tolist()
        k = 0
        while k < BLOCK and drafts[k] == tgt[k]:
            k += 1
        seq += [anchor] + drafts[:k]
        anchor = tgt[k]
        rounds.append(k + 1)
        feats = feats[: len(seq)]
        print(f"round {len(rounds)}: accepted {k} -> +{k + 1}  ({tok.decode(seq[start:])[-60:]!r})", flush=True)
    gen = seq[start:]
    print(f"tokens/round {sum(rounds) / len(rounds):.2f} over {len(rounds)} rounds")
    plain = list(ids)
    lg, _ = m.features_forward(plain)
    nxt = int(lg[-1].argmax())
    while len(plain) - len(ids) < len(gen):
        plain.append(nxt)
        lg, _ = m.features_forward(plain)
        nxt = int(lg[-1].argmax())
    print("matches plain greedy:", plain[len(ids):] == gen)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 48)
