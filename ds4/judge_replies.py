"""Replies of several servers to the same prompts, judged by the reference forward (ref_model.py), teacher-forced on prompt + reply.
usage: judge_replies.py PROMPTS.json NAME=REPLIES.json [NAME=REPLIES.json ...]
PROMPTS: [[message, max tokens], ...]; REPLIES: [[text, prompt tokens], ...] (greedy, thinking off). Prints per server the share of tokens
that are the reference's first choice, the mean log-probability the reference gives the tokens, and the largest gaps."""
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ref_model  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


def main():
    prompts = [p for p, _ in json.loads(Path(sys.argv[1]).read_text())]
    servers = {a.split("=")[0]: json.loads(Path(a.split("=")[1]).read_text()) for a in sys.argv[2:]}
    tok = Tokenizer.from_file(str(ROOT.parent / "ref/tokenizer.json"))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    model = ref_model.Model(ROOT.parent / "ref/tokenizer.json", 0.85)
    total, seen = {n: [0, 0, 0.0, []] for n in servers}, {}
    for i, p in enumerate(prompts):
        head = enc(f"<｜begin▁of▁sentence｜><｜User｜>{p}<｜Assistant｜></think>")
        for name, replies in servers.items():
            reply = replies[i][0]
            if (i, reply) not in seen:
                ids, t0 = enc(reply), time.time()
                rows = torch.log_softmax(model.forward((head + ids)[:-1]).float().cpu()[len(head) - 1:], -1)
                top = rows.argmax(-1)
                lp = rows[torch.arange(len(ids)), torch.tensor(ids)]
                gap = rows.max(-1).values - lp
                seen[i, reply] = (len(ids), int((gap == 0).sum()), float(lp.sum()),
                                  [(round(float(gap[j]), 2), i, j, tok.id_to_token(ids[j]), tok.id_to_token(int(top[j]))) for j in range(len(ids)) if gap[j] > 0], time.time() - t0)
            n, hit, s, miss, dt = seen[i, reply]
            total[name][0] += n
            total[name][1] += hit
            total[name][2] += s
            total[name][3] += miss
            print(f"prompt {i} ({len(head)} tokens, server {replies[i][1]}) {name}: {hit}/{n} first choices, mean logp {s / n:.4f}, largest gap {max([m[0] for m in miss], default=0)} ({dt:.0f} s)"
                  + "".join(f"\n    token {m[2]}: wrote {m[3]!r}, reference {m[4]!r}, gap {m[0]}" for m in miss if m[0] > 0.3), flush=True)
    for name, (n, hit, s, miss) in total.items():
        print(f"{name}: {hit}/{n} = {100 * hit / n:.2f}% first choices, mean logp {s / n:.4f}, gaps over 0.5: {sum(m[0] > 0.5 for m in miss)}, worst {sorted(miss, reverse=True)[:4]}")


if __name__ == "__main__":
    main()
