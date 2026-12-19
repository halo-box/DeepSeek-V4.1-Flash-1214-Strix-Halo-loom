"""DSpark acceptance diagnostic: one target pass over prompt + its greedy continuation, then drafts at every position
compared with the continuation. usage: dspark_diag.py "prompt" REPLY_JSON [layers-variant]"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dspark_ref as D  # noqa: E402


def main(prompt, reply_json):
    from tokenizers import Tokenizer
    root = Path(__file__).resolve().parent.parent
    tok = Tokenizer.from_file(str(root / "ref/tokenizer.json"))
    ids = tok.encode(f"<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>", add_special_tokens=False).ids
    reply = json.load(open(reply_json))["choices"][0]["message"]["content"]
    gen = tok.encode(reply, add_special_tokens=False).ids
    seq = ids + gen
    m = D.Ref(root / "ref/tokenizer.json", 0.85)
    logits, feats = m.features_forward(seq)
    greedy = logits.argmax(-1).tolist()
    ok = sum(greedy[len(ids) - 1 + i] == gen[i] for i in range(len(gen)))
    print(f"target greedy agrees with the continuation at {ok}/{len(gen)}", flush=True)
    acc, first = [], 0
    for P in range(len(ids), len(seq) - D.BLOCK - 1):
        drafts = m.propose(seq[P], P, feats)
        truth = seq[P + 1: P + 1 + D.BLOCK]
        k = 0
        while k < D.BLOCK and drafts[k] == truth[k]:
            k += 1
        acc.append(k)
        first += drafts[0] == truth[0]
        print(P, repr(tok.decode([seq[P]])), "drafts", repr(tok.decode(drafts)), "truth", repr(tok.decode(truth)), "k", k, flush=True)
    print(f"first-match {first / len(acc):.2%}, mean accepted {sum(acc) / len(acc):.2f} -> tokens/round {1 + sum(acc) / len(acc):.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
