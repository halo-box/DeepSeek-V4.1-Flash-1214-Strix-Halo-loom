"""Served-model check: greedy reply from the Loom server, then the reference forward teacher-forced on prompt + reply.
Reports, per generated position, whether Loom's token is the reference argmax and the reference margin when it is not.
usage: served_check.py "user message" [N] [--port 8160]   (thinking off)"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("msg")
    ap.add_argument("n", type=int, nargs="?", default=48)
    ap.add_argument("--port", type=int, default=8160)
    ap.add_argument("--phase", choices=["serve", "ref"], required=True)
    a = ap.parse_args()
    save = ROOT.parent / ".local/served_reply.json"
    if a.phase == "ref":
        r = json.loads(save.read_text())
        return ref_phase(a.msg, r)
    body = {"model": "DeepSeek-V4.1-Flash", "messages": [{"role": "user", "content": a.msg}], "max_tokens": a.n, "temperature": 0,
            "reasoning_effort": "none"}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"}), timeout=2400))
    save.write_text(json.dumps(r))
    print("loom:", repr(r["choices"][0]["message"]["content"]), r["usage"], flush=True)


def ref_phase(msg, r):
    reply = r["choices"][0]["message"]["content"]
    a = argparse.Namespace(msg=msg)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT.parent / "ref/tokenizer.json"))
    prompt = f"<｜begin▁of▁sentence｜><｜User｜>{a.msg}<｜Assistant｜></think>"
    pids = tok.encode(prompt, add_special_tokens=False).ids
    oids = tok.encode(reply, add_special_tokens=False).ids
    print("prompt tokens", len(pids), "(server", r["usage"]["prompt_tokens"], ") reply tokens", len(oids), flush=True)
    sys.path.insert(0, str(ROOT))
    import ref_model
    m = ref_model.Model(ROOT.parent / "ref/tokenizer.json", 0.85)
    ids = pids + oids
    logits = m.forward(ids[:-1]).float().cpu()
    agree, worst = 0, []
    for j, t in enumerate(oids):
        row = logits[len(pids) - 1 + j]
        top = int(row.argmax())
        if top == t:
            agree += 1
        else:
            lp = torch.log_softmax(row, -1)
            worst.append((j, tok.id_to_token(t), tok.id_to_token(top), round(float(lp[top] - lp[t]), 3)))
    print(f"loom token == reference argmax at {agree}/{len(oids)} positions; mismatches (pos, loom, ref, logp gap): {worst[:10]}")


if __name__ == "__main__":
    main()
