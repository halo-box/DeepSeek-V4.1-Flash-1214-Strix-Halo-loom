"""Golden comparison: a DGX Spark (TensorFold, Mia's recipe; env SPARK_HOST, reached over ssh) greedy logprobs vs a local forward, teacher-forced."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).parent
GOLD = ROOT.parent / "results/golden"


def spark(path, body):
    out = subprocess.run(["ssh", os.environ["SPARK_HOST"], f"curl -s -m 600 localhost:8088{path} -H 'Content-Type: application/json' -d @-"],
                         input=json.dumps(body), capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def prompts():
    model_py = (ROOT.parent / "ref/ds-inference/model.py").read_text()
    return {
        "france": "The capital of France is",
        "code": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
        "story": "Once upon a time, in a small village at the edge of a great forest, there lived",
        "long_code": model_py[:9000] + "\n\n# Summary of the classes above:\n#",
    }


def fetch(name, prompt, n_gen):
    path = GOLD / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    r = spark("/v1/completions", {"model": "deepseek-v4.1-flash", "prompt": prompt, "max_tokens": n_gen,
                                   "temperature": 0, "logprobs": 5})
    ch = r["choices"][0]
    pids = spark("/tokenize", {"prompt": prompt})["tokens"]
    fids = spark("/tokenize", {"prompt": prompt + ch["text"]})["tokens"]
    g = {"prompt": prompt, "prompt_ids": pids, "full_ids": fids, "text": ch["text"], "logprobs": ch["logprobs"]}
    GOLD.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(g))
    return g


def compare(g, logits, tok, bos):
    pids, fids = g["prompt_ids"], g["full_ids"]
    ok_prefix = fids[: len(pids)] == pids
    lp = torch.log_softmax(logits.float(), -1)
    off = 1 if bos else 0
    toks = g["logprobs"]["tokens"]
    tops = g["logprobs"]["top_logprobs"]
    n = min(len(toks), len(fids) - len(pids))
    agree, dl = 0, []
    for j in range(n):
        row = lp[off + len(pids) - 1 + j]
        want = fids[len(pids) + j]
        agree += int(row.argmax().item() == want)
        for s, v in tops[j].items():
            tid = tok.token_to_id(s) if tok.token_to_id(s) is not None else None
            ids = tok.encode(s, add_special_tokens=False).ids if tid is None else [tid]
            if len(ids) == 1:
                dl.append(abs(row[ids[0]].item() - v))
    return {"prefix_ok": ok_prefix, "n": n, "top1_agree": agree, "mean_abs_dlogprob_top5": sum(dl) / max(len(dl), 1),
            "max_abs_dlogprob_top5": max(dl) if dl else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--bos", choices=["yes", "no", "both"], default="no")
    ap.add_argument("--expert-topp", type=float, default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from tokenizers import Tokenizer
    import ref_model
    tok = Tokenizer.from_file(str(ROOT.parent / "ref/tokenizer.json"))
    m = ref_model.Model(ROOT.parent / "ref/tokenizer.json", a.expert_topp)
    for name, prompt in prompts().items():
        if a.only and name not in a.only:
            continue
        g = fetch(name, prompt, a.gen)
        for bos in ([True, False] if a.bos == "both" else [a.bos == "yes"]):
            ids = ([0] if bos else []) + g["full_ids"][:-1]
            logits = m.forward(ids)
            torch.save(logits.float().cpu(), GOLD / f"{name}_{'bos' if bos else 'nobos'}_topp{a.expert_topp}.pt")
            print(name, "bos" if bos else "nobos", f"topp={a.expert_topp}", len(ids), json.dumps(compare(g, logits, tok, bos)), flush=True)


if __name__ == "__main__":
    main()
