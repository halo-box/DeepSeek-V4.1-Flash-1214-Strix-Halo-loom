"""SparkDash-style benchmark against an OpenAI-compatible server.
tg:  N concurrent streams, each a distinct short prompt, greedy, max_tokens tokens; decode tok/s from first to last streamed token.
pp:  one request with a prompt of about P words of natural text (this repository's docs and code), max_tokens 1; prefill tok/s = prompt_tokens / time to first token.
usage: bench.py tg 1 2 3 4 [--tokens 256]   |   bench.py pp 4096 16384"""
import argparse
import json
import random
import threading
import time
import urllib.request

WORDS = ("alpha river stone window garden copper silent orbit ladder violet engine harbor meadow signal canvas lantern "
         "quartz falcon timber velvet summit glacier marble thunder compass").split()


def _corpus():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    files = sorted(root.glob("docs/*.md")) + sorted(root.glob("ds4/*.py")) + sorted(root.glob("x3k/*.py")) + sorted(root.glob("kit/*.py"))
    return "\n".join(f.read_text(errors="ignore") for f in files)


CORPUS = _corpus()


def stream(url, body):
    req = urllib.request.Request(url, json.dumps(body | {"stream": True, "stream_options": {"include_usage": True}}).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    n = 0
    usage = None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    n += 1
    return dict(t0=t0, first=first, last=last, chunks=n, usage=usage)


def body(prompt, n):
    return {"model": "DeepSeek-V4.1-Flash", "messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0,
            "reasoning_effort": "none", "ignore_eos": True}


def tg(url, n, tokens):
    res = [None] * n
    nonce = random.getrandbits(64)
    prompts = [f"Write a long story about a {random.Random(i).choice(WORDS)} and a {random.Random(i + 99).choice(WORDS)}. Story {i} ({nonce:x}):"
               for i in range(n)]

    def run(i):
        res[i] = stream(url, body(prompts[i], tokens))
    th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    [t.start() for t in th]
    [t.join() for t in th]
    gen = [r["usage"]["completion_tokens"] for r in res]
    start = max(r["first"] for r in res)
    end = min(r["last"] for r in res)
    per = [(g - 1) / (r["last"] - r["first"]) for g, r in zip(gen, res)]
    overlap = sum((g - 1) * (end - start) / (r["last"] - r["first"]) for g, r in zip(gen, res)) / max(end - start, 1e-9)
    print(f"tg x{n}: per-stream {', '.join(f'{p:.1f}' for p in per)} tok/s | aggregate {overlap:.1f} tok/s | tokens {gen}", flush=True)


def pp(url, p):
    rng = random.Random()
    words = CORPUS.split()
    start = rng.randrange(max(1, len(words) - p))
    text = " ".join(words[start:start + p])
    r = stream(url, body(f"Request {rng.getrandbits(64):x}. Summarize in one word:\n" + text, 1))
    pt = r["usage"]["prompt_tokens"]
    cached = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    print(f"pp {pt}: {(pt - cached) / (r['first'] - r['t0']):.1f} tok/s (ttft {r['first'] - r['t0']:.2f} s, cached {cached})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tg", "pp"])
    ap.add_argument("sizes", type=int, nargs="+")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--url", default="http://127.0.0.1:8160/v1/chat/completions")
    a = ap.parse_args()
    for s in a.sizes:
        tg(a.url, s, a.tokens) if a.mode == "tg" else pp(a.url, s)
