"""Prefill on the same real text for any OpenAI-style server: time to the first token of prompts of about the given token counts.
usage: compare_prefill.py URL/v1/chat/completions MODEL [TOKENS ...]"""
import json
import pathlib
import random
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
TEXT = "\n".join((ROOT / f).read_text() for f in ("docs/KIT_ARCH_CONTRACT.md", "docs/KIT_DRAFT_CONTRACT.md", "kit/draft/gen_dflash.py", "kit/gen_llm.py"))


def run(url, model, text):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 4, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "none", "chat_template_kwargs": {"thinking": False}}
    start, first, tokens = time.time(), None, 0
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as reply:
        for line in reply:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            tokens = (chunk.get("usage") or {}).get("prompt_tokens", tokens)
            delta = chunk["choices"][0].get("delta") or {} if chunk.get("choices") else {}
            if first is None and (delta.get("content") or delta.get("reasoning_content")):
                first = time.time()
    return tokens, first - start


if __name__ == "__main__":
    url, model = sys.argv[1:3]
    for want in [int(x) for x in sys.argv[3:]] or (1000, 2000, 3500):
        at = 0
        for _ in range(2):
            at += want * 4
            n, ttft = run(url, model, f"{random.random()} Summarize:\n" + TEXT[at:at + int(want * 3)])
            print(f"{n:6d} tokens  ttft {ttft:6.2f} s  {n / ttft:7.0f} tok/s", flush=True)
