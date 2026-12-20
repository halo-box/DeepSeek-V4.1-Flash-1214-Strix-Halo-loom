"""New conversations that share a system prompt: how much of it is reused, how long the first word takes, and whether the reply is the one a server
gives that reads it all. usage: shared_prompt.py URL MODEL [OTHER_CHATS]   (OTHER_CHATS, default 3: unrelated long chats sent first)"""
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

URL, MODEL, OTHERS = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3
URL = URL if URL.endswith("/chat/completions") else URL.rstrip("/") + "/v1/chat/completions"
ROOT = Path(__file__).resolve().parent.parent
TEXT = "".join((ROOT / f).read_text() for f in ("docs/KIT_DRAFT_CONTRACT.md", "docs/TRICKS.md", "x3k/gen_moeq.py", "x3k/gen_dspcopy.py"))


def ask(system, user, n=40):
    body = {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "max_tokens": n, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
    t0, first, text, usage = time.time(), None, "", {}
    with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900) as r:
        for line in r:
            if line.startswith(b"data: {"):
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                for choice in event.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content") or ""
                    first = first or (time.time() - t0 if piece else None)
                    text += piece
    return usage["prompt_tokens"], (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, first, text


for k in range(OTHERS):
    at = k * 2500 % (len(TEXT) - 36000)
    ask(f"Helper {k} {random.random()}. " + TEXT[at:at + 36000], "Hi", 4)
bad = 0
for size in (8000, 33000, 88000):
    system = f"You are agent {random.random()}.\n" + TEXT[:size]
    question = "Name one function or rule from the text above and say what it does, in one sentence."
    whole = ask(system, question)
    other = ask(system, "Say hello.")
    again = ask(system, question + " ")   # not the retained conversation: a new last message
    print(f"{whole[0]} tokens: first conversation {whole[2]:.1f} s; a new one reuses {other[1]}, first word after {other[2]:.1f} s", flush=True)
    if other[1] < (other[0] - 60) // 4096 * 4096:
        bad += 1
        print(f"  FAIL: {(other[0] - 60) // 4096 * 4096} tokens could be reused")
    print(f"  read in full: {whole[3][:90]!r}\n  reused      : {again[3][:90]!r}")
print("all shared" if not bad else f"{bad} of 3 not shared")
sys.exit(bool(bad))
