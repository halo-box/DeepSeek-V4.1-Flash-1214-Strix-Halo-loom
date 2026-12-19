"""How much of a growing conversation the server reads again. usage: chat_cache.py URL MODEL
  chat: one conversation of five turns, each adding about 3,000 tokens; two chats: turns of two conversations in alternation;
  branch: the first conversation's history with another last question; edited: its history with one early word changed (nothing after it can be reused); regenerate: the same request twice;
  agents (a third argument): eight conversations of two turns, all with the same system prompt of about 10,000 tokens."""
import glob
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

URL, MODEL = sys.argv[1], sys.argv[2]
ROOT = Path(__file__).resolve().parent.parent
TEXT = "".join(Path(f).read_text() for f in sorted(glob.glob(str(ROOT / "x3k/*.py"))))
TAG = random.random()


def ask(messages, n=48):
    body = {"model": MODEL, "messages": messages, "max_tokens": n, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
    t0, first, text, usage = time.time(), None, "", {}
    with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600) as r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            ev = json.loads(line[6:])
            usage = ev.get("usage") or usage
            for c in ev.get("choices") or []:
                piece = (c.get("delta") or {}).get("content") or ""
                if piece and first is None:
                    first = time.time() - t0
                text += piece
    total, hit = usage["prompt_tokens"], (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return text, total, hit, first or time.time() - t0


def show(name, total, hit, first):
    print(f"{name:22s} {total:6d} tokens, {hit:6d} from the cache, {total - hit:6d} read, first token after {first:5.2f} s", flush=True)


def turn(chat, seed, k):
    at = (seed * 5 + k) * 9000
    chat.append({"role": "user", "content": f"Part {k} of file {seed} ({TAG}):\n{TEXT[at:at + 9000]}\nName one function in it."})
    text, *rest = ask(chat)
    chat.append({"role": "assistant", "content": text})
    return rest


if len(sys.argv) > 3:
    system = {"role": "system", "content": f"You are agent {TAG}.\n" + TEXT[200000:232000]}
    for k in range(8):
        chat = [dict(system), {"role": "user", "content": f"Task {k}: " + TEXT[300000 + 3000 * k:302000 + 3000 * k] + "\nName one function."}]
        text, *rest = ask(chat)
        show(f"agent {k + 1}, turn 1", *rest)
        show(f"agent {k + 1}, turn 2", *ask(chat + [{"role": "assistant", "content": text}, {"role": "user", "content": "Another one."}])[1:])
        if k == 7:
            show("regenerate turn 1", *ask(chat)[1:])
    sys.exit()

a = []
for k in range(5):
    show(f"chat, turn {k + 1}", *turn(a, 0, k))
b, c = [], []
for k in range(3):
    show(f"two chats, B turn {k + 1}", *turn(b, 1, k))
    show(f"two chats, C turn {k + 1}", *turn(c, 2, k))
show("first chat again", *turn(a, 0, 5))
show("branch", *ask(a[:8] + [{"role": "user", "content": "Forget that. Say hello."}])[1:])
e = [dict(m) for m in a]
e[0]["content"] = e[0]["content"].replace("Part 0", "Piece 0")
show("edited", *ask(e + [{"role": "user", "content": "Say hello."}])[1:])
