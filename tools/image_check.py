"""Ask the server about pictures with known content. usage: image_check.py URL MODEL (needs Pillow)"""
import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

URL, MODEL = sys.argv[1], sys.argv[2]
ROOT = Path(__file__).resolve().parent.parent
FAILED = []


def picture(size, draw, form="PNG"):
    im = Image.new("RGB", size, "white")
    draw(ImageDraw.Draw(im))
    out = io.BytesIO()
    im.save(out, form)
    return {"type": "image_url", "image_url": {"url": f"data:image/{form.lower()};base64,{base64.b64encode(out.getvalue()).decode()}"}}


def text(s):
    return {"type": "text", "text": s}


def words(s, px, at=(30, 30)):
    return lambda d: d.multiline_text(at, s, fill="black", font=ImageFont.load_default(px))


def shapes(d):
    d.ellipse((60, 140, 260, 340), fill="red")
    d.rectangle((380, 140, 580, 340), fill="blue")


def bars(d):
    for k, (name, h) in enumerate((("Mon", 120), ("Tue", 300), ("Wed", 200), ("Thu", 60))):
        d.rectangle((80 + 170 * k, 400 - h, 180 + 170 * k, 400), fill="green")
        d.text((95 + 170 * k, 415), name, fill="black", font=ImageFont.load_default(34))


def ask(name, messages, want, n=200):
    body = {"model": MODEL, "messages": messages, "max_tokens": n, "temperature": 0, "reasoning_effort": "none"}
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    except urllib.error.HTTPError as e:
        print(f"FAIL {name}: HTTP {e.code} {e.read()[:300]}", flush=True)
        FAILED.append(name)
        return ""
    reply, u = r["choices"][0]["message"]["content"] or "", r["usage"]
    ok = all(w.lower() in reply.lower() for w in want)
    if not ok:
        FAILED.append(name)
    hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {u['prompt_tokens']} tokens, {hit} cached, {time.time() - t0:.1f} s | {reply[:170]!r}", flush=True)
    return reply


def user(*parts):
    return {"role": "user", "content": list(parts)}


two = picture((640, 480), shapes)
ask("shapes", [user(two, text("Which two shapes are in this picture, and what color is each?"))], ["red", "circle", "blue", "square"])
ask("text in a picture", [user(picture((900, 300), words("Invoice 48213\nTotal: 917.50 EUR", 64)), text("Read the text in this picture."))], ["48213", "917.50"])
ask("JPEG, small text", [user(picture((1280, 720), words("The meeting moved to Thursday at 14:35 in room Kestrel.", 28), "JPEG"), text("When and where is the meeting?"))], ["14:35", "Kestrel"])
ask("wide picture", [user(picture((1800, 300), words("GATE 17   FLIGHT QX482   BOARDING", 80)), text("Which flight, and which gate?"))], ["QX482", "17"])
ask("tall picture", [user(picture((300, 1400), words("apple\n\n\npear\n\n\nplum\n\n\nfig", 60)), text("List the words from top to bottom."))], ["apple", "pear", "plum", "fig"])
ask("chart", [user(picture((800, 480), bars), text("Which day has the highest bar, and which the lowest?"))], ["Tue", "Thu"])
pair = [user(text("First picture:"), picture((500, 300), words("ALPHA 31", 80)), text("Second picture:"), picture((500, 300), words("BRAVO 72", 80)), text("What does each picture say? Keep the order."))]
reply = ask("two pictures", pair, ["31", "72"])
if reply and reply.find("31") > reply.find("72"):
    print("FAIL two pictures: wrong order")
    FAILED.append("order")
first = [user(two, text("What color is the shape on the left? One word."))]
reply = ask("first turn", first, ["red"])
ask("second turn, same picture", first + [{"role": "assistant", "content": reply}, {"role": "user", "content": "And the one on the right? One word."}], ["blue"])
ask("same question, other picture", [user(picture((640, 480), lambda d: d.ellipse((60, 140, 260, 340), fill="green")), text("What color is the shape on the left? One word."))], ["green"])
code = (ROOT / "x3k/gen_moeq.py").read_text()
for name, at in (("picture after 3,000 tokens", 9000), ("picture across the 4,096-token border", 12300), ("picture after 7,000 tokens", 21000)):
    ask(name, [user(text(code[:at]), picture((900, 300), words("The password is HERON-558", 60)), text(code[at:at + 6000] + "\nWhat is the password in the picture?"))], ["HERON-558"])
ask("text only", [{"role": "user", "content": "What is the capital of France? One word."}], ["Paris"])
print("all passed" if not FAILED else f"failed: {', '.join(FAILED)}")
sys.exit(bool(FAILED))
