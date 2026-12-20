"""verify_images.py: the prompt of requests with images, token for token against the official encoding (encoding.py + image_processor.prepare_vl_inputs).
The control program of a build with image input (kit/vision/deepseek.py patch_control) runs in loom_host.py's interpreter the way loom-serve calls it:
chat_begin, chat_message per message (content records and a frame table), chat_end, then prepare_input on the prompt and the projections' markers.
The size rule runs in F64, which the interpreter has not: @vision_geometry is image_processor's here and kit/vision/tests/test_deepseek.py tests the program's.

usage: python verify_images.py KIT_DIR [--ref REF_DIR]     (torch, Pillow, tokenizers; LOOM_KDEBUG as for loom_host.py)
"""
import argparse
import io
import json
import os
import re
import struct
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("kit")
ap.add_argument("--ref", default=os.path.join(HERE, "..", "..", "ref"))
a = ap.parse_args()
sys.path[:0] = [HERE, os.path.join(HERE, "encoding"), os.path.join(a.ref, "ds-inference"), os.path.join(a.kit, "vision")]
import deepseek  # noqa: E402
import encoding as enc  # noqa: E402
import image_processor as ip  # noqa: E402
import loom_host  # noqa: E402
from loom_host import Buf, Serve, split_top  # noqa: E402
from PIL import Image  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

ARGS = types.SimpleNamespace(vision_enabled=True, **json.load(open(os.path.join(a.ref, "ds-inference/config.json"))))
TOKENIZER = Tokenizer.from_file(os.path.join(a.ref, "tokenizer.json"))


class FastTokenizer:
    unk_token_id = None
    backend_tokenizer = TOKENIZER

    def encode(self, text, add_special_tokens=False):
        return TOKENIZER.encode(text, add_special_tokens=False).ids

    def convert_tokens_to_ids(self, token):
        return TOKENIZER.token_to_id(token)


class Program(loom_host.Program):
    """The interpreter with the integer ops and imports of the image functions."""

    def __init__(self, text):
        super().__init__(text)
        self.imports["encode"] = self.encode
        self.imports["vision_geometry"] = self.geometry

    def encode(self, text, flags, capacity):
        ids = TOKENIZER.encode(bytes(text.data).decode("utf-8"), add_special_tokens=False).ids
        return [Buf(struct.pack(f"<{len(ids)}i", *ids)), len(ids)]

    def geometry(self, w, h):
        nh, nw, bh, bw = ip.plan_image_grid(w, h, ARGS)
        return [bw, bh, ip.num_image_tokens(nh, nw)]

    def op_view_store(self, op, env, rest):
        m = re.match(r"(%[\w.$-]+),\s*(%[\w.$-]+)\[(.*?)\]", rest)
        v, flat = self.val(m[2], env), 0
        for t, d in zip(split_top(m[3]), v.dims):
            i = self.val(t, env) if t.strip().startswith("%") else int(t)
            if not 0 <= i < d:
                raise loom_host.LoomError(f"line {op.line}: store index {i} of {d}")
            flat = flat * d + i
        struct.pack_into("<i", v.buf.data, v.base + 4 * flat, loom_host._signed(int(self.val(m[1], env)), "i32"))

    def op_buffer_fill(self, op, env, rest):
        m = re.match(r"(%\S+),\s*(%[\w.$-]+)\[(%[\w.$-]+)\],\s*(%\S+)\s*:", rest)
        v, b, at, n = (self.val(m[k], env) for k in (1, 2, 3, 4))
        b.data[at:at + n] = struct.pack("<i", v) * (n // 4)

    def op_scalar_trunci(self, op, env, rest):
        m = re.match(r"(%\S+)\s*:\s*(\S+) to (\S+)", rest)
        self.bind(op, env, [loom_host._signed(int(self.val(m[1], env)), m[3])])

    def op_index_scale(self, op, env, rest):
        x, y = (self.val(t, env) for t in split_top(rest.split(":")[0]))
        self.bind(op, env, [x * y])

    op_index_mul = op_index_scale

    def op_index_div(self, op, env, rest):
        self._binary(op, env, rest, lambda x, y, t: x // y)

    op_scalar_divui = op_index_div


def serve_tokens(program, messages, extra):
    """(token ids, [(first row, rows)]) as chat.c, media.c and input.c build them."""
    body = json.dumps({"model": "m", "messages": messages, **extra}, ensure_ascii=False)
    prompt, state = program.call("chat_begin", loom_host._b(body), loom_host._b("[]"))
    prompt, marks = bytes(prompt.data), []
    for i, m in enumerate(messages):
        content, records, frames, count = m["content"], b"", b"", 0
        if isinstance(content, list):
            text = b""
            for part in content:
                if part["type"] == "text":
                    piece = part["text"].encode()
                    records += struct.pack("<6I", 0, len(text), len(piece), 0, 0, 0)
                    text += piece
                else:
                    records += struct.pack("<6I", 1, len(text), 0, len(frames) // 16, 1, 0)
                    frames += struct.pack("<IId", *part["size"], 0.0)
                count += 1
            content = text
        else:
            content = content.encode()
        fields = ("reasoning_content" in m) | ("tool_calls" in m) << 1 | ("tool_call_id" in m) << 2
        calls = b"".join(Serve(program).render_tool(c["function"]["name"], c["function"]["arguments"], j) for j, c in enumerate(m.get("tool_calls") or []))
        fragment, state, plan, images = program.call("chat_message", loom_host._b(json.dumps(m)), loom_host._b(m["role"]), Buf(content), Buf(records), Buf(frames),
                                                     loom_host._b(m.get("reasoning_content") or ""), Buf(calls), state, i, fields, count)
        assert images == len(frames) // 16
        for k in range(images):
            first, n, at, length, rows, meta, meta_n = struct.unpack_from("<7i", plan.data, 28 * k)
            assert (first, n, meta_n) == (k, 1, 8) and struct.unpack_from("<2i", plan.data, meta) == program.sizes(frames, k)
            marks.append((len(marks), len(prompt) + at, length, rows, 0, 0))
        prompt += bytes(fragment.data)
    prompt += bytes(program.call("chat_end", state)[0].data)
    ids, n, spans = program.call("prepare_input", Buf(prompt), Buf(b"".join(struct.pack("<6i", *k) for k in marks)), len(marks), 0, 0, 1 << 20)
    spans = [struct.unpack_from("<3i", spans.data, 12 * k) for k in range(len(marks))]
    assert [s[0] for s in spans] == list(range(len(marks)))
    return list(struct.unpack(f"<{n}i", ids.data[:4 * n])), [s[1:] for s in spans]


Program.sizes = lambda self, frames, k: tuple(self.geometry(*struct.unpack_from("<2I", frames, 16 * k))[:2])


def official(messages, mode, effort):
    """(tokens, token types) of encoding.py and prepare_vl_inputs on real picture files."""
    records = []
    for m in messages:
        for p in m["content"] if isinstance(m["content"], list) else []:
            if p["type"] == "image_url":
                b = io.BytesIO()
                Image.new("RGB", p["size"], (90, 120, 30)).save(b, "PNG")
                records.append({"data": b.getvalue()})
    msgs = [{**m, "content": [{k: v for k, v in p.items() if k != "size"} for p in m["content"]] if isinstance(m["content"], list) else m["content"]} for m in messages]
    prompt, media = enc.encode_messages(msgs, thinking_mode=mode, **({"reasoning_effort": effort} if effort else {}), return_multi_modal_data=True)
    assert len(media["images"]) == len(records)
    tokens, kinds, _ = ip.prepare_vl_inputs(prompt, records, FastTokenizer(), ARGS)
    return tokens, kinds


def main():
    chat = json.load(open(os.path.join(HERE, "chat_block.json"), encoding="utf-8"))
    program = Program(deepseek.patch_control(loom_host.assemble_control(a.kit, chat)))
    t = lambda s: {"type": "text", "text": s}
    i = lambda w, h: {"type": "image_url", "image_url": {"url": f"x{w}x{h}.png"}, "size": (w, h)}
    user = lambda *p: {"role": "user", "content": list(p)}
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shot", "arguments": '{"url": "a"}'}}]}
    cases = {
        "one image alone": [user(i(640, 480))],
        "text, image": [user(t("What is this?"), i(640, 480))],
        "image, text (1,024 rows at most)": [user(i(4000, 3000), t("Describe it.\n"))],
        "two images, text around": [user(t("First 第一张图"), i(200, 900), t(" and second:"), i(1920, 1080), t("Compare."))],
        "two images side by side": [user(i(64, 64), i(3000, 100))],
        "images in two turns, system first": [{"role": "system", "content": "Be brief."}, user(i(800, 600), t("What?")), {"role": "assistant", "content": "A cat."}, user(t("And this?"), i(601, 799))],
        "image in a tool result": [user(t("Take a screenshot")), call, {"role": "tool", "tool_call_id": "c1", "content": [t("done"), i(1280, 720)]}],
        "no image": [user(t("a"), t("b"))],
    }
    bad = 0
    for name, messages in cases.items():
        for mode, extra in (("chat", {"reasoning_effort": "none"}), ("thinking", {})):
            got, spans = serve_tokens(program, messages, extra)
            want, kinds = official(messages, mode, "high" if mode == "thinking" else None)
            rows = [k >= 0 for k in kinds]
            mine = [False] * len(got)
            for at, n in spans:
                mine[at:at + n] = [True] * n
            ok = got == want and mine == rows
            bad += not ok
            first = next((k for k, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
            print("OK  " if ok else "FAIL", f"{name} ({mode}): {len(want)} tokens, {sum(rows)} image rows" + ("" if ok else f"; {len(got)} here, first difference at {first}: {got[first - 3:first + 4]} / {want[first - 3:first + 4]}"))
    print(f"{2 * len(cases) - bad} of {2 * len(cases)} prompts equal token for token")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
