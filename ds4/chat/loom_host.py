"""loom_host.py: run a package's control.loom chat functions on the host, the way loom-serve calls them.

assemble_control(kit, chat) builds program/control.loom as the kit's build.py does for a chat block (build.py's own
hx/B/subs/sub/patch_reasoning_instructions/chat_variants, taken from its source). Program interprets the host subset
of Loom the chat functions use (scalar/index/scf/func, byte buffers and record views, rodata) with the runtime's json
imports implemented per hrx-system loom/runtime/program/json.h. Serve mirrors loom/serve/service/text/chat.c:
render() = chat_begin + chat_message per message (render_tool per history call) + chat_end; complete() = output_next
streamed byte by byte then the completion pass, parse_tools, render_tool per parsed call, complete_text.
"""
import ast
import json
import os
from pathlib import Path
import re
import struct
import sys

KDEBUG = os.environ.get("LOOM_KDEBUG", str(Path.home() / "loom-skills/skills/loom-optimize/kdebug"))
sys.path.insert(0, KDEBUG)
from loom_ir import Module, split_top  # noqa: E402


class LoomError(Exception):
    pass


# ---------------------------------------------------------------------------------------------------- assembly
def assemble_control(kit, chat):
    """control.loom for CHAT as build.py renders it (only the patches this block triggers are supported)."""
    source = open(os.path.join(kit, "build.py"), encoding="utf-8").read()
    tree = ast.parse(source)
    names = {"hx", "thinking", "reasoning", "EFFORT_LEVELS", "instructions", "B", "CALL_FORMATS", "subs"}
    funcs = {"sub", "patch_reasoning_instructions", "chat_variants"}
    keep = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            keep.append(node)
        elif isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "instructions":
            keep.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in funcs:
            keep.append(node)

    class Dummy:
        def __getattr__(self, _):
            return 1

    custom = os.path.join(kit, "chat", chat["call_format"] + ".loom")
    env = {"chat": chat, "a": Dummy(), "model_id": "deepseek/probe", "pos_bytes": 1, "kv_layers": 1, "kv_planes": 1,
           "qsa_planes": lambda c: 0, "recurrent_bytes": 0, "cfg": {"vocab": 129280}, "ring_offset": lambda x: 0, "RING_BYTES": 0,
           "custom_chat": custom, "json": json, "re": re}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "build.py", "exec"), env)
    unhandled = [k for k in ("system_lead", "tools_compact", "thinking_off_efforts", "default_system_tools", "tools_format",
                             "system_in_user", "system_suffix", "assistant_suffix", "user_prefix_parts", "calls_close_optional",
                             "call_lead", "history_think_off", "history_think_before") if chat.get(k)]
    assert not unhandled and chat.get("history_think") != "close" and chat["call_format"] not in ("json", "none"), unhandled
    assert not (chat["terminal"] and chat["suffix"].startswith(chat["terminal"]) and chat["suffix"] != chat["terminal"])
    text = open(os.path.join(kit, "templates", "control.loom"), encoding="utf-8").read()
    if env["instructions"]:
        text = env["patch_reasoning_instructions"](text)
    if chat["call_format"] not in env["CALL_FORMATS"]:
        for fn in ("chat_begin", "chat_message", "chat_end", "render_tool", "parse_tools", "output_next", "complete_text"):
            text = text.replace(f"func.def public @{fn}(", f"func.def @generic_{fn}(")
        rodata = custom[:-len(".loom")] + "_rodata.json"
        if os.path.exists(rodata):
            constants = json.load(open(rodata, encoding="utf-8"))
            text += "\n" + "\n".join(f'global.rodata.def @{k} = bytes("{env["hx"](v)}")\n' for k, v in constants.items())
        text += "\n" + env["chat_variants"](open(custom, encoding="utf-8").read())
        text = re.sub(r"@@HEX_CHAT:(\w+)@@", lambda m: env["hx"](chat.get(m.group(1), "")), text)
    for k, v in env["subs"].items():
        text = text.replace(k, v)
    assert "@@" not in text, [line for line in text.splitlines() if "@@" in line][:5]
    return text


# ---------------------------------------------------------------------------------------------------- json imports
WS = b" \t\n\r"
TYPES = {"string": 0, "number": 1, "object": 2, "array": 3, "true": 4, "false": 5, "null": 6}
NUMBER = re.compile(rb"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?")


def _skip(s, i, end):
    while i < end and s[i] in WS:
        i += 1
    return i


def _string_end(s, i, end):
    """End (exclusive, after the closing quote) of the string whose opening quote is at i."""
    j = i + 1
    while j < end:
        c = s[j]
        if c == 0x5C:
            j += 2
            continue
        if c == 0x22:
            return j + 1
        if c < 0x20:
            raise LoomError("json: control character in string")
        j += 1
    raise LoomError("json: unterminated string")


def _value(s, i, end):
    """(type, value begin, value length, end) of the JSON value at i; strings without their quotes."""
    i = _skip(s, i, end)
    if i >= end:
        raise LoomError("json: missing value")
    c = s[i]
    if c == 0x22:
        e = _string_end(s, i, end)
        return TYPES["string"], i + 1, e - i - 2, e
    if c in b"{[":
        close = b"}" if c == 0x7B else b"]"
        j = _skip(s, i + 1, end)
        if j < end and s[j] == close[0]:
            return (2 if c == 0x7B else 3), i, j + 1 - i, j + 1
        while True:
            if c == 0x7B:
                j = _skip(s, j, end)
                if j >= end or s[j] != 0x22:
                    raise LoomError("json: object key")
                j = _string_end(s, j, end)
                j = _skip(s, j, end)
                if j >= end or s[j] != 0x3A:
                    raise LoomError("json: colon")
                j += 1
            _, _, _, j = _value(s, j, end)
            j = _skip(s, j, end)
            if j < end and s[j] == 0x2C:
                j += 1
                continue
            if j < end and s[j] == close[0]:
                return (2 if c == 0x7B else 3), i, j + 1 - i, j + 1
            raise LoomError("json: separator")
    for word in (b"true", b"false", b"null"):
        if s[i:i + len(word)] == word and i + len(word) <= end:
            return TYPES[word.decode()], i, len(word), i + len(word)
    m = NUMBER.match(bytes(s[i:end]))
    if not m:
        raise LoomError(f"json: bad value at {i}: {bytes(s[i:i + 20])!r}")
    return 1, i, m.end(), i + m.end()


def json_members(src, off, length):
    end = off + length
    t, vb, vl, e = _value(src, off, end)
    if t not in (2, 3) or _skip(src, e, end) != end:
        raise LoomError("json.members: not one complete object or array")
    records, j = [], _skip(src, vb + 1, end)
    if src[j] not in b"}]":
        while True:
            kb = kl = 0
            if t == 2:
                j = _skip(src, j, end)
                ke = _string_end(src, j, end)
                kb, kl = j + 1, ke - j - 2
                j = _skip(src, ke, end) + 1
            vt, b, ln, j = _value(src, j, end)
            records.append((kb, kl, b, ln, vt))
            j = _skip(src, j, end)
            if src[j] == 0x2C:
                j += 1
                continue
            break
    data = b"".join(struct.pack("<5q", *r) for r in records)
    return [Buf(data), t, len(records)]


def json_compact(text):
    t, _, _, e = _value(text, 0, len(text))
    if _skip(text, e, len(text)) != len(text):
        raise LoomError("json.compact: trailing bytes")
    out, inside, escape = bytearray(), False, False
    for c in text:
        if inside:
            out.append(c)
            if escape:
                escape = False
            elif c == 0x5C:
                escape = True
            elif c == 0x22:
                inside = False
        elif c == 0x22:
            inside = True
            out.append(c)
        elif c not in WS:
            out.append(c)
    return Buf(bytes(out))


def json_unescape(src, off, length, target, toff):
    raw = bytes(src[off:off + length]).decode("utf-8")
    decoded = json.loads('"' + raw + '"').encode("utf-8")
    if toff + len(decoded) > len(target.data):
        raise LoomError("json.unescape: insufficient storage")
    target.data[toff:toff + len(decoded)] = decoded
    return len(decoded)


# ---------------------------------------------------------------------------------------------------- interpreter
class Buf:
    __slots__ = ("data",)

    def __init__(self, data):
        self.data = bytearray(data)

    def __repr__(self):
        return f"Buf({bytes(self.data)!r})"


class View:
    __slots__ = ("buf", "base", "dims", "elem")

    def __init__(self, buf, base, dims, elem):
        self.buf, self.base, self.dims, self.elem = buf, base, dims, elem


class Return(Exception):
    pass


WIDTH = {"i1": 1, "i8": 8, "i32": 32, "i64": 64, "index": 64, "offset": 64}


def _unsigned(v, t):
    return v & ((1 << WIDTH.get(t, 64)) - 1)


def _signed(v, t):
    w = WIDTH.get(t, 64)
    v &= (1 << w) - 1
    return v - (1 << w) if w > 1 and v >> (w - 1) else v


CMP = {"eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "lt": lambda a, b: a < b, "le": lambda a, b: a <= b,
       "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b}


def compare(pred, a, b, t):
    if pred in ("eq", "ne"):
        return CMP[pred](_unsigned(int(a), t), _unsigned(int(b), t))
    conv = _unsigned if pred[0] == "u" else _signed
    return CMP[pred[1:]](conv(int(a), t), conv(int(b), t))


class Program:
    def __init__(self, text):
        self.mod = Module(text)
        self.rodata = {}
        for op in self.mod.top:
            if op.name == "global.rodata.def":
                m = re.match(r'@([\w.$-]+)\s*=\s*bytes\("([0-9a-f]*)"\)', op.rest)
                self.rodata[m.group(1)] = bytes.fromhex(m.group(2))
        def require(condition, diagnostic):
            if not condition:
                raise LoomError("require: " + bytes(diagnostic.data).decode())
            return []

        self.imports = {
            "require": require,
            "members": lambda b: json_members(b.data, 0, len(b.data)),
            "members_range": lambda b, o, n: json_members(b.data, o, n),
            "compact": lambda b: [json_compact(b.data)],
            "unescape": lambda s, o, n, t, to: [json_unescape(s.data, o, n, t, to)],
        }
        self.steps = 0

    def call(self, name, *args):
        if name in self.imports:
            r = self.imports[name](*args)
            return r if isinstance(r, list) else [r]
        f = self.mod.funcs.get(name)
        if f is None:
            raise LoomError(f"no function @{name}")
        pm = re.match(r"func\.def[^@]*@[\w.$-]+\((.*?)\)\s*(->|\{)", f.headers[0])
        params = [p.split(":")[0].strip() for p in split_top(pm.group(1))]
        env = dict(zip(params, args))
        try:
            self.region(f.regions[0], env)
        except Return as r:
            return r.args[0]
        return []

    def val(self, tok, env):
        tok = tok.strip()
        if tok not in env:
            raise LoomError(f"undefined {tok}")
        return env[tok]

    def vals(self, text, env):
        text = text.split(":")[0] if ":" in text else text
        return [self.val(t, env) for t in split_top(text)] if text.strip() else []

    def region(self, ops, env):
        for op in ops:
            if op.name in ("scf.yield", "scf.condition"):
                return op
            self.op(op, env)
        return None

    def bind(self, op, env, values):
        if len(op.res) != len(values):
            raise LoomError(f"line {op.line}: {op.name} gives {len(values)} values for {op.res}")
        for r, v in zip(op.res, values):
            env[r] = v

    def op(self, op, env):
        self.steps += 1
        if self.steps > 50_000_000:
            raise LoomError("step limit")
        n, rest = op.name, op.rest
        try:
            fn = getattr(self, "op_" + n.replace(".", "_"))
        except AttributeError:
            raise LoomError(f"line {op.line}: unsupported op {n}") from None
        fn(op, env, rest)

    # control flow
    def op_func_call(self, op, env, rest):
        m = re.match(r"@([\w.$-]+)\((.*?)\)\s*:", rest)
        args = [self.val(a, env) for a in split_top(m.group(2))] if m.group(2).strip() else []
        self.bind(op, env, self.call(m.group(1), *args))

    def op_func_return(self, op, env, rest):
        raise Return(self.vals(rest.rsplit(":", 1)[0] if ":" in rest else rest, env))

    def yields(self, term, env):
        if term is None or not term.rest.strip():
            return []
        return [self.val(t, env) for t in split_top(term.rest.rsplit(":", 1)[0])]

    def op_scf_if(self, op, env, rest):
        cond = self.val(rest.split()[0], env)
        branch = op.regions[0] if cond else (op.regions[1] if len(op.regions) > 1 else [])
        e = dict(env)
        self.bind(op, env, self.yields(self.region(branch, e), e) if op.res else [])

    def op_scf_select(self, op, env, rest):
        c, a, b = (self.val(t, env) for t in split_top(rest.rsplit(":", 1)[0]))
        self.bind(op, env, [a if c else b])

    def op_scf_for(self, op, env, rest):
        m = re.match(r"(%[\w.$-]+)\s*=\s*\[(\S+) to (\S+) step (\S+)\](?:\((.*?)\))?\s*(->|\{)", rest)
        iv, lb, ub, st = m.group(1), self.val(m.group(2), env), self.val(m.group(3), env), self.val(m.group(4), env)
        carried = []
        for p in split_top(m.group(5) or ""):
            nm, rhs = p.split("=", 1)
            carried.append((nm.strip(), self.val(rhs.split(":")[0], env)))
        vals = [v for _, v in carried]
        i = lb
        while i < ub:
            e = dict(env)
            e[iv] = i
            for (nm, _), v in zip(carried, vals):
                e[nm] = v
            vals = self.yields(self.region(op.regions[0], e), e)
            i += st
        self.bind(op, env, vals)

    def op_scf_while(self, op, env, rest):
        m = re.match(r"\((.*?)\)\s*->", rest)
        inits = []
        for p in split_top(m.group(1)):
            nm, rhs = p.split("=", 1)
            inits.append((nm.strip(), self.val(rhs.split(":")[0], env)))
        dm = re.search(r"do\((.*?)\)", op.headers[1])
        dnames = [p.split(":")[0].strip() for p in split_top(dm.group(1))] if dm.group(1).strip() else []
        vals = [v for _, v in inits]
        while True:
            e = dict(env)
            for (nm, _), v in zip(inits, vals):
                e[nm] = v
            term = self.region(op.regions[0], e)
            parts = [self.val(t, e) for t in split_top(term.rest.rsplit(":", 1)[0])]
            if not parts[0]:
                self.bind(op, env, parts[1:])
                return
            e2 = dict(env)
            e2.update(zip(dnames, parts[1:]))
            vals = self.yields(self.region(op.regions[1], e2), e2)

    # constants and arithmetic
    def op_index_constant(self, op, env, rest):
        self.bind(op, env, [int(rest.rsplit(":", 1)[0])])

    def op_scalar_constant(self, op, env, rest):
        v, t = (s.strip() for s in rest.rsplit(":", 1))
        self.bind(op, env, [v == "true" if t == "i1" else int(v)])

    def _binary(self, op, env, rest, f):
        body, t = rest.rsplit(":", 1)
        a, b = (self.val(x, env) for x in split_top(body))
        t = t.strip()
        r = f(int(a), int(b), t)
        self.bind(op, env, [bool(r & 1) if t == "i1" else _signed(r, t) if t in ("i32", "i64") else r])

    def op_index_add(self, op, env, rest):
        self._binary(op, env, rest, lambda a, b, t: a + b)

    def op_index_sub(self, op, env, rest):
        self._binary(op, env, rest, lambda a, b, t: a - b)

    def op_scalar_addi(self, op, env, rest):
        self._binary(op, env, rest, lambda a, b, t: a + b)

    def op_scalar_subi(self, op, env, rest):
        self._binary(op, env, rest, lambda a, b, t: a - b)

    def op_scalar_muli(self, op, env, rest):
        self._binary(op, env, rest, lambda a, b, t: a * b)

    def op_scalar_andi(self, op, env, rest):
        self._binary(op, env, rest, lambda a, b, t: a & b)

    def op_scalar_ori(self, op, env, rest):
        self._binary(op, env, rest, lambda a, b, t: a | b)

    def op_scalar_xori(self, op, env, rest):
        self._binary(op, env, rest, lambda a, b, t: a ^ b)

    def op_scalar_shli(self, op, env, rest):
        self._binary(op, env, rest, lambda a, b, t: a << b)

    def op_scalar_shrui(self, op, env, rest):
        self._binary(op, env, rest, lambda a, b, t: _unsigned(a, t) >> b)

    def op_index_cmp(self, op, env, rest):
        pred, body = rest.split(",", 1)
        body, t = body.rsplit(":", 1)
        a, b = (self.val(x, env) for x in split_top(body))
        self.bind(op, env, [compare(pred.strip(), a, b, t.strip())])

    op_scalar_cmpi = op_index_cmp

    def op_index_cast(self, op, env, rest):
        m = re.match(r"(%\S+)\s*:\s*(\S+) to (\S+)", rest)
        v = int(self.val(m.group(1), env))
        if m.group(3) in ("offset", "index") and v < 0:
            raise LoomError(f"line {op.line}: negative {v} cast to {m.group(3)}")
        self.bind(op, env, [v])

    def op_scalar_extui(self, op, env, rest):
        m = re.match(r"(%\S+)\s*:\s*(\S+) to (\S+)", rest)
        self.bind(op, env, [_unsigned(int(self.val(m.group(1), env)), m.group(2))])

    def op_scalar_assume(self, op, env, rest):
        v = self.val(re.match(r"%[\w.$-]+", rest)[0], env)
        at = lambda t: self.val(t, env) if t.startswith("%") else int(t)
        for lo, hi in re.findall(r"range\(%[\w.$-]+,\s*(-?\d+),\s*(-?\d+)\)", rest):
            if not int(lo) <= v <= int(hi):
                raise LoomError(f"line {op.line}: assume violated: {v} not in [{lo}, {hi}]")
        for bound in re.findall(r"lt\(%[\w.$-]+,\s*([%\w.$-]+)\)", rest):
            if not v < at(bound):
                raise LoomError(f"line {op.line}: assume violated: {v} not below {at(bound)}")
        self.bind(op, env, [v])

    op_index_assume = op_scalar_assume

    # buffers
    def op_global_load(self, op, env, rest):
        self.bind(op, env, [Buf(self.rodata[re.match(r"@([\w.$-]+)", rest).group(1)])])

    def op_buffer_length(self, op, env, rest):
        self.bind(op, env, [len(self.val(rest.split()[0], env).data)])

    def op_buffer_alloca(self, op, env, rest):
        size = self.val(re.search(r"(%[\w.$-]+)\s*:", rest).group(1), env)
        if size < 0:
            raise LoomError(f"line {op.line}: negative alloca {size}")
        self.bind(op, env, [Buf(bytes(size))])

    def _ref(self, text, env):
        m = re.match(r"(%[\w.$-]+)\[(%[\w.$-]+)\]", text.strip())
        return self.val(m.group(1), env), self.val(m.group(2), env)

    def op_buffer_copy(self, op, env, rest):
        a, b, n = split_top(rest)
        (src, so), (dst, do), n = self._ref(a, env), self._ref(b, env), self.val(n, env)
        if n < 0 or so < 0 or do < 0 or so + n > len(src.data) or do + n > len(dst.data):
            raise LoomError(f"line {op.line}: copy out of bounds ({so}+{n} of {len(src.data)} -> {do} of {len(dst.data)})")
        dst.data[do:do + n] = src.data[so:so + n]

    def op_buffer_compare(self, op, env, rest):
        a, b, n = split_top(rest)
        (x, xo), (y, yo), n = self._ref(a, env), self._ref(b, env), self.val(n, env)
        if xo + n > len(x.data) or yo + n > len(y.data):
            raise LoomError(f"line {op.line}: compare out of bounds")
        p, q = bytes(x.data[xo:xo + n]), bytes(y.data[yo:yo + n])
        self.bind(op, env, [(p > q) - (p < q)])

    def op_buffer_load_i8_u(self, op, env, rest):
        b, o = self._ref(rest, env)
        if not 0 <= o < len(b.data):
            raise LoomError(f"line {op.line}: load out of bounds {o} of {len(b.data)}")
        self.bind(op, env, [b.data[o]])

    def op_buffer_store_i8(self, op, env, rest):
        v, ref = split_top(rest)
        b, o = self._ref(ref, env)
        if not 0 <= o < len(b.data):
            raise LoomError(f"line {op.line}: store out of bounds {o} of {len(b.data)}")
        b.data[o] = int(self.val(v, env)) & 0xFF

    def op_buffer_view(self, op, env, rest):
        m = re.match(r"(%[\w.$-]+)\[(%[\w.$-]+)\]\s*:\s*buffer\s*->\s*view<(.*)>", rest)
        parts = re.findall(r"\[(%[\w.$-]+)\]|(\d+)|([if]\d+)$", m.group(3))
        dims = [self.val(p[0], env) if p[0] else int(p[1]) for p in parts if p[0] or p[1]]
        elem = m.group(3).rsplit("x", 1)[1]
        self.bind(op, env, [View(self.val(m.group(1), env), self.val(m.group(2), env), dims, elem)])

    def op_view_load(self, op, env, rest):
        m = re.match(r"(%[\w.$-]+)\[(.*?)\]", rest)
        v = self.val(m.group(1), env)
        idx = [self.val(t, env) if t.strip().startswith("%") else int(t) for t in split_top(m.group(2))]
        flat = 0
        for i, d in zip(idx, v.dims):
            if not 0 <= i < d:
                raise LoomError(f"line {op.line}: view index {idx} outside {v.dims}")
            flat = flat * d + i
        size = {"i64": 8, "i32": 4}[v.elem]
        at = v.base + flat * size
        if at + size > len(v.buf.data):
            raise LoomError(f"line {op.line}: view load past the buffer")
        self.bind(op, env, [struct.unpack_from("<q" if size == 8 else "<i", v.buf.data, at)[0]])


# ---------------------------------------------------------------------------------------------------- loom-serve
def _b(s):
    return Buf(s.encode("utf-8") if isinstance(s, str) else s)


class Serve:
    """The chat calls of loom/serve/service/text/chat.c over one Program."""

    def __init__(self, program):
        self.p = program

    def render_tool(self, name, arguments, index):
        out, length = self.p.call("render_tool", _b(name), _b(arguments), index)
        return bytes(out.data[:length])

    def render(self, messages, tools=None, extra=None, ascii=False):
        """(prompt bytes, initial output state, tools JSON text) for an OpenAI request (ascii: a client that escapes
        non-ASCII text, like Python requests)."""
        msg_texts = [json.dumps(m, ensure_ascii=ascii) for m in messages]
        tools_text = json.dumps(tools, ensure_ascii=ascii) if tools else "[]"
        body = '{"model": "deepseek/probe", "messages": [' + ", ".join(msg_texts) + "]"
        if tools:
            body += ', "tools": ' + tools_text
        for k, v in (extra or {}).items():
            body += ", " + json.dumps(k) + ": " + json.dumps(v, ensure_ascii=False)
        body += "}"
        prompt, state = self.p.call("chat_begin", _b(body), _b(tools_text))
        prompt = bytes(prompt.data)
        for i, (m, raw) in enumerate(zip(messages, msg_texts)):
            content, records, count = m.get("content"), b"", 0
            if isinstance(content, list):
                text = b""
                for part in content:
                    piece = part["text"].encode("utf-8")
                    records += struct.pack("<6I", 0, len(text), len(piece), 0, 0, 0)
                    text, count = text + piece, count + 1
                content = text
            content = content.encode("utf-8") if isinstance(content, str) else (content or b"")
            calls = b"".join(self.render_tool(c["function"]["name"], c["function"]["arguments"], j)
                             for j, c in enumerate(m.get("tool_calls") or []))
            fields = ("reasoning_content" in m) | ("tool_calls" in m) << 1 | ("tool_call_id" in m) << 2
            fragment, state, _, _ = self.p.call("chat_message", _b(raw), _b(m["role"]), Buf(content), Buf(records), Buf(b""),
                                                _b(m.get("reasoning_content") or ""), Buf(calls), state, i, fields, count)
            prompt += bytes(fragment.data)
        tail, initial = self.p.call("chat_end", state)
        return prompt + bytes(tail.data), initial, tools_text

    def output_next(self, response, cursor, state, phase):
        return self.p.call("output_next", Buf(response), cursor, state, phase)

    def complete(self, prompt, response, initial, tools_text, truncated=False, stream=True):
        """(reasoning, content, [(name, arguments)], history bytes, reusable) as loom-serve finishes a response."""
        cursor, state, channels = 0, initial, {1: b"", 2: b""}

        def drain(text, phase):
            nonlocal cursor, state
            while True:
                kind, begin, end, nxt = self.output_next(text, cursor, state, phase)
                if kind not in (0, 1, 2) or begin < cursor or end < begin or end > len(text) or (end == cursor and nxt != state):
                    raise LoomError(f"invalid output span {(kind, begin, end, nxt)} at {cursor} state {state}")
                if kind:
                    channels[kind] += text[begin:end]
                advanced = end != cursor
                cursor, state = end, nxt
                if not advanced:
                    return
        if stream:
            for k in range(1, len(response)):
                drain(response[:k], 0)
        drain(response, 1)
        records = json.loads(bytes(self.p.call("parse_tools", _b(tools_text), Buf(response[cursor:]), int(truncated))[0].data))
        calls = [(r["function"]["name"], r["function"]["arguments"]) for r in records]
        rendered = b"".join(self.render_tool(n, a, j) for j, (n, a) in enumerate(calls))
        history, reusable = self.p.call("complete_text", Buf(prompt), Buf(response), Buf(channels[1]), Buf(channels[2]),
                                        Buf(rendered), initial, state)
        return channels[2].decode("utf-8"), channels[1].decode("utf-8"), calls, bytes(history.data), reusable
