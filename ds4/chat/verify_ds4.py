"""verify_ds4.py: checks the DeepSeek-V4.1 chat glue end to end, beyond chat_probe.py's template comparison.

  1. builds control.loom as the kit's build.py does and compiles it (loom-compile --format=vm: parse and type check);
  2. runs its chat functions (loom_host.py) as loom-serve calls them, on encoding.py's fixtures and on every
     chat_probe conversation (thinking on/off, every effort, chat_template_kwargs, client JSON serializations), and
     compares the prompt with the Jinja template, chat_probe.ds_simulate() and DeepSeek's encoding.py;
  3. compares the prompt's token ids (tokenizer.json, special tokens matched like prepare_input) with encoding.py's
     tokenize_prompt();
  4. feeds the template's own assistant turns through output_next (byte-streamed and whole), parse_tools, render_tool
     and complete_text, and checks channels, calls (against encoding.py's parser too), history and reuse.

usage: python verify_ds4.py KIT_DIR [--ref REF_DIR] [--encoding DIR]
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loom_host  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("kit")
ap.add_argument("--ref", default=os.path.join(HERE, "..", "..", "ref"))
ap.add_argument("--encoding", default=os.path.join(HERE, "encoding"))
ap.add_argument("--compiler", default=os.path.expanduser("~/loom/.venv/bin/loom-compile"))
ap.add_argument("--out", default=None, help="write the assembled control.loom here")
a = ap.parse_args()
sys.path.insert(0, a.kit)
import chat_probe as cp  # noqa: E402

spec = importlib.util.spec_from_file_location("ds_encoding", os.path.join(a.encoding, "encoding.py"))
enc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enc)
from tokenizers import Tokenizer  # noqa: E402

TOKENIZER = Tokenizer.from_file(os.path.join(a.ref, "tokenizer.json"))
TEMPLATE = cp.Template(open(os.path.join(a.ref, "chat_template.jinja"), encoding="utf-8").read())
CHAT = cp.ds_chat()
results = []


def report(name, ok, detail=""):
    results.append((name, ok, detail))
    print(("OK  " if ok else "SKIP" if ok is None else "FAIL"), name, "-", detail)


def diff(got, want):
    k = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
    return f"differs at {k}: loom {got[max(0, k - 40):k + 50]!r} vs reference {want[max(0, k - 40):k + 50]!r}"


def string_args(messages):
    """Messages as a client sends them: call arguments as JSON strings."""
    fix = lambda c: dict(c, function=dict(c["function"], arguments=c["function"]["arguments"] if isinstance(c["function"]["arguments"], str)
                                          else json.dumps(c["function"]["arguments"], ensure_ascii=False)))
    return [dict(m, tool_calls=[fix(c) for c in m["tool_calls"]]) if m.get("tool_calls") else m for m in messages]


def encoder_prompt(messages, tools, thinking, effort=None):
    msgs = json.loads(json.dumps(string_args(messages)))
    if tools:
        msgs = ([dict(msgs[0], tools=tools)] + msgs[1:]) if msgs and msgs[0]["role"] == "system" else \
            [{"role": "system", "content": "", "tools": tools}] + msgs
    return enc.encode_messages(msgs, thinking_mode="thinking" if thinking else "chat",
                               reasoning_effort={"minimal": "low", "medium": "high", "xhigh": "high"}.get(effort, effort))


class FastTokenizer:
    def __init__(self, backend):
        self.backend_tokenizer = backend


# 1. assemble and compile
text = loom_host.assemble_control(a.kit, CHAT)
out = a.out or os.path.join(HERE, "..", "..", ".local", "chatwork", "control_ds4.loom")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write(text)
r = subprocess.run([a.compiler, out, "--format=vm", "--output=" + out + ".vmfb"], capture_output=True, text=True)
report("control.loom compiles (loom-compile --format=vm)", r.returncode == 0, (r.stdout + r.stderr).strip()[-400:] or out)
serve = loom_host.Serve(loom_host.Program(text))
ok, detail = serve.p.call("chat_reasoning"), ""
report("chat_reasoning advertises none..max, default high", ok == [1, 127, 4], str(ok))

# 2. encoding.py fixtures
for i in range(1, 6):
    case = json.load(open(os.path.join(a.encoding, "tests", f"test_input_{i}.json"), encoding="utf-8"))
    case = case if isinstance(case, dict) else {"messages": case}
    want = open(os.path.join(a.encoding, "tests", f"test_output_{i}.txt"), encoding="utf-8").read()
    msgs = case["messages"]
    if any(m["role"] not in ("system", "user", "assistant", "tool") or m.get("task") or m.get("tools") for m in msgs) or \
            any(isinstance(m.get("content"), list) and any(p.get("type") != "text" for p in m["content"]) for m in msgs):
        report(f"encoding.py fixture {i}", None, "uses latest_reminder / task / per-message tools / images: not an OpenAI request")
        continue
    extra = {"chat_template_kwargs": {"thinking_mode": case.get("thinking_mode") or "chat"}}
    if case.get("reasoning_effort"):
        extra["reasoning_effort"] = case["reasoning_effort"]
    # the fixture ends with the assistant turn: render the conversation without a generation prompt
    prompt, _, _ = serve.render(msgs, case.get("tools"), extra)
    got = prompt.decode("utf-8")
    report(f"encoding.py fixture {i}", got == want, "exact" if got == want else diff(got, want))

# 3. every chat_probe conversation through the Loom functions
others = [e for e in CHAT["reasoning_instructions"] if e != CHAT["reasoning_effort_default"]]
variants = [({"enable_thinking": True}, {"enable_thinking": True}), ({"enable_thinking": False}, {"enable_thinking": False}),
            ({"enable_thinking": False}, {"chat_template_kwargs": {"enable_thinking": False}})] + \
           [({"reasoning_effort": e}, {"reasoning_effort": e}) for e in others] + \
           [({"reasoning_effort": "max"}, {"chat_template_kwargs": {"reasoning_effort": "max"}})] + \
           [(kw, {"chat_template_kwargs": kw}) for kw in cp.DS_KWARGS]
token_checks = token_bad = 0
for name, conv, tools in cp.DS_CONVERSATIONS:
    for kw, extra in variants:
        label = f"{name} ({json.dumps(extra, ensure_ascii=False)})"
        want = TEMPLATE.render(cp._ds_dict_args(conv), tools=tools, gen=True, **kw)
        try:
            for ascii in (False, True):
                prompt, initial, _ = serve.render(string_args(conv), tools, extra, ascii=ascii)
                got = prompt.decode("utf-8")
                if got != want:
                    break
        except loom_host.LoomError as e:
            report(label, False, f"loom error: {e}")
            continue
        sim = cp.ds_simulate(CHAT, conv, tools, True, kw.get("enable_thinking"), kw.get("reasoning_effort"),
                             {k: v for k, v in kw.items() if k not in ("enable_thinking", "reasoning_effort")})
        problems = [] if got == want else [diff(got, want) + f" (ensure_ascii={ascii})"]
        if sim != got:
            problems.append("ds_simulate differs: " + diff(sim, got))
        thinking = cp.ds_thinking(CHAT, kw.get("enable_thinking"), kw.get("reasoning_effort"),
                                  {k: v for k, v in kw.items() if k not in ("enable_thinking", "reasoning_effort")})
        if initial != (1 if thinking and got.endswith("<think>") else 0):
            problems.append(f"initial output state {initial}")
        roles_ok = all(m["role"] in ("system", "user", "assistant", "tool") for m in conv)
        if roles_ok and kw.get("reasoning_effort") != "none" and "thinking_mode" not in kw:
            try:
                ref = encoder_prompt(conv, tools, thinking, kw.get("reasoning_effort"))
            except Exception as e:  # noqa: BLE001
                ref = None
                problems.append(f"encoding.py refuses: {e}")
            if ref is not None and conv[-1]["role"] != "assistant":
                if str(ref) != got:
                    problems.append("encoding.py differs: " + diff(got, str(ref)))
                ids = TOKENIZER.encode(got, add_special_tokens=False).ids
                token_checks += 1
                if ids != enc.tokenize_prompt(ref, FastTokenizer(TOKENIZER)):
                    token_bad += 1
                    problems.append("token ids differ from encoding.py tokenize_prompt")
        report(label, not problems, "; ".join(problems) or "exact (template, ds_simulate" +
               (", encoding.py, token ids" if roles_ok and conv[-1]["role"] != "assistant" and "thinking_mode" not in kw
                and kw.get("reasoning_effort") != "none" else "") + ")")
report("token ids identical to encoding.py tokenize_prompt", token_bad == 0, f"{token_checks - token_bad}/{token_checks} prompts")

# client serializations of call arguments (history) and of tool declarations
msgs = lambda args: [{"role": "user", "content": "Search"}, cp.calls_msg("", [{"name": cp.NESTED_CALL["name"], "arguments": args}]),
                     {"role": "tool", "tool_call_id": "call_0", "content": "ok"}]
want = TEMPLATE.render(msgs(cp.NESTED_CALL["arguments"]), tools=cp.TOOLS, gen=True)
bad = [k for k, ser in enumerate(cp.client_serializations(cp.NESTED_CALL["arguments"]))
       if serve.render(msgs(ser), cp.TOOLS)[0].decode("utf-8") != want]
report("loom: call arguments from every client serialization", not bad, "exact" if not bad else f"serializations {bad} differ")
odd = [("[1, 2]", "a JSON array"), ("", "an empty string"), ('  {"a": 1}', "leading whitespace")]
for args, what in odd:
    m = [{"role": "user", "content": "x"}, cp.calls_msg("", [{"name": "f", "arguments": args}]), {"role": "tool", "tool_call_id": "call_0", "content": "ok"}]
    want = str(encoder_prompt(m, cp.TOOLS, True))
    got = serve.render(m, cp.TOOLS)[0].decode("utf-8")
    report(f"loom: call arguments that are {what} (encoding.py)", got == want, "exact" if got == want else diff(got, want))

# 4. output parsing on the template's own assistant turns
for name, message in cp.DS_OUTPUTS:
    for thinking in (True, False):
        conv = [{"role": "user", "content": "Go"}]
        kw = {"enable_thinking": thinking}
        prompt_text = TEMPLATE.render(conv, tools=cp.TOOLS, gen=True, **kw)
        full = TEMPLATE.render(cp._ds_dict_args(conv + [message]), tools=cp.TOOLS, **kw)
        raw = full[len(prompt_text):-len(cp.DS_EOS)].encode("utf-8")
        prompt, initial, tools_text = serve.render(conv, cp.TOOLS, kw)
        problems = [] if prompt.decode("utf-8") == prompt_text else ["prompt differs"]
        parsed = enc.parse_message_from_completion_text(raw.decode("utf-8") + cp.DS_EOS, "thinking" if thinking else "chat")
        want_calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in parsed["tool_calls"]]
        for stream in (True, False):
            try:
                reasoning, content, calls, history, reusable = serve.complete(prompt, raw, initial, tools_text, stream=stream)
            except loom_host.LoomError as e:
                problems.append(f"loom error (stream={stream}): {e}")
                continue
            got = (reasoning, content, [(n, json.loads(x)) for n, x in calls])
            if got != (parsed["reasoning_content"], parsed["content"], want_calls):
                problems.append(f"parsed {got!r} vs encoding.py {parsed!r} (stream={stream})")
            if history.decode("utf-8") != full or reusable != 1:
                problems.append(f"complete_text reusable={reusable}" + ("" if history.decode("utf-8") == full else ", " + diff(history.decode("utf-8"), full)))
        if message.get("tool_calls"):
            cut = raw[:-len(cp.DS_CALLS_CLOSE.encode()) - 3]
            _, _, calls, _, reusable = serve.complete(prompt, cut, initial, tools_text, truncated=True)
            if len(calls) != len(message["tool_calls"]) - 1 or reusable:
                problems.append(f"cut-off response: {len(calls)} calls, reusable={reusable}")
        report(f"loom output: {name} (thinking={thinking})", not problems,
               "; ".join(problems) or "channels and calls match encoding.py's parser; history and reuse exact (streamed and whole)")

# malformed or unusual generations: never an error, calls dropped or kept as documented
odd_outputs = [
    ("call without the blank line before it", "</think><｜DSML｜ calls>\n<｜DSML｜ invoke name=\"search\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", 1, ""),
    ("parameter without its end tag", "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"search\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">x\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", 0, ""),
    ("text after the calls", "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"search\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>trailing", 1, ""),
    ("string value with quotes, backslashes and newlines", "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"search\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">a \"b\" \\c\nd\te</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", 1, ""),
    ("reasoning never closed", "still thinking", 0, ""),
    ("think close split across UTF-8 boundaries", "R\u4e2d</think>\u6587\u5b57", 0, "\u6587\u5b57"),
]
prompt, initial, tools_text = serve.render([{"role": "user", "content": "Go"}], cp.TOOLS, {"enable_thinking": True})
for name, raw, n_calls, want_content in odd_outputs:
    try:
        reasoning, content, calls, history, reusable = serve.complete(prompt, raw.encode("utf-8"), initial, tools_text)
        ok = len(calls) == n_calls and (not want_content or content == want_content)
        if ok and name.startswith("string value"):
            ok = json.loads(calls[0][1]) == {"query": 'a "b" \\c\nd\te'}
        report(f"loom output: {name}", ok, f"{len(calls)} calls, content {content!r}, reusable={reusable}")
    except loom_host.LoomError as e:
        report(f"loom output: {name}", False, f"loom error: {e}")

bad = [n for n, ok, _ in results if ok is False]
print(f"\n{sum(ok is True for _, ok, _ in results)} OK, {len(bad)} FAIL, {sum(ok is None for _, ok, _ in results)} SKIP")
sys.exit(1 if bad else 0)
