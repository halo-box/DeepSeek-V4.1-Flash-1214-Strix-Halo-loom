# DeepSeek-V4.1-Flash-1214 chat glue

The standard call formats cannot express this template. It needs a custom controller: `call_format: "deepseek_v4"`,
`chat/deepseek_v4.loom` plus `chat/deepseek_v4_rodata.json`, and a `chat_probe.py` model of it (`chat_probe.patch`).

## Format (encoding/encoding.py is the authority; ref/chat_template.jinja is its port and agrees on every probe)

- BOS `<｜begin▁of▁sentence｜>` always. EOS `<｜end▁of▁sentence｜>` ends every assistant turn (it is the stop token and the only special token the format uses).
- One `<｜System｜>` block at the start, printed when thinking is on, when the first message is a system message, or when tools are given. Its body is:
  `Reasoning Effort: N (range 1-100, the higher the value, the more thorough the reasoning)\n\n` (thinking on only), then the first system text, then `\n\n## Tools...### Available Tool Schemas\n\n` + one `json.dumps(function)` per line + `\n\nYou MUST strictly follow ...\n`. Effort map: minimal/low 50, medium/high/xhigh 75, max 100. The default is high (75).
- User messages and tool results share one `<｜User｜>` turn. Pieces are joined by `\n\n`. A tool result is `<tool_result>x</tool_result>`. There is no user suffix.
- A later system message renders as `<｜System｜>x` and counts as a user turn.
- An assistant turn after a user turn or a later system message opens with `<｜Assistant｜>` + `<think>` or `</think>`. Then come `[reasoning</think>]` + content + `[\n\n<｜DSML｜ calls>\n` + invokes joined by `\n` + `\n</｜DSML｜ calls>]` + EOS.
- Invoke format: `<｜DSML｜ invoke name="N">\n` + params joined by `\n` + `\n</｜DSML｜ invoke>`. A param is `<｜DSML｜ parameter name="k" string="true|false">v</｜DSML｜ parameter>`. Strings print raw. Other values print as `json.dumps`.
- Thinking on/off: `<｜Assistant｜><think>` versus `<｜Assistant｜></think>` (V4.1 chat mode uses a closed think tag). Thinking is on by default. `reasoning_effort: "none"` turns it off. After that, `enable_thinking` (top level or kwargs), `chat_template_kwargs.thinking` and `chat_template_kwargs.thinking_mode` (`chat`/`thinking`) override, in that order.
- History reasoning: reasoning is shown, and the turn opens with `<think>`, only when thinking is on and the turn comes after the last user or later-system message. When the request declares tools, reasoning is shown for every turn (encoding.py disables drop_thinking). Hidden turns render `</think>content`.
- Neither content nor reasoning is trimmed.
- Output parsing: state 1 is reasoning up to `</think>`. Content then runs up to `\n\n<｜DSML｜ calls>`. The invokes go to hermes text, then to the generic `@hermes_calls`. An invoke without its end tag, or with a malformed parameter, is dropped. `complete_text` rebuilds the turn byte for byte, so the next turn of a tool loop reuses the KV row.
- `<think>`, `</think>` and `｜DSML｜` are non-special in tokenizer.json, so loom-serve keeps them in the decoded output. No `nonspecial_tokens` entry is needed.

## Verification

- `chat_probe.py ref/chat_template.jinja` (and `--verify chat_block.json`): 186 OK, 0 FAIL, 6 SKIP. The SKIPs are the known deviations below. The checks cover 23 conversations × thinking on/off × each effort, chat_template_kwargs variants, every client JSON serialization, and output parser round trips.
- `verify_ds4.py KIT`: 353 OK, 0 FAIL, 3 SKIP. It builds control.loom from the kit exactly as build.py does and runs it (`loom_host.py`):
  - the assembled program passes `loom-compile --format=vm` (parse and type check);
  - the program executes in a host interpreter of the Loom subset, with the json imports implemented per hrx-system `runtime/program/json.h`, called in the same sequence as `serve/service/text/chat.c`;
  - it matches encoding.py fixtures 1 and 2 byte for byte. Fixtures 3-5 use latest_reminder, task tokens, per-message tools or images, which no OpenAI request can express;
  - every prompt matches the Jinja template, `ds_simulate`, and encoding.py. Token ids match encoding.py `tokenize_prompt` (220/220);
  - output tests feed the template's own assistant turns byte by byte through the program. Channels and calls match encoding.py's parser. History matches exactly and `reusable=1`. A response cut inside a call drops that call. Malformed generations parse without errors.
- Mutation tests: 6 behavior-changing edits to the .loom are each caught. A 7th edit was semantically equivalent.
- Not verified: a real loom-serve run on the GPU. The interpreter models the runtime from its documented contracts, not from the shipped binary.

- Images (a build with `cfg["vision"]`; `kit/vision/deepseek.py` patches the chat program): a part is one piece of the turn, joined by blank lines,
  and becomes the official span of `<｜deepseek_image｜>` ids. `verify_images.py KIT`: 16 of 16 prompts with no, one and two images (also in a tool
  result and over two turns), thinking on and off, equal encoding.py + image_processor.py token for token, span positions included.

## Known deviations / open issues

1. Tool results are rendered in message order. encoding.py reorders them by tool_call_id.
2. These are not supported: the latest_reminder role, task tokens, response_format, images in the first system message, and numeric `reasoning_effort` (1-100). loom-serve efforts are names.
3. `xhigh` maps to 75, as the Jinja effort_map does. encoding.py itself accepts only low/high/max. If DeepSeek's API maps xhigh to 100, change `reasoning_instructions.xhigh`.
4. With tools and no system message, the system block is `<｜System｜>` + effort + `\n\n## Tools...`. This follows the Jinja template, which inserts an empty system message. encoding.py's own load_cases instead attaches tools to messages[0], whatever its role. This was not checked against DeepSeek's serving stack.
5. Client call arguments that are not a JSON object print as one string parameter `arguments`, as encoding.py does. Double-encoded JSON strings are not unwrapped. Number spellings keep the client's form (1e5 stays 1e5).
6. Inherited from the kit: a generated `string="false"` value that is not valid JSON makes `render_tool`'s `@compact` fail the completion. Generic hermes has the same issue. `@json_escape` turns control bytes other than `\n\r\t` into spaces.
7. Special-token text typed by a user, such as `<｜User｜>`, is matched as a token by prepare_input. encoding.py encodes it as text. All Loom ports share this.
