"""Choice prefill.gdn.ab_live (GDN_AB_LIVE=1): the GDN alpha/beta f32 matvecs skip padding token groups in prefill.

Why: an epoch runs at its power-of-two shape (a 2209-token prompt is a 4096-row epoch), and live_row_skip covers only kernels
with one workgroup per token row. The alpha/beta matvec g_mv_<fmt>_k<H>_t4 runs one workgroup per 4 tokens x 16 outputs, so it
computes every padding row: on Qwen4-35B-A3B, Strix Halo, at pf2k (54 % live rows) it costs 0.87 of its full-epoch time, 7.3 us/token.

How: `g_mv_<fmt>_k<H>_t4_lv` is the kernel with an extra %lv_info parameter (the epoch's %info, word 2 != 0 = live row) and its
whole body after the token-group origin wrapped in `scf.if` (any of the group's 4 tokens live). A group with a live token
runs exactly the old code (same values, same order: exact); an all-padding group writes nothing. Nothing reads a padding
row's alpha/beta (the live_row_skip contract: q/k/v/z of padding rows are already left unwritten by g_split_qkv_gate_lv).
Only the launches in a `scf.if %gemm` then-branch of @llm_advance change; decode-shaped epochs keep the old kernel."""
import os
import re


def on():
    return os.environ.get("GDN_AB_LIVE", "0").strip().lower() not in ("", "0", "false", "no", "off")


_LAUNCH = re.compile(r"(?m)^(?P<ind> *)kernel\.launch @(?P<k>g_mv_\w+_k\d+_t4)\[%nHV, %t\]\(%nHV, %t, %zero_i32, %h, (?P<w>%w(?:alpha|beta)_\d+), "
                     r"(?P<o>%g(?:alpha|beta))\) : \[index, index\]\(index, index, i32, buffer, (?P<vt>view<\d+xi8>), buffer\)$")
_ORIGIN = "  %token0 = index.mul %tgroup_id, %tg : index\n"


def live_kernel(defn, name):
    """the _lv copy of kernel text `defn` (export `name`)"""
    head, rest = defn.split(" launch(", 1)
    params, body = rest.split(") {\n", 1)
    assert "%lv_info" not in params and body.count(_ORIGIN) == 1 and body.count("  kernel.return\n}") == 1, name
    params += ", %lv_info: buffer"
    cut = body.index(_ORIGIN) + len(_ORIGIN)
    g = ["  %lv_zero = index.constant 0 : offset",
         "  %lv_view = buffer.view %lv_info[%lv_zero] : buffer -> view<[%tokens]x4xi32>",
         "  %lv_one = index.constant 1 : index",
         "  %lv_last = index.sub %tokens, %lv_one : index",
         "  %lv_dead = scalar.constant 0 : i32",
         "  %lv_none = scalar.constant false : i1"]
    acc = "%lv_none"
    for j in range(4):
        g += [f"  %lv_o{j} = index.constant {j} : index",
              f"  %lv_t{j} = index.add %token0, %lv_o{j} : index",
              f"  %lv_in{j} = index.cmp ult, %lv_t{j}, %tokens : index",
              f"  %lv_c{j}v = index.min %lv_t{j}, %lv_last : index",
              f"  %lv_c{j} = index.assume %lv_c{j}v [lt(%lv_c{j}v, %tokens)] : index",
              f"  %lv_w{j} = view.load %lv_view[%lv_c{j}, 2] : view<[%tokens]x4xi32> -> i32",
              f"  %lv_l{j} = scalar.cmpi ne, %lv_w{j}, %lv_dead : i32",
              f"  %lv_a{j} = scalar.andi %lv_in{j}, %lv_l{j} : i1",
              f"  %lv_any{j} = scalar.ori {acc}, %lv_a{j} : i1"]
        acc = f"%lv_any{j}"
    guard = "\n".join(g) + f"\n  scf.if {acc} {{\n"
    end = body.rindex("  kernel.return\n}")
    body = body[:cut] + guard + body[cut:end] + "  }\n" + body[end:]
    head = head.replace(f'export("{name}") @{name}(', f'export("{name}_lv") @{name}_lv(', 1)
    assert f"@{name}_lv(" in head, name
    return head + " launch(" + params + ") {\n" + body


def apply(text):
    """`text`: the whole model.loom. Returns (text, launches changed)."""
    a = text.index("command.def public @llm_advance(")
    b = text.find("\ncommand.def ", a + 10)
    b = len(text) if b < 0 else b + 1
    lines, out, stack, used, n = text[a:b].split("\n"), [], [], set(), 0
    for line in lines:
        s = line.strip()
        mi = re.match(r"scf\.if (%\w+) \{$", s)
        if mi:
            stack.append([mi.group(1), "then"])
        elif s == "} else {" and stack:
            stack[-1][1] = "else"
        elif s == "}" and stack:
            stack.pop()
        m = _LAUNCH.match(line)
        if m and stack and stack[-1] == ["%gemm", "then"]:
            k = m.group("k")
            used.add(k)
            out.append(f"{m.group('ind')}kernel.launch @{k}_lv[%nHV, %t](%nHV, %t, %zero_i32, %h, {m.group('w')}, {m.group('o')}, %info) : "
                       f"[index, index](index, index, i32, buffer, {m.group('vt')}, buffer, buffer)")
            n += 1
            continue
        out.append(line)
    text = text[:a] + "\n".join(out) + text[b:]
    for k in sorted(used):
        m = re.search(r'(?ms)^kernel\.def export\("%s"\) @%s\(.*?^  kernel\.return\n\}\n' % (k, k), text)
        assert m, k
        text += "\n" + live_kernel(m.group(0), k)
    return text, n
