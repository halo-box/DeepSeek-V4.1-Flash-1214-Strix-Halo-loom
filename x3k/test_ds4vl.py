"""GPU checks of the kernels for image rows (gen_ds4vl, the vl forms of gen_engram and gen_dspcopy) against numpy and the official code.
  embedding    an image row takes its feature row (rounded to bf16), rows past the epoch's tokens read nothing out of range
  router       the six experts of torch.topk(score + (bias_vl or bias)); weights as ds4_router_select_w with that bias
  Engram       the gate leaves image rows as they are, also when their staged bytes decode to NaN; the read requests and the history over two epochs
               equal the official NgramHashState with its token mask (ref/ds-inference/engram.py)
  tail         row kinds of the packed tails, from the epoch and from the stash of an earlier one
  copy drafts  an image row enters the token history as the image token
host PACKAGE (a build with image input; loom-test's VM, no GPU): @encode_epoch of the control program. Ids and feature offsets of a drafting span beside a
span with image rows, an epoch whose continuation alone has images, and a text epoch, which must be what the program without images writes.
layer PACKAGE LAYER: one layer of that package on real weights, three times: no image rows, only image rows, some. The experts and their output must be the
second's at the image rows and the first's at the others (layers without Engram, where a row's kind reaches no other row before the experts).
usage: test_ds4vl.py [host PACKAGE | layer PACKAGE LAYER]"""
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "ds4"), str(ROOT / "ref/ds-inference")]
import engram as official  # noqa: E402
import gen_ds4attn as A  # noqa: E402
import gen_ds4k as K  # noqa: E402
import gen_ds4tail as TL  # noqa: E402
import gen_ds4vl as G  # noqa: E402
import gen_dspcopy as C  # noqa: E402
import gen_engram as EN  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = ROOT / ".local/x3k_tests/vl"
TOK = ROOT / "ref/tokenizer.json"
HISTOFF, IMAGE = 4096, 129264
DT = {"int32": "i32", "float32": "f32", "int8": "i8", "int16": "i16"}


class Bench:
    def __init__(self):
        self.lines, self.outs, self.n = [], {}, 0
        (WORK / "out").mkdir(parents=True, exist_ok=True)

    def arr(self, a):
        a = np.ascontiguousarray(a)
        self.n += 1
        np.save(WORK / f"a{self.n}.npy", a.reshape(-1))
        ty = f"tensor<{a.size}x{DT[str(a.dtype)]}>"
        self.lines.append(f'  %a{self.n} = check.file.read.npy path("a{self.n}.npy") : {ty}')
        return f"%a{self.n}", ty

    def idx(self, v):
        self.n += 1
        self.lines.append(f"  %a{self.n} = check.literal value({v}) : index")
        return f"%a{self.n}", "index"

    def launch(self, kern, grid, *args):
        g = [self.idx(grid)] if grid else []
        self.lines.append(f"  kernel.launch @{kern}{'[' + g[0][0] + ']' if g else ''}({', '.join(a[0] for a in args)}) : {'[index]' if g else ''}({', '.join(a[1] for a in args)})")

    def keep(self, name, buf):
        self.outs[name] = buf
        self.lines.append(f'  check.file.write.npy value({buf[0]}) path("{name}.npy") mode(always) : {buf[1]}')

    def run(self, src):
        (WORK / "vl.loom").write_text(src + "check.case public @vl {\n" + "\n".join(self.lines) + "\n  check.return\n}\n")
        r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "vl.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"], capture_output=True, text=True, cwd=WORK)
        if r.returncode:
            sys.exit(r.stdout[-3000:] + r.stderr[-5000:])
        return {n: np.load(WORK / f"out/{n}.npy") for n in self.outs}


def records(spans, size):
    """The epoch's metadata: (length, position, row) spans packed one after the other."""
    m, at = np.zeros(4 + 9 * 8192, np.int32), 0
    m[0] = len(spans)
    for s, (n, pos, row) in enumerate(spans):
        m[4 + 9 * s:13 + 9 * s] = [n, pos, 0, row, at, n, 0, 0, 0]
        at += n
    assert at <= size
    return m


def infos(spans, size):
    v, at = np.zeros((size, 4), np.int32), 0
    for n, pos, row in spans:
        v[at:at + n, 0], v[at:at + n, 1], v[at:at + n, 2] = row, pos + np.arange(n), 1
        at += n
    return v


def main():
    rng, b, checks = np.random.default_rng(11), Bench(), {}
    conf = types.SimpleNamespace(**json.loads((ROOT / "ref/ds-inference/config.json").read_text()))
    tm, pad = EN.tmap(TOK)
    size = 16
    # a conversation: text, an image span of 5 rows, text; cut into epochs inside the image, and two tokens behind it
    words = rng.integers(3, 60, 24)
    image = np.zeros(24, bool)
    image[4:9] = image[17:19] = True
    features = rng.standard_normal((24, K.H)).astype(np.float32)
    base = size * 32

    def packet(lo, hi, other):
        """Tokens and features of one epoch: the conversation's [lo, hi) in row 0, a text span of another row, garbage in the slots left."""
        ids = np.full(size, -2 ** 31 + 5, np.int32)
        ids[size - 1] = 2 ** 31 - 9
        seq, rows = words[lo:hi].astype(np.int32), np.flatnonzero(image[lo:hi])
        seq[rows] = -((base + 20480 * np.arange(len(rows))) // 16)
        ids[:hi - lo], ids[hi - lo:hi - lo + len(other)] = seq, other
        return np.concatenate([ids, np.zeros(base // 4 - size, np.int32), features[lo + rows].reshape(-1).view(np.int32)])
    others = [np.array([7, 8, 9], np.int32), np.array([11, 12], np.int32), np.array([5], np.int32)]
    cuts = [(0, 6), (6, 11), (11, 24)]
    t = b.idx(size)
    # embedding
    table = torch.randn(64, K.H).bfloat16()
    tab = b.arr(table.view(torch.int16).numpy())
    lo, hi = cuts[0]
    spans0 = [(hi - lo, lo, 0), (3, 0, 1)]
    tokens0 = b.arr(packet(lo, hi, others[0]))
    x = b.arr(np.zeros((size, 4, K.H), np.float32))
    b.launch("ds4_embed_vl", size, tokens0, b.arr(infos(spans0, size)), tab, x, t)
    b.keep("embed", x)
    # router
    E = K.E
    scores, bias, bias_vl = (rng.standard_normal(s).astype(np.float32) for s in ((size, E), E, E))
    sc, flags = b.arr(np.abs(scores)), np.where(np.arange(size) % 3 == 1, -40, 17).astype(np.int32)
    for name, args in (("vl", (b.arr(bias), b.arr(bias_vl), b.arr(flags))), ("text", (b.arr(bias),)), ("image", (b.arr(bias_vl),))):
        i, w = b.arr(np.zeros((size, 6), np.int32)), b.arr(np.zeros((size, 6), np.float32))
        b.launch("ds4_router_select_" + ("vl" if name == "vl" else "w"), size, sc, *args, i, w, t)
        b.keep("ridx_" + name, i)
        b.keep("rwts_" + name, w)
    # Engram gate
    x0, kv = rng.standard_normal((size, 4, K.H)).astype(np.float32), rng.standard_normal((size, 5 * K.H)).astype(np.float32)
    kv[flags < 0] = np.nan
    qw, kw = (b.arr(torch.randn(4, K.H).bfloat16().view(torch.int16).numpy()) for _ in range(2))
    kvb = b.arr(kv)
    for name in ("gate_vl", "gate"):
        g = b.arr(x0)
        b.launch("ds4_engram_" + name, size, g, kvb, qw, kw, *([b.arr(flags)] if name == "gate_vl" else []), t)
        b.keep(name, g)
    # Engram requests and history: three epochs of row 0
    origins = np.zeros((4, 5), np.int64)
    origins[:, 0] = origins[:, 1] = np.arange(4) * 8192
    org, arena = b.arr(origins.reshape(-1).view(np.int32)), b.arr(np.zeros(4 * 2048, np.int32))
    tmap, ipad, ho, one = b.arr(tm), b.idx(pad), b.idx(HISTOFF), b.idx(4)
    for e, (lo, hi) in enumerate(cuts):
        meta, toks = b.arr(records([(hi - lo, lo, 0), (len(others[e]), 0, 1 + e)], size)), b.arr(packet(lo, hi, others[e]))
        reqs = [b.arr(np.full(64 + size * EN.NREC * 64, 1, np.int8)) for _ in range(2)]
        b.launch("ds4_engram_req", size, b.arr(np.zeros(64, np.int8)), meta, org, arena, toks, *reqs, tmap, t, ipad, ho)
        b.launch("ds4_engram_hist", 4, meta, toks, tmap, org, arena, one, t, ipad, ho)
        for li in range(2):
            b.keep(f"req{e}_{li}", reqs[li])
    # tail: 300 rows deferred (an image over the last 128's start, another inside), then 40 rows that end the prompt, beside a span of its own tail
    n, slot = 448, (TL.STASHOFF + TL.STASH_BYTES + 65535) // 65536 * 65536
    kinds = np.zeros(340, bool)
    kinds[150:200] = kinds[250:290] = kinds[310:320] = True
    torg = np.zeros((2, 5), np.int64)
    torg[:, 1] = np.arange(2) * slot
    torgb, tarena = b.arr(torg.reshape(-1).view(np.int32)), b.arr(np.zeros(2 * slot, np.int8))
    nb, two, on = b.idx(n), b.idx(2), b.idx(1)
    beside = rng.random(140) < 0.5
    for e, (ks, pos, ends) in enumerate(((kinds[:300], 1000, 0), (kinds[300:], 1300, 1))):
        ids = np.where(np.concatenate([ks, beside]), -33, 5).astype(np.int32)
        ids = np.concatenate([ids, np.full(n - len(ids), -1, np.int32)])
        m = records([(len(ks), pos, 0), (140, 0, 1)], n)
        m[4 + 6], m[13 + 6] = ends, 1
        meta, tmeta, mp, cnt, fl, toks = b.arr(m), b.arr(np.zeros_like(m)), b.arr(np.zeros(n, np.int32)), b.arr(np.zeros(4, np.int32)), b.arr(np.full(n, 9, np.int32)), b.arr(ids)
        b.launch("ds4_tail_plan", None, meta, tmeta, mp, cnt, two, nb, torgb, tarena, on)
        b.launch("ds4_tail_kinds_stash", 2, tmeta, meta, toks, two, nb, torgb, tarena)
        b.launch("ds4_tail_kinds", 256, mp, meta, toks, fl, nb, torgb, tarena)
        b.keep(f"kinds{e}", fl)
        b.keep(f"cnt{e}", cnt)
    # copy drafting's history
    dorg = np.zeros(10, np.int64)
    dorg[4], dorg[9] = 80, 80
    hist = b.arr(np.zeros(4096, np.int32))
    blocks = b.idx(4)
    b.launch("ds4_dsp_hist", size, b.arr(records(spans0, size)), b.arr(infos([spans0[0]], size)), tokens0,
             b.arr(np.concatenate([dorg.view(np.int32), np.arange(4, dtype=np.int32)])), hist, t, blocks)
    b.keep("hist", hist)
    out = b.run(A.TGT + A.KV_OFFSET + K.router_select_w() + EN.library(vl=True) + G.library() + TL.library() + C.offsets() + C.hist(IMAGE))

    lo, hi = cuts[0]
    want = torch.cat([table[words[lo:hi]], table[others[0]]]).float().numpy()
    want[:hi - lo][image[lo:hi]] = torch.from_numpy(features[lo:hi][image[lo:hi]]).bfloat16().float().numpy()
    got = out["embed"].reshape(size, 4, K.H)
    checks["embedding"] = all(np.array_equal(got[:len(want), s], want) for s in range(4)) and np.isfinite(got).all()
    ib, sab = torch.from_numpy(flags < 0), torch.from_numpy(np.abs(scores))
    top = (sab + torch.where(ib[:, None], torch.from_numpy(bias_vl), torch.from_numpy(bias))).topk(6, -1)[1].numpy()
    pick = lambda k: np.where(ib.numpy()[:, None], out[k + "_image"].reshape(size, 6), out[k + "_text"].reshape(size, 6))
    live = pick("ridx") >= 0   # ds4_router_select_w drops the experts past the model's top-p share
    checks["router experts"] = np.array_equal(out["ridx_vl"].reshape(size, 6)[live], top[live]) and not np.array_equal(out["ridx_text"], out["ridx_image"])
    checks["router weights"] = np.array_equal(out["ridx_vl"].reshape(size, 6), pick("ridx")) and np.array_equal(out["rwts_vl"].reshape(size, 6), pick("rwts"))
    gv, gt = out["gate_vl"].reshape(x0.shape), out["gate"].reshape(x0.shape)
    checks["Engram gate"] = np.array_equal(gv[flags < 0], x0[flags < 0]) and np.array_equal(gv[flags >= 0], gt[flags >= 0]) and not np.array_equal(gt[0], x0[0])
    official.build_compressed_token_map = lambda tokenizer: (tm.tolist(), conf.engram_compressed_vocab_size)
    conf.max_batch_size, conf.max_seq_len = 1, 64
    state = official.NgramHashState(conf, official.EngramLayout.from_args(conf), None)
    ids = torch.from_numpy(np.where(image, IMAGE, words))[None]
    hashes = state(ids, 0, torch.from_numpy(~image)[None])[0].numpy()
    ok, rows = True, 0
    for e, (lo, hi) in enumerate(cuts):
        for li in range(2):
            rec = out[f"req{e}_{li}"].view(np.int64)[8:].reshape(size, EN.NREC, 8)
            for i in range(size):
                if i >= hi - lo + len(others[e]) or (i < hi - lo and image[lo + i]):
                    ok &= not rec[i, :, 2].any()
                elif i < hi - lo:
                    rows += 1
                    ok &= np.array_equal(rec[i, ::2, 0] & (1 << 48) - 1, hashes[lo + i, li] * 256) and np.array_equal(rec[i, 1::2, 0] & (1 << 48) - 1, hashes[lo + i, li] * 8)
                    ok &= (rec[i, ::2, 2] == 256).all() and (rec[i, 1::2, 2] == 8).all()
    plain = state(ids, 0, None)[0].numpy()
    checks[f"Engram requests ({rows} rows x 48 reads)"] = ok and not np.array_equal(plain[9:12], hashes[9:12])
    tails = [beside[12:], np.concatenate([kinds[212:340], beside[12:]])]
    checks["tail kinds"] = all(out[f"cnt{e}"][0] == len(w) and np.array_equal(out[f"kinds{e}"][:len(w)] < 0, w) for e, w in enumerate(tails))
    checks["copy history"] = np.array_equal(out["hist"][:cuts[0][1]], np.where(image, IMAGE, words)[:cuts[0][1]])
    for k, v in checks.items():
        print("OK  " if v else "FAIL", k)
    sys.exit(not all(checks.values()))


def host(package):
    sys.path.insert(0, str(ROOT / "kit"))
    import re
    import ds4_engram as DE
    text = (Path(package) / "program/control.loom").read_text()
    funcs = {m[1]: m[0] for m in re.finditer(r"^func\.def (?:public )?@(\w+)\(.*?^}\n", text, re.S | re.M)}
    need, todo = {}, ["encode_epoch"]
    while todo:
        n = todo.pop()
        if n not in need:
            need[n] = funcs[n]
            todo += re.findall(r"func\.call @(\w+)\(", funcs[n])
    words = (DE.DRAFT_HEADER + 4 * 32) // 4
    state = np.zeros(words, np.int32)
    state[88 // 4:][:10] = np.array([64, 8, 4096, 4096, 0], np.int64).view(np.int32)
    rec = lambda length, pos, row, begin, known, flags, credit, owner=0: [length, pos, 2 * pos, row, begin, known, flags, credit, owner]
    media = lambda span, first, n, at: [[span, first + k, at + 20480 * k, 20480, 0, 8, k] for k in range(n)]
    ids = list(range(500, 700))
    hint = [rec(64, 100, 0, 11, 64, 0, 0)]
    cases = {   # plans (first, next), media of the first epoch and the next, ids wanted, hint wanted
        "drafting span beside an image": ([rec(4, 50, 1, 0, 1, 1, 4), rec(10, 90, 0, 1, 10, 0, 0)], hint, media(1, 3, 5, 4096), media(2, 0, 2, 4096 + 5 * 20480),
                                          [500, 0, 0, 0, 501, 502, 503] + [-(4096 + 20480 * k) // 16 for k in range(5)] + [509, 510], 0),
        "image in the continuation": ([rec(11, 90, 0, 0, 11, 0, 0)], hint, [], media(1, 7, 2, 4096), ids[:11], 0),
        "text": ([rec(11, 90, 0, 0, 11, 0, 0)], hint, [], [], ids[:11], 64),
    }
    store = lambda buf, vals: "".join(f"  %{buf}c{i} = scalar.constant {int(v)} : i32\n  view.store %{buf}c{i}, %{buf}v[{i}] : i32, view<{len(vals)}xi32>\n" for i, v in enumerate(vals))
    body, tests = "", ""
    for c, (name, (first, after, m0, m1, want, hinted)) in enumerate(cases.items()):
        plan, entries = sum(first + after, []), sum(m0 + m1, []) or [0]
        known = sum(r[5] for r in first + after)
        bufs = {"st": state, "pl": plan, "in": ids, "me": entries, "md": np.zeros(4 + 9 * 8 + 5 * 8, np.int32), "tk": np.zeros(1024, np.int32)}
        body = "".join(f"  %{b}n = index.constant {4 * len(v)} : index\n  %{b}b = index.scale %{b}n, %unit : index, offset -> offset\n  %{b} = buffer.alloca<private> align(8) %{b}b : buffer\n  %{b}v = buffer.view %{b}[%o0] : buffer -> view<{len(v)}xi32>\n"
                       + (store(b, v) if b not in ("md", "tk") else f"  buffer.fill %i0, %{b}[%o0], %{b}b : i32\n") for b, v in bufs.items())
        num = {"fc": len(first), "nc": len(after), "ic": known, "m0": len(m0), "m1": len(m1), "c0": 64, "c1": 64, "eos": 1}
        outs = [f"tk{i}" for i in range(len(want))] + ["bytes", "flag", "hinted"]
        tests += f"""func.def @case{c}(%one: i32) -> ({", ".join(["i32"] * len(outs))}) {{
  %o0 = index.constant 0 : offset
  %i0 = scalar.constant 0 : i32
  %one_b = scalar.assume %one [range(%one, 1, 65536)] : i32
  %one64 = scalar.extui %one_b : i32 to i64
  %unit = index.cast %one64 : i64 to offset
{body}{"".join(f"  %{k} = scalar.constant {v} : i32{chr(10)}" for k, v in num.items())}  %n, %s, %b, %l = func.call @encode_epoch(%st, %pl, %in, %me, %fc, %nc, %ic, %m0, %m1, %c0, %c1, %eos, %md, %tk) : (buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, buffer, buffer) -> (i32, buffer, i64, i64)
{"".join(f"  %tk{i} = view.load %tkv[{i}] : view<1024xi32> -> i32{chr(10)}" for i in range(len(want)))}  %hinted = view.load %stv[{DE.AHEAD_AT // 4 + 5}] : view<{words}xi32> -> i32
  %flag = view.load %mdv[2] : view<{len(bufs["md"])}xi32> -> i32
  %b_b = scalar.assume %b [range(%b, 0, {4 * words})] : i64
  %b_o = index.cast %b_b : i64 to offset
  %tr = buffer.view %s[%b_o] : buffer -> view<2x5xi64>
  %size64 = view.load %tr[1, 4] : view<2x5xi64> -> i64
  %bytes = scalar.trunci %size64 : i64 to i32
  func.return {", ".join("%" + o for o in outs)} : {", ".join(["i32"] * len(outs))}
}}
check.case public @epoch_{c} {{
  %one = check.literal value(1) : i32
  {", ".join("%" + o for o in outs)} = func.call @case{c}(%one) : (i32) -> ({", ".join(["i32"] * len(outs))})
""" + "".join(f"  %w{i} = check.literal value({v}) : i32\n  check.expect.equal actual(%{o}) expected(%w{i}) : i32\n" for i, (o, v) in enumerate(zip(outs, [*want, 4 * len(want), 0, hinted]))) + "  check.return\n}\n"
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "host.loom").write_text("".join(need.values()) + tests)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "host.loom")], capture_output=True, text=True, cwd=WORK)
    try:
        samples = json.loads(r.stdout)["samples"]
    except ValueError:
        sys.exit("\n".join(ln for ln in (r.stdout + r.stderr).splitlines() if not ln.startswith('{"format'))[:4000])
    assert all(x["expectations"]["expectation_count"] or not x["passed"] for x in samples), "no expectation was checked"
    for name, x in zip(cases, samples, strict=True):
        print("OK  " if x["passed"] else "FAIL", "epoch:", name, "" if x["passed"] else json.dumps(x)[:1500])
    sys.exit(not all(x["passed"] for x in samples))


def layer(package, L, T=640):
    import test_layer
    some = np.random.default_rng(3).random(T) < 0.4
    runs = [test_layer.replay(f"vl{k}", Path(package).resolve(), L, T, images=v) for k, v in enumerate((np.zeros(T, bool), np.ones(T, bool), some))]
    first = T - test_layer.DEAD - 128 if L >= 20 else 0   # the decoder layers see the packed tail
    n = len(runs[0]["ridx"]) if L != 20 else 128
    kind, ok = some[first:first + n, None], True
    for c in ("ridx", "rwts", "y"):
        text, image, mixed = (r[c][:n] for r in runs)
        same = np.array_equal(mixed, np.where(kind, image, text))
        ok &= same and not np.array_equal(text, image)
        print("OK  " if same else "FAIL", f"layer {L} {c}: {kind.sum()} image rows of {n}; {(text != image).any(1).mean():.2f} of the rows depend on the kind")
    sys.exit(not ok)


if __name__ == "__main__":
    what = sys.argv[1:2]
    host(sys.argv[2]) if what == ["host"] else layer(sys.argv[2], int(sys.argv[3])) if what == ["layer"] else main()
