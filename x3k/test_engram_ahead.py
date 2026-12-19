"""Engram read ahead (kit/ds4_engram.py, DS4_ENGRAM_AHEAD) tested alone, on small plans.

  host PKG_OFF PKG_ON     the host programs: with a continuation plan, the epoch that the package built with read ahead encodes and publishes equals the one
                          that the package without it encodes and publishes for the first plan alone; the hint block and its transfer record
  kernel                  GPU: the ds4_engram_ahead records (file rows vs ds4/engram_hash.py, sink slots disjoint and in range)
  replay TEXT PKG [CHUNK]  no model, no GPU: the rows of the second CHUNK tokens of a text file, read with the sizes and offsets of the programs (buffered,
                          64 threads): cold, then after the 8-byte reads. Drops those pages from the page cache first
"""
import ctypes
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kit"), str(HERE.parent / "ds4")]
import gen_engram as G  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/engram_ahead"
MAXIMUM, ROWS = 512, 4


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def closure(text, roots, prefix, lengths):
    """The functions of a control program that `roots` reach, every symbol renamed with `prefix`; loom-test compiles them for the GPU, which has
    no buffer.length: `lengths` gives the sizes."""
    text = re.sub(r"buffer\.length %(\w+)", lambda m: f"index.constant {lengths.get(m[1], 0)} : offset", text)
    bodies = {m[1]: m[0] for m in re.finditer(r"func\.def (?:public |inline )*@(\w+)\(.*?\n}\n", text, re.S)}
    todo, seen = list(roots), {}
    while todo:
        name = todo.pop()
        if name not in seen:
            seen[name] = bodies[name]
            todo += [n for n in re.findall(r"@(\w+)", bodies[name]) if n in bodies]
    return re.sub(r"func\.def public", "func.def", re.sub(r"@(\w+)", lambda m: "@" + prefix + m[1], "\n".join(seen.values())))


def plans():
    """(first spans, next spans): (tokens, position, row, known inputs, flags, credit, first index)."""
    return [
        ([(512, 0, 0, 512, 0, 0)], [(300, 0, 0, 300, 1, 0, 0)]),
        ([(512, 512, 2, 512, 0, 0)], [(512, 512, 2, 512, 0, 0, 0)]),
        ([(8, 900, 1, 1, 3, 16), (400, 70, 3, 400, 0, 0)], [(8, 900, 1, 0, 3, 16, 0), (200, 70, 3, 200, 1, 0, 1)]),
        ([(8, 900, 1, 1, 3, 11), (8, 40, 0, 1, 3, 5)], [(8, 900, 1, 0, 3, 11, 0), (8, 40, 0, 0, 3, 5, 1)]),
        ([(8, 900, 1, 1, 3, 4)], []),
        ([(200, 64, 0, 200, 0, 0), (200, 128, 1, 200, 0, 0), (40, 4096, 2, 40, 1, 0)], [(100, 64, 0, 100, 1, 0, 0), (150, 128, 1, 150, 1, 0, 1)]),
        ([(512, 0, 0, 512, 0, 0)], [(20, 0, 0, 20, 1, 0, 0)]),
    ]


def host():
    import ds4_engram as E
    off, on = ((Path(p) / "program/control.loom").read_text() for p in sys.argv[2:4])
    header = 2048 + 4 * E.DRAFT_SLOTS
    roots = ("encode_epoch", "publish_epoch_pc")
    d = WORK / "host"
    d.mkdir(parents=True, exist_ok=True)
    size_off, size_on = 5760 + 32 * ROWS, E.DRAFT_HEADER + 32 * ROWS
    same = dict(plan=2 * ROWS * 36, progress=84 * ROWS, proposal_counts=4 * ROWS)
    src = (G.TGT + closure(off, roots, "off_", dict(same, control_state=size_off, tokens=4 * MAXIMUM))
           + closure(on, roots, "on_", dict(same, control_state=size_on, tokens=8 * MAXIMUM + E.AHEAD_META)))
    cases, rng = "", np.random.default_rng(3)
    for e, (first, nxt) in enumerate(plans()):
        ids = rng.integers(1, 129000, 2 * MAXIMUM).astype(np.int32)
        records, at, inputs = [], 0, np.zeros(2 * MAXIMUM, np.int32)
        for i, s in enumerate(first + nxt):
            n, pos, row, known, flags, credit = s[:6]
            records.append([n, pos, 7 * pos, row, at, known, flags, credit, s[6] if len(s) > 6 else i])
            inputs[at:at + known] = ids[at:at + known]
            at += known
        known = sum(s[3] for s in first)
        both = np.zeros((2 * ROWS, 9), np.int32)
        both[:len(records)] = records
        alone = np.zeros_like(both)
        alone[:len(first)] = records[:len(first)]
        alone[:, 7] = np.minimum(alone[:, 7], 8)
        state = np.zeros(size_on // 4, np.int32)
        state[22:24].view(np.int64)[0] = MAXIMUM
        state[E.SHAPES_AT // 4:][:3] = [1, MAXIMUM, ROWS]
        sampling = rng.random((ROWS, 8)).astype(np.float32)
        state_off = np.concatenate([state[:5760 // 4], sampling.reshape(-1).view(np.int32)])
        state[E.DRAFT_HEADER // 4:] = sampling.reshape(-1).view(np.int32)
        results = rng.integers(1, 8, (len(first), 10)).astype(np.int32)
        ordinary = rng.integers(1, 1000, len(first)).astype(np.int32)
        hint_ids = [(r, inputs[r[4]:r[4] + r[5]]) for r in records[len(first):] if r[5]]
        total = sum(len(x) for _, x in hint_ids)
        block = np.zeros(E.AHEAD_META // 4 + MAXIMUM, np.int32)
        if nxt:
            block[0], cursor = len(hint_ids), 0
            for h, (r, x) in enumerate(hint_ids):
                block[4 + 9 * h:][:5] = [len(x), r[1] + records[r[8]][0], 0, r[3], cursor]
                block[E.AHEAD_META // 4 + cursor:][:len(x)] = x
                cursor += len(x)
        hinted = total if total >= E.AHEAD_MIN else 0
        want = np.array([hinted, max([r[7] for r in alone[:len(first)]], default=0) != 0] + ([1, 0, MAXIMUM * 4, 0, 1, 0, MAXIMUM * 4, 0, E.AHEAD_META + 4 * hinted, 0] if hinted else [0] * 10), np.int32)
        data = dict(so=state_off, sn=state, po=alone, pn=both, inp=inputs, res=results, ord=ordinary, blk=block, want=want, t=np.zeros(2 * MAXIMUM + E.AHEAD_META // 4, np.int32))
        data = {f"{k}{e}": np.ascontiguousarray(v).reshape(-1) for k, v in data.items()}
        meta, tok, prog = 16 + 56 * ROWS, MAXIMUM, 21 * ROWS
        outs = meta // 4 + tok + prog + ROWS + 20 + header // 4 + len(block) + len(want)
        nf, nn, ver = len(first), len(nxt), int(bool(alone[:, 7].any()))

        def run(side, plan, st, next_count, count, verified):
            c = ["%z = scalar.constant 0 : i32 %o0 = index.constant 0 : offset"]
            c += [f"%{n} = scalar.constant {v} : i32" for n, v in (("fc", nf), ("nc", next_count), ("ic", count), ("cap", MAXIMUM), ("eos", 1), ("vf", verified))]
            for n, b in (("m", meta), ("pg", 4 * prog), ("cnt", 4 * ROWS)):
                c += [f"%{n}b = index.constant {b} : offset %{n} = buffer.alloca<private> align(8) %{n}b : buffer", f"buffer.fill %z, %{n}[%o0], %{n}b : i32"]
            sig = "(buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, buffer, buffer) -> (i32, buffer, i64, i64)"
            c += [f"%n, %s, %begin, %length = func.call @{side}_encode_epoch(%{st}, %{plan}, %inp, %inp, %fc, %nc, %ic, %z, %z, %cap, %cap, %eos, %m, %t) : {sig}",
                  f"func.call @{side}_publish_epoch_pc(%{st}, %{plan}, %inp, %fc, %z, %z, %vf, %z, %inp, %ord, %res, %res, %pg, %cnt) : (buffer, buffer, buffer, i32, i32, i32, i32, i32, buffer, buffer, buffer, buffer, buffer, buffer)"]
            pos = 0

            def put(buf, start, nbytes):
                nonlocal pos
                k = f"k{pos}"
                c.append(f"%{k}a = index.constant {start} : offset %{k}b = index.constant {pos} : offset %{k}n = index.constant {nbytes} : offset")
                c.append(f"buffer.copy %{buf}[%{k}a], %out[%{k}b], %{k}n")
                pos += nbytes
            put("m", 0, meta), put("t", 0, 4 * tok), put("pg", 0, 4 * prog), put("cnt", 0, 4 * ROWS)
            c.append(f"%hv = buffer.view %out[%o0] : buffer -> view<{outs}xi32>")
            c.append("%tbo = index.cast %begin : i64 to offset %eighty = index.constant 80 : offset %at80 = index.constant " + str(pos) + " : offset buffer.copy %s[%tbo], %out[%at80], %eighty")
            pos += 80
            put(st, 0, header)
            if side == "off":
                put("blk", 0, 4 * len(block)), put("want", 0, 4 * len(want))
            else:
                put("t", 4 * MAXIMUM, 4 * len(block) if nxt else 0)
                pos += 0 if nxt else 4 * len(block)
                put(st, E.AHEAD_AT + 20, 4), put(st, E.AHEAD_AT + 16, 4)
                c.append(f"%sv = buffer.view %out[%k{pos - 4}b] : buffer -> view<1xi32> %v0 = view.load %sv[0] : view<1xi32> -> i32 %v1 = scalar.cmpi ne, %v0, %z : i32 %v2 = scalar.extui %v1 : i1 to i32 view.store %v2, %sv[0] : i32, view<1xi32>")
                put(st, E.AHEAD_PLAN + 80, 40)
            return "".join("  " + x + "\n" for x in c)
        names = ", ".join(f"%{k}: buffer" for k in ("out", "so", "sn", "po", "pn", "inp", "res", "ord", "blk", "want", "t"))
        src += (f"func.def @ref{e}({names}) {{\n" + run("off", "po", "so", 0, known, ver) + "  func.return\n}\n"
                f"func.def @got{e}({names}) {{\n" + run("on", "pn", "sn", nn, at, int(ver or bool(nxt))) + "  func.return\n}\n")
        for k, v in data.items():
            np.save(d / f"{k}.npy", v.view(np.int32))
        types = [f"tensor<{outs}xi32>"] + [f"tensor<{v.size}xi32>" for v in data.values()]
        reads = "".join(f'    %{k} = check.file.read.npy path("{k}.npy") : tensor<{v.size}xi32>\n' for k, v in data.items())
        cases += f"""check.scenario public @case{e} {{
  check.requires<hal.amdgpu.target> {{target = "gfx11-generic"}}
  check.trial[1](%trial: index, %entropy: check.entropy) {{
    %out = check.generate.fill value(0) : tensor<{outs}xi32>
{reads}    check.compare<@ref{e}, @got{e}>(%out, {", ".join("%" + k for k in data)}) : ({", ".join(types)}) -> () {{
      check.expect.bitwise actual(%out) expected(%out) : tensor<{outs}xi32>
    }}
  }}
  check.return
}}
"""
    (d / "host.loom").write_text(src + cases)
    r = subprocess.run([str(LOOM / "loom-test"), str(d / "host.loom"), "--device=amdgpu"], capture_output=True, text=True, cwd=d)
    print("host", f"PASS ({len(plans())} plans)" if not r.returncode else r.stdout[-3000:] + r.stderr[-5000:])
    return r.returncode


def hasher():
    import json

    import engram_hash as eh
    ref = HERE.parent / "ref"
    return eh.NgramHasher(json.loads((ref / "ds-inference/config.json").read_text()), ref / "tokenizer.json")


def kernel():
    t, histoff, meta_bytes, rng = 64, 4096, 1024, np.random.default_rng(1)
    tmap, pad = G.tmap(HERE.parent / "ref/tokenizer.json")
    texts = [(0, 100, rng.integers(0, 129000, 130).astype(np.int32)), (2, 7, rng.integers(0, 129000, 27).astype(np.int32))]
    meta, tokens, at = np.zeros(meta_bytes // 4, np.int32), np.zeros(2 * t + meta_bytes // 4, np.int32), 0
    meta[0] = len(texts)
    slot = histoff + 64
    arena, origins = np.zeros(4 * slot // 4, np.int32), np.zeros((4, 5), np.int64)
    for i, (row, start, ids) in enumerate(texts):
        n = len(ids) - start
        meta[4 + 9 * i:][:5] = [n, start, 0, row, at]
        tokens[t + meta_bytes // 4 + at:][:n] = ids[start:]
        origins[row, :2] = row * slot
        arena[(row * slot + histoff) // 4:][:4] = [tmap[ids[start - 1]], tmap[ids[start - 2]], tmap[ids[start - 3]], 1]
        at += n
    tokens[t:t + meta_bytes // 4] = meta
    d = WORK / "kernel"
    (d / "out").mkdir(parents=True, exist_ok=True)
    data = dict(tokens=tokens.view(np.int8), arena=arena, origins=origins.reshape(-1).view(np.int32), tmap=tmap)
    ty = {k: _t([v.size], "i8" if v.dtype == np.int8 else "i32") for k, v in data.items()}
    for k, v in data.items():
        np.save(d / f"{k}.npy", v)
    req, m, ids_t = _t([64 + t * G.NREC * 64], "i8"), _t([meta_bytes], "i8"), _t([4 * t], "i8")
    (d / "ahead.loom").write_text(G.TGT + G.req(ahead=True) + "check.case public @ahead {\n" + "".join(f'  %{k} = check.file.read.npy path("{k}.npy") : {ty[k]}\n' for k in data) + f"""  %t = check.literal value({t}) : index %ipad = check.literal value({pad}) : index %ho = check.literal value({histoff}) : index
  %req0 = check.generate.fill value(-1) : {req}
  %req1 = check.generate.fill value(-1) : {req}
  %meta = check.tensor.view %tokens offset({4 * t}) : {ty["tokens"]} -> {m}
  %ids = check.tensor.view %tokens offset({4 * t + meta_bytes}) : {ty["tokens"]} -> {ids_t}
  kernel.launch @ds4_engram_ahead[%t](%meta, %origins, %arena, %ids, %req0, %req1, %tmap, %t, %ipad, %ho) : [index]({m}, {ty["origins"]}, {ty["arena"]}, {ids_t}, {req}, {req}, {ty["tmap"]}, index, index, index)
  check.file.write.npy value(%req0) path("req0.npy") mode(always) : {req}
  check.file.write.npy value(%req1) path("req1.npy") mode(always) : {req}
  check.return
}}
""")
    r = subprocess.run([str(LOOM / "loom-test"), str(d / "ahead.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"], capture_output=True, text=True, cwd=d)
    if r.returncode:
        sys.exit(r.stdout[-2000:] + r.stderr[-4000:])
    roots = np.stack([np.load(d / f"out/req{li}.npy").view(np.int64) for li in range(2)])
    rec = roots[:, 8:].reshape(2, t, G.NREC // 2, 2, 8)
    h = hasher()
    rows = np.concatenate([h(ids)[start:] for _, start, ids in texts]).transpose(1, 0, 2)
    live, file, bind = rec[:, :at], rec[:, :at, :, :, 0] & (1 << 48) - 1, rec[:, :at, :, :, 0] >> 48
    ok = {"count": (roots[:, 0] == t * G.NREC).all(), "rows": (file[..., 0] == rows * 256).all() and (file[..., 1] == rows * 8).all(),
          "files": (bind == np.arange(4).reshape(2, 1, 1, 2)).all(), "length": (live[..., 2] == 8).all(), "idle": (rec[:, at:, :, :, 2] == 0).all(),
          "sink": np.array_equal(np.sort(live[..., 1].reshape(-1)), np.arange(at * G.AHEAD_ROW // 8) * 8)}
    print("kernel", "PASS" if all(ok.values()) else ok)
    return not all(ok.values())


READER = """
#include <pthread.h>
#include <stdint.h>
#include <unistd.h>
static const int32_t *fds; static const int64_t *offs; static const int32_t *lens; static int64_t count; static int64_t next_at, failed;
static void *work(void *unused) {
  char into[4096];
  for (int64_t i; (i = __atomic_fetch_add(&next_at, 64, __ATOMIC_RELAXED)) < count;)
    for (int64_t k = i; k < i + 64 && k < count; ++k)
      if (pread(fds[k], into, lens[k], offs[k]) != lens[k]) __atomic_fetch_add(&failed, 1, __ATOMIC_RELAXED);
  return 0;
}
int64_t read_all(const int32_t *f, const int64_t *o, const int32_t *l, int64_t n, int threads) {
  pthread_t ids[256]; fds = f; offs = o; lens = l; count = n; next_at = failed = 0;
  for (int i = 0; i < threads; ++i) pthread_create(&ids[i], 0, work, 0);
  for (int i = 0; i < threads; ++i) pthread_join(ids[i], 0);
  return failed;
}
"""


def replay():
    import json

    from tokenizers import Tokenizer
    chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 4096
    ids = np.array(Tokenizer.from_file(str(HERE.parent / "ref/tokenizer.json")).encode(Path(sys.argv[2]).read_text()).ids, np.int32)[:2 * chunk]
    rows = hasher()(ids)[chunk:]
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "reader.c").write_text(READER)
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-pthread", "-o", str(WORK / "reader.so"), str(WORK / "reader.c")], check=True)
    lib = ctypes.CDLL(str(WORK / "reader.so"))
    lib.read_all.restype = ctypes.c_int64
    real, ahead, fds = [], [], []
    for li, layer in enumerate((1, 14)):
        fd = os.open(Path(sys.argv[3]) / f"parameter/ds4-engram-{layer}.safetensors", os.O_RDONLY)
        fds.append(fd)
        size = int.from_bytes(os.pread(fd, 8, 0), "little")
        head = json.loads(os.pread(fd, size, 8))
        for key, width in (("weight", 256), ("scale", 8)):
            base = 8 + size + head[f"layers.{layer}.engram.embed.{key}"]["data_offsets"][0]
            at = base + rows[:, li].reshape(-1).astype(np.int64) * width
            real.append((fd, at, width))
            ahead.append((fd, at + (min(252 - base % 256, 248) if width == 256 else 0), 8))
    pages = sum(len(np.unique(np.concatenate([at // 4096, (at + w - 1) // 4096]))) for _, at, w in real)

    def drop():
        for fd, at, w in real:
            for p in np.unique(np.concatenate([at // 4096, (at + w - 1) // 4096])):
                os.posix_fadvise(fd, int(p) * 4096, 4096, os.POSIX_FADV_DONTNEED)

    def read(plan):
        f = np.concatenate([np.full(len(at), fd, np.int32) for fd, at, _ in plan])
        o = np.concatenate([at for _, at, _ in plan])
        n = np.concatenate([np.full(len(at), w, np.int32) for _, at, w in plan])
        disk = lambda: int(re.search(r"^read_bytes: (\d+)", Path("/proc/self/io").read_text(), re.M)[1])
        before, start = disk(), time.perf_counter()
        if lib.read_all(f.ctypes.data_as(ctypes.c_void_p), o.ctypes.data_as(ctypes.c_void_p), n.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(len(o)), 64):
            sys.exit("replay: short reads")
        return f"{(time.perf_counter() - start) * 1e3:6.0f} ms, {(disk() - before) / 1e6:7.1f} MB from disk"
    print(f"{len(ids) - chunk} tokens, {sum(len(at) for _, at, _ in real)} reads, {pages} pages")
    for turn in range(3):
        drop()
        cold = read(real)
        drop()
        print(f"cold {cold} | 8-byte reads {read(ahead)} | rows after them {read(real)}")


if __name__ == "__main__":
    sys.exit({"host": host, "kernel": kernel, "replay": replay}[sys.argv[1]]())
