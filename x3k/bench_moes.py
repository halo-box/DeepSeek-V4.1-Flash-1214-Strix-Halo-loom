"""Time the small-epoch routed MoE (2 <= t < 64) on a real layer, per-pair (gen_moert) against grouped (gen_moes) kernels.
Routing: T consecutive rows of ROUTE (npy i32 [layers][tokens][KU], default synthetic top-6 with 5 live slots), row block LROW.
Only the routed experts are packed. usage: bench_moes.py LAYER T CASE...   CASE: pair:gu pair:dn pair:all grp:gu ... grp:all"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_exl3  # noqa: E402
import gen_moert as mr  # noqa: E402
import gen_moes as ms  # noqa: E402
import pack  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_bench/moes"
DT = {"int32": "i32", "float32": "f32", "float16": "f16"}


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def routing(layer, T):
    f = os.environ.get("ROUTE")
    if f:
        a = np.load(f)
        s = int(os.environ.get("LROW", "3"))
        return a[min(layer - 1, a.shape[0] - 1), s:s + T].astype(np.int32)
    rng = np.random.default_rng(5)
    idx = np.stack([rng.choice(mr.E, mr.KU, replace=False) for _ in range(T)]).astype(np.int32)
    idx[:, 5] = -1
    return idx


def pack_routed(layer, idx):
    """pack.pack_layer restricted to the routed experts (the other table rows alias the first one)."""
    live = sorted(set(idx[idx >= 0].tolist())) or [0]
    rd = pack.Reader()
    words, table = [], np.zeros((mr.E + 1, 8), np.int32)
    out = {k: np.ones((mr.E + 1, *s), np.float16) for k, s in (("suh13", (2, mr.H)), ("svh13", (2, mr.I)), ("suh2", (mr.I,)), ("svh2", (mr.H,)))}
    off = 0
    for e in live:
        b = f"layers.{layer}.ffn.experts.{e}"
        for j, w in enumerate(("w1", "w3", "w2")):
            tr = np.ascontiguousarray(rd.get(f"{b}.{w}.trellis"))
            table[e, 2 * j], table[e, 2 * j + 1] = off, tr.shape[2] // 8
            words.append(tr.view(np.int32).reshape(-1))
            off += words[-1].size
        out["suh13"][e] = np.stack([rd.get(f"{b}.w1.suh"), rd.get(f"{b}.w3.suh")])
        out["svh13"][e] = np.stack([rd.get(f"{b}.w1.svh"), rd.get(f"{b}.w3.svh")])
        out["suh2"][e], out["svh2"][e] = rd.get(f"{b}.w2.suh"), rd.get(f"{b}.w2.svh")
    return dict(blob=np.concatenate(words), table=table, **out)


PAIR = {
    "rot": ("x3mr_rot13_ns", "x idx suh13 xr"), "gu": ("x3mr_gmv64_gu_s4", "xr idx blob table p1"),
    "act": ("x3mr_act_ns_s4", "p1 idx wts svh13 suh2 xr2"), "dn": ("x3mr_gmv64_dn_s2", "xr2 idx blob table p2"),
    "out": ("x3mr_out_ns_s2", "p2 idx svh2 y")}


def group_ref(idx):
    """x3ms_group in numpy: items, their count."""
    members = {}
    for p, e in enumerate(idx.reshape(-1).tolist()):
        if e >= 0:
            members.setdefault(e, []).append(p // mr.KU * mr.S1 + p % mr.KU)
    top = ms.ROWS[-1]
    runs = sorted((m[i], e, m[i:i + top]) for e, m in members.items() for i in range(0, len(m), top))
    items = np.full((idx.size, ms.STRIDE), -1, np.int32)
    for i, (_, e, m) in enumerate(runs):
        items[i, :2 + len(m)] = [e, len(m)] + m
    return items, len(runs)


GROUPED = {
    "rot": ("x3mr_rot13_ns_q", PAIR["rot"][1]), "group": ("x3ms_group", "idx items"), "gu": ("x3ms_gmv_gu_s4", "xr items blob table p1"),
    "act": ("x3mr_act_ns_q_s4", PAIR["act"][1]), "dn": ("x3ms_gmv_dn_s2", "xr2 items blob table p2"), "out": PAIR["out"]}


def launch(kernel, args, Ty):
    a = args.split()
    return f"  kernel.launch @{kernel}[%t]({', '.join('%' + x for x in a)}, %t) : [index]({', '.join(Ty[x] for x in a)}, index)"


def ablate(lib, abl):
    """Timing-only variants: nodec (no hash multiply, no byte sums), noload (no trellis reads), nox (no x reads), nosx (no sum of x)."""
    if "nodec" in abl:
        lib = re.sub(r"vector\.muli (%sv(?:__\d+)?), %vmul", r"vector.addi \1, %vmul", lib)
        lib = re.sub(r"low\.invoke pure @x3_hash64\((%st\d(?:__\d+)?)\) : \(i32\) -> \(i32\)", r"scalar.addi \1, %i5 : i32", lib)
        lib = re.sub(r"vector\.dot4i<u8u8> (%hb(?:__\d+)?), %ones8, %v6400 : .*", r"vector.bitcast \1 : vector<32xi8> to vector<8xi32>", lib)
    if "noload" in abl:
        lib = re.sub(r"(%w[012](?:__\d+)?) = view\.load %bw(?:__\d+)?\[(%aw[012](?:__\d+)?)\] : view<\[%nbw\]xi32> -> i32", r"\1 = index.cast \2 : index to i32", lib)
    if "nox" in abl:
        lib = re.sub(r"(%x[abh]\d(?:__\d+)?) = vector\.load %xv\[[^\]]*\] : view<[^>]*> -> vector<([24])xf16>", r"\1 = vector.splatf 0.5 : vector<\2xf16>", lib)
    if "nosx" in abl:
        lib = lib.replace("[%sxk0 to %kt1 step %c32]", "[%sxk0 to %sxk0 step %c32]")
    return lib


def main(layer, T, cases):
    idx = routing(layer, T)
    d = WORK / f"l{layer}_t{T}"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    P = T * mr.S1
    items, n_items = group_ref(idx)
    data = dict(idx=idx, items=items, wts=np.full((T, mr.KU), 0.3, np.float32), x=rng.standard_normal((T, mr.H)).astype(np.float32),
                xr=rng.standard_normal((2 * P, mr.H)).astype(np.float16), xr2=rng.standard_normal((P, mr.I)).astype(np.float16),
                **pack_routed(layer, idx))
    Ty = {k: _t(list(v.shape), DT[str(v.dtype)]) for k, v in data.items()}
    Ty.update(p1=_t([4, 2 * P, mr.I], "f32"), p2=_t([2, P, mr.H], "f32"), y=_t([T, mr.H], "f32"))
    for k, v in data.items():
        np.save(d / f"{k}.npy", v)
    n_live = int((idx >= 0).sum())
    abl = os.environ.get("ABL", "")
    lib = ablate(mr.library_w64() + ms.library(), abl)
    for case in cases:
        kind, what = case.split(":")
        table = PAIR if kind == "pair" else GROUPED
        calls = [table[k] for k in (table if what == "all" else [what])]
        used = sorted({a for c in calls for a in c[1].split()})
        name = case.replace(":", "_").replace("+", "_")
        decl = "\n".join(f'  %{k} = check.file.read.npy path("{k}.npy") : {Ty[k]}' if k in data else f"  %{k} = check.generate.fill value(0.0) : {Ty[k]}" for k in used)
        ln = "\n".join(launch(k, a, Ty) for k, a in calls)
        (d / f"{name}.loom").write_text(gen_exl3.target() + lib + f"check.case public @{name} {{\n  %t = check.literal value({T}) : index\n{decl}\n{ln}\n  check.return\n}}\ncheck.benchmark<@{name}> @bm\n")
        out = d / f"{name}.json"
        r = subprocess.run([str(LOOM / "loom-benchmark"), str(d / f"{name}.loom"), "--device=amdgpu", "--measure=dispatch_complete",
                            f"--batch-size={16 if len(calls) == 1 else 8}", "--warmup-time-ms=300", "--min-time-ms=800", f"--output={out}", "--benchmark=@bm", f"--file-output-root={d / 'out'}"],
                           capture_output=True, text=True, cwd=d, timeout=900)
        if r.returncode:
            print(json.dumps(json.loads(out.read_text()).get("failures"))[:3000] if out.exists() else "", r.stderr[-3000:])
            sys.exit(1)
        us = json.loads(out.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]["p50"] / 1000
        print(f"l{layer} t{T} pairs {n_live} distinct {len(set(idx[idx >= 0].tolist()))} items {n_items} {data['blob'].nbytes >> 20} MiB  {case} {abl}: {us:.1f} us", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:])
