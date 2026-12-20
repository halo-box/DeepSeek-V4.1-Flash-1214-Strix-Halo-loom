"""GPU check of the strip experts (gen_moeq) against the numpy reference, with pruned slots and dead tokens, routing drawn from NE
experts. usage: test_moeq.py LAYER T [NE]   env MOEQ_STRIP
With the argument bench instead of LAYER: the p50 time of every kernel of one layer on synthetic weights with the rate mix of
the real experts (env NU: distinct matrices, default 96, the other experts alias them; SKEW: spread of the routing)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_exl3  # noqa: E402
import gen_gmv3  # noqa: E402
import exl3  # noqa: E402
import gen_moeq as mq  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/moeq"
RATE_MIX = {"w1": ((2, 0.23), (3, 0.64), (4, 0.11), (5, 0.02)), "w2": ((2, 0.14), (3, 0.46), (4, 0.20), (5, 0.20))}
DT = {"int32": "i32", "float32": "f32", "float16": "f16"}


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def ref(rd, prefix, x, idx, wts):
    """The routed experts in numpy (exl3.linear), slots with idx -1 left out."""
    y = np.zeros((x.shape[0], mq.H), np.float32)
    for e in np.unique(idx[idx >= 0]):
        tok, slot = np.nonzero(idx == e)
        L = lambda w, v: exl3.linear(v, *(rd.get(f"{prefix}.experts.{e}.{w}.{p}") for p in ("trellis", "suh", "svh")))
        g, u = np.minimum(L("w1", x[tok]), mq.LIMIT), np.clip(L("w3", x[tok]), -mq.LIMIT, mq.LIMIT)
        np.add.at(y, tok, L("w2", g / (1 + np.exp(-g)) * u * wts[tok, slot][:, None]))
    return y


def routing(T, rng):
    """Top-6 of 384 per token; expert popularity lognormal(SKEW) with a weight of its own per 256-token passage (SKEW 0: uniform)."""
    sk = float(os.environ.get("SKEW", "1.0"))
    pop = rng.normal(0, sk, mq.E)
    idx = np.zeros((T, mq.KU), np.int32)
    for b in range(0, T, 256):
        logit = pop + rng.normal(0, sk, mq.E)
        g = logit + rng.gumbel(size=(min(256, T - b), mq.E))
        idx[b:b + 256] = np.argsort(-g, 1)[:, :mq.KU]
    return idx


def weights(T, nu, rng):
    H, I, E = mq.H, mq.I, mq.E
    tiles_w = H * I // 256
    table = np.zeros((E + 1, 8), np.int32)
    off, words = 0, []
    for u in range(nu):
        for j, w in enumerate(("w1", "w3", "w2")):
            rates, p = zip(*RATE_MIX["w2" if w == "w2" else "w1"])
            k2 = int(rng.choice(rates, p=p))
            n = tiles_w * 4 * k2
            words.append(rng.integers(-2 ** 31, 2 ** 31, n, dtype=np.int64).astype(np.int32))
            table[u, 2 * j], table[u, 2 * j + 1] = off, k2
            off += n
    for e in range(nu, E + 1):
        table[e] = table[e % nu]
    idx = routing(T, rng)
    return np.concatenate(words), table, idx


def plan(idx):
    """What x3mq_sort writes (up to the order inside a key): tiles, rows, inv, plan."""
    P = idx.size
    flat = idx.reshape(-1)
    tiles, rows, inv = [], np.full(65536, -1, np.int32), np.full(P, -1, np.int32)
    at = 0
    for e in range(mq.E):
        u = np.flatnonzero(flat == e)
        edge = (at // mq.STRIP + 1) * mq.STRIP
        at = edge if at + (len(u) + 15) // 16 * 16 > edge else at
        for j in range(0, len(u), mq.TILE):
            m, s0 = len(u[j:j + mq.TILE]), at + j
            st = s0 // mq.STRIP
            c = next(c for c in range(len(u) > mq.TILE, mq.NC) if m <= mq.CLASSES[c][0])
            tiles.append((st * mq.NC + c, e, s0 - st * mq.STRIP, m))
            inv[u[j:j + m]] = st << 16 | (s0 - st * mq.STRIP + np.arange(m))
        rows[at:at + len(u)] = u
        at += (len(u) + 15) // 16 * 16
    tiles.sort()
    tv = np.zeros((1024, 4), np.int32)
    tv[:len(tiles), :3] = [t[1:] for t in tiles]
    pl = np.zeros(64, np.int32)
    pl[0] = at
    keys = np.array([t[0] for t in tiles])
    for k in range(mq.KEYS):
        pl[2 + 2 * k], pl[3 + 2 * k] = (keys < k).sum(), (keys == k).sum()
    return tv, rows, inv.reshape(idx.shape), pl


class Case:
    def __init__(self, T, data, ns):
        self.T, self.data, self.ns = T, data, ns
        self.pl = plan(data["idx"])[3]
        shapes = {k: (list(v.shape), DT[str(v.dtype)]) for k, v in data.items()}
        shapes |= dict(mqa=([mq.CAP * mq.ROW_BYTES // 4], "i32"), mqb=([mq.CAP * mq.ROW_BYTES // 4], "i32"), y=([T, mq.H], "f32"))
        for k, sh in dict(mqt=[1024, 4], mqr=[65536], mqi=[T, mq.KU], mqp=[64]).items():
            shapes.setdefault(k, (sh, "i32"))
        self.ty = {f"%{k}": _t(*v) for k, v in shapes.items()}
        self.ints, self.lines = {"%t": T}, []

    def grid(self, s, st=None, c=0):
        n = min(max(int(self.pl[0]) - s * mq.STRIP, 1), mq.CAP) if st is None else max(int(self.pl[3 + 2 * (s * mq.NC + c)]) * (2 if st == "gu" else 1), 1)
        name = f"%g{n}"
        self.ints[name] = n
        return name

    def launch(self, kern, grid, args):
        for a in (grid, *args):
            if a.startswith("%c") and a.endswith("x"):
                self.ints[a] = int(a[2:-1])
        self.lines.append((kern, f"  kernel.launch @{kern}[{grid}]({', '.join(args)}) : [index]({', '.join(self.ty.get(a, 'index') for a in args)})\n"))

    def text(self, name, lines, tail=""):
        used = "".join(lines) + tail
        body = [f"  {k} = check.literal value({v}) : index" for k, v in self.ints.items() if k + "," in used or k + ")" in used or k + "]" in used]
        for k, ty in self.ty.items():
            if k + "," in used or k + ")" in used:
                body.append(f'  {k} = check.file.read.npy path("{k[1:]}.npy") : {ty}' if k[1:] in self.data else
                            f"  {k} = check.generate.fill value({'0.0' if 'f32' in ty else '0'}) : {ty}")
        return f"check.case public @{name} {{\n" + "\n".join(body) + "\n" + "".join(lines) + tail + "  check.return\n}\n"


def build(d, T, data):
    d.mkdir(parents=True, exist_ok=True)
    for k, v in data.items():
        np.save(d / f"{k}.npy", v)
    c = Case(T, data, mq.strips(T))
    mq.launches(c.launch, c.grid, {k: "%" + k for k in ("suh13", "svh13", "suh2", "svh2", "blob", "table")},
                lambda body: [body(f"%c{s}x", s) for s in range(c.ns)], x="%x", idx="%idx", wts="%wts")
    return c


def test(layer, T, NE):
    import pack
    prefix = f"layers.{layer}.ffn"
    rd = pack.Reader()
    rng = np.random.default_rng(5)
    pool = rng.choice(mq.E, NE, replace=False)
    pop = rng.normal(0, 1.5, NE)
    idx = pool[np.argsort(-(pop + rng.gumbel(size=(T, NE))), 1)[:, :mq.KU]].astype(np.int32)
    idx[:, 4:] = np.where(rng.random((T, 2)) < 0.5, -1, idx[:, 4:])
    idx[T - 5:] = -1
    data = dict(x=rng.standard_normal((T, mq.H)).astype(np.float32), idx=idx, wts=rng.uniform(0.1, 0.5, (T, mq.KU)).astype(np.float32),
                **pack.pack_layer(rd, prefix, mq.E))
    d = WORK / f"l{layer}_t{T}"
    c = build(d, T, data)
    tail = "".join(f'  check.file.write.npy value(%{k}) path("{k}.npy") mode(always) : {c.ty["%" + k]}\n' for k in ("y", "mqp", "mqi", "mqt"))
    (d / "t.loom").write_text(gen_exl3.target() + gen_exl3.target64() + gen_gmv3.hash_fn() + gen_gmv3.hash_fn(32) + mq.library() + c.text("moeq", [ln for _, ln in c.lines], tail))
    ys = []
    for _ in range(3):
        r = subprocess.run([str(LOOM / "loom-test"), str(d / "t.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"], capture_output=True, text=True, cwd=d)
        if r.returncode:
            sys.exit(r.stdout[-2000:] + r.stderr[-5000:])
        ys.append(np.load(d / "out/y.npy"))
    assert all((y == ys[0]).all() for y in ys), "another sum order from run to run"
    tv, _, inv, pl = plan(idx)
    got = {k: np.load(d / f"out/{k}.npy") for k in ("y", "mqp", "mqi", "mqt")}
    assert (np.delete(got["mqp"], 1) == np.delete(pl, 1)).all(), "plan"
    assert (np.sort(got["mqi"].reshape(-1)) == np.sort(inv.reshape(-1))).all(), "inv"
    n = int(pl[3::2][:mq.KEYS].sum())
    assert sorted(map(tuple, got["mqt"][:n, :3])) == sorted(map(tuple, tv[:n, :3])), "tiles"
    yr = ref(rd, prefix, data["x"], idx, data["wts"])
    e = np.abs(got["y"] - yr).max() / np.abs(yr).max()
    print(f"moeq layer {layer} t{T} experts {NE} strips {c.ns} (used {-(-int(pl[0]) // mq.STRIP)}) tiles {[int(v) for v in pl[3:3 + 2 * mq.NC * c.ns:2]]}: rel {e:.2e} {'PASS' if e < 2e-3 else 'FAIL'}")


def bench(T):
    rng = np.random.default_rng(1)
    blob, table, idx = weights(T, int(os.environ.get("NU", "96")), rng)
    tv, rows, inv, pl = plan(idx)
    data = dict(x=rng.standard_normal((T, mq.H)).astype(np.float32), idx=idx, wts=np.ones((T, mq.KU), np.float32), blob=blob, table=table,
                suh13=np.ones((mq.E + 1, 2, mq.H), np.float16), svh13=np.ones((mq.E + 1, 2, mq.I), np.float16), suh2=np.ones((mq.E + 1, mq.I), np.float16),
                svh2=np.ones((mq.E + 1, mq.H), np.float16), mqt=tv, mqr=rows, mqi=inv, mqp=pl)
    d = WORK / f"bench_t{T}"
    c = build(d, T, data)
    src, names = gen_exl3.target() + gen_exl3.target64() + gen_gmv3.hash_fn() + gen_gmv3.hash_fn(32) + mq.library(), []
    for i, (kern, ln) in enumerate(c.lines):
        names.append((f"b{i}", kern))
        src += c.text(f"b{i}", [ln]) + f"check.benchmark<@b{i}> @bm_b{i}\n"
    (d / "b.loom").write_text(src)
    total, only = 0.0, os.environ.get("ONLY", "")
    print(f"T {T} tiles {[int(v) for v in pl[3:3 + 2 * mq.NC * c.ns:2]]} rows {int(pl[0])}")
    for n, kern in names:
        if only and only not in kern:
            continue
        out = d / f"{n}.json"
        p = subprocess.run([str(LOOM / "loom-benchmark"), str(d / "b.loom"), "--device=amdgpu", "--measure=dispatch_complete", "--batch-size=2", "--warmup-time-ms=100",
                            "--min-time-ms=300", "--stable-p90-to-p50-ppm=0", "--input-ring-count=1", f"--output={out}", f"--benchmark=@bm_{n}"], capture_output=True, text=True, cwd=d, timeout=600)
        if p.returncode:
            sys.exit(p.stdout[-2000:] + p.stderr[-3000:])
        us = json.loads(out.read_text())["work_items"][0]["measurement"]["operation_timing_ns"]["p50"] / 1000
        total += us
        print(f"{n:4s} {kern:14s} {us:9.1f} us", flush=True)
    print(f"total {total / 1000:.2f} ms")


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench(int(sys.argv[2]))
    else:
        test(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 40)
