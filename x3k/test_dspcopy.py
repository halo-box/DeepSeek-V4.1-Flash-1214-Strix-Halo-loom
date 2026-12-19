"""Copy drafting, joint depths, packing and correction (gen_dspcopy.py) in a closed loop against a toy target: every round runs the
drafter's host-side kernels on the GPU (prepare, scan, copy, plan), the toy target predicts every verified row of the rewritten packet,
the kit's g_spec_accept decides, then hist and learn commit. Checks: each stream's output equals the undrafted one, the matches, the
chosen drafts and the packed packet equal a numpy model. usage: test_dspcopy.py [ROUNDS] [--mixed] [--skip]"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kit"), str(HERE.parent / "kit/draft")]
import gen_draft  # noqa: E402
import gen_ds4_draft as G  # noqa: E402
import gen_ds4k  # noqa: E402
import gen_dspcopy as C  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/dspcopy"
B, SPANS, T, DEPTH, WIDTH = 4, 5, 64, 3, 8
POOL, BLOCKS, ROWS = 4096, 32, 5
COST = [float(x) for x in G.ROUND_MS]
C.STATE_AT = C.PLANES * POOL * C.POS_BYTES   # here the state follows the pages; the served one is in the page table's allocation
ARENA = C.STATE_AT + C.STATE_BYTES


def _t(a):
    return f"tensor<{'x'.join(map(str, a.shape))}x{dict(int32='i32', float32='f32')[a.dtype.name]}>"


class Case:
    """A check.case whose launches read and write arrays by name; run(arrays) returns the written ones."""

    def __init__(self, name, launches, consts, shapes, outs, kernels):
        self.name, self.outs, self.shapes = name, outs, shapes
        body = "".join(f"  %k_{c} = check.literal value({v}) : index\n" for c, v in consts.items())
        body += "".join(f'  %{n} = check.file.read.npy path("{n}.npy") : {_t(a)}\n' for n, a in shapes.items())
        for kern, grid, args in launches:
            g = ", ".join(f"%k_{x}" for x in grid)
            vals = ", ".join(f"%k_{a}" if a in consts else f"%{a}" for a in args)
            tys = ", ".join("index" if a in consts else _t(shapes[a]) for a in args)
            lead, sig = (f"[{g}]", f"[{', '.join(['index'] * len(grid))}]") if grid else ("", "")
            body += f"  kernel.launch @{kern}{lead}({vals}) : {sig}({tys})\n"
        body += "".join(f'  check.file.write.npy value(%{n}) path("{n}.npy") mode(always) : {_t(shapes[n])}\n' for n in outs)
        (WORK / f"{name}.loom").write_text(kernels + f"check.case public @{name} {{\n{body}  check.return\n}}\n")

    def run(self, arrays):
        for n, a in self.shapes.items():
            x = np.ascontiguousarray(arrays[n])
            assert x.shape == a.shape and x.dtype == a.dtype, n
            np.save(WORK / f"{n}.npy", x)
        r = subprocess.run([str(LOOM / "loom-test"), str(WORK / f"{self.name}.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"],
                           capture_output=True, text=True, cwd=WORK)
        if r.returncode:
            sys.exit(r.stdout[-3000:] + r.stderr[-6000:])
        for n in self.outs:
            arrays[n] = np.load(WORK / f"out/{n}.npy")


def target(seq):
    """The toy language: long repeated passages with a detour now and then, so copies both pay and fail."""
    h = (seq[-1] * 31 + seq[-2] * 17 + seq[-3]) % 1009
    if h % 23 == 0:
        return int((h * 7 + len(seq) * 13) % 400)
    return int((seq[-1] * 5 + seq[-2] * 3 + 11) % 97)


def cost(rows):
    n = len(COST)
    return COST[rows - 1] if rows <= n else COST[-1] + (rows - n) * max(0.0, COST[-1] - COST[-2])


def match(hist, anchor):
    """(length, last position) of the longest earlier occurrence of hist + [anchor]'s suffix, ties to the newest."""
    s, best = hist + [anchor], (0, -1)
    for q in range(len(hist)):
        n = 0
        while n < C.MAX_LEN and q - n >= 0 and s[q - n] == s[len(hist) - n]:
            n += 1
        best = max(best, (n, q)) if n else best
    return best


def plan_model(base, blocks, cal, sure):
    """blocks: dicts(conf, prop, copy, mlen, band evidence, room) -> (k, copied) per block."""
    rows = []
    chance = lambda x, band: min((x["acc"][band] + 2 * C.BANDS[band][1]) / (x["tri"][band] + 2), 0.995)
    band_of = lambda x: max(i for i, (least, _) in enumerate(C.BANDS) if x["mlen"] >= least)
    skip = all(len(x["copy"]) == C.MAX_DRAFTS and chance(x, band_of(x)) >= sure for x in blocks)
    for x in blocks:
        qs = []
        for j in range(0 if skip else min(DEPTH, x["room"])):
            f = np.clip((cal[0][j] + 2) / (cal[1][j] + 2), 0.2, 3.0) if cal is not None else 1.0
            qs.append(min(float(x["conf"][j]) * f, 0.995))
        pc = chance(x, band_of(x))
        qc, agree = [], True
        for j, tok in enumerate(x["copy"][: x["room"]]):
            agree = agree and j < len(qs) and tok == x["prop"][j]
            qc.append(max(pc, qs[j]) if agree else pc)
        gd, gc = np.cumprod(qs), np.cumprod(qc)
        rate = lambda g: max([(1 + g[: k + 1].sum()) / cost(base + k + 1) for k in range(len(g))], default=-1.0)
        copied = rate(gc) > rate(gd)
        rows.append((gc if copied else gd, copied))
    cand = sorted(((-g, i, j) for i, (gs, _) in enumerate(rows) for j, g in enumerate(gs)))
    tok, best, take = blocks[0]["spans"], blocks[0]["spans"] / cost(base), 0
    for n, (g, _, _) in enumerate(cand, 1):
        tok -= g
        if tok / cost(base + n) > best * (1 + 1e-6):
            best, take = tok / cost(base + n), n
    ks = [sum(1 for c in cand[:take] if c[1] == i) for i in range(len(rows))]
    return ks, [c for _, c in rows], skip


def main(rounds=24, mixed=False, sure=2.0):
    (WORK / "out").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    stride = 8 if mixed else 1
    i32, f32 = (lambda *s: np.zeros(s, np.int32)), (lambda *s: np.zeros(s, np.float32))
    maps = np.full((ROWS, BLOCKS), 0, np.int32)
    maps[:] = rng.permutation(POOL // 16)[: ROWS * BLOCKS].reshape(ROWS, BLOCKS)
    rec = np.zeros((ROWS, 5), np.int64)
    rec[:, 4] = 40 * ROWS + np.arange(ROWS) * BLOCKS * 4
    origins = np.frombuffer(rec.tobytes() + maps.tobytes(), np.int32).copy()
    mw = 4 + 9 * SPANS
    A = dict(meta=i32(mw), ids=i32(T * stride), dmeta=i32(4 + 9 * B), dids=i32(B * 5), slots=i32(B), prop=i32(B * DEPTH), conf=f32(B * DEPTH), copies=i32(B, 9),
             keys=i32(B, C.SCAN_WGS), gate=i32(4), origins=origins, arena=rng.integers(0, 2**31 - 1, ARENA // 4, dtype=np.int64).astype(np.int32),
             info=i32(T, 4), pred=i32(T), results=i32(SPANS, 10), committed=i32(mw), replay=i32(mw))
    consts = dict(one=1, b=B, g=C.SCAN_WGS, spans=SPANS, t=T, depth=DEPTH, pool=POOL, blocks=BLOCKS)
    kern = gen_ds4k.TGT + G.k_prepare() + C.library(COST, sure=sure)
    pick = lambda *ns: {n: A[n] for n in ns}
    propose = Case("propose", [("ds4_dsp_prepare", [], ["spans", "b", "t", "meta", "ids", "dmeta", "dids", "slots"]),
                               ("ds4_dsp_scan", ["b"], ["dmeta", "dids", "origins", "arena", "keys", "b", "blocks"]),
                               ("ds4_dsp_copy", ["b"], ["dmeta", "dids", "origins", "arena", "keys", "copies", "b", "blocks"]),
                               ("ds4_dsp_gate", [], ["dmeta", "copies", "arena", "gate", "b", "pool"]),
                               ("ds4_dsp_plan", [], ["meta", "ids", "dmeta", "slots", "prop", "conf", "copies", "arena", "gate", "b", "spans", "t", "depth", "pool"])],
                   consts, pick("meta", "ids", "dmeta", "dids", "slots", "prop", "conf", "copies", "keys", "gate", "origins", "arena"),
                   ["meta", "ids", "copies", "gate", "arena"], kern)
    text = gen_draft.kernels(dict(H=5120, HG=160, EPS=1e-6, MROPE=False, GDN=None, NG=0))
    a = text.index('kernel.def export("g_spec_accept")')
    commit = Case("commit", [("g_spec_accept", [], ["spans", "t", "t", "meta", "ids", "pred", "results", "committed", "replay"]),
                             ("ds4_dsp_hist", ["t"], ["committed", "info", "ids", "origins", "arena", "t", "blocks"]),
                             ("ds4_dsp_learn", [], ["committed", "arena", "spans", "pool"])],
                  consts, pick("meta", "ids", "pred", "results", "committed", "replay", "info", "origins", "arena"),
                  ["results", "committed", "arena"], kern + text[a: text.index("// ---- plain") if "// ---- plain" in text else text.index('kernel.def export("g_spec_rmsnorm")')])
    passage = [int(x) for x in rng.integers(0, 400, 45)]
    streams = []
    for r in range(4):
        p = [int(x) for x in rng.integers(0, 400, 6 + r)] + passage + [int(x) for x in rng.integers(0, 400, 3)] + passage[: 5 + 9 * r]
        streams.append(dict(row=(r * 2 + 1) % ROWS, prompt=p, seq=list(p), fed=0, join=[0, 0, 2, 5][r], script=passage + passage[5 + 9 * r:]))

    def nxt(s, seq):
        done = len(seq) - len(s["prompt"])
        base = s["script"]
        return base[(5 + 9 * s["row"] + done) % len(base)] if done % 29 < 24 else target(seq)

    evidence = {s["row"]: None for s in streams}
    cal = None
    stats, bad = dict(rounds=0, tokens=0, copied=0, skipped=0, drafts=0, kept=0, rows=0), 0
    for rd in range(rounds):
        live = [s for s in streams if rd >= s["join"]]
        rng.shuffle(live)
        meta, ids, cur, spans = i32(mw), i32(T * stride), 0, []
        ids[:] = 7
        meta[:3] = len(live), 100000, int(mixed)
        for k, s in enumerate(live):
            pending = len(s["seq"]) - s["fed"]
            spec = pending == 1
            ln = WIDTH - (rd % 5 == 4) * 3 if spec else min(pending, 20)
            ends = s["fed"] + ln == len(s["seq"]) or spec
            for j in range(ln):
                ids[(cur + j) * stride] = s["seq"][s["fed"] + j] if j < pending else 0
            meta[4 + 9 * k: 13 + 9 * k] = [ln, s["fed"], 0, s["row"], cur, 0, (1 if ends else 0) | (2 | 4 | 8 << 8 if spec else 0), 0, 0]
            spans.append((s, spec, ln))
            cur += ln
        n_spec = sum(x[1] for x in spans)
        A.update(meta=meta.copy(), ids=ids.copy())
        conf, prop = f32(B, DEPTH), i32(B, DEPTH)
        drafting = [s for s, spec, _ in spans if spec]
        for b_, s in enumerate(drafting):
            seq = list(s["seq"])
            for j in range(DEPTH):
                good = rng.random() < 0.6
                prop[b_, j] = nxt(s, seq) if good else int(rng.integers(0, 400))
                conf[b_, j] = np.clip((0.85 if good else 0.3) + rng.normal() * 0.1, 0.01, 0.99)
                seq.append(int(prop[b_, j]))
        A["prop"], A["conf"] = prop.reshape(-1), conf.reshape(-1)
        if n_spec:
            propose.run(A)
            blocks = []
            for b_, (s, _, ln) in enumerate([x for x in spans if x[1]]):
                ml, q = match(s["seq"][:-1], s["seq"][-1])
                cp = []
                if ml >= C.MIN_LEN:
                    full = list(s["seq"])
                    for j in range(C.MAX_DRAFTS):
                        full.append(full[q + 1 + j])
                        cp.append(full[q + 1 + j])
                got = A["copies"][b_]
                if int(got[1]) != len(cp) or got[2: 2 + len(cp)].tolist() != cp or (cp and int(got[0]) != ml):
                    bad += 1
                    print(f"round {rd} row {s['row']}: copy {got.tolist()} want {(ml, cp)}")
                ev = evidence[s["row"]] or (np.zeros(4), np.zeros(4))
                blocks.append(dict(conf=conf[b_], prop=prop[b_].tolist(), copy=cp, mlen=ml, acc=ev[0], tri=ev[1], room=ln - 1, spans=len(spans), seq=s))
            base = sum(1 if x[1] else x[2] for x in spans)
            ks, copied, skip = plan_model(base, blocks, cal, sure)
            bad += bool(A["gate"][0]) == skip
            stats["skipped"] += skip
            m, at, it = A["meta"], 0, iter(zip(blocks, ks, copied))
            for k, (s, spec, ln) in enumerate(spans):
                want = [s["seq"][s["fed"] + j] for j in range(1 if spec else ln)]
                if spec:
                    x, kk, cc = next(it)
                    want += (x["copy"] if cc else x["prop"])[:kk]
                    band = max(i for i, (least, _) in enumerate(C.BANDS) if x["mlen"] >= least)
                    ev = [v.copy() for v in (evidence[s["row"]] or (np.zeros(4), np.zeros(4)))]
                    if x["copy"] and not cc:
                        ev[0][band] *= C.CAL_DECAY
                        ev[1][band] *= C.CAL_DECAY
                    evidence[s["row"]] = ev
                    s["round"] = (kk, cc, band, x["conf"])
                    stats["copied"] += cc and kk > 0
                r = m[4 + 9 * k: 13 + 9 * k]
                got = A["ids"][int(r[4]) * stride: (int(r[4]) + int(r[0])) * stride: stride].tolist()
                if got != want or int(r[4]) != at or int(r[3]) != s["row"] or int(r[1]) != s["fed"]:
                    bad += 1
                    print(f"round {rd} span {k}: record {r.tolist()} ids {got} want {want} at {at}")
                at += int(r[0])
            stats["rows"] += at
        m = A["meta"]
        pred, info, r_ = i32(T), i32(T, 4), 0
        for k, (s, spec, _) in enumerate(spans):
            ln, pos, cur = int(m[4 + 9 * k]), int(m[5 + 9 * k]), int(m[8 + 9 * k])
            seq = s["seq"][:pos]
            for j in range(ln):
                seq = seq + [int(A["ids"][(cur + j) * stride])]
                if spec or (j == ln - 1 and m[10 + 9 * k] & 1):
                    pred[r_] = nxt(s, seq)
                    r_ += 1
        A["pred"], A["info"] = pred, info
        for k in range(len(spans)):
            A["results"][k] = 0
        want_used = []
        for k, (s, spec, _) in enumerate(spans):
            ln, pos, cur = int(m[4 + 9 * k]), int(m[5 + 9 * k]), int(m[8 + 9 * k])
            used = ln
            if spec:
                used, seq = 1, s["seq"][:pos + 1]
                for j in range(1, ln):
                    if int(A["ids"][(cur + j) * stride]) != nxt(s, seq):
                        break
                    seq, used = seq + [nxt(s, seq)], used + 1
            want_used.append(used)
            info[cur: cur + used] = np.stack([np.full(used, s["row"]), np.arange(pos, pos + used), np.ones(used), np.full(used, k)], 1)
        commit.run(A)
        for k, (s, spec, _) in enumerate(spans):
            used, n_out = int(A["results"][k, 0]), int(A["results"][k, 1])
            bad += used != want_used[k]
            s["fed"] += used
            s["seq"] += A["results"][k, 2: 2 + n_out].tolist()
            if spec:
                kk, cc, band, cf = s["round"]
                kept = used - 1
                stats["rounds"] += 1
                stats["tokens"] += n_out
                stats["drafts"] += kk
                stats["kept"] += kept
                ev = evidence[s["row"]]
                if kk and cc:
                    ev[0][band] = ev[0][band] * C.COPY_DECAY + kept
                    ev[1][band] = ev[1][band] * C.COPY_DECAY + kept + (kept < kk)
                elif kk:
                    cal = cal if cal is not None else (np.zeros(5), np.zeros(5))
                    for j in range(min(kk, kept + 1)):
                        cal[0][j] = cal[0][j] * C.CAL_DECAY + (j < kept)
                        cal[1][j] = cal[1][j] * C.CAL_DECAY + float(cf[j])
        cal = cal if cal is not None else (np.zeros(5), np.zeros(5))
        head = A["arena"][C.PLANES * POOL * C.POS_BYTES // 4:][:11].view(np.float32)
        if not np.allclose(head[1:11], np.concatenate(cal), rtol=1e-4, atol=1e-5):
            bad += 1
            print(f"round {rd}: correction {head[1:11]} want {np.concatenate(cal)}")
    for s in streams:
        seq = list(s["prompt"])
        while len(seq) < len(s["seq"]):
            seq.append(nxt(s, seq))
        if seq != s["seq"]:
            bad += 1
            print(f"row {s['row']}: the drafted output differs from the plain one")
    n = stats["rounds"]
    print(f"dspcopy {'mixed ' if mixed else ''}{rounds} rounds, {n} drafted spans: {stats['tokens'] / n:.2f} tokens, {stats['drafts'] / n:.2f} drafts, {stats['kept'] / n:.2f} kept a span, "
          f"{stats['copied']} copied, {stats['skipped']} rounds without the DSpark pass: {'PASS' if not bad else f'FAIL ({bad})'}")
    return bad


if __name__ == "__main__":
    n = [int(a) for a in sys.argv[1:] if a.isdigit()]
    sys.exit(bool(main(*n, mixed="--mixed" in sys.argv, sure=0.7 if "--skip" in sys.argv else 2.0)))
