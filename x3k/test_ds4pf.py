"""GPU check of the gen_ds4pf prefill kernels against torch (f64) and the decode kernels, real weights.
usage: test_ds4pf.py [T] [LAYER]"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_ds4k as k  # noqa: E402
import gen_ds4pf as pf  # noqa: E402
import ref_model as R  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/ds4pf"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def bf16_np(t):
    return t.to(torch.bfloat16).view(torch.int16).cpu().numpy()


def run(name, text, tens, launches, outs, T):
    """tens {name: array | (shape, dtype)}: arrays are inputs, the rest zero-filled; returns {out: array}."""
    d = WORK / name
    (d / "out").mkdir(parents=True, exist_ok=True)
    ty, ln = {}, []
    for n, v in tens.items():
        if isinstance(v, tuple):
            ty[n] = _t(*v)
            ln.append(f"  %{n} = check.generate.fill value({0 if v[1][0] == 'i' else 0.0}) : {ty[n]}")
        else:
            np.save(d / f"{n}.npy", v)
            ty[n] = _t(v.shape, {"float32": "f32", "int16": "i16", "int32": "i32", "float16": "f16"}[v.dtype.name])
            ln.append(f'  %{n} = check.file.read.npy path("{n}.npy") : {ty[n]}')
    for kern, args in launches:
        ln.append(f"  kernel.launch @{kern}[%t]({', '.join('%' + a for a in args)}) : [index]({', '.join('index' if a == 't' else ty[a] for a in args)})")
    for o in outs:
        ln.append(f'  check.file.write.npy value(%{o}) path("{o}.npy") mode(always) : {ty[o]}')
    f = d / "t.loom"
    f.write_text(text + f"check.case public @{name} {{\n  %t = check.literal value({T}) : index\n" + "\n".join(ln) + "\n  check.return\n}\n")
    r = subprocess.run([str(LOOM / "loom-test"), str(f), "--device=amdgpu", f"--file-output-root={d / 'out'}"], capture_output=True, text=True, cwd=d)
    if r.returncode:
        sys.exit(r.stdout[-2000:] + r.stderr[-5000:])
    return {o: np.load(d / f"out/{o}.npy") for o in outs}


def rel(a, b):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return ((a - b).norm() / b.norm()).item()


def report(name, new, old, limit=1e-4):
    print(f"{name}: new vs f64 {new:.2e}  decode kernel vs f64 {old:.2e}  {'PASS' if new < limit else 'FAIL'}", flush=True)
    return new < limit


def router(T, L, w):
    rng = np.random.default_rng(1)
    p = f"layers.{L}"
    nw = w.get(f"{p}.ffn_norm.weight", "cpu").float().numpy()
    h = (rng.standard_normal((T, 5120)).astype(np.float32) * nw).astype(np.float32)
    gw, gb = w.get(f"{p}.ffn.gate.weight", "cpu"), w.get(f"{p}.ffn.gate.bias", "cpu").float().numpy()
    sc, ix, wt = ((T, 384), "f32"), ((T, 6), "i32"), ((T, 6), "f32")
    o = run("router", k.TGT + k.router_scores() + k.router_select_w() + pf.router_scores_mm(),
            dict(h=h, w=bf16_np(gw), bias=gb, sa=sc, sb=sc, ia=ix, ib=ix, wa=wt, wb=wt),
            [("ds4_router_scores", ("h", "w", "sa", "t")), ("ds4_router_scores_mm", ("h", "w", "sb", "t")),
             ("ds4_router_select_w", ("sa", "bias", "ia", "wa", "t")), ("ds4_router_select_w", ("sb", "bias", "ib", "wb", "t"))],
            ("sa", "sb", "ia", "ib", "wa", "wb"), T)
    ref = torch.nn.functional.softplus(torch.from_numpy(h).double() @ gw.double().T).sqrt()
    same = float((o["ia"] == o["ib"]).all(1).mean())
    print(f"router: rows with equal experts {same:.4f}, weights rel {rel(o['wb'], o['wa']):.2e}")
    return report("router scores", rel(o["sb"], ref), rel(o["sa"], ref))


def router_low(T, L, w):
    """Tokens whose gate scores are all far below 0 (layer 39 has them, after words that point into a picture): finite weights, the reference's."""
    p = f"layers.{L}"
    gw, gb = w.get(f"{p}.ffn.gate.weight", "cpu").double(), w.get(f"{p}.ffn.gate.bias", "cpu").float().numpy()
    want = -(8 + 1.0 * torch.arange(T)[:, None] + 10 * torch.rand(T, 384, generator=torch.Generator().manual_seed(1)).double())
    h = (want @ torch.linalg.pinv(gw).T).float().numpy()
    sc, ix, wt = ((T, 384), "f32"), ((T, 6), "i32"), ((T, 6), "f32")
    o = run("router_low", k.TGT + k.router_scores() + k.router_select_w() + pf.router_scores_mm(),
            dict(h=h, w=bf16_np(gw), bias=gb, sa=sc, sb=sc, ia=ix, ib=ix, wa=wt, wb=wt),
            [("ds4_router_scores", ("h", "w", "sa", "t")), ("ds4_router_scores_mm", ("h", "w", "sb", "t")),
             ("ds4_router_select_w", ("sa", "bias", "ia", "wa", "t")), ("ds4_router_select_w", ("sb", "bias", "ib", "wb", "t"))],
            ("sa", "sb", "ia", "ib", "wa", "wb"), T)
    ref = torch.nn.functional.softplus(torch.from_numpy(h).double() @ gw.T).sqrt()
    ok = all(np.isfinite(o[n]).all() and (o[n].sum(1) > 0).all() for n in ("wa", "wb"))
    err = [float(((torch.as_tensor(o[n]).double() - ref).abs() / ref).max()) for n in ("sa", "sb")]
    print(f"router, scores from {float(want.max()):.0f} to {float(want.min()):.0f}: weights finite {ok}, scores rel max decode {err[0]:.2e} prefill {err[1]:.2e} {'PASS' if ok and max(err) < 5e-3 else 'FAIL'}", flush=True)
    return ok and max(err) < 5e-3   # a score's relative error is its logit's absolute one


def hc(T, L, w):
    """One boundary (attention half -> FFN half of layer L) on a random residual: fused kernel vs torch f64 and the three old kernels."""
    rng = np.random.default_rng(2)
    p = f"layers.{L}"
    x, y = rng.standard_normal((T, 4, 5120)).astype(np.float32), rng.standard_normal((T, 5120)).astype(np.float32)
    fa, sc, base = (w.get(f"{p}.hc_attn_{n}", "cpu").float() for n in ("fn", "scale", "base"))
    fn, nw = w.get(f"{p}.hc_ffn_fn", "cpu").float(), w.get(f"{p}.ffn_norm.weight", "cpu")
    xf = torch.from_numpy(x).flatten(1)
    mixes = (xf @ fa.T) * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-20)
    pre, post, comb = R.sinkhorn(mixes, sc, base, 4, 20, 1e-6)
    mix = torch.cat([pre, post, comb.flatten(-2), torch.zeros(T, 8)], -1).float()
    d, hs = ((T, 32), "f32"), ((T, 5120), "f32")
    o = run("hc", k.TGT + k.hc_post() + k.hc_dots1() + k.hc_pre() + pf.hc_boundary(),
            dict(xa=x, xb=x, y=y, mix=mix.numpy(), fn=fn.numpy(), w=bf16_np(nw), da=d, db=d, ha=hs, hb=hs),
            [("ds4_hc_post", ("xa", "y", "mix", "t")), ("ds4_hc_dots1", ("xa", "fn", "da", "t")), ("ds4_hc_pre", ("xa", "mix", "w", "ha", "t")),
             ("ds4_hc_boundary", ("xb", "y", "mix", "fn", "w", "db", "hb", "t"))], ("xa", "xb", "da", "db", "ha", "hb"), T)
    m = mix.double()
    xn = m[:, 4:8].unsqueeze(-1) * torch.from_numpy(y).double().unsqueeze(1) + torch.einsum("tjk,tjh->tkh", m[:, 8:24].view(T, 4, 4), torch.from_numpy(x).double())
    f = xn.flatten(1)
    dots = torch.cat([f @ fn.double().T, f.square().sum(-1, keepdim=True)], -1)
    u = (m[:, :4].unsqueeze(-1) * xn).sum(1)
    href = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-20) * nw.double()
    return all([report("boundary x", rel(o["xb"], xn), rel(o["xa"], xn)),
                report("boundary dots", rel(o["db"][:, :24], dots[:, :24]), rel(o["da"][:, :24], dots[:, :24])),
                report("boundary sum x^2", rel(o["db"][:, 24], dots[:, 24]), rel(o["da"][:, 24], dots[:, 24])),
                report("boundary h", rel(o["hb"], href), rel(o["ha"], href))])


def hc_bf16(T, L, w):
    """Two boundaries and the closing hc_post with the streams held in bf16 between them, against torch with the same rounding."""
    rng = np.random.default_rng(3)
    p = f"layers.{L}"
    x, y = rng.standard_normal((T, 4, 5120)).astype(np.float32), rng.standard_normal((T, 5120)).astype(np.float32)
    mix = np.zeros((T, 32), np.float32)
    mix[:, :24] = rng.uniform(0.05, 0.4, (T, 24))
    fn, nw = w.get(f"{p}.hc_ffn_fn", "cpu").float(), w.get(f"{p}.ffn_norm.weight", "cpu")
    d, hs = ((T, 32), "f32"), ((T, 5120), "f32")
    out = ("x1", "x2", "x3", "d1", "d2", "d3", "h1", "h2", "h3")
    same = {f"x{i}": x for i in (1, 2, 3)}
    rest = lambda i: ("y", "mix", "fn", "w", f"d{i}", f"h{i}", "t")
    o = run("hc_bf16", k.TGT + "".join(pf.hc_boundary(*f) for f in ("fb", "bb", "bf")) + pf.hc_post_b(),
            dict(**same, y=y, mix=mix, fn=fn.numpy(), w=bf16_np(nw), d1=d, d2=d, d3=d, h1=hs, h2=hs, h3=hs),
            [("ds4_hc_boundary_fb", ("x1", *rest(1))), ("ds4_hc_post_b", ("x1", "y", "mix", "t")),
             ("ds4_hc_boundary_fb", ("x2", *rest(2))), ("ds4_hc_boundary_bf", ("x2", *rest(2))),
             ("ds4_hc_boundary_fb", ("x3", *rest(3))), ("ds4_hc_boundary_bb", ("x3", *rest(3))), ("ds4_hc_post_b", ("x3", "y", "mix", "t"))], out, T)
    m, yt = torch.from_numpy(mix), torch.from_numpy(y)
    post = lambda v: m[:, 4:8].unsqueeze(-1) * yt.unsqueeze(1) + torch.einsum("tjk,tjh->tkh", m[:, 8:24].view(T, 4, 4), v)
    b = lambda v: v.to(torch.bfloat16).float()

    def after(v):
        f, u = v.flatten(1).double(), (m[:, :4].unsqueeze(-1) * v).sum(1).double()
        return torch.cat([f @ fn.double().T, f.square().sum(-1, keepdim=True)], -1), u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-20) * nw.double()
    s1 = b(post(torch.from_numpy(x)))
    s2 = post(s1)
    ok = True
    for name, got, want in (("post_b x", "x1", s2), ("bf x", "x2", s2), ("bb x", "x3", post(b(s2))), ("fb dots", "d1", after(s1)[0]), ("fb h", "h1", after(s1)[1]),
                            ("bf dots", "d2", after(s2)[0]), ("bf h", "h2", after(s2)[1]), ("bb dots", "d3", after(b(s2))[0]), ("bb h", "h3", after(b(s2))[1])):
        g = o[got][:, :25] if got[0] == "d" else o[got]
        e = rel(g, want)
        ok &= e < 2e-3
        print(f"bf16 streams, {name}: {e:.2e} {'PASS' if e < 2e-3 else 'FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    L = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    weights = R.Weights()
    ok = [f(T, L, weights) for f in (router, router_low, hc, hc_bf16)]
    sys.exit(0 if all(ok) else 1)
