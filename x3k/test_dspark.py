"""GPU checks of the DSpark drafter kernels (gen_dspark.py) against torch. usage: test_dspark.py [T]"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_ds4k as k  # noqa: E402
import gen_dspark as D  # noqa: E402
import ref_model as R  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/dspark"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def main(T=5):
    w = R.Weights()
    gw = w.get("mtp.0.ffn.gate.weight", "cpu")
    gb = w.get("mtp.0.ffn.gate.bias", "cpu").float()
    h = torch.from_numpy(np.random.default_rng(7).standard_normal((T, k.H)).astype(np.float32))
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "out").mkdir(exist_ok=True)
    np.save(WORK / "h.npy", h.numpy())
    np.save(WORK / "gw.npy", gw.numpy().astype(np.float16))
    np.save(WORK / "gb.npy", gb.numpy())
    Tt = dict(h=_t([T, k.H], "f32"), gw=_t([D.NE, k.H], "f16"), gb=_t([D.NE], "f32"), idx=_t([T, k.KU], "i32"), wts=_t([T, k.KU], "f32"))
    src = k.TGT + D.library() + f"""check.case public @dsp {{
  %t = check.literal value({T}) : index
  %h = check.file.read.npy path("h.npy") : {Tt['h']}
  %gw = check.file.read.npy path("gw.npy") : {Tt['gw']}
  %gb = check.file.read.npy path("gb.npy") : {Tt['gb']}
  %idx = check.generate.fill value(0) : {Tt['idx']}
  %wts = check.generate.fill value(0.0) : {Tt['wts']}
  kernel.launch @ds4_dsp_router[%t](%h, %gw, %gb, %idx, %wts, %t) : [index]({Tt['h']}, {Tt['gw']}, {Tt['gb']}, {Tt['idx']}, {Tt['wts']}, index)
  check.file.write.npy value(%idx) path("idx.npy") mode(always) : {Tt['idx']}
  check.file.write.npy value(%wts) path("wts.npy") mode(always) : {Tt['wts']}
  check.return
}}
"""
    (WORK / "dsp.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "dsp.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"],
                       capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-4000:])
        sys.exit(1)
    idx, wts = np.load(WORK / "out/idx.npy"), np.load(WORK / "out/wts.npy")
    sc = torch.nn.functional.softplus(h @ gw.float().T).sqrt()
    ri = (sc + gb).topk(D.K, -1).indices
    rw = sc.gather(1, ri)
    rw = rw / (rw.sum(-1, keepdim=True) + 1e-20) * 1.5
    ok_idx = bool((torch.from_numpy(idx[:, :D.K]).long() == ri).all()) and bool((idx[:, D.K:] == -1).all())
    rel = float(np.abs(wts[:, :D.K] - rw.numpy()).max() / np.abs(rw.numpy()).max())
    print(f"dsp_router t{T}: idx {ok_idx} wts rel {rel:.2e} tail zero {bool((wts[:, D.K:] == 0).all())}")


def markov_test(spans=2):
    w = R.Weights()
    m1 = w.get("mtp.2.markov_head.markov_w1.weight", "cpu")
    m2 = w.get("mtp.2.markov_head.markov_w2.weight", "cpu")
    rng = np.random.default_rng(9)
    lg = (rng.standard_normal((spans * D.BLOCK, D.V)) * 3).astype(np.float32)
    toks = np.zeros((spans, 8), np.int32)
    toks[:, 0] = rng.integers(0, D.V, spans)
    for n, v in dict(lg=lg, m1=m1.view(torch.int16).numpy(), m2=m2.numpy().astype(np.float16), toks=toks).items():
        np.save(WORK / f"{n}.npy", v)
    T = dict(lg=_t([spans * D.BLOCK, D.V], "f32"), m1=_t([D.V, D.RANK], "i16"), m2=_t([D.V, D.RANK], "f16"), toks=_t([spans, 8], "i32"),
             part=_t([spans, D.NBLK, 2], "f32"))
    steps = "".join(f"""  %st{i} = check.literal value({i}) : index
  kernel.launch @ds4_dsp_markov[%sp](%lg, %m1, %m2, %toks, %part, %sp, %st{i}) : [index]({T['lg']}, {T['m1']}, {T['m2']}, {T['toks']}, {T['part']}, index, index)
  kernel.launch @ds4_dsp_pick[%sp](%part, %toks, %sp, %st{i}) : [index]({T['part']}, {T['toks']}, index, index)
""" for i in range(D.BLOCK))
    src = k.TGT + D.library() + f"""check.case public @mk {{
  %sp = check.literal value({spans}) : index
  %lg = check.file.read.npy path("lg.npy") : {T['lg']}
  %m1 = check.file.read.npy path("m1.npy") : {T['m1']}
  %m2 = check.file.read.npy path("m2.npy") : {T['m2']}
  %toks = check.file.read.npy path("toks.npy") : {T['toks']}
  %part = check.generate.fill value(0.0) : {T['part']}
{steps}  check.file.write.npy value(%toks) path("toks_out.npy") mode(always) : {T['toks']}
  check.return
}}
"""
    (WORK / "mk.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "mk.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"],
                       capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-4000:])
        sys.exit(1)
    got = np.load(WORK / "out/toks_out.npy")
    m1f, m2f = m1.float(), m2.float()
    ok = True
    for s_ in range(spans):
        prev = int(toks[s_, 0])
        for i in range(D.BLOCK):
            tok = int((torch.from_numpy(lg[s_ * D.BLOCK + i]) + m2f @ m1f[prev]).argmax())
            ok &= tok == int(got[s_, i + 1])
            prev = tok
    print(f"dsp markov chain spans {spans}: {'PASS' if ok else 'FAIL'} {got[:, :6].tolist()}")


if __name__ == "__main__":
    markov_test()
    main(*(int(a) for a in sys.argv[1:2]))
