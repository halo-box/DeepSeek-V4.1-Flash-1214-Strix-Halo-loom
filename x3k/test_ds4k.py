"""GPU check of gen_ds4k kernels vs ds4/ref_model functions with real weights. usage: test_ds4k.py [--t T]"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_ds4k as k  # noqa: E402
import ref_model as R  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/ds4k"


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def bf16_np(t):
    return t.to(torch.bfloat16).view(torch.int16).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=int, default=3)
    ap.add_argument("--layer", type=int, default=2)
    a = ap.parse_args()
    T, L = a.t, a.layer
    w = R.Weights()
    p = f"layers.{L}"
    fn, sc, base = (w.get(f"{p}.hc_attn_{n}", "cpu").float() for n in ("fn", "scale", "base"))
    nw = w.get(f"{p}.attn_norm.weight", "cpu")
    emb = w.get("embed.weight", "cpu")
    gw = w.get(f"{p}.ffn.gate.weight", "cpu")
    gb = w.get(f"{p}.ffn.gate.bias", "cpu").float()
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, 129280, T).astype(np.int32)
    x = torch.from_numpy(rng.standard_normal((T, 4, 5120)).astype(np.float32))
    y = torch.from_numpy(rng.standard_normal((T, 5120)).astype(np.float32))
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "out").mkdir(exist_ok=True)
    np.save(WORK / "tokens.npy", tokens)
    np.save(WORK / "table.npy", bf16_np(emb))
    np.save(WORK / "x.npy", x.numpy())
    np.save(WORK / "y.npy", y.numpy())
    np.save(WORK / "fn.npy", fn.numpy())
    np.save(WORK / "sc.npy", sc.numpy())
    np.save(WORK / "base.npy", base.numpy())
    np.save(WORK / "nw.npy", bf16_np(nw))
    np.save(WORK / "gw.npy", bf16_np(gw))
    np.save(WORK / "gb.npy", gb.numpy())
    Tt = dict(tokens=_t([T], "i32"), table=_t([129280, 5120], "i16"), x=_t([T, 4, 5120], "f32"), y=_t([T, 5120], "f32"),
              fn=_t([24, 20480], "f32"), sc=_t([3], "f32"), base=_t([24], "f32"), nw=_t([5120], "i16"),
              mix=_t([T, 32], "f32"), h=_t([T, 5120], "f32"),
              gw=_t([384, 5120], "i16"), gb=_t([384], "f32"), idx=_t([T, 6], "i32"), wts=_t([T, 6], "f32"), rsc=_t([T, 384], "f32"), dots4=_t([T, 4, 32], "f32"))
    src = k.library() + f"""check.case public @ds4k {{
  %t = check.literal value({T}) : index
  %tokens = check.file.read.npy path("tokens.npy") : {Tt['tokens']}
  %table = check.file.read.npy path("table.npy") : {Tt['table']}
  %x = check.file.read.npy path("x.npy") : {Tt['x']}
  %xe = check.generate.fill value(0.0) : {Tt['x']}
  %y = check.file.read.npy path("y.npy") : {Tt['y']}
  %fn = check.file.read.npy path("fn.npy") : {Tt['fn']}
  %sc = check.file.read.npy path("sc.npy") : {Tt['sc']}
  %base = check.file.read.npy path("base.npy") : {Tt['base']}
  %nw = check.file.read.npy path("nw.npy") : {Tt['nw']}
  %mix = check.generate.fill value(0.0) : {Tt['mix']}
  %h = check.generate.fill value(0.0) : {Tt['h']}
  kernel.launch @ds4_embed[%t](%tokens, %table, %xe, %t) : [index]({Tt['tokens']}, {Tt['table']}, {Tt['x']}, index)
  kernel.launch @ds4_hc_mix[%t](%x, %fn, %sc, %base, %mix, %t) : [index]({Tt['x']}, {Tt['fn']}, {Tt['sc']}, {Tt['base']}, {Tt['mix']}, index)
  kernel.launch @ds4_hc_pre[%t](%x, %mix, %nw, %h, %t) : [index]({Tt['x']}, {Tt['mix']}, {Tt['nw']}, {Tt['h']}, index)
  check.file.write.npy value(%xe) path("xe.npy") mode(always) : {Tt['x']}
  check.file.write.npy value(%mix) path("mix.npy") mode(always) : {Tt['mix']}
  check.file.write.npy value(%h) path("h.npy") mode(always) : {Tt['h']}
  %gw = check.file.read.npy path("gw.npy") : {Tt['gw']}
  %gb = check.file.read.npy path("gb.npy") : {Tt['gb']}
  %idx = check.generate.fill value(0) : {Tt['idx']}
  %wts = check.generate.fill value(0.0) : {Tt['wts']}
  %idxp = check.generate.fill value(0) : {Tt['idx']}
  %wtsp = check.generate.fill value(0.0) : {Tt['wts']}
  kernel.launch @ds4_router[%t](%h, %gw, %gb, %idx, %wts, %t) : [index]({Tt['h']}, {Tt['gw']}, {Tt['gb']}, {Tt['idx']}, {Tt['wts']}, index)
  kernel.launch @ds4_router_topp[%t](%h, %gw, %gb, %idxp, %wtsp, %t) : [index]({Tt['h']}, {Tt['gw']}, {Tt['gb']}, {Tt['idx']}, {Tt['wts']}, index)
  check.file.write.npy value(%idx) path("idx.npy") mode(always) : {Tt['idx']}
  check.file.write.npy value(%wts) path("wts.npy") mode(always) : {Tt['wts']}
  check.file.write.npy value(%idxp) path("idxp.npy") mode(always) : {Tt['idx']}
  check.file.write.npy value(%wtsp) path("wtsp.npy") mode(always) : {Tt['wts']}
  %dots = check.generate.fill value(0.0) : {Tt['mix']}
  %mix2 = check.generate.fill value(0.0) : {Tt['mix']}
  kernel.launch @ds4_hc_dots1[%t](%x, %fn, %dots, %t) : [index]({Tt['x']}, {Tt['fn']}, {Tt['mix']}, index)
  kernel.launch @ds4_hc_sinkhorn_w[%t](%dots, %sc, %base, %mix2, %t) : [index]({Tt['mix']}, {Tt['sc']}, {Tt['base']}, {Tt['mix']}, index)
  check.file.write.npy value(%mix2) path("mix2.npy") mode(always) : {Tt['mix']}
  %dots4 = check.generate.fill value(0.0) : {Tt['dots4']}
  %mix3 = check.generate.fill value(0.0) : {Tt['mix']}
  kernel.launch @ds4_hc_dots_c4[%t](%x, %fn, %dots4, %t) : [index]({Tt['x']}, {Tt['fn']}, {Tt['dots4']}, index)
  kernel.launch @ds4_hc_sinkhorn_wc4[%t](%dots4, %sc, %base, %mix3, %t) : [index]({Tt['dots4']}, {Tt['sc']}, {Tt['base']}, {Tt['mix']}, index)
  check.file.write.npy value(%mix3) path("mix3.npy") mode(always) : {Tt['mix']}
  %rsc = check.generate.fill value(0.0) : {Tt['rsc']}
  %idx2 = check.generate.fill value(0) : {Tt['idx']}
  %wts2 = check.generate.fill value(0.0) : {Tt['wts']}
  kernel.launch @ds4_router_scores[%t](%h, %gw, %rsc, %t) : [index]({Tt['h']}, {Tt['gw']}, {Tt['rsc']}, index)
  kernel.launch @ds4_router_select_w[%t](%rsc, %gb, %idx2, %wts2, %t) : [index]({Tt['rsc']}, {Tt['gb']}, {Tt['idx']}, {Tt['wts']}, index)
  check.file.write.npy value(%idx2) path("idx2.npy") mode(always) : {Tt['idx']}
  check.file.write.npy value(%wts2) path("wts2.npy") mode(always) : {Tt['wts']}
  kernel.launch @ds4_hc_post[%t](%x, %y, %mix, %t) : [index]({Tt['x']}, {Tt['y']}, {Tt['mix']}, index)
  check.file.write.npy value(%x) path("xp.npy") mode(always) : {Tt['x']}
  check.return
}}
"""
    (WORK / "ds4k.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "ds4k.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"],
                       capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-5000:])
        sys.exit(1)
    o = {n: torch.from_numpy(np.load(WORK / f"out/{n}.npy")) for n in ("xe", "mix", "h", "xp", "idx", "wts", "idxp", "wtsp", "mix2", "idx2", "wts2", "mix3")}
    rel = lambda a, b: ((a - b).norm() / b.norm()).item()
    xe_ref = emb[torch.from_numpy(tokens).long()].float().unsqueeze(1).repeat(1, 4, 1)
    m = R.Model.__new__(R.Model)
    m.c, m.w = R.CFG, w
    R.DEV_SAVE = R.DEV
    pre, post, comb = R.sinkhorn(F_mix(x, fn), sc, base, 4, 20, 1e-6)
    h_ref = R.rms((pre.unsqueeze(-1) * x).sum(-2), nw)
    xp_ref = R.Model.hc_post(y, x, post, comb)
    mix = o["mix"]
    print(f"embed {rel(o['xe'], xe_ref):.2e}  pre {rel(mix[:, :4], pre):.2e}  post {rel(mix[:, 4:8], post):.2e}  "
          f"comb {rel(mix[:, 8:24], comb.flatten(-2)):.2e}  h {rel(o['h'], h_ref):.2e}  hc_post {rel(o['xp'], xp_ref):.2e}")
    hg = o["h"]
    sc = torch.nn.functional.softplus(hg @ gw.float().T).sqrt()
    ridx = (sc + gb).topk(6, -1).indices
    rw = sc.gather(1, ridx)
    rw = rw / (rw.sum(-1, keepdim=True) + 1e-20) * 1.5
    rwp = R.expert_topp_prune(rw, 0.85, 1.5)
    ridxp = torch.where(rwp > 0, ridx, -1)
    same = lambda a, b: bool((a.long() == b.long()).all())
    print(f"router idx {same(o['idx'], ridx)} wts {rel(o['wts'], rw):.2e} | topp idx {same(o['idxp'], ridxp)} wts {rel(o['wtsp'], rwp):.2e}"
          f"  kept/token {(ridxp >= 0).sum(-1).tolist()}")
    m2 = o["mix2"]
    print(f"wave: pre {rel(m2[:, :4], pre):.2e} post {rel(m2[:, 4:8], post):.2e} comb {rel(m2[:, 8:24], comb.flatten(-2)):.2e} | "
          f"router idx {same(o['idx2'], ridxp)} wts {rel(o['wts2'], rwp):.2e}")
    m3 = o["mix3"]
    print(f"chunked dots: pre {rel(m3[:, :4], pre):.2e} post {rel(m3[:, 4:8], post):.2e} comb {rel(m3[:, 8:24], comb.flatten(-2)):.2e}")


def F_mix(x, fn):
    xf = x.flatten(-2).float()
    r = torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-20)
    return torch.nn.functional.linear(xf, fn) * r


if __name__ == "__main__":
    main()
