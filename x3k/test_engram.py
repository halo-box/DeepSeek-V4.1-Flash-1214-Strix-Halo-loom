"""GPU check of the Engram kernels: request records vs ds4/engram_hash.py, dequant vs torch fp8, gate vs the reference."""
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_engram as G  # noqa: E402
import engram_hash as eh  # noqa: E402

LOOM = Path.home() / "loom/.venv/bin"
WORK = HERE.parent / ".local/x3k_tests/engram"
TOK = HERE.parent / "ref/tokenizer.json"
HISTOFF = 4096


def _t(shape, dt):
    return f"tensor<{'x'.join(map(str, shape))}x{dt}>"


def main():
    import json
    cfg = json.loads((HERE.parent / "ref/ds-inference/config.json").read_text())
    hasher = eh.NgramHasher(cfg, TOK)
    tm, pad = G.tmap(TOK)
    rng = np.random.default_rng(1)
    full = rng.integers(0, 129000, 8).astype(np.int32)
    s0, T = 2, 6
    toks = full[s0:]
    meta = struct.pack("<4i", 1, 1, 0, 0) + struct.pack("<9i", T, s0, 0, 0, 0, 0, 1, 0, 0)
    meta = np.frombuffer(meta + b"\0" * (16 + 36 * 8192 - len(meta)), np.int32)
    spec = meta.copy()
    spec[4 + 6] = 1 | 4
    replay = meta.copy()
    replay[4], replay[4 + 6] = 4, 0
    arena = np.zeros(HISTOFF + 64, np.int32)
    arena[HISTOFF // 4:HISTOFF // 4 + 4] = [tm[full[1]], tm[full[0]], pad, 1]
    origins = np.zeros(10, np.int32)
    origins.view(np.int64)[:5] = [0, 0, 0, 0, 0]
    x = rng.standard_normal((T, 4, 5120)).astype(np.float32)
    kv = rng.standard_normal((T, 25600)).astype(np.float32)
    qw = torch.randn(4, 5120).to(torch.bfloat16)
    kw = torch.randn(4, 5120).to(torch.bfloat16)
    staged = rng.integers(0, 256, T * G.ROW).astype(np.uint8)
    for tt in range(T):           # sane E8M0 scales (no 0xFF NaN), sane FP8 (no 0x7F / 0xFF NaN)
        for li in range(2):
            b = tt * G.ROW + li * G.LROW
            staged[b + 24 * 256:b + G.LROW] = rng.integers(110, 135, 24 * 8)
            w = staged[b:b + 24 * 256]
            w[(w & 0x7F) == 0x7F] = 0x30
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "out").mkdir(exist_ok=True)
    data = dict(meta=meta, spec=spec, replay=replay, arena=arena, arena_s=arena, arena_r=arena, origins=origins, tokens=toks, tmap=tm, x=x, kv=kv, residual=staged.view(np.int8),
                qw=qw.view(torch.int16).numpy(), kw=kw.view(torch.int16).numpy())
    dt = {"int32": "i32", "float32": "f32", "int8": "i8", "int16": "i16"}
    Ty = {k: _t(list(v.shape), dt[str(v.dtype)]) for k, v in data.items()}
    Ty["req"] = _t([64 + T * G.NREC * 64], "i8")
    Ty["emb"] = _t([T, 24, 256], "f32")
    for k, v in data.items():
        np.save(WORK / f"{k}.npy", v)
    reads = "\n".join(f'  %{k} = check.file.read.npy path("{k}.npy") : {Ty[k]}' for k in data)
    src = G.TGT + G.library() + f"""check.case public @engram {{
  %t = check.literal value({T}) : index %sp = check.literal value(1) : index %ipad = check.literal value({pad}) : index
  %ho = check.literal value({HISTOFF}) : index %l0 = check.literal value(0) : index
{reads}
  %req0 = check.generate.fill value(0) : {Ty['req']}
  %req1 = check.generate.fill value(0) : {Ty['req']}
  %emb = check.generate.fill value(0.0) : {Ty['emb']}
  kernel.launch @ds4_engram_req[%t](%residual, %meta, %origins, %arena, %tokens, %req0, %req1, %tmap, %t, %ipad, %ho) : [index]({Ty['residual']}, {Ty['meta']}, {Ty['origins']}, {Ty['arena']}, {Ty['tokens']}, {Ty['req']}, {Ty['req']}, {Ty['tmap']}, index, index, index)
  kernel.launch @ds4_engram_emb[%t](%residual, %emb, %t, %l0) : [index]({Ty['residual']}, {Ty['emb']}, index, index)
  kernel.launch @ds4_engram_gate[%t](%x, %kv, %qw, %kw, %t) : [index]({Ty['x']}, {Ty['kv']}, {Ty['qw']}, {Ty['kw']}, index)
  kernel.launch @ds4_engram_hist[%sp](%meta, %tokens, %tmap, %origins, %arena, %sp, %t, %ipad, %ho) : [index]({Ty['meta']}, {Ty['tokens']}, {Ty['tmap']}, {Ty['origins']}, {Ty['arena']}, index, index, index, index)
  kernel.launch @ds4_engram_hist[%sp](%spec, %tokens, %tmap, %origins, %arena_s, %sp, %t, %ipad, %ho) : [index]({Ty['meta']}, {Ty['tokens']}, {Ty['tmap']}, {Ty['origins']}, {Ty['arena']}, index, index, index, index)
  kernel.launch @ds4_engram_hist[%sp](%spec, %tokens, %tmap, %origins, %arena_r, %sp, %t, %ipad, %ho) : [index]({Ty['meta']}, {Ty['tokens']}, {Ty['tmap']}, {Ty['origins']}, {Ty['arena']}, index, index, index, index)
  kernel.launch @ds4_engram_hist[%sp](%replay, %tokens, %tmap, %origins, %arena_r, %sp, %t, %ipad, %ho) : [index]({Ty['meta']}, {Ty['tokens']}, {Ty['tmap']}, {Ty['origins']}, {Ty['arena']}, index, index, index, index)
  check.file.write.npy value(%arena_s) path("arena_s.npy") mode(always) : {Ty['arena']}
  check.file.write.npy value(%arena_r) path("arena_r.npy") mode(always) : {Ty['arena']}
  check.file.write.npy value(%req0) path("req0.npy") mode(always) : {Ty['req']}
  check.file.write.npy value(%req1) path("req1.npy") mode(always) : {Ty['req']}
  check.file.write.npy value(%emb) path("emb.npy") mode(always) : {Ty['emb']}
  check.file.write.npy value(%x) path("x.npy") mode(always) : {Ty['x']}
  check.file.write.npy value(%arena) path("arena.npy") mode(always) : {Ty['arena']}
  check.return
}}
"""
    (WORK / "eng.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(WORK / "eng.loom"), "--device=amdgpu", f"--file-output-root={WORK / 'out'}"],
                       capture_output=True, text=True, cwd=WORK)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-5000:])
        sys.exit(1)
    req = np.stack([np.load(WORK / f"out/req{li}.npy").view(np.int64) for li in range(2)])
    rec = req[:, 8:].reshape(2, T, G.NREC, 8)
    want = hasher(full)[s0:]                     # [T][2][24]
    ok = True
    for tt in range(T):
        for li in range(2):
            for c in range(24):
                w0, s0r = rec[li, tt, 2 * c], rec[li, tt, 2 * c + 1]
                fid = int(w0[0]) & ((1 << 48) - 1)
                ok &= fid == int(want[tt, li, c]) * 256 and (int(w0[0]) >> 48) == 2 * li
                ok &= (int(s0r[0]) & ((1 << 48) - 1)) == int(want[tt, li, c]) * 8 and (int(s0r[0]) >> 48) == 2 * li + 1
                ok &= int(w0[1]) == tt * G.ROW + li * G.LROW + c * 256 and int(w0[2]) == 256 and int(s0r[2]) == 8
    print("requests match hasher:", ok, "count", req[:, 0].tolist())
    emb = np.load(WORK / "out/emb.npy")
    wb = torch.from_numpy(staged[:T * G.ROW].reshape(T, G.ROW)[:, :24 * 256].copy()).view(torch.float8_e4m3fn).float().view(T, 24, 8, 32)
    sc = staged.reshape(T, G.ROW)[:, 24 * 256:G.LROW].astype(np.int32)
    scale = torch.ldexp(torch.ones(T, 24, 8), torch.from_numpy(sc - 127).view(T, 24, 8))
    ref = (wb * scale.unsqueeze(-1)).view(T, 24, 256).to(torch.bfloat16).float().numpy()
    print("emb rel", float(np.abs(emb - ref).max() / np.abs(ref).max()))
    xo = torch.from_numpy(np.load(WORK / "out/x.npy"))
    xt, kvt = torch.from_numpy(x), torch.from_numpy(kv)
    key, val = kvt.split([4 * 5120, 5120], -1)
    key = key.unflatten(-1, (4, 5120))
    wt = qw.float() * kw.float()
    rstd = torch.rsqrt(xt.square().mean(-1) + 1e-20) * torch.rsqrt(key.square().mean(-1) + 1e-20)
    dot = (xt * wt * key).sum(-1) * rstd * 5120 ** -0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    xr = xt + gate.unsqueeze(-1) * val.unsqueeze(-2)
    print("gate rel", float(((xo - xr).norm() / xr.norm()).item()))
    ar = np.load(WORK / "out/arena.npy")[HISTOFF // 4:HISTOFF // 4 + 4]
    print("history", ar.tolist(), "want", [int(tm[full[7]]), int(tm[full[6]]), int(tm[full[5]]), 1])
    h = slice(HISTOFF // 4, HISTOFF // 4 + 4)
    sk = np.load(WORK / "out/arena_s.npy")[h].tolist()
    rp = np.load(WORK / "out/arena_r.npy")[h].tolist()
    print("speculative span skipped:", sk == arena[h].tolist(), "replay (4 accepted) history", rp,
          "want", [int(tm[full[5]]), int(tm[full[4]]), int(tm[full[3]]), 1])


if __name__ == "__main__":
    main()
