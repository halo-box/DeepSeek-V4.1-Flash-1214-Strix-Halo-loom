"""GPU check of the grouped small-epoch MoE (gen_moes) with pruned slots and padding rows: items against a numpy grouping, output
against the reference and against gen_moert's per-pair kernels. Experts are drawn from NE (0: every slot is pruned). usage: test_moes.py LAYER NE T..."""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ds4"))
import gen_exl3  # noqa: E402
import gen_moert as mr  # noqa: E402
import gen_moes as ms  # noqa: E402
import pack  # noqa: E402
from bench_moes import DT, GROUPED, LOOM, PAIR, _t, group_ref, launch, pack_routed  # noqa: E402
from test_moeq import ref  # noqa: E402

WORK = HERE.parent / ".local/x3k_tests/moes"


def main(layer, NE, T):
    rng = np.random.default_rng(T)
    pool = rng.choice(mr.E, max(NE, mr.KU), replace=False)
    idx = np.stack([rng.choice(pool, mr.KU, replace=False) for _ in range(T)]).astype(np.int32)
    idx[:, 4:] = np.where(rng.random((T, 2)) < 0.5, -1, idx[:, 4:])
    if T > 4:
        idx[-1] = -1
    if NE == 0:
        idx[:] = -1
    P = T * mr.S1
    data = dict(x=rng.standard_normal((T, mr.H)).astype(np.float32), idx=idx, wts=rng.uniform(0.1, 0.5, (T, mr.KU)).astype(np.float32),
                **pack_routed(layer, idx))
    d = WORK / f"l{layer}_t{T}"
    (d / "out").mkdir(parents=True, exist_ok=True)
    for k, v in data.items():
        np.save(d / f"{k}.npy", v)
    Ty = {k: _t(list(v.shape), DT[str(v.dtype)]) for k, v in data.items()}
    Ty.update(xr=_t([2 * P, mr.H], "f16"), p1=_t([4, 2 * P, mr.I], "f32"), xr2=_t([P, mr.I], "f16"), p2=_t([2, P, mr.H], "f32"),
              y=_t([T, mr.H], "f32"), items=_t([T * mr.KU, ms.STRIDE], "i32"))
    reads = "\n".join(f'  %{k} = check.file.read.npy path("{k}.npy") : {Ty[k]}' for k in data)

    def fills(names):
        return "\n".join(f"  %{k} = check.generate.fill value({0 if 'i32' in Ty[k] else 0.0}) : {Ty[k]}" for k in names)

    items, n = group_ref(idx)
    head = f"  %t = check.literal value({T}) : index\n{reads}\n"
    src = gen_exl3.target() + mr.library_w64() + ms.library() + f"""check.case public @grouped {{
{head}{fills(("xr", "p1", "xr2", "p2", "y", "items"))}
{chr(10).join(launch(k, a, Ty) for k, a in GROUPED.values())}
  check.file.write.npy value(%y) path("y.npy") mode(always) : {Ty['y']}
  check.file.write.npy value(%items) path("items.npy") mode(always) : {Ty['items']}
  check.return
}}
check.case public @pairs {{
{head}{fills(("xr", "p1", "xr2", "p2", "y"))}
{chr(10).join(launch(k, a, Ty) for k, a in PAIR.values())}
  check.file.write.npy value(%y) path("y_pair.npy") mode(always) : {Ty['y']}
  check.return
}}
"""
    (d / "moes.loom").write_text(src)
    r = subprocess.run([str(LOOM / "loom-test"), str(d / "moes.loom"), "--device=amdgpu", f"--file-output-root={d / 'out'}"], capture_output=True, text=True, cwd=d)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-5000:])
        sys.exit(1)
    gi = np.load(d / "out/items.npy")
    same = np.array_equal(gi[:n], items[:n]) and np.all(gi[n:, 0] == -1)
    y, yp = np.load(d / "out/y.npy"), np.load(d / "out/y_pair.npy")
    yr = ref(pack.Reader(), f"layers.{layer}.ffn", data["x"], idx, data["wts"])
    s = np.abs(yr).max() or 1.0
    e, ep, eg = np.abs(y - yr).max() / s, np.abs(yp - yr).max() / s, np.abs(y - yp).max() / s
    print(f"moes layer {layer} t{T} pairs {(idx >= 0).sum()} items {n} {'ok' if same else 'BAD'}: rel {e:.2e} (per-pair kernels {ep:.2e}, "
          f"grouped - per-pair {eg:.2e}) {'PASS' if same and e < 1e-3 and eg < 1e-5 else 'FAIL'}", flush=True)
    return same and e < 1e-3


if __name__ == "__main__":
    sys.exit(0 if all([main(int(sys.argv[1]), int(sys.argv[2]), int(t)) for t in sys.argv[3:]]) else 1)
