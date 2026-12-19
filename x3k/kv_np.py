"""numpy reference of the packed KV formats (act_quant / fp4_act_quant of ref/ds-inference/kernel.py): rounding by nearest value with
ties to the even code over the formats' value tables, independent of the bit tricks in gen_ds4kv.py."""
import numpy as np

import gen_ds4kv as kv

FP8 = np.array([m * 2.0 ** -9 if m < 8 else (1 + (m & 7) / 8) * 2.0 ** ((m >> 3) - 7) for m in range(127)])
FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def nearest(x, table):
    """Codes (sign in the bit above the magnitude) of the nearest table values, ties to the even code."""
    a = np.minimum(np.abs(x.astype(np.float64)), table[-1])
    hi = np.clip(np.searchsorted(table, a), 1, len(table) - 1)
    lo = hi - 1
    dl, dh = a - table[lo], table[hi] - a
    code = np.where((dl < dh) | ((dl == dh) & (lo % 2 == 0)), lo, hi)
    return code | (np.signbit(x) * (128 if len(table) > 8 else 8))


def pow2_scale(amax, floor, top):
    """E8M0 bytes and scales: 2^ceil(log2(max(amax, floor) * f32(1 / top)))."""
    m, e = np.frexp((np.maximum(amax, np.float32(floor)) * np.float32(1 / top)).astype(np.float32))
    e = np.where(m == 0.5, e - 1, e)
    return (e + 127).astype(np.uint8), np.exp2(e.astype(np.float64))


def _groups(x, g):
    return x.reshape(*x.shape[:-1], x.shape[-1] // g, g)


def window(x):
    """x [n][512] f32 -> (packed rows [n][528] u8, values [n][512] f32)."""
    g = _groups(x, 32)
    b, s = pow2_scale(np.abs(g).max(-1), 1e-4, 448.0)
    c = nearest(g / s[..., None], FP8)
    v = (np.where(c & 128, -1, 1) * FP8[c & 127] * s[..., None]).reshape(x.shape)
    w = c.reshape(len(x), -1, 4)[..., [0, 2, 1, 3]].astype(np.uint8).reshape(len(x), -1)
    return np.concatenate([w, b], 1), v.astype(np.float32)


def window_values(rows):
    c = rows[:, :512].reshape(len(rows), -1, 4)[..., [0, 2, 1, 3]].reshape(len(rows), 16, 32).astype(np.int64)
    s = np.exp2(rows[:, 512:].astype(np.float64) - 127)[..., None]
    return (np.where(c & 128, -1, 1) * FP8[np.minimum(c & 127, 126)] * s).reshape(len(rows), 512).astype(np.float32)


def _fp4_rows(c, b):
    n = c.reshape(len(c), -1, 8)
    w = np.zeros(n.shape[:2], np.uint32)
    for v in range(8):
        w |= n[..., v].astype(np.uint32) << np.uint32(4 * (v // 2) + 16 * (v % 2))
    return np.concatenate([np.ascontiguousarray(w).view(np.uint8).reshape(len(c), -1), b.astype(np.uint8)], 1)


def _fp4_values(c, s):
    return np.where(c & 8, -1, 1) * FP4[c & 7] * s[..., None]


def _fp4_unpack(rows, codes):
    w = np.ascontiguousarray(rows[:, :codes]).view(np.uint32)
    return np.stack([(w >> np.uint32(4 * (v // 2) + 16 * (v % 2))) & 15 for v in range(8)], -1)


def comp_values(rows):
    return _fp4_values(_fp4_unpack(rows, 256).reshape(len(rows), 32, 16), FP8[rows[:, 256:]]).reshape(len(rows), 512).astype(np.float32)


def key_values(rows):
    return _fp4_values(_fp4_unpack(rows, 64).reshape(len(rows), 4, 32), np.exp2(rows[:, 64:].astype(np.float64) - 127)).reshape(len(rows), 128).astype(np.float32)


def comp(x):
    """x [n][512] f32 -> (packed rows [n][288], values)."""
    g = _groups(x, 16)
    b = nearest((np.maximum(np.abs(g).max(-1), np.float32(6 * 2.0 ** -9)) / np.float32(6)).astype(np.float32), FP8)
    s = FP8[b]
    c = nearest((g / s[..., None].astype(np.float32)).astype(np.float32), FP4)
    return _fp4_rows(c, b), _fp4_values(c, s).reshape(x.shape).astype(np.float32)


def key(x):
    """x [...][128] f32 (indexer keys or queries) -> (packed rows [...][68], values)."""
    flat = x.reshape(-1, 128)
    g = _groups(flat, 32)
    b, s = pow2_scale(np.abs(g).max(-1), 6 * 2.0 ** -126, 6.0)
    c = nearest(g / s[..., None], FP4)
    return _fp4_rows(c, b).reshape(*x.shape[:-1], 68), _fp4_values(c, s).reshape(x.shape).astype(np.float32)


def put(arena, rows, table, src, ratio, pages):
    """Packed rows [n] of source src's compressed entries 0 .. n - 1 into arena (pages: physical page of every logical one)."""
    per, n = kv.PAGE // ratio, rows.shape[1]
    for j, r in enumerate(rows):
        o = int(pages[j // per]) * kv.BLOCK_BYTES + table[src] + j % per * n
        arena[o:o + n] = r


def get(arena, table, src, ratio, pages, n, width):
    per = kv.PAGE // ratio
    at = [int(pages[j // per]) * kv.BLOCK_BYTES + table[src] + j % per * width for j in range(n)]
    return np.stack([arena[o:o + width] for o in at])
