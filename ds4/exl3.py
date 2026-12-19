import numpy as np

MUL1 = np.uint32(0x83DCD12D)
K_INV = np.float32(np.frombuffer(np.uint16(0x1EEE).tobytes(), np.float16)[0])
HAD_SCALE = np.float32(0.088388347648)


def tc_perm():
    p = np.zeros(256, np.int64)
    for t in range(32):
        r0 = (t % 4) * 2
        r1, r2, r3 = r0 + 1, r0 + 8, r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        p[t * 8:t * 8 + 8] = [r0 * 16 + c0, r1 * 16 + c0, r2 * 16 + c0, r3 * 16 + c0,
                              r0 * 16 + c1, r1 * 16 + c1, r2 * 16 + c1, r3 * 16 + c1]
    return p


PERM = tc_perm()


def rate_k2(tile_u16):
    assert tile_u16 % 8 == 0
    return tile_u16 // 8


def tile_states(trellis):
    """trellis [tk, tn, W] int16 -> 16-bit states [tk, tn, 256] in storage order t."""
    tk, tn, w = trellis.shape
    k2 = rate_k2(w)
    words32 = 4 * k2
    u16 = trellis.view(np.uint16).reshape(tk * tn, w).astype(np.uint32)
    words = u16[:, 0::2] | (u16[:, 1::2] << 16)
    t = np.arange(256)
    b1 = (((t + 1) * k2) >> 1) + 128 * k2
    b0 = b1 - 16
    shift = ((b1 - 1) // 32 + 1) * 32 - b1
    hi = words[:, (b0 // 32) % words32].astype(np.uint64)
    lo = words[:, ((b1 - 1) // 32) % words32].astype(np.uint64)
    merged = (hi << np.uint64(32)) | lo
    st = (merged >> shift.astype(np.uint64)) & np.uint64(0xFFFF)
    return st.astype(np.uint32).reshape(tk, tn, 256)


def decode_mul1(states):
    x = (states.astype(np.uint64) * np.uint64(MUL1)) & np.uint64(0xFFFFFFFF)
    s = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24)
    return (s.astype(np.float32) - np.float32(510.0)) * K_INV


def inner_weight(trellis):
    """Rotated-basis weight [K, N] (input rows, output cols)."""
    tk, tn, _ = trellis.shape
    vals = decode_mul1(tile_states(trellis))
    tiles = np.empty_like(vals)
    tiles[..., PERM] = vals
    tiles = tiles.reshape(tk, tn, 16, 16)
    return tiles.transpose(0, 2, 1, 3).reshape(tk * 16, tn * 16)


def hadamard_128(x):
    """Unnormalized Sylvester Hadamard over the last axis, in blocks of 128."""
    shp = x.shape
    v = x.reshape(-1, shp[-1] // 128, 128).astype(np.float32).copy()
    w = 1
    while w < 128:
        v = v.reshape(v.shape[0], v.shape[1], 128 // (2 * w), 2, w)
        a = v[..., 0, :].copy()
        b = v[..., 1, :].copy()
        v[..., 0, :] = a + b
        v[..., 1, :] = a - b
        v = v.reshape(v.shape[0], v.shape[1], 128)
        w *= 2
    return v.reshape(shp)


def linear(x, trellis, suh, svh):
    """y = x @ W^T for the EXL3 tensor; x [..., K] -> [..., N]."""
    xin = hadamard_128(x.astype(np.float32) * suh.astype(np.float32)) * HAD_SCALE
    y = xin @ inner_weight(trellis)
    return hadamard_128(y) * HAD_SCALE * svh.astype(np.float32)


def dense_weight(trellis, suh, svh):
    """Original-basis weight [N, K], for checks against source checkpoints."""
    k = trellis.shape[0] * 16
    return linear(np.eye(k, dtype=np.float32), trellis, suh, svh).T
