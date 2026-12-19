import torch

from exl3 import K_INV, HAD_SCALE, PERM

_PERM = {}
_HAD = {}


def _perm(dev):
    if dev not in _PERM:
        _PERM[dev] = torch.from_numpy(PERM).to(dev)
    return _PERM[dev]


def _had(dev):
    if dev not in _HAD:
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < 128:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HAD[dev] = h.to(dev)
    return _HAD[dev]


def inner_weight(trellis):
    """trellis [tk, tn, W] int16 (any device) -> rotated-basis weight [K, N] fp32."""
    tk, tn, w = trellis.shape
    k2 = w // 8
    words32 = 4 * k2
    dev = trellis.device
    u16 = trellis.reshape(tk * tn, w).to(torch.int32) & 0xFFFF
    words = (u16[:, 0::2] | (u16[:, 1::2] << 16)).to(torch.int64) & 0xFFFFFFFF
    t = torch.arange(256, device=dev)
    b1 = (((t + 1) * k2) >> 1) + 128 * k2
    b0 = b1 - 16
    shift = ((b1 - 1) // 32 + 1) * 32 - b1
    hi = words[:, (b0 // 32) % words32]
    lo = words[:, ((b1 - 1) // 32) % words32]
    st = (((hi << 32) | lo) >> shift) & 0xFFFF
    x = (st * 0x83DCD12D) & 0xFFFFFFFF
    s = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24)
    vals = (s.to(torch.float32) - 510.0) * float(K_INV)
    tiles = torch.empty_like(vals)
    tiles[:, _perm(dev)] = vals
    return tiles.reshape(tk, tn, 16, 16).permute(0, 2, 1, 3).reshape(tk * 16, tn * 16)


def had128(x):
    shp = x.shape
    return (x.reshape(*shp[:-1], shp[-1] // 128, 128) @ _had(x.device)).reshape(shp) * float(HAD_SCALE)


class Exl3Linear:
    def __init__(self, trellis, suh, svh):
        self.trellis, self.suh, self.svh = trellis, suh.float(), svh.float()
        self.w = None

    @property
    def in_features(self):
        return self.trellis.shape[0] * 16

    @property
    def out_features(self):
        return self.trellis.shape[1] * 16

    def weight(self):
        if self.w is None:
            self.w = inner_weight(self.trellis)
        return self.w

    def __call__(self, x):
        w = self.w if self.w is not None else inner_weight(self.trellis)
        return had128(had128(x.float() * self.suh) @ w) * self.svh
