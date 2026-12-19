import json
import struct
import sys
import urllib.request

import numpy as np

HF = "https://huggingface.co/{repo}/resolve/main/{file}"
DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16, "F8_E4M3": np.uint8, "F8_E8M0": np.uint8,
          "I8": np.int8, "U8": np.uint8, "I16": np.int16, "I32": np.int32, "I64": np.int64}


def _range(url, start, end):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    with urllib.request.urlopen(req) as r:
        data = r.read()
    if len(data) != end - start:
        raise IOError(f"short read {len(data)} != {end - start} from {url}")
    return data


def header(repo, file):
    url = HF.format(repo=repo, file=file)
    n = struct.unpack("<Q", _range(url, 0, 8))[0]
    return url, 8 + n, json.loads(_range(url, 8, 8 + n))


def fetch(repo, file, names):
    url, base, hdr = header(repo, file)
    out = {}
    for name in names:
        meta = hdr[name]
        a, b = meta["data_offsets"]
        raw = _range(url, base + a, base + b)
        out[name] = (np.frombuffer(raw, DTYPES[meta["dtype"]]).reshape(meta["shape"]), meta["dtype"])
    return out


def shard_of(repo, name):
    url = HF.format(repo=repo, file="model.safetensors.index.json")
    with urllib.request.urlopen(url) as r:
        return json.load(r)["weight_map"][name]


if __name__ == "__main__":
    repo, *names = sys.argv[1:]
    for n in names:
        print(n, shard_of(repo, n))
