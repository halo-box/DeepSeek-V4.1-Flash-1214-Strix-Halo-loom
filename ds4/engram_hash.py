"""Engram n-gram hash ids, as ref/ds-inference/engram.py (text only, whole sequence from position 0)."""
import numpy as np
from tokenizers import Regex, Tokenizer, normalizers


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def layout_primes(cfg):
    seen, out = set(), []
    for _ in cfg["engram_layer_ids"]:
        per = []
        for _ in range(cfg["engram_max_ngram_size"] - 1):
            cur, sizes = cfg["engram_vocab_size"] - 1, []
            for _ in range(cfg["engram_n_heads"]):
                cur += 1
                while not is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
            per.append(sizes)
        out.append(per)
    return np.array(out, dtype=np.int64)


def compressed_token_map(tokenizer_path):
    tok = Tokenizer.from_file(str(tokenizer_path))
    sentinel = "\ue000"
    norm = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(), normalizers.Replace(sentinel, " "),
    ])
    n = tok.get_vocab_size(with_added_tokens=True)
    key_to_new, lookup = {}, np.zeros(n, np.int64)
    for i in range(n):
        text = tok.decode([i], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(i)
        else:
            nt = norm.normalize_str(text)
            key = nt if nt else text
        lookup[i] = key_to_new.setdefault(key, len(key_to_new))
    return lookup, len(key_to_new)


def multipliers(layer_ids, max_ngram, vocab):
    bound = max(1, (np.iinfo(np.int64).max // vocab) // 2)
    rows = [np.random.default_rng(10007 * li).integers(0, bound, size=(max_ngram,), dtype=np.int64) * 2 + 1
            for li in layer_ids]
    return np.stack(rows)


class NgramHasher:
    def __init__(self, cfg, tokenizer_path):
        self.cfg = cfg
        self.map, vocab = compressed_token_map(tokenizer_path)
        assert vocab == cfg["engram_compressed_vocab_size"], (vocab, cfg["engram_compressed_vocab_size"])
        self.pad = self.map[cfg["engram_pad_id"]]
        self.primes = layout_primes(cfg)
        flat = self.primes.reshape(self.primes.shape[0], -1)
        self.offsets = np.concatenate([np.zeros((flat.shape[0], 1), np.int64), np.cumsum(flat, 1)[:, :-1]], 1)
        self.mult = multipliers(cfg["engram_layer_ids"], cfg["engram_max_ngram_size"], vocab)

    def __call__(self, ids, dead=None):
        """ids [S] -> hash ids [S, n_layers, (max_ngram - 1) * n_heads]. dead [S]: tokens (image spans) no n-gram reaches across."""
        comp = self.map[np.asarray(ids)]
        s = comp.shape[0]
        pos = np.arange(s)
        toks, blocked = [], np.zeros(s, bool)
        for shift in range(self.cfg["engram_max_ngram_size"]):
            src = comp[np.clip(pos - shift, 0, None)]
            blocked |= pos < shift
            if dead is not None:
                blocked |= dead[np.clip(pos - shift, 0, None)]
            toks.append(np.where(blocked, self.pad, src))
        toks = np.stack(toks, -1)
        prod = toks[:, None, :] * self.mult[None]
        rolling, out = prod[..., 0], []
        for i in range(1, self.cfg["engram_max_ngram_size"]):
            rolling = np.bitwise_xor(rolling, prod[..., i])
            out.append(rolling[..., None] % self.primes[None, :, i - 1])
        return np.concatenate(out, -1) + self.offsets[None]
