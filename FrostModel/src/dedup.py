# -*- coding: utf-8 -*-
"""Document-level dedup: exact dedup (digest set) + MinHash-LSH near dedup.

MinHash design (for Chinese documents, pure numpy, no external dependency):
  * shingle: 5-gram polynomial rolling hash over the document's UTF-8 bytes (a finer
    granularity than character 5-grams; byte-level within the window, never mixed across documents).
  * Uniformly sample at most `samples` shingles (long documents need not be scanned fully each
    time); each shingle is reduced with k linear transforms (h * a_i + b_i) mod 2^64 keeping the
    minimum, yielding a k-dim MinHash signature; the per-dim equality frequency of two signatures
    is an unbiased estimate of the Jaccard similarity.
  * LSH: the signature is cut into bands x rows (bands * rows == k); each band is hashed once
    with a 64-bit mix as the bucket key; any band landing in the same bucket adds to the candidate
    set, then near-duplicate is decided by signature equality ratio (Jaccard estimate) >= threshold.
"""
import numpy as np


class ExactDedup:
    """Set of 128-bit digests (from src.quality.docDigest)."""

    def __init__(self):
        self._seen = set()

    def contains(self, digest) -> bool:
        return digest in self._seen

    def add(self, digest):
        self._seen.add(digest)

    def __len__(self):
        return len(self._seen)


class MinHashDeduper:
    def __init__(self, k=32, bands=8, threshold=0.8, samples=128, shingle=5, seed=20261227):
        if k % bands != 0:
            raise ValueError("k must be divisible by bands (got k=%d bands=%d)" % (k, bands))
        self.k = int(k)
        self.bands = int(bands)
        self.rows = self.k // self.bands
        self.threshold = float(threshold)
        self.samples = int(samples)
        self.shingle = int(shingle)
        rng = np.random.default_rng(seed)
        # a must be odd so (h*a+b) stays a bijection mod 2^64; b any value.
        self.a = (rng.integers(1, 2**63, size=self.k, dtype=np.uint64) | np.uint64(1)).astype(np.uint64)
        self.b = rng.integers(0, 2**63, size=self.k, dtype=np.uint64).astype(np.uint64)
        self._mix = np.uint64(0x9E3779B97F4A7C15)  # odd golden-ratio constant
        self._buckets = [dict() for _ in range(self.bands)]
        self._sigs = np.empty((1024, self.k), dtype=np.uint64)
        self._n = 0

    def signature(self, text: str):
        """Return the uint64[k] MinHash signature, or None for empty text."""
        data = text.encode("utf-8", "ignore")
        L = len(data)
        sh = self.shingle
        if L < sh:
            return None
        arr = np.frombuffer(data, dtype=np.uint8).astype(np.uint64)
        h = np.zeros(L - sh + 1, dtype=np.uint64)
        for j in range(sh):
            h *= np.uint64(257)
            h += arr[j : L - sh + 1 + j]
        if h.size > self.samples:
            idx = np.linspace(0, h.size - 1, self.samples).astype(np.int64)
            h = h[idx]
        # (h[:, None] * a + b) wraps mod 2^64: K independent 1-hash minhashes.
        vals = h[:, None] * self.a[None, :] + self.b[None, :]
        return vals.min(axis=0)

    def _bandKeys(self, sig):
        b = sig.reshape(self.bands, self.rows)
        mix = b[:, 0].copy()
        for j in range(1, self.rows):
            mix = mix * self._mix ^ b[:, j]
        return mix.tolist()

    def isDuplicate(self, sig) -> bool:
        if sig is None:
            return False
        cand = set()
        for bi, key in enumerate(self._bandKeys(sig)):
            v = self._buckets[bi].get(key)
            if v is None:
                continue
            if isinstance(v, list):
                cand.update(v)
            else:
                cand.add(v)
        for ci in cand:
            if float(np.count_nonzero(self._sigs[ci] == sig)) / self.k >= self.threshold:
                return True
        return False

    def add(self, sig):
        if sig is None:
            return
        ci = self._n
        if ci >= self._sigs.shape[0]:
            grown = np.empty((self._sigs.shape[0] * 2, self.k), dtype=np.uint64)
            grown[:ci] = self._sigs
            self._sigs = grown
        self._sigs[ci] = sig
        self._n += 1
        for bi, key in enumerate(self._bandKeys(sig)):
            v = self._buckets[bi].get(key)
            if v is None:
                self._buckets[bi][key] = ci
            elif isinstance(v, list):
                v.append(ci)
            else:
                self._buckets[bi][key] = [v, ci]

    def count(self) -> int:
        return self._n
