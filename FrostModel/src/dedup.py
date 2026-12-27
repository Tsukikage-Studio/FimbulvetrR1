# -*- coding: utf-8 -*-
"""文档级去重：精确去重（摘要集合）+ MinHash-LSH 近似去重。

MinHash 设计（面向中文文档，纯 numpy，无需外部依赖）：
  * shingle：文档 UTF-8 字节的 5-gram 多项式滚动哈希（等价于字符 5-gram 的
    更细分粒度；窗口内字节级，跨文档不混合）。
  * 均匀采样最多 samples 个 shingle（长文档不必每次扫全量）→ 每个 shingle
    用 k 组线性变换 (h * a_i + b_i) mod 2^64 取最小值，得到 k 维 MinHash
    签名；两组签名的逐维相等频率即 Jaccard 的无偏估计。
  * LSH：签名切成 bands × rows（bands * rows == k），每个 band 做一次 64-bit
    混合作为桶键；任一 band 同桶即进入候选集，再用签名相等比例（Jaccard
    估计）≥ threshold 判定为近似重复。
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
