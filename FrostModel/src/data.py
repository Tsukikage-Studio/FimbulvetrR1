# -*- coding: utf-8 -*-
"""memmap binary token data: stored contiguously as uint16, sampling fixed-length windows at random."""
from __future__ import annotations

import os

import numpy as np
import torch


class BinDataset:
    path: str
    arr: np.memmap[tuple[int, ...], np.dtype[np.uint16]]
    n: int

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = str(path)
        self.arr = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.n = int(self.arr.shape[0])

    def sampleBatch(
        self, batchSize: int, seqLen: int, device: torch.device | str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need = seqLen + 1
        if self.n < need:
            raise ValueError("数据量过小: %d tokens" % self.n)
        maxStart = self.n - need
        # Vectorized window sampling: draw all random start offsets at once,
        # then gather the [batchSize, need] token windows with a single fancy
        # index. This replaces the old per-row memmap slicing loop and removes
        # the Python-level row iteration from the hot training path.
        # int64 dtype is required: after the S1 expansion train.bin exceeds
        # INT32_MAX tokens, and the default int32 randint raises ValueError.
        starts = np.random.randint(0, maxStart + 1, size=batchSize, dtype=np.int64)
        idx = starts[:, None] + np.arange(need, dtype=np.int64)[None, :]
        chunks = self.arr[idx].astype(np.int64)
        # Split into inputs and next-token targets. Fancy indexing already
        # returns a fresh copy; ascontiguousarray just compacts the column
        # slices so torch.from_numpy sees a contiguous buffer.
        # torch.from_numpy has an untyped ndarray parameter in PyTorch's stubs.
        x = torch.from_numpy(np.ascontiguousarray(chunks[:, :-1]))
        y = torch.from_numpy(np.ascontiguousarray(chunks[:, 1:]))
        if device is not None:
            x = x.to(device)
            y = y.to(device)
        return x, y
