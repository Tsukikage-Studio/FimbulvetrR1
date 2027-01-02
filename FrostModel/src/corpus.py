# -*- coding: utf-8 -*-
"""Corpus readers: game-strategy CSV (text1/text2) and Chinese parquet text streams."""
from __future__ import annotations

import csv
import os
from collections.abc import Iterable, Iterator
from typing import Protocol, cast


def iterGameDocs(path: str | os.PathLike[str]) -> Iterator[str]:
    """Yield text1 + newline + text2 combined documents one by one."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t1 = (row.get("text1") or "").strip()
            t2 = (row.get("text2") or "").strip()
            if t1 or t2:
                yield t1 + "\n" + t2


def iterGamePairs(path: str | os.PathLike[str]) -> Iterator[tuple[str, str]]:
    """Yield (question, answer) pairs one by one."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t1 = (row.get("text1") or "").strip()
            t2 = (row.get("text2") or "").strip()
            if t1 and t2:
                yield t1, t2


# Minimal structural types for pyarrow (ships no type stubs): the cast boundary
# keeps the corpus readers statically typed without leaking untyped pyarrow symbols.
class _ArrowField(Protocol):
    @property
    def type(self) -> object: ...


class _ArrowSchema(Protocol):
    @property
    def names(self) -> list[str]: ...

    def field(self, name: str) -> _ArrowField: ...


class _ArrowArray(Protocol):
    def to_pylist(self) -> list[object]: ...


class _ArrowBatch(Protocol):
    def column(self, index: int) -> _ArrowArray: ...


class _ParquetFile(Protocol):
    @property
    def schema_arrow(self) -> _ArrowSchema: ...

    def iter_batches(self, batch_size: int, columns: list[str]) -> Iterable[_ArrowBatch]: ...


def _findTextCol(pf: _ParquetFile, path: str | os.PathLike[str]) -> str:
    names = pf.schema_arrow.names
    for cand in ("text", "content", "raw_content", "passage"):
        if cand in names:
            return cand
    for n in names:
        if "string" in str(pf.schema_arrow.field(n).type):
            return n
    raise RuntimeError("找不到文本列: %s columns=%s" % (path, names))


def iterParquetDocs(paths: Iterable[str | os.PathLike[str]], batchSize: int = 256) -> Iterator[str]:
    import pyarrow.parquet as pq

    for p in paths:
        pf = cast(_ParquetFile, cast(object, pq.ParquetFile(str(p))))
        col = _findTextCol(pf, p)
        for batch in pf.iter_batches(batch_size=batchSize, columns=[col]):
            for t in batch.column(0).to_pylist():
                if t:
                    yield cast(str, t)
