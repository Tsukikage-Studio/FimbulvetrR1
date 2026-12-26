# -*- coding: utf-8 -*-
"""语料读取器：游戏攻略 CSV（text1/text2）与中文 parquet 文本流。"""
import csv


def iterGameDocs(path):
    """逐条产出 text1 + 换行 + text2 组合文本。"""
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t1 = (row.get("text1") or "").strip()
            t2 = (row.get("text2") or "").strip()
            if t1 or t2:
                yield t1 + "\n" + t2


def iterGamePairs(path):
    """逐条产出 (问题, 回答) 对。"""
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t1 = (row.get("text1") or "").strip()
            t2 = (row.get("text2") or "").strip()
            if t1 and t2:
                yield t1, t2


def _findTextCol(pf, path):
    names = [f.name for f in pf.schema_arrow]
    for cand in ("text", "content", "raw_content", "passage"):
        if cand in names:
            return cand
    for n in names:
        if "string" in str(pf.schema_arrow.field(n).type):
            return n
    raise RuntimeError("找不到文本列: %s columns=%s" % (path, names))


def iterParquetDocs(paths, batchSize=256):
    import pyarrow.parquet as pq

    for p in paths:
        pf = pq.ParquetFile(str(p))
        col = _findTextCol(pf, p)
        for batch in pf.iter_batches(batch_size=batchSize, columns=[col]):
            for t in batch.column(0).to_pylist():
                if t:
                    yield t
