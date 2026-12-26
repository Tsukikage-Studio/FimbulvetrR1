# -*- coding: utf-8 -*-
"""把语料编码成 uint16 token 二进制：data/tokens/train.bin + val.bin + meta.json。

配比：游戏攻略 QA 先按 gameRepeat 轮写入（提升领域占比），再灌入中文通用语料直到目标 token 数。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tok as tokUtil
from src.corpus import iterGameDocs, iterParquetDocs


class BinWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "wb")
        self.count = 0

    def writeIds(self, ids):
        np.asarray(ids, dtype=np.uint16).tofile(self.f)
        self.count += len(ids)

    def close(self):
        self.f.close()


def encodeChunks(tok, docs, eotId, chunkDocs=256):
    """把文档流编码为 id 列表，每篇后加 <|endoftext|>。"""
    batch = []
    for d in docs:
        batch.append(d)
        if len(batch) >= chunkDocs:
            yield from _encodeBatch(tok, batch, eotId)
            batch = []
    if batch:
        yield from _encodeBatch(tok, batch, eotId)


def _encodeBatch(tok, texts, eotId):
    encs = tok.encode_batch(texts, add_special_tokens=False)
    for e in encs:
        ids = list(e.ids)
        ids.append(eotId)
        yield ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataDir", default="data")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--outDir", default="data/tokens")
    ap.add_argument("--targetTokens", type=int, default=2_200_000_000, help="train 目标 token 数")
    ap.add_argument("--valTokens", type=int, default=2_000_000)
    ap.add_argument("--gameRepeat", type=int, default=3)
    ap.add_argument("--maxDocs", type=int, default=0, help="调试用：最多编码多少篇通用文档，0=不限")
    args = ap.parse_args()

    raw = Path(args.dataDir) / "raw"
    tok = tokUtil.loadTokenizer(args.tokenizer)
    eotId = tok.token_to_id("<|endoftext|>")
    if eotId is None:
        raise RuntimeError("tokenizer 缺少 <|endoftext|>")

    outDir = Path(args.outDir)
    trainW = BinWriter(outDir / "train.bin")
    valW = BinWriter(outDir / "val.bin")
    gamePaths = sorted((raw / "game").glob("*.csv"))
    parquetPaths = sorted((raw / "cci2").glob("*.parquet"))

    t0 = time.time()
    stats = {"gameTokens": 0, "generalTokens": 0, "valTokens": 0, "docs": 0}
    lastReport = t0

    def report(tag):
        nonlocal lastReport
        now = time.time()
        if now - lastReport >= 10:
            lastReport = now
            tot = trainW.count + valW.count
            print("[prep] %s train=%dM val=%dM (%.0f tok/s) docs=%d" % (
                tag, trainW.count // 1_000_000, valW.count // 1_000_000, tot / max(now - t0, 1e-6), stats["docs"]), flush=True)

    # 1) 通用语料前部切出验证集
    generalDocs = iterParquetDocs(parquetPaths)
    for ids in encodeChunks(tok, generalDocs, eotId):
        valW.writeIds(ids)
        stats["valTokens"] += len(ids)
        stats["docs"] += 1
        if valW.count >= args.valTokens:
            break
    report("val done")

    # 2) 游戏攻略 QA 重复若干轮写入训练集
    if gamePaths:
        for rep in range(args.gameRepeat):
            before = trainW.count
            for p in gamePaths:
                for ids in encodeChunks(tok, iterGameDocs(p), eotId):
                    trainW.writeIds(ids)
                    stats["gameTokens"] += len(ids)
                    stats["docs"] += 1
                    report("game r%d" % (rep + 1))
                    if len(ids) == 0:
                        break
            print("[prep] game pass %d/%d: +%dM tokens, total=%dM" % (
                rep + 1, args.gameRepeat, (trainW.count - before) // 1_000_000, trainW.count // 1_000_000), flush=True)

    # 3) 中文通用语料补足到目标
    limited = 0
    for ids in encodeChunks(tok, generalDocs, eotId):
        trainW.writeIds(ids)
        stats["generalTokens"] += len(ids)
        stats["docs"] += 1
        limited += 1
        report("general")
        if trainW.count >= args.targetTokens:
            break
        if args.maxDocs and limited >= args.maxDocs:
            break

    trainW.close()
    valW.close()
    meta = {
        "trainTokens": trainW.count,
        "valTokens": valW.count,
        "gameTokens": stats["gameTokens"],
        "generalTokens": stats["generalTokens"],
        "vocabSize": tok.get_vocab_size(),
        "gameRepeat": args.gameRepeat,
        "seconds": round(time.time() - t0, 1),
    }
    (outDir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[prep] done:", json.dumps(meta), flush=True)
    if trainW.count < args.targetTokens:
        print("[prep] 注意：可用语料不足目标，需增加 parquet 分片", flush=True)


if __name__ == "__main__":
    main()
