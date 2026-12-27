# -*- coding: utf-8 -*-
"""数据管线 + 编码：清洗 / 质量过滤 / 去重 / 文档边界 → uint16 token bin。

文档级顺序：
  1) cleanText：统一换行，去控制符 / 零宽符，strip
  2) checkQuality：规则过滤（长度、乱码率、中文占比、无效符号率、重复行、
     重复 n-gram）——阈值见 src/quality.py，CLI 可覆盖
  3) 精确去重：blake2b-128 文档摘要集合（跨来源独立）
  4) 近似去重：MinHash-LSH（5-byte shingle、32 维签名、8 bands × 4 rows，
     签名相等比例 ≥ --nearThreshold 判重）
  5) 文档边界：每篇独立编码（不跨文档 BPE 合并），超过 --maxDocTokens 截断，
     末尾追加 <|endoftext|>；通用语料按摘要哈希确定性分给 val（文档级互斥，
     修掉旧版 val 文档同时出现在 train 的泄漏）

输出：data/tokens/train.bin + val.bin + meta.json（meta 增加管线统计）。
配比：游戏攻略 QA 先按 gameRepeat 轮写入（第一轮过滤/去重后缓存 token，
后续轮直接重放，保留领域配比），再灌入中文通用语料直到目标 token 数。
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
from src.dedup import ExactDedup, MinHashDeduper
from src.quality import DocStats, QualityConfig, checkQuality, cleanText, docDigest, valBucket


class BinWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "wb")
        self.count = 0

    def writeIds(self, ids):
        arr = np.asarray(ids, dtype=np.uint16)
        arr.tofile(self.f)
        self.count += int(arr.size)

    def writeRaw(self, raw, nTokens):
        self.f.write(raw)
        self.count += int(nTokens)

    def close(self):
        self.f.close()


def encodeBatch(tok, texts):
    """Encoding of a batch of cleaned documents; yields per-document ids."""
    for e in tok.encode_batch(texts, add_special_tokens=False):
        yield list(e.ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataDir", default="data")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--outDir", default="data/tokens")
    ap.add_argument("--targetTokens", type=int, default=2_200_000_000, help="train 目标 token 数")
    ap.add_argument("--valTokens", type=int, default=2_000_000, help="val token 上限")
    ap.add_argument("--valPermille", type=int, default=2,
                    help="按文档摘要哈希分给 val 的千分比（0=不切 val；文档级互斥）")
    ap.add_argument("--gameRepeat", type=int, default=3)
    ap.add_argument("--maxDocs", type=int, default=0, help="调试用：最多扫描多少篇通用源文档，0=不限")
    ap.add_argument("--maxDocTokens", type=int, default=4096, help="单篇文档 token 上限（超过截断，0=不限）")
    # --- pipeline (quality / dedup) switches; all ON by default -------------
    ap.add_argument("--minChars", type=int, default=50)
    ap.add_argument("--maxBadRatio", type=float, default=0.02)
    ap.add_argument("--minCjkRatio", type=float, default=0.02)
    ap.add_argument("--maxJunkRatio", type=float, default=0.40)
    ap.add_argument("--minUniqueLineRatio", type=float, default=0.5)
    ap.add_argument("--minUniqueNgramRatio", type=float, default=0.3)
    ap.add_argument("--nearThreshold", type=float, default=0.8)
    ap.add_argument("--nearSamples", type=int, default=128)
    ap.add_argument("--nearK", type=int, default=32)
    ap.add_argument("--nearBands", type=int, default=8)
    ap.add_argument("--noClean", action="store_true", help="关闭文本清洗")
    ap.add_argument("--noQuality", action="store_true", help="关闭规则质量过滤")
    ap.add_argument("--noDedup", action="store_true", help="关闭精确去重")
    ap.add_argument("--noNearDedup", action="store_true", help="关闭 MinHash 近似去重")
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

    cfgQ = QualityConfig(
        minChars=args.minChars,
        maxBadRatio=args.maxBadRatio,
        minCjkRatio=args.minCjkRatio,
        maxJunkRatio=args.maxJunkRatio,
        minUniqueLineRatio=args.minUniqueLineRatio,
        minUniqueNgramRatio=args.minUniqueNgramRatio,
    )
    doClean = not args.noClean
    doQuality = not args.noQuality
    valPermille = max(0, min(1000, args.valPermille))
    valCut = int(65536 * valPermille / 1000)

    def processDoc(rawText):
        """Apply cleaning + quality gate. Returns (cleaned, reason)."""
        if not doClean and not doQuality:
            return rawText, None
        cleaned, badRatio = cleanText(rawText)
        if not doQuality:
            return cleaned, None
        reason = checkQuality(cleaned, badRatio, cfgQ)
        if reason is not None:
            return None, reason
        return cleaned, None

    def makeDedupers():
        exact = None if args.noDedup else ExactDedup()
        near = None
        if not args.noNearDedup:
            near = MinHashDeduper(k=args.nearK, bands=args.nearBands, threshold=args.nearThreshold,
                                  samples=args.nearSamples)
        return exact, near

    def dedupCheck(digest, cleaned, exact, near, stats):
        """Returns (isDup, sig). On isDup=True the doc must be dropped."""
        if exact is not None and exact.contains(digest):
            stats.exactDup += 1
            return True, None
        sig = None
        if near is not None:
            sig = near.signature(cleaned)
            if near.isDuplicate(sig):
                stats.nearDup += 1
                return True, None
        return False, sig

    def dedupAccept(digest, sig, exact, near):
        if exact is not None:
            exact.add(digest)
        if near is not None:
            near.add(sig)

    def writeDoc(writer, ids, stats):
        """Document-boundary handling: truncate to maxDocTokens, append eot."""
        if args.maxDocTokens > 0 and len(ids) > args.maxDocTokens:
            ids = ids[: args.maxDocTokens]
            stats.truncated += 1
        ids.append(eotId)
        writer.writeIds(ids)
        stats.docTokensSum += len(ids)
        return len(ids)

    t0 = time.time()
    statsG = DocStats()  # general corpus counters
    statsGame = DocStats()
    stats = {"gameTokens": 0, "generalTokens": 0, "docs": 0}
    lastReport = t0

    def report(tag, st):
        nonlocal lastReport
        now = time.time()
        if now - lastReport >= 10:
            lastReport = now
            tot = trainW.count + valW.count
            print("[prep] %s train=%dM val=%dM (%.0f tok/s) docs=%d rej=%d dup=%d/%d" % (
                tag, trainW.count // 1_000_000, valW.count // 1_000_000,
                tot / max(now - t0, 1e-6), stats["docs"], sum(st.rejected.values()),
                st.exactDup, st.nearDup), flush=True)

    # ------------------------------------------------------------------
    # 1) 游戏攻略 QA：第一轮过滤/去重/编码，缓存 token 供后续轮重放
    # ------------------------------------------------------------------
    if gamePaths and args.gameRepeat > 0:
        exactGame, nearGame = makeDedupers()
        gameCache = bytearray()       # pass-1 accepted tokens (uint16 LE bytes)
        passTokens = 0
        batch = []

        def flushGame():
            nonlocal passTokens
            if not batch:
                return
            docIds = []
            for ids in encodeBatch(tok, batch):
                if args.maxDocTokens > 0 and len(ids) > args.maxDocTokens:
                    ids = ids[: args.maxDocTokens]
                    statsGame.truncated += 1
                ids.append(eotId)
                docIds.append(ids)
            flat = np.concatenate([np.asarray(ids, dtype=np.uint16) for ids in docIds])
            rawBytes = flat.tobytes()
            trainW.writeRaw(rawBytes, flat.size)
            gameCache.extend(rawBytes)
            passTokens += int(flat.size)
            statsGame.trainDocs += len(docIds)
            statsGame.docTokensSum += int(flat.size)
            batch.clear()

        for p in gamePaths:
            for rawText in iterGameDocs(p):
                statsGame.scanned += 1
                cleaned, reason = processDoc(rawText)
                if cleaned is None:
                    if reason is not None:
                        statsGame.reject(reason)
                    continue
                digest = docDigest(cleaned)
                dup, sig = dedupCheck(digest, cleaned, exactGame, nearGame, statsGame)
                if dup:
                    continue
                dedupAccept(digest, sig, exactGame, nearGame)
                statsGame.accepted += 1
                batch.append(cleaned)
                if len(batch) >= 128:
                    flushGame()
            report("game", statsGame)
        flushGame()
        if passTokens > 0:
            # Replay the accepted pass-1 tokens for the remaining repeats.
            for rep in range(1, args.gameRepeat):
                trainW.writeRaw(gameCache, passTokens)
            stats["gameTokens"] = passTokens * args.gameRepeat
            print("[prep] game pass 1/%d: +%dM tokens (scanned=%d accepted=%d rej=%d dup=%d+%d)" % (
                args.gameRepeat, passTokens // 1_000_000, statsGame.scanned, statsGame.accepted,
                sum(statsGame.rejected.values()), statsGame.exactDup, statsGame.nearDup), flush=True)
            if args.gameRepeat > 1:
                print("[prep] game replay x%d: total game %dM tokens" % (
                    args.gameRepeat - 1, stats["gameTokens"] // 1_000_000), flush=True)
        stats["docs"] = statsGame.accepted * args.gameRepeat

    # ------------------------------------------------------------------
    # 2) 中文通用语料：单遍过滤/去重/编码；摘要哈希划分 val/train
    # ------------------------------------------------------------------
    exactG, nearG = makeDedupers()
    generalDocs = iterParquetDocs(parquetPaths)
    batch = []  # list of (kind, text), kind in {"val", "train"}
    generalDone = False

    def flushGeneral():
        if not batch:
            return
        texts = [t for _, t in batch]
        kinds = [k for k, _ in batch]
        for kind, ids in zip(kinds, encodeBatch(tok, texts)):
            if args.maxDocTokens > 0 and len(ids) > args.maxDocTokens:
                ids = ids[: args.maxDocTokens]
                statsG.truncated += 1
            ids.append(eotId)
            if kind == "val":
                valW.writeIds(ids)
                statsG.valDocs += 1
            else:
                trainW.writeIds(ids)
                statsG.trainDocs += 1
                stats["generalTokens"] += len(ids)
            statsG.docTokensSum += len(ids)
        batch.clear()
    for rawText in generalDocs:
        if args.maxDocs and statsG.scanned >= args.maxDocs:
            break
        if generalDone:
            break
        statsG.scanned += 1
        cleaned, reason = processDoc(rawText)
        if cleaned is None:
            if reason is not None:
                statsG.reject(reason)
            continue
        digest = docDigest(cleaned)
        dup, sig = dedupCheck(digest, cleaned, exactG, nearG, statsG)
        if dup:
            continue
        if valCut > 0 and valBucket(digest) < valCut:
            if valW.count >= args.valTokens:
                # val quota reached: drop so the doc never leaks into train
                statsG.valOverflow += 1
                continue
            kind = "val"
        else:
            if trainW.count >= args.targetTokens:
                generalDone = True
                break
            kind = "train"
        dedupAccept(digest, sig, exactG, nearG)
        statsG.accepted += 1
        batch.append((kind, cleaned))
        if len(batch) >= 128:
            flushGeneral()
            report("general", statsG)
    flushGeneral()

    trainW.close()
    valW.close()
    stats["docs"] += statsG.valDocs + statsG.trainDocs
    gameDict = statsGame.toDict()
    gameDict["repeats"] = args.gameRepeat
    if args.gameRepeat > 1 and statsGame.accepted > 0:
        # trainDocs reflects every replay written into train.bin; avgDocTokens
        # stays the pass-1 per-document average already computed by toDict().
        gameDict["trainDocs"] = statsGame.accepted * args.gameRepeat
    meta = {
        "trainTokens": trainW.count,
        "valTokens": valW.count,
        "gameTokens": stats["gameTokens"],
        "generalTokens": stats["generalTokens"],
        "vocabSize": tok.get_vocab_size(),
        "gameRepeat": args.gameRepeat,
        "seconds": round(time.time() - t0, 1),
        "valPermille": valPermille,
        "maxDocTokens": args.maxDocTokens,
        "pipeline": {
            "clean": doClean,
            "quality": doQuality,
            "exactDedup": not args.noDedup,
            "nearDedup": not args.noNearDedup,
            "nearThreshold": args.nearThreshold,
            "nearK": args.nearK,
            "nearBands": args.nearBands,
            "thresholds": {
                "minChars": args.minChars,
                "maxBadRatio": args.maxBadRatio,
                "minCjkRatio": args.minCjkRatio,
                "maxJunkRatio": args.maxJunkRatio,
                "minUniqueLineRatio": args.minUniqueLineRatio,
                "minUniqueNgramRatio": args.minUniqueNgramRatio,
            },
            "general": statsG.toDict(),
            "game": gameDict,
        },
    }
    (outDir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[prep] done:", json.dumps(meta, ensure_ascii=False), flush=True)
    if trainW.count < args.targetTokens:
        print("[prep] 注意：过滤/去重/截断后可用语料不足目标，需增加 parquet 分片或放宽过滤阈值", flush=True)


if __name__ == "__main__":
    main()
