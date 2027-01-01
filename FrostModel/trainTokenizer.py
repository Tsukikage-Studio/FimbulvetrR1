# -*- coding: utf-8 -*-
"""Train a BPE tokenizer on a corpus sample (default vocab 32000).

The pretokenization rule is exactly identical to the Fimbulvetr C++ Tokenizer (see src/tok.py PRETOK_PATTERN).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tok as tokUtil
from src.corpus import iterGameDocs, iterParquetDocs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataDir", default="data")
    ap.add_argument("--out", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--maxChars", type=int, default=400_000_000)
    args = ap.parse_args()

    raw = Path(args.dataDir) / "raw"
    gamePaths = sorted((raw / "game").glob("*.csv"))
    parquetPaths = sorted((raw / "cci2").glob("*.parquet"))
    if not gamePaths and not parquetPaths:
        raise SystemExit("data/raw 下没有语料，先运行 python downloadData.py")

    stats = {"chars": 0, "docs": 0}
    lastTick = [time.time()]
    lineOpen = [False]

    def gen():
        for p in gamePaths:
            for d in iterGameDocs(p):
                stats["chars"] += len(d)
                stats["docs"] += 1
                tick()
                yield d
        endLine()
        print("[tok] game corpus done: docs=%d chars=%d" % (stats["docs"], stats["chars"]), flush=True)
        for d in iterParquetDocs(parquetPaths):
            stats["chars"] += len(d)
            stats["docs"] += 1
            tick()
            yield d
            if stats["chars"] >= args.maxChars:
                endLine()
                print("[tok] sample cap reached: docs=%d chars=%d" % (stats["docs"], stats["chars"]), flush=True)
                return

    def tick():
        """Refresh a short in-place progress line every 2 seconds (\\r returns to line start; line kept < 60 chars to avoid wrapping)."""
        now = time.time()
        if now - lastTick[0] >= 2:
            lastTick[0] = now
            msg = "[tok] %d%% chars=%dM docs=%d %.0fs" % (
                100 * stats["chars"] // max(args.maxChars, 1),
                stats["chars"] // 1_000_000, stats["docs"], now - t0)
            pad = " " * max(0, 60 - len(msg))
            sys.stdout.write("\r" + msg + pad)
            lineOpen[0] = True
            sys.stdout.flush()

    def endLine():
        if lineOpen[0]:
            sys.stdout.write("\n")
            sys.stdout.flush()
            lineOpen[0] = False

    t0 = time.time()
    tok = tokUtil.trainTokenizer(gen(), args.out, vocabSize=args.vocab)
    endLine()
    vocab = tok.get_vocab()
    print("[tok] done in %.1fs: vocab=%d docs=%d chars=%d -> %s" % (
        time.time() - t0, len(vocab), stats["docs"], stats["chars"], args.out), flush=True)


if __name__ == "__main__":
    main()
