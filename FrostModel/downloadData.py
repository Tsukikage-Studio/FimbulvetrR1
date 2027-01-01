# -*- coding: utf-8 -*-
"""Download FrostMol training corpus from ModelScope into data/raw/.

Downloads by default:
  - the first N cci2 parquet shards of chinese-fineweb-edu (default 3, ~2.7GB)
  - mushaoshuai/game_strategy game-strategy QA (source.csv / test.csv)
  - train.csv from AI-ModelScope/alpaca-gpt4-data-zh (for SFT)
"""
import argparse
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://www.modelscope.cn/datasets/{repo}/resolve/master/{path}"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) FrostModel/0.1"


def download(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print("[skip] %s (%d MB)" % (dest, dest.stat().st_size >> 20), flush=True)
        return
    part = dest.with_name(dest.name + ".part")
    print("[get ] %s" % url, flush=True)
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        lastReport = 0
        while True:
            buf = r.read(1 << 20)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
            if got - lastReport >= (64 << 20):
                lastReport = got
                speed = got / 1048576 / max(time.time() - t0, 0.1)
                if total:
                    print("    %d / %d MB (%.0f%%) %.1f MB/s" % (got >> 20, total >> 20, 100.0 * got / total, speed), flush=True)
                else:
                    print("    %d MB %.1f MB/s" % (got >> 20, speed), flush=True)
    if total and part.stat().st_size != total:
        raise RuntimeError("下载不完整: %s (%d/%d)" % (part, part.stat().st_size, total))
    part.replace(dest)
    print("[done] %s (%d MB, %.0fs)" % (dest, dest.stat().st_size >> 20, time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataDir", default="data")
    ap.add_argument("--shards", type=int, default=3, help="cci2 parquet 分片数")
    ap.add_argument("--skipGame", action="store_true")
    ap.add_argument("--skipSft", action="store_true")
    args = ap.parse_args()
    raw = Path(args.dataDir) / "raw"

    for i in range(args.shards):
        name = "cci2/%05d.parquet" % i
        download(BASE.format(repo="AI-ModelScope/chinese-fineweb-edu", path=name), raw / "cci2" / ("%05d.parquet" % i))

    if not args.skipGame:
        for name in ("source.csv", "test.csv"):
            download(BASE.format(repo="mushaoshuai/game_strategy", path=name), raw / "game" / name)

    if not args.skipSft:
        download(BASE.format(repo="AI-ModelScope/alpaca-gpt4-data-zh", path="train.csv"), raw / "sft" / "train.csv")

    print("download done.", flush=True)


if __name__ == "__main__":
    main()
