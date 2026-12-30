# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tsukikage-Studio / JingYiZhang
# Created: 2026-12-30
"""Compose experimental train.bin mixtures from the prepared corpus.

S2.5 data-mix screens reuse the prepared 2.2B corpus instead of re-running the
~20-minute prepareData pipeline. In the prepared bin the game tokens are stored
first (gameRepeat replays of pass-1 tokens), followed by the general stream;
this script slices both segments into a fresh tokens directory with a copy of
val.bin so train.py can point --tokensDir at it. Setting a small --totalTokens
with --gameFrac 0 gives a small general-only bin for multi-epoch experiments.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

CHUNK_BYTES = 64 * 1024 * 1024


def copyRange(srcFile, dstFile, byteOffset, byteLength):
    """Copy [byteOffset, byteOffset + byteLength) between open binary files."""
    srcFile.seek(byteOffset)
    remaining = byteLength
    while remaining > 0:
        buf = srcFile.read(min(CHUNK_BYTES, remaining))
        if not buf:
            raise SystemExit("unexpected EOF while copying %d bytes" % remaining)
        dstFile.write(buf)
        remaining -= len(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcDir", default="data/tokens")
    ap.add_argument("--outDir", required=True)
    ap.add_argument("--gameFrac", type=float, default=0.0,
                    help="fraction of output tokens taken from the game segment")
    ap.add_argument("--totalTokens", type=int, required=True)
    ap.add_argument("--noVal", action="store_true", help="skip copying val.bin")
    args = ap.parse_args()

    src = Path(args.srcDir)
    out = Path(args.outDir)
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    srcTrainTokens = int(meta["trainTokens"])
    gameTokens = int(meta.get("gameTokens", 0))
    generalTokens = int(meta.get("generalTokens", srcTrainTokens - gameTokens))
    if gameTokens + generalTokens != srcTrainTokens:
        raise SystemExit("meta layout mismatch: game %d + general %d != train %d" % (
            gameTokens, generalTokens, srcTrainTokens))

    total = int(args.totalTokens)
    if total <= 0:
        raise SystemExit("--totalTokens must be positive")
    if not 0.0 <= args.gameFrac <= 1.0:
        raise SystemExit("--gameFrac must be within [0, 1]")
    nGame = int(round(total * args.gameFrac))
    nGame = min(nGame, gameTokens)
    nGeneral = total - nGame
    if nGeneral > generalTokens:
        raise SystemExit("requested %d general tokens but corpus has %d" % (nGeneral, generalTokens))

    out.mkdir(parents=True, exist_ok=True)
    with open(src / "train.bin", "rb") as fin, open(out / "train.bin", "wb") as fout:
        if nGame > 0:
            copyRange(fin, fout, 0, nGame * 2)
        if nGeneral > 0:
            copyRange(fin, fout, gameTokens * 2, nGeneral * 2)
    if not args.noVal:
        shutil.copyfile(src / "val.bin", out / "val.bin")

    outMeta = {
        "kind": "mix",
        "source": str(src / "train.bin"),
        "trainTokens": total,
        "gameTokens": nGame,
        "generalTokens": nGeneral,
        "gameFrac": round(nGame / total, 6),
        "srcGameTokens": gameTokens,
        "srcGeneralOffsetTokens": gameTokens,
    }
    (out / "meta.json").write_text(json.dumps(outMeta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[mix] %s: train=%dM (game=%dM %.1f%% general=%dM) val=%s" % (
        out, total // 1_000_000, nGame // 1_000_000, 100.0 * nGame / total,
        nGeneral // 1_000_000, "copied" if not args.noVal else "skipped"), flush=True)


if __name__ == "__main__":
    main()
