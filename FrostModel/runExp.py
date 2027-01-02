# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tsukikage-Studio / JingYiZhang
# Created: 2026-12-28
"""Experiment runner for FrostModel: one experiment = experiments/<id>/.

Wraps train.py so every run gets an isolated directory containing:
  experiments/<id>/exp.json      run metadata (command, git head, note, exit)
  experiments/<id>/train.log     teed stdout/stderr
  experiments/<id>/metrics.jsonl appended by train.py (--expId)
  experiments/<id>/bench.json    only when --benchSteps is forwarded
  experiments/<id>/config.json   copy of --configJson when supplied
Checkpoints go to experiments/<id>/, never to the main checkpoints/ dir.

Usage:
  python runExp.py --id 114m-lr8e4 --note "lr sweep" -- \
      --preset default --targetTokens 30000000 --microBatch 4 --gradAccum 8 \
      --override lr=8e-4

Every argument after the runExp options is forwarded to train.py verbatim.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "train.py"


def gitHead():
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                      stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True, help="experiment id -> experiments/<id>/")
    ap.add_argument("--note", default="", help="free-form note stored in exp.json")
    ap.add_argument("--force", action="store_true", help="allow reusing a non-empty experiment dir")
    args, forwarded = ap.parse_known_args()
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    if not args.id or any(c in args.id for c in "/\\") or ".." in args.id:
        raise SystemExit("非法实验 id: %r" % args.id)
    expDir = ROOT / "experiments" / args.id
    expJson = expDir / "exp.json"
    resuming = "--resume" in forwarded or "--autoResume" in forwarded
    if expDir.exists() and any(expDir.iterdir()) and not (args.force or resuming):
        raise SystemExit("实验目录已存在: %s（用 --force 覆盖或 --resume/--autoResume 续训）" % expDir)
    expDir.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, str(TRAIN), "--outDir", str(expDir), "--expId", args.id] + forwarded
    prevMeta = {}
    if expJson.is_file():
        try:
            with open(expJson, "r", encoding="utf-8") as f:
                prevMeta = json.load(f)
        except Exception:
            prevMeta = {}
    meta = {
        "id": args.id,
        "note": args.note,
        "created": prevMeta.get("created", time.strftime("%Y-%m-%dT%H:%M:%S")),
        "cwd": str(ROOT),
        "python": sys.executable,
        "gitHead": gitHead(),
        "resume": resuming,
        "restarts": int(prevMeta.get("restarts", 0)) + (1 if prevMeta else 0),
        "initialCmd": prevMeta.get("initialCmd", cmd),
        "cmd": cmd,
        "forwardedArgs": forwarded,
    }
    # Copy --configJson into the experiment dir so the run stays reproducible
    # even if the original spec file is edited later.
    if "--configJson" in forwarded:
        idx = forwarded.index("--configJson")
        if idx + 1 < len(forwarded):
            src = Path(forwarded[idx + 1])
            if not src.is_absolute():
                src = ROOT / src
            if src.exists():
                shutil.copyfile(src, expDir / "config.json")
                meta["configJson"] = str(src)
    with open(expJson, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logPath = expDir / "train.log"
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    print("[runExp] id=%s -> %s" % (args.id, expDir), flush=True)
    print("[runExp] cmd: %s" % " ".join(cmd), flush=True)
    t0 = time.time()
    with open(logPath, "a", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", bufsize=1)
        for line in proc.stdout or ():
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        rc = proc.wait()
    meta["exitCode"] = rc
    meta["elapsedSec"] = round(time.time() - t0, 1)
    with open(expJson, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[runExp] exit=%d elapsed=%.1fs log=%s" % (rc, time.time() - t0, logPath), flush=True)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
