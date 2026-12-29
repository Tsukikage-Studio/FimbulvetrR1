# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tsukikage-Studio / JingYiZhang
# Created: 2026-12-29
"""Frozen evaluation runner for the two S1.3 validation suites.

Suites (both evaluated with evalModel.evalPerplexity, full-val deterministic):
  newVal    data/tokens/val.bin            2.0M tokens, canonical main metric
  frozenVal experiments/frozen_val_912m.bin 1.63M tokens, cross-corpus anchor
            (exact token prefix of newVal: old 1796 docs + 361 extra docs)

Optional --gen adds the fixed-prompt greedy ChatML regression set.
Results go to JSON (checkpoints inside experiments/<id>/ update that dir's
eval.json; checkpoints/* go to experiments/baseline/eval_<stem>.json) and are
appended to experiments/eval_log.jsonl.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import evalModel as em
from src.model import FrostModel, ModelConfig


def resolvePath(p):
    p = Path(p)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (ROOT / p).resolve()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint .pt path")
    ap.add_argument("--id", default="", help="label for eval_log / default out dir")
    ap.add_argument("--out", default="", help="output JSON path (default derived from ckpt)")
    ap.add_argument("--newVal", default="data/tokens/val.bin")
    ap.add_argument("--frozenVal", default="experiments/frozen_val_912m.bin")
    ap.add_argument("--seqLen", type=int, default=1024)
    ap.add_argument("--batchSize", type=int, default=8)
    ap.add_argument("--gen", action="store_true", help="also run fixed-prompt greedy gen")
    ap.add_argument("--maxTokens", type=int, default=96)
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    args = ap.parse_args()

    ckptPath = resolvePath(args.ckpt)
    expId = args.id
    parts = ckptPath.parts
    if args.out:
        outPath = Path(args.out)
        if not outPath.is_absolute():
            outPath = (ROOT / outPath).resolve()
    elif "experiments" in parts:
        idx = parts.index("experiments")
        expDir = parts[idx + 1]
        outPath = Path(*parts[:idx + 2]) / "eval.json"
    else:
        outPath = ROOT / "experiments" / "baseline" / ("eval_%s.json" % ckptPath.stem)
    expId = expId or outPath.parent.name
    outPath.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(str(ckptPath), map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = FrostModel(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    print("[eval] ckpt=%s params=%.2fM config=%s" % (args.ckpt, model.numParams() / 1e6, cfg.toDict()), flush=True)

    result = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "id": expId,
        "ckpt": str(ckptPath),
        "config": cfg.toDict(),
        "seqLen": args.seqLen,
        "batchSize": args.batchSize,
        "suites": {},
    }
    for suite, valArg in (("newVal", args.newVal), ("frozenVal", args.frozenVal)):
        valPath = resolvePath(valArg)
        if not valPath.exists():
            raise SystemExit("val 文件不存在: %s" % valPath)
        t0 = time.time()
        nll, ppl, tokCount = em.evalPerplexity(model, str(valPath), args.seqLen, args.batchSize, device)
        dt = time.time() - t0
        result["suites"][suite] = {"val": valArg, "nll": round(nll, 5), "ppl": round(ppl, 3),
                                   "tokens": tokCount, "seconds": round(dt, 1)}
        print("[eval] %-9s nll=%.4f ppl=%.2f tokens=%d (%.0fs)" % (suite, nll, ppl, tokCount, dt), flush=True)

    if args.gen:
        from src import tok as tokUtil
        tok = tokUtil.loadTokenizer(str(resolvePath(args.tokenizer)))
        gens = []
        print("[gen] greedy decode, fixed prompt set:", flush=True)
        for p in em.PROMPTS:
            reply = em.greedyChat(model, tok, p, args.maxTokens, device)
            gens.append({"prompt": p, "reply": reply})
            print("-" * 40)
            print("P: %s" % p)
            print("A: %s" % reply)
        result["gen"] = gens

    outPath.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    logPath = ROOT / "experiments" / "eval_log.jsonl"
    logPath.parent.mkdir(parents=True, exist_ok=True)
    with open(logPath, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "time": result["created"], "id": expId, "ckpt": args.ckpt,
            "newValNll": result["suites"]["newVal"]["nll"],
            "newValPpl": result["suites"]["newVal"]["ppl"],
            "frozenValNll": result["suites"]["frozenVal"]["nll"],
            "frozenValPpl": result["suites"]["frozenVal"]["ppl"],
            "gen": bool(args.gen),
        }, ensure_ascii=False) + "\n")
    print("[eval] wrote %s" % outPath, flush=True)


if __name__ == "__main__":
    main()
