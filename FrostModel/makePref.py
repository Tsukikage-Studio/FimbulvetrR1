# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tsukikage-Studio / JingYiZhang
# Created: 2026-12-27
#
# Build preference pairs for DPO without an external human-preference corpus:
# each SFT-QA prompt uses its reference answer as "chosen" and an on-policy
# sample from the SFT checkpoint as "rejected". On-policy rejections keep the
# preference margin close to the model's own error distribution, which is what
# DPO is designed to correct; off-policy substitutions (e.g. random answers)
# would mostly teach format instead of response quality.
"""Generate DPO preference pairs (JSONL) from SFT QA data and an SFT checkpoint.

Output layout (under --outDir):
  train.jsonl  {"prompt": ..., "chosen": ..., "rejected": ..., "source": ...}
  val.jsonl    same schema, held out for DPO validation logging
  meta.json    generation parameters and accept/reject counters
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tok as tokUtil
from src.corpus import iterGamePairs
from src.model import FrostModel, ModelConfig
from sft import readAlpaca


def sampleToken(logits, temperature, topK, topP, gen):
    # Mirrors the engine's sampler semantics closely enough for preference
    # generation: greedy at temp<=0, otherwise temperature + top-k + top-p.
    if temperature <= 0:
        return int(logits.argmax())
    x = logits / temperature
    if topK > 0 and topK < x.numel():
        v, idx = torch.topk(x, topK)
        x = torch.full_like(x, float("-inf")).scatter(0, idx, v)
    probs = torch.softmax(x, dim=-1)
    if topP > 0 and topP < 1:
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=0)
        keep = (cum - sp) < topP
        keep[0] = True
        probs = torch.zeros_like(probs)
        probs.scatter_(0, si[keep], sp[keep])
    probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=gen).item())


@torch.no_grad()
def sampleReply(model, promptIds, maxNew, temperature, topK, topP, gen, device, stopIds):
    ids = list(promptIds)
    out = []
    ctx = model.cfg.ctxLen
    for _ in range(maxNew):
        x = torch.tensor([ids[-ctx:]], dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x)[0, -1]
        nxt = sampleToken(logits.float(), temperature, topK, topP, gen)
        if nxt in stopIds:
            break
        ids.append(nxt)
        out.append(nxt)
    return out


def decodeIds(tok, ids):
    # Self-trained BPE is byte-level with no HF byte decoder; decode through
    # the token-to-byte reverse map so JSONL stores readable UTF-8 text.
    return "".join(tokUtil.tokenStrToUtf8(tok.id_to_token(i)) for i in ids)


def collectCandidates(raw, tok, args, rng):
    """Return shuffled (source, question, answer) rows that fit the SFT limits."""
    rows = []
    alpacaPath = raw / "sft" / "train.csv"
    if alpacaPath.exists():
        a = readAlpaca(alpacaPath)
        rng.shuffle(a)
        for q, ans in a[:args.maxAlpaca]:
            rows.append(("alpaca", q, ans))
    gameRows = []
    for p in sorted((raw / "game").glob("*.csv")):
        gameRows.extend(iterGamePairs(p))
    rng.shuffle(gameRows)
    for q, ans in gameRows[:args.maxGame]:
        rows.append(("game", q, ans))
    rng.shuffle(rows)

    out = []
    for source, q, ans in rows:
        prompt = "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n"
        pids = tok.encode(prompt, add_special_tokens=False).ids
        cids = tok.encode(ans + "<|im_end|>", add_special_tokens=False).ids
        if len(pids) < 8 or len(cids) < 2:
            continue
        if len(pids) > args.maxPrompt or len(cids) > args.maxReply:
            continue
        if len(pids) + len(cids) > args.seqLen:
            continue
        out.append((source, q, ans, prompt, pids))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sft.pt", help="SFT checkpoint used as the rejection policy")
    ap.add_argument("--dataDir", default="data")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--outDir", default="data/pref")
    ap.add_argument("--numPairs", type=int, default=1000, help="number of accepted pairs to generate")
    ap.add_argument("--valCount", type=int, default=100)
    ap.add_argument("--maxAlpaca", type=int, default=40000)
    ap.add_argument("--maxGame", type=int, default=30000)
    ap.add_argument("--seqLen", type=int, default=1024)
    ap.add_argument("--maxPrompt", type=int, default=512)
    ap.add_argument("--maxReply", type=int, default=768)
    ap.add_argument("--maxNew", type=int, default=80, help="max new tokens per rejection sample")
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--topK", type=int, default=40)
    ap.add_argument("--topP", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = Path(args.dataDir) / "raw"
    tok = tokUtil.loadTokenizer(args.tokenizer)
    stopIds = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = FrostModel(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print("[pref] loaded %s (step %s) on %s" % (args.ckpt, ck.get("step"), device), flush=True)

    cands = collectCandidates(raw, tok, args, rng)
    print("[pref] candidates: %d (alpaca<=%d game<=%d)" % (len(cands), args.maxAlpaca, args.maxGame),
          flush=True)
    if len(cands) < args.numPairs:
        print("[pref] warning: only %d candidates for numPairs=%d" % (len(cands), args.numPairs),
              flush=True)

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    pairs = []
    skippedSame = 0
    skippedLong = 0
    t0 = time.time()
    for k, (source, q, ans, prompt, pids) in enumerate(cands):
        if len(pairs) >= args.numPairs:
            break
        outIds = sampleReply(model, pids, args.maxNew, args.temp, args.topK, args.topP, gen, device, stopIds)
        rejected = decodeIds(tok, outIds).strip()
        if not outIds or not rejected or rejected == ans.strip():
            skippedSame += 1
            continue
        if len(outIds) > args.maxReply or len(pids) + len(outIds) > args.seqLen:
            skippedLong += 1
            continue
        pairs.append({"prompt": q, "chosen": ans, "rejected": rejected, "source": source})
        if (len(pairs) % 50) == 0:
            print("[pref] %d/%d pairs (%.1fs)" % (len(pairs), args.numPairs, time.time() - t0), flush=True)

    if len(pairs) <= args.valCount:
        raise SystemExit("not enough pairs: %d (valCount=%d)" % (len(pairs), args.valCount))
    rng.shuffle(pairs)
    valPairs = pairs[:args.valCount]
    trainPairs = pairs[args.valCount:]

    outDir = Path(args.outDir)
    outDir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", trainPairs), ("val.jsonl", valPairs)):
        with open(outDir / name, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {
        "ckpt": args.ckpt, "seed": args.seed, "numPairs": len(pairs),
        "train": len(trainPairs), "val": len(valPairs),
        "skippedSame": skippedSame, "skippedLong": skippedLong,
        "maxNew": args.maxNew, "temp": args.temp, "topK": args.topK, "topP": args.topP,
        "seqLen": args.seqLen, "maxPrompt": args.maxPrompt, "maxReply": args.maxReply,
    }
    with open(outDir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[pref] done: train=%d val=%d skippedSame=%d skippedLong=%d elapsed=%.0fs -> %s" % (
        len(trainPairs), len(valPairs), skippedSame, skippedLong, time.time() - t0, outDir), flush=True)


if __name__ == "__main__":
    main()
