# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tsukikage-Studio / JingYiZhang
# Created: 2026-12-27
#
# DPO alignment training for FrostModel. The reference policy is a frozen
# copy of the SFT checkpoint; only the policy is optimized, so the implicit
# reward margin uses reference log-probs without maintaining a second
# optimizer state. Loss is computed over completion tokens only (prompt
# positions are masked) to match the reward signal users care about.
"""DPO alignment stage: fine-tune an SFT checkpoint on chosen/rejected pairs.

Preference data (JSONL with prompt / chosen / rejected) can be produced by
makePref.py. Checkpoints keep the same {"model", "config", "step"} layout as
sft.py so exportGguf.py / exportHf.py / evalModel.py load them unchanged.

Typical flow:
  python makePref.py --ckpt checkpoints/sft.pt --outDir data/pref
  python dpo.py --ckpt checkpoints/sft.pt --trainFile data/pref/train.jsonl --valFile data/pref/val.jsonl --out checkpoints/dpo.pt
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tok as tokUtil
from src.compileUtil import compileModel
from src.model import FrostModel, ModelConfig


def stateDict(model):
    # torch.compile wraps the module and prefixes state_dict keys with
    # "_orig_mod."; always serialize the underlying module so checkpoints
    # stay loadable by plain FrostModel (GGUF export path included).
    return getattr(model, "_orig_mod", model).state_dict()


def readJsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "prompt" in row and "chosen" in row and "rejected" in row:
                rows.append(row)
    return rows


def buildPrefExamples(tok, rows, seqLen, maxPrompt, maxReply):
    """Tokenize rows into (promptIds, chosenIds, rejectedIds), mirroring sft.py limits."""
    exs = []
    for row in rows:
        q = str(row["prompt"]).strip()
        chosen = str(row["chosen"]).strip()
        rejected = str(row["rejected"]).strip()
        if not q or not chosen or not rejected:
            continue
        prompt = "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n"
        pids = tok.encode(prompt, add_special_tokens=False).ids
        cids = tok.encode(chosen + "<|im_end|>", add_special_tokens=False).ids
        rids = tok.encode(rejected + "<|im_end|>", add_special_tokens=False).ids
        if len(pids) < 8 or len(cids) < 2 or len(rids) < 2:
            continue
        if len(pids) > maxPrompt or len(cids) > maxReply or len(rids) > maxReply:
            continue
        if len(pids) + len(cids) > seqLen or len(pids) + len(rids) > seqLen:
            continue
        exs.append((pids, cids, rids))
    return exs


def makePrefBatch(exs, idxs, padId):
    """Build a stacked batch: first len(idxs) rows are chosen, next are rejected.

    Targets are placed on the position BEFORE each completion token because
    FrostModel.forward does not shift targets internally. Rows are padded to
    a multiple of 64 so torch.compile sees a small fixed set of shapes.
    """
    maxLen = 1
    for i in idxs:
        p, c, r = exs[i]
        maxLen = max(maxLen, len(p) + len(c), len(p) + len(r))
    maxLen = ((maxLen + 63) // 64) * 64
    n = len(idxs)
    x = torch.full((2 * n, maxLen), padId, dtype=torch.long)
    y = torch.full((2 * n, maxLen), -100, dtype=torch.long)
    for row, i in enumerate(idxs):
        p, c, r = exs[i]
        for offset, comp in ((row, c), (n + row, r)):
            x[offset, :len(p)] = torch.tensor(p, dtype=torch.long)
            x[offset, len(p):len(p) + len(comp)] = torch.tensor(comp, dtype=torch.long)
            y[offset, len(p) - 1:len(p) - 1 + len(comp)] = torch.tensor(comp, dtype=torch.long)
    return x, y


def sequenceLogProbs(logits, targets):
    """Sum log-probs of masked target tokens per row.

    Computed as target logit minus logsumexp instead of materializing a full
    log-softmax tensor: same math, fewer elementwise passes over the vocab.
    """
    lf = logits.float()
    safe = targets.clamp(min=0)
    tgt = lf.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    lse = torch.logsumexp(lf, dim=-1)
    mask = (targets != -100).float()
    return ((tgt - lse) * mask).sum(dim=1)


def dpoLoss(piChosen, piRejected, refChosen, refRejected, beta=0.1):
    """Standard DPO loss; returns (loss, logits/margins, implicit accuracy)."""
    margins = beta * ((piChosen - piRejected) - (refChosen - refRejected))
    loss = -F.logsigmoid(margins).mean()
    return loss, margins.detach(), (margins > 0).float().mean().detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sft.pt", help="policy init / reference checkpoint")
    ap.add_argument("--refCkpt", default="", help="optional separate reference checkpoint (defaults to --ckpt)")
    ap.add_argument("--dataDir", default="data")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--trainFile", default="data/pref/train.jsonl")
    ap.add_argument("--valFile", default="data/pref/val.jsonl")
    ap.add_argument("--out", default="checkpoints/dpo.pt")
    ap.add_argument("--seqLen", type=int, default=1024)
    ap.add_argument("--maxPrompt", type=int, default=512)
    ap.add_argument("--maxReply", type=int, default=768)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--maxSteps", type=int, default=0, help="0 = epochs * stepsPerEpoch; >0 overrides for smoke runs")
    ap.add_argument("--microBatch", type=int, default=2)
    ap.add_argument("--gradAccum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--minLr", type=float, default=5e-8)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--evalEvery", type=int, default=50)
    ap.add_argument("--saveEvery", type=int, default=100)
    ap.add_argument("--noCompile", action="store_true",
                    help="disable torch.compile (e.g. for debugging)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    tok = tokUtil.loadTokenizer(args.tokenizer)
    eotId = tok.token_to_id("<|endoftext|>")

    trainPath = Path(args.trainFile)
    if not trainPath.exists():
        raise SystemExit("preference file not found: %s (run makePref.py first)" % trainPath)
    trainRows = readJsonl(trainPath)
    valRows = []
    valPath = Path(args.valFile)
    if valPath.exists():
        valRows = readJsonl(valPath)
    trainExs = buildPrefExamples(tok, trainRows, args.seqLen, args.maxPrompt, args.maxReply)
    valExs = buildPrefExamples(tok, valRows, args.seqLen, args.maxPrompt, args.maxReply)
    if not valExs:
        # Keep a small held-out slice so training logs a preference metric
        # even when only a single JSONL file was provided.
        nVal = max(1, len(trainExs) // 50)
        if len(trainExs) > nVal:
            valExs, trainExs = trainExs[-nVal:], trainExs[:-nVal]
    if len(trainExs) < 2:
        raise SystemExit("not enough usable preference examples: %d" % len(trainExs))
    print("[dpo] examples: train=%d val=%d (rows train=%d val=%d)" % (
        len(trainExs), len(valExs), len(trainRows), len(valRows)), flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    refPath = args.refCkpt if args.refCkpt else args.ckpt
    if Path(refPath).resolve() == Path(args.ckpt).resolve():
        refState = ck["model"]
    else:
        refCk = torch.load(refPath, map_location="cpu", weights_only=False)
        if ModelConfig(**refCk["config"]).toDict() != cfg.toDict():
            raise SystemExit("reference checkpoint config does not match policy checkpoint")
        refState = refCk["model"]
        print("[dpo] reference weights from %s" % refPath, flush=True)

    model = FrostModel(cfg).to(device)
    model.load_state_dict(ck["model"])
    print("[dpo] policy loaded %s (step %s)" % (args.ckpt, ck.get("step")), flush=True)
    ref = FrostModel(cfg).to(device)
    ref.load_state_dict(refState)
    ref.requires_grad_(False)
    ref.eval()

    # Compile AFTER loading weights so load_state_dict sees plain keys; same
    # rationale as train.py / sft.py. compileModel degrades to eager when
    # Triton is unavailable (Windows).
    model = compileModel(model, device, not args.noCompile, "dpo")

    decay, noDecay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 else noDecay).append(p)
    # fused=True runs the AdamW step as one CUDA kernel; on failure (older
    # torch / non-CUDA build) retry with the default implementation.
    try:
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.01}, {"params": noDecay, "weight_decay": 0.0}],
            lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
            fused=(device.type == "cuda"),
        )
    except (TypeError, RuntimeError) as e:
        print("[dpo] fused AdamW unavailable (%s), using default optimizer" % e, flush=True)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.01}, {"params": noDecay, "weight_decay": 0.0}],
            lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
        )

    stepsPerEpoch = max(1, len(trainExs) // (args.microBatch * args.gradAccum))
    maxSteps = args.maxSteps if args.maxSteps > 0 else stepsPerEpoch * args.epochs
    if args.maxSteps > 0:
        maxSteps = args.maxSteps

    def getLr(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        if step >= maxSteps:
            return args.minLr
        ratio = (step - args.warmup) / max(1, maxSteps - args.warmup)
        return args.minLr + 0.5 * (args.lr - args.minLr) * (1.0 + math.cos(math.pi * ratio))

    def refLogProbs(x, y):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = ref(x)
        return sequenceLogProbs(logits, y)

    @torch.no_grad()
    def evalPref():
        model.eval()
        totalLoss = 0.0
        totalMargin = 0.0
        totalAcc = 0.0
        total = 0
        for start in range(0, len(valExs), args.microBatch):
            idxs = list(range(start, min(start + args.microBatch, len(valExs))))
            x, y = makePrefBatch(valExs, idxs, eotId)
            x, y = x.to(device), y.to(device)
            refLp = refLogProbs(x, y)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(x)
            piLp = sequenceLogProbs(logits, y)
            b = len(idxs)
            loss, margins, acc = dpoLoss(
                piLp[:b], piLp[b:], refLp[:b], refLp[b:], args.beta)
            totalLoss += float(loss) * b
            totalMargin += float(margins.sum())
            totalAcc += float(acc) * b
            total += b
        model.train()
        return totalLoss / total, totalAcc / total, totalMargin / total

    def save(step):
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        torch.save({
            "model": stateDict(model), "config": cfg.toDict(),
            "step": step, "dpo": True, "dpoBeta": args.beta,
        }, tmp)
        os.replace(tmp, out)

    model.train()
    step = 0
    bestVal = 1e9
    t0 = time.time()
    order = list(range(len(trainExs)))
    batchSize = args.microBatch * args.gradAccum
    random.shuffle(order)
    cursor = 0
    try:
        while step < maxSteps:
            lr = getLr(step)
            for g in optimizer.param_groups:
                g["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            lossSum = 0.0
            marginSum = 0.0
            accSum = 0.0
            for _ in range(args.gradAccum):
                if cursor + args.microBatch > len(order):
                    random.shuffle(order)
                    cursor = 0
                idxs = order[cursor:cursor + args.microBatch]
                cursor += args.microBatch
                x, y = makePrefBatch(trainExs, idxs, eotId)
                x, y = x.to(device), y.to(device)
                refLp = refLogProbs(x, y)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model(x)
                piLp = sequenceLogProbs(logits, y)
                b = len(idxs)
                loss, margins, acc = dpoLoss(
                    piLp[:b], piLp[b:], refLp[:b], refLp[b:], args.beta)
                (loss / args.gradAccum).backward()
                lossSum += float(loss.detach()) / args.gradAccum
                marginSum += float(margins.mean()) / args.gradAccum
                accSum += float(acc) / args.gradAccum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 10 == 0 or step == 1:
                print("[dpo step %d/%d] loss %.4f acc %.2f margin %.4f lr %.2e elapsed %.0fs" % (
                    step, maxSteps, lossSum, accSum, marginSum, lr, time.time() - t0), flush=True)
            if step % args.evalEvery == 0:
                vLoss, vAcc, vMargin = evalPref()
                flag = ""
                if vLoss < bestVal:
                    bestVal = vLoss
                    save(step)
                    flag = " *best*"
                print("[dpo val] step %d loss %.4f acc %.2f margin %.4f%s" % (
                    step, vLoss, vAcc, vMargin, flag), flush=True)
            if step % args.saveEvery == 0:
                save(step)
        save(step)
        print("[dpo] done: steps=%d bestVal=%.4f -> %s" % (step, bestVal, args.out), flush=True)
    except KeyboardInterrupt:
        save(max(step, 1))
        print("[dpo] interrupted, saved at step %d" % step, flush=True)
        raise


if __name__ == "__main__":
    main()
