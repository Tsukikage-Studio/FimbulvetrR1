# -*- coding: utf-8 -*-
"""SFT: fine-tune pretrained weights on ChatML instruction data (alpaca Chinese + game QA), computing loss on responses only."""
import argparse
import csv
import math
import os
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tok as tokUtil
from src.compileUtil import compileModel
from src.corpus import iterGamePairs
from src.model import FrostModel, ModelConfig


def stateDict(model):
    # torch.compile wraps the module and prefixes state_dict keys with
    # "_orig_mod."; always serialize the underlying module so checkpoints
    # stay loadable by plain FrostModel (GGUF export path included).
    return getattr(model, "_orig_mod", model).state_dict()


def readAlpaca(path):
    pairs = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if "instruction" not in cols or "output" not in cols:
            raise RuntimeError("alpaca csv 列不符合预期: %s" % cols)
        for row in reader:
            ins = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if not ins or not out:
                continue
            q = ins + ("\n" + inp if inp else "")
            pairs.append((q, out))
    return pairs


def buildExamples(tok, pairs, seqLen, maxPrompt, maxReply):
    exs = []
    for q, a in pairs:
        prompt = "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n"
        reply = a + "<|im_end|>"
        pids = tok.encode(prompt, add_special_tokens=False).ids
        rids = tok.encode(reply, add_special_tokens=False).ids
        if len(pids) < 8 or len(rids) < 2:
            continue
        if len(pids) > maxPrompt or len(rids) > maxReply or len(pids) + len(rids) > seqLen:
            continue
        exs.append((pids, rids))
    return exs


def makeBatch(exs, idxs, padId):
    maxLen = max(len(exs[i][0]) + len(exs[i][1]) for i in idxs)
    # Pad each batch up to a multiple of 64 so torch.compile sees a small
    # fixed set of shapes instead of recompiling for every distinct batch
    # length (padding is harmless: pad positions carry label -100 and sit
    # after all real tokens under the causal mask).
    maxLen = ((maxLen + 63) // 64) * 64
    b = len(idxs)
    x = torch.full((b, maxLen), padId, dtype=torch.long)
    y = torch.full((b, maxLen), -100, dtype=torch.long)
    for r, i in enumerate(idxs):
        p, a = exs[i]
        x[r, :len(p)] = torch.tensor(p, dtype=torch.long)
        x[r, len(p):len(p) + len(a)] = torch.tensor(a, dtype=torch.long)
        # FrostModel.forward does NOT shift targets internally (pretrain feeds
        # y = tokens[1:]); place each answer token as the target of the
        # position BEFORE it, so the last prompt token learns a[0] and
        # a[-1] (<|im_end|>) becomes the target of the final answer token.
        # Input position len(p)+len(a)-1 stays masked (-100).
        y[r, len(p) - 1:len(p) - 1 + len(a)] = torch.tensor(a, dtype=torch.long)
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/pretrain.pt", help="预训练 checkpoint")
    ap.add_argument("--dataDir", default="data")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--out", default="checkpoints/sft.pt")
    ap.add_argument("--seqLen", type=int, default=1024)
    ap.add_argument("--maxPrompt", type=int, default=512)
    ap.add_argument("--maxReply", type=int, default=768)
    ap.add_argument("--maxAlpaca", type=int, default=40000)
    ap.add_argument("--maxGame", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--microBatch", type=int, default=2)
    ap.add_argument("--gradAccum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--minLr", type=float, default=3e-6)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--evalEvery", type=int, default=100)
    ap.add_argument("--saveEvery", type=int, default=200)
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
    raw = Path(args.dataDir) / "raw"
    tok = tokUtil.loadTokenizer(args.tokenizer)
    eotId = tok.token_to_id("<|endoftext|>")

    pairs = []
    alpacaPath = raw / "sft" / "train.csv"
    if alpacaPath.exists():
        a = readAlpaca(alpacaPath)
        random.shuffle(a)
        pairs += a[:args.maxAlpaca]
        print("[sft] alpaca pairs: %d (from %d)" % (min(len(a), args.maxAlpaca), len(a)), flush=True)
    gamePairs = []
    for p in sorted((raw / "game").glob("*.csv")):
        gamePairs += list(iterGamePairs(p))
    random.shuffle(gamePairs)
    pairs += gamePairs[:args.maxGame]
    print("[sft] game pairs: %d (from %d)" % (min(len(gamePairs), args.maxGame), len(gamePairs)), flush=True)

    exs = buildExamples(tok, pairs, args.seqLen, args.maxPrompt, args.maxReply)
    random.shuffle(exs)
    if len(exs) < 100:
        raise SystemExit("SFT 样本太少: %d" % len(exs))
    nVal = max(20, len(exs) // 50)
    valExs, trainExs = exs[:nVal], exs[nVal:]
    print("[sft] examples: train=%d val=%d" % (len(trainExs), len(valExs)), flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = FrostModel(cfg).to(device)
    model.load_state_dict(ck["model"])
    print("[sft] loaded %s (step %s)" % (args.ckpt, ck.get("step")), flush=True)

    # Compile AFTER checkpoint loading so load_state_dict sees plain keys;
    # same rationale as train.py (fused kernels, 15-30% typical speedup).
    # compileModel degrades to eager when Triton is unavailable (Windows).
    model = compileModel(model, device, not args.noCompile, "sft")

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
        print("[sft] fused AdamW unavailable (%s), using default optimizer" % e, flush=True)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.01}, {"params": noDecay, "weight_decay": 0.0}],
            lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
        )

    stepsPerEpoch = max(1, len(trainExs) // (args.microBatch * args.gradAccum))
    maxSteps = stepsPerEpoch * args.epochs

    def getLr(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        if step >= maxSteps:
            return args.minLr
        ratio = (step - args.warmup) / max(1, maxSteps - args.warmup)
        return args.minLr + 0.5 * (args.lr - args.minLr) * (1.0 + math.cos(math.pi * ratio))

    @torch.no_grad()
    def evalSft():
        model.eval()
        total = 0.0
        iters = 4
        for k in range(iters):
            idxs = random.sample(range(len(valExs)), min(args.microBatch, len(valExs)))
            x, y = makeBatch(valExs, idxs, eotId)
            x = x.to(device)
            y = y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, loss = model(x, y)
            total += float(loss)
        model.train()
        return total / iters

    def save(step):
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        # stateDict() strips the compiled wrapper so keys stay "_orig_mod."-free.
        torch.save({"model": stateDict(model), "config": cfg.toDict(), "step": step, "sft": True}, tmp)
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
            for m in range(args.gradAccum):
                if cursor + args.microBatch > len(order):
                    random.shuffle(order)
                    cursor = 0
                idxs = order[cursor:cursor + args.microBatch]
                cursor += args.microBatch
                x, y = makeBatch(trainExs, idxs, eotId)
                x = x.to(device)
                y = y.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, loss = model(x, y)
                (loss / args.gradAccum).backward()
                lossSum += float(loss) / args.gradAccum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 20 == 0 or step == 1:
                print("[sft step %d/%d] loss %.4f lr %.2e elapsed %.0fs" % (
                    step, maxSteps, lossSum, lr, time.time() - t0), flush=True)
            if step % args.evalEvery == 0:
                v = evalSft()
                flag = ""
                if v < bestVal:
                    bestVal = v
                    save(step)
                    flag = " *best*"
                print("[sft val] step %d loss %.4f%s" % (step, v, flag), flush=True)
            if step % args.saveEvery == 0:
                save(step)
        save(step)
        print("[sft] done: steps=%d bestVal=%.4f -> %s" % (step, bestVal, args.out), flush=True)
    except KeyboardInterrupt:
        save(max(step, 1))
        print("[sft] interrupted, saved at step %d" % step, flush=True)
        raise


if __name__ == "__main__":
    main()
