# -*- coding: utf-8 -*-
"""FrostMol 预训练主循环：bf16 混合精度 + AdamW + 余弦退火 + 梯度累积 + 断点续训。"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.data import BinDataset
from src.model import FrostModel, ModelConfig, PRESETS, presetConfig


def stateDict(model):
    # torch.compile wraps the module and prefixes state_dict keys with
    # "_orig_mod."; always serialize the underlying module so checkpoints
    # stay loadable by plain FrostModel (resume / SFT / GGUF export).
    return getattr(model, "_orig_mod", model).state_dict()


def getLr(step, maxSteps, warmup, maxLr, minLr):
    if step < warmup:
        return maxLr * (step + 1) / max(1, warmup)
    if step >= maxSteps:
        return minLr
    ratio = (step - warmup) / max(1, maxSteps - warmup)
    return minLr + 0.5 * (maxLr - minLr) * (1.0 + math.cos(math.pi * ratio))


@torch.no_grad()
def evalLoss(model, valDs, batchSize, seqLen, device, iters):
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = valDs.sampleBatch(batchSize, seqLen, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, loss = model(x, y)
        total += float(loss)
    model.train()
    return total / max(1, iters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokensDir", default="data/tokens")
    ap.add_argument("--outDir", default="checkpoints")
    ap.add_argument("--seqLen", type=int, default=1024)
    ap.add_argument("--microBatch", type=int, default=4)
    ap.add_argument("--gradAccum", type=int, default=8)
    ap.add_argument("--maxSteps", type=int, default=0, help="0 = 由 targetTokens 推算")
    ap.add_argument("--targetTokens", type=int, default=2_200_000_000)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--minLr", type=float, default=8e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--evalEvery", type=int, default=500)
    ap.add_argument("--evalIters", type=int, default=8)
    ap.add_argument("--saveEvery", type=int, default=500)
    ap.add_argument("--logEvery", type=int, default=20)
    ap.add_argument("--noCompile", action="store_true",
                    help="disable torch.compile (e.g. for debugging)")
    ap.add_argument("--resume", default="")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="default",
                    help="model size preset defined in src/model.py (default / 300m-deep)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        # Also enable TF32 for cuDNN kernels; enabling matmul alone leaves
        # cuDNN paths in strict fp32 and loses throughput for no practical
        # accuracy benefit in bf16 mixed-precision training.
        torch.backends.cudnn.allow_tf32 = True
    tokensDir = Path(args.tokensDir)
    outDir = Path(args.outDir)
    outDir.mkdir(parents=True, exist_ok=True)

    cfg = presetConfig(args.preset)
    model = FrostModel(cfg).to(device)
    nParams = model.numParams()
    print("[train] preset=%s model: layers=%d dim=%d ffn=%d vocab=%d qkNorm=%d params=%.2fM device=%s" % (
        args.preset, cfg.nLayer, cfg.nEmbd, cfg.nFfn, cfg.vocabSize, 1 if cfg.qkNorm else 0,
        nParams / 1e6, device), flush=True)

    decay, noDecay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 else noDecay).append(p)
    optimizer = buildOptimizer(decay, noDecay, args.lr, args.wd, device)
    if optimizer is None:
        # Fallback path: fused AdamW unavailable (older torch or non-CUDA
        # build); use the standard foreach implementation instead.
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.wd}, {"params": noDecay, "weight_decay": 0.0}],
            lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
        )

    trainDs = BinDataset(tokensDir / "train.bin")
    valDs = BinDataset(tokensDir / "val.bin")
    print("[train] tokens: train=%dM val=%dM" % (trainDs.n // 1_000_000, valDs.n // 1_000_000), flush=True)

    tokensPerStep = args.microBatch * args.gradAccum * args.seqLen
    maxSteps = args.maxSteps if args.maxSteps > 0 else max(1, args.targetTokens // tokensPerStep)
    print("[train] tokensPerStep=%d maxSteps=%d (~%.2fB tokens)" % (tokensPerStep, maxSteps, maxSteps * tokensPerStep / 1e9), flush=True)

    startStep = 0
    tokensSeen = 0
    bestVal = 1e9
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        ckCfg = ModelConfig(**ck["config"])
        if ckCfg.toDict() != cfg.toDict():
            raise SystemExit("[train] --resume checkpoint 配置与 --preset %s 不一致: %s" % (args.preset, ckCfg.toDict()))
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        startStep = int(ck["step"]) + 1
        tokensSeen = int(ck.get("tokensSeen", startStep * tokensPerStep))
        bestVal = float(ck.get("bestVal", 1e9))
        print("[train] resumed from %s at step %d (tokens=%dM)" % (args.resume, startStep, tokensSeen // 1_000_000), flush=True)

    # Compile AFTER resume-state loading: loading into a compiled wrapper
    # would need "_orig_mod."-prefixed keys. Compile runs the regular
    # transformer stack as fused kernels, typically 15-30% faster on CUDA.
    if device.type == "cuda" and not args.noCompile:
        try:
            model = torch.compile(model)
            print("[train] torch.compile enabled", flush=True)
        except Exception as e:
            print("[train] torch.compile unavailable, running eager: %s" % e, flush=True)

    def saveCkpt(name, lastStep):
        ck = {
            "model": stateDict(model),
            "optimizer": optimizer.state_dict(),
            "step": lastStep,
            "tokensSeen": tokensSeen,
            "config": cfg.toDict(),
            "bestVal": bestVal,
            "args": vars(args),
        }
        tmp = outDir / (name + ".tmp")
        torch.save(ck, tmp)
        os.replace(tmp, outDir / name)

    model.train()
    t0 = time.time()
    lastLog = t0
    logTokens = tokensSeen
    runLoss = 0.0
    runCount = 0
    step = startStep
    try:
        while step < maxSteps:
            lr = getLr(step, maxSteps, args.warmup, args.lr, args.minLr)
            for g in optimizer.param_groups:
                g["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.gradAccum):
                x, y = trainDs.sampleBatch(args.microBatch, args.seqLen, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, loss = model(x, y)
                (loss / args.gradAccum).backward()
                runLoss += float(loss) / args.gradAccum
                runCount += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            step += 1
            tokensSeen += tokensPerStep

            if step % args.logEvery == 0 or step == 1:
                now = time.time()
                dt = max(now - lastLog, 1e-6)
                tokPerSec = (tokensSeen - logTokens) / dt
                etaH = (maxSteps - step) * tokensPerStep / max(tokPerSec, 1e-6) / 3600.0
                print("[step %d/%d] loss %.4f lr %.2e tok/s %.0f elapsed %.0fmin eta %.1fh" % (
                    step, maxSteps, runLoss / max(runCount, 1), lr, tokPerSec, (now - t0) / 60.0, etaH), flush=True)
                lastLog = now
                logTokens = tokensSeen
                runLoss = 0.0
                runCount = 0

            if step % args.evalEvery == 0:
                v = evalLoss(model, valDs, args.microBatch, args.seqLen, device, args.evalIters)
                flag = ""
                if v < bestVal:
                    bestVal = v
                    saveCkpt("best.pt", step - 1)
                    flag = " *best*"
                print("[val ] step %d loss %.4f ppl %.1f%s" % (step, v, math.exp(min(v, 20)), flag), flush=True)

            if step % args.saveEvery == 0:
                saveCkpt("latest.pt", step - 1)

        saveCkpt("final.pt", step - 1)
        print("[train] finished at step %d, tokens=%.2fB, bestVal=%.4f" % (step, tokensSeen / 1e9, bestVal), flush=True)
    except KeyboardInterrupt:
        saveCkpt("latest.pt", max(step - 1, 0))
        print("[train] interrupted, saved latest.pt at step %d" % step, flush=True)
        raise


def buildOptimizer(decay, noDecay, lr, wd, device):
    # fused=True runs the whole AdamW step as a single CUDA kernel (torch
    # >= 2.0) instead of many small per-parameter ops; fall back gracefully
    # when the torch build does not support it.
    try:
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": wd}, {"params": noDecay, "weight_decay": 0.0}],
            lr=lr, betas=(0.9, 0.95), eps=1e-8,
            fused=(device.type == "cuda"),
        )
    except (TypeError, RuntimeError) as e:
        print("[train] fused AdamW unavailable (%s), using default optimizer" % e, flush=True)
        return None


if __name__ == "__main__":
    main()
