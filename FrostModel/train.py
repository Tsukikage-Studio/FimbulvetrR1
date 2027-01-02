# -*- coding: utf-8 -*-
"""FrostMol pretraining main loop: bf16 mixed precision + AdamW + cosine schedule + gradient accumulation + checkpoint resume."""
import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import cast

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.compileUtil import compileModel
from src.data import BinDataset
from src.model import Block, FrostModel, ModelConfig, PRESETS, presetConfig


def stateDict(model):
    # torch.compile wraps the module and prefixes state_dict keys with
    # "_orig_mod."; always serialize the underlying module so checkpoints
    # stay loadable by plain FrostModel (resume / SFT / GGUF export).
    return getattr(model, "_orig_mod", model).state_dict()


def captureRng():
    """Save CPU/CUDA/numpy RNG state so resume continues the exact sample order."""
    state: dict[str, object] = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restoreRng(state):
    if not state:
        return
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def pickResumeCkpt(outDir, maxSteps):
    """Pick the highest-step checkpoint in outDir for --autoResume.

    Returns (path, step, finished); finished=True means a checkpoint already
    reached the end of the target budget, so a restarted run should exit 0.
    """
    candidates = []
    for name in ("latest.pt", "best.pt", "final.pt"):
        p = outDir / name
        if not p.is_file():
            continue
        try:
            ck = torch.load(str(p), map_location="cpu", weights_only=False)
            step = int(ck.get("step", -1))
        except Exception as e:
            print("[train] ignore unreadable checkpoint %s: %s" % (p, e), flush=True)
            continue
        candidates.append((step, name, p))
    if not candidates:
        return None, -1, False
    def ckptSortKey(item):
        return item[0], item[1]

    candidates.sort(key=ckptSortKey)
    step, _, p = candidates[-1]
    return p, step, step >= maxSteps - 1


def getLr(step, maxSteps, warmup, maxLr, minLr, sched="cosine", wsdDecayFrac=0.2):
    if step < warmup:
        return maxLr * (step + 1) / max(1, warmup)
    if step >= maxSteps:
        return minLr
    if sched == "wsd":
        # Warmup-Stable-Decay: hold maxLr until the last decay fraction of
        # the run, then decay linearly to minLr.
        decaySteps = max(1, int(round(maxSteps * wsdDecayFrac)))
        decayStart = max(1, maxSteps - decaySteps)
        if step < decayStart:
            return maxLr
        ratio = (step - decayStart) / max(1, decaySteps)
        return maxLr + (minLr - maxLr) * ratio
    ratio = (step - warmup) / max(1, maxSteps - warmup)
    return minLr + 0.5 * (maxLr - minLr) * (1.0 + math.cos(math.pi * ratio))


@torch.no_grad()
def evalLoss(model, valDs, batchSize, seqLen, device, iters, evalWindows=0):
    model.eval()
    if evalWindows > 0:
        # Fixed non-overlapping head windows of val.bin: deterministic across
        # steps/runs/seeds so A/B comparisons see only training noise. The
        # full-val canonical number stays with evalModel.py --mode ppl.
        nWindows = min(evalWindows, max(0, valDs.n - 1) // seqLen)
        if nWindows == 0:
            raise SystemExit("val.bin 太小，无法切出 %d 个窗口 (seqLen=%d)" % (evalWindows, seqLen))
        total = 0.0
        totalBatches = 0
        for start in range(0, nWindows, batchSize):
            count = min(batchSize, nWindows - start)
            chunks = np.stack([
                valDs.arr[(start + i) * seqLen:(start + i + 1) * seqLen + 1].astype(np.int64)
                for i in range(count)
            ])
            x = torch.from_numpy(np.ascontiguousarray(chunks[:, :-1])).to(device)
            y = torch.from_numpy(np.ascontiguousarray(chunks[:, 1:])).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, loss = model(x, y)
            # Equal token counts per full batch: weight the tail batch by count
            # so the result is the exact mean NLL of the fixed window set.
            total += float(loss) * count
            totalBatches += count
        model.train()
        return total / max(1, totalBatches)
    total = 0.0
    for _ in range(iters):
        x, y = valDs.sampleBatch(batchSize, seqLen, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            _, loss = model(x, y)
        total += float(loss)
    model.train()
    return total / max(1, iters)


def _toBool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError("无法解析为 bool: %r" % (v,))


def _coerce(current, value):
    # JSON already carries typed scalars; CLI --override strings are coerced
    # to the type of the current CLI default / config field.
    if isinstance(current, bool):
        return _toBool(value)
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(value, (list, tuple)):
        return ",".join(str(x) for x in value)
    return str(value)


def applyOverrides(cfg, args, configJsonPath, overrides):
    """Apply --configJson then --override key=value to ModelConfig and train args.

    ModelConfig fields (vocabSize/nLayer/.../qkNorm) mutate cfg; every other
    key mutates the parsed argparse namespace (lr, wd, seqLen, betas...).
    CLI args are the base; configJson wins over CLI defaults; --override wins
    over both. Unknown keys raise instead of being silently ignored.
    """
    cfgKeys = set(cfg.toDict().keys())
    trainKeys = set(vars(args).keys()) - {"override", "configJson", "preset"}
    merged = []
    if configJsonPath:
        with open(configJsonPath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise SystemExit("--configJson 必须是 JSON 对象: %s" % configJsonPath)
        # Accept either flat {"lr": ...} or sectioned {"model": {...}, "train": {...}}.
        for section in ("overrides", "model", "train"):
            sub = data.get(section)
            if isinstance(sub, dict):
                merged.extend(sub.items())
        merged.extend((k, v) for k, v in data.items() if k not in ("overrides", "model", "train"))
    for item in overrides:
        if "=" not in item:
            raise SystemExit("--override 需要 key=value 形式: %r" % item)
        k, v = item.split("=", 1)
        merged.append((k.strip(), v))

    applied = {}
    for k, v in merged:
        if k in cfgKeys:
            cur = getattr(cfg, k)
            try:
                nv = _coerce(cur, v)
            except (TypeError, ValueError) as e:
                raise SystemExit("覆盖 %s=%r 失败: %s" % (k, v, e))
            setattr(cfg, k, nv)
            applied[k] = nv
        elif k in trainKeys:
            cur = getattr(args, k)
            try:
                nv = _coerce(cur, v)
            except (TypeError, ValueError) as e:
                raise SystemExit("覆盖 %s=%r 失败: %s" % (k, v, e))
            setattr(args, k, nv)
            applied[k] = nv
        else:
            raise SystemExit("未知覆盖键 %r（模型键: %s；训练键: %s）" % (
                k, ", ".join(sorted(cfgKeys)), ", ".join(sorted(trainKeys))))
    # Structural sanity checks so a bad shape fails before allocating GPU memory.
    cfg = ModelConfig(**cfg.toDict())
    if cfg.nEmbd % cfg.nHead != 0:
        raise SystemExit("nEmbd=%d 不能被 nHead=%d 整除" % (cfg.nEmbd, cfg.nHead))
    if cfg.nHeadKv <= 0 or cfg.nHead % cfg.nHeadKv != 0:
        raise SystemExit("nHead=%d 必须是 nHeadKv=%d 的正整数倍" % (cfg.nHead, cfg.nHeadKv))
    if args.seqLen <= 0 or args.seqLen > cfg.ctxLen:
        raise SystemExit("seqLen=%d 必须在 1..ctxLen=%d（用 --override ctxLen=... 调整）" % (
            args.seqLen, cfg.ctxLen))
    return cfg, args, applied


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
    ap.add_argument("--sched", choices=["cosine", "wsd"], default="cosine",
                    help="learning-rate schedule: cosine decay or WSD (warmup-stable-decay)")
    ap.add_argument("--wsdDecayFrac", type=float, default=0.2,
                    help="WSD: fraction of maxSteps used for the final linear decay")
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--evalEvery", type=int, default=500)
    ap.add_argument("--evalIters", type=int, default=8)
    ap.add_argument("--saveEvery", type=int, default=500)
    ap.add_argument("--logEvery", type=int, default=20)
    ap.add_argument("--noCompile", action="store_true",
                    help="disable torch.compile (e.g. for debugging)")
    ap.add_argument("--gradCheckpoint", action="store_true",
                    help="activation checkpointing per block (frees per-layer score memory at ~30%% recompute)")
    ap.add_argument("--evalWindows", type=int, default=32,
                    help="fixed head windows of val.bin for in-loop eval; 0 = legacy random sampling (--evalIters)")
    ap.add_argument("--configJson", default="",
                    help="JSON file of model/train overrides (flat or {model,train,overrides})")
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE",
                    help="override a ModelConfig field or train hyperparameter (repeatable)")
    ap.add_argument("--expId", default="",
                    help="experiment id: append metrics.jsonl under outDir")
    ap.add_argument("--betas", default="0.9,0.95",
                    help="AdamW betas as two comma-separated floats")
    ap.add_argument("--benchSteps", type=int, default=0,
                    help=">0: run only this many steps for a throughput/memory benchmark, write outDir/bench.json")
    ap.add_argument("--resume", default="",
                    help="explicit checkpoint .pt to resume from (model + optimizer + RNG)")
    ap.add_argument("--autoResume", action="store_true",
                    help="automatically continue from the highest-step checkpoint in outDir")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="default",
                    help="model size preset defined in src/model.py (default / 300m-deep)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    cfg = presetConfig(args.preset)
    cfg, args, appliedOverrides = applyOverrides(cfg, args, args.configJson, args.override)

    try:
        betas = tuple(float(x) for x in str(args.betas).split(","))
    except ValueError:
        raise SystemExit("--betas 需要两个逗号分隔浮点数: %r" % (args.betas,))
    if len(betas) != 2:
        raise SystemExit("--betas 需要两个逗号分隔浮点数: %r" % (args.betas,))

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
    metricsPath = (outDir / "metrics.jsonl") if args.expId else None

    def logMetric(rec):
        # Append-only JSONL experiment log: one line per train/val/final
        # event, so runExp.py and later analysis never parse stdout logs.
        if metricsPath is None:
            return
        rec = dict(rec)
        rec.setdefault("time", time.strftime("%Y-%m-%dT%H:%M:%S"))
        rec.setdefault("expId", args.expId)
        with open(metricsPath, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if appliedOverrides:
        print("[train] overrides: %s" % ", ".join("%s=%s" % (k, v) for k, v in appliedOverrides.items()), flush=True)

    model = FrostModel(cfg).to(device)
    nParams = model.numParams()
    for blk in model.blocks:
        cast(Block, blk).gradCheckpoint = bool(args.gradCheckpoint)
    print("[train] preset=%s model: layers=%d dim=%d ffn=%d vocab=%d qkNorm=%d params=%.2fM device=%s gradCheckpoint=%d" % (
        args.preset, cfg.nLayer, cfg.nEmbd, cfg.nFfn, cfg.vocabSize, 1 if cfg.qkNorm else 0,
        nParams / 1e6, device, 1 if args.gradCheckpoint else 0), flush=True)

    decay, noDecay = [], []
    for _, p in model.named_parameters():
        (decay if p.dim() >= 2 else noDecay).append(p)
    optimizer = buildOptimizer(decay, noDecay, args.lr, args.wd, device, betas)
    if optimizer is None:
        # Fallback path: fused AdamW unavailable (older torch or non-CUDA
        # build); use the standard foreach implementation instead.
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.wd}, {"params": noDecay, "weight_decay": 0.0}],
            lr=args.lr, betas=betas, eps=1e-8,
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
    rngState = None
    resumePath = args.resume
    if args.autoResume and not resumePath:
        resumePath, ckStep, finished = pickResumeCkpt(outDir, maxSteps)
        if finished:
            print("[train] --autoResume: 已有 checkpoint 完成 maxSteps=%d，无需重启" % maxSteps, flush=True)
            return
        if resumePath is not None:
            print("[train] --autoResume selected %s (step=%d)" % (resumePath, ckStep), flush=True)
    if resumePath:
        ck = torch.load(resumePath, map_location="cpu", weights_only=False)
        ckCfg = ModelConfig(**ck["config"])
        if ckCfg.toDict() != cfg.toDict():
            raise SystemExit("[train] --resume checkpoint 配置与 --preset %s 不一致: %s" % (args.preset, ckCfg.toDict()))
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        startStep = int(ck["step"]) + 1
        tokensSeen = int(ck.get("tokensSeen", startStep * tokensPerStep))
        bestVal = float(ck.get("bestVal", 1e9))
        rngState = ck.get("rng")
        prevArgs = ck.get("args") or {}
        diffKeys = [k for k in ("seqLen", "microBatch", "gradAccum", "targetTokens", "maxSteps",
                                "lr", "minLr", "warmup", "sched", "wsdDecayFrac", "seed")
                    if k in prevArgs and prevArgs[k] != vars(args).get(k)]
        if diffKeys:
            print("[train] WARN 续训超参与 checkpoint 不同: %s" % ", ".join(
                "%s %s->%s" % (k, prevArgs[k], vars(args).get(k)) for k in diffKeys), flush=True)
        print("[train] resumed from %s at step %d (tokens=%dM)" % (resumePath, startStep, tokensSeen // 1_000_000), flush=True)

    if args.benchSteps > 0:
        maxSteps = startStep + args.benchSteps
        print("[train] bench mode: %d steps -> maxSteps=%d" % (args.benchSteps, maxSteps), flush=True)

    # Compile AFTER resume-state loading: loading into a compiled wrapper
    # would need "_orig_mod."-prefixed keys. Compile runs the regular
    # transformer stack as fused kernels, typically 15-30% faster on CUDA.
    # compileModel degrades to eager when Triton is unavailable (Windows).
    model = compileModel(model, device, not args.noCompile, "train")

    def saveCkpt(name, lastStep):
        ck = {
            "model": stateDict(model),
            "optimizer": optimizer.state_dict(),
            "step": lastStep,
            "tokensSeen": tokensSeen,
            "config": cfg.toDict(),
            "bestVal": bestVal,
            "args": vars(args),
            "rng": captureRng(),
        }
        tmp = outDir / (name + ".tmp")
        torch.save(ck, tmp)
        os.replace(tmp, outDir / name)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    restoreRng(rngState)
    model.train()
    t0 = time.time()
    benchT0 = time.perf_counter()
    lastLog = t0
    logTokens = tokensSeen
    runLoss = 0.0
    runCount = 0
    step = startStep
    stepTimes = []
    try:
        while step < maxSteps:
            tStep = time.perf_counter()
            lr = getLr(step, maxSteps, args.warmup, args.lr, args.minLr, args.sched, args.wsdDecayFrac)
            for g in optimizer.param_groups:
                g["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.gradAccum):
                x, y = trainDs.sampleBatch(args.microBatch, args.seqLen, device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    _, loss = model(x, y)
                (loss / args.gradAccum).backward()
                runLoss += float(loss.detach())
                runCount += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            optimizer.step()
            if args.benchSteps > 0:
                stepTimes.append(time.perf_counter() - tStep)
            step += 1
            tokensSeen += tokensPerStep

            if step % args.logEvery == 0 or step == 1:
                now = time.time()
                dt = max(now - lastLog, 1e-6)
                tokPerSec = (tokensSeen - logTokens) / dt
                etaH = (maxSteps - step) * tokensPerStep / max(tokPerSec, 1e-6) / 3600.0
                # runLoss accumulates raw micro losses over the whole window
                # since the last log (logging happens every logEvery steps),
                # so the reported value is the mean microbatch loss.
                lossNow = runLoss / max(runCount, 1)
                print("[step %d/%d] loss %.4f lr %.2e tok/s %.0f elapsed %.0fmin eta %.1fh" % (
                    step, maxSteps, lossNow, lr, tokPerSec, (now - t0) / 60.0, etaH), flush=True)
                logMetric({"type": "train", "step": step, "loss": round(lossNow, 5),
                           "lr": lr, "tokPerSec": round(tokPerSec, 1), "tokensSeen": tokensSeen,
                           "elapsedMin": round((now - t0) / 60.0, 2)})
                lastLog = now
                logTokens = tokensSeen
                runLoss = 0.0
                runCount = 0

            if step % args.evalEvery == 0 and args.benchSteps <= 0:
                v = evalLoss(model, valDs, args.microBatch, args.seqLen, device, args.evalIters, args.evalWindows)
                flag = ""
                if v < bestVal:
                    bestVal = v
                    saveCkpt("best.pt", step - 1)
                    flag = " *best*"
                print("[val ] step %d loss %.4f ppl %.1f%s" % (step, v, math.exp(min(v, 20)), flag), flush=True)
                logMetric({"type": "val", "step": step, "nll": round(v, 5),
                           "ppl": round(math.exp(min(v, 20)), 3), "flag": flag.strip(),
                           "evalWindows": args.evalWindows, "evalIters": args.evalIters})

            if step % args.saveEvery == 0 and args.benchSteps <= 0:
                saveCkpt("latest.pt", step - 1)

        if args.benchSteps > 0:
            benchElapsed = time.perf_counter() - benchT0
            tokS = [tokensPerStep / max(dt, 1e-9) for dt in stepTimes]
            maxMemMb = float(torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else 0.0
            stepTokPerSec = {
                "median": round(statistics.median(tokS), 1),
                "mean": round(sum(tokS) / len(tokS), 1),
                "min": round(min(tokS), 1),
                "max": round(max(tokS), 1),
            }
            bench = {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "preset": args.preset,
                "model": cfg.toDict(),
                "tokensPerStep": tokensPerStep,
                "seqLen": args.seqLen,
                "microBatch": args.microBatch,
                "gradAccum": args.gradAccum,
                "steps": len(stepTimes),
                "elapsedSec": round(benchElapsed, 3),
                "stepTokPerSec": stepTokPerSec,
                "maxMemoryMb": round(maxMemMb, 1),
                "overrides": appliedOverrides,
            }
            with open(outDir / "bench.json", "w", encoding="utf-8") as f:
                json.dump(bench, f, ensure_ascii=False, indent=2)
            print("[bench] steps=%d median=%.0f tok/s mean=%.0f tok/s maxMem=%.0f MB elapsed=%.1fs" % (
                len(stepTimes), stepTokPerSec["median"], stepTokPerSec["mean"],
                maxMemMb, benchElapsed), flush=True)
            return

        saveCkpt("final.pt", step - 1)
        logMetric({"type": "final", "step": step, "tokensSeen": tokensSeen,
                   "bestVal": bestVal, "elapsedMin": round((time.time() - t0) / 60.0, 2)})
        print("[train] finished at step %d, tokens=%.2fB, bestVal=%.4f" % (step, tokensSeen / 1e9, bestVal), flush=True)
    except KeyboardInterrupt:
        if args.benchSteps <= 0:
            saveCkpt("latest.pt", max(step - 1, 0))
        print("[train] interrupted, saved latest.pt at step %d" % step, flush=True)
        raise


def buildOptimizer(decay, noDecay, lr, wd, device, betas=(0.9, 0.95)):
    # fused=True runs the whole AdamW step as a single CUDA kernel (torch
    # >= 2.0) instead of many small per-parameter ops; fall back gracefully
    # when the torch build does not support it.
    try:
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": wd}, {"params": noDecay, "weight_decay": 0.0}],
            lr=lr, betas=betas, eps=1e-8,
            fused=(device.type == "cuda"),
        )
    except (TypeError, RuntimeError) as e:
        print("[train] fused AdamW unavailable (%s), using default optimizer" % e, flush=True)
        return None


if __name__ == "__main__":
    main()
