# -*- coding: utf-8 -*-
"""Evaluation suite for FrostModel checkpoints.

Three modes (can be combined):
  ppl     deterministic perplexity over the FULL val.bin (every window,
          non-overlapping, fixed order -> comparable across runs/versions)
  gen     greedy ChatML generation on a fixed prompt set (qualitative
          regression: same seed + same ckpt => identical output)
  lmeval  wrapper around lm-eval-harness (transformers backend on the
          HF-exported model), e.g. ceval/cmmlu Chinese benchmark subjects

Typical flow:
  python exportHf.py --ckpt checkpoints/sft.pt --out export/hf-sft
  python evalModel.py --ckpt checkpoints/sft.pt --mode ppl
  python evalModel.py --ckpt export/hf-sft --mode lmeval --tasks ceval-valid_computer_network
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tok as tokUtil
from src.model import FrostModel, ModelConfig


@torch.no_grad()
def evalPerplexity(model, valPath, seqLen, batchSize, device, maxWindows=0):
    # Walk val.bin front to back with non-overlapping windows. Unlike
    # train.py's random sampling this is deterministic; with maxWindows=0
    # every window is covered so numbers are comparable across checkpoints,
    # and with maxWindows>0 it is a fast sample (document the slice in logs).
    arr = np.memmap(str(valPath), dtype=np.uint16, mode="r")
    n = int(arr.shape[0])
    nWindows = max(0, n - 1) // seqLen
    if maxWindows > 0:
        nWindows = min(nWindows, maxWindows)
    if nWindows == 0:
        raise SystemExit("val.bin 太小: %d tokens" % n)
    totalNll = 0.0
    totalTok = 0
    model.eval()
    for start in range(0, nWindows, batchSize):
        count = min(batchSize, nWindows - start)
        chunks = np.stack([
            arr[(start + i) * seqLen:(start + i + 1) * seqLen + 1].astype(np.int64)
            for i in range(count)
        ])
        x = torch.from_numpy(np.ascontiguousarray(chunks[:, :-1])).to(device)
        y = torch.from_numpy(np.ascontiguousarray(chunks[:, 1:])).to(device)
        _, loss = model(x, y)
        # model returns mean NLL over the batch; reweight by token count so
        # the final number is the exact corpus-level average.
        totalNll += float(loss) * count * seqLen
        totalTok += count * seqLen
    ppl = float(np.exp(min(totalNll / totalTok, 20)))
    return totalNll / totalTok, ppl, totalTok


@torch.no_grad()
def greedyChat(model, tok, prompt, maxTokens, device):
    # Minimal ChatML greedy decode, mirroring Fimbulvetr main.cpp assembly.
    eotId = tok.token_to_id("<|endoftext|>")
    imEndId = tok.token_to_id("<|im_end|>")
    ids = tok.encode("<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n",
                     add_special_tokens=False).ids
    ids = [eotId] + ids
    ctx = model.cfg.ctxLen
    out = []
    for _ in range(maxTokens):
        window = ids[-ctx:]
        x = torch.tensor([window], dtype=torch.long, device=device)
        logits, _ = model(x, x)
        nxt = int(logits[0, -1].argmax())
        if nxt == imEndId or nxt == eotId:
            break
        out.append(nxt)
        ids.append(nxt)
    # Decode through tok.tokenStrToUtf8: the self-trained BPE is byte-level
    # and tokenizer.json has no byte-level decoder, so plain HF decode would
    # return mojibake like "ä»Ģä¹Ī" instead of proper Chinese text.
    return "".join(tokUtil.tokenStrToUtf8(tok.id_to_token(i)) for i in out)


PROMPTS = [
    "你好，介绍一下你自己",
    "王者荣耀里蔷薇珍宝阁换哪个皮肤好？",
    "什么是注意力机制？用一句话解释",
]


def runGen(model, tok, device, maxTokens):
    print("[gen] greedy decode, fixed prompt set:")
    for p in PROMPTS:
        reply = greedyChat(model, tok, p, maxTokens, device)
        print("-" * 40)
        print("P: %s" % p)
        print("A: %s" % reply)


def runLmEval(hfPath, tasks, batchSize, device):
    # lm-eval-harness with its HF backend; the directory must come from
    # exportHf.py. On a CPU-only box keep tasks narrow (single subject).
    try:
        from lm_eval.evaluator import simple_evaluate
    except ImportError:
        raise SystemExit("lm-eval 未安装: .venv/Scripts/pip.exe install lm-eval")
    modelArgs = "pretrained=%s,dtype=float32,trust_remote_code=True,attn_implementation=eager" % hfPath
    results = simple_evaluate(
        model="hf", model_args=modelArgs, tasks=tasks.split(","),
        batch_size=batchSize, device="cuda" if device.type == "cuda" else "cpu",
    )
    if results is None:
        raise SystemExit("lm-eval 未返回结果")
    print(json.dumps(results["results"], indent=2, ensure_ascii=False, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True,
                    help="FrostModel .pt checkpoint, or an exportHf.py directory for lmeval")
    ap.add_argument("--mode", default="ppl", choices=["ppl", "gen", "lmeval"],
                    help="ppl + gen need a .pt; lmeval needs an exported HF dir")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--val", default="data/tokens/val.bin")
    ap.add_argument("--seqLen", type=int, default=1024)
    ap.add_argument("--batchSize", type=int, default=8)
    ap.add_argument("--maxTokens", type=int, default=96)
    ap.add_argument("--maxWindows", type=int, default=0,
                    help="0 = walk the whole val.bin (canonical); N = quick sample of the first N windows")
    ap.add_argument("--tasks", default="ceval-valid_computer_network",
                    help="comma-separated lm-eval tasks; use ceval-valid / cmmlu for the full suite")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "lmeval":
        runLmEval(args.ckpt, args.tasks, args.batchSize, device)
        return

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["config"])
    model = FrostModel(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)

    if args.mode == "ppl":
        nll, ppl, tokCount = evalPerplexity(model, args.val, args.seqLen, args.batchSize, device,
                                            maxWindows=args.maxWindows)
        print("[ppl] %s  nll=%.4f  ppl=%.2f  tokens=%d  seqLen=%d  maxWindows=%d%s" % (
            args.ckpt, nll, ppl, tokCount, args.seqLen, args.maxWindows,
            "  (SAMPLED, not canonical)" if args.maxWindows > 0 else ""), flush=True)
        return

    if args.mode == "gen":
        from src import tok as tokUtil
        tok = tokUtil.loadTokenizer(args.tokenizer)
        runGen(model, tok, device, args.maxTokens)


if __name__ == "__main__":
    main()
