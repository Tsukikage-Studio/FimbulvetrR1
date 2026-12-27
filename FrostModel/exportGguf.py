# -*- coding: utf-8 -*-
"""把 checkpoint 导出为 Fimbulvetr 可直接加载的 GGUF（frostmol 架构标签 + Fimbulvetr 期望的张量命名/维度）。

用法：
  python exportGguf.py --ckpt checkpoints/pretrain.pt --out export/frostmol-114m-f16.gguf --quant f16
  python exportGguf.py --ckpt checkpoints/sft.pt --out export/frostmol-114m-sft-q8_0.gguf --quant q8_0
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tok as tokUtil
from src.ggufWriter import (GGML_F16, GGML_F32, GGML_Q4_0, GGML_Q4_K, GGML_Q8_0, GgufWriter, f16Bytes,
                            f32Bytes, q4_0Bytes, q4_kBytes, q8_0Bytes)

# general.file_type 的 GGML_FTYPE 约定值（q4_k 全张量统一 Q4_K → Q4_K_S=14）
FILE_TYPE = {"f32": 0, "f16": 1, "q4_0": 2, "q8_0": 7, "q4_k": 14}
# 量化名 -> (GGML 类型常量, 张量序列化函数)
QUANT_BACKEND = {
    "f32": (GGML_F32, f32Bytes),
    "f16": (GGML_F16, f16Bytes),
    "q4_0": (GGML_Q4_0, q4_0Bytes),
    "q8_0": (GGML_Q8_0, q8_0Bytes),
    "q4_k": (GGML_Q4_K, q4_kBytes),
}

# 模型技术版本号：F0.1 = 第 0 代第 1 版（管线验证版），后缀为实际参数量级（如 114M / 301M）
MODEL_VERSION_PREFIX = "FrostModel-F0.1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--out", default="export/frostmol-114m-f16.gguf")
    ap.add_argument("--quant", choices=["f32", "f16", "q4_0", "q4_k", "q8_0"], default="f16")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    sd = ck["model"]
    tok = tokUtil.loadTokenizer(args.tokenizer)
    tokens, merges, tokenTypes = tokUtil.exportGgufMeta(tok)
    nVocab = len(tokens)
    if nVocab != int(cfg["vocabSize"]):
        raise RuntimeError("词表大小不一致: tokenizer=%d ckpt=%d" % (nVocab, cfg["vocabSize"]))

    d = int(cfg["nEmbd"])
    nLayer = int(cfg["nLayer"])
    nHead = int(cfg["nHead"])
    nHeadKv = int(cfg["nHeadKv"])
    nFfn = int(cfg["nFfn"])
    headDim = d // nHead
    qkNorm = bool(cfg.get("qkNorm", False))

    w = GgufWriter()
    nParamsM = sum(p.numel() for n, p in sd.items() if n != "lmHead.weight") / 1e6
    # Version suffix carries the actual parameter scale (114M / 301M) so the
    # same exporter works for every preset, not just the default size.
    modelVersion = "%s-%.0fM" % (MODEL_VERSION_PREFIX, nParamsM)
    w.addStr("general.architecture", "frostmol")
    w.addStr("general.name", "FrostMol-%.0fM" % nParamsM)
    w.addStr("frostmol.version", modelVersion)
    w.addU32("general.file_type", FILE_TYPE[args.quant])
    w.addU32("frostmol.block_count", nLayer)
    w.addU32("frostmol.embedding_length", d)
    w.addU32("frostmol.feed_forward_length", nFfn)
    w.addU32("frostmol.attention.head_count", nHead)
    w.addU32("frostmol.attention.head_count_kv", nHeadKv)
    w.addU32("frostmol.attention.key_length", headDim)
    w.addF32("frostmol.attention.layer_norm_rms_epsilon", float(cfg["rmsEps"]))
    w.addF32("frostmol.rope.freq_base", float(cfg["ropeTheta"]))
    w.addU32("frostmol.context_length", int(cfg["ctxLen"]))
    w.addU32("frostmol.attention.qk_norm", 1 if qkNorm else 0)

    w.addStr("tokenizer.ggml.model", "gpt2")
    w.addArrStr("tokenizer.ggml.tokens", tokens)
    w.addArrStr("tokenizer.ggml.merges", merges)
    w.addArrI32("tokenizer.ggml.token_type", tokenTypes)
    eot = tok.token_to_id("<|endoftext|>")
    if eot is not None:
        w.addU32("tokenizer.ggml.bos_token_id", eot)
        w.addU32("tokenizer.ggml.eos_token_id", eot)

    def add2D(name, tensor, dims):
        # tensor 形状 [out, in]，dims 传 [in, out]（GGUF 的 ne0 是输入维）
        arr = tensor.detach().float().numpy()
        ggmlType, packFn = QUANT_BACKEND[args.quant]
        w.addTensor(name, packFn(arr), dims, ggmlType)

    def add1D(name, tensor, n):
        w.addTensor(name, f32Bytes(tensor.detach().float().numpy()), [n], GGML_F32)

    add2D("token_embd.weight", sd["tokEmbd.weight"], [d, nVocab])
    add1D("output_norm.weight", sd["norm.weight"], d)
    for i in range(nLayer):
        p = "blk.%d." % i
        s = "blocks.%d." % i
        add1D(p + "attn_norm.weight", sd[s + "attnNorm.weight"], d)
        add1D(p + "ffn_norm.weight", sd[s + "ffnNorm.weight"], d)
        add2D(p + "attn_q.weight", sd[s + "attn.qProj.weight"], [d, nHead * headDim])
        add2D(p + "attn_k.weight", sd[s + "attn.kProj.weight"], [d, nHeadKv * headDim])
        add2D(p + "attn_v.weight", sd[s + "attn.vProj.weight"], [d, nHeadKv * headDim])
        add2D(p + "attn_output.weight", sd[s + "attn.oProj.weight"], [nHead * headDim, d])
        add2D(p + "ffn_gate.weight", sd[s + "ffn.gateProj.weight"], [d, nFfn])
        add2D(p + "ffn_up.weight", sd[s + "ffn.upProj.weight"], [d, nFfn])
        add2D(p + "ffn_down.weight", sd[s + "ffn.downProj.weight"], [nFfn, d])
        if qkNorm:
            # Per-head QK-RMSNorm weights (length = head_dim), applied before
            # RoPE on both q and k in the engine.
            add1D(p + "attn_q_norm.weight", sd[s + "attn.qNorm"], headDim)
            add1D(p + "attn_k_norm.weight", sd[s + "attn.kNorm"], headDim)

    w.write(args.out)
    size = Path(args.out).stat().st_size
    print("[export] %s -> %s (%.1f MB, quant=%s, vocab=%d, params=%.2fM tied, version=%s, qkNorm=%d)" % (
        args.ckpt, args.out, size / 1048576.0, args.quant, nVocab,
        nParamsM, modelVersion, 1 if qkNorm else 0), flush=True)
    print("[export] 运行：fimbulvetr.exe -m %s -p \"你好\" -n 64" % args.out, flush=True)


if __name__ == "__main__":
    main()
