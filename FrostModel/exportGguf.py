# -*- coding: utf-8 -*-
"""Export a checkpoint to GGUF that Fimbulvetr can load directly (frostmol architecture tag plus the tensor naming/dims Fimbulvetr expects).

Usage:
  python exportGguf.py --ckpt checkpoints/pretrain.pt --out export/frostmol-114m-f16.gguf --quant f16
  python exportGguf.py --ckpt checkpoints/sft.pt --out export/frostmol-114m-sft-q8_0.gguf --quant q8_0
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tok as tokUtil
from src.ggufWriter import (GGML_F16, GGML_F32, GGML_Q4_0, GGML_Q4_K, GGML_Q6_K, GGML_Q8_0, GgufWriter, f16Bytes,
                            f32Bytes, q4_0Bytes, q4_kBytes, q6_kBytes, q8_0Bytes)

# GGML_FTYPE value for general.file_type (uniform Q4_K for all tensors with q4_k -> Q4_K_S=14)
FILE_TYPE = {"f32": 0, "f16": 1, "q4_0": 2, "q8_0": 7, "q4_k": 14, "q4_k_m": 15, "q6_k": 18}
# quant name -> (GGML type constant, tensor serialization function)
QUANT_BACKEND = {
    "f32": (GGML_F32, f32Bytes),
    "f16": (GGML_F16, f16Bytes),
    "q4_0": (GGML_Q4_0, q4_0Bytes),
    "q8_0": (GGML_Q8_0, q8_0Bytes),
    "q4_k": (GGML_Q4_K, q4_kBytes),
    "q6_k": (GGML_Q6_K, q6_kBytes),
}
# q4_k_m mixed recipe: base Q4_K, upgrade attn_v / ffn_down to Q6_K (aligned with llama.cpp's
# Q4_K_M convention of "use Q6_K for attention wv and feed_forward w2")
Q4_K_M_UPGRADE_SUFFIXES = ("attn_v.weight", "ffn_down.weight")

# Model technical version: F0.1 = generation 0, revision 1 (pipeline validation build); suffix is the actual parameter scale (e.g. 114M / 301M)
MODEL_VERSION_PREFIX = "FrostModel-F0.1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--out", default="export/frostmol-114m-f16.gguf")
    ap.add_argument("--quant", choices=["f32", "f16", "q4_0", "q4_k", "q4_k_m", "q6_k", "q8_0"], default="f16")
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
    nHeadKv = int(cfg.get("nHeadKv", nHead))
    nFfn = int(cfg["nFfn"])
    qkNorm = bool(cfg.get("qkNorm", False))
    qLora = int(cfg.get("qLoraRank", 0))
    kvLora = int(cfg.get("kvLoraRank", 0))
    qkHeadDim = int(cfg.get("qkHeadDim", 0)) or (d // nHead)
    qkRopeDim = int(cfg.get("qkRopeDim", 0)) or (qkHeadDim // 2)
    vHeadDim = int(cfg.get("vHeadDim", 0)) or qkHeadDim
    nExpert = int(cfg.get("nExpert", 0))
    kUsed = int(cfg.get("nExpertUsed", 0))
    nShared = int(cfg.get("nExpertShared", 0))
    ffnE = int(cfg.get("nFfnExpert", 0))
    denseBlocks = int(cfg.get("leadingDenseBlocks", 0))
    isMla = kvLora > 0
    isMoe = nExpert > 1
    # MLA stacks export under the fimbulvetr architecture tag (the engine's
    # MLA+MoE loader); dense stacks stay frostmol.
    arch = "fimbulvetr" if isMla else "frostmol"
    if arch == "fimbulvetr" and args.quant not in ("f32", "f16", "q8_0"):
        raise SystemExit("fimbulvetr export supports f32/f16/q8_0 (got %s)" % args.quant)

    w = GgufWriter()
    nParamsM = sum(p.numel() for n, p in sd.items() if n != "lmHead.weight") / 1e6
    # Version suffix carries the actual parameter scale (114M / 301M) so the
    # same exporter works for every preset, not just the default size.
    modelVersion = "%s-%.0fM" % (MODEL_VERSION_PREFIX, nParamsM)
    w.addStr("general.architecture", arch)
    w.addStr("general.name", ("Fimbulvetr" if isMla else "FrostMol") + "-%.0fM" % nParamsM)
    w.addStr(arch + ".version", modelVersion)
    w.addU32("general.file_type", FILE_TYPE[args.quant])
    w.addU32(arch + ".block_count", nLayer)
    w.addU32(arch + ".embedding_length", d)
    w.addU32(arch + ".feed_forward_length", nFfn)
    w.addU32(arch + ".attention.head_count", nHead)
    w.addF32(arch + ".attention.layer_norm_rms_epsilon", float(cfg["rmsEps"]))
    w.addF32(arch + ".rope.freq_base", float(cfg["ropeTheta"]))
    w.addU32(arch + ".context_length", int(cfg["ctxLen"]))
    if isMla:
        w.addU32(arch + ".attention.key_length", qkHeadDim)
        w.addU32(arch + ".attention.value_length", vHeadDim)
        w.addU32(arch + ".attention.q_lora_rank", qLora)
        w.addU32(arch + ".attention.kv_lora_rank", kvLora)
        w.addU32(arch + ".rope.dimension_count", qkRopeDim)
        if isMoe:
            w.addU32(arch + ".expert_count", nExpert)
            w.addU32(arch + ".expert_used_count", kUsed)
            w.addU32(arch + ".expert_feed_forward_length", ffnE)
            w.addU32(arch + ".expert_shared_count", nShared)
            w.addU32(arch + ".leading_dense_block_count", denseBlocks)
    else:
        w.addU32(arch + ".attention.head_count_kv", nHeadKv)
        w.addU32(arch + ".attention.key_length", d // nHead)
        w.addU32(arch + ".attention.qk_norm", 1 if qkNorm else 0)

    w.addStr("tokenizer.ggml.model", "gpt2")
    w.addArrStr("tokenizer.ggml.tokens", tokens)
    w.addArrStr("tokenizer.ggml.merges", merges)
    w.addArrI32("tokenizer.ggml.token_type", tokenTypes)
    eot = tok.token_to_id("<|endoftext|>")
    if eot is not None:
        w.addU32("tokenizer.ggml.bos_token_id", eot)
        w.addU32("tokenizer.ggml.eos_token_id", eot)

    def add2D(name, tensor, dims):
        # tensor shape is [out, in]; pass dims as [in, out] (GGUF ne0 is the input dim)
        quant = args.quant
        if quant == "q4_k_m":
            quant = "q6_k" if name.endswith(Q4_K_M_UPGRADE_SUFFIXES) else "q4_k"
        ggmlType, packFn = QUANT_BACKEND[quant]
        w.addTensor(name, packFn(tensor.detach().float().numpy()), dims, ggmlType)

    def add3D(name, tensor, dims):
        # Router-style 2D tensors stored with an extra singleton axis.
        w.addTensor(name, f32Bytes(tensor.detach().float().numpy()), dims, GGML_F32)

    def addExps(name, tensor, dims):
        # Expert tensors: data [nExpOut, outDim, inDim] contiguous, GGUF dims
        # [inDim, outDim, nExpOut] (engine slices rows per expert block).
        # f16 keeps the tiny-fixture alignment; f32 is the reference path.
        ggmlType = GGML_F16 if args.quant == "f16" else GGML_F32
        packFn = f16Bytes if args.quant == "f16" else f32Bytes
        w.addTensor(name, packFn(tensor.detach().contiguous().float().numpy()), dims, ggmlType)

    def add1D(name, tensor, n):
        w.addTensor(name, f32Bytes(tensor.detach().float().numpy()), [n], GGML_F32)

    add2D("token_embd.weight", sd["tokEmbd.weight"], [d, nVocab])
    add1D("output_norm.weight", sd["norm.weight"], d)
    if isMla:
        qkNope = qkHeadDim - qkRopeDim
        for i in range(nLayer):
            p = "blk.%d." % i
            s = "blocks.%d." % i
            a = s + "attn."
            f = s + "ffn."
            add1D(p + "attn_norm.weight", sd[s + "attnNorm.weight"], d)
            add1D(p + "ffn_norm.weight", sd[s + "ffnNorm.weight"], d)
            if qLora > 0:
                add2D(p + "attn_q_a.weight", sd[a + "qA.weight"], [d, qLora])
                add1D(p + "attn_q_a_norm.weight", sd[a + "qANorm.weight"], qLora)
                add2D(p + "attn_q_b.weight", sd[a + "qB.weight"], [qLora, nHead * qkHeadDim])
            else:
                add2D(p + "attn_q.weight", sd[a + "qB.weight"], [d, nHead * qkHeadDim])
            add2D(p + "attn_kv_a_mqa.weight", sd[a + "kvA.weight"], [d, kvLora + qkRopeDim])
            add1D(p + "attn_kv_a_norm.weight", sd[a + "kvANorm.weight"], kvLora)
            add2D(p + "attn_kv_b.weight", sd[a + "kvB.weight"], [kvLora, nHead * (qkNope + vHeadDim)])
            add2D(p + "attn_output.weight", sd[a + "oProj.weight"], [nHead * vHeadDim, d])
            if not isMoe or i < denseBlocks:
                add2D(p + "ffn_gate.weight", sd[f + "gateProj.weight"], [d, nFfn])
                add2D(p + "ffn_up.weight", sd[f + "upProj.weight"], [d, nFfn])
                add2D(p + "ffn_down.weight", sd[f + "downProj.weight"], [nFfn, d])
            else:
                # 3D expert tensors: data stays [expert][out][in] (torch
                # parameter layout), GGUF dims are [in, out, nExpert].
                add3D(p + "ffn_gate_inp.weight", sd[f + "router.weight"], [d, nExpert])
                addExps(p + "ffn_gate_exps.weight", sd[f + "gateW"], [d, ffnE, nExpert])
                addExps(p + "ffn_up_exps.weight", sd[f + "upW"], [d, ffnE, nExpert])
                addExps(p + "ffn_down_exps.weight", sd[f + "downW"], [ffnE, d, nExpert])
                if nShared > 0:
                    addExps(p + "ffn_gate_shexp.weight", sd[f + "sharedGate.weight"].unsqueeze(0), [d, ffnE, nShared])
                    addExps(p + "ffn_up_shexp.weight", sd[f + "sharedUp.weight"].unsqueeze(0), [d, ffnE, nShared])
                    addExps(p + "ffn_down_shexp.weight", sd[f + "sharedDown.weight"].unsqueeze(0), [ffnE, d, nShared])
    else:
        for i in range(nLayer):
            p = "blk.%d." % i
            s = "blocks.%d." % i
            add1D(p + "attn_norm.weight", sd[s + "attnNorm.weight"], d)
            add1D(p + "ffn_norm.weight", sd[s + "ffnNorm.weight"], d)
            add2D(p + "attn_q.weight", sd[s + "attn.qProj.weight"], [d, nHead * (d // nHead)])
            add2D(p + "attn_k.weight", sd[s + "attn.kProj.weight"], [d, nHeadKv * (d // nHead)])
            add2D(p + "attn_v.weight", sd[s + "attn.vProj.weight"], [d, nHeadKv * (d // nHead)])
            add2D(p + "attn_output.weight", sd[s + "attn.oProj.weight"], [nHead * (d // nHead), d])
            add2D(p + "ffn_gate.weight", sd[s + "ffn.gateProj.weight"], [d, nFfn])
            add2D(p + "ffn_up.weight", sd[s + "ffn.upProj.weight"], [d, nFfn])
            add2D(p + "ffn_down.weight", sd[s + "ffn.downProj.weight"], [nFfn, d])
            if qkNorm:
                # Per-head QK-RMSNorm weights (length = head_dim), applied before
                # RoPE on both q and k in the engine.
                add1D(p + "attn_q_norm.weight", sd[s + "attn.qNorm"], d // nHead)
                add1D(p + "attn_k_norm.weight", sd[s + "attn.kNorm"], d // nHead)

    w.write(args.out)
    size = Path(args.out).stat().st_size
    print("[export] %s -> %s (%.1f MB, quant=%s, vocab=%d, params=%.2fM tied, version=%s, qkNorm=%d)" % (
        args.ckpt, args.out, size / 1048576.0, args.quant, nVocab,
        nParamsM, modelVersion, 1 if qkNorm else 0), flush=True)
    print("[export] 运行：fimbulvetr.exe -m %s -p \"你好\" -n 64" % args.out, flush=True)


if __name__ == "__main__":
    main()
