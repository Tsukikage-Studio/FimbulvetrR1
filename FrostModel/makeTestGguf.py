# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tsukikage-Studio / JingYiZhang
# Created: 2026-12-27
#
# Deterministic tiny GGUF fixtures for engine CI, numerical parity and
# benchmarks. Weights are random (seeded) because the goal is to exercise
# loading, tokenization, quantization kernels and every forward path without
# shipping real model weights or requiring a training checkpoint. The
# byte-level tokenizer (3 specials + 256 byte tokens) lets the engine encode
# and decode arbitrary UTF-8 text with no merge table.
#
# --arch frostmol (default) generates the dense LLaMA-style fixture; --qkNorm
# adds per-head Q/K RMSNorm tensors; --arch fimbulvetr generates a tiny
# MLA + fine-grained MoE fixture (F32/F16 only: its dims are not block-aligned).
"""Generate a tiny deterministic FrostMol / Fimbulvetr GGUF for CI and parity checks."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tok as tokUtil
from src.ggufWriter import GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q4_K, GGML_Q6_K, GGML_Q8_0, GgufWriter, f16Bytes, f32Bytes

QUANT_BACKEND = {
    "f32": (GGML_F32, 0),
    "f16": (GGML_F16, 1),
    "q4_0": (GGML_Q4_0, 2),
    "q8_0": (GGML_Q8_0, 7),
    "q4_k": (GGML_Q4_K, 14),
    "q6_k": (GGML_Q6_K, 18),
}

# Default dense fixture size (kept stable: CI benchmarks compare against
# bench/baseline.json recorded with these exact shapes).
TINY_LAYERS = 12
TINY_EMBD = 512
TINY_HEADS = 8
TINY_HEADS_KV = 4
TINY_FFN = 1536
TINY_CTX = 320

# Tiny MLA + MoE fixture (small enough for a pure-numpy parity reference).
FV_LAYERS = 4
FV_EMBD = 64
FV_HEADS = 4
FV_KEY_DIM = 16   # qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
FV_ROPE_DIM = 8
FV_VAL_DIM = 16
FV_Q_LORA_RANK = 16
FV_KV_LORA_RANK = 16
FV_DENSE_FFN = 64
FV_EXPERTS = 4
FV_EXPERTS_USED = 2
FV_EXPERTS_SHARED = 1
FV_EXPERT_FFN = 32
FV_DENSE_LAYERS = 1
FV_CTX = 128


def packBytes(quant, arr):
    if quant == "f32":
        return f32Bytes(arr)
    if quant == "f16":
        return f16Bytes(arr)
    if quant == "q8_0":
        from src.ggufWriter import q8_0Bytes
        return q8_0Bytes(arr)
    if quant == "q4_0":
        from src.ggufWriter import q4_0Bytes
        return q4_0Bytes(arr)
    if quant == "q6_k":
        from src.ggufWriter import q6_kBytes
        return q6_kBytes(arr)
    from src.ggufWriter import q4_kBytes
    return q4_kBytes(arr)


def writeTokenizerMeta(w, tokens):
    w.addStr("tokenizer.ggml.model", "gpt2")
    w.addArrStr("tokenizer.ggml.tokens", tokens)
    w.addArrI32("tokenizer.ggml.token_type", [3] * len(tokUtil.SPECIAL_TOKENS) + [1] * 256)
    w.addU32("tokenizer.ggml.bos_token_id", 0)
    w.addU32("tokenizer.ggml.eos_token_id", 0)


def buildFrostMol(args, w, rng, tokens, vocab):
    nHead = args.heads
    nHeadKv = args.headsKv
    d = args.embd
    ffn = args.ffn
    nLayer = args.layers
    ctx = args.ctx
    hd = d // nHead
    qkNorm = bool(args.qkNorm)

    ggmlType, fileType = QUANT_BACKEND[args.quant]
    w.addStr("general.architecture", "frostmol")
    w.addStr("general.name", "FrostMol-Tiny")
    w.addStr("frostmol.version", "test-fixture")
    w.addU32("general.file_type", fileType)
    w.addU32("frostmol.block_count", nLayer)
    w.addU32("frostmol.embedding_length", d)
    w.addU32("frostmol.feed_forward_length", ffn)
    w.addU32("frostmol.attention.head_count", nHead)
    w.addU32("frostmol.attention.head_count_kv", nHeadKv)
    w.addU32("frostmol.attention.key_length", hd)
    w.addF32("frostmol.attention.layer_norm_rms_epsilon", 1e-6)
    w.addF32("frostmol.rope.freq_base", 10000.0)
    w.addU32("frostmol.context_length", ctx)
    if qkNorm:
        w.addU32("frostmol.attention.qk_norm", 1)
    swa = int(getattr(args, "swaWindow", 0))
    if swa > 0:
        # Hybrid stack: odd layers slide with window N, even layers keep full
        # attention (1:1 mix exercises both paths inside one fixture).
        w.addU32("frostmol.attention.slide_window", 0)
        for i in range(nLayer):
            w.addU32("frostmol.attention.layer_%d.slide_window" % i, swa if (i % 2 == 1) else 0)
    gdnStack = bool(getattr(args, "gdnStack", False))
    # 3:1 GDN / full-attention hybrid stack (Qwen3-Next style): every 4th
    # layer (i % 4 == 3) keeps full attention, the rest are GDN linear layers.
    isGdn = [gdnStack and (i % 4 != 3) for i in range(nLayer)]
    if gdnStack:
        for i in range(nLayer):
            if isGdn[i]:
                w.addU32("frostmol.attention.layer_%d.gdn" % i, 1)
    writeTokenizerMeta(w, tokens)

    def add2D(name, outDim, inDim):
        # Rows are [out, in]; GGUF dims are [in, out] (ne0 = input dim).
        arr = (rng.standard_normal((outDim, inDim)) * 0.02).astype(np.float32)
        w.addTensor(name, packBytes(args.quant, arr), [inDim, outDim], ggmlType)

    def add1D(name, n, ones=True):
        if ones:
            arr = np.ones((n,), dtype=np.float32)
        else:
            arr = (rng.standard_normal((n,)) * 0.02).astype(np.float32)
        w.addTensor(name, f32Bytes(arr), [n], GGML_F32)

    add2D("token_embd.weight", vocab, d)
    add1D("output_norm.weight", d)
    for i in range(nLayer):
        p = "blk.%d." % i
        add1D(p + "attn_norm.weight", d)
        add1D(p + "ffn_norm.weight", d)
        if isGdn[i]:
            # GDN layer: full-head q/k/v (no GQA), per-head sigmoid gates;
            # no QK-Norm tensors, no RoPE (recurrence carries position).
            # Gate weights are biased to -2 so sigmoid(g)~0.12: with the tiny
            # fixture's unnormalized state the delta rule stays contractive
            # and fp32 does not overflow even at long sequence lengths.
            add2D(p + "attn_q.weight", nHead * hd, d)
            add2D(p + "attn_k.weight", nHead * hd, d)
            add2D(p + "attn_v.weight", nHead * hd, d)
            add2D(p + "attn_output.weight", d, nHead * hd)
            # Gate logit = w.h sums over d=512 entries, so a constant entry
            # offset c shifts the logit by roughly c * sqrt(d) * rms(h) ~ 22c.
            # c = -0.09 puts the logit near -2 (sigmoid ~ 0.12): the delta
            # rule stays contractive and the tiny fixture's unnormalized
            # state does not overflow fp32 at long sequence lengths.
            gateW = (rng.standard_normal((nHead, d)) * 0.02 - 0.18).astype(np.float32)
            betaW = (rng.standard_normal((nHead, d)) * 0.02 - 0.18).astype(np.float32)
            w.addTensor(p + "attn_gate.weight", f32Bytes(gateW), [d, nHead], GGML_F32)
            w.addTensor(p + "attn_beta.weight", f32Bytes(betaW), [d, nHead], GGML_F32)
        else:
            add2D(p + "attn_q.weight", nHead * hd, d)
            add2D(p + "attn_k.weight", nHeadKv * hd, d)
            add2D(p + "attn_v.weight", nHeadKv * hd, d)
            add2D(p + "attn_output.weight", d, nHead * hd)
        add2D(p + "ffn_gate.weight", ffn, d)
        add2D(p + "ffn_up.weight", ffn, d)
        add2D(p + "ffn_down.weight", d, ffn)
        if qkNorm:
            # Weights near 1 (not exactly ones) so parity tests exercise the
            # per-channel scale instead of trivially cancelling it.
            qn = (1.0 + rng.standard_normal((hd,)) * 0.05).astype(np.float32)
            kn = (1.0 + rng.standard_normal((hd,)) * 0.05).astype(np.float32)
            w.addTensor(p + "attn_q_norm.weight", f32Bytes(qn), [hd], GGML_F32)
            w.addTensor(p + "attn_k_norm.weight", f32Bytes(kn), [hd], GGML_F32)
    return nLayer, d, ctx


def buildFimbulvetr(args, w, rng, tokens, vocab):
    if args.quant not in ("f32", "f16", "q8_0", "q4_k"):
        raise SystemExit("--arch fimbulvetr fixture supports f32/f16/q8_0/q4_k (block-quant needs column "
                         "dims aligned to 32/256; the default scale-1 dims are NOT aligned, use --fvScale >= 8)")
    # Block-quant alignment guard: every 2D column dim (embedding / lora
    # ranks / ffn dims) must satisfy the kernel's block alignment.
    sc = max(1, int(getattr(args, "fvScale", 1)))
    d = FV_EMBD * sc
    hd = FV_KEY_DIM * sc
    qLora = FV_Q_LORA_RANK * sc
    kvLora = FV_KV_LORA_RANK * sc
    vhd = FV_VAL_DIM * sc
    ffnE = FV_EXPERT_FFN * sc
    if args.quant in ("q8_0", "q4_k"):
        block = 32 if args.quant == "q8_0" else 256
        for name, v in (("embedding", d), ("q_lora", qLora), ("kv_lora", kvLora),
                        ("value", FV_HEADS * vhd), ("expert_ffn", ffnE)):
            if v % block != 0:
                raise SystemExit("q8_0/q4_k needs %s dim %% %d == 0 (got %d); use a larger --fvScale"
                                 % (name, block, v))
    # --fvScale uniformly scales every MLA/MoE dimension (parity fixtures keep
    # scale=1; larger scales produce bench-sized MoE workloads with the same
    # structural relations: qk_nope = hd - rope, etc.).
    nLayer = FV_LAYERS
    nHead = FV_HEADS
    ropeDim = FV_ROPE_DIM * sc
    qkNope = hd - ropeDim
    denseFfn = FV_DENSE_FFN * sc
    nExp = FV_EXPERTS
    kUsed = FV_EXPERTS_USED
    nShared = FV_EXPERTS_SHARED
    ffnE = FV_EXPERT_FFN * sc
    denseLayers = FV_DENSE_LAYERS
    ctx = FV_CTX

    ggmlType, fileType = QUANT_BACKEND[args.quant]
    w.addStr("general.architecture", "fimbulvetr")
    w.addStr("general.name", "Fimbulvetr-Tiny")
    w.addStr("fimbulvetr.version", "test-fixture")
    w.addU32("general.file_type", fileType)
    w.addU32("fimbulvetr.block_count", nLayer)
    w.addU32("fimbulvetr.embedding_length", d)
    w.addU32("fimbulvetr.feed_forward_length", denseFfn)
    w.addU32("fimbulvetr.attention.head_count", nHead)
    w.addU32("fimbulvetr.attention.key_length", hd)
    w.addU32("fimbulvetr.attention.value_length", vhd)
    w.addU32("fimbulvetr.attention.q_lora_rank", qLora)
    w.addU32("fimbulvetr.attention.kv_lora_rank", kvLora)
    w.addU32("fimbulvetr.rope.dimension_count", ropeDim)
    w.addF32("fimbulvetr.attention.layer_norm_rms_epsilon", 1e-6)
    w.addF32("fimbulvetr.rope.freq_base", 10000.0)
    w.addU32("fimbulvetr.context_length", ctx)
    w.addU32("fimbulvetr.expert_count", nExp)
    w.addU32("fimbulvetr.expert_used_count", kUsed)
    w.addU32("fimbulvetr.expert_feed_forward_length", ffnE)
    w.addU32("fimbulvetr.expert_shared_count", nShared)
    w.addU32("fimbulvetr.leading_dense_block_count", denseLayers)
    writeTokenizerMeta(w, tokens)

    def add2D(name, outDim, inDim, scale=0.02):
        arr = (rng.standard_normal((outDim, inDim)) * scale).astype(np.float32)
        w.addTensor(name, packBytes(args.quant, arr), [inDim, outDim], ggmlType)

    def addExps(name, nExpOut, outDim, inDim, scale=0.02):
        # Expert-major layout [nExpOut, outDim, inDim] flattened as [expert][out][in];
        # GGUF dims [in, out, nExpOut] with ne0 = input dim and ne2 = expert id.
        arr = (rng.standard_normal((nExpOut, outDim, inDim)) * scale).astype(np.float32)
        if args.quant == "f32":
            data = f32Bytes(arr)
        elif args.quant == "f16":
            data = f16Bytes(arr)
        else:
            # Block-quant each expert slice independently and concatenate.
            data = b"".join(packBytes(args.quant, np.ascontiguousarray(arr[e]))
                            for e in range(nExpOut))
        w.addTensor(name, data, [inDim, outDim, nExpOut], ggmlType)

    def addRouter(name, nExpOut, inDim):
        # Router logits must stay F32: the engine reads the gate matrix as raw floats.
        arr = (rng.standard_normal((nExpOut, inDim)) * 0.2).astype(np.float32)
        w.addTensor(name, f32Bytes(arr), [inDim, nExpOut], GGML_F32)

    def add1D(name, n, ones=True):
        arr = np.ones((n,), dtype=np.float32) if ones else (rng.standard_normal((n,)) * 0.02).astype(np.float32)
        w.addTensor(name, f32Bytes(arr), [n], GGML_F32)

    add2D("token_embd.weight", vocab, d)
    add1D("output_norm.weight", d)
    for i in range(nLayer):
        p = "blk.%d." % i
        add1D(p + "attn_norm.weight", d)
        add1D(p + "ffn_norm.weight", d)
        if qLora > 0:
            add2D(p + "attn_q_a.weight", qLora, d)
            add1D(p + "attn_q_a_norm.weight", qLora)
            add2D(p + "attn_q_b.weight", nHead * hd, qLora)
        else:
            add2D(p + "attn_q.weight", nHead * hd, d)
        add2D(p + "attn_kv_a_mqa.weight", kvLora + ropeDim, d)
        add1D(p + "attn_kv_a_norm.weight", kvLora)
        add2D(p + "attn_kv_b.weight", nHead * (qkNope + vhd), kvLora)
        add2D(p + "attn_output.weight", d, nHead * vhd)
        if i < denseLayers:
            add2D(p + "ffn_gate.weight", denseFfn, d)
            add2D(p + "ffn_up.weight", denseFfn, d)
            add2D(p + "ffn_down.weight", d, denseFfn)
        else:
            addRouter(p + "ffn_gate_inp.weight", nExp, d)
            addExps(p + "ffn_gate_exps.weight", nExp, ffnE, d)
            addExps(p + "ffn_up_exps.weight", nExp, ffnE, d)
            addExps(p + "ffn_down_exps.weight", nExp, d, ffnE)
            if nShared > 0:
                addExps(p + "ffn_gate_shexp.weight", nShared, ffnE, d)
                addExps(p + "ffn_up_shexp.weight", nShared, ffnE, d)
                addExps(p + "ffn_down_shexp.weight", nShared, d, ffnE)
    return nLayer, d, ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="export/tiny-frostmol.gguf")
    ap.add_argument("--arch", choices=["frostmol", "fimbulvetr"], default="frostmol")
    ap.add_argument("--quant", choices=sorted(QUANT_BACKEND), default="q8_0")
    ap.add_argument("--qkNorm", action="store_true", help="frostmol only: add per-head Q/K RMSNorm")
    ap.add_argument("--swaWindow", type=int, default=0,
                    help="frostmol only: per-layer hybrid sliding window (odd layers use window N, even layers full)")
    ap.add_argument("--gdnStack", action="store_true",
                    help="frostmol only: 3:1 GDN / full-attention hybrid stack (layers with i%%4 != 3 are GDN)")
    ap.add_argument("--fvScale", type=int, default=1,
                    help="fimbulvetr only: uniform dimension scale for bench-sized MLA+MoE fixtures (parity keeps 1)")
    ap.add_argument("--layers", type=int, default=TINY_LAYERS)
    ap.add_argument("--embd", type=int, default=TINY_EMBD)
    ap.add_argument("--heads", type=int, default=TINY_HEADS)
    ap.add_argument("--headsKv", type=int, default=TINY_HEADS_KV)
    ap.add_argument("--ffn", type=int, default=TINY_FFN)
    ap.add_argument("--ctx", type=int, default=TINY_CTX)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    tokens = list(tokUtil.SPECIAL_TOKENS)
    tokens += [chr(tokUtil.B2U[b]) for b in range(256)]
    vocab = len(tokens)

    w = GgufWriter()
    if args.arch == "frostmol":
        nLayer, d, ctx = buildFrostMol(args, w, rng, tokens, vocab)
    else:
        nLayer, d, ctx = buildFimbulvetr(args, w, rng, tokens, vocab)

    w.write(args.out)
    size = Path(args.out).stat().st_size
    gdnCount = sum(1 for i in range(nLayer) if args.arch == "frostmol" and args.gdnStack and i % 4 != 3)
    print("[tiny] %s (%.2f MB, arch=%s, quant=%s, vocab=%d, layers=%d, embd=%d, ctx=%d, qkNorm=%d, gdn=%d)" % (
        args.out, size / 1048576.0, args.arch, args.quant, vocab, nLayer, d, ctx,
        1 if (args.arch == "frostmol" and args.qkNorm) else 0, gdnCount))


if __name__ == "__main__":
    main()
