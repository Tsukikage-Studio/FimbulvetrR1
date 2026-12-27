# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tsukikage-Studio / JingYiZhang
# Created: 2026-12-27
#
# Deterministic tiny FrostMol GGUF fixture for engine CI and benchmarks.
# Weights are random (seeded) because the goal is to exercise loading,
# tokenization, all quantization kernels and full forward paths without
# shipping real model weights or requiring a training checkpoint. The
# byte-level tokenizer (3 specials + 256 byte tokens) lets the engine encode
# and decode arbitrary UTF-8 text with no merge table.
"""Generate a tiny deterministic FrostMol GGUF for CI / performance benchmarks."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tok as tokUtil
from src.ggufWriter import GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q4_K, GGML_Q8_0, GgufWriter, f16Bytes, f32Bytes

QUANT_BACKEND = {
    "f32": (GGML_F32, 0, f32Bytes),
    "f16": (GGML_F16, 1, f16Bytes),
    "q4_0": (GGML_Q4_0, 2, None),
    "q8_0": (GGML_Q8_0, 7, None),
    "q4_k": (GGML_Q4_K, 14, None),
}

TINY_LAYERS = 12
TINY_EMBD = 512
TINY_HEADS = 8
TINY_HEADS_KV = 4
TINY_FFN = 1536
TINY_CTX = 320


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
    from src.ggufWriter import q4_kBytes
    return q4_kBytes(arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="export/tiny-frostmol.gguf")
    ap.add_argument("--quant", choices=sorted(QUANT_BACKEND), default="q8_0")
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    nHead = TINY_HEADS
    nHeadKv = TINY_HEADS_KV
    d = TINY_EMBD
    ffn = TINY_FFN
    hd = d // nHead

    tokens = list(tokUtil.SPECIAL_TOKENS)
    tokens += [chr(tokUtil.B2U[b]) for b in range(256)]
    vocab = len(tokens)
    tokenTypes = [3] * len(tokUtil.SPECIAL_TOKENS) + [1] * 256

    ggmlType, fileType, _ = QUANT_BACKEND[args.quant]
    w = GgufWriter()
    w.addStr("general.architecture", "frostmol")
    w.addStr("general.name", "FrostMol-Tiny")
    w.addStr("frostmol.version", "test-fixture")
    w.addU32("general.file_type", fileType)
    w.addU32("frostmol.block_count", TINY_LAYERS)
    w.addU32("frostmol.embedding_length", d)
    w.addU32("frostmol.feed_forward_length", ffn)
    w.addU32("frostmol.attention.head_count", nHead)
    w.addU32("frostmol.attention.head_count_kv", nHeadKv)
    w.addU32("frostmol.attention.key_length", hd)
    w.addF32("frostmol.attention.layer_norm_rms_epsilon", 1e-6)
    w.addF32("frostmol.rope.freq_base", 10000.0)
    w.addU32("frostmol.context_length", TINY_CTX)

    w.addStr("tokenizer.ggml.model", "gpt2")
    w.addArrStr("tokenizer.ggml.tokens", tokens)
    w.addArrI32("tokenizer.ggml.token_type", tokenTypes)
    w.addU32("tokenizer.ggml.bos_token_id", 0)
    w.addU32("tokenizer.ggml.eos_token_id", 0)

    def add2D(name, outDim, inDim):
        # Tensor rows are [out, in] with GGUF dims [in, out] (ne0 = input dim).
        arr = (rng.standard_normal((outDim, inDim)) * 0.02).astype(np.float32)
        w.addTensor(name, packBytes(args.quant, arr), [inDim, outDim], ggmlType)

    def add1D(name, n, ones=True):
        arr = np.ones((n,), dtype=np.float32) if ones else (rng.standard_normal((n,)) * 0.02).astype(np.float32)
        w.addTensor(name, f32Bytes(arr), [n], GGML_F32)

    add2D("token_embd.weight", vocab, d)
    add1D("output_norm.weight", d)
    for i in range(TINY_LAYERS):
        p = "blk.%d." % i
        add1D(p + "attn_norm.weight", d)
        add1D(p + "ffn_norm.weight", d)
        add2D(p + "attn_q.weight", nHead * hd, d)
        add2D(p + "attn_k.weight", nHeadKv * hd, d)
        add2D(p + "attn_v.weight", nHeadKv * hd, d)
        add2D(p + "attn_output.weight", d, nHead * hd)
        add2D(p + "ffn_gate.weight", ffn, d)
        add2D(p + "ffn_up.weight", ffn, d)
        add2D(p + "ffn_down.weight", d, ffn)

    w.write(args.out)
    size = Path(args.out).stat().st_size
    print("[tiny] %s (%.2f MB, quant=%s, vocab=%d, layers=%d, embd=%d, ctx=%d)" % (
        args.out, size / 1048576.0, args.quant, vocab, TINY_LAYERS, d, TINY_CTX))


if __name__ == "__main__":
    main()
