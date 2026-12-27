# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Tsukikage-Studio / JingYiZhang
# Created: 2026-12-27
#
# Numerical parity check: runs the Fimbulvetr CLI in --ids/--dump-logits mode
# and compares the last-token logits against an independent pure-numpy
# reference forward pass over the same GGUF file (frostmol dense / qk-norm,
# fimbulvetr MLA + MoE, optional sliding window and fp16 KV cache).
"""Compare engine logits against a numpy reference forward pass."""
import argparse
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
SCALAR_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _readStr(data, off):
    (n,) = struct.unpack_from("<Q", data, off)
    off += 8
    return data[off:off + n].decode("utf-8"), off + n


def _readValue(data, off, vtype):
    if vtype == 8:
        return _readStr(data, off)
    if vtype == 9:
        (etype,) = struct.unpack_from("<I", data, off)
        (count,) = struct.unpack_from("<Q", data, off + 4)
        off += 12
        if etype == 8:
            out = []
            for _ in range(count):
                s, off = _readStr(data, off)
                out.append(s)
            return out, off
        if etype not in SCALAR_FMT:
            raise RuntimeError("unsupported array element type %d" % etype)
        size = SCALAR_SIZE[etype] * count
        vals = struct.unpack_from("<%d%s" % (count, SCALAR_FMT[etype]), data, off) if count else ()
        return list(vals), off + size
    if vtype not in SCALAR_FMT:
        raise RuntimeError("unsupported GGUF value type %d" % vtype)
    vals = struct.unpack_from("<" + SCALAR_FMT[vtype], data, off)
    return vals[0], off + SCALAR_SIZE[vtype]


def loadGguf(path):
    data = Path(path).read_bytes()
    magic, version, nTensors, nKv = struct.unpack_from("<IIQQ", data, 0)
    if magic != 0x46554747 or version != 3:
        raise RuntimeError("not a GGUF v3 file: %s" % path)
    off = 24
    kv = {}
    for _ in range(nKv):
        key, off = _readStr(data, off)
        (vtype,) = struct.unpack_from("<I", data, off)
        off += 4
        val, off = _readValue(data, off, vtype)
        kv[key] = val
    infos = {}
    for _ in range(nTensors):
        name, off = _readStr(data, off)
        (nDims,) = struct.unpack_from("<I", data, off)
        off += 4
        dims = struct.unpack_from("<%dQ" % nDims, data, off)
        off += 8 * nDims
        ttype, toff = struct.unpack_from("<IQ", data, off)
        off += 12
        infos[name] = (dims, ttype, toff)
    dataOff = (off + 31) // 32 * 32
    return kv, infos, data, dataOff


def tensorToNumpy(data, dataOff, info):
    dims, ttype, toff = info
    n = 1
    for d in dims:
        n *= d
    shape = tuple(reversed(dims))
    base = dataOff + toff
    if ttype == 0:
        return np.frombuffer(data, dtype="<f4", count=n, offset=base).reshape(shape).astype(np.float32)
    if ttype == 1:
        return np.frombuffer(data, dtype="<f2", count=n, offset=base).reshape(shape).astype(np.float32)
    raise RuntimeError("parity reference only supports F32/F16 tensors (got type %d)" % ttype)


class RefModel:
    def __init__(self, path):
        self.kv, infos, data, dataOff = loadGguf(path)
        self.W = {name: tensorToNumpy(data, dataOff, info) for name, info in infos.items()}
        self.arch = self.kv["general.architecture"]

    def u32(self, key, default=0):
        return int(self.kv.get(key, default))

    def f32(self, key, default=0.0):
        return float(self.kv.get(key, default))


def rmsnorm(x, w, eps):
    x64 = x.astype(np.float64)
    ss = np.sum(x64 * x64, axis=-1, keepdims=True)
    scale = (1.0 / np.sqrt((ss / x.shape[-1]).astype(np.float32) + np.float32(eps))).astype(np.float32)
    return ((x * scale) * w).astype(np.float32)


def silu(x):
    return (x / (np.float32(1.0) + np.exp(-x))).astype(np.float32)


def ropeTables(dim, ctx, theta):
    half = dim // 2
    inv = np.array([1.0 / (theta ** (2.0 * i / dim)) for i in range(half)], dtype=np.float32)
    pos = np.arange(ctx, dtype=np.float32)
    freqs = np.outer(pos, inv).astype(np.float32)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def applyRopeHeads(x, cosT, sinT):
    # x: [T, H, ropeDim]; cosT/sinT: [T, ropeDim/2]
    half = x.shape[-1] // 2
    c = cosT[:, None, :]
    s = sinT[:, None, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    out = np.empty_like(x)
    out[..., :half] = x0 * c - x1 * s
    out[..., half:] = x0 * s + x1 * c
    return out


def applyRopeVec(x, cosT, sinT):
    # x: [T, ropeDim]; cosT/sinT: [T, ropeDim/2]
    half = x.shape[-1] // 2
    x0 = x[:, :half]
    x1 = x[:, half:]
    out = np.empty_like(x)
    out[:, :half] = x0 * cosT - x1 * sinT
    out[:, half:] = x0 * sinT + x1 * cosT
    return out


def causalMask(T, window):
    idx = np.arange(T)
    diff = idx[:, None] - idx[None, :]
    allowed = diff >= 0
    if window and window > 0:
        allowed &= diff < window
    return allowed


def softmaxLast(scores):
    m = np.max(scores, axis=-1, keepdims=True)
    e = np.exp(scores - m).astype(np.float32)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def forwardFrostMol(m, ids, window=0):
    w = m.W
    eps = m.f32("frostmol.attention.layer_norm_rms_epsilon", 1e-6)
    theta = m.f32("frostmol.rope.freq_base", 10000.0)
    nLayer = m.u32("frostmol.block_count")
    d = m.u32("frostmol.embedding_length")
    nHead = m.u32("frostmol.attention.head_count")
    nHeadKv = m.u32("frostmol.attention.head_count_kv", nHead)
    headDim = m.u32("frostmol.attention.key_length", d // nHead)
    qkNorm = m.u32("frostmol.attention.qk_norm", 0) != 0 \
        or "blk.0.attn_q_norm.weight" in w
    T = len(ids)
    cosT, sinT = ropeTables(headDim, T, theta)
    cosT, sinT = cosT[:T], sinT[:T]
    rep = nHead // nHeadKv
    mask = causalMask(T, window)
    scale = np.float32(1.0 / np.sqrt(headDim))
    x = w["token_embd.weight"][np.array(ids, dtype=np.int64)].astype(np.float32)
    for l in range(nLayer):
        p = "blk.%d." % l
        h = rmsnorm(x, w[p + "attn_norm.weight"], eps)
        q = (h @ w[p + "attn_q.weight"].T).reshape(T, nHead, headDim)
        k = (h @ w[p + "attn_k.weight"].T).reshape(T, nHeadKv, headDim)
        v = (h @ w[p + "attn_v.weight"].T).reshape(T, nHeadKv, headDim)
        if qkNorm:
            q = rmsnorm(q, w[p + "attn_q_norm.weight"], eps)
            k = rmsnorm(k, w[p + "attn_k_norm.weight"], eps)
        q = applyRopeHeads(q, cosT, sinT)
        k = applyRopeHeads(k, cosT, sinT)
        kE = np.repeat(k, rep, axis=1)
        vE = np.repeat(v, rep, axis=1)
        # [nHead, T, T]
        scores = np.einsum("ihd,jhd->hij", q, kE).astype(np.float32) * scale
        scores = np.where(mask[None, :, :], scores, np.float32(-1e30))
        probs = softmaxLast(scores.astype(np.float32))
        attn = np.einsum("hij,jhd->ihd", probs, vE).astype(np.float32).reshape(T, nHead * headDim)
        x = (x + attn @ w[p + "attn_output.weight"].T).astype(np.float32)
        h2 = rmsnorm(x, w[p + "ffn_norm.weight"], eps)
        gate = h2 @ w[p + "ffn_gate.weight"].T
        up = h2 @ w[p + "ffn_up.weight"].T
        act = (silu(gate) * up).astype(np.float32)
        x = (x + act @ w[p + "ffn_down.weight"].T).astype(np.float32)
    h = rmsnorm(x[-1:], w["output_norm.weight"], eps)
    if "output.weight" in w:
        logits = h @ w["output.weight"].T
    else:
        logits = h @ w["token_embd.weight"].T
    return logits[0].astype(np.float32)


def forwardFimbulvetr(m, ids, window=0):
    w = m.W
    eps = m.f32("fimbulvetr.attention.layer_norm_rms_epsilon", 1e-6)
    theta = m.f32("fimbulvetr.rope.freq_base", 10000.0)
    nLayer = m.u32("fimbulvetr.block_count")
    d = m.u32("fimbulvetr.embedding_length")
    nFfn = m.u32("fimbulvetr.feed_forward_length")
    nHead = m.u32("fimbulvetr.attention.head_count")
    hd = m.u32("fimbulvetr.attention.key_length")
    vhd = m.u32("fimbulvetr.attention.value_length", hd)
    qLora = m.u32("fimbulvetr.attention.q_lora_rank", 0)
    kvLora = m.u32("fimbulvetr.attention.kv_lora_rank")
    ropeDim = m.u32("fimbulvetr.rope.dimension_count", hd // 2)
    qkNope = hd - ropeDim
    nExp = m.u32("fimbulvetr.expert_count", 1)
    kUsed = m.u32("fimbulvetr.expert_used_count", 0)
    nShared = m.u32("fimbulvetr.expert_shared_count", 0)
    nDense = m.u32("fimbulvetr.leading_dense_block_count", nLayer if nExp <= 1 else 0)
    T = len(ids)
    cosQ, sinQ = ropeTables(ropeDim, T, theta)
    cosQ, sinQ = cosQ[:T], sinQ[:T]
    mask = causalMask(T, window)
    scale = np.float32(1.0 / np.sqrt(hd))
    x = w["token_embd.weight"][np.array(ids, dtype=np.int64)].astype(np.float32)
    for l in range(nLayer):
        p = "blk.%d." % l
        h = rmsnorm(x, w[p + "attn_norm.weight"], eps)
        if qLora > 0:
            qlat = h @ w[p + "attn_q_a.weight"].T
            qlat = rmsnorm(qlat, w[p + "attn_q_a_norm.weight"], eps)
            q = qlat @ w[p + "attn_q_b.weight"].T
        else:
            q = h @ w[p + "attn_q.weight"].T
        q = q.reshape(T, nHead, hd)
        qNope = q[..., :qkNope]
        qPe = applyRopeHeads(q[..., qkNope:], cosQ, sinQ)
        kva = h @ w[p + "attn_kv_a_mqa.weight"].T
        ckv = rmsnorm(kva[:, :kvLora], w[p + "attn_kv_a_norm.weight"], eps)
        kPe = applyRopeVec(kva[:, kvLora:], cosQ, sinQ)
        kvb = (ckv @ w[p + "attn_kv_b.weight"].T).reshape(T, nHead, qkNope + vhd)
        kNope = kvb[..., :qkNope]
        v = kvb[..., qkNope:]
        scores = (np.einsum("ihd,jhd->hij", qNope, kNope) +
                  np.einsum("ihd,jd->hij", qPe, kPe)).astype(np.float32) * scale
        scores = np.where(mask[None, :, :], scores, np.float32(-1e30))
        probs = softmaxLast(scores.astype(np.float32))
        attn = np.einsum("hij,jhd->ihd", probs, v).astype(np.float32).reshape(T, nHead * vhd)
        x = (x + attn @ w[p + "attn_output.weight"].T).astype(np.float32)
        h2 = rmsnorm(x, w[p + "ffn_norm.weight"], eps)
        ffnOut = np.zeros((T, d), dtype=np.float32)
        if l < nDense:
            gate = h2 @ w[p + "ffn_gate.weight"].T
            up = h2 @ w[p + "ffn_up.weight"].T
            ffnOut = ((silu(gate) * up) @ w[p + "ffn_down.weight"].T).astype(np.float32)
        else:
            probsRouter = softmaxLast((h2 @ w[p + "ffn_gate_inp.weight"].T).astype(np.float32))
            for t in range(T):
                idx = np.argsort(-probsRouter[t], kind="stable")[:kUsed]
                wsel = probsRouter[t, idx]
                wsel = (wsel / np.sum(wsel)).astype(np.float32)
                acc = np.zeros(d, dtype=np.float32)
                for j in range(kUsed):
                    e = int(idx[j])
                    ge = h2[t] @ w[p + "ffn_gate_exps.weight"][e].T
                    ue = h2[t] @ w[p + "ffn_up_exps.weight"][e].T
                    de = (silu(ge) * ue) @ w[p + "ffn_down_exps.weight"][e].T
                    acc = acc + wsel[j] * de
                for s in range(nShared):
                    gs = h2[t] @ w[p + "ffn_gate_shexp.weight"][s].T
                    us = h2[t] @ w[p + "ffn_up_shexp.weight"][s].T
                    acc = acc + (silu(gs) * us) @ w[p + "ffn_down_shexp.weight"][s].T
                ffnOut[t] = acc
        x = (x + ffnOut).astype(np.float32)
    h = rmsnorm(x[-1:], w["output_norm.weight"], eps)
    if "output.weight" in w:
        logits = h @ w["output.weight"].T
    else:
        logits = h @ w["token_embd.weight"].T
    return logits[0].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", default="", help="comma-separated token ids")
    ap.add_argument("--numTokens", type=int, default=0, help="generate N deterministic ids instead of --ids")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--window", type=int, default=0, help="set FIMBULVETR_KV_WINDOW and apply in reference")
    ap.add_argument("--kvFp16", action="store_true", help="set FIMBULVETR_KV_FP16=1")
    ap.add_argument("--tol", type=float, default=1e-3, help="absolute logit tolerance")
    ap.add_argument("--rel", type=float, default=1e-3, help="relative tolerance vs max |ref logit|")
    args = ap.parse_args()

    m = RefModel(args.model)
    if args.numTokens > 0:
        # Vocab size is the row count of the embedding tensor.
        vocab = int(m.W["token_embd.weight"].shape[0])
        rng = np.random.default_rng(args.seed)
        ids = [int(v) for v in rng.integers(0, vocab, size=args.numTokens)]
    else:
        if not args.ids:
            ap.error("either --ids or --numTokens is required")
        ids = [int(x) for x in args.ids.split(",") if x.strip() != ""]
    if not ids:
        ap.error("empty id list")

    if m.arch == "frostmol":
        ref = forwardFrostMol(m, ids, window=args.window)
    elif m.arch == "fimbulvetr":
        ref = forwardFimbulvetr(m, ids, window=args.window)
    else:
        raise RuntimeError("unsupported architecture %s" % m.arch)

    env = dict(os.environ)
    if args.window > 0:
        env["FIMBULVETR_KV_WINDOW"] = str(args.window)
    if args.kvFp16:
        env["FIMBULVETR_KV_FP16"] = "1"
    cmd = [args.exe, "-m", args.model, "--ids", ",".join(str(i) for i in ids), "--dump-logits"]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise SystemExit("[parity] engine failed rc=%d" % proc.returncode)
    line = None
    for ln in proc.stdout.splitlines():
        if ln.startswith("logits"):
            line = ln
            break
    if line is None:
        sys.stderr.write(proc.stderr)
        raise SystemExit("[parity] engine output missing logits line")
    got = np.array([float(x) for x in line.split()[1:]], dtype=np.float32)
    if got.shape != ref.shape:
        raise SystemExit("[parity] shape mismatch engine=%s ref=%s" % (got.shape, ref.shape))
    absDiff = float(np.max(np.abs(got - ref)))
    maxRef = float(np.max(np.abs(ref)))
    threshold = args.tol + args.rel * maxRef
    ok = np.isfinite(absDiff) and absDiff <= threshold
    print("[parity] arch=%s tokens=%d window=%d kvFp16=%d maxAbs=%.3e maxRef=%.3e threshold=%.3e %s" % (
        m.arch, len(ids), args.window, 1 if args.kvFp16 else 0, absDiff, maxRef, threshold,
        "PASS" if ok else "FAIL"), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
