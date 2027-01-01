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


def dequantQ6K(data, base, n):
    # ggml block_q6_K: 210 bytes / 256 values = fp16 d + 16 int8 sub-block
    # scales (16 values each) + 128B low nibbles (ql) + 64B high 2 bits (qh);
    # value = d * sc * (q6bit - 32). Bit mapping mirrors dequantize_row_q6_K
    # and Fimbulvetr src/quant.h.
    nb = n // 256
    blocks = np.frombuffer(data, dtype=np.uint8, count=nb * 210, offset=base).reshape(nb, 210)
    d = blocks[:, 0:2].copy().view("<f2").astype(np.float32)          # [nb, 1]
    sc = blocks[:, 2:18].copy().view(np.int8).astype(np.float32)      # [nb, 16]
    ql = blocks[:, 18:146].astype(np.int16)                           # [nb, 128]
    qh = blocks[:, 146:210].astype(np.int16)                          # [nb, 64]
    out = np.empty((nb, 256), dtype=np.float32)
    l = np.arange(32)
    isIdx = l // 16
    for n2 in (0, 1):
        qlc = ql[:, n2 * 64:(n2 + 1) * 64]
        qhc = qh[:, n2 * 32:(n2 + 1) * 32]
        scc = sc[:, n2 * 8:(n2 + 1) * 8]
        q1 = ((qlc[:, l] & 0xF) | ((qhc[:, l] & 3) << 4)) - 32
        q2 = ((qlc[:, l + 32] & 0xF) | (((qhc[:, l] >> 2) & 3) << 4)) - 32
        q3 = ((qlc[:, l] >> 4) | (((qhc[:, l] >> 4) & 3) << 4)) - 32
        q4 = ((qlc[:, l + 32] >> 4) | (((qhc[:, l] >> 6) & 3) << 4)) - 32
        out[:, n2 * 128 + l] = d * scc[:, isIdx + 0] * q1
        out[:, n2 * 128 + l + 32] = d * scc[:, isIdx + 2] * q2
        out[:, n2 * 128 + l + 64] = d * scc[:, isIdx + 4] * q3
        out[:, n2 * 128 + l + 96] = d * scc[:, isIdx + 6] * q4
    return out.reshape(-1)[:n]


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
    if ttype == 14:
        return dequantQ6K(data, base, n).reshape(shape)
    raise RuntimeError("parity reference supports F32/F16/Q6_K tensors (got type %d)" % ttype)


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


# ---- KV storage quantization mirrors (must match src/quant.h bit-for-bit) ----

def e4m3ToFloat(h):
    # h: uint8 array; OCP e4m3: 1 sign / 4 exp (bias 7) / 3 mantissa; no inf,
    # saturates at +-448, NaN = 0x7F/0xFF.
    h = np.asarray(h, dtype=np.uint8)
    sign = np.where((h >> 7) & 1, np.float32(-1.0), np.float32(1.0))
    exp = ((h >> 3) & 0xF).astype(np.int32)
    mant = (h & 7).astype(np.int32)
    with np.errstate(invalid="ignore"):
        v = np.where(exp == 0,
                     mant.astype(np.float32) * np.float32(1.0 / 512.0),
                     np.ldexp(1.0 + mant / 8.0, exp - 7).astype(np.float32))
    v = np.where((exp == 15) & (mant == 7), np.float32(np.nan), v)
    return (sign * v).astype(np.float32)


def floatToE4m3(x):
    # Mirrors fp32ToE4m3 in src/quant.h: normal mantissa rounded via
    # (mant + 2^19) >> 20 with exponent carry; subnormal step 2^-9 round
    # half up; |x| > 448 saturates; inf/NaN -> 0x7F.
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    bits = x32.view(np.uint32)
    sign = ((bits >> 24) & 0x80).astype(np.uint8)
    expBits = ((bits >> 23) & 0xFF).astype(np.int32)
    mant = bits & np.uint32(0x7FFFFF)
    out = np.where(expBits == 0xFF, (sign | 0x7F).astype(np.uint8), np.uint8(0))
    af = np.abs(x32)
    sat = (sign | 0x7E).astype(np.uint8)
    out = np.where((af > 448.0) & (expBits != 0xFF), sat, out)
    e = expBits - 127
    normal = e >= -6
    hm = (mant + np.uint32(0x80000)) >> np.uint32(20)
    he = e + 7
    carry = hm == 8
    he = np.where(carry, he + 1, he)
    hm = np.where(carry, 0, hm)
    normalEnc = ((he.astype(np.uint32) << 3) | hm).astype(np.uint8)
    normalEnc = np.where(he > 15, np.uint8(0x7E), normalEnc)
    m = (af * 512.0 + 0.5).astype(np.int64)
    subEnc = np.where(m >= 8, np.uint8(0x08), m.astype(np.uint8))
    enc = np.where(normal, normalEnc, subEnc).astype(np.uint8)
    return (sign | enc).astype(np.uint8)


def kvQuantRoundtrip(x, kvMode):
    # Emulates the engine's KV storage rounding before attention reads rows.
    if kvMode == "fp8":
        return e4m3ToFloat(floatToE4m3(x))
    if kvMode == "fp16":
        return x.astype(np.float16).astype(np.float32)
    return x


def q4Roundtrip(x):
    # GGML Q4_0 mirror of the engine's KV row quantization: per 32-value block
    # (zero-padded tail), fp16 scale d = amax / 7, dequant value = d * (nibble - 8),
    # nibbles = clamp(round(v / d), -8, 7) + 8 with round-half-away-from-zero
    # (std::round) and exact zeros when the scale flushes to fp16 zero.
    n = x.shape[-1]
    nb = (n + 31) // 32
    pad = np.zeros(x.shape[:-1] + (nb * 32,), dtype=np.float32)
    pad[..., :n] = x
    xb = pad.reshape(pad.shape[:-1] + (nb, 32))
    amax = np.abs(xb).max(axis=-1)
    d = (amax / np.float32(7.0)).astype(np.float16).astype(np.float32)
    r = xb / np.where(d > 0, d, np.float32(1.0))[..., None]
    q = (np.sign(r) * np.floor(np.abs(r) + np.float32(0.5))).astype(np.int32)
    q = np.clip(q, -8, 7)
    dec = (d[..., None] * ((q + 8).astype(np.float32) - np.float32(8.0))).astype(np.float32)
    dec = np.where((d > 0)[..., None], dec, np.float32(0.0))
    return dec.reshape(dec.shape[:-2] + (nb * 32,))[..., :n]


def kvQuantRoundtripRow(parts, kvMode):
    # The engine quantizes each token's CONCATENATED cache row (for Q4_0 the
    # 32-value blocks span segment boundaries), so the reference must round-trip
    # the joined row per token instead of each segment independently.
    # parts: list of [T, ...] arrays; returns the same list with storage rounding.
    if kvMode != "q4":
        return [kvQuantRoundtrip(p, kvMode) for p in parts]
    shapes = [p.shape for p in parts]
    row = np.concatenate([p.reshape(p.shape[0], -1) for p in parts], axis=1).astype(np.float32)
    out = q4Roundtrip(row)
    res, off = [], 0
    for p, s in zip(parts, shapes):
        size = int(np.prod(s[1:])) if len(s) > 1 else 1
        res.append(np.ascontiguousarray(out[:, off:off + size].reshape(s)))
        off += size
    return res


def sigmoid(x):
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x.astype(np.float32)))


def gdnStep(q, k, v, g, beta):
    # Step-wise gated delta rule reference (P3), one token at a time, exactly
    # the engine's mixGdn math: per head, S [dk x dv] evolves as
    #   S <- g * S + beta * k (v - S^T k)^T,  y = S^T q (updated state).
    # q/k/v: [T, H, D]; g/beta: [T, H]. Internally float64: the fp32 engine
    # accumulates rounding over T tokens x 9 GDN layers, so a float32
    # reference would add its own same-order noise instead of measuring the
    # engine's.
    q = q.astype(np.float64); k = k.astype(np.float64); v = v.astype(np.float64)
    g = g.astype(np.float64); beta = beta.astype(np.float64)
    T, H, D = q.shape
    S = np.zeros((H, D, D))
    out = np.empty_like(q)
    for t in range(T):
        for h in range(H):
            kt, vt, qt = k[t, h], v[t, h], q[t, h]
            sk = S[h].T @ kt
            delta = vt - sk
            S[h] = g[t, h] * S[h] + beta[t, h] * np.outer(kt, delta)
            out[t, h] = S[h].T @ qt
    return out.astype(np.float32)


def gdnChunked(q, k, v, g, beta, chunkSize=16):
    # Chunked reformulation of the same recurrence (P3 dual path). Exact
    # algebra: within a chunk with inclusive cumulative decay
    # Lambda_t = prod_{r<=t} g_r and G[t,s] = Lambda_t/Lambda_s,
    #   U_t = Lambda_t U_0 + sum_{s<=t} G[t,s] beta_s (v_s - gamma_s) k_s^T,
    #   gamma_s = U_{s-1}^T k_s
    # and gamma satisfies a triangular linear system
    #   (I + P) gamma = b,  P[s,r] = (Lambda_{s-1}/Lambda_r) beta_r (k_r.k_s),
    #   b_s = Lambda_{s-1} U_0^T k_s + sum_{r<s} P[s,r] v_r,
    # solved exactly by forward substitution. State carries across chunks.
    # Internally float64 (see gdnStep).
    q = q.astype(np.float64); k = k.astype(np.float64); v = v.astype(np.float64)
    g = g.astype(np.float64); beta = beta.astype(np.float64)
    T, H, D = q.shape
    out = np.empty_like(q)
    U = np.zeros((H, D, D))
    for c0 in range(0, T, chunkSize):
        c1 = min(c0 + chunkSize, T)
        n = c1 - c0
        qc, kc, vc = q[c0:c1], k[c0:c1], v[c0:c1]
        gc, bc = g[c0:c1], beta[c0:c1]
        lam = np.ones((H, n + 1))
        for t in range(n):
            lam[:, t + 1] = lam[:, t] * gc[t]
        # lam[j] = Lambda_{j-1} (lam[0] = 1 = empty product), so Lambda_t = lam[t+1].
        # Triangular system per head: rows s, columns r <= s (diagonal = 1).
        P = np.zeros((H, n, n))
        for s in range(n):
            for r in range(s):
                P[:, s, r] = (lam[:, s] / lam[:, r + 1]) * bc[r] * np.einsum("hd,hd->h", kc[r], kc[s])
            P[:, s, s] = 1.0
        # b_s = Lambda_{s-1} U0^T k_s + sum_{r<s} P[s,r] v_r.
        b = np.zeros((H, n, D))
        for s in range(n):
            acc = lam[:, s, None] * np.einsum("hij,hj->hi", U, kc[s])
            for r in range(s):
                acc = acc + P[:, s, r, None] * vc[r]
            b[:, s] = acc
        # Forward substitution: gamma = (I + P)^{-1} b with P strictly lower.
        gamma = np.zeros_like(b)
        for s in range(n):
            acc = b[:, s]
            for r in range(s):
                acc = acc - P[:, s, r, None] * gamma[:, r]
            gamma[:, s] = acc
        # Outputs: y_t = U_t q_t with
        #   U_t q_t = Lambda_t U0 q_t + sum_{s<=t} G[t,s] beta_s (v_s - gamma_s) (k_s.q_t).
        for t in range(n):
            acc = lam[:, t + 1, None] * np.einsum("hij,hj->hi", U, qc[t])
            for s in range(t + 1):
                wgt = (lam[:, t + 1] / lam[:, s + 1]) * bc[s]
                dot = np.einsum("hd,hd->h", kc[s], qc[t])
                acc = acc + wgt[:, None] * (vc[s] - gamma[:, s]) * dot[:, None]
            out[c0 + t] = acc
        # Carry the final state: U_n = Lambda_n U0 + sum_s G[n,s] beta_s (v_s - gamma_s) k_s^T.
        Un = lam[:, n, None, None] * U
        for s in range(n):
            wgt = (lam[:, n] / lam[:, s + 1]) * bc[s]
            deltaV = vc[s] - gamma[:, s]
            Un = Un + wgt[:, None, None] * np.einsum("hd,he->hde", deltaV, kc[s])
        U = Un
    return out.astype(np.float32)


def windowsFor(m, envWindow):
    # Mirrors the engine: env window (when >0) forces ALL layers, otherwise the
    # per-layer GGUF metadata windows; windows >= context collapse to full.
    arch = m.arch
    nLayer = m.u32(arch + ".block_count")
    swGlobal = m.u32(arch + ".attention.slide_window", 0)
    ctx = m.u32(arch + ".context_length", 2048)
    out = []
    for l in range(nLayer):
        w = m.u32("%s.attention.layer_%d.slide_window" % (arch, l), swGlobal)
        w = envWindow if envWindow > 0 else w
        if w >= ctx:
            w = 0
        out.append(w)
    return out


def forwardFrostMol(m, ids, windows=None, kvMode=None, gdnMode="step"):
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
    if windows is None:
        windows = [0] * nLayer
    T = len(ids)
    cosT, sinT = ropeTables(headDim, T, theta)
    cosT, sinT = cosT[:T], sinT[:T]
    rep = nHead // nHeadKv
    scale = np.float32(1.0 / np.sqrt(headDim))
    x = w["token_embd.weight"][np.array(ids, dtype=np.int64)].astype(np.float32)
    # Per-layer GDN flags (P3): "{arch}.attention.layer_{l}.gdn = 1".
    gdn = [m.u32("frostmol.attention.layer_%d.gdn" % l, 0) != 0 for l in range(nLayer)]
    for l in range(nLayer):
        p = "blk.%d." % l
        h = rmsnorm(x, w[p + "attn_norm.weight"], eps)
        if gdn[l]:
            # GDN layer (P3): full-head q/k/v, per-head sigmoid gates, gated
            # delta-rule recurrence instead of attention. No RoPE, no KV
            # rounding (the recurrent state is fp32).
            q = (h @ w[p + "attn_q.weight"].T).reshape(T, nHead, headDim)
            k = (h @ w[p + "attn_k.weight"].T).reshape(T, nHead, headDim)
            v = (h @ w[p + "attn_v.weight"].T).reshape(T, nHead, headDim)
            g = sigmoid(h @ w[p + "attn_gate.weight"].T)
            beta = sigmoid(h @ w[p + "attn_beta.weight"].T)
            seq = gdnChunked(q, k, v, g, beta) if gdnMode == "chunked" else gdnStep(q, k, v, g, beta)
            attn = seq.reshape(T, nHead * headDim)
            x = (x + attn @ w[p + "attn_output.weight"].T).astype(np.float32)
        else:
            q = (h @ w[p + "attn_q.weight"].T).reshape(T, nHead, headDim)
            k = (h @ w[p + "attn_k.weight"].T).reshape(T, nHeadKv, headDim)
            v = (h @ w[p + "attn_v.weight"].T).reshape(T, nHeadKv, headDim)
            if qkNorm:
                q = rmsnorm(q, w[p + "attn_q_norm.weight"], eps)
                k = rmsnorm(k, w[p + "attn_k_norm.weight"], eps)
            q = applyRopeHeads(q, cosT, sinT)
            k = applyRopeHeads(k, cosT, sinT)
            # KV storage rounding happens AFTER rope, per cached row (engine).
            k, v = kvQuantRoundtripRow([k, v], kvMode)
            kE = np.repeat(k, rep, axis=1)
            vE = np.repeat(v, rep, axis=1)
            # [nHead, T, T]
            mask = causalMask(T, windows[l])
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


def forwardFimbulvetr(m, ids, windows=None, kvMode=None):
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
    if windows is None:
        windows = [0] * nLayer
    T = len(ids)
    cosQ, sinQ = ropeTables(ropeDim, T, theta)
    cosQ, sinQ = cosQ[:T], sinQ[:T]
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
        # KV storage rounding happens per cached row: [k_nope | k_pe | v].
        kNope, kPe, v = kvQuantRoundtripRow([kNope, kPe, v], kvMode)
        mask = causalMask(T, windows[l])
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
    ap.add_argument("--kvFp8", action="store_true", help="set FIMBULVETR_KV_FP8=1 (mirrors e4m3 rounding in reference)")
    ap.add_argument("--kvQ4", action="store_true", help="set FIMBULVETR_KV_Q4=1 (mirrors Q4_0 row quantization in reference)")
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

    nKvModes = int(args.kvFp8) + int(args.kvFp16) + int(args.kvQ4)
    if nKvModes > 1:
        ap.error("--kvFp8 / --kvFp16 / --kvQ4 are mutually exclusive")
    windows = windowsFor(m, args.window)
    kvMode = "fp8" if args.kvFp8 else ("fp16" if args.kvFp16 else ("q4" if args.kvQ4 else None))
    if m.arch == "frostmol":
        ref = forwardFrostMol(m, ids, windows=windows, kvMode=kvMode)
        # P3: when the stack contains GDN layers, validate the chunked
        # reference against the step-wise one first (exact algebra check).
        nLayer = m.u32("frostmol.block_count")
        if any(m.u32("frostmol.attention.layer_%d.gdn" % l, 0) != 0 for l in range(nLayer)):
            refChunk = forwardFrostMol(m, ids, windows=windows, kvMode=kvMode, gdnMode="chunked")
            chunkDiff = float(np.max(np.abs(refChunk - ref)))
            # The two modes are algebraically identical; the residual is fp32
            # accumulation noise cascading through the GDN layers (~1e-4 on
            # 9-layer hybrid fixtures), well inside the logit tolerance.
            okChunk = np.isfinite(chunkDiff) and chunkDiff <= 1e-3
            print("[parity] gdn chunk-vs-step maxAbs=%.3e %s" % (chunkDiff, "PASS" if okChunk else "FAIL"),
                  flush=True)
            if not okChunk:
                raise SystemExit(1)
    elif m.arch == "fimbulvetr":
        ref = forwardFimbulvetr(m, ids, windows=windows, kvMode=kvMode)
    else:
        raise RuntimeError("unsupported architecture %s" % m.arch)

    env = dict(os.environ)
    if args.window > 0:
        env["FIMBULVETR_KV_WINDOW"] = str(args.window)
    if args.kvFp16:
        env["FIMBULVETR_KV_FP16"] = "1"
    if args.kvFp8:
        env["FIMBULVETR_KV_FP8"] = "1"
    if args.kvQ4:
        env["FIMBULVETR_KV_Q4"] = "1"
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
    # Q4 storage noise (4-bit) amplifies the fp32 accumulation-order
    # differences between the engine kernels and the numpy reference through
    # the attention cascade; fp32/fp16/fp8 keep the default threshold.
    # Empirical scale: fimbul-bench (fvScale=16) needs ~4e-3 absolute.
    tolScale = 4.0 if kvMode == "q4" else 1.0
    threshold = args.tol * tolScale + args.rel * maxRef
    ok = np.isfinite(absDiff) and absDiff <= threshold
    print("[parity] arch=%s tokens=%d window=%s kvMode=%s maxAbs=%.3e maxRef=%.3e threshold=%.3e %s" % (
        m.arch, len(ids), "env=%d" % args.window if args.window > 0 else "meta", kvMode or "fp32",
        absDiff, maxRef, threshold, "PASS" if ok else "FAIL"), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
