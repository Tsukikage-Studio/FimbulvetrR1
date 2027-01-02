# -*- coding: utf-8 -*-
"""Minimal GGUF v3 writer: supports u32 / f32 / string / string-array / i32-array metadata, tensors in F32 / F16 / Q8_0.

Layout matches the Fimbulvetr src/gguf.cpp parser:
  tensor dims stored in logical reverse order (dims[0]=input dim=ne0); weight matrices stored row-major as [out, in].
"""
import struct
from pathlib import Path
from typing import Union  # pyright: ignore[reportDeprecated]  # venv is Python 3.9

import numpy as np

# Union form is required on Python 3.9 (PEP 604 `|` on GenericAlias is 3.10+).
_FloatArray = Union[np.ndarray[tuple[int, ...], np.dtype[np.float32]],  # pyright: ignore[reportDeprecated]
                    np.ndarray[tuple[int, ...], np.dtype[np.float64]]]

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q6_K = 14

KV_U32 = 4
KV_I32 = 5
KV_F32 = 6
KV_STR = 8
KV_ARR = 9

ARR_U32 = 4
ARR_I32 = 5
ARR_STR = 8

ALIGN = 32


def _str(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b


class GgufWriter:
    def __init__(self):
        self.kv = []
        self.tensors = []

    def addU32(self, key, val):
        self.kv.append((key, KV_U32, struct.pack("<I", int(val))))

    def addI32(self, key, val):
        self.kv.append((key, KV_I32, struct.pack("<i", int(val))))

    def addF32(self, key, val):
        self.kv.append((key, KV_F32, struct.pack("<f", float(val))))

    def addStr(self, key, val):
        # GGUF strings are u64 length-prefixed; _str() supplies the framing.
        # Writing raw bytes here makes the C++ reader interpret the string
        # payload itself as a length and abort with a bogus range error.
        self.kv.append((key, KV_STR, _str(val.encode("utf-8"))))

    def addArrStr(self, key, items):
        payload = struct.pack("<IQ", ARR_STR, len(items))
        for s in items:
            payload += _str(s.encode("utf-8"))
        self.kv.append((key, KV_ARR, payload))

    def addArrI32(self, key, items):
        payload = struct.pack("<IQ", ARR_I32, len(items))
        payload += struct.pack("<%di" % len(items), *[int(x) for x in items])
        self.kv.append((key, KV_ARR, payload))

    def addTensor(self, name, data: bytes, dims, ggmlType):
        """dims has ne0 first (i.e. [in, out] / [cols, rows]); data is the corresponding row-major bytes."""
        self.tensors.append((name, tuple(int(d) for d in dims), int(ggmlType), data))

    def write(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = bytearray()
        buf += struct.pack("<IIQQ", 0x46554747, 3, len(self.tensors), len(self.kv))
        for key, ktype, payload in self.kv:
            buf += _str(key.encode("utf-8"))
            buf += struct.pack("<I", ktype)
            buf += payload

        # first compute tensor data offsets (relative to the data section start)
        offsets = []
        cur = 0
        for name, dims, ttype, data in self.tensors:
            offsets.append(cur)
            cur += (len(data) + ALIGN - 1) // ALIGN * ALIGN

        for (name, dims, ttype, data), off in zip(self.tensors, offsets):
            buf += _str(name.encode("utf-8"))
            buf += struct.pack("<I", len(dims))
            for d in dims:
                buf += struct.pack("<Q", d)
            buf += struct.pack("<IQ", ttype, off)

        # data section aligned to ALIGN
        if len(buf) % ALIGN:
            buf += b"\x00" * (ALIGN - len(buf) % ALIGN)
        for (name, dims, ttype, data), off in zip(self.tensors, offsets):
            while len(buf) % ALIGN:
                buf += b"\x00"
            buf += data
        path.write_bytes(bytes(buf))


def f16Bytes(arr: _FloatArray) -> bytes:
    return np.ascontiguousarray(arr.astype(np.float16)).tobytes()


def f32Bytes(arr: _FloatArray) -> bytes:
    return np.ascontiguousarray(arr.astype(np.float32)).tobytes()


def q8_0Bytes(arr: _FloatArray) -> bytes:
    """arr: [rows, cols] float; cols must be a multiple of 32. Block format = fp16 d + 32 int8."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    rows, cols = a.shape
    if cols % 32 != 0:
        raise ValueError("Q8_0 要求列数 %% 32 == 0，当前 %d" % cols)
    blocks = a.reshape(rows, cols // 32, 32)
    amax = np.abs(blocks).max(axis=-1)  # [rows, nb]
    d = (amax / 127.0).astype(np.float16)
    d32 = d.astype(np.float32)
    inv = np.where(d32 > 0, 1.0 / np.where(d32 > 0, d32, 1.0), 0.0)
    q = np.rint(blocks * inv[:, :, None]).clip(-127, 127).astype(np.int8)
    out = np.empty((rows, cols // 32, 34), dtype=np.uint8)
    out[:, :, :2] = d.view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 2:] = q.view(np.uint8).reshape(rows, cols // 32, 32)
    return out.tobytes()


def q4_0Bytes(arr: _FloatArray) -> bytes:
    """arr: [rows, cols] float; cols must be a multiple of 32.
    Block format = fp16 d + 16 bytes of packed nibbles (bit-exact with Fimbulvetr quant.h):
    byte j low 4 bits = element j, high 4 bits = element j+16;
    dequantized value = d * (nibble - 8), quantized range [-8, 7], d = amax/7 (positive-scale convention)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    rows, cols = a.shape
    if cols % 32 != 0:
        raise ValueError("Q4_0 要求列数 %% 32 == 0，当前 %d" % cols)
    blocks = a.reshape(rows, cols // 32, 32)
    amax = np.abs(blocks).max(axis=-1)  # [rows, nb]
    d = (amax / 7.0).astype(np.float16)
    d32 = d.astype(np.float32)
    inv = np.where(d32 > 0, 1.0 / np.where(d32 > 0, d32, 1.0), 0.0)
    q = np.rint(blocks * inv[:, :, None]).clip(-8, 7).astype(np.int8)
    nib = (q + 8).astype(np.uint8)  # [0, 15]
    out = np.empty((rows, cols // 32, 18), dtype=np.uint8)
    out[:, :, :2] = d.view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 2:] = nib[:, :, :16] | (nib[:, :, 16:] << 4)
    return out.tobytes()


def q4_kBytes(arr: _FloatArray) -> bytes:
    """arr: [rows, cols] float; cols must be a multiple of 256.
    Q4_K super-block (ggml type 12, 144 bytes / 256 values), layout aligned with ggml-common.h
    block_q4_K and Fimbulvetr quant.h getScaleMinK4:
      [0:2] fp16 d, [2:4] fp16 dmin, [4:16] 12 bytes of 6-bit packed scales/mins,
      [16:144] 128 bytes of 4-bit quants (each 32-byte group carries two 32-value sub-blocks: low
      nibble = even sub-block q, high nibble = odd sub-block q).
    Dequantize: value = d * sc * q - dmin * m (sc/m are the 6-bit values of each sub-block).
    Quantize: fit x ≈ A*q - B within each sub-block (A,B>=0), then normalize A/B into the 6-bit
    magnitude of the super-block fp16 d/dmin, and finally solve back the 4-bit q from the
    quantized Aq/Bq."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    rows, cols = a.shape
    if cols % 256 != 0:
        raise ValueError("Q4_K 要求列数 %% 256 == 0，当前 %d" % cols)
    nb = cols // 256
    blocks = a.reshape(rows, nb, 8, 32)  # [rows, super-block, 8 sub-blocks, 32 values]
    hi = blocks.max(axis=-1)
    lo = blocks.min(axis=-1)
    neg = lo < 0
    # when a sub-block crosses 0 an offset B=-min is needed; otherwise A=max/15, B=0 (q in 0..15)
    B = np.maximum(np.where(neg, -lo, 0.0), 0.0).astype(np.float32)
    A = np.maximum(np.where(neg, (hi - lo) / 15.0, hi / 15.0), 0.0).astype(np.float32)
    d = (A.max(axis=-1) / 63.0).astype(np.float16)
    dmin = (B.max(axis=-1) / 63.0).astype(np.float16)
    d32 = d.astype(np.float32)[..., None]
    dmin32 = dmin.astype(np.float32)[..., None]
    safeD = np.where(d32 > 0, d32, 1.0)
    safeM = np.where(dmin32 > 0, dmin32, 1.0)
    sc = np.clip(np.where(d32 > 0, np.rint(A / safeD), 0.0), 0, 63).astype(np.uint8)
    mn = np.clip(np.where(dmin32 > 0, np.rint(B / safeM), 0.0), 0, 63).astype(np.uint8)
    Aq = d32 * sc.astype(np.float32)
    Bq = dmin32 * mn.astype(np.float32)
    denom = np.where(Aq > 0, Aq, 1.0)
    q = np.where((Aq > 0)[..., None],
                 np.rint((blocks + Bq[..., None]) / denom[..., None]), 0.0)
    q = np.clip(q, 0, 15).astype(np.uint8)

    # 12 bytes of 6-bit scales/mins (inverse of getScaleMinK4)
    scales = np.zeros((rows, nb, 12), dtype=np.uint8)
    scales[..., 0:4] = (sc[..., 0:4] & 0x3F) | ((sc[..., 4:8] >> 4) << 6)
    scales[..., 4:8] = (mn[..., 0:4] & 0x3F) | ((mn[..., 4:8] >> 4) << 6)
    scales[..., 8:12] = (sc[..., 4:8] & 0x0F) | ((mn[..., 4:8] & 0x0F) << 4)

    # 128 bytes of qs: each 32 bytes = even sub-block (low nibble) | odd sub-block (high nibble)
    qp = q.reshape(rows, nb, 4, 2, 32)
    qs = (qp[:, :, :, 0, :] | (qp[:, :, :, 1, :] << 4)).reshape(rows, nb, 128)

    out = np.empty((rows, nb, 144), dtype=np.uint8)
    out[..., 0:2] = d.view(np.uint8).reshape(rows, nb, 2)
    out[..., 2:4] = dmin.view(np.uint8).reshape(rows, nb, 2)
    out[..., 4:16] = scales
    out[..., 16:144] = qs
    return out.tobytes()


def q6_kBytes(arr: _FloatArray) -> bytes:
    """arr: [rows, cols] float; cols must be a multiple of 256.
    Q6_K super-block (ggml type 14, 210 bytes / 256 values), layout aligned with ggml block_q6_K
    and the dot-product/dequantize branches of Fimbulvetr quant.h (isomorphic to dequantize_row_q6_K):
      [0:2] fp16 d, [2:18] 16 int8 sub-block scales (16 values per sub-block),
      [18:146] 128B low-4-bit ql, [146:210] 64B high-2-bit qh.
    Dequantize: value = d * sc * (q6bit - 32), q6bit in [0,63].
    Quantization scheme (simplified quantize_row_q6_K_ref, symmetric, no offset):
      per-sub-block effective scale A = amax/31; super-block d = max(A)/127;
      sc = round(A/d) in [0,127] (read directly as int8, positive sign suffices);
      q = round(x/(d*sc)) clipped to [-32,31], stored as q+32."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    rows, cols = a.shape
    if cols % 256 != 0:
        raise ValueError("Q6_K 要求列数 %% 256 == 0，当前 %d" % cols)
    nb = cols // 256
    sub = a.reshape(rows, nb, 16, 16)
    amax = np.abs(sub).max(axis=-1)                       # [rows, nb, 16]
    A = amax / 31.0
    maxA = A.max(axis=-1)                                 # [rows, nb]
    d = (maxA / 127.0).astype(np.float16)
    d32 = d.astype(np.float32)
    safeD = np.where(d32 > 0, d32, 1.0)[..., None]
    sc = np.clip(np.rint(np.where((maxA > 0)[..., None], A / safeD, 0.0)), 0, 127).astype(np.int8)
    eff = d32[..., None] * sc.astype(np.float32)          # effective scale per sub-block [rows, nb, 16]
    effFull = np.repeat(eff, 16, axis=-1)                 # expand to value domain [rows, nb, 256]
    q = np.where(effFull > 0, np.rint(a.reshape(rows, nb, 256) / np.where(effFull > 0, effFull, 1.0)), 0.0)
    q6 = np.clip(q, -32, 31).astype(np.int32) + 32        # storage domain [0,63]
    q6 = q6.astype(np.uint8).reshape(rows, nb, 2, 128)

    # bit packing (inverse of quantize_row_q6_K_ref):
    #   ql[64B block n2 + l]      = L[n2*128 + l] low4 | L[n2*128 + l+64] low4 << 4
    #   ql[64B block n2 + l + 32] = L[n2*128 + l+32] low4 | L[n2*128 + l+96] low4 << 4
    #   qh[32B block n2 + l]      = (L[l]>>4) | (L[l+32]>>4)<<2 | (L[l+64]>>4)<<4 | (L[l+96]>>4)<<6
    qlOut = np.zeros((rows, nb, 128), dtype=np.uint8)
    qhOut = np.zeros((rows, nb, 64), dtype=np.uint8)
    l = np.arange(32)
    for n2 in (0, 1):
        c = q6[:, :, n2, :]                               # [rows, nb, 128]
        qlOut[:, :, n2 * 64 + l] = (c[..., l] & 0xF) | ((c[..., l + 64] & 0xF) << 4)
        qlOut[:, :, n2 * 64 + l + 32] = (c[..., l + 32] & 0xF) | ((c[..., l + 96] & 0xF) << 4)
        qhOut[:, :, n2 * 32 + l] = ((c[..., l] >> 4) & 3) | (((c[..., l + 32] >> 4) & 3) << 2) \
            | (((c[..., l + 64] >> 4) & 3) << 4) | (((c[..., l + 96] >> 4) & 3) << 6)

    out = np.empty((rows, nb, 210), dtype=np.uint8)
    out[..., 0:2] = d.view(np.uint8).reshape(rows, nb, 2)
    out[..., 2:18] = sc.view(np.uint8).reshape(rows, nb, 16)
    out[..., 18:146] = qlOut
    out[..., 146:210] = qhOut
    return out.tobytes()
