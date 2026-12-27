# -*- coding: utf-8 -*-
"""极简 GGUF v3 写出器：支持 u32 / f32 / string / string 数组 / i32 数组元数据，张量支持 F32 / F16 / Q8_0。

布局与 Fimbulvetr src/gguf.cpp 解析器一致：
  张量 dims 按逻辑逆序存放（dims[0]=输入维=ne0），权重矩阵按 [out, in] 行主序存放。
"""
import struct
from pathlib import Path

import numpy as np

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q8_0 = 8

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
        """dims 按 ne0 在前（即 [in, out] / [cols, rows]），data 为对应行主序字节。"""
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

        # 先计算张量数据偏移（相对数据区起点）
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

        # 数据区按 ALIGN 对齐
        if len(buf) % ALIGN:
            buf += b"\x00" * (ALIGN - len(buf) % ALIGN)
        for (name, dims, ttype, data), off in zip(self.tensors, offsets):
            while len(buf) % ALIGN:
                buf += b"\x00"
            buf += data
        path.write_bytes(bytes(buf))


def f16Bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr.astype(np.float16)).tobytes()


def f32Bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr.astype(np.float32)).tobytes()


def q8_0Bytes(arr: np.ndarray) -> bytes:
    """arr: [rows, cols] float；cols 必须为 32 的倍数。块格式 = fp16 d + 32 个 int8。"""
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


def q4_0Bytes(arr: np.ndarray) -> bytes:
    """arr: [rows, cols] float；cols 必须为 32 的倍数。
    块格式 = fp16 d + 16 字节打包 nibble（与 Fimbulvetr quant.h 逐位对齐）：
    字节 j 的低 4 位 = 元素 j，高 4 位 = 元素 j+16；
    反量化值 = d * (nibble - 8)，量化值域 [-8, 7]，d 取 amax/7（正值约定）。"""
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
