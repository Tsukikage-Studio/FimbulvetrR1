// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tsukikage-Studio / JingYiZhang
// Created: 2026-12-27
//
// Quantized weight formats: GGML block dequantization and row dot products
// for F32 / F16 / Q8_0 / Q4_0 / Q4_K, plus fp16 scalar conversion helpers used
// by weight loading and the optional fp16 KV cache.

#pragma once
// 量化内核：GGML 块格式的反量化 / 点积（F32 / F16 / Q8_0 / Q4_0 / Q4_K）

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

struct GgmlTypeInfo {
    size_t block; // 每块元素数
    size_t bytes; // 每块字节数
};

inline GgmlTypeInfo ggmlTypeInfo(uint32_t t) {
    switch (t) {
        case 0: return {1, 4};     // F32
        case 1: return {1, 2};     // F16
        case 2: return {32, 18};   // Q4_0
        case 3: return {32, 20};   // Q4_1
        case 6: return {32, 22};   // Q5_0
        case 7: return {32, 24};   // Q5_1
        case 8: return {32, 34};   // Q8_0
        case 9: return {32, 36};   // Q8_1
        case 10: return {256, 84}; // Q2_K
        case 11: return {256, 110};// Q3_K
        case 12: return {256, 144};// Q4_K
        case 13: return {256, 176};// Q5_K
        case 14: return {256, 210};// Q6_K
        case 15: return {256, 292};// Q8_K
        case 30: return {1, 2};    // BF16
        default: throw std::runtime_error("不支持的 GGML 张量类型: " + std::to_string(t) + "（支持 F32/F16/Q8_0/Q4_0/Q4_K）");
    }
}

// 单行字节数（用于按行定位）
inline size_t ggmlRowBytes(uint32_t type, int nCols) {
    GgmlTypeInfo ti = ggmlTypeInfo(type);
    if (nCols % (int)ti.block != 0) throw std::runtime_error("张量列数不是块大小的整数倍");
    return (size_t)(nCols / (int)ti.block) * ti.bytes;
}

// IEEE half -> float
inline float fp16ToFp32(uint16_t h) {
    int sign = (h >> 15) & 1;
    int exp = (h >> 10) & 0x1F;
    int mant = h & 0x3FF;
    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        float v = (float)mant * (1.0f / 16777216.0f); // mant * 2^-24
        return sign ? -v : v;
    }
    if (exp == 31) {
        uint32_t bits = ((uint32_t)sign << 31) | 0x7F800000u | ((uint32_t)mant << 13);
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }
    uint32_t bits = ((uint32_t)sign << 31) | ((uint32_t)(exp + 112) << 23) | ((uint32_t)mant << 13);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// IEEE float -> half (round to nearest even); used by the optional fp16 KV
// cache. Overflow saturates to inf, values below the smallest subnormal flush
// to signed zero, matching standard hardware conversion.
inline uint16_t fp32ToFp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    const uint32_t expBits = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (expBits == 0xFFu) return (uint16_t)(sign | (mant ? 0x7E00u : 0x7C00u));
    const int exp = (int)expBits - 127;
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);
    if (exp < -24) return sign;
    if (exp < -14) {
        // Subnormal half: value = m * 2^-24 with m in [0, 1023].
        const uint32_t m = mant | 0x800000u;
        const int shift = -exp - 1;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t rounded = (m + half - 1 + ((m >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | rounded);
    }
    const uint32_t hExp = (uint32_t)(exp + 15) << 10;
    const uint32_t rounded = mant + 0x0FFFu + ((mant >> 13) & 1u);
    uint32_t h = hExp + (rounded >> 13);
    if (h >= 0x7C00u) h = 0x7C00u;
    return (uint16_t)(sign | h);
}

// Q4_K 子块 scale/min 解包（6 bit 紧缩在 12 字节内，与 ggml get_scale_min_k4 同构）：
//   j = 0..3: d = q[j] & 63,       m = q[j+4] & 63
//   j = 4..7: d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)
//             m = (q[j+4] >> 4)  | ((q[j]   >> 6) << 4)
inline void getScaleMinK4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63);
        *m = (uint8_t)(q[j + 4] & 63);
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// 统一分派入口：实现在 kernels.cpp（运行期选择 AVX2，否则回退下方标量实现）
float ggmlDotRow(uint32_t type, const uint8_t* row, const float* x, int n);

// 标量行点积：w 行（块量化）与 x 点积
inline float ggmlDotRowScalar(uint32_t type, const uint8_t* row, const float* x, int n) {
    switch (type) {
        case 0: { // F32
            const float* w = reinterpret_cast<const float*>(row);
            float s = 0.f;
            for (int i = 0; i < n; i++) s += w[i] * x[i];
            return s;
        }
        case 1: { // F16
            const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
            float s = 0.f;
            for (int i = 0; i < n; i++) s += fp16ToFp32(w[i]) * x[i];
            return s;
        }
        case 8: { // Q8_0: 每块 34 字节 = fp16 d + 32 个 int8
            const int nb = n / 32;
            float sum = 0.f;
            for (int b = 0; b < nb; b++) {
                const uint8_t* blk = row + (size_t)b * 34;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                float d = fp16ToFp32(dh);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                const float* xb = x + b * 32;
                float s = 0.f;
                for (int j = 0; j < 32; j++) s += (float)qs[j] * xb[j];
                sum += d * s;
            }
            return sum;
        }
        case 2: { // Q4_0: 每块 18 字节 = fp16 d + 16 字节 nibble
            const int nb = n / 32;
            float sum = 0.f;
            for (int b = 0; b < nb; b++) {
                const uint8_t* blk = row + (size_t)b * 18;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                float d = fp16ToFp32(dh);
                const uint8_t* qs = blk + 2;
                const float* xb = x + b * 32;
                float s = 0.f;
                for (int j = 0; j < 16; j++) {
                    s += (float)((int)(qs[j] & 0x0F) - 8) * xb[j];
                    s += (float)((int)(qs[j] >> 4) - 8) * xb[j + 16];
                }
                sum += d * s;
            }
            return sum;
        }
        case 12: { // Q4_K: 256 值 / 144 字节 = fp16 d + fp16 dmin + 12B 6bit scale/min + 128B 4bit q
            const int nb = n / 256;
            float sum = 0.f;
            for (int b = 0; b < nb; b++) {
                const uint8_t* blk = row + (size_t)b * 144;
                uint16_t dh, mh;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&mh, blk + 2, 2);
                const float d = fp16ToFp32(dh);
                const float dmin = fp16ToFp32(mh);
                const uint8_t* scales = blk + 4;
                const uint8_t* qs = blk + 16;
                const float* xb = x + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    getScaleMinK4(is, scales, &sc0, &m0);
                    getScaleMinK4(is + 1, scales, &sc1, &m1);
                    const float d1 = d * (float)sc0;
                    const float min1 = dmin * (float)m0;
                    const float d2 = d * (float)sc1;
                    const float min2 = dmin * (float)m1;
                    const float* x0 = xb + j;
                    const float* x1 = x0 + 32;
                    float s0 = 0.f, t0 = 0.f, s1 = 0.f, t1 = 0.f;
                    for (int l = 0; l < 32; l++) {
                        const float ql = (float)(qs[l] & 0x0F);
                        const float qh = (float)(qs[l] >> 4);
                        s0 += ql * x0[l];
                        t0 += x0[l];
                        s1 += qh * x1[l];
                        t1 += x1[l];
                    }
                    sum += d1 * s0 - min1 * t0;
                    sum += d2 * s1 - min2 * t1;
                    qs += 32;
                    is += 2;
                }
            }
            return sum;
        }
        default:
            throw std::runtime_error("ggmlDotRow 不支持的类型: " + std::to_string(type));
    }
}

// 单行反量化为 float（用于 embedding 行 / 小向量）
inline void ggmlDequantRow(uint32_t type, const uint8_t* row, float* out, int n) {
    switch (type) {
        case 0: // F32
            std::memcpy(out, row, (size_t)n * 4);
            return;
        case 1: { // F16
            const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
            for (int i = 0; i < n; i++) out[i] = fp16ToFp32(w[i]);
            return;
        }
        case 8: { // Q8_0
            const int nb = n / 32;
            for (int b = 0; b < nb; b++) {
                const uint8_t* blk = row + (size_t)b * 34;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                float d = fp16ToFp32(dh);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int j = 0; j < 32; j++) out[b * 32 + j] = d * (float)qs[j];
            }
            return;
        }
        case 2: { // Q4_0
            const int nb = n / 32;
            for (int b = 0; b < nb; b++) {
                const uint8_t* blk = row + (size_t)b * 18;
                uint16_t dh;
                std::memcpy(&dh, blk, 2);
                float d = fp16ToFp32(dh);
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; j++) {
                    out[b * 32 + j] = d * (float)((int)(qs[j] & 0x0F) - 8);
                    out[b * 32 + j + 16] = d * (float)((int)(qs[j] >> 4) - 8);
                }
            }
            return;
        }
        case 12: { // Q4_K: value = d*sc*q - dmin*m（与 ggml dequantize_row_q4_K 同布局）
            const int nb = n / 256;
            for (int b = 0; b < nb; b++) {
                const uint8_t* blk = row + (size_t)b * 144;
                uint16_t dh, mh;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&mh, blk + 2, 2);
                const float d = fp16ToFp32(dh);
                const float dmin = fp16ToFp32(mh);
                const uint8_t* scales = blk + 4;
                const uint8_t* qs = blk + 16;
                float* outb = out + b * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    getScaleMinK4(is, scales, &sc0, &m0);
                    getScaleMinK4(is + 1, scales, &sc1, &m1);
                    const float d1 = d * (float)sc0;
                    const float min1 = dmin * (float)m0;
                    const float d2 = d * (float)sc1;
                    const float min2 = dmin * (float)m1;
                    for (int l = 0; l < 32; l++) {
                        outb[j + l] = d1 * (float)(qs[l] & 0x0F) - min1;
                        outb[j + 32 + l] = d2 * (float)(qs[l] >> 4) - min2;
                    }
                    qs += 32;
                    is += 2;
                }
            }
            return;
        }
        default:
            throw std::runtime_error("ggmlDequantRow 不支持的类型: " + std::to_string(type));
    }
}
