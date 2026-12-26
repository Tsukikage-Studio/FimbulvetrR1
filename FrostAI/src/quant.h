#pragma once
// 量化内核：GGML 块格式的反量化 / 点积（P0 只实现 Q8_0 / Q4_0 / F16 / F32）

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
        default: throw std::runtime_error("不支持的 GGML 张量类型: " + std::to_string(t) + "（P0 仅支持 F32/F16/Q8_0/Q4_0）");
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
        default:
            throw std::runtime_error("ggmlDequantRow 不支持的类型: " + std::to_string(type));
    }
}
