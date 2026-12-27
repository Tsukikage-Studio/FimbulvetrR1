// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tsukikage-Studio / JingYiZhang
// Created: 2026-12-27
//
// Kernel dispatch: runtime CPU feature detection and scalar fallback.
#include "kernels.h"

#include <cstdlib>
#include <stdexcept>
#include <string>

#include "quant.h"

#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace kernels {

namespace {

bool detectAvx2() {
    // FIMBULVETR_NO_AVX2 is the A/B switch to compare scalar and AVX2 paths.
    if (std::getenv("FIMBULVETR_NO_AVX2") != nullptr) return false;
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    const bool osxsave = (regs[2] & (1 << 27)) != 0;
    const bool avx = (regs[2] & (1 << 28)) != 0;
    const bool fma = (regs[2] & (1 << 12)) != 0;
    const bool f16c = (regs[2] & (1 << 29)) != 0;
    if (!osxsave || !avx || !fma || !f16c) return false;
    if ((_xgetbv(0) & 0x6) != 0x6) return false; // OS saves XMM/YMM state
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0; // AVX2
#elif defined(__x86_64__) || defined(__i386__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid_count(1, 0, eax, ebx, ecx, edx);
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx = (ecx & (1u << 28)) != 0;
    const bool fma = (ecx & (1u << 12)) != 0;
    const bool f16c = (ecx & (1u << 29)) != 0;
    if (!osxsave || !avx || !fma || !f16c) return false;
    // GCC/Clang do not guarantee _xgetbv without -mxsave, so read XCR0 via
    // inline asm; bits 1/2 must be set for the OS to preserve YMM state.
    unsigned int xlo = 0, xhi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
    if (((((uint64_t)xhi << 32) | xlo) & 0x6) != 0x6) return false;
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    return (ebx & (1u << 5)) != 0;
#else
    return false;
#endif
}

} // namespace

bool avx2Enabled() {
    static const bool enabled = detectAvx2();
    return enabled;
}

float dotF32(const uint8_t* row, const float* x, int n) {
    if (avx2Enabled()) return dotF32Avx2(row, x, n);
    return ggmlDotRowScalar(0, row, x, n);
}

float dotF16(const uint8_t* row, const float* x, int n) {
    if (avx2Enabled()) return dotF16Avx2(row, x, n);
    return ggmlDotRowScalar(1, row, x, n);
}

float dotQ8_0(const uint8_t* row, const float* x, int n) {
    if (avx2Enabled()) return dotQ8_0Avx2(row, x, n);
    return ggmlDotRowScalar(8, row, x, n);
}

float dotQ4_0(const uint8_t* row, const float* x, int n) {
    if (avx2Enabled()) return dotQ4_0Avx2(row, x, n);
    return ggmlDotRowScalar(2, row, x, n);
}

float dotQ4_K(const uint8_t* row, const float* x, int n) {
    if (avx2Enabled()) return dotQ4_KAvx2(row, x, n);
    return ggmlDotRowScalar(12, row, x, n);
}

float vecDotF32(const float* a, const float* b, int n) {
    if (avx2Enabled()) return vecDotF32Avx2(a, b, n);
    float s = 0.f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

void vecScaleAdd(float* y, const float* x, float w, int n) {
    if (avx2Enabled()) {
        vecScaleAddAvx2(y, x, w, n);
        return;
    }
    for (int i = 0; i < n; i++) y[i] += w * x[i];
}

} // namespace kernels

// Unified dispatch entry called by the model layer (declared in quant.h).
float ggmlDotRow(uint32_t type, const uint8_t* row, const float* x, int n) {
    switch (type) {
        case 0: return kernels::dotF32(row, x, n);
        case 1: return kernels::dotF16(row, x, n);
        case 2: return kernels::dotQ4_0(row, x, n);
        case 8: return kernels::dotQ8_0(row, x, n);
        case 12: return kernels::dotQ4_K(row, x, n);
        default:
            throw std::runtime_error("ggmlDotRow 不支持的类型: " + std::to_string(type));
    }
}
