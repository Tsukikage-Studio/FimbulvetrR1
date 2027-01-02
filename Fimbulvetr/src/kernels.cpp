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

#if FIMBULVETR_X86
#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#else
#include <immintrin.h>
#endif
#endif

namespace kernels {

namespace {

#if FIMBULVETR_X86 && !defined(_MSC_VER)
// GCC/Clang x86_64 read CPUID via inline asm. x86_64 has no PIC ebx
// constraint (RIP-relative addressing), so the "=b" output is safe here;
// 32-bit x86 builds are scalar-only (FIMBULVETR_X86 == 0).
void cpuidAsm(uint32_t leaf, uint32_t sub, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
    __asm__ __volatile__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(leaf), "c"(sub));
}
#endif

bool detectAvx2() {
#if !FIMBULVETR_X86
    return false;
#else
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
#else
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    cpuidAsm(0, 0, eax, ebx, ecx, edx);
    if (eax < 7) return false;
    cpuidAsm(1, 0, eax, ebx, ecx, edx);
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
    cpuidAsm(7, 0, eax, ebx, ecx, edx);
    return (ebx & (1u << 5)) != 0;
#endif
#endif
}

} // namespace

bool avx2Enabled() {
    static const bool enabled = detectAvx2();
    return enabled;
}

float dotF32(const uint8_t* row, const float* x, int n) {
#if FIMBULVETR_X86
    if (avx2Enabled()) return dotF32Avx2(row, x, n);
#endif
    return ggmlDotRowScalar(0, row, x, n);
}

float dotF16(const uint8_t* row, const float* x, int n) {
#if FIMBULVETR_X86
    if (avx2Enabled()) return dotF16Avx2(row, x, n);
#endif
    return ggmlDotRowScalar(1, row, x, n);
}

float dotQ8_0(const uint8_t* row, const float* x, int n) {
#if FIMBULVETR_X86
    if (avx2Enabled()) return dotQ8_0Avx2(row, x, n);
#endif
    return ggmlDotRowScalar(8, row, x, n);
}

float dotQ4_0(const uint8_t* row, const float* x, int n) {
#if FIMBULVETR_X86
    if (avx2Enabled()) return dotQ4_0Avx2(row, x, n);
#endif
    return ggmlDotRowScalar(2, row, x, n);
}

float dotQ4_K(const uint8_t* row, const float* x, int n) {
#if FIMBULVETR_X86
    if (avx2Enabled()) return dotQ4_KAvx2(row, x, n);
#endif
    return ggmlDotRowScalar(12, row, x, n);
}

// Q6_K: no SIMD kernel yet, always scalar (nullptr in the dispatch table's avx2 column falls back automatically)
float dotQ6_K(const uint8_t* row, const float* x, int n) {
    return ggmlDotRowScalar(14, row, x, n);
}

float vecDotF32(const float* a, const float* b, int n) {
#if FIMBULVETR_X86
    if (avx2Enabled()) return vecDotF32Avx2(a, b, n);
#endif
    float s = 0.f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

void vecScaleAdd(float* y, const float* x, float w, int n) {
#if FIMBULVETR_X86
    if (avx2Enabled()) {
        vecScaleAddAvx2(y, x, w, n);
        return;
    }
#endif
    for (int i = 0; i < n; i++) y[i] += w * x[i];
}

// ---- KernelDispatch table (P0 §3.3) ----
// One row per supported GGML type: scalar and AVX2 entry points side by side;
// a nullptr avx2 column means the type has no SIMD kernel yet (falls back to
// scalar). Scalar wrappers forward to the block implementations in quant.h;
// AVX2 columns reuse the public entry points above so --selftest keeps its
// per-kernel A/B coverage.
namespace {

float dotF32Scalar(const uint8_t* row, const float* x, int n) { return ggmlDotRowScalar(0, row, x, n); }
float dotF16Scalar(const uint8_t* row, const float* x, int n) { return ggmlDotRowScalar(1, row, x, n); }
float dotQ4_0Scalar(const uint8_t* row, const float* x, int n) { return ggmlDotRowScalar(2, row, x, n); }
float dotQ8_0Scalar(const uint8_t* row, const float* x, int n) { return ggmlDotRowScalar(8, row, x, n); }
float dotQ4_KScalar(const uint8_t* row, const float* x, int n) { return ggmlDotRowScalar(12, row, x, n); }
float dotQ6_KScalar(const uint8_t* row, const float* x, int n) { return ggmlDotRowScalar(14, row, x, n); }

struct DotKernelEntry {
    uint32_t type;
    DotRowFn scalar;
    DotRowFn avx2;
};

const DotKernelEntry kDotTable[] = {
    {0, dotF32Scalar, dotF32Avx2},
    {1, dotF16Scalar, dotF16Avx2},
    {2, dotQ4_0Scalar, dotQ4_0Avx2},
    {8, dotQ8_0Scalar, dotQ8_0Avx2},
    {12, dotQ4_KScalar, dotQ4_KAvx2},
    {14, dotQ6_KScalar, nullptr}, // Q6_K: scalar only for now
};

} // namespace

DotRowFn dotKernelFor(uint32_t type) {
    for (const DotKernelEntry& e : kDotTable) {
        if (e.type == type) {
#if FIMBULVETR_X86
            if (avx2Enabled() && e.avx2) return e.avx2;
#endif
            return e.scalar;
        }
    }
    throw std::runtime_error("ggmlDotRow 不支持的类型: " + std::to_string(type));
}

} // namespace kernels

// Unified dispatch entry (declared in quant.h): the single dot entry the
// model layer uses; fully table-driven.
float ggmlDotRow(uint32_t type, const uint8_t* row, const float* x, int n) {
    return kernels::dotKernelFor(type)(row, x, n);
}
