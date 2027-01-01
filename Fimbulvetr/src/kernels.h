#pragma once
// Unified entry point for quantized / vector kernels: detects AVX2+FMA+F16C at
// runtime and uses SIMD when available, otherwise falls back to the scalar
// implementations in quant.h
// Note: this file does not include quant.h to avoid header cycles;
// implementations live in kernels.cpp / kernelsAvx2.cpp

#include <cstdint>

// AVX2 kernels are compiled only for x86_64 hosts (MSVC x64 or GCC/Clang
// x86_64); 32-bit x86 and non-x86 targets (e.g. Apple Silicon, ARM64) use the
// scalar kernels. CMake injects FIMBULVETR_X86 (single source of truth in
// CMakeLists.txt) so AVX2 compile flags and this guard cannot disagree;
// outside CMake fall back to compiler predefines.
#ifndef FIMBULVETR_X86
#if (defined(_MSC_VER) && defined(_M_X64)) || \
    (!defined(_MSC_VER) && defined(__x86_64__))
#define FIMBULVETR_X86 1
#else
#define FIMBULVETR_X86 0
#endif
#endif

namespace kernels {

// Runtime detection: whether the AVX2 kernels in kernelsAvx2.cpp may be called
bool avx2Enabled();

// ---- KernelDispatch (P0 architecture upgrade route §3.3) ----
// Quant type -> kernel function table: adding a quant type means adding one
// row to the table in kernels.cpp; call sites (matvec / embed) never branch
// on type again. ISA selection happens inside the table (AVX2 entry when
// avx2Enabled() is true, scalar otherwise).
using DotRowFn = float (*)(const uint8_t* row, const float* x, int n);
// Returns the row-dot kernel for a GGML tensor type; throws
// std::runtime_error for unsupported types.
DotRowFn dotKernelFor(uint32_t ggmlType);

// Row dot product (row w holds quantized weights, x is a float activation); type follows the GGML enum
float dotF32(const uint8_t* row, const float* x, int n);
float dotF16(const uint8_t* row, const float* x, int n);
float dotQ8_0(const uint8_t* row, const float* x, int n);
float dotQ4_0(const uint8_t* row, const float* x, int n);
float dotQ4_K(const uint8_t* row, const float* x, int n);
float dotQ6_K(const uint8_t* row, const float* x, int n);

// Vector ops (attention path)
float vecDotF32(const float* a, const float* b, int n);
void vecScaleAdd(float* y, const float* x, float w, int n);

// ---- AVX2 kernels (called only when avx2Enabled() is true; separate translation unit compiled with /arch:AVX2) ----
float dotF32Avx2(const uint8_t* row, const float* x, int n);
float dotF16Avx2(const uint8_t* row, const float* x, int n);
float dotQ8_0Avx2(const uint8_t* row, const float* x, int n);
float dotQ4_0Avx2(const uint8_t* row, const float* x, int n);
float dotQ4_KAvx2(const uint8_t* row, const float* x, int n);
// Note: Q6_K has no SIMD kernel yet; dotKernelFor() falls back to the scalar
// entry (the dispatch table supports nullptr avx2 columns).
float vecDotF32Avx2(const float* a, const float* b, int n);
void vecScaleAddAvx2(float* y, const float* x, float w, int n);

} // namespace kernels
