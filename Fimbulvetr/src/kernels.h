#pragma once
// 量化 / 向量内核的统一入口：运行时检测 AVX2+FMA+F16C，可用则走 SIMD，否则退回 quant.h 标量实现
// 注意：本文件不依赖 quant.h，避免头文件循环；实现位于 kernels.cpp / kernelsAvx2.cpp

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

// 运行期检测：是否允许调用 kernelsAvx2.cpp 中的 AVX2 内核
bool avx2Enabled();

// 行点积（w 行为量化权重，x 为 float 激活）；type 取值遵循 GGML 枚举
float dotF32(const uint8_t* row, const float* x, int n);
float dotF16(const uint8_t* row, const float* x, int n);
float dotQ8_0(const uint8_t* row, const float* x, int n);
float dotQ4_0(const uint8_t* row, const float* x, int n);
float dotQ4_K(const uint8_t* row, const float* x, int n);

// 向量运算（注意力路径）
float vecDotF32(const float* a, const float* b, int n);
void vecScaleAdd(float* y, const float* x, float w, int n);

// ---- AVX2 内核（仅在 avx2Enabled() 为真时被调用，单独编译单元带 /arch:AVX2） ----
float dotF32Avx2(const uint8_t* row, const float* x, int n);
float dotF16Avx2(const uint8_t* row, const float* x, int n);
float dotQ8_0Avx2(const uint8_t* row, const float* x, int n);
float dotQ4_0Avx2(const uint8_t* row, const float* x, int n);
float dotQ4_KAvx2(const uint8_t* row, const float* x, int n);
float vecDotF32Avx2(const float* a, const float* b, int n);
void vecScaleAddAvx2(float* y, const float* x, float w, int n);

} // namespace kernels
