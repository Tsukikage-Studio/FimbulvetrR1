// AVX2 + FMA + F16C 内核（单独编译单元，由 CMake 附加 /arch:AVX2）
// 仅在 kernels::avx2Enabled() 为真时被调用
#include <immintrin.h>

#include <cstring>

#include "kernels.h"
#include "quant.h"

namespace kernels {

namespace {

inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

inline __m256 load8i8ToF32(const int8_t* p) {
    __m128i u8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(u8));
}

} // namespace

float dotF32Avx2(const uint8_t* row, const float* x, int n) {
    const float* w = reinterpret_cast<const float*>(row);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), a1);
    }
    for (; i + 8 <= n; i += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), a0);
    }
    float s = hsum256(_mm256_add_ps(a0, a1));
    for (; i < n; i++) s += w[i] * x[i];
    return s;
}

float dotF16Avx2(const uint8_t* row, const float* x, int n) {
    const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
        __m256 w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i + 8)));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), a1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + i)));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), a0);
    }
    float s = hsum256(_mm256_add_ps(a0, a1));
    for (; i < n; i++) s += fp16ToFp32(w[i]) * x[i];
    return s;
}

float dotQ8_0Avx2(const uint8_t* row, const float* x, int n) {
    const int nb = n / 32;
    __m256 total = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = row + (size_t)b * 34;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = fp16ToFp32(dh);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + b * 32;
        __m256 s0 = _mm256_mul_ps(load8i8ToF32(qs + 0), _mm256_loadu_ps(xb + 0));
        __m256 s1 = _mm256_mul_ps(load8i8ToF32(qs + 8), _mm256_loadu_ps(xb + 8));
        __m256 s2 = _mm256_mul_ps(load8i8ToF32(qs + 16), _mm256_loadu_ps(xb + 16));
        __m256 s3 = _mm256_mul_ps(load8i8ToF32(qs + 24), _mm256_loadu_ps(xb + 24));
        __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        total = _mm256_fmadd_ps(s, _mm256_set1_ps(d), total);
    }
    return hsum256(total);
}

float dotQ4_0Avx2(const uint8_t* row, const float* x, int n) {
    const int nb = n / 32;
    __m256 total = _mm256_setzero_ps();
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i bias = _mm_set1_epi8(8);
    for (int b = 0; b < nb; b++) {
        const uint8_t* blk = row + (size_t)b * 18;
        uint16_t dh;
        std::memcpy(&dh, blk, 2);
        const float d = fp16ToFp32(dh);
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        __m128i lo = _mm_sub_epi8(_mm_and_si128(v, mask), bias);
        __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(v, 4), mask), bias);
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
        __m256 g0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
        __m256 g1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
        const float* xb = x + b * 32;
        __m256 s0 = _mm256_mul_ps(f0, _mm256_loadu_ps(xb + 0));
        __m256 s1 = _mm256_mul_ps(f1, _mm256_loadu_ps(xb + 8));
        __m256 s2 = _mm256_mul_ps(g0, _mm256_loadu_ps(xb + 16));
        __m256 s3 = _mm256_mul_ps(g1, _mm256_loadu_ps(xb + 24));
        __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        total = _mm256_fmadd_ps(s, _mm256_set1_ps(d), total);
    }
    return hsum256(total);
}

float vecDotF32Avx2(const float* a, const float* b, int n) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), a1);
    }
    for (; i + 8 <= n; i += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), a0);
    }
    float s = hsum256(_mm256_add_ps(a0, a1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

void vecScaleAddAvx2(float* y, const float* x, float w, int n) {
    const __m256 vw = _mm256_set1_ps(w);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vy = _mm256_loadu_ps(y + i);
        vy = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), vw, vy);
        _mm256_storeu_ps(y + i, vy);
    }
    for (; i < n; i++) y[i] += w * x[i];
}

} // namespace kernels
