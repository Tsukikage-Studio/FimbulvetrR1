// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tsukikage-Studio / JingYiZhang
// Created: 2026-12-27
//
// Implementation of the fimbulvetr.h pure C ABI on top of FrostMolModel.
// Every entry point catches exceptions so no C++ unwinding crosses the ABI.

#include "fimbulvetr.h"

#include <cstdarg>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <new>
#include <random>
#include <string>
#include <vector>

#include "kernels.h"
#include "model.h"
#include "quant.h"

struct FvContext {
    FrostMolModel model;
};

namespace {

void writeError(char* buf, int cap, const char* fmt, ...) {
    if (!buf || cap <= 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, (size_t)cap, fmt, ap);
    va_end(ap);
    buf[cap - 1] = '\0';
}

// Shared buffer convention for fvDecode / fvRawToken: empty results return 0
// (writing just the NUL when a buffer is supplied); a non-empty result with a
// missing/short buffer returns -(len + 1) <= -2, so -1 stays exclusively the
// error code.
int writeStringResult(const std::string& s, char* outBuf, int outCap) {
    const int len = (int)s.size();
    if (len > 0 && (!outBuf || outCap < len + 1)) return -(len + 1);
    if (outBuf && outCap > 0) {
        if (len > 0) std::memcpy(outBuf, s.data(), (size_t)len);
        outBuf[len] = '\0';
    }
    return len;
}

} // namespace

extern "C" {

FvContext* fvCreate(const char* ggufPath, int threads, int maxCtx, char* errBuf, int errCap) {
    if (errBuf && errCap > 0) errBuf[0] = '\0';
    if (!ggufPath || !*ggufPath) {
        writeError(errBuf, errCap, "ggufPath 为空");
        return nullptr;
    }
    FvContext* ctx = new (std::nothrow) FvContext();
    if (!ctx) {
        writeError(errBuf, errCap, "内存不足");
        return nullptr;
    }
    try {
        ctx->model.load(std::string(ggufPath), threads, maxCtx);
    } catch (const std::exception& e) {
        writeError(errBuf, errCap, "%s", e.what());
        delete ctx;
        return nullptr;
    } catch (...) {
        writeError(errBuf, errCap, "加载模型时发生未知错误");
        delete ctx;
        return nullptr;
    }
    return ctx;
}

void fvDestroy(FvContext* ctx) { delete ctx; }

void fvReset(FvContext* ctx) {
    if (ctx) ctx->model.reset();
}

int fvVocabSize(const FvContext* ctx) { return ctx ? ctx->model.vocabSize() : 0; }

int fvThreadCount(const FvContext* ctx) { return ctx ? ctx->model.threadCount() : 0; }

int fvSimdAvx2(const FvContext* ctx) {
    (void)ctx;
    return kernels::avx2Enabled() ? 1 : 0;
}

int fvArchitecture(const FvContext* ctx) { return ctx ? ctx->model.archCode() : -1; }

int fvKvFp16(const FvContext* ctx) { return ctx ? (ctx->model.kvFp16() ? 1 : 0) : 0; }
int fvKvQ4(const FvContext* ctx) { return ctx ? (ctx->model.kvQ4() ? 1 : 0) : 0; }

int fvKvWindow(const FvContext* ctx) { return ctx ? ctx->model.kvWindow() : 0; }

int fvModelInfo(const FvContext* ctx, FvModelInfo* out) {
    if (!ctx || !out) return -1;
    const int cap = out->structSize;
    // v1 layout is structSize + 15 metadata fields; reject smaller buffers.
    // (kvQ4 is a v1.1 append: skipped when the host buffer is too small.)
    if (cap < (int)(sizeof(int) * 16)) return -1;
    try {
        const ModelConfig& c = ctx->model.cfg();
        // Write field by field so a struct from an older header stays safe;
        // fields appended in future headers are skipped when cap is smaller.
        auto put = [&](int offset, int value) {
            if (offset >= 0 && offset + (int)sizeof(int) <= cap)
                std::memcpy(reinterpret_cast<char*>(out) + offset, &value, sizeof(int));
        };
        put((int)offsetof(FvModelInfo, arch), (int)c.arch);
        put((int)offsetof(FvModelInfo, vocabSize), c.nVocab);
        put((int)offsetof(FvModelInfo, layerCount), c.nLayer);
        put((int)offsetof(FvModelInfo, embeddingLength), c.nEmbd);
        put((int)offsetof(FvModelInfo, headCount), c.nHead);
        put((int)offsetof(FvModelInfo, headCountKv), c.nHeadKv);
        put((int)offsetof(FvModelInfo, headDim), c.headDim);
        put((int)offsetof(FvModelInfo, feedForwardLength), c.nFfn);
        put((int)offsetof(FvModelInfo, expertCount), c.nExpert);
        put((int)offsetof(FvModelInfo, expertUsedCount), c.nExpertUsed);
        put((int)offsetof(FvModelInfo, contextLength), c.nCtx);
        put((int)offsetof(FvModelInfo, tieWordEmbeddings), c.tieWordEmbeddings ? 1 : 0);
        put((int)offsetof(FvModelInfo, kvFp16), c.kvFp16 ? 1 : 0);
        put((int)offsetof(FvModelInfo, kvWindow), c.kvWindow);
        put((int)offsetof(FvModelInfo, weightsMapped), ctx->model.weightsMapped() ? 1 : 0);
        put((int)offsetof(FvModelInfo, kvQ4), c.kvQ4 ? 1 : 0);
        return 0;
    } catch (...) {
        return -1;
    }
}

int fvEncode(const FvContext* ctx, const char* text, int parseSpecial, int* outIds, int maxIds) {
    if (!ctx || !text) return -1;
    try {
        std::vector<int> ids = ctx->model.tok().encode(std::string(text), parseSpecial != 0);
        int n = (int)ids.size();
        if (outIds && maxIds >= n && n > 0) {
            std::memcpy(outIds, ids.data(), sizeof(int) * (size_t)n);
        }
        return n;
    } catch (...) {
        return -1;
    }
}

int fvDecode(const FvContext* ctx, const int* ids, int nIds, int skipSpecial, char* outBuf, int outCap) {
    if (!ctx || nIds < 0 || (nIds > 0 && !ids)) return -1;
    try {
        std::vector<int> v;
        if (nIds > 0) v.assign(ids, ids + nIds);
        const std::string s = ctx->model.tok().decode(v, skipSpecial != 0);
        return writeStringResult(s, outBuf, outCap);
    } catch (...) {
        return -1;
    }
}

int fvTokenId(const FvContext* ctx, const char* token) {
    if (!ctx || !token) return -1;
    try {
        return ctx->model.tok().tokenId(std::string(token));
    } catch (...) {
        return -1;
    }
}

int fvIsSpecialId(const FvContext* ctx, int id) {
    if (!ctx) return -1;
    try {
        return ctx->model.tok().isSpecialId(id) ? 1 : 0;
    } catch (...) {
        return -1;
    }
}

int fvRawToken(const FvContext* ctx, int id, char* outBuf, int outCap) {
    if (!ctx || id < 0) return -1;
    try {
        return writeStringResult(ctx->model.tok().rawToken(id), outBuf, outCap);
    } catch (...) {
        return -1;
    }
}

const float* fvForward(FvContext* ctx, int tokenId, int pos) {
    if (!ctx) return nullptr;
    try {
        return ctx->model.forward(tokenId, pos).data();
    } catch (...) {
        return nullptr;
    }
}

const float* fvPrefill(FvContext* ctx, const int* tokenIds, int nTokens, int startPos) {
    if (!ctx || !tokenIds || nTokens <= 0) return nullptr;
    try {
        std::vector<int> v(tokenIds, tokenIds + nTokens);
        ctx->model.prefill(v, startPos);
        return ctx->model.logits().data();
    } catch (...) {
        return nullptr;
    }
}

int fvPast(const FvContext* ctx) { return ctx ? ctx->model.nPast() : -1; }

const float* fvLogits(const FvContext* ctx) { return ctx ? ctx->model.logits().data() : nullptr; }

int fvSetPrefix(FvContext* ctx, const int* ids, int nIds) {
    if (!ctx || nIds < 0) return -1;
    try {
        if (nIds == 0) {
            ctx->model.clearPrefix();
            return 0;
        }
        if (!ids) return -1;
        std::vector<int> v(ids, ids + nIds);
        return ctx->model.setPrefix(v);
    } catch (...) {
        return -1;
    }
}

int fvPrefixLength(const FvContext* ctx) { return ctx ? ctx->model.prefixLength() : 0; }

int fvExpertCount(const FvContext* ctx) { return ctx ? ctx->model.expertCount() : 0; }

int fvExpertLoads(const FvContext* ctx, uint64_t* out, int cap) {
    if (!ctx) return -1;
    try {
        const std::vector<uint64_t>& loads = ctx->model.expertLoads();
        const int total = (int)loads.size();
        if (out && cap >= total && total > 0) {
            std::memcpy(out, loads.data(), sizeof(uint64_t) * (size_t)total);
        }
        return total;
    } catch (...) {
        return -1;
    }
}

void fvClearExpertStats(FvContext* ctx) {
    if (ctx) ctx->model.clearExpertStats();
}

int fvKernelSelfTest(int* outSimdAvx2, double* outMaxAbsDiff) {
    std::mt19937 rng(20261223);
    std::uniform_real_distribution<float> uf(-1.f, 1.f);
    std::uniform_int_distribution<int> ui(-128, 127);
    const int n = 1024;
    std::vector<float> x((size_t)n);
    for (auto& v : x) v = uf(rng);
    double maxErr = 0.0;

    // F32 row dot product, vector dot product and weighted accumulation.
    std::vector<float> wf((size_t)n);
    for (auto& v : wf) v = uf(rng);
    float ref = ggmlDotRowScalar(0, reinterpret_cast<const uint8_t*>(wf.data()), x.data(), n);
    float got = kernels::dotF32(reinterpret_cast<const uint8_t*>(wf.data()), x.data(), n);
    maxErr = std::fmax(maxErr, (double)fabsf(ref - got));
    float vr = 0.f;
    for (int i = 0; i < n; i++) vr += wf[(size_t)i] * x[(size_t)i];
    maxErr = std::fmax(maxErr, (double)fabsf(vr - kernels::vecDotF32(wf.data(), x.data(), n)));
    std::vector<float> y0((size_t)n), y1((size_t)n);
    for (int i = 0; i < n; i++) y0[(size_t)i] = y1[(size_t)i] = uf(rng);
    for (int i = 0; i < n; i++) y0[(size_t)i] += 0.37f * wf[(size_t)i];
    kernels::vecScaleAdd(y1.data(), wf.data(), 0.37f, n);
    for (int i = 0; i < n; i++) maxErr = std::fmax(maxErr, (double)fabsf(y0[(size_t)i] - y1[(size_t)i]));

    // F16 rows (constructed with valid small fp16 bit patterns).
    std::vector<uint16_t> wh((size_t)n);
    for (int i = 0; i < n; i++) {
        const uint16_t sign = (uint16_t)((rng() & 1u) << 15);
        const uint16_t exp = (uint16_t)((7 + (int)(rng() % 8u)) << 10);
        const uint16_t mant = (uint16_t)(rng() & 0x3FFu);
        wh[(size_t)i] = (uint16_t)(sign | exp | mant);
    }
    ref = ggmlDotRowScalar(1, reinterpret_cast<const uint8_t*>(wh.data()), x.data(), n);
    got = kernels::dotF16(reinterpret_cast<const uint8_t*>(wh.data()), x.data(), n);
    maxErr = std::fmax(maxErr, (double)fabsf(ref - got));

    // Q8_0 / Q4_0 block rows.
    const int nb = n / 32;
    const uint16_t dHalf = 0x2400; // 0.015625
    std::vector<uint8_t> wq((size_t)nb * 34);
    for (int b = 0; b < nb; b++) {
        std::memcpy(&wq[(size_t)b * 34], &dHalf, 2);
        for (int j = 0; j < 32; j++) wq[(size_t)b * 34 + 2 + j] = (uint8_t)(int8_t)ui(rng);
    }
    ref = ggmlDotRowScalar(8, wq.data(), x.data(), n);
    got = kernels::dotQ8_0(wq.data(), x.data(), n);
    maxErr = std::fmax(maxErr, (double)fabsf(ref - got));

    std::vector<uint8_t> w4((size_t)nb * 18);
    for (int b = 0; b < nb; b++) {
        std::memcpy(&w4[(size_t)b * 18], &dHalf, 2);
        for (int j = 0; j < 16; j++) w4[(size_t)b * 18 + 2 + j] = (uint8_t)(rng() & 0xFFu);
    }
    ref = ggmlDotRowScalar(2, w4.data(), x.data(), n);
    got = kernels::dotQ4_0(w4.data(), x.data(), n);
    maxErr = std::fmax(maxErr, (double)fabsf(ref - got));

    // Q4_K super-block: 256 values / 144 bytes (d=dmin=2^-8, random 6-bit scale/min bytes and 4-bit quants)
    const int nk = 256;
    std::vector<uint8_t> wk((size_t)nk / 256 * 144);
    const uint16_t dkHalf = 0x1C00; // 2^-8
    for (int b = 0; b < nk / 256; b++) {
        uint8_t* blk = wk.data() + (size_t)b * 144;
        std::memcpy(blk, &dkHalf, 2);
        std::memcpy(blk + 2, &dkHalf, 2);
        for (int j = 0; j < 12; j++) blk[4 + j] = (uint8_t)(rng() & 0xFFu);
        for (int j = 0; j < 128; j++) blk[16 + j] = (uint8_t)(rng() & 0xFFu);
    }
    std::vector<float> xk((size_t)nk);
    for (auto& v : xk) v = uf(rng);
    ref = ggmlDotRowScalar(12, wk.data(), xk.data(), nk);
    got = kernels::dotQ4_K(wk.data(), xk.data(), nk);
    maxErr = std::fmax(maxErr, (double)fabsf(ref - got));

    // Q6_K super-block: 256 values / 210 bytes (d=2^-8, random int8 sub-block
    // scales, random low-nibble ql and 2-bit qh payloads). Scalar-only today;
    // checks the dispatch table row against the scalar reference.
    std::vector<uint8_t> w6((size_t)nk / 256 * 210);
    for (int b = 0; b < nk / 256; b++) {
        uint8_t* blk = w6.data() + (size_t)b * 210;
        std::memcpy(blk, &dkHalf, 2);
        for (int j = 0; j < 16; j++) blk[2 + j] = (uint8_t)(rng() & 0xFFu);
        for (int j = 0; j < 128; j++) blk[18 + j] = (uint8_t)(rng() & 0xFFu);
        for (int j = 0; j < 64; j++) blk[146 + j] = (uint8_t)(rng() & 0xFFu);
    }
    std::vector<float> x6((size_t)nk);
    for (auto& v : x6) v = uf(rng);
    ref = ggmlDotRowScalar(14, w6.data(), x6.data(), nk);
    got = kernels::dotQ6_K(w6.data(), x6.data(), nk);
    maxErr = std::fmax(maxErr, (double)fabsf(ref - got));

    if (outSimdAvx2) *outSimdAvx2 = kernels::avx2Enabled() ? 1 : 0;
    if (outMaxAbsDiff) *outMaxAbsDiff = maxErr;
    return maxErr < 2e-3 ? 0 : 1;
}

int fvSpecSnapshot(FvContext* ctx) {
    if (!ctx) return -1;
    try {
        ctx->model.specSnapshotGdn();
        return ctx->model.nPast();
    } catch (...) {
        return -1;
    }
}

int fvSpecRollback(FvContext* ctx, int past) {
    if (!ctx || past < 0) return -1;
    try {
        ctx->model.specRestoreGdn();
        ctx->model.rewindTo(past);
        return 0;
    } catch (...) {
        return -1;
    }
}

const float* fvSpecVerify(FvContext* ctx, const int* drafts, int nDrafts, int startPos, int* outArgmax) {
    if (!ctx || !drafts || nDrafts <= 0) return nullptr;
    try {
        std::vector<int> tokens(drafts, drafts + nDrafts);
        std::vector<int> argmax;
        ctx->model.forwardBatch(tokens, startPos, ctx->model.specLogitsStorage(), &argmax);
        if (outArgmax) {
            std::memcpy(outArgmax, argmax.data(), sizeof(int) * (size_t)nDrafts);
        }
        return ctx->model.specLogitsStorage().data();
    } catch (...) {
        return nullptr;
    }
}

int fvPrefetchTokens(FvContext* ctx, const int* ids, int nIds) {
    if (!ctx || nIds < 0 || (nIds > 0 && !ids)) return -1;
    try {
        if (nIds > 0) ctx->model.prefetchEmbeddingRows(ids, nIds);
        return 0;
    } catch (...) {
        return -1;
    }
}

int fvSetSessions(FvContext* ctx, int n) {
    if (!ctx) return -1;
    try {
        return ctx->model.allocSessions(n);
    } catch (...) {
        return -1;
    }
}

int fvSelectSession(FvContext* ctx, int idx) {
    if (!ctx) return -1;
    try {
        return ctx->model.selectSession(idx);
    } catch (...) {
        return -1;
    }
}

int fvSessionCount(const FvContext* ctx) { return ctx ? ctx->model.sessionCount() : 0; }

int fvSessionPast(const FvContext* ctx, int idx) { return ctx ? ctx->model.sessionPast(idx) : -1; }

int fvReleaseSession(FvContext* ctx, int idx) {
    if (!ctx) return -1;
    try {
        return ctx->model.releaseSession(idx);
    } catch (...) {
        return -1;
    }
}

int fvBatchStep(FvContext* ctx, const int* sessionIdx, const int* tokenIds, const int* startPos, int nB,
                float* outLogits, int* outArgmax) {
    if (!ctx || nB <= 0 || !sessionIdx || !tokenIds || !startPos || !outLogits) return -1;
    try {
        std::vector<int> idx(sessionIdx, sessionIdx + nB);
        std::vector<int> toks(tokenIds, tokenIds + nB);
        std::vector<int> pos(startPos, startPos + nB);
        std::vector<int> argmax;
        ctx->model.forwardBatchSessions(idx.data(), toks.data(), pos.data(), nB, ctx->model.specLogitsStorage(),
                                        &argmax);
        const int V = ctx->model.vocabSize();
        std::memcpy(outLogits, ctx->model.specLogitsStorage().data(), sizeof(float) * (size_t)nB * (size_t)V);
        if (outArgmax) {
            std::memcpy(outArgmax, argmax.data(), sizeof(int) * (size_t)nB);
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

} // extern "C"
