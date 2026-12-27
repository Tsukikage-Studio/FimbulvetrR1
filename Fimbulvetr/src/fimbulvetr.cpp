// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tsukikage-Studio / JingYiZhang
// Created: 2026-12-27
//
// Implementation of the fimbulvetr.h pure C ABI on top of FrostMolModel.
// Every entry point catches exceptions so no C++ unwinding crosses the ABI.

#include "fimbulvetr.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "kernels.h"
#include "model.h"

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

int fvKvWindow(const FvContext* ctx) { return ctx ? ctx->model.kvWindow() : 0; }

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
    if (!ctx || !ids || nIds < 0) return -1;
    try {
        std::vector<int> v(ids, ids + nIds);
        std::string s = ctx->model.tok().decode(v, skipSpecial != 0);
        int need = (int)s.size() + 1;
        if (!outBuf || outCap < need) return -need;
        std::memcpy(outBuf, s.c_str(), (size_t)need);
        return (int)s.size();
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

} // extern "C"
