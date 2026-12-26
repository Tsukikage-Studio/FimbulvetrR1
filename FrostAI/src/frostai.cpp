#include "frostai.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "kernels.h"
#include "model.h"

struct FaContext {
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

FaContext* faCreate(const char* ggufPath, int threads, int maxCtx, char* errBuf, int errCap) {
    if (errBuf && errCap > 0) errBuf[0] = '\0';
    if (!ggufPath || !*ggufPath) {
        writeError(errBuf, errCap, "ggufPath 为空");
        return nullptr;
    }
    FaContext* ctx = new (std::nothrow) FaContext();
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

void faDestroy(FaContext* ctx) { delete ctx; }

void faReset(FaContext* ctx) {
    if (ctx) ctx->model.reset();
}

int faVocabSize(const FaContext* ctx) { return ctx ? ctx->model.vocabSize() : 0; }

int faThreadCount(const FaContext* ctx) { return ctx ? ctx->model.threadCount() : 0; }

int faSimdAvx2(const FaContext* ctx) {
    (void)ctx;
    return kernels::avx2Enabled() ? 1 : 0;
}

int faEncode(const FaContext* ctx, const char* text, int parseSpecial, int* outIds, int maxIds) {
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

int faDecode(const FaContext* ctx, const int* ids, int nIds, int skipSpecial, char* outBuf, int outCap) {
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

const float* faForward(FaContext* ctx, int tokenId, int pos) {
    if (!ctx) return nullptr;
    try {
        return ctx->model.forward(tokenId, pos).data();
    } catch (...) {
        return nullptr;
    }
}

} // extern "C"
