/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Tsukikage-Studio / JingYiZhang
 * Created: 2026-12-27
 *
 * hostSelftest.c - pure C host embedding self-test for the fimbulvetr.h ABI.
 * Exercises every exported ABI function the way an external host would
 * (UE plugin / CLI): create, query, encode, forward/prefill equivalence,
 * locked-prefix reuse, generation, reset + deterministic replay, expert load
 * statistics and error paths. Exit code 0 = all checks passed.
 *
 * Usage: host_selftest.exe <model.gguf> [maxNewTokens]
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/fimbulvetr.h"

#ifdef _WIN32
#include <windows.h>
#endif

/* Copy the logits pointer content out immediately: the ABI only guarantees
 * validity until the next fvForward/fvPrefill/fvReset/fvDestroy call. */
static int argmax(const float* logits, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

static int check(int cond, const char* what) {
    printf("[host] %-40s %s\n", what, cond ? "OK" : "FAIL");
    return cond ? 0 : 1;
}

static float maxAbsDiff(const float* a, const float* b, int n) {
    float m = 0.f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static int runGeneration(FvContext* ctx, const int* promptIds, int nPrompt,
                         int maxNew, int* outIds) {
    int pos = 0;
    const float* logits = NULL;
    for (int i = 0; i < nPrompt; i++) {
        logits = fvForward(ctx, promptIds[i], pos++);
        if (!logits) return -1;
    }
    int n = 0;
    for (int k = 0; k < maxNew; k++) {
        int next = argmax(logits, fvVocabSize(ctx));
        if (next == 0) break; /* <|endoftext|> */
        outIds[n++] = next;
        logits = fvForward(ctx, next, pos++);
        if (!logits) return -1;
    }
    return n;
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    /* Unbuffered progress output: a hard crash (segfault / fast-fail) must not
     * swallow the log lines that identify the failing check. */
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) {
        fprintf(stderr, "usage: host_selftest <model.gguf> [maxNewTokens]\n");
        return 2;
    }
    const char* modelPath = argv[1];
    int maxNew = (argc > 2) ? atoi(argv[2]) : 16;
    int failures = 0;
    char err[256];

    /* --- error path: invalid model must fail cleanly, no exceptions leak --- */
    FvContext* bad = fvCreate("no_such_model.gguf", 4, 0, err, (int)sizeof err);
    failures += check(bad == NULL, "fvCreate(bad path) returns NULL");
    failures += check(err[0] != '\0', "error buffer filled");

    /* --- kernel self-test through the ABI (no model needed) --- */
    int ksimd = -1;
    double kerr = -1.0;
    int krc = fvKernelSelfTest(&ksimd, &kerr);
    failures += check(krc == 0 && kerr >= 0.0 && (ksimd == 0 || ksimd == 1), "fvKernelSelfTest");
    printf("[host] selftest simd=%d maxAbsDiff=%.3e\n", ksimd, kerr);

    /* --- create the real context --- */
    FvContext* ctx = fvCreate(modelPath, 4, 0, err, (int)sizeof err);
    failures += check(ctx != NULL, "fvCreate");
    if (!ctx) return 1;
    const int vocab = fvVocabSize(ctx);
    failures += check(vocab > 0, "fvVocabSize > 0");
    failures += check(fvThreadCount(ctx) > 0, "fvThreadCount > 0");
    printf("[host] arch=%d vocab=%d threads=%d avx2=%d kvFp16=%d kvQ4=%d kvWindow=%d experts=%d\n",
           fvArchitecture(ctx), vocab, fvThreadCount(ctx), fvSimdAvx2(ctx),
           fvKvFp16(ctx), fvKvQ4(ctx), fvKvWindow(ctx), fvExpertCount(ctx));

    /* --- metadata snapshot agrees with the scalar getters --- */
    FvModelInfo info;
    memset(&info, 0, sizeof info);
    info.structSize = (int)sizeof info;
    int infoRc = fvModelInfo(ctx, &info);
    failures += check(infoRc == 0, "fvModelInfo");
    failures += check(info.arch == fvArchitecture(ctx) && info.vocabSize == vocab &&
                      info.kvFp16 == fvKvFp16(ctx) && info.kvQ4 == fvKvQ4(ctx) &&
                      info.kvWindow == fvKvWindow(ctx) &&
                      info.expertCount == fvExpertCount(ctx) && info.contextLength > 0 &&
                      info.layerCount > 0 && info.embeddingLength > 0 &&
                      (info.weightsMapped == 0 || info.weightsMapped == 1),
                      "fvModelInfo matches scalar getters");
    failures += check(fvModelInfo(ctx, NULL) != 0, "fvModelInfo rejects NULL out");
    FvModelInfo badInfo;
    memset(&badInfo, 0, sizeof badInfo);
    badInfo.structSize = (int)sizeof(int);
    failures += check(fvModelInfo(ctx, &badInfo) != 0, "fvModelInfo rejects small structSize");

    /* --- two-pass encode: size query then fill --- */
    const char* prompt =
        "<|im_start|>user\nWhat is attention?\n<|im_end|>\n<|im_start|>assistant\n";
    int need = fvEncode(ctx, prompt, 1, NULL, 0);
    failures += check(need > 0, "fvEncode size query");
    if (need <= 0) return 1;
    int* ids = (int*)malloc((size_t)need * sizeof(int));
    int got = fvEncode(ctx, prompt, 1, ids, need);
    failures += check(got == need, "fvEncode two-pass count matches");
    int* idsSmall = (int*)malloc((size_t)need * sizeof(int));
    int gotSmall = fvEncode(ctx, prompt, 1, idsSmall, need - 1);
    failures += check(gotSmall == need, "fvEncode reports full size on short buffer");

    /* --- tokenizer metadata queries --- */
    int imEnd = fvTokenId(ctx, "<|im_end|>");
    failures += check(imEnd >= 0 && fvIsSpecialId(ctx, imEnd) == 1, "fvTokenId / fvIsSpecialId special");
    failures += check(fvTokenId(ctx, "no_such_token_xyz") < 0, "fvTokenId missing returns -1");
    int rawNeed = fvRawToken(ctx, ids[0], NULL, 0);
    int rawOk = 0;
    if (rawNeed < 0) {
        char* raw = (char*)malloc((size_t)(-rawNeed));
        int rawGot = fvRawToken(ctx, ids[0], raw, -rawNeed);
        rawOk = (rawGot == -rawNeed - 1);
        free(raw);
    }
    failures += check(rawOk, "fvRawToken two-pass size");
    /* Empty results return 0 and never collide with the -1 error code. */
    failures += check(fvDecode(ctx, NULL, 0, 1, NULL, 0) == 0, "fvDecode empty input returns 0");
    failures += check(fvDecode(ctx, &imEnd, 1, 1, NULL, 0) == 0, "fvDecode empty result returns 0");

    /* --- fvForward loop vs fvPrefill produce the same final logits --- */
    float* logitsFwd = (float*)malloc((size_t)vocab * sizeof(float));
    float* logitsPre = (float*)malloc((size_t)vocab * sizeof(float));
    float* logitsPfx = (float*)malloc((size_t)vocab * sizeof(float));
    fvReset(ctx);
    const float* lp = NULL;
    for (int i = 0; i < got; i++) {
        lp = fvForward(ctx, ids[i], i);
        if (!lp) break;
    }
    failures += check(lp != NULL, "fvForward loop runs prompt");
    if (lp) memcpy(logitsFwd, lp, (size_t)vocab * sizeof(float));
    failures += check(fvPast(ctx) == got, "fvPast tracks forwarded tokens");

    fvReset(ctx);
    lp = fvPrefill(ctx, ids, got, 0);
    failures += check(lp != NULL && lp == fvLogits(ctx), "fvPrefill returns fvLogits pointer");
    failures += check(fvPast(ctx) == got, "fvPast after fvPrefill");
    if (lp) memcpy(logitsPre, lp, (size_t)vocab * sizeof(float));
    float diff = maxAbsDiff(logitsFwd, logitsPre, vocab);
    failures += check(diff < 1e-4f, "fvPrefill matches fvForward logits");
    if (diff >= 1e-4f) printf("[host]   maxAbsDiff=%.3e\n", diff);

    failures += check(fvPrefill(ctx, ids, got, -1) == NULL, "fvPrefill rejects bad startPos");

    /* --- invalid startPos check via direct call (function returns NULL) --- */
    failures += check(fvPrefill(ctx, ids, 0, 0) == NULL, "fvPrefill rejects empty batch");

    /* --- locked prefix: prefix once, then only the suffix is prefilled ---
     * Windowed fixtures may legitimately have a per-layer slot count below the
     * requested prefix (setPrefix then fails cleanly with a negative return);
     * skip the prefix block in that case instead of asserting. */
    const int prefixLen = got / 2;
    fvReset(ctx);
    int rc = fvSetPrefix(ctx, ids, prefixLen);
    if (rc < 0) {
        printf("[host] prefix checks skipped: prefix %d exceeds kv capacity\n", prefixLen);
    } else {
        failures += check(rc == prefixLen, "fvSetPrefix returns prefix length");
        failures += check(fvPrefixLength(ctx) == prefixLen, "fvPrefixLength");
        failures += check(fvPast(ctx) == prefixLen, "fvPast == prefix after setPrefix");
        /* Prefix prefill must reproduce the prefix's last-token logits. */
        float* logitsPrefixOwn = (float*)malloc((size_t)vocab * sizeof(float));
        if (fvLogits(ctx)) memcpy(logitsPrefixOwn, fvLogits(ctx), (size_t)vocab * sizeof(float));

        lp = fvPrefill(ctx, ids + prefixLen, got - prefixLen, prefixLen);
        failures += check(lp != NULL, "fvPrefill suffix after prefix");
        if (lp) memcpy(logitsPfx, lp, (size_t)vocab * sizeof(float));
        diff = maxAbsDiff(logitsPre, logitsPfx, vocab);
        failures += check(diff < 1e-4f, "prefix + suffix logits == full prefill");
        if (diff >= 1e-4f) printf("[host]   maxAbsDiff=%.3e\n", diff);

        /* reset() rewinds to the prefix snapshot instead of clearing everything */
        fvReset(ctx);
        failures += check(fvPast(ctx) == prefixLen, "fvReset rewinds to locked prefix");
        failures += check(fvLogits(ctx) != NULL &&
                          maxAbsDiff(logitsPrefixOwn, fvLogits(ctx), vocab) < 1e-6f,
                          "fvReset restores prefix logits");
        lp = fvPrefill(ctx, ids + prefixLen, got - prefixLen, prefixLen);
        float* logitsPfx2 = (float*)malloc((size_t)vocab * sizeof(float));
        if (lp) memcpy(logitsPfx2, lp, (size_t)vocab * sizeof(float));
        diff = maxAbsDiff(logitsPre, logitsPfx2, vocab);
        failures += check(diff < 1e-4f, "reused prefix logits == full prefill");
        if (diff >= 1e-4f) printf("[host]   maxAbsDiff=%.3e\n", diff);
        failures += check(fvPast(ctx) == got, "fvPast after prefix reuse");
        free(logitsPrefixOwn);
        free(logitsPfx2);
    }

    /* clearing the prefix makes the next reset a full clear */
    fvSetPrefix(ctx, NULL, 0);
    fvReset(ctx);
    failures += check(fvPrefixLength(ctx) == 0 && fvPast(ctx) == 0, "clearPrefix + reset clears cache");

    /* --- generation, then reset + deterministic replay --- */
    int* out1 = (int*)malloc((size_t)maxNew * sizeof(int));
    int* out2 = (int*)malloc((size_t)maxNew * sizeof(int));
    fvReset(ctx);
    int n1 = runGeneration(ctx, ids, got, maxNew, out1);
    failures += check(n1 > 0, "fvForward generation loop");
    fvReset(ctx);
    int n2 = runGeneration(ctx, ids, got, maxNew, out2);
    int same = (n1 == n2) && (n1 <= 0 || memcmp(out1, out2, (size_t)n1 * sizeof(int)) == 0);
    failures += check(same, "fvReset + greedy replay is deterministic");

    /* --- expert load statistics (fimbulvetr MoE models only) --- */
    const int nExperts = fvExpertCount(ctx);
    if (nExperts > 1) {
        /* Counts are accumulated per routed token and cleared by fvReset. */
        int total = fvExpertLoads(ctx, NULL, 0);
        uint64_t* loads = (uint64_t*)malloc((size_t)(total > 0 ? total : 1) * sizeof(uint64_t));
        fvClearExpertStats(ctx);
        fvReset(ctx);
        fvPrefill(ctx, ids, got, 0);
        int filled = fvExpertLoads(ctx, loads, total);
        uint64_t sum = 0;
        int nonzeroLayers = 0;
        int layers = (total > 0) ? total / nExperts : 0;
        for (int l = 0; l < layers; l++) {
            uint64_t layerSum = 0;
            for (int e = 0; e < nExperts; e++) layerSum += loads[l * nExperts + e];
            sum += layerSum;
            if (layerSum > 0) nonzeroLayers++;
        }
        failures += check(filled == total && total % nExperts == 0, "fvExpertLoads layout");
        failures += check(nonzeroLayers > 0, "MoE layers recorded expert routing");
        /* Every selected expert gets exactly one count per routed token, so
         * the total across all layers is a multiple of token count. */
        failures += check(sum > 0 && (sum % (uint64_t)got) == 0, "expert load sum is consistent");
        uint64_t perToken = sum / (uint64_t)got;
        failures += check(perToken >= 1, "routed experts per token >= 1");
        printf("[host] expert loads: layers=%d experts=%d sum=%llu perToken=%llu\n",
               layers, nExperts, (unsigned long long)sum, (unsigned long long)perToken);
        free(loads);
    } else {
        int total = fvExpertLoads(ctx, NULL, 0);
        failures += check(total >= 0, "fvExpertLoads query on dense model");
    }

    /* --- decode the answer --- */
    /* ABI convention: empty result returns 0; a non-empty result with a
     * missing/short buffer returns the NEGATIVE required size -(bytes + 1)
     * (<= -2, never the -1 error code); success returns bytes without NUL. */
    int decNeed = fvDecode(ctx, out1, n1, 1, NULL, 0);
    if (decNeed < 0) decNeed = -decNeed;
    if (decNeed > 0) {
        char* text = (char*)malloc((size_t)decNeed);
        int decGot = fvDecode(ctx, out1, n1, 1, text, decNeed);
        failures += check(decGot == decNeed - 1, "fvDecode two-pass size");
        printf("[host] answer (%d bytes): ", decGot);
        fwrite(text, 1, (size_t)decGot, stdout);
        printf("\n");
        free(text);
    } else {
        failures += check(0, "fvDecode size query");
    }

    /* --- cleanup --- */
    free(ids); free(idsSmall); free(out1); free(out2);
    free(logitsFwd); free(logitsPre); free(logitsPfx);
    fvDestroy(ctx);
    failures += check(1, "fvDestroy");
    printf("[host] %s (%d failure(s))\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
