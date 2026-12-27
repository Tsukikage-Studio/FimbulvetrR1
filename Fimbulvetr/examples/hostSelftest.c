/* hostSelftest.c - pure C host embedding self-test for the fimbulvetr.h ABI.
 *
 * Exercises every exported ABI function the way an external host would
 * (UE plugin / CLI): create, query, two-pass encode, forward loop, greedy
 * decode, reset + deterministic replay, error path, destroy.
 *
 * Usage: host_selftest.exe <model.gguf> [maxNewTokens]
 * Exit code 0 = all checks passed.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fimbulvetr.h"

#ifdef _WIN32
#include <windows.h>
#endif

/* Copy the logits pointer content out immediately: the ABI only guarantees
 * validity until the next fvForward/fvReset/fvDestroy call. */
static int argmax(const float* logits, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

static int check(int cond, const char* what) {
    printf("[host] %-34s %s\n", what, cond ? "OK" : "FAIL");
    return cond ? 0 : 1;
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

    /* --- create the real context --- */
    FvContext* ctx = fvCreate(modelPath, 4, 0, err, (int)sizeof err);
    failures += check(ctx != NULL, "fvCreate");
    if (!ctx) return 1;
    failures += check(fvVocabSize(ctx) > 0, "fvVocabSize > 0");
    failures += check(fvThreadCount(ctx) > 0, "fvThreadCount > 0");
    printf("[host] vocab=%d threads=%d avx2=%d\n",
           fvVocabSize(ctx), fvThreadCount(ctx), fvSimdAvx2(ctx));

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

    /* --- generation, then reset + deterministic replay --- */
    int* out1 = (int*)malloc((size_t)maxNew * sizeof(int));
    int* out2 = (int*)malloc((size_t)maxNew * sizeof(int));
    int n1 = runGeneration(ctx, ids, got, maxNew, out1);
    failures += check(n1 > 0, "fvForward generation loop");
    fvReset(ctx);
    int n2 = runGeneration(ctx, ids, got, maxNew, out2);
    int same = (n1 == n2) && (n1 <= 0 || memcmp(out1, out2, (size_t)n1 * sizeof(int)) == 0);
    failures += check(same, "fvReset + greedy replay is deterministic");

    /* --- decode the answer --- */
    /* ABI convention: missing/short buffer returns the NEGATIVE required
     * size (including NUL); success returns the byte count without NUL. */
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
    fvDestroy(ctx);
    failures += check(1, "fvDestroy");
    printf("[host] %s (%d failure(s))\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
