/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Tsukikage-Studio / JingYiZhang
 * Created: 2026-12-27
 *
 * Fimbulvetr stable C ABI: linked by the CLI, the UE plugin
 * (FimbulvetrRuntime) and any other host. All functions are exception-safe
 * (errors never propagate as C++ exceptions) and no C++ type crosses the
 * boundary. Positions are 0-based absolute token positions; one fvReset()
 * starts a new session.
 */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FvContext FvContext;

/* Load a GGUF model. threads <= 0 picks the hardware concurrency (capped at
 * 16); maxCtx <= 0 uses the GGUF context_length. Returns a handle or NULL
 * with a UTF-8 error message written to errBuf. */
FvContext* fvCreate(const char* ggufPath, int threads, int maxCtx, char* errBuf, int errCap);

void fvDestroy(FvContext* ctx);

/* Start a new session. Clears the KV cache (or rewinds it to the locked
 * prefix snapshot set by fvSetPrefix) and resets expert load statistics. */
void fvReset(FvContext* ctx);

int fvVocabSize(const FvContext* ctx);
int fvThreadCount(const FvContext* ctx);
/* 1 = runtime AVX2 kernels active; 0 = scalar fallback. */
int fvSimdAvx2(const FvContext* ctx);
/* Architecture code: 0 = frostmol, 1 = fimbulvetr; -1 on error. */
int fvArchitecture(const FvContext* ctx);
/* 1 when the KV cache stores fp16 rows (FIMBULVETR_KV_FP16=1). */
int fvKvFp16(const FvContext* ctx);
/* Sliding window size in tokens (0 = full context; FIMBULVETR_KV_WINDOW=N). */
int fvKvWindow(const FvContext* ctx);

/* Encode text (parseSpecial != 0 recognizes special tokens). Returns the
 * required token count; writes outIds when non-null and maxIds is large
 * enough. Returns a negative value on error. */
int fvEncode(const FvContext* ctx, const char* text, int parseSpecial, int* outIds, int maxIds);

/* Decode token ids to UTF-8 (skipSpecial != 0 omits special tokens). Returns
 * the byte count written without the trailing NUL; when outBuf is null or
 * outCap is too small returns the negative required size (including NUL). */
int fvDecode(const FvContext* ctx, const int* ids, int nIds, int skipSpecial, char* outBuf, int outCap);

/* Forward one token at absolute position pos. Returns a pointer to logits of
 * length fvVocabSize(). The pointer stays valid until the next
 * fvForward/fvPrefill/fvReset/fvDestroy call; NULL on error. */
const float* fvForward(FvContext* ctx, int tokenId, int pos);

/* Batch prefill tokenIds[0..nTokens) starting at absolute position startPos.
 * Runs the transformer body for all tokens but projects the lm_head only on
 * the last one (prompt positions never need logits), cutting prefill cost.
 * Returns the logits pointer of the last token, or NULL on error. */
const float* fvPrefill(FvContext* ctx, const int* tokenIds, int nTokens, int startPos);

/* Number of token positions currently processed into the KV cache. */
int fvPast(const FvContext* ctx);

/* Pointer to the logits produced by the most recent forward/prefill. */
const float* fvLogits(const FvContext* ctx);

/* Lock a reusable prefix (system prompt / persona): runs ids once at position
 * 0 and snapshots their KV rows plus the resulting logits. Every following
 * fvReset() rewinds the cache to this prefix, so the next prompt only needs
 * the suffix prefilled. nIds == 0 just clears the prefix. Returns the prefix
 * length (>= 0) or a negative value on error. */
int fvSetPrefix(FvContext* ctx, const int* ids, int nIds);
/* Locked prefix length in tokens (0 when none). */
int fvPrefixLength(const FvContext* ctx);

/* MoE expert width for the fimbulvetr architecture (1 for dense models). */
int fvExpertCount(const FvContext* ctx);

/* Cumulative routed-token counts per expert since the last reset, laid out
 * as out[layer * fvExpertCount() + expert]. Returns the total entry count
 * (nLayer * nExpert) and fills out when non-null and cap >= total; negative
 * on error. Dense models return zeros. */
int fvExpertLoads(const FvContext* ctx, uint64_t* out, int cap);
void fvClearExpertStats(FvContext* ctx);

#ifdef __cplusplus
}
#endif
