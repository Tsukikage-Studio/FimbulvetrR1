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
/* 1 when the KV cache stores Q4_0 block-quantized rows (FIMBULVETR_KV_Q4=1). */
int fvKvQ4(const FvContext* ctx);
/* Sliding window size in tokens (0 = full context; FIMBULVETR_KV_WINDOW=N). */
int fvKvWindow(const FvContext* ctx);

/* Read-only model metadata snapshot (architecture, tensor shapes, KV options).
 * The caller MUST set out->structSize = sizeof(FvModelInfo) before calling
 * fvModelInfo(); the library only writes fields that fit inside structSize, so
 * a newer library stays compatible with an older host layout. Returns 0 on
 * success, -1 when ctx/out is null or structSize is below the v1 layout size
 * (structSize + 16 fields). */
typedef struct FvModelInfo {
    int structSize; /* caller-provided: sizeof(FvModelInfo) */
    int arch; /* 0 = frostmol, 1 = fimbulvetr */
    int vocabSize;
    int layerCount;
    int embeddingLength;
    int headCount;
    int headCountKv;
    int headDim; /* frostmol: per-head Q/K dim; fimbulvetr: qk_head_dim */
    int feedForwardLength;
    int expertCount;
    int expertUsedCount;
    int contextLength;
    int tieWordEmbeddings;
    int kvFp16;
    int kvWindow;
    int weightsMapped; /* 1 = weights served from an mmap view */
    int kvQ4; /* v1.1: 1 = Q4_0 block-quantized KV cache (FIMBULVETR_KV_Q4=1) */
} FvModelInfo;

int fvModelInfo(const FvContext* ctx, FvModelInfo* out);

/* Encode text (parseSpecial != 0 recognizes special tokens). Returns the
 * required token count; writes outIds when non-null and maxIds is large
 * enough. Returns a negative value on error. */
int fvEncode(const FvContext* ctx, const char* text, int parseSpecial, int* outIds, int maxIds);

/* Decode token ids to UTF-8 (skipSpecial != 0 omits special tokens). Returns
 * the byte count written without the trailing NUL (0 for an empty result,
 * including nIds == 0); when the result is non-empty and outBuf is null /
 * outCap is too small, returns the negative required size -(bytes + 1)
 * (always <= -2, so it is never confused with the -1 error return). */
int fvDecode(const FvContext* ctx, const int* ids, int nIds, int skipSpecial, char* outBuf, int outCap);

/* Look up a token string (e.g. "<|im_end|>") in the vocabulary. Returns its
 * id, or -1 when absent. */
int fvTokenId(const FvContext* ctx, const char* token);

/* 1 = special/control token, 0 = ordinary token, -1 on error. */
int fvIsSpecialId(const FvContext* ctx, int id);

/* Raw vocabulary string of a token id (not byte-mapped, no special filter).
 * Same buffer convention as fvDecode: returns bytes written without NUL
 * (0 for an empty token string); when non-empty and outBuf is null / outCap
 * is too small returns the negative required size -(bytes + 1) (<= -2);
 * -1 on error. */
int fvRawToken(const FvContext* ctx, int id, char* outBuf, int outCap);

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

/* Compare the SIMD kernels against the scalar reference on synthetic inputs
 * (no model needed): F32 / F16 / Q8_0 / Q4_0 rows and one 256-value Q4_K
 * super-block. Returns 0 when the max abs diff is below 2e-3, 1 on mismatch.
 * When non-null, outSimdAvx2 receives 1 if AVX2 is active and outMaxAbsDiff
 * receives the largest observed abs difference (always 0 on scalar-only
 * builds, where the kernels are compared against themselves). */
int fvKernelSelfTest(int* outSimdAvx2, double* outMaxAbsDiff);

/* ---- P4 speculative decoding (greedy verification) ----
 * Cycle protocol (host-driven): snapshot -> verify a draft batch -> accept the
 * longest prefix that matches the greedy argmax -> either roll back to the
 * accepted length or keep the batch. All entry points are safe to skip: a
 * host that never calls them gets the plain fvForward/fvPrefill behavior. */

/* Snapshot the mutable non-KV state (GDN recurrent matrices) before a draft
 * cycle. Returns the KV position count to pass to fvSpecRollback, or -1 on
 * error. One snapshot slot: a new call overwrites the previous one. */
int fvSpecSnapshot(FvContext* ctx);

/* Rewind the KV cache to `past` tokens and restore the last fvSpecSnapshot
 * state. After a rollback the host must re-forward the actually emitted
 * tokens from position `past`. Returns 0 on success, -1 on error. */
int fvSpecRollback(FvContext* ctx, int past);

/* Batched verification: forwards drafts[0..nDrafts) at absolute position
 * startPos with every weight projection batched (weight rows streamed once
 * for the whole batch; bit-identical to nDrafts sequential fvForward calls).
 * outArgmax (may be null) receives nDrafts greedy argmax values: entry i is
 * the greedy token predicted AFTER consuming drafts[0..i]. Returns the logits
 * pointer of the LAST draft position (length fvVocabSize()), or NULL on
 * error. The pointer stays valid until the next fvForward/fvPrefill/
 * fvSpecVerify/fvReset/fvDestroy call. */
const float* fvSpecVerify(FvContext* ctx, const int* drafts, int nDrafts, int startPos, int* outArgmax);

/* PLE-style prefetch hint for the embedding rows (and untied lm_head rows) of
 * ids[0..nIds): pages in the weight bytes before a batched forward. Pure
 * performance hint; never changes numerical results. Returns 0 on success,
 * -1 on error. */
int fvPrefetchTokens(FvContext* ctx, const int* ids, int nIds);

/* ---- P5 multi-session batch decode ----
 * One fvContext can hold several independent sessions (each with its own KV
 * cache, locked prefix and position counter). The legacy single-session API
 * above always operates on the ACTIVE session (index 0 by default; switch
 * with fvSelectSession). fvBatchStep forwards one token per session in a
 * single weight pass, which is what turns N concurrent streams into one
 * bandwidth-bounded decode. */

/* Allocate n sessions (>= 1). Existing sessions keep their state; newly added
 * ones start empty (past = 0, no prefix). Shrinking drops the tail sessions.
 * The active index resets to 0 when the previous one no longer exists.
 * Returns the session count, or -1 on error. */
int fvSetSessions(FvContext* ctx, int n);

/* Select the session the legacy API (fvForward/fvPrefill/fvReset/fvSetPrefix/
 * fvPast/fvLogits/...) acts on. Returns 0 on success, -1 on a bad index. */
int fvSelectSession(FvContext* ctx, int idx);

/* Number of sessions allocated (>= 1). */
int fvSessionCount(const FvContext* ctx);

/* Position counter (tokens processed) of an arbitrary session, independent of
 * the active selection. -1 on a bad index. */
int fvSessionPast(const FvContext* ctx, int idx);

/* Free one session's KV/GDN storage and reset its bookkeeping (position
 * counter, locked prefix). The session index stays valid: its rows are
 * reallocated lazily on the next forward/prefill, so the memory of an idle
 * session pool scales with ACTIVE sessions only. Returns 0 on success, -1 on
 * a bad index or error. */
int fvReleaseSession(FvContext* ctx, int idx);

/* One batched decode step: forwards tokenIds[t] at startPos[t] for session
 * sessionIdx[t], t in [0, nB). Embedding, per-layer projections, dense FFN
 * and lm_head stream their weights once for the whole batch; attention,
 * cache writes and GDN recurrences run per session against that session's
 * storage. Bit-identical to nB sequential fvForward calls on the same
 * starting states. outLogits (must hold nB * fvVocabSize() floats) receives
 * session-major logits rows; outArgmax (may be NULL) receives nB greedy
 * argmax values. Sessions absent from the batch keep their state. Returns 0
 * on success, -1 on error (bad arguments, position beyond a session's
 * context, or token id out of range). */
int fvBatchStep(FvContext* ctx, const int* sessionIdx, const int* tokenIds, const int* startPos, int nB,
                float* outLogits, int* outArgmax);

#ifdef __cplusplus
}
#endif
