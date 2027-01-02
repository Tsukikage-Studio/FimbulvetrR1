// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tsukikage-Studio / JingYiZhang
// Created: 2026-12-27
//
// Model layer of the Fimbulvetr CPU inference engine: GGUF weight loading,
// per-architecture forward passes (frostmol dense / fimbulvetr MLA+MoE), KV
// cache management (fp32 / fp16 / fp8-e4m3 / Q4_0 storage, optional sliding
// window, locked reusable prefix) and expert load statistics.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "parallel.h"
#include "tokenizer.h"

// Architecture tag from general.architecture. The engine dispatches at load
// time and keeps each forward path separate so the frostmol dense path stays
// byte-for-byte unchanged when new architectures are added.
enum class ModelArch : int {
    FrostMol = 0,
    Fimbulvetr = 1,
};

struct ModelConfig {
    ModelArch arch = ModelArch::FrostMol;
    int nVocab = 0;
    int nEmbd = 0;
    int nLayer = 0;
    int nHead = 0;
    int nHeadKv = 0;
    int nFfn = 0;
    int nCtx = 0;
    int headDim = 0; // frostmol: per-head Q/K dim; fimbulvetr: qk_head_dim (nope + rope)
    float rmsEps = 1e-6f;
    float ropeTheta = 1000000.f;
    bool tieWordEmbeddings = true;
    bool qkNorm = false; // frostmol only: per-head Q/K RMSNorm tensors present

    // fimbulvetr MLA dimensions (kv_lora_rank / q_lora_rank / qk_rope_head_dim).
    int qLoraRank = 0;
    int kvLoraRank = 0;
    int ropeDim = 0;
    int vHeadDim = 0;

    // fimbulvetr MoE dimensions. nExpert <= 1 means the model is dense.
    int nExpert = 1;
    int nExpertUsed = 0;
    int nExpertShared = 0;
    int nFfnExpert = 0;
    int nDenseLayer = 0; // first N layers use the dense FFN tensors

    // KV cache options (env controlled: FIMBULVETR_KV_FP16 / FIMBULVETR_KV_FP8
    // / FIMBULVETR_KV_Q4 / FIMBULVETR_KV_WINDOW). kvWindow is the env-forced
    // GLOBAL window (0 = not forced); per-layer metadata windows live in
    // layerWindows_ and win when the env does not force one.
    bool kvFp16 = false;
    bool kvFp8 = false;
    bool kvQ4 = false; // Q4_0 block-quantized KV rows (32 values: fp16 d + 16 nibble bytes)
    int kvWindow = 0; // 0 = full context; >0 = attend only to the last N positions
    int kvSlots = 0;  // MIN token slots across layers (prefix-fit check / ABI)
    int kvRowLen = 0; // floats stored per cached token (layout is arch-specific)
};

// Per-layer dispatch kinds (P0 architecture upgrade route §3.1): the layer
// loop is driven by per-layer specs instead of a whole-model branch;
// token-mixing and FFN kinds compose orthogonally, leaving room for hybrid
// stacks (e.g. SWA/full 5:1, GDN/full 3:1).
enum class MixerKind : int { FullGqa = 0, Mla = 1, Gdn = 2 };
enum class FfnKind : int { Dense = 0, MoE = 1 };

// Per-layer state (P0 §3.2 / P1): each layer state owns exactly one active
// storage (fp32 / fp16 / fp8-e4m3 / Q4_0 KV rows) plus the locked-prefix
// snapshot. The append (writeRow wrapped by the model) / snapshot / restore
// surface stays uniform so later non-KV states (GDN matrix recurrence etc.)
// reuse it. window/slots are the layer's effective sliding window (0 = full
// context) and its cache slot count.
struct LayerState {
    std::vector<float> rows32;    // fp32 KV rows (used when kvFp16=false, kvFp8=false, kvQ4=false)
    std::vector<uint16_t> rows16; // fp16 KV rows (used when kvFp16=true)
    std::vector<uint8_t> rows8;   // fp8-e4m3 KV rows (used when kvFp8=true)
    std::vector<uint8_t> rows4;   // Q4_0 KV row blocks (used when kvQ4=true)
    std::vector<float> snap32;    // prefix snapshot (same mode as active rows)
    std::vector<uint16_t> snap16;
    std::vector<uint8_t> snap8;
    std::vector<uint8_t> snap4;
    // GDN recurrent state (MixerKind::Gdn layers only): [nHead][dk][dv]
    // matrices updated by the gated delta rule; snap is the full-state prefix
    // snapshot (state is position-independent, so it snapshots as a whole).
    std::vector<float> gdnState;
    std::vector<float> gdnSnap;
    int window = 0; // effective sliding window for this layer (0 = full context)
    int slots = 0;  // token slots in this layer's cache (window or nCtx)

    void clearRows() {
        std::fill(rows32.begin(), rows32.end(), 0.f);
        std::fill(rows16.begin(), rows16.end(), (uint16_t)0);
        std::fill(rows8.begin(), rows8.end(), (uint8_t)0);
        std::fill(rows4.begin(), rows4.end(), (uint8_t)0);
        std::fill(gdnState.begin(), gdnState.end(), 0.f);
    }
};

// Per-session mutable state (P5 multi-session batch decode): everything that
// used to be model-global KV bookkeeping. The model owns one ModelState per
// concurrent session; the legacy single-session API operates on the ACTIVE
// session (index 0 by default). forwardBatchSessions() steps several sessions
// in one weight pass while each session keeps its own KV cache, prefix
// snapshot and position counter.
struct ModelState {
    std::vector<LayerState> kv; // per-layer KV/GDN storage of this session
    int nPast = 0;              // token positions processed into the KV cache
    std::vector<float> prefixLogits; // locked-prefix logits snapshot
    int prefixLen = 0;               // locked-prefix token count (0 = none)
};

class FrostMolModel {
public:
    void load(const std::string& ggufPath, int nThreads = 0, int maxCtx = 2048);

    const ModelConfig& cfg() const { return cfg_; }
    const Tokenizer& tok() const { return tok_; }
    int vocabSize() const { return cfg_.nVocab; }
    int threadCount() const { return pool_ ? pool_->threadCount() : 1; }
    int archCode() const { return (int)cfg_.arch; }
    // Whether the GGUF weight payload is served from an mmap view (see GgufFile).
    bool weightsMapped() const { return gf_.isMapped(); }
    bool kvFp16() const { return cfg_.kvFp16; }
    bool kvQ4() const { return cfg_.kvQ4; }
    int kvWindow() const { return cfg_.kvWindow; }
    int expertCount() const { return cfg_.nExpert; }

    // Feed one token at absolute position pos (0-based), returns logits (length
    // vocab) for that position. The KV cache row for pos is written before the
    // attention read, so the cache always holds positions 0..pos after a call.
    const std::vector<float>& forward(int tokenId, int pos);
    // Batch prefill: runs the transformer body for every token so the KV cache
    // is filled, but only projects lm_head for the LAST token because prompt
    // positions never need vocab logits (saves ~20%+ of prefill work at 114M).
    // Returns the cache position after the batch (startPos + tokens.size());
    // the sampling logits are available through logits().
    int prefill(const std::vector<int>& tokens, int startPos);
    // P4 batched forward (speculative verification): runs the transformer
    // body for tokens[startPos .. startPos+k) with all weight projections
    // batched (weight-streamed once for the whole batch) and the per-token
    // attention/RoPE/cache-write loops unchanged, then projects lm_head for
    // every position. Bit-identical to calling forward() per token: the
    // argmax of row i is the greedy token after tokens[0..i]. logitsFlat is
    // resized to [k][vocab] (token-major); argmaxOut (optional) receives the
    // per-position greedy argmax. Returns k.
    int forwardBatch(const std::vector<int>& tokens, int startPos, std::vector<float>& logitsFlat,
                     std::vector<int>* argmaxOut);
    // Current KV cache position count (number of tokens processed).
    int nPast() const { return states_[active_].nPast; }
    // Logits produced by the most recent forward/prefill.
    const std::vector<float>& logits() const { return logits_; }
    // P4: batched-verify logits storage ([k][vocab] after forwardBatch);
    // exposed so the ABI can hand the host a stable pointer.
    std::vector<float>& specLogitsStorage() { return specLogits_; }
    // Clear the KV cache and start a new session. When a prefix is locked the
    // cache is rewound to the prefix snapshot instead of being emptied, so the
    // prefix tokens never need to be prefilled again. Expert load counters are
    // reset here as well (they are per-session diagnostics).
    void reset();

    // Lock tokens as a reusable prefix: runs them once at position 0 and
    // snapshots their KV rows plus the resulting logits. Subsequent reset()
    // calls restore the snapshot and set nPast() back to tokens.size().
    // Returns the prefix length; throws when the prefix does not fit.
    int setPrefix(const std::vector<int>& tokens);
    void clearPrefix();
    int prefixLength() const { return states_[active_].prefixLen; }

    // Cumulative routed-token counts per expert, laid out as
    // [layer * cfg_.nExpert + expert]; cleared by reset()/clearExpertStats().
    const std::vector<uint64_t>& expertLoads() const { return expertLoads_; }
    void clearExpertStats();

    // ---- P4 speculative decoding state management ----
    // Snapshot the mutable non-KV state (GDN recurrent matrices) before a
    // draft/verify cycle; specRestoreGdn() puts it back on rejection. KV rows
    // need no snapshot: rows beyond the rewind point are stale but are always
    // overwritten before any later attention reads them (slot = pos for full
    // caches, pos % slots for ring windows).
    void specSnapshotGdn();
    void specRestoreGdn();
    // Rewind the KV cache position: nPast() drops to `past`; the tokens at
    // positions >= past are logically discarded. Returns past.
    int rewindTo(int past);

    // P4 PLE-style prefetch: hint the OS to page in the embedding rows of the
    // given token ids before a batched forward (plus the untied lm_head rows).
    // Pure performance hint; never changes numerical results.
    void prefetchEmbeddingRows(const int* ids, int nIds) const;

    // ---- P5 multi-session batch decode ----
    // Grow the session array to n (>= 1). Existing sessions keep their state;
    // newly added ones start empty AND storage-free: their KV rows are
    // allocated lazily on first cache write (see ensureLayerStorage), so a
    // large pool only costs memory for sessions that actually run. Returns
    // the session count.
    int allocSessions(int n);
    // Select the session the legacy single-session API acts on. -1 on a bad
    // index, 0 on success.
    int selectSession(int idx);
    int sessionCount() const { return (int)states_.size(); }
    // Position counter of an arbitrary session (independent of active()).
    int sessionPast(int idx) const;
    // Free one session's KV/GDN storage and reset its bookkeeping (position
    // counter, locked prefix). The slot stays valid: the next forward
    // reallocates the rows lazily. Memory of an idle pool therefore scales
    // with ACTIVE sessions, not pool size. -1 on a bad index, 0 on success.
    int releaseSession(int idx);
    // One batched decode step across sessions: token t is forwarded at
    // startPos[t] for sessionIdx[t] each. Embedding, per-layer projections,
    // dense FFN and lm_head stream their weights once for the whole batch
    // (weight-stationary, the bandwidth win); attention, cache writes and GDN
    // recurrences run per token against that token's own session storage.
    // Bit-identical to running forward() per token sequentially (same kernels,
    // same accumulation order, attention sees each earlier token's freshly
    // written row). logitsFlat is resized to [nB][vocab] (session-major);
    // argmaxOut (optional) receives the per-session greedy argmax. Returns nB.
    int forwardBatchSessions(const int* sessionIdx, const int* tokenIds, const int* startPos, int nB,
                             std::vector<float>& logitsFlat, std::vector<int>* argmaxOut);

private:
    // TokenMixer / FFN dispatch entry points (P0 §3.1): bound per layer at
    // load time from the spec; the forward loop never sees concrete impls.
    using MixerFn = void (FrostMolModel::*)(int layer, int pos, ModelState& S);
    using FfnFn = void (FrostMolModel::*)(int layer, const float* x, float* out);

    // P2 L1 expert cache (opt-in, FIMBULVETR_EXPERT_CACHE=N): a small LRU of
    // fully dequantized expert weight sets. L0 is the mmap page cache (raw
    // quantized bytes); L1 skips the per-access block dequantization for hot
    // experts at the cost of explicit fp32 copies.
    struct ExpertCacheEntry {
        int layer = -1;
        int expert = -1;
        uint64_t lastUse = 0;
        std::vector<float> gate; // [ffnE][d]
        std::vector<float> up;   // [ffnE][d]
        std::vector<float> down; // [d][ffnE]
    };

    struct Layer {
        // dispatch spec (fixed at load time)
        MixerKind mixer = MixerKind::FullGqa;
        FfnKind ffn = FfnKind::Dense;
        MixerFn mixerFn = nullptr;
        FfnFn ffnFn = nullptr;

        std::vector<float> attnNorm;
        std::vector<float> ffnNorm;
        std::vector<float> qB, kB, vB;
        std::vector<float> qNorm, kNorm; // optional per-head Q/K RMSNorm (frostmol QK-Norm)
        const GgufTensor* qW = nullptr;
        const GgufTensor* kW = nullptr;
        const GgufTensor* vW = nullptr;
        const GgufTensor* oW = nullptr;
        const GgufTensor* gateW = nullptr;
        const GgufTensor* upW = nullptr;
        const GgufTensor* downW = nullptr;
        // GDN gates (MixerKind::Gdn): [nEmbd, nHead] projections producing the
        // per-head sigmoid decay g and delta-rule learning rate beta.
        const GgufTensor* gdnGateW = nullptr;
        const GgufTensor* gdnBetaW = nullptr;

        // fimbulvetr MLA projections: q = RMSNorm(x @ q_a) @ q_b (or x @ q when
        // qLoraRank == 0); kv_a produces [c_kv | k_pe] and kv_b expands c_kv
        // into per-head [k_nope | v] blocks.
        const GgufTensor* qAW = nullptr;
        const GgufTensor* qBW = nullptr;
        std::vector<float> qANorm;
        const GgufTensor* kvAW = nullptr;
        const GgufTensor* kvBW = nullptr;
        std::vector<float> kvANorm;

        // fimbulvetr MoE: router weights are pre-dequantized once at
        // load time (tiny [nExpert, nEmbd] matrix; avoids re-decoding in the
        // per-token router loop). Expert tensors are 3D [in, out, nExpert].
        std::vector<float> gateInp;
        const GgufTensor* gateExpW = nullptr;
        const GgufTensor* upExpW = nullptr;
        const GgufTensor* downExpW = nullptr;
        const GgufTensor* gateSharedW = nullptr;
        const GgufTensor* upSharedW = nullptr;
        const GgufTensor* downSharedW = nullptr;
    };

    void loadFrostMol(int maxCtx);
    void loadFimbulvetr(int maxCtx);
    void readLayerWindows(const std::string& arch);
    // Allocate the per-layer KV/GDN arrays of one session (size by windows /
    // storage mode). withStorage=false fills window/slots METADATA only and
    // leaves the row vectors empty (P5 lazy allocation: cacheWriteRow /
    // mixGdn allocate on first touch). load() uses true for session 0;
    // allocSessions() uses false for pool sessions.
    void allocLayerStateArray(std::vector<LayerState>& kv, bool withStorage = true);
    // Lazy allocation helper: allocate this layer's row storage for the
    // configured mode when it is still empty (no-op otherwise).
    void ensureLayerStorage(LayerState& st);
    void allocScratch();
    void buildRopeTables();
    std::vector<float> loadFloats(const GgufTensor& t) const;

    void matvec(const GgufTensor& w, const float* x, float* y, const float* bias);
    void matvecAt(const GgufTensor& w, size_t rowStart, int nRows, const float* x, float* y, const float* bias);
    // P4 batched matvec: X is [nBatch][xStride] (token-major; xStride defaults
    // to the tensor's column count and must be passed explicitly when the
    // input buffer is wider than the consumed columns, e.g. the MLA kv_a
    // output [c_kv | k_pe] feeding kv_b), Y is [nBatch][nRows] (token-major).
    // The weight row is streamed from memory once and dotted against all
    // nBatch activations while it is still cache-resident, which is what
    // gives speculative verification its bandwidth win. Each (row, token)
    // pair runs the identical dot kernel as the per-token path, so the
    // results are bit-identical.
    void matvecBatchAt(const GgufTensor& w, size_t rowStart, int nRows, const float* X, float* Y, int nBatch,
                       const float* bias = nullptr, int xStride = -1);
    void matvecBatch(const GgufTensor& w, const float* X, float* Y, int nBatch);
    void rmsnorm(float* out, const float* x, const float* w, int n) const;
    void applyRopeAt(float* base, int nHeads, int headStride, int ropeDims, int pos) const;

    // ---- TokenMixer: two implementations (P0 §3.1): projections + RoPE +
    // state write + attention. oProj and the residual run in the common
    // shell, so neither mixer duplicates them. Every mixer takes the owning
    // session: the KV/GDN storage lives in ModelState, not on the model.
    // P4: each mixer is split into a projection stage (h_ -> q_/k_/v_ +
    // optional per-head QK-norm) and an attention stage (RoPE + cache write +
    // attention, operating on explicit q/k/v pointers) so the batched verify
    // path can reuse the exact same attention code per token while the
    // projections run once for the whole draft batch. mixXxx = projectXxx +
    // attendXxx(layer, pos, q_.data(), k_.data(), v_.data(), S.kv.data()).
    void projectFullGqa(int layer);
    void attendFullGqa(int layer, int pos, float* q, float* k, float* v, LayerState* kvArr);
    void projectMla(int layer);
    void attendMla(int layer, int pos, float* q, float* k, float* v, LayerState* kvArr);
    void mixFullGqa(int layer, int pos, ModelState& S);
    void mixMla(int layer, int pos, ModelState& S);
    void mixGdn(int layer, int pos, ModelState& S);
    // FFN: two implementations (P0 §3.1): dense SwiGLU and fine-grained
    // top-k MoE + shared experts.
    void ffnDense(int layer, const float* x, float* out);
    // P4 batched dense SwiGLU over k tokens (X/Y token-major [k][...]);
    // bit-identical to k separate ffnDense calls.
    void ffnDenseBatch(int layer, const float* X, float* Y, int nBatch);
    void ffnMoe(int layer, const float* x, float* out);
    // Common shell (P0 §3.1): validate -> embedding -> per layer (norm ->
    // mixer -> oProj + residual -> norm -> ffn + residual) -> final norm.
    // All frostmol / fimbulvetr differences live inside the mixers.
    void forwardBody(int tokenId, int pos, ModelState& S);
    void embedToken(int tokenId);
    void projectLogits();
    // Shared cache access: per-layer slot index for an absolute position, row
    // write (handles fp32/fp16/fp8 storage). Both take the owning layer state
    // so the batched multi-session path can target any session's cache.
    int slotOf(const LayerState& st, int pos) const;
    void cacheWriteRow(LayerState& st, int slot, const float* row);
    // P2 L1 expert cache: returns the entry index for (layer, expert) or -1;
    // fill dequantizes the expert's three tensors into the cache (evicting
    // the LRU entry when at capacity). Serial-only: called before the
    // parallel MoE stages, which then read entries without locking.
    int expertCacheFind(int layer, int expert) const;
    int expertCacheFill(int layer, int expert);

    GgufFile gf_;
    Tokenizer tok_;
    ModelConfig cfg_;
    std::unique_ptr<ThreadPool> pool_;
    std::vector<Layer> layers_;
    std::vector<float> outputNorm_;
    const GgufTensor* embdW_ = nullptr;
    const GgufTensor* outputW_ = nullptr;
    std::vector<float> ropeInvFreq_;
    std::vector<float> ropeCos_;
    std::vector<float> ropeSin_;
    int ropeHalf_ = 0;

    // Per-layer sliding windows from GGUF metadata (0 = full context). The
    // env FIMBULVETR_KV_WINDOW overrides all layers when set.
    std::vector<int> layerWindows_;

    // Per-session states (P5): one entry per concurrent session; the legacy
    // single-session API (forward/prefill/reset/prefix/spec) operates on
    // states_[active_]. Session 0 is allocated at load time.
    std::vector<ModelState> states_;
    int active_ = 0;

    std::vector<uint64_t> expertLoads_;
    // Token-local scratch reused every step to keep the hot path allocation-free.
    std::vector<float> qLat_, cacheRow_, downTmp_, routerScores_;
    std::vector<int> routerIdx_;

    std::vector<float> x_, h_, q_, k_, v_, attnOut_, gate_, up_, ffnOut_, logits_;
    // MoE batched-path scratch (P2 MUL_MAT_ID-style): per selected-expert
    // slot copies of the gate/up/activation intermediates and the down-proj
    // rows, so each stage runs as one fused parallel dispatch. moeCacheIdx_
    // holds the L1 cache entry index per selected slot (-1 = quantized path).
    std::vector<float> moeGate_, moeUp_, moeAct_, moeDown_;
    std::vector<int> moeCacheIdx_;
    // L1 expert cache state (P2): capacity from FIMBULVETR_EXPERT_CACHE
    // (0 = off), entries + a use clock for LRU eviction.
    std::vector<ExpertCacheEntry> expertCache_;
    size_t expertCacheCap_ = 0;
    uint64_t expertUseClock_ = 0;
    // GDN scratch (P3): one 2x full-head buffer holds [k | v] back-to-back
    // (both projections run before the per-head state update), plus two
    // nHead gate buffers (sigmoid decay, delta-rule beta).
    std::vector<float> gdnKv_, gdnDecay_, gdnBeta_;
    // P4 speculative state: one snapshot slot for the GDN recurrent state
    // (one entry per GDN layer, in layer order), the per-cycle batched logits
    // [k][vocab] and the batched activation scratch (token-major [k][...]).
    std::vector<std::vector<float>> specGdnSnap_;
    std::vector<float> specLogits_;
    std::vector<float> bX_, bH_, bQ_, bK_, bV_, bQLat_, bAttn_, bF_, bGate_, bUp_;
};
