// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tsukikage-Studio / JingYiZhang
// Created: 2026-12-27
//
// Model layer of the Fimbulvetr CPU inference engine: GGUF weight loading,
// per-architecture forward passes (frostmol dense / deepseek2 MLA+MoE), KV
// cache management (fp32 or fp16 storage, optional sliding window, locked
// reusable prefix) and expert load statistics.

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
    DeepSeek2 = 1,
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
    int headDim = 0; // frostmol: per-head Q/K dim; deepseek2: qk_head_dim (nope + rope)
    float rmsEps = 1e-6f;
    float ropeTheta = 1000000.f;
    bool tieWordEmbeddings = true;
    bool qkNorm = false; // frostmol only: per-head Q/K RMSNorm tensors present

    // deepseek2 MLA dimensions (kv_lora_rank / q_lora_rank / qk_rope_head_dim).
    int qLoraRank = 0;
    int kvLoraRank = 0;
    int ropeDim = 0;
    int vHeadDim = 0;

    // deepseek2 DeepSeekMoE dimensions. nExpert <= 1 means the model is dense.
    int nExpert = 1;
    int nExpertUsed = 0;
    int nExpertShared = 0;
    int nFfnExpert = 0;
    int nDenseLayer = 0; // first N layers use the dense FFN tensors

    // KV cache options (env controlled: FIMBULVETR_KV_FP16 / FIMBULVETR_KV_WINDOW).
    bool kvFp16 = false;
    int kvWindow = 0; // 0 = full context; >0 = attend only to the last N positions
    int kvSlots = 0;  // token slots per layer in the cache (window or nCtx)
    int kvRowLen = 0; // floats stored per cached token (layout is arch-specific)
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
    // Current KV cache position count (number of tokens processed).
    int nPast() const { return nPast_; }
    // Logits produced by the most recent forward/prefill.
    const std::vector<float>& logits() const { return logits_; }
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
    int prefixLength() const { return prefixLen_; }

    // Cumulative routed-token counts per expert, laid out as
    // [layer * cfg_.nExpert + expert]; cleared by reset()/clearExpertStats().
    const std::vector<uint64_t>& expertLoads() const { return expertLoads_; }
    void clearExpertStats();

private:
    struct Layer {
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

        // deepseek2 MLA projections: q = RMSNorm(x @ q_a) @ q_b (or x @ q when
        // qLoraRank == 0); kv_a produces [c_kv | k_pe] and kv_b expands c_kv
        // into per-head [k_nope | v] blocks.
        const GgufTensor* qAW = nullptr;
        const GgufTensor* qBW = nullptr;
        std::vector<float> qANorm;
        const GgufTensor* kvAW = nullptr;
        const GgufTensor* kvBW = nullptr;
        std::vector<float> kvANorm;

        // deepseek2 DeepSeekMoE: router weights are pre-dequantized once at
        // load time (tiny [nExpert, nEmbd] matrix; avoids re-decoding in the
        // per-token router loop). Expert tensors are 3D [in, out, nExpert].
        bool moe = false;
        std::vector<float> gateInp;
        const GgufTensor* gateExpW = nullptr;
        const GgufTensor* upExpW = nullptr;
        const GgufTensor* downExpW = nullptr;
        const GgufTensor* gateSharedW = nullptr;
        const GgufTensor* upSharedW = nullptr;
        const GgufTensor* downSharedW = nullptr;
    };

    void loadFrostMol(int maxCtx);
    void loadDeepSeek2(int maxCtx);
    void allocKvCache();
    void allocScratch();
    void buildRopeTables();
    std::vector<float> loadFloats(const GgufTensor& t) const;

    void matvec(const GgufTensor& w, const float* x, float* y, const float* bias);
    void matvecAt(const GgufTensor& w, size_t rowStart, int nRows, const float* x, float* y, const float* bias);
    void rmsnorm(float* out, const float* x, const float* w, int n) const;
    void applyRopeAt(float* base, int nHeads, int headStride, int ropeDims, int pos) const;
    void attentionFrostMol(int layer, int pos);
    void attentionDeepSeek2(int layer, int pos);
    void forwardBodyFrostMol(int tokenId, int pos);
    void forwardBodyDeepSeek2(int tokenId, int pos);
    void embedToken(int tokenId);
    void projectLogits();
    // Shared cache access: slot index for an absolute position, row write
    // (handles fp16 storage), and a float decode helper for the attention path.
    int slotOf(int pos) const;
    void cacheWriteRow(int layer, int slot, const float* row);
    // MoE FFN for one token: x holds the normalized input, the residual update
    // is accumulated into out (length nEmbd).
    void moeFfn(int layer, const float* x, float* out);
    void denseFfn(const Layer& lw, const float* x, float* out);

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

    // Combined per-layer KV rows; rows are fp32 or fp16 depending on cfg_.kvFp16.
    // Only one of the two vectors is allocated.
    std::vector<std::vector<float>> kvCache_;
    std::vector<std::vector<uint16_t>> kvCache16_;
    int nPast_ = 0;

    // Locked prefix snapshot (first prefixLen_ rows of each layer).
    std::vector<std::vector<float>> prefixKv_;
    std::vector<std::vector<uint16_t>> prefixKv16_;
    std::vector<float> prefixLogits_;
    int prefixLen_ = 0;

    std::vector<uint64_t> expertLoads_;
    // Token-local scratch reused every step to keep the hot path allocation-free.
    std::vector<float> qLat_, cacheRow_, downTmp_, routerScores_;
    std::vector<int> routerIdx_;

    std::vector<float> x_, h_, q_, k_, v_, attnOut_, gate_, up_, ffnOut_, logits_;
};
