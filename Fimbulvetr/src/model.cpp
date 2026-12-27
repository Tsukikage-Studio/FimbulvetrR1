// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tsukikage-Studio / JingYiZhang
// Created: 2026-12-27
//
// Model forward passes for the two GGUF architecture families:
//   frostmol  : LLaMA-style dense decoder (Pre-RMSNorm, rotate-half RoPE,
//               GQA, SwiGLU, optional per-head QK-Norm, tied embeddings).
//   fimbulvetr : Multi-head Latent Attention (MLA) + fine-grained top-k MoE
//                routing with shared experts and load statistics. The GGUF
//                contract is self-defined (not llama.cpp deepseek2 compatible).
// Both paths share the KV cache storage (fp32 or fp16, optional sliding
// window, locked prefix snapshot) and the quantized row matvec kernels.

#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "kernels.h"
#include "quant.h"

namespace {

inline float silu(float x) { return x / (1.0f + expf(-x)); }

} // namespace

std::vector<float> FrostMolModel::loadFloats(const GgufTensor& t) const {
    std::vector<float> out((size_t)t.nElements);
    if (t.type == 0) {
        std::memcpy(out.data(), gf_.tensorData(t), (size_t)t.nElements * 4);
    } else if (t.type == 1) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(gf_.tensorData(t));
        for (uint64_t i = 0; i < t.nElements; i++) out[(size_t)i] = fp16ToFp32(p[i]);
    } else {
        throw std::runtime_error("loadFloats 只支持 F32/F16 张量");
    }
    return out;
}

void FrostMolModel::load(const std::string& ggufPath, int nThreads, int maxCtx) {
    gf_.load(ggufPath);

    const std::string arch = gf_.architecture();
    if (arch == "frostmol") {
        cfg_.arch = ModelArch::FrostMol;
    } else if (arch == "fimbulvetr") {
        cfg_.arch = ModelArch::Fimbulvetr;
    } else {
        throw std::runtime_error("不支持的 GGUF 架构: " + arch + "（支持 frostmol / fimbulvetr）");
    }

    // KV cache A/B switches live in the environment (like FIMBULVETR_NO_AVX2)
    // so hosts can flip them without a new ABI entry point; "0" keeps defaults.
    const char* kv16 = std::getenv("FIMBULVETR_KV_FP16");
    cfg_.kvFp16 = kv16 && *kv16 && std::strcmp(kv16, "0") != 0;
    int window = 0;
    if (const char* w = std::getenv("FIMBULVETR_KV_WINDOW")) {
        window = std::atoi(w);
        if (window < 0) window = 0;
    }
    cfg_.kvWindow = window;

    tok_.init(gf_);

    if (cfg_.arch == ModelArch::FrostMol) {
        loadFrostMol(maxCtx);
    } else {
        loadFimbulvetr(maxCtx);
    }

    allocKvCache();
    allocScratch();
    buildRopeTables();
    expertLoads_.assign((size_t)cfg_.nLayer * (size_t)cfg_.nExpert, 0);

    if (nThreads <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        nThreads = hc == 0 ? 4 : (int)hc;
        if (nThreads > 16) nThreads = 16;
    }
    pool_ = std::make_unique<ThreadPool>(nThreads);
}

void FrostMolModel::loadFrostMol(int maxCtx) {
    const std::string arch = "frostmol";
    const bool requireQkNorm = gf_.getU32(arch + ".attention.qk_norm", 0) != 0;
    cfg_.qkNorm = requireQkNorm;

    cfg_.nLayer = (int)gf_.getU32(arch + ".block_count", 0);
    cfg_.nEmbd = (int)gf_.getU32(arch + ".embedding_length", 0);
    cfg_.nHead = (int)gf_.getU32(arch + ".attention.head_count", 0);
    cfg_.nHeadKv = (int)gf_.getU32(arch + ".attention.head_count_kv", (uint32_t)cfg_.nHead);
    cfg_.nFfn = (int)gf_.getU32(arch + ".feed_forward_length", 0);
    cfg_.rmsEps = gf_.getF32(arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
    // Fallback only (the exporter always writes rope.freq_base); kept in
    // sync with the training-side default ropeTheta = 10000 in
    // FrostModel/src/model.py so a hand-built GGUF cannot silently get a
    // different rotation base than the model was trained with.
    cfg_.ropeTheta = gf_.getF32(arch + ".rope.freq_base", 10000.f);
    int modelCtx = (int)gf_.getU32(arch + ".context_length", 2048);
    cfg_.headDim = (int)gf_.getU32(arch + ".attention.key_length", (uint32_t)(cfg_.nEmbd / cfg_.nHead));

    if (cfg_.nLayer <= 0 || cfg_.nEmbd <= 0 || cfg_.nHead <= 0 || cfg_.nFfn <= 0 || cfg_.headDim <= 0 ||
        cfg_.nHeadKv <= 0 || cfg_.nHead % cfg_.nHeadKv != 0) {
        throw std::runtime_error("GGUF 缺少 FrostMol 模型的必要结构参数");
    }
    cfg_.nCtx = maxCtx > 0 ? std::min(maxCtx, modelCtx) : modelCtx;

    embdW_ = &gf_.tensor("token_embd.weight");
    outputW_ = gf_.hasTensor("output.weight") ? &gf_.tensor("output.weight") : nullptr;
    cfg_.tieWordEmbeddings = (outputW_ == nullptr);
    // The embedding row count is the authoritative vocab size.
    if (embdW_->nDims < 2 || (int)embdW_->dims[0] != cfg_.nEmbd) {
        throw std::runtime_error("token_embd.weight 维度与 embedding_length 不一致");
    }
    cfg_.nVocab = (int)embdW_->dims[1];
    if (cfg_.nVocab > tok_.vocabSize()) cfg_.nVocab = tok_.vocabSize();
    if (cfg_.nVocab <= 0) throw std::runtime_error("词表大小非法");
    if (outputW_ && (outputW_->nDims < 2 || (int)outputW_->dims[0] != cfg_.nEmbd ||
                     (int)outputW_->dims[1] != cfg_.nVocab)) {
        throw std::runtime_error("output.weight 维度与词表/嵌入维度不一致");
    }

    outputNorm_ = loadFloats(gf_.tensor("output_norm.weight"));

    layers_.assign((size_t)cfg_.nLayer, Layer{});
    for (int l = 0; l < cfg_.nLayer; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Layer& lw = layers_[(size_t)l];
        lw.attnNorm = loadFloats(gf_.tensor(p + "attn_norm.weight"));
        lw.ffnNorm = loadFloats(gf_.tensor(p + "ffn_norm.weight"));
        lw.qW = &gf_.tensor(p + "attn_q.weight");
        lw.kW = &gf_.tensor(p + "attn_k.weight");
        lw.vW = &gf_.tensor(p + "attn_v.weight");
        lw.oW = &gf_.tensor(p + "attn_output.weight");
        lw.gateW = &gf_.tensor(p + "ffn_gate.weight");
        lw.upW = &gf_.tensor(p + "ffn_up.weight");
        lw.downW = &gf_.tensor(p + "ffn_down.weight");
        if (gf_.hasTensor(p + "attn_q.bias")) lw.qB = loadFloats(gf_.tensor(p + "attn_q.bias"));
        if (gf_.hasTensor(p + "attn_k.bias")) lw.kB = loadFloats(gf_.tensor(p + "attn_k.bias"));
        if (gf_.hasTensor(p + "attn_v.bias")) lw.vB = loadFloats(gf_.tensor(p + "attn_v.bias"));
        // Optional per-head Q/K RMSNorm (QK-Norm): detected by tensor presence;
        // when the GGUF declares frostmol.attention.qk_norm=1 every layer must
        // carry both tensors so a partially exported model fails loudly.
        if (gf_.hasTensor(p + "attn_q_norm.weight")) lw.qNorm = loadFloats(gf_.tensor(p + "attn_q_norm.weight"));
        if (gf_.hasTensor(p + "attn_k_norm.weight")) lw.kNorm = loadFloats(gf_.tensor(p + "attn_k_norm.weight"));
        if (requireQkNorm && (lw.qNorm.empty() || lw.kNorm.empty())) {
            throw std::runtime_error("GGUF 声明 frostmol.attention.qk_norm=1 但缺少 attn_q_norm/attn_k_norm 权重");
        }
        if (lw.qNorm.empty() != lw.kNorm.empty()) {
            throw std::runtime_error("attn_q_norm/attn_k_norm 必须成对出现");
        }
        if ((!lw.qNorm.empty() && (int)lw.qNorm.size() != cfg_.headDim) ||
            (!lw.kNorm.empty() && (int)lw.kNorm.size() != cfg_.headDim)) {
            throw std::runtime_error("q/k norm 维度与 head_dim 不一致");
        }
        // Validate weight shapes: dims[0] is the input dim, dims[1] the row count.
        auto expectDims = [&](const GgufTensor* t, int c, int rows, const char* what) {
            if (t->nDims < 2 || (int)t->dims[0] != c || (int)t->dims[1] != rows) {
                throw std::runtime_error("权重维度异常: blk." + std::to_string(l) + "." + what);
            }
        };
        expectDims(lw.qW, cfg_.nEmbd, cfg_.nHead * cfg_.headDim, "attn_q.weight");
        expectDims(lw.kW, cfg_.nEmbd, cfg_.nHeadKv * cfg_.headDim, "attn_k.weight");
        expectDims(lw.vW, cfg_.nEmbd, cfg_.nHeadKv * cfg_.headDim, "attn_v.weight");
        expectDims(lw.oW, cfg_.nHead * cfg_.headDim, cfg_.nEmbd, "attn_output.weight");
        expectDims(lw.gateW, cfg_.nEmbd, cfg_.nFfn, "ffn_gate.weight");
        expectDims(lw.upW, cfg_.nEmbd, cfg_.nFfn, "ffn_up.weight");
        expectDims(lw.downW, cfg_.nFfn, cfg_.nEmbd, "ffn_down.weight");
    }

    cfg_.kvRowLen = 2 * cfg_.nHeadKv * cfg_.headDim;
    ropeHalf_ = cfg_.headDim / 2;
}

void FrostMolModel::loadFimbulvetr(int maxCtx) {
    const std::string arch = "fimbulvetr";
    cfg_.nLayer = (int)gf_.getU32(arch + ".block_count", 0);
    cfg_.nEmbd = (int)gf_.getU32(arch + ".embedding_length", 0);
    cfg_.nHead = (int)gf_.getU32(arch + ".attention.head_count", 0);
    // MLA keeps one compressed KV latent shared by all query heads, so the
    // effective KV head count is always 1 (the cache layout is latent-based).
    cfg_.nHeadKv = 1;
    cfg_.nFfn = (int)gf_.getU32(arch + ".feed_forward_length", 0);
    cfg_.headDim = (int)gf_.getU32(arch + ".attention.key_length", 0);
    cfg_.vHeadDim = (int)gf_.getU32(arch + ".attention.value_length", (uint32_t)cfg_.headDim);
    cfg_.qLoraRank = (int)gf_.getU32(arch + ".attention.q_lora_rank", 0);
    cfg_.kvLoraRank = (int)gf_.getU32(arch + ".attention.kv_lora_rank", 0);
    cfg_.ropeDim = (int)gf_.getU32(arch + ".rope.dimension_count", (uint32_t)(cfg_.headDim / 2));
    cfg_.rmsEps = gf_.getF32(arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
    cfg_.ropeTheta = gf_.getF32(arch + ".rope.freq_base", 10000.f);
    int modelCtx = (int)gf_.getU32(arch + ".context_length", 2048);
    cfg_.nExpert = (int)gf_.getU32(arch + ".expert_count", 1);
    cfg_.nExpertUsed = (int)gf_.getU32(arch + ".expert_used_count", 0);
    cfg_.nExpertShared = (int)gf_.getU32(arch + ".expert_shared_count", 0);
    cfg_.nFfnExpert = (int)gf_.getU32(arch + ".expert_feed_forward_length", 0);
    cfg_.nDenseLayer = (int)gf_.getU32(arch + ".leading_dense_block_count",
                                       cfg_.nExpert <= 1 ? (uint32_t)cfg_.nLayer : 0u);

    const int qkNope = cfg_.headDim - cfg_.ropeDim;
    if (cfg_.nLayer <= 0 || cfg_.nEmbd <= 0 || cfg_.nHead <= 0 || cfg_.headDim <= 0 || cfg_.vHeadDim <= 0 ||
        cfg_.kvLoraRank <= 0 || cfg_.ropeDim <= 0 || qkNope <= 0) {
        throw std::runtime_error("GGUF 缺少 Fimbulvetr (MLA) 模型的必要结构参数");
    }
    const bool moeModel = cfg_.nExpert > 1;
    if (moeModel) {
        if (cfg_.nExpertUsed <= 0 || cfg_.nExpertUsed > cfg_.nExpert || cfg_.nFfnExpert <= 0 ||
            cfg_.nExpertShared < 0 || cfg_.nDenseLayer < 0 || cfg_.nDenseLayer > cfg_.nLayer) {
            throw std::runtime_error("GGUF 的 Fimbulvetr MoE 元数据非法");
        }
    } else {
        cfg_.nExpert = 1;
        cfg_.nExpertUsed = 0;
        cfg_.nExpertShared = 0;
        cfg_.nFfnExpert = 0;
        cfg_.nDenseLayer = cfg_.nLayer;
    }
    if (cfg_.nDenseLayer > 0 && cfg_.nFfn <= 0) {
        throw std::runtime_error("GGUF 缺少 dense 层的 feed_forward_length");
    }
    cfg_.nCtx = maxCtx > 0 ? std::min(maxCtx, modelCtx) : modelCtx;

    embdW_ = &gf_.tensor("token_embd.weight");
    outputW_ = gf_.hasTensor("output.weight") ? &gf_.tensor("output.weight") : nullptr;
    cfg_.tieWordEmbeddings = (outputW_ == nullptr);
    if (embdW_->nDims < 2 || (int)embdW_->dims[0] != cfg_.nEmbd) {
        throw std::runtime_error("token_embd.weight 维度与 embedding_length 不一致");
    }
    cfg_.nVocab = (int)embdW_->dims[1];
    if (cfg_.nVocab > tok_.vocabSize()) cfg_.nVocab = tok_.vocabSize();
    if (cfg_.nVocab <= 0) throw std::runtime_error("词表大小非法");
    if (outputW_ && (outputW_->nDims < 2 || (int)outputW_->dims[0] != cfg_.nEmbd ||
                     (int)outputW_->dims[1] != cfg_.nVocab)) {
        throw std::runtime_error("output.weight 维度与词表/嵌入维度不一致");
    }
    outputNorm_ = loadFloats(gf_.tensor("output_norm.weight"));

    const int kvaRows = cfg_.kvLoraRank + cfg_.ropeDim;
    const int kvbRows = cfg_.nHead * (qkNope + cfg_.vHeadDim);
    layers_.assign((size_t)cfg_.nLayer, Layer{});
    for (int l = 0; l < cfg_.nLayer; l++) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Layer& lw = layers_[(size_t)l];
        lw.attnNorm = loadFloats(gf_.tensor(p + "attn_norm.weight"));
        lw.ffnNorm = loadFloats(gf_.tensor(p + "ffn_norm.weight"));
        auto expect2 = [&](const GgufTensor* t, int c, int rows, const char* what) {
            if (t->nDims != 2 || (int)t->dims[0] != c || (int)t->dims[1] != rows) {
                throw std::runtime_error("权重维度异常: blk." + std::to_string(l) + "." + what);
            }
        };
        auto expect3 = [&](const GgufTensor* t, int c, int rows, int nExp, const char* what) {
            if (t->nDims != 3 || (int)t->dims[0] != c || (int)t->dims[1] != rows || (int)t->dims[2] != nExp) {
                throw std::runtime_error("权重维度异常: blk." + std::to_string(l) + "." + what);
            }
        };
        if (cfg_.qLoraRank > 0) {
            lw.qAW = &gf_.tensor(p + "attn_q_a.weight");
            expect2(lw.qAW, cfg_.nEmbd, cfg_.qLoraRank, "attn_q_a.weight");
            lw.qANorm = loadFloats(gf_.tensor(p + "attn_q_a_norm.weight"));
            if ((int)lw.qANorm.size() != cfg_.qLoraRank) {
                throw std::runtime_error("attn_q_a_norm.weight 维度与 q_lora_rank 不一致");
            }
            lw.qBW = &gf_.tensor(p + "attn_q_b.weight");
            expect2(lw.qBW, cfg_.qLoraRank, cfg_.nHead * cfg_.headDim, "attn_q_b.weight");
        } else {
            lw.qW = &gf_.tensor(p + "attn_q.weight");
            expect2(lw.qW, cfg_.nEmbd, cfg_.nHead * cfg_.headDim, "attn_q.weight");
        }
        lw.kvAW = &gf_.tensor(p + "attn_kv_a_mqa.weight");
        expect2(lw.kvAW, cfg_.nEmbd, kvaRows, "attn_kv_a_mqa.weight");
        lw.kvANorm = loadFloats(gf_.tensor(p + "attn_kv_a_norm.weight"));
        if ((int)lw.kvANorm.size() != cfg_.kvLoraRank) {
            throw std::runtime_error("attn_kv_a_norm.weight 维度与 kv_lora_rank 不一致");
        }
        lw.kvBW = &gf_.tensor(p + "attn_kv_b.weight");
        expect2(lw.kvBW, cfg_.kvLoraRank, kvbRows, "attn_kv_b.weight");
        lw.oW = &gf_.tensor(p + "attn_output.weight");
        expect2(lw.oW, cfg_.nHead * cfg_.vHeadDim, cfg_.nEmbd, "attn_output.weight");

        if (l < cfg_.nDenseLayer) {
            lw.gateW = &gf_.tensor(p + "ffn_gate.weight");
            lw.upW = &gf_.tensor(p + "ffn_up.weight");
            lw.downW = &gf_.tensor(p + "ffn_down.weight");
            expect2(lw.gateW, cfg_.nEmbd, cfg_.nFfn, "ffn_gate.weight");
            expect2(lw.upW, cfg_.nEmbd, cfg_.nFfn, "ffn_up.weight");
            expect2(lw.downW, cfg_.nFfn, cfg_.nEmbd, "ffn_down.weight");
        } else {
            if (!moeModel) throw std::runtime_error("GGUF 声明了 MoE 层但 expert_count <= 1");
            lw.moe = true;
            lw.gateInp = loadFloats(gf_.tensor(p + "ffn_gate_inp.weight"));
            if ((int)lw.gateInp.size() != cfg_.nEmbd * cfg_.nExpert) {
                throw std::runtime_error("ffn_gate_inp.weight 形状与 expert_count/embedding 不一致");
            }
            lw.gateExpW = &gf_.tensor(p + "ffn_gate_exps.weight");
            lw.upExpW = &gf_.tensor(p + "ffn_up_exps.weight");
            lw.downExpW = &gf_.tensor(p + "ffn_down_exps.weight");
            expect3(lw.gateExpW, cfg_.nEmbd, cfg_.nFfnExpert, cfg_.nExpert, "ffn_gate_exps.weight");
            expect3(lw.upExpW, cfg_.nEmbd, cfg_.nFfnExpert, cfg_.nExpert, "ffn_up_exps.weight");
            expect3(lw.downExpW, cfg_.nFfnExpert, cfg_.nEmbd, cfg_.nExpert, "ffn_down_exps.weight");
            if (cfg_.nExpertShared > 0) {
                lw.gateSharedW = &gf_.tensor(p + "ffn_gate_shexp.weight");
                lw.upSharedW = &gf_.tensor(p + "ffn_up_shexp.weight");
                lw.downSharedW = &gf_.tensor(p + "ffn_down_shexp.weight");
                expect3(lw.gateSharedW, cfg_.nEmbd, cfg_.nFfnExpert, cfg_.nExpertShared, "ffn_gate_shexp.weight");
                expect3(lw.upSharedW, cfg_.nEmbd, cfg_.nFfnExpert, cfg_.nExpertShared, "ffn_up_shexp.weight");
                expect3(lw.downSharedW, cfg_.nFfnExpert, cfg_.nEmbd, cfg_.nExpertShared, "ffn_down_shexp.weight");
            }
        }
    }

    // Cache row layout for MLA: [k_nope (nHead*qkNope) | k_pe (ropeDim) | v (nHead*vHeadDim)].
    cfg_.kvRowLen = cfg_.nHead * qkNope + cfg_.ropeDim + cfg_.nHead * cfg_.vHeadDim;
    ropeHalf_ = cfg_.ropeDim / 2;
}

void FrostMolModel::allocKvCache() {
    if (cfg_.kvWindow >= cfg_.nCtx) cfg_.kvWindow = 0;
    cfg_.kvSlots = cfg_.kvWindow > 0 ? cfg_.kvWindow : cfg_.nCtx;
    const size_t slots = (size_t)cfg_.kvSlots;
    const size_t rowLen = (size_t)cfg_.kvRowLen;
    if (cfg_.kvFp16) {
        kvCache16_.assign((size_t)cfg_.nLayer, std::vector<uint16_t>(slots * rowLen, 0));
        kvCache_.clear();
    } else {
        kvCache_.assign((size_t)cfg_.nLayer, std::vector<float>(slots * rowLen, 0.f));
        kvCache16_.clear();
    }
}

void FrostMolModel::allocScratch() {
    const int qkNope = cfg_.arch == ModelArch::Fimbulvetr ? cfg_.headDim - cfg_.ropeDim : 0;
    const int kvFft = std::max(cfg_.nHeadKv * cfg_.headDim, cfg_.kvLoraRank + cfg_.ropeDim);
    const int kvFfn = std::max(cfg_.nHeadKv * cfg_.headDim, cfg_.nHead * (qkNope + cfg_.vHeadDim));
    const int ffnMax = std::max(cfg_.nFfn, cfg_.nFfnExpert);
    x_.assign((size_t)cfg_.nEmbd, 0.f);
    h_.assign((size_t)cfg_.nEmbd, 0.f);
    q_.assign((size_t)(cfg_.nHead * cfg_.headDim), 0.f);
    k_.assign((size_t)kvFft, 0.f);
    v_.assign((size_t)kvFfn, 0.f);
    attnOut_.assign((size_t)std::max(cfg_.nHead * cfg_.headDim, cfg_.nHead * cfg_.vHeadDim), 0.f);
    gate_.assign((size_t)ffnMax, 0.f);
    up_.assign((size_t)ffnMax, 0.f);
    ffnOut_.assign((size_t)cfg_.nEmbd, 0.f);
    logits_.assign((size_t)cfg_.nVocab, 0.f);
    qLat_.assign((size_t)cfg_.qLoraRank, 0.f);
    cacheRow_.assign((size_t)cfg_.kvRowLen, 0.f);
    downTmp_.assign((size_t)cfg_.nEmbd, 0.f);
    routerScores_.assign((size_t)cfg_.nExpert, 0.f);
    routerIdx_.assign((size_t)cfg_.nExpert, 0);
}

void FrostMolModel::buildRopeTables() {
    ropeInvFreq_.assign((size_t)ropeHalf_, 0.f);
    for (int i = 0; i < ropeHalf_; i++) {
        ropeInvFreq_[(size_t)i] = 1.0f / powf(cfg_.ropeTheta, (float)(2 * i) / (float)(2 * ropeHalf_));
    }
    // Precompute cos/sin for every context position once so the forward pass
    // does not recompute trig functions per head per token.
    ropeCos_.assign((size_t)cfg_.nCtx * (size_t)ropeHalf_, 1.f);
    ropeSin_.assign((size_t)cfg_.nCtx * (size_t)ropeHalf_, 0.f);
    for (int pos = 0; pos < cfg_.nCtx; pos++) {
        for (int i = 0; i < ropeHalf_; i++) {
            const float theta = (float)pos * ropeInvFreq_[(size_t)i];
            ropeCos_[(size_t)pos * (size_t)ropeHalf_ + (size_t)i] = cosf(theta);
            ropeSin_[(size_t)pos * (size_t)ropeHalf_ + (size_t)i] = sinf(theta);
        }
    }
}

void FrostMolModel::clearPrefix() {
    prefixLen_ = 0;
    prefixKv_.clear();
    prefixKv16_.clear();
    prefixLogits_.clear();
}

int FrostMolModel::setPrefix(const std::vector<int>& tokens) {
    clearPrefix();
    if (tokens.empty()) return 0;
    if ((int)tokens.size() > cfg_.nCtx) {
        throw std::runtime_error("prefix 长度超过上下文");
    }
    if (cfg_.kvWindow > 0 && (int)tokens.size() > cfg_.kvSlots) {
        throw std::runtime_error("prefix 长度超过 KV 滑窗");
    }
    prefill(tokens, 0);
    prefixLen_ = (int)tokens.size();
    prefixLogits_ = logits_;
    const int rowLen = cfg_.kvRowLen;
    const size_t copyFloats = (size_t)prefixLen_ * (size_t)rowLen;
    if (cfg_.kvFp16) {
        prefixKv16_.resize((size_t)cfg_.nLayer);
        for (int l = 0; l < cfg_.nLayer; l++) {
            prefixKv16_[(size_t)l].assign(kvCache16_[(size_t)l].begin(),
                                          kvCache16_[(size_t)l].begin() + (std::ptrdiff_t)copyFloats);
        }
    } else {
        prefixKv_.resize((size_t)cfg_.nLayer);
        for (int l = 0; l < cfg_.nLayer; l++) {
            prefixKv_[(size_t)l].assign(kvCache_[(size_t)l].begin(),
                                        kvCache_[(size_t)l].begin() + (std::ptrdiff_t)copyFloats);
        }
    }
    return prefixLen_;
}

void FrostMolModel::reset() {
    if (prefixLen_ > 0 && prefixLen_ <= cfg_.kvSlots) {
        if (cfg_.kvFp16) {
            for (int l = 0; l < cfg_.nLayer; l++) {
                std::fill(kvCache16_[(size_t)l].begin(), kvCache16_[(size_t)l].end(), (uint16_t)0);
                std::copy(prefixKv16_[(size_t)l].begin(), prefixKv16_[(size_t)l].end(),
                          kvCache16_[(size_t)l].begin());
            }
        } else {
            for (int l = 0; l < cfg_.nLayer; l++) {
                std::fill(kvCache_[(size_t)l].begin(), kvCache_[(size_t)l].end(), 0.f);
                std::copy(prefixKv_[(size_t)l].begin(), prefixKv_[(size_t)l].end(), kvCache_[(size_t)l].begin());
            }
        }
        nPast_ = prefixLen_;
        if ((int)prefixLogits_.size() == cfg_.nVocab) logits_ = prefixLogits_;
    } else {
        for (auto& c : kvCache_) std::fill(c.begin(), c.end(), 0.f);
        for (auto& c : kvCache16_) std::fill(c.begin(), c.end(), (uint16_t)0);
        nPast_ = 0;
    }
    clearExpertStats();
}

void FrostMolModel::clearExpertStats() {
    std::fill(expertLoads_.begin(), expertLoads_.end(), (uint64_t)0);
}

int FrostMolModel::slotOf(int pos) const {
    // Sliding window uses a ring buffer: slot = pos % slots keeps the last
    // kvWindow positions resident with O(1) writes and no row shifting.
    return cfg_.kvWindow > 0 ? (pos % cfg_.kvSlots) : pos;
}

void FrostMolModel::cacheWriteRow(int layer, int slot, const float* row) {
    const int rowLen = cfg_.kvRowLen;
    if (cfg_.kvFp16) {
        uint16_t* dst = kvCache16_[(size_t)layer].data() + (size_t)slot * (size_t)rowLen;
        for (int i = 0; i < rowLen; i++) dst[i] = fp32ToFp16(row[i]);
    } else {
        std::memcpy(kvCache_[(size_t)layer].data() + (size_t)slot * (size_t)rowLen, row,
                    (size_t)rowLen * sizeof(float));
    }
}

void FrostMolModel::matvecAt(const GgufTensor& w, size_t rowStart, int nRows, const float* x, float* y,
                             const float* bias) {
    const int cols = (int)w.dims[0];
    const size_t rowBytes = ggmlRowBytes(w.type, cols);
    const uint8_t* base = gf_.tensorData(w) + rowStart * rowBytes;
    const uint32_t type = w.type;
    pool_->parallelFor(nRows, [&](int b, int e) {
        for (int r = b; r < e; r++) {
            float val = ggmlDotRow(type, base + (size_t)r * rowBytes, x, cols);
            if (bias) val += bias[r];
            y[r] = val;
        }
    });
}

void FrostMolModel::matvec(const GgufTensor& w, const float* x, float* y, const float* bias) {
    const int rows = (w.nDims >= 2) ? (int)w.dims[1] : 1;
    matvecAt(w, 0, rows, x, y, bias);
}

void FrostMolModel::rmsnorm(float* out, const float* x, const float* w, int n) const {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float scale = 1.0f / sqrtf((float)(ss / n) + cfg_.rmsEps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

void FrostMolModel::applyRopeAt(float* base, int nHeads, int headStride, int ropeDims, int pos) const {
    const int half = ropeDims / 2;
    const float* cs = ropeCos_.data() + (size_t)pos * (size_t)ropeHalf_;
    const float* sn = ropeSin_.data() + (size_t)pos * (size_t)ropeHalf_;
    for (int h = 0; h < nHeads; h++) {
        float* p = base + (size_t)h * (size_t)headStride;
        for (int i = 0; i < half; i++) {
            const float c = cs[i];
            const float s = sn[i];
            const float x0 = p[i];
            const float x1 = p[i + half];
            p[i] = x0 * c - x1 * s;
            p[i + half] = x0 * s + x1 * c;
        }
    }
}

void FrostMolModel::embedToken(int tokenId) {
    const int nEmbd = cfg_.nEmbd;
    const size_t rowBytes = ggmlRowBytes(embdW_->type, nEmbd);
    const uint8_t* row = gf_.tensorData(*embdW_) + (size_t)tokenId * rowBytes;
    ggmlDequantRow(embdW_->type, row, x_.data(), nEmbd);
}

void FrostMolModel::projectLogits() {
    if (outputW_) {
        matvec(*outputW_, h_.data(), logits_.data(), nullptr);
    } else {
        matvec(*embdW_, h_.data(), logits_.data(), nullptr);
    }
}

void FrostMolModel::attentionFrostMol(int layer, int pos) {
    const int nHead = cfg_.nHead;
    const int nHeadKv = cfg_.nHeadKv;
    const int hd = cfg_.headDim;
    const int kvDim = nHeadKv * hd;
    const int nRep = nHead / nHeadKv;
    const int rowLen = cfg_.kvRowLen;
    const float scale = 1.0f / sqrtf((float)hd);
    const int windowStart = cfg_.kvWindow > 0 ? std::max(0, pos - cfg_.kvWindow + 1) : 0;
    const int nTok = pos - windowStart + 1;

    // In fp16 KV mode decode the window rows once into a scratch buffer so the
    // attention inner loops stay the same float kernels as the fp32 path.
    std::vector<float> decoded;
    if (cfg_.kvFp16) {
        decoded.resize((size_t)nTok * (size_t)rowLen);
        const uint16_t* src = kvCache16_[(size_t)layer].data();
        for (int i = 0; i < nTok; i++) {
            const uint16_t* srow = src + (size_t)slotOf(windowStart + i) * (size_t)rowLen;
            float* drow = decoded.data() + (size_t)i * (size_t)rowLen;
            for (int j = 0; j < rowLen; j++) drow[j] = fp16ToFp32(srow[j]);
        }
    }
    const float* f32Base = cfg_.kvFp16 ? nullptr : kvCache_[(size_t)layer].data();
    auto rowAt = [&](int t) -> const float* {
        if (cfg_.kvFp16) return decoded.data() + (size_t)(t - windowStart) * (size_t)rowLen;
        return f32Base + (size_t)slotOf(t) * (size_t)rowLen;
    };

    // Parallelize over query heads: each head's QK^T / softmax / weighted-sum is
    // independent, so attention scales with the pool instead of running serial.
    pool_->parallelFor(nHead, [&](int b, int e) {
        thread_local std::vector<float> localScores;
        if ((int)localScores.size() < nTok) localScores.resize((size_t)nTok);
        for (int h = b; h < e; h++) {
            const int kvh = h / nRep;
            const float* qp = q_.data() + (size_t)h * (size_t)hd;
            float maxS = -1e30f;
            for (int t = windowStart; t <= pos; t++) {
                const float* rp = rowAt(t);
                const float s = kernels::vecDotF32(qp, rp + (size_t)kvh * (size_t)hd, hd) * scale;
                localScores[(size_t)(t - windowStart)] = s;
                if (s > maxS) maxS = s;
            }
            float sum = 0.f;
            for (int i = 0; i < nTok; i++) {
                const float w = expf(localScores[(size_t)i] - maxS);
                localScores[(size_t)i] = w;
                sum += w;
            }
            const float inv = 1.0f / sum;
            float* op = attnOut_.data() + (size_t)h * (size_t)hd;
            std::memset(op, 0, (size_t)hd * sizeof(float));
            for (int t = windowStart; t <= pos; t++) {
                const float w = localScores[(size_t)(t - windowStart)] * inv;
                const float* rp = rowAt(t);
                kernels::vecScaleAdd(op, rp + kvDim + (size_t)kvh * (size_t)hd, w, hd);
            }
        }
    });
}

void FrostMolModel::attentionFimbulvetr(int layer, int pos) {
    const int nHead = cfg_.nHead;
    const int hd = cfg_.headDim;
    const int ropeDim = cfg_.ropeDim;
    const int qkNope = hd - ropeDim;
    const int vhd = cfg_.vHeadDim;
    const int rowLen = cfg_.kvRowLen;
    const int kPeOff = nHead * qkNope;
    const int vOff = kPeOff + ropeDim;
    const float scale = 1.0f / sqrtf((float)hd);
    const int windowStart = cfg_.kvWindow > 0 ? std::max(0, pos - cfg_.kvWindow + 1) : 0;
    const int nTok = pos - windowStart + 1;

    std::vector<float> decoded;
    if (cfg_.kvFp16) {
        decoded.resize((size_t)nTok * (size_t)rowLen);
        const uint16_t* src = kvCache16_[(size_t)layer].data();
        for (int i = 0; i < nTok; i++) {
            const uint16_t* srow = src + (size_t)slotOf(windowStart + i) * (size_t)rowLen;
            float* drow = decoded.data() + (size_t)i * (size_t)rowLen;
            for (int j = 0; j < rowLen; j++) drow[j] = fp16ToFp32(srow[j]);
        }
    }
    const float* f32Base = cfg_.kvFp16 ? nullptr : kvCache_[(size_t)layer].data();
    auto rowAt = [&](int t) -> const float* {
        if (cfg_.kvFp16) return decoded.data() + (size_t)(t - windowStart) * (size_t)rowLen;
        return f32Base + (size_t)slotOf(t) * (size_t)rowLen;
    };

    pool_->parallelFor(nHead, [&](int b, int e) {
        thread_local std::vector<float> localScores;
        if ((int)localScores.size() < nTok) localScores.resize((size_t)nTok);
        for (int h = b; h < e; h++) {
            const float* qp = q_.data() + (size_t)h * (size_t)hd; // q_nope | q_pe
            const float* qPe = qp + qkNope;
            float maxS = -1e30f;
            for (int t = windowStart; t <= pos; t++) {
                const float* rp = rowAt(t);
                const float s = (kernels::vecDotF32(qp, rp + (size_t)h * (size_t)qkNope, qkNope) +
                                 kernels::vecDotF32(qPe, rp + kPeOff, ropeDim)) *
                                scale;
                localScores[(size_t)(t - windowStart)] = s;
                if (s > maxS) maxS = s;
            }
            float sum = 0.f;
            for (int i = 0; i < nTok; i++) {
                const float w = expf(localScores[(size_t)i] - maxS);
                localScores[(size_t)i] = w;
                sum += w;
            }
            const float inv = 1.0f / sum;
            float* op = attnOut_.data() + (size_t)h * (size_t)vhd;
            std::memset(op, 0, (size_t)vhd * sizeof(float));
            for (int t = windowStart; t <= pos; t++) {
                const float w = localScores[(size_t)(t - windowStart)] * inv;
                const float* rp = rowAt(t);
                kernels::vecScaleAdd(op, rp + vOff + (size_t)h * (size_t)vhd, w, vhd);
            }
        }
    });
}

void FrostMolModel::denseFfn(const Layer& lw, const float* x, float* out) {
    const int nFfn = cfg_.nFfn;
    matvec(*lw.gateW, x, gate_.data(), nullptr);
    matvec(*lw.upW, x, up_.data(), nullptr);
    for (int i = 0; i < nFfn; i++) gate_[(size_t)i] = silu(gate_[(size_t)i]) * up_[(size_t)i];
    matvec(*lw.downW, gate_.data(), out, nullptr);
}

void FrostMolModel::moeFfn(int layer, const float* x, float* out) {
    Layer& lw = layers_[(size_t)layer];
    const int d = cfg_.nEmbd;
    const int nExp = cfg_.nExpert;
    const int k = cfg_.nExpertUsed;
    const int ffnE = cfg_.nFfnExpert;
    std::fill(out, out + d, 0.f);

    // Router logits: gateInp rows are stored as [nExpert, nEmbd].
    float maxS = -1e30f;
    for (int e = 0; e < nExp; e++) {
        const float* w = lw.gateInp.data() + (size_t)e * (size_t)d;
        double s = 0.0;
        for (int i = 0; i < d; i++) s += (double)w[i] * x[i];
        routerScores_[(size_t)e] = (float)s;
        if ((float)s > maxS) maxS = (float)s;
    }
    // MoE router gating: softmax over all experts, keep top-k, renormalize
    // the selected weights to sum to 1 (affine-agnostic scale of the top-k).
    double sumAll = 0.0;
    for (int e = 0; e < nExp; e++) {
        routerScores_[(size_t)e] = expf(routerScores_[(size_t)e] - maxS);
        sumAll += routerScores_[(size_t)e];
    }
    for (int e = 0; e < nExp; e++) routerScores_[(size_t)e] = (float)(routerScores_[(size_t)e] / sumAll);
    std::iota(routerIdx_.begin(), routerIdx_.end(), 0);
    auto cmp = [&](int a, int b) {
        if (routerScores_[(size_t)a] != routerScores_[(size_t)b]) {
            return routerScores_[(size_t)a] > routerScores_[(size_t)b];
        }
        return a < b; // deterministic tie-break: lower expert index wins
    };
    std::partial_sort(routerIdx_.begin(), routerIdx_.begin() + k, routerIdx_.end(), cmp);
    double sumTop = 0.0;
    for (int j = 0; j < k; j++) sumTop += routerScores_[(size_t)routerIdx_[(size_t)j]];
    const float inv = sumTop > 0.0 ? (float)(1.0 / sumTop) : 0.f;

    for (int j = 0; j < k; j++) {
        const int e = routerIdx_[(size_t)j];
        const float wgt = routerScores_[(size_t)e] * inv;
        // Expert tensors are 3D [in, out, nExpert]; each slice is one dense
        // [out, in] matrix, so rowStart = e * out selects the expert block.
        matvecAt(*lw.gateExpW, (size_t)e * (size_t)ffnE, ffnE, x, gate_.data(), nullptr);
        matvecAt(*lw.upExpW, (size_t)e * (size_t)ffnE, ffnE, x, up_.data(), nullptr);
        for (int i = 0; i < ffnE; i++) gate_[(size_t)i] = silu(gate_[(size_t)i]) * up_[(size_t)i];
        matvecAt(*lw.downExpW, (size_t)e * (size_t)d, d, gate_.data(), downTmp_.data(), nullptr);
        for (int i = 0; i < d; i++) out[i] += wgt * downTmp_[(size_t)i];
        expertLoads_[(size_t)layer * (size_t)nExp + (size_t)e]++;
    }
    // Shared experts are always active and contribute with weight 1.0.
    for (int s = 0; s < cfg_.nExpertShared; s++) {
        matvecAt(*lw.gateSharedW, (size_t)s * (size_t)ffnE, ffnE, x, gate_.data(), nullptr);
        matvecAt(*lw.upSharedW, (size_t)s * (size_t)ffnE, ffnE, x, up_.data(), nullptr);
        for (int i = 0; i < ffnE; i++) gate_[(size_t)i] = silu(gate_[(size_t)i]) * up_[(size_t)i];
        matvecAt(*lw.downSharedW, (size_t)s * (size_t)d, d, gate_.data(), downTmp_.data(), nullptr);
        for (int i = 0; i < d; i++) out[i] += downTmp_[(size_t)i];
    }
}

void FrostMolModel::forwardBodyFrostMol(int tokenId, int pos) {
    if (pos < 0 || pos >= cfg_.nCtx) {
        throw std::runtime_error("上下文超限：pos=" + std::to_string(pos) + " nCtx=" + std::to_string(cfg_.nCtx));
    }
    if (tokenId < 0 || tokenId >= cfg_.nVocab) {
        throw std::runtime_error("tokenId 越界: " + std::to_string(tokenId));
    }
    const int nEmbd = cfg_.nEmbd;
    const int hd = cfg_.headDim;
    const int kvDim = cfg_.nHeadKv * hd;

    embedToken(tokenId);
    for (int l = 0; l < cfg_.nLayer; l++) {
        Layer& lw = layers_[(size_t)l];
        rmsnorm(h_.data(), x_.data(), lw.attnNorm.data(), nEmbd);
        matvec(*lw.qW, h_.data(), q_.data(), lw.qB.empty() ? nullptr : lw.qB.data());
        matvec(*lw.kW, h_.data(), k_.data(), lw.kB.empty() ? nullptr : lw.kB.data());
        matvec(*lw.vW, h_.data(), v_.data(), lw.vB.empty() ? nullptr : lw.vB.data());

        // Optional QK-Norm: per-head RMSNorm before RoPE (matches training).
        if (!lw.qNorm.empty()) {
            for (int h = 0; h < cfg_.nHead; h++) {
                float* p = q_.data() + (size_t)h * (size_t)hd;
                rmsnorm(p, p, lw.qNorm.data(), hd);
            }
        }
        if (!lw.kNorm.empty()) {
            for (int h = 0; h < cfg_.nHeadKv; h++) {
                float* p = k_.data() + (size_t)h * (size_t)hd;
                rmsnorm(p, p, lw.kNorm.data(), hd);
            }
        }
        applyRopeAt(q_.data(), cfg_.nHead, hd, hd, pos);
        applyRopeAt(k_.data(), cfg_.nHeadKv, hd, hd, pos);

        float* row = cacheRow_.data();
        std::memcpy(row, k_.data(), (size_t)kvDim * sizeof(float));
        std::memcpy(row + kvDim, v_.data(), (size_t)kvDim * sizeof(float));
        cacheWriteRow(l, slotOf(pos), row);

        attentionFrostMol(l, pos);

        matvec(*lw.oW, attnOut_.data(), h_.data(), nullptr);
        for (int i = 0; i < nEmbd; i++) x_[(size_t)i] += h_[(size_t)i];

        rmsnorm(h_.data(), x_.data(), lw.ffnNorm.data(), nEmbd);
        denseFfn(lw, h_.data(), ffnOut_.data());
        for (int i = 0; i < nEmbd; i++) x_[(size_t)i] += ffnOut_[(size_t)i];
    }
    rmsnorm(h_.data(), x_.data(), outputNorm_.data(), nEmbd);
    nPast_ = pos + 1;
}

void FrostMolModel::forwardBodyFimbulvetr(int tokenId, int pos) {
    if (pos < 0 || pos >= cfg_.nCtx) {
        throw std::runtime_error("上下文超限：pos=" + std::to_string(pos) + " nCtx=" + std::to_string(cfg_.nCtx));
    }
    if (tokenId < 0 || tokenId >= cfg_.nVocab) {
        throw std::runtime_error("tokenId 越界: " + std::to_string(tokenId));
    }
    const int d = cfg_.nEmbd;
    const int hd = cfg_.headDim;
    const int nHead = cfg_.nHead;
    const int qkNope = hd - cfg_.ropeDim;
    const int kOffV = nHead * qkNope + cfg_.ropeDim;

    embedToken(tokenId);
    for (int l = 0; l < cfg_.nLayer; l++) {
        Layer& lw = layers_[(size_t)l];
        rmsnorm(h_.data(), x_.data(), lw.attnNorm.data(), d);

        // Query path: optionally compress through q_a + RMSNorm before q_b.
        if (cfg_.qLoraRank > 0) {
            matvec(*lw.qAW, h_.data(), qLat_.data(), nullptr);
            rmsnorm(qLat_.data(), qLat_.data(), lw.qANorm.data(), cfg_.qLoraRank);
            matvec(*lw.qBW, qLat_.data(), q_.data(), nullptr);
        } else {
            matvec(*lw.qW, h_.data(), q_.data(), nullptr);
        }
        // KV path: kv_a emits [c_kv (kvLoraRank) | k_pe (ropeDim)]; after the
        // latent RMSNorm, kv_b expands c_kv into per-head [k_nope | v] blocks.
        matvec(*lw.kvAW, h_.data(), k_.data(), nullptr);
        rmsnorm(k_.data(), k_.data(), lw.kvANorm.data(), cfg_.kvLoraRank);
        matvec(*lw.kvBW, k_.data(), v_.data(), nullptr);

        applyRopeAt(q_.data() + qkNope, nHead, hd, cfg_.ropeDim, pos);
        applyRopeAt(k_.data() + cfg_.kvLoraRank, 1, cfg_.ropeDim, cfg_.ropeDim, pos);

        float* row = cacheRow_.data();
        for (int h = 0; h < nHead; h++) {
            const float* src = v_.data() + (size_t)h * (size_t)(qkNope + cfg_.vHeadDim);
            std::memcpy(row + (size_t)h * (size_t)qkNope, src, (size_t)qkNope * sizeof(float));
            std::memcpy(row + kOffV + (size_t)h * (size_t)cfg_.vHeadDim, src + qkNope,
                        (size_t)cfg_.vHeadDim * sizeof(float));
        }
        std::memcpy(row + (size_t)nHead * (size_t)qkNope, k_.data() + cfg_.kvLoraRank,
                    (size_t)cfg_.ropeDim * sizeof(float));
        cacheWriteRow(l, slotOf(pos), row);

        attentionFimbulvetr(l, pos);

        matvec(*lw.oW, attnOut_.data(), h_.data(), nullptr);
        for (int i = 0; i < d; i++) x_[(size_t)i] += h_[(size_t)i];

        rmsnorm(h_.data(), x_.data(), lw.ffnNorm.data(), d);
        if (lw.moe) {
            moeFfn(l, h_.data(), ffnOut_.data());
        } else {
            denseFfn(lw, h_.data(), ffnOut_.data());
        }
        for (int i = 0; i < d; i++) x_[(size_t)i] += ffnOut_[(size_t)i];
    }
    rmsnorm(h_.data(), x_.data(), outputNorm_.data(), d);
    nPast_ = pos + 1;
}

const std::vector<float>& FrostMolModel::forward(int tokenId, int pos) {
    if (cfg_.arch == ModelArch::FrostMol) {
        forwardBodyFrostMol(tokenId, pos);
    } else {
        forwardBodyFimbulvetr(tokenId, pos);
    }
    projectLogits();
    return logits_;
}

int FrostMolModel::prefill(const std::vector<int>& tokens, int startPos) {
    // Batch prefill of a prompt: every token runs the transformer body (so the
    // KV cache is filled), but lm_head is only projected for the LAST token -
    // prompt positions never need vocab logits.
    if (tokens.empty()) return startPos;
    if (startPos < 0 || startPos + (int)tokens.size() > cfg_.nCtx) {
        throw std::runtime_error("prefill 超限: pos " + std::to_string(startPos) + " + " +
                                 std::to_string(tokens.size()) + " > nCtx=" + std::to_string(cfg_.nCtx));
    }
    for (size_t i = 0; i + 1 < tokens.size(); i++) {
        if (cfg_.arch == ModelArch::FrostMol) {
            forwardBodyFrostMol(tokens[i], startPos + (int)i);
        } else {
            forwardBodyFimbulvetr(tokens[i], startPos + (int)i);
        }
    }
    forward(tokens.back(), startPos + (int)tokens.size() - 1);
    return startPos + (int)tokens.size();
}
