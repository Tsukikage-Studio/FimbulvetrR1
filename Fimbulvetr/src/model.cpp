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
    const char* kv8 = std::getenv("FIMBULVETR_KV_FP8");
    cfg_.kvFp8 = kv8 && *kv8 && std::strcmp(kv8, "0") != 0;
    const char* kvQ4Env = std::getenv("FIMBULVETR_KV_Q4");
    cfg_.kvQ4 = kvQ4Env && *kvQ4Env && std::strcmp(kvQ4Env, "0") != 0;
    if ((int)cfg_.kvFp8 + (int)cfg_.kvFp16 + (int)cfg_.kvQ4 > 1) {
        throw std::runtime_error("FIMBULVETR_KV_FP8 / FIMBULVETR_KV_FP16 / FIMBULVETR_KV_Q4 互斥，请只设置一个");
    }
    int window = 0;
    if (const char* w = std::getenv("FIMBULVETR_KV_WINDOW")) {
        window = std::atoi(w);
        if (window < 0) window = 0;
    }
    cfg_.kvWindow = window;
    // P2 L1 expert cache capacity (number of resident dequantized experts).
    // 0 = off (default): the mmap page cache alone serves hot expert bytes.
    if (const char* ec = std::getenv("FIMBULVETR_EXPERT_CACHE")) {
        expertCacheCap_ = (size_t)std::max(std::atoi(ec), 0);
    }

    tok_.init(gf_);

    if (cfg_.arch == ModelArch::FrostMol) {
        loadFrostMol(maxCtx);
    } else {
        loadFimbulvetr(maxCtx);
    }

    states_.assign(1, ModelState{});
    allocLayerStateArray(states_[0].kv);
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
        lw.ffn = FfnKind::Dense;
        lw.ffnFn = &FrostMolModel::ffnDense;
        lw.attnNorm = loadFloats(gf_.tensor(p + "attn_norm.weight"));
        lw.ffnNorm = loadFloats(gf_.tensor(p + "ffn_norm.weight"));
        lw.gateW = &gf_.tensor(p + "ffn_gate.weight");
        lw.upW = &gf_.tensor(p + "ffn_up.weight");
        lw.downW = &gf_.tensor(p + "ffn_down.weight");
        // Per-layer mixer selection (P3): "{arch}.attention.layer_{l}.gdn=1"
        // switches layer l to the Gated DeltaNet linear-attention mixer. GDN
        // layers use full-head k/v (nHead, not nHeadKv) and carry no RoPE;
        // position information lives in the recurrent state.
        const bool gdnLayer =
            gf_.getU32(arch + ".attention.layer_" + std::to_string(l) + ".gdn", 0) != 0;
        if (gdnLayer) {
            lw.mixer = MixerKind::Gdn;
            lw.mixerFn = &FrostMolModel::mixGdn;
            lw.qW = &gf_.tensor(p + "attn_q.weight");
            lw.kW = &gf_.tensor(p + "attn_k.weight");
            lw.vW = &gf_.tensor(p + "attn_v.weight");
            lw.oW = &gf_.tensor(p + "attn_output.weight");
            lw.gdnGateW = &gf_.tensor(p + "attn_gate.weight");
            lw.gdnBetaW = &gf_.tensor(p + "attn_beta.weight");
        } else {
            lw.mixer = MixerKind::FullGqa;
            lw.mixerFn = &FrostMolModel::mixFullGqa;
            lw.qW = &gf_.tensor(p + "attn_q.weight");
            lw.kW = &gf_.tensor(p + "attn_k.weight");
            lw.vW = &gf_.tensor(p + "attn_v.weight");
            lw.oW = &gf_.tensor(p + "attn_output.weight");
        }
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
        if (gdnLayer) {
            // GDN (P3): full-head q/k/v, per-head sigmoid gates; no QK-Norm,
            // no RoPE (the recurrent state carries position information).
            expectDims(lw.qW, cfg_.nEmbd, cfg_.nHead * cfg_.headDim, "attn_q.weight");
            expectDims(lw.kW, cfg_.nEmbd, cfg_.nHead * cfg_.headDim, "attn_k.weight");
            expectDims(lw.vW, cfg_.nEmbd, cfg_.nHead * cfg_.headDim, "attn_v.weight");
            expectDims(lw.oW, cfg_.nHead * cfg_.headDim, cfg_.nEmbd, "attn_output.weight");
            expectDims(lw.gdnGateW, cfg_.nEmbd, cfg_.nHead, "attn_gate.weight");
            expectDims(lw.gdnBetaW, cfg_.nEmbd, cfg_.nHead, "attn_beta.weight");
        } else {
            expectDims(lw.qW, cfg_.nEmbd, cfg_.nHead * cfg_.headDim, "attn_q.weight");
            expectDims(lw.kW, cfg_.nEmbd, cfg_.nHeadKv * cfg_.headDim, "attn_k.weight");
            expectDims(lw.vW, cfg_.nEmbd, cfg_.nHeadKv * cfg_.headDim, "attn_v.weight");
            expectDims(lw.oW, cfg_.nHead * cfg_.headDim, cfg_.nEmbd, "attn_output.weight");
        }
        expectDims(lw.gateW, cfg_.nEmbd, cfg_.nFfn, "ffn_gate.weight");
        expectDims(lw.upW, cfg_.nEmbd, cfg_.nFfn, "ffn_up.weight");
        expectDims(lw.downW, cfg_.nFfn, cfg_.nEmbd, "ffn_down.weight");
    }

    cfg_.kvRowLen = 2 * cfg_.nHeadKv * cfg_.headDim;
    ropeHalf_ = cfg_.headDim / 2;
    readLayerWindows(arch);
}

void FrostMolModel::readLayerWindows(const std::string& arch) {
    // Per-layer hybrid sliding windows (P1): "{arch}.attention.slide_window" is
    // the global default, "{arch}.attention.layer_{l}.slide_window" overrides
    // layer l. 0 = full attention. The env FIMBULVETR_KV_WINDOW (already in
    // cfg_.kvWindow) overrides ALL layers when set (A/B semantics unchanged).
    const int swGlobal = (int)gf_.getU32(arch + ".attention.slide_window", 0);
    layerWindows_.assign((size_t)std::max(cfg_.nLayer, 0), swGlobal);
    for (int l = 0; l < cfg_.nLayer; l++) {
        layerWindows_[(size_t)l] =
            (int)gf_.getU32(arch + ".attention.layer_" + std::to_string(l) + ".slide_window",
                            (uint32_t)layerWindows_[(size_t)l]);
    }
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
        lw.mixer = MixerKind::Mla;
        lw.mixerFn = &FrostMolModel::mixMla;
        lw.ffn = l < cfg_.nDenseLayer ? FfnKind::Dense : FfnKind::MoE;
        lw.ffnFn = lw.ffn == FfnKind::MoE ? &FrostMolModel::ffnMoe : &FrostMolModel::ffnDense;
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
    readLayerWindows(arch);
}

void FrostMolModel::allocLayerStateArray(std::vector<LayerState>& kv, bool withStorage) {
    if (cfg_.kvWindow >= cfg_.nCtx) cfg_.kvWindow = 0;
    kv.assign((size_t)cfg_.nLayer, LayerState{});
    const size_t rowLen = (size_t)cfg_.kvRowLen;
    // Q4_0 rows are padded up to whole 32-value blocks; the pad tail is
    // quantized/dequantized as exact zeros and never read by attention.
    const size_t q4RowBlocks = (rowLen + 31) / 32;
    int minSlots = cfg_.nCtx;
    for (int l = 0; l < cfg_.nLayer; l++) {
        LayerState& st = kv[(size_t)l];
        // GDN layers (P3) carry a recurrent matrix state instead of KV rows:
        // no token slots, and they are excluded from the prefix-fit minimum.
        if (layers_[(size_t)l].mixer == MixerKind::Gdn) {
            st.window = 0;
            st.slots = 0;
            if (withStorage) st.gdnState.assign((size_t)cfg_.nHead * (size_t)cfg_.headDim * (size_t)cfg_.headDim, 0.f);
            continue;
        }
        // Effective window: the env-forced global window wins, otherwise the
        // per-layer metadata window; windows >= nCtx collapse to full context.
        int w = cfg_.kvWindow > 0 ? cfg_.kvWindow : layerWindows_[(size_t)l];
        if (w >= cfg_.nCtx) w = 0;
        st.window = w;
        st.slots = w > 0 ? w : cfg_.nCtx;
        minSlots = std::min(minSlots, st.slots);
        // P5 lazy allocation: withStorage=false fills the window/slots metadata
        // only; the row vectors stay empty until cacheWriteRow touches them
        // (ensureLayerStorage). Keeps an idle session pool memory-free.
        if (!withStorage) continue;
        const size_t elems = (size_t)st.slots * rowLen;
        if (cfg_.kvQ4) {
            st.rows4.assign((size_t)st.slots * q4RowBlocks * 18, 0);
        } else if (cfg_.kvFp8) {
            st.rows8.assign(elems, 0);
        } else if (cfg_.kvFp16) {
            st.rows16.assign(elems, 0);
        } else {
            st.rows32.assign(elems, 0.f);
        }
    }
    // Prefix-fit budget: every layer must be able to hold the prefix rows.
    cfg_.kvSlots = minSlots;
}

void FrostMolModel::ensureLayerStorage(LayerState& st) {
    // Allocate this layer's row storage for the configured mode on first touch
    // (P5 lazy allocation); a no-op when storage already exists. GDN layers
    // allocate their recurrent matrix instead (windows/slots metadata is set
    // eagerly in allocLayerStateArray, so the layer kind is derivable here).
    if (!st.gdnState.empty() || st.slots == 0) return;
    const size_t elems = (size_t)st.slots * (size_t)cfg_.kvRowLen;
    if (cfg_.kvQ4) {
        if (st.rows4.empty()) st.rows4.assign(st.slots * ((size_t)cfg_.kvRowLen + 31) / 32 * 18, 0);
    } else if (cfg_.kvFp8) {
        if (st.rows8.empty()) st.rows8.assign(elems, 0);
    } else if (cfg_.kvFp16) {
        if (st.rows16.empty()) st.rows16.assign(elems, 0);
    } else {
        if (st.rows32.empty()) st.rows32.assign(elems, 0.f);
    }
}

int FrostMolModel::releaseSession(int idx) {
    // Free one session's storage and reset its bookkeeping (P5): the slot
    // stays valid and lazily reallocates on the next cache write, so the
    // memory footprint of an idle pool follows its ACTIVE sessions.
    if (idx < 0 || idx >= (int)states_.size()) return -1;
    ModelState& sess = states_[(size_t)idx];
    for (LayerState& st : sess.kv) {
        std::vector<float>().swap(st.rows32);
        std::vector<uint16_t>().swap(st.rows16);
        std::vector<uint8_t>().swap(st.rows8);
        std::vector<uint8_t>().swap(st.rows4);
        std::vector<float>().swap(st.snap32);
        std::vector<uint16_t>().swap(st.snap16);
        std::vector<uint8_t>().swap(st.snap8);
        std::vector<uint8_t>().swap(st.snap4);
        std::vector<float>().swap(st.gdnState);
        std::vector<float>().swap(st.gdnSnap);
    }
    sess.nPast = 0;
    sess.prefixLen = 0;
    std::vector<float>().swap(sess.prefixLogits);
    return 0;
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
    // MoE batched-path scratch (P2): one buffer set sized by the top-k slot
    // count; allocated when any layer routes through the MoE FFN.
    const bool anyMoe = std::any_of(layers_.begin(), layers_.end(), [](const Layer& lw) {
        return lw.ffn == FfnKind::MoE;
    });
    if (anyMoe) {
        const size_t slots = (size_t)std::max(cfg_.nExpertUsed, 0) * (size_t)std::max(cfg_.nFfnExpert, 1);
        moeGate_.assign(slots, 0.f);
        moeUp_.assign(slots, 0.f);
        moeAct_.assign(slots, 0.f);
        moeDown_.assign((size_t)std::max(cfg_.nExpertUsed, 0) * (size_t)cfg_.nEmbd, 0.f);
    }
    // GDN scratch (P3): allocated only when the stack actually contains GDN
    // layers; k/v share one full-head buffer, gates are two nHead vectors.
    const bool anyGdn = std::any_of(layers_.begin(), layers_.end(), [](const Layer& lw) {
        return lw.mixer == MixerKind::Gdn;
    });
    if (anyGdn) {
        // [k | v] back-to-back in one buffer: both projections are written
        // before the per-head state update reads them.
        gdnKv_.assign((size_t)2 * (size_t)cfg_.nHead * (size_t)cfg_.headDim, 0.f);
        gdnDecay_.assign((size_t)cfg_.nHead, 0.f);
        gdnBeta_.assign((size_t)cfg_.nHead, 0.f);
    }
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
    ModelState& sess = states_[active_];
    sess.prefixLen = 0;
    sess.prefixLogits.clear();
    for (LayerState& st : sess.kv) {
        st.snap32.clear();
        st.snap16.clear();
        st.snap8.clear();
        st.snap4.clear();
        st.gdnSnap.clear();
    }
}

int FrostMolModel::setPrefix(const std::vector<int>& tokens) {
    ModelState& sess = states_[active_];
    clearPrefix();
    if (tokens.empty()) return 0;
    if ((int)tokens.size() > cfg_.nCtx) {
        throw std::runtime_error("prefix 长度超过上下文");
    }
    // kvSlots is the minimum slot count across all KV layers, which already
    // accounts for per-layer metadata windows (P1) as well as the env-forced
    // global window; gate on it so a windowed layer can never snapshot out of
    // bounds below.
    if ((int)tokens.size() > cfg_.kvSlots) {
        throw std::runtime_error("prefix 长度超过 KV 缓存容量");
    }
    prefill(tokens, 0);
    sess.prefixLen = (int)tokens.size();
    sess.prefixLogits = logits_;
    const int rowLen = cfg_.kvRowLen;
    const size_t copyFloats = (size_t)sess.prefixLen * (size_t)rowLen;
    // LayerState::snapshot: each layer keeps only the prefix-covered span of
    // its KV rows. GDN layers snapshot their whole recurrent state instead
    // (the delta-rule state is position-independent).
    for (LayerState& st : sess.kv) {
        if (!st.gdnState.empty()) {
            st.gdnSnap = st.gdnState;
            continue;
        }
        if (cfg_.kvQ4) {
            st.snap4.assign(st.rows4.begin(),
                            st.rows4.begin() + (std::ptrdiff_t)((size_t)sess.prefixLen * ((cfg_.kvRowLen + 31) / 32) * 18));
        } else if (cfg_.kvFp8) {
            st.snap8.assign(st.rows8.begin(), st.rows8.begin() + (std::ptrdiff_t)copyFloats);
        } else if (cfg_.kvFp16) {
            st.snap16.assign(st.rows16.begin(), st.rows16.begin() + (std::ptrdiff_t)copyFloats);
        } else {
            st.snap32.assign(st.rows32.begin(), st.rows32.begin() + (std::ptrdiff_t)copyFloats);
        }
    }
    return sess.prefixLen;
}

void FrostMolModel::reset() {
    ModelState& sess = states_[active_];
    if (sess.prefixLen > 0 && sess.prefixLen <= cfg_.kvSlots) {
        // LayerState::restore: zero the active storage and rewind to the
        // prefix snapshot (no re-prefill).
        for (LayerState& st : sess.kv) {
            if (!st.gdnSnap.empty()) {
                std::copy(st.gdnSnap.begin(), st.gdnSnap.end(), st.gdnState.begin());
                continue;
            }
            if (cfg_.kvQ4) {
                std::fill(st.rows4.begin(), st.rows4.end(), (uint8_t)0);
                std::copy(st.snap4.begin(), st.snap4.end(), st.rows4.begin());
            } else if (cfg_.kvFp8) {
                std::fill(st.rows8.begin(), st.rows8.end(), (uint8_t)0);
                std::copy(st.snap8.begin(), st.snap8.end(), st.rows8.begin());
            } else if (cfg_.kvFp16) {
                std::fill(st.rows16.begin(), st.rows16.end(), (uint16_t)0);
                std::copy(st.snap16.begin(), st.snap16.end(), st.rows16.begin());
            } else {
                std::fill(st.rows32.begin(), st.rows32.end(), 0.f);
                std::copy(st.snap32.begin(), st.snap32.end(), st.rows32.begin());
            }
        }
        sess.nPast = sess.prefixLen;
        if ((int)sess.prefixLogits.size() == cfg_.nVocab) logits_ = sess.prefixLogits;
    } else {
        for (LayerState& st : sess.kv) st.clearRows();
        sess.nPast = 0;
    }
    clearExpertStats();
}

void FrostMolModel::clearExpertStats() {
    std::fill(expertLoads_.begin(), expertLoads_.end(), (uint64_t)0);
}

int FrostMolModel::slotOf(const LayerState& st, int pos) const {
    // Sliding window uses a ring buffer per layer: slot = pos % slots keeps
    // the last `window` positions resident with O(1) writes and no row shift.
    return st.window > 0 ? (pos % st.slots) : pos;
}

void FrostMolModel::cacheWriteRow(LayerState& st, int slot, const float* row) {
    ensureLayerStorage(st); // P5 lazy allocation: first write allocates the rows
    const int rowLen = cfg_.kvRowLen;
    if (cfg_.kvQ4) {
        // Whole 32-value blocks quantized straight from the row; a partial
        // tail block is padded with zeros so the block stays exact-0 on read.
        const size_t rowBlocks = ((size_t)rowLen + 31) / 32;
        uint8_t* dst = st.rows4.data() + (size_t)slot * rowBlocks * 18;
        const int full = rowLen / 32;
        if (full > 0) q4_0QuantizeRow(row, dst, full * 32);
        if (rowLen % 32 != 0) {
            float pad[32] = {0.f};
            // `full` counts whole blocks; the tail source is row + full*32 floats.
            std::memcpy(pad, row + (size_t)full * 32, (size_t)(rowLen % 32) * sizeof(float));
            q4_0QuantizeRow(pad, dst + (size_t)full * 18, 32);
        }
    } else if (cfg_.kvFp8) {
        uint8_t* dst = st.rows8.data() + (size_t)slot * (size_t)rowLen;
        for (int i = 0; i < rowLen; i++) dst[i] = fp32ToE4m3(row[i]);
    } else if (cfg_.kvFp16) {
        uint16_t* dst = st.rows16.data() + (size_t)slot * (size_t)rowLen;
        for (int i = 0; i < rowLen; i++) dst[i] = fp32ToFp16(row[i]);
    } else {
        std::memcpy(st.rows32.data() + (size_t)slot * (size_t)rowLen, row, (size_t)rowLen * sizeof(float));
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

void FrostMolModel::projectFullGqa(int layer) {
    // TokenMixer::FullGqa projection stage (P4 split): QKV projections
    // (optional biases) + optional per-head QK-RMSNorm. RoPE, the KV row
    // write and attention live in attendFullGqa so the batched verify path
    // can reuse them unchanged per token.
    Layer& lw = layers_[(size_t)layer];
    const int nHead = cfg_.nHead;
    const int nHeadKv = cfg_.nHeadKv;
    const int hd = cfg_.headDim;

    matvec(*lw.qW, h_.data(), q_.data(), lw.qB.empty() ? nullptr : lw.qB.data());
    matvec(*lw.kW, h_.data(), k_.data(), lw.kB.empty() ? nullptr : lw.kB.data());
    matvec(*lw.vW, h_.data(), v_.data(), lw.vB.empty() ? nullptr : lw.vB.data());

    // Optional QK-Norm: per-head RMSNorm before RoPE (matches training).
    if (!lw.qNorm.empty()) {
        for (int h = 0; h < nHead; h++) {
            float* p = q_.data() + (size_t)h * (size_t)hd;
            rmsnorm(p, p, lw.qNorm.data(), hd);
        }
    }
    if (!lw.kNorm.empty()) {
        for (int h = 0; h < nHeadKv; h++) {
            float* p = k_.data() + (size_t)h * (size_t)hd;
            rmsnorm(p, p, lw.kNorm.data(), hd);
        }
    }
}

void FrostMolModel::attendFullGqa(int layer, int pos, float* q, float* k, float* v, LayerState* kvArr) {
    // TokenMixer::FullGqa attention stage (P4 split): rotate-half RoPE -> KV
    // row write -> GQA attention. Input q/k/v point at one token's slices
    // (per-token path passes q_/k_/v_; the batched path passes slots of the
    // batched scratch); output goes to attnOut_ (oProj and residual are the
    // shell's job). kvArr points at the OWNING session's per-layer states so
    // the multi-session batch path targets the right cache.
    const int nHead = cfg_.nHead;
    const int nHeadKv = cfg_.nHeadKv;
    const int hd = cfg_.headDim;
    const int kvDim = nHeadKv * hd;
    const int nRep = nHead / nHeadKv;
    const int rowLen = cfg_.kvRowLen;
    const float scale = 1.0f / sqrtf((float)hd);
    const LayerState& kst = kvArr[layer];
    const int windowStart = kst.window > 0 ? std::max(0, pos - kst.window + 1) : 0;
    const int nTok = pos - windowStart + 1;

    applyRopeAt(q, nHead, hd, hd, pos);
    applyRopeAt(k, nHeadKv, hd, hd, pos);

    float* row = cacheRow_.data();
    std::memcpy(row, k, (size_t)kvDim * sizeof(float));
    std::memcpy(row + kvDim, v, (size_t)kvDim * sizeof(float));
    cacheWriteRow(kvArr[layer], slotOf(kvArr[layer], pos), row);

    // In Q4/fp16/fp8 KV mode decode the window rows once into a scratch buffer
    // so the attention inner loops stay the same float kernels as the fp32 path.
    std::vector<float> decoded;
    // Q4 rows decode into the block-padded width (stride 32-aligned); the pad
    // tail holds exact zeros and is never read by the attention offsets.
    const size_t q4Stride = ((size_t)rowLen + 31) / 32 * 32;
    if (cfg_.kvQ4) {
        decoded.resize((size_t)nTok * q4Stride);
        const uint8_t* src = kvArr[layer].rows4.data();
        for (int i = 0; i < nTok; i++) {
            const uint8_t* srow = src + (size_t)slotOf(kvArr[layer], windowStart + i) * (((size_t)rowLen + 31) / 32 * 18);
            ggmlDequantRow(2, srow, decoded.data() + (size_t)i * q4Stride, (int)q4Stride);
        }
    } else if (cfg_.kvFp8) {
        decoded.resize((size_t)nTok * (size_t)rowLen);
        const uint8_t* src = kvArr[layer].rows8.data();
        for (int i = 0; i < nTok; i++) {
            const uint8_t* srow = src + (size_t)slotOf(kvArr[layer], windowStart + i) * (size_t)rowLen;
            float* drow = decoded.data() + (size_t)i * (size_t)rowLen;
            for (int j = 0; j < rowLen; j++) drow[j] = e4m3ToFp32(srow[j]);
        }
    } else if (cfg_.kvFp16) {
        decoded.resize((size_t)nTok * (size_t)rowLen);
        const uint16_t* src = kvArr[layer].rows16.data();
        for (int i = 0; i < nTok; i++) {
            const uint16_t* srow = src + (size_t)slotOf(kvArr[layer], windowStart + i) * (size_t)rowLen;
            float* drow = decoded.data() + (size_t)i * (size_t)rowLen;
            for (int j = 0; j < rowLen; j++) drow[j] = fp16ToFp32(srow[j]);
        }
    }
    const float* f32Base = (cfg_.kvQ4 || cfg_.kvFp8 || cfg_.kvFp16) ? nullptr : kvArr[layer].rows32.data();
    auto rowAt = [&](int t) -> const float* {
        if (cfg_.kvQ4 || cfg_.kvFp8 || cfg_.kvFp16)
            return decoded.data() + (size_t)(t - windowStart) * (cfg_.kvQ4 ? q4Stride : (size_t)rowLen);
        return f32Base + (size_t)slotOf(kvArr[layer], t) * (size_t)rowLen;
    };

    // Parallelize over query heads: each head's QK^T / softmax / weighted-sum is
    // independent, so attention scales with the pool instead of running serial.
    pool_->parallelFor(nHead, [&](int b, int e) {
        thread_local std::vector<float> localScores;
        if ((int)localScores.size() < nTok) localScores.resize((size_t)nTok);
        for (int h = b; h < e; h++) {
            const int kvh = h / nRep;
            const float* qp = q + (size_t)h * (size_t)hd;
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

void FrostMolModel::mixFullGqa(int layer, int pos, ModelState& sess) {
    projectFullGqa(layer);
    attendFullGqa(layer, pos, q_.data(), k_.data(), v_.data(), sess.kv.data());
}

void FrostMolModel::mixGdn(int layer, int pos, ModelState& sess) {
    // TokenMixer::Gdn (P3): Gated DeltaNet linear attention. Per head, the
    // recurrent matrix S [dk x dv] is updated with the gated delta rule
    //   S <- g * S + beta * k (v - S^T k)^T
    // and the output y = S^T q is read from the UPDATED state (canonical GDN
    // formulation). No RoPE: position information is carried by the
    // recurrence. Input is the shell-normalized attnNorm(h_); output goes to
    // attnOut_ (oProj and residual are the shell's job).
    Layer& lw = layers_[(size_t)layer];
    const int nHead = cfg_.nHead;
    const int hd = cfg_.headDim;

    matvec(*lw.qW, h_.data(), q_.data(), nullptr);
    matvec(*lw.kW, h_.data(), gdnKv_.data(), nullptr);
    matvec(*lw.vW, h_.data(), gdnKv_.data() + (size_t)nHead * (size_t)hd, nullptr);
    matvec(*lw.gdnGateW, h_.data(), gdnDecay_.data(), nullptr);
    matvec(*lw.gdnBetaW, h_.data(), gdnBeta_.data(), nullptr);
    for (int h = 0; h < nHead; h++) {
        gdnDecay_[(size_t)h] = 1.0f / (1.0f + expf(-gdnDecay_[(size_t)h])); // sigmoid decay in (0,1)
        gdnBeta_[(size_t)h] = 1.0f / (1.0f + expf(-gdnBeta_[(size_t)h]));   // delta-rule learning rate
    }

    LayerState& gst = sess.kv[(size_t)layer];
    // P5 lazy allocation: a released pool session reallocates its recurrent
    // matrix here on the first step after release.
    if (gst.gdnState.empty()) gst.gdnState.assign((size_t)cfg_.nHead * (size_t)cfg_.headDim * (size_t)cfg_.headDim, 0.f);
    float* S = gst.gdnState.data();

    const float* k = gdnKv_.data();
    const float* v = gdnKv_.data() + (size_t)nHead * (size_t)hd;
    // Heads are independent (each owns its own S slice), so the state update
    // parallelizes over heads exactly like attention over query heads.
    pool_->parallelFor(nHead, [&](int b, int e) {
        thread_local std::vector<float> sk; // S^T k / delta scratch [hd]
        if ((int)sk.size() < hd) sk.resize((size_t)hd);
        for (int h = b; h < e; h++) {
            const float* qp = q_.data() + (size_t)h * (size_t)hd;
            const float* kp = k + (size_t)h * (size_t)hd;
            const float* vp = v + (size_t)h * (size_t)hd;
            float* Sh = S + (size_t)h * (size_t)hd * (size_t)hd;
            const float g = gdnDecay_[(size_t)h];
            const float beta = gdnBeta_[(size_t)h];
            for (int j = 0; j < hd; j++) { // sk = S^T k (old state)
                float s = 0.f;
                for (int i = 0; i < hd; i++) s += Sh[(size_t)i * (size_t)hd + (size_t)j] * kp[i];
                sk[(size_t)j] = s;
            }
            for (int j = 0; j < hd; j++) sk[(size_t)j] = vp[j] - sk[(size_t)j]; // delta = v - S^T k
            for (int i = 0; i < hd; i++) {
                const float ki = beta * kp[i];
                float* row = Sh + (size_t)i * (size_t)hd;
                for (int j = 0; j < hd; j++) row[j] = g * row[j] + ki * sk[(size_t)j];
            }
            float* op = attnOut_.data() + (size_t)h * (size_t)hd;
            for (int j = 0; j < hd; j++) { // y = S^T q (updated state)
                float s = 0.f;
                for (int i = 0; i < hd; i++) s += Sh[(size_t)i * (size_t)hd + (size_t)j] * qp[i];
                op[j] = s;
            }
        }
    });
    (void)pos; // state-based mixer: the position does not address any cache
}

void FrostMolModel::projectMla(int layer) {
    // TokenMixer::Mla projection stage (P4 split): Q path (optional q_a ->
    // RMSNorm -> q_b low-rank compression) -> KV path (kv_a compressed latent
    // -> RMSNorm -> kv_b expansion into per-head [k_nope | v] blocks).
    // Partial RoPE, the MLA-layout row write and attention live in attendMla.
    Layer& lw = layers_[(size_t)layer];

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
}

void FrostMolModel::attendMla(int layer, int pos, float* q, float* k, float* v, LayerState* kvArr) {
    // TokenMixer::Mla attention stage (P4 split): partial RoPE (q rope segment
    // + shared k_pe) -> MLA-layout KV row write -> attention. q/k/v point at
    // one token's slices; output goes to attnOut_. kvArr points at the OWNING
    // session's per-layer states (P5 multi-session batch path).
    const int nHead = cfg_.nHead;
    const int hd = cfg_.headDim;
    const int ropeDim = cfg_.ropeDim;
    const int qkNope = hd - ropeDim;
    const int vhd = cfg_.vHeadDim;
    const int rowLen = cfg_.kvRowLen;
    const int kPeOff = nHead * qkNope;
    const int vOff = kPeOff + ropeDim;
    const float scale = 1.0f / sqrtf((float)hd);
    const LayerState& kst = kvArr[layer];
    const int windowStart = kst.window > 0 ? std::max(0, pos - kst.window + 1) : 0;
    const int nTok = pos - windowStart + 1;

    applyRopeAt(q + qkNope, nHead, hd, ropeDim, pos);
    applyRopeAt(k + cfg_.kvLoraRank, 1, ropeDim, ropeDim, pos);

    float* row = cacheRow_.data();
    const int kOffV = kPeOff + ropeDim;
    for (int h = 0; h < nHead; h++) {
        const float* src = v + (size_t)h * (size_t)(qkNope + vhd);
        std::memcpy(row + (size_t)h * (size_t)qkNope, src, (size_t)qkNope * sizeof(float));
        std::memcpy(row + (size_t)kOffV + (size_t)h * (size_t)vhd, src + qkNope, (size_t)vhd * sizeof(float));
    }
    std::memcpy(row + (size_t)kPeOff, k + cfg_.kvLoraRank, (size_t)ropeDim * sizeof(float));
    cacheWriteRow(kvArr[layer], slotOf(kvArr[layer], pos), row);

    std::vector<float> decoded;
    // Q4 rows decode into the block-padded width (stride 32-aligned); the pad
    // tail holds exact zeros and is never read by the attention offsets.
    const size_t q4Stride = ((size_t)rowLen + 31) / 32 * 32;
    if (cfg_.kvQ4) {
        decoded.resize((size_t)nTok * q4Stride);
        const uint8_t* src = kvArr[layer].rows4.data();
        for (int i = 0; i < nTok; i++) {
            const uint8_t* srow = src + (size_t)slotOf(kvArr[layer], windowStart + i) * (((size_t)rowLen + 31) / 32 * 18);
            ggmlDequantRow(2, srow, decoded.data() + (size_t)i * q4Stride, (int)q4Stride);
        }
    } else if (cfg_.kvFp8) {
        decoded.resize((size_t)nTok * (size_t)rowLen);
        const uint8_t* src = kvArr[layer].rows8.data();
        for (int i = 0; i < nTok; i++) {
            const uint8_t* srow = src + (size_t)slotOf(kvArr[layer], windowStart + i) * (size_t)rowLen;
            float* drow = decoded.data() + (size_t)i * (size_t)rowLen;
            for (int j = 0; j < rowLen; j++) drow[j] = e4m3ToFp32(srow[j]);
        }
    } else if (cfg_.kvFp16) {
        decoded.resize((size_t)nTok * (size_t)rowLen);
        const uint16_t* src = kvArr[layer].rows16.data();
        for (int i = 0; i < nTok; i++) {
            const uint16_t* srow = src + (size_t)slotOf(kvArr[layer], windowStart + i) * (size_t)rowLen;
            float* drow = decoded.data() + (size_t)i * (size_t)rowLen;
            for (int j = 0; j < rowLen; j++) drow[j] = fp16ToFp32(srow[j]);
        }
    }
    const float* f32Base = (cfg_.kvQ4 || cfg_.kvFp8 || cfg_.kvFp16) ? nullptr : kvArr[layer].rows32.data();
    auto rowAt = [&](int t) -> const float* {
        if (cfg_.kvQ4 || cfg_.kvFp8 || cfg_.kvFp16)
            return decoded.data() + (size_t)(t - windowStart) * (cfg_.kvQ4 ? q4Stride : (size_t)rowLen);
        return f32Base + (size_t)slotOf(kvArr[layer], t) * (size_t)rowLen;
    };

    pool_->parallelFor(nHead, [&](int b, int e) {
        thread_local std::vector<float> localScores;
        if ((int)localScores.size() < nTok) localScores.resize((size_t)nTok);
        for (int h = b; h < e; h++) {
            const float* qp = q + (size_t)h * (size_t)hd; // q_nope | q_pe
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

void FrostMolModel::mixMla(int layer, int pos, ModelState& sess) {
    projectMla(layer);
    attendMla(layer, pos, q_.data(), k_.data(), v_.data(), sess.kv.data());
}

int FrostMolModel::expertCacheFind(int layer, int expert) const {
    for (size_t i = 0; i < expertCache_.size(); i++) {
        if (expertCache_[i].layer == layer && expertCache_[i].expert == expert) return (int)i;
    }
    return -1;
}

int FrostMolModel::expertCacheFill(int layer, int expert) {
    expertUseClock_++;
    int idx = expertCacheFind(layer, expert);
    if (idx >= 0) {
        expertCache_[(size_t)idx].lastUse = expertUseClock_;
        return idx;
    }
    if (expertCacheCap_ == 0) return -1;
    if ((int)expertCache_.size() >= (int)expertCacheCap_) {
        // LRU eviction: drop the entry with the smallest use clock.
        size_t victim = 0;
        for (size_t i = 1; i < expertCache_.size(); i++) {
            if (expertCache_[i].lastUse < expertCache_[victim].lastUse) victim = i;
        }
        idx = (int)victim;
    } else {
        expertCache_.emplace_back();
        idx = (int)expertCache_.size() - 1;
    }
    ExpertCacheEntry& ce = expertCache_[(size_t)idx];
    ce.layer = layer;
    ce.expert = expert;
    ce.lastUse = expertUseClock_;
    const Layer& lw = layers_[(size_t)layer];
    const int d = cfg_.nEmbd;
    const int ffnE = cfg_.nFfnExpert;
    // Dequantize the three expert slices into row-major fp32 copies; values
    // are exactly what the quantized kernels produce per block, so the only
    // numerical difference vs the L0 path is the dot-product accumulation
    // order of the F32 kernel.
    auto deq = [&](const GgufTensor& t, int outRows, int cols, std::vector<float>& dst) {
        const size_t rowBytes = ggmlRowBytes(t.type, cols);
        const uint8_t* base = gf_.tensorData(t) + (size_t)expert * (size_t)outRows * rowBytes;
        dst.resize((size_t)outRows * (size_t)cols);
        for (int r = 0; r < outRows; r++) {
            ggmlDequantRow(t.type, base + (size_t)r * rowBytes, dst.data() + (size_t)r * (size_t)cols, cols);
        }
    };
    deq(*lw.gateExpW, ffnE, d, ce.gate);
    deq(*lw.upExpW, ffnE, d, ce.up);
    deq(*lw.downExpW, d, ffnE, ce.down);
    return idx;
}

void FrostMolModel::ffnDense(int layer, const float* x, float* out) {
    // FFN::Dense: SwiGLU (matches the training-side gate path).
    const Layer& lw = layers_[(size_t)layer];
    const int nFfn = cfg_.nFfn;
    matvec(*lw.gateW, x, gate_.data(), nullptr);
    matvec(*lw.upW, x, up_.data(), nullptr);
    for (int i = 0; i < nFfn; i++) gate_[(size_t)i] = silu(gate_[(size_t)i]) * up_[(size_t)i];
    matvec(*lw.downW, gate_.data(), out, nullptr);
}

void FrostMolModel::ffnMoe(int layer, const float* x, float* out) {
    // FFN::MoE: fine-grained top-k routing (softmax -> top-k -> renormalize)
    // + shared experts + per-expert load statistics. Expert tensors are 3D
    // [in, out, nExpert]; slices are addressed by block offset.
    const Layer& lw = layers_[(size_t)layer];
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

    // P2 L1 expert cache: resolve (or fill) entries for the selected experts
    // before the parallel stages; slots stay -1 when the cache is off or at
    // capacity before eviction. Serial section, so no locking downstream.
    moeCacheIdx_.assign((size_t)k, -1);
    if (expertCacheCap_ > 0) {
        for (int j = 0; j < k; j++) {
            moeCacheIdx_[(size_t)j] = expertCacheFill(layer, routerIdx_[(size_t)j]);
        }
    }
    // P2 batched expert path (MUL_MAT_ID-style): instead of k x 3 sequential
    // matvec calls, each projection stage runs as ONE fused parallel dispatch
    // across all selected experts. Every row dot is computed exactly like
    // matvecAt (same row bytes, same input), and the weighted accumulation
    // keeps expert-ascending order, so results are bit-identical to the
    // former per-expert loop.
    // Stage 1: gate + up rows of all selected experts in one dispatch.
    const int twoFfn = 2 * ffnE;
    const size_t gateRowBytes = ggmlRowBytes(lw.gateExpW->type, (int)lw.gateExpW->dims[0]);
    const size_t upRowBytes = ggmlRowBytes(lw.upExpW->type, (int)lw.upExpW->dims[0]);
    const uint8_t* gateBase = gf_.tensorData(*lw.gateExpW);
    const uint8_t* upBase = gf_.tensorData(*lw.upExpW);
    const int inDim = (int)lw.gateExpW->dims[0];
    pool_->parallelFor(k * twoFfn, [&](int b, int e) {
        for (int r = b; r < e; r++) {
            const int j = r / twoFfn;
            const int rem = r - j * twoFfn;
            const bool isUp = rem >= ffnE;
            const int row = isUp ? rem - ffnE : rem;
            const int expert = routerIdx_[(size_t)j];
            const int ci = moeCacheIdx_[(size_t)j];
            float val;
            if (ci >= 0) {
                // L1 hit: the expert is resident as fp32 rows (dequantized
                // once at fill time); type-0 dot skips block decoding.
                const ExpertCacheEntry& ce = expertCache_[(size_t)ci];
                const float* src = (isUp ? ce.up : ce.gate).data() + (size_t)row * (size_t)inDim;
                val = ggmlDotRow(0, reinterpret_cast<const uint8_t*>(src), x, inDim);
            } else {
                const uint8_t* base = isUp ? upBase : gateBase;
                const size_t rowBytes = isUp ? upRowBytes : gateRowBytes;
                const uint32_t type = isUp ? lw.upExpW->type : lw.gateExpW->type;
                val = ggmlDotRow(type, base + ((size_t)expert * (size_t)ffnE + (size_t)row) * rowBytes, x, inDim);
            }
            if (isUp) {
                moeUp_[(size_t)j * (size_t)ffnE + (size_t)row] = val;
            } else {
                moeGate_[(size_t)j * (size_t)ffnE + (size_t)row] = val;
            }
        }
    });
    // Stage 2: SwiGLU activation per selected expert.
    pool_->parallelFor(k * ffnE, [&](int b, int e) {
        for (int r = b; r < e; r++) {
            moeAct_[(size_t)r] = silu(moeGate_[(size_t)r]) * moeUp_[(size_t)r];
        }
    });
    // Stage 3: down projection rows of all selected experts in one dispatch
    // (each row's dot matches the former matvecAt call bit-for-bit).
    const size_t downRowBytes = ggmlRowBytes(lw.downExpW->type, (int)lw.downExpW->dims[0]);
    const uint8_t* downBase = gf_.tensorData(*lw.downExpW);
    const int downCols = (int)lw.downExpW->dims[0];
    pool_->parallelFor(k * d, [&](int b, int e) {
        for (int r = b; r < e; r++) {
            const int j = r / d;
            const int i = r - j * d;
            const int expert = routerIdx_[(size_t)j];
            const int ci = moeCacheIdx_[(size_t)j];
            if (ci >= 0) {
                // L1 hit: fp32 down row, same value sequence as dequantized
                // block rows, F32 accumulation order.
                const ExpertCacheEntry& ce = expertCache_[(size_t)ci];
                const float* src = ce.down.data() + (size_t)i * (size_t)ffnE;
                moeDown_[(size_t)r] = ggmlDotRow(0, reinterpret_cast<const uint8_t*>(src),
                                                 moeAct_.data() + (size_t)j * (size_t)ffnE, ffnE);
            } else {
                moeDown_[(size_t)r] = ggmlDotRow(lw.downExpW->type,
                                                 downBase + ((size_t)expert * (size_t)d + (size_t)i) * downRowBytes,
                                                 moeAct_.data() + (size_t)j * (size_t)ffnE, downCols);
            }
        }
    });
    // Stage 4: weighted accumulation, expert-ascending order (identical FP
    // order to the former per-expert loop).
    for (int i = 0; i < d; i++) {
        float acc = 0.f;
        for (int j = 0; j < k; j++) {
            acc += routerScores_[(size_t)routerIdx_[(size_t)j]] * inv * moeDown_[(size_t)j * (size_t)d + (size_t)i];
        }
        out[i] = acc;
    }
    for (int j = 0; j < k; j++) expertLoads_[(size_t)layer * (size_t)nExp + (size_t)routerIdx_[(size_t)j]]++;
    // Shared experts are always active and contribute with weight 1.0.
    for (int s = 0; s < cfg_.nExpertShared; s++) {
        matvecAt(*lw.gateSharedW, (size_t)s * (size_t)ffnE, ffnE, x, gate_.data(), nullptr);
        matvecAt(*lw.upSharedW, (size_t)s * (size_t)ffnE, ffnE, x, up_.data(), nullptr);
        for (int i = 0; i < ffnE; i++) gate_[(size_t)i] = silu(gate_[(size_t)i]) * up_[(size_t)i];
        matvecAt(*lw.downSharedW, (size_t)s * (size_t)d, d, gate_.data(), downTmp_.data(), nullptr);
        for (int i = 0; i < d; i++) out[i] += downTmp_[(size_t)i];
    }
}

void FrostMolModel::forwardBody(int tokenId, int pos, ModelState& sess) {
    // Common shell (P0 §3.1): all frostmol / fimbulvetr differences live in
    // the per-layer mixer and FFN implementations; this function has zero
    // architecture branching and is bit-identical to the two former paths.
    if (pos < 0 || pos >= cfg_.nCtx) {
        throw std::runtime_error("上下文超限：pos=" + std::to_string(pos) + " nCtx=" + std::to_string(cfg_.nCtx));
    }
    if (tokenId < 0 || tokenId >= cfg_.nVocab) {
        throw std::runtime_error("tokenId 越界: " + std::to_string(tokenId));
    }
    const int nEmbd = cfg_.nEmbd;

    embedToken(tokenId);
    for (int l = 0; l < cfg_.nLayer; l++) {
        Layer& lw = layers_[(size_t)l];
        rmsnorm(h_.data(), x_.data(), lw.attnNorm.data(), nEmbd);
        (this->*lw.mixerFn)(l, pos, sess);
        matvec(*lw.oW, attnOut_.data(), h_.data(), nullptr);
        for (int i = 0; i < nEmbd; i++) x_[(size_t)i] += h_[(size_t)i];

        rmsnorm(h_.data(), x_.data(), lw.ffnNorm.data(), nEmbd);
        (this->*lw.ffnFn)(l, h_.data(), ffnOut_.data());
        for (int i = 0; i < nEmbd; i++) x_[(size_t)i] += ffnOut_[(size_t)i];
    }
    rmsnorm(h_.data(), x_.data(), outputNorm_.data(), nEmbd);
    sess.nPast = pos + 1;
}

const std::vector<float>& FrostMolModel::forward(int tokenId, int pos) {
    forwardBody(tokenId, pos, states_[active_]);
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
    ModelState& sess = states_[active_];
    for (size_t i = 0; i + 1 < tokens.size(); i++) {
        forwardBody(tokens[i], startPos + (int)i, sess);
    }
    forward(tokens.back(), startPos + (int)tokens.size() - 1);
    return startPos + (int)tokens.size();
}

// ---- P4 speculative decoding: batched verification path ----

void FrostMolModel::matvecBatchAt(const GgufTensor& w, size_t rowStart, int nRows, const float* X, float* Y,
                                  int nBatch, const float* bias, int xStride) {
    // Weight-stationary batched matvec: the quantized weight row is streamed
    // from memory once and dotted against all nBatch activation vectors while
    // it is still cache-resident. Every (row, token) pair runs the identical
    // dot kernel as the per-token matvec, so results are bit-identical.
    const int cols = (int)w.dims[0];
    if (xStride < 0) xStride = cols;
    const size_t rowBytes = ggmlRowBytes(w.type, cols);
    const uint8_t* base = gf_.tensorData(w) + rowStart * rowBytes;
    const uint32_t type = w.type;
    pool_->parallelFor(nRows, [&](int b, int e) {
        for (int r = b; r < e; r++) {
            const uint8_t* row = base + (size_t)r * rowBytes;
            for (int j = 0; j < nBatch; j++) {
                float val = ggmlDotRow(type, row, X + (size_t)j * (size_t)xStride, cols);
                if (bias) val += bias[r];
                Y[(size_t)j * (size_t)nRows + (size_t)r] = val;
            }
        }
    });
}

void FrostMolModel::matvecBatch(const GgufTensor& w, const float* X, float* Y, int nBatch) {
    const int rows = (w.nDims >= 2) ? (int)w.dims[1] : 1;
    matvecBatchAt(w, 0, rows, X, Y, nBatch, nullptr);
}

void FrostMolModel::ffnDenseBatch(int layer, const float* X, float* Y, int nBatch) {
    // Batched dense SwiGLU: identical math to nBatch separate ffnDense calls,
    // with the three projections running weight-stationary over the batch.
    const Layer& lw = layers_[(size_t)layer];
    const int nFfn = cfg_.nFfn;
    bGate_.assign((size_t)nBatch * (size_t)nFfn, 0.f);
    bUp_.assign((size_t)nBatch * (size_t)nFfn, 0.f);
    matvecBatch(*lw.gateW, X, bGate_.data(), nBatch);
    matvecBatch(*lw.upW, X, bUp_.data(), nBatch);
    for (size_t i = 0; i < bGate_.size(); i++) {
        bGate_[i] = silu(bGate_[i]) * bUp_[i];
    }
    matvecBatch(*lw.downW, bGate_.data(), Y, nBatch);
}

void FrostMolModel::specSnapshotGdn() {
    // One slot per GDN layer (layer order); non-GDN layers contribute nothing.
    specGdnSnap_.clear();
    for (LayerState& st : states_[active_].kv) {
        if (!st.gdnState.empty()) specGdnSnap_.push_back(st.gdnState);
    }
}

void FrostMolModel::specRestoreGdn() {
    size_t i = 0;
    for (LayerState& st : states_[active_].kv) {
        if (!st.gdnState.empty()) {
            if (i < specGdnSnap_.size()) st.gdnState = specGdnSnap_[i++];
            else std::fill(st.gdnState.begin(), st.gdnState.end(), 0.f);
        }
    }
}

int FrostMolModel::rewindTo(int past) {
    // KV rows beyond `past` become stale but are never read before being
    // overwritten: full-context caches address slot = pos (rewritten on the
    // next forward of that position) and ring windows address pos % slots
    // (attention at any position q only reads t <= q-1, all written after the
    // rewind). GDN layers must be restored via specRestoreGdn() separately.
    ModelState& sess = states_[active_];
    if (past < 0) past = 0;
    if (past > sess.nPast) past = sess.nPast;
    sess.nPast = past;
    return past;
}

int FrostMolModel::forwardBatch(const std::vector<int>& tokens, int startPos, std::vector<float>& logitsFlat,
                                std::vector<int>* argmaxOut) {
    // Single-session convenience (P4 speculative protocol): every draft token
    // belongs to the active session at contiguous positions.
    const int k = (int)tokens.size();
    std::vector<int> idx((size_t)std::max(k, 0), active_);
    std::vector<int> pos((size_t)std::max(k, 0));
    for (int t = 0; t < k; t++) pos[(size_t)t] = startPos + t;
    return forwardBatchSessions(idx.data(), tokens.data(), pos.data(), k, logitsFlat, argmaxOut);
}

int FrostMolModel::allocSessions(int n) {
    // Grow the session array (P5). Existing sessions keep their state; new
    // ones start empty. The active index is clamped back into range when the
    // array shrinks.
    if (n < 1) n = 1;
    const size_t oldCount = states_.size();
    states_.resize((size_t)n);
    for (size_t i = oldCount; i < states_.size(); i++) allocLayerStateArray(states_[i].kv, false);
    if (active_ >= (int)states_.size()) active_ = 0;
    return (int)states_.size();
}

int FrostMolModel::selectSession(int idx) {
    if (idx < 0 || idx >= (int)states_.size()) return -1;
    active_ = idx;
    return 0;
}

int FrostMolModel::sessionPast(int idx) const {
    if (idx < 0 || idx >= (int)states_.size()) return -1;
    return states_[(size_t)idx].nPast;
}

int FrostMolModel::forwardBatchSessions(const int* sessionIdx, const int* tokenIds, const int* startPos, int nB,
                                        std::vector<float>& logitsFlat, std::vector<int>* argmaxOut) {
    // Batched verification forward (P4) generalized to independent sessions
    // (P5): identical math to looping forward() per token (same kernels, same
    // accumulation order), but every weight projection streams its weight
    // rows once for the whole batch. Because the attention/cache stage runs
    // per token against its own session storage and earlier tokens' rows are
    // already written when later tokens attend, the result is bit-identical
    // to nB sequential forward() calls on the same starting states.
    // MoE FFN and GDN mixer layers fall back to the per-token path inside the
    // batch loop; the residual order matches forwardBody exactly.
    const int k = nB;
    if (k <= 0) return 0;
    for (int t = 0; t < k; t++) {
        if (sessionIdx[t] < 0 || sessionIdx[t] >= (int)states_.size()) {
            throw std::runtime_error("sessionIdx 越界: " + std::to_string(sessionIdx[t]));
        }
        if (startPos[t] < 0 || startPos[t] >= cfg_.nCtx) {
            throw std::runtime_error("forwardBatchSessions 上下文超限: pos=" + std::to_string(startPos[t]) +
                                     " nCtx=" + std::to_string(cfg_.nCtx));
        }
    }
    const int d = cfg_.nEmbd;
    const int V = cfg_.nVocab;
    const size_t kk = (size_t)k;

    // Residual stream starts from the dequantized token embeddings.
    bX_.assign(kk * (size_t)d, 0.f);
    bH_.assign(kk * (size_t)d, 0.f);
    for (int t = 0; t < k; t++) {
        if (tokenIds[t] < 0 || tokenIds[t] >= V) {
            throw std::runtime_error("tokenId 越界: " + std::to_string(tokenIds[t]));
        }
        const size_t rowBytes = ggmlRowBytes(embdW_->type, d);
        ggmlDequantRow(embdW_->type, gf_.tensorData(*embdW_) + (size_t)tokenIds[t] * rowBytes,
                       bX_.data() + (size_t)t * (size_t)d, d);
    }

    for (int l = 0; l < cfg_.nLayer; l++) {
        Layer& lw = layers_[(size_t)l];
        if (lw.mixer == MixerKind::Gdn) {
            // GDN layers keep the per-token shell (recurrent state update is
            // inherently sequential); FFN runs per token as well.
            for (int t = 0; t < k; t++) {
                float* xt = bX_.data() + (size_t)t * (size_t)d;
                rmsnorm(h_.data(), xt, lw.attnNorm.data(), d);
                mixGdn(l, startPos[t], states_[sessionIdx[t]]);
                matvec(*lw.oW, attnOut_.data(), h_.data(), nullptr);
                for (int i = 0; i < d; i++) xt[i] += h_[(size_t)i];
                rmsnorm(h_.data(), xt, lw.ffnNorm.data(), d);
                (this->*lw.ffnFn)(l, h_.data(), ffnOut_.data());
                for (int i = 0; i < d; i++) xt[i] += ffnOut_[(size_t)i];
            }
            continue;
        }

        // Attention norm (batched): bH_ = attnNorm(bX_).
        for (int t = 0; t < k; t++) {
            rmsnorm(bH_.data() + (size_t)t * (size_t)d, bX_.data() + (size_t)t * (size_t)d, lw.attnNorm.data(), d);
        }
        const int qDim = cfg_.nHead * cfg_.headDim;
        if (lw.mixer == MixerKind::FullGqa) {
            const int kvDim = cfg_.nHeadKv * cfg_.headDim;
            bQ_.assign(kk * (size_t)qDim, 0.f);
            bK_.assign(kk * (size_t)kvDim, 0.f);
            bV_.assign(kk * (size_t)kvDim, 0.f);
            bAttn_.assign(kk * (size_t)qDim, 0.f);
            matvecBatchAt(*lw.qW, 0, qDim, bH_.data(), bQ_.data(), k, lw.qB.empty() ? nullptr : lw.qB.data());
            matvecBatchAt(*lw.kW, 0, kvDim, bH_.data(), bK_.data(), k, lw.kB.empty() ? nullptr : lw.kB.data());
            matvecBatchAt(*lw.vW, 0, kvDim, bH_.data(), bV_.data(), k, lw.vB.empty() ? nullptr : lw.vB.data());
            // Optional per-head QK-norm on the batched slices (same math as
            // projectFullGqa).
            if (!lw.qNorm.empty()) {
                for (int t = 0; t < k; t++) {
                    for (int h = 0; h < cfg_.nHead; h++) {
                        float* p = bQ_.data() + (size_t)t * (size_t)qDim + (size_t)h * (size_t)cfg_.headDim;
                        rmsnorm(p, p, lw.qNorm.data(), cfg_.headDim);
                    }
                }
            }
            if (!lw.kNorm.empty()) {
                for (int t = 0; t < k; t++) {
                    for (int h = 0; h < cfg_.nHeadKv; h++) {
                        float* p = bK_.data() + (size_t)t * (size_t)kvDim + (size_t)h * (size_t)cfg_.headDim;
                        rmsnorm(p, p, lw.kNorm.data(), cfg_.headDim);
                    }
                }
            }
            for (int t = 0; t < k; t++) {
                attendFullGqa(l, startPos[t], bQ_.data() + (size_t)t * (size_t)qDim,
                              bK_.data() + (size_t)t * (size_t)kvDim, bV_.data() + (size_t)t * (size_t)kvDim,
                              states_[sessionIdx[t]].kv.data());
                std::memcpy(bAttn_.data() + (size_t)t * (size_t)qDim, attnOut_.data(), (size_t)qDim * sizeof(float));
            }
            matvecBatch(*lw.oW, bAttn_.data(), bH_.data(), k);
        } else { // MixerKind::Mla
            const int qkNope = cfg_.headDim - cfg_.ropeDim;
            const int vhd = cfg_.vHeadDim > 0 ? cfg_.vHeadDim : cfg_.headDim;
            const int kvaRows = cfg_.kvLoraRank + cfg_.ropeDim;
            const int kvbRows = cfg_.nHead * (qkNope + vhd);
            const int attnDim = cfg_.nHead * vhd;
            if (cfg_.qLoraRank > 0) {
                bQLat_.assign(kk * (size_t)cfg_.qLoraRank, 0.f);
                matvecBatch(*lw.qAW, bH_.data(), bQLat_.data(), k);
                for (int t = 0; t < k; t++) {
                    float* p = bQLat_.data() + (size_t)t * (size_t)cfg_.qLoraRank;
                    rmsnorm(p, p, lw.qANorm.data(), cfg_.qLoraRank);
                }
                bQ_.assign(kk * (size_t)qDim, 0.f);
                matvecBatch(*lw.qBW, bQLat_.data(), bQ_.data(), k);
            } else {
                bQ_.assign(kk * (size_t)qDim, 0.f);
                matvecBatch(*lw.qW, bH_.data(), bQ_.data(), k);
            }
            bK_.assign(kk * (size_t)kvaRows, 0.f);
            matvecBatch(*lw.kvAW, bH_.data(), bK_.data(), k);
            for (int t = 0; t < k; t++) {
                float* p = bK_.data() + (size_t)t * (size_t)kvaRows;
                rmsnorm(p, p, lw.kvANorm.data(), cfg_.kvLoraRank);
            }
            bV_.assign(kk * (size_t)kvbRows, 0.f);
            // kv_b consumes only the c_kv prefix of the kv_a output row, so
            // the batched input stride is the full kvaRows (c_kv | k_pe).
            matvecBatchAt(*lw.kvBW, 0, kvbRows, bK_.data(), bV_.data(), k, nullptr, kvaRows);
            bAttn_.assign(kk * (size_t)attnDim, 0.f);
            for (int t = 0; t < k; t++) {
                attendMla(l, startPos[t], bQ_.data() + (size_t)t * (size_t)qDim,
                          bK_.data() + (size_t)t * (size_t)kvaRows, bV_.data() + (size_t)t * (size_t)kvbRows,
                          states_[sessionIdx[t]].kv.data());
                std::memcpy(bAttn_.data() + (size_t)t * (size_t)attnDim, attnOut_.data(),
                            (size_t)attnDim * sizeof(float));
            }
            matvecBatch(*lw.oW, bAttn_.data(), bH_.data(), k);
        }
        // oProj residual: x += o(attn) (matches the forwardBody shell).
        for (int t = 0; t < k; t++) {
            float* xt = bX_.data() + (size_t)t * (size_t)d;
            const float* ht = bH_.data() + (size_t)t * (size_t)d;
            for (int i = 0; i < d; i++) xt[i] += ht[i];
        }

        // FFN (batched dense; MoE per token) + residual.
        if (lw.ffn == FfnKind::Dense) {
            for (int t = 0; t < k; t++) {
                rmsnorm(bH_.data() + (size_t)t * (size_t)d, bX_.data() + (size_t)t * (size_t)d, lw.ffnNorm.data(),
                        d);
            }
            bF_.assign(kk * (size_t)d, 0.f);
            ffnDenseBatch(l, bH_.data(), bF_.data(), k);
            for (int t = 0; t < k; t++) {
                float* xt = bX_.data() + (size_t)t * (size_t)d;
                const float* ft = bF_.data() + (size_t)t * (size_t)d;
                for (int i = 0; i < d; i++) xt[i] += ft[i];
            }
        } else {
            for (int t = 0; t < k; t++) {
                float* xt = bX_.data() + (size_t)t * (size_t)d;
                rmsnorm(h_.data(), xt, lw.ffnNorm.data(), d);
                (this->*lw.ffnFn)(l, h_.data(), ffnOut_.data());
                for (int i = 0; i < d; i++) xt[i] += ffnOut_[(size_t)i];
            }
        }
    }

    // Final norm + batched lm_head for every draft position.
    for (int t = 0; t < k; t++) {
        rmsnorm(bH_.data() + (size_t)t * (size_t)d, bX_.data() + (size_t)t * (size_t)d, outputNorm_.data(), d);
    }
    logitsFlat.assign(kk * (size_t)V, 0.f);
    matvecBatch(outputW_ ? *outputW_ : *embdW_, bH_.data(), logitsFlat.data(), k);
    specLogits_ = logitsFlat;
    if (argmaxOut) {
        argmaxOut->assign((size_t)k, 0);
        for (int t = 0; t < k; t++) {
            const float* row = logitsFlat.data() + (size_t)t * (size_t)V;
            int best = 0;
            float bestVal = row[0];
            for (int i = 1; i < V; i++) {
                if (row[i] > bestVal) {
                    bestVal = row[i];
                    best = i;
                }
            }
            (*argmaxOut)[(size_t)t] = best;
        }
    }
    // Per-session position update: each stepped session advanced by exactly
    // one token (sessions absent from the batch keep their state untouched).
    for (int t = 0; t < k; t++) {
        states_[(size_t)sessionIdx[t]].nPast = startPos[t] + 1;
    }
    return k;
}

void FrostMolModel::prefetchEmbeddingRows(const int* ids, int nIds) const {
    // PLE-style prefetch of embedding rows (and untied lm_head rows) for the
    // upcoming draft tokens; purely an OS paging hint.
    if (!embdW_) return;
    const int d = cfg_.nEmbd;
    const size_t rowBytes = ggmlRowBytes(embdW_->type, d);
    for (int i = 0; i < nIds; i++) {
        const int id = ids[i];
        if (id < 0 || id >= cfg_.nVocab) continue;
        gf_.prefetchTensor(*embdW_, (size_t)id * rowBytes, rowBytes);
    }
    if (outputW_ && outputW_ != embdW_) {
        const size_t outRowBytes = ggmlRowBytes(outputW_->type, d);
        for (int i = 0; i < nIds; i++) {
            const int id = ids[i];
            if (id < 0 || id >= cfg_.nVocab) continue;
            gf_.prefetchTensor(*outputW_, (size_t)id * outRowBytes, outRowBytes);
        }
    }
}
