#pragma once
// FrostMol 架构前向推理引擎（CPU，FP32 激活 + 量化权重点积，GQA + RoPE + SwiGLU + KV cache）

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "parallel.h"
#include "tokenizer.h"

struct ModelConfig {
    int nVocab = 0;
    int nEmbd = 0;
    int nLayer = 0;
    int nHead = 0;
    int nHeadKv = 0;
    int nFfn = 0;
    int nCtx = 0;
    int headDim = 0;
    float rmsEps = 1e-6f;
    float ropeTheta = 1000000.f;
    bool tieWordEmbeddings = true;
};

class FrostMolModel {
public:
    void load(const std::string& ggufPath, int nThreads = 0, int maxCtx = 2048);

    const ModelConfig& cfg() const { return cfg_; }
    const Tokenizer& tok() const { return tok_; }
    int vocabSize() const { return cfg_.nVocab; }
    int threadCount() const { return pool_ ? pool_->threadCount() : 1; }
    // Whether the GGUF weight payload is served from an mmap view (see GgufFile).
    bool weightsMapped() const { return gf_.isMapped(); }

    // 输入一个 token（pos 从 0 递增），返回该位置 logits（长度 vocab）
    const std::vector<float>& forward(int tokenId, int pos);
    // 批量 prefill：对 tokens 逐个做 transformer body，但只在最后一个 token
    // 上计算 lm_head logits（prompt 期间不需要逐 token 词表投影，114M 下约省
    // 20%+ prefill 计算量）。返回处理后的缓存位置（startPos + tokens.size()），
    // 首个采样用的 logits 通过 logits() 取。
    int prefill(const std::vector<int>& tokens, int startPos);
    // 当前 KV cache 已缓存的 token 数（prefix KV 复用的判断依据）
    int nPast() const { return nPast_; }
    // 最近一次 forward/prefill 产生的 logits（在下次前向前有效）
    const std::vector<float>& logits() const { return logits_; }
    // 清空 KV cache，开始新会话
    void reset();

private:
    struct Layer {
        std::vector<float> attnNorm;
        std::vector<float> ffnNorm;
        std::vector<float> qB, kB, vB;
        std::vector<float> qNorm, kNorm; // 可选 per-head Q/K RMSNorm（QK-Norm；未导出时为空）
        const GgufTensor* qW = nullptr;
        const GgufTensor* kW = nullptr;
        const GgufTensor* vW = nullptr;
        const GgufTensor* oW = nullptr;
        const GgufTensor* gateW = nullptr;
        const GgufTensor* upW = nullptr;
        const GgufTensor* downW = nullptr;
    };

    void matvec(const GgufTensor& w, const float* x, float* y, const float* bias);
    void rmsnorm(float* out, const float* x, const float* w, int n) const;
    void applyRope(float* v, int nHeads, int pos) const;
    void attention(int layer, int pos);
    // transformer body：embedding -> blocks -> final norm（不含 lm_head）
    void forwardBody(int tokenId, int pos);
    std::vector<float> loadFloats(const GgufTensor& t) const;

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

    std::vector<std::vector<float>> kCache_;
    std::vector<std::vector<float>> vCache_;
    int nPast_ = 0; // 已写入 KV cache 的 token 数

    std::vector<float> x_, h_, q_, k_, v_, attnOut_, gate_, up_, logits_;
};
