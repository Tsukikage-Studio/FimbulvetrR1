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

    // 输入一个 token（pos 从 0 递增），返回该位置 logits（长度 vocab）
    const std::vector<float>& forward(int tokenId, int pos);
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

    std::vector<float> x_, h_, q_, k_, v_, attnOut_, gate_, up_, scores_, logits_;
};
