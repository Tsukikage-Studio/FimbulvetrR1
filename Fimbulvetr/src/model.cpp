#include "model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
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
    if (arch != "frostmol") {
        throw std::runtime_error("不支持的 GGUF 架构: " + arch + "（需要 frostmol）");
    }
    const bool requireQkNorm = gf_.getU32(arch + ".attention.qk_norm", 0) != 0;

    tok_.init(gf_);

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

    if (cfg_.nLayer <= 0 || cfg_.nEmbd <= 0 || cfg_.nHead <= 0 || cfg_.nFfn <= 0 || cfg_.headDim <= 0) {
        throw std::runtime_error("GGUF 缺少 FrostMol 模型的必要结构参数");
    }
    cfg_.nCtx = maxCtx > 0 ? std::min(maxCtx, modelCtx) : modelCtx;

    embdW_ = &gf_.tensor("token_embd.weight");
    outputW_ = gf_.hasTensor("output.weight") ? &gf_.tensor("output.weight") : nullptr;
    cfg_.tieWordEmbeddings = (outputW_ == nullptr);
    // 词表大小取 embedding 行数更稳妥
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
        // 可选：每头 Q/K RMSNorm（QK-Norm）——检测到张量即加载；
        // GGUF 写了 frostmol.attention.qk_norm=1 时要求每层都具备，缺了直接报错。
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
        // 校验各权重矩阵维度：dims[0]=输入维，dims[1]=输出行数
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

    const int kvDim = cfg_.nHeadKv * cfg_.headDim;
    kCache_.assign((size_t)cfg_.nLayer, std::vector<float>((size_t)cfg_.nCtx * kvDim, 0.f));
    vCache_.assign((size_t)cfg_.nLayer, std::vector<float>((size_t)cfg_.nCtx * kvDim, 0.f));

    // RoPE 逆频率表
    const int half = cfg_.headDim / 2;
    ropeInvFreq_.assign((size_t)half, 0.f);
    for (int i = 0; i < half; i++) {
        ropeInvFreq_[(size_t)i] = 1.0f / powf(cfg_.ropeTheta, (float)(2 * i) / (float)cfg_.headDim);
    }
    // 预计算整个上下文的 RoPE cos/sin 表，前向里不再逐头重复算三角函数
    ropeCos_.assign((size_t)cfg_.nCtx * half, 1.f);
    ropeSin_.assign((size_t)cfg_.nCtx * half, 0.f);
    for (int pos = 0; pos < cfg_.nCtx; pos++) {
        for (int i = 0; i < half; i++) {
            const float theta = (float)pos * ropeInvFreq_[(size_t)i];
            ropeCos_[(size_t)pos * half + i] = cosf(theta);
            ropeSin_[(size_t)pos * half + i] = sinf(theta);
        }
    }

    // 工作缓冲
    x_.assign((size_t)cfg_.nEmbd, 0.f);
    h_.assign((size_t)cfg_.nEmbd, 0.f);
    q_.assign((size_t)(cfg_.nHead * cfg_.headDim), 0.f);
    k_.assign((size_t)kvDim, 0.f);
    v_.assign((size_t)kvDim, 0.f);
    attnOut_.assign((size_t)(cfg_.nHead * cfg_.headDim), 0.f);
    gate_.assign((size_t)cfg_.nFfn, 0.f);
    up_.assign((size_t)cfg_.nFfn, 0.f);
    logits_.assign((size_t)cfg_.nVocab, 0.f);

    if (nThreads <= 0) {
        unsigned hc = std::thread::hardware_concurrency();
        nThreads = hc == 0 ? 4 : (int)hc;
        if (nThreads > 16) nThreads = 16;
    }
    pool_ = std::make_unique<ThreadPool>(nThreads);
}

void FrostMolModel::reset() {
    for (auto& c : kCache_) std::fill(c.begin(), c.end(), 0.f);
    for (auto& c : vCache_) std::fill(c.begin(), c.end(), 0.f);
    nPast_ = 0;
}

void FrostMolModel::matvec(const GgufTensor& w, const float* x, float* y, const float* bias) {
    const int cols = (int)w.dims[0];
    const int rows = (w.nDims >= 2) ? (int)w.dims[1] : 1;
    const uint8_t* base = gf_.tensorData(w);
    const size_t rowBytes = ggmlRowBytes(w.type, cols);
    const uint32_t type = w.type;
    pool_->parallelFor(rows, [&](int b, int e) {
        for (int r = b; r < e; r++) {
            float val = ggmlDotRow(type, base + (size_t)r * rowBytes, x, cols);
            if (bias) val += bias[r];
            y[r] = val;
        }
    });
}

void FrostMolModel::rmsnorm(float* out, const float* x, const float* w, int n) const {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float scale = 1.0f / sqrtf((float)(ss / n) + cfg_.rmsEps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

void FrostMolModel::applyRope(float* vec, int nHeads, int pos) const {
    const int hd = cfg_.headDim;
    const int half = hd / 2;
    const float* cs = ropeCos_.data() + (size_t)pos * half;
    const float* sn = ropeSin_.data() + (size_t)pos * half;
    for (int h = 0; h < nHeads; h++) {
        float* p = vec + h * hd;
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

void FrostMolModel::attention(int layer, int pos) {
    const int nHead = cfg_.nHead;
    const int nHeadKv = cfg_.nHeadKv;
    const int hd = cfg_.headDim;
    const int kvDim = nHeadKv * hd;
    const int nRep = nHead / nHeadKv;
    const float scale = 1.0f / sqrtf((float)hd);
    const float* kc = kCache_[(size_t)layer].data();
    const float* vc = vCache_[(size_t)layer].data();

    // Parallelize over query heads: each head's QK^T / softmax / weighted-sum
    // pass is fully independent, so the whole attention block scales with the
    // thread pool instead of running single-threaded. Attention cost grows
    // with sequence position, so this matters more as context fills up.
    pool_->parallelFor(nHead, [&](int b, int e) {
        // Per-worker scratch for scores: the shared scores_ buffer would race
        // across threads. thread_local keeps the buffer alive between calls
        // so we avoid a heap allocation per head/layer/token.
        thread_local std::vector<float> localScores;
        if ((int)localScores.size() < pos + 1) localScores.resize((size_t)(pos + 1));
        for (int h = b; h < e; h++) {
            const int kvh = h / nRep;
            const float* qp = q_.data() + h * hd;
            float maxS = -1e30f;
            for (int t = 0; t <= pos; t++) {
                const float* kp = kc + (size_t)t * kvDim + kvh * hd;
                float s = kernels::vecDotF32(qp, kp, hd) * scale;
                localScores[(size_t)t] = s;
                if (s > maxS) maxS = s;
            }
            float sum = 0.f;
            for (int t = 0; t <= pos; t++) {
                float w = expf(localScores[(size_t)t] - maxS);
                localScores[(size_t)t] = w;
                sum += w;
            }
            const float inv = 1.0f / sum;
            float* op = attnOut_.data() + h * hd;
            std::memset(op, 0, (size_t)hd * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                const float w = localScores[(size_t)t] * inv;
                const float* vp = vc + (size_t)t * kvDim + kvh * hd;
                kernels::vecScaleAdd(op, vp, w, hd);
            }
        }
    });
}

void FrostMolModel::forwardBody(int tokenId, int pos) {
    if (pos < 0 || pos >= cfg_.nCtx) {
        throw std::runtime_error("上下文超限：pos=" + std::to_string(pos) + " nCtx=" + std::to_string(cfg_.nCtx));
    }
    if (tokenId < 0 || tokenId >= cfg_.nVocab) {
        throw std::runtime_error("tokenId 越界: " + std::to_string(tokenId));
    }
    const int nEmbd = cfg_.nEmbd;
    const int kvDim = cfg_.nHeadKv * cfg_.headDim;

    // 词嵌入：取 token_embd 对应行反量化
    {
        const size_t rowBytes = ggmlRowBytes(embdW_->type, nEmbd);
        const uint8_t* row = gf_.tensorData(*embdW_) + (size_t)tokenId * rowBytes;
        ggmlDequantRow(embdW_->type, row, x_.data(), nEmbd);
    }

    for (int l = 0; l < cfg_.nLayer; l++) {
        Layer& lw = layers_[(size_t)l];

        rmsnorm(h_.data(), x_.data(), lw.attnNorm.data(), nEmbd);
        matvec(*lw.qW, h_.data(), q_.data(), lw.qB.empty() ? nullptr : lw.qB.data());
        matvec(*lw.kW, h_.data(), k_.data(), lw.kB.empty() ? nullptr : lw.kB.data());
        matvec(*lw.vW, h_.data(), v_.data(), lw.vB.empty() ? nullptr : lw.vB.data());

        // 可选 QK-Norm：Q/K 先按头做 RMSNorm，再施加 RoPE
        if (!lw.qNorm.empty()) {
            for (int h = 0; h < cfg_.nHead; h++) {
                float* p = q_.data() + (size_t)h * cfg_.headDim;
                rmsnorm(p, p, lw.qNorm.data(), cfg_.headDim);
            }
        }
        if (!lw.kNorm.empty()) {
            for (int h = 0; h < cfg_.nHeadKv; h++) {
                float* p = k_.data() + (size_t)h * cfg_.headDim;
                rmsnorm(p, p, lw.kNorm.data(), cfg_.headDim);
            }
        }

        applyRope(q_.data(), cfg_.nHead, pos);
        applyRope(k_.data(), cfg_.nHeadKv, pos);

        std::memcpy(&kCache_[(size_t)l][(size_t)pos * kvDim], k_.data(), (size_t)kvDim * sizeof(float));
        std::memcpy(&vCache_[(size_t)l][(size_t)pos * kvDim], v_.data(), (size_t)kvDim * sizeof(float));

        attention(l, pos);

        matvec(*lw.oW, attnOut_.data(), h_.data(), nullptr);
        for (int i = 0; i < nEmbd; i++) x_[(size_t)i] += h_[(size_t)i];

        rmsnorm(h_.data(), x_.data(), lw.ffnNorm.data(), nEmbd);
        matvec(*lw.gateW, h_.data(), gate_.data(), nullptr);
        matvec(*lw.upW, h_.data(), up_.data(), nullptr);
        for (int i = 0; i < cfg_.nFfn; i++) gate_[(size_t)i] = silu(gate_[(size_t)i]) * up_[(size_t)i];
        matvec(*lw.downW, gate_.data(), h_.data(), nullptr);
        for (int i = 0; i < nEmbd; i++) x_[(size_t)i] += h_[(size_t)i];
    }

    rmsnorm(h_.data(), x_.data(), outputNorm_.data(), nEmbd);
    nPast_++;
}

const std::vector<float>& FrostMolModel::forward(int tokenId, int pos) {
    // Full forward: transformer body + lm_head projection.
    forwardBody(tokenId, pos);
    if (outputW_) {
        matvec(*outputW_, h_.data(), logits_.data(), nullptr);
    } else {
        matvec(*embdW_, h_.data(), logits_.data(), nullptr);
    }
    return logits_;
}

int FrostMolModel::prefill(const std::vector<int>& tokens, int startPos) {
    // Batch prefill of a prompt: every token runs the transformer body (so
    // the KV cache is filled), but lm_head is only projected for the LAST
    // token - prompt positions never need vocab logits. The lm_head is
    // roughly 22% of the 114M parameter count, so skipping it for n-1
    // prompt tokens removes that share from prefill cost entirely.
    if (tokens.empty()) return startPos;
    if (startPos < 0 || startPos + (int)tokens.size() > cfg_.nCtx) {
        throw std::runtime_error("prefill 超限: pos " + std::to_string(startPos) + " + " +
                                 std::to_string(tokens.size()) + " > nCtx=" + std::to_string(cfg_.nCtx));
    }
    for (size_t i = 0; i + 1 < tokens.size(); i++) {
        forwardBody(tokens[i], startPos + (int)i);
    }
    // Last prompt token produces the logits used to sample the first
    // generated token.
    forward(tokens.back(), startPos + (int)tokens.size() - 1);
    return startPos + (int)tokens.size();
}
