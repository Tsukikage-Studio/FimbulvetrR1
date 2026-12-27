// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tsukikage-Studio / JingYiZhang
// Created: 2026-12-27
//
// Fimbulvetr CLI: local GGUF inference (frostmol / fimbulvetr architectures).
// Usage text lives in usage().

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "kernels.h"
#include "model.h"
#include "quant.h"

#ifdef max
#undef max
#endif
#ifdef min
#undef min
#endif

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")
#endif

namespace {

#ifdef _WIN32
std::vector<std::string> g_args;

// Windows 下 main(argc, argv) 的 argv 会被 CRT 按 ANSI 代码页(GBK)转换，
// 中文入参必须从宽字符命令行自行转 UTF-8。
void initUtf8Args() {
    int argcW = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &argcW);
    if (!wargv) return;
    for (int i = 0; i < argcW; i++) {
        int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
        std::string s((size_t)(n > 0 ? n : 0), '\0');
        if (n > 1) {
            WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
            s.resize((size_t)(n - 1));
        }
        g_args.push_back(std::move(s));
    }
    LocalFree(wargv);
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
}
#endif

void usage() {
    printf(
        "Fimbulvetr（芬布尔之冬）—— 自研大模型本地推理引擎（GGUF / FrostMol）\n"
        "\n"
        "用法:\n"
        "  fimbulvetr -m <model.gguf> -p \"<prompt>\" [选项]\n"
        "  fimbulvetr -m <model.gguf> --chat       交互式多轮对话\n"
        "\n"
        "选项:\n"
        "  -m, --model <path>     GGUF 模型路径（必填）\n"
        "  -p, --prompt <text>    输入提示词\n"
        "  -i, --chat             交互式多轮对话（读 stdin，/exit 退出，/reset 清空）\n"
        "      --name <text>      交互对话中 AI 的显示名（默认 霜月）\n"
        "  -n, --max-tokens <N>   最多生成 token 数（默认 128）\n"
        "      --temp <F>         采样温度，0 为贪心（默认 0.7）\n"
        "      --top-k <N>        top-k 采样（默认 40）\n"
        "      --top-p <F>        top-p 采样（默认 0.9）\n"
        "      --threads <N>      CPU 线程数（默认硬件并发，上限 16）\n"
        "      --ctx <N>          上下文长度上限（默认 2048）\n"
        "      --seed <N>         随机种子（默认 42）\n"
        "      --raw              不加 ChatML 模板，直接续写\n"
        "      --system <text>    自定义 ChatML system 提示（默认不加 system 段）\n"
        "      --tokenize         只分词并打印 token 与往返校验\n"
        "      --ids <csv>        直接以逗号分隔的 token id 列表作为输入（跳过分词）\n"
        "      --dump-logits      打印最后一个输入位置的 logits（配合 --ids 做数值对拍）\n"
        "      --selftest         对比 SIMD 与标量内核数值（无需模型）\n"
        "  -h, --help             显示本帮助\n");
}

// 采样：temp<=0 为贪心；否则温度 + top-k + top-p + 轮盘赌
int sampleToken(const std::vector<float>& logits, float temp, int topK, float topP, std::mt19937_64& rng) {
    const int n = (int)logits.size();
    if (n == 0) return 0;
    if (temp <= 0.f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; i++) {
            if (logits[(size_t)i] > bv) {
                bv = logits[(size_t)i];
                best = i;
            }
        }
        return best;
    }
    std::vector<std::pair<float, int>> v((size_t)n);
    for (int i = 0; i < n; i++) v[(size_t)i] = {logits[(size_t)i] / temp, i};
    int k = (topK > 0 && topK < n) ? topK : n;
    if (k < n) {
        std::nth_element(v.begin(), v.begin() + k, v.end(),
                         [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });
        v.resize((size_t)k);
    }
    std::sort(v.begin(), v.end(),
              [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; });

    const float maxV = v[0].first;
    double sum = 0.0;
    for (const auto& p : v) sum += exp((double)(p.first - maxV));

    int cut = (int)v.size();
    if (topP > 0.f && topP < 1.f) {
        double cum = 0.0;
        for (int i = 0; i < (int)v.size(); i++) {
            cum += exp((double)(v[(size_t)i].first - maxV)) / sum;
            if (cum >= (double)topP) {
                cut = i + 1;
                break;
            }
        }
    }
    // 截断后重新归一化再采样
    double keepSum = 0.0;
    for (int i = 0; i < cut; i++) keepSum += exp((double)(v[(size_t)i].first - maxV)) / sum;
    double r = std::uniform_real_distribution<double>(0.0, keepSum)(rng);
    double acc = 0.0;
    for (int i = 0; i < cut; i++) {
        acc += exp((double)(v[(size_t)i].first - maxV)) / sum;
        if (r <= acc) return v[(size_t)i].second;
    }
    return v[0].second;
}

std::string escapeVisible(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            snprintf(buf, sizeof(buf), "\\x%02X", c);
            out += buf;
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

} // namespace

int kernelSelfTest() {
    std::mt19937 rng(20261223);
    std::uniform_real_distribution<float> uf(-1.f, 1.f);
    std::uniform_int_distribution<int> ui(-128, 127);
    const int n = 1024;
    std::vector<float> x((size_t)n);
    for (auto& v : x) v = uf(rng);
    double maxErr = 0.0;

    // F32 行点积与向量点积 / 加权累加
    std::vector<float> wf((size_t)n);
    for (auto& v : wf) v = uf(rng);
    float ref = ggmlDotRowScalar(0, reinterpret_cast<const uint8_t*>(wf.data()), x.data(), n);
    float got = kernels::dotF32(reinterpret_cast<const uint8_t*>(wf.data()), x.data(), n);
    maxErr = std::fmax(maxErr, (double)fabsf(ref - got));
    float vr = 0.f;
    for (int i = 0; i < n; i++) vr += wf[(size_t)i] * x[(size_t)i];
    maxErr = std::fmax(maxErr, (double)fabsf(vr - kernels::vecDotF32(wf.data(), x.data(), n)));
    std::vector<float> y0((size_t)n), y1((size_t)n);
    for (int i = 0; i < n; i++) y0[(size_t)i] = y1[(size_t)i] = uf(rng);
    for (int i = 0; i < n; i++) y0[(size_t)i] += 0.37f * wf[(size_t)i];
    kernels::vecScaleAdd(y1.data(), wf.data(), 0.37f, n);
    for (int i = 0; i < n; i++) maxErr = std::fmax(maxErr, (double)fabsf(y0[(size_t)i] - y1[(size_t)i]));

    // F16 行（构造合法偏小 fp16 位型）
    std::vector<uint16_t> wh((size_t)n);
    for (int i = 0; i < n; i++) {
        const uint16_t sign = (uint16_t)((rng() & 1u) << 15);
        const uint16_t exp = (uint16_t)((7 + (int)(rng() % 8u)) << 10);
        const uint16_t mant = (uint16_t)(rng() & 0x3FFu);
        wh[(size_t)i] = (uint16_t)(sign | exp | mant);
    }
    ref = ggmlDotRowScalar(1, reinterpret_cast<const uint8_t*>(wh.data()), x.data(), n);
    got = kernels::dotF16(reinterpret_cast<const uint8_t*>(wh.data()), x.data(), n);
    maxErr = std::fmax(maxErr, (double)fabsf(ref - got));

    // Q8_0 / Q4_0 块行
    const int nb = n / 32;
    const uint16_t dHalf = 0x2400; // 0.015625
    std::vector<uint8_t> wq((size_t)nb * 34);
    for (int b = 0; b < nb; b++) {
        std::memcpy(&wq[(size_t)b * 34], &dHalf, 2);
        for (int j = 0; j < 32; j++) wq[(size_t)b * 34 + 2 + j] = (uint8_t)(int8_t)ui(rng);
    }
    ref = ggmlDotRowScalar(8, wq.data(), x.data(), n);
    got = kernels::dotQ8_0(wq.data(), x.data(), n);
    maxErr = std::fmax(maxErr, (double)fabsf(ref - got));

    std::vector<uint8_t> w4((size_t)nb * 18);
    for (int b = 0; b < nb; b++) {
        std::memcpy(&w4[(size_t)b * 18], &dHalf, 2);
        for (int j = 0; j < 16; j++) w4[(size_t)b * 18 + 2 + j] = (uint8_t)(rng() & 0xFFu);
    }
    ref = ggmlDotRowScalar(2, w4.data(), x.data(), n);
    got = kernels::dotQ4_0(w4.data(), x.data(), n);
    maxErr = std::fmax(maxErr, (double)fabsf(ref - got));

    // Q4_K super-block: 256 values / 144 bytes (d=dmin=2^-8, random 6-bit scale/min bytes and 4-bit quants)
    const int nk = 256;
    std::vector<uint8_t> wk((size_t)nk / 256 * 144);
    const uint16_t dkHalf = 0x1C00; // 2^-8
    for (int b = 0; b < nk / 256; b++) {
        uint8_t* blk = wk.data() + (size_t)b * 144;
        std::memcpy(blk, &dkHalf, 2);
        std::memcpy(blk + 2, &dkHalf, 2);
        for (int j = 0; j < 12; j++) blk[4 + j] = (uint8_t)(rng() & 0xFFu);
        for (int j = 0; j < 128; j++) blk[16 + j] = (uint8_t)(rng() & 0xFFu);
    }
    std::vector<float> xk((size_t)nk);
    for (auto& v : xk) v = uf(rng);
    ref = ggmlDotRowScalar(12, wk.data(), xk.data(), nk);
    got = kernels::dotQ4_K(wk.data(), xk.data(), nk);
    maxErr = std::fmax(maxErr, (double)fabsf(ref - got));

    const bool pass = maxErr < 2e-3;
    printf("[selftest] simd=%s maxAbsDiff=%.3e %s\n", kernels::avx2Enabled() ? "avx2" : "scalar", maxErr,
           pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

int main(int argc, char** argv) {
    std::vector<std::string> args;
#ifdef _WIN32
    (void)argc;
    (void)argv;
    initUtf8Args();
    args = g_args;
#else
    args.assign(argv, argv + argc);
#endif
    std::string modelPath, prompt;
    int maxTokens = 128;
    int topK = 40;
    int threads = 0;
    int maxCtx = 2048;
    float temp = 0.7f;
    float topP = 0.9f;
    uint64_t seed = 42;
    bool rawMode = false;
    bool tokenizeMode = false;
    bool selfTestMode = false;
    bool dumpLogits = false;
    std::string idsCsv;
    bool idsMode = false;
    std::string systemOverride;
    bool systemOverrideSet = false;
    bool chatMode = false;
    std::string chatName = "霜月";

    for (int i = 1; i < (int)args.size(); i++) {
        std::string a = args[(size_t)i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= (int)args.size()) {
                fprintf(stderr, "参数 %s 缺少取值\n", name);
                exit(1);
            }
            return args[(size_t)++i];
        };
        if (a == "-m" || a == "--model") modelPath = need("--model");
        else if (a == "-p" || a == "--prompt") prompt = need("--prompt");
        else if (a == "-n" || a == "--max-tokens") maxTokens = atoi(need("--max-tokens").c_str());
        else if (a == "--temp") temp = (float)atof(need("--temp").c_str());
        else if (a == "--top-k") topK = atoi(need("--top-k").c_str());
        else if (a == "--top-p") topP = (float)atof(need("--top-p").c_str());
        else if (a == "--threads") threads = atoi(need("--threads").c_str());
        else if (a == "--ctx") maxCtx = atoi(need("--ctx").c_str());
        else if (a == "--seed") seed = (uint64_t)strtoull(need("--seed").c_str(), nullptr, 10);
        else if (a == "--raw") rawMode = true;
        else if (a == "-i" || a == "--chat") chatMode = true;
        else if (a == "--name") chatName = need("--name");
        else if (a == "--system") { systemOverride = need("--system"); systemOverrideSet = true; }
        else if (a == "--tokenize") tokenizeMode = true;
        else if (a == "--ids") { idsCsv = need("--ids"); idsMode = true; }
        else if (a == "--dump-logits") dumpLogits = true;
        else if (a == "--selftest") selfTestMode = true;
        else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (!a.empty() && a[0] != '-') {
            prompt = a; // 位置参数当 prompt
        } else {
            fprintf(stderr, "未知参数: %s\n", a.c_str());
            usage();
            return 1;
        }
    }
    if (selfTestMode) return kernelSelfTest();
    if (modelPath.empty() || (prompt.empty() && !tokenizeMode && !chatMode && !idsMode)) {
        usage();
        return 1;
    }

    try {
        FrostMolModel model;
        auto t0 = std::chrono::steady_clock::now();
        model.load(modelPath, threads, maxCtx);
        auto t1 = std::chrono::steady_clock::now();
        const ModelConfig& cfg = model.cfg();
        fprintf(stderr,
                "[load] %.2fs threads=%d simd=%s via=%s arch=%s vocab=%d nLayer=%d nEmbd=%d nHead=%d/%d nHeadDim=%d nFfn=%d expert=%d/%d ctx=%d tied=%d kvFp16=%d kvWin=%d\n",
                std::chrono::duration<double>(t1 - t0).count(), model.threadCount(),
                kernels::avx2Enabled() ? "avx2" : "scalar", model.weightsMapped() ? "mmap" : "read",
                cfg.arch == ModelArch::FrostMol ? "frostmol" : "fimbulvetr", cfg.nVocab, cfg.nLayer, cfg.nEmbd,
                cfg.nHead, cfg.nHeadKv, cfg.headDim, cfg.nFfn, cfg.nExpertUsed, cfg.nExpert, cfg.nCtx,
                cfg.tieWordEmbeddings ? 1 : 0, cfg.kvFp16 ? 1 : 0, cfg.kvWindow);

        if (idsMode) {
            std::vector<int> ids;
            std::string cur;
            for (char c : idsCsv) {
                if (c == ',') {
                    if (!cur.empty()) {
                        ids.push_back(atoi(cur.c_str()));
                        cur.clear();
                    }
                } else if (c != ' ' && c != '\t') {
                    cur.push_back(c);
                }
            }
            if (!cur.empty()) ids.push_back(atoi(cur.c_str()));
            if (ids.empty()) {
                fprintf(stderr, "--ids 为空\n");
                return 1;
            }
            model.reset();
            model.prefill(ids, 0);
            if (dumpLogits) {
                const std::vector<float>& lg = model.logits();
                printf("logits");
                for (float v : lg) printf(" %.9g", (double)v);
                printf("\n");
            }
            return 0;
        }

        const Tokenizer& tok = model.tok();

        if (tokenizeMode) {
            std::vector<int> ids = tok.encode(prompt);
            printf("tokens: %zu\n", ids.size());
            for (int id : ids) {
                std::string piece = tok.decode({id}, false);
                std::string raw = tok.rawToken(id);
                std::string hex;
                for (unsigned char c : raw) {
                    char b[4];
                    snprintf(b, sizeof(b), "%02X ", c);
                    hex += b;
                }
                printf("  %6d  [%s]  rawHex=%s%s\n", id, escapeVisible(piece).c_str(), hex.c_str(),
                       tok.isSpecialId(id) ? "  (special)" : "");
            }
            std::string back = tok.decode(ids, false);
            printf("roundtrip: %s\n", back == prompt ? "OK" : "MISMATCH");
            return back == prompt ? 0 : 2;
        }

        if (chatMode) {
            struct ChatTurn {
                std::string user;
                std::string assistant;
                std::vector<int> answerIds; // generated token ids of this turn
            };
            std::vector<ChatTurn> hist;
            // Incremental token context: the KV cache holds exactly these ids
            // (minus the not-yet-forwarded <|im_end|> turn closer). History
            // is NEVER re-encoded from strings: re-tokenizing the decoded
            // answer can yield different ids, which would break the prefix
            // match and silently downgrade every turn to a full re-prefill.
            std::vector<int> cachedIds;
            bool cacheValid = false;
            std::mt19937_64 chatRng(seed);
            const int stopId = tok.imEndId;
            // Turn framing pieces, encoded once and reused every turn.
            std::vector<int> systemIds = systemOverrideSet
                ? tok.encode("<|im_start|>system\n" + systemOverride + "<|im_end|>\n")
                : std::vector<int>();
            std::vector<int> closeIds = tok.encode("<|im_end|>\n");
            printf("%s · Fimbulvetr 本地对话（模型: %s）\n命令: /exit 退出  /reset 清空会话  /help 帮助\n",
                   chatName.c_str(), modelPath.c_str());
            for (;;) {
                printf("\n你> ");
                fflush(stdout);
                std::string line;
                if (!std::getline(std::cin, line)) {
                    printf("\n");
                    break;
                }
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t'))
                    line.pop_back();
                if (line.empty()) continue;
                if (line == "/exit" || line == "/quit") break;
                if (line == "/reset") {
                    hist.clear();
                    cachedIds.clear();
                    model.reset();
                    cacheValid = false;
                    printf("(会话已清空)\n");
                    continue;
                }
                if (line == "/help") {
                    printf("命令: /exit 退出, /reset 清空会话, /help 帮助\n");
                    continue;
                }

                // New user turn framing (everything after the cached prefix).
                std::vector<int> userSpan =
                    tok.encode("<|im_start|>user\n" + line + "<|im_end|>\n<|im_start|>assistant\n");

                // Token length of one stored turn: framing + answer + closer.
                auto spanLen = [&](size_t k) -> size_t {
                    size_t t = tok.encode("<|im_start|>user\n" + hist[k].user +
                                          "<|im_end|>\n<|im_start|>assistant\n").size();
                    return t + hist[k].answerIds.size() + closeIds.size();
                };
                // Full context length if the oldest `base` turns were dropped.
                auto totalLen = [&](size_t b) -> size_t {
                    size_t t = systemIds.size();
                    for (size_t k = b; k < hist.size(); k++) t += spanLen(k);
                    return t + userSpan.size();
                };
                // 超出上下文时从最早的轮次开始丢弃
                size_t base = 0;
                while (base < hist.size() && (int)totalLen(base) + maxTokens > cfg.nCtx) base++;
                if ((int)totalLen(base) + maxTokens > cfg.nCtx) {
                    printf("输入过长（约 %zu tokens >= ctx %d），请缩短输入或增大 --ctx\n", totalLen(base), cfg.nCtx);
                    continue;
                }
                if (base > 0) printf("(丢弃最早 %zu 轮对话)\n", base);

                // FIMBULVETR_NO_PREFIX_KV=1 disables the append path for A/B
                // testing, mirroring the FROSTAI_NO_AVX2 pattern. Checked at
                // construction time so the rebuild path actually builds the
                // full context instead of appending onto an unusable cache.
                bool noPrefixKv = std::getenv("FIMBULVETR_NO_PREFIX_KV") != nullptr;
                std::vector<int> delta; // append path: tokens after the cache
                std::vector<int> full;  // rebuild path: the whole context
                if (cacheValid && base == 0 && !noPrefixKv) {
                    delta = closeIds; // close the previous assistant turn
                    delta.insert(delta.end(), userSpan.begin(), userSpan.end());
                } else {
                    full = systemIds;
                    for (size_t k = base; k < hist.size(); k++) {
                        std::vector<int> span = tok.encode("<|im_start|>user\n" + hist[k].user +
                                                           "<|im_end|>\n<|im_start|>assistant\n");
                        span.insert(span.end(), hist[k].answerIds.begin(), hist[k].answerIds.end());
                        span.insert(span.end(), closeIds.begin(), closeIds.end());
                        full.insert(full.end(), span.begin(), span.end());
                    }
                    full.insert(full.end(), userSpan.begin(), userSpan.end());
                }
                bool cacheReuse = !delta.empty();
                auto tg0 = std::chrono::steady_clock::now();
                size_t prefillCount;
                int pos;
                if (cacheReuse) {
                    pos = model.prefill(delta, (int)cachedIds.size());
                    cachedIds.insert(cachedIds.end(), delta.begin(), delta.end());
                    prefillCount = delta.size();
                } else {
                    model.reset();
                    pos = model.prefill(full, 0);
                    cachedIds = full;
                    prefillCount = full.size();
                }
                cacheValid = true;
                const std::vector<float>* logits = &model.logits();
                auto tgPre = std::chrono::steady_clock::now();
                printf("%s> ", chatName.c_str());
                fflush(stdout);
                std::string answer;
                std::vector<int> answerIds;
                int gen = 0;
                for (int n = 0; n < maxTokens && pos < cfg.nCtx; n++) {
                    int nextId = sampleToken(*logits, temp, topK, topP, chatRng);
                    if (nextId == stopId || nextId == tok.eotId) break;
                    if (!tok.isSpecialId(nextId)) {
                        std::string piece = tok.decode({nextId}, true);
                        fwrite(piece.data(), 1, piece.size(), stdout);
                        fflush(stdout);
                        answer += piece;
                    }
                    gen++;
                    logits = &model.forward(nextId, pos);
                    pos++;
                    // keep cache bookkeeping in sync with what was forwarded
                    cachedIds.push_back(nextId);
                    answerIds.push_back(nextId);
                }
                printf("\n");
                auto tg1 = std::chrono::steady_clock::now();
                double preSec = std::chrono::duration<double>(tgPre - tg0).count();
                double decSec = std::chrono::duration<double>(tg1 - tgPre).count();
                fprintf(stderr, "[gen] prompt=%zu prefill=%.2fs (%s) gen=%d decode=%.2fs %.2f tok/s\n",
                        prefillCount, preSec,
                        cacheReuse ? ("prefix append " + std::to_string(delta.size()) +
                                      ", cached " + std::to_string(cachedIds.size())).c_str()
                                   : ("full " + std::to_string(prefillCount)).c_str(),
                        gen, decSec, decSec > 0 ? (double)gen / decSec : 0.0);
                hist.push_back(ChatTurn{line, answer, answerIds});
            }
            return 0;
        }

        // 组装输入：默认 ChatML 模板（与自研模型 SFT 一致）
        std::string full = prompt;
        if (!rawMode && tok.imStartId >= 0 && tok.imEndId >= 0) {
            full.clear();
            if (systemOverrideSet) {
                full += "<|im_start|>system\n" + systemOverride + "<|im_end|>\n";
            }
            full += "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        }
        std::vector<int> ids = tok.encode(full);
        if (ids.empty()) {
            fprintf(stderr, "分词结果为空\n");
            return 1;
        }
        if ((int)ids.size() >= cfg.nCtx) {
            fprintf(stderr, "输入过长: %zu tokens >= ctx %d，请增大 --ctx\n", ids.size(), cfg.nCtx);
            return 1;
        }

        model.reset();
        auto tg0 = std::chrono::steady_clock::now();
        // Batch prefill: transformer body for every prompt token, lm_head
        // projected once at the end (see FrostMolModel::prefill).
        int pos = model.prefill(ids, 0);
        const std::vector<float>* logits = &model.logits();
        auto tgPre = std::chrono::steady_clock::now();
        if (fprintf(stderr, "[prompt] %zu tokens encoded\n", ids.size()) < 0) return 1;

        std::mt19937_64 rng(seed);
        const int stopEnd = (!rawMode) ? tok.imEndId : -1;
        int gen = 0;
        for (int n = 0; n < maxTokens && pos < cfg.nCtx; n++) {
            int nextId = sampleToken(*logits, temp, topK, topP, rng);
            if (nextId == stopEnd || nextId == tok.eotId) break;
            if (!tok.isSpecialId(nextId)) {
                std::string piece = tok.decode({nextId}, true);
                fwrite(piece.data(), 1, piece.size(), stdout);
                fflush(stdout);
            }
            gen++;
            logits = &model.forward(nextId, pos);
            pos++;
        }
        printf("\n");
        auto tg1 = std::chrono::steady_clock::now();
        double preSec = std::chrono::duration<double>(tgPre - tg0).count();
        double decSec = std::chrono::duration<double>(tg1 - tgPre).count();
        double sec = std::chrono::duration<double>(tg1 - tg0).count();
        fprintf(stderr, "[gen] prompt=%zu prefill=%.2fs gen=%d decode=%.2fs %.2f tok/s total=%.2fs\n",
                ids.size(), preSec, gen, decSec, decSec > 0 ? (double)gen / decSec : 0.0, sec);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "错误: %s\n", e.what());
        return 1;
    }
}
