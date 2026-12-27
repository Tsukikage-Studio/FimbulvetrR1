#include "tokenizer.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {

void utf8Encode(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

// 返回读入字节数；非法 UTF-8 按单字节兜底
size_t utf8Decode(const std::string& s, size_t i, uint32_t& cp) {
    unsigned char c = (unsigned char)s[i];
    if (c < 0x80) {
        cp = c;
        return 1;
    }
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
        cp = ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
        cp = ((uint32_t)(c & 0x0F) << 12) | (((unsigned char)s[i + 1] & 0x3F) << 6) |
             ((unsigned char)s[i + 2] & 0x3F);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
        cp = ((uint32_t)(c & 0x07) << 18) | (((unsigned char)s[i + 1] & 0x3F) << 12) |
             (((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
        return 4;
    }
    cp = c;
    return 1;
}

inline bool isLetterCp(uint32_t c) {
    // 预分词规则里的 \p{L}（Unicode 字母），按常用区块近似：
    // CJK/假名/谚文/拉丁/希腊/西里尔/希伯来/阿拉伯等算字母；CJK 标点、全角符号、emoji 不算
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return true;
    if (c < 0x80) return false;
    if (c == 0xAA || c == 0xB5 || c == 0xBA) return true;
    if (c >= 0x00C0 && c <= 0x00D6) return true;
    if (c >= 0x00D8 && c <= 0x00F6) return true;
    if (c >= 0x00F8 && c <= 0x02AF) return true; // 拉丁扩展
    if (c >= 0x0370 && c <= 0x03FF) return true; // 希腊
    if (c >= 0x0400 && c <= 0x052F) return true; // 西里尔
    if (c >= 0x0590 && c <= 0x05FF) return true; // 希伯来
    if (c >= 0x0600 && c <= 0x06FF) return true; // 阿拉伯
    if (c >= 0x0900 && c <= 0x097F) return true; // 天城文
    if (c >= 0x0E00 && c <= 0x0E7F) return true; // 泰文
    if (c >= 0x1100 && c <= 0x11FF) return true; // 谚文字母
    if (c >= 0x3040 && c <= 0x309F) return true; // 平假名
    if (c >= 0x30A0 && c <= 0x30FF) return true; // 片假名
    if (c >= 0x3100 && c <= 0x312F) return true; // 注音
    if (c >= 0x3130 && c <= 0x318F) return true; // 谚文兼容
    if (c >= 0x3400 && c <= 0x4DBF) return true; // CJK 扩展 A
    if (c >= 0x4E00 && c <= 0x9FFF) return true; // CJK 基本区
    if (c >= 0xAC00 && c <= 0xD7AF) return true; // 谚文音节
    if (c >= 0xF900 && c <= 0xFAFF) return true; // CJK 兼容表意
    if (c >= 0xFF21 && c <= 0xFF3A) return true; // 全角大写字母
    if (c >= 0xFF41 && c <= 0xFF5A) return true; // 全角小写字母
    if (c >= 0x20000 && c <= 0x2FA1F) return true; // CJK 扩展 B+
    return false;
}
inline bool isDigitCp(uint32_t c) {
    return (c >= '0' && c <= '9') || (c >= 0xFF10 && c <= 0xFF19); // \p{N} 近似
}
inline bool isNlCp(uint32_t c) { return c == '\n' || c == '\r'; }
inline bool isSpaceCp(uint32_t c) {
    // 对齐 \s（Unicode 空白）
    if (c == ' ' || c == '\t' || c == '\v' || c == '\f' || c == '\n' || c == '\r') return true;
    if (c == 0x0085 || c == 0x00A0 || c == 0x1680) return true;
    if (c >= 0x2000 && c <= 0x200A) return true;
    if (c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000) return true;
    return false;
}

// GPT-2 字节级映射：可见字节直映，其余字节映射到 256+n 的码点
void buildByteMap(std::vector<uint32_t>& b2u, std::unordered_map<int, int>& u2b) {
    b2u.assign(256, 0);
    int n = 0;
    for (int b = 0; b < 256; b++) {
        bool visible = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if (visible) {
            b2u[b] = (uint32_t)b;
        } else {
            b2u[b] = (uint32_t)(256 + n);
            n++;
        }
    }
    u2b.clear();
    for (int b = 0; b < 256; b++) u2b[(int)b2u[b]] = b;
}

} // namespace

void Tokenizer::init(const GgufFile& gf) {
    tokens_ = gf.getStrArray("tokenizer.ggml.tokens");
    chatTemplate_ = gf.hasKey("tokenizer.chat_template") ? gf.getStr("tokenizer.chat_template", "") : "";
    if (tokens_.empty()) throw std::runtime_error("GGUF 缺少词表");
    tokenToId_.reserve(tokens_.size() * 2);
    for (int i = 0; i < (int)tokens_.size(); i++) tokenToId_.emplace(tokens_[i], i);

    std::vector<std::string> merges;
    if (gf.hasKey("tokenizer.ggml.merges")) merges = gf.getStrArray("tokenizer.ggml.merges");
    for (int i = 0; i < (int)merges.size(); i++) mergeRank_.emplace(merges[i], i);

    std::vector<int64_t> types;
    if (gf.hasKey("tokenizer.ggml.token_type")) types = gf.getIntArray("tokenizer.ggml.token_type");

    special_.assign(tokens_.size(), false);
    for (int i = 0; i < (int)tokens_.size(); i++) {
        // token_type: 3 = CONTROL, 4 = USER_DEFINED；另外以 <| 开头 | > 结尾的也当控制 token
        bool isCtl = (i < (int)types.size() && (types[i] == 3 || types[i] == 4));
        bool isAngle = tokens_[i].size() >= 4 && tokens_[i].compare(0, 2, "<|") == 0 &&
                       tokens_[i].compare(tokens_[i].size() - 2, 2, "|>") == 0;
        if (isCtl || isAngle) {
            special_[i] = true;
            specialTokens_.emplace_back(tokens_[i], i);
        }
    }
    std::sort(specialTokens_.begin(), specialTokens_.end(),
              [](const std::pair<std::string, int>& a, const std::pair<std::string, int>& b) {
                  return a.first.size() > b.first.size();
              });

    buildByteMap(byteToUni_, uniToByte_);

    imStartId = tokenId("<|im_start|>");
    imEndId = tokenId("<|im_end|>");
    eotId = tokenId("<|endoftext|>");
    unkId_ = 0;
}

int Tokenizer::tokenId(const std::string& token) const {
    auto it = tokenToId_.find(token);
    return it == tokenToId_.end() ? -1 : it->second;
}

bool Tokenizer::isSpecialId(int id) const {
    return id >= 0 && id < (int)special_.size() && special_[id];
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skipSpecial) const {
    std::string out;
    for (int id : ids) {
        if (id < 0 || id >= (int)tokens_.size()) continue;
        if (skipSpecial && special_[id]) continue;
        const std::string& tok = tokens_[id];
        size_t i = 0;
        while (i < tok.size()) {
            uint32_t c;
            size_t l = utf8Decode(tok, i, c);
            i += l;
            auto it = uniToByte_.find((int)c);
            if (it != uniToByte_.end()) {
                out.push_back((char)it->second);
            } else {
                utf8Encode(out, c);
            }
        }
    }
    return out;
}

void Tokenizer::bpeEncode(const std::string& raw, std::vector<int>& out) const {
    // 1) 字节级映射 → 每个字节变一个 mapped 码点
    std::vector<std::string> syms;
    syms.reserve(raw.size());
    for (unsigned char b : raw) {
        std::string s;
        utf8Encode(s, byteToUni_[b]);
        syms.push_back(std::move(s));
    }
    if (syms.empty()) return;
    const bool dbg = getenv("FIMBULVETR_TOKDBG") != nullptr;
    if (dbg) {
        fprintf(stderr, "[bpe] piece:");
        for (unsigned char b : raw) fprintf(stderr, " %02X", b);
        fprintf(stderr, " | syms:");
        for (const auto& s : syms) {
            for (unsigned char b : s) fprintf(stderr, " %02X", b);
            fprintf(stderr, ",");
        }
        fprintf(stderr, "\n");
    }

    // 2) 反复合并 rank 最小的相邻 pair
    while (syms.size() > 1) {
        int bestRank = INT_MAX;
        int bestIdx = -1;
        for (int i = 0; i + 1 < (int)syms.size(); i++) {
            std::string key = syms[i];
            key.push_back(' ');
            key += syms[i + 1];
            auto it = mergeRank_.find(key);
            if (it != mergeRank_.end() && it->second < bestRank) {
                bestRank = it->second;
                bestIdx = i;
            }
        }
        if (bestIdx < 0) break;
        syms[bestIdx] += syms[bestIdx + 1];
        syms.erase(syms.begin() + bestIdx + 1);
    }

    // 3) 查词表；查不到走字节回退
    for (const auto& sym : syms) {
        auto it = tokenToId_.find(sym);
        if (it != tokenToId_.end()) {
            out.push_back(it->second);
            continue;
        }
        size_t i = 0;
        while (i < sym.size()) {
            uint32_t c;
            size_t l = utf8Decode(sym, i, c);
            i += l;
            auto bIt = uniToByte_.find((int)c);
            if (bIt == uniToByte_.end()) {
                out.push_back(unkId_);
                continue;
            }
            char buf[16];
            snprintf(buf, sizeof(buf), "<0x%02X>", (unsigned)bIt->second);
            out.push_back(tokenId(buf) >= 0 ? tokenId(buf) : unkId_);
        }
    }
}

void Tokenizer::encodeSegment(const std::string& text, size_t start, size_t end, std::vector<int>& out) const {
    // 预分词规则逐分支（与 FrostModel/src/tok.py 训练侧一致）：
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
    //   |  ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    // 解码成码点序列，并记录每个码点在 text 中的字节偏移
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    size_t i = start;
    while (i < end) {
        uint32_t c;
        size_t l = utf8Decode(text, i, c);
        cps.push_back(c);
        offs.push_back(i);
        i += l;
    }
    size_t n = cps.size();
    if (n == 0) return;
    offs.push_back(end);

    auto emit = [&](size_t a, size_t b) {
        if (b > a) bpeEncode(text.substr(offs[a], offs[b] - offs[a]), out);
    };
    auto lowerAscii = [](uint32_t c) -> uint32_t { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };

    i = 0;
    while (i < n) {
        // 1) 英文缩略：'s / 't / 're / 've / 'm / 'll / 'd（大小写不敏感）
        if (cps[i] == '\'' && i + 1 < n) {
            const uint32_t c1 = lowerAscii(cps[i + 1]);
            size_t len = 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                len = 2;
            } else if (c1 == 'r' || c1 == 'v' || c1 == 'l') {
                if (i + 2 < n) {
                    const uint32_t c2 = lowerAscii(cps[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) len = 3;
                }
            }
            if (len > 0) {
                emit(i, i + len);
                i += len;
                continue;
            }
        }
        // 2) [^\r\n\p{L}\p{N}]?\p{L}+ ：字母串，或“单个非换行非数字非字母前缀 + 字母串”
        if (isLetterCp(cps[i])) {
            size_t j = i + 1;
            while (j < n && isLetterCp(cps[j])) j++;
            emit(i, j);
            i = j;
            continue;
        }
        if (!isNlCp(cps[i]) && !isDigitCp(cps[i]) && i + 1 < n && isLetterCp(cps[i + 1])) {
            size_t j = i + 2;
            while (j < n && isLetterCp(cps[j])) j++;
            emit(i, j);
            i = j;
            continue;
        }
        // 3) \p{N}：单个数字
        if (isDigitCp(cps[i])) {
            emit(i, i + 1);
            i++;
            continue;
        }
        // 4)  ?[^\s\p{L}\p{N}]+[\r\n]* ：可选一个空格 + 符号串 + 换行
        {
            size_t k = i;
            if (cps[k] == ' ') k++;
            const size_t s = k;
            while (k < n && !isSpaceCp(cps[k]) && !isLetterCp(cps[k]) && !isDigitCp(cps[k])) k++;
            if (k > s) {
                while (k < n && isNlCp(cps[k])) k++;
                emit(i, k);
                i = k;
                continue;
            }
        }
        // 5/6/7) 空白串规则：含换行的空白段截到最后一个换行 / 非文末空白留一个 / 文末空白
        if (isSpaceCp(cps[i])) {
            size_t w = i;
            while (w < n && isSpaceCp(cps[w])) w++;
            size_t lastNl = (size_t)-1;
            for (size_t t = i; t < w; t++) {
                if (isNlCp(cps[t])) lastNl = t;
            }
            if (lastNl != (size_t)-1) {
                emit(i, lastNl + 1); // 含换行的空白段：截到最后一个换行
                i = lastNl + 1;
                continue;
            }
            if (w == n) {
                emit(i, w); // 文末空白
                i = w;
                continue;
            }
            if (w - i >= 2) {
                emit(i, w - 1); // \s+(?!\S)：给后面留一个空白
                i = w - 1;
                continue;
            }
            emit(i, w); // 单个空白
            i = w;
            continue;
        }
        // 兜底：单字符
        emit(i, i + 1);
        i++;
    }
}

std::vector<int> Tokenizer::encode(const std::string& text, bool parseSpecial) const {
    std::vector<int> out;
    size_t pos = 0;
    size_t segStart = 0;
    if (parseSpecial && !specialTokens_.empty()) {
        while (pos < text.size()) {
            int matchedId = -1;
            size_t matchLen = 0;
            for (const auto& sp : specialTokens_) {
                if (text.compare(pos, sp.first.size(), sp.first) == 0) {
                    matchedId = sp.second;
                    matchLen = sp.first.size();
                    break;
                }
            }
            if (matchedId >= 0) {
                if (pos > segStart) encodeSegment(text, segStart, pos, out);
                out.push_back(matchedId);
                pos += matchLen;
                segStart = pos;
            } else {
                pos++;
            }
        }
    }
    if (segStart < text.size()) encodeSegment(text, segStart, text.size(), out);
    return out;
}
