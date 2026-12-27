#pragma once
// 字节级 BPE 分词器：从 GGUF 的 tokenizer.ggml.tokens / merges 构建

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gguf.h"

class Tokenizer {
public:
    void init(const GgufFile& gf);

    // 编码：parseSpecial 为 true 时识别 <|im_start|> 等控制 token
    std::vector<int> encode(const std::string& text, bool parseSpecial = true) const;
    // 解码：skipSpecial 为 true 时跳过控制 token
    std::string decode(const std::vector<int>& ids, bool skipSpecial = true) const;

    int tokenId(const std::string& token) const;
    bool isSpecialId(int id) const;
    int vocabSize() const { return (int)tokens_.size(); }
    const std::string& rawToken(int id) const { return tokens_.at((size_t)id); }
    // GGUF 内嵌的 chat_template（用于识别默认 system prompt 等模板特征）
    const std::string& chatTemplate() const { return chatTemplate_; }

    int imStartId = -1;
    int imEndId = -1;
    int eotId = -1;

private:
    void bpeEncode(const std::string& raw, std::vector<int>& out) const;
    void encodeSegment(const std::string& text, size_t start, size_t end, std::vector<int>& out) const;

    std::vector<std::string> tokens_;
    std::unordered_map<std::string, int> tokenToId_;
    std::unordered_map<std::string, int> mergeRank_; // "left right" -> rank
    std::vector<bool> special_;
    std::vector<std::pair<std::string, int>> specialTokens_; // 按长度降序
    std::vector<uint32_t> byteToUni_;                        // 256 字节 -> Unicode 码点
    std::unordered_map<int, int> uniToByte_;                 // Unicode 码点 -> 字节
    int unkId_ = 0;
    std::string chatTemplate_;
};
