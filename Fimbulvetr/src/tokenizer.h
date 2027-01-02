#pragma once
// Byte-level BPE tokenizer built from GGUF tokenizer.ggml.tokens / merges

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gguf.h"

class Tokenizer {
public:
    void init(const GgufFile& gf);

    // Encoding: when parseSpecial is true, control tokens such as <|im_start|> are recognized
    std::vector<int> encode(const std::string& text, bool parseSpecial = true) const;
    // Decoding: when skipSpecial is true, control tokens are skipped
    std::string decode(const std::vector<int>& ids, bool skipSpecial = true) const;

    int tokenId(const std::string& token) const;
    bool isSpecialId(int id) const;
    int vocabSize() const { return (int)tokens_.size(); }
    const std::string& rawToken(int id) const { return tokens_.at((size_t)id); }
    // Chat template embedded in the GGUF (used to recognize default system prompt and other template traits)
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
    std::vector<std::pair<std::string, int>> specialTokens_; // sorted by length, descending
    std::vector<uint32_t> byteToUni_;                        // 256 bytes -> Unicode code points
    std::unordered_map<int, int> uniToByte_;                 // Unicode code points -> bytes
    int unkId_ = 0;
    std::string chatTemplate_;
};
