#pragma once
// GGUF v3 解析：整文件读入内存，解析元数据 KV 与张量信息表（只读）

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct GgufTensor {
    std::string name;
    uint32_t type = 0;
    uint32_t nDims = 0;
    uint64_t dims[4] = {0, 0, 0, 0}; // ne0..ne3（ne0 为行内连续维）
    uint64_t offset = 0;             // 相对 data 区起点
    uint64_t nElements = 0;
    uint64_t nBytes = 0;
};

struct GgufValue {
    uint32_t type = 0; // 0..12，见 gguf.cpp
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0;
    bool b = false;
    std::string s;
    std::vector<std::string> strs; // ARRAY of STRING
    std::vector<int64_t> ints;     // ARRAY of INT*
};

class GgufFile {
public:
    void load(const std::string& path);

    bool hasKey(const std::string& k) const { return kv_.count(k) != 0; }
    const GgufValue& get(const std::string& k) const;

    uint32_t getU32(const std::string& k, uint32_t def) const;
    int64_t getI64(const std::string& k, int64_t def) const;
    float getF32(const std::string& k, float def) const;
    std::string getStr(const std::string& k, const std::string& def) const;
    std::vector<std::string> getStrArray(const std::string& k) const;
    std::vector<int64_t> getIntArray(const std::string& k) const;

    bool hasTensor(const std::string& name) const { return tensors_.count(name) != 0; }
    const GgufTensor& tensor(const std::string& name) const;
    const std::map<std::string, GgufTensor>& tensors() const { return tensors_; }

    const uint8_t* tensorData(const GgufTensor& t) const { return data_.data() + dataOffset_ + t.offset; }
    const std::string& architecture() const { return arch_; }
    size_t fileSize() const { return data_.size(); }

private:
    std::vector<uint8_t> data_;
    size_t dataOffset_ = 0;
    std::map<std::string, GgufValue> kv_;
    std::map<std::string, GgufTensor> tensors_;
    std::string arch_;
};
