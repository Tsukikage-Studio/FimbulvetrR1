#pragma once
// GGUF v3 解析：权重区优先 mmap 只读映射（不拷贝整文件，页按需调入并由 OS
// 页缓存共享，加载耗时与峰值 RSS 不随模型大小线性增长），映射失败或
// FIMBULVETR_NO_MMAP=1 时回退为整文件读入；解析元数据 KV 与张量信息表（只读）

#include <cstddef>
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
    GgufFile() = default;
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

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

    // Points into the file mapping (mmap) or into the fallback heap copy.
    const uint8_t* tensorData(const GgufTensor& t) const { return data_ + dataOffset_ + t.offset; }
    const std::string& architecture() const { return arch_; }
    size_t fileSize() const { return size_; }
    // True when the payload lives in an OS file mapping instead of a heap copy.
    // Exposed so the CLI can log which load path was taken and A/B checks can
    // prove the fallback actually ran when FIMBULVETR_NO_MMAP=1.
    bool isMapped() const { return mapped_; }

private:
    const uint8_t* data_ = nullptr; // mapped view or owned_ buffer
    size_t size_ = 0;
    size_t dataOffset_ = 0;
    std::vector<uint8_t> owned_; // fallback only: whole-file copy
    bool mapped_ = false;
#ifdef _WIN32
    void* fileHandle_ = nullptr; // HANDLE from CreateFile*
    void* mapHandle_ = nullptr;  // HANDLE from CreateFileMapping*
#else
    int fd_ = -1;
#endif
    std::map<std::string, GgufValue> kv_;
    std::map<std::string, GgufTensor> tensors_;
    std::string arch_;
};
