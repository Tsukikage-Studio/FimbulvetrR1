#include "gguf.h"

#include <cstring>
#include <fstream>
#include <stdexcept>

#include "quant.h"

namespace {

struct Reader {
    const uint8_t* p = nullptr;
    size_t n = 0;
    size_t pos = 0;

    void need(size_t k) const {
        if (pos + k > n) throw std::runtime_error("GGUF 读取越界");
    }
    template <class T>
    T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string readStr() {
        uint64_t len = read<uint64_t>();
        need((size_t)len);
        std::string s(reinterpret_cast<const char*>(p + pos), (size_t)len);
        pos += (size_t)len;
        return s;
    }
};

// GGUF 元数据类型：0 UINT8 1 INT8 2 UINT16 3 INT16 4 UINT32 5 INT32
// 6 FLOAT32 7 BOOL 8 STRING 9 ARRAY 10 UINT64 11 INT64 12 FLOAT64
void readKvValue(Reader& r, GgufValue& v) {
    uint32_t type = r.read<uint32_t>();
    v.type = type;
    switch (type) {
        case 0: { uint8_t x = r.read<uint8_t>(); v.u = x; v.i = (int64_t)x; break; }
        case 1: { int8_t x = r.read<int8_t>(); v.i = x; v.u = (uint64_t)x; break; }
        case 2: { uint16_t x = r.read<uint16_t>(); v.u = x; v.i = (int64_t)x; break; }
        case 3: { int16_t x = r.read<int16_t>(); v.i = x; v.u = (uint64_t)x; break; }
        case 4: { uint32_t x = r.read<uint32_t>(); v.u = x; v.i = (int64_t)x; break; }
        case 5: { int32_t x = r.read<int32_t>(); v.i = x; v.u = (uint64_t)x; break; }
        case 6: { v.f = r.read<float>(); break; }
        case 7: { v.b = r.read<uint8_t>() != 0; break; }
        case 8: { v.s = r.readStr(); break; }
        case 9: {
            uint32_t et = r.read<uint32_t>();
            uint64_t cnt = r.read<uint64_t>();
            switch (et) {
                case 0: for (uint64_t k = 0; k < cnt; k++) v.ints.push_back(r.read<uint8_t>()); break;
                case 1: for (uint64_t k = 0; k < cnt; k++) v.ints.push_back(r.read<int8_t>()); break;
                case 2: for (uint64_t k = 0; k < cnt; k++) v.ints.push_back(r.read<uint16_t>()); break;
                case 3: for (uint64_t k = 0; k < cnt; k++) v.ints.push_back(r.read<int16_t>()); break;
                case 4: for (uint64_t k = 0; k < cnt; k++) v.ints.push_back(r.read<uint32_t>()); break;
                case 5: for (uint64_t k = 0; k < cnt; k++) v.ints.push_back(r.read<int32_t>()); break;
                case 10: for (uint64_t k = 0; k < cnt; k++) v.ints.push_back((int64_t)r.read<uint64_t>()); break;
                case 11: for (uint64_t k = 0; k < cnt; k++) v.ints.push_back(r.read<int64_t>()); break;
                case 8: v.strs.reserve((size_t)cnt); for (uint64_t k = 0; k < cnt; k++) v.strs.push_back(r.readStr()); break;
                case 6: for (uint64_t k = 0; k < cnt; k++) r.read<float>(); break;
                case 12: for (uint64_t k = 0; k < cnt; k++) r.read<double>(); break;
                case 7: for (uint64_t k = 0; k < cnt; k++) r.read<uint8_t>(); break;
                default: throw std::runtime_error("GGUF 数组元素类型不支持: " + std::to_string(et));
            }
            break;
        }
        case 10: { uint64_t x = r.read<uint64_t>(); v.u = x; v.i = (int64_t)x; break; }
        case 11: { int64_t x = r.read<int64_t>(); v.i = x; v.u = (uint64_t)x; break; }
        case 12: { v.f = r.read<double>(); break; }
        default: throw std::runtime_error("GGUF 元数据类型未知: " + std::to_string(type));
    }
}

} // namespace

void GgufFile::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("无法打开模型文件: " + path);
    std::streamsize sz = f.tellg();
    f.seekg(0);
    data_.resize((size_t)sz);
    if (!f.read(reinterpret_cast<char*>(data_.data()), sz)) throw std::runtime_error("读取模型文件失败: " + path);

    Reader r;
    r.p = data_.data();
    r.n = data_.size();

    uint32_t magic = r.read<uint32_t>();
    if (magic != 0x46554747u) throw std::runtime_error("不是 GGUF 文件（magic 不匹配）");
    uint32_t version = r.read<uint32_t>();
    if (version < 2 || version > 3) throw std::runtime_error("不支持的 GGUF 版本: " + std::to_string(version));
    uint64_t nTensors = r.read<uint64_t>();
    uint64_t nKv = r.read<uint64_t>();

    for (uint64_t k = 0; k < nKv; k++) {
        std::string key = r.readStr();
        GgufValue val;
        readKvValue(r, val);
        kv_[key] = std::move(val);
    }

    for (uint64_t t = 0; t < nTensors; t++) {
        GgufTensor tinfo;
        tinfo.name = r.readStr();
        tinfo.nDims = r.read<uint32_t>();
        if (tinfo.nDims > 4) throw std::runtime_error("张量维数过大: " + tinfo.name);
        uint64_t nElem = 1;
        for (uint32_t d = 0; d < tinfo.nDims; d++) {
            tinfo.dims[d] = r.read<uint64_t>();
            nElem *= tinfo.dims[d];
        }
        tinfo.type = r.read<uint32_t>();
        tinfo.offset = r.read<uint64_t>();
        tinfo.nElements = nElem;
        GgmlTypeInfo ti = ggmlTypeInfo(tinfo.type);
        if (nElem % ti.block != 0) throw std::runtime_error("张量元素数不是块大小整数倍: " + tinfo.name);
        tinfo.nBytes = (nElem / ti.block) * ti.bytes;
        tensors_[tinfo.name] = std::move(tinfo);
    }

    uint32_t align = 32;
    auto it = kv_.find("general.alignment");
    if (it != kv_.end()) align = (uint32_t)it->second.u;
    if (align == 0) align = 32;
    size_t off = (r.pos + align - 1) / align * align;
    if (off > data_.size()) throw std::runtime_error("GGUF 数据区偏移越界");
    dataOffset_ = off;

    // 校验每个张量数据区不越界
    for (const auto& [name, t] : tensors_) {
        if (dataOffset_ + t.offset + t.nBytes > data_.size())
            throw std::runtime_error("张量数据越界: " + name);
    }

    auto archIt = kv_.find("general.architecture");
    arch_ = (archIt != kv_.end()) ? archIt->second.s : "";
}

const GgufValue& GgufFile::get(const std::string& k) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) throw std::runtime_error("缺少 GGUF 元数据键: " + k);
    return it->second;
}

uint32_t GgufFile::getU32(const std::string& k, uint32_t def) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) return def;
    const GgufValue& v = it->second;
    if (v.type == 6 || v.type == 12) return (uint32_t)v.f;
    if (v.type == 7) return v.b ? 1u : 0u;
    return (uint32_t)v.u;
}

int64_t GgufFile::getI64(const std::string& k, int64_t def) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) return def;
    const GgufValue& v = it->second;
    if (v.type == 6 || v.type == 12) return (int64_t)v.f;
    return v.i;
}

float GgufFile::getF32(const std::string& k, float def) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) return def;
    const GgufValue& v = it->second;
    if (v.type == 6 || v.type == 12) return (float)v.f;
    return (float)v.i;
}

std::string GgufFile::getStr(const std::string& k, const std::string& def) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) return def;
    return it->second.s;
}

std::vector<std::string> GgufFile::getStrArray(const std::string& k) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) throw std::runtime_error("缺少 GGUF 数组键: " + k);
    return it->second.strs;
}

std::vector<int64_t> GgufFile::getIntArray(const std::string& k) const {
    auto it = kv_.find(k);
    if (it == kv_.end()) throw std::runtime_error("缺少 GGUF 数组键: " + k);
    return it->second.ints;
}

const GgufTensor& GgufFile::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("缺少张量: " + name);
    return it->second;
}
