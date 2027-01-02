// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Tsukikage-Studio / JingYiZhang
// Created: 2026-12-27
//
// Fimbulvetr CLI: local GGUF inference (frostmol / fimbulvetr architectures).
// The CLI is just a host of the stable C ABI: it only includes fimbulvetr.h
// and never touches the internal C++ model/tokenizer/kernel classes.
// Usage text lives in usage().

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fimbulvetr.h"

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
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

#ifdef _WIN32
std::vector<std::string> g_args;

// On Windows, argv in main(argc, argv) is converted by the CRT to the ANSI code page (GBK);
// Chinese arguments must be re-obtained from the wide-char command line and converted to UTF-8.
void initUtf8Args() {
    int argcW = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &argcW);
    if (!wargv) return;
    for (int i = 0; i < argcW; i++) {
        int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
        std::string s((size_t)(n > 0 ? n : 0), '\0');
        if (n > 1) {
            WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &s[0], n, nullptr, nullptr);
            s.resize((size_t)(n - 1));
        }
        g_args.push_back(std::move(s));
    }
    LocalFree(wargv);
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
}
#endif

struct FvContextDeleter {
    void operator()(FvContext* ctx) const { fvDestroy(ctx); }
};

// ABI wrappers: two-pass buffer sizing for encode/decode/raw token.
std::vector<int> encodeText(const FvContext* ctx, const std::string& text, int parseSpecial = 1) {
    std::vector<int> ids;
    const int n = fvEncode(ctx, text.c_str(), parseSpecial, nullptr, 0);
    if (n <= 0) return ids;
    ids.resize((size_t)n);
    if (fvEncode(ctx, text.c_str(), parseSpecial, ids.data(), n) != n) ids.clear();
    return ids;
}

std::string decodeIds(const FvContext* ctx, const std::vector<int>& ids, int skipSpecial = 1) {
    if (ids.empty()) return std::string();
    const int r = fvDecode(ctx, ids.data(), (int)ids.size(), skipSpecial, nullptr, 0);
    if (r >= 0) return std::string();
    std::string out((size_t)(-r), '\0');
    const int w = fvDecode(ctx, ids.data(), (int)ids.size(), skipSpecial, &out[0], -r);
    if (w < 0) return std::string();
    out.resize((size_t)w);
    return out;
}

std::string rawTokenText(const FvContext* ctx, int id) {
    const int r = fvRawToken(ctx, id, nullptr, 0);
    if (r >= 0) return std::string();
    std::string out((size_t)(-r), '\0');
    const int w = fvRawToken(ctx, id, &out[0], -r);
    if (w < 0) return std::string();
    out.resize((size_t)w);
    return out;
}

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
        "      --speculative <N>  投机解码草稿数（P4，默认 0=关闭；仅贪心 --temp 0 生效）\n"
        "      --ngram-table <f>  离线 n-gram 草稿表（配合 --speculative 使用）\n"
        "      --build-ngram-table <corpus> <out>  用模型分词器从语料构建离线表\n"
        "      --selftest         对比 SIMD 与标量内核数值（无需模型）\n"
        "  -h, --help             显示本帮助\n");
}

// Sampling: temp<=0 means greedy; otherwise temperature + top-k + top-p + roulette wheel
int sampleToken(const float* logits, int n, float temp, int topK, float topP, std::mt19937_64& rng) {
    if (n <= 0 || !logits) return 0;
    if (temp <= 0.f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; i++) {
            if (logits[i] > bv) {
                bv = logits[i];
                best = i;
            }
        }
        return best;
    }
    std::vector<std::pair<float, int>> v((size_t)n);
    for (int i = 0; i < n; i++) v[(size_t)i] = {logits[i] / temp, i};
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
    // Re-normalize after truncation, then sample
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

// ---- P4 speculative decoding (host side) ----

// FNV-1a over the little-endian bytes of the token ids, salted with the
// length so cross-length collisions cannot alias between table sections.
uint64_t ngramHash(const std::vector<int>& v) {
    uint64_t h = 1469598103934665603ull ^ (uint64_t)v.size() * 8ull;
    for (int id : v) {
        uint32_t u = (uint32_t)id;
        for (int b = 0; b < 4; b++) {
            h ^= (uint64_t)((u >> (8 * b)) & 0xFFu);
            h *= 1099511628211ull;
        }
    }
    return h;
}

// OS paging hint (PLE-style): pages in [addr, addr+bytes) asynchronously.
// Pure performance hint, never changes any value read through the mapping.
void prefetchMem(const void* addr, size_t bytes) {
#ifdef _WIN32
    using PrefetchFn = BOOL(WINAPI *)(HANDLE, ULONG, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static PrefetchFn fn = []() -> PrefetchFn {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        return k32 ? reinterpret_cast<PrefetchFn>(GetProcAddress(k32, "PrefetchVirtualMemory")) : nullptr;
    }();
    if (!fn || bytes == 0) return;
    WIN32_MEMORY_RANGE_ENTRY entry{};
    entry.VirtualAddress = const_cast<void*>(addr);
    entry.NumberOfBytes = bytes;
    fn(GetCurrentProcess(), 1, &entry, 0);
#else
    if (bytes == 0) return;
    const size_t page = 4096;
    const uintptr_t start = (uintptr_t)addr / page * page;
    const uintptr_t end = ((uintptr_t)addr + bytes + page - 1) / page * page;
    madvise((void*)start, end - start, MADV_WILLNEED);
#endif
}

// Dynamic session n-gram drafter: a suffix -> recent-next-tokens table built
// online from the prompt + generated tokens (llama.cpp "lookup" style, but
// fully dynamic). Chains longest-match lookups to propose up to maxK drafts.
struct NgramDrafter {
    static constexpr int kMaxLen = 8;
    static constexpr size_t kCandCap = 4; // recent next-tokens kept per suffix
    std::vector<int> hist;
    std::map<std::vector<int>, std::deque<int>> table;

    void push(int tok) {
        const int n = (int)hist.size();
        for (int len = 2; len <= kMaxLen && len <= n; len++) {
            std::vector<int> key(hist.end() - len, hist.end());
            auto& dq = table[std::move(key)];
            dq.push_back(tok);
            while (dq.size() > kCandCap) dq.pop_front();
        }
        hist.push_back(tok);
    }

    const std::vector<int>& history() const { return hist; }

    std::vector<int> draft(int maxK) const {
        std::vector<int> out;
        std::vector<int> suf(hist.end() - (int)std::min<size_t>(kMaxLen, hist.size()), hist.end());
        while ((int)out.size() < maxK) {
            bool found = false;
            for (int len = (int)std::min<size_t>(kMaxLen, suf.size()); len >= 2; len--) {
                auto it = table.find(std::vector<int>(suf.end() - len, suf.end()));
                if (it == table.end() || it->second.empty()) continue;
                const int next = it->second.back();
                out.push_back(next);
                suf.push_back(next);
                if ((int)suf.size() > kMaxLen) suf.erase(suf.begin());
                found = true;
                break;
            }
            if (!found) break;
        }
        return out;
    }
};

// Offline n-gram draft table: built once from a corpus (--build-ngram-table),
// mmap'd read-only at load time, candidate blobs prefetched asynchronously on
// hit (PLE-style). Binary layout (little-endian host):
//   "FVNG" | u32 version=1 | u32 lenMin | u32 lenMax
//   per length L in [lenMin..lenMax]:
//     u64 entryCount | entryCount x {u64 hash; u32 blobOff; u16 nCand; u16 pad}
//     (entries sorted by hash; blobOff is a token index into the section blob)
//     blob: total candidate tokens (i32) concatenated
struct OfflineNgramTable {
#pragma pack(push, 1)
    struct Entry {
        uint64_t hash;
        uint32_t blobOff;
        uint16_t nCand;
        uint16_t pad;
    };
#pragma pack(pop)
    struct Section {
        int len = 0;
        uint64_t count = 0;
        const Entry* entries = nullptr;
        const int32_t* blob = nullptr;
    };

    const uint8_t* data = nullptr;
    size_t size = 0;
    int lenMin = 0;
    int lenMax = 0;
    std::vector<Section> sections;
#ifdef _WIN32
    void* fileHandle = nullptr;
    void* mapHandle = nullptr;
#else
    int fd = -1;
#endif

    bool loaded() const { return data != nullptr; }

    bool load(const std::string& path);
    void unload();

    // Longest-first chain of table hits starting from the given token history.
    std::vector<int> draft(const std::vector<int>& hist, int maxK) const {
        std::vector<int> out;
        if (sections.empty()) return out;
        std::vector<int> suf(hist.end() - (int)std::min<size_t>((size_t)lenMax, hist.size()), hist.end());
        while ((int)out.size() < maxK) {
            bool found = false;
            for (auto it = sections.rbegin(); it != sections.rend(); ++it) {
                const int len = it->len;
                if (len > (int)suf.size()) continue;
                const uint64_t h = ngramHash(std::vector<int>(suf.end() - len, suf.end()));
                // Binary search the sorted entry array.
                uint64_t lo = 0, hi = it->count;
                while (lo < hi) {
                    const uint64_t mid = (lo + hi) / 2;
                    if (it->entries[mid].hash < h) lo = mid + 1;
                    else hi = mid;
                }
                if (lo < it->count && it->entries[lo].hash == h && it->entries[lo].nCand > 0) {
                    const Entry& e = it->entries[lo];
                    prefetchMem(it->blob + e.blobOff, (size_t)e.nCand * sizeof(int32_t));
                    const int next = it->blob[e.blobOff];
                    out.push_back(next);
                    suf.push_back(next);
                    if ((int)suf.size() > lenMax) suf.erase(suf.begin());
                    found = true;
                    break;
                }
            }
            if (!found) break;
        }
        return out;
    }
};

bool OfflineNgramTable::load(const std::string& path) {
    unload();
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), (int)path.size(), nullptr, 0);
    HANDLE fh = INVALID_HANDLE_VALUE;
    if (wlen > 0) {
        std::wstring wpath((size_t)wlen, L'\0');
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), (int)path.size(), &wpath[0], wlen);
        fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
    } else {
        fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    if (fh == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(fh, &li) || li.QuadPart <= 32) {
        CloseHandle(fh);
        return false;
    }
    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        return false;
    }
    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mh);
        CloseHandle(fh);
        return false;
    }
    fileHandle = fh;
    mapHandle = mh;
    data = static_cast<const uint8_t*>(view);
    size = (size_t)li.QuadPart;
#else
    int f = ::open(path.c_str(), O_RDONLY);
    if (f < 0) return false;
    struct stat st{};
    if (fstat(f, &st) != 0 || st.st_size <= 32) {
        ::close(f);
        return false;
    }
    void* view = ::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, f, 0);
    if (view == MAP_FAILED) {
        ::close(f);
        return false;
    }
    fd = f;
    data = static_cast<const uint8_t*>(view);
    size = (size_t)st.st_size;
#endif
    // Parse header + sections; any inconsistency aborts the load.
    auto rdU32 = [&](size_t off) -> uint32_t {
        uint32_t v;
        memcpy(&v, data + off, 4);
        return v;
    };
    auto rdU64 = [&](size_t off) -> uint64_t {
        uint64_t v;
        memcpy(&v, data + off, 8);
        return v;
    };
    if (size < 16 || memcmp(data, "FVNG", 4) != 0 || rdU32(4) != 1) {
        unload();
        return false;
    }
    lenMin = (int)rdU32(8);
    lenMax = (int)rdU32(12);
    if (lenMin < 2 || lenMax < lenMin || lenMax > 16) {
        unload();
        return false;
    }
    size_t off = 16;
    for (int len = lenMin; len <= lenMax; len++) {
        if (off + 8 > size) {
            unload();
            return false;
        }
        const uint64_t count = rdU64(off);
        off += 8;
        const size_t entriesBytes = (size_t)count * sizeof(Entry);
        if (off + entriesBytes > size) {
            unload();
            return false;
        }
        const Entry* entries = reinterpret_cast<const Entry*>(data + off);
        off += entriesBytes;
        uint64_t blobTokens = 0;
        for (uint64_t i = 0; i < count; i++) blobTokens += entries[i].nCand;
        const size_t blobBytes = (size_t)blobTokens * sizeof(int32_t);
        if (off + blobBytes > size) {
            unload();
            return false;
        }
        Section s;
        s.len = len;
        s.count = count;
        s.entries = entries;
        s.blob = reinterpret_cast<const int32_t*>(data + off);
        sections.push_back(s);
        off += blobBytes;
    }
    return true;
}

void OfflineNgramTable::unload() {
    if (data) {
#ifdef _WIN32
        if (mapHandle) UnmapViewOfFile(mapHandle);
        if (fileHandle && fileHandle != INVALID_HANDLE_VALUE) CloseHandle((HANDLE)fileHandle);
        mapHandle = nullptr;
        fileHandle = nullptr;
#else
        munmap(const_cast<uint8_t*>(data), size);
        if (fd >= 0) ::close(fd);
        fd = -1;
#endif
        data = nullptr;
        size = 0;
    }
    sections.clear();
}

// Build an offline n-gram draft table from a UTF-8 text corpus using the
// loaded model's tokenizer: counts suffix(L in [2..8]) -> next-token over the
// corpus lines, keeps the top 8 candidates per suffix and writes the sorted
// binary layout documented above OfflineNgramTable.
int buildNgramTable(const FvContext* ctx, const std::string& corpusPath, const std::string& outPath) {
    constexpr int kLenMin = 2;
    constexpr int kLenMax = 8;
    constexpr int kMaxCand = 8;
    FILE* f = fopen(corpusPath.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "错误: 无法打开语料: %s\n", corpusPath.c_str());
        return 1;
    }
    std::string corpus;
    char buf[65536];
    size_t got;
    while ((got = fread(buf, 1, sizeof buf, f)) > 0) corpus.append(buf, got);
    fclose(f);
    if (corpus.empty()) {
        fprintf(stderr, "错误: 语料为空\n");
        return 1;
    }
    // Count suffix -> next over per-line token sequences.
    std::map<std::vector<int>, std::map<int, int>> counts;
    size_t lineCount = 0, tokCount = 0;
    size_t pos = 0;
    while (pos <= corpus.size()) {
        size_t nl = corpus.find('\n', pos);
        if (nl == std::string::npos) nl = corpus.size();
        std::string line = corpus.substr(pos, nl - pos);
        pos = nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            if (pos > corpus.size()) break;
            continue;
        }
        std::vector<int> ids = encodeText(ctx, line, 1);
        if ((int)ids.size() < kLenMin + 1) {
            if (pos > corpus.size()) break;
            continue;
        }
        lineCount++;
        tokCount += ids.size();
        for (int i = kLenMin; i < (int)ids.size(); i++) {
            for (int len = kLenMin; len <= kLenMax && len <= i; len++) {
                std::vector<int> key(ids.begin() + (i - len), ids.begin() + i);
                counts[std::move(key)][ids[(size_t)i]]++;
            }
        }
        if (pos > corpus.size()) break;
    }
    if (counts.empty()) {
        fprintf(stderr, "错误: 语料未产出任何 n-gram\n");
        return 1;
    }
    FILE* out = fopen(outPath.c_str(), "wb");
    if (!out) {
        fprintf(stderr, "错误: 无法写出: %s\n", outPath.c_str());
        return 1;
    }
    const uint32_t magic = 0x474E5646; // "FVNG" little-endian
    uint32_t version = 1, lm = kLenMin, lx = kLenMax;
    fwrite(&magic, 4, 1, out);
    fwrite(&version, 4, 1, out);
    fwrite(&lm, 4, 1, out);
    fwrite(&lx, 4, 1, out);
    uint64_t totalEntries = 0;
    for (int len = kLenMin; len <= kLenMax; len++) {
        // Gather this length's suffixes, sorted by hash for binary search.
        struct Row {
            uint64_t hash;
            std::vector<int> key;
            std::vector<int32_t> cands;
        };
        std::vector<Row> rows;
        for (const auto& kv : counts) {
            if ((int)kv.first.size() != len) continue;
            Row r;
            r.hash = ngramHash(kv.first);
            r.key = kv.first;
            std::vector<std::pair<int, int>> cands(kv.second.begin(), kv.second.end());
            std::sort(cands.begin(), cands.end(), [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                if (a.second != b.second) return a.second > b.second;
                return a.first < b.first; // deterministic tie-break
            });
            for (int i = 0; i < (int)cands.size() && i < kMaxCand; i++) r.cands.push_back(cands[(size_t)i].first);
            rows.push_back(std::move(r));
        }
        std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
            if (a.hash != b.hash) return a.hash < b.hash;
            return a.key < b.key;
        });
        const uint64_t count = rows.size();
        fwrite(&count, 8, 1, out);
        uint64_t blobOff = 0;
        for (const Row& r : rows) {
            uint64_t h = r.hash;
            uint32_t bo = (uint32_t)blobOff;
            uint16_t n = (uint16_t)r.cands.size();
            uint16_t pad = 0;
            fwrite(&h, 8, 1, out);
            fwrite(&bo, 4, 1, out);
            fwrite(&n, 2, 1, out);
            fwrite(&pad, 2, 1, out);
            blobOff += r.cands.size();
        }
        for (const Row& r : rows) {
            fwrite(r.cands.data(), 4, r.cands.size(), out);
        }
        totalEntries += count;
        fprintf(stderr, "[ngram] len=%d entries=%llu\n", len, (unsigned long long)count);
    }
    fclose(out);
    fprintf(stderr, "[ngram] %s: lines=%zu tokens=%zu entries=%llu -> %s\n", corpusPath.c_str(), lineCount,
            tokCount, (unsigned long long)totalEntries, outPath.c_str());
    return 0;
}

} // namespace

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
    int specK = 0; // P4 speculative draft count (0 = off)
    int batchBench = 0; // P5 multi-session decode bench (>0 = session count)
    std::string ngramTablePath;
    bool buildNgramMode = false;
    std::string ngramCorpus, ngramOut;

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
        else if (a == "--speculative") specK = atoi(need("--speculative").c_str());
        else if (a == "--batch-bench") batchBench = atoi(need("--batch-bench").c_str());
        else if (a == "--ngram-table") ngramTablePath = need("--ngram-table");
        else if (a == "--build-ngram-table") {
            ngramCorpus = need("--build-ngram-table <corpus>");
            ngramOut = need("--build-ngram-table <out>");
            buildNgramMode = true;
        }
        else if (a == "--selftest") selfTestMode = true;
        else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (!a.empty() && a[0] != '-') {
            prompt = a; // positional argument is the prompt
        } else {
            fprintf(stderr, "未知参数: %s\n", a.c_str());
            usage();
            return 1;
        }
    }
    if (selfTestMode) {
        int simd = 0;
        double maxErr = 0.0;
        const int rc = fvKernelSelfTest(&simd, &maxErr);
        const bool pass = rc == 0;
        printf("[selftest] simd=%s maxAbsDiff=%.3e %s\n", simd ? "avx2" : "scalar", maxErr,
               pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    }
    if (modelPath.empty()
        || (prompt.empty() && !tokenizeMode && !chatMode && !idsMode && !buildNgramMode && batchBench <= 0)) {
        usage();
        return 1;
    }

    try {
        char err[512] = {0};
        auto t0 = std::chrono::steady_clock::now();
        std::unique_ptr<FvContext, FvContextDeleter> ctx(
            fvCreate(modelPath.c_str(), threads, maxCtx, err, (int)sizeof err));
        auto t1 = std::chrono::steady_clock::now();
        if (!ctx) {
            fprintf(stderr, "错误: %s\n", err);
            return 1;
        }
        FvModelInfo info;
        info.structSize = (int)sizeof(info);
        if (fvModelInfo(ctx.get(), &info) != 0) {
            fprintf(stderr, "错误: 无法读取模型元数据\n");
            return 1;
        }
        const int vocabSize = info.vocabSize;
        const int nCtx = info.contextLength;
        fprintf(stderr,
                "[load] %.2fs threads=%d simd=%s via=%s arch=%s vocab=%d nLayer=%d nEmbd=%d nHead=%d/%d nHeadDim=%d nFfn=%d expert=%d/%d ctx=%d tied=%d kvFp16=%d kvQ4=%d kvWin=%d\n",
                std::chrono::duration<double>(t1 - t0).count(), fvThreadCount(ctx.get()),
                fvSimdAvx2(ctx.get()) ? "avx2" : "scalar", info.weightsMapped ? "mmap" : "read",
                info.arch == 0 ? "frostmol" : "fimbulvetr", vocabSize, info.layerCount, info.embeddingLength,
                info.headCount, info.headCountKv, info.headDim, info.feedForwardLength,
                info.expertUsedCount, info.expertCount, nCtx, info.tieWordEmbeddings, info.kvFp16,
                info.kvQ4, info.kvWindow);

        if (batchBench > 0) {
            // P5 multi-session decode bench: N identical sessions prefilled
            // with the same prompt, then (a) all sessions stepped together via
            // fvBatchStep (one weight pass per layer) and (b) the same N
            // decodes run sequentially through fvForward. The gap between the
            // two tok/s numbers is the weight-streaming win.
            if (prompt.empty()) prompt = "The quick brown fox jumps over the lazy dog";
            std::vector<int> ids = encodeText(ctx.get(), prompt, 1);
            const int steps = (std::min)(maxTokens, nCtx - (int)ids.size() - 1);
            if (steps <= 0) {
                fprintf(stderr, "错误: prompt 太长，无法批量基准\n");
                return 1;
            }
            if (fvSetSessions(ctx.get(), batchBench) != batchBench) {
                fprintf(stderr, "错误: 分配 %d 个会话失败\n", batchBench);
                return 1;
            }
            auto argmaxOf = [](const float* lg, int n) {
                int am = 0;
                for (int v = 1; v < n; v++) {
                    if (lg[v] > lg[am]) am = v;
                }
                return am;
            };
            std::vector<int> idxA((size_t)batchBench), tokA((size_t)batchBench), posA((size_t)batchBench);
            for (int s = 0; s < batchBench; s++) {
                fvSelectSession(ctx.get(), s);
                fvSetPrefix(ctx.get(), nullptr, 0);
                fvReset(ctx.get());
                if (!fvPrefill(ctx.get(), ids.data(), (int)ids.size(), 0)) {
                    fprintf(stderr, "错误: 会话 %d prefill 失败\n", s);
                    return 1;
                }
                idxA[(size_t)s] = s;
                tokA[(size_t)s] = argmaxOf(fvLogits(ctx.get()), vocabSize);
                posA[(size_t)s] = fvSessionPast(ctx.get(), s);
            }
            std::vector<float> batchLogits((size_t)vocabSize * (size_t)batchBench);
            std::vector<int> argm((size_t)batchBench, 0);
            auto tb0 = std::chrono::steady_clock::now();
            for (int m = 0; m < steps; m++) {
                if (fvBatchStep(ctx.get(), idxA.data(), tokA.data(), posA.data(), batchBench, batchLogits.data(),
                                argm.data())) {
                    fprintf(stderr, "错误: fvBatchStep 失败（step %d）\n", m);
                    return 1;
                }
                for (int s = 0; s < batchBench; s++) {
                    tokA[(size_t)s] = argm[(size_t)s];
                    posA[(size_t)s] += 1;
                }
            }
            auto tb1 = std::chrono::steady_clock::now();
            const double batchSec = std::chrono::duration<double>(tb1 - tb0).count();

            double seqSec = 0.0;
            for (int s = 0; s < batchBench; s++) {
                fvSelectSession(ctx.get(), s);
                fvSetPrefix(ctx.get(), nullptr, 0);
                fvReset(ctx.get());
                if (!fvPrefill(ctx.get(), ids.data(), (int)ids.size(), 0)) {
                    fprintf(stderr, "错误: 会话 %d prefill 失败\n", s);
                    return 1;
                }
                int tok = argmaxOf(fvLogits(ctx.get()), vocabSize);
                int pos = fvPast(ctx.get());
                auto ts0 = std::chrono::steady_clock::now();
                for (int m = 0; m < steps; m++) {
                    const float* lg = fvForward(ctx.get(), tok, pos);
                    if (!lg) {
                        fprintf(stderr, "错误: forward 失败（pos %d）\n", pos);
                        return 1;
                    }
                    tok = argmaxOf(lg, vocabSize);
                    pos++;
                }
                auto ts1 = std::chrono::steady_clock::now();
                seqSec += std::chrono::duration<double>(ts1 - ts0).count();
            }
            fprintf(stderr,
                    "[batch-bench] sessions=%d steps=%d batched=%.2f tok/s sequential=%.2f tok/s speedup=%.2fx\n",
                    batchBench, steps, (double)steps * batchBench / batchSec,
                    (double)steps * batchBench / seqSec, seqSec / batchSec);
            return 0;
        }

        if (buildNgramMode) {
            return buildNgramTable(ctx.get(), ngramCorpus, ngramOut);
        }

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
            fvReset(ctx.get());
            const float* lg = fvPrefill(ctx.get(), ids.data(), (int)ids.size(), 0);
            if (!lg) {
                fprintf(stderr, "错误: prefill 失败\n");
                return 1;
            }
            if (dumpLogits) {
                printf("logits");
                for (int i = 0; i < vocabSize; i++) printf(" %.9g", (double)lg[i]);
                printf("\n");
            }
            return 0;
        }

        const int imStartId = fvTokenId(ctx.get(), "<|im_start|>");
        const int imEndId = fvTokenId(ctx.get(), "<|im_end|>");
        const int eotId = fvTokenId(ctx.get(), "<|endoftext|>");

        if (tokenizeMode) {
            std::vector<int> ids = encodeText(ctx.get(), prompt, 1);
            printf("tokens: %zu\n", ids.size());
            for (int id : ids) {
                std::string piece = decodeIds(ctx.get(), std::vector<int>{id}, 0);
                std::string raw = rawTokenText(ctx.get(), id);
                std::string hex;
                for (unsigned char c : raw) {
                    char b[4];
                    snprintf(b, sizeof(b), "%02X ", c);
                    hex += b;
                }
                printf("  %6d  [%s]  rawHex=%s%s\n", id, escapeVisible(piece).c_str(), hex.c_str(),
                       fvIsSpecialId(ctx.get(), id) == 1 ? "  (special)" : "");
            }
            std::string back = decodeIds(ctx.get(), ids, 0);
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
            const int stopId = imEndId;
            // Turn framing pieces, encoded once and reused every turn.
            std::vector<int> systemIds = systemOverrideSet
                ? encodeText(ctx.get(), "<|im_start|>system\n" + systemOverride + "<|im_end|>\n", 1)
                : std::vector<int>();
            std::vector<int> closeIds = encodeText(ctx.get(), "<|im_end|>\n", 1);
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
                    fvReset(ctx.get());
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
                    encodeText(ctx.get(), "<|im_start|>user\n" + line + "<|im_end|>\n<|im_start|>assistant\n", 1);

                // Token length of one stored turn: framing + answer + closer.
                auto spanLen = [&](size_t k) -> size_t {
                    size_t t = encodeText(ctx.get(),
                                          "<|im_start|>user\n" + hist[k].user +
                                              "<|im_end|>\n<|im_start|>assistant\n", 1)
                                   .size();
                    return t + hist[k].answerIds.size() + closeIds.size();
                };
                // Full context length if the oldest `base` turns were dropped.
                auto totalLen = [&](size_t b) -> size_t {
                    size_t t = systemIds.size();
                    for (size_t k = b; k < hist.size(); k++) t += spanLen(k);
                    return t + userSpan.size();
                };
                // Drop from the earliest turns when the context overflows
                size_t base = 0;
                while (base < hist.size() && (int)totalLen(base) + maxTokens > nCtx) base++;
                if ((int)totalLen(base) + maxTokens > nCtx) {
                    printf("输入过长（约 %zu tokens >= ctx %d），请缩短输入或增大 --ctx\n", totalLen(base), nCtx);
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
                        std::vector<int> span = encodeText(ctx.get(),
                                                           "<|im_start|>user\n" + hist[k].user +
                                                               "<|im_end|>\n<|im_start|>assistant\n", 1);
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
                const float* logits;
                if (cacheReuse) {
                    const int startPos = (int)cachedIds.size();
                    logits = fvPrefill(ctx.get(), delta.data(), (int)delta.size(), startPos);
                    if (!logits) {
                        fprintf(stderr, "错误: prefill 失败（pos %d + %zu）\n", startPos, delta.size());
                        return 1;
                    }
                    cachedIds.insert(cachedIds.end(), delta.begin(), delta.end());
                    prefillCount = delta.size();
                } else {
                    fvReset(ctx.get());
                    logits = fvPrefill(ctx.get(), full.data(), (int)full.size(), 0);
                    if (!logits) {
                        fprintf(stderr, "错误: prefill 失败（%zu tokens）\n", full.size());
                        return 1;
                    }
                    cachedIds = full;
                    prefillCount = full.size();
                }
                pos = fvPast(ctx.get());
                cacheValid = true;
                auto tgPre = std::chrono::steady_clock::now();
                printf("%s> ", chatName.c_str());
                fflush(stdout);
                std::string answer;
                std::vector<int> answerIds;
                int gen = 0;
                for (int n = 0; n < maxTokens && pos < nCtx; n++) {
                    int nextId = sampleToken(logits, vocabSize, temp, topK, topP, chatRng);
                    if (nextId == stopId || nextId == eotId) break;
                    if (fvIsSpecialId(ctx.get(), nextId) != 1) {
                        std::string piece = decodeIds(ctx.get(), std::vector<int>{nextId}, 1);
                        fwrite(piece.data(), 1, piece.size(), stdout);
                        fflush(stdout);
                        answer += piece;
                    }
                    gen++;
                    logits = fvForward(ctx.get(), nextId, pos);
                    if (!logits) {
                        fprintf(stderr, "错误: forward 失败（pos %d）\n", pos);
                        return 1;
                    }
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

        // Assemble input: default ChatML template (consistent with our model SFT)
        std::string full = prompt;
        if (!rawMode && imStartId >= 0 && imEndId >= 0) {
            full.clear();
            if (systemOverrideSet) {
                full += "<|im_start|>system\n" + systemOverride + "<|im_end|>\n";
            }
            full += "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        }
        std::vector<int> ids = encodeText(ctx.get(), full, 1);
        if (ids.empty()) {
            fprintf(stderr, "分词结果为空\n");
            return 1;
        }
        if ((int)ids.size() >= nCtx) {
            fprintf(stderr, "输入过长: %zu tokens >= ctx %d，请增大 --ctx\n", ids.size(), nCtx);
            return 1;
        }

        fvReset(ctx.get());
        auto tg0 = std::chrono::steady_clock::now();
        // Batch prefill: transformer body for every prompt token, lm_head
        // projected once at the end (see fvPrefill).
        const float* logits = fvPrefill(ctx.get(), ids.data(), (int)ids.size(), 0);
        if (!logits) {
            fprintf(stderr, "错误: prefill 失败\n");
            return 1;
        }
        int pos = fvPast(ctx.get());
        auto tgPre = std::chrono::steady_clock::now();
        if (fprintf(stderr, "[prompt] %zu tokens encoded\n", ids.size()) < 0) return 1;

        std::mt19937_64 rng(seed);
        const int stopEnd = (!rawMode) ? imEndId : -1;
        int gen = 0;
        if (specK > 0 && temp > 0.f) {
            fprintf(stderr, "[spec] --speculative 需要贪心解码（--temp 0），已禁用投机\n");
            specK = 0;
        }
        if (specK > 0) {
            // P4 speculative decoding: dynamic session n-gram drafter (+ an
            // optional offline table), batched greedy verification through
            // fvSpecVerify and prefix rollback through fvSpecRollback. Output
            // is byte-identical to plain greedy decoding.
            NgramDrafter drafter;
            for (int id : ids) drafter.push(id);
            OfflineNgramTable offline;
            if (!ngramTablePath.empty() && !offline.load(ngramTablePath)) {
                fprintf(stderr, "错误: 无法加载 n-gram 表: %s\n", ngramTablePath.c_str());
                return 1;
            }
            auto greedyArgmax = [&](const float* lg) {
                int best = 0;
                float bv = lg[0];
                for (int i = 1; i < vocabSize; i++) {
                    if (lg[i] > bv) {
                        bv = lg[i];
                        best = i;
                    }
                }
                return best;
            };
            long long specCycles = 0, specDrafted = 0, specAccepted = 0;
            while (gen < maxTokens && pos < nCtx) {
                const int greedy0 = greedyArgmax(logits);
                std::vector<int> drafts = drafter.draft(specK);
                if ((int)drafts.size() < specK && offline.loaded()) {
                    std::vector<int> seedHist = drafter.history();
                    seedHist.insert(seedHist.end(), drafts.begin(), drafts.end());
                    std::vector<int> extra = offline.draft(seedHist, specK - (int)drafts.size());
                    drafts.insert(drafts.end(), extra.begin(), extra.end());
                }
                // Pre-check: if the first draft already misses the greedy
                // argmax, a verify cycle would be wasted work.
                if (!drafts.empty() && drafts[0] != greedy0) drafts.clear();
                if (drafts.empty()) {
                    int nextId = greedy0;
                    if (std::getenv("FIMBULVETR_SPEC_TRACE"))
                        fprintf(stderr, "[trace] tok pos=%d id=%d (plain)\n", pos, nextId);
                    if (nextId == stopEnd || nextId == eotId) break;
                    if (fvIsSpecialId(ctx.get(), nextId) != 1) {
                        std::string piece = decodeIds(ctx.get(), std::vector<int>{nextId}, 1);
                        fwrite(piece.data(), 1, piece.size(), stdout);
                        fflush(stdout);
                    }
                    gen++;
                    logits = fvForward(ctx.get(), nextId, pos);
                    if (!logits) {
                        fprintf(stderr, "错误: forward 失败（pos %d）\n", pos);
                        return 1;
                    }
                    pos++;
                    drafter.push(nextId);
                    continue;
                }
                // Batched verify of the whole draft batch (PLE-style prefetch
                // of the draft tokens' embedding rows first; pure hint).
                (void)fvPrefetchTokens(ctx.get(), drafts.data(), (int)drafts.size());
                (void)fvSpecSnapshot(ctx.get());
                std::vector<int> argm(drafts.size(), 0);
                const float* lgLast = fvSpecVerify(ctx.get(), drafts.data(), (int)drafts.size(), pos, argm.data());
                if (!lgLast) {
                    fprintf(stderr, "错误: fvSpecVerify 失败（pos %d）\n", pos);
                    return 1;
                }
                specCycles++;
                specDrafted += (long long)drafts.size();
                // Greedy acceptance: drafts[i] survives iff it equals the
                // greedy prediction for its position (greedy0 for i == 0,
                // argm[i-1] afterwards).
                int a = 0;
                int pred = greedy0;
                while (a < (int)drafts.size() && drafts[(size_t)a] == pred) {
                    pred = argm[(size_t)a];
                    a++;
                }
                if (std::getenv("FIMBULVETR_SPEC_DEBUG")) {
                    // Cross-check the batched verify argmax against sequential
                    // forwards of the same drafts (state restored afterwards).
                    fvSpecRollback(ctx.get(), pos);
                    int p2 = pos;
                    bool bad = false;
                    for (int i = 0; i < (int)drafts.size(); i++) {
                        const float* lg = fvForward(ctx.get(), drafts[(size_t)i], p2);
                        int am = 0;
                        float bv = lg[0];
                        for (int v = 1; v < vocabSize; v++) {
                            if (lg[v] > bv) {
                                bv = lg[v];
                                am = v;
                            }
                        }
                        if (am != argm[(size_t)i]) {
                            fprintf(stderr, "[specdbg] pos+%d batch argm=%d seq argm=%d\n", i, argm[(size_t)i], am);
                            bad = true;
                            break;
                        }
                        p2++;
                    }
                    if (!bad) {
                        // Sequential-row state probe: forward the bonus token on
                        // top of sequentially-written KV rows; compare with the
                        // next cycle's greedy0 (which reads batch-written rows).
                        const int predTok = argm.back();
                        const float* lg2 = fvForward(ctx.get(), predTok, p2);
                        int am2 = 0;
                        float bv2 = lg2[0];
                        for (int v = 1; v < vocabSize; v++) {
                            if (lg2[v] > bv2) {
                                bv2 = lg2[v];
                                am2 = v;
                            }
                        }
                        fprintf(stderr, "[specdbg] seqNext pos=%d pred=%d argmax=%d\n", p2, predTok, am2);
                    }
                    fvSpecRollback(ctx.get(), pos);
                    if (bad) return 3;
                }
                specAccepted += a;
                if (std::getenv("FIMBULVETR_SPEC_TRACE")) {
                    fprintf(stderr, "[trace] cycle pos=%d a=%d pred=%d drafts:", pos, a, pred);
                    for (int d : drafts) fprintf(stderr, " %d", d);
                    fprintf(stderr, "\n");
                }
                bool stopNow = false;
                for (int i = 0; i < a && gen < maxTokens; i++) {
                    const int t = drafts[(size_t)i];
                    if (t == stopEnd || t == eotId) {
                        stopNow = true;
                        break;
                    }
                    if (fvIsSpecialId(ctx.get(), t) != 1) {
                        std::string piece = decodeIds(ctx.get(), std::vector<int>{t}, 1);
                        fwrite(piece.data(), 1, piece.size(), stdout);
                    }
                    gen++;
                    drafter.push(t);
                }
                if (stopNow) break;
                if (gen >= maxTokens) break;
                if (pred == stopEnd || pred == eotId) break; // resolved token is a stop
                if (a < (int)drafts.size()) {
                    // Rejection: rewind the cache and GDN state to the accepted
                    // prefix, then re-forward from the resolved token.
                    fvSpecRollback(ctx.get(), pos + a);
                }
                if (fvIsSpecialId(ctx.get(), pred) != 1) {
                    std::string piece = decodeIds(ctx.get(), std::vector<int>{pred}, 1);
                    fwrite(piece.data(), 1, piece.size(), stdout);
                }
                gen++;
                logits = fvForward(ctx.get(), pred, pos + a);
                if (!logits) {
                    fprintf(stderr, "错误: forward 失败（pos %d）\n", pos + a);
                    return 1;
                }
                pos += a + 1;
                drafter.push(pred);
            }
            printf("\n");
            auto tg1 = std::chrono::steady_clock::now();
            double preSec = std::chrono::duration<double>(tgPre - tg0).count();
            double decSec = std::chrono::duration<double>(tg1 - tgPre).count();
            double sec = std::chrono::duration<double>(tg1 - tg0).count();
            fprintf(stderr,
                    "[gen] prompt=%zu prefill=%.2fs gen=%d decode=%.2fs %.2f tok/s total=%.2fs\n"
                    "[spec] cycles=%lld drafted=%lld accepted=%lld (%.1f%%)\n",
                    ids.size(), preSec, gen, decSec, decSec > 0 ? (double)gen / decSec : 0.0, sec, specCycles,
                    specDrafted, specAccepted, specDrafted > 0 ? 100.0 * (double)specAccepted / (double)specDrafted : 0.0);
            return 0;
        }
        for (int n = 0; n < maxTokens && pos < nCtx; n++) {
            int nextId = sampleToken(logits, vocabSize, temp, topK, topP, rng);
            if (std::getenv("FIMBULVETR_SPEC_TRACE")) fprintf(stderr, "[trace] tok pos=%d id=%d\n", pos, nextId);
            if (nextId == stopEnd || nextId == eotId) break;
            if (fvIsSpecialId(ctx.get(), nextId) != 1) {
                std::string piece = decodeIds(ctx.get(), std::vector<int>{nextId}, 1);
                fwrite(piece.data(), 1, piece.size(), stdout);
                fflush(stdout);
            }
            gen++;
            logits = fvForward(ctx.get(), nextId, pos);
            if (!logits) {
                fprintf(stderr, "错误: forward 失败（pos %d）\n", pos);
                return 1;
            }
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
