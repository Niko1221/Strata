// engine/src/universal_gguf/universal_dflash2.hpp
// DFlash2 block-diffusion drafter for the universal runner (GLM-5.4 and friends).
//
// Loads a DF2P pack ("DF2P", u32 version, u32 index length, a space-padded text index of
// "cfg <key> <value>" / "t <name> <dtype> <rows> <cols> <offset> <bytes>" lines, then the
// tensors, each 256-byte aligned — the format tools/dflash2_pack.py writes; the GLM-5.4
// drafter packs with tools/dflash2_pack_glm54.py). The drafter is a small Qwen3-style
// decoder (5 layers, GQA, sliding window, dynamic convolutions) that reads FIVE tapped
// hidden states of the target (fc.weight [hidden, taps*hidden] mixes them) and drafts a
// block of `block` tokens per round; the target then verifies greedily.
//
// This module owns: the pack file (mmap'd), the weight set (kept quantized; GEMV through
// the universal quant layer), and the draft-state machine's host side. The drafter's GPU
// forward reuses the existing kernels (rmsnorm / silu_mul / rope / attention) — same
// primitives the target runs.
#pragma once

#include "universal_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::universal {

class Df2Pack {
public:
    bool open(const std::string& path, std::string& err);
    bool valid() const noexcept { return valid_; }

    // cfg values (parsed from the index; all strings, caller converts)
    bool cfg_int(const char* key, int64_t& out) const;
    bool cfg_float(const char* key, float& out) const;
    std::vector<int64_t> cfg_int_list(const char* key) const;
    std::string cfg_str(const char* key, const std::string& def = "") const;

    struct Tensor {
        std::string name;
        std::string dtype;   // "q8_0" | "q4_0" | "f32" | "bf16"
        int64_t rows = 0;    // leading dims folded: [out][in] -> rows=out
        int64_t cols = 0;
        uint64_t offset = 0; // relative to the end of the padded index
        uint64_t bytes = 0;
    };

    const Tensor* tensor(const std::string& name) const {
        const auto it = index_.find(name);
        return it == index_.end() ? nullptr : &it->second;
    }
    const uint8_t* data(const Tensor& t) const {
        return base_ + index_pad_end_ + t.offset;
    }
    // quant row bytes for a tensor (32-value blocks: q8_0 34, q4_0 18; f32 4B, bf16 2B flat)
    size_t row_bytes(const Tensor& t) const;

private:
    bool valid_ = false;
    std::unordered_map<std::string, std::string> cfg_;
    std::unordered_map<std::string, Tensor> index_;
    uint8_t* base_ = nullptr;
    uint64_t index_pad_end_ = 0;
    uint64_t file_size_ = 0;
#ifdef _WIN32
    HANDLE file_ = nullptr;
    HANDLE map_ = nullptr;
#else
    int fd_ = -1;
    void* map_ = nullptr;
#endif
};

inline bool Df2Pack::open(const std::string& path, std::string& err) {
#ifdef _WIN32
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        char sysmsg[256] = {};
        FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM, nullptr, GetLastError(), 0,
                       sysmsg, sizeof sysmsg, nullptr);
        err = "cannot open " + path + " (" + sysmsg + ")";
        return false;
    }
    LARGE_INTEGER sz;
    GetFileSizeEx(f, &sz);
    file_size_ = static_cast<uint64_t>(sz.QuadPart);
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { CloseHandle(f); err = "CreateFileMapping failed"; return false; }
    base_ = static_cast<uint8_t*>(MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0));
    if (!base_) { CloseHandle(m); CloseHandle(f); err = "MapViewOfFile failed"; return false; }
    file_ = f;
    map_ = m;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + path; return false; }
    off_t sz = lseek(fd, 0, SEEK_END);
    file_size_ = static_cast<uint64_t>(sz);
    void* p = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) { ::close(fd); err = "mmap failed"; return false; }
    base_ = static_cast<uint8_t*>(p);
    fd_ = fd;
#endif
    if (file_size_ < 12 || std::memcmp(base_, "DF2P", 4) != 0) {
        err = "not a DF2P pack: " + path;
        return false;
    }
    uint32_t version = 0, index_len = 0;
    std::memcpy(&version, base_ + 4, 4);
    std::memcpy(&index_len, base_ + 8, 4);
    if (version != 1) { err = "unsupported DF2P version"; return false; }
    const char* idx = reinterpret_cast<const char*>(base_ + 12);
    std::string text(idx, index_len);
    uint64_t pos = 12 + index_len;
    index_pad_end_ = (pos + 4095) & ~4095ull;
    for (const auto& line : [](const std::string& s) {
             std::vector<std::string> out;
             size_t i = 0;
             while (i < s.size()) {
                 size_t j = s.find('\n', i);
                 if (j == std::string::npos) j = s.size();
                 if (j > i) out.push_back(s.substr(i, j - i));
                 i = j + 1;
             }
             return out;
         }(text)) {
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        const std::string tag = line.substr(0, sp);
        if (tag == "end") break;
        if (tag == "cfg") {
            const size_t sp2 = line.find(' ', sp + 1);
            if (sp2 == std::string::npos) continue;
            cfg_[line.substr(sp + 1, sp2 - sp - 1)] = line.substr(sp2 + 1);
        } else if (tag == "t") {
            // t <name> <dtype> <rows> <cols> <offset> <bytes>
            Tensor t;
            size_t p2 = sp + 1;
            const auto next = [&](size_t& p) {
                const size_t e = line.find(' ', p);
                const std::string v = (e == std::string::npos) ? line.substr(p) : line.substr(p, e - p);
                p = (e == std::string::npos) ? line.size() : e + 1;
                return v;
            };
            t.name = next(p2);
            t.dtype = next(p2);
            t.rows = std::stoll(next(p2));
            t.cols = std::stoll(next(p2));
            t.offset = std::stoull(next(p2));
            t.bytes = std::stoull(next(p2));
            index_[t.name] = t;
        }
    }
    valid_ = true;
    return true;
}

inline size_t Df2Pack::row_bytes(const Tensor& t) const {
    if (t.dtype == "q8_0") return static_cast<size_t>((t.cols / 32) * 34);
    if (t.dtype == "q4_0") return static_cast<size_t>((t.cols / 32) * 18);
    if (t.dtype == "f32") return static_cast<size_t>(t.cols * 4);
    if (t.dtype == "bf16") return static_cast<size_t>(t.cols * 2);
    return 0;
}

inline bool Df2Pack::cfg_int(const char* key, int64_t& out) const {
    const auto it = cfg_.find(key);
    if (it == cfg_.end()) return false;
    out = std::stoll(it->second);
    return true;
}

inline bool Df2Pack::cfg_float(const char* key, float& out) const {
    const auto it = cfg_.find(key);
    if (it == cfg_.end()) return false;
    out = std::stof(it->second);
    return true;
}

inline std::vector<int64_t> Df2Pack::cfg_int_list(const char* key) const {
    std::vector<int64_t> out;
    const auto it = cfg_.find(key);
    if (it == cfg_.end()) return out;
    const std::string& s = it->second;
    size_t i = 0;
    while (i < s.size()) {
        const size_t j = s.find(',', i);
        const size_t e = (j == std::string::npos) ? s.size() : j;
        if (e > i) out.push_back(std::stoll(s.substr(i, e - i)));
        i = (j == std::string::npos) ? s.size() : j + 1;
    }
    return out;
}

inline std::string Df2Pack::cfg_str(const char* key, const std::string& def) const {
    const auto it = cfg_.find(key);
    return it == cfg_.end() ? def : it->second;
}

}  // namespace strata::universal
