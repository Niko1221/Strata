#pragma once
// Zero-dependency C++20 GGUF v3 Reader for Strata Engram Bridge weights (BF16 / F32).
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::d4q4 {

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // ggml order: dims[0] = innermost
    uint32_t ggml_type = 0;     // 0=F32, 30=BF16
    uint64_t rel_offset = 0;
    uint64_t nbytes() const noexcept {
        uint64_t elems = 1;
        for (uint64_t d : dims) elems *= d;
        const uint64_t bpe = (ggml_type == 30) ? 2ULL : 4ULL;
        return elems * bpe;
    }
};

class GgufV3Reader {
public:
    explicit GgufV3Reader(const std::string& path) : path_(path) {
        std::ifstream fp(path, std::ios::binary);
        if (!fp) throw std::runtime_error("Cannot open GGUF: " + path);

        char magic[4]{};
        fp.read(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Invalid GGUF magic");
        const uint32_t ver = read_pod<uint32_t>(fp);
        if (ver != 3) throw std::runtime_error("Expected GGUF v3");
        const uint64_t n_tensors = read_pod<uint64_t>(fp);
        const uint64_t n_kv = read_pod<uint64_t>(fp);

        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = read_str(fp);
            const uint32_t vtype = read_pod<uint32_t>(fp);
            skip_or_store_kv(fp, key, vtype);
        }

        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensorInfo info;
            info.name = read_str(fp);
            const uint32_t nd = read_pod<uint32_t>(fp);
            info.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) info.dims[d] = read_pod<uint64_t>(fp);
            info.ggml_type = read_pod<uint32_t>(fp);
            info.rel_offset = read_pod<uint64_t>(fp);
            tensors_.emplace(info.name, std::move(info));
        }

        const uint64_t pos = static_cast<uint64_t>(fp.tellg());
        data_start_ = (pos + 31ULL) & ~31ULL;
    }

    const GgufTensorInfo& tensor(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("Missing GGUF tensor: " + name);
        return it->second;
    }

    std::vector<uint8_t> read_tensor_bytes(const std::string& name) const {
        const auto& info = tensor(name);
        std::vector<uint8_t> buf(static_cast<size_t>(info.nbytes()));
        std::ifstream fp(path_, std::ios::binary);
        fp.seekg(static_cast<std::streamoff>(data_start_ + info.rel_offset));
        fp.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!fp) throw std::runtime_error("Failed reading tensor bytes: " + name);
        return buf;
    }

    float get_f32(const std::string& key, float fallback = 0.0f) const {
        auto it = f32_kv_.find(key);
        return (it != f32_kv_.end()) ? it->second : fallback;
    }

    size_t num_tensors() const noexcept { return tensors_.size(); }

private:
    template <typename T>
    static T read_pod(std::ifstream& fp) {
        T v{};
        fp.read(reinterpret_cast<char*>(&v), sizeof(T));
        return v;
    }

    static std::string read_str(std::ifstream& fp) {
        const uint64_t len = read_pod<uint64_t>(fp);
        std::string s(static_cast<size_t>(len), '\0');
        fp.read(s.data(), static_cast<std::streamsize>(len));
        return s;
    }

    void skip_or_store_kv(std::ifstream& fp, const std::string& key, uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: (void)read_pod<uint8_t>(fp); break;
            case 2: case 3: (void)read_pod<uint16_t>(fp); break;
            case 4: case 5: (void)read_pod<uint32_t>(fp); break;
            case 6: f32_kv_[key] = read_pod<float>(fp); break;
            case 8: (void)read_str(fp); break;
            case 10: case 11: case 12: (void)read_pod<uint64_t>(fp); break;
            default: throw std::runtime_error("Unsupported GGUF KV type in reader");
        }
    }

    std::string path_;
    uint64_t data_start_ = 0;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;
    std::unordered_map<std::string, float> f32_kv_;
};

} // namespace strata::d4q4
