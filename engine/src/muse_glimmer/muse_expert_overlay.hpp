#pragma once
#ifdef _WIN32
#include "strata/artifact/gguf_reader.hpp"
#include "direct_read.hpp"
#include <bcrypt.h>
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _MSC_VER
#pragma comment(lib, "bcrypt.lib")
#endif

namespace strata::muse_glimmer::expert_overlay {

// Version 1 of muse_q8_overlay.py is specific to this single-file, all-active
// conversion. Its digest identifies the conversion. We do not rehash the base.
inline constexpr uint64_t source_bytes = 29'618'511'808ull;
inline constexpr char source_sha[] = "6d8dd38f476e2647cb8b5cb354e76758747fdefd227cdbf57ae13095835b0d1c";
inline constexpr uint64_t stack_bytes = 6656ull * 4992 * 4 / 32 * 34;
inline constexpr size_t header_limit = 16 * 1024;  // 9 metadata records and at most 156 directory entries

inline void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error("Muse expert overlay: " + reason);
}

struct Identity {
    std::string file_id;
    uint64_t mtime;
};

inline Identity identity(HANDLE source) {
    FILE_ID_INFO id{};
    FILE_BASIC_INFO basic{};
    require(GetFileInformationByHandleEx(source, FileIdInfo, &id, sizeof id) &&
            GetFileInformationByHandleEx(source, FileBasicInfo, &basic, sizeof basic),
            "cannot read the source file identity");
    uint64_t index = 0, high = 0;
    std::memcpy(&index, id.FileId.Identifier, sizeof index);
    std::memcpy(&high, id.FileId.Identifier + sizeof index, sizeof high);
    require(index && !high, "expected a 64-bit source file index");
    // The splitter records the low 32 bits of st_dev and the NTFS file index.
    char label[26]{};
    std::snprintf(label, sizeof label, "%08x-%016llx", static_cast<unsigned>(id.VolumeSerialNumber),
                  static_cast<unsigned long long>(index));
    return {label, static_cast<uint64_t>(basic.LastWriteTime.QuadPart)};
}

inline std::vector<int64_t> parse_layers(const std::string& text) {
    std::vector<int64_t> layers;
    const auto* p = text.data();
    const auto* end = p + text.size();
    while (p < end) {
        int64_t n = 0;
        const auto [next, ec] = std::from_chars(p, end, n);
        require(ec == std::errc{} && *p >= '0' && *p <= '9' && n >= 0 && n < 52 &&
                (*p != '0' || next == p + 1) && (layers.empty() || n > layers.back()),
                "expected distinct layers in ascending order, 0..51");
        layers.push_back(n);
        if (next == end) break;
        require(*next == ',' && next + 1 != end, "invalid layer separator");
        p = next + 1;
    }
    require(!layers.empty(), "empty layer list");
    return layers;
}

// BorrowedFile parses the shared mapping without a header limit. First validate
// the exact wire format using a bounded prefix so even a damaged length/count
// cannot drive allocations or reads into the payload. No model data is copied.
inline std::vector<int64_t> validate_header(std::span<const uint8_t> prefix, uint64_t bytes,
                                           const Identity& source, const std::vector<TensorInfo>& base) {
    Cursor c(prefix.data(), std::min(prefix.size(), header_limit));
    require(c.read<uint32_t>() == 0x46554747 && c.read<uint32_t>() == 3, "expected GGUF v3");
    const uint64_t count = c.read<uint64_t>();
    require(count >= 3 && count <= 156 && count % 3 == 0 && c.read<uint64_t>() == 9, "invalid header counts");
    auto key = [&](const char* name, MetaType type) {
        require(c.str() == name && c.read<uint32_t>() == static_cast<uint32_t>(type),
                std::string("wrong metadata key or type for ") + name);
    };
    key("general.architecture", MetaType::STRING);
    require(c.str() == "muse-glimmer", "wrong architecture");
    key("general.alignment", MetaType::U32);
    require(c.read<uint32_t>() == 32, "wrong alignment");
    key("strata.muse.overlay.version", MetaType::U32);
    require(c.read<uint32_t>() == 1, "unsupported version");
    key("strata.muse.overlay.source_sha256", MetaType::STRING);
    require(c.str() == source_sha, "wrong source conversion digest");
    key("strata.muse.overlay.source_bytes", MetaType::U64);
    require(c.read<uint64_t>() == source_bytes, "wrong source size");
    key("strata.muse.overlay.layers", MetaType::STRING);
    auto layers = parse_layers(c.str());
    require(count == 3 * layers.size(), "need three stacks per selected layer");
    key("strata.muse.overlay.source_file_id", MetaType::STRING);
    require(c.str() == source.file_id, "source file ID changed");
    key("strata.muse.overlay.source_mtime", MetaType::U64);
    require(c.read<uint64_t>() == source.mtime, "source modification time changed");
    key("strata.muse.overlay.overlay_bytes", MetaType::U64);
    require(c.read<uint64_t>() == bytes, "wrong file length");

    std::map<std::string, std::vector<uint64_t>> wanted;
    for (auto layer : layers) {
        const auto stem = "blk." + std::to_string(layer) + ".ffn_";
        wanted[stem + "gate_exps.weight"] = {6656, 4992, 4};
        wanted[stem + "up_exps.weight"] = {6656, 4992, 4};
        wanted[stem + "down_exps.weight"] = {4992, 6656, 4};
    }
    // The conversion and the splitter both emit entries in source offset order.
    uint64_t payload = 0;
    for (const auto& t : base) {
        auto it = wanted.find(t.name);
        if (it == wanted.end()) continue;
        require(t.type == 8 && t.shape == it->second && c.str() == t.name && c.read<uint32_t>() == 3,
                "missing, misplaced or incompatible stack " + t.name);
        for (const auto dim : t.shape) require(c.read<uint64_t>() == dim, "wrong dimensions for " + t.name);
        require(c.read<uint32_t>() == 8 && c.read<uint64_t>() == payload, "wrong type or offset for " + t.name);
        payload += stack_bytes;
        wanted.erase(it);
    }
    require(wanted.empty(), "missing source expert stack");
    while (c.pos() % 32) require(c.read<uint8_t>() == 0, "nonzero header padding");
    require(c.pos() + payload == bytes, "truncated or trailing data");
    return layers;
}

inline void validate_hashes(const std::string& hashes, size_t count) {
    require(hashes.size() == 64 * count && hashes.find_first_not_of("0123456789abcdef") == std::string::npos,
            "expected one lowercase SHA-256 per stack in .gguf.sha256");
}

class Sha256 {
    BCRYPT_ALG_HANDLE algorithm_ = nullptr;
    BCRYPT_HASH_HANDLE hash_ = nullptr;
public:
    Sha256() {
        require(BCryptOpenAlgorithmProvider(&algorithm_, BCRYPT_SHA256_ALGORITHM, nullptr, 0) >= 0,
                "cannot open Windows SHA-256 provider");
        if (BCryptCreateHash(algorithm_, &hash_, nullptr, 0, nullptr, 0, 0) < 0) {
            BCryptCloseAlgorithmProvider(algorithm_, 0);
            throw std::runtime_error("Muse expert overlay: cannot initialize SHA-256");
        }
    }
    Sha256(const Sha256&) = delete;
    Sha256& operator=(const Sha256&) = delete;
    ~Sha256() {
        BCryptDestroyHash(hash_);
        BCryptCloseAlgorithmProvider(algorithm_, 0);
    }
    void add(uint8_t* data, DWORD count) {
        require(BCryptHashData(hash_, data, count, 0) >= 0, "SHA-256 update failed");
    }
    std::string finish() {
        uint8_t bytes[32]{};
        require(BCryptFinishHash(hash_, bytes, sizeof bytes, 0) >= 0, "SHA-256 finalization failed");
        constexpr char hex[] = "0123456789abcdef";
        std::string result;
        result.reserve(64);
        for (auto b : bytes) {
            result.push_back(hex[b >> 4]);
            result.push_back(hex[b & 15]);
        }
        return result;
    }
};

struct Stack {
    const TensorInfo* tensor;
    std::string expected;
    bool verified = false;

    template<class Consumer>
    void transfer(DirectRead& reader, HANDLE handle, uint64_t start, size_t at, size_t count, const Consumer& sink) {
        require(!verified && !at && count == tensor_payload_bytes(*tensor) && count,
                "expected a single full upload of " + tensor->name);
        Sha256 digest;
        reader.visit(handle, start + tensor->offset, count, [&](uint8_t* p, DWORD n) {
            digest.add(p, n);
            sink(p, n);
        });
        require(digest.finish() == expected, "SHA-256 mismatch for " + tensor->name);
        verified = true;
    }
};

class Overlay {
    std::unique_ptr<GgufFile> file_;
    std::map<std::string, Stack> stacks_;
    std::vector<int64_t> layers_;
    std::mutex transfer_;
public:
    Overlay(const GgufModel& model, const core::ModelGeometry& g, const std::string& path,
            HANDLE overlay, HANDLE sidecar, DirectRead& reader) {
        const auto& source = model.meta();
        require(model.size() == 1 && source.file_size() == source_bytes && source.alignment() == 32 &&
                g.family == ModelFamily::MuseGlimmer && g.n_layers == 52 && g.n_embd == 6656 &&
                g.n_ff == 4992 && g.n_expert == 4 && g.n_expert_used == 4, "expected the Q8_0 MoE-4 source");
        uint64_t cursor = 0;
        for (const auto& t : source.tensors()) {
            const uint64_t n = tensor_payload_bytes(t);
            require(t.offset == cursor && n && n % 32 == 0 && model.in_bounds(t, 0),
                    "invalid source tensor layout for " + t.name);
            cursor += n;
        }
        require(cursor == source.file_size() - source.data_start(), "wrong source payload length");
        const auto id = identity(source.native_file());
        LARGE_INTEGER length{};
        require(GetFileSizeEx(overlay, &length) && length.QuadPart > 0, "cannot read overlay size");
        const auto bytes = static_cast<uint64_t>(length.QuadPart);
        reader.visit(overlay, 0, header_limit, [&](const uint8_t* data, size_t size) {
            layers_ = validate_header({data, size}, bytes, id, source.tensors());
        });
        file_ = std::make_unique<GgufFile>(path, GgufFile::BorrowedFile{overlay});
        const auto& tensors = file_->tensors();
        const size_t expected = 64 * tensors.size();
        require(GetFileSizeEx(sidecar, &length) && length.QuadPart == static_cast<LONGLONG>(expected),
                "wrong .gguf.sha256 size");
        std::string hashes;
        reader.visit(sidecar, 0, expected, [&](const uint8_t* data, size_t size) {
            hashes.append(reinterpret_cast<const char*>(data), size);
        });
        validate_hashes(hashes, tensors.size());
        for (size_t i = 0; i < tensors.size(); ++i)
            stacks_.emplace(tensors[i].name, Stack{&tensors[i], hashes.substr(i * 64, 64)});
    }
    const std::vector<int64_t>& layers() const { return layers_; }
    const GgufFile& file() const { return *file_; }
    Stack* find(const std::string& name) {
        auto it = stacks_.find(name);
        return it == stacks_.end() ? nullptr : &it->second;
    }
    template<class Consumer>
    void upload(DirectRead& reader, Stack& stack, size_t at, size_t count, const Consumer& sink) {
        std::lock_guard<std::mutex> lock(transfer_);
        stack.transfer(reader, file_->native_file(), file_->data_start(), at, count, sink);
    }
    void finish() {
        std::lock_guard<std::mutex> lock(transfer_);
        for (const auto& [name, stack] : stacks_)
            require(stack.verified, "skipped upload of " + name);
        std::fprintf(stderr, "Muse expert overlay: verified %zu Q8_0 stacks during upload\n", stacks_.size());
    }
};

}  // namespace strata::muse_glimmer::expert_overlay
#endif
