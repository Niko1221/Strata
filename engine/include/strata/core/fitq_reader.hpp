// include/strata/core/fitq_reader.hpp - FITQ v1 container reader (FORMAT.md).
//
// Reads a `.fitq` file via mmap: 16-byte binary header ("FITQ", version=1, header_len, flags),
// UTF-8 JSON tensor catalog, and 64-byte-aligned binary payload where every part offset is
// relative to `payload_base = (16 + header_len + 63) & ~63`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {

enum class FitqKind : uint8_t {
    Unknown = 0,
    Exact,
    Packed,
    Plain8,
    Int8Row,
    Signs,
};

/// Matches TensorFold / fitq_common.cuh code ids 0..7.
enum class FitqCode : uint8_t {
    T2 = 0,
    T2p5 = 1,
    T3 = 2,
    T3p5 = 3,
    T4 = 4,
    T5 = 5,
    T6 = 6,
    Plain8 = 7,
};

inline uint32_t fitq_code_words(FitqCode c) {
    switch (c) {
        case FitqCode::T2: return 16;
        case FitqCode::T2p5: return 20;
        case FitqCode::T3: return 24;
        case FitqCode::T3p5: return 28;
        case FitqCode::T4: return 32;
        case FitqCode::T5: return 40;
        case FitqCode::T6: return 48;
        case FitqCode::Plain8: return 64;
    }
    return 0;
}

inline int32_t fitq_code_centre256(FitqCode c) {
    switch (c) {
        case FitqCode::T2:
        case FitqCode::T2p5:
        case FitqCode::T3: return 32347;
        case FitqCode::T3p5: return 5376;
        case FitqCode::T4: return 7296;
        case FitqCode::T5: return 29312;
        case FitqCode::T6: return 28800;
        case FitqCode::Plain8: return 32768;
    }
    return 0;
}

inline float fitq_code_centre(FitqCode c) {
    return static_cast<float>(fitq_code_centre256(c)) / 256.0f;
}

inline uint32_t fitq_rows128(uint32_t n) { return ((n + 127u) / 128u) * 128u; }
inline uint32_t fitq_row_pitch(uint32_t k) { return ((k + 63u) / 64u) * 64u; }

/// Kernel warp-tile repacked byte size for an [n, k] matrix of `code`.
inline size_t fitq_repacked_bytes(FitqCode code, uint32_t n, uint32_t k) {
    return static_cast<size_t>(fitq_rows128(n) / 128u) * static_cast<size_t>((k + 63u) / 64u) *
           static_cast<size_t>(fitq_code_words(code)) * 32u * 4u;
}

struct FitqPart {
    uint64_t offset = 0;  ///< relative to payload_base
    uint64_t size = 0;
    bool present() const { return size > 0; }
};

struct FitqTensor {
    std::string name;
    FitqKind kind = FitqKind::Unknown;
    FitqCode code = FitqCode::Plain8;
    std::string dtype;    ///< "BF16", "F32", "F16", "I64", ...
    std::string role;
    std::string sign_in;  ///< name of kind=="signs" tensor (empty if none)
    int32_t layer = -1;
    uint32_t rot_in = 1;
    uint32_t rot_out = 1;
    double unit = 1.0;    ///< 1.0 for plain8; record.unit for packed
    std::vector<int64_t> shape;
    // Named binary parts (at most 3-4 per tensor)
    FitqPart data;
    FitqPart streams;
    FitqPart u8;
    FitqPart s_row;
    FitqPart out_signs;
    FitqPart scale;
    FitqPart bits;
};

class FitqFile {
public:
    FitqFile() = default;
    ~FitqFile();
    FitqFile(const FitqFile&) = delete;
    FitqFile& operator=(const FitqFile&) = delete;
    FitqFile(FitqFile&& o) noexcept;
    FitqFile& operator=(FitqFile&& o) noexcept;

    bool open(const std::string& path, std::string& err);
    void close();

    bool is_open() const { return base_ != nullptr; }
    const std::string& path() const { return path_; }
    uint32_t version() const { return version_; }
    uint64_t file_size() const { return file_size_; }
    uint64_t payload_base() const { return payload_base_; }

    const FitqTensor* find(const std::string& name) const;
    const std::unordered_map<std::string, FitqTensor>& tensors() const { return tensors_; }

    /// Pointer to a binary part inside the mmap, validated against file bounds.
    const uint8_t* part_ptr(const FitqPart& p, std::string& err) const;

private:
    std::string path_;
#ifdef _WIN32
    void* win_file_ = nullptr;
    void* win_map_ = nullptr;
#else
    int fd_ = -1;
#endif
    const uint8_t* base_ = nullptr;
    uint64_t file_size_ = 0;
    uint64_t payload_base_ = 0;
    uint32_t version_ = 0;
    std::unordered_map<std::string, FitqTensor> tensors_;
};

/// GDN 32-head permutation: gguf_head j reads hf_head fitq_gdn_perm(j).
inline int fitq_gdn_perm(int j) { return (j < 16) ? (2 * j) : (2 * (j - 16) + 1); }

}  // namespace strata::core
