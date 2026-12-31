#pragma once
// engine/src/glimmer/glimmer_gguf.hpp
// Standalone clean-room GGUF v2/v3 reader for strata-glimmer.
// Supports single-file and multi-shard (-NNNNN-of-MMMMM.gguf) layouts with
// mmap and positional pread/file-slice reads and zero external dependencies.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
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
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::glimmer {

// Quantization block geometry: (elements per block, bytes per block).
inline bool qtype_block_geometry(int qtype, int& blck, int& bytes) noexcept {
    switch (qtype) {
    case 0:  blck = 1;   bytes = 4;   return true; // F32
    case 1:  blck = 1;   bytes = 2;   return true; // F16
    case 2:  blck = 32;  bytes = 18;  return true; // Q4_0
    case 3:  blck = 32;  bytes = 20;  return true; // Q4_1
    case 6:  blck = 32;  bytes = 22;  return true; // Q5_0
    case 7:  blck = 32;  bytes = 24;  return true; // Q5_1
    case 8:  blck = 32;  bytes = 34;  return true; // Q8_0
    case 9:  blck = 32;  bytes = 36;  return true; // Q8_1
    case 10: blck = 256; bytes = 84;  return true; // Q2_K
    case 11: blck = 256; bytes = 110; return true; // Q3_K
    case 12: blck = 256; bytes = 144; return true; // Q4_K
    case 13: blck = 256; bytes = 176; return true; // Q5_K
    case 14: blck = 256; bytes = 210; return true; // Q6_K
    case 15: blck = 256; bytes = 292; return true; // Q8_K
    case 16: blck = 256; bytes = 66;  return true; // IQ2_XXS
    case 17: blck = 256; bytes = 74;  return true; // IQ2_XS
    case 18: blck = 256; bytes = 98;  return true; // IQ3_XXS
    case 19: blck = 256; bytes = 50;  return true; // IQ1_S
    case 20: blck = 32;  bytes = 18;  return true; // IQ4_NL
    case 21: blck = 256; bytes = 110; return true; // IQ3_S
    case 22: blck = 256; bytes = 82;  return true; // IQ2_S
    case 23: blck = 256; bytes = 136; return true; // IQ4_XS
    case 24: blck = 1;   bytes = 1;   return true; // I8
    case 29: blck = 256; bytes = 56;  return true; // IQ1_M
    case 30: blck = 1;   bytes = 2;   return true; // BF16
    case 39: blck = 32;  bytes = 17;  return true; // MXFP4
    case 40: blck = 64;  bytes = 36;  return true; // NVFP4 (4 UE4M3 scales + 32 bytes E2M1)
    case 41: blck = 128; bytes = 18;  return true; // Q1_0
    case 42: blck = 64;  bytes = 18;  return true; // Q2_0 (1 FP16 scale + 16 bytes 2-bit quants)
    case 43: blck = 1;   bytes = 1;   return true; // F8_E4M3
    default: blck = 0;   bytes = 0;   return false;
    }
}

inline const char* qtype_name(int qtype) noexcept {
    switch (qtype) {
    case 0:  return "F32";
    case 1:  return "F16";
    case 2:  return "Q4_0";
    case 3:  return "Q4_1";
    case 6:  return "Q5_0";
    case 7:  return "Q5_1";
    case 8:  return "Q8_0";
    case 9:  return "Q8_1";
    case 10: return "Q2_K";
    case 11: return "Q3_K";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 15: return "Q8_K";
    case 16: return "IQ2_XXS";
    case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS";
    case 19: return "IQ1_S";
    case 20: return "IQ4_NL";
    case 21: return "IQ3_S";
    case 22: return "IQ2_S";
    case 23: return "IQ4_XS";
    case 24: return "I8";
    case 29: return "IQ1_M";
    case 30: return "BF16";
    case 39: return "MXFP4";
    case 40: return "NVFP4";
    case 41: return "Q1_0";
    case 42: return "Q2_0";
    case 43: return "F8_E4M3";
    default: return "UNKNOWN";
    }
}

inline size_t qtype_row_bytes(int qtype, int64_t cols) noexcept {
    int blck = 0, bytes = 0;
    if (!qtype_block_geometry(qtype, blck, bytes) || cols < 0 || blck <= 0 || (cols % blck) != 0) {
        return 0;
    }
    const uint64_t blocks = static_cast<uint64_t>(cols / blck);
    if (blocks > std::numeric_limits<size_t>::max() / static_cast<uint64_t>(bytes)) {
        return 0;
    }
    return static_cast<size_t>(blocks) * static_cast<size_t>(bytes);
}

inline uint64_t tensor_payload_bytes(int qtype, const std::vector<uint64_t>& dims) {
    int blck = 0, bpb = 0;
    if (!qtype_block_geometry(qtype, blck, bpb) || blck <= 0) {
        throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(qtype));
    }
    if (dims.empty()) return 0;
    if ((dims[0] % static_cast<uint64_t>(blck)) != 0) {
        throw std::runtime_error("Tensor dim[0]=" + std::to_string(dims[0]) +
                                 " not divisible by block size " + std::to_string(blck) +
                                 " for qtype " + std::to_string(qtype));
    }
    uint64_t row_bytes = (dims[0] / static_cast<uint64_t>(blck)) * static_cast<uint64_t>(bpb);
    uint64_t rows = 1;
    for (size_t i = 1; i < dims.size(); ++i) {
        if (dims[i] == 0) return 0;
        if (rows > std::numeric_limits<uint64_t>::max() / dims[i]) {
            throw std::runtime_error("GGUF tensor element count overflow");
        }
        rows *= dims[i];
    }
    if (row_bytes > 0 && rows > std::numeric_limits<uint64_t>::max() / row_bytes) {
        throw std::runtime_error("GGUF tensor payload byte count overflow");
    }
    return row_bytes * rows;
}

inline bool is_supported_weight_qtype(int qtype) noexcept {
    switch (qtype) {
    case 0:  case 1:  case 2:  case 3:  case 6:  case 7:
    case 8:  case 9:  case 10: case 11: case 12: case 13:
    case 14: case 16: case 17: case 18: case 19: case 20:
    case 21: case 22: case 23: case 29: case 30: case 39:
    case 40: case 42:
        return true;
    default:
        return false;
    }
}

namespace detail {

#ifdef _WIN32
inline std::wstring utf8_to_wide(const std::string& utf8) {
    if (utf8.empty()) return {};
    const int need = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (need <= 0) {
        const int need_acp = MultiByteToWideChar(CP_ACP, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
        if (need_acp <= 0) return {};
        std::wstring out(static_cast<size_t>(need_acp), L'\0');
        MultiByteToWideChar(CP_ACP, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), need_acp);
        return out;
    }
    std::wstring out(static_cast<size_t>(need), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), need);
    return out;
}

inline bool file_exists_utf8(const std::string& path) {
    const std::wstring wp = utf8_to_wide(path);
    if (wp.empty()) return false;
    const DWORD attrs = GetFileAttributesW(wp.c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
}
#else
inline bool file_exists_utf8(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
#endif

// Cross-platform read-only file mapping with positional read fallback.
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile() { close(); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept { swap(o); }
    MappedFile& operator=(MappedFile&& o) noexcept {
        if (this != &o) { close(); swap(o); }
        return *this;
    }

    void swap(MappedFile& o) noexcept {
        std::swap(data_, o.data_);
        std::swap(size_, o.size_);
        std::swap(mapped_, o.mapped_);
#ifdef _WIN32
        std::swap(file_, o.file_);
        std::swap(mapping_, o.mapping_);
#else
        std::swap(fd_, o.fd_);
#endif
    }

    bool open(const std::string& path, bool try_mmap, std::string& err) {
        close();
#ifdef _WIN32
        const std::wstring wp = utf8_to_wide(path);
        if (wp.empty()) { err = "invalid path: " + path; return false; }
        file_ = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            err = "cannot open GGUF file: " + path;
            return false;
        }
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(file_, &fsz) || fsz.QuadPart < 0) {
            err = "cannot stat GGUF file: " + path;
            close();
            return false;
        }
        size_ = static_cast<uint64_t>(fsz.QuadPart);
        if (try_mmap && size_ > 0) {
            mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (mapping_ != nullptr) {
                void* p = MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0);
                if (p != nullptr) {
                    data_ = static_cast<const uint8_t*>(p);
                    mapped_ = true;
                } else {
                    CloseHandle(mapping_);
                    mapping_ = nullptr;
                }
            }
        }
        return true;
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = "cannot open GGUF file: " + path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 0) {
            err = "cannot stat GGUF file: " + path;
            close();
            return false;
        }
        size_ = static_cast<uint64_t>(st.st_size);
        if (try_mmap && size_ > 0) {
            void* p = ::mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_PRIVATE, fd_, 0);
            if (p != MAP_FAILED) {
                data_ = static_cast<const uint8_t*>(p);
                mapped_ = true;
            }
        }
        return true;
#endif
    }

    void close() noexcept {
#ifdef _WIN32
        if (mapped_ && data_) UnmapViewOfFile(data_);
        if (mapping_) CloseHandle(mapping_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
        file_ = INVALID_HANDLE_VALUE;
        mapping_ = nullptr;
#else
        if (mapped_ && data_) ::munmap(const_cast<uint8_t*>(data_), static_cast<size_t>(size_));
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
        data_ = nullptr;
        size_ = 0;
        mapped_ = false;
    }

    bool pread(uint64_t offset, void* dst, size_t nbytes) const {
        if (offset > size_ || nbytes > size_ - offset) return false;
        if (nbytes == 0) return true;
        if (mapped_ && data_) {
            std::memcpy(dst, data_ + offset, nbytes);
            return true;
        }
#ifdef _WIN32
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(nbytes - done, 1u << 28));
            const uint64_t cur = offset + done;
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
            DWORD got = 0;
            if (!ReadFile(file_, out + done, chunk, &got, &ov) || got == 0) return false;
            done += got;
        }
        return true;
#else
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            const ssize_t got = ::pread(fd_, out + done, nbytes - done, static_cast<off_t>(offset + done));
            if (got < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (got == 0) return false;
            done += static_cast<size_t>(got);
        }
        return true;
#endif
    }

    const uint8_t* data() const noexcept { return data_; }
    uint64_t size() const noexcept { return size_; }
    bool is_mapped() const noexcept { return mapped_; }

private:
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
    bool mapped_ = false;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};

} // namespace detail

enum class GgufValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GgufMetaValue {
    GgufValType type = GgufValType::UINT32;
    GgufValType elem_type = GgufValType::UINT32;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<GgufMetaValue> items;

    bool is_num() const noexcept {
        return type == GgufValType::UINT8  || type == GgufValType::INT8   ||
               type == GgufValType::UINT16 || type == GgufValType::INT16  ||
               type == GgufValType::UINT32 || type == GgufValType::INT32  ||
               type == GgufValType::UINT64 || type == GgufValType::INT64  ||
               type == GgufValType::FLOAT32 || type == GgufValType::FLOAT64 ||
               type == GgufValType::BOOL;
    }

    double as_double() const noexcept {
        switch (type) {
        case GgufValType::UINT8:
        case GgufValType::UINT16:
        case GgufValType::UINT32:
        case GgufValType::UINT64:
        case GgufValType::BOOL:
            return static_cast<double>(u);
        case GgufValType::INT8:
        case GgufValType::INT16:
        case GgufValType::INT32:
        case GgufValType::INT64:
            return static_cast<double>(i);
        case GgufValType::FLOAT32:
        case GgufValType::FLOAT64:
            return f;
        default:
            return 0.0;
        }
    }

    uint64_t as_u64() const noexcept {
        switch (type) {
        case GgufValType::UINT8:
        case GgufValType::UINT16:
        case GgufValType::UINT32:
        case GgufValType::UINT64:
        case GgufValType::BOOL:
            return u;
        case GgufValType::INT8:
        case GgufValType::INT16:
        case GgufValType::INT32:
        case GgufValType::INT64:
            return i >= 0 ? static_cast<uint64_t>(i) : 0ull;
        case GgufValType::FLOAT32:
        case GgufValType::FLOAT64:
            return f >= 0.0 ? static_cast<uint64_t>(f) : 0ull;
        default:
            return 0ull;
        }
    }

    int64_t as_i64() const noexcept {
        switch (type) {
        case GgufValType::INT8:
        case GgufValType::INT16:
        case GgufValType::INT32:
        case GgufValType::INT64:
            return i;
        case GgufValType::UINT8:
        case GgufValType::UINT16:
        case GgufValType::UINT32:
        case GgufValType::UINT64:
        case GgufValType::BOOL:
            return static_cast<int64_t>(u);
        case GgufValType::FLOAT32:
        case GgufValType::FLOAT64:
            return static_cast<int64_t>(f);
        default:
            return 0;
        }
    }
};

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    int qtype = 0;
    uint64_t offset = 0;
};

inline std::vector<std::string> resolve_gguf_shards(const std::string& path) {
    static constexpr const char kTag[] = "-of-";
    const size_t at = path.rfind(kTag);
    if (at == std::string::npos || at < 6 || path[at - 6] != '-' ||
        path.size() != at + 4 + 5 + 5 || path.compare(at + 9, 5, ".gguf") != 0) {
        return {path};
    }
    int shard_no = 0, shard_total = 0;
    for (size_t i = 0; i < 5; ++i) {
        const char a = path[at - 5 + i];
        const char b = path[at + 4 + i];
        if (!std::isdigit(static_cast<unsigned char>(a)) ||
            !std::isdigit(static_cast<unsigned char>(b))) {
            return {path};
        }
        shard_no = shard_no * 10 + (a - '0');
        shard_total = shard_total * 10 + (b - '0');
    }
    if (shard_total < 1 || shard_no < 1 || shard_no > shard_total) {
        return {path};
    }
    std::vector<std::string> shards;
    shards.reserve(static_cast<size_t>(shard_total));
    for (int idx = 1; idx <= shard_total; ++idx) {
        char num[8];
        std::snprintf(num, sizeof(num), "%05d", idx);
        std::string p = path;
        p.replace(at - 5, 5, num);
        if (!detail::file_exists_utf8(p)) {
            throw std::runtime_error("Missing GGUF shard " + p + " (" +
                                     std::to_string(idx) + " of " + std::to_string(shard_total) + ")");
        }
        shards.push_back(std::move(p));
    }
    return shards;
}

class GgufShard {
public:
    GgufShard() = default;

    static std::unique_ptr<GgufShard> open(const std::string& path, bool use_mmap = true) {
        auto s = std::unique_ptr<GgufShard>(new GgufShard());
        s->path_ = path;
        std::string err;
        if (!s->file_.open(path, use_mmap, err)) {
            throw std::runtime_error(err);
        }
        s->parse_header();
        return s;
    }

    const std::string& path() const noexcept { return path_; }
    uint32_t version() const noexcept { return version_; }
    uint64_t data_start() const noexcept { return data_start_; }
    uint64_t file_size() const noexcept { return file_.size(); }
    const std::map<std::string, GgufMetaValue>& meta() const noexcept { return meta_; }
    const std::vector<GgufTensorInfo>& tensors() const noexcept { return tensors_; }
    bool is_mapped() const noexcept { return file_.is_mapped(); }

    const GgufTensorInfo* find_local(const std::string& name) const noexcept {
        auto it = tensor_idx_.find(name);
        return (it == tensor_idx_.end()) ? nullptr : &tensors_[it->second];
    }

    bool in_bounds(const GgufTensorInfo& ti) const noexcept {
        uint64_t bytes = 0;
        try {
            bytes = tensor_payload_bytes(ti.qtype, ti.dims);
        } catch (...) {
            return false;
        }
        if (data_start_ > file_.size()) return false;
        const uint64_t avail = file_.size() - data_start_;
        return ti.offset <= avail && bytes <= avail - ti.offset;
    }

    // Direct pointer when mmap is active; nullptr when running in pread mode.
    const uint8_t* tensor_ptr(const GgufTensorInfo& ti) const noexcept {
        if (!file_.is_mapped() || !file_.data() || !in_bounds(ti)) return nullptr;
        return file_.data() + data_start_ + ti.offset;
    }

    bool read_slice(uint64_t rel_offset, void* dst, size_t nbytes) const {
        if (data_start_ > file_.size()) return false;
        if (rel_offset > file_.size() - data_start_) return false;
        return file_.pread(data_start_ + rel_offset, dst, nbytes);
    }

private:
    std::string path_;
    detail::MappedFile file_;
    uint32_t version_ = 0;
    uint64_t data_start_ = 0;
    uint64_t alignment_ = 32;
    std::map<std::string, GgufMetaValue> meta_;
    std::vector<GgufTensorInfo> tensors_;
    std::map<std::string, size_t> tensor_idx_;

    struct Cursor {
        const detail::MappedFile& file;
        uint64_t pos = 0;

        void read_raw(void* dst, size_t n) {
            if (!file.pread(pos, dst, n)) {
                throw std::runtime_error("Truncated GGUF header/metadata");
            }
            pos += n;
        }

        template <typename T>
        T rd() {
            T v{};
            read_raw(&v, sizeof(T));
            return v;
        }

        std::string rd_str() {
            const uint64_t len = rd<uint64_t>();
            if (len > (1ull << 27) || pos + len > file.size()) {
                throw std::runtime_error("Invalid GGUF string length: " + std::to_string(len));
            }
            std::string s(static_cast<size_t>(len), '\0');
            if (len > 0) read_raw(s.data(), static_cast<size_t>(len));
            return s;
        }
    };

    static GgufMetaValue parse_value(Cursor& cur, GgufValType ty) {
        GgufMetaValue val;
        val.type = ty;
        switch (ty) {
        case GgufValType::UINT8:   val.u = cur.rd<uint8_t>(); break;
        case GgufValType::INT8:    val.i = cur.rd<int8_t>(); break;
        case GgufValType::UINT16:  val.u = cur.rd<uint16_t>(); break;
        case GgufValType::INT16:   val.i = cur.rd<int16_t>(); break;
        case GgufValType::UINT32:  val.u = cur.rd<uint32_t>(); break;
        case GgufValType::INT32:   val.i = cur.rd<int32_t>(); break;
        case GgufValType::FLOAT32: val.f = cur.rd<float>(); break;
        case GgufValType::BOOL:    val.u = cur.rd<uint8_t>() ? 1u : 0u; break;
        case GgufValType::UINT64:  val.u = cur.rd<uint64_t>(); break;
        case GgufValType::INT64:   val.i = cur.rd<int64_t>(); break;
        case GgufValType::FLOAT64: val.f = cur.rd<double>(); break;
        case GgufValType::STRING:  val.s = cur.rd_str(); break;
        case GgufValType::ARRAY: {
            const auto et = static_cast<GgufValType>(cur.rd<uint32_t>());
            const uint64_t count = cur.rd<uint64_t>();
            if (count > (1ull << 26)) {
                throw std::runtime_error("GGUF metadata array too large: " + std::to_string(count));
            }
            val.elem_type = et;
            val.items.reserve(static_cast<size_t>(std::min<uint64_t>(count, 4096)));
            for (uint64_t i = 0; i < count; ++i) {
                val.items.push_back(parse_value(cur, et));
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported GGUF metadata value type: " +
                                     std::to_string(static_cast<uint32_t>(ty)));
        }
        return val;
    }

    void parse_header() {
        Cursor cur{file_, 0};
        char magic[4] = {};
        cur.read_raw(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) {
            throw std::runtime_error("Not a GGUF file: " + path_);
        }
        version_ = cur.rd<uint32_t>();
        if (version_ != 2 && version_ != 3) {
            throw std::runtime_error("Unsupported GGUF version " + std::to_string(version_) +
                                     " in " + path_);
        }
        const uint64_t n_tensors = cur.rd<uint64_t>();
        const uint64_t n_kv = cur.rd<uint64_t>();
        if (n_tensors > (1ull << 22) || n_kv > (1ull << 22)) {
            throw std::runtime_error("Implausible GGUF header counts in " + path_);
        }

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = cur.rd_str();
            const auto ty = static_cast<GgufValType>(cur.rd<uint32_t>());
            GgufMetaValue val = parse_value(cur, ty);
            if (key == "general.alignment" && val.is_num()) {
                const uint64_t al = val.as_u64();
                if (al > 0 && (al & (al - 1)) == 0) alignment_ = al;
            }
            meta_[std::move(key)] = std::move(val);
        }

        tensors_.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensorInfo ti;
            ti.name = cur.rd_str();
            const uint32_t nd = cur.rd<uint32_t>();
            if (nd > 8) {
                throw std::runtime_error("Unsupported tensor rank " + std::to_string(nd) +
                                         " for " + ti.name);
            }
            ti.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) {
                ti.dims[d] = cur.rd<uint64_t>();
            }
            // Trim trailing singleton dimensions (e.g. [N, M, 1, 1] -> [N, M]) produced by 4D-padded GGUF exporters.
            while (ti.dims.size() > 1 && ti.dims.back() == 1) {
                ti.dims.pop_back();
            }
            ti.qtype = static_cast<int>(cur.rd<uint32_t>());
            ti.offset = cur.rd<uint64_t>();
            tensor_idx_[ti.name] = tensors_.size();
            tensors_.push_back(std::move(ti));
        }

        const uint64_t mask = alignment_ - 1;
        data_start_ = (cur.pos + mask) & ~mask;
        if (data_start_ > file_.size()) {
            throw std::runtime_error("GGUF data section past EOF in " + path_);
        }
    }
};

class GgufReader {
public:
    GgufReader() = default;

    static GgufReader open(const std::string& path, bool use_mmap = true) {
        GgufReader r;
        const auto paths = resolve_gguf_shards(path);
        r.shards_.reserve(paths.size());
        for (size_t s = 0; s < paths.size(); ++s) {
            auto sh = GgufShard::open(paths[s], use_mmap);
            for (const auto& [k, v] : sh->meta()) {
                if (r.meta_.find(k) == r.meta_.end()) {
                    r.meta_.emplace(k, v);
                }
            }
            for (size_t ti = 0; ti < sh->tensors().size(); ++ti) {
                const auto& t = sh->tensors()[ti];
                if (r.tensor_map_.find(t.name) != r.tensor_map_.end()) {
                    throw std::runtime_error("Duplicate GGUF tensor across shards: " + t.name);
                }
                r.tensor_map_.emplace(t.name, TensorLoc{s, ti});
            }
            r.shards_.push_back(std::move(sh));
        }
        return r;
    }

    // The planner and uploader must see exactly the same replacement tensors.
    static GgufReader open_target(const std::string& path, const std::string& overlay) {
        auto r = open(path);
        if (overlay.empty()) return r;
        auto sh = GgufShard::open(overlay);
        auto arch = sh->meta().find("general.architecture");
        if (arch == sh->meta().end() || arch->second.s != "muse-glimmer" || sh->tensors().empty())
            throw std::runtime_error("expected a Glimmer projection overlay");
        const size_t ov_idx = r.shards_.size();
        const auto& tensors = sh->tensors();
        r.shards_.push_back(std::move(sh));
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            size_t base_shard = 0;
            auto* base = r.find_tensor(t.name, &base_shard);
            const auto dot = t.name.find('.', 4);
            const auto role = dot == std::string::npos ? std::string() : t.name.substr(dot + 1);
            if (!base || base_shard == ov_idx || t.name.rfind("blk.", 0) != 0 ||
                (role != "attn_q.weight" && role != "attn_k.weight" &&
                 role != "attn_v.weight" && role != "attn_output.weight") ||
                base->dims != t.dims || t.dims.size() != 2 || t.qtype != 1 || !r.shards_[ov_idx]->in_bounds(t))
                throw std::runtime_error("invalid Glimmer projection overlay: " + t.name);
            r.tensor_map_.at(t.name) = TensorLoc{ov_idx, i};
        }
        return r;
    }

    size_t shard_count() const noexcept { return shards_.size(); }
    const GgufShard& shard(size_t idx) const { return *shards_.at(idx); }
    const std::map<std::string, GgufMetaValue>& meta() const noexcept { return meta_; }

    bool has_key(const std::string& key) const noexcept {
        return meta_.find(key) != meta_.end();
    }

    const GgufMetaValue* get_meta(const std::string& key) const noexcept {
        auto it = meta_.find(key);
        return (it == meta_.end()) ? nullptr : &it->second;
    }

    uint32_t get_u32(const std::string& key, uint32_t def = 0) const noexcept {
        const auto* v = get_meta(key);
        if (!v) return def;
        if (v->type == GgufValType::ARRAY && !v->items.empty() && v->items[0].is_num()) {
            return static_cast<uint32_t>(v->items[0].as_u64());
        }
        return v->is_num() ? static_cast<uint32_t>(v->as_u64()) : def;
    }

    int32_t get_i32(const std::string& key, int32_t def = 0) const noexcept {
        const auto* v = get_meta(key);
        if (!v) return def;
        if (v->type == GgufValType::ARRAY && !v->items.empty() && v->items[0].is_num()) {
            return static_cast<int32_t>(v->items[0].as_i64());
        }
        return v->is_num() ? static_cast<int32_t>(v->as_i64()) : def;
    }

    float get_f32(const std::string& key, float def = 0.0f) const noexcept {
        const auto* v = get_meta(key);
        if (!v) return def;
        if (v->type == GgufValType::ARRAY && !v->items.empty() && v->items[0].is_num()) {
            return static_cast<float>(v->items[0].as_double());
        }
        return v->is_num() ? static_cast<float>(v->as_double()) : def;
    }

    bool get_bool(const std::string& key, bool def = false) const noexcept {
        const auto* v = get_meta(key);
        if (!v) return def;
        if (v->type == GgufValType::ARRAY && !v->items.empty() && v->items[0].is_num()) {
            return v->items[0].as_u64() != 0;
        }
        return v->is_num() ? (v->as_u64() != 0) : def;
    }

    std::string get_str(const std::string& key, const std::string& def = {}) const {
        const auto* v = get_meta(key);
        if (!v || v->type != GgufValType::STRING) return def;
        return v->s;
    }

    std::vector<uint32_t> get_u32_array(const std::string& key) const {
        std::vector<uint32_t> out;
        const auto* v = get_meta(key);
        if (!v || v->type != GgufValType::ARRAY) return out;
        out.reserve(v->items.size());
        for (const auto& item : v->items) {
            if (!item.is_num()) return {};
            out.push_back(static_cast<uint32_t>(item.as_u64()));
        }
        return out;
    }

    std::vector<bool> get_bool_array(const std::string& key) const {
        std::vector<bool> out;
        const auto* v = get_meta(key);
        if (!v || v->type != GgufValType::ARRAY) return out;
        out.reserve(v->items.size());
        for (const auto& item : v->items) {
            if (!item.is_num()) return {};
            out.push_back(item.as_u64() != 0);
        }
        return out;
    }

    std::vector<std::string> get_str_array(const std::string& key) const {
        std::vector<std::string> out;
        const auto* v = get_meta(key);
        if (!v || v->type != GgufValType::ARRAY) return out;
        out.reserve(v->items.size());
        for (const auto& item : v->items) {
            if (item.type != GgufValType::STRING) return {};
            out.push_back(item.s);
        }
        return out;
    }

    std::vector<float> get_f32_array(const std::string& key) const {
        std::vector<float> out;
        const auto* v = get_meta(key);
        if (!v || v->type != GgufValType::ARRAY) return out;
        out.reserve(v->items.size());
        for (const auto& item : v->items) {
            if (!item.is_num()) return {};
            out.push_back(static_cast<float>(item.as_double()));
        }
        return out;
    }

    const GgufTensorInfo* find_tensor(const std::string& name, size_t* out_shard_idx = nullptr) const noexcept {
        auto it = tensor_map_.find(name);
        if (it == tensor_map_.end()) return nullptr;
        if (out_shard_idx) *out_shard_idx = it->second.shard_idx;
        return &shards_[it->second.shard_idx]->tensors()[it->second.tensor_idx];
    }

    bool tensor_in_bounds(const GgufTensorInfo& ti, size_t shard_idx) const noexcept {
        return shard_idx < shards_.size() && shards_[shard_idx]->in_bounds(ti);
    }

    // Returns direct mmap pointer if mapped, otherwise nullptr.
    const uint8_t* tensor_data_ptr(const std::string& name, const GgufTensorInfo** out_ti = nullptr) const noexcept {
        size_t sidx = 0;
        const auto* ti = find_tensor(name, &sidx);
        if (!ti) return nullptr;
        if (out_ti) *out_ti = ti;
        return shards_[sidx]->tensor_ptr(*ti);
    }

    void read_tensor_bytes(const std::string& name, std::vector<uint8_t>& out,
                           const GgufTensorInfo** out_ti = nullptr) const {
        size_t sidx = 0;
        const auto* ti = find_tensor(name, &sidx);
        if (!ti) throw std::runtime_error("Missing GGUF tensor: " + name);
        if (!shards_[sidx]->in_bounds(*ti)) {
            throw std::runtime_error("Out-of-bounds GGUF tensor: " + name);
        }
        const uint64_t bytes = tensor_payload_bytes(ti->qtype, ti->dims);
        out.resize(static_cast<size_t>(bytes));
        if (bytes > 0 && !shards_[sidx]->read_slice(ti->offset, out.data(), static_cast<size_t>(bytes))) {
            throw std::runtime_error("Failed to read GGUF tensor payload: " + name);
        }
        if (out_ti) *out_ti = ti;
    }

    void read_tensor_slice(size_t shard_idx, const GgufTensorInfo& ti,
                           uint64_t rel_byte_offset, void* dst, size_t nbytes) const {
        if (shard_idx >= shards_.size() || !shards_[shard_idx]->in_bounds(ti)) {
            throw std::runtime_error("Out-of-bounds GGUF tensor slice: " + ti.name);
        }
        const uint64_t total = tensor_payload_bytes(ti.qtype, ti.dims);
        if (rel_byte_offset > total || nbytes > total - rel_byte_offset) {
            throw std::runtime_error("Slice exceeds GGUF tensor bounds: " + ti.name);
        }
        if (nbytes > 0 && !shards_[shard_idx]->read_slice(ti.offset + rel_byte_offset, dst, nbytes)) {
            throw std::runtime_error("Failed to read GGUF tensor slice: " + ti.name);
        }
    }

    size_t total_tensor_bytes() const {
        size_t sum = 0;
        for (const auto& sh : shards_) {
            for (const auto& t : sh->tensors()) {
                sum += static_cast<size_t>(tensor_payload_bytes(t.qtype, t.dims));
            }
        }
        return sum;
    }

private:
    struct TensorLoc {
        size_t shard_idx = 0;
        size_t tensor_idx = 0;
    };
    std::vector<std::unique_ptr<GgufShard>> shards_;
    std::map<std::string, GgufMetaValue> meta_;
    std::map<std::string, TensorLoc> tensor_map_;
};

} // namespace strata::glimmer
