#pragma once
// Cleanroom atomic disk-backed session parking for Hy4.1-Flash (ARCH-15 3-Tier Session Offload).
//
// Binary format:
//   - Writes STHY4PK2 (v2): persists KV rows, bounded SWA ring snapshots, sparse indexer pooled keys,
//     optional MTP hidden state, compact 42 KB expert heat summary, verified vision ImageSpanHash
//     records (so multimodal chats spill to SSD and restore safely), and optional backend metadata.
//   - 100% backwards-compatible reader for legacy STHY4PK1 (v1) files.
//
// Crash, corruption & OS-cache guarantees:
//   - Atomic write: creates `<file>.tmp.<pid>.<seq>` exclusively, streams via aligned blocks
//     (Linux O_DIRECT when supported, automatically falling back to buffered I/O on tmpfs /
//     unaligned filesystems / Windows / STRATA_SESSION_BUFFERED=1), truncates to exact length,
//     flushes + fsync / FlushFileBuffers, then atomically renames into place.
//   - Integrity check: fixed magic ("STHY4PK2" / "STHY4PK1"), version, header FNV-1a-64 +
//     payload FNV-1a-64 checksums, exact file-size verification, and symlink/reparse-point refusal.
//   - Disk-space safety: default 32 GiB / 64 sessions auto-capped to always keep >= 4 GiB free
//     disk floor, LRU eviction by mtime, and automatic stale `.tmp.*` cleanup on startup.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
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
#include <io.h>
#ifdef pascal
#undef pascal
#endif
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::hy4_flash {

/// Packed 16-byte vision image span & content hash persisted in STHY4PK2 files.
/// Layout-compatible with Vision's ImageSpanHash (start, rows, hash) without pulling CUDA headers.
struct SessionImageSpan {
    int32_t start = 0;
    int32_t rows = 0;
    uint64_t hash = 0;

    bool operator==(const SessionImageSpan& o) const noexcept {
        return start == o.start && rows == o.rows && hash == o.hash;
    }
    bool operator!=(const SessionImageSpan& o) const noexcept { return !(*this == o); }
};
static_assert(sizeof(SessionImageSpan) == 16, "SessionImageSpan layout must stay packed (16 bytes)");

/// Legacy v1 header (STHY4PK1, 80 bytes) preserved verbatim for backwards-compatible reading.
struct SessionDiskHeader {
    char magic[8] = {'S', 'T', 'H', 'Y', '4', 'P', 'K', '1'};
    uint32_t version = 1;
    uint32_t kv_format = 0;
    uint64_t model_key = 0;        ///< fingerprint of GGUF path/size/geometry
    uint64_t geometry_key = 0;     ///< hash of layers, hidden_dim, kv_lora, kpool, swa_window, mtp_flag
    uint32_t n_tokens = 0;
    int32_t  ring_min_pos = 0;
    uint64_t rows_bytes = 0;
    uint64_t rings_bytes = 0;
    uint64_t heat_bytes = 0;       ///< compact uint16_t expert heat vector (~42 KB)
    uint64_t payload_hash = 0;     ///< FNV-1a 64-bit checksum over ids + rows + rings + heat
    uint64_t header_hash = 0;      ///< FNV-1a 64-bit checksum over bytes [0 .. offsetof(header_hash))
};
static_assert(sizeof(SessionDiskHeader) == 80, "SessionDiskHeader layout must stay packed and stable");

/// Upgraded v2 header (STHY4PK2, 96 bytes): adds verified vision image spans + optional backend metadata.
struct SessionDiskHeaderV2 {
    char magic[8] = {'S', 'T', 'H', 'Y', '4', 'P', 'K', '2'};
    uint32_t version = 2;
    uint32_t kv_format = 0;
    uint64_t model_key = 0;        ///< fingerprint of GGUF path/size/geometry
    uint64_t geometry_key = 0;     ///< hash of layers, hidden_dim, kv_lora, kpool, swa_window, mtp_flag
    uint32_t n_tokens = 0;
    int32_t  ring_min_pos = 0;
    uint32_t n_image_spans = 0;    ///< number of SessionImageSpan entries following ids[]
    uint32_t flags = 0;            ///< bit 0: has_meta; bit 1: has_rope_delta; bits 2..31: signed rope_delta
    uint64_t rows_bytes = 0;
    uint64_t rings_bytes = 0;
    uint64_t heat_bytes = 0;       ///< compact uint16_t expert heat vector (~42 KB)
    uint64_t meta_bytes = 0;       ///< optional backend-specific metadata (e.g. Metal PrefixState / HIP ring_pos)
    uint64_t payload_hash = 0;     ///< FNV-1a 64-bit checksum over ids + image_spans + rows + rings + heat + meta
    uint64_t header_hash = 0;      ///< FNV-1a 64-bit checksum over bytes [0 .. offsetof(header_hash))
};
static_assert(sizeof(SessionDiskHeaderV2) == 96, "SessionDiskHeaderV2 layout must stay packed and stable");

inline uint64_t session_fnv1a_init() noexcept { return 14695981039346656037ULL; }
inline uint64_t session_fnv1a_update(uint64_t h, const void* data, std::size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t session_header_checksum(const SessionDiskHeader& hdr) noexcept {
    return session_fnv1a_update(session_fnv1a_init(), &hdr, offsetof(SessionDiskHeader, header_hash));
}

inline uint64_t session_header_checksum_v2(const SessionDiskHeaderV2& hdr) noexcept {
    return session_fnv1a_update(session_fnv1a_init(), &hdr, offsetof(SessionDiskHeaderV2, header_hash));
}

inline uint64_t session_hash_tokens(const std::vector<int32_t>& ids, std::size_t n) noexcept {
    uint64_t h = session_fnv1a_init();
    const std::size_t count = std::min(n, ids.size());
    h = session_fnv1a_update(h, &count, sizeof(count));
    if (count > 0) h = session_fnv1a_update(h, ids.data(), count * sizeof(int32_t));
    return h;
}

inline uint64_t session_hash_tokens_and_images(const std::vector<int32_t>& ids,
                                               const std::vector<SessionImageSpan>& spans) noexcept {
    uint64_t h = session_hash_tokens(ids, ids.size());
    const uint64_t n_sp = spans.size();
    h = session_fnv1a_update(h, &n_sp, sizeof(n_sp));
    if (!spans.empty()) h = session_fnv1a_update(h, spans.data(), spans.size() * sizeof(SessionImageSpan));
    return h;
}

inline uint64_t session_hash_string(const std::string& s, uint64_t seed = 14695981039346656037ULL) noexcept {
    return session_fnv1a_update(seed, s.data(), s.size());
}

/// Restrict shared prefix length `common` so that any image span overlapping [0, common) matches in
/// exact `(start, rows, hash)` and never stops mid-image.
inline int image_safe_prefix_spans(int common, const std::vector<SessionImageSpan>& a,
                                   const std::vector<SessionImageSpan>& b) noexcept {
    if (a.empty() && b.empty()) return common;
    int limit = common;
    std::size_t ia = 0, ib = 0;
    while (ia < a.size() || ib < b.size()) {
        const bool have_a = ia < a.size() && a[ia].start < limit;
        const bool have_b = ib < b.size() && b[ib].start < limit;
        if (!have_a && !have_b) break;
        if (have_a && have_b && a[ia] == b[ib]) {
            if (a[ia].start + a[ia].rows > limit) {
                limit = a[ia].start;
                break;
            }
            ++ia;
            ++ib;
            continue;
        }
        const int first_diff = (have_a && have_b) ? std::min(a[ia].start, b[ib].start)
                               : have_a ? a[ia].start : b[ib].start;
        limit = std::min(limit, first_diff);
        break;
    }
    return std::max(0, limit);
}

/// True when a CLI/env session-cache-dir string explicitly disables SSD parking ("off", "none", "0", "false").
inline bool is_session_dir_disabled(const std::string& raw) noexcept {
    if (raw.empty()) return false;
    std::string s;
    s.reserve(raw.size());
    for (unsigned char c : raw) {
        if (!std::isspace(c)) s.push_back(static_cast<char>(std::tolower(c)));
    }
    return s == "off" || s == "none" || s == "0" || s == "false";
}

inline constexpr uint32_t kSessionFlagHasMeta      = 1u << 0;
inline constexpr uint32_t kSessionFlagHasRopeDelta = 1u << 1;

inline uint32_t session_encode_flags(bool has_meta, int32_t rope_delta) noexcept {
    uint32_t f = has_meta ? kSessionFlagHasMeta : 0u;
    if (rope_delta != 0) {
        f |= kSessionFlagHasRopeDelta;
        f |= (static_cast<uint32_t>(rope_delta) << 2);
    }
    return f;
}

inline int32_t session_decode_rope_delta(uint32_t flags) noexcept {
    if ((flags & kSessionFlagHasRopeDelta) == 0u) return 0;
    // Portable sign-preserving arithmetic shift of bits 2..31 (30-bit signed range [-536M, +536M]).
    const uint32_t raw = flags & ~0x3u;
    return static_cast<int32_t>(raw) / 4;
}

struct SessionDiskRecord {
    uint32_t kv_format = 0;
    uint64_t model_key = 0;
    uint64_t geometry_key = 0;
    int32_t  ring_min_pos = 0;
    int32_t  rope_delta = 0;
    std::vector<int32_t> ids;
    std::vector<SessionImageSpan> image_spans; ///< STHY4PK2: verified vision spans covering ids
    std::vector<uint8_t> rows;
    std::vector<uint8_t> rings;
    std::vector<uint16_t> heat;                ///< Plan 3 S10: per-expert heat scores (~42 KB)
    std::vector<uint8_t> meta;                 ///< STHY4PK2: optional backend metadata
};

namespace session_disk_detail {

inline constexpr std::size_t kDirectAlign = 4096;
inline constexpr std::size_t kIoBlockBytes = 4u << 20;  // 4 MiB aligned sequential I/O block
inline constexpr uint32_t kMaxTokens = 1u << 22;
inline constexpr uint32_t kMaxImageSpans = 1u << 16;

inline bool add_overflow_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return true;
    out = a + b;
    return false;
}

inline bool compute_v1_file_size(const SessionDiskHeader& h, uint64_t& out) noexcept {
    uint64_t n = sizeof(SessionDiskHeader);
    if (add_overflow_u64(n, uint64_t(h.n_tokens) * sizeof(int32_t), n)) return false;
    if (add_overflow_u64(n, h.rows_bytes, n)) return false;
    if (add_overflow_u64(n, h.rings_bytes, n)) return false;
    if (add_overflow_u64(n, h.heat_bytes, n)) return false;
    out = n;
    return true;
}

inline bool compute_v2_file_size(const SessionDiskHeaderV2& h, uint64_t& out) noexcept {
    uint64_t n = sizeof(SessionDiskHeaderV2);
    if (add_overflow_u64(n, uint64_t(h.n_tokens) * sizeof(int32_t), n)) return false;
    if (add_overflow_u64(n, uint64_t(h.n_image_spans) * sizeof(SessionImageSpan), n)) return false;
    if (add_overflow_u64(n, h.rows_bytes, n)) return false;
    if (add_overflow_u64(n, h.rings_bytes, n)) return false;
    if (add_overflow_u64(n, h.heat_bytes, n)) return false;
    if (add_overflow_u64(n, h.meta_bytes, n)) return false;
    out = n;
    return true;
}

template <typename RecordLike>
inline uint64_t compute_v2_payload_hash(const RecordLike& rec) noexcept {
    uint64_t ph = session_fnv1a_init();
    if (!rec.ids.empty()) ph = session_fnv1a_update(ph, rec.ids.data(), rec.ids.size() * sizeof(int32_t));
    if (!rec.image_spans.empty())
        ph = session_fnv1a_update(ph, rec.image_spans.data(), rec.image_spans.size() * sizeof(SessionImageSpan));
    if (!rec.rows.empty()) ph = session_fnv1a_update(ph, rec.rows.data(), rec.rows.size());
    if (!rec.rings.empty()) ph = session_fnv1a_update(ph, rec.rings.data(), rec.rings.size());
    if (!rec.heat.empty()) ph = session_fnv1a_update(ph, rec.heat.data(), rec.heat.size() * sizeof(uint16_t));
    if (!rec.meta.empty()) ph = session_fnv1a_update(ph, rec.meta.data(), rec.meta.size());
    return ph;
}

inline std::string session_getenv(const char* name) {
    if (!name || !name[0]) return {};
#ifdef _WIN32
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return {};
    std::string out(buf);
    std::free(buf);
    return out;
#else
    const char* v = std::getenv(name);
    return (v != nullptr) ? std::string(v) : std::string();
#endif
}

inline bool buffered_io_forced() noexcept {
    const std::string e = session_getenv("STRATA_SESSION_BUFFERED");
    return !e.empty() && e[0] == '1';
}

inline bool default_disk_free_bytes(const std::string& dir, uint64_t& out) noexcept {
    std::error_code ec;
    std::filesystem::path p(dir);
    while (!p.empty() && !std::filesystem::exists(p, ec)) {
        const auto parent = p.parent_path();
        if (parent == p) break;
        p = parent;
    }
    if (p.empty()) p = ".";
    const auto sp = std::filesystem::space(p, ec);
    if (ec) return false;
    out = static_cast<uint64_t>(sp.available);
    return true;
}

struct AlignedDeleter {
    void operator()(uint8_t* p) const noexcept {
#ifdef _WIN32
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};
using AlignedBuf = std::unique_ptr<uint8_t, AlignedDeleter>;

inline AlignedBuf make_aligned_buf(std::size_t bytes) noexcept {
#ifdef _WIN32
    return AlignedBuf(static_cast<uint8_t*>(_aligned_malloc(bytes, kDirectAlign)));
#else
    void* p = nullptr;
    if (::posix_memalign(&p, kDirectAlign, bytes) != 0) return AlignedBuf(nullptr);
    return AlignedBuf(static_cast<uint8_t*>(p));
#endif
}

#ifdef _WIN32
class RawIo {
public:
    ~RawIo() { close(); }

    bool create_exclusive(const std::filesystem::path& path) {
        h_ = CreateFileW(path.wstring().c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        return h_ != INVALID_HANDLE_VALUE;
    }

    bool open_read_regular(const std::filesystem::path& path, uint64_t& size_out) {
        h_ = CreateFileW(path.wstring().c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                         OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) return false;
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h_, &info)) { close(); return false; }
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
            (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
            GetFileType(h_) != FILE_TYPE_DISK) {
            close();
            return false;
        }
        size_out = (static_cast<uint64_t>(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
        return true;
    }

    bool direct() const noexcept { return false; }

    bool write_all(const uint8_t* p, std::size_t n) {
        while (n > 0) {
            DWORD w = 0;
            const DWORD want = static_cast<DWORD>(std::min<std::size_t>(n, std::size_t(1) << 30));
            if (!WriteFile(h_, p, want, &w, nullptr) || w == 0) return false;
            p += w;
            n -= w;
        }
        return true;
    }

    long long read_some(uint8_t* p, std::size_t n) {
        DWORD r = 0;
        const DWORD want = static_cast<DWORD>(std::min<std::size_t>(n, std::size_t(1) << 30));
        if (!ReadFile(h_, p, want, &r, nullptr)) return -1;
        return static_cast<long long>(r);
    }

    bool truncate(uint64_t exact) {
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(exact);
        return SetFilePointerEx(h_, li, nullptr, FILE_BEGIN) && SetEndOfFile(h_);
    }

    bool sync() { return FlushFileBuffers(h_) != 0; }

    bool close() {
        if (h_ == INVALID_HANDLE_VALUE) return true;
        const bool ok = CloseHandle(h_) != 0;
        h_ = INVALID_HANDLE_VALUE;
        return ok;
    }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
};

inline bool atomic_publish_file(const std::filesystem::path& tmp_path, const std::filesystem::path& final_path) {
    return MoveFileExW(tmp_path.wstring().c_str(), final_path.wstring().c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
}

inline unsigned long current_pid() noexcept { return static_cast<unsigned long>(GetCurrentProcessId()); }
#else
#ifndef O_DIRECT
#define O_DIRECT 0
#endif

class RawIo {
public:
    ~RawIo() { close(); }

    bool create_exclusive(const std::filesystem::path& path) {
        fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) return false;
        try_direct();
        return true;
    }

    bool open_read_regular(const std::filesystem::path& path, uint64_t& size_out, bool allow_direct = true) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
        if (fd_ < 0) return false;
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
            close();
            return false;
        }
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0) (void)::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK);
        size_out = static_cast<uint64_t>(st.st_size);
        if (allow_direct) try_direct();
        return true;
    }

    bool direct() const noexcept { return direct_; }

    bool write_all(const uint8_t* p, std::size_t n) {
        while (n > 0) {
            const ssize_t w = ::write(fd_, p, n);
            if (w < 0 && errno == EINTR) continue;
            if (w < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (w <= 0) return false;
            p += w;
            n -= static_cast<std::size_t>(w);
        }
        return true;
    }

    long long read_some(uint8_t* p, std::size_t n) {
        for (;;) {
            const ssize_t r = ::read(fd_, p, n);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            return static_cast<long long>(r);
        }
    }

    bool truncate(uint64_t exact) { return ::ftruncate(fd_, static_cast<off_t>(exact)) == 0; }
    bool sync() { return ::fsync(fd_) == 0; }

    bool close() {
        if (fd_ < 0) return true;
        const bool ok = ::close(fd_) == 0;
        fd_ = -1;
        direct_ = false;
        return ok;
    }

private:
    void try_direct() {
        if (O_DIRECT == 0 || buffered_io_forced()) return;
        const int fl = ::fcntl(fd_, F_GETFL);
        direct_ = fl >= 0 && ::fcntl(fd_, F_SETFL, fl | O_DIRECT) == 0;
    }

    bool leave_direct() {
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) return false;
        direct_ = false;
        return true;
    }

    int fd_ = -1;
    bool direct_ = false;
};

inline bool atomic_publish_file(const std::filesystem::path& tmp_path, const std::filesystem::path& final_path) {
    std::error_code ec;
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) return false;
    const auto dir = final_path.parent_path();
    const int dirfd = ::open(dir.empty() ? "." : dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dirfd >= 0) {
        (void)::fsync(dirfd);  // best-effort; ignore EINVAL on filesystems without dir sync
        ::close(dirfd);
    }
    return true;
}

inline unsigned long current_pid() noexcept { return static_cast<unsigned long>(::getpid()); }
#endif

class AlignedWriter {
public:
    explicit AlignedWriter(RawIo& io) : io_(io), buf_(make_aligned_buf(kIoBlockBytes)) {}
    bool ok() const noexcept { return buf_ != nullptr; }

    bool write(const void* data, std::size_t n) {
        const auto* s = static_cast<const uint8_t*>(data);
        while (n > 0) {
            const std::size_t room = kIoBlockBytes - used_;
            const std::size_t take = std::min(room, n);
            std::memcpy(buf_.get() + used_, s, take);
            used_ += take;
            total_ += take;
            s += take;
            n -= take;
            if (used_ == kIoBlockBytes) {
                if (!io_.write_all(buf_.get(), used_)) return false;
                used_ = 0;
            }
        }
        return true;
    }

    bool finish() {
        if (used_ > 0) {
            const std::size_t padded = io_.direct()
                ? ((used_ + kDirectAlign - 1) / kDirectAlign) * kDirectAlign
                : used_;
            if (padded > used_) std::memset(buf_.get() + used_, 0, padded - used_);
            if (!io_.write_all(buf_.get(), padded)) return false;
            if (padded != used_ && !io_.truncate(total_)) return false;
            used_ = 0;
        }
        if (!io_.sync()) return false;
        return io_.close();
    }

private:
    RawIo& io_;
    AlignedBuf buf_;
    std::size_t used_ = 0;
    uint64_t total_ = 0;
};

class AlignedReader {
public:
    explicit AlignedReader(RawIo& io, std::size_t block_bytes = kIoBlockBytes)
        : io_(io), block_bytes_(std::max(kDirectAlign, block_bytes)), buf_(make_aligned_buf(block_bytes_)) {}
    bool ok() const noexcept { return buf_ != nullptr; }

    bool read(void* dst, std::size_t n) {
        auto* d = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (at_ == have_ && !fill()) return false;
            const std::size_t take = std::min(n, have_ - at_);
            std::memcpy(d, buf_.get() + at_, take);
            at_ += take;
            d += take;
            n -= take;
        }
        return true;
    }

private:
    bool fill() {
        at_ = have_ = 0;
        while (have_ < block_bytes_) {
            const long long r = io_.read_some(buf_.get() + have_, block_bytes_ - have_);
            if (r < 0) return false;
            if (r == 0) break;
            have_ += static_cast<std::size_t>(r);
            if (io_.direct() && (have_ % kDirectAlign) != 0) break;
        }
        return have_ > 0;
    }

    RawIo& io_;
    std::size_t block_bytes_ = kIoBlockBytes;
    AlignedBuf buf_;
    std::size_t at_ = 0;
    std::size_t have_ = 0;
};

}  // namespace session_disk_detail

/// Metadata extracted by `peek_metadata()` without loading gigabytes of KV rows.
struct SessionDiskMeta {
    uint32_t version = 0;
    uint32_t kv_format = 0;
    uint64_t model_key = 0;
    uint64_t geometry_key = 0;
    uint32_t n_tokens = 0;
    int32_t  ring_min_pos = 0;
    uint32_t n_image_spans = 0;
    int32_t  rope_delta = 0;
    uint64_t rows_bytes = 0;
    uint64_t rings_bytes = 0;
    uint64_t heat_bytes = 0;
    uint64_t meta_bytes = 0;
    uint64_t file_bytes = 0;
};

class SessionDiskStore {
public:
    static constexpr uint64_t kDefaultMaxBytes = 32ull << 30;      ///< 32 GiB default SSD cap
    static constexpr int      kDefaultMaxFiles = 64;               ///< 64 parked sessions default
    static constexpr uint64_t kDefaultMinFreeBytes = 4ull << 30;   ///< >= 4 GiB free disk floor

    using FreeSpaceFn = std::function<bool(const std::string&, uint64_t&)>;

    SessionDiskStore() = default;
    explicit SessionDiskStore(std::string dir, std::size_t max_bytes = static_cast<std::size_t>(kDefaultMaxBytes),
                              int max_files = kDefaultMaxFiles, uint64_t min_free_bytes = kDefaultMinFreeBytes)
        : dir_(is_session_dir_disabled(dir) ? std::string() : std::move(dir)),
          max_bytes_(max_bytes),
          max_files_(std::max(1, max_files)),
          min_free_bytes_(min_free_bytes) {
        if (!dir_.empty()) cleanup_stale_temps();
    }

    bool enabled() const noexcept { return !dir_.empty() && max_bytes_ > 0 && max_files_ > 0; }
    const std::string& dir() const noexcept { return dir_; }
    uint64_t max_bytes() const noexcept { return max_bytes_; }
    int max_files() const noexcept { return max_files_; }
    uint64_t min_free_bytes() const noexcept { return min_free_bytes_; }

    /// Optional test/runtime hook for querying free disk bytes on the spill volume.
    void set_free_space_probe(FreeSpaceFn fn) { free_space_fn_ = std::move(fn); }
    void set_min_free_bytes(uint64_t bytes) noexcept { min_free_bytes_ = bytes; }

    /// Remove stale `*.stpark.tmp.*` files left behind by a previous crashed process.
    /// Returns the number of stale temp files removed. Never touches non-temp files.
    std::size_t cleanup_stale_temps() const {
        if (dir_.empty()) return 0;
        std::error_code ec;
        if (!std::filesystem::exists(dir_, ec)) return 0;
        std::size_t removed = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            std::error_code e2;
            if (entry.is_symlink(e2) || !entry.is_regular_file(e2)) continue;
            const std::string name = entry.path().filename().string();
            if (name.find(".stpark.tmp.") != std::string::npos) {
                if (std::filesystem::remove(entry.path(), e2) && !e2) ++removed;
            }
        }
        return removed;
    }

    /// Expected total bytes of a serialized STHY4PK2 record on disk.
    template <typename RecordLike>
    static uint64_t serialized_bytes(const RecordLike& rec) noexcept {
        uint64_t total = sizeof(SessionDiskHeaderV2);
        total += uint64_t(rec.ids.size()) * sizeof(int32_t);
        total += uint64_t(rec.image_spans.size()) * sizeof(SessionImageSpan);
        total += rec.rows.size();
        total += rec.rings.size();
        total += rec.heat.size() * sizeof(uint16_t);
        total += rec.meta.size();
        return total;
    }

    /// Effective SSD budget auto-capped by the free disk floor (`>= min_free_bytes_`).
    uint64_t effective_max_bytes() const {
        if (!enabled()) return 0;
        uint64_t avail = 0;
        if (!query_free_space(avail)) return max_bytes_;
        const uint64_t current = disk_bytes_used();
        const uint64_t headroom = (avail + current > min_free_bytes_) ? (avail + current - min_free_bytes_) : 0;
        return std::min<uint64_t>(max_bytes_, headroom);
    }

    /// Total bytes currently occupied by `.stpark` files in `dir_`.
    uint64_t disk_bytes_used() const {
        if (dir_.empty()) return 0;
        std::error_code ec;
        if (!std::filesystem::exists(dir_, ec)) return 0;
        uint64_t total = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            std::error_code e2;
            if (!entry.is_regular_file(e2) || entry.path().extension() != ".stpark") continue;
            const uint64_t sz = entry.file_size(e2);
            if (!e2) total += sz;
        }
        return total;
    }

    /// Deterministic `.stpark` filename for a record (hashes BOTH tokens AND vision image spans so two
    /// vision chats with identical token IDs but different images never overwrite each other).
    template <typename RecordLike>
    std::filesystem::path path_for_record(const RecordLike& rec) const {
        const uint64_t key_hash = session_hash_tokens_and_images(rec.ids, rec.image_spans);
        char fname[128];
        std::snprintf(fname, sizeof(fname), "hy4sess_%016llx_%016llx_%u.stpark",
                      static_cast<unsigned long long>(rec.model_key),
                      static_cast<unsigned long long>(key_hash),
                      static_cast<unsigned>(rec.ids.size()));
        return std::filesystem::path(dir_) / fname;
    }

    /// Enforce `min_free_bytes_` free-disk floor before writing `total_bytes`, optionally reclaiming
    /// oldest unpinned `.stpark` files. When called under `tier_mu_` with live restore pins, prevents
    /// unlocked Phase-2 writes from unlinking files pinned after Phase-1 preparation.
    bool ensure_free_floor(uint64_t total_bytes, bool* rejected_for_floor = nullptr,
                           std::vector<std::filesystem::path>* evicted_out = nullptr,
                           const std::vector<std::filesystem::path>* extra_protected = nullptr,
                           bool allow_reclaim = true) const {
        if (rejected_for_floor) *rejected_for_floor = false;
        if (min_free_bytes_ == 0) return true;
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) return false;
        uint64_t avail = 0;
        if (!query_free_space(avail)) return false;
        if (avail < total_bytes || avail - total_bytes < min_free_bytes_) {
            uint64_t avail_after = avail;
            if (allow_reclaim) {
                const uint64_t need_free = total_bytes + min_free_bytes_;
                const uint64_t deficit = need_free > avail ? (need_free - avail) : 0;
                const uint64_t reclaimed = reclaim_oldest_bytes(deficit, evicted_out, extra_protected);
                avail_after = avail + reclaimed;
                uint64_t re_avail = 0;
                if (query_free_space(re_avail)) avail_after = re_avail;
            }
            if (avail_after < total_bytes || avail_after - total_bytes < min_free_bytes_) {
                if (rejected_for_floor) *rejected_for_floor = true;
                return false;
            }
        }
        return true;
    }

    /// Atomically write a checked STHY4PK2 parked session file directly from any record-like struct
    /// (`SessionDiskRecord` or `SessionPayload`, avoiding multi-GB intermediate copies).
    /// When `skip_dir_supersede_scan` is true (used by `Session3TierManager` which maintains an
    /// authoritative in-memory index), skips the redundant per-save O(N) directory header scan.
    template <typename RecordLike>
    bool save_record(const RecordLike& rec, std::string* out_path = nullptr,
                     bool* rejected_for_floor = nullptr,
                     std::vector<std::filesystem::path>* evicted_out = nullptr,
                     bool skip_dir_supersede_scan = false,
                     const std::vector<std::filesystem::path>* extra_protected = nullptr,
                     bool skip_prune = false,
                     bool skip_floor_reclaim = false) const {
        if (rejected_for_floor) *rejected_for_floor = false;
        if (!enabled() || rec.ids.empty() || rec.ids.size() > session_disk_detail::kMaxTokens ||
            rec.image_spans.size() > session_disk_detail::kMaxImageSpans) {
            return false;
        }

        const uint64_t total_bytes = serialized_bytes(rec);
        if (total_bytes > max_bytes_) return false;

        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) return false;

        // Enforce >= min_free_bytes_ free-disk floor before creating the temp file.
        if (!ensure_free_floor(total_bytes, rejected_for_floor, evicted_out, extra_protected, !skip_floor_reclaim)) {
            return false;
        }

        SessionDiskHeaderV2 hdr{};
        hdr.version = 2;
        hdr.kv_format = rec.kv_format;
        hdr.model_key = rec.model_key;
        hdr.geometry_key = rec.geometry_key;
        hdr.n_tokens = static_cast<uint32_t>(rec.ids.size());
        hdr.ring_min_pos = rec.ring_min_pos;
        hdr.n_image_spans = static_cast<uint32_t>(rec.image_spans.size());
        hdr.flags = session_encode_flags(!rec.meta.empty(), rec.rope_delta);
        hdr.rows_bytes = rec.rows.size();
        hdr.rings_bytes = rec.rings.size();
        hdr.heat_bytes = rec.heat.size() * sizeof(uint16_t);
        hdr.meta_bytes = rec.meta.size();
        hdr.payload_hash = session_disk_detail::compute_v2_payload_hash(rec);
        hdr.header_hash = session_header_checksum_v2(hdr);

        const std::filesystem::path final_path = path_for_record(rec);
        static std::atomic<uint64_t> seq{0};
        const uint64_t s = seq.fetch_add(1, std::memory_order_relaxed);
        const unsigned long pid = session_disk_detail::current_pid();
        const std::filesystem::path tmp_path =
            std::filesystem::path(dir_) /
            (final_path.filename().string() + ".tmp." + std::to_string(pid) + "." + std::to_string(s));

        session_disk_detail::RawIo io;
        if (!io.create_exclusive(tmp_path)) return false;
        session_disk_detail::AlignedWriter wr(io);
        bool ok = wr.ok() &&
                  wr.write(&hdr, sizeof(hdr)) &&
                  wr.write(rec.ids.data(), rec.ids.size() * sizeof(int32_t)) &&
                  (rec.image_spans.empty() ||
                   wr.write(rec.image_spans.data(), rec.image_spans.size() * sizeof(SessionImageSpan))) &&
                  (rec.rows.empty() || wr.write(rec.rows.data(), rec.rows.size())) &&
                  (rec.rings.empty() || wr.write(rec.rings.data(), rec.rings.size())) &&
                  (rec.heat.empty() || wr.write(rec.heat.data(), rec.heat.size() * sizeof(uint16_t))) &&
                  (rec.meta.empty() || wr.write(rec.meta.data(), rec.meta.size()));
        ok = wr.finish() && ok;
        if (!ok) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        if (!session_disk_detail::atomic_publish_file(tmp_path, final_path)) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }

        // W2-6: Delta-aware supersede cleanup — if an existing parked `.stpark` in `dir_` is a strict
        // prefix of this newly published conversation (same model/geometry/kv_format/image_spans),
        // atomically remove the superseded shorter prefix file so multi-turn chats don't duplicate
        // N full copies on SSD!
        if (!skip_dir_supersede_scan) {
            std::error_code dec;
            for (const auto& entry : std::filesystem::directory_iterator(dir_, dec)) {
                if (dec) break;
                std::error_code e2;
                if (!entry.is_regular_file(e2) || entry.path() == final_path ||
                    is_extra_protected(entry.path(), extra_protected) ||
                    entry.path().extension() != ".stpark") continue;
                SessionDiskMeta old_meta{};
                std::vector<int32_t> old_ids;
                std::vector<SessionImageSpan> old_spans;
                if (!peek_metadata(entry.path(), rec.model_key, rec.geometry_key, rec.kv_format,
                                   old_meta, old_ids, old_spans)) continue;
                if (old_ids.empty() || old_ids.size() >= rec.ids.size()) continue;
                if (old_spans.size() > rec.image_spans.size()) continue;
                if (!std::equal(old_spans.begin(), old_spans.end(), rec.image_spans.begin())) continue;
                if (std::equal(old_ids.begin(), old_ids.end(), rec.ids.begin())) {
                    if (std::filesystem::remove(entry.path(), e2) && !e2) {
                        ++delta_supersedes_;
                        if (evicted_out) evicted_out->push_back(entry.path());
                    }
                }
            }
        }

        if (!skip_prune) prune_disk(evicted_out, &final_path, extra_protected);
        if (out_path) *out_path = final_path.string();
        return true;
    }

    bool save(const SessionDiskRecord& rec, std::string* out_path = nullptr,
              bool* rejected_for_floor = nullptr,
              std::vector<std::filesystem::path>* evicted_out = nullptr) const {
        return save_record(rec, out_path, rejected_for_floor, evicted_out, false);
    }

    void note_delta_supersede() const noexcept { ++delta_supersedes_; }

    uint64_t delta_supersedes() const noexcept { return delta_supersedes_; }

    /// Touch access/mtime on restore so active sessions stay MRU on disk.
    static void touch_file(const std::filesystem::path& path) noexcept {
        std::error_code ec;
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
    }

    /// Inspect only header + token IDs + vision image spans of a parked STHY4PK1 or STHY4PK2 file
    /// without reading gigabytes of KV payload.
    static bool peek_metadata(const std::filesystem::path& path, uint64_t expected_model_key,
                              uint64_t expected_geom_key, uint32_t expected_kv_format,
                              SessionDiskMeta& meta_out, std::vector<int32_t>& ids_out,
                              std::vector<SessionImageSpan>& spans_out) {
        ids_out.clear();
        spans_out.clear();
        session_disk_detail::RawIo io;
        uint64_t fsz = 0;
#ifdef _WIN32
        if (!io.open_read_regular(path, fsz)) return false;
#else
        if (!io.open_read_regular(path, fsz, /*allow_direct=*/false)) return false;
#endif
        if (fsz < sizeof(SessionDiskHeader)) return false;
        session_disk_detail::AlignedReader rd(io, 64u << 10);
        if (!rd.ok()) return false;

        char magic[8] = {};
        if (!rd.read(magic, sizeof(magic))) return false;

        if (std::memcmp(magic, "STHY4PK2", 8) == 0) {
            if (fsz < sizeof(SessionDiskHeaderV2)) return false;
            SessionDiskHeaderV2 hdr{};
            std::memcpy(hdr.magic, magic, 8);
            if (!rd.read(reinterpret_cast<uint8_t*>(&hdr) + 8, sizeof(hdr) - 8)) return false;
            uint64_t want = 0;
            if (hdr.version != 2 ||
                hdr.header_hash != session_header_checksum_v2(hdr) ||
                hdr.model_key != expected_model_key ||
                hdr.geometry_key != expected_geom_key ||
                hdr.kv_format != expected_kv_format ||
                hdr.n_tokens == 0 || hdr.n_tokens > session_disk_detail::kMaxTokens ||
                hdr.n_image_spans > session_disk_detail::kMaxImageSpans ||
                (hdr.heat_bytes % sizeof(uint16_t)) != 0 ||
                !session_disk_detail::compute_v2_file_size(hdr, want) ||
                fsz != want) {
                return false;
            }
            ids_out.resize(hdr.n_tokens);
            if (!rd.read(ids_out.data(), ids_out.size() * sizeof(int32_t))) {
                ids_out.clear();
                return false;
            }
            spans_out.resize(hdr.n_image_spans);
            if (!spans_out.empty() && !rd.read(spans_out.data(), spans_out.size() * sizeof(SessionImageSpan))) {
                ids_out.clear();
                spans_out.clear();
                return false;
            }
            meta_out = SessionDiskMeta{
                hdr.version, hdr.kv_format, hdr.model_key, hdr.geometry_key,
                hdr.n_tokens, hdr.ring_min_pos, hdr.n_image_spans,
                session_decode_rope_delta(hdr.flags),
                hdr.rows_bytes, hdr.rings_bytes, hdr.heat_bytes, hdr.meta_bytes, fsz
            };
            return true;
        }

        if (std::memcmp(magic, "STHY4PK1", 8) == 0) {
            SessionDiskHeader hdr{};
            std::memcpy(hdr.magic, magic, 8);
            if (!rd.read(reinterpret_cast<uint8_t*>(&hdr) + 8, sizeof(hdr) - 8)) return false;
            uint64_t want = 0;
            if (hdr.version != 1 ||
                hdr.header_hash != session_header_checksum(hdr) ||
                hdr.model_key != expected_model_key ||
                hdr.geometry_key != expected_geom_key ||
                hdr.kv_format != expected_kv_format ||
                hdr.n_tokens == 0 || hdr.n_tokens > session_disk_detail::kMaxTokens ||
                (hdr.heat_bytes % sizeof(uint16_t)) != 0 ||
                !session_disk_detail::compute_v1_file_size(hdr, want) ||
                fsz != want) {
                return false;
            }
            ids_out.resize(hdr.n_tokens);
            if (!rd.read(ids_out.data(), ids_out.size() * sizeof(int32_t))) {
                ids_out.clear();
                return false;
            }
            meta_out = SessionDiskMeta{
                hdr.version, hdr.kv_format, hdr.model_key, hdr.geometry_key,
                hdr.n_tokens, hdr.ring_min_pos, 0u, 0,
                hdr.rows_bytes, hdr.rings_bytes, hdr.heat_bytes, 0ull, fsz
            };
            return true;
        }
        return false;
    }

    /// Backwards-compatible v1/v2 header peek helper.
    static bool peek_header_and_ids(const std::filesystem::path& path, uint64_t expected_model_key,
                                    uint64_t expected_geom_key, uint32_t expected_kv_format,
                                    SessionDiskHeader& hdr_out, std::vector<int32_t>& ids_out) {
        SessionDiskMeta meta{};
        std::vector<SessionImageSpan> spans;
        if (!peek_metadata(path, expected_model_key, expected_geom_key, expected_kv_format, meta, ids_out, spans))
            return false;
        hdr_out = SessionDiskHeader{};
        if (meta.version == 2) std::memcpy(hdr_out.magic, "STHY4PK2", 8);
        hdr_out.version = meta.version;
        hdr_out.kv_format = meta.kv_format;
        hdr_out.model_key = meta.model_key;
        hdr_out.geometry_key = meta.geometry_key;
        hdr_out.n_tokens = meta.n_tokens;
        hdr_out.ring_min_pos = meta.ring_min_pos;
        hdr_out.rows_bytes = meta.rows_bytes;
        hdr_out.rings_bytes = meta.rings_bytes;
        hdr_out.heat_bytes = meta.heat_bytes;
        return true;
    }

    /// Load and fully checksum-verify an already-opened parked STHY4PK1 (v1) or STHY4PK2 (v2) file handle.
    /// Holding an open handle from selection time protects the read against concurrent unlink/prune.
    static bool load_verified_open(session_disk_detail::RawIo& io, uint64_t fsz,
                                   uint64_t expected_model_key, uint64_t expected_geom_key,
                                   uint32_t expected_kv_format, SessionDiskRecord& rec_out) {
        if (fsz < sizeof(SessionDiskHeader)) return false;
        const std::size_t blk = fsz <= (64u << 10) ? (64u << 10) : session_disk_detail::kIoBlockBytes;
        session_disk_detail::AlignedReader rd(io, blk);
        if (!rd.ok()) return false;

        char magic[8] = {};
        if (!rd.read(magic, sizeof(magic))) return false;

        if (std::memcmp(magic, "STHY4PK2", 8) == 0) {
            if (fsz < sizeof(SessionDiskHeaderV2)) return false;
            SessionDiskHeaderV2 hdr{};
            std::memcpy(hdr.magic, magic, 8);
            if (!rd.read(reinterpret_cast<uint8_t*>(&hdr) + 8, sizeof(hdr) - 8)) return false;
            uint64_t want = 0;
            if (hdr.version != 2 ||
                hdr.header_hash != session_header_checksum_v2(hdr) ||
                hdr.model_key != expected_model_key ||
                hdr.geometry_key != expected_geom_key ||
                hdr.kv_format != expected_kv_format ||
                hdr.n_tokens == 0 || hdr.n_tokens > session_disk_detail::kMaxTokens ||
                hdr.n_image_spans > session_disk_detail::kMaxImageSpans ||
                (hdr.heat_bytes % sizeof(uint16_t)) != 0 ||
                !session_disk_detail::compute_v2_file_size(hdr, want) ||
                fsz != want) {
                return false;
            }
            SessionDiskRecord rec;
            rec.kv_format = hdr.kv_format;
            rec.model_key = hdr.model_key;
            rec.geometry_key = hdr.geometry_key;
            rec.ring_min_pos = hdr.ring_min_pos;
            rec.rope_delta = session_decode_rope_delta(hdr.flags);
            rec.ids.resize(hdr.n_tokens);
            rec.image_spans.resize(hdr.n_image_spans);
            rec.rows.resize(static_cast<std::size_t>(hdr.rows_bytes));
            rec.rings.resize(static_cast<std::size_t>(hdr.rings_bytes));
            rec.heat.resize(static_cast<std::size_t>(hdr.heat_bytes / sizeof(uint16_t)));
            rec.meta.resize(static_cast<std::size_t>(hdr.meta_bytes));

            const bool ok =
                rd.read(rec.ids.data(), rec.ids.size() * sizeof(int32_t)) &&
                (rec.image_spans.empty() ||
                 rd.read(rec.image_spans.data(), rec.image_spans.size() * sizeof(SessionImageSpan))) &&
                (rec.rows.empty() || rd.read(rec.rows.data(), rec.rows.size())) &&
                (rec.rings.empty() || rd.read(rec.rings.data(), rec.rings.size())) &&
                (rec.heat.empty() || rd.read(rec.heat.data(), rec.heat.size() * sizeof(uint16_t))) &&
                (rec.meta.empty() || rd.read(rec.meta.data(), rec.meta.size()));
            if (!ok) return false;
            if (session_disk_detail::compute_v2_payload_hash(rec) != hdr.payload_hash) return false;
            rec_out = std::move(rec);
            return true;
        }

        if (std::memcmp(magic, "STHY4PK1", 8) == 0) {
            SessionDiskHeader hdr{};
            std::memcpy(hdr.magic, magic, 8);
            if (!rd.read(reinterpret_cast<uint8_t*>(&hdr) + 8, sizeof(hdr) - 8)) return false;
            uint64_t want = 0;
            if (hdr.version != 1 ||
                hdr.header_hash != session_header_checksum(hdr) ||
                hdr.model_key != expected_model_key ||
                hdr.geometry_key != expected_geom_key ||
                hdr.kv_format != expected_kv_format ||
                hdr.n_tokens == 0 || hdr.n_tokens > session_disk_detail::kMaxTokens ||
                (hdr.heat_bytes % sizeof(uint16_t)) != 0 ||
                !session_disk_detail::compute_v1_file_size(hdr, want) ||
                fsz != want) {
                return false;
            }
            SessionDiskRecord rec;
            rec.kv_format = hdr.kv_format;
            rec.model_key = hdr.model_key;
            rec.geometry_key = hdr.geometry_key;
            rec.ring_min_pos = hdr.ring_min_pos;
            rec.rope_delta = 0;
            rec.ids.resize(hdr.n_tokens);
            rec.rows.resize(static_cast<std::size_t>(hdr.rows_bytes));
            rec.rings.resize(static_cast<std::size_t>(hdr.rings_bytes));
            rec.heat.resize(static_cast<std::size_t>(hdr.heat_bytes / sizeof(uint16_t)));

            const bool ok =
                rd.read(rec.ids.data(), rec.ids.size() * sizeof(int32_t)) &&
                (rec.rows.empty() || rd.read(rec.rows.data(), rec.rows.size())) &&
                (rec.rings.empty() || rd.read(rec.rings.data(), rec.rings.size())) &&
                (rec.heat.empty() || rd.read(rec.heat.data(), rec.heat.size() * sizeof(uint16_t)));
            if (!ok) return false;

            uint64_t ph = session_fnv1a_init();
            ph = session_fnv1a_update(ph, rec.ids.data(), rec.ids.size() * sizeof(int32_t));
            if (!rec.rows.empty()) ph = session_fnv1a_update(ph, rec.rows.data(), rec.rows.size());
            if (!rec.rings.empty()) ph = session_fnv1a_update(ph, rec.rings.data(), rec.rings.size());
            if (!rec.heat.empty()) ph = session_fnv1a_update(ph, rec.heat.data(), rec.heat.size() * sizeof(uint16_t));
            if (ph != hdr.payload_hash) return false;

            rec_out = std::move(rec);
            return true;
        }
        return false;
    }

    /// Load and fully checksum-verify a parked STHY4PK1 (v1) or STHY4PK2 (v2) session file.
    /// Uses Linux O_DIRECT aligned reads when available (falling back cleanly to buffered I/O).
    static bool load_verified(const std::filesystem::path& path, uint64_t expected_model_key,
                              uint64_t expected_geom_key, uint32_t expected_kv_format,
                              SessionDiskRecord& rec_out) {
        session_disk_detail::RawIo io;
        uint64_t fsz = 0;
        if (!io.open_read_regular(path, fsz)) return false;
        return load_verified_open(io, fsz, expected_model_key, expected_geom_key, expected_kv_format, rec_out);
    }

    /// Scan `dir_` for the best verified parked session matching `(model_key, geom_key, kv_format)`
    /// whose aligned, image-span-safe shared prefix with `prompt` exceeds `min_prefix`.
    bool find_best_and_load(uint64_t model_key, uint64_t geom_key, uint32_t kv_format,
                            const std::vector<int32_t>& prompt, int align_group, int min_prefix,
                            SessionDiskRecord& rec_out, int& matched_prefix_out,
                            const std::vector<SessionImageSpan>& prompt_images = {}) const {
        matched_prefix_out = 0;
        if (!enabled() || prompt.size() < 2) return false;
        std::error_code ec;
        if (!std::filesystem::exists(dir_, ec)) return false;

        const int group = std::max(1, align_group);
        const int last = static_cast<int>(prompt.size()) - 1;
        std::filesystem::path best_path;
        int best_n = min_prefix;

        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            std::error_code e2;
            if (!entry.is_regular_file(e2) || entry.path().extension() != ".stpark") continue;
            SessionDiskMeta meta{};
            std::vector<int32_t> ids;
            std::vector<SessionImageSpan> spans;
            if (!peek_metadata(entry.path(), model_key, geom_key, kv_format, meta, ids, spans)) continue;
            const int lim = std::min(static_cast<int>(ids.size()), last);
            int common = 0;
            while (common < lim && ids[static_cast<std::size_t>(common)] == prompt[static_cast<std::size_t>(common)])
                ++common;
            const int safe = image_safe_prefix_spans(common, spans, prompt_images);
            const int aligned = safe - (safe % group);
            if (aligned > best_n) {
                best_n = aligned;
                best_path = entry.path();
            }
        }
        if (best_path.empty()) return false;
        if (!load_verified(best_path, model_key, geom_key, kv_format, rec_out)) return false;
        touch_file(best_path);
        matched_prefix_out = best_n;
        return true;
    }

    /// Prune oldest `.stpark` files until count <= `max_files_` and bytes <= `max_bytes_`.
    /// Never removes `protect_path` or any path in `extra_protected`.
    std::size_t prune_disk(std::vector<std::filesystem::path>* evicted_out = nullptr,
                           const std::filesystem::path* protect_path = nullptr,
                           const std::vector<std::filesystem::path>* extra_protected = nullptr) const {
        if (dir_.empty()) return 0;
        std::error_code ec;
        if (!std::filesystem::exists(dir_, ec)) return 0;
        struct Item {
            std::filesystem::path path;
            std::filesystem::file_time_type mtime;
            uint64_t size = 0;
            bool protected_file = false;
        };
        std::vector<Item> items;
        uint64_t total = 0;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            std::error_code e2;
            if (!entry.is_regular_file(e2) || entry.path().extension() != ".stpark") continue;
            const uint64_t sz = entry.file_size(e2);
            const auto mt = entry.last_write_time(e2);
            if (e2) continue;
            const bool prot = (protect_path != nullptr && entry.path() == *protect_path) ||
                              is_extra_protected(entry.path(), extra_protected);
            items.push_back({entry.path(), mt, sz, prot});
            total += sz;
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            if (a.mtime != b.mtime) return a.mtime < b.mtime;
            return a.path.filename().string() < b.path.filename().string();
        });
        std::size_t evicted = 0;
        int remaining = static_cast<int>(items.size());
        for (const auto& it : items) {
            if (remaining <= max_files_ && total <= max_bytes_) break;
            if (it.protected_file) continue;
            std::error_code e2;
            if (std::filesystem::remove(it.path, e2) && !e2) {
                total -= it.size;
                --remaining;
                ++evicted;
                if (evicted_out) evicted_out->push_back(it.path);
            }
        }
        return evicted;
    }

private:
    static bool is_extra_protected(const std::filesystem::path& p,
                                   const std::vector<std::filesystem::path>* extra_protected) noexcept {
        if (extra_protected == nullptr || extra_protected->empty()) return false;
        for (const auto& ep : *extra_protected) {
            if (ep == p) return true;
        }
        return false;
    }

    bool query_free_space(uint64_t& out) const {
        if (free_space_fn_) return free_space_fn_(dir_, out);
        return session_disk_detail::default_disk_free_bytes(dir_, out);
    }

    uint64_t reclaim_oldest_bytes(uint64_t need_bytes, std::vector<std::filesystem::path>* evicted_out,
                                  const std::vector<std::filesystem::path>* extra_protected = nullptr) const {
        if (dir_.empty() || need_bytes == 0) return 0;
        std::error_code ec;
        struct Item {
            std::filesystem::path path;
            std::filesystem::file_time_type mtime;
            uint64_t size = 0;
        };
        std::vector<Item> items;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
            if (ec) break;
            std::error_code e2;
            if (!entry.is_regular_file(e2) || entry.path().extension() != ".stpark" ||
                is_extra_protected(entry.path(), extra_protected)) continue;
            const uint64_t sz = entry.file_size(e2);
            const auto mt = entry.last_write_time(e2);
            if (!e2) items.push_back({entry.path(), mt, sz});
        }
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            if (a.mtime != b.mtime) return a.mtime < b.mtime;
            return a.path.filename().string() < b.path.filename().string();
        });
        uint64_t freed = 0;
        for (const auto& it : items) {
            if (freed >= need_bytes) break;
            std::error_code e2;
            if (std::filesystem::remove(it.path, e2) && !e2) {
                freed += it.size;
                if (evicted_out) evicted_out->push_back(it.path);
            }
        }
        return freed;
    }

    std::string dir_;
    uint64_t max_bytes_ = kDefaultMaxBytes;
    int max_files_ = kDefaultMaxFiles;
    uint64_t min_free_bytes_ = kDefaultMinFreeBytes;
    FreeSpaceFn free_space_fn_;
    mutable uint64_t delta_supersedes_ = 0;
};

} // namespace strata::hy4_flash
