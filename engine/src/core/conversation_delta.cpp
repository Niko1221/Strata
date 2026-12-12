// Strata conversation cache v2, Route A — S1 implementation.
//
// One store, one writer, one branch.  Immutable page-aligned K/V segments, append-only branch log, immutable
// manifest.<gen> generations behind a dual-slot head, content-addressed full state blobs.  See A-DESIGN Rev2 and
// A-S1-GO.  CPU-only, POSIX-only prototype; no CUDA calls.
#include "strata/core/conversation_delta.hpp"
#include "strata/core/progress.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1 << 0)
#endif

static_assert(std::endian::native == std::endian::little,
              "the v2 delta store is little-endian only (like session files v1)");

namespace strata::core::delta {
namespace {

namespace fs = std::filesystem;

constexpr uint64_t kSeedIdentity = 0x5354524154415632ull;
constexpr uint64_t kSeedManifest = 0x4d414e4946455354ull;
constexpr uint64_t kSeedEntry = 0x4252414e43484c47ull;
constexpr uint64_t kSeedSegment = 0x5345474d454e5432ull;
constexpr uint64_t kSeedState = 0x5354415445424c42ull;
constexpr uint64_t kSeedToken = 0x544f4b454e434841ull;
constexpr uint64_t kSeedKvChain = 0x4b56434841494e31ull;
constexpr uint64_t kSeedCommit = 0x434f4d4d49543132ull;
constexpr uint64_t kSeedPovr = 0x504f565231323334ull;

constexpr size_t kPageSize = 4096;
constexpr size_t kSegmentHeader = 512;
constexpr size_t kStateHeader = 4096;
constexpr size_t kLogEntryV1 = 128;
constexpr size_t kLogEntry = 192;   // Gate B format v2 branch entry
constexpr size_t kHeadSlot = 4096;
constexpr size_t kHeadBytes = 2 * kHeadSlot;
constexpr uint64_t kMaxManifestBytes = 64u << 20;

constexpr char kStoreMagic[8] = {'S', 'T', 'R', 'D', 'E', 'L', 'T', 'A'};
constexpr char kSegmentMagic[8] = {'S', 'T', 'R', 'K', 'V', 'S', '0', '1'};
constexpr char kStateMagic[8] = {'S', 'T', 'R', 'K', 'S', 'T', '0', '1'};
constexpr char kHeadMagic[8] = {'S', 'T', 'R', 'H', 'E', 'A', 'D', '1'};
constexpr char kPovrMagic[8] = {'S', 'T', 'R', 'P', 'O', 'V', '1', '1'};

constexpr uint32_t kSegmentVersion = 1;
constexpr uint32_t kStateVersion = 1;
constexpr uint32_t kHeadVersion = 1;
constexpr uint32_t kLogMagic = 0x474f4c4bu;

enum EntryKind : uint16_t { kBase = 1, kV1Base = 2, kAppend = 3, kTrunc = 4, kNoop = 5 };
enum BranchFlags : uint32_t { kDefaultBranch = 1, kPinnedBranch = 2, kRetiredBranch = 4 };
enum HeadFlags : uint32_t { kHeadDemoted = 1 };
// kBoundaryCkpt: the one non-head checkpoint S1 keeps state for: the deepest checkpoint below the head, which the
// engine takes at the last <|im_start|> of the prompt (the turn boundary).  A content-only OpenAI-style next request
// re-renders the earlier assistant reply without its reasoning, so it diverges after that boundary and cannot use the
// exact head; this state is what it can still reuse.  kDemotedCkpt has no state and is not restorable.
enum CkptFlags : uint32_t { kLiveCkpt = 1, kPinnedCkpt = 2, kDemotedCkpt = 4, kBoundaryCkpt = 8 };

StoreError errno_error(int e) {
    switch (e) {
        case ENOSPC:
#ifdef EDQUOT
        case EDQUOT:
#endif
        case EFBIG: return StoreError::storage;
        case ENOMEM: return StoreError::memory;
        default: return StoreError::io;
    }
}
bool fail(std::string& error, StoreError kind, const std::string& text, StoreStatus* status = nullptr) {
    error = "delta store: " + text;
    if (status) status->error = kind;
    return false;
}
bool fail_errno(std::string& error, const char* what, int e, StoreStatus* status = nullptr) {
    return fail(error, errno_error(e), std::string(what) + ": " + std::strerror(e), status);
}
bool dir_flush_ok(int e) { return e == EINVAL || e == ENOTSUP; }

StoreError infer_store_error(const std::string& e) {
    auto has = [&](const char* s) { return e.find(s) != std::string::npos; };
    if (has("out of memory") || has("allocation") || has("RAM preflight") || has("state size overflow") ||
        has("not enough RAM") || has("memory"))
        return StoreError::memory;
    if (has("free-space") || has("No space") || has("statvfs") || has("storage") || has("disk space") ||
        has("disk full"))
        return StoreError::storage;
    if (has("open") || has("read") || has("pread") || has("fstat") || has("statvfs") || has("write") ||
        has("fsync") || has("rename") || has("link") || has("lstat"))
        return StoreError::io;
    return StoreError::invalid;
}
bool structural_error(const std::string& e) {
    static const char* k[] = {"both head manifests", "manifest", "head slot", "head file", "invalid head",
                              "branch log", "branch-log", "segment", "corrupt_segment", "state header", "state payload",
                              "state size", "state fd", "page checksum", "page coverage", "base changed",
                              "checksum mismatch", "store has no layer", "store head", "TRUNC view",
                              "POVR", "sidecar checksum", "not a v2 manifest", "not an SPM3"};
    for (const char* kk : k) if (e.find(kk) != std::string::npos) return true;
    return false;
}
struct StatusOnError {
    StoreStatus* st;
    const std::string& err;
    ~StatusOnError() {
        if (st && st->error == StoreError::none && !err.empty()) {
            st->error = infer_store_error(err);
            if (st->error == StoreError::invalid && structural_error(err)) st->corrupt = true;
        }
    }
};

uint64_t now_seconds() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::seconds>(
                   std::chrono::system_clock::now().time_since_epoch())
            .count();
}
uint64_t div_up(uint64_t a, uint64_t b) { return b ? (a + b - 1) / b : 0; }

struct Writer {
    std::vector<uint8_t> b;
    void raw(const void* p, size_t n) { const auto* q = (const uint8_t*) p; b.insert(b.end(), q, q + n); }
    void u8(uint8_t v) { b.push_back(v); }
    void u16(uint16_t v) { raw(&v, 2); }
    void u32(uint32_t v) { raw(&v, 4); }
    void u64(uint64_t v) { raw(&v, 8); }
    void i64(int64_t v) { raw(&v, 8); }
    void flag(bool v) { u8(v ? 1 : 0); }
    void str(const std::string& s) { u64(s.size()); raw(s.data(), s.size()); }
    void zeros(size_t n) { b.insert(b.end(), n, 0); }
    void pad(size_t n) { if (b.size() < n) zeros(n - b.size()); }
};
struct Reader {
    const uint8_t* p = nullptr;
    size_t n = 0, at = 0;
    bool ok = true;
    Reader() = default;
    Reader(const void* d, size_t s) : p((const uint8_t*) d), n(s) {}
    bool need(size_t c) { if (!ok || c > n - at) { ok = false; return false; } return true; }
    const uint8_t* raw(size_t c) { if (!need(c)) return nullptr; auto* q = p + at; at += c; return q; }
    uint8_t u8() { auto* q = raw(1); return q ? *q : 0; }
    uint16_t u16() { auto* q = raw(2); uint16_t v = 0; if (q) std::memcpy(&v, q, 2); return v; }
    uint32_t u32() { auto* q = raw(4); uint32_t v = 0; if (q) std::memcpy(&v, q, 4); return v; }
    uint64_t u64() { auto* q = raw(8); uint64_t v = 0; if (q) std::memcpy(&v, q, 8); return v; }
    int64_t i64() { return (int64_t) u64(); }
    bool flag() { return u8() != 0; }
    std::string str(size_t max = 1u << 20) {
        const uint64_t k = u64();
        if (!ok || k > max || !need((size_t) k)) { ok = false; return {}; }
        auto* q = raw((size_t) k);
        return std::string((const char*) q, (size_t) k);
    }
    void skip(size_t c) { (void) raw(c); }
};

bool read_at(int fd, uint64_t off, void* dst, size_t n, std::string& error) {
    auto* p = (uint8_t*) dst;
    while (n) {
        const ssize_t got = ::pread(fd, p, n, (off_t) off);
        if (got < 0) { if (errno == EINTR) continue; return fail_errno(error, "pread", errno); }
        if (got == 0) return fail(error, StoreError::invalid, "unexpected end of file");
        p += got; off += (uint64_t) got; n -= (size_t) got;
    }
    return true;
}
bool write_at(int fd, uint64_t off, const void* src, size_t n, std::string& error) {
    const auto* p = (const uint8_t*) src;
    while (n) {
        const ssize_t put = ::pwrite(fd, p, n, (off_t) off);
        if (put < 0) { if (errno == EINTR) continue; return fail_errno(error, "pwrite", errno); }
        if (put == 0) return fail(error, StoreError::io, "pwrite wrote 0 bytes");
        p += put; off += (uint64_t) put; n -= (size_t) put;
    }
    return true;
}
bool fsync_dir(const std::string& dir, StoreStatus* status, std::string& error) {
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open directory", errno, status);
    bool ok = true;
    if (::fsync(fd) != 0) {
        if (dir_flush_ok(errno)) { if (status) status->dir_flush_unsupported = true; }
        else ok = fail_errno(error, "fsync directory", errno, status);
    }
    ::close(fd);
    return ok;
}
bool fsync_dir_fault(const std::string& dir, const std::function<int(const char*)>& fault, const char* step,
                      StoreStatus* status, std::string& error) {
    if (fault) { const int e = fault(step); if (e) return fail_errno(error, "injected directory flush", e, status); }
    return fsync_dir(dir, status, error);
}

bool path_regular(const std::string& p, struct stat* st = nullptr) {
    struct stat s{};
    if (::lstat(p.c_str(), &s) != 0 || !S_ISREG(s.st_mode)) return false;
    if (st) *st = s;
    return true;
}
bool path_dir(const std::string& p) {
    struct stat s{};
    return ::lstat(p.c_str(), &s) == 0 && S_ISDIR(s.st_mode);
}
bool path_exists(const std::string& p) { struct stat s{}; return ::lstat(p.c_str(), &s) == 0; }
bool make_dir(const std::string& dir, std::string& error) {
    if (::mkdir(dir.c_str(), 0700) == 0) return true;
    if (errno == EEXIST) return path_dir(dir) ? true : fail(error, StoreError::invalid, dir + " is not a directory");
    return fail_errno(error, "mkdir", errno);
}
std::vector<std::string> list_dir(const std::string& dir) {
    std::vector<std::string> v;
    DIR* d = ::opendir(dir.c_str());
    if (!d) return v;
    while (dirent* e = ::readdir(d)) {
        std::string n = e->d_name;
        if (n != "." && n != "..") v.push_back(n);
    }
    ::closedir(d);
    std::sort(v.begin(), v.end());
    return v;
}
bool read_file(const std::string& path, std::vector<uint8_t>& out, uint64_t max_bytes, std::string& error) {
    struct stat st{};
    if (!path_regular(path, &st)) return fail(error, StoreError::invalid, path + " is not a regular file");
    if ((uint64_t) st.st_size > max_bytes) return fail(error, StoreError::invalid, path + " is too large");
    out.resize((size_t) st.st_size);
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open", errno);
    const bool ok = read_at(fd, 0, out.data(), out.size(), error);
    ::close(fd);
    return ok;
}
bool file_hash64(const std::string& path, uint64_t* bytes, uint64_t& hash, std::string& error) {
    struct stat st{};
    if (!path_regular(path, &st)) return fail(error, StoreError::invalid, path + " is not a regular file");
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open", errno);
    SessionHasher h(kSeedIdentity);
    std::vector<uint8_t> buf(1 << 20);
    uint64_t off = 0;
    bool ok = true;
    while (ok && off < (uint64_t) st.st_size) {
        const size_t n = (size_t) std::min<uint64_t>(buf.size(), (uint64_t) st.st_size - off);
        if (!read_at(fd, off, buf.data(), n, error)) { ok = false; break; }
        h.update(buf.data(), n);
        off += n;
    }
    ::close(fd);
    if (!ok) return false;
    if (bytes) *bytes = (uint64_t) st.st_size;
    hash = h.digest();
    return true;
}

bool free_bytes_for(const std::string& dir, uint64_t& out, std::string& error) {
    struct statvfs sv{};
    if (::statvfs(dir.c_str(), &sv) != 0) return fail_errno(error, "statvfs", errno);
    out = (uint64_t) sv.f_bavail * (uint64_t) sv.f_frsize;
    return true;
}
uint64_t physical_store_bytes(const std::string& dir);
bool capacity_delta_ok(const std::string& dir, uint64_t capacity, uint64_t need, std::string& error) {
    if (!capacity) return true;
    const uint64_t used = physical_store_bytes(dir);
    if (need > capacity || used > capacity - need)
        return fail(error, StoreError::storage, "append/branch would exceed the store capacity");
    return true;
}
uint64_t physical_store_bytes(const std::string& dir) {
    uint64_t total = 0;
    for (const auto& name : list_dir(dir)) {
        if (name == ".lock") continue;
        struct stat st{};
        if (path_regular(dir + "/" + name, &st)) total += (uint64_t) st.st_size;
    }
    return total;
}

std::string hex64(uint64_t v) { char b[24]; std::snprintf(b, sizeof b, "%016" PRIx64, v); return b; }
std::string hexid(const StoreId& id) { return hex64(id.lo) + hex64(id.hi); }
std::string manifest_name(uint64_t gen) { char b[40]; std::snprintf(b, sizeof b, "manifest.%020" PRIu64, gen); return b; }
std::string branch_log_name(const StoreId& id) { return "b-" + hexid(id) + ".log"; }
std::string segment_name(const StoreId& id) { return "s-" + hexid(id) + ".kv"; }
std::string state_name(const StoreId& id) { return "st-" + hexid(id) + ".state"; }
StoreId make_id(uint64_t seed, const Writer& w) {
    StoreId id;
    id.lo = session_hash64(w.b.data(), w.b.size(), seed);
    id.hi = session_hash64(w.b.data(), w.b.size(), seed ^ 0xd6e8feb86659fd93ull);
    if (!id.lo) id.lo = 1;
    if (!id.hi) id.hi = 1;
    return id;
}
StoreId make_store_id() {
    StoreId id;
    const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        const ssize_t n = ::read(fd, &id, sizeof id);
        ::close(fd);
        if (n == (ssize_t) sizeof id) {
            if (!id.lo) id.lo = 1;
            if (!id.hi) id.hi = 1;
            return id;
        }
    }
    // Deterministic fallback is only for an environment without /dev/urandom; still store-unique per process.
    Writer w;
    w.u64((uint64_t) ::getpid()); w.u64(now_seconds()); w.u64((uint64_t) (uintptr_t) &id);
    return make_id(kSeedManifest ^ 0x53544f52454944ull, w);
}

class Lock {
public:
    ~Lock() { release(); }
    bool acquire(const std::string& dir, bool exclusive, std::string& error, const char* name = ".lock",
                 int64_t timeout_ms = -1) {
        release();
        fd_ = ::open((dir + "/" + name).c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (fd_ < 0) return fail_errno(error, "open lock", errno);
        const int op = (exclusive ? LOCK_EX : LOCK_SH) | (timeout_ms >= 0 ? LOCK_NB : 0);
        const auto start = std::chrono::steady_clock::now();
        for (;;) {
            if (::flock(fd_, op) == 0) return true;
            if (errno == EINTR) continue;
            if (timeout_ms >= 0 && (errno == EWOULDBLOCK || errno == EAGAIN)) {
                const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start).count();
                if ((int64_t) elapsed >= timeout_ms) {
                    ::close(fd_); fd_ = -1;
                    return fail(error, StoreError::storage, "WRITER_BUSY: lock wait timed out");
                }
                ::usleep(1000);
                continue;
            }
            const int e = errno; ::close(fd_); fd_ = -1; return fail_errno(error, "flock", e);
        }
    }
    void release() { if (fd_ >= 0) { ::flock(fd_, LOCK_UN); ::close(fd_); fd_ = -1; } }
    bool held() const { return fd_ >= 0; }
private:
    int fd_ = -1;
};
struct Temp {
    std::string path;
    int fd = -1;
    bool keep = false;
    ~Temp() { close(); if (!keep && !path.empty()) ::unlink(path.c_str()); }
    void close() { if (fd >= 0) { ::close(fd); fd = -1; } }
};
bool temp_create(const std::string& dir, const std::string& tag, Temp& t, std::string& error) {
    std::string tmpl = dir + "/.tmp-" + tag + "-XXXXXX";
    std::vector<char> name(tmpl.begin(), tmpl.end());
    name.push_back('\0');
    t.fd = ::mkstemp(name.data());
    if (t.fd < 0) return fail_errno(error, "mkstemp", errno);
    if (::fchmod(t.fd, 0600) != 0) {
        const int e = errno; t.close(); ::unlink(t.path.c_str()); t.path.clear();
        return fail_errno(error, "fchmod", e);
    }
    t.path = name.data();
    t.keep = false;
    return true;
}
bool publish_no_replace(Temp& t, const std::string& final, const std::function<bool(std::string&)>& verify,
                        std::string& error) {
    t.close();
    if (::syscall(SYS_renameat2, AT_FDCWD, t.path.c_str(), AT_FDCWD, final.c_str(), RENAME_NOREPLACE) == 0) {
        t.keep = true; t.path.clear(); return true;
    }
    if (errno == EEXIST) {
        if (!verify(error)) return false;
        ::unlink(t.path.c_str()); t.path.clear(); t.keep = true; return true;
    }
    if (errno != EINVAL && errno != ENOSYS && errno != ENOTSUP) return fail_errno(error, "renameat2", errno);
    if (::link(t.path.c_str(), final.c_str()) == 0) {
        ::unlink(t.path.c_str()); t.path.clear(); t.keep = true; return true;
    }
    if (errno == EEXIST) {
        if (!verify(error)) return false;
        ::unlink(t.path.c_str()); t.path.clear(); t.keep = true; return true;
    }
    return fail_errno(error, "link publish", errno);
}

uint64_t token_chain_hash(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                          uint64_t upto) {
    SessionHasher h(kSeedToken);
    const uint64_t n = std::min<uint64_t>(upto, ids.size());
    h.update(&n, sizeof n);
    h.update(ids.data(), (size_t) n * 4);
    uint64_t ni = 0;
    for (const auto& k : imgs) if (k.start >= 0 && (uint64_t) k.start < n) ++ni;
    h.update(&ni, sizeof ni);
    for (const auto& k : imgs) {
        if (k.start < 0 || (uint64_t) k.start >= n) continue;
        h.update(&k.start, sizeof k.start);
        h.update(&k.hash, sizeof k.hash);
    }
    return h.digest();
}

struct LayerInfo {
    int format = 0;
    bool indexed = true;
    int64_t heads = 0, head_dim = 0, page_size = 4, idx_dim = 0;
    uint64_t bytes_per_cell[4]{};
    uint64_t page_bytes[4]{};
    uint64_t row_bytes = 0;
};
uint64_t prefix_kv_bytes(const std::vector<LayerInfo>& layers, uint64_t tokens) {
    if (layers.empty() || !tokens) return 0;
    const uint64_t page = (uint64_t) std::max<int64_t>(layers[0].page_size, 1);
    const uint64_t pages = div_up(tokens, page);
    uint64_t total = 0;
    for (const auto& l : layers) {
        for (int p = 0; p < 4; ++p) total += pages * l.page_bytes[p];
        if (l.indexed && l.row_bytes) total += (tokens / page + 1) * l.row_bytes;
    }
    return total;
}
uint64_t state_file_bytes(const ConversationCheckpoint& c) {
    return kStateHeader + c.gdn.size() + c.ple.size() + c.tails.size() + c.dead.size() + c.block_pos.size();
}
bool pin_requested(const AppendInput& in, uint64_t tokens) {
    for (uint64_t t : in.pin_tokens) if (t == tokens) return true;
    return false;
}
bool head_state_worth(StatePolicy policy, uint64_t state_bytes, uint64_t prefix_bytes) {
    if (policy == StatePolicy::exact) return true;
    if (policy == StatePolicy::kv_only) return false;
    return prefix_bytes != 0 && state_bytes <= prefix_bytes / 4;
}
bool layers_from_sources(const std::vector<SessionKvSource>& sources, uint64_t tokens, std::vector<LayerInfo>& out,
                         std::string& error) {
    out.clear();
    out.resize(sources.size());
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto& s = sources[i];
        if (s.page_size != 4)
            return fail(error, StoreError::invalid, "v2 S1 requires page_size == idx_block == 4");
        if (s.heads < 0 || s.head_dim < 0 || s.idx_dim < 0)
            return fail(error, StoreError::invalid, "K/V source has invalid geometry");
        LayerInfo l;
        l.format = s.format; l.heads = s.heads; l.head_dim = s.head_dim; l.page_size = s.page_size; l.idx_dim = s.idx_dim;
        l.indexed = s.sizes[4] != 0 || s.pooled_rows > 0;
        const uint64_t cells = div_up(tokens, (uint64_t) s.page_size) * (uint64_t) s.page_size;
        for (int p = 0; p < 4; ++p) {
            if (cells && s.sizes[p] % cells != 0)
                return fail(error, StoreError::invalid, "K/V source part is not a whole number of cells");
            l.bytes_per_cell[p] = cells ? s.sizes[p] / cells : 0;
            l.page_bytes[p] = l.bytes_per_cell[p] * (uint64_t) s.page_size;
        }
        const uint64_t rows = tokens ? tokens / (uint64_t) s.page_size + 1 : 0;
        if (l.indexed) {
            if (!rows || s.sizes[4] % rows != 0)
                return fail(error, StoreError::invalid, "K/V source pooled part is not a whole number of rows");
            l.row_bytes = s.sizes[4] / rows;
        }
        out[i] = l;
    }
    return true;
}
bool validate_sources(const std::vector<LayerInfo>& layers, const std::vector<SessionKvSource>& sources,
                      uint64_t tokens, std::string& error) {
    if (layers.size() != sources.size())
        return fail(error, StoreError::invalid, "K/V source count differs from the store's layer count");
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto& l = layers[i];
        const auto& s = sources[i];
        if (s.format != l.format || s.heads != l.heads || s.head_dim != l.head_dim || s.page_size != l.page_size ||
            s.idx_dim != l.idx_dim)
            return fail(error, StoreError::invalid, "K/V source layer has another geometry");
        const uint64_t cells = div_up(tokens, (uint64_t) l.page_size) * (uint64_t) l.page_size;
        for (int p = 0; p < 4; ++p)
            if (s.sizes[p] != cells * l.bytes_per_cell[p])
                return fail(error, StoreError::invalid, "K/V source part has the wrong size");
        if (l.indexed) {
            const uint64_t rows = tokens ? tokens / (uint64_t) l.page_size + 1 : 0;
            if (s.sizes[4] != rows * l.row_bytes)
                return fail(error, StoreError::invalid, "K/V source pooled part has the wrong size");
        } else if (s.sizes[4] != 0) {
            return fail(error, StoreError::invalid, "non-indexed K/V source has pooled bytes");
        }
        if (s.page_size != layers[0].page_size)
            return fail(error, StoreError::invalid, "S1 requires one page size across the store");
    }
    return true;
}
// ---- manifest -------------------------------------------------------------------------------------------
struct BasePart {
    uint64_t file_offset = 0, page_bytes = 0, page_count = 0, part_hash = 0;
};
struct BaseDesc {
    bool present = false;
    StoreId id;
    std::string name;
    uint64_t bytes = 0, hash = 0, live_tokens = 0;
    std::vector<LayerInfo> layers;
    std::vector<std::array<BasePart, 5>> parts;
};
struct CkptRec {
    uint64_t tokens = 0, token_chain_hash = 0, kv_chain_id = 0, full_page_chain_hash = 0;
    StoreId state_id;
    uint64_t used = 0;
    uint32_t flags = 0;
};
struct StateRec {
    StoreId id;
    uint64_t tokens = 0, token_chain_hash = 0, kv_chain_id = 0, bytes = 0, hash = 0;
    uint64_t used = 0;
    uint32_t flags = 0;
};
struct BranchRec {
    StoreId id;
    StoreId parent_branch;         // zero for a root branch
    uint64_t fork_tokens = 0;      // token D where the child diverged/rewound
    uint64_t log_bytes = 0, head_seq = 0, token_end = 0;
    uint64_t token_chain_hash = 0, kv_chain_id = 0, full_page_chain_hash = 0;
    uint64_t last_used = 0;
    uint32_t flags = 0;            // kDefaultBranch, kPinnedBranch, kRetiredBranch
    uint32_t head_flags = 0;       // kHeadDemoted
    uint32_t log_entry_bytes = 192;  // 192 = v2 branch log, 128 = retained S1 branch log
    uint32_t log_version = 2;
    uint64_t anchor_tokens = 0;    // explicit cold head anchor
    StoreId anchor_state_id;
    std::vector<CkptRec> checkpoints;
};
struct Manifest {
    uint32_t version = kManifestVersion;
    uint64_t generation = 0;
    uint64_t cache_abi = kCacheAbi;
    StoreId store_id;
    uint64_t model = 0, config = 0, geometry_digest = 0, identity_digest = 0, loop_key = 0;
    bool cvec = true;
    std::array<int64_t, 18> geometry{};
    int64_t layer_lo = 0, layer_hi = 0;
    BaseDesc base;
    std::vector<BranchRec> branches;
    uint32_t default_branch = 0;
    std::vector<StateRec> states;
    uint64_t kv_bytes = 0, kv_base_bytes = 0, state_bytes = 0, meta_bytes = 0, segment_count = 0, page_count = 0;
    uint64_t hash = 0;
    bool has_branch() const { return !branches.empty(); }
    BranchRec& default_rec() { return branches[default_branch]; }
    const BranchRec& default_rec() const { return branches[default_branch]; }
    BranchRec* find_branch(const StoreId& id) {
        for (auto& b : branches) if (b.id == id) return &b;
        return nullptr;
    }
    const BranchRec* find_branch(const StoreId& id) const {
        for (const auto& b : branches) if (b.id == id) return &b;
        return nullptr;
    }
};

void put_layer(Writer& w, const LayerInfo& l) {
    w.i64(l.format); w.i64(l.heads); w.i64(l.head_dim); w.i64(l.page_size); w.i64(l.idx_dim);
    w.u64(l.indexed ? 1 : 0); w.u64(0); w.u64(0);
}
bool get_layer(Reader& r, LayerInfo& l) {
    l.format = (int) r.i64(); l.heads = r.i64(); l.head_dim = r.i64(); l.page_size = r.i64(); l.idx_dim = r.i64();
    l.indexed = r.u64() != 0;
    (void) r.u64(); (void) r.u64();
    if (!r.ok || l.page_size != 4) return false;
    for (int p = 0; p < 4; ++p) {
        // bytes per cell are recovered from the part table after parsing; keep page_bytes zero for now
        l.bytes_per_cell[p] = 0;
        l.page_bytes[p] = 0;
    }
    l.row_bytes = 0;
    return true;
}

void put_branch_rec(Writer& w, const BranchRec& b) {
    w.u64(b.id.lo); w.u64(b.id.hi);
    w.u64(b.parent_branch.lo); w.u64(b.parent_branch.hi);
    w.u64(b.fork_tokens);
    w.u64(b.log_bytes); w.u64(b.head_seq); w.u64(b.token_end);
    w.u64(b.token_chain_hash); w.u64(b.kv_chain_id);
    w.u64(b.full_page_chain_hash); w.u64(b.last_used);
    w.u32(b.flags); w.u32(b.log_entry_bytes);
    w.u32(b.head_flags); w.u32(b.log_version);
    w.u64(b.anchor_tokens); w.u64(b.anchor_state_id.lo); w.u64(b.anchor_state_id.hi);
    w.u32((uint32_t) b.checkpoints.size()); w.u32(0);
    for (const auto& c : b.checkpoints) {
        w.u64(c.tokens); w.u64(c.token_chain_hash); w.u64(c.kv_chain_id);
        w.u64(c.full_page_chain_hash); w.u64(c.state_id.lo); w.u64(c.state_id.hi);
        w.u64(c.used); w.u32(c.flags); w.u32(0);
    }
}
bool get_branch_rec(Reader& r, BranchRec& b, uint32_t version, std::string& error) {
    b.id.lo = r.u64(); b.id.hi = r.u64();
    if (version >= 2) {
        b.parent_branch.lo = r.u64(); b.parent_branch.hi = r.u64();
        b.fork_tokens = r.u64();
    }
    b.log_bytes = r.u64(); b.head_seq = r.u64(); b.token_end = r.u64();
    b.token_chain_hash = r.u64(); b.kv_chain_id = r.u64();
    b.full_page_chain_hash = r.u64(); b.last_used = r.u64();
    b.flags = r.u32();
    b.log_entry_bytes = version >= 2 ? r.u32() : 128;
    b.log_version = version >= 2 ? 2 : 1;
    if (version >= 2) {
        b.head_flags = r.u32();
        b.log_version = r.u32();
        b.anchor_tokens = r.u64();
        b.anchor_state_id.lo = r.u64();
        b.anchor_state_id.hi = r.u64();
    }
    const uint32_t nc = r.u32();
    if (version >= 2) (void) r.u32();
    if (!r.ok || nc > 100000) return fail(error, StoreError::invalid, "bad checkpoint count");
    b.checkpoints.resize(nc);
    for (auto& c : b.checkpoints) {
        c.tokens = r.u64(); c.token_chain_hash = r.u64(); c.kv_chain_id = r.u64();
        c.full_page_chain_hash = r.u64(); c.state_id.lo = r.u64(); c.state_id.hi = r.u64();
        c.used = r.u64(); c.flags = r.u32(); (void) r.u32();
    }
    return true;
}
std::vector<uint8_t> serialize_manifest(const Manifest& m) {
    Writer w;
    w.raw(kStoreMagic, 8);
    w.u32(kManifestVersion);
    w.u64(m.cache_abi); w.u64(m.generation);
    w.u64(m.store_id.lo); w.u64(m.store_id.hi);
    w.u64(m.model); w.u64(m.config); w.u64(m.geometry_digest); w.u64(m.identity_digest);
    w.u64(m.loop_key); w.flag(m.cvec);
    for (int64_t g : m.geometry) w.i64(g);
    w.i64(m.layer_lo); w.i64(m.layer_hi);
    w.flag(m.base.present);
    if (m.base.present) {
        w.u64(m.base.id.lo); w.u64(m.base.id.hi);
        w.str(m.base.name); w.u64(m.base.bytes); w.u64(m.base.hash); w.u64(m.base.live_tokens);
        w.u32((uint32_t) m.base.layers.size());
        for (size_t i = 0; i < m.base.layers.size(); ++i) {
            put_layer(w, m.base.layers[i]);
            for (int p = 0; p < (m.base.layers[i].indexed ? 5 : 4); ++p) {
                const auto& x = m.base.parts[i][p];
                w.u64(x.file_offset); w.u64(x.page_bytes); w.u64(x.page_count); w.u64(x.part_hash);
            }
        }
    }
    w.u32((uint32_t) m.branches.size());
    w.u32(m.default_branch);
    for (const auto& b : m.branches) put_branch_rec(w, b);
    w.u32((uint32_t) m.states.size());
    for (const auto& s : m.states) {
        w.u64(s.id.lo); w.u64(s.id.hi);
        w.u64(s.tokens); w.u64(s.token_chain_hash); w.u64(s.kv_chain_id);
        w.u64(s.bytes); w.u64(s.hash); w.u64(s.used); w.u32(s.flags); w.u32(0);
    }
    w.u64(m.kv_bytes); w.u64(m.kv_base_bytes); w.u64(m.state_bytes); w.u64(m.meta_bytes);
    w.u64(m.segment_count); w.u64(m.page_count);
    const uint64_t h = session_hash64(w.b.data(), w.b.size(), kSeedManifest);
    w.u64(h);
    return std::move(w.b);
}
std::vector<uint8_t> serialize_manifest_v1(const Manifest& m) {
    Writer w;
    w.raw(kStoreMagic, 8);
    w.u32(1);
    w.u64(m.cache_abi); w.u64(m.generation);
    w.u64(m.model); w.u64(m.config); w.u64(m.geometry_digest); w.u64(m.identity_digest);
    w.u64(m.loop_key); w.flag(m.cvec);
    for (int64_t g : m.geometry) w.i64(g);
    w.i64(m.layer_lo); w.i64(m.layer_hi);
    w.flag(m.base.present);
    if (m.base.present) {
        w.u64(m.base.id.lo); w.u64(m.base.id.hi);
        w.str(m.base.name); w.u64(m.base.bytes); w.u64(m.base.hash); w.u64(m.base.live_tokens);
        w.u32((uint32_t) m.base.layers.size());
        for (size_t i = 0; i < m.base.layers.size(); ++i) {
            put_layer(w, m.base.layers[i]);
            for (int p = 0; p < (m.base.layers[i].indexed ? 5 : 4); ++p) {
                const auto& x = m.base.parts[i][p];
                w.u64(x.file_offset); w.u64(x.page_bytes); w.u64(x.page_count); w.u64(x.part_hash);
            }
        }
    }
    const bool has = !m.branches.empty();
    w.flag(has);
    if (has) {
        const BranchRec& b = m.branches[0];
        w.u64(b.id.lo); w.u64(b.id.hi);
        w.u64(b.log_bytes); w.u64(b.head_seq); w.u64(b.token_end);
        w.u64(b.token_chain_hash); w.u64(b.kv_chain_id);
        w.u64(b.full_page_chain_hash); w.u64(b.last_used); w.u32(b.flags);
        w.u32((uint32_t) b.checkpoints.size());
        for (const auto& c : b.checkpoints) {
            w.u64(c.tokens); w.u64(c.token_chain_hash); w.u64(c.kv_chain_id);
            w.u64(c.full_page_chain_hash); w.u64(c.state_id.lo); w.u64(c.state_id.hi);
            w.u64(c.used); w.u32(c.flags); w.u32(0);
        }
    }
    w.u32((uint32_t) m.states.size());
    for (const auto& s : m.states) {
        w.u64(s.id.lo); w.u64(s.id.hi);
        w.u64(s.tokens); w.u64(s.token_chain_hash); w.u64(s.kv_chain_id);
        w.u64(s.bytes); w.u64(s.hash); w.u64(s.used); w.u32(s.flags); w.u32(0);
    }
    w.u64(m.kv_bytes); w.u64(m.kv_base_bytes); w.u64(m.state_bytes); w.u64(m.meta_bytes);
    w.u64(m.segment_count); w.u64(m.page_count);
    const uint64_t h = session_hash64(w.b.data(), w.b.size(), kSeedManifest);
    w.u64(h);
    return std::move(w.b);
}
bool parse_manifest(const std::vector<uint8_t>& data, Manifest& m, std::string& error) {
    if (data.size() < 64) return fail(error, StoreError::invalid, "manifest too short");
    uint64_t stored = 0;
    std::memcpy(&stored, data.data() + data.size() - 8, 8);
    if (session_hash64(data.data(), data.size() - 8, kSeedManifest) != stored)
        return fail(error, StoreError::invalid, "manifest checksum mismatch");
    Reader r(data.data(), data.size() - 8);
    if (!r.need(8) || std::memcmp(r.raw(8), kStoreMagic, 8) != 0)
        return fail(error, StoreError::invalid, "not a v2 manifest");
    const uint32_t version = r.u32();
    if (version != 1 && version != kManifestVersion)
        return fail(error, StoreError::invalid, "unsupported manifest version");
    m.version = version;
    m.cache_abi = r.u64(); m.generation = r.u64();
    if (version >= 2) { m.store_id.lo = r.u64(); m.store_id.hi = r.u64(); }
    m.model = r.u64(); m.config = r.u64(); m.geometry_digest = r.u64(); m.identity_digest = r.u64();
    m.loop_key = r.u64(); m.cvec = r.flag();
    for (auto& g : m.geometry) g = r.i64();
    m.layer_lo = r.i64(); m.layer_hi = r.i64();
    m.base.present = r.flag();
    if (m.base.present) {
        m.base.id.lo = r.u64(); m.base.id.hi = r.u64();
        m.base.name = r.str(4096); m.base.bytes = r.u64(); m.base.hash = r.u64(); m.base.live_tokens = r.u64();
        const uint32_t n = r.u32();
        if (!r.ok || n > 100000) return fail(error, StoreError::invalid, "bad base layer count");
        m.base.layers.resize(n);
        m.base.parts.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (!get_layer(r, m.base.layers[i])) return fail(error, StoreError::invalid, "bad base layer");
            for (int p = 0; p < (m.base.layers[i].indexed ? 5 : 4); ++p) {
                auto& x = m.base.parts[i][p];
                x.file_offset = r.u64(); x.page_bytes = r.u64(); x.page_count = r.u64(); x.part_hash = r.u64();
                if (p < 4) {
                    m.base.layers[i].page_bytes[p] = x.page_bytes;
                    m.base.layers[i].bytes_per_cell[p] = x.page_bytes / (uint64_t) std::max<int64_t>(m.base.layers[i].page_size, 1);
                } else {
                    m.base.layers[i].row_bytes = x.page_bytes;
                }
            }
        }
    }
    if (version == 1) {
        const bool has = r.flag();
        m.default_branch = 0;
        if (has) {
            BranchRec b;
            if (!get_branch_rec(r, b, 1, error)) return false;
            if (!(b.flags & kDefaultBranch)) b.flags |= kDefaultBranch;
            m.branches.push_back(std::move(b));
        }
    } else {
        const uint32_t nb = r.u32();
        m.default_branch = r.u32();
        if (!r.ok || nb > 64 || (nb && m.default_branch >= nb))
            return fail(error, StoreError::invalid, "bad branch list");
        m.branches.resize(nb);
        for (auto& b : m.branches) if (!get_branch_rec(r, b, version, error)) return false;
        if (!m.branches.empty() && !(m.branches[m.default_branch].flags & kDefaultBranch))
            m.branches[m.default_branch].flags |= kDefaultBranch;
    }
    const uint32_t ns = r.u32();
    if (!r.ok || ns > 1000000) return fail(error, StoreError::invalid, "bad state count");
    m.states.resize(ns);
    for (auto& s : m.states) {
        s.id.lo = r.u64(); s.id.hi = r.u64();
        s.tokens = r.u64(); s.token_chain_hash = r.u64(); s.kv_chain_id = r.u64();
        s.bytes = r.u64(); s.hash = r.u64(); s.used = r.u64(); s.flags = r.u32(); (void) r.u32();
    }
    m.kv_bytes = r.u64(); m.kv_base_bytes = r.u64(); m.state_bytes = r.u64(); m.meta_bytes = r.u64();
    m.segment_count = r.u64(); m.page_count = r.u64();
    if (!r.ok || r.at != r.n) return fail(error, StoreError::invalid, "manifest has trailing or missing bytes");
    m.hash = stored;
    return true;
}
bool manifest_identity_match(const Manifest& m, const StoreIdentity& id, std::string* why) {
    if (m.cache_abi != id.cache_abi) { if (why) *why = "cache_abi"; return false; }
    if (m.model != id.files.model || m.config != id.files.config) { if (why) *why = "model/config"; return false; }
    if (m.geometry_digest != id.geometry_digest) { if (why) *why = "geometry"; return false; }
    if (m.loop_key != id.loop_key || m.cvec != id.cvec) { if (why) *why = "loop/cvec"; return false; }
    if (m.identity_digest != store_identity_digest(id)) { if (why) *why = "identity"; return false; }
    return true;
}
bool manifest_identity_ok(const Manifest& m, const StoreIdentity& id, std::string& error) {
    std::string why;
    if (!manifest_identity_match(m, id, &why))
        return fail(error, StoreError::invalid, "store " + why + " mismatch");
    return true;
}

// ---- head slots -----------------------------------------------------------------------------------------
struct HeadSlot {
    bool valid = false;
    uint32_t slot = 0;
    uint64_t generation = 0;
    uint64_t manifest_generation = 0;
    uint64_t manifest_hash = 0;
    uint64_t manifest_bytes = 0;
};
uint64_t slot_checksum(std::array<uint8_t, kHeadSlot> b) {
    std::memset(b.data() + 48, 0, 8);
    return session_hash64(b.data(), b.size(), kSeedManifest ^ 0x48454144ull);
}
bool parse_head_slot(const uint8_t* p, uint32_t index, HeadSlot& s) {
    if (std::memcmp(p, kHeadMagic, 8) != 0) return false;
    Reader r(p, kHeadSlot);
    r.skip(8);
    if (r.u32() != kHeadVersion || r.u32() != index) return false;
    s.slot = index;
    s.generation = r.u64();
    s.manifest_generation = r.u64();
    s.manifest_hash = r.u64();
    s.manifest_bytes = r.u64();
    const uint64_t stored = r.u64();
    if (!r.ok) return false;
    std::array<uint8_t, kHeadSlot> b{};
    std::memcpy(b.data(), p, kHeadSlot);
    if (slot_checksum(b) != stored) return false;
    s.valid = s.generation != 0 && s.manifest_generation != 0;
    return s.valid;
}
std::array<uint8_t, kHeadSlot> make_head_slot(const HeadSlot& s) {
    Writer w;
    w.raw(kHeadMagic, 8); w.u32(kHeadVersion); w.u32(s.slot);
    w.u64(s.generation); w.u64(s.manifest_generation); w.u64(s.manifest_hash); w.u64(s.manifest_bytes); w.u64(0);
    w.pad(kHeadSlot);
    std::array<uint8_t, kHeadSlot> b{};
    std::memcpy(b.data(), w.b.data(), kHeadSlot);
    const uint64_t h = slot_checksum(b);
    std::memcpy(b.data() + 48, &h, 8);
    return b;
}
bool read_head(const std::string& dir, HeadSlot& active, HeadSlot& previous, int& active_index, std::string& error) {
    const std::string path = dir + "/head";
    struct stat st{};
    if (!path_regular(path, &st) || (uint64_t) st.st_size != kHeadBytes)
        return fail(error, StoreError::invalid, "invalid head file");
    uint8_t data[kHeadBytes];
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open head", errno);
    const bool ok = read_at(fd, 0, data, sizeof data, error);
    ::close(fd);
    if (!ok) return false;
    HeadSlot slots[2];
    for (uint32_t i = 0; i < 2; ++i) parse_head_slot(data + i * kHeadSlot, i, slots[i]);
    if (!slots[0].valid && !slots[1].valid) return fail(error, StoreError::invalid, "both head slots are invalid");
    int a = slots[0].valid ? 0 : 1;
    int b = -1;
    if (slots[0].valid && slots[1].valid) {
        if (slots[1].generation > slots[0].generation) { a = 1; b = 0; }
        else { a = 0; b = 1; }
    }
    active = slots[a]; active_index = a;
    previous = b >= 0 ? slots[b] : HeadSlot{};
    return true;
}
bool write_head_slot(const std::string& dir, const HeadSlot& s, const std::function<int(const char*)>& fault,
                     bool& published, StoreStatus* status, std::string& error) {
    published = false;
    const std::string path = dir + "/head";
    if (!path_exists(path)) {
        // The first head must never be a durable all-zero file.  Build the complete 8 KiB image under a temp name,
        // fsync it, and publish the name without replacing anything.
        Temp t;
        if (!temp_create(dir, "head", t, error)) return false;
        if (::ftruncate(t.fd, (off_t) kHeadBytes) != 0) return fail_errno(error, "ftruncate head temp", errno, status);
        const auto slot = make_head_slot(s);
        if (fault) { const int e = fault("head_write"); if (e) return fail_errno(error, "injected head_write", e, status); }
        if (!write_at(t.fd, (uint64_t) s.slot * kHeadSlot, slot.data(), slot.size(), error)) return false;
        if (fault) { const int e = fault("head_fsync"); if (e) return fail_errno(error, "injected head_fsync", e, status); }
        if (::fsync(t.fd) != 0) return fail_errno(error, "fsync head temp", errno, status);
        t.close();
        auto verify = [&](std::string& e) -> bool {
            struct stat st{};
            if (!path_regular(path, &st) || (uint64_t) st.st_size != kHeadBytes)
                return fail(e, StoreError::invalid, "existing head differs");
            std::vector<uint8_t> have;
            if (!read_file(path, have, kHeadBytes, e)) return false;
            return std::memcmp(have.data() + (uint64_t) s.slot * kHeadSlot, slot.data(), slot.size()) == 0
                       ? true
                       : fail(e, StoreError::invalid, "existing head differs");
        };
        if (fault) { const int e = fault("head_publish"); if (e) return fail_errno(error, "injected head_publish", e, status); }
        if (!publish_no_replace(t, path, verify, error)) return false;
        published = true;
        if (fault) { const int e = fault("head_publish_after"); if (e) return fail_errno(error, "injected head_publish_after", e, status); }
        return fsync_dir_fault(dir, fault, "head_dir_fsync", status, error);
    }
    int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open head", errno, status);
    const auto slot = make_head_slot(s);
    if (fault) { const int e = fault("head_write"); if (e) { ::close(fd); return fail_errno(error, "injected head_write", e, status); } }
    if (!write_at(fd, (uint64_t) s.slot * kHeadSlot, slot.data(), slot.size(), error)) { ::close(fd); return false; }
    published = true;
    if (fault) { const int e = fault("head_pwrite"); if (e) { ::close(fd); return fail_errno(error, "injected head_pwrite", e, status); } }
    if (fault) { const int e = fault("head_fsync"); if (e) { ::close(fd); return fail_errno(error, "injected head_fsync", e, status); } }
    if (::fsync(fd) != 0) { const int e = errno; ::close(fd); return fail_errno(error, "fsync head", e, status); }
    ::close(fd);
    return fsync_dir_fault(dir, fault, "head_dir_fsync", status, error);
}

// ---- branch log -----------------------------------------------------------------------------------------
struct LogEntry {
    EntryKind kind = kAppend;
    uint64_t seq = 0;
    uint64_t token_start = 0, token_end = 0;
    uint64_t first_page = 0, page_count = 0;
    uint64_t full_page_chain_hash = 0, kv_chain_id = 0, commit_id = 0;
    StoreId segment;
    uint64_t segment_bytes = 0, segment_hash = 0;
    StoreId povr_id;
    StoreId parent_branch;
    uint64_t fork_tokens = 0;
    uint32_t flags = 0;
    uint64_t prev_hash = 0, entry_hash = 0;
    uint32_t entry_bytes = (uint32_t) kLogEntry;
};
std::array<uint8_t, kLogEntry> serialize_entry(const LogEntry& e) {
    Writer w;
    w.u32(kLogMagic); w.u16(2); w.u16((uint16_t) e.kind);
    w.u64(e.seq); w.u64(e.token_start); w.u64(e.token_end);
    w.u64(e.first_page); w.u64(e.page_count);
    w.u64(e.full_page_chain_hash); w.u64(e.kv_chain_id); w.u64(e.commit_id);
    w.u64(e.segment.lo); w.u64(e.segment.hi);
    w.u64(e.segment_bytes); w.u64(e.segment_hash);
    w.u64(e.povr_id.lo); w.u64(e.povr_id.hi);
    w.u64(e.parent_branch.lo); w.u64(e.parent_branch.hi);
    w.u64(e.fork_tokens);
    w.u32(e.flags); w.u32(0);
    w.u64(e.prev_hash); w.u64(0);
    w.u64(0); w.u64(0); w.u64(0);
    std::array<uint8_t, kLogEntry> b{};
    if (w.b.size() != kLogEntry) { /* structural: keep the buffer bounded */ }
    std::memcpy(b.data(), w.b.data(), kLogEntry);
    const uint64_t h = session_hash64(b.data(), 160, kSeedEntry);
    std::memcpy(b.data() + 160, &h, 8);
    return b;
}
std::array<uint8_t, kLogEntryV1> serialize_entry_v1(const LogEntry& e) {
    Writer w;
    w.u32(kLogMagic); w.u16(1); w.u16((uint16_t) e.kind);
    w.u64(e.seq); w.u64(e.token_start); w.u64(e.token_end);
    w.u64(e.first_page); w.u64(e.page_count);
    w.u64(e.full_page_chain_hash); w.u64(e.kv_chain_id); w.u64(e.commit_id);
    w.u64(e.segment.lo); w.u64(e.segment.hi);
    w.u64(e.segment_bytes); w.u64(e.segment_hash);
    w.u32(e.flags); w.u32(0);
    w.u64(e.prev_hash); w.u64(0);
    std::array<uint8_t, kLogEntryV1> b{};
    std::memcpy(b.data(), w.b.data(), kLogEntryV1);
    const uint64_t h = session_hash64(b.data(), 120, kSeedEntry);
    std::memcpy(b.data() + 120, &h, 8);
    return b;
}
bool parse_entry_v1(const uint8_t* p, LogEntry& e, std::string& error) {
    Reader r(p, kLogEntryV1);
    if (r.u32() != kLogMagic || r.u16() != 1) return fail(error, StoreError::invalid, "bad v1 branch-log entry");
    e.kind = (EntryKind) r.u16();
    if (e.kind != kBase && e.kind != kV1Base && e.kind != kAppend)
        return fail(error, StoreError::invalid, "unknown v1 branch-log kind");
    e.seq = r.u64(); e.token_start = r.u64(); e.token_end = r.u64();
    e.first_page = r.u64(); e.page_count = r.u64();
    e.full_page_chain_hash = r.u64(); e.kv_chain_id = r.u64(); e.commit_id = r.u64();
    e.segment.lo = r.u64(); e.segment.hi = r.u64();
    e.segment_bytes = r.u64(); e.segment_hash = r.u64();
    e.flags = r.u32(); (void) r.u32();
    e.prev_hash = r.u64(); e.entry_hash = r.u64();
    e.entry_bytes = (uint32_t) kLogEntryV1;
    if (!r.ok) return fail(error, StoreError::invalid, "truncated v1 branch-log entry");
    if (session_hash64(p, 120, kSeedEntry) != e.entry_hash)
        return fail(error, StoreError::invalid, "v1 branch-log checksum mismatch");
    return true;
}
bool parse_entry(const uint8_t* p, LogEntry& e, std::string& error) {
    if (std::memcmp(p + 4, "\x01\x00", 2) == 0) return parse_entry_v1(p, e, error);
    Reader r(p, kLogEntry);
    if (r.u32() != kLogMagic || r.u16() != 2) return fail(error, StoreError::invalid, "bad branch-log entry");
    e.kind = (EntryKind) r.u16();
    if (e.kind != kBase && e.kind != kV1Base && e.kind != kAppend && e.kind != kTrunc && e.kind != kNoop)
        return fail(error, StoreError::invalid, "unknown branch-log kind");
    e.seq = r.u64(); e.token_start = r.u64(); e.token_end = r.u64();
    e.first_page = r.u64(); e.page_count = r.u64();
    e.full_page_chain_hash = r.u64(); e.kv_chain_id = r.u64(); e.commit_id = r.u64();
    e.segment.lo = r.u64(); e.segment.hi = r.u64();
    e.segment_bytes = r.u64(); e.segment_hash = r.u64();
    e.povr_id.lo = r.u64(); e.povr_id.hi = r.u64();
    e.parent_branch.lo = r.u64(); e.parent_branch.hi = r.u64();
    e.fork_tokens = r.u64();
    e.flags = r.u32(); (void) r.u32();
    e.prev_hash = r.u64(); e.entry_hash = r.u64();
    e.entry_bytes = (uint32_t) kLogEntry;
    if (!r.ok) return fail(error, StoreError::invalid, "truncated branch-log entry");
    if (session_hash64(p, 160, kSeedEntry) != e.entry_hash)
        return fail(error, StoreError::invalid, "branch-log checksum mismatch");
    return true;
}
bool read_log(const std::string& dir, const BranchRec& b, std::vector<LogEntry>& entries, uint64_t& file_bytes,
              std::string& error) {
    entries.clear();
    const uint64_t eb = b.log_entry_bytes ? b.log_entry_bytes : kLogEntry;
    if (eb != kLogEntry && eb != kLogEntryV1)
        return fail(error, StoreError::invalid, "unknown branch-log entry size");
    if (b.log_bytes % eb) return fail(error, StoreError::invalid, "log_bytes is not a multiple of its entry size");
    const std::string path = dir + "/" + branch_log_name(b.id);
    struct stat st{};
    if (!path_regular(path, &st)) return fail(error, StoreError::invalid, "branch log is missing");
    file_bytes = (uint64_t) st.st_size;
    if (file_bytes < b.log_bytes) return fail(error, StoreError::invalid, "branch log shorter than committed");
    std::vector<uint8_t> data((size_t) b.log_bytes);
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open branch log", errno);
    const bool ok = read_at(fd, 0, data.data(), data.size(), error);
    ::close(fd);
    if (!ok) return false;
    entries.resize((size_t) (b.log_bytes / eb));
    uint64_t prev = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (!parse_entry(data.data() + i * eb, entries[i], error)) return false;
        if (entries[i].entry_bytes != eb)
            return fail(error, StoreError::invalid, "branch-log entry size differs from the branch record");
        if (entries[i].seq != i + 1) return fail(error, StoreError::invalid, "branch-log sequence gap");
        if (entries[i].prev_hash != prev) return fail(error, StoreError::invalid, "branch-log chain break");
        prev = entries[i].entry_hash;
        if ((entries[i].kind == kBase || entries[i].kind == kAppend) && entries[i].segment.zero())
            return fail(error, StoreError::invalid, "branch K/V entry has no segment");
        if (entries[i].kind == kTrunc && (entries[i].povr_id.zero() && entries[i].page_count == 0))
            return fail(error, StoreError::invalid, "TRUNC entry has neither a view nor a POVR");
    }
    return true;
}
bool write_log_new(const std::string& dir, const BranchRec& b, const std::vector<LogEntry>& entries,
                   const std::function<int(const char*)>& fault, std::string& error) {
    Temp t;
    if (!temp_create(dir, "log", t, error)) return false;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (fault) { const int e = fault("log_append"); if (e) return fail_errno(error, "injected log_append", e); }
        const auto v = serialize_entry(entries[i]);
        if (!write_at(t.fd, (uint64_t) i * kLogEntry, v.data(), v.size(), error)) return false;
    }
    if (fault) { const int e = fault("log_fsync"); if (e) return fail_errno(error, "injected log_fsync", e); }
    if (::fsync(t.fd) != 0) return fail_errno(error, "fsync branch log", errno);
    t.close();
    const std::string final = dir + "/" + branch_log_name(b.id);
    auto verify = [&](std::string& e) -> bool {
        struct stat st{};
        if (!path_regular(final, &st) || (uint64_t) st.st_size != entries.size() * kLogEntry)
            return fail(e, StoreError::invalid, "existing branch log differs");
        std::vector<uint8_t> have;
        if (!read_file(final, have, kMaxManifestBytes, e)) return false;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto want = serialize_entry(entries[i]);
            if (std::memcmp(have.data() + i * kLogEntry, want.data(), kLogEntry) != 0)
                return fail(e, StoreError::invalid, "existing branch log differs");
        }
        return true;
    };
    if (!publish_no_replace(t, final, verify, error)) return false;
    return fsync_dir(dir, nullptr, error);
}
bool append_log(const std::string& dir, const BranchRec& b, const std::vector<LogEntry>& entries,
                const std::function<int(const char*)>& fault, std::string& error) {
    const uint64_t eb = b.log_entry_bytes ? b.log_entry_bytes : kLogEntry;
    if (eb != kLogEntry)
        return fail(error, StoreError::invalid, "cannot append to a retained v1 branch log; rehash into a v2 child");
    const std::string path = dir + "/" + branch_log_name(b.id);
    int fd = ::open(path.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open branch log", errno);
    struct stat st{};
    if (::fstat(fd, &st) != 0) { const int e = errno; ::close(fd); return fail_errno(error, "fstat branch log", e); }
    if ((uint64_t) st.st_size < b.log_bytes) { ::close(fd); return fail(error, StoreError::invalid, "branch log shrank"); }
    if ((uint64_t) st.st_size > b.log_bytes && ::ftruncate(fd, (off_t) b.log_bytes) != 0) {
        const int e = errno; ::close(fd); return fail_errno(error, "truncate branch tail", e);
    }
    auto rollback = [&] { if (::ftruncate(fd, (off_t) b.log_bytes) != 0) { /* best effort */ } };
    uint64_t off = b.log_bytes;
    for (const auto& e : entries) {
        if (fault) { const int x = fault("log_append"); if (x) { rollback(); ::close(fd); return fail_errno(error, "injected log_append", x); } }
        const auto v = serialize_entry(e);
        if (!write_at(fd, off, v.data(), v.size(), error)) { rollback(); ::close(fd); return false; }
        off += kLogEntry;
    }
    if (fault) { const int x = fault("log_fsync"); if (x) { rollback(); ::close(fd); return fail_errno(error, "injected log_fsync", x); } }
    if (::fsync(fd) != 0) { const int e = errno; rollback(); ::close(fd); return fail_errno(error, "fsync branch log", e); }
    ::close(fd);
    return true;
}
// ---- segment --------------------------------------------------------------------------------------------
constexpr size_t kLayerRecord = 64;
constexpr size_t kPartRecord = 64;

struct SegmentPart {
    uint64_t first_page = 0, page_count = 0, data_offset = 0, bytes = 0;
    uint64_t part_hash = 0, page_hashes_offset = 0, page_hashes_count = 0;
};
struct SegmentMeta {
    StoreId id;
    uint64_t cache_abi = 0, identity_digest = 0, geometry_digest = 0, loop_key = 0;
    bool cvec = true;
    uint64_t parent_kv_chain_id = 0, kv_chain_id = 0, full_page_chain_hash = 0, commit_id = 0;
    uint64_t token_start = 0, token_end = 0, first_page = 0, page_count = 0;
    uint64_t token_ids_off = 0, token_ids_bytes = 0, images_off = 0, images_bytes = 0;
    uint64_t layers_off = 0, layers_bytes = 0, parts_off = 0, parts_bytes = 0;
    uint64_t page_hashes_off = 0, page_hashes_bytes = 0, data_off = 0, file_bytes = 0;
    uint64_t payload_bytes = 0, payload_hash = 0;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> images;
    std::vector<LayerInfo> layers;
    std::vector<std::array<SegmentPart, 5>> parts;
    std::vector<std::array<std::vector<uint64_t>, 5>> page_hashes;
};
void put_segment_layer(Writer& w, const LayerInfo& l) {
    w.i64(l.format); w.i64(l.heads); w.i64(l.head_dim); w.i64(l.page_size); w.i64(l.idx_dim);
    w.u64(l.indexed ? 1 : 0); w.u64(0); w.u64(0);
}
bool get_segment_layer(Reader& r, LayerInfo& l) {
    l.format = (int) r.i64(); l.heads = r.i64(); l.head_dim = r.i64(); l.page_size = r.i64(); l.idx_dim = r.i64();
    l.indexed = r.u64() != 0;
    (void) r.u64(); (void) r.u64();
    if (l.page_size != 4) return false;
    for (int p = 0; p < 4; ++p) { l.bytes_per_cell[p] = 0; l.page_bytes[p] = 0; }
    l.row_bytes = 0;
    return r.ok && l.page_size > 0;
}
void put_segment_part(Writer& w, const SegmentPart& p) {
    w.u64(p.first_page); w.u64(p.page_count); w.u64(p.data_offset); w.u64(p.bytes);
    w.u64(p.part_hash); w.u64(p.page_hashes_offset); w.u64(p.page_hashes_count); w.u64(0);
}
bool get_segment_part(Reader& r, SegmentPart& p) {
    p.first_page = r.u64(); p.page_count = r.u64(); p.data_offset = r.u64(); p.bytes = r.u64();
    p.part_hash = r.u64(); p.page_hashes_offset = r.u64(); p.page_hashes_count = r.u64(); (void) r.u64();
    return r.ok;
}
uint64_t chain_step(uint64_t prev, uint32_t layer, uint32_t part, uint64_t page, uint64_t page_hash) {
    Writer w;
    w.u64(prev); w.u32(layer); w.u32(part); w.u64(page); w.u64(page_hash);
    return session_hash64(w.b.data(), w.b.size(), kSeedKvChain);
}
uint64_t make_kv_chain_id(uint64_t full_chain, uint64_t target, uint64_t boundary_prefix_hash) {
    Writer w;
    w.u64(kFormatVersion); w.u64(target); w.u64(full_chain); w.u64(boundary_prefix_hash);
    return session_hash64(w.b.data(), w.b.size(), kSeedKvChain ^ 0x4944ull);
}
uint64_t boundary_prefix_hash(const uint8_t* page, uint64_t page_bytes, uint64_t page_size, int64_t heads,
                              uint64_t bytes_per_cell, uint64_t rem) {
    if (!rem || !heads || !page_bytes) return 0;
    const uint64_t per_head_page = page_bytes / (uint64_t) heads;
    const uint64_t per_head_cell = bytes_per_cell / (uint64_t) heads;
    if (per_head_page * (uint64_t) heads != page_bytes || per_head_cell * (uint64_t) heads != bytes_per_cell ||
        per_head_cell * page_size != per_head_page || rem > page_size)
        return 0;
    SessionHasher h(kSeedKvChain ^ 0x50524658ull);
    for (int64_t head = 0; head < heads; ++head)
        h.update(page + (uint64_t) head * per_head_page, (size_t) (rem * per_head_cell));
    return h.digest();
}
std::array<uint8_t, kSegmentHeader> make_segment_header(const SegmentMeta& s) {
    Writer w;
    w.raw(kSegmentMagic, 8);
    w.u32(kSegmentVersion); w.u32(kSegmentHeader);
    w.u64(s.cache_abi); w.u64(s.identity_digest); w.u64(s.geometry_digest); w.u64(s.loop_key);
    w.u32(s.cvec ? 1 : 0); w.u32(0);
    w.u64(s.parent_kv_chain_id); w.u64(s.kv_chain_id); w.u64(s.full_page_chain_hash); w.u64(s.commit_id);
    w.u64(s.token_start); w.u64(s.token_end); w.u64(s.first_page); w.u64(s.page_count);
    uint32_t parts = 0;
    for (const auto& p : s.parts) for (int i = 0; i < 5; ++i) if (p[i].page_count) ++parts;
    w.u32((uint32_t) s.ids.size()); w.u32((uint32_t) s.layers.size()); w.u32(parts); w.u32(0);
    w.u64(s.payload_bytes); w.u64(s.payload_hash); w.u64(0);
    w.u64(s.id.lo); w.u64(s.id.hi);
    w.u64(s.token_ids_off); w.u64(s.token_ids_bytes);
    w.u64(s.images_off); w.u64(s.images_bytes);
    w.u64(s.layers_off); w.u64(s.layers_bytes);
    w.u64(s.parts_off); w.u64(s.parts_bytes);
    w.u64(s.page_hashes_off); w.u64(s.page_hashes_bytes);
    w.u64(s.data_off); w.u64(s.file_bytes);
    w.pad(kSegmentHeader);
    std::array<uint8_t, kSegmentHeader> b{};
    std::memcpy(b.data(), w.b.data(), kSegmentHeader);
    const uint64_t h = session_hash64(b.data(), kSegmentHeader, kSeedSegment);
    std::memcpy(b.data() + 152, &h, 8);
    return b;
}
bool parse_segment_header(const uint8_t* p, SegmentMeta& s, std::string& error) {
    if (std::memcmp(p, kSegmentMagic, 8) != 0) return fail(error, StoreError::invalid, "bad segment magic");
    std::array<uint8_t, kSegmentHeader> b{};
    std::memcpy(b.data(), p, kSegmentHeader);
    uint64_t hh = 0;
    std::memcpy(&hh, b.data() + 152, 8);
    std::memset(b.data() + 152, 0, 8);
    if (session_hash64(b.data(), kSegmentHeader, kSeedSegment) != hh)
        return fail(error, StoreError::invalid, "segment header checksum mismatch");
    Reader r(p, kSegmentHeader);
    r.skip(8);
    if (r.u32() != kSegmentVersion || r.u32() != kSegmentHeader) return fail(error, StoreError::invalid, "bad segment version");
    s.cache_abi = r.u64(); s.identity_digest = r.u64(); s.geometry_digest = r.u64(); s.loop_key = r.u64();
    s.cvec = r.u32() != 0; (void) r.u32();
    s.parent_kv_chain_id = r.u64(); s.kv_chain_id = r.u64(); s.full_page_chain_hash = r.u64(); s.commit_id = r.u64();
    s.token_start = r.u64(); s.token_end = r.u64(); s.first_page = r.u64(); s.page_count = r.u64();
    const uint32_t token_count = r.u32(); const uint32_t layer_count = r.u32();
    (void) r.u32(); (void) r.u32();
    s.payload_bytes = r.u64(); s.payload_hash = r.u64(); (void) r.u64();
    s.id.lo = r.u64(); s.id.hi = r.u64();
    s.token_ids_off = r.u64(); s.token_ids_bytes = r.u64();
    s.images_off = r.u64(); s.images_bytes = r.u64();
    s.layers_off = r.u64(); s.layers_bytes = r.u64();
    s.parts_off = r.u64(); s.parts_bytes = r.u64();
    s.page_hashes_off = r.u64(); s.page_hashes_bytes = r.u64();
    s.data_off = r.u64(); s.file_bytes = r.u64();
    if (!r.ok) return fail(error, StoreError::invalid, "truncated segment header");
    if (token_count != s.token_end - s.token_start || s.token_ids_bytes != (uint64_t) token_count * 4 ||
        layer_count > 100000 || s.layers_bytes != (uint64_t) layer_count * kLayerRecord ||
        s.data_off < kSegmentHeader || s.data_off % kPageSize || s.file_bytes < s.data_off)
        return fail(error, StoreError::invalid, "inconsistent segment header");
    return true;
}
bool read_segment_meta(const std::string& path, SegmentMeta& s, IoStats* io, std::string& error) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open segment", errno);
    if (io) ++io->files_opened;
    struct stat st{};
    if (::fstat(fd, &st) != 0) { const int e = errno; ::close(fd); return fail_errno(error, "fstat segment", e); }
    if (!S_ISREG(st.st_mode)) { ::close(fd); return fail(error, StoreError::invalid, "segment is not regular"); }
    uint8_t h[kSegmentHeader];
    if (!read_at(fd, 0, h, sizeof h, error) || !parse_segment_header(h, s, error)) { ::close(fd); return false; }
    if ((uint64_t) st.st_size != s.file_bytes) { ::close(fd); return fail(error, StoreError::invalid, "segment size mismatch"); }
    const uint64_t meta_begin = s.token_ids_off;
    const uint64_t meta_end = std::max({s.images_off + s.images_bytes, s.layers_off + s.layers_bytes,
                                        s.parts_off + s.parts_bytes, s.page_hashes_off + s.page_hashes_bytes});
    if (meta_begin < kSegmentHeader || s.layers_off != s.images_off + s.images_bytes ||
        s.parts_off != s.layers_off + s.layers_bytes || s.page_hashes_off != s.parts_off + s.parts_bytes ||
        meta_end > s.data_off) { ::close(fd); return fail(error, StoreError::invalid, "segment metadata order"); }
    std::vector<uint8_t> meta((size_t) (meta_end - meta_begin));
    if (!meta.empty() && !read_at(fd, meta_begin, meta.data(), meta.size(), error)) { ::close(fd); return false; }
    if (io) io->metadata_bytes_read += meta.size();
    Reader r(meta.data(), meta.size());
    s.ids.resize((size_t) s.token_ids_bytes / 4);
    if (!s.ids.empty()) {
        auto* p = r.raw((size_t) s.token_ids_bytes);
        if (!p) { ::close(fd); return fail(error, StoreError::invalid, "truncated token ids"); }
        std::memcpy(s.ids.data(), p, (size_t) s.token_ids_bytes);
    }
    r.skip((size_t) (s.images_off - s.token_ids_off - s.token_ids_bytes));
    const uint64_t nimg = r.u64();
    if (!r.ok || s.images_bytes != 8 + nimg * 16) { ::close(fd); return fail(error, StoreError::invalid, "bad image table"); }
    s.images.resize((size_t) nimg);
    for (auto& k : s.images) { k.start = r.i64(); k.hash = r.u64(); }
    r.skip((size_t) (s.layers_off - s.images_off - s.images_bytes));
    const size_t nl = (size_t) (s.layers_bytes / kLayerRecord);
    s.layers.resize(nl);
    s.parts.resize(nl);
    s.page_hashes.resize(nl);
    for (auto& l : s.layers) if (!get_segment_layer(r, l)) { ::close(fd); return fail(error, StoreError::invalid, "bad layer record"); }
    for (size_t i = 0; i < nl; ++i) {
        const size_t np = s.layers[i].indexed ? 5 : 4;
        for (size_t p = 0; p < np; ++p) {
            auto& x = s.parts[i][p];
            if (!get_segment_part(r, x)) { ::close(fd); return fail(error, StoreError::invalid, "bad part record"); }
            if (x.bytes && (x.data_offset < s.data_off || x.data_offset > s.file_bytes ||
                            x.bytes > s.file_bytes - x.data_offset)) {
                ::close(fd); return fail(error, StoreError::invalid, "part extent out of range");
            }
            if (x.page_count) {
                const uint64_t pb = x.bytes / x.page_count;
                if (p < 4) {
                    if (pb % (uint64_t) s.layers[i].page_size) { ::close(fd); return fail(error, StoreError::invalid, "page size misaligned"); }
                    s.layers[i].page_bytes[p] = pb;
                    s.layers[i].bytes_per_cell[p] = pb / (uint64_t) s.layers[i].page_size;
                } else {
                    s.layers[i].row_bytes = pb;
                }
            }
        }
    }
    for (size_t i = 0; i < nl; ++i) {
        const size_t np = s.layers[i].indexed ? 5 : 4;
        for (size_t p = 0; p < np; ++p) {
            auto& ph = s.page_hashes[i][p];
            ph.resize((size_t) s.parts[i][p].page_hashes_count);
            for (auto& x : ph) x = r.u64();
        }
    }
    if (!r.ok) { ::close(fd); return fail(error, StoreError::invalid, "truncated segment metadata"); }
    ::close(fd);
    progress_beat();   // one segment's metadata/page-hash table parsed (tens of MB at 1M)
    return true;
}
bool segment_identity_ok(const SegmentMeta& s, const StoreIdentity& id, std::string& error) {
    if (s.cache_abi != id.cache_abi || s.identity_digest != store_identity_digest(id) ||
        s.geometry_digest != id.geometry_digest || s.loop_key != id.loop_key || s.cvec != id.cvec)
        return fail(error, StoreError::invalid, "segment belongs to another store identity");
    return true;
}

bool write_segment(const std::string& dir, const StoreIdentity& identity, const std::vector<LayerInfo>& layers,
                   const std::vector<uint64_t>& first_pages, uint64_t last_page, uint64_t token_end,
                   const std::vector<int32_t>& all_ids, const std::vector<ConversationImageKey>& all_imgs,
                   const std::vector<SessionKvSource>& sources, uint64_t parent_kv_chain,
                   uint64_t prev_full_chain, uint64_t prev_full_pages,
                   const std::function<int(const char*)>& fault, SegmentMeta& out, std::string& error) {
    if (layers.size() != sources.size() || layers.size() != first_pages.size())
        return fail(error, StoreError::invalid, "segment layer/source/first-page count mismatch");
    const uint64_t page = (uint64_t) layers[0].page_size;
    uint64_t token_start = UINT64_MAX;
    for (uint64_t f : first_pages) token_start = std::min(token_start, f * page);
    if (token_start == UINT64_MAX || token_end < token_start || token_end > all_ids.size())
        return fail(error, StoreError::invalid, "invalid segment token range");
    SegmentMeta s;
    s.cache_abi = identity.cache_abi;
    s.identity_digest = store_identity_digest(identity);
    s.geometry_digest = identity.geometry_digest;
    s.loop_key = identity.loop_key;
    s.cvec = identity.cvec;
    s.parent_kv_chain_id = parent_kv_chain;
    s.token_start = token_start;
    s.token_end = token_end;
    s.first_page = *std::min_element(first_pages.begin(), first_pages.end());
    s.page_count = last_page - s.first_page;
    s.ids.assign(all_ids.begin() + (ptrdiff_t) token_start, all_ids.begin() + (ptrdiff_t) token_end);
    for (const auto& k : all_imgs) if (k.start >= (int64_t) token_start && (int64_t) k.start < (int64_t) token_end) s.images.push_back(k);
    s.layers = layers;
    s.parts.resize(layers.size());
    s.page_hashes.resize(layers.size());
    const uint64_t token_ids_off = kSegmentHeader;
    const uint64_t token_ids_bytes = s.ids.size() * 4;
    const uint64_t images_off = token_ids_off + token_ids_bytes;
    const uint64_t images_bytes = 8 + s.images.size() * 16;
    const uint64_t layers_off = images_off + images_bytes;
    const uint64_t layers_bytes = layers.size() * kLayerRecord;
    const uint64_t parts_off = layers_off + layers_bytes;
    uint64_t total_parts = 0;
    for (const auto& l : layers) total_parts += l.indexed ? 5 : 4;
    const uint64_t parts_bytes = total_parts * kPartRecord;
    const uint64_t page_hashes_off = parts_off + parts_bytes;
    uint64_t page_hashes_bytes = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        const size_t np = layers[i].indexed ? 5 : 4;
        for (size_t p = 0; p < np; ++p) {
            const uint64_t pc = last_page - first_pages[i];
            if (pc && (p < 4 ? layers[i].page_bytes[p] : layers[i].row_bytes)) page_hashes_bytes += pc * 8;
        }
    }
    s.token_ids_off = token_ids_off; s.token_ids_bytes = token_ids_bytes;
    s.images_off = images_off; s.images_bytes = images_bytes;
    s.layers_off = layers_off; s.layers_bytes = layers_bytes;
    s.parts_off = parts_off; s.parts_bytes = parts_bytes;
    s.page_hashes_off = page_hashes_off; s.page_hashes_bytes = page_hashes_bytes;
    s.data_off = (page_hashes_off + page_hashes_bytes + kPageSize - 1) / kPageSize * kPageSize;
    uint64_t data = s.data_off, ph_off = page_hashes_off;
    for (size_t i = 0; i < layers.size(); ++i) {
        const size_t np = layers[i].indexed ? 5 : 4;
        const uint64_t pc = last_page - first_pages[i];
        for (size_t p = 0; p < np; ++p) {
            auto& x = s.parts[i][p];
            x.first_page = first_pages[i];
            x.page_count = pc;
            const uint64_t pb = p < 4 ? layers[i].page_bytes[p] : layers[i].row_bytes;
            x.bytes = pc * pb;
            x.data_offset = data;
            data += x.bytes;
            if (pc && pb) {
                x.page_hashes_offset = ph_off;
                x.page_hashes_count = pc;
                ph_off += pc * 8;
            }
            s.page_hashes[i][p].resize((size_t) pc);
        }
    }
    s.file_bytes = data;
    Temp t;
    if (!temp_create(dir, "segment", t, error)) return false;
    if (::ftruncate(t.fd, (off_t) s.file_bytes) != 0) return fail_errno(error, "ftruncate segment", errno);
    SessionHasher payload(kSeedSegment);
    for (size_t i = 0; i < layers.size(); ++i) {
        const size_t np = layers[i].indexed ? 5 : 4;
        for (size_t p = 0; p < np; ++p) {
            auto& x = s.parts[i][p];
            const uint64_t pb = p < 4 ? layers[i].page_bytes[p] : layers[i].row_bytes;
            if (!x.bytes) { x.part_hash = session_hash64(nullptr, 0, kSeedSegment ^ (i * 5 + p)); continue; }
            SessionHasher part_hash(kSeedSegment ^ (uint64_t) (i * 5 + p));
            const uint64_t pages_per_chunk = std::max<uint64_t>(1, (1u << 20) / pb);
            std::vector<uint8_t> block((size_t) (pages_per_chunk * pb));
            uint64_t done = 0;
            while (done < x.page_count) {
                const uint64_t n = std::min(pages_per_chunk, x.page_count - done);
                const uint64_t off = (first_pages[i] + done) * pb;
                if (off > sources[i].sizes[p] || n * pb > sources[i].sizes[p] - off)
                    return fail(error, StoreError::invalid, "K/V source shorter than requested page range");
                if (!sources[i].read || !sources[i].read(p, off, block.data(), (size_t) (n * pb)))
                    return fail(error, StoreError::io, "K/V source read failed");
                for (uint64_t j = 0; j < n; ++j) {
                    const uint8_t* q = block.data() + j * pb;
                    const uint64_t h = session_hash64(q, (size_t) pb, kSeedSegment ^ (uint64_t) (i * 5 + p));
                    s.page_hashes[i][p][(size_t) (done + j)] = h;
                    part_hash.update(q, (size_t) pb);
                    payload.update(q, (size_t) pb);
                }
                if (fault) { const int e = fault("segment_write"); if (e) return fail_errno(error, "injected segment_write", e); }
                if (!write_at(t.fd, x.data_offset + done * pb, block.data(), (size_t) (n * pb), error)) return false;
                progress_beat();   // 1 MiB written: the 1M park writes ~13 GiB here, the watchdog must see it move
                done += n;
            }
            x.part_hash = part_hash.digest();
        }
    }
    s.payload_bytes = 0;
    for (size_t i = 0; i < layers.size(); ++i)
        for (int p = 0; p < 5; ++p) s.payload_bytes += s.parts[i][p].bytes;
    s.payload_hash = payload.digest();
    uint64_t full = prev_full_chain;
    const uint64_t new_full = token_end / page;
    for (uint64_t pg = prev_full_pages; pg < new_full; ++pg) {
        for (size_t i = 0; i < layers.size(); ++i) {
            for (uint32_t p = 0; p < 4; ++p) {
                const auto& x = s.parts[i][p];
                if (!x.bytes) continue;
                if (pg < x.first_page || pg >= x.first_page + x.page_count)
                    return fail(error, StoreError::invalid, "new full page is not in the segment");
                full = chain_step(full, (uint32_t) i, p, pg, s.page_hashes[i][p][(size_t) (pg - x.first_page)]);
            }
        }
    }
    uint64_t boundary = 0;
    const uint64_t rem = token_end % page;
    if (rem) {
        Writer rec;
        for (size_t i = 0; i < layers.size(); ++i) {
            for (uint32_t p = 0; p < 4; ++p) {
                const auto& x = s.parts[i][p];
                if (!x.bytes) continue;
                const uint64_t pg = token_end / page;
                if (pg < x.first_page || pg >= x.first_page + x.page_count)
                    return fail(error, StoreError::invalid, "boundary page is not in the segment");
                std::vector<uint8_t> pagebuf((size_t) layers[i].page_bytes[p]);
                if (!read_at(t.fd, x.data_offset + (pg - x.first_page) * layers[i].page_bytes[p],
                             pagebuf.data(), pagebuf.size(), error)) return false;
                const uint64_t bh = boundary_prefix_hash(pagebuf.data(), pagebuf.size(),
                                                         (uint64_t) layers[i].page_size, layers[i].heads,
                                                         layers[i].bytes_per_cell[p], rem);
                if (!bh) return fail(error, StoreError::invalid, "cannot hash boundary page");
                rec.u32((uint32_t) i); rec.u32(p); rec.u64(bh);
            }
        }
        boundary = session_hash64(rec.b.data(), rec.b.size(), kSeedKvChain ^ 0x424f554eull);
    }
    s.full_page_chain_hash = full;
    s.kv_chain_id = make_kv_chain_id(full, token_end, boundary);
    Writer idf;
    idf.u64(identity.cache_abi); idf.u64(store_identity_digest(identity)); idf.u64(identity.geometry_digest);
    idf.u64(identity.loop_key); idf.u64(identity.cvec ? 1 : 0);
    idf.u64(token_start); idf.u64(token_end); idf.u64(s.payload_hash);
    idf.u64(session_hash64(s.ids.data(), s.ids.size() * 4, kSeedToken));
    idf.u64(session_hash64(s.images.data(), s.images.size() * 16, kSeedToken ^ 1));
    for (size_t i = 0; i < layers.size(); ++i) {
        put_segment_layer(idf, layers[i]);
        for (int p = 0; p < 5; ++p) {
            const auto& x = s.parts[i][p];
            idf.u64(x.first_page); idf.u64(x.page_count); idf.u64(x.bytes); idf.u64(x.part_hash);
            for (uint64_t h : s.page_hashes[i][p]) idf.u64(h);
        }
    }
    s.id = make_id(kSeedSegment, idf);
    const auto header = make_segment_header(s);
    Writer meta;
    meta.raw(s.ids.data(), s.ids.size() * 4);
    meta.u64(s.images.size());
    for (const auto& k : s.images) { meta.i64(k.start); meta.u64(k.hash); }
    for (const auto& l : layers) put_segment_layer(meta, l);
    for (size_t i = 0; i < layers.size(); ++i) {
        const size_t np = layers[i].indexed ? 5 : 4;
        for (size_t p = 0; p < np; ++p) put_segment_part(meta, s.parts[i][p]);
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        const size_t np = layers[i].indexed ? 5 : 4;
        for (size_t p = 0; p < np; ++p)
            if (s.parts[i][p].page_hashes_count)
                for (uint64_t h : s.page_hashes[i][p]) meta.u64(h);
    }
    if (meta.b.size() != page_hashes_off + page_hashes_bytes - token_ids_off)
        return fail(error, StoreError::io, "internal segment metadata size mismatch");
    if (!write_at(t.fd, 0, header.data(), header.size(), error)) return false;
    if (!meta.b.empty() && !write_at(t.fd, token_ids_off, meta.b.data(), meta.b.size(), error)) return false;
    if (fault) { const int e = fault("segment_fsync"); if (e) return fail_errno(error, "injected segment_fsync", e); }
    if (::fsync(t.fd) != 0) return fail_errno(error, "fsync segment", errno);
    progress_beat();   // a segment flush: seconds on a busy 1M store, not a hang
    t.close();
    const std::string final = dir + "/" + segment_name(s.id);
    auto verify = [&](std::string& e) -> bool {
        SegmentMeta other;
        if (!read_segment_meta(final, other, nullptr, e)) return false;
        if (!(other.id == s.id) || other.file_bytes != s.file_bytes || other.payload_hash != s.payload_hash ||
            other.kv_chain_id != s.kv_chain_id || other.token_end != s.token_end)
            return fail(e, StoreError::invalid, "existing segment differs");
        return true;
    };
    if (fault) { const int e = fault("segment_publish"); if (e) return fail_errno(error, "injected segment_publish", e); }
    if (!publish_no_replace(t, final, verify, error)) return false;
    progress_beat();   // the rename landed; the folder flush follows
    if (!fsync_dir(dir, nullptr, error)) return false;
    progress_beat();
    out = std::move(s);
    return true;
}

// ---- state blob -----------------------------------------------------------------------------------------
struct StateHeader {
    StoreId id;
    uint64_t cache_abi = 0, identity_digest = 0, geometry_digest = 0, loop_key = 0;
    bool cvec = true;
    uint64_t token_count = 0, token_chain_hash = 0, kv_chain_id = 0, origin_commit_id = 0, used = 0;
    std::array<uint64_t, 5> sizes{};
    uint64_t payload_bytes = 0, payload_hash = 0, data_off = 0, file_bytes = 0;
};
std::array<uint8_t, kStateHeader> make_state_header(const StateHeader& s) {
    Writer w;
    w.raw(kStateMagic, 8);
    w.u32(kStateVersion); w.u32(kStateHeader);
    w.u64(s.cache_abi); w.u64(s.identity_digest); w.u64(s.geometry_digest); w.u64(s.loop_key);
    w.u32(s.cvec ? 1 : 0); w.u32(0);
    w.u64(s.token_count); w.u64(s.token_chain_hash); w.u64(s.kv_chain_id); w.u64(s.origin_commit_id);
    w.u64(s.used);
    for (uint64_t x : s.sizes) w.u64(x);
    w.u64(s.payload_bytes); w.u64(s.payload_hash); w.u64(0);
    w.u64(s.id.lo); w.u64(s.id.hi);
    w.u64(s.data_off); w.u64(s.file_bytes);
    w.pad(kStateHeader);
    std::array<uint8_t, kStateHeader> b{};
    std::memcpy(b.data(), w.b.data(), kStateHeader);
    const uint64_t h = session_hash64(b.data(), kStateHeader, kSeedState);
    std::memcpy(b.data() + 152, &h, 8);
    return b;
}
bool parse_state_header(const uint8_t* p, StateHeader& s, std::string& error) {
    if (std::memcmp(p, kStateMagic, 8) != 0) return fail(error, StoreError::invalid, "bad state magic");
    std::array<uint8_t, kStateHeader> b{};
    std::memcpy(b.data(), p, kStateHeader);
    uint64_t hh = 0;
    std::memcpy(&hh, b.data() + 152, 8);
    std::memset(b.data() + 152, 0, 8);
    if (session_hash64(b.data(), kStateHeader, kSeedState) != hh)
        return fail(error, StoreError::invalid, "state header checksum mismatch");
    Reader r(p, kStateHeader);
    r.skip(8);
    if (r.u32() != kStateVersion || r.u32() != kStateHeader) return fail(error, StoreError::invalid, "bad state version");
    s.cache_abi = r.u64(); s.identity_digest = r.u64(); s.geometry_digest = r.u64(); s.loop_key = r.u64();
    s.cvec = r.u32() != 0; (void) r.u32();
    s.token_count = r.u64(); s.token_chain_hash = r.u64(); s.kv_chain_id = r.u64(); s.origin_commit_id = r.u64();
    s.used = r.u64();
    for (auto& x : s.sizes) x = r.u64();
    s.payload_bytes = r.u64(); s.payload_hash = r.u64(); (void) r.u64();
    s.id.lo = r.u64(); s.id.hi = r.u64();
    s.data_off = r.u64(); s.file_bytes = r.u64();
    uint64_t total = 0;
    for (uint64_t x : s.sizes) { if (x > UINT64_MAX - total) return fail(error, StoreError::invalid, "state size overflow"); total += x; }
    if (!r.ok || s.payload_bytes != total || s.data_off < kStateHeader || s.file_bytes != s.data_off + total)
        return fail(error, StoreError::invalid, "inconsistent state header");
    return true;
}
bool read_state_header(const std::string& path, StateHeader& s, const StoreIdentity& id, std::string& error) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open state", errno);
    struct stat st{};
    if (::fstat(fd, &st) != 0) { const int e = errno; ::close(fd); return fail_errno(error, "fstat state", e); }
    uint8_t h[kStateHeader];
    bool ok = S_ISREG(st.st_mode) && read_at(fd, 0, h, sizeof h, error) && parse_state_header(h, s, error);
    if (ok && (uint64_t) st.st_size != s.file_bytes) ok = fail(error, StoreError::invalid, "state size mismatch");
    ::close(fd);
    if (!ok) return false;
    if (s.cache_abi != id.cache_abi || s.identity_digest != store_identity_digest(id) ||
        s.geometry_digest != id.geometry_digest || s.loop_key != id.loop_key || s.cvec != id.cvec)
        return fail(error, StoreError::invalid, "state belongs to another store identity");
    return true;
}
bool write_state(const std::string& dir, const StoreIdentity& identity, const ConversationCheckpoint& c,
                 uint64_t token_chain_hash, uint64_t kv_chain_id, uint64_t origin_commit_id,
                 const std::function<int(const char*)>& fault, StateHeader& out, std::string& error) {
    StateHeader s;
    s.cache_abi = identity.cache_abi;
    s.identity_digest = store_identity_digest(identity);
    s.geometry_digest = identity.geometry_digest;
    s.loop_key = identity.loop_key;
    s.cvec = identity.cvec;
    s.token_count = c.ids.size();
    s.token_chain_hash = token_chain_hash;
    s.kv_chain_id = kv_chain_id;
    s.origin_commit_id = origin_commit_id;
    s.used = c.used;
    s.sizes = {c.gdn.size(), c.ple.size(), c.tails.size(), c.dead.size(), c.block_pos.size()};
    for (uint64_t x : s.sizes) s.payload_bytes += x;
    s.data_off = kStateHeader;
    s.file_bytes = s.data_off + s.payload_bytes;
    SessionHasher ph(kSeedState);
    ph.update(c.gdn.data(), c.gdn.size()); ph.update(c.ple.data(), c.ple.size());
    ph.update(c.tails.data(), c.tails.size()); ph.update(c.dead.data(), c.dead.size());
    ph.update(c.block_pos.data(), c.block_pos.size());
    s.payload_hash = ph.digest();
    Writer idf;
    idf.u64(s.cache_abi); idf.u64(s.identity_digest); idf.u64(s.geometry_digest); idf.u64(s.loop_key);
    idf.u64(s.cvec ? 1 : 0); idf.u64(s.token_count); idf.u64(s.token_chain_hash); idf.u64(s.kv_chain_id);
    for (uint64_t x : s.sizes) idf.u64(x);
    idf.u64(s.payload_hash);
    s.id = make_id(kSeedState, idf);
    Temp t;
    if (!temp_create(dir, "state", t, error)) return false;
    if (::ftruncate(t.fd, (off_t) s.file_bytes) != 0) return fail_errno(error, "ftruncate state", errno);
    const auto header = make_state_header(s);
    if (!write_at(t.fd, 0, header.data(), header.size(), error)) return false;
    uint64_t at = s.data_off;
    auto put = [&](const std::vector<uint8_t>& v) -> bool {
        if (!v.empty() && !write_at(t.fd, at, v.data(), v.size(), error)) return false;
        at += v.size();
        progress_beat();   // one running-state array (gdn can be ~100 MB)
        return true;
    };
    if (fault) { const int e = fault("state_write"); if (e) return fail_errno(error, "injected state_write", e); }
    if (!put(c.gdn) || !put(c.ple) || !put(c.tails) || !put(c.dead) || !put(c.block_pos)) return false;
    if (fault) { const int e = fault("state_fsync"); if (e) return fail_errno(error, "injected state_fsync", e); }
    if (::fsync(t.fd) != 0) return fail_errno(error, "fsync state", errno);
    t.close();
    const std::string final = dir + "/" + state_name(s.id);
    auto verify = [&](std::string& e) -> bool {
        StateHeader other;
        if (!read_state_header(final, other, identity, e)) return false;
        if (!(other.id == s.id) || other.file_bytes != s.file_bytes || other.payload_hash != s.payload_hash)
            return fail(e, StoreError::invalid, "existing state differs");
        return true;
    };
    if (fault) { const int e = fault("state_publish"); if (e) return fail_errno(error, "injected state_publish", e); }
    if (!publish_no_replace(t, final, verify, error)) return false;
    if (!fsync_dir(dir, nullptr, error)) return false;
    out = s;
    return true;
}
bool read_state_payload(const std::string& path, const StateHeader& s, std::vector<uint8_t>& payload,
                        IoStats* io, std::string& error) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open state", errno);
    if (io) ++io->files_opened;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || (uint64_t) st.st_size != s.file_bytes) {
        ::close(fd); return fail(error, StoreError::invalid, "state size mismatch");
    }
    payload.resize((size_t) s.payload_bytes);
    const bool ok = payload.empty() || read_at(fd, s.data_off, payload.data(), payload.size(), error);
    ::close(fd);
    if (!ok) return false;
    if (io) io->payload_bytes_read += payload.size();
    progress_beat();   // one state payload (gdn can be ~100 MB)
    if (session_hash64(payload.data(), payload.size(), kSeedState) != s.payload_hash)
        return fail(error, StoreError::invalid, "state payload checksum mismatch");
    return true;
}
bool decode_state_payload(const std::vector<uint8_t>& payload, const StateHeader& s, ConversationCheckpoint& c);
bool read_state_header_by_fd(int fd, StateHeader& s, std::string& error) {
    struct stat st{};
    if (::fstat(fd, &st) != 0) return fail_errno(error, "fstat state fd", errno);
    if (!S_ISREG(st.st_mode)) return fail(error, StoreError::invalid, "state fd is not regular");
    uint8_t h[kStateHeader];
    if (!read_at(fd, 0, h, sizeof h, error)) return false;
    if (!parse_state_header(h, s, error)) return false;
    if ((uint64_t) st.st_size != s.file_bytes) return fail(error, StoreError::invalid, "state fd size mismatch");
    return true;
}
bool read_state_payload_fd(int fd, StateHeader& s, std::vector<uint8_t>& payload, IoStats* io, std::string& error) {
    struct stat st{};
    if (::fstat(fd, &st) != 0) return fail_errno(error, "fstat state fd", errno);
    if ((uint64_t) st.st_size != s.file_bytes) return fail(error, StoreError::invalid, "state fd size mismatch");
    uint8_t h[kStateHeader];
    if (!read_at(fd, 0, h, sizeof h, error)) return false;
    if (!parse_state_header(h, s, error)) return false;
    payload.resize((size_t) s.payload_bytes);
    if (io) ++io->files_opened;
    const bool ok = payload.empty() || read_at(fd, s.data_off, payload.data(), payload.size(), error);
    if (!ok) return false;
    if (io) io->payload_bytes_read += payload.size();
    progress_beat();   // one state payload, read through the plan-owned fd
    if (session_hash64(payload.data(), payload.size(), kSeedState) != s.payload_hash)
        return fail(error, StoreError::invalid, "state payload checksum mismatch");
    return true;
}
bool load_state_checkpoint(const std::string& dir, const StoreIdentity& identity, const CkptRec& rec,
                           ConversationCheckpoint& out, std::string& error) {
    StateHeader sh;
    if (!read_state_header(dir + "/" + state_name(rec.state_id), sh, identity, error)) return false;
    if (sh.token_count != rec.tokens || sh.token_chain_hash != rec.token_chain_hash ||
        sh.kv_chain_id != rec.kv_chain_id)
        return fail(error, StoreError::invalid, "checkpoint state identity mismatch");
    std::vector<uint8_t> payload;
    if (!read_state_payload(dir + "/" + state_name(rec.state_id), sh, payload, nullptr, error)) return false;
    out = {};
    out.ids.assign((size_t) rec.tokens, 0);
    if (!decode_state_payload(payload, sh, out)) return fail(error, StoreError::invalid, "state payload layout mismatch");
    out.used = sh.used;
    return true;
}
// ---- POVR (boundary pooled row) ---------------------------------------------------------------------------
constexpr size_t kPovrHeader = 256;

std::string povr_name(const StoreId& id) { return "p-" + hexid(id) + ".povr"; }

struct PovrHeader {
    StoreId id;
    uint64_t cache_abi = 0, identity_digest = 0, geometry_digest = 0, loop_key = 0;
    bool cvec = true;
    uint64_t token = 0, block = 0, layer_count = 0, row_bytes = 0;
    uint64_t payload_bytes = 0, payload_hash = 0, header_hash = 0;
};
std::array<uint8_t, kPovrHeader> make_povr_header(const PovrHeader& p) {
    Writer w;
    w.raw(kPovrMagic, 8); w.u32(1); w.u32((uint32_t) kPovrHeader);
    w.u64(p.cache_abi); w.u64(p.identity_digest); w.u64(p.geometry_digest); w.u64(p.loop_key);
    w.u32(p.cvec ? 1 : 0); w.u32(0);
    w.u64(p.token); w.u64(p.block); w.u64(p.layer_count); w.u64(p.row_bytes);
    w.u64(p.payload_bytes); w.u64(p.payload_hash); w.u64(0);
    w.u64(p.id.lo); w.u64(p.id.hi);
    w.pad(kPovrHeader);
    std::array<uint8_t, kPovrHeader> b{};
    std::memcpy(b.data(), w.b.data(), kPovrHeader);
    const uint64_t h = session_hash64(b.data(), kPovrHeader, kSeedPovr);
    std::memcpy(b.data() + 104, &h, 8);
    return b;
}
bool parse_povr_header(const uint8_t* p, PovrHeader& q, std::string& error) {
    if (std::memcmp(p, kPovrMagic, 8) != 0) return fail(error, StoreError::invalid, "bad POVR magic");
    std::array<uint8_t, kPovrHeader> b{};
    std::memcpy(b.data(), p, kPovrHeader);
    uint64_t stored = 0;
    std::memcpy(&stored, b.data() + 104, 8);
    std::memset(b.data() + 104, 0, 8);
    if (session_hash64(b.data(), kPovrHeader, kSeedPovr) != stored)
        return fail(error, StoreError::invalid, "POVR header checksum mismatch");
    Reader r(p, kPovrHeader);
    r.skip(8);
    if (r.u32() != 1 || r.u32() != kPovrHeader) return fail(error, StoreError::invalid, "bad POVR version");
    q.cache_abi = r.u64(); q.identity_digest = r.u64(); q.geometry_digest = r.u64(); q.loop_key = r.u64();
    q.cvec = r.u32() != 0; (void) r.u32();
    q.token = r.u64(); q.block = r.u64(); q.layer_count = r.u64(); q.row_bytes = r.u64();
    q.payload_bytes = r.u64(); q.payload_hash = r.u64(); q.header_hash = r.u64();
    q.id.lo = r.u64(); q.id.hi = r.u64();
    if (!r.ok || q.payload_bytes != q.row_bytes) return fail(error, StoreError::invalid, "bad POVR payload size");
    q.header_hash = stored;
    return true;
}
bool read_povr(const std::string& dir, const StoreIdentity& identity, const StoreId& id, PovrInfo& out,
               std::string& error) {
    const std::string path = dir + "/" + povr_name(id);
    std::vector<uint8_t> data;
    if (!read_file(path, data, 64u << 20, error)) return false;
    if (data.size() < kPovrHeader) return fail(error, StoreError::invalid, "POVR too short");
    PovrHeader h;
    if (!parse_povr_header(data.data(), h, error)) return false;
    if (h.cache_abi != identity.cache_abi || h.identity_digest != store_identity_digest(identity) ||
        h.geometry_digest != identity.geometry_digest || h.loop_key != identity.loop_key || h.cvec != identity.cvec)
        return fail(error, StoreError::invalid, "POVR belongs to another store identity");
    if (!(h.id == id)) return fail(error, StoreError::invalid, "POVR id mismatch");
    if (data.size() != kPovrHeader + h.payload_bytes) return fail(error, StoreError::invalid, "POVR file size mismatch");
    const uint8_t* payload = data.data() + kPovrHeader;
    if (session_hash64(payload, (size_t) h.payload_bytes, kSeedPovr ^ 0x504159ull) != h.payload_hash)
        return fail(error, StoreError::invalid, "POVR payload checksum mismatch");
    out.id = h.id; out.token = h.token; out.block = h.block; out.layer_count = h.layer_count;
    out.row_bytes = h.row_bytes;
    out.rows.assign(payload, payload + h.payload_bytes);
    return true;
}
bool write_povr(const std::string& dir, const StoreIdentity& identity, const ConversationCheckpoint& state,
                uint64_t token, const std::vector<LayerInfo>& layers,
                const std::function<int(const char*)>& fault, PovrInfo& out, std::string& error) {
    uint64_t indexed = 0, rows_bytes = 0;
    for (const auto& l : layers) {
        if (!l.indexed) continue;
        ++indexed;
        rows_bytes += (uint64_t) l.idx_dim * 4;
    }
    if (!indexed || rows_bytes != state.dead.size())
        return fail(error, StoreError::invalid, "POVR dead-row layout does not match the indexed layers");
    PovrHeader h;
    h.cache_abi = identity.cache_abi;
    h.identity_digest = store_identity_digest(identity);
    h.geometry_digest = identity.geometry_digest;
    h.loop_key = identity.loop_key;
    h.cvec = identity.cvec;
    h.token = token;
    h.block = token / 4;
    h.layer_count = indexed;
    h.row_bytes = rows_bytes;
    h.payload_bytes = rows_bytes;
    h.payload_hash = session_hash64(state.dead.data(), state.dead.size(), kSeedPovr ^ 0x504159ull);
    Writer idf;
    idf.u64(h.cache_abi); idf.u64(h.identity_digest); idf.u64(h.geometry_digest); idf.u64(h.loop_key);
    idf.u64(h.cvec ? 1 : 0); idf.u64(h.token); idf.u64(h.layer_count); idf.u64(h.row_bytes);
    idf.u64(h.payload_hash);
    h.id = make_id(kSeedPovr, idf);
    h.header_hash = 0;
    Temp t;
    if (!temp_create(dir, "povr", t, error)) return false;
    if (::ftruncate(t.fd, (off_t) (kPovrHeader + h.payload_bytes)) != 0)
        return fail_errno(error, "ftruncate POVR", errno);
    const auto header = make_povr_header(h);
    if (fault) { const int e = fault("povr_write"); if (e) return fail_errno(error, "injected povr_write", e); }
    if (!write_at(t.fd, 0, header.data(), header.size(), error)) return false;
    if (!write_at(t.fd, kPovrHeader, state.dead.data(), state.dead.size(), error)) return false;
    if (fault) { const int e = fault("povr_fsync"); if (e) return fail_errno(error, "injected povr_fsync", e); }
    if (::fsync(t.fd) != 0) return fail_errno(error, "fsync POVR", errno);
    t.close();
    const std::string final = dir + "/" + povr_name(h.id);
    auto verify = [&](std::string& e) -> bool {
        PovrInfo other;
        if (!read_povr(dir, identity, h.id, other, e)) return false;
        return other.token == token && other.rows == state.dead ? true
                                                               : fail(e, StoreError::invalid, "existing POVR differs");
    };
    if (fault) { const int e = fault("povr_publish"); if (e) return fail_errno(error, "injected povr_publish", e); }
    if (!publish_no_replace(t, final, verify, error)) return false;
    if (!fsync_dir(dir, nullptr, error)) return false;
    out.id = h.id; out.token = token; out.block = h.block; out.layer_count = indexed;
    out.row_bytes = rows_bytes; out.rows = state.dead;
    return true;
}

// ---- v1 metadata/copy-on-adopt ---------------------------------------------------------------------------
struct V1Layer {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    bool indexed = false;
    std::array<std::pair<uint64_t, uint64_t>, 5> parts{};
};
struct V1Layout {
    uint64_t file_bytes = 0, header_hash = 0, payload_hash = 0;
    SessionFileIdentity identity;
    SavedConversation meta;
    std::vector<V1Layer> layers;
    std::array<uint64_t, 5> live_state_sizes{};
    std::vector<std::array<uint64_t, 5>> checkpoint_state_sizes;
};
bool parse_v1(const std::string& path, bool load_states, V1Layout& out, std::string& error) {
    out = {};
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open v1 session", errno);
    struct stat st{};
    if (::fstat(fd, &st) != 0) { const int e = errno; ::close(fd); return fail_errno(error, "fstat v1 session", e); }
    if (!S_ISREG(st.st_mode)) { ::close(fd); return fail(error, StoreError::invalid, "v1 session is not regular"); }
    if (st.st_nlink != 1) { ::close(fd); return fail(error, StoreError::invalid, "v1 session has nlink != 1"); }
    out.file_bytes = (uint64_t) st.st_size;
    if (out.file_bytes < 80) { ::close(fd); return fail(error, StoreError::invalid, "v1 file is too short"); }
    uint8_t h[64];
    if (!read_at(fd, 0, h, sizeof h, error)) { ::close(fd); return false; }
    if (std::memcmp(h, "STRSESS\x01", 8) != 0) { ::close(fd); return fail(error, StoreError::invalid, "not a v1 session"); }
    uint32_t version = 0, hsize = 0;
    uint64_t payload = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&out.identity.model, h + 16, 8); std::memcpy(&out.identity.config, h + 24, 8);
    std::memcpy(&payload, h + 32, 8); std::memcpy(&out.header_hash, h + 56, 8);
    if (version != 1 || hsize != 64 || session_hash64(h, 56, 0) != out.header_hash) {
        ::close(fd); return fail(error, StoreError::invalid, "invalid v1 header");
    }
    if (payload > out.file_bytes || out.file_bytes - 64 - 16 != payload) {
        ::close(fd); return fail(error, StoreError::invalid, "v1 size does not match header");
    }
    const uint64_t payload_end = 64 + payload;
    uint64_t cur = 64;
    auto skip = [&](uint64_t n) -> bool { if (!cur || n > payload_end - cur) return false; cur += n; return true; };
    auto u64 = [&](uint64_t& v) -> bool {
        if (payload_end - cur < 8) return false;
        if (!read_at(fd, cur, &v, 8, error)) return false;
        cur += 8; return true;
    };
    auto i64 = [&](int64_t& v) -> bool { uint64_t u = 0; if (!u64(u)) return false; v = (int64_t) u; return true; };
    auto count = [&](uint64_t& n, uint64_t elem) -> bool {
        if (!u64(n)) return false;
        return !elem || n <= (payload_end - cur) / elem;
    };
    auto read_bytes = [&](std::vector<uint8_t>& v, uint64_t n) -> bool {
        if (n > payload_end - cur) return false;
        v.resize((size_t) n);
        if (n && !read_at(fd, cur, v.data(), (size_t) n, error)) return false;
        cur += n; return true;
    };
    auto read_i32 = [&](std::vector<int32_t>& v) -> bool {
        uint64_t n = 0;
        if (!count(n, 4)) return false;
        v.resize((size_t) n);
        if (n && !read_at(fd, cur, v.data(), (size_t) n * 4, error)) return false;
        cur += n * 4; return true;
    };
    auto read_imgs = [&](std::vector<ConversationImageKey>& v) -> bool {
        uint64_t n = 0;
        if (!count(n, 16)) return false;
        v.resize((size_t) n);
        for (auto& k : v) { int64_t s = 0; uint64_t hh = 0; if (!i64(s) || !u64(hh)) return false; k.start = s; k.hash = hh; }
        return true;
    };
    auto read_ckpt = [&](ConversationCheckpoint& c, bool keep, std::array<uint64_t, 5>* sizes) -> bool {
        if (!read_i32(c.ids) || !read_imgs(c.imgs)) return false;
        auto arr = [&](std::vector<uint8_t>& v, size_t idx) -> bool {
            uint64_t n = 0;
            if (!count(n, 1)) return false;
            if (sizes) (*sizes)[idx] = n;
            if (keep) return read_bytes(v, n);
            return skip(n);
        };
        if (!arr(c.gdn, 0) || !arr(c.ple, 1) || !arr(c.tails, 2) || !arr(c.dead, 3) || !arr(c.block_pos, 4))
            return false;
        return u64(c.used);
    };
    for (int i = 0; i < 18; ++i) if (!i64(out.meta.geometry[i])) { ::close(fd); return fail(error, StoreError::invalid, "truncated geometry"); }
    if (!i64(out.meta.layer_lo) || !i64(out.meta.layer_hi)) { ::close(fd); return fail(error, StoreError::invalid, "truncated carve"); }
    uint64_t cvec = 0;
    if (!u64(cvec) || cvec > 1) { ::close(fd); return fail(error, StoreError::invalid, "bad cvec"); }
    out.meta.cvec = cvec == 1;
    if (!read_ckpt(out.meta.live, load_states, &out.live_state_sizes))
        { ::close(fd); return fail(error, StoreError::invalid, "truncated live state"); }
    uint64_t nck = 0;
    if (!count(nck, 72)) { ::close(fd); return fail(error, StoreError::invalid, "bad checkpoint count"); }
    out.meta.checkpoints.resize((size_t) nck);
    out.checkpoint_state_sizes.resize((size_t) nck);
    for (size_t ci = 0; ci < out.meta.checkpoints.size(); ++ci)
        if (!read_ckpt(out.meta.checkpoints[ci], load_states, &out.checkpoint_state_sizes[ci]))
            { ::close(fd); return fail(error, StoreError::invalid, "truncated checkpoint"); }
    uint64_t nkv = 0;
    if (!count(nkv, 96)) { ::close(fd); return fail(error, StoreError::invalid, "bad K/V layer count"); }
    out.layers.resize((size_t) nkv);
    out.meta.kv.resize((size_t) nkv);
    for (size_t i = 0; i < out.layers.size(); ++i) {
        int64_t vals[7]{};
        for (auto& v : vals) if (!i64(v)) { ::close(fd); return fail(error, StoreError::invalid, "truncated K/V header"); }
        auto& l = out.layers[i];
        l.format = (int) vals[0]; l.cells = vals[1]; l.heads = vals[2]; l.head_dim = vals[3];
        l.page_size = vals[4]; l.pooled_rows = vals[5]; l.idx_dim = vals[6];
        if (l.cells < 0 || l.heads < 0 || l.head_dim < 0 || l.page_size != 4 || l.pooled_rows < 0 || l.idx_dim < 0) {
            ::close(fd); return fail(error, StoreError::invalid, "invalid K/V geometry (page_size must be 4)");
        }
        l.indexed = l.pooled_rows > 0;
        for (uint32_t p = 0; p < 5; ++p) {
            uint64_t bytes = 0;
            if (!u64(bytes) || bytes > payload_end - cur) { ::close(fd); return fail(error, StoreError::invalid, "bad part size"); }
            l.parts[p] = {cur, bytes};
            cur += bytes;
        }
        out.meta.kv[i].format = l.format;
        out.meta.kv[i].cells = l.cells; out.meta.kv[i].heads = l.heads; out.meta.kv[i].head_dim = l.head_dim;
        out.meta.kv[i].page_size = l.page_size; out.meta.kv[i].pooled_rows = l.pooled_rows; out.meta.kv[i].idx_dim = l.idx_dim;
    }
    if (payload_end - cur == 16) {  // optional LOOPKEY1 + key
        uint64_t magic = 0, loop_key = 0;
        if (!read_at(fd, cur, &magic, 8, error) || !read_at(fd, cur + 8, &loop_key, 8, error)) { ::close(fd); return false; }
        if (magic != 0x4c4f4f504b455931ull) { ::close(fd); return fail(error, StoreError::invalid, "invalid v1 loop-key trailer"); }
#ifdef STRATA_WITH_LOOP
        out.meta.loop_key = loop_key;
#else
        if (loop_key != 0) { ::close(fd); return fail(error, StoreError::invalid, "v1 loop key on a non-loop build"); }
#endif
        cur += 16;
    }
    if (cur != payload_end) { ::close(fd); return fail(error, StoreError::invalid, "v1 payload trailing bytes"); }
    const uint64_t live_tokens = out.meta.live.ids.size();
    for (size_t i = 0; i < out.layers.size(); ++i) {
        const auto& l = out.layers[i];
        const uint64_t cells = div_up(live_tokens, (uint64_t) l.page_size) * (uint64_t) l.page_size;
        if ((uint64_t) l.cells != cells)
            { ::close(fd); return fail(error, StoreError::invalid, "v1 K/V cells do not match the live token count"); }
        const uint64_t k = l.parts[0].second, v = l.parts[1].second;
        const uint64_t ks = l.parts[2].second, vs = l.parts[3].second;
        if (k != v || ks != vs)
            { ::close(fd); return fail(error, StoreError::invalid, "v1 K/V part sizes disagree"); }
        for (uint32_t p = 0; p < 4; ++p) {
            if (!cells || l.parts[p].second % cells)
                { ::close(fd); return fail(error, StoreError::invalid, "v1 K/V part is not a whole number of cells"); }
            const uint64_t page_bytes = l.parts[p].second / cells * (uint64_t) l.page_size;
            if (l.heads > 0 && page_bytes % ((uint64_t) l.page_size * (uint64_t) l.heads))
                { ::close(fd); return fail(error, StoreError::invalid, "v1 K/V page is not head-major"); }
        }
        if (l.indexed) {
            const uint64_t rows = live_tokens / (uint64_t) l.page_size + 1;
            if ((uint64_t) l.pooled_rows != rows ||
                l.parts[4].second != rows * (uint64_t) l.idx_dim * 4)
                { ::close(fd); return fail(error, StoreError::invalid, "v1 pooled rows/size mismatch"); }
        } else if (l.pooled_rows != 0 || l.parts[4].second != 0) {
            ::close(fd); return fail(error, StoreError::invalid, "v1 non-indexed layer has pooled data");
        }
    }
    uint8_t trailer[16];
    if (!read_at(fd, payload_end, trailer, sizeof trailer, error)) { ::close(fd); return false; }
    if (std::memcmp(trailer + 8, "STRSEND\x01", 8) != 0) { ::close(fd); return fail(error, StoreError::invalid, "v1 trailer missing"); }
    std::memcpy(&out.payload_hash, trailer, 8);
    ::close(fd);
    return true;
}

bool verify_v1_payload(const std::string& path, const V1Layout& v1, std::string& error) {
    const uint64_t payload_bytes = v1.file_bytes - 80;
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open v1 payload", errno);
    SessionHasher h(0);
    std::vector<uint8_t> buf(1 << 20);
    uint64_t off = 0;
    bool ok = true;
    while (ok && off < payload_bytes) {
        const size_t n = (size_t) std::min<uint64_t>(buf.size(), payload_bytes - off);
        if (!read_at(fd, 64 + off, buf.data(), n, error)) { ok = false; break; }
        h.update(buf.data(), n);
        off += n;
    }
    ::close(fd);
    if (!ok) return false;
    if (h.digest() != v1.payload_hash)
        return fail(error, StoreError::invalid, "v1 payload checksum mismatch");
    return true;
}

bool copy_v1_base(const std::string& dir, const std::string& original, uint64_t min_free_bytes,
                  uint64_t capacity_bytes, uint64_t extra_state_bytes, BaseDesc& base, std::string& error) {
    struct stat before{};
    if (!path_regular(original, &before)) return fail(error, StoreError::invalid, "v1 session is not regular");
    if (before.st_nlink != 1) return fail(error, StoreError::invalid, "v1 session nlink != 1");
    const uint64_t size = (uint64_t) before.st_size;
    if (extra_state_bytes > UINT64_MAX - size)
        return fail(error, StoreError::storage, "v1 base + imported states overflow the capacity accounting");
    const uint64_t reservation = size + extra_state_bytes;   // the copy plus the state blobs imported from it
    // Reserve/refuse before the one-time copy.  S1 is single-writer and has no branch pressure; an over-cap
    // copy is a clean refusal, never a partial base.
    if (capacity_bytes != 0) {
        const uint64_t used = physical_store_bytes(dir);
        if (reservation > capacity_bytes || used > capacity_bytes - reservation)
            return fail(error, StoreError::storage,
                        "v1 base copy + imported states would exceed the store capacity (" + std::to_string(size) +
                            " byte base + " + std::to_string(extra_state_bytes) + " state bytes, " +
                            std::to_string(used) + " used, " + std::to_string(capacity_bytes) + " capacity)");
    }
    if (min_free_bytes != 0) {
        uint64_t avail = 0;
        if (!free_bytes_for(dir, avail, error)) return false;
        if (avail < min_free_bytes || reservation > avail - min_free_bytes)
            return fail(error, StoreError::storage,
                        "v1 base copy free-space preflight refused (" + std::to_string(avail) + " free, " +
                            std::to_string(min_free_bytes) + " floor, " + std::to_string(reservation) + " reserve)");
    }
    const int in = ::open(original.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (in < 0) return fail_errno(error, "open v1 session", errno);
    Temp t;
    if (!temp_create(dir, "base-v1", t, error)) { ::close(in); return false; }
    SessionHasher h(kSeedIdentity);
    std::vector<uint8_t> buf(1 << 20);
    uint64_t total = 0;
    bool ok = true;
    for (;;) {
        const ssize_t got = ::read(in, buf.data(), buf.size());
        if (got < 0) { if (errno == EINTR) continue; ok = fail_errno(error, "read v1 base", errno); break; }
        if (got == 0) break;
        h.update(buf.data(), (size_t) got);
        if (!write_at(t.fd, total, buf.data(), (size_t) got, error)) { ok = false; break; }
        total += (uint64_t) got;
    }
    ::close(in);
    if (ok && ::fsync(t.fd) != 0) ok = fail_errno(error, "fsync v1 base", errno);
    struct stat after{};
    if (ok) {
        if (::lstat(original.c_str(), &after) != 0) ok = fail_errno(error, "lstat v1 original", errno);
        else if (after.st_ino != before.st_ino || after.st_dev != before.st_dev || after.st_size != before.st_size ||
                 after.st_mtim.tv_sec != before.st_mtim.tv_sec || after.st_mtim.tv_nsec != before.st_mtim.tv_nsec ||
                 after.st_nlink != 1)
            ok = fail(error, StoreError::invalid, "v1 original changed during adoption");
    }
    if (!ok) return false;
    t.close();
    const uint64_t hash = h.digest();
    base = {};
    base.present = true;
    base.bytes = total;
    base.hash = hash;
    base.name = "base-v1." + hex64(hash) + ".session";
    Writer idw; idw.u64(hash); idw.u64(total); idw.str(base.name);
    base.id = make_id(kSeedSegment, idw);
    const std::string final = dir + "/" + base.name;
    auto verify = [&](std::string& e) -> bool {
        uint64_t bytes = 0, have = 0;
        if (!file_hash64(final, &bytes, have, e)) return false;
        if (bytes != total || have != hash) return fail(e, StoreError::invalid, "existing v1 base copy differs");
        return true;
    };
    if (!publish_no_replace(t, final, verify, error)) return false;
    return fsync_dir(dir, nullptr, error);
}

struct ChainValue {
    uint64_t tokens = 0, full_chain = 0, kv_chain = 0;
};
bool base_chain_values(const std::string& dir, BaseDesc& base, const V1Layout& v1,
                       std::vector<ChainValue>& out, std::string& error) {
    const uint64_t page = (uint64_t) v1.layers[0].page_size;
    const uint64_t live = base.live_tokens;
    const uint64_t last_page = div_up(live, page);
    std::vector<uint64_t> targets;
    for (const auto& c : v1.meta.checkpoints) targets.push_back(c.ids.size());
    targets.push_back(live);
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    std::vector<uint64_t> full_at(targets.size(), 0), boundary_at(targets.size(), 0);
    std::map<uint64_t, std::vector<size_t>> full_to_target, boundary_to_target;
    std::vector<Writer> boundary_rec(targets.size());
    for (size_t i = 0; i < targets.size(); ++i) {
        const uint64_t f = targets[i] / page;
        full_to_target[f].push_back(i);
        if (targets[i] % page) boundary_to_target[f].push_back(i);
    }
    const int fd = ::open((dir + "/" + base.name).c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open v1 base", errno);
    std::vector<SessionHasher> part_hashers;
    for (size_t i = 0; i < base.layers.size(); ++i)
        for (int p = 0; p < 5; ++p) part_hashers.emplace_back(kSeedSegment ^ (uint64_t) (i * 5 + p));
    uint64_t chain = 0;
    const uint64_t max_full = live / page;
    bool ok = true;
    for (uint64_t pg = 0; pg < last_page && ok; ++pg) {
        for (size_t i = 0; i < base.layers.size() && ok; ++i) {
            for (uint32_t p = 0; p < 4; ++p) {
                auto& bp = base.parts[i][p];
                if (!bp.page_bytes) continue;
                std::vector<uint8_t> data((size_t) bp.page_bytes);
                if (!read_at(fd, bp.file_offset + pg * bp.page_bytes, data.data(), data.size(), error)) { ok = false; break; }
                part_hashers[i * 5 + p].update(data.data(), data.size());
                const uint64_t ph = session_hash64(data.data(), data.size(), kSeedSegment ^ (uint64_t) (i * 5 + p));
                if (pg < max_full) chain = chain_step(chain, (uint32_t) i, p, pg, ph);
                auto it = boundary_to_target.find(pg);
                if (it != boundary_to_target.end()) {
                    for (size_t t : it->second) {
                        const uint64_t bh = boundary_prefix_hash(data.data(), data.size(), page,
                                                                 base.layers[i].heads, base.layers[i].bytes_per_cell[p],
                                                                 targets[t] % page);
                        if (!bh) { ok = fail(error, StoreError::invalid, "cannot hash v1 boundary page"); break; }
                        boundary_rec[t].u32((uint32_t) i); boundary_rec[t].u32(p); boundary_rec[t].u64(bh);
                    }
                }
            }
        }
        if (!ok) break;
        auto fit = full_to_target.find(pg + 1);
        if (fit != full_to_target.end()) for (size_t t : fit->second) full_at[t] = chain;
        auto bit = boundary_to_target.find(pg);
        if (bit != boundary_to_target.end())
            for (size_t t : bit->second)
                boundary_at[t] = session_hash64(boundary_rec[t].b.data(), boundary_rec[t].b.size(), kSeedKvChain ^ 0x424f554eull);
    }
    ::close(fd);
    if (!ok) return false;
    for (size_t i = 0; i < base.layers.size(); ++i)
        for (uint32_t p = 0; p < (base.layers[i].indexed ? 5u : 4u); ++p)
            base.parts[i][p].part_hash = part_hashers[i * 5 + p].digest();
    out.clear();
    for (size_t i = 0; i < targets.size(); ++i) {
        ChainValue v;
        v.tokens = targets[i];
        v.full_chain = full_at[i];
        v.kv_chain = make_kv_chain_id(v.full_chain, v.tokens, boundary_at[i]);
        out.push_back(v);
    }
    return true;
}

StoreId make_branch_id(const StoreIdentity& id, uint64_t base_hash, uint64_t tokens, uint64_t token_chain,
                       uint64_t /*kv_chain*/) {
    Writer w;
    w.u64(kFormatVersion); w.u64(id.cache_abi); w.u64(store_identity_digest(id));
    w.u64(base_hash); w.u64(tokens); w.u64(token_chain);
    return make_id(kSeedEntry, w);
}
uint64_t make_commit_id(const StoreId& branch, const LogEntry& e) {
    Writer w;
    w.u64(branch.lo); w.u64(branch.hi); w.u64(e.seq); w.u64(e.prev_hash);
    w.u64(e.token_start); w.u64(e.token_end); w.u64(e.first_page); w.u64(e.page_count);
    w.u64(e.full_page_chain_hash); w.u64(e.kv_chain_id);
    w.u64(e.segment.lo); w.u64(e.segment.hi); w.u64(e.segment_bytes); w.u64(e.segment_hash);
    return session_hash64(w.b.data(), w.b.size(), kSeedCommit);
}
// ---- store load ------------------------------------------------------------------------------------------
struct Loaded {
    bool exists = false;
    int active_index = -1;
    HeadSlot active;
    HeadSlot previous;
    Manifest manifest;
    Manifest previous_manifest;
    bool have_previous = false;
    std::vector<LogEntry> entries;
    std::vector<LayerInfo> layers;
    V1Layout base_v1;
    bool have_base_v1 = false;
    std::vector<int32_t> head_ids;
    std::vector<ConversationImageKey> head_imgs;
};
bool read_manifest_slot(const std::string& dir, const HeadSlot& slot, Manifest& m, std::string& error) {
    std::vector<uint8_t> data;
    if (!read_file(dir + "/" + manifest_name(slot.manifest_generation), data, kMaxManifestBytes, error)) return false;
    if (data.size() != slot.manifest_bytes) return fail(error, StoreError::invalid, "manifest size does not match head");
    if (session_hash64(data.data(), data.size() - 8, kSeedManifest) != slot.manifest_hash)
        return fail(error, StoreError::invalid, "manifest does not match head hash");
    if (!parse_manifest(data, m, error)) return false;
    if (m.generation != slot.manifest_generation) return fail(error, StoreError::invalid, "manifest generation mismatch");
    return true;
}
bool validate_base(const std::string& dir, const Manifest& m, std::string& error) {
    if (!m.base.present) return true;
    const std::string path = dir + "/" + m.base.name;
    uint64_t bytes = 0, hash = 0;
    if (!file_hash64(path, &bytes, hash, error)) return false;
    if (bytes != m.base.bytes || hash != m.base.hash)
        return fail(error, StoreError::invalid, "store-owned v1 base changed");
    return true;
}
bool load_store(const std::string& dir, const StoreIdentity& identity, bool write, Loaded& out, std::string& error,
                StoreStatus* status) {
    out = {};
    if (!path_dir(dir)) return true;
    if (!path_exists(dir + "/head")) return true;
    HeadSlot active, previous;
    int active_index = -1;
    if (!read_head(dir, active, previous, active_index, error)) return false;
    Manifest m, pm;
    bool active_ok = false, prev_ok = false;
    std::string e1, e2;
    if (read_manifest_slot(dir, active, m, e1)) active_ok = true;
    if (previous.valid && read_manifest_slot(dir, previous, pm, e2)) prev_ok = true;
    if (!active_ok && !prev_ok) return fail(error, StoreError::invalid, "both head manifests are invalid");
    if (!active_ok) { m = pm; active = previous; active_index = previous.slot; active_ok = true; }
    std::string why1, why2;
    const bool active_match = manifest_identity_match(m, identity, &why1);
    const bool prev_match = prev_ok && manifest_identity_match(pm, identity, &why2);
    if (!active_match) {
        if (prev_match) {
            m = pm; active = previous; active_index = previous.slot;
        } else {
            if (status) { status->foreign_identity = true; status->error = StoreError::foreign; }
            return fail(error, StoreError::foreign, "foreign_identity: " + why1);
        }
    }
    if (!prev_match) prev_ok = false;
    out.exists = true;
    out.active = active;
    out.active_index = active_index;
    out.previous = previous;
    out.manifest = m;
    out.have_previous = prev_ok;
    if (prev_ok) out.previous_manifest = pm;
    if (!m.has_branch()) return fail(error, StoreError::invalid, "store has no branch");
    const BranchRec& b = m.default_rec();
    uint64_t file_bytes = 0;
    if (!read_log(dir, b, out.entries, file_bytes, error)) return false;
    if (file_bytes > b.log_bytes && write) {
        const std::string p = dir + "/" + branch_log_name(b.id);
        const int fd = ::open(p.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) return fail_errno(error, "open branch log", errno);
        if (::ftruncate(fd, (off_t) b.log_bytes) != 0) { const int e = errno; ::close(fd); return fail_errno(error, "truncate branch tail", e); }
        if (::fsync(fd) != 0) { const int e = errno; ::close(fd); return fail_errno(error, "fsync branch log", e); }
        ::close(fd);
    }
    if (out.entries.empty() || out.entries.back().seq != b.head_seq ||
        out.entries.back().token_end != b.token_end || out.entries.back().kv_chain_id != b.kv_chain_id ||
        out.entries.back().full_page_chain_hash != b.full_page_chain_hash)
        return fail(error, StoreError::invalid, "branch head does not match its log");
    for (const auto& e : out.entries) {
        if (e.segment.zero()) continue;
        SegmentMeta sm;
        if (!read_segment_meta(dir + "/" + segment_name(e.segment), sm, nullptr, error)) {
            if (status) status->corrupt = true;
            return false;
        }
        if (!segment_identity_ok(sm, identity, error)) return false;
        if (!(sm.id == e.segment) || sm.file_bytes != e.segment_bytes || sm.token_end != e.token_end ||
            sm.kv_chain_id != e.kv_chain_id || sm.full_page_chain_hash != e.full_page_chain_hash)
            return fail(error, StoreError::invalid, "segment does not match its branch entry");
    }
    if (!validate_base(dir, m, error)) return false;
    if (m.base.present) {
        if (!parse_v1(dir + "/" + m.base.name, false, out.base_v1, error)) return false;
        if (out.base_v1.meta.live.ids.size() != m.base.live_tokens)
            return fail(error, StoreError::invalid, "v1 base token count changed");
        out.have_base_v1 = true;
        out.layers = m.base.layers;
    } else {
        for (const auto& e : out.entries) {
            if (e.segment.zero()) continue;
            SegmentMeta sm;
            if (!read_segment_meta(dir + "/" + segment_name(e.segment), sm, nullptr, error)) return false;
            out.layers = sm.layers;
            break;
        }
    }
    if (out.layers.empty()) return fail(error, StoreError::invalid, "store has no layer table");
    (void) status;
    return true;
}

struct EntryData {
    LogEntry e;
    SegmentMeta meta;
    bool has_meta = false;
};
bool load_entry_data(const std::string& dir, const std::vector<LogEntry>& entries, std::vector<EntryData>& out,
                     IoStats* io, std::string& error) {
    out.clear();
    out.resize(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        out[i].e = entries[i];
        if (entries[i].kind == kV1Base || entries[i].kind == kTrunc || entries[i].kind == kNoop) continue;
        if (!read_segment_meta(dir + "/" + segment_name(entries[i].segment), out[i].meta, io, error)) {
            error = "corrupt_segment: " + error;
            return false;
        }
        out[i].has_meta = true;
        if (!(out[i].meta.id == entries[i].segment) || out[i].meta.token_end != entries[i].token_end ||
            out[i].meta.kv_chain_id != entries[i].kv_chain_id ||
            out[i].meta.full_page_chain_hash != entries[i].full_page_chain_hash)
            return fail(error, StoreError::invalid, "segment does not match its branch entry");
    }
    return true;
}
bool branch_prefix(const Loaded& s, const std::vector<EntryData>& data, std::vector<int32_t>& ids,
                   std::vector<ConversationImageKey>& imgs, std::string& error) {
    ids.clear(); imgs.clear();
    const uint64_t head = s.manifest.default_rec().token_end;
    uint64_t last_end = 0;
    uint64_t view_cap = UINT64_MAX;
    bool after_trunc = false;
    std::vector<uint8_t> covered((size_t) head, 0);
    for (const auto& d : data) {
        const auto& e = d.e;
        if (e.kind == kV1Base) {
            if (!s.have_base_v1) return fail(error, StoreError::invalid, "v1 base metadata missing");
            if (last_end != 0 || s.base_v1.meta.live.ids.size() < e.token_end)
                return fail(error, StoreError::invalid, "invalid v1 base entry");
            ids = s.base_v1.meta.live.ids;
            imgs = s.base_v1.meta.live.imgs;
            if (ids.size() > head) ids.resize((size_t) head);
            while (!imgs.empty() && (uint64_t) imgs.back().start >= head) imgs.pop_back();
            for (uint64_t i = 0; i < (uint64_t) ids.size(); ++i) covered[(size_t) i] = 1;
            last_end = std::min<uint64_t>(e.token_end, head);
        } else if (e.kind == kBase || e.kind == kAppend) {
            if (!d.has_meta) return fail(error, StoreError::invalid, "segment metadata missing");
            uint64_t cap = after_trunc ? head : (view_cap == UINT64_MAX ? head : std::min(view_cap, head));
            if (e.token_start > cap) continue;
            const uint64_t from = std::max<uint64_t>(e.token_start, 0);
            const uint64_t end = std::min<uint64_t>(e.token_end, cap);
            if (from >= end) continue;
            if (from < d.meta.token_start || end - d.meta.token_start > d.meta.ids.size())
                return fail(error, StoreError::invalid, "segment token ids do not cover the entry");
            const size_t off = (size_t) (from - d.meta.token_start);
            if (end > ids.size()) ids.resize((size_t) end);
            // Later entries win over the copied parent entries (a branch log may re-emit an overlapping
            // append after a base/older append); this is the token-id side of the page later-wins rule.
            for (uint64_t t = from; t < end; ++t) {
                ids[(size_t) t] = d.meta.ids[off + (size_t) (t - from)];
                covered[(size_t) t] = 1;
            }
            // Image keys in the overwritten range are replaced by this entry's keys (later wins).
            imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const ConversationImageKey& k) {
                return k.start >= (int64_t) from && (int64_t) k.start < (int64_t) end;
            }), imgs.end());
            for (const auto& k : d.meta.images)
                if (k.start >= (int64_t) from && (int64_t) k.start < (int64_t) end) imgs.push_back(k);
            std::sort(imgs.begin(), imgs.end(), [](const ConversationImageKey& a, const ConversationImageKey& b) {
                return a.start < b.start;
            });
            last_end = std::max(last_end, end);
        } else if (e.kind == kTrunc) {
            if (e.token_end > head) return fail(error, StoreError::invalid, "TRUNC view beyond the branch head");
            view_cap = e.token_end;
            after_trunc = true;
            if (last_end > view_cap) last_end = view_cap;
            if (ids.size() > view_cap) ids.resize((size_t) view_cap);
            for (uint64_t i = (uint64_t) ids.size(); i < head && i < covered.size(); ++i) covered[(size_t) i] = 0;
            imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const ConversationImageKey& k) {
                return (uint64_t) k.start >= view_cap;
            }), imgs.end());
            last_end = view_cap;
        }
    }
    if (ids.size() != head || last_end < head)
        return fail(error, StoreError::invalid, "branch prefix does not reach its head");
    for (uint64_t i = 0; i < head; ++i)
        if (!covered[(size_t) i]) return fail(error, StoreError::invalid, "branch prefix has a token gap");
    return true;
}

struct PageVersion {
    uint32_t layer = 0, part = 0;
    uint64_t page = 0, file_offset = 0, bytes = 0, hash = 0, order = 0;
    bool legacy = false;
    std::string file;
};
bool build_versions(const Loaded& s, const std::vector<EntryData>& data, std::vector<PageVersion>& out,
                    std::string& error) {
    out.clear();
    if (s.manifest.base.present) {
        for (size_t i = 0; i < s.manifest.base.layers.size(); ++i) {
            const auto& l = s.manifest.base.layers[i];
            for (uint32_t p = 0; p < (l.indexed ? 5u : 4u); ++p) {
                const auto& bp = s.manifest.base.parts[i][p];
                for (uint64_t pg = 0; pg < bp.page_count; ++pg) {
                    if ((pg & 0xffffu) == 0) progress_beat();   // every 64K page versions
                    PageVersion v;
                    v.layer = (uint32_t) i; v.part = p; v.page = pg;
                    v.file_offset = bp.file_offset + pg * bp.page_bytes;
                    v.bytes = bp.page_bytes;
                    v.order = 0;
                    v.legacy = true;
                    v.file = s.manifest.base.name;
                    out.push_back(std::move(v));
                }
            }
        }
    }
    for (const auto& d : data) {
        progress_beat();   // one segment's page versions: the 1M page map walk is minutes, not a hang
        if (!d.has_meta) continue;
        const auto& m = d.meta;
        for (size_t i = 0; i < m.layers.size(); ++i) {
            const auto& l = m.layers[i];
            for (uint32_t p = 0; p < (l.indexed ? 5u : 4u); ++p) {
                const auto& sp = m.parts[i][p];
                if (!sp.page_count || !sp.bytes) continue;
                const uint64_t pb = sp.bytes / sp.page_count;
                for (uint64_t j = 0; j < sp.page_count; ++j) {
                    if ((j & 0xffffu) == 0) progress_beat();   // every 64K page versions
                    PageVersion v;
                    v.layer = (uint32_t) i; v.part = p; v.page = sp.first_page + j;
                    v.file_offset = sp.data_offset + j * pb;
                    v.bytes = pb;
                    v.hash = m.page_hashes[i][p][(size_t) j];
                    v.order = d.e.seq;
                    v.file = segment_name(d.e.segment);
                    out.push_back(std::move(v));
                }
            }
        }
    }
    (void) error;
    return true;
}
const PageVersion* winning_page(const std::vector<PageVersion>& v, uint32_t layer, uint32_t part, uint64_t page) {
    const PageVersion* best = nullptr;
    for (const auto& x : v)
        if (x.layer == layer && x.part == part && x.page == page)
            if (!best || x.order >= best->order) best = &x;
    return best;
}
// A page's winning version, looked up in O(1).  The linear winning_page scan above is O(versions) and callers that
// walk every page of a checkpoint (full_chain_from_versions) would otherwise be O(pages * layer/parts * versions):
// at 100K tokens the engine's turn-boundary checkpoint is inside a segment (not at an entry end), and that scan was
// ~87 s.  The engine watchdog stopped the E2E SAVE after 75 s.  Build this once and pass it to the chain helpers.
struct PageLookup {
    std::unordered_map<uint64_t, const PageVersion*> by_key;
    static uint64_t key(uint32_t layer, uint32_t part, uint64_t page) {
        return ((uint64_t) layer << 56) | ((uint64_t) part << 48) | page;
    }
    explicit PageLookup(const std::vector<PageVersion>& versions) {
        by_key.max_load_factor(0.8f);
        by_key.reserve(versions.size());
        size_t n = 0;
        for (const auto& v : versions) {
            if ((n++ & 0xffffu) == 0) progress_beat();   // every 64K page versions
            const uint64_t k = key(v.layer, v.part, v.page);
            auto it = by_key.find(k);
            if (it == by_key.end() || v.order >= it->second->order) by_key[k] = &v;
        }
    }
    const PageVersion* find(uint32_t layer, uint32_t part, uint64_t page) const {
        const auto it = by_key.find(key(layer, part, page));
        return it == by_key.end() ? nullptr : it->second;
    }
};
bool read_page_bytes(const std::string& dir, const PageVersion& v, std::vector<uint8_t>& out, IoStats* io,
                     std::string& error) {
    out.resize((size_t) v.bytes);
    const int fd = ::open((dir + "/" + v.file).c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "open page file", errno);
    if (io) ++io->files_opened;
    const bool ok = out.empty() || read_at(fd, v.file_offset, out.data(), out.size(), error);
    ::close(fd);
    if (!ok) return false;
    if (io) io->payload_bytes_read += out.size();
    progress_beat();   // one page (or boundary row) read
    if (v.hash && session_hash64(out.data(), out.size(), kSeedSegment ^ (v.layer * 5 + v.part)) != v.hash)
        return fail(error, StoreError::invalid, "page checksum mismatch");
    return true;
}
uint64_t boundary_hash_from_versions(const std::string& dir, const std::vector<PageVersion>& versions,
                                     const std::vector<LayerInfo>& layers, uint64_t target, IoStats* io,
                                     std::string& error, const PageLookup* lookup = nullptr) {
    const uint64_t page = (uint64_t) layers[0].page_size;
    const uint64_t rem = target % page;
    if (!rem) return 0;
    const uint64_t pg = target / page;
    Writer rec;
    for (size_t i = 0; i < layers.size(); ++i) {
        for (uint32_t p = 0; p < 4; ++p) {
            if (!layers[i].page_bytes[p]) continue;
            const PageVersion* v = lookup ? lookup->find((uint32_t) i, p, pg) : winning_page(versions, (uint32_t) i, p, pg);
            if (!v) { fail(error, StoreError::invalid, "boundary page missing"); return UINT64_MAX; }
            std::vector<uint8_t> data;
            if (!read_page_bytes(dir, *v, data, io, error)) return UINT64_MAX;
            const uint64_t h = boundary_prefix_hash(data.data(), data.size(), (uint64_t) layers[i].page_size,
                                                     layers[i].heads, layers[i].bytes_per_cell[p], rem);
            if (!h) { fail(error, StoreError::invalid, "cannot hash boundary page"); return UINT64_MAX; }
            rec.u32((uint32_t) i); rec.u32(p); rec.u64(h);
        }
    }
    return session_hash64(rec.b.data(), rec.b.size(), kSeedKvChain ^ 0x424f554eull);
}
bool full_chain_from_versions(const std::vector<PageVersion>& versions, const std::vector<LayerInfo>& layers,
                              uint64_t target, uint64_t& out, std::string& error,
                              const PageLookup* lookup = nullptr) {
    const uint64_t page = (uint64_t) layers[0].page_size;
    const uint64_t full = target / page;
    std::optional<PageLookup> local;
    if (lookup == nullptr) local.emplace(versions);   // one-off callers (restore planning) still avoid the scan per page
    const PageLookup& pages = lookup ? *lookup : *local;
    uint64_t chain = 0;
    for (uint64_t pg = 0; pg < full; ++pg) {
        if ((pg & 0x3ffu) == 0) progress_beat();   // the full-chain walk (restore planning)
        for (size_t i = 0; i < layers.size(); ++i) {
            for (uint32_t p = 0; p < 4; ++p) {
                if (!layers[i].page_bytes[p]) continue;
                const PageVersion* v = pages.find((uint32_t) i, p, pg);
                if (!v) return fail(error, StoreError::invalid, "page coverage gap");
                if (!v->hash) return fail(error, StoreError::invalid, "cannot recompute full chain from v1 base");
                chain = chain_step(chain, (uint32_t) i, p, pg, v->hash);
            }
        }
    }
    out = chain;
    return true;
}
const CkptRec* find_ckpt(const BranchRec& b, uint64_t tokens) {
    for (const auto& c : b.checkpoints) if (c.tokens == tokens) return &c;
    return nullptr;
}
const LogEntry* find_entry_end(const std::vector<LogEntry>& entries, uint64_t tokens) {
    for (const auto& e : entries) if (e.token_end == tokens) return &e;
    return nullptr;
}
bool decode_state_payload(const std::vector<uint8_t>& payload, const StateHeader& s, ConversationCheckpoint& c) {
    size_t at = 0;
    auto take = [&](size_t n, std::vector<uint8_t>& v) -> bool {
        if (n > payload.size() - at) return false;
        v.assign(payload.begin() + (ptrdiff_t) at, payload.begin() + (ptrdiff_t) (at + n));
        at += n;
        return true;
    };
    return take((size_t) s.sizes[0], c.gdn) && take((size_t) s.sizes[1], c.ple) &&
           take((size_t) s.sizes[2], c.tails) && take((size_t) s.sizes[3], c.dead) &&
           take((size_t) s.sizes[4], c.block_pos);
}
bool commit_manifest(const std::string& dir, Manifest& m, const std::function<int(const char*)>& fault,
                     bool& published, StoreStatus* status, std::string& error) {
    published = false;
    m.version = kManifestVersion;
    HeadSlot active, previous;
    int active_index = -1;
    const bool have_head = path_exists(dir + "/head");
    uint64_t generation = 1;
    if (have_head) {
        if (!read_head(dir, active, previous, active_index, error)) return false;
        generation = std::max<uint64_t>(active.generation, previous.valid ? previous.generation : 0) + 1;
    }
    m.state_bytes = 0;
    for (const auto& sr : m.states) m.state_bytes += sr.bytes;
    m.meta_bytes = (m.has_branch() ? m.default_rec().log_bytes : 0) + 2 * kHeadSlot + 4096;
    std::vector<uint8_t> data;
    bool published_manifest = false;
    for (int attempt = 0; attempt < 1024; ++attempt, ++generation) {
        m.generation = generation;
        data = serialize_manifest(m);
        m.hash = session_hash64(data.data(), data.size() - 8, kSeedManifest);
        const std::string final = dir + "/" + manifest_name(generation);
        if (path_exists(final)) {
            std::vector<uint8_t> have;
            std::string e;
            if (read_file(final, have, kMaxManifestBytes, e) && have == data) { published_manifest = true; break; }
            continue;   // an orphan or a different generation at this name: choose the next generation
        }
        Temp t;
        if (!temp_create(dir, "manifest", t, error)) return false;
        if (fault) { const int e = fault("manifest_write"); if (e) return fail_errno(error, "injected manifest_write", e, status); }
        if (!write_at(t.fd, 0, data.data(), data.size(), error)) return false;
        if (fault) { const int e = fault("manifest_fsync"); if (e) return fail_errno(error, "injected manifest_fsync", e, status); }
        if (::fsync(t.fd) != 0) return fail_errno(error, "fsync manifest", errno, status);
        t.close();
        auto verify = [&](std::string& e) -> bool {
            std::vector<uint8_t> have;
            if (!read_file(final, have, kMaxManifestBytes, e)) return false;
            return have == data ? true : fail(e, StoreError::invalid, "existing manifest generation differs");
        };
        if (fault) { const int e = fault("manifest_publish"); if (e) return fail_errno(error, "injected manifest_publish", e, status); }
        if (!publish_no_replace(t, final, verify, error)) return false;
        published_manifest = true;
        break;
    }
    if (!published_manifest) return fail(error, StoreError::invalid, "could not allocate an unused manifest generation");
    if (fault) { const int e = fault("manifest_published"); if (e) return fail_errno(error, "injected manifest_published", e, status); }
    if (!fsync_dir_fault(dir, fault, "dir_fsync", status, error)) return false;
    HeadSlot slot;
    slot.slot = have_head ? (uint32_t) (active_index ^ 1) : 0;
    slot.generation = m.generation;
    slot.manifest_generation = m.generation;
    slot.manifest_hash = m.hash;
    slot.manifest_bytes = data.size();
    if (!write_head_slot(dir, slot, fault, published, status, error)) return false;
    return true;
}

struct AppendContext {
    Lock* lock = nullptr;
    std::string dir;
    uint64_t base_generation = 0;
    uint64_t base_manifest_generation = 0;
    StoreId store_id;
    uint64_t txn_id = 0;
    std::function<int(const char*)> fault;
    bool in_commit = false;
    bool begin(std::string& error, StoreStatus* status) {
        if (!lock) return true;
        if (!lock->acquire(dir, true, error, ".lock", 5000)) return false;
        if (base_manifest_generation == 0) { in_commit = true; return true; }
        HeadSlot active, previous;
        int active_index = -1;
        if (!read_head(dir, active, previous, active_index, error)) { lock->release(); return false; }
        Manifest m;
        if (!read_manifest_slot(dir, active, m, error)) { lock->release(); return false; }
        if (active.manifest_generation != base_manifest_generation || !(m.store_id == store_id)) {
            lock->release();
            return fail(error, StoreError::invalid, "COMMIT_HEAD_MOVED: head changed after the plan");
        }
        if (fault) {
            const int e = fault("commit_recheck");
            if (e) { lock->release(); return fail_errno(error, "injected commit_recheck", e, status); }
        }
        in_commit = true;
        return true;
    }
    void end() { if (lock && in_commit) { lock->release(); in_commit = false; } }
    ~AppendContext() { end(); }
};
// ---- adoption ---------------------------------------------------------------------------------------------
bool adopt_v1(const std::string& dir, const std::string& original, const StoreIdentity& identity,
              uint64_t min_free_bytes, uint64_t capacity_bytes, Loaded& out, std::string& error,
              StoreStatus* status, AppendContext* ctx) {
    V1Layout preflight;
    if (!parse_v1(original, false, preflight, error)) return false;
    uint64_t imported_state_bytes = 4096;   // live state blob header
    for (uint64_t n : preflight.live_state_sizes) imported_state_bytes += n;
    for (const auto& sizes : preflight.checkpoint_state_sizes) {
        imported_state_bytes += 4096;
        for (uint64_t n : sizes) imported_state_bytes += n;
    }
    BaseDesc base;
    if (!copy_v1_base(dir, original, min_free_bytes, capacity_bytes, imported_state_bytes, base, error)) return false;
    V1Layout v1;
    if (!parse_v1(dir + "/" + base.name, true, v1, error)) return false;
    if (!verify_v1_payload(dir + "/" + base.name, v1, error)) return false;
    if (v1.meta.live.ids.size() > (1u << 26))
        return fail(error, StoreError::invalid, "v1 token count exceeds this engine's S1 admission bound");
    if (v1.meta.checkpoints.size() > 1024)
        return fail(error, StoreError::invalid, "v1 checkpoint count exceeds this engine's S1 admission bound");
    if (v1.identity.model != identity.files.model || v1.identity.config != identity.files.config)
        return fail(error, StoreError::invalid, "v1 config hash does not match this store identity");
#ifdef STRATA_WITH_LOOP
    if (v1.meta.loop_key != identity.loop_key)
        return fail(error, StoreError::invalid, "v1 loop key does not match this store identity");
#endif
    const uint64_t geometry = store_geometry_digest(v1.meta);
    if (identity.geometry_digest && geometry != identity.geometry_digest)
        return fail(error, StoreError::invalid, "v1 geometry does not match this store identity");
    const uint64_t live_tokens = v1.meta.live.ids.size();
    if (!live_tokens) return fail(error, StoreError::invalid, "v1 session has no usable prefix");
    if (v1.layers.empty()) return fail(error, StoreError::invalid, "v1 session has no K/V layers");
    const uint64_t page = (uint64_t) v1.layers[0].page_size;
    const uint64_t last_page = div_up(live_tokens, page);
    base.live_tokens = live_tokens;
    base.layers.resize(v1.layers.size());
    base.parts.resize(v1.layers.size());
    for (size_t i = 0; i < v1.layers.size(); ++i) {
        const auto& l = v1.layers[i];
        LayerInfo li;
        li.format = l.format; li.indexed = l.indexed; li.heads = l.heads; li.head_dim = l.head_dim;
        li.page_size = l.page_size; li.idx_dim = l.idx_dim;
        const uint64_t cells = (uint64_t) l.cells;
        for (uint32_t p = 0; p < 4; ++p) {
            li.bytes_per_cell[p] = cells ? l.parts[p].second / cells : 0;
            li.page_bytes[p] = li.bytes_per_cell[p] * page;
        }
        li.row_bytes = l.pooled_rows ? l.parts[4].second / (uint64_t) l.pooled_rows : 0;
        base.layers[i] = li;
        for (uint32_t p = 0; p < (l.indexed ? 5u : 4u); ++p) {
            auto& bp = base.parts[i][p];
            bp.file_offset = l.parts[p].first;
            bp.page_bytes = p < 4 ? li.page_bytes[p] : li.row_bytes;
            bp.page_count = last_page;
        }
    }
    std::vector<ChainValue> chain_values;
    if (!base_chain_values(dir, base, v1, chain_values, error)) return false;
    auto value_for = [&](uint64_t tokens, ChainValue& v) -> bool {
        for (const auto& x : chain_values) if (x.tokens == tokens) { v = x; return true; }
        return false;
    };
    Manifest m;
    m.cache_abi = identity.cache_abi;
    m.model = identity.files.model; m.config = identity.files.config;
    m.geometry_digest = identity.geometry_digest ? identity.geometry_digest : geometry;
    m.identity_digest = store_identity_digest(identity);
    m.loop_key = identity.loop_key; m.cvec = identity.cvec;
    m.geometry = v1.meta.geometry; m.layer_lo = v1.meta.layer_lo; m.layer_hi = v1.meta.layer_hi;
    m.base = base;
    m.kv_base_bytes = base.bytes;
    m.store_id = make_store_id();
    m.branches.clear();
    m.default_branch = 0;
    BranchRec b;
    b.log_bytes = kLogEntry;
    b.head_seq = 1;
    b.token_end = live_tokens;
    b.token_chain_hash = token_chain_hash(v1.meta.live.ids, v1.meta.live.imgs, live_tokens);
    ChainValue livev;
    if (!value_for(live_tokens, livev)) return fail(error, StoreError::invalid, "missing v1 live chain value");
    b.kv_chain_id = livev.kv_chain;
    b.full_page_chain_hash = livev.full_chain;
    b.last_used = now_seconds();
    b.flags = kDefaultBranch;
    std::set<std::pair<uint64_t, uint64_t>> seen_states;
    auto add_checkpoint = [&](const ConversationCheckpoint& c, uint32_t flags) -> bool {
        const uint64_t tokens = c.ids.size();
        ChainValue cv;
        if (!value_for(tokens, cv)) return fail(error, StoreError::invalid, "missing v1 checkpoint chain value");
        CkptRec cr;
        cr.tokens = tokens;
        cr.token_chain_hash = token_chain_hash(c.ids, c.imgs, tokens);
        cr.full_page_chain_hash = cv.full_chain;
        cr.kv_chain_id = cv.kv_chain;
        cr.used = c.used;
        cr.flags = flags;
        StateHeader sh;
        if (!write_state(dir, identity, c, cr.token_chain_hash, cr.kv_chain_id, 0, nullptr, sh, error)) return false;
        cr.state_id = sh.id;
        if (seen_states.insert({sh.id.lo, sh.id.hi}).second) {
            StateRec sr;
            sr.id = sh.id; sr.tokens = tokens; sr.token_chain_hash = cr.token_chain_hash;
            sr.kv_chain_id = cr.kv_chain_id; sr.bytes = sh.file_bytes; sr.hash = sh.payload_hash;
            sr.used = c.used; sr.flags = flags;
            m.states.push_back(sr);
        }
        b.checkpoints.push_back(cr);
        return true;
    };
    for (const auto& c : v1.meta.checkpoints) if (!add_checkpoint(c, 0)) return false;
    if (!add_checkpoint(v1.meta.live, kLiveCkpt)) return false;
    b.id = make_branch_id(identity, base.hash, live_tokens, b.token_chain_hash, b.kv_chain_id);
    LogEntry e;
    e.kind = kV1Base;
    e.seq = 1;
    e.token_start = 0;
    e.token_end = live_tokens;
    e.first_page = 0;
    e.page_count = last_page;
    e.full_page_chain_hash = b.full_page_chain_hash;
    e.kv_chain_id = b.kv_chain_id;
    e.segment_bytes = base.bytes;
    e.segment_hash = base.hash;
    e.prev_hash = 0;
    e.commit_id = make_commit_id(b.id, e);
    const auto ebytes = serialize_entry(e);
    e.entry_hash = [&] { uint64_t h = 0; std::memcpy(&h, ebytes.data() + 160, 8); return h; }();
    m.branches.push_back(b);
    m.meta_bytes = kLogEntry;
    m.segment_count = 0;
    m.page_count = 0;
    for (size_t i = 0; i < base.layers.size(); ++i)
        for (uint32_t p = 0; p < (base.layers[i].indexed ? 5u : 4u); ++p)
            m.page_count += base.parts[i][p].page_count;
    BranchRec log_branch = b;
    if (!write_log_new(dir, log_branch, {e}, nullptr, error)) return false;
    if (ctx && !ctx->begin(error, status)) return false;
    bool published = false;
    if (!commit_manifest(dir, m, nullptr, published, status, error)) return false;
    if (ctx) ctx->end();
    out = {};
    out.exists = true;
    out.manifest = m;
    out.entries = {e};
    out.layers = base.layers;
    out.base_v1 = v1;
    out.have_base_v1 = true;
    out.head_ids = v1.meta.live.ids;
    out.head_imgs = v1.meta.live.imgs;
    HeadSlot ah, ph;
    int ai = -1;
    if (read_head(dir, ah, ph, ai, error)) {
        out.active = ah;
        out.active_index = ai;
        out.previous = ph;
        out.have_previous = ph.valid;
    } else {
        error.clear();
    }
    return true;
}

// ---- base creation ----------------------------------------------------------------------------------------
bool finalize_entry(LogEntry& e) {
    const auto b = serialize_entry(e);
    std::memcpy(&e.entry_hash, b.data() + 160, 8);
    return true;
}
struct WriterIntent {
    uint64_t txn_id = 0;
    StoreId store_id;
    uint64_t base_generation = 0;
    uint64_t base_manifest_generation = 0;
    uint64_t base_head_commit = 0;
    StoreId branch;
    uint64_t target = 0;
    uint64_t plan_hash = 0;
    uint64_t created = 0;
};
bool write_intent_file(const std::string& dir, const WriterIntent& in, const std::function<int(const char*)>& fault,
                       std::string& error) {
    Writer w;
    w.raw("STRINT01", 8); w.u32(1); w.u32(0);
    w.u64(in.txn_id); w.u64(in.store_id.lo); w.u64(in.store_id.hi);
    w.u64(in.base_generation); w.u64(in.base_manifest_generation); w.u64(in.base_head_commit);
    w.u64(in.branch.lo); w.u64(in.branch.hi); w.u64(in.target); w.u64(in.plan_hash); w.u64(in.created);
    const uint64_t h = session_hash64(w.b.data(), w.b.size(), kSeedManifest ^ 0x494e5445ull);
    w.u64(h);
    Temp t;
    if (!temp_create(dir, "intent", t, error)) return false;
    if (fault) { const int e = fault("intent_write"); if (e) return fail_errno(error, "injected intent_write", e); }
    if (!write_at(t.fd, 0, w.b.data(), w.b.size(), error)) return false;
    if (::fsync(t.fd) != 0) return fail_errno(error, "fsync intent", errno);
    t.close();
    const std::string final = dir + "/intent";
    if (::rename(t.path.c_str(), final.c_str()) != 0) return fail_errno(error, "rename intent", errno);
    t.path.clear();
    return fsync_dir(dir, nullptr, error);
}

bool create_base(const std::string& dir, const StoreIdentity& identity, const SavedConversation& meta,
                 const std::vector<SessionKvSource>& sources, const AppendInput& in, const AppendOptions& options,
                 AppendResult& out, std::string& error, StoreStatus* status, AppendContext* ctx) {
    const uint64_t tokens = meta.live.ids.size();
    if (!tokens) return fail(error, StoreError::invalid, "cannot write an empty base");
    std::vector<LayerInfo> layers;
    if (!layers_from_sources(sources, tokens, layers, error)) return false;
    if (!validate_sources(layers, sources, tokens, error)) return false;
    const uint64_t page = (uint64_t) layers[0].page_size;
    const uint64_t last_page = div_up(tokens, page);
    if (options.capacity_bytes) {
        uint64_t need = 0;
        for (const auto& s : sources)
            for (size_t p = 0; p < 5; ++p) need += s.sizes[p];
        if (in.include_state) {
            for (const auto& v : {meta.live.gdn.size(), meta.live.ple.size(), meta.live.tails.size(),
                                  meta.live.dead.size(), meta.live.block_pos.size()}) need += v;
        }
        need += 16u << 20;
        const uint64_t used = physical_store_bytes(dir);
        if (need > options.capacity_bytes || used > options.capacity_bytes - need)
            return fail(error, StoreError::storage, "base would exceed the store capacity");
    }
    const uint64_t max_pages = options.max_segment_pages ? options.max_segment_pages : 1024;
    const uint64_t base_token_chain = token_chain_hash(meta.live.ids, meta.live.imgs, tokens);
    const StoreId base_branch = make_branch_id(identity, 0, tokens, base_token_chain, 0);
    std::vector<EntryData> data;
    std::vector<LogEntry> entries;
    uint64_t prev_hash = 0, full_chain = 0, prev_full_pages = 0;
    uint64_t seq = 0, kv_bytes = 0, pages_written = 0, chunk_start = 0;
    while (chunk_start < last_page) {
        const uint64_t chunk_end = std::min(last_page, chunk_start + max_pages);
        const uint64_t token_end = chunk_end == last_page ? tokens : chunk_end * page;
        std::vector<uint64_t> first_pages(layers.size(), chunk_start);
        SegmentMeta sm;
        if (!write_segment(dir, identity, layers, first_pages, chunk_end, token_end, meta.live.ids,
                           meta.live.imgs, sources, 0, full_chain, prev_full_pages, options.fault, sm, error))
            return false;
        LogEntry e;
        e.kind = seq == 0 ? kBase : kAppend;
        e.seq = ++seq;
        e.token_start = chunk_start * page;
        e.token_end = token_end;
        e.first_page = sm.first_page;
        e.page_count = sm.page_count;
        e.full_page_chain_hash = sm.full_page_chain_hash;
        e.kv_chain_id = sm.kv_chain_id;
        e.segment = sm.id;
        e.segment_bytes = sm.file_bytes;
        e.segment_hash = sm.payload_hash;
        e.prev_hash = prev_hash;
        e.commit_id = make_commit_id(base_branch, e);
        finalize_entry(e);
        prev_hash = e.entry_hash;
        entries.push_back(e);
        for (const auto& lp : sm.parts) for (const auto& x : lp) pages_written += x.page_count;
        EntryData d; d.e = e; d.meta = std::move(sm); d.has_meta = true;
        data.push_back(std::move(d));
        full_chain = e.full_page_chain_hash;
        prev_full_pages = token_end / page;
        kv_bytes += sm.payload_bytes;
        chunk_start = chunk_end;
    }
    // checkpoint table: S1 writes the exact head state and one turn-boundary state; older refs are demoted.
    std::vector<PageVersion> versions;
    if (!build_versions(Loaded{}, data, versions, error)) return false;
    const PageLookup lookup(versions);   // every checkpoint below is looked up against the same page versions
    auto chain_for = [&](uint64_t t, uint64_t& full, uint64_t& kv) -> bool {
        if (const LogEntry* e = find_entry_end(entries, t)) { full = e->full_page_chain_hash; kv = e->kv_chain_id; return true; }
        return false;
    };
    BranchRec b;
    b.id = base_branch;
    b.log_bytes = entries.size() * kLogEntry;
    b.head_seq = entries.size();
    b.token_end = tokens;
    b.token_chain_hash = token_chain_hash(meta.live.ids, meta.live.imgs, tokens);
    b.kv_chain_id = entries.back().kv_chain_id;
    b.full_page_chain_hash = entries.back().full_page_chain_hash;
    b.last_used = now_seconds();
    b.flags = kDefaultBranch;
    Manifest m;
    m.cache_abi = identity.cache_abi;
    m.model = identity.files.model; m.config = identity.files.config;
    m.geometry_digest = identity.geometry_digest;
    m.identity_digest = store_identity_digest(identity);
    m.loop_key = identity.loop_key; m.cvec = identity.cvec;
    m.geometry = meta.geometry; m.layer_lo = meta.layer_lo; m.layer_hi = meta.layer_hi;
    m.store_id = make_store_id();
    m.branches.clear();
    m.default_branch = 0;
    const StatePolicy policy = !in.include_state ? StatePolicy::kv_only : in.state_policy;
    const uint64_t prefix_kv = prefix_kv_bytes(layers, tokens);
    const bool write_head_state = head_state_worth(policy, state_file_bytes(meta.live), prefix_kv);
    std::vector<StateRec> state_table;
    uint64_t state_bytes_written = 0;
    auto add_state = [&](const ConversationCheckpoint& c, uint64_t token_chain, uint64_t kv_chain,
                         uint64_t commit, uint32_t flags, StateRec& rec) -> bool {
        StateHeader sh;
        if (!write_state(dir, identity, c, token_chain, kv_chain, commit, options.fault, sh, error)) return false;
        rec.id = sh.id; rec.tokens = c.ids.size(); rec.token_chain_hash = token_chain; rec.kv_chain_id = kv_chain;
        rec.bytes = sh.file_bytes; rec.hash = sh.payload_hash; rec.used = c.used; rec.flags = flags;
        for (const auto& x : state_table) if (x.id == rec.id) return true;
        state_table.push_back(rec);
        state_bytes_written += rec.bytes;
        return true;
    };
    // S1 keeps one non-head state: the deepest checkpoint below the live head.  The engine's deepest non-live
    // checkpoint is the turn boundary (the last <|im_start|> of its prompt); an OpenAI-style next request that sends
    // the earlier reply back without its reasoning diverges right after that boundary, so this is its reuse point.
    // Keeping every checkpoint would cost one ~66 MB state each; older ones stay demoted.
    const ConversationCheckpoint* boundary = nullptr;
    for (const auto& c : meta.checkpoints) {
        const uint64_t t = c.ids.size();
        if (t == 0 || t >= tokens || c.gdn.empty()) continue;
        if (boundary == nullptr || t > boundary->ids.size()) boundary = &c;
    }
    for (const auto& c : meta.checkpoints) {
        CkptRec cr;
        cr.tokens = c.ids.size();
        cr.token_chain_hash = token_chain_hash(c.ids, c.imgs, cr.tokens);
        uint64_t full = 0, kv = 0;
        if (!chain_for(cr.tokens, full, kv) &&
            !full_chain_from_versions(versions, layers, cr.tokens, full, error, &lookup)) {
            error.clear();
            full = 0; kv = 0;
        } else if (!kv) {
            const uint64_t bh = boundary_hash_from_versions(dir, versions, layers, cr.tokens, nullptr, error, &lookup);
            if (bh == UINT64_MAX) { error.clear(); kv = 0; }
            else kv = make_kv_chain_id(full, cr.tokens, bh);
        }
        cr.full_page_chain_hash = full;
        cr.kv_chain_id = kv;
        cr.used = c.used;
        cr.flags = kDemotedCkpt;
        cr.state_id = {};
        if (pin_requested(in, cr.tokens) && kv != 0) {
            StateRec rec;
            if (!add_state(c, cr.token_chain_hash, cr.kv_chain_id, entries.back().commit_id, kPinnedCkpt, rec)) {
                if (policy == StatePolicy::exact || options.exact) return false;
                error.clear();
            } else {
                cr.state_id = rec.id;
                cr.flags = kPinnedCkpt;
            }
        }
        if (&c == boundary && policy != StatePolicy::kv_only && kv != 0) {
            StateRec rec;
            if (!add_state(c, cr.token_chain_hash, cr.kv_chain_id, entries.back().commit_id, kBoundaryCkpt, rec)) {
                if (options.exact) return false;
                error.clear();
            } else {
                cr.state_id = rec.id;
                cr.flags |= kBoundaryCkpt;
                if (pin_requested(in, cr.tokens)) cr.flags |= kPinnedCkpt;
            }
        }
        b.checkpoints.push_back(cr);
    }
    // Live head state policy.  exact never demotes; balanced/kv_only record an explicit anchor.
    CkptRec live;
    live.tokens = tokens;
    live.token_chain_hash = b.token_chain_hash;
    live.kv_chain_id = b.kv_chain_id;
    live.full_page_chain_hash = b.full_page_chain_hash;
    live.used = meta.live.used;
    live.flags = kLiveCkpt;
    const char* state_reason = policy == StatePolicy::exact ? "exact" : (policy == StatePolicy::kv_only ? "kv_only" : "balanced");
    bool head_demoted = false;
    if (write_head_state) {
        StateRec rec;
        if (!add_state(meta.live, live.token_chain_hash, live.kv_chain_id, entries.back().commit_id, kLiveCkpt, rec)) {
            if (policy == StatePolicy::exact || options.exact) return false;
            error.clear();
            head_demoted = true;
        } else {
            live.state_id = rec.id;
        }
    } else {
        head_demoted = true;
    }
    if (head_demoted) {
        live.flags |= kDemotedCkpt;
        live.state_id = {};
        b.head_flags |= kHeadDemoted;
        const CkptRec* anchor = nullptr;
        for (const auto& c : b.checkpoints)
            if (c.tokens < tokens && !c.state_id.zero() && (!anchor || c.tokens > anchor->tokens)) anchor = &c;
        if (anchor) { b.anchor_tokens = anchor->tokens; b.anchor_state_id = anchor->state_id; }
        state_reason = policy == StatePolicy::kv_only ? "kv_only" : (write_head_state ? "balanced_write_failed" : "balanced_not_worth");
    }
    b.checkpoints.push_back(live);
    m.branches.push_back(b);
    m.states = std::move(state_table);
    m.kv_bytes = kv_bytes;
    m.segment_count = entries.size();
    m.page_count = pages_written;
    m.meta_bytes = b.log_bytes;
    if (!write_log_new(dir, b, entries, options.fault, error)) return false;
    if (!capacity_delta_ok(dir, options.capacity_bytes, 0, error)) return false;
    if (options.fault) { const int e = options.fault("payload_done"); if (e) return fail_errno(error, "injected payload_done", e, status); }
    if (ctx && !ctx->begin(error, status)) return false;
    bool published = false;
    if (!commit_manifest(dir, m, options.fault, published, status, error)) return false;
    if (ctx) ctx->end();
    out.kind = AppendKind::base;
    out.published = true;
    out.store_id = m.store_id;
    out.branch = b.id;
    out.token_start = 0;
    out.token_end = tokens;
    out.main_first_page = 0;
    out.draft_first_page = 0;
    out.last_page = last_page;
    out.pages_written = pages_written;
    out.kv_bytes = kv_bytes;
    out.state_bytes = state_bytes_written;
    out.metadata_bytes = b.log_bytes;
    out.segment_count = entries.size();
    out.kv_chain_id = b.kv_chain_id;
    out.commit_id = entries.back().commit_id;
    out.head_tokens = tokens;
    out.head_demoted = head_demoted;
    out.anchor_tokens = b.anchor_tokens;
    out.anchor_state_id = b.anchor_state_id;
    out.state_policy = policy;
    out.state_reason = state_reason;
    out.branch_count = (uint32_t) m.branches.size();
    return true;
}
// ---- page/proof helpers -----------------------------------------------------------------------------------
bool page_prefix_equal(const uint8_t* a, const uint8_t* b, const LayerInfo& l, uint32_t part, uint64_t rem) {
    if (!rem) return std::memcmp(a, b, (size_t) l.page_bytes[part]) == 0;
    if (!l.heads) return false;
    const uint64_t per_head_page = l.page_bytes[part] / (uint64_t) l.heads;
    const uint64_t per_head_cell = l.bytes_per_cell[part] / (uint64_t) l.heads;
    if (per_head_page * (uint64_t) l.heads != l.page_bytes[part] ||
        per_head_cell * (uint64_t) l.heads != l.bytes_per_cell[part])
        return false;
    for (int64_t h = 0; h < l.heads; ++h)
        if (std::memcmp(a + (uint64_t) h * per_head_page, b + (uint64_t) h * per_head_page,
                        (size_t) (rem * per_head_cell)) != 0)
            return false;
    return true;
}
struct FdCache {
    std::map<std::string, int> fds;
    ~FdCache() { for (auto& [_, fd] : fds) if (fd >= 0) ::close(fd); }
    int get(const std::string& dir, const std::string& file, std::string& error) {
        auto it = fds.find(file);
        if (it != fds.end()) return it->second;
        const int fd = ::open((dir + "/" + file).c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) { fail_errno(error, "open prefix source", errno); return -1; }
        fds.emplace(file, fd);
        return fd;
    }
};

bool verify_prefix_pages(const std::string& dir, const Loaded& s, const std::vector<EntryData>& data,
                         const std::vector<SessionKvSource>& sources, uint64_t tokens, const AppendOptions& options,
                         uint64_t& bytes_checked, std::string& error) {
    std::vector<PageVersion> versions;
    if (!build_versions(s, data, versions, error)) return false;
    const uint64_t page = (uint64_t) s.layers[0].page_size;
    const uint64_t pages = div_up(tokens, page);
    const uint64_t rem = tokens % page;
    const uint64_t full_rows = tokens / page;  // the unaligned boundary row is dead/spare: never exact-compared
    // Winning version lookup once: per-page scans over every segment are unacceptable at 512K/1M.
    std::unordered_map<uint64_t, const PageVersion*> winner;
    winner.reserve((size_t) std::min<uint64_t>(versions.size(), pages * 32 + 1024));
    {
        size_t n = 0;
        for (const auto& v : versions) {
            if ((n++ & 0xffffu) == 0) progress_beat();   // every 64K page versions
            const uint64_t key = ((uint64_t) v.layer << 56) | ((uint64_t) v.part << 48) | v.page;
            auto it = winner.find(key);
            if (it == winner.end() || v.order >= it->second->order) winner[key] = &v;
        }
    }
    uint64_t total = 0;
    for (size_t i = 0; i < s.layers.size(); ++i) {
        const auto& l = s.layers[i];
        for (uint32_t p = 0; p < 4; ++p) total += pages * l.page_bytes[p];
        if (l.indexed) total += full_rows * l.row_bytes;
    }
    bytes_checked = 0;
    if (options.phase) options.phase("exact-prefix", total);
    FdCache fds;
    constexpr uint64_t kChunk = 4u << 20;
    uint64_t done = 0;
    auto report = [&](uint64_t n) {
        done += n;
        bytes_checked += n;
        progress_beat();   // one 4 MiB exact-prefix chunk
        if (options.progress) options.progress(done, total);
    };
    for (size_t i = 0; i < s.layers.size(); ++i) {
        const auto& l = s.layers[i];
        for (uint32_t p = 0; p < 4; ++p) {
            const uint64_t pb = l.page_bytes[p];
            if (!pb) continue;
            const uint64_t per_chunk = std::max<uint64_t>(1, kChunk / pb);
            std::vector<uint8_t> src, stored((size_t) pb);
            for (uint64_t pg = 0; pg < pages;) {
                const uint64_t n = std::min(per_chunk, pages - pg);
                src.resize((size_t) (n * pb));
                if (!sources[i].read || !sources[i].read(p, pg * pb, src.data(), src.size()))
                    return fail(error, StoreError::io, "prefix source read failed");
                for (uint64_t j = 0; j < n; ++j) {
                    const uint64_t cur = pg + j;
                    const uint64_t key = ((uint64_t) i << 56) | ((uint64_t) p << 48) | cur;
                    auto it = winner.find(key);
                    if (it == winner.end()) return fail(error, StoreError::invalid, "prefix coverage gap");
                    const PageVersion* v = it->second;
                    if ((uint64_t) v->bytes != pb) return fail(error, StoreError::invalid, "prefix page size mismatch");
                    const int fd = fds.get(dir, v->file, error);
                    if (fd < 0) return false;
                    if (!read_at(fd, v->file_offset, stored.data(), stored.size(), error)) return false;
                    const uint8_t* sp = src.data() + j * pb;
                    const bool eq = (cur == pages - 1 && rem)
                        ? page_prefix_equal(stored.data(), sp, l, p, rem)
                        : std::memcmp(stored.data(), sp, stored.size()) == 0;
                    if (!eq) return fail(error, StoreError::invalid, "prefix_bytes_differ");
                }
                report(n * pb);
                pg += n;
            }
        }
        if (l.indexed && l.row_bytes && full_rows) {
            const uint64_t rb = l.row_bytes;
            const uint64_t per_chunk = std::max<uint64_t>(1, kChunk / rb);
            std::vector<uint8_t> src, stored((size_t) rb);
            for (uint64_t row = 0; row < full_rows;) {
                const uint64_t n = std::min(per_chunk, full_rows - row);
                src.resize((size_t) (n * rb));
                if (!sources[i].read || !sources[i].read(4, row * rb, src.data(), src.size()))
                    return fail(error, StoreError::io, "prefix pooled source read failed");
                for (uint64_t j = 0; j < n; ++j) {
                    const uint64_t cur = row + j;
                    const uint64_t key = ((uint64_t) i << 56) | ((uint64_t) 4 << 48) | cur;
                    auto it = winner.find(key);
                    if (it == winner.end()) return fail(error, StoreError::invalid, "prefix pooled coverage gap");
                    const PageVersion* v = it->second;
                    if ((uint64_t) v->bytes != rb) return fail(error, StoreError::invalid, "prefix pooled size mismatch");
                    const int fd = fds.get(dir, v->file, error);
                    if (fd < 0) return false;
                    if (!read_at(fd, v->file_offset, stored.data(), stored.size(), error)) return false;
                    if (std::memcmp(stored.data(), src.data() + j * rb, stored.size()) != 0)
                        return fail(error, StoreError::invalid, "prefix_bytes_differ");
                }
                report(n * rb);
                row += n;
            }
        }
    }
    return true;
}

bool chain_for_target(const std::string& dir, const std::vector<PageVersion>& versions,
                      const std::vector<LayerInfo>& layers, const std::vector<LogEntry>& entries,
                      uint64_t target, uint64_t& full, uint64_t& kv, std::string& error,
                      const PageLookup* lookup = nullptr) {
    if (const LogEntry* e = find_entry_end(entries, target)) {
        full = e->full_page_chain_hash;
        kv = e->kv_chain_id;
        return true;
    }
    if (target == 0) { full = 0; kv = make_kv_chain_id(0, 0, 0); return true; }
    if (!full_chain_from_versions(versions, layers, target, full, error, lookup)) return false;
    const uint64_t bh = boundary_hash_from_versions(dir, versions, layers, target, nullptr, error, lookup);
    if (bh == UINT64_MAX) return false;
    kv = make_kv_chain_id(full, target, bh);
    return true;
}

// ---- branch creation (divergence, rewind, S1-log upgrade) -------------------------------------------------
bool append_branch(const std::string& dir, const StoreIdentity& identity, Loaded& s, const AppendInput& in,
                   const AppendOptions& options, uint64_t D, bool rewind, bool upgrade, AppendResult& out,
                   std::string& error, StoreStatus* status, AppendContext* ctx) {
    if (!in.meta || !in.kv) return fail(error, StoreError::invalid, "AppendInput meta/kv is null");
    const SavedConversation& meta = *in.meta;
    const std::vector<SessionKvSource>& sources = *in.kv;
    const uint64_t M = meta.live.ids.size();
    const BranchRec& parent = s.manifest.default_rec();
    const uint64_t N = parent.token_end;
    if (D == 0) return fail(error, StoreError::invalid, "fork at token 0 is a new base, not a branch");
    if (D > std::min(M, N)) return fail(error, StoreError::invalid, "fork_at is beyond the live/store prefix");
    std::vector<EntryData> old_data;
    if (!load_entry_data(dir, s.entries, old_data, nullptr, error)) return false;
    std::vector<int32_t> head_ids;
    std::vector<ConversationImageKey> head_imgs;
    if (!branch_prefix(s, old_data, head_ids, head_imgs, error)) return false;
    if (head_ids.size() != N) return fail(error, StoreError::invalid, "branch head prefix is inconsistent");
    for (uint64_t i = 0; i < D; ++i) {
        if (head_ids[i] != meta.live.ids[i]) return fail(error, StoreError::invalid, "live diverges before fork_at");
    }
    while (!head_imgs.empty() && (uint64_t) head_imgs.back().start >= D) head_imgs.pop_back();
    if (head_imgs != std::vector<ConversationImageKey>(meta.live.imgs.begin(),
                                                      meta.live.imgs.begin() + (ptrdiff_t) head_imgs.size()))
        return fail(error, StoreError::invalid, "live image keys diverge before fork_at");

    // The exact state at D is mandatory.  It may come from the caller's image (a new state) or the store table.
    const ConversationCheckpoint* image_state = nullptr;
    for (const auto& c : meta.checkpoints) {
        if (c.ids.size() == D && !c.gdn.empty()) { image_state = &c; break; }
    }
    const CkptRec* store_state = find_ckpt(parent, D);
    bool store_state_ok = false;
    StateHeader store_sh;
    if (store_state && !store_state->state_id.zero()) {
        std::string se;
        store_state_ok = read_state_header(dir + "/" + state_name(store_state->state_id), store_sh, identity, se);
        if (store_state_ok && (store_sh.token_count != D || store_sh.token_chain_hash != store_state->token_chain_hash ||
                               store_sh.kv_chain_id != store_state->kv_chain_id))
            store_state_ok = false;
        error.clear();
    }
    if (!upgrade && image_state == nullptr && !store_state_ok)
        return fail(error, StoreError::invalid, "fork_state_missing at token " + std::to_string(D));
    if (!upgrade && !in.exact_state_at_fork.zero()) {
        if (!store_state_ok || !(store_state->state_id == in.exact_state_at_fork))
            return fail(error, StoreError::invalid, "exact_state_at_fork is not in the store table");
    }

    // Copy the parent's resolved K/V entries that cover [0, ceil(D/4)).  An entry crossing D is copied whole; the
    // child head/prefix truncates it at D.  A parent TRUNC view is skipped (its preceding entries are resolved).
    const uint64_t page = (uint64_t) s.layers[0].page_size;
    const uint64_t pages_d = div_up(D, page);
    std::vector<LogEntry> copied;
    std::vector<EntryData> copied_data;
    for (const auto& d : old_data) {
        const auto& e = d.e;
        if (!(e.kind == kBase || e.kind == kV1Base || e.kind == kAppend)) continue;
        if (e.first_page >= pages_d) continue;
        copied.push_back(e);
        copied_data.push_back(d);
    }
    if (copied.empty()) return fail(error, StoreError::invalid, "fork has no parent K/V entries");
    std::vector<PageVersion> versions;
    if (!build_versions(s, copied_data, versions, error)) return false;
    uint64_t full = 0, kv = 0;
    if (!chain_for_target(dir, versions, s.layers, copied, D, full, kv, error))
        return fail(error, StoreError::invalid, "fork K/V chain is unavailable");
    const uint64_t tchain_d = token_chain_hash(meta.live.ids, meta.live.imgs, D);
    if (image_state && token_chain_hash(image_state->ids, image_state->imgs, D) != tchain_d)
        return fail(error, StoreError::invalid, "image state token chain differs at the fork");
    if (store_state_ok && store_state->token_chain_hash != tchain_d)
        return fail(error, StoreError::invalid, "store state token chain differs at the fork");
    if (store_state_ok && store_state->kv_chain_id != kv)
        return fail(error, StoreError::invalid, "store state kv_chain_id differs at the fork");

    // Prefix proof: explicit page verification, or a provenance chain point at D (or an explicit fork_kv_chain_id).
    // A v1-log upgrade is a store-owned metadata rewrite with no new prefix, so it needs no external provenance.
    bool proven = upgrade;
    if (!proven && in.exact_prefix_check) {
        if (!verify_prefix_pages(dir, s, old_data, sources, D, options, out.prefix_bytes_checked, error)) return false;
        proven = true;
    } else if (in.provenance.store_id == s.manifest.store_id && in.provenance.first_dirty >= D) {
        bool chain_point = false;
        for (const auto& p : in.provenance.chain)
            if (p.tokens == D && p.kv_chain_id == kv && p.token_chain_hash == tchain_d) { chain_point = true; break; }
        if (chain_point || in.fork_kv_chain_id == kv) proven = true;
    } else if (D == N && in.base_image_id == s.entries.back().commit_id && in.kv_chain_id == parent.kv_chain_id &&
               in.unchanged_tokens >= N) {
        // S1 explicit-SAVE reuse proof at the head (one-time v1-log -> v2-log upgrade).
        proven = true;
    }
    if (!proven) return fail(error, StoreError::invalid, "prefix_unverified at the fork");

    StoreId child = make_branch_id(identity, s.manifest.base.hash, D, tchain_d, kv);
    for (uint64_t n = 0; n < 1024; ++n) {
        bool clash = s.manifest.find_branch(child) != nullptr;
        if (!clash) clash = path_exists(dir + "/" + branch_log_name(child));
        if (!clash) break;
        Writer w;
        w.u64(child.lo); w.u64(child.hi); w.u64(n + 1); w.u64(D); w.u64(tchain_d); w.u64(kv);
        child = make_id(kSeedEntry ^ 0x554e49515545ull, w);
    }
    if (s.manifest.find_branch(child) || path_exists(dir + "/" + branch_log_name(child)))
        return fail(error, StoreError::invalid, "could not allocate a unique child branch id");
    std::vector<LogEntry> entries;
    uint64_t prev_hash = 0, seq = 0;
    uint64_t subseq = 0;
    for (auto e : copied) {
        e.seq = ++seq;
        e.prev_hash = prev_hash;
        e.parent_branch = {};
        e.fork_tokens = 0;
        e.povr_id = {};
        e.flags = 0;
        e.entry_bytes = (uint32_t) kLogEntry;
        e.commit_id = make_commit_id(child, e);
        finalize_entry(e);
        prev_hash = e.entry_hash;
        entries.push_back(e);
        ++subseq;
    }
    // Optional POVR for a metadata-only fork at an unaligned boundary.  The exact state's dead rows are the authority.
    PovrInfo povr;
    bool povr_written = false;
    if (!upgrade && M == D && D % page != 0) {
        ConversationCheckpoint state;
        if (image_state) {
            state = *image_state;
        } else if (!load_state_checkpoint(dir, identity, *store_state, state, error)) {
            return false;
        }
        if (!write_povr(dir, identity, state, D, s.layers, options.fault, povr, error)) return false;
        povr_written = true;
    }
    if (!upgrade) {
        LogEntry trunc;
        trunc.kind = kTrunc;
        trunc.seq = ++seq;
        trunc.token_start = 0;
        trunc.token_end = D;
        trunc.first_page = 0;
        trunc.page_count = pages_d;
        trunc.full_page_chain_hash = full;
        trunc.kv_chain_id = kv;
        trunc.parent_branch = parent.id;
        trunc.fork_tokens = D;
        trunc.povr_id = povr_written ? povr.id : StoreId{};
        trunc.prev_hash = prev_hash;
        trunc.commit_id = make_commit_id(child, trunc);
        finalize_entry(trunc);
        prev_hash = trunc.entry_hash;
        entries.push_back(trunc);
    }

    // New K/V for (D, M].  Re-emit the boundary page from the source image so the child does not rely on the parent
    // boundary row (a POVR is therefore only needed for a metadata-only rewind).
    std::vector<LayerInfo> layers;
    uint64_t kv_bytes = 0, pages_written = 0, segment_count = 0;
    uint64_t last_page = pages_d;
    std::vector<LogEntry> new_entries;
    if (!layers_from_sources(sources, M, layers, error)) return false;
    if (layers.size() != s.layers.size()) return fail(error, StoreError::invalid, "K/V layer count changed");
    for (size_t i = 0; i < layers.size(); ++i) {
        if (!(layers[i].format == s.layers[i].format && layers[i].indexed == s.layers[i].indexed &&
              layers[i].heads == s.layers[i].heads && layers[i].head_dim == s.layers[i].head_dim &&
              layers[i].page_size == s.layers[i].page_size && layers[i].idx_dim == s.layers[i].idx_dim &&
              layers[i].row_bytes == s.layers[i].row_bytes))
            return fail(error, StoreError::invalid, "K/V layer geometry changed");
    }
    for (int p = 0; p < 4; ++p)
        if (layers[0].bytes_per_cell[p] != s.layers[0].bytes_per_cell[p])
            return fail(error, StoreError::invalid, "K/V part geometry changed");
    if (!validate_sources(layers, sources, M, error)) return false;
    last_page = div_up(M, page);
    const uint64_t first_seg_page = D / page;
    {
        uint64_t need = 64u << 10;
        for (size_t i = 0; i < layers.size(); ++i)
            for (uint32_t p = 0; p < (layers[i].indexed ? 5u : 4u); ++p)
                need += (last_page - first_seg_page) * (p < 4 ? layers[i].page_bytes[p] : layers[i].row_bytes);
        need += entries.size() * kLogEntry;            // copied parent branch-log bytes
        need += kLogEntry + 256 + (povr_written ? povr.rows.size() : 0);
        need += 2 * state_file_bytes(meta.live);
        if (!capacity_delta_ok(dir, options.capacity_bytes, need, error)) return false;
    }
    uint64_t prev_full_pages = D / page;
    uint64_t full_chain = full;
    uint64_t chunk_start = first_seg_page;
    while (M > D && chunk_start < last_page) {
        const uint64_t chunk_end = std::min(last_page, chunk_start + (options.max_segment_pages ? options.max_segment_pages : 1024));
        const uint64_t token_end = chunk_end == last_page ? M : chunk_end * page;
        std::vector<uint64_t> first_pages(layers.size());
        for (size_t i = 0; i < layers.size(); ++i)
            first_pages[i] = (chunk_start == first_seg_page) ? first_seg_page : chunk_start;
        SegmentMeta sm;
        if (!write_segment(dir, identity, layers, first_pages, chunk_end, token_end, meta.live.ids, meta.live.imgs,
                           sources, kv, full_chain, prev_full_pages, options.fault, sm, error))
            return false;
        LogEntry e;
        e.kind = kAppend;
        e.seq = ++seq;
        e.token_start = sm.token_start;
        e.token_end = token_end;
        e.first_page = sm.first_page;
        e.page_count = sm.page_count;
        e.full_page_chain_hash = sm.full_page_chain_hash;
        e.kv_chain_id = sm.kv_chain_id;
        e.segment = sm.id;
        e.segment_bytes = sm.file_bytes;
        e.segment_hash = sm.payload_hash;
        e.prev_hash = prev_hash;
        e.commit_id = make_commit_id(child, e);
        finalize_entry(e);
        prev_hash = e.entry_hash;
        entries.push_back(e);
        new_entries.push_back(e);
        for (const auto& lp : sm.parts) for (const auto& x : lp) pages_written += x.page_count;
        full_chain = e.full_page_chain_hash;
        prev_full_pages = token_end / page;
        kv_bytes += sm.payload_bytes;
        ++segment_count;
        chunk_start = chunk_end;
    }

    // Checkpoint table: inherit parent refs <= D, ensure the exact D state, then the new head.
    std::vector<CkptRec> ckpts;
    std::vector<StateRec> state_table = s.manifest.states;
    uint64_t state_bytes_written = 0;
    auto add_state = [&](const ConversationCheckpoint& c, uint64_t tchain, uint64_t kvc, uint64_t origin,
                         uint32_t flags, StoreId& id) -> bool {
        StateHeader sh;
        if (!write_state(dir, identity, c, tchain, kvc, origin, options.fault, sh, error)) return false;
        id = sh.id;
        for (const auto& x : state_table) if (x.id == id) { return true; }
        StateRec sr;
        sr.id = sh.id; sr.tokens = c.ids.size(); sr.token_chain_hash = tchain; sr.kv_chain_id = kvc;
        sr.bytes = sh.file_bytes; sr.hash = sh.payload_hash; sr.used = c.used; sr.flags = flags;
        state_table.push_back(sr);
        state_bytes_written += sh.file_bytes;
        return true;
    };
    const uint64_t origin_commit = entries.empty() ? 0 : entries.back().commit_id;
    bool d_ckpt_present = false;
    for (const auto& pc : parent.checkpoints) {
        if (pc.tokens > D) continue;
        CkptRec c = pc;
        if (c.tokens == D) {
            d_ckpt_present = true;
            if (image_state) {
                if (!add_state(*image_state, tchain_d, kv, origin_commit, kBoundaryCkpt, c.state_id)) return false;
                c.flags = (c.flags & kPinnedCkpt) | kBoundaryCkpt;
            }
            if (c.state_id.zero() && !upgrade)
                return fail(error, StoreError::invalid, "fork exact state is demoted");
        }
        ckpts.push_back(c);
    }
    if (!d_ckpt_present) {
        CkptRec c;
        c.tokens = D;
        c.token_chain_hash = tchain_d;
        c.full_page_chain_hash = full;
        c.kv_chain_id = kv;
        c.used = now_seconds();
        c.flags = kBoundaryCkpt;
        if (image_state) {
            if (!add_state(*image_state, tchain_d, kv, origin_commit, kBoundaryCkpt, c.state_id)) return false;
        } else if (store_state_ok) {
            c.state_id = store_state->state_id;
            c.used = store_state->used;
        } else if (upgrade) {
            c.flags = kDemotedCkpt;
            c.state_id = {};
        } else {
            return fail(error, StoreError::invalid, "fork exact state is unavailable");
        }
        ckpts.push_back(c);
    }
    CkptRec live;
    live.tokens = M;
    live.token_chain_hash = token_chain_hash(meta.live.ids, meta.live.imgs, M);
    live.kv_chain_id = entries.back().kv_chain_id;
    live.full_page_chain_hash = entries.back().full_page_chain_hash;
    live.used = meta.live.used;
    live.flags = kLiveCkpt;
    const StatePolicy policy = !in.include_state ? StatePolicy::kv_only : in.state_policy;
    const uint64_t prefix_kv = prefix_kv_bytes(layers, M);
    const bool write_head = M == D ? true : head_state_worth(policy, state_file_bytes(meta.live), prefix_kv);
    const char* state_reason = policy == StatePolicy::exact ? "exact" : (policy == StatePolicy::kv_only ? "kv_only" : "balanced");
    bool head_demoted = false;
    if (M == D) {
        // The exact D checkpoint is the live head; never write a second copy of the same state.
        auto it = std::find_if(ckpts.begin(), ckpts.end(), [&](const CkptRec& c) { return c.tokens == D; });
        if (it == ckpts.end())
            return fail(error, StoreError::invalid, "metadata-only branch has no checkpoint at D");
        if (it->state_id.zero() && !upgrade)
            return fail(error, StoreError::invalid, "metadata-only branch has no exact state at D");
        live = *it;
        live.flags |= kLiveCkpt;
        if (live.state_id.zero()) { live.flags |= kDemotedCkpt; head_demoted = true; }
    } else {
        if (write_head) {
            if (!add_state(meta.live, live.token_chain_hash, live.kv_chain_id, entries.back().commit_id, kLiveCkpt,
                           live.state_id))
                return false;
        } else {
            live.flags |= kDemotedCkpt;
            live.state_id = {};
            head_demoted = true;
        }
        ckpts.push_back(live);
    }
    if (head_demoted) state_reason = policy == StatePolicy::kv_only ? "kv_only" : "balanced_not_worth";
    // Keep only states referenced by a checkpoint of any branch.
    std::set<std::pair<uint64_t, uint64_t>> used_states;
    for (auto& c : ckpts) if (!c.state_id.zero()) used_states.insert({c.state_id.lo, c.state_id.hi});
    for (const auto& b : s.manifest.branches)
        for (const auto& c : b.checkpoints) if (!c.state_id.zero()) used_states.insert({c.state_id.lo, c.state_id.hi});
    std::vector<StateRec> pruned;
    for (const auto& sr : state_table)
        if (used_states.count({sr.id.lo, sr.id.hi})) pruned.push_back(sr);
    BranchRec child_rec;
    child_rec.id = child;
    child_rec.parent_branch = parent.id;
    child_rec.fork_tokens = D;
    child_rec.log_bytes = entries.size() * kLogEntry;
    child_rec.head_seq = entries.size();
    child_rec.token_end = M;
    child_rec.token_chain_hash = live.token_chain_hash;
    child_rec.kv_chain_id = entries.back().kv_chain_id;
    child_rec.full_page_chain_hash = entries.back().full_page_chain_hash;
    child_rec.last_used = now_seconds();
    child_rec.flags = kDefaultBranch;
    child_rec.log_entry_bytes = (uint32_t) kLogEntry;
    child_rec.checkpoints = std::move(ckpts);
    if (head_demoted) {
        child_rec.head_flags |= kHeadDemoted;
        const CkptRec* anchor = nullptr;
        for (const auto& c : child_rec.checkpoints)
            if (c.tokens < M && !c.state_id.zero() && (!anchor || c.tokens > anchor->tokens)) anchor = &c;
        if (anchor) { child_rec.anchor_tokens = anchor->tokens; child_rec.anchor_state_id = anchor->state_id; }
    }
    Manifest m = s.manifest;
    if (m.store_id.zero()) m.store_id = make_store_id();
    for (auto& b : m.branches) {
        b.flags &= ~kDefaultBranch;
        if (upgrade && b.id == parent.id) b.flags |= kRetiredBranch;
    }
    m.branches.push_back(child_rec);
    m.default_branch = (uint32_t) m.branches.size() - 1;
    m.states = std::move(pruned);
    m.kv_bytes += kv_bytes;
    m.segment_count += segment_count;
    m.page_count += pages_written;
    m.meta_bytes = 0;
    for (const auto& b : m.branches) m.meta_bytes += b.log_bytes;
    m.meta_bytes += 2 * kHeadSlot + 4096;
    if (!write_log_new(dir, child_rec, entries, options.fault, error)) return false;
    if (!capacity_delta_ok(dir, options.capacity_bytes, 0, error)) return false;
    if (options.fault) { const int e = options.fault("payload_done"); if (e) return fail_errno(error, "injected payload_done", e, status); }
    if (ctx && !ctx->begin(error, status)) return false;
    bool published = false;
    if (!commit_manifest(dir, m, options.fault, published, status, error)) return false;
    if (ctx) ctx->end();
    out = {};
    out.kind = upgrade ? (M == D ? AppendKind::noop : AppendKind::appended)
                       : ((M == D) ? AppendKind::truncated : AppendKind::branched);
    out.published = true;
    out.store_id = m.store_id;
    out.branch = child;
    out.parent_branch = parent.id;
    out.fork_tokens = D;
    out.token_start = D;
    out.token_end = M;
    out.main_first_page = D / page;
    out.draft_first_page = D > 0 ? (D - 1) / page : 0;
    out.last_page = last_page;
    out.pages_written = pages_written;
    out.kv_bytes = kv_bytes;
    out.state_bytes = state_bytes_written;
    out.metadata_bytes = entries.size() * kLogEntry;
    out.segment_count = segment_count;
    out.kv_chain_id = child_rec.kv_chain_id;
    out.commit_id = entries.back().commit_id;
    out.head_tokens = M;
    out.head_demoted = head_demoted;
    out.anchor_tokens = child_rec.anchor_tokens;
    out.anchor_state_id = child_rec.anchor_state_id;
    out.state_policy = policy;
    out.state_reason = state_reason;
    out.povr_id = povr.id;
    out.povr_written = povr_written;
    out.branch_count = (uint32_t) m.branches.size();
    return true;
}

// ---- append to an existing store -------------------------------------------------------------------------
bool append_loaded(const std::string& dir, const StoreIdentity& identity, Loaded& s, const AppendInput& in,
                   const AppendOptions& options, AppendResult& out, std::string& error, StoreStatus* status,
                   AppendContext* ctx) {
    if (!in.meta || !in.kv) return fail(error, StoreError::invalid, "AppendInput meta/kv is null");
    const SavedConversation& meta = *in.meta;
    const std::vector<SessionKvSource>& sources = *in.kv;
    const uint64_t N = s.manifest.default_rec().token_end;
    const uint64_t M = meta.live.ids.size();
    if (in.live_tokens && in.live_tokens != M) return fail(error, StoreError::invalid, "live_tokens does not match meta.live.ids");
    if (!in.store_id.zero() && !(in.store_id == s.manifest.store_id))
        return fail(error, StoreError::invalid, "APPEND_STORE_ID_MISMATCH: live provenance is from another store");
    if (!in.provenance.store_id.zero() && !(in.provenance.store_id == s.manifest.store_id))
        return fail(error, StoreError::invalid, "APPEND_STORE_ID_MISMATCH: provenance is from another store");
    std::vector<EntryData> old_data;
    if (!load_entry_data(dir, s.entries, old_data, nullptr, error)) return false;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    if (!branch_prefix(s, old_data, ids, imgs, error)) return false;
    if (ids.size() != N) return fail(error, StoreError::invalid, "store head token prefix is inconsistent");
    const bool upgrade = s.manifest.default_rec().log_entry_bytes != kLogEntry;
    uint64_t diff = std::min<uint64_t>(M, N);
    for (uint64_t i = 0; i < diff; ++i) {
        if (ids[(size_t) i] != meta.live.ids[(size_t) i]) { diff = i; break; }
    }
    bool imgs_prefix = imgs.size() <= meta.live.imgs.size() &&
                       std::equal(imgs.begin(), imgs.end(), meta.live.imgs.begin());
    if (!imgs_prefix && diff == std::min<uint64_t>(M, N)) {
        // The first image-key difference is the divergence point; use the image start when it is before diff.
        uint64_t d = diff;
        for (size_t i = 0; i < imgs.size() && i < meta.live.imgs.size(); ++i) {
            if (!(imgs[i] == meta.live.imgs[i])) { d = std::min<uint64_t>(d, (uint64_t) std::max<int64_t>(0, imgs[i].start)); break; }
        }
        diff = std::min(d, std::min<uint64_t>(M, N));
    }
    if (upgrade) {
        // v1 128 B log -> v2 192 B log: store-owned metadata rewrite, no payload byte changed.
        if (M < N) return fail(error, StoreError::invalid, "cannot rewind while upgrading a v1 log");
        if (diff < N || !imgs_prefix) return fail(error, StoreError::invalid, "live diverges before the v1 head");
        return append_branch(dir, identity, s, in, options, N, false, true, out, error, status, ctx);
    }
    if (in.provenance.proves_prefix() && in.provenance.head_tokens < N) {
        // Restored at T < N: the live K/V ends at T, so a park must branch at T, not append to the N head.
        if (!in.allow_branch)
            return fail(error, StoreError::invalid,
                        "branch at the restored checkpoint requires explicit allow_branch");
        const uint64_t D = in.provenance.head_tokens;
        if (D == 0 || D > std::min<uint64_t>(M, N))
            return fail(error, StoreError::invalid, "restored checkpoint is beyond the live prefix");
        return append_branch(dir, identity, s, in, options, D, M <= D, false, out, error, status, ctx);
    }
    if (M == N && diff == N && imgs_prefix && !upgrade) {
        // no-op only when the live prefix is exactly the head
        if (!in.exact_prefix_check) {
            const bool proven = in.provenance.store_id == s.manifest.store_id && in.provenance.proves_prefix() &&
                                in.provenance.head_tokens == N &&
                                in.provenance.head_kv_chain_id == s.manifest.default_rec().kv_chain_id &&
                                in.provenance.first_dirty >= N;
            if (!proven && (in.base_image_id != s.entries.back().commit_id ||
                            in.kv_chain_id != s.manifest.default_rec().kv_chain_id))
                return fail(error, StoreError::invalid, "prefix_unverified: base_image_id/kv_chain_id mismatch");
        } else if (!verify_prefix_pages(dir, s, old_data, sources, N, options, out.prefix_bytes_checked, error)) {
            return false;
        }
        out.kind = AppendKind::noop;
        out.store_id = s.manifest.store_id;
        out.branch = s.manifest.default_rec().id;
        out.token_start = out.token_end = N;
        out.head_tokens = N;
        out.kv_chain_id = s.manifest.default_rec().kv_chain_id;
        out.commit_id = s.entries.back().commit_id;
        out.head_demoted = (s.manifest.default_rec().head_flags & kHeadDemoted) != 0;
        out.anchor_tokens = s.manifest.default_rec().anchor_tokens;
        out.anchor_state_id = s.manifest.default_rec().anchor_state_id;
        out.branch_count = (uint32_t) s.manifest.branches.size();
        return true;
    }
    if (M < N && diff == M && imgs_prefix && !upgrade && !in.allow_branch) {
        // The store already holds a longer version of this conversation.  Keep it; this is not an error.
        out.kind = AppendKind::richer;
        out.store_id = s.manifest.store_id;
        out.branch = s.manifest.default_rec().id;
        out.token_start = out.token_end = N;
        out.head_tokens = N;
        out.kv_chain_id = s.manifest.default_rec().kv_chain_id;
        out.commit_id = s.entries.back().commit_id;
        out.head_demoted = (s.manifest.default_rec().head_flags & kHeadDemoted) != 0;
        out.anchor_tokens = s.manifest.default_rec().anchor_tokens;
        out.anchor_state_id = s.manifest.default_rec().anchor_state_id;
        out.branch_count = (uint32_t) s.manifest.branches.size();
        return true;
    }
    if (diff < std::min<uint64_t>(M, N) || M < N || !imgs_prefix) {
        if (!in.allow_branch)
            return fail(error, StoreError::invalid,
                        "branch/rewind requires explicit allow_branch (fork_state_missing)");
        const uint64_t D = std::min<uint64_t>(diff, std::min<uint64_t>(M, N));
        return append_branch(dir, identity, s, in, options, D, M < N, false, out, error, status, ctx);
    }
    if (token_chain_hash(meta.live.ids, meta.live.imgs, N) != s.manifest.default_rec().token_chain_hash)
        return fail(error, StoreError::invalid, "store head token chain mismatch");
    // reuse proof
    const uint64_t head_commit = s.entries.back().commit_id;
    if (!in.exact_prefix_check) {
        const bool proven = in.provenance.store_id == s.manifest.store_id && in.provenance.proves_prefix() &&
                            in.provenance.head_tokens == N &&
                            in.provenance.head_kv_chain_id == s.manifest.default_rec().kv_chain_id &&
                            in.provenance.first_dirty >= N;
        if (!proven) {
            if (in.base_image_id != head_commit || in.kv_chain_id != s.manifest.default_rec().kv_chain_id)
                return fail(error, StoreError::invalid,
                            "prefix_unverified: base_image_id/kv_chain_id mismatch prov(" +
                                std::to_string(in.provenance.head_tokens) + "," +
                                std::to_string(in.provenance.head_kv_chain_id) + "," +
                                std::to_string(in.provenance.first_dirty) + ") store(" + std::to_string(N) + "," +
                                std::to_string(s.manifest.default_rec().kv_chain_id) + ")");
            if (in.unchanged_tokens < N)
                return fail(error, StoreError::invalid, "prefix_unverified: unchanged_tokens does not cover the head");
        }
    } else {
        if (!verify_prefix_pages(dir, s, old_data, sources, N, options, out.prefix_bytes_checked, error)) return false;
    }
    std::vector<LayerInfo> layers;
    if (!layers_from_sources(sources, M, layers, error)) return false;
    if (layers.size() != s.layers.size()) return fail(error, StoreError::invalid, "K/V layer count changed");
    for (size_t i = 0; i < layers.size(); ++i)
        if (!(layers[i].format == s.layers[i].format && layers[i].indexed == s.layers[i].indexed &&
              layers[i].heads == s.layers[i].heads && layers[i].head_dim == s.layers[i].head_dim &&
              layers[i].page_size == s.layers[i].page_size && layers[i].idx_dim == s.layers[i].idx_dim &&
              layers[i].row_bytes == s.layers[i].row_bytes))
            return fail(error, StoreError::invalid, "K/V layer geometry changed");
    for (int p = 0; p < 4; ++p)
        if (layers[0].bytes_per_cell[p] != s.layers[0].bytes_per_cell[p])
            return fail(error, StoreError::invalid, "K/V part geometry changed");
    if (!validate_sources(layers, sources, M, error)) return false;
    const uint64_t page = (uint64_t) layers[0].page_size;
    const uint64_t last_page = div_up(M, page);
    std::vector<uint64_t> first_pages(layers.size());
    for (size_t i = 0; i < layers.size(); ++i)
        first_pages[i] = layers[i].indexed ? N / page : (N > 0 ? (N - 1) / page : 0);
    uint64_t need = 64u << 10;
    for (size_t i = 0; i < layers.size(); ++i) {
        for (uint32_t p = 0; p < (layers[i].indexed ? 5u : 4u); ++p) {
            const uint64_t pb = p < 4 ? layers[i].page_bytes[p] : layers[i].row_bytes;
            need += (last_page - first_pages[i]) * pb;
        }
    }
    need += 2 * state_file_bytes(meta.live) + 4096;
    if (!capacity_delta_ok(dir, options.capacity_bytes, need, error)) return false;
    const uint64_t max_pages = options.max_segment_pages ? options.max_segment_pages : 1024;
    std::vector<EntryData> new_data;
    std::vector<LogEntry> new_entries;
    uint64_t prev_hash = s.entries.back().entry_hash;
    uint64_t full_chain = s.manifest.default_rec().full_page_chain_hash;
    uint64_t prev_full_pages = N / page;
    uint64_t chunk_start = *std::min_element(first_pages.begin(), first_pages.end());
    uint64_t kv_bytes = 0, pages_written = 0;
    while (chunk_start < last_page) {
        const uint64_t chunk_end = std::min(last_page, chunk_start + max_pages);
        const uint64_t token_end = chunk_end == last_page ? M : chunk_end * page;
        std::vector<uint64_t> fp = (chunk_start == *std::min_element(first_pages.begin(), first_pages.end()))
                                       ? first_pages
                                       : std::vector<uint64_t>(layers.size(), chunk_start);
        SegmentMeta sm;
        if (!write_segment(dir, identity, layers, fp, chunk_end, token_end, meta.live.ids, meta.live.imgs,
                           sources, s.manifest.default_rec().kv_chain_id, full_chain, prev_full_pages, options.fault,
                           sm, error)) return false;
        LogEntry e;
        e.kind = kAppend;
        e.seq = s.manifest.default_rec().head_seq + new_entries.size() + 1;
        e.token_start = sm.token_start;
        e.token_end = token_end;
        e.first_page = sm.first_page;
        e.page_count = sm.page_count;
        e.full_page_chain_hash = sm.full_page_chain_hash;
        e.kv_chain_id = sm.kv_chain_id;
        e.segment = sm.id;
        e.segment_bytes = sm.file_bytes;
        e.segment_hash = sm.payload_hash;
        e.prev_hash = prev_hash;
        e.commit_id = make_commit_id(s.manifest.default_rec().id, e);
        finalize_entry(e);
        prev_hash = e.entry_hash;
        new_entries.push_back(e);
        for (const auto& lp : sm.parts) for (const auto& x : lp) pages_written += x.page_count;
        EntryData d; d.e = e; d.meta = std::move(sm); d.has_meta = true;
        new_data.push_back(std::move(d));
        full_chain = e.full_page_chain_hash;
        prev_full_pages = token_end / page;
        kv_bytes += sm.payload_bytes;
        chunk_start = chunk_end;
    }
    // combined versions/data for checkpoint chain values
    std::vector<EntryData> combined = old_data;
    combined.insert(combined.end(), new_data.begin(), new_data.end());
    std::vector<PageVersion> versions;
    if (!build_versions(s, combined, versions, error)) return false;
    const PageLookup lookup(versions);   // one index for every new checkpoint's chain value
    std::vector<LogEntry> all_entries = s.entries;
    all_entries.insert(all_entries.end(), new_entries.begin(), new_entries.end());
    std::map<std::pair<uint64_t, uint64_t>, const StateRec*> old_states;
    for (const auto& sr : s.manifest.states) old_states[{sr.id.lo, sr.id.hi}] = &sr;
    std::vector<CkptRec> ckpts;
    std::vector<StateRec> new_states;
    uint64_t state_bytes_written = 0;
    std::set<std::pair<uint64_t, uint64_t>> used_states;
    const StatePolicy policy = !in.include_state ? StatePolicy::kv_only : in.state_policy;
    auto old_ckpt = [&](uint64_t t) -> const CkptRec* { return find_ckpt(s.manifest.default_rec(), t); };
    // Keep state for exactly one non-head checkpoint: the deepest checkpoint below the live head.  That is the
    // engine's turn boundary, the prefix an OpenAI-style next request that replays only content still shares.  Every
    // older checkpoint is demoted (no state); keeping them would cost one ~66 MB state each.
    const ConversationCheckpoint* boundary = nullptr;
    for (const auto& c : meta.checkpoints) {
        const uint64_t t = c.ids.size();
        if (t == 0 || t >= M || c.gdn.empty()) continue;
        if (boundary == nullptr || t > boundary->ids.size()) boundary = &c;
    }
    for (const auto& c : meta.checkpoints) {
        CkptRec cr;
        cr.tokens = c.ids.size();
        cr.token_chain_hash = token_chain_hash(c.ids, c.imgs, cr.tokens);
        cr.used = c.used;
        const CkptRec* prior = old_ckpt(cr.tokens);
        bool prior_valid = false;
        if (prior && prior->token_chain_hash == cr.token_chain_hash && !prior->state_id.zero()) {
            const auto it = old_states.find({prior->state_id.lo, prior->state_id.hi});
            if (it != old_states.end()) {
                StateHeader sh;
                if (read_state_header(dir + "/" + state_name(prior->state_id), sh, identity, error) &&
                    sh.token_count == prior->tokens && sh.token_chain_hash == prior->token_chain_hash &&
                    sh.kv_chain_id == prior->kv_chain_id)
                    prior_valid = true;
                error.clear();
            }
        }
        if (prior_valid && (prior->flags & kPinnedCkpt)) {
            // A pinned checkpoint/state is never demoted or rewritten, including at the live boundary.
            cr = *prior;
            ckpts.push_back(cr);
            continue;
        }
        if (pin_requested(in, cr.tokens) && prior_valid) {
            cr = *prior;
            cr.flags |= kPinnedCkpt;
            ckpts.push_back(cr);
            continue;
        }
        if (cr.tokens == N && prior_valid) {
            // The previous head N stays state-backed by reference; its state file is never rewritten.
            cr = *prior;
            cr.flags |= kBoundaryCkpt;
            ckpts.push_back(cr);
            continue;
        }
        if (&c != boundary) {
            // Preserve a state that did not come from this S1 append policy: a v1 adoption imports its checkpoints
            // with flags 0.  S1's own older head/boundary states are demoted.
            if (prior_valid && prior->flags == 0) {
                cr = *prior;
                cr.flags = 0;
                ckpts.push_back(cr);
                continue;
            }
            uint64_t full = 0, kv = 0;
            if (!chain_for_target(dir, versions, layers, all_entries, cr.tokens, full, kv, error, &lookup)) {
                error.clear();
                full = 0; kv = 0;
            }
            cr.full_page_chain_hash = full;
            cr.kv_chain_id = kv;
            cr.flags = kDemotedCkpt;
            cr.state_id = {};
            ckpts.push_back(cr);
            continue;
        }
        if (prior_valid) {
            cr = *prior;
            cr.flags = kBoundaryCkpt;
        } else {
            uint64_t full = 0, kv = 0;
            if (!chain_for_target(dir, versions, layers, all_entries, cr.tokens, full, kv, error, &lookup)) {
                error.clear();
                full = 0; kv = 0;
            }
            cr.full_page_chain_hash = full;
            cr.kv_chain_id = kv;
            cr.flags = kDemotedCkpt;
            cr.state_id = {};
            if (policy != StatePolicy::kv_only && kv != 0) {
                StateHeader sh;
                if (!write_state(dir, identity, c, cr.token_chain_hash, cr.kv_chain_id,
                                 new_entries.back().commit_id, options.fault, sh, error)) {
                    if (options.exact) return false;
                    error.clear();
                } else {
                    cr.state_id = sh.id;
                    cr.flags = kBoundaryCkpt;
                    StateRec sr;
                    sr.id = sh.id; sr.tokens = cr.tokens; sr.token_chain_hash = cr.token_chain_hash;
                    sr.kv_chain_id = cr.kv_chain_id; sr.bytes = sh.file_bytes; sr.hash = sh.payload_hash;
                    sr.used = c.used; sr.flags = kBoundaryCkpt;
                    new_states.push_back(sr);
                    state_bytes_written += sh.file_bytes;
                }
            }
        }
        ckpts.push_back(cr);
    }
    // The previous head N stays addressable on every append (state-backed if the old branch had its state).
    bool have_prev_head = false;
    for (const auto& c : ckpts) if (c.tokens == N) { have_prev_head = true; break; }
    if (!have_prev_head) {
        if (const CkptRec* pc = old_ckpt(N)) ckpts.push_back(*pc);
    }
    // exact live head state
    CkptRec live;
    live.tokens = M;
    live.token_chain_hash = token_chain_hash(meta.live.ids, meta.live.imgs, M);
    live.kv_chain_id = new_entries.back().kv_chain_id;
    live.full_page_chain_hash = new_entries.back().full_page_chain_hash;
    live.used = meta.live.used;
    live.flags = kLiveCkpt;
    const uint64_t prefix_kv = prefix_kv_bytes(layers, M);
    const bool write_head = head_state_worth(policy, state_file_bytes(meta.live), prefix_kv);
    const char* state_reason = policy == StatePolicy::exact ? "exact" : (policy == StatePolicy::kv_only ? "kv_only" : "balanced");
    bool head_demoted = false;
    if (write_head) {
        StateHeader sh;
        if (!write_state(dir, identity, meta.live, live.token_chain_hash, live.kv_chain_id,
                         new_entries.back().commit_id, options.fault, sh, error)) {
            if (policy == StatePolicy::exact || options.exact) return false;
            error.clear();
            head_demoted = true;
        } else {
            live.state_id = sh.id;
            StateRec sr;
            sr.id = sh.id; sr.tokens = M; sr.token_chain_hash = live.token_chain_hash;
            sr.kv_chain_id = live.kv_chain_id; sr.bytes = sh.file_bytes; sr.hash = sh.payload_hash;
            sr.used = meta.live.used; sr.flags = kLiveCkpt;
            new_states.push_back(sr);
            state_bytes_written += sh.file_bytes;
        }
    } else {
        head_demoted = true;
    }
    if (head_demoted) {
        live.flags |= kDemotedCkpt;
        live.state_id = {};
        state_reason = policy == StatePolicy::kv_only ? "kv_only" : (write_head ? "balanced_write_failed" : "balanced_not_worth");
    }
    ckpts.push_back(live);
    // referenced old states plus the new head state
    for (const auto& c : ckpts) {
        if (c.state_id.zero()) continue;
        if (used_states.insert({c.state_id.lo, c.state_id.hi}).second) {
            bool found = false;
            for (const auto& sr : new_states) if (sr.id == c.state_id) { found = true; break; }
            if (!found) {
                const auto it = old_states.find({c.state_id.lo, c.state_id.hi});
                if (it != old_states.end()) new_states.push_back(*it->second);
            }
        }
    }
    BranchRec b = s.manifest.default_rec();
    b.log_bytes = (s.entries.size() + new_entries.size()) * kLogEntry;
    b.head_seq = s.manifest.default_rec().head_seq + new_entries.size();
    b.token_end = M;
    b.token_chain_hash = live.token_chain_hash;
    b.kv_chain_id = live.kv_chain_id;
    b.full_page_chain_hash = live.full_page_chain_hash;
    b.last_used = now_seconds();
    b.flags = kDefaultBranch;
    b.checkpoints = std::move(ckpts);
    if (head_demoted) {
        b.head_flags |= kHeadDemoted;
        const CkptRec* anchor = nullptr;
        for (const auto& c : b.checkpoints)
            if (c.tokens < M && !c.state_id.zero() && (!anchor || c.tokens > anchor->tokens)) anchor = &c;
        if (anchor) { b.anchor_tokens = anchor->tokens; b.anchor_state_id = anchor->state_id; }
        else { b.anchor_tokens = 0; b.anchor_state_id = {}; }
    } else {
        b.head_flags &= ~kHeadDemoted;
        b.anchor_tokens = 0;
        b.anchor_state_id = {};
    }
    Manifest m = s.manifest;
    m.default_rec() = b;
    m.states = std::move(new_states);
    m.kv_bytes += kv_bytes;
    m.segment_count += new_entries.size();
    m.page_count += pages_written;
    m.meta_bytes = b.log_bytes;
    // truncate the log tail if the commit never became durable
    bool appended = false;
    if (!capacity_delta_ok(dir, options.capacity_bytes, 0, error)) return false;
    if (options.fault) { const int e = options.fault("payload_done"); if (e) return fail_errno(error, "injected payload_done", e, status); }
    if (ctx && !ctx->begin(error, status)) return false;
    if (!append_log(dir, s.manifest.default_rec(), new_entries, options.fault, error)) return false;
    appended = true;
    bool published = false;
    if (!commit_manifest(dir, m, options.fault, published, status, error)) {
        if (!published) {
            const std::string lp = dir + "/" + branch_log_name(b.id);
            const int fd = ::open(lp.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC);
            if (fd >= 0) { if (::ftruncate(fd, (off_t) s.manifest.default_rec().log_bytes) != 0) { /* best effort */ } ::close(fd); }
        }
        (void) appended;
        return false;
    }
    if (ctx) ctx->end();
    out.kind = AppendKind::appended;
    out.published = true;
    out.store_id = m.store_id;
    out.branch = b.id;
    out.token_start = new_entries.empty() ? N : new_entries.front().token_start;
    out.token_end = M;
    out.main_first_page = N / page;
    out.draft_first_page = N > 0 ? (N - 1) / page : 0;
    out.last_page = last_page;
    out.pages_written = pages_written;
    out.kv_bytes = kv_bytes;
    out.state_bytes = state_bytes_written;
    out.metadata_bytes = new_entries.size() * kLogEntry;
    out.segment_count = new_entries.size();
    out.kv_chain_id = b.kv_chain_id;
    out.commit_id = new_entries.back().commit_id;
    out.head_tokens = M;
    out.head_demoted = head_demoted;
    out.anchor_tokens = b.anchor_tokens;
    out.anchor_state_id = b.anchor_state_id;
    out.state_policy = policy;
    out.state_reason = state_reason;
    out.branch_count = (uint32_t) m.branches.size();
    return true;
}
}  // namespace

// ---- public identity / helpers ---------------------------------------------------------------------------
uint64_t store_geometry_digest(const SavedConversation& image) {
    SessionIdentityBuilder b(kSeedIdentity ^ 0x47454f4dull);
    for (int64_t g : image.geometry) b.i64("g", g);
    b.i64("lo", image.layer_lo);
    b.i64("hi", image.layer_hi);
    b.u64("layers", image.kv.size());
    for (const auto& k : image.kv) {
        b.i64("format", k.format);
        b.i64("heads", k.heads);
        b.i64("head_dim", k.head_dim);
        b.i64("page", k.page_size);
        b.i64("idx", k.idx_dim);
        b.u64("indexed", k.pooled_rows > 0 ? 1 : 0);
    }
    return b.digest();
}
uint64_t store_identity_digest(const StoreIdentity& id) {
    SessionIdentityBuilder b(kSeedIdentity);
    b.u64("cache_abi", id.cache_abi);
    b.u64("model", id.files.model);
    b.u64("config", id.files.config);
    b.u64("geometry", id.geometry_digest);
    b.u64("loop", id.loop_key);
    b.u64("cvec", id.cvec ? 1 : 0);
    return b.digest();
}
StoreIdentity store_identity_for(const SavedConversation& image, const SessionFileIdentity& files,
                                 uint64_t cache_abi) {
    StoreIdentity id;
    id.files = files;
    id.cache_abi = cache_abi;
    id.geometry_digest = store_geometry_digest(image);
    id.cvec = image.cvec;
    return id;
}
const char* store_error_name(StoreError e) {
    switch (e) {
        case StoreError::none: return "none";
        case StoreError::invalid: return "invalid";
        case StoreError::storage: return "storage";
        case StoreError::memory: return "memory";
        case StoreError::io: return "io";
        case StoreError::foreign: return "foreign";
    }
    return "invalid";
}
std::string store_directory(const std::string& path) { return path + ".strata-v2"; }
bool store_read_povr(const std::string& path, const StoreId& id, PovrInfo& out, std::string& error) {
    out = {};
    const std::string dir = store_directory(path);
    Lock lock;
    if (!lock.acquire(dir, false, error)) return false;
    std::vector<uint8_t> data;
    if (!read_file(dir + "/" + povr_name(id), data, 64u << 20, error)) return false;
    if (data.size() < kPovrHeader) return fail(error, StoreError::invalid, "POVR too short");
    PovrHeader h;
    if (!parse_povr_header(data.data(), h, error)) return false;
    if (!(h.id == id) || data.size() != kPovrHeader + h.payload_bytes)
        return fail(error, StoreError::invalid, "POVR id/size mismatch");
    const uint8_t* payload = data.data() + kPovrHeader;
    if (session_hash64(payload, (size_t) h.payload_bytes, kSeedPovr ^ 0x504159ull) != h.payload_hash)
        return fail(error, StoreError::invalid, "POVR payload checksum mismatch");
    out.id = h.id; out.token = h.token; out.block = h.block; out.layer_count = h.layer_count;
    out.row_bytes = h.row_bytes;
    out.rows.assign(payload, payload + h.payload_bytes);
    return true;
}
bool store_log_entry_encode(const LogEntryInfo& in, std::vector<uint8_t>& out, std::string& error) {
    if (in.kind != kBase && in.kind != kV1Base && in.kind != kAppend && in.kind != kTrunc && in.kind != kNoop)
        return fail(error, StoreError::invalid, "unknown branch-log kind");
    LogEntry e;
    e.kind = (EntryKind) in.kind;
    e.seq = in.seq; e.token_start = in.token_start; e.token_end = in.token_end;
    e.first_page = in.first_page; e.page_count = in.page_count;
    e.full_page_chain_hash = in.full_page_chain_hash; e.kv_chain_id = in.kv_chain_id; e.commit_id = in.commit_id;
    e.segment = in.segment; e.segment_bytes = in.segment_bytes; e.segment_hash = in.segment_hash;
    e.povr_id = in.povr_id; e.parent_branch = in.parent_branch; e.fork_tokens = in.fork_tokens;
    e.flags = in.flags; e.prev_hash = in.prev_hash;
    const auto b = serialize_entry(e);
    out.assign(b.begin(), b.end());
    return true;
}
bool store_log_entry_decode(const std::vector<uint8_t>& in, LogEntryInfo& out, std::string& error) {
    if (in.size() != kLogEntry && in.size() != kLogEntryV1)
        return fail(error, StoreError::invalid, "branch-log entry has the wrong size");
    LogEntry e;
    if (!parse_entry(in.data(), e, error)) return false;
    out = {};
    out.kind = (uint16_t) e.kind;
    out.seq = e.seq; out.token_start = e.token_start; out.token_end = e.token_end;
    out.first_page = e.first_page; out.page_count = e.page_count;
    out.full_page_chain_hash = e.full_page_chain_hash; out.kv_chain_id = e.kv_chain_id; out.commit_id = e.commit_id;
    out.segment = e.segment; out.segment_bytes = e.segment_bytes; out.segment_hash = e.segment_hash;
    out.povr_id = e.povr_id; out.parent_branch = e.parent_branch; out.fork_tokens = e.fork_tokens;
    out.flags = e.flags; out.prev_hash = e.prev_hash; out.entry_hash = e.entry_hash;
    out.entry_bytes = e.entry_bytes;
    return true;
}
bool store_root_forbidden(const std::string& path, std::string& why) {
    // A deployment may name a directory tree that this feature must never write under.  The guard is opt-in:
    // upstream and ordinary users leave it unset, and no site-specific path is compiled into the engine.
    const char* env = std::getenv("STRATA_SESSION_V2_FORBIDDEN_ROOT");
    if (env == nullptr || env[0] == '\0') return false;
    std::error_code ec;
    const fs::path raw = fs::path(store_directory(path));
    fs::path absolute = fs::absolute(raw, ec);
    if (ec) { why = "store root cannot be resolved: " + ec.message(); return true; }
    fs::path canon = fs::weakly_canonical(absolute, ec);
    if (ec) {
        why = "store root canonicalization failed: " + ec.message();
        return true;   // fail closed: never guess a path around a broken canonicalization
    }
    fs::path bad_abs = fs::absolute(fs::path(env), ec);
    if (ec) { why = "forbidden spill root cannot be resolved"; return true; }
    fs::path bad = fs::weakly_canonical(bad_abs, ec);
    if (ec) bad = bad_abs.lexically_normal();
    auto starts_with = [](const fs::path& a, const fs::path& b) {
        auto ai = a.begin();
        for (auto bi = b.begin(); bi != b.end(); ++bi, ++ai) {
            if (ai == a.end() || *ai != *bi) return false;
        }
        return true;
    };
    const fs::path bad_norm = bad.lexically_normal();
    if (canon.lexically_normal() == bad_norm || starts_with(canon.lexically_normal(), bad_norm)) {
        why = "S1 refuses a store root inside " + bad_norm.string() + " (" + canon.string() + ")";
        return true;
    }
    return false;
}

bool store_image_sources(const SavedConversation& image, std::vector<SessionKvSource>& sources, std::string& error) {
    sources.clear();
    sources.resize(image.kv.size());
    for (size_t i = 0; i < image.kv.size(); ++i) {
        const auto& k = image.kv[i];
        SessionKvSource s;
        s.format = k.format; s.cells = k.cells; s.heads = k.heads; s.head_dim = k.head_dim;
        s.page_size = k.page_size; s.pooled_rows = k.pooled_rows; s.idx_dim = k.idx_dim;
        s.sizes = {k.k.size(), k.v.size(), k.k_scale.size(), k.v_scale.size(), k.pooled.size()};
        const ConversationKv* src = &k;
        s.read = [src](size_t part, size_t off, void* dst, size_t n) -> bool {
            const ConversationBuffer* b = part == 0 ? &src->k : part == 1 ? &src->v : part == 2 ? &src->k_scale
                                      : part == 3 ? &src->v_scale : &src->pooled;
            return b->read(dst, off, n);
        };
        s.error = [] { return std::string("in-memory K/V image read failed"); };
        sources[i] = std::move(s);
    }
    (void) error;
    return true;
}

// ---- open -------------------------------------------------------------------------------------------------
bool fill_open_result(const std::string& dir, const StoreIdentity& identity, const Loaded& s, OpenResult& out,
                      std::string& error) {
    out = {};
    out.exists = true;
    out.legacy_base = s.manifest.base.present;
    out.manifest_version = s.manifest.version;
    out.store_id = s.manifest.store_id;
    out.cvec = s.manifest.cvec;
    out.loop_key = s.manifest.loop_key;
    out.default_branch_index = s.manifest.default_branch;
    out.committed_tokens = s.manifest.default_rec().token_end;
    out.token_chain_hash = s.manifest.default_rec().token_chain_hash;
    out.kv_chain_id = s.manifest.default_rec().kv_chain_id;
    out.head_commit_id = s.entries.back().commit_id;
    out.base_image_id = out.head_commit_id;
    out.head_seq = s.manifest.default_rec().head_seq;
    out.branch = s.manifest.default_rec().id;
    out.base_id = s.manifest.base.id;
    out.base_bytes = s.manifest.kv_base_bytes;
    std::vector<EntryData> data;
    if (!load_entry_data(dir, s.entries, data, nullptr, error)) return false;
    if (!branch_prefix(s, data, out.head_ids, out.head_images, error)) return false;
    if (token_chain_hash(out.head_ids, out.head_images, out.head_ids.size()) != s.manifest.default_rec().token_chain_hash)
        return fail(error, StoreError::invalid, "branch token chain hash mismatch");
    out.checkpoints.clear();
    for (const auto& c : s.manifest.default_rec().checkpoints) {
        CheckpointInfo ci;
        ci.tokens = c.tokens; ci.token_chain_hash = c.token_chain_hash; ci.kv_chain_id = c.kv_chain_id;
        ci.state_id = c.state_id; ci.used = c.used; ci.flags = c.flags;
        if (!c.state_id.zero()) {
            StateHeader sh;
            std::string se;
            if (read_state_header(dir + "/" + state_name(c.state_id), sh, identity, se) &&
                sh.token_count == c.tokens && sh.token_chain_hash == c.token_chain_hash &&
                sh.kv_chain_id == c.kv_chain_id)
                ci.has_state = true;
        }
        out.checkpoints.push_back(ci);
    }
    out.branches.clear();
    for (size_t bi = 0; bi < s.manifest.branches.size(); ++bi) {
        const BranchRec& b = s.manifest.branches[bi];
        BranchInfo bi_out;
        bi_out.id = b.id;
        bi_out.parent_branch = b.parent_branch;
        bi_out.fork_tokens = b.fork_tokens;
        bi_out.head_tokens = b.token_end;
        bi_out.token_chain_hash = b.token_chain_hash;
        bi_out.kv_chain_id = b.kv_chain_id;
        bi_out.log_bytes = b.log_bytes;
        bi_out.flags = b.flags;
        bi_out.head_flags = b.head_flags;
        bi_out.head_demoted = (b.head_flags & kHeadDemoted) != 0;
        bi_out.anchor_tokens = b.anchor_tokens;
        bi_out.anchor_state_id = b.anchor_state_id;
        bi_out.log_entry_bytes = b.log_entry_bytes;
        bi_out.default_branch = bi == s.manifest.default_branch;
        std::vector<LogEntry> branch_entries;
        uint64_t file_bytes = 0;
        if (bi == s.manifest.default_branch) {
            branch_entries = s.entries;
        } else if (!read_log(dir, b, branch_entries, file_bytes, error)) {
            return false;
        }
        if (branch_entries.empty()) return fail(error, StoreError::invalid, "branch has no log entries");
        bi_out.head_commit_id = branch_entries.back().commit_id;
        for (const auto& c : b.checkpoints) {
            CheckpointInfo ci;
            ci.tokens = c.tokens; ci.token_chain_hash = c.token_chain_hash; ci.kv_chain_id = c.kv_chain_id;
            ci.state_id = c.state_id; ci.used = c.used; ci.flags = c.flags;
            if (!c.state_id.zero()) {
                StateHeader sh;
                std::string se;
                if (read_state_header(dir + "/" + state_name(c.state_id), sh, identity, se) &&
                    sh.token_count == c.tokens && sh.token_chain_hash == c.token_chain_hash &&
                    sh.kv_chain_id == c.kv_chain_id)
                    ci.has_state = true;
            }
            bi_out.checkpoints.push_back(ci);
        }
        out.branches.push_back(std::move(bi_out));
    }
    out.physical_bytes = 0;
    for (const auto& n : list_dir(dir)) {
        struct stat st{};
        if (path_regular(dir + "/" + n, &st)) out.physical_bytes += (uint64_t) st.st_size;
    }
    return true;
}

bool gc_locked(const std::string& dir, const GcOptions& options, GcResult& out, std::string& error);
bool store_open(const std::string& path, const StoreIdentity& identity, bool write, const OpenOptions& options,
                OpenResult& out, std::string& error, StoreStatus* status) {
    out = {};
    error.clear();
    StatusOnError status_guard{status, error};
    if (identity.geometry_digest == 0)
        return fail(error, StoreError::invalid, "StoreIdentity.geometry_digest must be computed by store_identity_for");
    { std::string guard; if (store_root_forbidden(path, guard)) return fail(error, StoreError::invalid, guard); }
    const std::string dir = store_directory(path);
    if (!write) {
        Loaded s;
        if (!load_store(dir, identity, false, s, error, status)) {
            if (status && status->foreign_identity) out.foreign_identity = true;
            return false;
        }
        if (!s.exists) return true;
        return fill_open_result(dir, identity, s, out, error);
    }
    if (!make_dir(dir, error)) return false;
    Lock wlock;
    if (!wlock.acquire(dir, true, error, ".wlock")) return false;
    Lock lock;
    if (!lock.acquire(dir, true, error)) return false;
    Loaded s;
    if (!load_store(dir, identity, true, s, error, status)) return false;
    if (!s.exists && options.adopt_legacy && path_regular(path)) {
        lock.release();
        Lock commit_lock;
        AppendContext actx;
        actx.lock = &commit_lock;
        actx.dir = dir;
        actx.base_manifest_generation = 0;
        if (!adopt_v1(dir, path, identity, options.min_free_bytes, options.capacity_bytes, s, error, status, &actx))
            return false;
        if (options.sweep && !lock.acquire(dir, true, error, ".lock")) return false;
    }
    if (!s.exists) return true;
    if (options.sweep) {
        // GC is implemented below; call the internal collector through store_gc after releasing is not possible
        // while holding the lock, so inline it here.
        GcOptions go; go.temp_grace_seconds = options.temp_grace_seconds;
        GcResult gr;
        if (!gc_locked(dir, go, gr, error)) return false;
    }
    return fill_open_result(dir, identity, s, out, error);
}

bool store_probe(const std::string& path, StoreProbe& out, std::string& error) {
    out = {};
    error.clear();
    const std::string dir = store_directory(path);
    if (!path_dir(dir)) return true;
    if (!path_exists(dir + "/head")) {
        out.exists = true;
        out.corrupt = true;
        out.reason = "no head";
        return true;
    }
    HeadSlot active, previous;
    int active_index = -1;
    if (!read_head(dir, active, previous, active_index, error)) {
        out.exists = true;
        out.corrupt = true;
        out.reason = error;
        return true;
    }
    auto probe_slot = [&](const HeadSlot& slot, std::string& why) -> bool {
        if (!slot.valid) { why = "slot invalid"; return false; }
        Manifest m;
        if (!read_manifest_slot(dir, slot, m, why)) return false;
        for (const auto& b : m.branches) {
            std::vector<LogEntry> entries;
            uint64_t file_bytes = 0;
            if (!read_log(dir, b, entries, file_bytes, why)) return false;
        }
        out.exists = true;
        out.corrupt = false;
        out.store_id = m.store_id;
        out.manifest_version = m.version;
        out.branch_count = (uint32_t) m.branches.size();
        out.reason.clear();
        return true;
    };
    std::string active_why, previous_why;
    if (probe_slot(active, active_why)) return true;
    if (probe_slot(previous, previous_why)) return true;
    out.exists = true;
    out.corrupt = true;
    out.reason = "active: " + active_why + "; previous: " + previous_why;
    return true;
}
bool store_quarantine(const std::string& path, const std::string& reason, std::string& moved_to,
                      std::string& error) {
    const std::string dir = store_directory(path);
    if (!path_dir(dir)) return fail(error, StoreError::invalid, "no store to quarantine");
    std::string dest = dir + ".quarantine-" + std::to_string(now_seconds());
    for (int i = 1; path_exists(dest) && i < 1000; ++i)
        dest = dir + ".quarantine-" + std::to_string(now_seconds()) + "-" + std::to_string(i);
    if (::rename(dir.c_str(), dest.c_str()) != 0) return fail_errno(error, "quarantine rename", errno);
    const std::string why = dest + "/QUARANTINE-REASON";
    const int fd = ::open(why.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0600);
    if (fd >= 0) {
        const std::string text = reason + "\n";
        if (::write(fd, text.data(), text.size()) < 0) { /* best effort */ }
        ::close(fd);
    }
    moved_to = dest;
    return true;
}
bool store_remove_locked(const std::string& path, bool remove_sidecar, std::string& error, StoreStatus* status) {
    const std::string dir = store_directory(path);
    if (!path_dir(dir)) {
        if (remove_sidecar) { std::error_code ec; std::filesystem::remove(std::string(path) + ".meta", ec); }
        return true;
    }
    Lock wlock;
    if (!wlock.acquire(dir, true, error, ".wlock")) {
        if (status) { status->error = StoreError::storage; status->writer_busy = true; }
        return false;
    }
    Lock lock;
    if (!lock.acquire(dir, true, error, ".lock")) return false;
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    if (remove_sidecar) std::filesystem::remove(std::string(path) + ".meta", ec);
    const std::string parent = std::filesystem::path(dir).parent_path().string();
    if (!parent.empty()) {
        const int fd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd >= 0) { (void) ::fsync(fd); ::close(fd); }
    }
    return true;
}
bool store_quarantine_locked(const std::string& path, const std::string& quarantine_dir, const std::string& reason,
                             std::string& moved_to, std::string& error, StoreStatus* status) {
    const std::string dir = store_directory(path);
    if (!path_dir(dir)) return fail(error, StoreError::invalid, "no store to quarantine");
    Lock wlock;
    if (!wlock.acquire(dir, true, error, ".wlock")) {
        if (status) { status->error = StoreError::storage; status->writer_busy = true; }
        return false;
    }
    Lock lock;
    if (!lock.acquire(dir, true, error, ".lock")) return false;
    std::error_code ec;
    std::filesystem::create_directories(quarantine_dir, ec);
    if (ec) return fail(error, StoreError::io, "quarantine directory cannot be made: " + ec.message());
    const std::filesystem::path qdir = std::filesystem::path(quarantine_dir);
    const std::filesystem::path qstore = qdir / std::filesystem::path(dir).filename();
    std::filesystem::rename(dir, qstore, ec);
    if (ec) return fail(error, StoreError::io, "quarantine rename failed: " + ec.message());
    const std::string sidecar = std::string(path) + ".meta";
    if (path_exists(sidecar)) std::filesystem::rename(sidecar, qdir / (std::filesystem::path(sidecar).filename()), ec);
    const std::string why = (qstore / "QUARANTINE-REASON").string();
    const int fd = ::open(why.c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0600);
    if (fd >= 0) {
        const std::string text = reason + "\n";
        if (::write(fd, text.data(), text.size()) < 0) { /* best effort */ }
        ::close(fd);
    }
    moved_to = qstore.string();
    return true;
}

static constexpr char kSidecarMagic[4] = {'S', 'P', 'M', '3'};
bool sidecar_write(const std::string& sidecar_path, const SidecarV2& in, std::string& error) {
    Writer w;
    w.raw(kSidecarMagic, 4); w.u32(1); w.u32(0);
    w.u64(in.store_id.lo); w.u64(in.store_id.hi);
    w.u64(in.epoch); w.u64(in.bytes); w.u64(in.head_tokens); w.u64(in.head_kv_chain_id);
    w.u64(in.branch.lo); w.u64(in.branch.hi);
    w.u32(in.head_demoted ? 1 : 0); w.u32(0);
    w.u64(in.anchor_tokens); w.u64(in.anchor_state_id.lo); w.u64(in.anchor_state_id.hi);
    w.u32((uint32_t) in.checkpoints.size()); w.u32(0);
    for (const auto& c : in.checkpoints) {
        w.u64(c.tokens); w.u64(c.token_chain_hash); w.u64(c.kv_chain_id);
        w.u64(c.state_id.lo); w.u64(c.state_id.hi); w.u64(c.used); w.u32(c.flags);
        w.u32(c.has_state ? 1 : 0);
    }
    w.u64(in.provenance.store_id.lo); w.u64(in.provenance.store_id.hi);
    w.u64(in.provenance.base_image_id); w.u64(in.provenance.head_tokens);
    w.u64(in.provenance.head_kv_chain_id); w.u64(in.provenance.first_dirty);
    w.u32((uint32_t) in.provenance.chain.size()); w.u32(0);
    for (const auto& p : in.provenance.chain) {
        w.u64(p.tokens); w.u64(p.kv_chain_id); w.u64(p.token_chain_hash);
    }
    const uint64_t h = session_hash64(w.b.data(), w.b.size(), kSeedManifest ^ 0x53494445ull);
    w.u64(h);
    const std::string tmp = sidecar_path + ".tmp";
    const int fd = ::open(tmp.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0600);
    if (fd < 0) return fail_errno(error, "open sidecar temp", errno);
    if (!write_at(fd, 0, w.b.data(), w.b.size(), error)) { ::close(fd); return false; }
    if (::fsync(fd) != 0) { const int e = errno; ::close(fd); return fail_errno(error, "fsync sidecar", e); }
    ::close(fd);
    if (::rename(tmp.c_str(), sidecar_path.c_str()) != 0) return fail_errno(error, "rename sidecar", errno);
    std::string derr;
    (void) fsync_dir(std::filesystem::path(sidecar_path).parent_path().string(), nullptr, derr);
    return true;
}
bool sidecar_read(const std::string& sidecar_path, SidecarV2& out, std::string& error) {
    out = {};
    std::vector<uint8_t> data;
    if (!read_file(sidecar_path, data, 64u << 20, error)) return false;
    if (data.size() < 24) return fail(error, StoreError::invalid, "sidecar too short");
    uint64_t stored = 0;
    std::memcpy(&stored, data.data() + data.size() - 8, 8);
    if (session_hash64(data.data(), data.size() - 8, kSeedManifest ^ 0x53494445ull) != stored)
        return fail(error, StoreError::invalid, "sidecar checksum mismatch");
    Reader r(data.data(), data.size() - 8);
    if (!r.need(4) || std::memcmp(r.raw(4), kSidecarMagic, 4) != 0 || r.u32() != 1)
        return fail(error, StoreError::invalid, "not an SPM3 sidecar");
    (void) r.u32();
    out.store_id.lo = r.u64(); out.store_id.hi = r.u64();
    out.epoch = r.u64(); out.bytes = r.u64(); out.head_tokens = r.u64(); out.head_kv_chain_id = r.u64();
    out.branch.lo = r.u64(); out.branch.hi = r.u64();
    out.head_demoted = r.u32() != 0; (void) r.u32();
    out.anchor_tokens = r.u64(); out.anchor_state_id.lo = r.u64(); out.anchor_state_id.hi = r.u64();
    const uint32_t nc = r.u32(); (void) r.u32();
    if (!r.ok || nc > 100000) return fail(error, StoreError::invalid, "bad sidecar checkpoint count");
    for (uint32_t i = 0; i < nc; ++i) {
        CheckpointInfo c;
        c.tokens = r.u64(); c.token_chain_hash = r.u64(); c.kv_chain_id = r.u64();
        c.state_id.lo = r.u64(); c.state_id.hi = r.u64(); c.used = r.u64(); c.flags = r.u32();
        c.has_state = r.u32() != 0;
        out.checkpoints.push_back(c);
    }
    out.provenance.store_id.lo = r.u64(); out.provenance.store_id.hi = r.u64();
    out.provenance.base_image_id = r.u64(); out.provenance.head_tokens = r.u64();
    out.provenance.head_kv_chain_id = r.u64(); out.provenance.first_dirty = r.u64();
    const uint32_t np = r.u32(); (void) r.u32();
    if (!r.ok || np > 100000) return fail(error, StoreError::invalid, "bad sidecar chain count");
    for (uint32_t i = 0; i < np; ++i) {
        ChainPoint p;
        p.tokens = r.u64(); p.kv_chain_id = r.u64(); p.token_chain_hash = r.u64();
        out.provenance.chain.push_back(p);
    }
    if (!r.ok || r.at != r.n) return fail(error, StoreError::invalid, "sidecar trailing/missing bytes");
    return true;
}
bool sidecar_validate_store(const std::string& store_path, const std::string& sidecar_path, SidecarV2& out,
                            std::string& error) {
    StoreProbe probe;
    if (!store_probe(store_path, probe, error)) return false;
    if (!probe.exists) return fail(error, StoreError::invalid, "no store for sidecar");
    if (probe.corrupt) return fail(error, StoreError::invalid, "store is corrupt");
    if (!sidecar_read(sidecar_path, out, error)) return false;
    if (!(out.store_id == probe.store_id)) {
        const std::string moved = sidecar_path + ".quarantine-" + std::to_string(now_seconds());
        if (::rename(sidecar_path.c_str(), moved.c_str()) != 0)
            return fail_errno(error, "quarantine sidecar", errno);
        return fail(error, StoreError::invalid, "SIDECAR_STORE_ID_MISMATCH");
    }
    return true;
}

bool store_downgrade_to_v1_for_test(const std::string& path, const StoreIdentity& identity, std::string& error) {
    const std::string dir = store_directory(path);
    Loaded s;
    if (!load_store(dir, identity, false, s, error, nullptr)) return false;
    if (!s.exists || s.manifest.branches.size() != 1)
        return fail(error, StoreError::invalid, "downgrade requires a one-branch v2 store");
    const BranchRec& old = s.manifest.default_rec();
    if (old.log_entry_bytes != kLogEntry)
        return fail(error, StoreError::invalid, "downgrade requires a 192 B v2 log");
    std::vector<LogEntry> entries = s.entries;
    std::vector<LogEntry> v1entries;
    uint64_t prev = 0;
    for (auto e : entries) {
        if (e.kind == kTrunc || e.kind == kNoop)
            return fail(error, StoreError::invalid, "downgrade cannot encode a v1 TRUNC/NOOP");
        e.prev_hash = prev;
        const auto b = serialize_entry_v1(e);
        std::memcpy(&e.entry_hash, b.data() + 120, 8);
        prev = e.entry_hash;
        v1entries.push_back(e);
    }
    BranchRec v1 = old;
    v1.id = make_id(kSeedEntry ^ 0x56314c4f47ull, [&] {
        Writer w;
        w.u64(old.id.lo); w.u64(old.id.hi); w.u64(old.token_end); w.u64(old.token_chain_hash);
        return w;
    }());
    v1.parent_branch = {};
    v1.fork_tokens = 0;
    v1.log_bytes = v1entries.size() * kLogEntryV1;
    v1.head_seq = v1entries.size();
    v1.log_entry_bytes = (uint32_t) kLogEntryV1;
    v1.log_version = 1;
    Temp t;
    if (!temp_create(dir, "log-v1", t, error)) return false;
    for (size_t i = 0; i < v1entries.size(); ++i) {
        const auto b = serialize_entry_v1(v1entries[i]);
        if (!write_at(t.fd, i * kLogEntryV1, b.data(), b.size(), error)) return false;
    }
    if (::fsync(t.fd) != 0) return fail_errno(error, "fsync v1 log", errno);
    t.close();
    const std::string log_final = dir + "/" + branch_log_name(v1.id);
    auto verify = [&](std::string& e) -> bool {
        struct stat st{};
        if (!path_regular(log_final, &st) || (uint64_t) st.st_size != v1.log_bytes)
            return fail(e, StoreError::invalid, "existing v1 log differs");
        std::vector<uint8_t> have;
        if (!read_file(log_final, have, kMaxManifestBytes, e)) return false;
        for (size_t i = 0; i < v1entries.size(); ++i) {
            const auto want = serialize_entry_v1(v1entries[i]);
            if (std::memcmp(have.data() + i * kLogEntryV1, want.data(), kLogEntryV1) != 0)
                return fail(e, StoreError::invalid, "existing v1 log differs");
        }
        return true;
    };
    if (!publish_no_replace(t, log_final, verify, error)) return false;
    if (!fsync_dir(dir, nullptr, error)) return false;

    HeadSlot active, previous;
    int active_index = -1;
    if (!read_head(dir, active, previous, active_index, error)) return false;
    Manifest m = s.manifest;
    m.version = 1;
    m.generation = std::max<uint64_t>(active.generation, previous.valid ? previous.generation : 0) + 1;
    m.store_id = {};
    m.branches.clear();
    m.branches.push_back(v1);
    m.default_branch = 0;
    const auto data = serialize_manifest_v1(m);
    const std::string mf = dir + "/" + manifest_name(m.generation);
    Temp mt;
    if (!temp_create(dir, "manifest-v1", mt, error)) return false;
    if (!write_at(mt.fd, 0, data.data(), data.size(), error)) return false;
    if (::fsync(mt.fd) != 0) return fail_errno(error, "fsync v1 manifest", errno);
    mt.close();
    auto mverify = [&](std::string& e) -> bool {
        std::vector<uint8_t> have;
        if (!read_file(mf, have, kMaxManifestBytes, e)) return false;
        return have == data ? true : fail(e, StoreError::invalid, "existing v1 manifest differs");
    };
    if (!publish_no_replace(mt, mf, mverify, error)) return false;
    if (!fsync_dir(dir, nullptr, error)) return false;
    HeadSlot hs;
    hs.slot = (uint32_t) (1 - active_index);
    hs.generation = m.generation;
    hs.manifest_generation = m.generation;
    hs.manifest_hash = session_hash64(data.data(), data.size() - 8, kSeedManifest);
    hs.manifest_bytes = data.size();
    bool published = false;
    if (!write_head_slot(dir, hs, nullptr, published, nullptr, error)) return false;
    return true;
}

// ---- append -----------------------------------------------------------------------------------------------
bool store_append(const std::string& path, const StoreIdentity& identity, const AppendInput& in,
                  const AppendOptions& options, AppendResult& out, std::string& error, StoreStatus* status) {
    out = {};
    error.clear();
    StatusOnError status_guard{status, error};
    if (!in.meta || !in.kv) return fail(error, StoreError::invalid, "AppendInput meta/kv is null");
    if (identity.geometry_digest == 0)
        return fail(error, StoreError::invalid, "StoreIdentity.geometry_digest must be computed by store_identity_for");
    if (in.meta->live.ids.empty()) return fail(error, StoreError::invalid, "empty conversation");
    { std::string guard; if (store_root_forbidden(path, guard)) return fail(error, StoreError::invalid, guard); }
    const std::string dir = store_directory(path);
    if (!make_dir(dir, error)) return false;
    if (options.min_free_bytes) {
        uint64_t avail = 0;
        if (!free_bytes_for(dir, avail, error)) return false;
        if (avail < options.min_free_bytes)
            return fail(error, StoreError::storage,
                        "free-space preflight refused: " + std::to_string(avail) + " bytes free, " +
                            std::to_string(options.min_free_bytes) + " required");
    }
    // P0-1: exactly one writer-intent token.  It is held across payload + commit; readers use .lock shared.
    Lock wlock;
    const auto wait_start = std::chrono::steady_clock::now();
    if (!wlock.acquire(dir, true, error, ".wlock", options.wlock_timeout_ms)) {
        if (status) { status->writer_busy = true; status->error = StoreError::storage; }
        return false;
    }
    if (status)
        status->wlock_wait_ms = (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - wait_start).count();

    Lock plan_lock;
    if (!plan_lock.acquire(dir, true, error, ".lock")) return false;
    Loaded s;
    if (!load_store(dir, identity, true, s, error, status)) return false;
    if (!s.exists && path_regular(path)) {
        // One-time v1 copy-on-adopt is a base creation: copy/publish payload under .wlock, then take .lock only for
        // the short manifest/head commit.
        plan_lock.release();
        Lock commit_lock;
        AppendContext actx;
        actx.lock = &commit_lock;
        actx.dir = dir;
        actx.base_manifest_generation = 0;
        if (!adopt_v1(dir, path, identity, options.min_free_bytes, options.capacity_bytes, s, error, status, &actx))
            return false;
        const uint64_t head = s.manifest.default_rec().token_end;
        const uint64_t live = in.meta->live.ids.size();
        if (live < head) return fail(error, StoreError::invalid, "S1 cannot rewind an adopted base");
        if (live == head) {
            if (s.head_ids != in.meta->live.ids || s.head_imgs != in.meta->live.imgs)
                return fail(error, StoreError::invalid,
                            "v1 adoption: same token count but different ids/images (S1 has no branch)");
            bool proven = false;
            if (in.exact_prefix_check) {
                std::vector<EntryData> old_data;
                if (!load_entry_data(dir, s.entries, old_data, nullptr, error)) return false;
                if (!verify_prefix_pages(dir, s, old_data, *in.kv, head, options, out.prefix_bytes_checked, error))
                    return false;
                proven = true;
            } else if (in.base_image_id == s.entries.back().commit_id &&
                       in.kv_chain_id == s.manifest.default_rec().kv_chain_id && in.unchanged_tokens >= head) {
                proven = true;
            }
            if (!proven)
                return fail(error, StoreError::invalid,
                            "v1 adoption: equal token count without a reuse/exact K/V proof (prefix_unverified)");
            out.kind = AppendKind::base;
            out.published = true;
            out.store_id = s.manifest.store_id;
            out.branch = s.manifest.default_rec().id;
            out.token_end = head;
            out.head_tokens = head;
            out.last_page = div_up(head, (uint64_t) s.layers[0].page_size);
            out.kv_chain_id = s.manifest.default_rec().kv_chain_id;
            out.commit_id = s.entries.back().commit_id;
            out.branch_count = (uint32_t) s.manifest.branches.size();
            return true;
        }
    }
    WriterIntent intent;
    intent.txn_id = (uint64_t) now_seconds() ^ ((uint64_t) ::getpid() << 32) ^ (uint64_t) (uintptr_t) &out;
    intent.store_id = s.exists ? s.manifest.store_id : StoreId{};
    intent.base_generation = s.exists ? s.active.generation : 0;
    intent.base_manifest_generation = s.exists ? s.active.manifest_generation : 0;
    intent.base_head_commit = s.exists ? s.entries.back().commit_id : 0;
    intent.branch = s.exists ? s.manifest.default_rec().id : StoreId{};
    intent.target = in.meta->live.ids.size();
    intent.created = now_seconds();
    if (!write_intent_file(dir, intent, options.fault, error)) return false;
    out.intent_id = intent.txn_id;
    plan_lock.release();

    Lock commit_lock;
    AppendContext ctx;
    ctx.lock = &commit_lock;
    ctx.dir = dir;
    ctx.base_generation = intent.base_generation;
    ctx.base_manifest_generation = intent.base_manifest_generation;
    ctx.store_id = intent.store_id;
    ctx.txn_id = intent.txn_id;
    ctx.fault = options.fault;
    if (!s.exists) {
        const bool ok = create_base(dir, identity, *in.meta, *in.kv, in, options, out, error, status, &ctx);
        if (ok) { ctx.end(); out.intent_id = intent.txn_id; }
        return ok;
    }
    if (in.meta->live.ids.size() == s.manifest.default_rec().token_end && in.meta->live.ids.empty())
        return fail(error, StoreError::invalid, "empty conversation");
    bool ok = append_loaded(dir, identity, s, in, options, out, error, status, &ctx);
    if (!ok && error.find("COMMIT_HEAD_MOVED") != std::string::npos) {
        ctx.end();
        // One re-plan at the new head; the first payload is unreferenced and swept by GC.
        if (!plan_lock.acquire(dir, true, error, ".lock")) return false;
        Loaded s2;
        if (!load_store(dir, identity, true, s2, error, status)) return false;
        plan_lock.release();
        if (!s2.exists) return fail(error, StoreError::invalid, "store vanished after a moved head");
        AppendContext ctx2;
        ctx2.lock = &commit_lock;
        ctx2.dir = dir;
        ctx2.base_generation = s2.active.generation;
        ctx2.base_manifest_generation = s2.active.manifest_generation;
        ctx2.store_id = s2.manifest.store_id;
        ctx2.txn_id = intent.txn_id;
        ctx2.fault = options.fault;
        ok = append_loaded(dir, identity, s2, in, options, out, error, status, &ctx2);
        if (ok) { out.retries = 1; ctx2.end(); }
    }
    if (!ok && status && status->error == StoreError::none) {
        if (error.find("free-space") != std::string::npos || error.find("No space") != std::string::npos)
            status->error = StoreError::storage;
        else if (error.find("memory") != std::string::npos || error.find("allocation") != std::string::npos)
            status->error = StoreError::memory;
        else if (error.find("read") != std::string::npos || error.find("write") != std::string::npos ||
                 error.find("fsync") != std::string::npos || error.find("open") != std::string::npos)
            status->error = StoreError::io;
        else
            status->error = StoreError::invalid;
    }
    if (ok) out.intent_id = intent.txn_id;
    return ok;
}

// ---- restore ----------------------------------------------------------------------------------------------
const CkptRec* checkpoint_at(const BranchRec& b, uint64_t tokens) {
    for (const auto& c : b.checkpoints) if (c.tokens == tokens) return &c;
    return nullptr;
}
bool select_branch(const std::string& dir, Loaded& s, StoreId branch, std::string& error) {
    if (branch.zero() || branch == s.manifest.default_rec().id) return true;
    for (size_t i = 0; i < s.manifest.branches.size(); ++i) {
        if (!(s.manifest.branches[i].id == branch)) continue;
        s.manifest.default_branch = (uint32_t) i;
        s.entries.clear();
        uint64_t file_bytes = 0;
        if (!read_log(dir, s.manifest.default_rec(), s.entries, file_bytes, error)) return false;
        const BranchRec& b = s.manifest.default_rec();
        if (s.entries.empty() || s.entries.back().seq != b.head_seq ||
            s.entries.back().token_end != b.token_end ||
            s.entries.back().kv_chain_id != b.kv_chain_id ||
            s.entries.back().full_page_chain_hash != b.full_page_chain_hash)
            return fail(error, StoreError::invalid, "selected branch head does not match its log");
        return true;
    }
    return fail(error, StoreError::invalid, "selected branch is not in the store");
}
bool plan_open_fd(const std::string& dir, const std::string& name, uint32_t& index, RestorePlan& plan,
                  std::string& error) {
    for (uint32_t i = 0; i < plan.fds.size(); ++i) {
        if (plan.fds[i].name == name) { index = i; return true; }
    }
    const int fd = ::open((dir + "/" + name).c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail_errno(error, "plan open planned file", errno);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        const int e = errno; ::close(fd); return fail_errno(error, "plan fstat planned file", e);
    }
    PlanFd p;
    p.name = name;
    p.dev = (uint64_t) st.st_dev;
    p.ino = (uint64_t) st.st_ino;
    p.size = (uint64_t) st.st_size;
    p.fd = std::shared_ptr<int>(new int(fd), [](int* pfd) { if (pfd && *pfd >= 0) ::close(*pfd); delete pfd; });
    index = (uint32_t) plan.fds.size();
    plan.fds.push_back(std::move(p));
    return true;
}
bool plan_restore_locked(const std::string& dir, const StoreIdentity& identity, uint64_t target_tokens,
                         const SessionReadLimits& limits, RestorePlan& plan, IoStats* io, std::string& error,
                         StoreId branch, StoreStatus* status, bool allow_cold, bool stream = false) {
    plan = {};
    Loaded s;
    if (!load_store(dir, identity, false, s, error, status)) return false;
    if (!s.exists) return fail(error, StoreError::invalid, "no store");
    if (!select_branch(dir, s, branch, error)) return false;
    const BranchRec& b = s.manifest.default_rec();
    std::vector<EntryData> data;
    if (!load_entry_data(dir, s.entries, data, io, error)) return false;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    if (!branch_prefix(s, data, ids, imgs, error)) return false;
    const uint64_t requested = (target_tokens == 0 && !allow_cold) ? b.token_end : target_tokens;
    if (requested > b.token_end) return fail(error, StoreError::invalid, "target beyond branch head");
    if (requested == 0 && !allow_cold && target_tokens != 0)
        return fail(error, StoreError::invalid, "cannot restore token 0 exactly");

    struct Cand {
        const CkptRec* rec = nullptr;
        StateHeader sh;
        bool valid = false;
    };
    std::vector<Cand> cands;
    cands.reserve(b.checkpoints.size());
    for (const auto& c : b.checkpoints) {
        Cand cand;
        cand.rec = &c;
        if (!c.state_id.zero()) {
            std::string se;
            if (read_state_header(dir + "/" + state_name(c.state_id), cand.sh, identity, se) &&
                cand.sh.token_count == c.tokens && cand.sh.token_chain_hash == c.token_chain_hash &&
                cand.sh.kv_chain_id == c.kv_chain_id)
                cand.valid = true;
            error.clear();
        }
        cands.push_back(cand);
    }
    const Cand* chosen = nullptr;
    if ((b.head_flags & kHeadDemoted) && requested >= b.token_end) {
        // Explicit demoted head: advertise the recorded anchor (or the nearest lower state-backed checkpoint).
        for (const auto& c : cands)
            if (c.valid && c.rec->tokens == b.anchor_tokens && b.anchor_tokens < requested) { chosen = &c; break; }
        if (!chosen)
            for (const auto& c : cands)
                if (c.valid && c.rec->tokens < requested && (!chosen || c.rec->tokens > chosen->rec->tokens))
                    chosen = &c;
    } else {
        for (const auto& c : cands)
            if (c.valid && c.rec->tokens == requested) { chosen = &c; break; }
        if (!chosen)
            for (const auto& c : cands)
                if (c.valid && c.rec->tokens <= requested && (!chosen || c.rec->tokens > chosen->rec->tokens))
                    chosen = &c;
    }
    const uint64_t restore = chosen ? chosen->rec->tokens : 0;
    const bool exact = chosen && restore == requested;
    ids.resize((size_t) restore);
    while (!imgs.empty() && (uint64_t) imgs.back().start >= restore) imgs.pop_back();
    const uint64_t tchain = token_chain_hash(ids, imgs, restore);
    std::vector<PageVersion> versions;
    if (!build_versions(s, data, versions, error)) return false;
    uint64_t kv = make_kv_chain_id(0, 0, 0);
    if (restore) {
        if (!chosen)
            return fail(error, StoreError::invalid, "no anchor checkpoint");
        if (restore / (uint64_t) s.layers[0].page_size != 0 && chosen->rec->full_page_chain_hash == 0)
            return fail(error, StoreError::invalid,
                        "anchor has no K/V chain identity: token=" + std::to_string(chosen->rec->tokens));
        const uint64_t boundary = boundary_hash_from_versions(dir, versions, s.layers, restore, io, error);
        if (boundary == UINT64_MAX) return false;
        kv = make_kv_chain_id(chosen->rec->full_page_chain_hash, restore, boundary);
        if (kv != chosen->rec->kv_chain_id)
            return fail(error, StoreError::invalid, "kv_chain_id mismatch (wrong K/V chain)");
        if (chosen->sh.token_count != restore || chosen->sh.token_chain_hash != tchain)
            return fail(error, StoreError::invalid,
                        "state identity does not match the anchor: restore=" + std::to_string(restore) +
                            " state=" + std::to_string(chosen->sh.token_count));
    }
    if (limits.max_tokens != UINT64_MAX && requested > limits.max_tokens)
        return fail(error, StoreError::invalid, "target exceeds the token limit");
    if (limits.max_kv_layers != UINT64_MAX && s.layers.size() > limits.max_kv_layers)
        return fail(error, StoreError::invalid, "store has more K/V layers than the runtime limit");
    if (chosen && limits.max_file_bytes != UINT64_MAX && chosen->sh.file_bytes > limits.max_file_bytes)
        return fail(error, StoreError::invalid, "state exceeds the file limit");
    if (chosen)
        for (size_t i = 0; i < 5; ++i)
            if (limits.max_state_bytes[i] != UINT64_MAX && chosen->sh.sizes[i] > limits.max_state_bytes[i])
                return fail(error, StoreError::invalid, "state array exceeds the runtime limit");
    const uint64_t page = (uint64_t) s.layers[0].page_size;
    const uint64_t pages = div_up(restore, page);
    uint64_t image_bytes = 0;
    plan.layers.resize(s.layers.size());
    for (size_t i = 0; i < s.layers.size(); ++i) {
        const auto& l = s.layers[i];
        auto& r = plan.layers[i];
        r.format = l.format; r.indexed = l.indexed; r.heads = l.heads; r.head_dim = l.head_dim;
        r.page_size = l.page_size; r.idx_dim = l.idx_dim;
        for (int p = 0; p < 4; ++p) {
            r.bytes_per_cell[p] = l.bytes_per_cell[p];
            r.page_bytes[p] = l.page_bytes[p];
            const uint64_t bytes = pages * l.page_bytes[p];
            if (i < limits.max_kv_bytes.size() && limits.max_kv_bytes[i][p] != UINT64_MAX &&
                bytes > limits.max_kv_bytes[i][p])
                return fail(error, StoreError::invalid, "target K/V part exceeds the runtime limit");
            image_bytes += bytes;
        }
        r.row_bytes = l.row_bytes;
        if (l.indexed) {
            const uint64_t rows = restore ? restore / page + 1 : 0;
            const uint64_t bytes = rows * l.row_bytes;
            if (i < limits.max_kv_bytes.size() && limits.max_kv_bytes[i][4] != UINT64_MAX &&
                bytes > limits.max_kv_bytes[i][4])
                return fail(error, StoreError::invalid, "target pooled part exceeds the runtime limit");
            image_bytes += bytes;
        }
    }
    if (limits.admit) {
        // C3 streamed restore: no K/V image is assembled; the preflight is the state payload (decoded into the
        // live checkpoint) plus the 4 MiB read run and its slack.  The full-image preflight would refuse a 13.5 GB
        // target that fits its live host pools perfectly.
        // The streamed path holds the state file payload and then decodes it into the live checkpoint: two copies
        // (~264 MB at 1M), plus the 4 MiB page run.  The full-image path holds the K/V image + decoded state.
        const uint64_t need = stream
            ? (chosen ? chosen->sh.file_bytes * 2 : 0) + (8u << 20)
            : image_bytes + (chosen ? chosen->sh.payload_bytes : 0) + (1u << 20);
        std::string why;
        if (!limits.admit(need, why))
            return fail(error, StoreError::memory, why.empty() ? "restore RAM preflight refused" : why);
    }
    plan.store_id = s.manifest.store_id;
    plan.branch = b.id;
    plan.branch_index = s.manifest.default_branch;
    plan.branch_count = (uint32_t) s.manifest.branches.size();
    plan.requested_tokens = requested;
    plan.restore_tokens = restore;
    plan.target_tokens = restore;
    plan.head_tokens = b.token_end;
    plan.manifest_generation = s.manifest.generation;
    plan.base_image_id = s.entries.back().commit_id;
    plan.loop_key = s.manifest.loop_key;
    plan.token_chain_hash = tchain;
    plan.kv_chain_id = kv;
    plan.state_tokens = restore;
    plan.replay_from = restore;
    plan.resume_hint = restore;
    plan.exact_state = exact;
    plan.checkpoint_demoted = restore < requested;
    plan.cold = !exact;
    plan.state_tokens = chosen ? restore : 0;
    if (chosen) {
        plan.state_id = chosen->rec->state_id;
        plan.state_file = state_name(chosen->rec->state_id);
        plan.state_bytes = chosen->sh.file_bytes;
        plan.state_payload_hash = chosen->sh.payload_hash;
        if (!plan_open_fd(dir, plan.state_file, plan.state_fd, plan, error)) {
            if (status) { status->error = StoreError::invalid; status->plan_stale = true; }
            error = "state_target_failed: state file cannot be opened";
            return false;
        }
    }
    plan.geometry = s.manifest.geometry;
    plan.layer_lo = s.manifest.layer_lo;
    plan.layer_hi = s.manifest.layer_hi;
    plan.cvec = s.manifest.cvec;
    plan.ids = ids;
    plan.images = imgs;
    plan.pages.clear();
    plan.payload_bytes = 0;
    std::unordered_map<uint64_t, std::vector<const PageVersion*>> by_page;
    by_page.reserve((size_t) std::min<uint64_t>(versions.size(), pages * 32 + 1024));
    {
        size_t n = 0;
        for (const auto& v : versions) {
            if ((n++ & 0xffffu) == 0) progress_beat();   // every 64K page versions
            if (v.page >= pages) continue;
            const uint64_t key = ((uint64_t) v.layer << 56) | ((uint64_t) v.part << 48) | v.page;
            by_page[key].push_back(&v);
        }
    }
    for (size_t i = 0; i < s.layers.size(); ++i) {
        const auto& l = s.layers[i];
        for (uint32_t p = 0; p < (l.indexed ? 5u : 4u); ++p) {
            if (p < 4 && !l.page_bytes[p]) continue;
            for (uint64_t pg = 0; pg < pages; ++pg) {
                if ((pg & 0x3ffu) == 0) progress_beat();   // the restore page table walk
                const uint64_t key = ((uint64_t) i << 56) | ((uint64_t) p << 48) | pg;
                auto it = by_page.find(key);
                if (it == by_page.end() || it->second.empty())
                    return fail(error, StoreError::invalid, "page coverage gap layer=" + std::to_string(i) +
                                                               " part=" + std::to_string(p) + " page=" + std::to_string(pg));
                auto vs = it->second;
                std::sort(vs.begin(), vs.end(), [](const PageVersion* a, const PageVersion* b) { return a->order < b->order; });
                for (const PageVersion* v : vs) {
                    RestorePage op;
                    op.layer = (uint32_t) i; op.part = p; op.page = pg;
                    op.file_offset = v->file_offset;
                    op.bytes = v->bytes;
                    op.target_offset = pg * (p < 4 ? l.page_bytes[p] : l.row_bytes);
                    op.hash64 = v->hash;
                    op.order = v->order;
                    op.legacy = v->legacy;
                    op.full_page = v->bytes == (p < 4 ? l.page_bytes[p] : l.row_bytes);
                    op.file = v->file;
                    if (!plan_open_fd(dir, v->file, op.fd_index, plan, error)) {
                        if (status) status->plan_stale = true;
                        return false;
                    }
                    plan.payload_bytes += op.bytes;
                    plan.pages.push_back(std::move(op));
                }
            }
        }
    }
    plan.chain.clear();
    plan.checkpoints.clear();
    for (const auto& c : cands) {
        if (!c.valid || c.rec->tokens > restore) continue;
        ChainPoint cp;
        cp.tokens = c.rec->tokens;
        cp.kv_chain_id = c.rec->kv_chain_id;
        cp.token_chain_hash = c.rec->token_chain_hash;
        plan.chain.push_back(cp);
        CheckpointInfo ci;
        ci.tokens = c.rec->tokens; ci.token_chain_hash = c.rec->token_chain_hash;
        ci.kv_chain_id = c.rec->kv_chain_id;
        ci.state_id = c.rec->state_id; ci.used = c.rec->used; ci.flags = c.rec->flags;
        ci.has_state = true;
        plan.checkpoints.push_back(ci);
    }
    std::sort(plan.chain.begin(), plan.chain.end(), [](const ChainPoint& a, const ChainPoint& b) { return a.tokens < b.tokens; });
    std::sort(plan.checkpoints.begin(), plan.checkpoints.end(),
              [](const CheckpointInfo& a, const CheckpointInfo& b) { return a.tokens < b.tokens; });
    return true;
}

bool store_plan_restore(const std::string& path, const StoreIdentity& identity, uint64_t target_tokens,
                        const SessionReadLimits& limits, RestorePlan& plan, std::string& error,
                        StoreStatus* status, StoreId branch, bool allow_cold, bool stream) {
    plan = {};
    error.clear();
    StatusOnError status_guard{status, error};
    { std::string guard; if (store_root_forbidden(path, guard)) return fail(error, StoreError::invalid, guard); }
    const std::string dir = store_directory(path);
    if (!path_dir(dir)) return fail(error, StoreError::invalid, "no store");
    Lock lock;
    if (!lock.acquire(dir, false, error)) return false;
    return plan_restore_locked(dir, identity, target_tokens, limits, plan, nullptr, error, branch, status, allow_cold, stream);
}

ConversationBuffer* kv_buffer(ConversationKv& kv, uint32_t part) {
    switch (part) {
        case 0: return &kv.k;
        case 1: return &kv.v;
        case 2: return &kv.k_scale;
        case 3: return &kv.v_scale;
        default: return &kv.pooled;
    }
}
void zero_range(ConversationBuffer& b, size_t off, size_t n) {
    if (!n) return;
    b.visit(off, n, [](uint8_t* p, size_t c, size_t) { std::memset(p, 0, c); return true; });
}
void zero_tail(ConversationKv& kv, const RestoreLayer& l, uint64_t target) {
    const uint64_t page = (uint64_t) l.page_size;
    const uint64_t rem = target % page;
    if (!rem) return;
    const uint64_t last_page = target / page;
    for (uint32_t p = 0; p < 4; ++p) {
        if (!l.page_bytes[p] || !l.heads) continue;
        const uint64_t per_head_page = l.page_bytes[p] / (uint64_t) l.heads;
        const uint64_t per_head_cell = l.bytes_per_cell[p] / (uint64_t) l.heads;
        ConversationBuffer& b = *kv_buffer(kv, p);
        for (int64_t h = 0; h < l.heads; ++h) {
            const uint64_t off = last_page * l.page_bytes[p] + (uint64_t) h * per_head_page +
                                 rem * per_head_cell;
            zero_range(b, off, (page - rem) * per_head_cell);
        }
    }
}
void zero_tail(ConversationKv& kv, const LayerInfo& l, uint64_t target) {
    const uint64_t page = (uint64_t) l.page_size;
    const uint64_t rem = target % page;
    if (!rem) return;
    const uint64_t last_page = target / page;
    for (uint32_t p = 0; p < 4; ++p) {
        if (!l.page_bytes[p] || !l.heads) continue;
        const uint64_t per_head_page = l.page_bytes[p] / (uint64_t) l.heads;
        const uint64_t per_head_cell = l.bytes_per_cell[p] / (uint64_t) l.heads;
        ConversationBuffer& b = *kv_buffer(kv, p);
        for (int64_t h = 0; h < l.heads; ++h) {
            const uint64_t off = last_page * l.page_bytes[p] + (uint64_t) h * per_head_page +
                                 rem * per_head_cell;
            zero_range(b, off, (page - rem) * per_head_cell);
        }
    }
}

bool store_restore_plan(const RestorePlan& plan, const SessionReadLimits& limits, SavedConversation& image,
                        IoStats* io, std::string& error, StoreStatus* status) {
    error.clear();
    StatusOnError status_guard{status, error};
    if (plan.plan_stale) {
        if (status) status->plan_stale = true;
        return fail(error, StoreError::invalid, "plan_stale: planned fd set is incomplete");
    }
    SavedConversation tmp;
    tmp.geometry = plan.geometry;
    tmp.layer_lo = plan.layer_lo;
    tmp.layer_hi = plan.layer_hi;
    tmp.cvec = plan.cvec;
#ifdef STRATA_WITH_LOOP
    tmp.loop_key = plan.loop_key;
#endif
    tmp.live.ids = plan.ids;
    tmp.live.imgs = plan.images;
    tmp.kv.resize(plan.layers.size());
    for (size_t i = 0; i < plan.layers.size(); ++i) {
        const auto& l = plan.layers[i];
        auto& kv = tmp.kv[i];
        kv.format = l.format;
        kv.cells = (int64_t) (div_up(plan.restore_tokens, (uint64_t) l.page_size) * (uint64_t) l.page_size);
        kv.heads = l.heads; kv.head_dim = l.head_dim; kv.page_size = l.page_size;
        kv.pooled_rows = l.indexed ? (int64_t) (plan.restore_tokens / (uint64_t) l.page_size + 1) : 0;
        kv.idx_dim = l.idx_dim;
        for (uint32_t p = 0; p < 4; ++p) kv_buffer(kv, p)->resize((size_t) (kv.cells * (int64_t) l.bytes_per_cell[p]));
        if (l.indexed) kv.pooled.resize((size_t) ((uint64_t) kv.pooled_rows * l.row_bytes));
    }
    const uint64_t kv_total = plan.payload_bytes;
    if (limits.phase) limits.phase("restore-kv", kv_total);
    if (limits.progress) limits.progress(0, kv_total + plan.state_bytes);
    uint64_t done = 0;
    for (size_t i = 0; i < plan.pages.size();) {
        size_t j = i + 1;
        uint64_t run = plan.pages[i].bytes;
        while (j < plan.pages.size()) {
            const auto& a = plan.pages[j - 1];
            const auto& b = plan.pages[j];
            if (a.layer != b.layer || a.part != b.part || a.fd_index != b.fd_index ||
                b.file_offset != a.file_offset + a.bytes || b.target_offset != a.target_offset + a.bytes ||
                run + b.bytes > (4u << 20))
                break;
            run += b.bytes;
            ++j;
        }
        const auto& first = plan.pages[i];
        if (first.fd_index >= plan.fds.size()) {
            if (status) status->plan_stale = true;
            return fail(error, StoreError::invalid, "plan_stale: page fd index is out of range");
        }
        const int fd = plan.fds[first.fd_index].get();
        if (fd < 0) {
            if (status) status->plan_stale = true;
            return fail(error, StoreError::invalid, "plan_stale: page fd is closed");
        }
        std::vector<uint8_t> buf((size_t) run);
        if (!read_at(fd, first.file_offset, buf.data(), buf.size(), error)) return false;
        uint64_t at = 0;
        for (size_t k = i; k < j; ++k) {
            const auto& op = plan.pages[k];
            if (op.hash64 && session_hash64(buf.data() + at, (size_t) op.bytes,
                                            kSeedSegment ^ (op.layer * 5 + op.part)) != op.hash64) {
                if (status) { status->error = StoreError::invalid; status->corrupt = true; }
                return fail(error, StoreError::invalid, "restored page checksum mismatch");
            }
            ConversationBuffer& b = *kv_buffer(tmp.kv[op.layer], op.part);
            if (!b.visit((size_t) op.target_offset, (size_t) op.bytes, [&](uint8_t* p, size_t c, size_t) {
                    std::memcpy(p, buf.data() + at, c); return true;
                }))
                return fail(error, StoreError::invalid, "restored page target out of range");
            at += op.bytes;
        }
        done += run;
        if (io) { io->payload_bytes_read += run; ++io->files_opened; }
        if (limits.progress) limits.progress(done, kv_total + plan.state_bytes);
        progress_beat();   // one 4 MiB page run read and materialized (full or streamed restore)
        i = j;
    }
    for (size_t i = 0; i < plan.layers.size(); ++i) zero_tail(tmp.kv[i], plan.layers[i], plan.restore_tokens);
    if (plan.state_tokens) {
        if (plan.state_fd >= plan.fds.size()) {
            if (status) status->plan_stale = true;
            return fail(error, StoreError::invalid, "plan_stale: state fd index is out of range");
        }
        StateHeader sh;
        if (!read_state_header_by_fd(plan.fds[plan.state_fd].get(), sh, error)) {
            if (status) { status->error = StoreError::invalid; status->corrupt = false; }
            error = "state_target_failed: state header unreadable";
            return false;
        }
        if (limits.phase) limits.phase("restore-state", plan.state_bytes);
        std::vector<uint8_t> payload;
        if (!read_state_payload_fd(plan.fds[plan.state_fd].get(), sh, payload, io, error)) {
            if (status) { status->error = StoreError::invalid; status->corrupt = false; }
            error = "state_target_failed: " + error;
            return false;
        }
        if (limits.progress) limits.progress(kv_total + plan.state_bytes, kv_total + plan.state_bytes);
        if (sh.token_count != plan.restore_tokens || sh.token_chain_hash != plan.token_chain_hash ||
            sh.kv_chain_id != plan.kv_chain_id) {
            if (status) { status->error = StoreError::invalid; status->corrupt = false; }
            return fail(error, StoreError::invalid, "state_target_failed: state does not match the restore plan");
        }
        if (!decode_state_payload(payload, sh, tmp.live)) {
            if (status) { status->error = StoreError::invalid; status->corrupt = false; }
            return fail(error, StoreError::invalid, "state_target_failed: state payload layout mismatch");
        }
        tmp.live.ids = plan.ids;
        tmp.live.imgs = plan.images;
        tmp.live.used = sh.used;
        size_t indexed_index = 0;
        const uint64_t row = plan.restore_tokens / (uint64_t) plan.layers[0].page_size;
        for (size_t i = 0; i < plan.layers.size(); ++i) {
            if (!plan.layers[i].indexed) continue;
            const uint64_t rb = plan.layers[i].row_bytes;
            const size_t off = indexed_index * (size_t) rb;
            if (off + rb > tmp.live.dead.size())
                return fail(error, StoreError::invalid, "state dead array is shorter than the indexed layer count");
            ConversationBuffer& b = tmp.kv[i].pooled;
            if (!b.visit((size_t) (row * rb), (size_t) rb, [&](uint8_t* p, size_t c, size_t) {
                    std::memcpy(p, tmp.live.dead.data() + off, c); return true;
                }))
                return fail(error, StoreError::invalid, "dead row target out of range");
            ++indexed_index;
        }
    } else {
        tmp.live.ids = plan.ids;
        tmp.live.imgs = plan.images;
    }
    if (plan.exact_state && plan.restore_tokens == plan.head_tokens)
        tmp.checkpoints.push_back(tmp.live);
    image = std::move(tmp);
    return true;
}
namespace {
// C3 common: the plan's identity into a fresh meta (no K/V image).
void plan_meta(const RestorePlan& plan, SavedConversation& meta) {
    meta = {};
    meta.geometry = plan.geometry;
    meta.layer_lo = plan.layer_lo;
    meta.layer_hi = plan.layer_hi;
    meta.cvec = plan.cvec;
#ifdef STRATA_WITH_LOOP
    meta.loop_key = plan.loop_key;
#endif
    meta.live.ids = plan.ids;
    meta.live.imgs = plan.images;
}

// C3 common: read and decode the plan's running state into meta.live.  This is the only allocation a streamed
// restore makes besides the 4 MiB run (a state blob is ~132 MB at 1M), and it is the same code path the full
// restore uses.  No K/V page is touched here.
bool plan_state_into(const RestorePlan& plan, const SessionReadLimits& limits, SavedConversation& meta, IoStats* io,
                     std::string& error, StoreStatus* status) {
    if (!plan.state_tokens) return true;
    if (plan.state_fd >= plan.fds.size()) {
        if (status) status->plan_stale = true;
        return fail(error, StoreError::invalid, "plan_stale: state fd index is out of range");
    }
    StateHeader sh;
    if (!read_state_header_by_fd(plan.fds[plan.state_fd].get(), sh, error)) {
        if (status) { status->error = StoreError::invalid; status->corrupt = false; }
        error = "state_target_failed: state header unreadable";
        return false;
    }
    if (limits.phase) limits.phase("restore-state", plan.state_bytes);
    std::vector<uint8_t> payload;
    if (!read_state_payload_fd(plan.fds[plan.state_fd].get(), sh, payload, io, error)) {
        if (status) { status->error = StoreError::invalid; status->corrupt = false; }
        error = "state_target_failed: " + error;
        return false;
    }
    if (sh.token_count != plan.restore_tokens || sh.token_chain_hash != plan.token_chain_hash ||
        sh.kv_chain_id != plan.kv_chain_id) {
        if (status) { status->error = StoreError::invalid; status->corrupt = false; }
        return fail(error, StoreError::invalid, "state_target_failed: state does not match the restore plan");
    }
    if (!decode_state_payload(payload, sh, meta.live)) {
        if (status) { status->error = StoreError::invalid; status->corrupt = false; }
        return fail(error, StoreError::invalid, "state_target_failed: state payload layout mismatch");
    }
    meta.live.ids = plan.ids;
    meta.live.imgs = plan.images;
    meta.live.used = sh.used;
    return true;
}
}  // namespace

bool store_restore_state(const RestorePlan& plan, const SessionReadLimits& limits, SavedConversation& meta,
                         IoStats* io, std::string& error, StoreStatus* status) {
    error.clear();
    StatusOnError status_guard{status, error};
    plan_meta(plan, meta);
    if (!plan_state_into(plan, limits, meta, io, error, status)) return false;
    if (plan.exact_state && plan.restore_tokens == plan.head_tokens) meta.checkpoints.push_back(meta.live);
    return true;
}

bool store_restore_plan_streamed(const RestorePlan& plan, const SessionReadLimits& limits, const RestoreSink& sink,
                                 SavedConversation& meta, IoStats* io, std::string& error, StoreStatus* status) {
    error.clear();
    StatusOnError status_guard{status, error};
    try {
    if (plan.plan_stale) {
        if (status) status->plan_stale = true;
        return fail(error, StoreError::invalid, "plan_stale: planned fd set is incomplete");
    }
    if (!sink.write || !sink.zero) return fail(error, StoreError::invalid, "streamed restore has no sink");
    // The caller already decoded the branch's lower checkpoints and the store bound; plan_meta resets the rest,
    // so keep both.  Losing meta.store would clear live_store after the restore and make the next park write a
    // fresh base instead of appending to the same store (the 1M/16 GB design depends on the append).
    std::vector<ConversationCheckpoint> lower = std::move(meta.checkpoints);
    strata::core::StoreProvenance keep_store = std::move(meta.store);
    const bool keep_trusted = meta.store_trusted;
    plan_meta(plan, meta);
    meta.checkpoints = std::move(lower);
    meta.store = std::move(keep_store);
    meta.store_trusted = keep_trusted;
    const uint64_t kv_total = plan.payload_bytes;
    if (limits.phase) limits.phase("restore-kv", kv_total);
    if (limits.progress) limits.progress(0, kv_total + plan.state_bytes);
    uint64_t done = 0;
    for (size_t i = 0; i < plan.pages.size();) {
        size_t j = i + 1;
        uint64_t run = plan.pages[i].bytes;
        while (j < plan.pages.size()) {
            const auto& a = plan.pages[j - 1];
            const auto& b = plan.pages[j];
            if (a.layer != b.layer || a.part != b.part || a.fd_index != b.fd_index ||
                b.file_offset != a.file_offset + a.bytes || b.target_offset != a.target_offset + a.bytes ||
                run + b.bytes > (4u << 20))
                break;
            run += b.bytes;
            ++j;
        }
        const auto& first = plan.pages[i];
        if (first.fd_index >= plan.fds.size()) {
            if (status) status->plan_stale = true;
            return fail(error, StoreError::invalid, "plan_stale: page fd index is out of range");
        }
        const int fd = plan.fds[first.fd_index].get();
        if (fd < 0) {
            if (status) status->plan_stale = true;
            return fail(error, StoreError::invalid, "plan_stale: page fd is closed");
        }
        std::vector<uint8_t> buf((size_t) run);
        if (!read_at(fd, first.file_offset, buf.data(), buf.size(), error)) return false;
        uint64_t at = 0;
        for (size_t k = i; k < j; ++k) {
            const auto& op = plan.pages[k];
            if (op.hash64 && session_hash64(buf.data() + at, (size_t) op.bytes,
                                            kSeedSegment ^ (op.layer * 5 + op.part)) != op.hash64) {
                if (status) { status->error = StoreError::invalid; status->corrupt = true; }
                return fail(error, StoreError::invalid, "restored page checksum mismatch");
            }
            if (!sink.write(op.layer, op.part, op.target_offset, buf.data() + at, (size_t) op.bytes)) {
                if (status) status->error = StoreError::invalid;
                return fail(error, StoreError::invalid, "restored page target out of range");
            }
            at += op.bytes;
        }
        done += run;
        if (io) { io->payload_bytes_read += run; ++io->files_opened; }
        if (limits.progress) limits.progress(done, kv_total + plan.state_bytes);
        progress_beat();   // one 4 MiB page run read and materialized (full or streamed restore)
        i = j;
    }
    // The cells past the restored tokens in the last page: zeroed through the sink exactly where the full image
    // would have zeroed them (never left holding the outgoing conversation's bytes).
    for (size_t i = 0; i < plan.layers.size(); ++i) {
        const auto& l = plan.layers[i];
        const uint64_t page = (uint64_t) l.page_size;
        const uint64_t rem = plan.restore_tokens % page;
        if (!rem) continue;
        const uint64_t last_page = plan.restore_tokens / page;
        for (uint32_t p = 0; p < 4; ++p) {
            if (!l.page_bytes[p] || !l.heads) continue;
            const uint64_t per_head_page = l.page_bytes[p] / (uint64_t) l.heads;
            const uint64_t per_head_cell = l.bytes_per_cell[p] / (uint64_t) l.heads;
            for (int64_t h = 0; h < l.heads; ++h) {
                const uint64_t off = last_page * l.page_bytes[p] + (uint64_t) h * per_head_page +
                                     rem * per_head_cell;
                if (!sink.zero((uint32_t) i, p, off, (size_t) ((page - rem) * per_head_cell))) {
                    if (status) status->error = StoreError::invalid;
                    return fail(error, StoreError::invalid, "restored page target out of range");
                }
            }
        }
    }
    if (!plan_state_into(plan, limits, meta, io, error, status)) return false;
    if (limits.progress) limits.progress(kv_total + plan.state_bytes, kv_total + plan.state_bytes);
    // The state-backed live checkpoint, at the exact head or at a lower anchor: take_serial() materializes it the
    // same way (a non-head restore is still an addressable checkpoint for the next prompt).  Dedup by token count
    // against the lower checkpoints the caller already decoded.
    if (plan.state_tokens && !meta.live.ids.empty()) {
        bool have = false;
        for (const auto& c : meta.checkpoints) if (c.ids.size() == meta.live.ids.size()) { have = true; break; }
        if (!have) meta.checkpoints.push_back(meta.live);
    }
    return true;
    } catch (const std::bad_alloc&) {
        // Pages may already have reached the live pools; the caller treats this as FATAL and never decodes.  The
        // store is read-only and keeps its head.
        if (status) status->error = StoreError::memory;
        error = "streamed restore out of memory; a partial restore must not be decoded from";
        return false;
    }
}

bool store_restore(const std::string& path, const StoreIdentity& identity, uint64_t target_tokens, bool exact_only,
                   const SessionReadLimits& limits, SavedConversation& image, RestorePlan* plan_out, IoStats* io,
                   std::string& error, StoreStatus* status, StoreId branch) {
    error.clear();
    if (status) *status = StoreStatus{};
    uint64_t request = target_tokens;
    bool cold = false;
    for (int attempt = 0; attempt < 32; ++attempt) {
        RestorePlan plan;
        bool ok = store_plan_restore(path, identity, cold ? 0 : request, limits, plan, error, status, branch, cold);
        if (!ok && status && status->plan_stale) {
            if (status) { status->error = StoreError::none; status->plan_stale = false; }
            ok = store_plan_restore(path, identity, cold ? 0 : request, limits, plan, error, status, branch, cold);
        }
        if (!ok) return false;
        if (plan.plan_stale) {
            if (status) status->plan_stale = true;
            return fail(error, StoreError::invalid, "plan_stale after re-plan");
        }
        if (exact_only && !plan.exact_state) {
            if (status) status->error = StoreError::invalid;
            return fail(error, StoreError::invalid, "target has no exact state (cold anchor only)");
        }
        if (store_restore_plan(plan, limits, image, io, error, status)) {
            if (plan_out) *plan_out = plan;
            return true;
        }
        if (status && status->corrupt) return false;
        if (exact_only) return false;
        // A missing/corrupt state blob is a per-target failure: try the next lower valid state anchor, then cold 0.
        if (error.rfind("state_target_failed", 0) != 0) return false;
        uint64_t lower = 0;
        bool found = false;
        for (const auto& c : plan.checkpoints) {
            if (!c.has_state || c.tokens >= plan.restore_tokens) continue;
            if (!found || c.tokens > lower) { lower = c.tokens; found = true; }
        }
        if (!found && plan.restore_tokens == 0) return false;
        if (found) { request = lower; cold = false; }
        else { request = 0; cold = true; }
        if (status) {
            status->error = StoreError::none;
            status->corrupt = false;
            status->plan_stale = false;
        }
    }
    return fail(error, StoreError::invalid, "state target fallback did not converge");
}

// ---- GC / usage ------------------------------------------------------------------------------------------
bool collect_roots(const std::string& dir, std::set<std::string>& roots, std::string& error) {
    roots.clear();
    roots.insert("head");
    roots.insert(".lock");
    roots.insert(".wlock");
    roots.insert("intent");
    HeadSlot active, previous;
    int active_index = -1;
    if (!read_head(dir, active, previous, active_index, error))
        return fail(error, StoreError::invalid, "GC_ROOT_PARSE_FAILED: head");
    HeadSlot slots[2] = {active, previous};
    bool any = false;
    for (const auto& slot : slots) {
        if (!slot.valid) continue;
        Manifest m;
        if (!read_manifest_slot(dir, slot, m, error))
            return fail(error, StoreError::invalid, "GC_ROOT_PARSE_FAILED: manifest " + manifest_name(slot.manifest_generation));
        any = true;
        roots.insert(manifest_name(m.generation));
        if (m.base.present) roots.insert(m.base.name);
        for (const auto& b : m.branches) {
            roots.insert(branch_log_name(b.id));
            std::vector<LogEntry> entries;
            uint64_t file_bytes = 0;
            if (!read_log(dir, b, entries, file_bytes, error))
                return fail(error, StoreError::invalid,
                            "GC_ROOT_PARSE_FAILED: branch log " + branch_log_name(b.id));
            for (const auto& x : entries) {
                if (!x.segment.zero()) roots.insert(segment_name(x.segment));
                if (!x.povr_id.zero()) roots.insert(povr_name(x.povr_id));
            }
            for (const auto& c : b.checkpoints) if (!c.state_id.zero()) roots.insert(state_name(c.state_id));
        }
        for (const auto& st : m.states) roots.insert(state_name(st.id));
    }
    if (!any) return fail(error, StoreError::invalid, "GC_ROOT_PARSE_FAILED: no valid head slot");
    return true;
}
bool gc_locked(const std::string& dir, const GcOptions& options, GcResult& out, std::string& error) {
    out = {};
    if (!path_exists(dir + "/head")) return true;
    std::set<std::string> roots;
    if (!collect_roots(dir, roots, error)) {
        out.skipped = true;
        if (error.rfind("GC_ROOT_PARSE_FAILED", 0) != 0) error = "GC_ROOT_PARSE_FAILED: " + error;
        return true;   // delete nothing; the store may still serve from a valid slot
    }
    const uint64_t now = now_seconds();
    for (const auto& name : list_dir(dir)) {
        if (name == "head" || name == ".lock" || name == ".wlock") continue;
        const std::string path = dir + "/" + name;
        struct stat st{};
        if (!path_regular(path, &st)) continue;
        bool remove = false;
        if (name == "intent" || name.rfind(".tmp-", 0) == 0) {
            const uint64_t age = now > (uint64_t) st.st_mtim.tv_sec ? now - (uint64_t) st.st_mtim.tv_sec : 0;
            if (age >= options.temp_grace_seconds) { remove = true; }
        } else if ((name.rfind("manifest.", 0) == 0 || name.rfind("s-", 0) == 0 ||
                    name.rfind("st-", 0) == 0 || name.rfind("b-", 0) == 0 ||
                    name.rfind("p-", 0) == 0 || name.rfind("base-v1.", 0) == 0) && !roots.count(name)) {
            remove = true;
        }
        if (!remove || options.dry_run) continue;
        if (options.fault) {
            const int e = options.fault("gc_unlink");
            if (e) return fail_errno(error, "injected gc_unlink", e);
        }
        const uint64_t bytes = (uint64_t) st.st_size;
        if (::unlink(path.c_str()) != 0) return fail_errno(error, "unlink orphan", errno);
        ++out.files_deleted;
        out.bytes_reclaimed += bytes;
        if (name.rfind("manifest.", 0) == 0) ++out.manifests_deleted;
        if (name.rfind(".tmp-", 0) == 0) ++out.temps_deleted;
    }
    return true;
}
bool store_gc(const std::string& path, const StoreIdentity& identity, const GcOptions& options, GcResult& out,
              std::string& error) {
    out = {};
    { std::string guard; if (store_root_forbidden(path, guard)) return fail(error, StoreError::invalid, guard); }
    const std::string dir = store_directory(path);
    if (!path_dir(dir)) return true;
    Lock wlock;
    if (!wlock.acquire(dir, true, error, ".wlock")) return false;
    Lock lock;
    if (!lock.acquire(dir, true, error, ".lock")) return false;
    (void) identity;
    return gc_locked(dir, options, out, error);
}

bool store_drop_branch(const std::string& path, const StoreIdentity& identity, StoreId branch,
                       const DropBranchOptions& options, DropBranchResult& out, std::string& error,
                       StoreStatus* status) {
    out = {};
    if (branch.zero()) return fail(error, StoreError::invalid, "BRANCH_DEFAULT_DROP: zero branch id");
    { std::string guard; if (store_root_forbidden(path, guard)) return fail(error, StoreError::invalid, guard); }
    const std::string dir = store_directory(path);
    if (!path_dir(dir)) return fail(error, StoreError::invalid, "store does not exist");
    Lock wlock;
    if (!wlock.acquire(dir, true, error, ".wlock")) return false;
    Lock lock;
    if (!lock.acquire(dir, true, error, ".lock")) return false;
    Loaded s;
    if (!load_store(dir, identity, true, s, error, status)) return false;
    if (!s.exists) return fail(error, StoreError::invalid, "store has no head");
    Manifest m = s.manifest;
    size_t idx = SIZE_MAX;
    for (size_t i = 0; i < m.branches.size(); ++i) if (m.branches[i].id == branch) { idx = i; break; }
    if (idx == SIZE_MAX) return fail(error, StoreError::invalid, "branch not found");
    if (m.branches[idx].flags & kPinnedBranch)
        return fail(error, StoreError::invalid, "pinned branch cannot be dropped");
    size_t new_default = m.default_branch;
    if (idx == m.default_branch) {
        if (options.new_default.zero())
            return fail(error, StoreError::invalid, "BRANCH_DEFAULT_DROP: the default branch needs new_default");
        size_t nd = SIZE_MAX;
        for (size_t i = 0; i < m.branches.size(); ++i)
            if (i != idx && m.branches[i].id == options.new_default) { nd = i; break; }
        if (nd == SIZE_MAX) return fail(error, StoreError::invalid, "new_default is not another branch");
        if (m.branches[nd].flags & kPinnedBranch)
            return fail(error, StoreError::invalid, "new_default is pinned");
        new_default = nd;
    }
    out.inherited_log_bytes = m.branches[idx].log_bytes;
    out.branch_count = (uint32_t) m.branches.size() - 1;
    out.default_branch = m.branches[new_default].id;
    if (options.dry_run) return true;
    // Remove the branch record only.  Its log/segments/state files stay as GC roots in the previous head slot
    // until both slots drop this generation; GC then unlinks only the unreachable files.
    if (new_default > idx) --new_default;
    m.branches.erase(m.branches.begin() + (std::ptrdiff_t) idx);
    if (m.branches.empty()) return fail(error, StoreError::invalid, "cannot drop the last branch");
    m.default_branch = (uint32_t) new_default;
    bool published = false;
    if (!commit_manifest(dir, m, nullptr, published, status, error)) return false;
    out.dropped = true;
    out.branch_count = (uint32_t) m.branches.size();
    out.default_branch = m.default_rec().id;
    return true;
}

bool store_usage(const std::string& path, const StoreIdentity& identity, Usage& out, std::string& error) {
    out = {};
    { std::string guard; if (store_root_forbidden(path, guard)) return fail(error, StoreError::invalid, guard); }
    const std::string dir = store_directory(path);
    if (!path_dir(dir)) return true;
    Lock lock;
    if (!lock.acquire(dir, false, error)) return false;
    (void) identity;
    std::set<std::string> roots;
    if (!collect_roots(dir, roots, error)) return false;
    HeadSlot active, previous;
    int active_index = -1;
    if (!read_head(dir, active, previous, active_index, error)) return false;
    Manifest am;
    if (!read_manifest_slot(dir, active, am, error)) {
        if (!previous.valid || !read_manifest_slot(dir, previous, am, error)) return false;
    }
    out.manifest_version = am.version;
    out.branch_count = (uint32_t) am.branches.size();
    for (const auto& name : list_dir(dir)) {
        const std::string p = dir + "/" + name;
        struct stat st{};
        if (!path_regular(p, &st)) continue;
        if (name == ".lock" || name == ".wlock") continue;
        const uint64_t bytes = (uint64_t) st.st_size;
        out.physical_bytes += bytes;
        if (name.rfind(".tmp-", 0) == 0) { out.temp_bytes += bytes; continue; }
        if (!roots.count(name)) { out.orphan_bytes += bytes; continue; }
        out.reachable_bytes += bytes;
        if (name.rfind("manifest.", 0) == 0) { out.meta_bytes += bytes; ++out.manifests; }
        else if (name.rfind("b-", 0) == 0) out.meta_bytes += bytes;
        else if (name.rfind("p-", 0) == 0) out.meta_bytes += bytes;
        else if (name == "intent") out.meta_bytes += bytes;
        else if (name.rfind("base-v1.", 0) == 0) out.kv_base_bytes += bytes;
        else if (name.rfind("st-", 0) == 0) { out.state_bytes += bytes; ++out.states; }
        else if (name.rfind("s-", 0) == 0) { out.kv_bytes += bytes; ++out.segments; }
    }
    return true;
}

}  // namespace strata::core::delta
