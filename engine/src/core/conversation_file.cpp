#include "strata/core/conversation_file.hpp"
#include "conversation_read_ahead.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <unordered_map>
#include <optional>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <stdexcept>
#include <system_error>
#include "session_openzl.hpp"
#ifdef STRATA_SESSION_OPENZL
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/thread_name.hpp"

#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

#endif
#ifdef STRATA_SESSION_SHA256
#include <openssl/evp.h>
#endif
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>
#endif

// Format v1 stores integers and floats as this machine holds them in memory; it is defined as little-endian with
// IEEE-754 floats, so a build where that is not the memory layout is refused rather than writing another format.
static_assert(std::endian::native == std::endian::little, "session files (format v1) are little-endian only");
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559,
              "session files (format v1) need IEEE-754 floats");

namespace strata::core {
namespace {
constexpr char kMagic[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x01'};
constexpr char kOpenZlMagic[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'L', '\x01'};
constexpr char kEnd[8] = {'S', 'T', 'R', 'S', 'E', 'N', 'D', '\x01'};
constexpr uint32_t kVersion = 1;
constexpr size_t kHeader = 64, kTrailer = 16;
constexpr size_t kFrame = SessionReadTarget::block_bytes;
constexpr uint64_t frame_count(uint64_t bytes) { return bytes / kFrame + (bytes % kFrame != 0); }
constexpr uint64_t directory_size(uint64_t payload) { return frame_count(payload) * sizeof(uint32_t) + sizeof(uint64_t); }

// Progress for a transfer: one report after every block that was handed to (or read from) the OS, whatever its size
// - the last, partial block included - so a small file reports too, and each report follows real movement.
class Ticker {
public:
    explicit Ticker(const SessionProgress& fn) : fn_(fn) {}
    void operator()(uint64_t done, uint64_t total) { if (fn_) fn_(done, total); }
private:
    SessionProgress fn_;
};

SessionError errno_kind(int e) {
    switch (e) {
        case ENOSPC:
#ifdef EDQUOT
        case EDQUOT:
#endif
        case EFBIG: return SessionError::storage;
        case ENOMEM: return SessionError::memory;
        default: return SessionError::io;
    }
}

constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull,
                   P4 = 0x85EBCA77C2B2AE63ull, P5 = 0x27D4EB2F165667C5ull;
uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
uint64_t round1(uint64_t acc, uint64_t w) { return rotl(acc + w * P2, 31) * P1; }
uint64_t load64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// ---- file I/O in aligned 16 MiB blocks.  Linux: O_DIRECT when the filesystem takes it (no page cache, so a
// 1.2 GB session neither evicts other files nor is charged to the engine's memory cgroup), buffered I/O otherwise
// (tmpfs, a filesystem that refuses an aligned direct transfer, or STRATA_SESSION_BUFFERED=1).  Windows and other
// systems: ordinary buffered I/O, same blocks.
constexpr size_t kAlign = 4096, kBlock = 16u << 20;
#ifdef _WIN32
struct AlignedFree { void operator()(uint8_t* p) const { _aligned_free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block(size_t size = kBlock) { return Aligned(static_cast<uint8_t*>(_aligned_malloc(size, kAlign))); }
#else
struct AlignedFree { void operator()(uint8_t* p) const { std::free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block(size_t size = kBlock) { return Aligned(static_cast<uint8_t*>(std::aligned_alloc(kAlign, size))); }
#endif

uint64_t random64() {
    std::random_device rd;
    uint64_t r = (uint64_t(rd()) << 32) ^ rd();
    r ^= (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * P1;
#ifdef _WIN32
    r ^= (uint64_t) _getpid() * P2;
#else
    r ^= (uint64_t) ::getpid() * P2;
#endif
    return r;
}

// The temporary name beside the destination: hidden (a leading dot, which the server never accepts as a session
// name), unique, and short enough for any filesystem whatever the destination's length.
std::string temp_name(const std::string& leaf) {
    size_t keep = std::min<size_t>(leaf.size(), 64);
    while (keep > 0 && keep < leaf.size() && (uint8_t(leaf[keep]) & 0xC0) == 0x80) --keep;   // whole UTF-8 chars
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) random64());
    return "." + leaf.substr(0, keep) + "." + hex + ".tmp";
}

// a test's injected failure at `step`: its errno value (0 = none)
int injected(const std::function<int(const char*)>* fault, const char* step) {
    return fault && *fault ? (*fault)(step) : 0;
}

bool split_path(const std::string& path, std::string& dir, std::string& leaf, std::string& error) {
    const size_t cut = path.find_last_of(
#ifdef _WIN32
        "/\\"
#else
        "/"
#endif
    );
    dir = cut == std::string::npos ? std::string() : path.substr(0, cut == 0 ? 1 : cut);
    leaf = cut == std::string::npos ? path : path.substr(cut + 1);
    if (leaf.empty() || leaf == "." || leaf == "..") { error = "session file: " + path + " names no file"; return false; }
    return true;
}

#ifdef _WIN32
// paths reach the engine as UTF-8 (the server writes its commands as UTF-8); invalid UTF-8 is refused, not replaced
bool wide(const std::string& s, std::wstring& w) {
    w.clear();
    if (s.empty()) return true;
    if (s.size() > (size_t) INT_MAX) return false;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return false;
    w.assign((size_t) n, L'\0');
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), w.data(), n) == n;
}

SessionError win_kind(DWORD code) {
    switch (code) {
        case ERROR_DISK_FULL: case ERROR_HANDLE_DISK_FULL: case ERROR_FILE_TOO_LARGE: return SessionError::storage;
        case ERROR_NOT_ENOUGH_MEMORY: case ERROR_OUTOFMEMORY: return SessionError::memory;
        default: return SessionError::io;
    }
}

std::string last_error(DWORD code = GetLastError()) {
    char msg[256] = {};
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, msg,
                                   sizeof msg, nullptr);
    std::string s(msg, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) s.pop_back();
    return s.empty() ? "error " + std::to_string(code) : s;
}

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (CREATE_NEW: never an existing file or link)
    bool create_new(const std::wstring& path) {
        h_ = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        return true;
    }
    // a session to restore: the name itself is opened, never what a link or reparse point there points to; it must be
    // an ordinary disk file with one name
    bool open_session(const std::string& path, uint64_t& size, bool = true) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h_, &info)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) { refused_ = true; error_ = "a link or reparse point, not a file"; return false; }
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || GetFileType(h_) != FILE_TYPE_DISK) {
            refused_ = true;
            error_ = "not a regular file";
            return false;
        }
        if (info.nNumberOfLinks != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        size = (uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                         nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            const DWORD code = GetLastError();
            missing_ = code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND;
            kind_ = win_kind(code); error_ = last_error(code);
            return false;
        }
        LARGE_INTEGER s{};
        if (!GetFileSizeEx(h_, &s)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        size = (uint64_t) s.QuadPart;
        return true;
    }
    bool is_open() const { return h_ != INVALID_HANDLE_VALUE; }
    bool direct() const { return false; }
    bool start_read(bool) { LARGE_INTEGER zero{}; return SetFilePointerEx(h_, zero, nullptr, FILE_BEGIN) != 0; }
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            DWORD w = 0;
            const DWORD want = (DWORD) std::min<size_t>(n, size_t(1) << 30);
            if (!WriteFile(h_, p, want, &w, nullptr) || w == 0) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
            p += w; n -= w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        DWORD r = 0;
        if (!ReadFile(h_, p, (DWORD) std::min<size_t>(n, size_t(1) << 30), &r, nullptr)) {
            { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
            return -1;
        }
        return (long long) r;
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) offset;
        if (!SetFilePointerEx(h_, at, nullptr, FILE_BEGIN)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        while (n) {
            const long long r = read_some(p, n);
            if (r <= 0) { if (r == 0) error_ = "file ends early"; return false; }
            p += r; n -= (size_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) n;
        if (SetFilePointerEx(h_, at, nullptr, FILE_BEGIN) && SetEndOfFile(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool sync() {
        if (FlushFileBuffers(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool close() {
        if (h_ == INVALID_HANDLE_VALUE) return true;
        const bool ok = CloseHandle(h_) != 0;
        if (!ok) { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        h_ = INVALID_HANDLE_VALUE;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    SessionError kind_ = SessionError::io;
    bool refused_ = false;
    bool missing_ = false;
    std::string error_;
};

// Where the file is published.  MoveFileExW replaces an existing destination (std::rename does not on Windows); the
// replacement is a rename on one volume, but Windows promises no transaction on every filesystem.  A directory cannot
// be flushed on Windows: the file's data was flushed (FlushFileBuffers) before the move, and the move is write-through.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir, leaf;
        if (!split_path(path, dir, leaf, error)) return false;
        std::wstring wdir, wleaf;
        if (!wide(dir, wdir) || !wide(leaf, wleaf)) { error = "session file: the path is not valid UTF-8"; return false; }
        prefix_ = wdir.empty() ? std::wstring() : (wdir.back() == L'\\' || wdir.back() == L'/' ? wdir : wdir + L"\\");
        final_ = prefix_ + wleaf;
        leaf_ = leaf;
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            std::wstring name;
            wide(temp_name(leaf_), name);
            temp_ = prefix_ + name;
            if (f.create_new(temp_)) { own_ = true; return true; }
            if (GetLastError() != ERROR_FILE_EXISTS && GetLastError() != ERROR_ALREADY_EXISTS) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool, SessionStatus& st, const std::function<int(const char*)>* fault) {
        if (const int e = injected(fault, "rename")) { error = std::strerror(e); st.error = errno_kind(e); return false; }
        if (MoveFileExW(temp_.c_str(), final_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            own_ = false;
            st.published = true;
            // Windows has no folder flush; a test can still make this step fail after the move
            if (const int e = injected(fault, "dir_flush")) {
                error = std::string("flushing the directory: ") + std::strerror(e);
                st.error = errno_kind(e);
                return false;
            }
            return true;
        }
        const DWORD c = GetLastError();
        st.error = win_kind(c);
        error = last_error(c);
        return false;
    }
    SessionError kind() const { return SessionError::io; }
    ~Publisher() { if (own_) DeleteFileW(temp_.c_str()); }   // only the temporary file this call created
private:
    std::wstring prefix_, final_, temp_;
    std::string leaf_;
    bool own_ = false;
};

bool free_space(const std::string& path, uint64_t& out) {
    std::wstring w;
    if (!wide(session_free_space_dir(path, true), w)) return false;
    ULARGE_INTEGER avail{};
    if (!GetDiskFreeSpaceExW(w.empty() ? nullptr : w.c_str(), &avail, nullptr, nullptr)) return false;
    out = avail.QuadPart;
    return true;
}
#else
#ifndef O_DIRECT
#define O_DIRECT 0            // not offered by this system: buffered I/O
#endif

bool buffered_forced() {
    const char* e = std::getenv("STRATA_SESSION_BUFFERED");
    return e != nullptr && e[0] == '1';
}

static_assert(sizeof(off_t) >= 8, "session files need 64-bit file offsets (large-file support)");

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (O_CREAT|O_EXCL: never an existing file or link), readable by its owner only
    bool create_new(int dirfd, const std::string& name) {
        fd_ = ::openat(dirfd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        try_direct();
        return true;
    }
    // a session to restore: the name itself is opened, never what a symbolic link there points to; it must be a
    // regular file with one name (no hard link to a file elsewhere).  Checked on the opened descriptor.
    bool open_session(const std::string& path, uint64_t& size, bool direct = true) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);   // NONBLOCK: a FIFO cannot hang
        if (fd_ < 0) {
            refused_ = errno == ELOOP || errno == ENOENT;
            kind_ = errno_kind(errno);
            error_ = errno == ELOOP ? std::string("a symbolic link, not a file") : std::string(std::strerror(errno));
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { refused_ = true; error_ = "not a regular file"; return false; }
        if (st.st_nlink != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0) ::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK);
        size = (uint64_t) st.st_size;
        if (direct) try_direct();
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) { missing_ = errno == ENOENT; kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { error_ = "not a regular file"; return false; }
        size = (uint64_t) st.st_size;
        return true;
    }
    bool is_open() const { return fd_ >= 0; }
    int descriptor() const { return fd_; }
    bool direct() const { return direct_; }
    bool start_read(bool use_direct) {
        if (use_direct) try_direct();
        return true;  // the header and index were read with pread
    }
#ifdef STRATA_SESSION_OPENZL
    bool rewrite_header(const uint8_t* header) {
        if (direct_ && !leave_direct()) { kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        size_t done = 0;
        while (done < kHeader) {
            const ssize_t n = ::pwrite(fd_, header + done, kHeader - done, (off_t) done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                kind_ = n < 0 ? errno_kind(errno) : SessionError::io;
                error_ = n < 0 ? std::strerror(errno) : "short header write";
                return false;
            }
            done += (size_t) n;
        }
        return true;
    }
#endif
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            const ssize_t w = ::write(fd_, p, n);
            if (w < 0 && errno == EINTR) continue;
            // a filesystem that took O_DIRECT at open but refuses this transfer: nothing was written, go buffered
            if (w < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (w <= 0) { kind_ = w < 0 ? errno_kind(errno) : SessionError::io; error_ = w < 0 ? std::strerror(errno) : "short write"; return false; }
            p += w; n -= (size_t) w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        for (;;) {
            const ssize_t r = ::read(fd_, p, n);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (r < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
            return (long long) r;
        }
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        while (n) {
            const ssize_t r = ::pread(fd_, p, n, (off_t) offset);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { kind_ = r < 0 ? errno_kind(errno) : SessionError::io; error_ = r < 0 ? std::strerror(errno) : "file ends early"; return false; }
            p += r; n -= (size_t) r; offset += (uint64_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        if (::ftruncate(fd_, (off_t) n) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool sync() {
        if (::fsync(fd_) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool close() {
        if (fd_ < 0) return true;
        const bool ok = ::close(fd_) == 0;
        if (!ok) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
        fd_ = -1;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    // O_DIRECT is switched on the open descriptor: a filesystem that refuses it (EINVAL, e.g. tmpfs) keeps buffered
    // I/O, and the file is never opened twice
    void try_direct() {
        if (O_DIRECT == 0 || buffered_forced()) return;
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
    bool direct_ = false, missing_ = false, refused_ = false;
    SessionError kind_ = SessionError::io;
    std::string error_;
};

// The destination directory is opened once; the temporary file is created in it exclusively, renamed over the
// final name in the same directory (a symbolic link at the final name is replaced, never written through), and the
// directory is flushed after the rename so the new name survives a power loss.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir;
        if (!split_path(path, dir, leaf_, error)) return false;
        dirfd_ = ::open(dir.empty() ? "." : dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dirfd_ < 0) {
            kind_ = errno_kind(errno);
            error = "session file: cannot open the directory of " + path + ": " + std::strerror(errno);
            return false;
        }
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            temp_ = temp_name(leaf_);
            if (f.create_new(dirfd_, temp_)) { own_ = true; return true; }
            if (errno != EEXIST) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool durable, SessionStatus& st, const std::function<int(const char*)>* fault) {
        int e = injected(fault, "rename");
        if (e || ::renameat(dirfd_, temp_.c_str(), dirfd_, leaf_.c_str()) != 0) {
            if (!e) e = errno;
            error = std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        own_ = false;
        st.published = true;   // the new file is at its name now: a failure below cannot bring the old one back
        if (!durable) return true;
        e = injected(fault, "dir_flush");
        if (!e && ::fsync(dirfd_) != 0) e = errno;
        if (e == EINVAL) { st.dir_flush_unsupported = true; return true; }   // this filesystem cannot flush a folder
        if (e) {
            error = std::string("flushing the directory: ") + std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        return true;
    }
    SessionError kind() const { return kind_; }
    ~Publisher() {
        if (own_) ::unlinkat(dirfd_, temp_.c_str(), 0);   // only the temporary file this call created
        if (dirfd_ >= 0) ::close(dirfd_);
    }
private:
    int dirfd_ = -1;
    std::string leaf_, temp_;
    bool own_ = false;
    SessionError kind_ = SessionError::io;
};

bool free_space(const std::string& path, uint64_t& out) {
    struct statvfs s {};
    if (::statvfs(session_free_space_dir(path, false).c_str(), &s) != 0) return false;
    out = (uint64_t) s.f_bavail * (uint64_t) s.f_frsize;
    return true;
}
#endif

class FileSink {
public:
    explicit FileSink(RawFile& f) : buf_(aligned_block()), f_(f) {}
    bool ok() const { return buf_ != nullptr; }
    std::string error() const {
        if (!buf_) return "out of memory for the write buffer";
        return fault_ ? fault_msg_ : f_.error();
    }
    SessionError kind() const { return buf_ ? (fault_ ? fault_kind_ : f_.kind()) : SessionError::memory; }
    // room in the block for in-place production (avoids a staging copy)
    uint8_t* span(size_t& room) { room = kBlock - used_; return buf_.get() + used_; }
    bool commit(size_t n) { used_ += n; total_ += n; return used_ < kBlock || drain(); }
    bool write(const void* p, size_t n) {
        const uint8_t* s = static_cast<const uint8_t*>(p);
        while (n) {
            size_t room = 0;
            uint8_t* d = span(room);
            const size_t c = std::min(room, n);
            std::memcpy(d, s, c);
            if (!commit(c)) return false;
            s += c; n -= c;
        }
        return true;
    }
    // last block padded to the alignment for direct I/O, then the file cut back to its exact size and flushed
    bool finish(bool durable) {
        if (!f_.is_open()) return false;
        check_cancelled();
        if (!fault_ && used_ && write_fault) fail_with(write_fault);
        if (fault_) { f_.close(); return false; }
        const size_t padded = f_.direct() ? (used_ + kAlign - 1) / kAlign * kAlign : used_;
        std::memset(buf_.get() + used_, 0, padded - used_);
        bool ok = f_.write_all(buf_.get(), padded);
        if (ok && used_ && progress) (*progress)(total_, expected);   // the last, partial block
        ok = ok && (padded == used_ || f_.truncate(total_));
        if (ok && durable && phase) phase("flush", total_);
        if (ok && durable && flush_fault) { fail_with(flush_fault); ok = false; }
        ok = ok && (!durable || f_.sync());
        ok = f_.close() && ok;
        return ok;
    }
    std::optional<Ticker> progress;
    SessionPhase phase;
    std::function<bool()> cancelled;
    uint64_t expected = 0;
    int write_fault = 0, flush_fault = 0;   // tests: errno values injected at the first block write / the file flush
    uint64_t bytes() const { return total_; }
#ifdef STRATA_SESSION_OPENZL
    bool rewrite_header(const uint8_t* header) {
        if (total_ != used_) return f_.rewrite_header(header);
        std::memcpy(buf_.get(), header, kHeader);
        return true;
    }
#endif
    bool check_cancelled() {
        if (!cancelled || !cancelled()) return false;
        fault_ = true;
        fault_kind_ = SessionError::cancelled;
        fault_msg_ = "cancelled";
        return true;
    }
private:
    void fail_with(int e) { fault_ = true; fault_kind_ = errno_kind(e); fault_msg_ = std::strerror(e); }
    bool drain() {
        if (check_cancelled()) return false;
        if (write_fault) { fail_with(write_fault); return false; }
        if (!f_.write_all(buf_.get(), used_)) return false;
        used_ = 0;
        if (progress) (*progress)(total_, expected);
        return true;
    }
    Aligned buf_;
    RawFile& f_;
    bool fault_ = false;
    SessionError fault_kind_ = SessionError::io;
    std::string fault_msg_;
    size_t used_ = 0;
    uint64_t total_ = 0;
};

class FileSource {
public:
    using NextBlock = std::function<bool(const uint8_t*&, size_t&, size_t&, SessionError&, std::string&)>;
    FileSource(RawFile& f, uint64_t size, const SessionReadLimits& limits) : f_(f), limits_(limits) {
#ifdef __linux__
        if (limits.target) async_.emplace(f.descriptor(), size, *limits.target);
        else
#endif
            buf_ = aligned_block();
        expected_ = size;
    }
    FileSource(RawFile& f, const SessionReadLimits& limits, NextBlock next)
        : f_(f), limits_(limits), next_(std::move(next)) {}
    bool ok() const { return asynchronous() || buf_ != nullptr || next_; }
    std::string error() const { return error_; }
    SessionError kind() const { return kind_; }
    bool read(void* p, size_t n) {
        uint8_t* d = static_cast<uint8_t*>(p);
        return visit(n, [&](const uint8_t* src, size_t bytes, size_t) {
            std::memcpy(d, src, bytes);
            d += bytes;
            return true;
        });
    }
    template <class F> bool visit(size_t n, F copy) {
        while (n) {
            if (at_ == have_ && !fill()) return false;
            const size_t c = std::min(n, have_ - at_);
            if (!copy(data_ + at_, c, block_)) {
                error_ = "staging transfer failed";
                kind_ = SessionError::io;
                return false;
            }
            at_ += c;
            n -= c;
        }
        return true;
    }
private:
    bool asynchronous() const {
#ifdef __linux__
        return async_.has_value();
#else
        return false;
#endif
    }
    bool fill() {
        if (limits_.cancelled && limits_.cancelled()) {
            error_ = "cancelled";
            kind_ = SessionError::cancelled;
            return false;
        }
        at_ = have_ = 0;
        if (next_) return next_(data_, have_, block_, kind_, error_);
#ifdef __linux__
        if (async_) {
            if (!async_->next(data_, have_, block_, kind_, error_)) return false;
        } else
#endif
        {
            data_ = buf_.get();
            while (have_ < kBlock) {
                const long long r = f_.read_some(buf_.get() + have_, kBlock - have_);
                if (r < 0) {
                    error_ = f_.error();
                    kind_ = f_.kind();
                    return false;
                }
                if (r == 0) break;
                have_ += (size_t) r;
                if (f_.direct() && have_ % kAlign) break;
            }
            if (!have_) {
                error_ = "truncated snapshot";
                kind_ = SessionError::invalid;
                return false;
            }
        }
        total_ += have_;
        if (limits_.progress) limits_.progress(total_, expected_);
        return true;
    }
    Aligned buf_;
    RawFile& f_;
    const SessionReadLimits& limits_;
    NextBlock next_;
    const uint8_t* data_ = nullptr;
    size_t at_ = 0, have_ = 0, block_ = 0;
    uint64_t total_ = 0, expected_ = 0;
    SessionError kind_ = SessionError::memory;
    std::string error_ = "out of memory for the read buffer";
#ifdef __linux__
    std::optional<ConversationReadAhead> async_;
#endif
};

// The payload is identical in both formats. A OpenZL V1 file stores it as independent
// 4 MiB blocks, followed by their stored lengths, a directory hash, and the V1 trailer.
// A length equal to the expected plain length means the block is stored verbatim.
using session_openzl::Field;

class PayloadSink {
public:
    PayloadSink(FileSink& file, bool openzl, uint64_t payload) : file_(file) {
#ifdef STRATA_SESSION_OPENZL
        if (openzl) {
            plain_.resize(kFrame);
            encoded_.resize(kFrame);
            lengths_.reserve(static_cast<size_t>(frame_count(payload)));
            overhead_ = directory_size(payload);
        }
#else
        (void) openzl;
        (void) payload;
#endif
    }
    uint8_t* span(size_t& room) {
#ifdef STRATA_SESSION_OPENZL
        if (!plain_.empty()) {
            room = kFrame - used_;
            return plain_.data() + used_;
        }
#endif
        return file_.span(room);
    }
    bool commit(size_t n, Field field, size_t offset) {
#ifdef STRATA_SESSION_OPENZL
        if (!plain_.empty()) {
            if (!ranges_.empty() && ranges_.back().field == field &&
                (field == Field::raw || ranges_.back().field_offset + ranges_.back().bytes == offset))
                ranges_.back().bytes += n;
            else
                ranges_.push_back({field, n, offset});
            used_ += n;
            return used_ < kFrame || flush();
        }
#endif
        return file_.commit(n);
    }
    bool write(const void* p, size_t n, Field field = Field::raw, size_t offset = 0) {
#ifdef STRATA_SESSION_OPENZL
        if (!plain_.empty()) {
            auto* src = static_cast<const uint8_t*>(p);
            while (n) {
                size_t room = 0;
                auto* dst = span(room);
                const size_t take = std::min(room, n);
                std::memcpy(dst, src, take);
                if (!commit(take, field, offset)) return false;
                src += take;
                offset += take;
                n -= take;
            }
            return true;
        }
#endif
        return file_.write(p, n);
    }
    bool finish() {
#ifdef STRATA_SESSION_OPENZL
        if (!plain_.empty()) {
            if (used_ && !flush()) return false;
            if (!compressed_) return true;
            const size_t bytes = lengths_.size() * sizeof(lengths_[0]);
            const uint64_t checksum = session_hash64(lengths_.data(), bytes, 0);
            return file_.write(lengths_.data(), bytes) && file_.write(&checksum, sizeof(checksum));
        }
#endif
        return true;
    }
#ifdef STRATA_SESSION_OPENZL
    bool compressed() const { return compressed_; }
#endif
private:
#ifdef STRATA_SESSION_OPENZL
    bool flush() {
        if (file_.check_cancelled()) return false;
        const size_t n = session_openzl::encode({plain_.data(), used_}, ranges_, {encoded_.data(), used_});
        ranges_.clear();
        // Keep V1 until one frame can pay for the directory of the whole file.
        // Raw frames already written are also valid in the compressed layout.
        const bool smaller = n && n < used_ && (compressed_ || used_ - n > overhead_);
        compressed_ |= smaller;
        const size_t stored = smaller ? n : used_;
        lengths_.push_back(static_cast<uint32_t>(stored));
        used_ = 0;
        return file_.write(smaller ? encoded_.data() : plain_.data(), stored);
    }
    std::vector<uint8_t> plain_, encoded_;
    std::vector<uint32_t> lengths_;
    std::vector<session_openzl::Range> ranges_;
    size_t used_ = 0;
    uint64_t overhead_ = 0;
    bool compressed_ = false;
#endif
    FileSink& file_;
};

#ifdef STRATA_SESSION_OPENZL
// The disk reader continues to have I/O in flight while these workers decode
// earlier blocks. Only the parser reuses a slab, after its DMA fence fires.
class OpenZlBlockReader {
public:
    OpenZlBlockReader(FileSource& disk, const std::vector<uint32_t>& lengths, uint64_t payload,
                    const SessionReadLimits& limits, uint64_t file_bytes)
        : disk_(disk), lengths_(lengths), payload_(payload), limits_(limits),
          target_(limits.target), depth_(target_ ? target_->depth : 1), file_bytes_(file_bytes) {}

    void start() {
        if (!target_) plain_.resize(kFrame);
        if (!target_) return;
        size_t count = 4;
        if (const char* env = std::getenv("STRATA_SESSION_DECOMPRESS_WORKERS");
            env && env[0] >= '1' && env[0] <= '8' && !env[1]) count = (size_t) (env[0] - '0');
        count = std::min(count, depth_);
        for (; workers_count_ < count; ++workers_count_) {
            try {
                workers_[workers_count_] = std::thread([this] { decode(); });
            } catch (const std::system_error&) {
                break;  // Any jobs without a worker are decoded inline.
            }
        }
        try {
            feeder_ = std::thread([this] { feed(); });
        } catch (const std::system_error&) {
            // The parser can feed the same bounded queue when no I/O thread is available.
        }
        target_->backend += ", openzl " + std::to_string(workers_count_) + " workers";
    }

    ~OpenZlBlockReader() { stop(); }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        if (feeder_.joinable()) feeder_.join();
        for (auto& worker : workers_) if (worker.joinable()) worker.join();
    }

    bool next(const uint8_t*& data, size_t& bytes, size_t& block, SessionError& kind, std::string& error) {
        if (consumed_ == lengths_.size()) {
            kind = SessionError::invalid;
            error = "truncated OpenZL payload";
            return false;
        }
        if (!consumed_ && !feeder_.joinable()) {
            for (size_t i = 0; i < depth_; ++i)
                if (!submit(i, kind, error)) return false;
        } else if (consumed_ && consumed_ - 1 + depth_ < lengths_.size()) {
            const size_t previous = (consumed_ - 1) % depth_;
            if (target_ && target_->recycle && !target_->recycle(previous)) {
                kind = SessionError::io;
                error = "staging DMA failed";
                return false;
            }
            if (feeder_.joinable()) {
                std::lock_guard<std::mutex> lock(mutex_);
                slots_[previous].done = false;
                ++released_;
                ready_.notify_all();
            } else if (!submit(previous, kind, error)) {
                return false;
            }
        }
        block = consumed_ % depth_;
        const auto& slot = slots_[block];
        if (target_) {
            std::unique_lock<std::mutex> lock(mutex_);
            ready_.wait(lock, [&] { return slot.done || feed_failed_; });
            if (feed_failed_) {
                if (feed_exception_) std::rethrow_exception(feed_exception_);
                kind = feed_kind_;
                error = feed_error_;
                return false;
            }
        }
        if (!slot.ok) {
            kind = SessionError::invalid;
            error = "bad OpenZL block " + std::to_string(consumed_);
            return false;
        }
        data = slot.output;
        bytes = slot.plain;
        consumed_bytes_ += slot.stored;
        ++consumed_;
        if (limits_.progress) limits_.progress(consumed_bytes_, file_bytes_);
        return true;
    }

private:
    struct Slot {
        std::vector<uint8_t> input;
        uint8_t* output = nullptr;
        size_t stored = 0, plain = 0;
        bool done = false, ok = false;
    };
    static bool unpack(Slot& slot) {
        return session_openzl::decode({slot.input.data(), slot.stored}, {slot.output, slot.plain});
    }
    bool submit(size_t i, SessionError& kind, std::string& error) {
        if (submitted_ == lengths_.size()) return true;
        auto& slot = slots_[i];
        slot.output = target_ ? target_->blocks[i] : plain_.data();
        slot.plain = (size_t) std::min<uint64_t>(kFrame, payload_ - submitted_ * uint64_t(kFrame));
        slot.stored = lengths_[submitted_++];
        const bool compressed = slot.stored < slot.plain;
        if (compressed && slot.input.empty()) slot.input.resize(kFrame);
        if (!disk_.read(compressed ? slot.input.data() : slot.output, slot.stored)) {
            kind = disk_.kind();
            error = disk_.error();
            return false;
        }
        if (!compressed || !workers_count_) {
            const bool ok = !compressed || unpack(slot);
            std::lock_guard<std::mutex> lock(mutex_);
            slot.ok = ok;
            slot.done = true;
            ready_.notify_all();
        } else {
            std::lock_guard<std::mutex> lock(mutex_);
            slot.done = false;
            queued_ |= 1u << i;
            ready_.notify_all();
        }
        return true;
    }
    static void place_helper(const char* name) {
        strata::platform::name_this_thread(name);
        // Workers inherit the engine host thread's single CPU at creation.
        strata::aux_cpus::pin_current_thread();
        if (!strata::aux_cpus::enabled()) (void) strata::aux_cpus::place_off_host();
    }
    void feed() {
        place_helper("strata-openzl-io");
        try {
            while (submitted_ < lengths_.size()) {
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    ready_.wait(lock, [&] { return stopping_ || submitted_ - released_ < depth_; });
                    if (stopping_) return;
                }
                if (submit(submitted_ % depth_, feed_kind_, feed_error_)) continue;
                std::lock_guard<std::mutex> lock(mutex_);
                feed_failed_ = true;
                ready_.notify_all();
                return;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            feed_exception_ = std::current_exception();
            feed_failed_ = true;
            ready_.notify_all();
        }
    }
    void decode() {
        place_helper("strata-openzl");
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || queued_; });
            if (stopping_) return;
            const size_t i = (size_t) std::countr_zero(queued_);
            queued_ &= ~(1u << i);
            auto& slot = slots_[i];
            lock.unlock();
            const bool ok = unpack(slot);
            lock.lock();
            slot.ok = ok;
            slot.done = true;
            ready_.notify_all();
        }
    }
    FileSource& disk_;
    const std::vector<uint32_t>& lengths_;
    uint64_t payload_;
    const SessionReadLimits& limits_;
    SessionReadTarget* target_;
    size_t depth_;
    uint64_t file_bytes_;
    std::array<Slot, SessionReadTarget::max_blocks> slots_;
    std::array<std::thread, SessionReadTarget::max_blocks> workers_;
    std::thread feeder_;
    std::vector<uint8_t> plain_;
    std::mutex mutex_;
    std::condition_variable ready_;
    unsigned queued_ = 0;
    size_t workers_count_ = 0, submitted_ = 0, consumed_ = 0, released_ = 0;
    uint64_t consumed_bytes_ = kHeader;
    std::exception_ptr feed_exception_;
    SessionError feed_kind_ = SessionError::io;
    std::string feed_error_;
    bool stopping_ = false, feed_failed_ = false;
};
#endif

// ---- serialization: the same walk counts (f == nullptr) and writes
struct Out {
    PayloadSink* f = nullptr;
    SessionHasher* hash = nullptr;
    uint64_t n = 0;
    bool ok = true, overflow = false;
    void count(uint64_t c) {
        if (c > UINT64_MAX - n) { overflow = true; ok = false; return; }
        n += c;
    }
    void raw(const void* p, size_t c, Field field = Field::raw, size_t offset = 0) {
        count(c);
        if (!f || !ok || !c) return;
        if (hash) hash->update(p, c);
        ok = f->write(p, c, field, offset);
    }
    void u64(uint64_t v) { raw(&v, 8); }
    void i64(int64_t v) { raw(&v, 8); }
    template<class T> void vec(const std::vector<T>& v, Field field) {
        u64(v.size());
        raw(v.data(), v.size() * sizeof(T), field);
    }
    void buffer(const ConversationBuffer& b, Field field) {
        u64(b.size());
        size_t offset = 0;
        b.visit(0, b.size(), [&](const uint8_t* p, size_t c, size_t) {
            raw(p, c, field, offset);
            offset += c;
            return ok;
        });
    }
    // a K/V part pulled from its owner straight into the file block (sizing pass: counted, never read)
    void source(const SessionKvSource& s, size_t part, Field field) {
        const size_t size = s.sizes[part];
        u64(size);
        if (!f) { count(size); return; }
        for (size_t at = 0; at < size && ok;) {
            size_t room = 0;
            uint8_t* d = f->span(room);
            const size_t c = std::min(room, size - at);
            if (!s.read || !s.read(part, at, d, c)) {
                ok = false;
                read_failed = true;
                if (s.error) read_error = s.error();
                return;
            }
            if (hash) hash->update(d, c);
            count(c);
            ok = ok && f->commit(c, field, at);
            at += c;
        }
    }
    bool read_failed = false;
    std::string read_error;
};

void put_kv_header(Out& o, int format, int64_t cells, int64_t heads, int64_t head_dim, int64_t page_size,
                   int64_t pooled_rows, int64_t idx_dim) {
    for (int64_t v : {int64_t(format), cells, heads, head_dim, page_size, pooled_rows, idx_dim}) o.i64(v);
}

void put_checkpoint(Out& o, const ConversationCheckpoint& c) {
    o.vec(c.ids, Field::ids);
    o.u64(c.imgs.size());
    for (const auto& k : c.imgs) { o.i64(k.start); o.u64(k.hash); }
    o.vec(c.gdn, Field::recurrent); o.vec(c.ple, Field::state); o.vec(c.tails, Field::state); o.vec(c.dead, Field::state); o.vec(c.block_pos, Field::ids);
    o.u64(c.used);
}

Field kv_field(int format, int64_t head_dim, size_t part) {
    if (part == 4) return Field::state;
    // STRSESS V1 tags standard and rotated INT8 layouts as 1 and 17.
    if ((format != 1 && format != 17) || head_dim != 256) return Field::raw;
    return part < 2 ? Field::kv : Field::scale;
}

void put_payload(Out& o, const SavedConversation& s, const std::vector<SessionKvSource>* sources = nullptr) {
    for (int64_t g : s.geometry) o.i64(g);
    o.i64(s.layer_lo); o.i64(s.layer_hi); o.u64(s.cvec ? 1 : 0);
    put_checkpoint(o, s.live);
    o.u64(s.checkpoints.size());
    for (const auto& c : s.checkpoints) put_checkpoint(o, c);
#ifdef STRATA_WITH_LOOP
    constexpr uint64_t kLoopKeyMagic = 0x4c4f4f504b455931ull;   // "LOOPKEY1"
#endif
    if (sources) {
        o.u64(sources->size());
        for (const auto& k : *sources) {
            put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
            for (size_t part = 0; part < 5; ++part) o.source(k, part, kv_field(k.format, k.head_dim, part));
        }
#ifdef STRATA_WITH_LOOP
        if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
        return;
    }
    o.u64(s.kv.size());
    for (const auto& k : s.kv) {
        put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
        o.buffer(k.k, kv_field(k.format, k.head_dim, 0)); o.buffer(k.v, kv_field(k.format, k.head_dim, 1)); o.buffer(k.k_scale, kv_field(k.format, k.head_dim, 2)); o.buffer(k.v_scale, kv_field(k.format, k.head_dim, 3)); o.buffer(k.pooled, kv_field(k.format, k.head_dim, 4));
    }
#ifdef STRATA_WITH_LOOP
    if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
}

// ---- parsing: every count is checked against the bytes left and the caller's limits before anything is allocated
struct In {
    FileSource* f;
    SessionHasher hash;
    uint64_t left;
    std::string& error;
    const SessionReadLimits& limits;
    SessionError kind = SessionError::invalid;
    size_t kv_layer = 0;
    bool fail(const std::string& m) { if (error.empty()) error = "session file: " + m; return false; }
    bool raw(void* p, size_t c) {
        if (c > left) return fail("payload ends early");
        if (c && !f->read(p, c)) { kind = f->kind(); return fail("read error: " + f->error()); }
        hash.update(p, c);
        left -= c;
        return true;
    }
    bool u64(uint64_t& v) { return raw(&v, 8); }
    bool i64(int64_t& v) { return raw(&v, 8); }
    // `elem`: the fewest file bytes one element takes; `limit`: the most elements the caller accepts
    bool count(uint64_t& n, size_t elem, uint64_t limit = UINT64_MAX) {
        if (!u64(n)) return false;
        if (elem && n > left / elem) return fail("element count exceeds the payload");
        if (n > limit) return fail("element count " + std::to_string(n) + " exceeds this engine's limit " +
                                   std::to_string(limit));
        if (n > (uint64_t) std::numeric_limits<size_t>::max() / (elem ? elem : 1)) return fail("element count too large");
        return true;
    }
    template<class T> bool vec(std::vector<T>& v, uint64_t limit = UINT64_MAX) {
        uint64_t n = 0;
        if (!count(n, sizeof(T), limit)) return false;
        v.resize((size_t) n);
        return raw(v.data(), (size_t) n * sizeof(T));
    }
    bool transfer(const SessionPart& dest, size_t bytes, uint8_t* retained = nullptr) {
        if (dest.bytes != bytes) return fail("invalid staged part size");
        size_t offset = 0;
        const bool ok = f->visit(bytes, [&](const uint8_t* src, size_t n, size_t block) {
            hash.update(src, n);
            if (retained) std::memcpy(retained + offset, src, n);
            if (dest.data && !limits.target->transfer(dest, offset, src, n, block)) return false;
            offset += n;
            return true;
        });
        if (!ok) { kind = f->kind(); return fail(f->error()); }
        left -= bytes;
        return true;
    }
    bool state_part(const SessionPart& dest, uint64_t limit, std::vector<uint8_t>* retained = nullptr) {
        uint64_t n = 0;
        if (!count(n, 1, limit) || n != dest.bytes) return fail("invalid staged part size");
        if (retained) retained->resize((size_t) n);
        return transfer(dest, (size_t) n, retained ? retained->data() : nullptr);
    }
    bool buffer(ConversationBuffer& b, size_t part) {
        uint64_t n = 0;
        const uint64_t limit = kv_layer < limits.max_kv_bytes.size() ? limits.max_kv_bytes[kv_layer][part] : UINT64_MAX;
        if (!count(n, 1, limit)) return false;
        b = {};
        b.resize((size_t) n);
        return b.visit(0, b.size(), [&](uint8_t* p, size_t c, size_t) { return raw(p, c); });
    }
};

bool get_checkpoint(In& in, ConversationCheckpoint& c, bool live = false) {
    if (!in.vec(c.ids, in.limits.max_tokens)) return false;
    uint64_t n = 0;
    if (!in.count(n, 16, in.limits.max_tokens)) return false;
    c.imgs.resize((size_t) n);
    for (auto& k : c.imgs) if (!in.i64(k.start) || !in.u64(k.hash)) return false;
    const auto& m = in.limits.max_state_bytes;   // byte arrays: element and byte counts are the same
    const auto* target = in.limits.target;
    bool running;
    if (target && !live && target->restore_checkpoint != 0 && target->restore_checkpoint == c.ids.size()) {
        running = in.state_part(target->live_state[0], m[0], &c.gdn) &&
                  in.state_part(target->live_state[1], m[1], &c.ple);
    } else if (target && live && (target->restore_live || target->restore_checkpoint != 0)) {
        auto parts = target->live_state;
        if (!target->restore_live) for (auto& part : parts) part.data = nullptr;
        running = in.state_part(parts[0], m[0]) && in.state_part(parts[1], m[1]);
    } else {
        running = in.vec(c.gdn, m[0]) && in.vec(c.ple, m[1]);
    }
    return running && in.vec(c.tails, m[2]) && in.vec(c.dead, m[3]) &&
           in.vec(c.block_pos, m[4]) && in.u64(c.used);
}

bool get_payload(In& in, SavedConversation& s) {
    for (auto& g : s.geometry) if (!in.i64(g)) return false;
    // checked before any state array is read: a file of another geometry allocates nothing
    if (in.limits.geometry && *in.limits.geometry != s.geometry)
        return in.fail("saved with another model geometry than this runtime's");
    uint64_t cvec = 0;
    if (!in.i64(s.layer_lo) || !in.i64(s.layer_hi) || !in.u64(cvec)) return false;
    if (in.limits.layer_range &&
        (in.limits.layer_range->first != s.layer_lo || in.limits.layer_range->second != s.layer_hi))
        return in.fail("saved with another layer range than this runtime's");
    if (cvec > 1) return in.fail("invalid cvec flag");
    s.cvec = cvec == 1;
    if (!get_checkpoint(in, s.live, true)) return false;
    uint64_t n = 0;
    // a checkpoint is at least 8 counts + used = 72 bytes; a K/V layer at least 7 + 5 = 96
    if (!in.count(n, 72, in.limits.max_checkpoints)) return false;
    s.checkpoints.resize((size_t) n);
    for (auto& c : s.checkpoints) if (!get_checkpoint(in, c)) return false;
    if (!in.count(n, 96, in.limits.max_kv_layers)) return false;
    s.kv.resize((size_t) n);
    for (auto& k : s.kv) {
        in.kv_layer = (size_t) (&k - s.kv.data());
        int64_t format = 0;
        if (!in.i64(format) || !in.i64(k.cells) || !in.i64(k.heads) || !in.i64(k.head_dim) ||
            !in.i64(k.page_size) || !in.i64(k.pooled_rows) || !in.i64(k.idx_dim)) return false;
        if (format < INT32_MIN || format > INT32_MAX) return in.fail("invalid K/V format");
        k.format = (int) format;
        if (in.limits.target && in.limits.target->kv) {
            std::array<SessionPart, 5> parts{};
            if (!in.limits.target->kv(in.kv_layer, s.live.ids.size(), k, parts))
                return in.fail("invalid staged K/V layout");
            for (size_t part = 0; part < parts.size(); ++part) {
                const uint64_t limit = in.kv_layer < in.limits.max_kv_bytes.size() ?
                    in.limits.max_kv_bytes[in.kv_layer][part] : parts[part].bytes;
                if (!in.state_part(parts[part], limit)) return false;
            }
        } else if (!in.buffer(k.k, 0) || !in.buffer(k.v, 1) || !in.buffer(k.k_scale, 2) || !in.buffer(k.v_scale, 3) ||
                   !in.buffer(k.pooled, 4)) return false;
    }
#ifdef STRATA_WITH_LOOP
    s.loop_key = 0;
    if (in.left == 16) {
        uint64_t magic = 0, lk = 0;
        if (!in.u64(magic) || !in.u64(lk)) return false;
        if (magic != 0x4c4f4f504b455931ull) return in.fail("invalid trailing payload bytes");
        s.loop_key = lk;
    }
#endif
    return true;
}

bool has_stage_parts(const SavedConversation& s) {
    if (!s.live.stage_parts.empty()) return true;
    for (const auto& c : s.checkpoints) if (!c.stage_parts.empty()) return true;
    return false;
}

// V1 persistent spills use the two reserved words for the rest of the manifest digest.
// Explicit SAVE and RESTORE keep the original V1 header with zero reserved words.
// header_hash:u64 (session_hash64 of bytes 0..55, seed 0)
void header_bytes(uint8_t* h, const SessionFileIdentity& id, uint64_t payload, bool openzl) {
    std::memset(h, 0, kHeader);
    std::memcpy(h, openzl ? kOpenZlMagic : kMagic, 8);
    const uint32_t version = kVersion, size = kHeader;
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &size, 4);
    std::memcpy(h + 16, &id.model, 8);
    std::memcpy(h + 24, &id.config, 8);
    std::memcpy(h + 32, &payload, 8);
    std::memcpy(h + 40, id.manifest.data() + 16, 16);
    const uint64_t hh = session_hash64(h, 56, 0);
    std::memcpy(h + 56, &hh, 8);
}
} // namespace

SessionHasher::SessionHasher(uint64_t seed)
    : lane_{seed + P1 + P2, seed + P2, seed, seed - P1}, pending_{} {}

void SessionHasher::block(const uint8_t* p) {
    for (int i = 0; i < 4; ++i) lane_[i] = round1(lane_[i], load64(p + 8 * i));
}

void SessionHasher::update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += n;
    if (npending_) {
        const size_t take = std::min(n, sizeof pending_ - npending_);
        std::memcpy(pending_ + npending_, p, take);
        npending_ += take; p += take; n -= take;
        if (npending_ < sizeof pending_) return;
        block(pending_);
        npending_ = 0;
    }
    for (; n >= 32; p += 32, n -= 32) block(p);
    if (n) std::memcpy(pending_, p, n);
    npending_ = n;
}

uint64_t SessionHasher::digest() const {
    uint64_t h = rotl(lane_[0], 1) + rotl(lane_[1], 7) + rotl(lane_[2], 12) + rotl(lane_[3], 18);
    for (uint64_t l : lane_) { h ^= round1(0, l); h = h * P1 + P4; }
    h += total_;
    size_t i = 0;
    for (; i + 8 <= npending_; i += 8) { h ^= round1(0, load64(pending_ + i)); h = rotl(h, 27) * P1 + P4; }
    for (; i < npending_; ++i) { h ^= pending_[i] * P5; h = rotl(h, 11) * P1; }
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P3; h ^= h >> 32;
    return h;
}

uint64_t session_hash64(const void* data, size_t n, uint64_t seed) {
    SessionHasher h(seed);
    h.update(data, n);
    return h.digest();
}

void SessionIdentityBuilder::field(const std::string& tag, uint8_t type, const void* data, uint64_t n) {
    const uint64_t tn = tag.size();
    update(&tn, 8);
    update(tag.data(), tag.size());
    update(&type, 1);
    update(&n, 8);
    if (n) update(data, (size_t) n);
}
void SessionIdentityBuilder::update(const void* data, size_t n) {
    if (sink_) sink_(data, n);
    else hash_.update(data, n);
}
void SessionIdentityBuilder::str(const std::string& tag, const std::string& v) { field(tag, 's', v.data(), v.size()); }
void SessionIdentityBuilder::i64(const std::string& tag, int64_t v) { field(tag, 'i', &v, 8); }
void SessionIdentityBuilder::u64(const std::string& tag, uint64_t v) { field(tag, 'u', &v, 8); }
void SessionIdentityBuilder::f64(const std::string& tag, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    field(tag, 'f', &bits, 8);
}
void SessionIdentityBuilder::bytes(const std::string& tag, const void* data, size_t n) { field(tag, 'b', data, n); }

static void session_config_fields(SessionIdentityBuilder& b, const SessionConfig& c) {
    b.str("engine", c.engine_version);
    b.str("backend", c.backend);
    b.str("kv", c.kv);
    b.i64("max_context", c.max_context);
    b.i64("kv_resident", c.kv_resident);
    b.i64("mtp_window", c.mtp_window);
    b.i64("kv_rot", c.kv_rot ? 1 : 0);
    b.i64("rope.type", c.rope.type);
    b.f64("rope.freq_base", c.rope.freq_base);
    b.f64("rope.factor", c.rope.factor);
    b.f64("rope.freq_scale", c.rope.freq_scale);
    b.f64("rope.orig_ctx", c.rope.orig_ctx);
    b.f64("rope.ext_factor", c.rope.ext_factor);
    b.f64("rope.attn_factor", c.rope.attn_factor);
    b.f64("rope.beta_fast", c.rope.beta_fast);
    b.f64("rope.beta_slow", c.rope.beta_slow);
    b.u64("cvec", c.cvec);
    b.u64("switches", c.switches.size());
    for (const auto& [name, value] : c.switches) b.i64("switch." + name, value);
}
uint64_t session_config_fingerprint(const SessionConfig& c) {
    SessionIdentityBuilder b(0x434f4e4649473031ull);   // "CONFIG01"
    session_config_fields(b, c);
    return b.digest();
}

const char* session_error_name(SessionError e) {
    switch (e) {
        case SessionError::none: return "none";
        case SessionError::invalid: return "invalid";
        case SessionError::storage: return "storage";
        case SessionError::memory: return "memory";
        case SessionError::io: return "io";
        case SessionError::cancelled: return "cancelled";
    }
    return "io";
}

std::string session_free_space_dir(const std::string& path, bool windows_rules) {
    if (!windows_rules) {
        const size_t cut = path.find_last_of('/');
        if (cut == std::string::npos) return ".";
        return path.substr(0, cut == 0 ? 1 : cut);
    }
    std::string p = path;
    for (char& c : p) if (c == '/') c = '\\';
    const size_t cut = p.find_last_of('\\');
    if (cut == std::string::npos) {
        // "C:chat.bin" (drive-relative): the drive root answers for the same volume
        if (p.size() >= 2 && p[1] == ':') return p.substr(0, 2) + "\\";
        return std::string();   // the current folder
    }
    return p.substr(0, cut + 1);   // with its trailing backslash: "\\server\share\dir\", "C:\"
}

std::vector<SessionModelFile> session_model_inputs(const SessionInputs& in) {
    std::vector<SessionModelFile> f;
    for (size_t i = 0; i < in.native_shards.size(); ++i) f.push_back({"native shard " + std::to_string(i), in.native_shards[i]});
    for (size_t i = 0; i < in.native_dense.size(); ++i) f.push_back({"native dense " + std::to_string(i), in.native_dense[i]});
    for (size_t i = 0; i < in.native_head.size(); ++i) f.push_back({"native head " + std::to_string(i), in.native_head[i]});
    if (!in.embedding.empty()) f.push_back({"embedding", in.embedding});
    if (!in.ple.empty()) f.push_back({"ple", in.ple});
    // the drafter's files come from session_mtp_pack_files below, resolved like the loaders resolve them;
    // nothing is listed here (a directory without dense.bin is an rt directory, not a missing pack file)
    if (!in.pack.empty()) f.push_back({"pack native_experts.txt", in.pack + "/native_experts.txt", true});
    for (const auto& [role, path] : in.experts) f.push_back({role, path});
    return f;
}

std::vector<SessionModelFile> session_mtp_pack_files(const std::string& mtp, const std::string& draft_vocab,
                                                     const std::string& mtp_gguf) {
    std::vector<SessionModelFile> f;
    if (mtp.empty()) return f;   // no drafter loaded (--draft-fallback none clears --mtp): nothing to hash
    std::error_code ec;
    if (!draft_vocab.empty()) f.push_back({"mtp draft_vocab", draft_vocab});   // --mtp-draft-vocab FILE, always the given file
    if (std::filesystem::is_regular_file(mtp, ec)) {   // --mtp names the drafter's GGUF itself: that is the whole drafter.
        f.insert(f.begin(), {"mtp gguf", mtp});
        // its draft-head subset sits in the rt folder beside it (window.cpp reads <gguf dir>/rt/draft_vocab.bin)
        if (draft_vocab.empty()) {
            const std::string beside = (std::filesystem::path(mtp).parent_path() / "rt" / "draft_vocab.bin").string();
            if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
        }
        return f;
    }
    // a directory.  The CUDA/HIP loader (mtp.cpp) reads dense.txt + dense.bin + experts.bin from it; when those are
    // absent it is an rt directory (tools/mtp_rt.py, draft_vocab.bin only) and the Metal engine (window.cpp) opens the
    // GGUF beside it instead - STRATA_METAL_MTP_GGUF, else <parent>/mtp-q2_0.gguf.  Hash what is opened, nothing else.
    const bool pack_dir = std::filesystem::is_regular_file(mtp + "/dense.bin", ec) ||
                          std::filesystem::is_regular_file(mtp + "/experts.bin", ec);
    if (pack_dir) {
        f.push_back({"mtp dense.txt", mtp + "/dense.txt"});
        if (std::filesystem::is_regular_file(mtp + "/dense.bin", ec)) f.push_back({"mtp dense.bin", mtp + "/dense.bin"});
        if (std::filesystem::is_regular_file(mtp + "/experts.bin", ec)) f.push_back({"mtp experts.bin", mtp + "/experts.bin"});
        // the pack folder's own subset, when it has one
        if (draft_vocab.empty() && std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
            f.push_back({"mtp draft_vocab.bin", mtp + "/draft_vocab.bin"});
        return f;
    }
    if (mtp_gguf.empty() && !std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
        return f;   // neither a pack folder nor an rt folder: nothing is opened, and a name that resolves to no
                    // drafter must not kill the fingerprint either
    std::string gguf = mtp_gguf;
    if (gguf.empty()) {   // the same path window.cpp resolves: strip trailing slashes, cut at the last '/'
        std::string d = mtp;
        while (!d.empty() && d.back() == '/') d.pop_back();
        const size_t s = d.rfind('/');
#if defined(_WIN32)
        const size_t w = d.rfind('\\');
        gguf = (w == std::string::npos ? std::string(".") : d.substr(0, w)) + "\\mtp-q2_0.gguf";
        if (s != std::string::npos && (w == std::string::npos || s > w))
            gguf = d.substr(0, s) + "/mtp-q2_0.gguf";
#else
        gguf = (s == std::string::npos ? std::string(".") : d.substr(0, s)) + "/mtp-q2_0.gguf";
#endif
    }
    f.push_back({"mtp gguf", gguf});
    // an rt directory: window.cpp reads the draft head's subset from <gguf dir>/rt/draft_vocab.bin beside the
    // GGUF it opened (its own default when that is absent hashes as nothing); a --mtp-draft-vocab FILE above wins.
    if (draft_vocab.empty()) {
        const std::string beside = (std::filesystem::path(gguf).parent_path() / "rt" / "draft_vocab.bin").string();
        if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
    }
    return f;
}

bool session_model_fingerprint(const std::vector<SessionModelFile>& files, uint64_t& fingerprint, std::string& error,
                               const std::function<void()>& beat) {
    SessionIdentityBuilder h(0x5354524154414d44ull);
    std::vector<uint8_t> buf(1u << 20);
    // a file in several roles is read once; its sample enters the fingerprint under every role
    std::unordered_map<std::string, std::pair<bool, uint64_t>> seen;   // path -> (present, sample digest)
    h.u64("files", files.size());
    for (const auto& file : files) {
        auto it = seen.find(file.path);
        if (it == seen.end()) {
            RawFile f;
            uint64_t size = 0;
            std::pair<bool, uint64_t> d{false, 0};
            if (!f.open_model(file.path, size)) {
                if (!(file.optional && f.missing())) {
                    error = "session fingerprint: " + file.role + " " + file.path + ": " + f.error();
                    return false;
                }
            } else {
                SessionIdentityBuilder one(0x46494c4553414d50ull);   // "FILESAMP"
                one.u64("size", size);
                const uint64_t head = std::min<uint64_t>(size, buf.size());
                if (!f.read_at(0, buf.data(), (size_t) head)) {
                    error = "session fingerprint: reading " + file.path + ": " + f.error();
                    return false;
                }
                one.bytes("head", buf.data(), (size_t) head);
                if (size > buf.size()) {
                    const uint64_t tail = std::min<uint64_t>(size - head, buf.size());
                    if (!f.read_at(size - tail, buf.data(), (size_t) tail)) {
                        error = "session fingerprint: reading " + file.path + ": " + f.error();
                        return false;
                    }
                    one.bytes("tail", buf.data(), (size_t) tail);
                }
                d = {true, one.digest()};
            }
            it = seen.emplace(file.path, d).first;
            if (beat) beat();
        }
        if (!it->second.first) {
            if (!file.optional) { error = "session fingerprint: " + file.role + " " + file.path + " is missing"; return false; }
            h.str("absent", file.role);
            continue;
        }
        h.str("role", file.role);
        h.u64("sample", it->second.second);
    }
    fingerprint = h.digest();
    return true;
}

#ifdef STRATA_SESSION_SHA256
namespace {
using FileStamp = std::array<uint64_t, 7>;
using FileHashes = std::map<FileStamp, SessionDigest>;

bool file_stamp(RawFile& file, FileStamp& stamp) {
    struct stat s {};
    if (::fstat(file.descriptor(), &s) != 0) return false;
    stamp = {(uint64_t) s.st_dev, (uint64_t) s.st_ino, (uint64_t) s.st_size,
             (uint64_t) s.st_mtim.tv_sec, (uint64_t) s.st_mtim.tv_nsec,
             (uint64_t) s.st_ctim.tv_sec, (uint64_t) s.st_ctim.tv_nsec};
    return true;
}

FileHashes load_file_hashes(const std::string& path) {
    if (path.empty()) return {};
    RawFile file;
    uint64_t size = 0;
    constexpr size_t record = sizeof(FileStamp) + sizeof(SessionDigest);
    if (!file.open_session(path, size, false) || size < 12 || size > (uint64_t(16) << 20) ||
        (size - 12) % record != 0) return {};
    std::vector<uint8_t> bytes((size_t) size);
    if (!file.read_at(0, bytes.data(), bytes.size()) || std::memcmp(bytes.data(), "SMH1", 4) != 0) return {};
    if (session_hash64(bytes.data(), bytes.size() - 8, 0) != load64(bytes.data() + bytes.size() - 8)) return {};
    FileHashes hashes;
    for (size_t off = 4; off + record <= bytes.size() - 8; off += record) {
        FileStamp stamp;
        SessionDigest digest;
        std::memcpy(&stamp, bytes.data() + off, sizeof stamp);
        std::memcpy(&digest, bytes.data() + off + sizeof stamp, sizeof digest);
        hashes.emplace(stamp, digest);
    }
    return hashes;
}

void save_file_hashes(const std::string& path, const FileHashes& hashes) {
    std::string bytes = "SMH1";
    for (const auto& [stamp, digest] : hashes) {
        bytes.append((const char*) stamp.data(), sizeof stamp);
        bytes.append((const char*) digest.data(), sizeof digest);
    }
    const uint64_t checksum = session_hash64(bytes.data(), bytes.size(), 0);
    bytes.append((const char*) &checksum, sizeof checksum);
    (void) session_publish_index(path, bytes);
}
} // namespace

SessionDigest session_sha256(const void* data, size_t size) {
    using DigestContext = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;
    // Prefix hashing makes one digest per token. Reuse the thread's context and
    // selected SHA-256 implementation to avoid fetching the provider for each token.
    thread_local DigestContext context(nullptr, EVP_MD_CTX_free);
    const EVP_MD* type = nullptr;
    if (!context) {
        context.reset(EVP_MD_CTX_new());
        type = EVP_sha256();
    }
    SessionDigest digest;
    if (!context || EVP_DigestInit_ex(context.get(), type, nullptr) != 1 ||
        EVP_DigestUpdate(context.get(), data, size) != 1 ||
        EVP_DigestFinal_ex(context.get(), digest.data(), nullptr) != 1) {
        context.reset();
        throw std::runtime_error("SHA-256 unavailable");
    }
    return digest;
}
#endif

bool session_deployment_identity(const std::vector<SessionModelFile>& files, const SessionConfig& config,
                                 SessionFileIdentity& id, std::string& error, const std::string& hash_cache) {
#ifdef STRATA_SESSION_SHA256
    using DigestContext = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;
    try {
        DigestContext manifest(EVP_MD_CTX_new(), EVP_MD_CTX_free);
        DigestContext content(EVP_MD_CTX_new(), EVP_MD_CTX_free);
        if (!manifest || !content || EVP_DigestInit_ex(manifest.get(), EVP_sha256(), nullptr) != 1)
            throw std::runtime_error("SHA-256 initialization failed");
        SessionIdentityBuilder fields(0, [&](const void* p, size_t n) {
            if (EVP_DigestUpdate(manifest.get(), p, n) != 1) throw std::runtime_error("SHA-256 update failed");
        });
        fields.str("schema", "strata-session-v1/nvme-l3-1");
        session_config_fields(fields, config);
        for (const auto& [name, value] : config.deployment) fields.str(name, value);
        fields.u64("files", files.size());
        std::unordered_map<std::string, std::optional<SessionDigest>> seen;
        const auto saved = load_file_hashes(hash_cache);
        FileHashes current;
        std::vector<uint8_t> buffer(4u << 20);
        for (const auto& file : files) {
            auto [it, added] = seen.try_emplace(file.path);
            if (added) {
                RawFile f;
                uint64_t size = 0;
                if (f.open_model(file.path, size)) {
                    FileStamp stamp, after;
                    if (!file_stamp(f, stamp) || stamp[2] != size)
                        throw std::runtime_error(file.role + ": file changed before hashing");
                    auto& digest = it->second.emplace();
                    const auto previous = saved.find(stamp);
                    const auto duplicate = current.find(stamp);
                    if (duplicate != current.end()) digest = duplicate->second;
                    else if (previous != saved.end()) digest = previous->second;
                    else {
                        if (EVP_DigestInit_ex(content.get(), EVP_sha256(), nullptr) != 1)
                            throw std::runtime_error("SHA-256 initialization failed");
                        for (uint64_t offset = 0; offset < size;) {
                            const size_t n = std::min<uint64_t>(buffer.size(), size - offset);
                            if (!f.read_at(offset, buffer.data(), n))
                                throw std::runtime_error(file.role + ": " + f.error());
                            if (EVP_DigestUpdate(content.get(), buffer.data(), n) != 1)
                                throw std::runtime_error("SHA-256 update failed");
                            offset += n;
                        }
                        if (EVP_DigestFinal_ex(content.get(), digest.data(), nullptr) != 1)
                            throw std::runtime_error("SHA-256 finalization failed");
                    }
                    if (!file_stamp(f, after) || after != stamp)
                        throw std::runtime_error(file.role + ": file changed during hashing");
                    current.emplace(stamp, digest);
                } else if (!f.missing() || !file.optional) {
                    throw std::runtime_error(file.role + ": " + f.error());
                }
            }
            if (!it->second && !file.optional) throw std::runtime_error(file.role + ": required input missing");
            fields.str("role", file.role);
            if (it->second) fields.bytes("sha256", it->second->data(), it->second->size());
            else fields.u64("absent", 1);
        }
        if (EVP_DigestFinal_ex(manifest.get(), id.manifest.data(), nullptr) != 1)
            throw std::runtime_error("SHA-256 finalization failed");
        std::memcpy(&id.model, id.manifest.data(), 8);
        std::memcpy(&id.config, id.manifest.data() + 8, 8);
        if (!hash_cache.empty() && current != saved) save_file_hashes(hash_cache, current);
        return true;
    } catch (const std::exception& e) {
        error = std::string("deployment manifest: ") + e.what();
    }
#else
    (void) files; (void) config; (void) id; (void) hash_cache;
    error = "deployment manifest: this build has no SHA-256 backend";
#endif
    return false;
}

namespace {
uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
uint64_t sat_mul(uint64_t a, uint64_t b) { return a && b > UINT64_MAX / a ? UINT64_MAX : a * b; }
} // namespace

uint64_t session_read_max_file_bytes(const SessionReadLimits& l) {
    const uint64_t open = UINT64_MAX;
    if (l.max_tokens == open || l.max_checkpoints == open || l.max_kv_layers == open) return l.max_file_bytes;
    for (uint64_t b : l.max_state_bytes) if (b == open) return l.max_file_bytes;
    if (l.max_kv_bytes.size() < l.max_kv_layers) return l.max_file_bytes;
    // one checkpoint: ids (8 + 4 per token), images (8 + 16 per image), five state arrays (8 + bytes), used (8)
    uint64_t cp = sat_add(16, sat_mul(l.max_tokens, 4 + 16));
    for (uint64_t b : l.max_state_bytes) cp = sat_add(cp, sat_add(8, b));
    cp = sat_add(cp, 8);
    uint64_t n = kHeader + kTrailer + 18 * 8 + 3 * 8;             // geometry, layer range, cvec
    n = sat_add(n, cp);                                            // live
    n = sat_add(n, sat_add(8, sat_mul(l.max_checkpoints, cp)));    // checkpoints
    n = sat_add(n, 8);
    for (uint64_t i = 0; i < l.max_kv_layers; ++i) {
        n = sat_add(n, 7 * 8);
        for (uint64_t b : l.max_kv_bytes[(size_t) i]) n = sat_add(n, sat_add(8, b));
    }
    return std::min(n, l.max_file_bytes);
}

uint64_t session_read_peak_bytes(uint64_t file_bytes) {
    const uint64_t segments = file_bytes / kBlock + 1;
    // the parsed image (about the payload), the read buffer, a page per buffer segment, the small vectors
    return sat_add(sat_add(sat_add(file_bytes, kBlock), sat_mul(segments, 4096)), uint64_t(1) << 20);
}

bool session_spill_openzl() {
#ifdef STRATA_SESSION_OPENZL
    const char* env = std::getenv("STRATA_SESSION_COMPRESS");
    return env && std::strcmp(env, "openzl") == 0;
#else
    return false;
#endif
}

namespace {
bool write_impl(const std::string& path, const SavedConversation& image, const std::vector<SessionKvSource>* sources,
                const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                SessionStatus& st) {
    st = {};
    st.error = SessionError::invalid;   // refusals before any disk access
    if (has_stage_parts(image)) { error = "session file: layer-split state cannot be saved"; return false; }
    if (sources && !image.kv.empty()) { error = "session file: K/V given both in the image and as sources"; return false; }
    Out sizing;
    put_payload(sizing, image, sources);
    if (sizing.overflow || sizing.n > UINT64_MAX - kHeader - kTrailer ||
        sizing.n + kHeader + kTrailer > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: the state is too large for this build";
        return false;
    }
    const uint64_t payload = sizing.n, total = kHeader + payload + kTrailer;
    bool openzl = false;
#ifdef STRATA_SESSION_OPENZL
    openzl = opt.openzl;
#endif
    st.error = SessionError::io;
    if (opt.min_free_bytes) {
        uint64_t avail = 0;
        if (!free_space(path, avail)) { error = "session file: cannot read the free disk space for " + path; return false; }
        if (avail < total || avail - total < opt.min_free_bytes) {
            st.error = SessionError::storage;
            error = "session file: not enough disk space (" + std::to_string(total >> 20) + " MiB plus a reserve of " +
                    std::to_string(opt.min_free_bytes >> 20) + " MiB needed, " + std::to_string(avail >> 20) +
                    " MiB free)";
            return false;
        }
    }
    Publisher pub;
    if (!pub.open(path, error)) { st.error = pub.kind(); return false; }
    RawFile raw;
    if (!pub.create_temp(raw, error)) {
        st.error = raw.kind();
        error = "session file: cannot create a temporary file beside " + path + ": " + error;
        return false;
    }
    FileSink f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    if (opt.progress) f.progress.emplace(opt.progress);
    f.phase = opt.phase;
    f.cancelled = opt.cancelled;
    f.expected = total;
    if (f.progress) (*f.progress)(0, total);   // compressed writes start with the reservation as their upper bound
    const std::function<int(const char*)>* fault = opt.fault ? &opt.fault : nullptr;
    f.write_fault = injected(fault, "write");
    f.flush_fault = injected(fault, "file_flush");
    uint8_t h[kHeader];
    header_bytes(h, id, payload, false);
    bool ok = f.write(h, kHeader);
    PayloadSink body(f, openzl, payload);
    SessionHasher hash(0);
    Out out;
    out.f = &body;
    out.hash = &hash;
    if (ok) put_payload(out, image, sources);
    ok = ok && out.ok && out.n == payload && body.finish();
    if (ok) {
        const uint64_t ph = hash.digest();
        ok = f.write(&ph, 8) && f.write(kEnd, 8);
    }
#ifdef STRATA_SESSION_OPENZL
    if (ok && body.compressed()) {
        header_bytes(h, id, payload, true);
        ok = f.rewrite_header(h);
    }
#endif
    f.expected = f.bytes();
    ok = ok && f.finish(opt.durable);
    std::string why;
    if (!ok) {
        why = out.read_failed ? "K/V source read" + (out.read_error.empty() ? std::string() : ": " + out.read_error)
                              : f.error();
        st.error = out.read_failed ? SessionError::io : f.kind();
    } else {
        if (opt.phase) opt.phase("publish", f.bytes());
        if (opt.cancelled && opt.cancelled()) {
            why = "cancelled";
            st.error = SessionError::cancelled;
        } else if (pub.publish(why, opt.durable, st, fault)) {
            st.error = SessionError::none;
            bytes = (size_t) f.bytes();
            return true;
        }
    }
    error = "session file: writing " + path + " failed" + (why.empty() ? std::string() : ": " + why);
    if (st.published) error += " (the new file has already replaced the old one; its folder entry may not survive a power loss)";
    return false;   // Publisher removes this call's temporary file, and only that
}

bool write_guarded(const std::string& path, const SavedConversation& image, const std::vector<SessionKvSource>* sources,
                   const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                   SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = write_impl(path, image, sources, id, bytes, error, opt, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while writing " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}
} // namespace

std::vector<ConversationCheckpoint> session_checkpoints_to_save(const std::vector<ConversationCheckpoint>& chain) {
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (!deepest) return {};
    return {*deepest};
}

const ConversationCheckpoint* session_deepest_checkpoint(const std::vector<ConversationCheckpoint>& chain) {
    // A pinned shared prefix (pin=N) is the resume point the next queries want, so with one in the chain the file
    // keeps the deepest PINNED checkpoint, not a deeper periodic one a long private suffix made past it.  No pin:
    // the deepest, as before.
    const ConversationCheckpoint* deepest = nullptr;
    bool any_pinned = false;
    for (const auto& c : chain) any_pinned = any_pinned || c.pinned;
    for (const auto& c : chain)
        if ((!any_pinned || c.pinned) && (!deepest || c.ids.size() > deepest->ids.size())) deepest = &c;
    return deepest;
}

uint64_t session_save_peak_bytes(const ConversationCheckpoint* deepest, const SessionSaveLive& live) {
    uint64_t n = sat_add(kBlock, uint64_t(1) << 20);                          // write buffer, small vectors
    if (deepest) n = sat_add(n, sat_mul(2, deepest->bytes()));                // the list and the image's copy
    n = sat_add(n, live.state_bytes);                                         // the live running state
    n = sat_add(n, sat_mul(live.tokens, sizeof(int32_t)));                    // its token list
    n = sat_add(n, sat_mul(live.images, sizeof(ConversationImageKey)));       // its images
    n = sat_add(n, sat_mul(live.kv_layers, sizeof(SessionKvSource) + 256));   // the K/V source directory
    return n;
}

bool session_save_checkpoints(const std::vector<ConversationCheckpoint>& chain, const SessionSaveLive& live,
                              const std::function<bool(uint64_t need_bytes, std::string& why)>& admit,
                              std::vector<ConversationCheckpoint>& out, std::string& why) {
    out.clear();
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (admit && !admit(session_save_peak_bytes(deepest, live), why)) return false;
    if (deepest) out.push_back(*deepest);
    return true;
}

int64_t session_phase_limit_s(uint64_t bytes) {
    return std::min<int64_t>(3600, 60 + (int64_t) std::min<uint64_t>(bytes >> 22, 3600));
}

bool session_file_write(const std::string& path, const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                        const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, meta, &kv, id, bytes, error, options, status);
}

bool session_file_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                        size_t& bytes, std::string& error, const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, image, nullptr, id, bytes, error, options, status);
}

bool session_publish_index(const std::string& path, const std::string& data) {
    std::string error;
    SessionStatus status;
    Publisher pub;
    RawFile raw;
    if (!pub.open(path, error) || !pub.create_temp(raw, error)) return false;
    FileSink sink(raw);
    return sink.ok() && sink.write(data.data(), data.size()) && sink.finish(true) &&
           pub.publish(error, true, status, nullptr) && !status.dir_flush_unsupported;
}

namespace {
bool parse_session(FileSource& f, uint64_t payload, const uint8_t* trailer, SavedConversation& image,
                   std::string& error, const SessionReadLimits& limits, SessionStatus& st) {
    SavedConversation parsed;
    In in{&f, SessionHasher(0), payload, error, limits};
    if (!get_payload(in, parsed)) { st.error = in.kind; return false; }
    if (in.left) { error = "session file: payload has " + std::to_string(in.left) + " unparsed bytes"; return false; }
    uint8_t t[kTrailer];
    if (!trailer) {
        if (!f.read(t, kTrailer)) { st.error = f.kind(); error = "session file: trailer read error: " + f.error(); return false; }
        trailer = t;
    }
    if (load64(trailer) != in.hash.digest()) { error = "session file: payload checksum mismatch"; return false; }
    if (std::memcmp(trailer + 8, kEnd, 8) != 0) { error = "session file: bad end marker"; return false; }
    if (limits.cancelled && limits.cancelled()) {
        st.error = SessionError::cancelled;
        error = "session read cancelled";
        return false;
    }
    image = std::move(parsed);
    return true;
}

#ifdef STRATA_SESSION_OPENZL
bool read_openzl(RawFile& raw, uint64_t size, uint64_t payload, SavedConversation& image, std::string& error,
               const SessionReadLimits& limits, SessionStatus& st) {
    const uint64_t count = frame_count(payload);
    const uint64_t overhead = directory_size(payload);
    if (!count || size < kHeader + kTrailer + overhead + count || size - kHeader - kTrailer - overhead > payload) {
        error = "session file: invalid OpenZL block directory size";
        return false;
    }
    SessionReadTarget disk_staging;
    std::array<Aligned, SessionReadTarget::max_blocks> slabs;
    SessionReadLimits disk_limits;
    const uint64_t data_bytes = size - kTrailer - overhead;
    const uint64_t need = limits.target ? limits.target->depth * 2 * kFrame : 2 * kFrame;
    if (limits.admit) {
        const uint64_t parsed = limits.target && limits.target->kv ? 0 : session_read_peak_bytes(payload);
        std::string why;
        if (!limits.admit(sat_add(parsed, need + overhead), why)) {
            st.error = SessionError::memory;
            error = "session file: " + why;
            return false;
        }
    }
    std::vector<uint32_t> lengths((size_t) count);
    uint8_t footer[sizeof(uint64_t) + kTrailer];
    const size_t directory_bytes = lengths.size() * sizeof(lengths[0]);
    if (!raw.read_at(data_bytes, reinterpret_cast<uint8_t*>(lengths.data()), directory_bytes) ||
        !raw.read_at(data_bytes + directory_bytes, footer, sizeof(footer))) {
        st.error = raw.kind();
        error = "session file: OpenZL directory read error: " + raw.error();
        return false;
    }
    if (load64(footer) != session_hash64(lengths.data(), directory_bytes, 0)) {
        error = "session file: OpenZL directory checksum mismatch";
        return false;
    }
    uint64_t stored = 0;
    for (size_t i = 0; i < lengths.size(); ++i) {
        if (!lengths[i] || lengths[i] > std::min<uint64_t>(kFrame, payload - i * uint64_t(kFrame))) {
            error = "session file: invalid OpenZL block length";
            return false;
        }
        stored += lengths[i];  // the sum is bounded by payload
    }
    if (data_bytes - kHeader != stored) {
        error = "session file: OpenZL block lengths do not match the file size";
        return false;
    }
    if (!raw.start_read(!limits.target)) {
        st.error = SessionError::io;
        error = "session file: cannot start reading OpenZL payload";
        return false;
    }
    if (limits.target) {
        disk_staging.depth = limits.target->depth;
        for (size_t i = 0; i < disk_staging.depth; ++i) {
            slabs[i] = aligned_block(kFrame);
            if (!slabs[i]) throw std::bad_alloc();
            disk_staging.blocks[i] = slabs[i].get();
        }
        disk_limits.target = &disk_staging;
    }
    FileSource disk(raw, data_bytes, disk_limits);
    uint8_t header[kHeader];
    if (!disk.ok() || !disk.read(header, sizeof(header))) {
        st.error = disk.kind();
        error = "session file: OpenZL payload read error: " + disk.error();
        return false;
    }
    if (limits.target) limits.target->backend = disk_staging.backend;
    OpenZlBlockReader reader(disk, lengths, payload, limits, size);
    reader.start();
    FileSource f(raw, limits, [&](auto& data, auto& bytes, auto& block, auto& kind, auto& why) {
        return reader.next(data, bytes, block, kind, why);
    });
    const bool ok = parse_session(f, payload, footer + sizeof(uint64_t), image, error, limits, st);
    reader.stop();
    if (limits.target) limits.target->wait_us += disk_staging.wait_us;
    if (ok && limits.progress) limits.progress(size, size);
    return ok;
}
#endif

bool read_impl(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
               size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus& st) {
    error.clear();
    st = {};
    st.error = SessionError::invalid;   // every refusal below, unless the step says otherwise
    RawFile raw;
    uint64_t size = 0;
    if (!raw.open_session(path, size, false)) {
        st.error = raw.refused() ? SessionError::invalid : raw.kind();
        error = "session file: " + path + ": " + raw.error();
        return false;
    }
    if (size < kHeader + kTrailer) { error = "session file: size " + std::to_string(size) + " is below the minimum"; return false; }
    const uint64_t max_size = session_read_max_file_bytes(limits);
    if (size > max_size || size > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: size " + std::to_string(size) + " exceeds this engine's limit" +
                (max_size == UINT64_MAX ? std::string() : " of " + std::to_string(max_size));
        return false;
    }
    if (limits.target && (limits.target->depth < 2 || limits.target->depth > SessionReadTarget::max_blocks ||
                          !limits.target->transfer || std::any_of(limits.target->blocks.begin(),
                              limits.target->blocks.begin() + limits.target->depth, [](const auto* p) { return !p; }))) {
        st.error = SessionError::io;
        error = "invalid read staging";
        return false;
    }
    uint8_t h[kHeader];
    if (!raw.read_at(0, h, kHeader)) { st.error = raw.kind(); error = "session file: header read error: " + raw.error(); return false; }
    uint32_t version = 0, hsize = 0;
    uint64_t model = 0, config = 0, payload = 0, hh = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&model, h + 16, 8); std::memcpy(&config, h + 24, 8); std::memcpy(&payload, h + 32, 8);
    std::memcpy(&hh, h + 56, 8);
    const bool openzl = std::memcmp(h, kOpenZlMagic, 8) == 0;
    if (!openzl && std::memcmp(h, kMagic, 8) != 0) { error = "session file: not a Strata session file (magic)"; return false; }
    if (hh != session_hash64(h, 56, 0)) { error = "session file: header checksum mismatch"; return false; }
    if (version != kVersion) { error = "session file: unsupported version " + std::to_string(version); return false; }
    if (hsize != kHeader || std::memcmp(h + 40, id.manifest.data() + 16, 16) != 0) {
        error = "session file: invalid header fields or deployment manifest"; return false;
    }
    if (model != id.model) { error = "session file: saved with another model (model fingerprint differs)"; return false; }
    if (config != id.config) { error = "session file: saved with another engine configuration (config fingerprint differs)"; return false; }
    if (max_size < kHeader + kTrailer || payload > max_size - kHeader - kTrailer) {
        error = "session file: size " + std::to_string(payload) + " exceeds this engine's limit";
        return false;
    }
    if (openzl) {
#ifdef STRATA_SESSION_OPENZL
        if (!read_openzl(raw, size, payload, image, error, limits, st)) return false;
        bytes = (size_t) size;
        st.error = SessionError::none;
        return true;
#else
        st.error = SessionError::io;  // A build without OpenZL must leave the persisted entry intact.
        error = "session file: this build has no OpenZL support";
        return false;
#endif
    }
    if (payload > size || size - kHeader - kTrailer != payload) {
        error = "session file: size " + std::to_string(size) + " does not match the header (" +
                std::to_string(kHeader + payload + kTrailer) + ")";
        return false;
    }
    if (limits.admit) {
        std::string why;
        // The streamed case allocates metadata only. The caller knows the
        // checkpoint geometry and accounts for that and the fixed slabs.
        if (!limits.admit(limits.target && limits.target->kv ? 0 : session_read_peak_bytes(size), why)) {
            st.error = SessionError::memory;
            error = "session file: " + why;
            return false;
        }
    }
    if (!raw.start_read(!limits.target)) {
        st.error = SessionError::io;
        error = "session file: cannot start reading payload";
        return false;
    }
    FileSource f(raw, size, limits);
    if (!f.ok() || !f.read(h, kHeader)) { st.error = f.kind(); error = "session file: header read error: " + f.error(); return false; }
    if (!parse_session(f, payload, nullptr, image, error, limits, st)) return false;
    bytes = (size_t) size;
    st.error = SessionError::none;
    return true;
}
} // namespace

bool session_file_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
                       size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = read_impl(path, id, image, bytes, error, limits, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while reading " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

} // namespace strata::core
