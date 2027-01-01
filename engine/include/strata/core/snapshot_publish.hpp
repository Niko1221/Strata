#pragma once
// Publication for native codecs that stream to a FILE*. These are new
// cache entries, never the user's replace-in-place manual SAVE operation.
#include "strata/core/snapshot_index.hpp"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <string_view>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#endif

namespace strata::core {

inline std::string snapshot_utf8(const std::filesystem::path& path) {
    const auto utf8 = path.u8string();
    return {utf8.begin(), utf8.end()};
}

inline std::filesystem::path snapshot_path(std::string_view utf8) {
    return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
}

#ifndef _WIN32
// Keep the directory handle of codecs that already use openat. The link
// fallback has a publication point before its temporary name goes away.
inline int snapshot_publish_new(int dir, const char* temp, const char* target, bool& published) {
    int error = ENOSYS;
#if defined(__linux__) && defined(SYS_renameat2) && defined(RENAME_NOREPLACE)
    error = ::syscall(SYS_renameat2, dir, temp, dir, target, RENAME_NOREPLACE) == 0 ? 0 : errno;
#elif defined(__APPLE__) && defined(RENAME_EXCL)
    error = ::renameatx_np(dir, temp, dir, target, RENAME_EXCL) == 0 ? 0 : errno;
#endif
    if (!error) {
        published = true;
        return 0;
    }
    if (error != ENOSYS && error != EINVAL && error != EOPNOTSUPP) return error;
    if (::linkat(dir, temp, dir, target, 0) != 0) return errno;
    published = true;
    return ::unlinkat(dir, temp, 0) == 0 ? 0 : errno;
}
#endif

class SnapshotPublication {
    std::filesystem::path target_, temp_;
    SessionStatus& status_;
    bool& published_;
    std::FILE* fp_ = nullptr;
    bool own_temp_ = false;

public:
    SnapshotPublication(const std::filesystem::path& target, SessionStatus& status, bool sidecar = false)
        : target_(target), temp_(target), status_(status),
          published_(sidecar ? status.sidecar_published : status.published) {
        temp_ += ".tmp";
    }
    SnapshotPublication(const SnapshotPublication&) = delete;
    SnapshotPublication& operator=(const SnapshotPublication&) = delete;

    ~SnapshotPublication() {
        if (fp_) std::fclose(fp_);
        if (!own_temp_) return;
        std::error_code ec;
        std::filesystem::remove(temp_, ec);
        if (!ec) status_.unremoved_temp.clear();
    }

    // The caller borrows the stream until commit or destruction.
    std::FILE* open() {
        auto name = snapshot_utf8(temp_.filename());
#ifdef _WIN32
        HANDLE h = CreateFileW(temp_.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return nullptr;
        const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), _O_WRONLY | _O_BINARY | _O_NOINHERIT);
        if (fd < 0) CloseHandle(h);
        else if (!(fp_ = _fdopen(fd, "wb"))) _close(fd);
#else
        const int fd = ::open(temp_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0) return nullptr;
        if (!(fp_ = ::fdopen(fd, "wb"))) ::close(fd);
#endif
        own_temp_ = true;
        status_.unremoved_temp = std::move(name);
        return fp_;
    }

    bool commit(const std::atomic<bool>* stop = nullptr) {
        if (!fp_ || std::ferror(fp_) || std::fflush(fp_) != 0) return false;
#ifdef _WIN32
        if (_commit(_fileno(fp_)) != 0) return false;
#else
        if (::fsync(::fileno(fp_)) != 0) return false;
#endif
        if (std::fclose(std::exchange(fp_, nullptr)) != 0 || (stop && stop->load())) return false;
#ifdef _WIN32
        if (!MoveFileExW(temp_.c_str(), target_.c_str(), MOVEFILE_WRITE_THROUGH)) return false;
        published_ = true;
#else
        if (snapshot_publish_new(AT_FDCWD, temp_.c_str(), target_.c_str(), published_)) return false;
#endif
        own_temp_ = false;
        status_.unremoved_temp.clear();
#ifndef _WIN32
        const auto dir = target_.has_parent_path() ? target_.parent_path() : std::filesystem::path(".");
        const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd < 0) return false;
        const int err = ::fsync(fd) == 0 ? 0 : errno;
        ::close(fd);
        if (err == EINVAL) status_.dir_flush_unsupported = true;
        else if (err) return false;
#endif
        return true;
    }
};

} // namespace strata::core
