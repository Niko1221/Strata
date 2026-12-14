// src/q4lite/q4_slotfile.cpp - see q4_slotfile.hpp.
#include "q4_slotfile.hpp"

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
#include <unistd.h>
#endif

#include <cstring>

namespace strata::q4lite::slotfile {
#ifdef _WIN32
static std::wstring wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 0) return std::wstring();
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}
#endif

FILE* open_utf8(const std::string& path, const char* mode) {
#ifdef _WIN32
    const std::wstring w = wide(path);
    if (w.empty()) return nullptr;
    const std::wstring m(mode, mode + std::strlen(mode));
    return _wfopen(w.c_str(), m.c_str());
#else
    const int fd = mode[0] == 'w' ? ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600) : ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return nullptr;
    FILE* f = ::fdopen(fd, mode);
    if (!f) ::close(fd);
    return f;
#endif
}

bool rename_over(const std::string& from, const std::string& to) {
#ifdef _WIN32
    return MoveFileExW(wide(from).c_str(), wide(to).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(from.c_str(), to.c_str()) == 0;
#endif
}

void remove_utf8(const std::string& path) {
#ifdef _WIN32
    _wremove(wide(path).c_str());
#else
    std::remove(path.c_str());
#endif
}
}  // namespace strata::q4lite::slotfile
