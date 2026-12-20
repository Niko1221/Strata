#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdio>

namespace strata::muse_glimmer {
// Cooperating Windows loaders and direct_sha hold this on their main thread
// through teardown. Never queue a second job behind a resident server.
class MuseIoGuard {
    HANDLE handle_ = nullptr;
public:
    explicit MuseIoGuard(const wchar_t* name = L"Global\\Strata.Muse.GgufIO.v1") {
        HANDLE h = CreateMutexW(nullptr, FALSE, name);
        const DWORD result = h ? WaitForSingleObject(h, 0) : WAIT_FAILED;
        if (result == WAIT_OBJECT_0 || result == WAIT_ABANDONED) {
            handle_ = h;
            return;
        }
        if (result == WAIT_TIMEOUT)
            std::fprintf(stderr, "Muse I/O busy: model or hash active. Request skipped.\n");
        else
            std::fprintf(stderr, "Muse I/O guard unavailable (Windows error %lu). Request skipped.\n", GetLastError());
        if (h) CloseHandle(h);
    }
    ~MuseIoGuard() {
        if (handle_) {
            ReleaseMutex(handle_);
            CloseHandle(handle_);
        }
    }
    MuseIoGuard(const MuseIoGuard&) = delete;
    MuseIoGuard& operator=(const MuseIoGuard&) = delete;
    explicit operator bool() const { return handle_ != nullptr; }
};
}  // namespace strata::muse_glimmer
#endif
