#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <mutex>
#include <cstdio>
#include <string>

namespace strata::muse_glimmer {
// A loader can reuse this buffer while it fills successive GPU allocations.
// ReadFile requires aligned offsets, lengths and storage on unbuffered handles.
// The consumer must finish using each range before returning.
class DirectRead {
    static constexpr DWORD alignment = 65536;
    static constexpr DWORD capacity = 4u << 20;
    std::mutex guard_;
    uint64_t transferred_ = 0;
    uint8_t* buffer_ = nullptr;
    struct File {
        HANDLE handle;
        ~File() { if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle); }
    };
public:
    DirectRead() {
        buffer_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, capacity, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        if (!buffer_) throw std::runtime_error("Muse direct read buffer allocation failed");
    }
    DirectRead(const DirectRead&) = delete;
    DirectRead& operator=(const DirectRead&) = delete;
    ~DirectRead() {
        VirtualFree(buffer_, 0, MEM_RELEASE);
        if (transferred_) std::fprintf(stderr, "Muse direct GGUF read: %llu bytes, 4 MiB staging\n",
                                       static_cast<unsigned long long>(transferred_));
    }

    template<class Consumer>
    void visit(const std::string& path, uint64_t offset, uint64_t bytes, Consumer&& consume) {
        File file{CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr)};
        if (file.handle == INVALID_HANDLE_VALUE)
            throw std::runtime_error("Cannot open unbuffered GGUF, Win32 " + std::to_string(GetLastError()));
        visit(file.handle, offset, bytes, consume);
    }

    // The owner holds the exclusive open. DuplicateHandle shares a file
    // position, so serialize the complete seek/read/consume sequence.
    template<class Consumer>
    void visit(HANDLE handle, uint64_t offset, uint64_t bytes, Consumer&& consume) {
        std::lock_guard<std::mutex> lock(guard_);
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(handle, &size) || offset > uint64_t(size.QuadPart) ||
            bytes > uint64_t(size.QuadPart) - offset)
            throw std::runtime_error("GGUF direct read exceeds file length");
        DWORD skip = DWORD(offset % alignment);
        LARGE_INTEGER start{};
        start.QuadPart = LONGLONG(offset - skip);
        if (!SetFilePointerEx(handle, start, nullptr, FILE_BEGIN))
            throw std::runtime_error("GGUF direct read seek failed");
        while (bytes) {
            const DWORD take = DWORD(std::min<uint64_t>(bytes, capacity - skip));
            const DWORD request = (skip + take + alignment - 1) & ~(alignment - 1);
            DWORD got = 0;
            if (!ReadFile(handle, buffer_, request, &got, nullptr))
                throw std::runtime_error("GGUF direct read failed, Win32 " + std::to_string(GetLastError()));
            if (got < skip + take) throw std::runtime_error("Short GGUF direct read");
            consume(buffer_ + skip, take);
            transferred_ += take;
            bytes -= take;
            skip = 0;
        }
    }
};
} // namespace strata::muse_glimmer
#endif
