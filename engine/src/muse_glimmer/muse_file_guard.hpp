#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winternl.h>
#include <filesystem>
#include <vector>
#include <cstdio>
#include <cstdlib>

namespace strata::muse_glimmer {
// Acquire each model once without sharing. All GGUF views and unbuffered
// transfers use that same open file object until the runner shuts down.
class MuseFileGuard {
    using Path = std::filesystem::path;
    std::vector<HANDLE> held_;
    std::vector<Path> paths_;
    std::vector<HANDLE> shards_;
    static bool unmapped(HANDLE h) {
        // FileProcessIdsUsingFileInformation also reports active views whose
        // source handles were already closed on local NTFS. Fail closed when
        // this information class isn't available or the buffer is too small.
        using Query = LONG (NTAPI*)(HANDLE, IO_STATUS_BLOCK*, void*, ULONG, FILE_INFORMATION_CLASS);
        const auto query = reinterpret_cast<Query>(GetProcAddress(
            GetModuleHandleW(L"ntdll.dll"), "NtQueryInformationFile"));
        struct Users { ULONG count; ULONG_PTR ids[16]; } users{};
        IO_STATUS_BLOCK status{};
        if (!query || query(h, &status, &users, sizeof users, static_cast<FILE_INFORMATION_CLASS>(47)) != 0
            || status.Information < sizeof(ULONG)) {
            SetLastError(ERROR_NOT_SUPPORTED);
            return false;
        }
        if (users.count) {
            SetLastError(ERROR_USER_MAPPED_FILE);
            return false;
        }
        return true;
    }
    bool reserve(const Path& path, bool shard) {
        const auto key = std::filesystem::absolute(path).lexically_normal();
        for (size_t i = 0; i < paths_.size(); ++i) {
            if (paths_[i] == key) {
                if (shard) shards_.push_back(held_[i]);
                return true;
            }
        }
        paths_.push_back(key);
        held_.push_back(INVALID_HANDLE_VALUE);
        HANDLE& h = held_.back();
        h = CreateFileW(key.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING,
                        FILE_FLAG_NO_BUFFERING, nullptr);
        if (h == INVALID_HANDLE_VALUE || !unmapped(h)) return false;
        if (shard) shards_.push_back(h);
        return true;
    }
public:
    MuseFileGuard() = default;
    MuseFileGuard(const MuseFileGuard&) = delete;
    MuseFileGuard& operator=(const MuseFileGuard&) = delete;
    ~MuseFileGuard() {
        for (HANDLE h : held_) if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }
    const std::vector<HANDLE>& shards() const { return shards_; }
    bool protect(const Path& model) {
        if (!reserve(model, true)) return false;
        // Pair only the user's configured Dense and MoE files. A fixture
        // elsewhere must not open the production model paths.
        const auto dense = _wgetenv(L"STRATA_MUSE_DENSE");
        const auto moe = _wgetenv(L"STRATA_MUSE_MOE4");
        if (dense && *dense && moe && *moe) {
            const Path d(dense), m(moe);
            const auto a = std::filesystem::absolute(model).lexically_normal();
            const auto match = [&](const Path& p) {
                return !_wcsicmp(a.c_str(), std::filesystem::absolute(p).lexically_normal().c_str());
            };
            const Path* other = match(d) ? &m : match(m) ? &d : nullptr;
            if (other && std::filesystem::exists(*other) && !reserve(*other, false)) return false;
        }
        return true;
    }
};
} // namespace strata::muse_glimmer
#endif
