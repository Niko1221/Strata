// Give the pages of a copied-out range of a read-only file mapping back to the OS (strata-inkling GGUF loader and Q4S).
//
// The file is mmapped read-only and copied/cached elsewhere (trunk arena, VRAM upload buffer, host/GPU cache). The mapped
// pages stay in the process's resident set after the copy, inflating RSS alongside their copies. Dropping whole pages inside
// an already-copied range removes them from the process's working/resident set (they stay clean in the OS page cache and
// fault back in unchanged if read again).
// STRATA_INK_KEEP_MAPPED_PAGES=1 disables Inkling's release_mapped_pages() wrapper; Q4S uses release_readonly_mapped_pages().
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::core {

inline bool keep_mapped_pages() {
    static const bool keep = [] { const char* e = std::getenv("STRATA_INK_KEEP_MAPPED_PAGES"); return e && e[0] == '1'; }();
    return keep;
}

// The new Q4S release paths use the existing file-release opt-in.
inline bool file_release_opt_in() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("STRATA_FILE_RELEASE");
        return value != nullptr && value[0] == '1' && value[1] == '\0';
    }();
    return enabled;
}

inline size_t mapped_page_size() noexcept {
#ifdef _WIN32
    static const size_t page = []() noexcept -> size_t {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return static_cast<size_t>(info.dwPageSize);
    }();
    return page;
#else
    static const size_t page = []() noexcept -> size_t {
        const long sz = ::sysconf(_SC_PAGESIZE);
        return sz > 0 ? static_cast<size_t>(sz) : 0;
    }();
    return page;
#endif
}

// Unconditional helper for read-only file mappings: releases only whole OS pages inside [p, p + n)
// (rounded inward so neighboring boundary pages are never dropped). Does not consult STRATA_INK_KEEP_MAPPED_PAGES.
// Returns the number of bytes handed back (0 when invalid, smaller than one page after alignment, or the OS call failed).
inline size_t release_readonly_mapped_pages(const void* p, size_t n) noexcept {
    if (!p || n == 0) return 0;
    const size_t page = mapped_page_size();
    if (page == 0) return 0;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if (n > static_cast<size_t>(~uintptr_t{0} - addr)) return 0;
    const size_t rem = static_cast<size_t>(addr % static_cast<uintptr_t>(page));
    const size_t head = rem == 0 ? 0 : page - rem;
    if (n <= head) return 0;
    const size_t tail = n - head;
    const size_t len = tail - (tail % page);
    if (len == 0) return 0;
    void* const aligned = reinterpret_cast<void*>(addr + static_cast<uintptr_t>(head));
#ifdef _WIN32
    // VirtualUnlock on pages that are not locked trims them from the working set (returning FALSE with ERROR_NOT_LOCKED).
    // ERROR_NOT_LOCKED is success for an unlocked range; any other error is a real failure.
    SetLastError(ERROR_SUCCESS);
    if (VirtualUnlock(aligned, static_cast<SIZE_T>(len)) || GetLastError() == ERROR_NOT_LOCKED) {
        return len;
    }
    return 0;
#else
    return ::madvise(aligned, len, MADV_DONTNEED) == 0 ? len : 0;
#endif
}

// Inkling GGUF wrapper: honors STRATA_INK_KEEP_MAPPED_PAGES=1.
// Only whole pages inside [p, p + n) are released (rounded inward, so a neighbour's page that is still to be read is never dropped).
// Returns the number of bytes handed back (0 when off, too small, or the OS call failed).
inline size_t release_mapped_pages(const void* p, size_t n) noexcept {
    if (keep_mapped_pages()) return 0;
    return release_readonly_mapped_pages(p, n);
}

}  // namespace strata::core
