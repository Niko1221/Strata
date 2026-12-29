// sycl/include/strata/runtime_files.hpp - which runtime files this process actually loaded (#5914).
//
// An Intel engine runs on whichever Level Zero loader, Unified Runtime adapter and SYCL runtime the system's library search
// finds first: the package's own copies, a driver's, or a system-wide oneAPI. #5914 (Arc Pro B70, Windows) failed with one
// combination and worked with another, and nothing in the log said which files were in use. The engine now names them
// at start, beside the GPU line, the way the HIP engine names its amdhip64 DLL (#468): full paths, so the version is in
// the file name or the folder. Host only; no SYCL headers.
#pragma once

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "strata/ze_loader_select.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX   // std::min / std::max in the files that include this
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <link.h>
#endif

namespace strata {

/// The loaded modules whose file name starts with one of `prefixes` (case-sensitive on Linux, not on Windows), as full
/// paths in load order, each at most once.
inline std::vector<std::string> loaded_runtime_files(const std::vector<std::string>& prefixes) {
    std::vector<std::string> out;
    auto consider = [&](const std::string& path) {
        if (path.empty()) return;
        const size_t slash = path.find_last_of("/\\");
        std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
#if defined(_WIN32)
        for (char& c : base) c = (char) ((c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c);
#endif
        for (const std::string& p : prefixes)
            if (base.compare(0, p.size(), p) == 0) {
                for (const std::string& o : out) if (o == path) return;
                out.push_back(path);
                return;
            }
    };
#if defined(_WIN32)
    HMODULE mods[1024];
    DWORD need = 0;
    if (EnumProcessModules(GetCurrentProcess(), mods, sizeof mods, &need)) {
        const DWORD n = need / sizeof(HMODULE);
        for (DWORD i = 0; i < n && i < 1024; ++i) {
            char path[MAX_PATH] = {};
            if (GetModuleFileNameA(mods[i], path, MAX_PATH) > 0) consider(path);
        }
    }
#else
    dl_iterate_phdr([](struct dl_phdr_info* info, size_t, void* user) -> int {
        auto* f = static_cast<decltype(&consider)>(user);
        if (info->dlpi_name != nullptr) (*f)(info->dlpi_name);
        return 0;
    }, &consider);
#endif
    return out;
}

/// Best-effort file version string for a loaded runtime library (empty if unavailable):
///   - Windows: PE VS_FIXEDFILEINFO FileVersion via dynamically loaded version.dll (`a.b.c.d`).
///   - Linux: symlink-resolved `.so.X.Y.Z` suffix when `path` is a SONAME symlink (e.g. `libze_loader.so.1` -> `1.20.6`).
inline std::string runtime_file_version(const std::string& path) {
    if (path.empty()) return {};
#if defined(_WIN32)
    struct VerApi {
        using SizeFn = DWORD(WINAPI*)(LPCSTR, LPDWORD);
        using InfoFn = BOOL(WINAPI*)(LPCSTR, DWORD, DWORD, LPVOID);
        using QueryFn = BOOL(WINAPI*)(LPCVOID, LPCSTR, LPVOID*, PUINT);
        SizeFn get_size = nullptr;
        InfoFn get_info = nullptr;
        QueryFn query = nullptr;
        VerApi() {
            if (HMODULE m = LoadLibraryA("version.dll")) {
                get_size = reinterpret_cast<SizeFn>(GetProcAddress(m, "GetFileVersionInfoSizeA"));
                get_info = reinterpret_cast<InfoFn>(GetProcAddress(m, "GetFileVersionInfoA"));
                query = reinterpret_cast<QueryFn>(GetProcAddress(m, "VerQueryValueA"));
            }
        }
    };
    static const VerApi api;
    if (!api.get_size || !api.get_info || !api.query) return {};
    DWORD handle = 0;
    const DWORD sz = api.get_size(path.c_str(), &handle);
    if (sz == 0 || sz > (1u << 20)) return {};
    std::vector<char> buf(sz);
    if (!api.get_info(path.c_str(), handle, sz, buf.data())) return {};
    VS_FIXEDFILEINFO* ffi = nullptr;
    UINT len = 0;
    if (!api.query(buf.data(), "\\", reinterpret_cast<LPVOID*>(&ffi), &len) ||
        ffi == nullptr || len < sizeof(VS_FIXEDFILEINFO))
        return {};
    char ver[64];
    std::snprintf(ver, sizeof(ver), "%u.%u.%u.%u",
                  (unsigned) HIWORD(ffi->dwFileVersionMS), (unsigned) LOWORD(ffi->dwFileVersionMS),
                  (unsigned) HIWORD(ffi->dwFileVersionLS), (unsigned) LOWORD(ffi->dwFileVersionLS));
    return ver;
#else
    std::error_code ec;
    const auto canon = std::filesystem::canonical(path, ec);
    const std::string name = ec ? std::filesystem::path(path).filename().string() : canon.filename().string();
    const size_t pos = name.find(".so.");
    if (pos != std::string::npos && pos + 4 < name.size()) return name.substr(pos + 4);
    return {};
#endif
}

/// The Intel runtime files in use, for the start-up log: the Level Zero loader (with its resolved version),
/// the Unified Runtime loader and adapters (the legacy and the v2 Level Zero adapter have different files)
/// and the SYCL runtime, plus the Windows `LevelZeroLoaderPath` registry value when present. Empty: none found.
inline std::string intel_runtime_files_line() {
#if defined(_WIN32)
    const std::vector<std::string> prefixes = {"ze_loader", "ur_loader", "ur_adapter_level_zero", "ur_adapter_opencl", "sycl"};
#else
    const std::vector<std::string> prefixes = {"libze_loader.so", "libur_loader.so", "libur_adapter_level_zero", "libur_adapter_opencl",
                                               "libsycl.so"};
#endif
    std::string s;
    for (const std::string& f : loaded_runtime_files(prefixes)) {
        const std::string ver = runtime_file_version(f);
        s += (s.empty() ? "" : ", ") + f;
        if (!ver.empty()) s += " (v" + ver + ")";
    }
#if defined(_WIN32)
    if (const std::string reg = strata::ze::windows_l0_loader_registry_path(); !reg.empty())
        s += (s.empty() ? "" : "; ") + std::string("LevelZeroLoaderPath=") + reg;
#endif
    return s;
}

}  // namespace strata
