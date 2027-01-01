// include/strata/ze_loader_select.hpp - Windows Level Zero loader resolution & ambiguity guard (#9001 / #9053).
//
// On Windows, a PC can have two `ze_loader.dll` copies in the same process: one in System32 and another
// registered under `HKLM\SOFTWARE\Intel\oneAPI\LevelZero\1` (`LevelZeroLoaderPath`) that the SYCL/UR
// runtime initializes. Calling direct Level Zero entry points from the uninitialized System32 copy crashes
// with 0xC0000005. This header keeps the selection policy host-only and unit-testable with zero SYCL headers.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace strata::ze {

enum class LoaderAction {
    UseLoaded,    // Use an already-loaded module from `loaded_paths[loaded_index]`
    LoadPath,     // Load `resolved_path` (from registry `LevelZeroLoaderPath`)
    LoadDefault,  // Fallback to default `"ze_loader.dll"` search
    Ambiguous,    // Multiple distinct `ze_loader.dll` modules loaded with no clear match: disable direct L0 calls
};

struct LoaderSelection {
    LoaderAction action = LoaderAction::LoadDefault;
    size_t loaded_index = 0;
    std::string resolved_path;
    std::vector<std::string> distinct_loaded;
};

inline std::string normalize_win_path(const std::string& p) {
    std::string out;
    out.reserve(p.size());
    for (char ch : p) {
        char c = (ch == '/') ? '\\' : ch;
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (c == '\\' && !out.empty() && out.back() == '\\' && out.size() > 1) continue;
        out.push_back(c);
    }
    while (out.size() > 3 && out.back() == '\\') out.pop_back();
    return out;
}

inline bool is_ze_loader_filename(const std::string& path) {
    if (path.empty()) return false;
    const size_t slash = path.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    for (char& c : base) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return base == "ze_loader.dll";
}

/// Convert `LevelZeroLoaderPath` (either a directory like `C:\Program Files\...\bin` or a direct path ending
/// in `ze_loader.dll`) into the full `ze_loader.dll` file path. Returns empty string if input is empty.
inline std::string join_registry_loader_path(const std::string& reg_value) {
    if (reg_value.empty()) return {};
    std::string s = reg_value;
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.pop_back();
    size_t first = 0;
    while (first < s.size() && (s[first] == ' ' || s[first] == '\t')) ++first;
    if (first > 0) s.erase(0, first);
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') s = s.substr(1, s.size() - 2);
    if (s.empty()) return {};
    if (is_ze_loader_filename(s)) return s;
    if (s.back() != '\\' && s.back() != '/') s.push_back('\\');
    s += "ze_loader.dll";
    return s;
}

/// Pure selection policy for Windows `ze_loader.dll` resolution (matches `xe_telemetry_win.py:31` registry lookup
/// first, then already-loaded module; disables direct L0 calls cleanly when multiple loaders are loaded and
/// ambiguous):
///   1. If `reg_value` names a `ze_loader.dll` that matches one of the already-loaded modules, select that module.
///   2. Else if multiple distinct `ze_loader.dll` modules are loaded in the process, return `Ambiguous` (disable
///      direct L0 calls so the engine never invokes an uninitialized loader copy).
///   3. Else if exactly one distinct `ze_loader.dll` is already loaded in the process, use it (it is the copy the
///      SYCL runtime already loaded; loading a second copy would risk a dual-loader crash).
///   4. Else (no `ze_loader.dll` loaded yet): if `reg_value` names an existing file (`reg_file_exists`), load it;
///      otherwise fall back to `"ze_loader.dll"`.
inline LoaderSelection select_windows_loader(const std::vector<std::string>& loaded_paths,
                                             const std::string& reg_value,
                                             bool reg_file_exists) {
    LoaderSelection sel{};
    std::vector<std::string> distinct_norm;
    std::vector<size_t> distinct_orig_idx;
    for (size_t i = 0; i < loaded_paths.size(); ++i) {
        if (!is_ze_loader_filename(loaded_paths[i])) continue;
        const std::string norm = normalize_win_path(loaded_paths[i]);
        if (std::find(distinct_norm.begin(), distinct_norm.end(), norm) != distinct_norm.end()) continue;
        distinct_norm.push_back(norm);
        distinct_orig_idx.push_back(i);
        sel.distinct_loaded.push_back(loaded_paths[i]);
    }

    const std::string reg_dll = join_registry_loader_path(reg_value);
    const std::string reg_norm = reg_dll.empty() ? std::string() : normalize_win_path(reg_dll);

    if (!reg_norm.empty()) {
        for (size_t k = 0; k < distinct_norm.size(); ++k) {
            if (distinct_norm[k] == reg_norm) {
                sel.action = LoaderAction::UseLoaded;
                sel.loaded_index = distinct_orig_idx[k];
                sel.resolved_path = loaded_paths[distinct_orig_idx[k]];
                return sel;
            }
        }
    }

    if (distinct_norm.size() > 1) {
        sel.action = LoaderAction::Ambiguous;
        return sel;
    }

    if (distinct_norm.size() == 1) {
        sel.action = LoaderAction::UseLoaded;
        sel.loaded_index = distinct_orig_idx[0];
        sel.resolved_path = loaded_paths[distinct_orig_idx[0]];
        return sel;
    }

    if (!reg_dll.empty() && reg_file_exists) {
        sel.action = LoaderAction::LoadPath;
        sel.resolved_path = reg_dll;
        return sel;
    }

    sel.action = LoaderAction::LoadDefault;
    sel.resolved_path = "ze_loader.dll";
    return sel;
}

#if defined(_WIN32)
/// Reads `HKLM\SOFTWARE\Intel\oneAPI\LevelZero\1` -> `LevelZeroLoaderPath` (matching `xe_telemetry_win.py:31`).
/// Returns empty string if absent or unreadable.
inline std::string windows_l0_loader_registry_path() {
    HKEY key = nullptr;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "SOFTWARE\\Intel\\oneAPI\\LevelZero\\1", 0, KEY_READ, &key) != ERROR_SUCCESS)
        return {};
    DWORD type = 0;
    DWORD size = 0;
    std::string result;
    if (RegQueryValueExA(key, "LevelZeroLoaderPath", nullptr, &type, nullptr, &size) == ERROR_SUCCESS &&
        (type == REG_SZ || type == REG_EXPAND_SZ) && size > 0 && size < 32768) {
        std::string raw(size, '\0');
        if (RegQueryValueExA(key, "LevelZeroLoaderPath", nullptr, &type,
                             reinterpret_cast<LPBYTE>(raw.data()), &size) == ERROR_SUCCESS) {
            while (!raw.empty() && raw.back() == '\0') raw.pop_back();
            if (type == REG_EXPAND_SZ && !raw.empty()) {
                char expanded[4096] = {};
                const DWORD n = ExpandEnvironmentStringsA(raw.c_str(), expanded, sizeof(expanded));
                if (n > 0 && n < sizeof(expanded)) raw.assign(expanded);
            }
            result = std::move(raw);
        }
    }
    RegCloseKey(key);
    return result;
}

inline bool windows_file_exists(const std::string& path) {
    if (path.empty()) return false;
    const DWORD attrs = GetFileAttributesA(path.c_str());
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

inline void windows_enumerate_ze_loaders(std::vector<HMODULE>& out_mods, std::vector<std::string>& out_paths) {
    out_mods.clear();
    out_paths.clear();
    HMODULE mods[1024];
    DWORD need = 0;
    if (!EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &need)) return;
    const DWORD count = need / sizeof(HMODULE);
    for (DWORD i = 0; i < count && i < 1024; ++i) {
        char path[MAX_PATH] = {};
        if (GetModuleFileNameA(mods[i], path, MAX_PATH) > 0 && is_ze_loader_filename(path)) {
            out_mods.push_back(mods[i]);
            out_paths.emplace_back(path);
        }
    }
}
#endif

}  // namespace strata::ze
