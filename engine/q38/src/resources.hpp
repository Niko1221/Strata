#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include "strata/platform/cgroup_mem.hpp"
#include <fstream>
#include <sstream>
#endif

namespace strata::qwen38 {
struct ResourceError : std::runtime_error { using std::runtime_error::runtime_error; };
constexpr uint64_t GiB = 1024ull * 1024 * 1024, GPU_RESERVE = 768ull * 1024 * 1024;

namespace resource_detail {
namespace fs = std::filesystem;

struct Memory {
    uint64_t available;
    uint64_t commit;
};

inline void require_memory(Memory m) {
    if (m.available < 3 * GiB || m.commit < 4 * GiB)
        throw ResourceError("requires available RAM >= 3 GiB and commit >= 4 GiB");
}

#ifdef _WIN32
inline Memory memory() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) throw ResourceError("cannot query Windows memory");
    uint64_t commit = m.ullAvailPageFile;
    if (commit < 4 * GiB) {
        PERFORMANCE_INFORMATION p{};
        p.cb = sizeof(p);
        if (!GetPerformanceInfo(&p, sizeof(p)) || p.CommitTotal > p.CommitLimit)
            throw ResourceError("cannot query Windows commit headroom");
        commit = uint64_t(p.CommitLimit - p.CommitTotal) * p.PageSize;
    }
    return {m.ullAvailPhys, commit};
}

inline fs::path system_volume() {
    wchar_t directory[MAX_PATH + 1];
    const UINT count = GetWindowsDirectoryW(directory, MAX_PATH + 1);
    if (!count || count > MAX_PATH) throw ResourceError("cannot locate Windows system volume");
    return fs::path(directory);
}
#else
// MemAvailable accounts for reclaimable memory. Keep commit headroom separate
// from free swap and reject missing counters or an exhausted commit budget.
inline Memory linux_memory(std::istream& info, uint64_t& total) {
    uint64_t available = 0, limit = 0, committed = 0;
    unsigned seen = 0;
    std::string line;
    while (seen != 15 && std::getline(info, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        const auto name = line.substr(0, colon);
        uint64_t* value;
        if (name == "MemTotal") { value = &total; seen |= 1; }
        else if (name == "MemAvailable") { value = &available; seen |= 2; }
        else if (name == "CommitLimit") { value = &limit; seen |= 4; }
        else if (name == "Committed_AS") { value = &committed; seen |= 8; }
        else continue;
        std::istringstream field(line.substr(colon + 1));
        uint64_t kb;
        std::string unit;
        if (!(field >> kb >> unit) || unit != "kB" || kb > (std::numeric_limits<uint64_t>::max)() / 1024)
            throw ResourceError("invalid Linux memory counters");
        *value = kb * 1024;
    }
    if (seen != 15 || !total || available > total) throw ResourceError("cannot query Linux memory");
    return {available, limit > committed ? limit - committed : 0};
}

inline Memory bounded_memory(Memory host, uint64_t room) {
    // A cgroup's remaining physical allowance is a conservative upper bound
    // for the model's new allocations. Do not rely on unverified swap credit.
    return {std::min(host.available, room), std::min(host.commit, room)};
}

inline Memory memory() {
    std::ifstream info("/proc/meminfo");
    uint64_t total = 0;
    const auto host = linux_memory(info, total);
    const auto group = strata::platform::cgroup_mem::probe_cgroup_room(total);
    return bounded_memory(host, group.available_bytes);
}

inline fs::path system_volume() { return "/"; }
#endif

inline fs::path model_volume(const std::string& model) {
    std::error_code ec;
    const auto resolved = fs::canonical(fs::u8path(model), ec);
    if (ec) throw ResourceError("cannot resolve model volume: " + ec.message());
#ifdef _WIN32
    // GetDiskFreeSpaceExW expects a directory. Resolve symlinks and junctions first.
    return resolved.parent_path();
#else
    // A model file can be a separate bind mount inside a container.
    return resolved;
#endif
}

inline uintmax_t volume_available(const fs::path& path) {
    std::error_code ec;
    const auto available = fs::space(path, ec).available;
    if (ec || available == uintmax_t(-1))
        throw ResourceError("cannot query free space for " + path.string());
    return available;
}

inline void require_disk(uintmax_t weights, uintmax_t system) {
    if (weights < 10 * GiB) throw ResourceError("model volume requires >= 10 GiB free");
    if (system < 5 * GiB) throw ResourceError("system volume requires >= 5 GiB free");
}
}  // namespace resource_detail

// Only model-free diagnostic callers use the current directory. A running
// engine keeps the canonical path selected at admission and rechecks it.
inline void host_resources(const std::filesystem::path& volume = std::filesystem::current_path()) {
    using namespace resource_detail;
    static const auto system = system_volume();
    require_memory(memory());
    require_disk(volume_available(volume), volume_available(system));
}

inline std::filesystem::path checked_model_volume(const std::string& model) {
    auto volume = resource_detail::model_volume(model);
    host_resources(volume);
    return volume;
}
}  // namespace strata::qwen38
