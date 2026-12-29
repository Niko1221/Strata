// SPDX-License-Identifier: MIT
#pragma once

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace strata::core {

struct CgroupV2Resolved {
    std::filesystem::path walk_root;  ///< The cgroup2 mount point to stop ancestor walks at.
    std::filesystem::path path;       ///< The deepest resolved directory (walk_root when subpath is absent).
    std::vector<std::string> parts;   ///< Clean relative path segments under walk_root (never "." or "..").
};

/// Decode \OOO octal escape sequences as emitted by proc_pid_mountinfo(5).
inline std::string unescape_mountinfo(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 3 < s.size() &&
            s[i + 1] >= '0' && s[i + 1] <= '7' &&
            s[i + 2] >= '0' && s[i + 2] <= '7' &&
            s[i + 3] >= '0' && s[i + 3] <= '7') {
            const unsigned v = static_cast<unsigned>((s[i + 1] - '0') * 64 +
                                                     (s[i + 2] - '0') * 8 +
                                                     (s[i + 3] - '0'));
            out.push_back(static_cast<char>(v));
            i += 3;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

/// True when `path` equals `root` or lies strictly underneath it on a directory component boundary.
inline bool is_within_cgroup_root(const std::filesystem::path& path, const std::filesystem::path& root) {
    std::string p = path.generic_string();
    std::string r = root.generic_string();
    while (p.size() > 1 && p.back() == '/') p.pop_back();
    while (r.size() > 1 && r.back() == '/') r.pop_back();
    if (p == r) return true;
    if (r.empty() || p.size() <= r.size()) return false;
    if (p.compare(0, r.size(), r) != 0) return false;
    return r == "/" || p[r.size()] == '/';
}

/// Split a relative cgroup subpath into clean segments; false if any segment is "." or "..".
inline bool split_clean_cgroup_parts(std::string_view rel, std::vector<std::string>& out) {
    out.clear();
    size_t i = 0;
    while (i < rel.size()) {
        while (i < rel.size() && rel[i] == '/') ++i;
        if (i >= rel.size()) break;
        const size_t j = rel.find('/', i);
        const std::string_view seg = j == std::string_view::npos ? rel.substr(i) : rel.substr(i, j - i);
        if (seg == "." || seg == "..") {
            out.clear();
            return false;
        }
        out.emplace_back(seg);
        i = j == std::string_view::npos ? rel.size() : j + 1;
    }
    return true;
}

/// Resolve a cgroup v2 path (the raw `0::` field starting with `/`) against `cgroup_root`, falling back to a
/// matching `cgroup2` mount in `mountinfo_path` when the path contains `..` (e.g. Google Colab reports
/// `0::/../../jupyter-children` with a second cgroup2 mount at `/var/colab/cgroup/jupyter-children`).
/// Fails closed if an escaping path has no matching existing `cgroup2` mount directory.
inline bool resolve_cgroup_v2_mount(const std::filesystem::path& cgroup_root, std::string_view cg_rel,
                                    const std::filesystem::path& mountinfo_path, CgroupV2Resolved& out,
                                    bool check_dir = true) {
    out = CgroupV2Resolved{};
    if (cg_rel.empty() || cg_rel.front() != '/') return false;

    const std::string_view rel_after_slash = cg_rel.substr(1);
    std::vector<std::string> clean_parts;
    const bool clean_under_root = split_clean_cgroup_parts(rel_after_slash, clean_parts);
    if (clean_under_root) {
        std::filesystem::path path = cgroup_root;
        for (const std::string& seg : clean_parts) path /= seg;
        const auto norm = path.lexically_normal();
        if (is_within_cgroup_root(norm, cgroup_root)) {
            out.walk_root = cgroup_root;
            out.parts = std::move(clean_parts);
            std::error_code ec;
            out.path = (!check_dir || std::filesystem::is_directory(norm, ec)) ? norm : cgroup_root;
            return true;
        }
    }

    // Escaping path: look up a dedicated cgroup2 mount whose mount-root (field 4) matches cg_rel or its prefix.
    std::ifstream mountinfo(mountinfo_path);
    if (!mountinfo) return false;
    std::string mline;
    size_t best_len = 0;
    bool found = false;
    while (std::getline(mountinfo, mline)) {
        const size_t sep = mline.find(" - ");
        if (sep == std::string::npos) continue;
        std::istringstream fs_fields(mline.substr(sep + 3));
        std::string fstype;
        if (!(fs_fields >> fstype) || fstype != "cgroup2") continue;
        std::istringstream left(mline.substr(0, sep));
        std::string mid, pid, majmin, raw_mroot, raw_mpoint;
        if (!(left >> mid >> pid >> majmin >> raw_mroot >> raw_mpoint)) continue;
        std::string mroot = unescape_mountinfo(raw_mroot);
        std::string mpoint = unescape_mountinfo(raw_mpoint);
        while (mroot.size() > 1 && mroot.back() == '/') mroot.pop_back();
        if (mroot.empty() || mroot == "/") continue;

        std::string_view sub;
        if (cg_rel == mroot) {
            sub = {};
        } else if (cg_rel.size() > mroot.size() && cg_rel.compare(0, mroot.size(), mroot) == 0 &&
                   cg_rel[mroot.size()] == '/') {
            sub = cg_rel.substr(mroot.size() + 1);
        } else {
            continue;
        }
        std::vector<std::string> sub_parts;
        if (!split_clean_cgroup_parts(sub, sub_parts)) continue;
        if (mroot.size() <= best_len) continue;
        const std::filesystem::path mp(mpoint);
        std::error_code ec;
        if (check_dir && !std::filesystem::is_directory(mp, ec)) continue;
        best_len = mroot.size();
        found = true;
        out.walk_root = mp;
        out.parts = std::move(sub_parts);
        std::filesystem::path target = mp;
        for (const std::string& seg : out.parts) target /= seg;
        out.path = (!check_dir || std::filesystem::is_directory(target, ec)) ? target : mp;
    }
    return found;
}

}  // namespace strata::core
