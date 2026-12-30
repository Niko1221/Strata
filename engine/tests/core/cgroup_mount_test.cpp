// SPDX-License-Identifier: MIT
#include "strata/core/cgroup_mount.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct TempDir {
    fs::path path;
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("strata-cgroup-mount-test-" + std::to_string(stamp));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void put(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

std::string escape_mountinfo(const fs::path& p) {
    std::string out;
    for (char c : p.generic_string()) {
        if (c == ' ') out += "\\040";
        else if (c == '\t') out += "\\011";
        else if (c == '\\') out += "\\134";
        else out.push_back(c);
    }
    return out;
}

}  // namespace

int main() {
    using strata::core::CgroupV2Resolved;
    using strata::core::is_within_cgroup_root;
    using strata::core::resolve_cgroup_v2_mount;
    using strata::core::unescape_mountinfo;

    require(unescape_mountinfo("/var/colab\\040dir/a\\011b\\134c") == "/var/colab dir/a\tb\\c",
            "mountinfo octal escapes decoded");
    require(is_within_cgroup_root("/var/colab/cgroup/jupyter-children", "/var/colab/cgroup/jupyter-children"),
            "root equals itself");
    require(is_within_cgroup_root("/var/colab/cgroup/jupyter-children/sub", "/var/colab/cgroup/jupyter-children"),
            "child inside root");
    require(!is_within_cgroup_root("/var/colab/cgroup/jupyter-children2", "/var/colab/cgroup/jupyter-children"),
            "sibling prefix must not match");

    TempDir t;
    const fs::path cg_root = t.path / "sys_cgroup";
    const fs::path colab_mp = t.path / "colab cgroup" / "jupyter-children";
    const fs::path colab_sub = colab_mp / "leaf";
    const fs::path colab_deeper = t.path / "colab_deeper";
    const fs::path mountinfo = t.path / "mountinfo";
    fs::create_directories(cg_root);
    fs::create_directories(colab_sub);
    fs::create_directories(colab_deeper);

    // Normal in-mount path works without mountinfo.
    CgroupV2Resolved r;
    require(resolve_cgroup_v2_mount(cg_root, "/box/sub", t.path / "missing_mountinfo", r), "normal path resolves");
    require(r.walk_root == cg_root && r.parts.size() == 2 && r.parts[0] == "box" && r.parts[1] == "sub",
            "normal path parts");

    // Escaping path fails closed when mountinfo is absent.
    require(!resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children", t.path / "missing_mountinfo", r),
            "escaping path without mountinfo fails closed");

    // Colab-style mountinfo with root=/ skipped, octal-escaped space in mount point, and nested longer mroot.
    put(mountinfo,
        "1069 1068 0:27 / " + escape_mountinfo(cg_root) + " ro - cgroup2 cgroup rw\n"
        "1080 1074 0:27 /../../jupyter-children " + escape_mountinfo(colab_mp) + " ro - cgroup2 cgroup2 rw\n"
        "1090 1074 0:27 /../../jupyter-children/deeper " + escape_mountinfo(colab_deeper) + " ro - cgroup2 cgroup2 rw\n");

    // Exact match.
    require(resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children", mountinfo, r), "exact Colab match");
    require(r.walk_root == colab_mp && r.path == colab_mp && r.parts.empty(), "exact Colab resolved paths");

    // Child sub-cgroup under mounted mroot.
    require(resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children/leaf", mountinfo, r), "child Colab match");
    require(r.walk_root == colab_mp && r.path == colab_sub && r.parts.size() == 1 && r.parts[0] == "leaf",
            "child Colab resolved paths");

    // Longest mroot wins.
    require(resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children/deeper", mountinfo, r), "longer mroot match");
    require(r.walk_root == colab_deeper && r.path == colab_deeper, "longest mroot wins");

    // Sibling prefix must not match.
    require(!resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children2", mountinfo, r), "sibling prefix rejected");

    // Suffix traversal must not match.
    require(!resolve_cgroup_v2_mount(cg_root, "/../../jupyter-children/leaf/../other", mountinfo, r),
            "dotdot suffix rejected");

    std::printf("cgroup_mount_test: ALL CHECKS PASSED\n");
    return 0;
}
