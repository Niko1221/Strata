// include/strata/core/p2p_safe.hpp - Unified PCIe P2P topology and Linux strict-IOMMU safety gate.
//
// Prevents BAR1 peer DMA write fault storms (DMAR / AMD-Vi) on multi-GPU Linux hosts running with
// strict IOMMU translation (i.e. without iommu=pt / identity domain) or across separate PCIe root
// complexes (PHB / SYS / ACS) without NVLink / native hardware P2P atomics.
#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sys/stat.h>
#include <unistd.h>
#endif

#if !defined(STRATA_P2P_SAFE_NO_GPU) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
#include <cuda_runtime.h>
#endif

namespace strata::core {

namespace detail {

inline std::string trim_ascii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

inline bool read_small_text_file(const std::string& path, std::string& out) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return false;
    char buf[4096];
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[n] = '\0';
    out.assign(buf, n);
    return true;
}

inline bool cmdline_has_iommu_pt(const std::string& cmdline) {
    size_t pos = 0;
    while (pos < cmdline.size()) {
        while (pos < cmdline.size() && std::isspace((unsigned char) cmdline[pos])) ++pos;
        size_t end = pos;
        while (end < cmdline.size() && !std::isspace((unsigned char) cmdline[end])) ++end;
        const size_t len = end - pos;
        if (len > 0) {
            const std::string tok = cmdline.substr(pos, len);
            if (tok == "iommu=pt" || tok == "iommu.passthrough=1") return true;
        }
        pos = end;
    }
    return false;
}

/// Pure helper (directly unit-tested): given whether a PCI device has an iommu_group entry,
/// the contents of `iommu_group/type` (if readable), and `/proc/cmdline` (if readable),
/// returns true when Linux IOMMU is in strict DMA translation mode (NOT identity / passthrough).
inline bool linux_iommu_is_strict(bool has_iommu_group, bool has_type_file,
                                  const std::string& type_text,
                                  const std::string& proc_cmdline) {
    if (!has_iommu_group) return false;
    if (has_type_file) {
        std::string t = trim_ascii(type_text);
        for (char& c : t) c = (char) std::tolower((unsigned char) c);
        if (t == "identity") return false;
        // "DMA", "DMA-FQ", "DMA-direct" or any non-identity translation domain
        if (!t.empty()) return true;
    }
    // Fallback when kernel/container hides iommu_group/type: trust explicit iommu=pt in /proc/cmdline.
    return !cmdline_has_iommu_pt(proc_cmdline);
}

/// Pure helper (directly unit-tested, #11669): decides whether direct GPU-to-GPU P2P
/// (`cudaDeviceEnablePeerAccess` / `cudaMemcpyPeer*`) is safe to enable for a device pair.
/// - Honors explicit `STRATA_PEER_NO_P2P`: non-zero forces host-staged fallback; `"0"` allows
///   direct P2P only when hardware reports bidirectional peer access (`can01 && can10`).
/// - Always requires bidirectional `can01 && can10`.
/// - Disables direct P2P on Pascal GP102/GP104/GP106 (`sm_61`, e.g. P106-090 / GTX 10xx mining
///   and consumer cards lacking NVLink/hardware P2P atomics) when `native_atomic == false`:
///   those boards frequently stall or corrupt BAR1 peer DMA over PCIe bridges/risers even when
///   `cudaDeviceCanAccessPeer` returns 1.
/// - Disables direct P2P on non-atomic pairs when PCIe/IOMMU topology is unsafe (`!topology_safe`).
inline bool p2p_device_pair_allowed(int cc0_major, int cc0_minor,
                                    int cc1_major, int cc1_minor,
                                    bool can01, bool can10,
                                    bool native_atomic,
                                    bool topology_safe,
                                    const char* env_no_p2p) noexcept {
    if (!can01 || !can10) return false;
    if (env_no_p2p != nullptr && env_no_p2p[0] != '\0') {
        return std::atoi(env_no_p2p) == 0;
    }
    if (native_atomic) return true;
    const bool pascal_pcie_0 = (cc0_major == 6 && cc0_minor >= 1);
    const bool pascal_pcie_1 = (cc1_major == 6 && cc1_minor >= 1);
    if (pascal_pcie_0 || pascal_pcie_1) return false;
    return topology_safe;
}

#if defined(__linux__)
inline bool linux_bdf_strict_iommu(const std::string& bdf_lower,
                                   const std::string& sysfs_pci_root = "/sys/bus/pci/devices",
                                   const std::string& proc_cmdline_path = "/proc/cmdline") {
    if (bdf_lower.empty()) return false;
    const std::string grp_dir = sysfs_pci_root + "/" + bdf_lower + "/iommu_group";
    struct stat st{};
    const bool has_group = (stat(grp_dir.c_str(), &st) == 0);
    if (!has_group) return false;
    std::string type_text;
    const bool has_type = read_small_text_file(grp_dir + "/type", type_text);
    std::string cmdline;
    if (!has_type) (void) read_small_text_file(proc_cmdline_path, cmdline);
    return linux_iommu_is_strict(has_group, has_type, type_text, cmdline);
}
#endif

}  // namespace detail

#if !defined(STRATA_P2P_SAFE_NO_GPU) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
/// Unified safety gate for direct GPU-to-GPU P2P (`cudaDeviceEnablePeerAccess` / `cudaMemcpyPeer*`).
/// - Honors `STRATA_PEER_NO_P2P`: `!= 0` forces P2P off; `== 0` forces P2P on.
/// - Allows NVLink / native hardware P2P atomics (`cudaDevP2PAttrNativeAtomicSupported == 1`).
/// - On Linux without NVLink, disables PCIe P2P when either GPU is under strict IOMMU translation
///   (`/sys/bus/pci/devices/<bdf>/iommu_group/type != identity`) or when the GPUs share no PCIe switch
///   bridge (PHB / NODE / SYS topology).
inline bool p2p_topology_safe(int dev0, int dev1) {
    if (dev0 < 0 || dev1 < 0 || dev0 == dev1) return true;
    if (const char* np = std::getenv("STRATA_PEER_NO_P2P"); np != nullptr && np[0] != '\0') {
        return std::atoi(np) == 0;
    }
#if !defined(STRATA_USE_HIP)
    int atomic_ok = 0;
    if (cudaDeviceGetP2PAttribute(&atomic_ok, cudaDevP2PAttrNativeAtomicSupported, dev0, dev1) == cudaSuccess && atomic_ok) {
        return true;   // NVLink or true hardware P2P switch with native atomics
    }
    (void) cudaGetLastError();
    int can01 = 0, can10 = 0;
    const bool peer_ok =
        cudaDeviceCanAccessPeer(&can01, dev0, dev1) == cudaSuccess &&
        cudaDeviceCanAccessPeer(&can10, dev1, dev0) == cudaSuccess &&
        can01 != 0 && can10 != 0;
    if (!peer_ok) {
        (void) cudaGetLastError();
        return false;
    }
    int mj0 = 0, mn0 = 0, mj1 = 0, mn1 = 0;
    if (cudaDeviceGetAttribute(&mj0, cudaDevAttrComputeCapabilityMajor, dev0) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn0, cudaDevAttrComputeCapabilityMinor, dev0) != cudaSuccess ||
        cudaDeviceGetAttribute(&mj1, cudaDevAttrComputeCapabilityMajor, dev1) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn1, cudaDevAttrComputeCapabilityMinor, dev1) != cudaSuccess) {
        (void) cudaGetLastError();
    } else if (!detail::p2p_device_pair_allowed(mj0, mn0, mj1, mn1, true, true, false, true, nullptr)) {
        static std::atomic<bool> pascal_logged{false};
        if (!pascal_logged.exchange(true)) {
            std::fprintf(stderr,
                         "strata p2p: disabling non-atomic PCIe P2P involving Pascal sm_%d%d/sm_%d%d GPU (%d<->%d); "
                         "using pinned host-staged copies (#11669; set STRATA_PEER_NO_P2P=0 to override)\n",
                         mj0, mn0, mj1, mn1, dev0, dev1);
        }
        return false;
    }
#if defined(__linux__)
    auto bdf_of = [](int d) -> std::string {
        char bdf[64] = {};
        if (cudaDeviceGetPCIBusId(bdf, sizeof(bdf), d) != cudaSuccess) {
            (void) cudaGetLastError();
            return {};
        }
        for (char* p = bdf; *p; ++p) *p = (char) std::tolower((unsigned char) *p);
        return std::string(bdf);
    };
    const std::string bdf0 = bdf_of(dev0);
    const std::string bdf1 = bdf_of(dev1);
    if (detail::linux_bdf_strict_iommu(bdf0) || detail::linux_bdf_strict_iommu(bdf1)) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            std::fprintf(stderr,
                         "strata p2p: disabling non-NVLink PCIe P2P between GPU %d (%s) and GPU %d (%s) under strict Linux IOMMU "
                         "(using host-staged copies; set iommu=pt or STRATA_PEER_NO_P2P=0 to override)\n",
                         dev0, bdf0.c_str(), dev1, bdf1.c_str());
        }
        return false;
    }
    auto ancestors = [](const std::string& bdf) -> std::vector<std::string> {
        if (bdf.empty()) return {};
        std::string sys = std::string("/sys/bus/pci/devices/") + bdf;
        char resolved[PATH_MAX] = {};
        if (!realpath(sys.c_str(), resolved)) return {};
        std::vector<std::string> parts;
        std::string s(resolved);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t nxt = s.find('/', pos);
            if (nxt == std::string::npos) nxt = s.size();
            if (nxt > pos) parts.push_back(s.substr(pos, nxt - pos));
            pos = nxt + 1;
        }
        if (!parts.empty()) parts.pop_back();   // drop the GPU's own BDF
        return parts;
    };
    const auto a0 = ancestors(bdf0), a1 = ancestors(bdf1);
    if (!a0.empty() && !a1.empty()) {
        size_t common_bridges = 0;
        const size_t n = std::min(a0.size(), a1.size());
        for (size_t i = 0; i < n && a0[i] == a1[i]; ++i) {
            if (a0[i].find(':') != std::string::npos && a0[i].find('.') != std::string::npos) ++common_bridges;
        }
        if (common_bridges == 0) return false;   // PHB / NODE / SYS (no shared PCIe switch)
    }
#endif
#endif
    return true;
}

/// Safe synchronous device-to-device copy across GPUs: uses cudaMemcpyPeer when p2p_topology_safe()
/// allows direct P2P, and falls back to a host-staged copy otherwise (avoiding BAR1 IOMMU write faults).
inline cudaError_t p2p_safe_memcpy_sync(void* dst, int dst_dev, const void* src, int src_dev, size_t bytes) {
    if (bytes == 0) return cudaSuccess;
    if (dst_dev == src_dev) {
        int prev = 0;
        (void) cudaGetDevice(&prev);
        if (prev != dst_dev) (void) cudaSetDevice(dst_dev);
        const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
        if (prev != dst_dev) (void) cudaSetDevice(prev);
        return e;
    }
    if (p2p_topology_safe(src_dev, dst_dev)) {
        return cudaMemcpyPeer(dst, dst_dev, src, src_dev, bytes);
    }
    std::vector<uint8_t> stage(bytes);
    int prev = 0;
    (void) cudaGetDevice(&prev);
    if (prev != src_dev) (void) cudaSetDevice(src_dev);
    cudaError_t e = cudaMemcpy(stage.data(), src, bytes, cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) {
        if (src_dev != dst_dev) (void) cudaSetDevice(dst_dev);
        e = cudaMemcpy(dst, stage.data(), bytes, cudaMemcpyHostToDevice);
    }
    if (prev != dst_dev) (void) cudaSetDevice(prev);
    return e;
}
#else
inline bool p2p_topology_safe(int dev0, int dev1) {
    return dev0 < 0 || dev1 < 0 || dev0 == dev1;
}
#endif

}  // namespace strata::core
