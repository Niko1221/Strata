// src/q4lite/q4_rdna23.cu - Per-device Real-Card Guard and sub-knobs for STRATA_RDNA23.
#include "q4_rdna23.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::q4lite::gpu {

namespace {

bool env_is_one(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] == '1' && e[1] == '\0';
}

bool env_subknob_on(const char* name) {
    const char* e = std::getenv(name);
    return !(e && e[0] == '0' && e[1] == '\0');
}

bool is_generic_amd_name(const char* name) {
    if (!name || name[0] == '\0') return true;
    return std::strcmp(name, "AMD Radeon") == 0 || std::strcmp(name, "AMD Radeon Graphics") == 0;
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
uint32_t read_pci_device_id(int domain, int bus, int dev) {
    char path[128];
    std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.0/device",
                  static_cast<unsigned>(domain), static_cast<unsigned>(bus), static_cast<unsigned>(dev));
    FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    unsigned int did = 0;
    const int n = std::fscanf(f, "%x", &did);
    std::fclose(f);
    return n == 1 ? static_cast<uint32_t>(did) : 0;
}
#endif

struct DevCacheEntry {
    bool initialized = false;
    Rdna23DeviceConfig cfg{};
};

std::mutex g_cache_mu;
std::array<DevCacheEntry, 64> g_dev_cache;
std::array<bool, 64> g_refused_logged{};

}  // namespace

bool rdna23_master_enabled() {
    static const bool on = env_is_one("STRATA_RDNA23");
    return on;
}

bool rdna23_exact_enabled() {
    static const bool ex = env_is_one("STRATA_RDNA23_EXACT");
    return ex;
}

Rdna23DeviceConfig rdna23_check_device(int dev) {
    if (!rdna23_master_enabled()) return {};
    if (dev < 0) {
        int cur = 0;
        if (cudaGetDevice(&cur) == cudaSuccess) dev = cur;
        else dev = 0;
    }
    const int idx = dev & 63;
    std::lock_guard<std::mutex> lk(g_cache_mu);
    if (g_dev_cache[idx].initialized) return g_dev_cache[idx].cfg;

    Rdna23DeviceConfig cfg{};
    cfg.exact = rdna23_exact_enabled();

#if defined(STRATA_USE_HIP)
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        const bool base_ok = !p.integrated && p.warpSize == 32;
        if (base_ok) {
            const bool arch_1100 = std::strncmp(p.gcnArchName, "gfx1100", 7) == 0 &&
                                   (p.gcnArchName[7] == '\0' || p.gcnArchName[7] == ':');
            const bool arch_1031 = std::strncmp(p.gcnArchName, "gfx1031", 7) == 0 &&
                                   (p.gcnArchName[7] == '\0' || p.gcnArchName[7] == ':');

            if (arch_1100 && (p.multiProcessorCount == 42 || p.multiProcessorCount == 84) &&
                p.totalGlobalMem >= (18ull << 30) && p.totalGlobalMem <= (22ull << 30)) {
                bool id_ok = std::strstr(p.name, "7900 XT") != nullptr && std::strstr(p.name, "7900 XTX") == nullptr;
#ifdef __linux__
                if (!id_ok && is_generic_amd_name(p.name)) {
                    id_ok = read_pci_device_id(p.pciDomainID, p.pciBusID, p.pciDeviceID) == 0x744cu;
                }
#endif
                if (id_ok) {
                    cfg.active = true;
                    cfg.is_rdna3 = true;
                }
            } else if (arch_1031 && (p.multiProcessorCount == 20 || p.multiProcessorCount == 40) &&
                       p.totalGlobalMem >= (10ull << 30) && p.totalGlobalMem <= (14ull << 30)) {
                // Navi 22 at 40 CUs: the RX 6700 XT and the RX 6750 XT (the same die at higher clocks)
                bool id_ok = std::strstr(p.name, "6700 XT") != nullptr || std::strstr(p.name, "6750 XT") != nullptr;
#ifdef __linux__
                if (!id_ok && is_generic_amd_name(p.name)) {
                    id_ok = read_pci_device_id(p.pciDomainID, p.pciBusID, p.pciDeviceID) == 0x73dfu;
                }
#endif
                if (id_ok) {
                    cfg.active = true;
                    cfg.is_rdna2 = true;
                }
            } else if (arch_1031 && (p.multiProcessorCount == 18 || p.multiProcessorCount == 36) &&
                       p.totalGlobalMem >= (9ull << 30) && p.totalGlobalMem <= (11ull << 30)) {
                // RX 6700 (non-XT): the same Navi 22 die, 36 CUs, 10 GB (ROCm reports 18 and 9.98 GiB)
                bool id_ok = std::strstr(p.name, "RX 6700") != nullptr && std::strstr(p.name, "6700 XT") == nullptr;
#ifdef __linux__
                if (!id_ok && is_generic_amd_name(p.name)) {
                    id_ok = read_pci_device_id(p.pciDomainID, p.pciBusID, p.pciDeviceID) == 0x73dfu;
                }
#endif
                if (id_ok) {
                    cfg.active = true;
                    cfg.is_rdna2 = true;
                }
            }
        }
        if (!cfg.active && !g_refused_logged[idx]) {
            g_refused_logged[idx] = true;
            std::fprintf(stderr,
                         "strata-q4-lite: STRATA_RDNA23=1 refused on device %d (name='%s', arch='%s', mp=%d, vram=%.2f GiB, warp=%d, int=%d)\n",
                         dev, p.name, p.gcnArchName, p.multiProcessorCount,
                         static_cast<double>(p.totalGlobalMem) / 1073741824.0, p.warpSize, p.integrated ? 1 : 0);
        }
    } else if (!g_refused_logged[idx]) {
        g_refused_logged[idx] = true;
        std::fprintf(stderr, "strata-q4-lite: STRATA_RDNA23=1 refused on device %d (cudaGetDeviceProperties failed)\n", dev);
    }
#else
    if (!g_refused_logged[idx]) {
        g_refused_logged[idx] = true;
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            std::fprintf(stderr, "strata-q4-lite: STRATA_RDNA23=1 refused on non-HIP device %d (name='%s')\n", dev, p.name);
        } else {
            std::fprintf(stderr, "strata-q4-lite: STRATA_RDNA23=1 refused on non-HIP device %d\n", dev);
        }
    }
#endif

    g_dev_cache[idx].initialized = true;
    g_dev_cache[idx].cfg = cfg;
    return cfg;
}

bool rdna23_cpu_moe_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_CPU_MOE");
    return kOn && rdna23_check_device(dev).active;
}

bool rdna23_hc_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_HC");
    return kOn && rdna23_check_device(dev).active;
}

bool rdna23_mtp_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_MTP");
    return kOn && rdna23_check_device(dev).active;
}

bool rdna23_pf_direct_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_PF_DIRECT");
    const auto cfg = rdna23_check_device(dev);
    return kOn && cfg.active && cfg.is_rdna3;
}

bool rdna23_pf_stage_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_PF_STAGE");
    return kOn && rdna23_check_device(dev).active;
}

int rdna23_pf_stage_mib() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_RDNA23_PF_STAGE_MB");
        const int n = e && e[0] ? std::atoi(e) : 160;
        return n > 32 ? n : 32;
    }();
    return v;
}

bool rdna23_rdna2_pf_on(int dev) {
    static const bool kOn = env_subknob_on("STRATA_RDNA23_RDNA2_PF");
    const auto cfg = rdna23_check_device(dev);
    return kOn && cfg.active && cfg.is_rdna2;
}

}  // namespace strata::q4lite::gpu
