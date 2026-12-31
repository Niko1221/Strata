// sy_common.h - shared SYCL helpers of the Hy4-Flash Intel Arc runner (lane HY4-SYCL, target: Arc A750 8 GB, oneAPI icpx, Level Zero).
// Conventions (every kernel module of the lane follows them, so the pieces fit together):
//   * one global in-order queue hy4s::Q(); all kernels are asynchronous on it, no allocation inside kernel wrappers, no host sync inside them.
//   * device kernels use sub-group size 32 (REQD_SG32) so the reductions match the wave32 HIP code; work-group sizes are multiples of 32.
//   * residual stream x is fp32 [T][4][3072]; GEMM inputs are fp16 (sycl::half), GEMM outputs fp32 (same as the HIP runner).
//   * device buffers larger than 4 GiB are never allocated (Arc: relaxed allocation limits are off by default): big weights live in slabs.
#pragma once
#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/oneapi/experimental/graph.hpp>)
#include <sycl/ext/oneapi/experimental/graph.hpp>
#define HY4S_HAS_GRAPH 1
#else
#define HY4S_HAS_GRAPH 0
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "sy_vasync_tierpool_v3.hpp"

#define REQD_SG16 [[sycl::reqd_sub_group_size(16)]]
#define REQD_SG32 [[sycl::reqd_sub_group_size(32)]]

namespace hy4s {

inline void hy4s_setenv(const char* k, const char* v, int overwrite = 1) {
#ifdef _WIN32
    if (!overwrite && std::getenv(k)) return;
    _putenv_s(k, v);
#else
    setenv(k, v, overwrite);
#endif
}

[[noreturn]] inline void hy4s_exit_fast(int code) {
    fflush(stdout);
    fflush(stderr);
    _exit(code);
}

// storage bytes this process has read (/proc/self/io read_bytes: page-cache misses, O_DIRECT reads, readahead), in GB
inline double io_read_gb() {
    double v = 0;
#ifndef _WIN32
    if (FILE* f = fopen("/proc/self/io", "r")) {
        char ln[128];
        while (fgets(ln, sizeof ln, f)) {
            unsigned long long b;
            if (sscanf(ln, "read_bytes: %llu", &b) == 1) v = (double)b / 1e9;
        }
        fclose(f);
    }
#endif
    return v;
}

// Tree-8 speculative verification topology passed to device kernels (command_graph replayable)
struct TreePos {
    int32_t n = 0;               // 0 = standard linear chunk; 1..8 = tree node count
    uint8_t depth[8] = {};       // logical depth of node t (or source node index for KV/ivg compaction)
    uint8_t anc[8][8] = {};      // anc[t][d] = physical node index of node t's ancestor at depth d
};

// Device-resident dynamic step parameters for SYCL command_buffer / command_graph replay
struct StepParams {
    int32_t p0 = 0;
    int32_t cap_row = 0;
    int32_t a = 0;
    int32_t tree_on = 0;
    TreePos tree{};
};

using half = sycl::half;

constexpr int HID = 3072;
constexpr int NHC = 4;

inline int& primary_gpu_index() {
    static int idx = 0;
    return idx;
}

inline void set_primary_gpu_index(int idx) {
    primary_gpu_index() = idx < 0 ? 0 : idx;
}

// Enumerate all GPU devices on the active SYCL backend (Level Zero by default, or OpenCL when HY4S_BACKEND=opencl).
// Filtering to a single backend avoids duplicate OpenCL + Level Zero views of the same physical Arc cards.
inline std::vector<sycl::device> enum_gpu_devices() {
    std::vector<sycl::device> all = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (all.empty()) return all;
    const char* be_env = std::getenv("HY4S_BACKEND");
    const bool want_ocl = (be_env && std::string(be_env) == "opencl");
    const sycl::backend want_be = want_ocl ? sycl::backend::opencl : sycl::backend::ext_oneapi_level_zero;
    std::vector<sycl::device> filtered;
    for (const auto& d : all) {
        if (d.get_backend() == want_be) filtered.push_back(d);
    }
    if (!filtered.empty()) return filtered;
    // Fall back to the backend of device 0 if preferred backend isn't present
    const sycl::backend b0 = all[0].get_backend();
    for (const auto& d : all) {
        if (d.get_backend() == b0) filtered.push_back(d);
    }
    return filtered;
}

// Parse --gpus / --devices / HY4_GPUS spec: accepts either a count ("2") or a CSV ("0,1" / "1,0").
inline void parse_gpu_spec(const std::string& spec, int default_primary, int n_avail, int& out_primary, std::vector<int>& out_peers) {
    out_primary = std::max(0, default_primary);
    out_peers.clear();
    if (spec.empty() || n_avail <= 0) {
        if (n_avail > 0 && out_primary >= n_avail) out_primary = 0;
        return;
    }
    if (spec.find(',') != std::string::npos) {
        std::vector<int> ids;
        for (size_t pos = 0; pos < spec.size();) {
            size_t q = spec.find(',', pos);
            if (q == std::string::npos) q = spec.size();
            if (q > pos) {
                int id = std::atoi(spec.substr(pos, q - pos).c_str());
                if (id >= 0 && id < n_avail) {
                    bool dup = false;
                    for (int x : ids) if (x == id) { dup = true; break; }
                    if (!dup) ids.push_back(id);
                } else {
                    fprintf(stderr, "[gpu] ignoring out-of-range device index %d (visible GPUs: %d)\n", id, n_avail);
                }
            }
            pos = q + 1;
        }
        if (!ids.empty()) {
            out_primary = ids[0];
            for (size_t i = 1; i < ids.size(); ++i) out_peers.push_back(ids[i]);
        }
    } else {
        const int count = std::atoi(spec.c_str());
        if (out_primary >= n_avail) out_primary = 0;
        const int target = std::min(std::max(count, 1), n_avail);
        for (int d = 0; d < n_avail && (int)out_peers.size() + 1 < target; ++d) {
            if (d != out_primary) out_peers.push_back(d);
        }
    }
}

inline sycl::queue& Q() {
    // HY4S_DISCARD=1: the queue creates no event objects (cheaper launches; the events returned by submit/memcpy then must not be waited on - use host flags / q.wait())
    // HY4S_CPU_DEVICE=1: select CPU SYCL device (for CPU-only unit tests when GPU is unavailable/busy)
    static sycl::queue q = [] {
        auto make_props = []() -> sycl::property_list {
            const char* pf = std::getenv("HY4S_PROF");
            if (pf && pf[0] == '1') return sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()};
            const char* d = std::getenv("HY4S_DISCARD");
            if (d && d[0] == '1') return sycl::property_list{sycl::property::queue::in_order(), sycl::ext::oneapi::property::queue::discard_events()};
            return sycl::property_list{sycl::property::queue::in_order()};
        };
        const char* cpu_e = std::getenv("HY4S_CPU_DEVICE");
        if (cpu_e && cpu_e[0] == '1') {
            return sycl::queue{sycl::cpu_selector_v, make_props()};
        }
        auto devs = enum_gpu_devices();
        if (!devs.empty()) {
            const int idx = std::min(std::max(primary_gpu_index(), 0), (int)devs.size() - 1);
            return sycl::queue{devs[idx], make_props()};
        }
        return sycl::queue{sycl::gpu_selector_v, make_props()};
    }();
    return q;
}

inline void wait() { Q().wait_and_throw(); }

struct DevCaps {
    std::string name;
    std::string platform;
    size_t global_mem = 0;
    size_t max_alloc = 0;
    size_t local_mem = 0;
    size_t max_wg = 0;
    uint32_t eu_count = 0;
    bool has_sg8 = false;
    bool has_sg16 = false;
    bool has_sg32 = false;
    bool is_level_zero = false;
    bool has_graph = false;
    bool has_xmx_sg8 = false;
    bool has_xmx_sg16 = false;
    bool is_xe2_plus = false;
};

inline const DevCaps& dev_caps() {
    static DevCaps c = [] {
        DevCaps d;
        auto dev = Q().get_device();
        d.name = dev.get_info<sycl::info::device::name>();
        d.platform = dev.get_platform().get_info<sycl::info::platform::name>();
        d.global_mem = dev.get_info<sycl::info::device::global_mem_size>();
        d.max_alloc = dev.get_info<sycl::info::device::max_mem_alloc_size>();
        d.local_mem = dev.get_info<sycl::info::device::local_mem_size>();
        d.max_wg = dev.get_info<sycl::info::device::max_work_group_size>();
        d.eu_count = dev.get_info<sycl::info::device::max_compute_units>();
        for (auto s : dev.get_info<sycl::info::device::sub_group_sizes>()) {
            if (s == 8) d.has_sg8 = true;
            if (s == 16) d.has_sg16 = true;
            if (s == 32) d.has_sg32 = true;
        }
        d.is_level_zero = (dev.get_backend() == sycl::backend::ext_oneapi_level_zero);
#if HY4S_HAS_GRAPH
        d.has_graph = dev.has(sycl::aspect::ext_oneapi_limited_graph) || dev.has(sycl::aspect::ext_oneapi_graph);
#endif
        // Alchemist (DG2 / Arc A-series) supports SG=8 XMX (8x8x16 fp16, 8x8x32 int8);
        // Battlemage Xe2 (Arc B570/B580 bmg_g21, Arc Pro B60/B70 bmg_g31, Lunar Lake lnl_m) / PVC supports SG=16 XMX (8x16x16 fp16) and has no SG=8.
        // Older/non-XMX Intel iGPUs fall back to SG=32 SIMT tiled GEMM when HY4S_NO_XMX=1 or when joint_matrix is unsupported.
        const bool no_xmx = std::getenv("HY4S_NO_XMX") && std::getenv("HY4S_NO_XMX")[0] == '1';
        if (!no_xmx) {
            bool is_arc_or_xmx = (d.name.find("Arc") != std::string::npos || d.name.find("Data Center") != std::string::npos ||
                                  d.name.find("A7") != std::string::npos || d.name.find("A5") != std::string::npos ||
                                  d.name.find("A3") != std::string::npos || d.name.find("B5") != std::string::npos ||
                                  d.name.find("B6") != std::string::npos || d.name.find("B7") != std::string::npos ||
                                  d.name.find("Pro B") != std::string::npos ||
                                  d.name.find("140V") != std::string::npos || d.name.find("130V") != std::string::npos ||
                                  d.name.find("Battlemage") != std::string::npos || d.name.find("Alchemist") != std::string::npos ||
                                  d.name.find("DG2") != std::string::npos || d.name.find("BMG") != std::string::npos);
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
            try {
                namespace exp = sycl::ext::oneapi::experimental;
                const auto a = dev.get_info<exp::info::device::architecture>();
                if (a == exp::architecture::intel_gpu_acm_g10 || a == exp::architecture::intel_gpu_acm_g11 ||
                    a == exp::architecture::intel_gpu_acm_g12 || a == exp::architecture::intel_gpu_bmg_g21 ||
                    a == exp::architecture::intel_gpu_bmg_g31 || a == exp::architecture::intel_gpu_lnl_m ||
                    a == exp::architecture::intel_gpu_pvc || a == exp::architecture::intel_gpu_pvc_vg) {
                    is_arc_or_xmx = true;
                }
            } catch (...) {
            }
#endif
            // Linux drivers for Arc Pro B70 / Battlemage may report PCI IDs like "Intel(R) Graphics [0xe223]"
            if (!is_arc_or_xmx) {
                if (const size_t b = d.name.find("[0x"); b != std::string::npos) {
                    const unsigned long id = std::strtoul(d.name.c_str() + b + 1, nullptr, 16);
                    if ((id >= 0xE200 && id <= 0xE2FF) || (id >= 0x5690 && id <= 0x56BF) || id == 0x56C0 || id == 0x56C1)
                        is_arc_or_xmx = true;
                }
            }
            if (is_arc_or_xmx) {
                if (d.has_sg8) d.has_xmx_sg8 = true;
                else if (d.has_sg16) d.has_xmx_sg16 = true;
            }
            // Detect Xe2+ (Battlemage bmg_g21/bmg_g31, Lunar Lake lnl_m, PVC) for GRF128 ESIMD XMX DPAS fast paths
            bool xe2 = (d.name.find("Battlemage") != std::string::npos || d.name.find("BMG") != std::string::npos ||
                        d.name.find("Pro B") != std::string::npos || d.name.find("Arc B") != std::string::npos ||
                        d.name.find("B580") != std::string::npos || d.name.find("B570") != std::string::npos ||
                        d.name.find("B60") != std::string::npos || d.name.find("B70") != std::string::npos ||
                        d.name.find("140V") != std::string::npos || d.name.find("130V") != std::string::npos);
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
            try {
                namespace exp = sycl::ext::oneapi::experimental;
                const auto a = dev.get_info<exp::info::device::architecture>();
                if (a == exp::architecture::intel_gpu_bmg_g21 || a == exp::architecture::intel_gpu_bmg_g31 ||
                    a == exp::architecture::intel_gpu_lnl_m || a == exp::architecture::intel_gpu_pvc ||
                    a == exp::architecture::intel_gpu_pvc_vg) {
                    xe2 = true;
                }
            } catch (...) {
            }
#endif
            if (!xe2) {
                if (const size_t b = d.name.find("[0x"); b != std::string::npos) {
                    const unsigned long id = std::strtoul(d.name.c_str() + b + 1, nullptr, 16);
                    if (id >= 0xE200 && id <= 0xE2FF) xe2 = true;
                }
            }
            if (xe2 && d.has_sg16 && !d.has_sg8) d.is_xe2_plus = true;
        }
        return d;
    }();
    return c;
}

// Per-device Xe2+ detection for multi-GPU peer pools (e.g., dual B70/B60 or mixed B70 + A770).
inline bool device_is_xe2_plus(const sycl::device& dev) {
    const char* no_esimd = std::getenv("HY4S_NO_XE2_ESIMD");
    if (no_esimd && no_esimd[0] == '1') return false;
    const char* no_xmx = std::getenv("HY4S_NO_XMX");
    if (no_xmx && no_xmx[0] == '1') return false;
    bool has_sg8 = false, has_sg16 = false;
    for (auto s : dev.get_info<sycl::info::device::sub_group_sizes>()) {
        if (s == 8) has_sg8 = true;
        if (s == 16) has_sg16 = true;
    }
    if (!has_sg16 || has_sg8) return false;
    const std::string name = dev.get_info<sycl::info::device::name>();
    bool xe2 = (name.find("Battlemage") != std::string::npos || name.find("BMG") != std::string::npos ||
                name.find("Pro B") != std::string::npos || name.find("Arc B") != std::string::npos ||
                name.find("B580") != std::string::npos || name.find("B570") != std::string::npos ||
                name.find("B60") != std::string::npos || name.find("B70") != std::string::npos ||
                name.find("140V") != std::string::npos || name.find("130V") != std::string::npos);
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
    try {
        namespace exp = sycl::ext::oneapi::experimental;
        const auto a = dev.get_info<exp::info::device::architecture>();
        if (a == exp::architecture::intel_gpu_bmg_g21 || a == exp::architecture::intel_gpu_bmg_g31 ||
            a == exp::architecture::intel_gpu_lnl_m || a == exp::architecture::intel_gpu_pvc ||
            a == exp::architecture::intel_gpu_pvc_vg) {
            xe2 = true;
        }
    } catch (...) {
    }
#endif
    if (!xe2) {
        if (const size_t b = name.find("[0x"); b != std::string::npos) {
            const unsigned long id = std::strtoul(name.c_str() + b + 1, nullptr, 16);
            if (id >= 0xE200 && id <= 0xE2FF) xe2 = true;
        }
    }
    return xe2;
}

// M1: async grouped-XMX overlap + SG16 dedup decode default ON for dual-B70/B60 (STRATA_HY4_PEER_XMX=0 to opt out).
inline bool peer_xmx_overlap_on() {
    const char* v = std::getenv("STRATA_HY4_PEER_XMX");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// Probe optional P2P support between primary device and peer device with a 16-byte hardware roundtrip check.
inline bool probe_peer_p2p(sycl::queue& q0, sycl::queue& qp) {
    const char* force_pinned = std::getenv("HY4S_PEER_PINNED");
    if (force_pinned && force_pinned[0] == '1') return false;
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
    try {
        auto d0 = q0.get_device();
        auto dp = qp.get_device();
        if (!d0.ext_oneapi_can_access_peer(dp, sycl::ext::oneapi::peer_access::access_supported) ||
            !dp.ext_oneapi_can_access_peer(d0, sycl::ext::oneapi::peer_access::access_supported)) {
            return false;
        }
        d0.ext_oneapi_enable_peer_access(dp);
        dp.ext_oneapi_enable_peer_access(d0);
        uint32_t h_tx[4] = {0x12345678u, 0xCAFEBABEu, 0xA5A55A5Au, 0xDEADBEEFu};
        uint32_t h_rx01[4] = {0, 0, 0, 0};
        uint32_t h_rx10[4] = {0, 0, 0, 0};
        uint32_t* p0 = sycl::malloc_device<uint32_t>(4, q0);
        uint32_t* p1 = sycl::malloc_device<uint32_t>(4, qp);
        bool ok = false;
        if (p0 && p1) {
            q0.memcpy(p0, h_tx, sizeof(h_tx)).wait();
            qp.memset(p1, 0, sizeof(h_tx)).wait();
            qp.memcpy(p1, p0, sizeof(h_tx)).wait();
            qp.memcpy(h_rx01, p1, sizeof(h_tx)).wait();
            q0.memset(p0, 0, sizeof(h_tx)).wait();
            q0.memcpy(p0, p1, sizeof(h_tx)).wait();
            q0.memcpy(h_rx10, p0, sizeof(h_tx)).wait();
            ok = (std::memcmp(h_tx, h_rx01, sizeof(h_tx)) == 0 &&
                  std::memcmp(h_tx, h_rx10, sizeof(h_tx)) == 0);
        }
        if (p0) sycl::free(p0, q0);
        if (p1) sycl::free(p1, qp);
        return ok;
    } catch (...) {
        return false;
    }
#else
    (void)q0; (void)qp;
    return false;
#endif
}

// Per-SKU Intel Arc profile (B1.4: strictly separates B70 bmg-g31 != B60/B580 bmg-g21 != CoreUltra UMA != Alchemist).
inline const v3::IntelSkuProfileV3& sku_profile() {
    static const v3::IntelSkuProfileV3 p = v3::probe_intel_sku_v3(Q().get_device());
    return p;
}

// M3 + B1.4 + I12: SKU-aware VRAM-tier defaults respecting real Level Zero reported global_mem_size
// (32 GB Arc Pro B70 reports ~31.16 GiB; 24 GB Arc Pro B60 reports ~22.8-23.5 GiB; 12 GB Arc B580 reports ~11.6 GiB).
inline constexpr size_t kVram24GbFloorBytes = 21ull << 30;  // 24 GB Arc Pro B60 reports ~22.8-23.5 GiB (< 24 GiB)

inline int default_chunk_for_vram(size_t global_mem) {
    if (global_mem == dev_caps().global_mem) {
        const auto& sp = sku_profile();
        if (sp.sku != v3::IntelSkuV3::Unknown) return sp.prefill_chunk;
    }
    return global_mem >= (15ull << 30) ? 4096 : 2048;
}
// I12: Size-based sparse KV host-offload threshold (slot bytes: FP16=1152 B, Q8_0=672 B, Q4_0=416 B).
inline size_t sparse_kv_slot_bytes_approx(int kv_fmt) noexcept {
    if (kv_fmt == 1 /*KV_Q8_0*/) return 16u * 34u + 64u * 2u;  // 672 B
    if (kv_fmt == 2 /*KV_Q4_0*/) return 16u * 18u + 64u * 2u;  // 416 B
    return 576u * 2u;                                           // 1152 B (FP16)
}
inline int default_kv_host_above_for_vram(size_t global_mem, int kv_fmt = 0, int n_sparse_layers = 12) {
    if (global_mem == 0 || n_sparse_layers <= 0) return 24000;
    const size_t bytes_per_tok = static_cast<size_t>(n_sparse_layers) * sparse_kv_slot_bytes_approx(kv_fmt);
    if (bytes_per_tok == 0) return 24000;
    // >= 21 GiB (24 GB B60 / 32 GB B70): keep up to 18% of VRAM in sparse KV (262K Q8_0 / 131K+ FP16).
    // < 21 GiB (12 GB B580 / 16 GB A770): size by 12% of VRAM instead of hardcoded 24,000 tokens.
    const double kv_frac = (global_mem >= kVram24GbFloorBytes) ? 0.18 : 0.12;
    const size_t budget_bytes = static_cast<size_t>(static_cast<double>(global_mem) * kv_frac);
    const int fit_toks = static_cast<int>(std::min<size_t>(budget_bytes / bytes_per_tok, 1048576ull));
    const int floor_toks = (global_mem >= kVram24GbFloorBytes) ? 131072 : 24000;
    return std::max(floor_toks, (fit_toks / 4096) * 4096);
}
// I12: Real available-VRAM size check deciding whether full sparse KV should migrate to Host RAM.
inline bool should_use_host_sparse_kv(size_t global_mem, size_t vram_allocated_bytes,
                                      int max_ctx, int kv_fmt, int n_sparse_layers,
                                      int kv_host_above, int kv_host_above_cli) noexcept {
    if (kv_host_above_cli >= 0) return max_ctx > kv_host_above_cli;
    if (global_mem == 0 || n_sparse_layers <= 0 || max_ctx <= 0) return max_ctx > kv_host_above;
    const size_t slots = static_cast<size_t>(((max_ctx + 8 + 15) / 16) * 16);
    const size_t kv_bytes = static_cast<size_t>(n_sparse_layers) * slots * sparse_kv_slot_bytes_approx(kv_fmt);
    const size_t min_free_reserve = (global_mem >= kVram24GbFloorBytes) ? (2560ull << 20) : (2048ull << 20);
    const size_t avail_vram = (global_mem > vram_allocated_bytes + min_free_reserve)
                                  ? (global_mem - vram_allocated_bytes - min_free_reserve)
                                  : 0ull;
    const double max_kv_frac = (global_mem >= kVram24GbFloorBytes) ? 0.20 : 0.15;
    const size_t frac_cap = static_cast<size_t>(static_cast<double>(global_mem) * max_kv_frac);
    const size_t limit_bytes = std::min(avail_vram, frac_cap);
    return kv_bytes > limit_bytes;
}
inline bool default_vision_cpu_for_vram(size_t global_mem) {
    // Universal ALL-GPU Dynamic Elastic Vision (v0.2.47): all GPUs default to GPU Vision
    // (0 MiB idle VRAM via per-image transient staging arena), falling back to CPU only on OOM or 0 VRAM.
    return global_mem == 0;
}
// A1: Match HIP's < 36 GiB threshold so 32 GB Arc Pro B70 & 24 GB Arc Pro B60 free +5.5 GiB VRAM for hot experts
// AND move dense BF16 trunk GEMMs onto 0 B-spill Xe2 packed Q8_0 16x32 XMX DPAS!
inline bool default_trunk_q8_for_vram(size_t global_mem) {
    return global_mem < (36ull << 30);
}
inline bool default_keep_emb_host_for_vram(size_t global_mem) {
    return global_mem < (36ull << 30);
}

// I15: Clear diagnostic telemetry banner when running on Alchemist (Arc A770/A750) or non-Xe2 portable fallback.
inline std::string format_non_xe2_telemetry_banner(const v3::IntelSkuProfileV3& sp) {
    if (sp.is_xe2_plus) return {};
    char buf[384];
    std::snprintf(buf, sizeof buf,
                  "[hy4-sycl] NOTE: %s (%s, %.2f GiB VRAM) is running on the portable SG32 fallback path "
                  "(non-Xe2; Battlemage Xe2 ESIMD XMX DPAS fast paths are inactive; performance is slower than Arc B580/B60/B70)",
                  sp.sku_name ? sp.sku_name : "Intel GPU",
                  sp.arch_tag ? sp.arch_tag : "generic",
                  static_cast<double>(sp.vram_bytes) / 1073741824.0);
    return std::string(buf);
}
inline void print_non_xe2_telemetry_if_needed() {
    const std::string msg = format_non_xe2_telemetry_banner(sku_profile());
    if (!msg.empty()) {
        std::fprintf(stderr, "%s\n", msg.c_str());
        std::fflush(stderr);
    }
}

inline size_t& dev_bytes_allocated() { static size_t b = 0; return b; }  // running total of dalloc bytes (the free-memory query of the driver reports the whole card)

// I16: Explicit OOM ERR formatter & reporter (prints ERR oom: to BOTH stdout & stderr before exit so Strata Serve detects OOM immediately!).
inline std::string format_oom_err_line(const char* kind, size_t req_bytes,
                                       size_t alloc_bytes, size_t total_vram_bytes,
                                       const char* detail = nullptr) {
    char buf[512];
    if (detail && detail[0] != '\0') {
        std::snprintf(buf, sizeof buf,
                      "ERR oom: out of %s memory requesting %.2f MiB (%zu bytes; device allocated %.2f / %.2f GiB): %s",
                      kind ? kind : "device",
                      static_cast<double>(req_bytes) / 1048576.0, req_bytes,
                      static_cast<double>(alloc_bytes) / 1073741824.0,
                      static_cast<double>(total_vram_bytes) / 1073741824.0,
                      detail);
    } else {
        std::snprintf(buf, sizeof buf,
                      "ERR oom: out of %s memory requesting %.2f MiB (%zu bytes; device allocated %.2f / %.2f GiB)",
                      kind ? kind : "device",
                      static_cast<double>(req_bytes) / 1048576.0, req_bytes,
                      static_cast<double>(alloc_bytes) / 1073741824.0,
                      static_cast<double>(total_vram_bytes) / 1073741824.0);
    }
    return std::string(buf);
}

[[noreturn]] inline void report_oom_and_exit(const char* kind, size_t req_bytes, const char* detail = nullptr) {
    size_t tot_vram = 0;
    try { tot_vram = dev_caps().global_mem; } catch (...) {}
    const std::string msg = format_oom_err_line(kind, req_bytes, dev_bytes_allocated(), tot_vram, detail);
    std::fprintf(stdout, "%s\n", msg.c_str());
    std::fprintf(stderr, "%s\n", msg.c_str());
    std::fflush(stdout);
    std::fflush(stderr);
    _exit(3);
}

template <class T> inline T* dalloc(size_t n) {
    const size_t cnt = n ? n : 1;
    const size_t bytes = cnt * sizeof(T);
    T* p = nullptr;
    try {
        p = sycl::malloc_device<T>(cnt, Q());
    } catch (const std::exception& e) {
        report_oom_and_exit("device", bytes, e.what());
    }
    if (!p) {
        report_oom_and_exit("device", bytes, "malloc_device returned nullptr");
    }
    dev_bytes_allocated() += bytes;
    return p;
}
template <class T> inline T* halloc(size_t n) {  // pinned host memory
    const size_t cnt = n ? n : 1;
    const size_t bytes = cnt * sizeof(T);
    T* p = nullptr;
    try {
        p = sycl::malloc_host<T>(cnt, Q());
    } catch (const std::exception& e) {
        report_oom_and_exit("host", bytes, e.what());
    }
    if (!p) {
        report_oom_and_exit("host", bytes, "malloc_host returned nullptr");
    }
    return p;
}
inline void dfree(void* p) { sycl::free(p, Q()); }
inline void h2d(void* d, const void* h, size_t bytes) { Q().memcpy(d, h, bytes); }
inline void d2h(void* h, const void* d, size_t bytes) { Q().memcpy(h, d, bytes); }
inline void d2d(void* dst, const void* src, size_t bytes) { Q().memcpy(dst, src, bytes); }
// B1.3: Route multi-MiB device clears through chunked <=256 MiB compute-kernel zeroing
// (preventing B70 blitter CAT-error GT resets) while keeping <=1 MiB async inside command_graph!
inline void dzero(void* d, size_t bytes) { v3::big_fill_zero_v3(Q(), d, bytes); }

// ---- weight formats (same ids as skgemm.hip.h Fmt, and as hy4_manifest.h WFmt; 200+ = native GGUF types)
enum Fmt {
    FMT_S2 = 2, FMT_S3 = 3, FMT_S4 = 4, FMT_S5 = 5, FMT_S6 = 6, FMT_S8 = 8,
    FMT_Q8ROW = 100, FMT_F32 = 101,
    FMT_GGUF_F32 = 200,
    FMT_GGUF_F16 = 201,
    FMT_GGUF_Q8_0 = 208,
    FMT_GGUF_Q2_K = 210,
    FMT_GGUF_Q3_K = 211,
    FMT_GGUF_Q4_K = 212,
    FMT_GGUF_Q5_K = 213,
    FMT_GGUF_Q6_K = 214,
    FMT_GGUF_IQ2_XXS = 216,
    FMT_GGUF_IQ2_XS = 217,
    FMT_GGUF_IQ3_XXS = 218,
    FMT_GGUF_IQ4_NL = 220,
    FMT_GGUF_IQ3_S = 221,
    FMT_GGUF_IQ2_S = 222,
    FMT_GGUF_IQ4_XS = 223,
    FMT_GGUF_BF16 = 230,
    FMT_GGUF_Q1_0 = 241,
    FMT_GGUF_F8_E4M3 = 243
};

constexpr bool is_gguf_fmt(int f) { return f >= 200; }
constexpr int gguf_type_to_fmt(int t) { return 200 + t; }
constexpr int fmt_to_gguf_type(int f) { return f >= 200 ? (f - 200) : -1; }

constexpr int gguf_block_elems(int f) {
    switch (f) {
        case FMT_GGUF_F32: case FMT_GGUF_F16: case FMT_GGUF_BF16: case FMT_GGUF_F8_E4M3: return 1;
        case FMT_GGUF_Q8_0: case FMT_GGUF_IQ4_NL: return 32;
        case FMT_GGUF_Q1_0: return 128;
        case FMT_GGUF_Q2_K: case FMT_GGUF_Q3_K: case FMT_GGUF_Q4_K: case FMT_GGUF_Q5_K: case FMT_GGUF_Q6_K:
        case FMT_GGUF_IQ2_XXS: case FMT_GGUF_IQ2_XS: case FMT_GGUF_IQ2_S:
        case FMT_GGUF_IQ3_XXS: case FMT_GGUF_IQ3_S: case FMT_GGUF_IQ4_XS: return 256;
        default: return 0;
    }
}
constexpr int gguf_block_bytes(int f) {
    switch (f) {
        case FMT_GGUF_F32: return 4;
        case FMT_GGUF_F16: case FMT_GGUF_BF16: return 2;
        case FMT_GGUF_F8_E4M3: return 1;
        case FMT_GGUF_Q8_0: return 34;
        case FMT_GGUF_IQ4_NL: return 18;
        case FMT_GGUF_Q1_0: return 18;
        case FMT_GGUF_Q2_K: return 84;
        case FMT_GGUF_Q3_K: return 110;
        case FMT_GGUF_Q4_K: return 144;
        case FMT_GGUF_Q5_K: return 176;
        case FMT_GGUF_Q6_K: return 210;
        case FMT_GGUF_IQ2_XXS: return 66;
        case FMT_GGUF_IQ2_XS: return 74;
        case FMT_GGUF_IQ2_S: return 82;
        case FMT_GGUF_IQ3_XXS: return 98;
        case FMT_GGUF_IQ3_S: return 110;
        case FMT_GGUF_IQ4_XS: return 136;
        default: return 0;
    }
}
constexpr size_t gguf_row_bytes(int f, int K) {
    const int be = gguf_block_elems(f);
    return be > 0 ? (size_t)(K / be) * (size_t)gguf_block_bytes(f) : 0;
}

constexpr int sk_sb_bytes(int f) {
    return f == FMT_S2 ? 70 : f == FMT_S3 ? 102 : f == FMT_S4 ? 134 : f == FMT_S5 ? 166 : f == FMT_S6 ? 198 : f == FMT_S8 ? 262 : 0;
}
constexpr size_t weight_bytes(int fmt, int N, int K) {
    return is_gguf_fmt(fmt) ? (size_t)N * gguf_row_bytes(fmt, K)
         : fmt == FMT_Q8ROW ? (size_t)N * 4 + (size_t)N * K
         : fmt == FMT_F32 ? (size_t)N * K * 4
         : (size_t)N * (K / 256) * sk_sb_bytes(fmt);
}

// ---- device-side helpers
inline float sigmoidf_(float x) { return 1.0f / (1.0f + sycl::native::exp(-x)); }
inline float siluf_(float x) { return x / (1.0f + sycl::native::exp(-x)); }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
inline float h2f_bits(uint16_t b) { return (float)sycl::bit_cast<half>(b); }

template <int FMT> constexpr float sk_half() {
    return FMT == FMT_S2 ? 1.5f : FMT == FMT_S3 ? 3.5f : FMT == FMT_S4 ? 7.5f : FMT == FMT_S5 ? 15.5f : FMT == FMT_S6 ? 31.5f : 0.0f;
}
// quantized integer of weight i (0..255) of a super-block payload `pl` (= block + 6)
template <int FMT> inline int sk_q(const uint8_t* pl, int i) {
    if constexpr (FMT == FMT_S2) return (pl[i >> 2] >> ((i & 3) * 2)) & 3;
    else if constexpr (FMT == FMT_S3) return ((pl[i >> 2] >> ((i & 3) * 2)) & 3) | (((pl[64 + (i >> 3)] >> (i & 7)) & 1) << 2);
    else if constexpr (FMT == FMT_S4) return (pl[i >> 1] >> ((i & 1) * 4)) & 15;
    else if constexpr (FMT == FMT_S5) return ((pl[i >> 1] >> ((i & 1) * 4)) & 15) | (((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4);
    else if constexpr (FMT == FMT_S6) return ((pl[i >> 1] >> ((i & 1) * 4)) & 15) | (((pl[128 + (i >> 2)] >> ((i & 3) * 2)) & 3) << 4);
    else return (int)(int8_t)pl[i];  // S8
}
// weight i (0..255) of super-block blk: (q - H) * D * u[g]/255
template <int FMT> inline float sk_weight(const uint8_t* blk, int i) {
    const float D = h2f_bits(ld16(blk));
    const float eff = D * ((float)blk[2 + (i >> 6)] / 255.0f);
    return ((float)sk_q<FMT>(blk + 6, i) - sk_half<FMT>()) * eff;
}

// sub-group (32 lanes) reductions
template <class It> inline float sg_sum(const It& it, float v) { return sycl::reduce_over_group(it.get_sub_group(), v, sycl::plus<float>()); }
// work-group sum for a 1-D group of any multiple-of-32 size; `sh` is a local array of >= 32 floats
template <class It, class P> inline float wg_sum(const It& it, float v, P sh) {
    auto sg = it.get_sub_group();
    v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
    const int w = (int)sg.get_group_linear_id(), l = (int)sg.get_local_linear_id();
    sycl::group_barrier(it.get_group());
    if (l == 0) sh[w] = v;
    sycl::group_barrier(it.get_group());
    const int nw = (int)it.get_local_range(0) >> 5;
    float r = (l < nw) ? (float)sh[l] : 0.0f;
    return sycl::reduce_over_group(sg, r, sycl::plus<float>());
}

// work-group local memory declared inside the kernel (like __shared__): T* p = lmem<float, 32>(it);   (uninitialised)
template <class T, int N, class It> inline T* lmem(const It& it) {
    auto p = sycl::ext::oneapi::group_local_memory_for_overwrite<T[N]>(it.get_group());
    return &(*p)[0];
}
// 1-D launch: G groups of B threads
inline sycl::nd_range<1> NR(size_t G, size_t B) { return sycl::nd_range<1>(G * B, B); }
inline int sg_lane(const sycl::nd_item<1>& it) { return (int)it.get_sub_group().get_local_linear_id(); }
// xor-shuffle inside the sub-group
template <class T> inline T shfl_xor(const sycl::nd_item<1>& it, T v, int m) { return sycl::permute_group_by_xor(it.get_sub_group(), v, (unsigned)m); }

}  // namespace hy4s
