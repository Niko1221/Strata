// SPDX-License-Identifier: MIT
// sy_l0_copy_engine.cpp - Level Zero V2 Copy Engine (`qc`), 512-Slot Streaming Ring, Layer-Major 32K-128K
// Superchunk Scheduler, and WDDM-Safe GPU-Side Resident Routing Helper for Hy4.1-Flash SYCL.
// 100% cleanroom Strata implementation.

#include "sy_l0_copy_engine.hpp"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#if defined(__has_include)
#if __has_include(<level_zero/ze_api.h>)
#include <level_zero/ze_api.h>
#define HY4_L0V2_HAS_ZE_HDR 1
#endif
#endif
#ifndef HY4_L0V2_HAS_ZE_HDR
extern "C" {
typedef struct _ze_command_list_handle_t* ze_command_list_handle_t;
}
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#if defined(_MSC_VER)
#pragma comment(lib, "psapi.lib")
#pragma comment(lib, "advapi32.lib")
#endif
#define HY4_ZE_CALL __cdecl
#else
#include <dlfcn.h>
#define HY4_ZE_CALL
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace hy4s {
namespace l0v2 {

namespace {

// Minimal cleanroom Level Zero Core ABI definitions (zero SDK header dependency).
std::atomic<uint64_t> g_gpu_router_calls{0};
std::atomic<uint64_t> g_gpu_prep_jobs_calls{0};
std::atomic<uint64_t> g_gpu_csr_calls{0};

typedef struct _hy4_ze_context_t* hy4_ze_context_t;
typedef struct _hy4_ze_device_t* hy4_ze_device_t;
typedef struct _hy4_ze_cmdlist_t* hy4_ze_cmdlist_t;
typedef struct _hy4_ze_event_t* hy4_ze_event_t;
typedef int32_t hy4_ze_result_t;

constexpr hy4_ze_result_t kZeSuccess = 0;
constexpr uint32_t kZeStypeQueueDesc = 0x0000000fu;
constexpr uint32_t kZeStypeQueueGroupProps = 0x00020006u;
constexpr uint32_t kZeGroupFlagCompute = (1u << 0);
constexpr uint32_t kZeGroupFlagCopy = (1u << 1);
constexpr uint32_t kZeQueueFlagInOrder = (1u << 1);
constexpr int32_t kZeQueueModeSync = 1;
constexpr int32_t kZeQueueModeAsync = 2;
constexpr int32_t kZeQueuePrioNormal = 0;

struct Hy4ZeQueueGroupProps {
    uint32_t stype;
    void* pNext;
    uint32_t flags;
    size_t maxMemoryFillPatternSize;
    uint32_t numQueues;
};

struct Hy4ZeQueueDesc {
    uint32_t stype;
    const void* pNext;
    uint32_t ordinal;
    uint32_t index;
    uint32_t flags;
    int32_t mode;
    int32_t priority;
};

struct ZeDynApi {
    bool loaded = false;
    bool ambiguous = false;
    std::string loader_path;

    hy4_ze_result_t (HY4_ZE_CALL *deviceGetCommandQueueGroupProperties)(
        hy4_ze_device_t, uint32_t*, Hy4ZeQueueGroupProps*) = nullptr;
    hy4_ze_result_t (HY4_ZE_CALL *commandListCreateImmediate)(
        hy4_ze_context_t, hy4_ze_device_t, const Hy4ZeQueueDesc*, hy4_ze_cmdlist_t*) = nullptr;
    hy4_ze_result_t (HY4_ZE_CALL *commandListDestroy)(hy4_ze_cmdlist_t) = nullptr;
    hy4_ze_result_t (HY4_ZE_CALL *commandListAppendMemoryCopy)(
        hy4_ze_cmdlist_t, void*, const void*, size_t, hy4_ze_event_t, uint32_t, hy4_ze_event_t*) = nullptr;
    hy4_ze_result_t (HY4_ZE_CALL *commandListHostSynchronize)(
        hy4_ze_cmdlist_t, uint64_t) = nullptr;
};

#if defined(_WIN32)
std::string norm_win_path(const std::string& p) {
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

bool is_ze_loader_name(const std::string& p) {
    const size_t pos = p.find_last_of("/\\");
    std::string base = (pos == std::string::npos) ? p : p.substr(pos + 1);
    for (char& c : base) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return base == "ze_loader.dll";
}

std::string query_win_l0_registry_dll() {
    HKEY key = nullptr;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "SOFTWARE\\Intel\\oneAPI\\LevelZero\\1", 0, KEY_READ, &key) != ERROR_SUCCESS)
        return {};
    DWORD type = 0, size = 0;
    std::string res;
    if (RegQueryValueExA(key, "LevelZeroLoaderPath", nullptr, &type, nullptr, &size) == ERROR_SUCCESS &&
        (type == REG_SZ || type == REG_EXPAND_SZ) && size > 0 && size < 32768) {
        std::string raw(size, '\0');
        if (RegQueryValueExA(key, "LevelZeroLoaderPath", nullptr, &type,
                             reinterpret_cast<LPBYTE>(raw.data()), &size) == ERROR_SUCCESS) {
            while (!raw.empty() && raw.back() == '\0') raw.pop_back();
            if (!raw.empty()) {
                if (!is_ze_loader_name(raw)) {
                    if (raw.back() != '\\' && raw.back() != '/') raw.push_back('\\');
                    raw += "ze_loader.dll";
                }
                res = std::move(raw);
            }
        }
    }
    RegCloseKey(key);
    return res;
}
#endif

const ZeDynApi& ze_api() {
    static ZeDynApi api;
    static std::once_flag once;
    std::call_once(once, [] {
#if defined(_WIN32)
        // Guard against dual ze_loader.dll processes (System32 vs oneAPI loader).
        HMODULE mods[1024];
        DWORD need = 0;
        std::vector<HMODULE> ze_mods;
        std::vector<std::string> ze_paths;
        std::vector<std::string> distinct_norm;
        if (EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &need)) {
            const DWORD count = std::min<DWORD>(need / sizeof(HMODULE), 1024);
            for (DWORD i = 0; i < count; ++i) {
                char buf[MAX_PATH] = {};
                if (GetModuleFileNameA(mods[i], buf, MAX_PATH) > 0 && is_ze_loader_name(buf)) {
                    std::string p(buf);
                    std::string n = norm_win_path(p);
                    if (std::find(distinct_norm.begin(), distinct_norm.end(), n) == distinct_norm.end()) {
                        distinct_norm.push_back(n);
                        ze_mods.push_back(mods[i]);
                        ze_paths.push_back(p);
                    }
                }
            }
        }
        const std::string reg_dll = query_win_l0_registry_dll();
        const std::string reg_norm = reg_dll.empty() ? std::string() : norm_win_path(reg_dll);
        HMODULE h = nullptr;
        if (!reg_norm.empty()) {
            for (size_t i = 0; i < distinct_norm.size(); ++i) {
                if (distinct_norm[i] == reg_norm) {
                    h = ze_mods[i];
                    api.loader_path = ze_paths[i];
                    break;
                }
            }
        }
        if (!h) {
            if (distinct_norm.size() > 1) {
                api.ambiguous = true;
                return;
            } else if (distinct_norm.size() == 1) {
                h = ze_mods[0];
                api.loader_path = ze_paths[0];
            } else if (!reg_dll.empty() && GetFileAttributesA(reg_dll.c_str()) != INVALID_FILE_ATTRIBUTES) {
                h = LoadLibraryA(reg_dll.c_str());
                if (h) api.loader_path = reg_dll;
            } else {
                h = LoadLibraryA("ze_loader.dll");
                if (h) {
                    char buf[MAX_PATH] = {};
                    if (GetModuleFileNameA(h, buf, MAX_PATH) > 0) api.loader_path = buf;
                }
            }
        }
        if (!h) return;
        auto sym = [&](const char* name) -> void* { return reinterpret_cast<void*>(GetProcAddress(h, name)); };
#else
        void* h = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (!h) h = dlopen("libze_loader.so.1", RTLD_NOW);
        if (!h) return;
        api.loader_path = "libze_loader.so.1";
        auto sym = [&](const char* name) -> void* { return dlsym(h, name); };
#endif
        api.deviceGetCommandQueueGroupProperties =
            reinterpret_cast<decltype(api.deviceGetCommandQueueGroupProperties)>(sym("zeDeviceGetCommandQueueGroupProperties"));
        api.commandListCreateImmediate =
            reinterpret_cast<decltype(api.commandListCreateImmediate)>(sym("zeCommandListCreateImmediate"));
        api.commandListDestroy =
            reinterpret_cast<decltype(api.commandListDestroy)>(sym("zeCommandListDestroy"));
        api.commandListAppendMemoryCopy =
            reinterpret_cast<decltype(api.commandListAppendMemoryCopy)>(sym("zeCommandListAppendMemoryCopy"));
        api.commandListHostSynchronize =
            reinterpret_cast<decltype(api.commandListHostSynchronize)>(sym("zeCommandListHostSynchronize"));
        api.loaded = (api.deviceGetCommandQueueGroupProperties != nullptr &&
                      api.commandListCreateImmediate != nullptr &&
                      api.commandListAppendMemoryCopy != nullptr);
    });
    return api;
}

bool env_is_zero(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '0';
}

bool env_is_one(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1';
}

// Kernel tags (cleanly separated per_kernel device code split)
class KHy4L0v2RouteTopk;
class KHy4L0v2PrepResidentJobs;
class KHy4L0v2CsrHist;
class KHy4L0v2CsrScan;
class KHy4L0v2CsrScatter;

}  // namespace

// -----------------------------------------------------------------------------
// 1. L0CopyEngine Implementation
// -----------------------------------------------------------------------------
L0CopyEngine::~L0CopyEngine() { shutdown(); }

bool L0CopyEngine::init(sycl::queue& compute_q, const char* tag) {
    shutdown();
    info_ = {};
    const sycl::device dev = compute_q.get_device();
    const sycl::context ctx = compute_q.get_context();

    const bool l0_v2_off = env_is_zero("SYCL_UR_USE_LEVEL_ZERO_V2") || env_is_zero("UR_LOADER_USE_LEVEL_ZERO_V2");
    info_.l0_v2_detected = !l0_v2_off && (dev.get_backend() == sycl::backend::ext_oneapi_level_zero);

    const bool copy_engine_disabled = env_is_zero("STRATA_COPY_ENGINE");
    const bool direct_copy_enabled =
#if defined(_WIN32)
        !env_is_zero("STRATA_WIN_L0_DIRECT_COPY");
#else
        env_is_one("STRATA_WIN_L0_DIRECT_COPY");
#endif

    // Try Level Zero hardware copy engine discovery (Battlemage Xe2+ or explicit STRATA_COPY_ENGINE=1).
    const bool is_xe2 = device_is_xe2_plus(dev);
    const bool try_l0_ce = !copy_engine_disabled &&
                           dev.get_backend() == sycl::backend::ext_oneapi_level_zero &&
                           (is_xe2 || env_is_one("STRATA_COPY_ENGINE"));

    if (try_l0_ce) {
        const ZeDynApi& zf = ze_api();
        info_.loader_ambiguous = zf.ambiguous;
        info_.loader_path = zf.loader_path;
        if (zf.loaded) {
            try {
                auto zctx = reinterpret_cast<hy4_ze_context_t>(
                    sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx));
                auto zdev = reinterpret_cast<hy4_ze_device_t>(
                    sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev));
                uint32_t ng = 0;
                if (zf.deviceGetCommandQueueGroupProperties(zdev, &ng, nullptr) == kZeSuccess && ng > 0) {
                    std::vector<Hy4ZeQueueGroupProps> grp(ng);
                    for (auto& g : grp) {
                        std::memset(&g, 0, sizeof(g));
                        g.stype = kZeStypeQueueGroupProps;
                    }
                    if (zf.deviceGetCommandQueueGroupProperties(zdev, &ng, grp.data()) == kZeSuccess) {
                        int copy_only_ord = -1;
                        int any_copy_ord = -1;
                        for (uint32_t i = 0; i < ng; ++i) {
                            if ((grp[i].flags & kZeGroupFlagCopy) && grp[i].numQueues > 0) {
                                if (any_copy_ord < 0) any_copy_ord = static_cast<int>(i);
                                if (!(grp[i].flags & kZeGroupFlagCompute) && copy_only_ord < 0) {
                                    copy_only_ord = static_cast<int>(i);
                                }
                            }
                        }
                        const int ord = (copy_only_ord >= 0) ? copy_only_ord : any_copy_ord;
                        if (ord >= 0) {
                            info_.copy_queue_ordinal = ord;
                            // A. Wrap hardware copy engine immediate command list into a SYCL queue (requires L0 V2).
                            if (info_.l0_v2_detected && copy_only_ord >= 0) {
                                Hy4ZeQueueDesc qd{};
                                qd.stype = kZeStypeQueueDesc;
                                qd.ordinal = static_cast<uint32_t>(copy_only_ord);
                                qd.index = 0;
                                qd.flags = kZeQueueFlagInOrder;
                                qd.mode = kZeQueueModeAsync;
                                qd.priority = kZeQueuePrioNormal;
                                hy4_ze_cmdlist_t cl = nullptr;
                                if (zf.commandListCreateImmediate(zctx, zdev, &qd, &cl) == kZeSuccess && cl != nullptr) {
                                    // SYCL interop make_queue expects the native immediate command list handle
                                    auto native_cl = reinterpret_cast<ze_command_list_handle_t>(cl);
                                    sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::queue> in(
                                        native_cl, dev, sycl::ext::oneapi::level_zero::ownership::keep,
                                        sycl::property_list{sycl::property::queue::in_order{}});
                                    copy_q_ = new sycl::queue(
                                        sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(in, ctx));
                                    owns_copy_q_ = true;
                                    info_.using_copy_engine = true;
                                }
                            }
                            // B. Optional direct immediate L0 copy list (bypasses UR wrapper overhead on Windows WDDM).
                            if (direct_copy_enabled) {
                                Hy4ZeQueueDesc qd{};
                                qd.stype = kZeStypeQueueDesc;
                                qd.ordinal = static_cast<uint32_t>(ord);
                                qd.index = 0;
                                qd.flags = kZeQueueFlagInOrder;
                                direct_async_sync_ = (zf.commandListHostSynchronize != nullptr);
                                qd.mode = direct_async_sync_ ? kZeQueueModeAsync : kZeQueueModeSync;
                                qd.priority = kZeQueuePrioNormal;
                                hy4_ze_cmdlist_t dcl = nullptr;
                                if (zf.commandListCreateImmediate(zctx, zdev, &qd, &dcl) == kZeSuccess && dcl != nullptr) {
                                    direct_cl_ = dcl;
                                    info_.using_direct_l0 = true;
                                }
                            }
                        }
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[hy4-l0v2] %s copy engine probe fallback: %s\n", tag ? tag : "sycl", e.what());
            }
        }
    }

    // Fallback: dedicated secondary in-order SYCL queue (still permits async submission overlap).
    if (!copy_q_) {
        copy_q_ = new sycl::queue(ctx, dev, sycl::property_list{sycl::property::queue::in_order{}});
        owns_copy_q_ = true;
    }
    info_.initialized = true;
    return true;
}

void L0CopyEngine::shutdown() {
    if (direct_cl_) {
        const ZeDynApi& zf = ze_api();
        if (zf.loaded && zf.commandListHostSynchronize && direct_async_sync_) {
            zf.commandListHostSynchronize(reinterpret_cast<hy4_ze_cmdlist_t>(direct_cl_), UINT64_MAX);
        }
        if (zf.loaded && zf.commandListDestroy) {
            zf.commandListDestroy(reinterpret_cast<hy4_ze_cmdlist_t>(direct_cl_));
        }
        direct_cl_ = nullptr;
        direct_async_sync_ = false;
    }
    if (copy_q_) {
        try { copy_q_->wait(); } catch (...) {}
        if (owns_copy_q_) delete copy_q_;
        copy_q_ = nullptr;
        owns_copy_q_ = false;
    }
    info_ = {};
}

sycl::event L0CopyEngine::memcpy_h2d_async(void* dst_dev, const void* src_host, size_t bytes) {
    return copy_q_->memcpy(dst_dev, src_host, bytes);
}

sycl::event L0CopyEngine::memcpy_d2h_async(void* dst_host, const void* src_dev, size_t bytes) {
    return copy_q_->memcpy(dst_host, src_dev, bytes);
}

bool L0CopyEngine::direct_memcpy(void* dst, const void* src, size_t bytes) {
    if (direct_cl_) {
        const ZeDynApi& zf = ze_api();
        return zf.commandListAppendMemoryCopy(
            reinterpret_cast<hy4_ze_cmdlist_t>(direct_cl_), dst, src, bytes, nullptr, 0, nullptr) == kZeSuccess;
    }
    if (copy_q_) {
        copy_q_->memcpy(dst, src, bytes);
        return true;
    }
    return false;
}

bool L0CopyEngine::direct_sync() {
    if (direct_cl_) {
        if (!direct_async_sync_) return true;
        const ZeDynApi& zf = ze_api();
        return zf.commandListHostSynchronize(
            reinterpret_cast<hy4_ze_cmdlist_t>(direct_cl_), UINT64_MAX) == kZeSuccess;
    }
    if (copy_q_) {
        copy_q_->wait();
        return true;
    }
    return false;
}

void L0CopyEngine::submit_compute_wait(sycl::queue& compute_q, const sycl::event& ev) {
    compute_q.ext_oneapi_submit_barrier({ev});
}

void L0CopyEngine::submit_compute_wait(sycl::queue& compute_q, const std::vector<sycl::event>& evs) {
    if (!evs.empty()) compute_q.ext_oneapi_submit_barrier(evs);
}

// -----------------------------------------------------------------------------
// 2. ExpertStreamRing Implementation (Up to 512 Slots, Circular Async DMA <-> Compute)
// -----------------------------------------------------------------------------
ExpertStreamRing::~ExpertStreamRing() { release(); }

bool ExpertStreamRing::init(sycl::queue& compute_q, L0CopyEngine& engine,
                            int desired_slots, size_t slot_bytes, size_t max_vram_bytes,
                            bool alloc_pinned_host) {
    release();
    if (desired_slots <= 0 || slot_bytes == 0 || !engine.active()) return false;
    compute_q_ = &compute_q;
    engine_ = &engine;
    slot_stride_ = (slot_bytes + 63u) & ~size_t(63u);

    int n = std::min(desired_slots, kMaxSlots);
    if (max_vram_bytes > 0) {
        const size_t fit = max_vram_bytes / slot_stride_;
        if (fit == 0) return false;
        n = std::min<int>(n, static_cast<int>(fit));
    }
    if (n <= 0) return false;

    const size_t total_b = static_cast<size_t>(n) * slot_stride_;
    dev_arena_ = sycl::malloc_device<uint8_t>(total_b, compute_q);
    if (!dev_arena_) return false;

    if (alloc_pinned_host) {
        host_arena_ = sycl::malloc_host<uint8_t>(total_b, compute_q);
        // If pinned host alloc fails (e.g., tight host RAM / memlock), keep device ring usable with direct caller pinned ptrs.
    }

    num_slots_ = n;
    cursor_ = 0;
    stats_ = {};
    slots_.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        slots_[i].dev_ptr = dev_arena_ + static_cast<size_t>(i) * slot_stride_;
        slots_[i].host_ptr = host_arena_ ? (host_arena_ + static_cast<size_t>(i) * slot_stride_) : nullptr;
        slots_[i].h2d_pending = false;
        slots_[i].compute_pending = false;
        slots_[i].layer_id = -1;
        slots_[i].expert_id = -1;
    }
    return true;
}

void ExpertStreamRing::release() {
    drain();
    if (compute_q_) {
        if (dev_arena_) { sycl::free(dev_arena_, *compute_q_); dev_arena_ = nullptr; }
        if (host_arena_) { sycl::free(host_arena_, *compute_q_); host_arena_ = nullptr; }
    }
    slots_.clear();
    num_slots_ = 0;
    slot_stride_ = 0;
    cursor_ = 0;
    compute_q_ = nullptr;
    engine_ = nullptr;
}

int ExpertStreamRing::acquire_next_slot() {
    const int idx = cursor_;
    cursor_ = (cursor_ + 1) % num_slots_;
    if (cursor_ == 0) ++stats_.ring_wraps;

    StreamRingSlot& s = slots_[idx];
    if (s.compute_pending) {
        s.ev_compute.wait();
        s.compute_pending = false;
        ++stats_.host_stalls;
    }
    if (s.h2d_pending) {
        s.ev_h2d.wait();
        s.h2d_pending = false;
    }
    return idx;
}

sycl::event ExpertStreamRing::submit_h2d(int idx, const void* src_host, size_t bytes, int layer_id, int expert_id) {
    StreamRingSlot& s = slots_[idx];
    const void* src = src_host ? src_host : s.host_ptr;
    s.layer_id = layer_id;
    s.expert_id = expert_id;
    s.ev_h2d = engine_->memcpy_h2d_async(s.dev_ptr, src, bytes);
    s.h2d_pending = true;
    ++stats_.slots_submitted;
    stats_.bytes_transferred += bytes;
    return s.ev_h2d;
}

void ExpertStreamRing::barrier_compute_for_wave(sycl::queue& compute_q, const int* slot_indices, int count) {
    if (count <= 0) return;
    // Because copy_q is in-order, waiting on the LAST pending H2D event in the wave guarantees all earlier H2Ds completed!
    sycl::event last_ev{};
    bool has_ev = false;
    for (int i = 0; i < count; ++i) {
        const int idx = slot_indices[i];
        if (idx >= 0 && idx < num_slots_ && slots_[idx].h2d_pending) {
            last_ev = slots_[idx].ev_h2d;
            has_ev = true;
        }
    }
    if (has_ev) L0CopyEngine::submit_compute_wait(compute_q, last_ev);
}

void ExpertStreamRing::mark_wave_consumed(const int* slot_indices, int count, const sycl::event& ev_compute) {
    for (int i = 0; i < count; ++i) {
        const int idx = slot_indices[i];
        if (idx >= 0 && idx < num_slots_) {
            slots_[idx].ev_compute = ev_compute;
            slots_[idx].compute_pending = true;
            slots_[idx].h2d_pending = false;
        }
    }
}

void ExpertStreamRing::drain() {
    for (auto& s : slots_) {
        if (s.h2d_pending) {
            try { s.ev_h2d.wait(); } catch (...) {}
            s.h2d_pending = false;
        }
        if (s.compute_pending) {
            try { s.ev_compute.wait(); } catch (...) {}
            s.compute_pending = false;
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Layer-Major 32K-128K Superchunk Scheduler
// -----------------------------------------------------------------------------
SuperchunkPlan plan_layer_major_superchunk(int total_tokens,
                                           int subchunk_tc,
                                           size_t avail_host_ram_bytes,
                                           size_t safety_floor_bytes,
                                           int max_superchunk_tokens) {
    SuperchunkPlan p{};
    p.total_tokens = std::max(1, total_tokens);
    p.subchunk_tc = std::max(256, subchunk_tc);

    // Bytes per token for Layer-Major state:
    //   x_fp16: 4 * 3072 * 2 = 24,576 B/tok (768 MiB @ 32K, 3.0 GiB @ 128K)
    //   z_q8 + z_dx: 1536 + 48 * 4 = 1,728 B/tok (~54 MiB @ 32K)
    //   moe_idx + moe_w: 16 * 8 = 128 B/tok (~4 MiB @ 32K)
    constexpr size_t kXPerTok = static_cast<size_t>(NHC) * HID * sizeof(uint16_t);
    constexpr size_t kZPerTok = 1536u + (1536u / 32u) * sizeof(float);
    constexpr size_t kRPerTok = 16u * (sizeof(int32_t) + sizeof(float));
    constexpr size_t kTotalPerTok = kXPerTok + kZPerTok + kRPerTok;  // 26,432 B/tok

    const size_t usable_ram = (avail_host_ram_bytes > safety_floor_bytes)
                                  ? (avail_host_ram_bytes - safety_floor_bytes)
                                  : 0;
    // Budget up to 50% of usable host RAM (after safety_floor_bytes is reserved for OS) so 31.5 GB B70 hosts
    // reliably engage S=8 (32,768 tok, ~1.92 GiB FP32) without starving OS headroom or Tier-3 RAM experts.
    const size_t sc_ram_budget = usable_ram / 2u;

    const int max_subchunks_by_ram =
        (sc_ram_budget >= static_cast<size_t>(p.subchunk_tc) * kTotalPerTok)
            ? static_cast<int>(sc_ram_budget / (static_cast<size_t>(p.subchunk_tc) * kTotalPerTok))
            : 1;
    const int max_subchunks_by_cap = std::max(1, max_superchunk_tokens / p.subchunk_tc);
    const int needed_subchunks = (p.total_tokens + p.subchunk_tc - 1) / p.subchunk_tc;

    int S = std::min({needed_subchunks, max_subchunks_by_ram, max_subchunks_by_cap});
    if (S < 1) S = 1;
    // Snap S down to clean power-of-two when multiple superchunks are needed (1, 2, 4, 8, 16, 32).
    if (S < needed_subchunks) {
        int pow2 = 1;
        while (pow2 * 2 <= S) pow2 *= 2;
        S = pow2;
    }

    p.subchunks_per_super = S;
    p.superchunk_tokens = std::min(p.total_tokens, S * p.subchunk_tc);
    p.num_superchunks = (p.total_tokens + p.superchunk_tokens - 1) / p.superchunk_tokens;
    p.fp16_x_bytes = static_cast<size_t>(p.superchunk_tokens) * kXPerTok;
    p.q8_z_bytes = static_cast<size_t>(p.superchunk_tokens) * kZPerTok;
    p.route_bytes = static_cast<size_t>(p.superchunk_tokens) * kRPerTok;
    p.total_host_bytes = p.fp16_x_bytes + p.q8_z_bytes + p.route_bytes;

    const int naive_sweeps = needed_subchunks;
    p.io_reduction_factor = static_cast<double>(naive_sweeps) / static_cast<double>(std::max(1, p.num_superchunks));
    return p;
}

void build_superchunk_csr(const int32_t* moe_idx, const float* moe_w,
                          int n_tokens, int topk, int n_experts,
                          SuperchunkLayerCsr& out) {
    out.n_tokens = n_tokens;
    out.topk = topk;
    out.n_experts = n_experts;
    out.total_pairs = n_tokens * topk;
    out.offsets.assign(static_cast<size_t>(n_experts) + 1u, 0);
    out.ptok.resize(static_cast<size_t>(out.total_pairs));
    out.pw.resize(static_cast<size_t>(out.total_pairs));
    out.active_experts.clear();

    for (int i = 0; i < out.total_pairs; ++i) {
        const int e = moe_idx[i];
        if (e >= 0 && e < n_experts) ++out.offsets[e + 1];
    }
    for (int e = 0; e < n_experts; ++e) {
        if (out.offsets[e + 1] > 0) out.active_experts.push_back(e);
        out.offsets[e + 1] += out.offsets[e];
    }
    std::vector<int32_t> cur(out.offsets.begin(), out.offsets.begin() + n_experts);
    for (int t = 0; t < n_tokens; ++t) {
        const int base = t * topk;
        for (int k = 0; k < topk; ++k) {
            const int e = moe_idx[base + k];
            if (e >= 0 && e < n_experts) {
                const int p = cur[e]++;
                out.ptok[p] = t;
                out.pw[p] = moe_w[base + k];
            }
        }
    }
    out.mean_ntok_per_active = out.active_experts.empty()
                                   ? 0.0
                                   : static_cast<double>(out.offsets[n_experts]) /
                                         static_cast<double>(out.active_experts.size());
}

bool SuperchunkHostStore::allocate(int superchunk_tokens, int hc_dim, int moe_dim, int topk) {
    try {
        x_fp16.resize(static_cast<size_t>(superchunk_tokens) * hc_dim);
        z_q8.resize(static_cast<size_t>(superchunk_tokens) * moe_dim);
        z_dx.resize(static_cast<size_t>(superchunk_tokens) * (moe_dim / 32));
        moe_idx.resize(static_cast<size_t>(superchunk_tokens) * topk);
        moe_w.resize(static_cast<size_t>(superchunk_tokens) * topk);
        return true;
    } catch (...) {
        release();
        return false;
    }
}

void SuperchunkHostStore::release() {
    x_fp16.clear(); x_fp16.shrink_to_fit();
    z_q8.clear(); z_q8.shrink_to_fit();
    z_dx.clear(); z_dx.shrink_to_fit();
    moe_idx.clear(); moe_idx.shrink_to_fit();
    moe_w.clear(); moe_w.shrink_to_fit();
}

size_t SuperchunkHostStore::allocated_bytes() const {
    return x_fp16.size() * sizeof(uint16_t) +
           z_q8.size() * sizeof(int8_t) +
           z_dx.size() * sizeof(float) +
           moe_idx.size() * sizeof(int32_t) +
           moe_w.size() * sizeof(float);
}

// -----------------------------------------------------------------------------
// 4. WDDM-Safe GPU-Side Resident Routing & Worklist Kernels
//    (100% non-blocking, zero persistent spin-waits, GRF128 / 0 B spills, command_graph safe!)
// -----------------------------------------------------------------------------
void gpu_route_topk_hy4(sycl::queue& q,
                        const float* d_logits,
                        const float* d_bias,
                        int32_t* d_idx,
                        float* d_w,
                        int M, int E, int topk, float route_scale,
                        const ExpertPtrTriple* d_exp_tbl,
                        float route_prior_lambda) {
    if (M <= 0 || E <= 0 || topk <= 0 || topk > 32) return;
    g_gpu_router_calls.fetch_add(1, std::memory_order_relaxed);
    const bool use_prior = (route_prior_lambda > 0.0f && d_exp_tbl != nullptr);
    // 1 WG of 32 lanes (1 SG32) per token: exact sigmoid + bias + optional VRAM prior + deterministic top-k lowest-index tie-break.
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_prob(static_cast<size_t>(E), h);
        sycl::local_accessor<float, 1> s_key(static_cast<size_t>(E), h);
        h.parallel_for<KHy4L0v2RouteTopk>(
            sycl::nd_range<1>(static_cast<size_t>(M) * 32u, 32u),
            [=](sycl::nd_item<1> it) REQD_SG32 {
                const int t = static_cast<int>(it.get_group(0));
                const int lane = static_cast<int>(it.get_local_id(0));
                auto sg = it.get_sub_group();
                const float* row = d_logits + static_cast<size_t>(t) * E;
                for (int e = lane; e < E; e += 32) {
                    const float p = 1.0f / (1.0f + sycl::exp(-row[e]));
                    s_prob[e] = p;
                    float key = d_bias ? (p + d_bias[e]) : p;
                    if (use_prior && sycl::isfinite(key) && ((d_exp_tbl[e].flags & 1u) != 0u)) {
                        key += route_prior_lambda;
                    }
                    s_key[e] = key;
                }
                sycl::group_barrier(sg);

                int32_t* idx_out = d_idx + static_cast<size_t>(t) * topk;
                float* w_out = d_w + static_cast<size_t>(t) * topk;
                float wsum = 0.0f;

                for (int k = 0; k < topk; ++k) {
                    float best_v = -3.4e38f;
                    int best_e = E;
                    for (int e = lane; e < E; e += 32) {
                        const float v = s_key[e];
                        if (v > best_v || (v == best_v && e < best_e)) {
                            best_v = v;
                            best_e = e;
                        }
                    }
                    // Warp-wide deterministic max with lowest-index tie-break.
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        const float ov = sycl::permute_group_by_xor(sg, best_v, static_cast<unsigned>(off));
                        const int oe = sycl::permute_group_by_xor(sg, best_e, static_cast<unsigned>(off));
                        if (ov > best_v || (ov == best_v && oe < best_e)) {
                            best_v = ov;
                            best_e = oe;
                        }
                    }
                    if (lane == 0) {
                        const float pk = s_prob[best_e];
                        w_out[k] = pk;
                        wsum += pk;
                        idx_out[k] = best_e;
                        s_key[best_e] = -3.4e38f;
                    }
                    sycl::group_barrier(sg);
                }
                if (lane == 0) {
                    const float inv = route_scale / (wsum + 1e-20f);
                    for (int k = 0; k < topk; ++k) {
                        w_out[k] *= inv;
                    }
                }
            });
    });
}

void gpu_prep_resident_jobs(sycl::queue& q,
                            const int32_t* d_idx,
                            const float* d_w,
                            const ExpertPtrTriple* d_exp_tbl,
                            MoeJobV2* d_jobs_out,
                            int32_t* d_njobs_out,
                            int M, int E, int topk) {
    if (M <= 0 || M > kMaxTokV2 || E <= 0 || E > 512 || topk <= 0) return;
    g_gpu_prep_jobs_calls.fetch_add(1, std::memory_order_relaxed);
    // Single non-blocking WG of 256 threads: deduplicates up to M*topk (<=128) routed pairs across E<=512 experts
    // in deterministic ascending expert order with ZERO host synchronization and ZERO cross-WG barriers!
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> s_mask(512, h);          // bit m set if token m hits expert e
        sycl::local_accessor<float, 1> s_wt(512 * kMaxTokV2, h);  // 16 KiB router weights [e][m]
        sycl::local_accessor<int32_t, 1> s_job_idx(512, h);       // exclusive scan of active GPU experts
        sycl::local_accessor<int32_t, 1> s_totals(2, h);          // [0] = njobs, [1] = misses
        h.parallel_for<KHy4L0v2PrepResidentJobs>(
            sycl::nd_range<1>(256u, 256u),
            [=](sycl::nd_item<1> it) REQD_SG32 {
                const int tid = static_cast<int>(it.get_local_id(0));
                for (int e = tid; e < 512; e += 256) {
                    s_mask[e] = 0u;
                    s_job_idx[e] = 0;
                }
                if (tid < 2) s_totals[tid] = 0;
                sycl::group_barrier(it.get_group());

                // Mark routed (token, expert) pairs. Each token routes distinct experts, so no race within a (e, m) cell.
                const int ntot = M * topk;
                if (tid == 0) {
                    int misses = 0;
                    for (int p = 0; p < ntot; ++p) {
                        const int m = p / topk;
                        const int e = d_idx[p];
                        if (e >= 0 && e < E) {
                            const uint32_t flags = d_exp_tbl[e].flags;
                            if ((flags & 1u) != 0u && d_exp_tbl[e].gate != nullptr) {
                                s_mask[e] |= static_cast<uint8_t>(1u << m);
                                s_wt[e * kMaxTokV2 + m] = d_w[p];
                            } else {
                                ++misses;
                            }
                        }
                    }
                    int nj = 0;
                    for (int e = 0; e < E; ++e) {
                        if (s_mask[e] != 0u) s_job_idx[e] = nj++;
                        else s_job_idx[e] = -1;
                    }
                    s_totals[0] = nj;
                    s_totals[1] = misses;
                }
                sycl::group_barrier(it.get_group());

                // Emit compact MoeJobV2 records in parallel across all 256 threads!
                for (int e = tid; e < E; e += 256) {
                    const int ji = s_job_idx[e];
                    if (ji < 0) continue;
                    const uint8_t mask = s_mask[e];
                    const ExpertPtrTriple tr = d_exp_tbl[e];
                    MoeJobV2 job{};
                    job.gate = tr.gate;
                    job.up = tr.up;
                    job.down = tr.down;
                    job.expert_id = e;
                    int cnt = 0;
                    for (int m = 0; m < M; ++m) {
                        if ((mask >> m) & 1u) {
                            job.tok[cnt] = m;
                            job.p[cnt] = s_wt[e * kMaxTokV2 + m];
                            ++cnt;
                        }
                    }
                    job.ntok = cnt;
                    d_jobs_out[ji] = job;
                }
                if (tid == 0) {
                    d_njobs_out[0] = s_totals[0];
                    d_njobs_out[1] = s_totals[1];
                }
            });
    });
}

void gpu_build_prefill_csr(sycl::queue& q,
                           const int32_t* d_idx,
                           const float* d_w,
                           int32_t* d_offsets,
                           int32_t* d_cursor,
                           int32_t* d_ptok,
                           float* d_pw,
                           int T, int E, int topk) {
    if (T <= 0 || E <= 0 || topk <= 0) return;
    g_gpu_csr_calls.fetch_add(1, std::memory_order_relaxed);
    const int P = T * topk;
    q.memset(d_offsets, 0, static_cast<size_t>(E + 1) * sizeof(int32_t));

    // Pass 1: Parallel histogram over P routed pairs.
    const size_t nwg = static_cast<size_t>((P + 255) / 256);
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4L0v2CsrHist>(
            sycl::nd_range<1>(nwg * 256u, 256u),
            [=](sycl::nd_item<1> it) REQD_SG32 {
                const int i = static_cast<int>(it.get_global_id(0));
                if (i >= P) return;
                const int e = d_idx[i];
                if (e >= 0 && e < E) {
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> cnt(d_offsets[e + 1]);
                    cnt.fetch_add(1);
                }
            });
    });

    // Pass 2: Single-WG exclusive prefix sum for E <= 1024 experts.
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4L0v2CsrScan>(
            sycl::nd_range<1>(32u, 32u),
            [=](sycl::nd_item<1> it) REQD_SG32 {
                if (it.get_local_id(0) != 0) return;
                int32_t acc = 0;
                d_offsets[0] = 0;
                for (int e = 0; e < E; ++e) {
                    const int32_t c = d_offsets[e + 1];
                    d_cursor[e] = acc;
                    acc += c;
                    d_offsets[e + 1] = acc;
                }
            });
    });

    // Pass 3: Parallel scatter of (tok, weight) into expert-major CSR.
    q.submit([&](sycl::handler& h) {
        h.parallel_for<KHy4L0v2CsrScatter>(
            sycl::nd_range<1>(nwg * 256u, 256u),
            [=](sycl::nd_item<1> it) REQD_SG32 {
                const int i = static_cast<int>(it.get_global_id(0));
                if (i >= P) return;
                const int e = d_idx[i];
                if (e >= 0 && e < E) {
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::device,
                                     sycl::access::address_space::global_space> pos(d_cursor[e]);
                    const int32_t dst = pos.fetch_add(1);
                    d_ptok[dst] = i / topk;
                    d_pw[dst] = d_w[i];
                }
            });
    });
}

L0v2DispatchStats get_l0v2_stats() {
    L0v2DispatchStats s;
    s.gpu_router_calls = g_gpu_router_calls.load(std::memory_order_relaxed);
    s.gpu_prep_jobs_calls = g_gpu_prep_jobs_calls.load(std::memory_order_relaxed);
    s.gpu_csr_calls = g_gpu_csr_calls.load(std::memory_order_relaxed);
    return s;
}

void reset_l0v2_stats() {
    g_gpu_router_calls.store(0, std::memory_order_relaxed);
    g_gpu_prep_jobs_calls.store(0, std::memory_order_relaxed);
    g_gpu_csr_calls.store(0, std::memory_order_relaxed);
}

}  // namespace l0v2
}  // namespace hy4s
