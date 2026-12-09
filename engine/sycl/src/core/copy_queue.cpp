// src/core/copy_queue.cpp - see include/strata/copy_queue.hpp.
#include "strata/copy_queue.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/ze_abi.hpp"

#include <dpct/dpct.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace strata {
namespace {
std::atomic<bool> g_active{false};
struct DevQ { sycl::device dev; sycl::queue* q; };
std::vector<DevQ>& dev_queues() { static std::vector<DevQ> v; return v; }
std::mutex& dev_mu() { static std::mutex m; return m; }

struct DirectL0 { sycl::device dev; ze_command_list_handle_t cl; bool async_sync; };
std::vector<DirectL0>& direct_lists() { static std::vector<DirectL0> v; return v; }
std::atomic<bool> g_direct_active{false};

ze_command_list_handle_t current_direct_cl(bool* async_sync_out = nullptr) {
    sycl::device dev = dpct::get_current_device();
    std::lock_guard<std::mutex> lk(dev_mu());
    for (const DirectL0& d : direct_lists()) {
        if (d.dev == dev) {
            if (async_sync_out) *async_sync_out = d.async_sync;
            return d.cl;
        }
    }
    return nullptr;
}
}  // namespace

bool copy_engine_active() { return g_active.load(); }
bool direct_l0_copy_active() { return g_direct_active.load(std::memory_order_acquire) && current_direct_cl() != nullptr; }

bool direct_l0_copy_init(const char* what) {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_WIN_L0_DIRECT_COPY");
#if defined(_WIN32)
        return v == nullptr || v[0] != '0';
#else
        return v != nullptr && v[0] == '1';
#endif
    }();
    if (!enabled) return false;
    std::lock_guard<std::mutex> lk(dev_mu());
    sycl::device dev = dpct::get_current_device();
    for (const DirectL0& d : direct_lists()) if (d.dev == dev) return d.cl != nullptr;
    direct_lists().push_back({dev, nullptr, false});
    const size_t slot = direct_lists().size() - 1;
    try {
        if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return false;
        const auto& zf = strata::ze::api();
        if (!zf.deviceGetCommandQueueGroupProperties || !zf.commandListCreateImmediate || !zf.commandListAppendMemoryCopy)
            return false;
        sycl::context ctx = dpct::get_default_context();
        auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx);
        auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
        uint32_t ng = 0;
        if (zf.deviceGetCommandQueueGroupProperties(zdev, &ng, nullptr) != ZE_RESULT_SUCCESS || ng == 0) return false;
        std::vector<ze_command_queue_group_properties_t> g(ng);
        for (auto& x : g) { std::memset(&x, 0, sizeof(x)); x.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES; }
        if (zf.deviceGetCommandQueueGroupProperties(zdev, &ng, g.data()) != ZE_RESULT_SUCCESS) return false;
        const char* ce = std::getenv("STRATA_COPY_ENGINE");
        const bool allow_copy_only = !(ce && ce[0] == '0');
        int ord = -1;
        if (allow_copy_only) {
            for (uint32_t i = 0; i < ng; ++i)
                if ((g[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
                    !(g[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) && g[i].numQueues > 0) { ord = (int) i; break; }
        }
        if (ord < 0) {
            for (uint32_t i = 0; i < ng; ++i)
                if ((g[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) && g[i].numQueues > 0) { ord = (int) i; break; }
        }
        if (ord < 0) return false;
        const bool async_sync = (zf.commandListHostSynchronize != nullptr);
        ze_command_queue_desc_t d;
        std::memset(&d, 0, sizeof(d));
        d.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        d.ordinal = (uint32_t) ord;
        d.index = 0;
        d.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        d.mode = async_sync ? ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS : ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
        d.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        ze_command_list_handle_t cl = nullptr;
        if (zf.commandListCreateImmediate(zctx, zdev, &d, &cl) != ZE_RESULT_SUCCESS || cl == nullptr) return false;
        direct_lists()[slot] = {dev, cl, async_sync};
        g_direct_active.store(true, std::memory_order_release);
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "strata: direct Level Zero copy: %s copies bypass UR queue::memcpy on queue group %d "
                                 "(STRATA_WIN_L0_DIRECT_COPY=0 turns it off)\n", what, ord);
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata: direct Level Zero copy not available (%s): ordinary SYCL queue\n", e.what());
        return false;
    }
}

bool direct_l0_memcpy(void* dst, const void* src, size_t bytes) {
    ze_command_list_handle_t cl = current_direct_cl();
    if (cl == nullptr) return false;
    return strata::ze::api().commandListAppendMemoryCopy(cl, dst, src, bytes, nullptr, 0, nullptr) == ZE_RESULT_SUCCESS;
}

bool direct_l0_sync() {
    bool async_sync = false;
    ze_command_list_handle_t cl = current_direct_cl(&async_sync);
    if (cl == nullptr) return false;
    if (!async_sync) return true;
    return strata::ze::api().commandListHostSynchronize(cl, UINT64_MAX) == ZE_RESULT_SUCCESS;
}

bool is_copy_engine_queue(const sycl::queue* q) {
    if (q == nullptr) return false;
    std::lock_guard<std::mutex> lk(dev_mu());
    for (const DevQ& d : dev_queues()) if (d.q == q) return true;
    return false;
}

sycl::queue* make_copy_engine_queue(const char* what) {
    static const bool off = [] { const char* v = std::getenv("STRATA_COPY_ENGINE"); return v && v[0] == '0'; }();
    if (off) return nullptr;
    std::lock_guard<std::mutex> lk(dev_mu());
    sycl::device dev = dpct::get_current_device();
    for (const DevQ& d : dev_queues()) if (d.dev == dev) return d.q;   // asked before for this card (nullptr: it has none)
    dev_queues().push_back({dev, nullptr});
    const size_t slot = dev_queues().size() - 1;
    try {
        if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return nullptr;
        // Battlemage only unless STRATA_COPY_ENGINE=1: on an Arc A750 (i915, JIT) the prompt path hung with it once the stager's
        // completion flag became a copy-engine memcpy (4K and 600-token prompts, 10+ minutes, GPU not hung), and the measured gain
        // there was 1.4% (a prompt there is compute bound).
        {
            const char* force = std::getenv("STRATA_COPY_ENGINE");
            if (!(force && force[0] == '1') && strata::intel_gpu_gen(dev) != strata::IntelGpuGen::Battlemage) return nullptr;
        }
        const char* v2 = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
        if (v2 && v2[0] == '0') return nullptr;
        const auto& zf = strata::ze::api();
        if (!zf.deviceGetCommandQueueGroupProperties || !zf.commandListCreateImmediate) return nullptr;
        sycl::context ctx = dpct::get_default_context();
        auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx);
        auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
        uint32_t ng = 0;
        if (zf.deviceGetCommandQueueGroupProperties(zdev, &ng, nullptr) != ZE_RESULT_SUCCESS || ng == 0) return nullptr;
        std::vector<ze_command_queue_group_properties_t> g(ng);
        for (auto& x : g) { std::memset(&x, 0, sizeof(x)); x.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES; }
        if (zf.deviceGetCommandQueueGroupProperties(zdev, &ng, g.data()) != ZE_RESULT_SUCCESS) return nullptr;
        int ord = -1;
        for (uint32_t i = 0; i < ng; ++i)
            if ((g[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
                !(g[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) && g[i].numQueues > 0) { ord = (int) i; break; }
        if (ord < 0) return nullptr;
        ze_command_queue_desc_t d;
        std::memset(&d, 0, sizeof(d));
        d.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        d.ordinal = (uint32_t) ord;
        d.index = 0;
        d.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        d.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        d.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        ze_command_list_handle_t cl = nullptr;
        if (zf.commandListCreateImmediate(zctx, zdev, &d, &cl) != ZE_RESULT_SUCCESS || cl == nullptr) return nullptr;
        sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::queue> in(
            cl, dev, sycl::ext::oneapi::level_zero::ownership::keep,
            sycl::property_list{sycl::property::queue::in_order{}});
        auto* q = new sycl::queue(sycl::make_queue<sycl::backend::ext_oneapi_level_zero>(in, ctx));
        dev_queues()[slot].q = q;
        g_active.store(true);
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "strata: copy engine: %s copies run on the GPU's copy engine (queue group %d), not the "
                                 "compute engine (STRATA_COPY_ENGINE=0 turns it off)\n", what, ord);
        return q;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata: copy engine queue not available (%s): ordinary queue\n", e.what());
        return nullptr;
    }
}

}  // namespace strata
