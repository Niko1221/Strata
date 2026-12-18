// sycl/src/core/vmm.cpp - Level Zero Core Virtual Memory Management for Intel Arc & Battlemage GPUs.
//
// Implements strata/core/vmm.hpp (`vmm_available`, `vmm_granularity`, `vmm_chunk_new`, `vmm_chunk_free`, `VmmRange`)
// through Level Zero's core virtual memory APIs (`zeVirtualMemReserve`, `zePhysicalMemCreate`, `zeVirtualMemMap`,
// `zeVirtualMemUnmap`, `zeVirtualMemSetAccessAttribute`), resolved dynamically via strata/ze_abi.hpp.
//
// Probed once at startup with a real 2 MiB reserve + physical chunk + map + unmap cycle:
//   - On Battlemage (`xe` / WDDM 3.1+) and supported Alchemist drivers: activates elastic KV & expert pool growth
//     in 2 MiB physical chunks without pointer relocation or graph invalidation.
//   - On legacy drivers (e.g. older `i915` builds returning `ZE_RESULT_ERROR_UNSUPPORTED_FEATURE`): cleanly reports
//     `vmm_available() == false` so the engine uses its standard static/paged KV path.
//   - `STRATA_SYCL_VMM=0` disables Level Zero VMM explicitly.
#include "strata/core/vmm.hpp"
#include "strata/ze_abi.hpp"

#include <dpct/dpct.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::core {

// The shared range template (vmm.hpp) scopes its calls with HIP's owning-device guard. On SYCL the guard has no device
// work: ok_ stays true, so the Level Zero path below is unchanged.
VmmDeviceGuard::VmmDeviceGuard(int device) : device_(device) {}
VmmDeviceGuard::~VmmDeviceGuard() = default;
bool VmmDeviceGuard::enter() { return ok_; }
bool VmmDeviceGuard::finish(bool result) { return result && ok_; }

namespace {

struct L0VmmState {
    bool ok = false;
    uint64_t gran = 0;
    ze_context_handle_t ctx = nullptr;
    ze_device_handle_t dev = nullptr;
};

const L0VmmState& state() {
    static L0VmmState& st = *new L0VmmState();
    static std::once_flag once;
    std::call_once(once, [] {
        const char* env = std::getenv("STRATA_SYCL_VMM");
        if (env != nullptr && env[0] == '0') return;
        const auto& z = strata::ze::api();
        if (!z.virtualMemQueryPageSize || !z.virtualMemReserve || !z.virtualMemFree ||
            !z.physicalMemCreate || !z.physicalMemDestroy || !z.virtualMemMap || !z.virtualMemUnmap) {
            return;
        }
        try {
            sycl::device sdev = dpct::get_current_device();
            if (sdev.get_backend() != sycl::backend::ext_oneapi_level_zero) return;
            sycl::context sctx = dpct::get_default_context();
            ze_context_handle_t zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sctx);
            ze_device_handle_t zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(sdev);
            if (!zctx || !zdev) return;

            constexpr size_t kWantGran = 2ull << 20;  // 2 MiB target chunk
            size_t page_sz = 0;
            if (z.virtualMemQueryPageSize(zctx, zdev, kWantGran, &page_sz) != ZE_RESULT_SUCCESS || page_sz == 0)
                return;
            const size_t gran = std::max<size_t>(page_sz, ((kWantGran + page_sz - 1) / page_sz) * page_sz);

            // Live probe: some drivers advertise the symbols in ze_loader but return UNSUPPORTED_FEATURE on create/map.
            void* probe_va = nullptr;
            if (z.virtualMemReserve(zctx, nullptr, gran, &probe_va) != ZE_RESULT_SUCCESS || probe_va == nullptr)
                return;
            ze_physical_mem_desc_t pdesc{};
            pdesc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
            pdesc.pNext = nullptr;
            pdesc.flags = 0;
            pdesc.size = gran;
            ze_physical_mem_handle_t ph = nullptr;
            if (z.physicalMemCreate(zctx, zdev, &pdesc, &ph) != ZE_RESULT_SUCCESS || ph == nullptr) {
                z.virtualMemFree(zctx, probe_va, gran);
                return;
            }
            const ze_result_t mr = z.virtualMemMap(
                zctx, probe_va, gran, ph, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
            if (mr == ZE_RESULT_SUCCESS) {
                z.virtualMemUnmap(zctx, probe_va, gran);
            }
            z.physicalMemDestroy(zctx, ph);
            z.virtualMemFree(zctx, probe_va, gran);
            if (mr != ZE_RESULT_SUCCESS) return;

            st.ctx = zctx;
            st.dev = zdev;
            st.gran = static_cast<uint64_t>(gran);
            st.ok = true;
            std::fprintf(stderr, "strata: Level Zero VMM active (chunk %.2f MiB; STRATA_SYCL_VMM=0 turns it off)\n",
                         static_cast<double>(st.gran) / (1024.0 * 1024.0));
        } catch (...) {
        }
    });
    return st;
}

}  // namespace

bool vmm_available() { return state().ok; }
uint64_t vmm_granularity() { return state().ok ? state().gran : 0; }

VmmChunk vmm_chunk_new() {
    const L0VmmState& st = state();
    if (!st.ok) return 0;
    const auto& z = strata::ze::api();
    ze_physical_mem_desc_t pdesc{};
    pdesc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
    pdesc.pNext = nullptr;
    pdesc.flags = 0;
    pdesc.size = static_cast<size_t>(st.gran);
    ze_physical_mem_handle_t ph = nullptr;
    if (z.physicalMemCreate(st.ctx, st.dev, &pdesc, &ph) != ZE_RESULT_SUCCESS || ph == nullptr) return 0;
    return static_cast<VmmChunk>(reinterpret_cast<uintptr_t>(ph));
}

void vmm_chunk_free(VmmChunk h) {
    if (h == 0) return;
    const L0VmmState& st = state();
    if (!st.ok) return;
    strata::ze::api().physicalMemDestroy(st.ctx, reinterpret_cast<ze_physical_mem_handle_t>(static_cast<uintptr_t>(h)));
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const L0VmmState& st = state();
    if (!st.ok || bytes == 0) return false;
    const uint64_t n = (bytes + st.gran - 1) / st.gran;
    void* va = nullptr;
    if (strata::ze::api().virtualMemReserve(st.ctx, nullptr, static_cast<size_t>(n * st.gran), &va) != ZE_RESULT_SUCCESS ||
        va == nullptr) {
        return false;
    }
    base_ = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(va));
    h_.assign(static_cast<size_t>(n), 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const L0VmmState& st = state();
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    if (st.ok) {
        strata::ze::api().virtualMemFree(
            st.ctx,
            reinterpret_cast<const void*>(static_cast<uintptr_t>(base_)),
            static_cast<size_t>(static_cast<uint64_t>(h_.size()) * st.gran));
    }
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += (h != 0);
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const L0VmmState& st = state();
    if (!st.ok || i < 0 || i >= chunks() || h == 0) return false;
    const void* addr = reinterpret_cast<const void*>(static_cast<uintptr_t>(base_ + static_cast<uint64_t>(i) * st.gran));
    const ze_result_t r = strata::ze::api().virtualMemMap(
        st.ctx,
        addr,
        static_cast<size_t>(st.gran),
        reinterpret_cast<ze_physical_mem_handle_t>(static_cast<uintptr_t>(h)),
        0,
        ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE);
    if (r != ZE_RESULT_SUCCESS) return false;
    h_[static_cast<size_t>(i)] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const L0VmmState& st = state();
    if (!st.ok) return false;
    const auto& z = strata::ze::api();
    if (!z.virtualMemSetAccessAttribute) return true;  // virtualMemMap already granted READWRITE
    const void* addr = reinterpret_cast<const void*>(static_cast<uintptr_t>(base_ + static_cast<uint64_t>(lo) * st.gran));
    const size_t sz = static_cast<size_t>(static_cast<uint64_t>(hi - lo) * st.gran);
    return z.virtualMemSetAccessAttribute(st.ctx, addr, sz, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE) == ZE_RESULT_SUCCESS;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const L0VmmState& st = state();
    const VmmChunk h = h_[static_cast<size_t>(i)];
    const void* addr = reinterpret_cast<const void*>(static_cast<uintptr_t>(base_ + static_cast<uint64_t>(i) * st.gran));
    if (!st.ok || strata::ze::api().virtualMemUnmap(st.ctx, addr, static_cast<size_t>(st.gran)) != ZE_RESULT_SUCCESS)
        return 0;
    h_[static_cast<size_t>(i)] = 0;
    return h;
}

}  // namespace strata::core
