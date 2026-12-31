// ncx_elastic_hip.hpp - elastic KV buffers on the HIP virtual memory management API (hipMemAddressReserve / hipMemCreate / hipMemMap).
// The address range of each KV buffer is reserved for the full context up front (pointers stay valid, kernels see one flat array);
// physical memory is mapped in 2 MiB chunks only as the context grows and unmapped when the context is reset. Nothing is paged out:
// the chunks are device allocations, so Windows (WDDM) / Linux (KFD) never has to evict anything for the KV cache.
// HIP only (STRATA_USE_HIP); the CUDA build keeps its plain cudaMalloc buffers.
#pragma once
#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(__linux__)
#include <sys/resource.h>
#endif

namespace ncx {

static inline bool is_recoverable_vmm_err(hipError_t e) {
    return e == hipErrorOutOfMemory || e == hipErrorMemoryAllocation ||
           e == hipErrorNotSupported || e == hipErrorInvalidValue;
}

static inline void clear_recoverable_vmm_err(hipError_t e) {
    if (is_recoverable_vmm_err(e) && hipPeekAtLastError() == e) {
        (void)hipGetLastError();
    }
}

#if defined(__HIPCC__)
static __global__ void k_elastic_selftest_fill(uint32_t* p, uint32_t n, uint32_t tag) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = tag ^ (i * 2654435761u);
}
#endif

class ElasticBuf {
public:
    // chunk size = one hipMemCreate / hipMemMap unit. NCX_EKV_CHUNK overrides (bytes, a multiple of the 64 KiB granularity).
    static size_t chunk_size() {
        static const size_t v = []() -> size_t {
            const char* e = std::getenv("NCX_EKV_CHUNK");
            if (!e) return (size_t)(2u << 20);
            const long long x = std::atoll(e);
            return x > 0 ? (size_t)x : 0u;
        }();
        return v;
    }

    // On Linux every chunk from hipMemCreate keeps a file descriptor open. The usual soft limit of 1024 is reached with the expert pool
    // plus about 1.2 GiB of K/V in 2 MiB chunks, and hipMemCreate then reports "out of memory" with free VRAM. Raise the soft limit
    // (never above the hard limit, which needs no privileges).
    static void raise_fd_limit() {
#if defined(__linux__)
        constexpr rlim_t want = 65536;
        rlimit rl{};
        if (getrlimit(RLIMIT_NOFILE, &rl) != 0 || rl.rlim_cur >= want) return;
        rl.rlim_cur = rl.rlim_max < want ? rl.rlim_max : want;
        (void)setrlimit(RLIMIT_NOFILE, &rl);
#endif
    }

    // Linux amdgpu < 7.3.8 with ReBAR (#9409 / ROCm/TheRock#8744): CPU-updated compute-VM PTEs after hipMemUnmap
    // do not invalidate GPU UTCL2 until a KFD alloc (> 2 MiB SimpleHeap block cache) forces a VM TLB flush (<0.3 ms).
    static bool flush_tlb() {
#if defined(__linux__)
        for (size_t sz : {(size_t)(4u << 20), (size_t)((2u << 20) + (64u << 10))}) {
            void* p = nullptr;
            if (hipMalloc(&p, sz) == hipSuccess && p != nullptr) { (void)hipFree(p); return true; }
            (void)hipGetLastError();
        }
        static int warned = 0;
        if (warned++ < 4) std::fprintf(stderr, "[ncx] elastic KV: warning: GPU TLB flush allocation failed after remap (free VRAM < 2.1 MiB)\n");
        return false;
#else
        return true;
#endif
    }

    static bool supported(int dev) {
#if defined(__linux__)
        // #7884: Linux ROCm hipMemUnmap -> hipMemMap on RDNA2 (gfx103x, e.g., RX 6700 XT gfx1031) triggers fatal
        // AMDKFD GPU Memory Faults + hangs on reset/remap cycles even when the 2-chunk selftest passes.
        // Route Linux RDNA2 --kv-grow to #11860 elastic dynamic hipMalloc (in-place pool-tail borrow, 0 VMM churn)
        // unless explicitly forced with NCX_ELASTIC_KV=2.
        {
            const char* ek = std::getenv("NCX_ELASTIC_KV");
            const bool force_vmm = (ek != nullptr && std::atoi(ek) >= 2);
            if (!force_vmm) {
                hipDeviceProp_t prop{};
                if (hipGetDeviceProperties(&prop, dev) == hipSuccess &&
                    std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) {
                    static unsigned logged_mask = 0u;
                    if (dev >= 0 && dev < 31 && (logged_mask & (1u << dev)) == 0u) {
                        logged_mask |= (1u << dev);
                        std::fprintf(stderr,
                                     "[ncx] HIP VMM disabled by default on Linux %s "
                                     "(ROCm hipMemUnmap->hipMemMap UTCL2 fault, #7884); "
                                     "routing --kv-grow to elastic dynamic hipMalloc (#11860)\n",
                                     prop.gcnArchName);
                    }
                    return false;
                }
                (void)hipGetLastError();
            }
        }
#endif
        int v = 0;
        const hipError_t e = hipDeviceGetAttribute(&v, hipDeviceAttributeVirtualMemoryManagementSupported, dev);
        if (e != hipSuccess) {
            clear_recoverable_vmm_err(e);
            return false;
        }
        if (!v) return false;
        // Cache selftest per device so dual-GPU machines (e.g., gfx1100 dev=0 + gfx1031 dev=1) never alias state.
        static int ok_dev[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        if (dev >= 0 && dev < 16) {
            if (ok_dev[dev] < 0) ok_dev[dev] = selftest(dev) ? 1 : 0;
            return ok_dev[dev] == 1;
        }
        return selftest(dev);
    }

    // Exercise independent mappings and unmap->remap cycles (WDDM aliasing and Linux remap coherence, #9409).
    static bool selftest(int dev) {
        int prev_dev = -1;
        const bool had_prev = (hipGetDevice(&prev_dev) == hipSuccess);
        if (hipSetDevice(dev) != hipSuccess) { (void)hipGetLastError(); return false; }
        const size_t cs = chunk_size();
        ElasticBuf a, b;
        bool ok = false;
        if (cs > 0 && a.reserve(dev, cs) && b.reserve(dev, cs) && a.ensure(cs) && b.ensure(cs)) {
            constexpr uint32_t N = 1024;
            std::vector<uint32_t> pa(N), pb(N), rd(N);
            auto check_round = [&](uint32_t ta, uint32_t tb) -> bool {
                for (uint32_t i = 0; i < N; ++i) { pa[i] = ta ^ (i * 2654435761u); pb[i] = tb ^ (i * 2654435761u); }
#if defined(__HIPCC__)
                k_elastic_selftest_fill<<<(N + 255) / 256, 256>>>(reinterpret_cast<uint32_t*>(a.base()), N, ta);
                k_elastic_selftest_fill<<<(N + 255) / 256, 256>>>(reinterpret_cast<uint32_t*>(b.base()), N, tb);
                if (hipGetLastError() != hipSuccess || hipDeviceSynchronize() != hipSuccess) return false;
#else
                if (hipMemcpy(a.base(), pa.data(), N * 4, hipMemcpyHostToDevice) != hipSuccess ||
                    hipMemcpy(b.base(), pb.data(), N * 4, hipMemcpyHostToDevice) != hipSuccess) return false;
#endif
                return hipMemcpy(rd.data(), a.base(), N * 4, hipMemcpyDeviceToHost) == hipSuccess && rd == pa &&
                       hipMemcpy(rd.data(), b.base(), N * 4, hipMemcpyDeviceToHost) == hipSuccess && rd == pb;
            };
            ok = check_round(0xA5A50000u, 0x5A5A0000u);
            for (int r = 0; ok && r < 2; ++r) {
                a.trim(0);
                b.trim(0);
                bool need_flush = false;
                ok = (r == 0) ? (a.ensure(cs, &need_flush) && b.ensure(cs, &need_flush))
                              : (b.ensure(cs, &need_flush) && a.ensure(cs, &need_flush));
                if (ok && need_flush && (ok = flush_tlb())) { a.mark_flushed(); b.mark_flushed(); }
                if (ok) ok = check_round(r == 0 ? 0xC3C30000u : 0x96960000u, r == 0 ? 0x3C3C0000u : 0x69690000u);
            }
        }
        a.release();
        b.release();
        if (had_prev && prev_dev != dev) (void)hipSetDevice(prev_dev);
        (void)hipGetLastError();
        if (!ok) std::fprintf(stderr, "[ncx] elastic KV: the VMM self-test failed (chunks alias or remap failed): plain KV allocation\n");
        return ok;
    }

    bool reserve(int dev, size_t bytes) {
        dev_ = dev;
        prop_ = {};
        prop_.type = hipMemAllocationTypePinned;
        prop_.location.type = hipMemLocationTypeDevice;
        prop_.location.id = dev;
        size_t gran = 0;
        const size_t cs = chunk_size();
        if (bytes == 0 || cs == 0) return false;
        const hipError_t ge = hipMemGetAllocationGranularity(&gran, &prop_, hipMemAllocationGranularityMinimum);
        if (ge != hipSuccess) {
            clear_recoverable_vmm_err(ge);
            return false;
        }
        if (gran == 0 || cs % gran != 0) return false;
        const size_t q = bytes / cs;
        const size_t r = bytes % cs;
        if (q > (SIZE_MAX / cs) - (r ? 1u : 0u)) return false;
        const size_t n = q + (r ? 1u : 0u);
        void* p = nullptr;
        const hipError_t re = hipMemAddressReserve(&p, n * cs, ((cs & (cs - 1)) == 0) ? cs : 0, nullptr, 0);
        if (re != hipSuccess || !p) {
            if (re != hipSuccess) clear_recoverable_vmm_err(re);
            return false;
        }
        base_ = static_cast<uint8_t*>(p);
        h_.assign(n, nullptr);
        mapped_ = 0;
        unmapped_hi_ = 0;
        flush_pending_ = false;
        return true;
    }

    uint8_t* base() const { return base_; }
    size_t mapped_bytes() const { return mapped_ * chunk_size(); }
    size_t reserved_bytes() const { return h_.size() * chunk_size(); }
    void mark_flushed() { flush_pending_ = false; if (mapped_ >= unmapped_hi_) unmapped_hi_ = 0; }

    // make [0, bytes) backed by device memory; defer_flush lets callers flush once across all buffers
    bool ensure(size_t bytes, bool* defer_flush = nullptr) {
        const size_t cs = chunk_size();
        if (cs == 0) return false;
        const size_t q = bytes / cs;
        const size_t r = bytes % cs;
        if (q > (SIZE_MAX / cs) - (r ? 1u : 0u)) return false;
        const size_t need = q + (r ? 1u : 0u);
        if (need > h_.size()) return false;
        const size_t prev_mapped = mapped_;
        bool ok = true;
        while (mapped_ < need) {
            hipMemGenericAllocationHandle_t h = nullptr;
            hipError_t e = hipMemCreate(&h, cs, &prop_, 0);
            if (e != hipSuccess) { clear_recoverable_vmm_err(e); ok = false; break; }
            uint8_t* at = base_ + mapped_ * cs;
            e = hipMemMap(at, cs, 0, h, 0);
            if (e != hipSuccess) {
                if (hipMemRelease(h) == hipSuccess) clear_recoverable_vmm_err(e);
                ok = false;
                break;
            }
            hipMemAccessDesc acc = {};
            acc.location = prop_.location;
            acc.flags = hipMemAccessFlagsProtReadWrite;
            e = hipMemSetAccess(at, cs, &acc, 1);
            if (e != hipSuccess) {
                const hipError_t ue = hipMemUnmap(at, cs);
                const hipError_t re = hipMemRelease(h);
                if (ue == hipSuccess && re == hipSuccess) clear_recoverable_vmm_err(e);
                if (mapped_ + 1 > unmapped_hi_) unmapped_hi_ = mapped_ + 1;
                ok = false;
                break;
            }
            if (std::getenv("NCX_EKV_LOG")) std::fprintf(stderr, "[ekv] chunk handle %p at %p size %zu\n", (void*)h, (void*)at, cs);
            h_[mapped_++] = h;
        }
        if (mapped_ > prev_mapped && prev_mapped < unmapped_hi_) flush_pending_ = true;
        if (!ok) return false;
        const bool do_memset = (mapped_ > prev_mapped && std::getenv("NCX_EKV_MEMSET") != nullptr);
        if (flush_pending_) {
            if (defer_flush && !do_memset) {
                *defer_flush = true;
            } else {
                if (!flush_tlb()) return false;
                mark_flushed();
            }
        }
        if (do_memset) {
            if (hipMemset(base_ + prev_mapped * cs, 0, (mapped_ - prev_mapped) * cs) != hipSuccess ||
                hipDeviceSynchronize() != hipSuccess) return false;
        }
        return true;
    }

    // give back everything above `bytes` (the stream must be idle)
    void trim(size_t bytes) {
        const size_t cs = chunk_size();
        if (cs == 0) return;
        const size_t keep = (bytes / cs) + ((bytes % cs) ? 1u : 0u);
        if (mapped_ > keep && mapped_ > unmapped_hi_) unmapped_hi_ = mapped_;
        while (mapped_ > keep) {
            --mapped_;
            hipMemUnmap(base_ + mapped_ * cs, cs);
            hipMemRelease(h_[mapped_]);
            h_[mapped_] = nullptr;
        }
        if (mapped_ == 0) flush_pending_ = false;
    }

    void release() {
        trim(0);
        if (base_) hipMemAddressFree(base_, h_.size() * chunk_size());
        base_ = nullptr;
        h_.clear();
        unmapped_hi_ = 0;
        flush_pending_ = false;
    }

private:
    int dev_ = 0;
    hipMemAllocationProp prop_ = {};
    uint8_t* base_ = nullptr;
    std::vector<hipMemGenericAllocationHandle_t> h_;
    size_t mapped_ = 0;
    size_t unmapped_hi_ = 0;
    bool flush_pending_ = false;
};

}  // namespace ncx
#endif
