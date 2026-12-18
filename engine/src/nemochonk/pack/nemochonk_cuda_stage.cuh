#pragma once
// =============================================================================
// engine/src/nemochonk/pack/nemochonk_cuda_stage.cuh   (nvcc / hipcc only)
//
// Minimal host<->device staging for the pack's real-GPU kernel entry points.
// The pack engine keeps activations / states in host `std::vector`s, so a kernel
// entry point may receive host pointers (stage: H2D copy -> kernel -> D2H copy,
// synchronous) or device pointers (used as is). `cudaPointerGetAttributes`
// decides per pointer. All staging is on the caller's stream and ends with a
// stream synchronize so the host op contract ("output visible on return") holds.
// =============================================================================

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace strata::nemochonk::devstage {

#if defined(__HIPCC__)
using stream_t = hipStream_t;
#define NC_STAGE_API(name) hip##name
#define NC_STAGE_OK hipSuccess
#define NC_STAGE_H2D hipMemcpyHostToDevice
#define NC_STAGE_D2H hipMemcpyDeviceToHost
#define NC_STAGE_MEM_DEVICE hipMemoryTypeDevice
#define NC_STAGE_MEM_MANAGED hipMemoryTypeManaged
using ptr_attr_t = hipPointerAttribute_t;
#else
using stream_t = cudaStream_t;
#define NC_STAGE_API(name) cuda##name
#define NC_STAGE_OK cudaSuccess
#define NC_STAGE_H2D cudaMemcpyHostToDevice
#define NC_STAGE_D2H cudaMemcpyDeviceToHost
#define NC_STAGE_MEM_DEVICE cudaMemoryTypeDevice
#define NC_STAGE_MEM_MANAGED cudaMemoryTypeManaged
using ptr_attr_t = cudaPointerAttributes;
#endif

inline bool is_device_ptr(const void* p) noexcept {
    if (p == nullptr) return false;
    ptr_attr_t a{};
    if (NC_STAGE_API(PointerGetAttributes)(&a, p) != NC_STAGE_OK) {
        (void)NC_STAGE_API(GetLastError)();
        return false;
    }
    return a.type == NC_STAGE_MEM_DEVICE || a.type == NC_STAGE_MEM_MANAGED;
}

// Collects device views of host buffers for one kernel launch.
class Stager {
public:
    explicit Stager(stream_t st) noexcept : st_(st) {}
    ~Stager() { release(); }
    Stager(const Stager&) = delete;
    Stager& operator=(const Stager&) = delete;

    // Read-only input of `count` elements
    template <typename T>
    const T* in(const T* h, size_t count) {
        return static_cast<const T*>(stage(const_cast<T*>(h), count * sizeof(T), true, false));
    }
    // Output (copied back on `finish`); `copy_in` also uploads the current contents
    template <typename T>
    T* out(T* h, size_t count, bool copy_in = false) {
        return static_cast<T*>(stage(h, count * sizeof(T), copy_in, true));
    }

    bool ok() const noexcept { return ok_; }
    void fail() noexcept { ok_ = false; }

    // Checks the launch, copies outputs back and synchronizes. Returns success.
    bool finish(const char* what) {
        if (ok_ && NC_STAGE_API(GetLastError)() != NC_STAGE_OK) ok_ = false;
        if (ok_) {
            for (const Buf& b : bufs_) {
                if (b.copy_out && b.host != nullptr) {
                    if (NC_STAGE_API(MemcpyAsync)(b.host, b.dev, b.bytes, NC_STAGE_D2H, st_) != NC_STAGE_OK) ok_ = false;
                }
            }
        }
        if (NC_STAGE_API(StreamSynchronize)(st_) != NC_STAGE_OK) ok_ = false;
        if (!ok_) {
            const auto e = NC_STAGE_API(GetLastError)();
            std::fprintf(stderr, "[nemochonk-gpu] %s failed: %s\n", what, NC_STAGE_API(GetErrorString)(e));
        }
        release();
        return ok_;
    }

private:
    struct Buf {
        void*  host     = nullptr;
        void*  dev      = nullptr;
        size_t bytes    = 0;
        bool   copy_out = false;
    };

    void* stage(void* h, size_t bytes, bool copy_in, bool copy_out) {
        if (h == nullptr || bytes == 0u) return h;
        if (is_device_ptr(h)) return h;
        // Same host buffer staged twice (in/out alias): reuse its device copy
        for (Buf& b : bufs_) {
            if (b.host == h && b.bytes >= bytes) {
                b.copy_out = b.copy_out || copy_out;
                return b.dev;
            }
        }
        Buf b{};
        b.host = h;
        b.bytes = bytes;
        b.copy_out = copy_out;
        if (NC_STAGE_API(Malloc)(&b.dev, bytes) != NC_STAGE_OK) {
            ok_ = false;
            return nullptr;
        }
        if (copy_in) {
            if (NC_STAGE_API(MemcpyAsync)(b.dev, h, bytes, NC_STAGE_H2D, st_) != NC_STAGE_OK) ok_ = false;
        }
        bufs_.push_back(b);
        return b.dev;
    }

    void release() noexcept {
        for (Buf& b : bufs_) {
            if (b.dev != nullptr) (void)NC_STAGE_API(Free)(b.dev);
        }
        bufs_.clear();
    }

    stream_t         st_;
    std::vector<Buf> bufs_;
    bool             ok_ = true;
};

} // namespace strata::nemochonk::devstage

#endif // real GPU
