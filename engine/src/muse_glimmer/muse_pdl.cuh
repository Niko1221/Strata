#pragma once
// Clean-room Programmatic Dependent Launch (PDL) layer with SM86 programmatic compatibility.
//
// - SM90+ (including Blackwell SM120 / RTX 5060 Ti):
//     Uses hardware `griddepcontrol.wait` / `griddepcontrol.launch_dependents`
//     with `cudaLaunchAttributeProgrammaticStreamSerialization = 1` via `cudaLaunchKernelEx`.
// - SM86 (Ampere / RTX 3080) programmatic compatibility layer:
//     Emulates PDL semantics cleanly without `griddepcontrol` PTX instructions:
//       1) Same-stream safe mode (default on SM86, CUDA Graph safe, zero deadlock risk):
//          dispatches on the caller's stream; `muse_pdl_wait()` / `muse_pdl_trigger()`
//          execute lightweight compiler/memory fences or optional software signal hooks.
//       2) Dual-stream software PDL mode (`STRATA_MUSE_PDL_SM86=1`, non-graph):
//          uses `MusePdlSignal` (device-side release/acquire epoch + CTA completion counter
//          with `__nanosleep(64)` backoff on SM86) across primary + aux non-blocking streams
//          so a dependent kernel can overlap its prologue (weight/norm preload) with the
//          producer's epilogue, then synchronize via `ld.acquire.gpu.global.u32` and join
//          back via a lightweight `cudaEventRecord` / `cudaStreamWaitEvent`.
//
// Opt-in via STRATA_MUSE_PDL=1 (SM120 hardware PDL) and STRATA_MUSE_PDL_SM86=1 (SM86 SW compat).

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::muse_glimmer {

// Device-side software synchronization block for SM86 PDL emulation.
struct alignas(64) MusePdlSignal {
    uint32_t epoch;       // Monotonic release-ordered epoch incremented when producer signals ready.
    uint32_t completed;   // Atomic CTA completion counter for multi-CTA producers on SM86.
};

enum class MusePdlMode : int {
    kOff = 0,
    kHardwareSm90 = 1,    // SM90+/SM120 native griddepcontrol + cudaLaunchKernelEx
    kCompatSm86 = 2,      // SM86 software compatibility layer (same-stream safe or dual-stream signal)
};

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

// ---- Device primitives (unified across SM86 and SM120) -----------------------------------------

// Wait for upstream producer to release its output.
// - SM90+: hardware `griddepcontrol.wait;`.
// - SM86:  if a software `MusePdlSignal` is supplied, lane 0 of thread block spins with
//          `ld.acquire.gpu.global.u32` + `__nanosleep(64)` until `sig->epoch >= wait_epoch`,
//          followed by `__syncthreads()`; if `sig == nullptr`, zero-cost no-op.
__device__ __forceinline__ void muse_pdl_wait(const MusePdlSignal* sig = nullptr,
                                              uint32_t wait_epoch = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    (void) sig;
    (void) wait_epoch;
    asm volatile("griddepcontrol.wait;" ::: "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (sig != nullptr && wait_epoch != 0u) {
        if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
            uint32_t cur = 0u;
            for (;;) {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&sig->epoch) : "memory");
                if (cur >= wait_epoch) break;
                __nanosleep(64u);
            }
        }
        __syncthreads();
    }
#else
    (void) sig;
    (void) wait_epoch;
#endif
}

// Signal downstream dependent kernel that its inputs are ready (or prologue may proceed).
// - SM90+: hardware `griddepcontrol.launch_dependents;`.
// - SM86:  if a software `MusePdlSignal` is supplied, ensures global visibility via
//          `__threadfence()` and, on the last CTA of the grid (tracked by `sig->completed`),
//          publishes `signal_epoch` with `st.release.gpu.global.u32`.
__device__ __forceinline__ void muse_pdl_trigger(MusePdlSignal* sig = nullptr,
                                                 uint32_t signal_epoch = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    (void) sig;
    (void) signal_epoch;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (sig != nullptr && signal_epoch != 0u) {
        __syncthreads();
        if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
            __threadfence();
            const uint32_t total_ctas = gridDim.x * gridDim.y * gridDim.z;
            const uint32_t prev = atomicAdd(&sig->completed, 1u);
            if (prev + 1u == total_ctas) {
                sig->completed = 0u;
                asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&sig->epoch), "r"(signal_epoch) : "memory");
            }
        }
    }
#else
    (void) sig;
    (void) signal_epoch;
#endif
}

// ---- Host environment & compatibility context --------------------------------------------------

inline bool muse_pdl_env_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MUSE_PDL");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline bool muse_pdl_sm86_compat_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MUSE_PDL_SM86");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline MusePdlMode muse_pdl_mode_for_sm(int sm) {
    if (sm >= 90 && muse_pdl_env_enabled()) return MusePdlMode::kHardwareSm90;
    if (sm >= 80 && sm < 90 && (muse_pdl_sm86_compat_enabled() || muse_pdl_env_enabled()))
        return MusePdlMode::kCompatSm86;
    return MusePdlMode::kOff;
}

// RAII host context for SM86 dual-stream software PDL compatibility.
// Safe to construct on any SM: allocates auxiliary stream/event/signal only when
// SM86 dual-stream software PDL (`STRATA_MUSE_PDL_SM86=1`) is explicitly enabled.
class MusePdlContext {
public:
    MusePdlContext() = default;
    ~MusePdlContext() { destroy(); }
    MusePdlContext(const MusePdlContext&) = delete;
    MusePdlContext& operator=(const MusePdlContext&) = delete;

    bool init(int device, int sm) {
        destroy();
        device_ = device;
        sm_ = sm;
        mode_ = muse_pdl_mode_for_sm(sm);
        if (mode_ == MusePdlMode::kCompatSm86 && muse_pdl_sm86_compat_enabled()) {
            if (cudaSetDevice(device_) != cudaSuccess) return false;
            if (cudaMalloc(&signal_, sizeof(MusePdlSignal)) != cudaSuccess) {
                signal_ = nullptr;
                return false;
            }
            if (cudaMemset(signal_, 0, sizeof(MusePdlSignal)) != cudaSuccess) {
                destroy();
                return false;
            }
            if (cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking) != cudaSuccess) {
                destroy();
                return false;
            }
            if (cudaEventCreateWithFlags(&join_event_, cudaEventDisableTiming) != cudaSuccess) {
                destroy();
                return false;
            }
            dual_stream_ = true;
        }
        return true;
    }

    void destroy() {
        if (device_ >= 0) cudaSetDevice(device_);
        if (join_event_) { cudaEventDestroy(join_event_); join_event_ = nullptr; }
        if (aux_stream_) { cudaStreamDestroy(aux_stream_); aux_stream_ = nullptr; }
        if (signal_) { cudaFree(signal_); signal_ = nullptr; }
        dual_stream_ = false;
        epoch_ = 0u;
    }

    MusePdlMode mode() const { return mode_; }
    bool hardware_pdl() const { return mode_ == MusePdlMode::kHardwareSm90; }
    bool sm86_dual_stream() const { return dual_stream_; }
    MusePdlSignal* signal() const { return signal_; }
    cudaStream_t aux_stream() const { return aux_stream_; }

    // Advance monotonic epoch for a software producer/dependent pair on SM86.
    uint32_t next_epoch() {
        if (++epoch_ == 0u) epoch_ = 1u;  // skip 0 (sentinel for disabled)
        return epoch_;
    }

    // Join aux_stream back into primary_stream without host synchronization.
    void join_to(cudaStream_t primary_stream) const {
        if (!dual_stream_) return;
        cudaEventRecord(join_event_, aux_stream_);
        cudaStreamWaitEvent(primary_stream, join_event_, 0);
    }

private:
    int device_ = -1;
    int sm_ = 0;
    MusePdlMode mode_ = MusePdlMode::kOff;
    bool dual_stream_ = false;
    MusePdlSignal* signal_ = nullptr;
    cudaStream_t aux_stream_ = nullptr;
    cudaEvent_t join_event_ = nullptr;
    uint32_t epoch_ = 0u;
};

// Unified kernel launcher:
// - On SM90+ with `use_pdl=true`: sets `cudaLaunchAttributeProgrammaticStreamSerialization=1`.
// - On SM86 (or `use_pdl=false`): falls back cleanly to standard CUDA launch without
//   unsupported SM90 launch attributes.
template<typename Kernel, typename... Args>
inline void muse_launch(Kernel kernel, dim3 grid, dim3 block, size_t smem,
                        cudaStream_t stream, bool use_pdl, Args... args) {
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 12
    if (use_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, kernel, args...);
        return;
    }
#else
    (void) use_pdl;
#endif
    kernel<<<grid, block, smem, stream>>>(args...);
}

#else
__device__ __forceinline__ void muse_pdl_wait(const MusePdlSignal* = nullptr, uint32_t = 0) {}
__device__ __forceinline__ void muse_pdl_trigger(MusePdlSignal* = nullptr, uint32_t = 0) {}
inline bool muse_pdl_env_enabled() { return false; }
inline bool muse_pdl_sm86_compat_enabled() { return false; }
inline MusePdlMode muse_pdl_mode_for_sm(int) { return MusePdlMode::kOff; }
#endif

}  // namespace strata::muse_glimmer
