// Strata's own device kernels for the Hy4-Flash GGUF engine (clean-room: written from the model's maths and the
// block-format spec, not from llama.cpp / ggml code). Namespace strata::hy4_flash::own.
#pragma once

#include <cstdint>

// A pause inside a single-thread doorbell wait. __nanosleep exists from sm_70; on sm_6x the loop simply spins (correct,
// merely busier), which keeps the cuda12 package that serves Pascal buildable.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define STRATA_HY4_NAP(ns) ((void) 0)
#else
#define STRATA_HY4_NAP(ns) __nanosleep(ns)
#endif

#include <atomic>

namespace strata::hy4_flash::own {

/// Acquire load / release store of a flag word shared with another thread or a device (host code; MSVC has no
/// __atomic_* builtins, and its volatile accesses are ordered by the fences here).
template <class T> inline T load_acquire(const volatile T* p) {
#if defined(_MSC_VER)
    const T v = *p;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}
template <class T> inline void store_release(volatile T* p, T x) {
#if defined(_MSC_VER)
    std::atomic_thread_fence(std::memory_order_release);
    *p = x;
#else
    __atomic_store_n(p, x, __ATOMIC_RELEASE);
#endif
}

/// out[r][c] = x[r][c] * rsqrt(mean_c(x[r][c]^2) + eps) * (w ? w[c] : 1) for `rows` rows of `cols` floats.
/// `out` may be `x` (in place). fp32 throughout; the sum of squares is a fixed-shape reduction (one block a row), so a
/// row's bits do not depend on `rows` or on the launch.
void rms_norm_block(const float* x, const float* w, float* out, std::int64_t rows, std::int64_t cols, float eps,
                    void* stream);

/// In place, weighted: `rms_norm_block(x, w, x, ...)`. (Kept as the name the call sites already use.)
void rms_norm_weighted_wide(float* x, const float* w, std::int64_t rows, std::int64_t cols, float eps, void* stream);

/// Opt-in gate for fused rms_norm + quantize_act and skipping dead quantize_act on F32/BF16 weights
/// (STRATA_HY4_FLASH_FUSED_NORM_QUANT=1, default 0).
bool fused_norm_quant_enabled() noexcept;

/// Opt-in gate for batched embed_tokens and strided Engram rms_norm launch collapsing
/// (STRATA_HY4_FLASH_FUSED_LAUNCH=1, default 0).
bool fused_launch_enabled() noexcept;

/// Fused RMS norm + Rule-E decode activation quantisation, 0-ULP bit-exact with `rms_norm_block` followed by
/// `quantize_act`. `w` may be nullptr (unweighted); `out_f32` may be nullptr (skip F32 store) or `x` (in-place).
/// `cols` must be a positive multiple of 32.
void rms_norm_quantize_act(const float* x, const float* w, float* out_f32, void* out_q8,
                           std::int64_t rows, std::int64_t cols, float eps, void* stream);

/// Alias for PeerDenseTP / Wave 8 callers (`rms_norm_quant_block` == `rms_norm_quantize_act`, 0-ULP identical).
void rms_norm_quant_block(const float* x, const float* w, float* out_f32, void* out_q8,
                          std::int64_t rows, std::int64_t cols, float eps, void* stream);

/// Strided RMS norm over `rows` rows of `cols` floats arranged in contiguous groups of `group_rows` rows, where
/// consecutive groups are separated by `src_group_stride_elems` (input) and `dst_group_stride_elems` (output) floats.
/// 0-ULP bit-exact with per-group `rms_norm_block` calls.
void rms_norm_strided(const float* x, const float* w, float* out, std::int64_t rows, std::int64_t cols,
                      std::int64_t group_rows, std::int64_t src_group_stride_elems,
                      std::int64_t dst_group_stride_elems, float eps, void* stream);

/// The Hy4 router: sigmoid gating with a selection bias.  Defined by the model, not by any implementation:
///   p_e = 1 / (1 + exp(-logit_e));   rank experts by p_e + bias_e (bias == nullptr: 0), larger first, an exact tie in
///   float32 going to the LOWER expert index;   the k best, best first, are ids[t*k + r];
///   weights[t*k + r] = p_{id_r} / max(sum_r p_{id_r}, 2^-14) * scale   (the UNBIASED p; scale 0 behaves as 1).
/// True for k == 16 and k <= n_expert <= 4096.
bool router_sigmoid_supported(int n_expert, int k);

/// `logits` [n_tok, n_expert] F32; outputs `ids` int32 [n_tok, k], `weights` F32 [n_tok, k]. One block a row: a row's
/// result does not depend on the other rows or the launch. No allocation, no synchronisation; invalid use throws
/// std::invalid_argument.
void router_sigmoid(const float* logits, const float* bias, std::int32_t* ids, float* weights, int n_expert, int k,
                    int n_tok, float scale, void* stream);

/// Strictly opt-in residency-aware routing prior (`--route-prior <lambda>`, default 0.0 = OFF).
/// When `lambda <= 0.0f || res_slots == nullptr`, dispatches directly to `router_sigmoid` (0-ULP identical).
/// Otherwise adds `+lambda` to finite selection rank for experts with `res_slots[e] >= 0`, picks top-16 by
/// biased rank, and computes normalized output weights strictly from UNBIASED `sigmoid(logits)`.
void router_sigmoid_prior(const float* logits, const float* bias, const std::int32_t* res_slots, float lambda,
                          std::int32_t* ids, float* weights, int n_expert, int k, int n_tok, float scale,
                          void* stream);

/// Plan 3 Y1 + Y2: rank top-32 experts by `sigmoid(logit_e) + bias_e` (exact tie -> lower index).
/// Outputs `ids32` [n_tok, 32] and `scores32` [n_tok, 32] (ranking scores) for forecast scoring and
/// Y2 near-miss heat updates (ranks 17..32). Leaves top-16 `router_sigmoid` untouched & 0-ULP identical.
void router_sigmoid_top32(const float* logits, const float* bias, std::int32_t* ids32, float* scores32,
                          int n_expert, int n_tok, void* stream);

}  // namespace strata::hy4_flash::own

#if defined(__CUDACC__) || defined(__HIPCC__)
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace strata::hy4_flash::own {

__device__ __forceinline__ void own_pdl_wait() {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void own_pdl_trigger() {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}

/// Self-contained PDL check for `strata_hy4_flash_own` (no strata_kernels dependency): opt-in via
/// STRATA_HY4_FLASH_OWN_PDL=1 (default 0), requires sm_90+ binary+PTX and active graph capture with kernel predecessors.
inline bool own_pdl_launch_ok(const void* kernel, cudaStream_t stream) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    (void) kernel;
    (void) stream;
    return false;
#else
    static const int mode = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_OWN_PDL");
        return v ? std::atoi(v) : 0;
    }();
    if (mode == 0) return false;
    {
        static std::mutex mu;
        static std::vector<std::pair<std::pair<const void*, int>, bool>> seen;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        std::lock_guard<std::mutex> lock(mu);
        bool found = false, ok = false;
        for (const auto& e : seen)
            if (e.first.first == kernel && e.first.second == dev) { found = true; ok = e.second; break; }
        if (!found) {
            int major = 0;
            cudaFuncAttributes fa{};
            ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9 &&
                 cudaFuncGetAttributes(&fa, kernel) == cudaSuccess && fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
            cudaGetLastError();
            seen.push_back({{kernel, dev}, ok});
        }
        if (!ok) return false;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t n = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t e = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#else
    const cudaError_t e = cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#endif
    if (e != cudaSuccess) { cudaGetLastError(); return false; }
    if (status != cudaStreamCaptureStatusActive || n == 0 || deps == nullptr) return false;
    if (mode == 2 && n != 1) return false;
    for (size_t i = 0; i < n; ++i) {
        if (edges != nullptr && (edges[i].type != cudaGraphDependencyTypeDefault || edges[i].from_port != 0 ||
                                 edges[i].to_port != 0))
            return false;
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(deps[i], &type) != cudaSuccess) { cudaGetLastError(); return false; }
        if (type != cudaGraphNodeTypeKernel) return false;
    }
    return true;
#endif
}

template <typename... KArgs, typename... Args>
inline void own_launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                           Args&&... args) {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 12030
    if (own_pdl_launch_ok(reinterpret_cast<const void*>(kernel), stream)) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(std::forward<Args>(args))...);
        return;
    }
#endif
    kernel<<<grid, block, smem, stream>>>(static_cast<KArgs>(std::forward<Args>(args))...);
}

}  // namespace strata::hy4_flash::own
#endif
