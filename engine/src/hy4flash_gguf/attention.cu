// Gated MLA for hy4-flash.
#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/peer_tier.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/kv_vmm_elastic.hpp"
#include "strata/hy4flash_gguf/dfly_cond_graph.hpp"
#include "strata/hy4flash_gguf/overlapped_moe_v2.hpp"
#include "strata/hy4flash_gguf/wide_verify_w32.hpp"
#include "strata/hy4flash_gguf/window.hpp"

#include "strata/hy4flash_gguf/mat.hpp"
#include "strata/hy4flash_gguf/prefill_moe.hpp"

#include "strata/kernels/elementwise.hpp"
#include "strata/hy4flash_gguf/own.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "own/act_quant.cuh"
#include "own/device.hpp"
#include "own/host_alloc.hpp"
#include "own/mla_hmma_legacy.cuh"
#include "own/mla_indexer_v2.cuh"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
#include "strata/hy4flash_gguf/pascal_sm61_decode_mla.hpp"
#include "strata/hy4flash_gguf/pascal_sm60_hfma2.hpp"
#endif
#include "own/expert_mask_ops.cuh"
#include "own/verify_dedup_v2.cuh"
#include "own/sm120_backend.hpp"
#include "own/sm120_v3_backend.hpp"
#include "strata/kernels/mla_latent_attn.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/verify_kernels.hpp"



#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <string>

#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

namespace strata::hy4_flash {
namespace detail_fused_gu_fb {
struct Any { template <class T> Any(const T&) noexcept {} };
[[maybe_unused]] inline bool mmvq_pair_swiglu_quant(Any, Any, Any, Any, Any, Any, Any, Any, Any, Any) noexcept { return false; }
[[maybe_unused]] inline bool mmvq_grouped_pair_swiglu_quant(Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any) noexcept { return false; }
[[maybe_unused]] inline bool mmvq_window_pair_swiglu_quant(Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any, Any) noexcept { return false; }
}  // namespace detail_fused_gu_fb

namespace {

bool fused_gu_swiglu_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_FUSED_GU_SWIGLU");
        return v == nullptr || (*v != '\0' && *v != '0');
    }();
    return on;
}

inline bool try_fused_gu_pair(int type, const void* w_gate, const void* w_up, const void* x, void* y_q8,
                              int n_in, int n_out, int ncols, float clamp, void* stream) {
    using namespace strata::hy4_flash::own;
    using namespace detail_fused_gu_fb;
    return mmvq_pair_swiglu_quant(type, w_gate, w_up, x, y_q8, n_in, n_out, ncols, clamp, stream);
}

inline bool try_fused_gu_grouped_pair(int type, const void* w_gate, std::size_t gate_stride,
                                      const void* w_up, std::size_t up_stride,
                                      const void* x, std::size_t x_stride, void* y_q8,
                                      int n_in, int n_out, int n_group, float clamp,
                                      const int32_t* w_index, void* stream) {
    using namespace strata::hy4_flash::own;
    using namespace detail_fused_gu_fb;
    return mmvq_grouped_pair_swiglu_quant(type, w_gate, gate_stride, w_up, up_stride,
                                          x, x_stride, y_q8, n_in, n_out, n_group, clamp, w_index, stream);
}

inline bool try_fused_gu_window_pair(int type, const void* w_gate, std::size_t gate_stride,
                                     const void* w_up, std::size_t up_stride,
                                     const void* x, std::size_t x_stride, void* y_q8,
                                     int n_in, int n_out, int entries, float clamp,
                                     const int32_t* indices, int tokens, void* stream) {
    using namespace strata::hy4_flash::own;
    using namespace detail_fused_gu_fb;
    return mmvq_window_pair_swiglu_quant(type, w_gate, gate_stride, w_up, up_stride,
                                         x, x_stride, y_q8, n_in, n_out, entries, clamp, indices, tokens, stream);
}

/// Portable popcount (MSVC has no __builtin_popcount).
inline int popcount_u32(uint32_t v) { int n = 0; while (v) { v &= v - 1; ++n; } return n; }


using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

constexpr int kBlock = 256;

constexpr int kAttnTile = 64;      ///< keys the scalar attention kernels score at once
constexpr int kAttnMinChunk = 16;  ///< and the fewest it is worth giving one
constexpr int kMaxSplit = 256;     ///< chunks the K/V range may be cut into; `mla_merge_k` sizes by it

/// Read latent rows from either FP16 or FP32 storage.
template <class T>
__device__ __forceinline__ float kv_at(const T* p, long long i) {
    return (float) p[i];
}

/// A KvQ8 pointer addresses raw Q8_0 blocks.
struct KvQ8 {
    unsigned char b;
};
struct KvQ5 {
    unsigned char b;
};
struct KvQ4 {
    unsigned char b;
};
struct KvNvfp4 {
    unsigned char b;
};
template <class T> struct kv_pe { using type = T; };
template <> struct kv_pe<KvQ8> { using type = __half; };
template <> struct kv_pe<KvQ5> { using type = __half; };
template <> struct kv_pe<KvQ4> { using type = __half; };
template <> struct kv_pe<KvNvfp4> { using type = __half; };
template <class T> using kv_pe_t = typename kv_pe<T>::type;

/// Token `j`'s latent row, `w` = kv_lora wide.
template <class T>
__device__ __forceinline__ const T* kv_row(const T* p, long long j, int w) {
    return p + j * w;
}
template <>
__device__ __forceinline__ const KvQ8* kv_row<KvQ8>(const KvQ8* p, long long j, int w) {
    return p + j * (w + w / 16);
}
template <>
__device__ __forceinline__ const KvQ5* kv_row<KvQ5>(const KvQ5* p, long long j, int w) {
    return p + j * (w / 2 + w / 8 + w / 16);
}
template <>
__device__ __forceinline__ const KvQ4* kv_row<KvQ4>(const KvQ4* p, long long j, int w) {
    return p + j * (w / 2 + w / 16);
}
template <>
__device__ __forceinline__ const KvNvfp4* kv_row<KvNvfp4>(const KvNvfp4* p, long long j, int w) {
    return p + j * (w / 2 + w / 16);
}

/// Element `d` of one latent row. Dequantised in F32, where code x scale is exact (7 + 11 bits).
template <class T>
__device__ __forceinline__ float kv_lat(const T* row, int d, int w) {
    (void) w;
    return (float) row[d];
}
template <>
__device__ __forceinline__ float kv_lat<KvQ8>(const KvQ8* row, int d, int w) {
    const int8_t* q = reinterpret_cast<const int8_t*>(row);
    return (float) q[d] * __half2float(reinterpret_cast<const __half*>(q + w)[d >> 5]);
}
template <>
__device__ __forceinline__ float kv_lat<KvQ5>(const KvQ5* row, int d, int w) {
    const unsigned char* raw = reinterpret_cast<const unsigned char*>(row);
    const unsigned byte = raw[d >> 1];
    const unsigned lo = (d & 1) ? (byte >> 4) : (byte & 0x0Fu);
    const uint32_t hmask = reinterpret_cast<const uint32_t*>(raw + w / 2)[d >> 5];
    const unsigned hi = (hmask >> (d & 31)) & 1u;
    const int q = static_cast<int>(lo | (hi << 4)) - 16;
    return static_cast<float>(q) * __half2float(reinterpret_cast<const __half*>(raw + w / 2 + w / 8)[d >> 5]);
}
template <>
__device__ __forceinline__ float kv_lat<KvQ4>(const KvQ4* row, int d, int w) {
    const unsigned char* raw = reinterpret_cast<const unsigned char*>(row);
    const unsigned byte = raw[d >> 1];
    const int q = static_cast<int>((d & 1) ? (byte >> 4) : (byte & 0x0Fu)) - 8;
    return static_cast<float>(q) * __half2float(reinterpret_cast<const __half*>(raw + w / 2)[d >> 5]);
}
template <>
__device__ __forceinline__ float kv_lat<KvNvfp4>(const KvNvfp4* row, int d, int w) {
    static constexpr float kFp4Lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    const unsigned char* raw = reinterpret_cast<const unsigned char*>(row);
    const unsigned byte = raw[d >> 1];
    const unsigned nib = (d & 1) ? (byte >> 4) : (byte & 0x0Fu);
    const uint8_t sc_raw = raw[w / 2 + (d >> 4)];
    const int e = (sc_raw >> 3) & 0x0Fu, m = sc_raw & 7;
    const float sc = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                              : ((e == 15 && m == 7) ? 0.0f : ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7));
    return kFp4Lut[nib & 15u] * sc;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

/// The whole warp takes part in both reductions; the callers pad with -inf / 0 past the live lanes rather
/// than narrowing the mask, because naming inactive threads in __shfl_*_sync is undefined and was measured to
/// hang a kernel in this very directory (see ihc.cu's flat_rms).
__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
    return v;
}

/// Rotate adjacent pairs using the CUDA RoPE angle calculation.
template<bool Picture>
__global__ __launch_bounds__(kBlock) void rope_norm_k(const float* x_, float* out_,
                                                      int head_dim, int n_rot, int n_head, int n_tok,
                                                      const int32_t* positions_,
                                                      float theta_scale, int src_head_dim, int src_off,
                                                      int dst_head_dim, int dst_off, ImageRope image) {
    const float* STRATA_PDL_RESTRICT x = x_;   // activations: no __restrict__ where PDL runs (pdl.hpp)
    float* STRATA_PDL_RESTRICT out = out_;
    const int32_t* STRATA_PDL_RESTRICT positions = positions_;
    pdl_trigger();
    pdl_wait();
    const long long pairs = (long long) (n_rot / 2) * n_head * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < pairs;
         i += (long long) gridDim.x * blockDim.x) {
        const int j = (int) (i % (n_rot / 2));          // which pair inside the rotated span
        const long long rest = i / (n_rot / 2);
        const int h = (int) (rest % n_head);
        const long long t = rest / n_head;

        int pos = positions[t];
        if constexpr (Picture) {
            // hy4-flash interleaves its 12/10/10 rotary pairs across time, height and width.
            const int axis = j < 30 ? j % 3 : 0;
            pos = pos < image.length ? image.axes[axis * image.length + pos] : pos + image.delta;
        } else if (image.delta != 0) {
            pos += image.delta;
        }
        const float theta = (float) pos * __powf(theta_scale, (float) j);
        const float c = __cosf(theta), s = __sinf(theta);

        // The rotary tail may be a slice of a wider strided head.
        const long long src = (t * n_head + h) * (long long) src_head_dim + src_off;
        // Allow the rotated output to occupy a slice of a wider row.
        const long long dst = (t * n_head + h) * (long long) dst_head_dim + dst_off;
        // NORM: the pair is ADJACENT - 2j and 2j+1. NeoX would use j and j + n_rot/2.
        const float x0 = x[src + 2 * j];
        const float x1 = x[src + 2 * j + 1];
        out[dst + 2 * j] = x0 * c - x1 * s;
        out[dst + 2 * j + 1] = x0 * s + x1 * c;
    }
}

/// The indexer's pass-through half: channels [0, nope) copied, for `rope_norm_head_tail` where the ROTATED
/// span is the tail and the front is what survives untouched. Skipped entirely when out == x.
__global__ __launch_bounds__(kBlock) void rope_front_copy_k(const float* __restrict__ x,
                                                            float* __restrict__ out, int head_dim, int nope,
                                                            int n_head, int n_tok) {
    const long long n = (long long) nope * n_head * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (i % nope);
        const long long rest = i / nope;
        const int h = (int) (rest % n_head);
        const long long t = rest / n_head;
        const long long at = (t * n_head + h) * (long long) head_dim + d;
        out[at] = x[at];
    }
}

/// ggml copies the channels past n_rot through unchanged; skipped entirely when out == x.
__global__ __launch_bounds__(kBlock) void rope_tail_k(const float* __restrict__ x, float* __restrict__ out,
                                                      int head_dim, int n_rot, int n_head, int n_tok) {
    const int tail = head_dim - n_rot;
    const long long n = (long long) tail * n_head * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (i % tail);
        const long long rest = i / tail;
        const int h = (int) (rest % n_head);
        const long long t = rest / n_head;
        const long long at = (t * n_head + h) * (long long) head_dim + n_rot + d;
        out[at] = x[at];
    }
}

unsigned grid_for(long long n) {
    const long long g = (n + kBlock - 1) / kBlock;
    return (unsigned) (g < 1 ? 1 : (g > 65535 ? 65535 : g));
}

}  // namespace

void rope_norm(const float* x, float* out, int head_dim, int n_rot, int n_head, int n_tok,
               const int32_t* positions, float freq_base, void* stream, int src_head_dim, int src_off, ImageRope image) {
    if (src_head_dim <= 0) src_head_dim = head_dim;
    if (src_off < 0 || src_off + n_rot > src_head_dim)
        throw std::invalid_argument("rope_norm: the source slice must lie inside src_head_dim");
    if (x == nullptr || out == nullptr || positions == nullptr || stream == nullptr)
        throw std::invalid_argument("rope_norm: a stream and non-null buffers");
    if (head_dim <= 0 || n_rot <= 0 || n_rot > head_dim || n_rot % 2 != 0 || n_head <= 0 || n_tok <= 0)
        throw std::invalid_argument("rope_norm: n_rot must be even and at most head_dim, extents positive");
    if (freq_base <= 0.f) throw std::invalid_argument("rope_norm: freq_base must be positive");
    // Partial overlap would have threads reading channels another thread has already written. Equal pointers
    // are fine: each pair is read and written by one thread.
    if (out != x && src_head_dim == head_dim && src_off == 0) {
        const char* a = reinterpret_cast<const char*>(x);
        const char* b = reinterpret_cast<const char*>(out);
        const size_t bytes = (size_t) head_dim * n_head * n_tok * sizeof(float);
        if (a < b + bytes && b < a + bytes)
            throw std::invalid_argument("rope_norm: out must equal x or not overlap it");
    }

    const float theta_scale = powf(freq_base, -2.0f / (float) n_rot);
    const auto kernel = image.axes ? rope_norm_k<true> : rope_norm_k<false>;
    launch_pdl(kernel, grid_for((long long) (n_rot / 2) * n_head * n_tok), kBlock, 0,
               static_cast<cudaStream_t>(stream), x, out, head_dim, n_rot, n_head, n_tok, positions,
               theta_scale, src_head_dim, src_off, head_dim, 0, image);
    if (out != x && head_dim > n_rot)
        rope_tail_k<<<grid_for((long long) (head_dim - n_rot) * n_head * n_tok), kBlock, 0,
                      static_cast<cudaStream_t>(stream)>>>(x, out, head_dim, n_rot, n_head, n_tok);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("rope_norm: ") + cudaGetErrorString(e));
}

void rope_norm_head_tail(const float* x, float* out, int head_dim, int n_rot, int n_head, int n_tok,
                         const int32_t* positions, float freq_base, void* stream, ImageRope image) {
    if (x == nullptr || out == nullptr || positions == nullptr || stream == nullptr)
        throw std::invalid_argument("rope_norm_head_tail: a stream and non-null buffers");
    if (head_dim <= 0 || n_rot <= 0 || n_rot >= head_dim || n_rot % 2 != 0 || n_head <= 0 || n_tok <= 0)
        throw std::invalid_argument(
            "rope_norm_head_tail: an even n_rot strictly inside head_dim (the nope front must exist), and "
            "positive extents");
    if (freq_base <= 0.f) throw std::invalid_argument("rope_norm_head_tail: freq_base must be positive");
    const int nope = head_dim - n_rot;
    // Copy the unrotated prefix only when input and output differ.
    if (out != x)
        rope_front_copy_k<<<grid_for((long long) nope * n_head * n_tok), kBlock, 0,
                            static_cast<cudaStream_t>(stream)>>>(x, out, head_dim, nope, n_head, n_tok);
    const float theta_scale = powf(freq_base, -2.0f / (float) n_rot);
    // Both RoPE layouts share the same angle kernel.
    const auto kernel = image.axes ? rope_norm_k<true> : rope_norm_k<false>;
    launch_pdl(kernel, grid_for((long long) (n_rot / 2) * n_head * n_tok), kBlock, 0,
               static_cast<cudaStream_t>(stream), x, out, n_rot, n_rot, n_head, n_tok, positions,
               theta_scale, head_dim, nope, head_dim, nope, image);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("rope_norm_head_tail: ") + cudaGetErrorString(e));
}

namespace {
/// How long the per-block routed-id readback costs, cumulative. See the note at the readback itself.
double g_route_sync = 0.0;
double g_route_backlog = 0.0;
long g_route_syncs = 0;

/// The quantiser takes any column count (own::quantize_act). A whole-head or whole-expert batch is
/// wider than that - 64 heads, 16 experts - so those calls are split into runs of this many.
constexpr int kMaxNcols = 8;

/// out[j, h, t] = src[off + j, h, t]
__global__ __launch_bounds__(kBlock) void gather_slice_k(const float* src_, float* out_,
                                                         int src_head_dim, int off, int n, int n_head,
                                                         int n_tok) {
    const float* STRATA_PDL_RESTRICT src = src_;
    float* STRATA_PDL_RESTRICT out = out_;
    pdl_trigger();
    pdl_wait();
    const long long total = (long long) n * n_head * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const int j = (int) (i % n);
        const long long rest = i / n;
        const int h = (int) (rest % n_head);
        const long long t = rest / n_head;
        out[i] = src[(t * n_head + h) * (long long) src_head_dim + off + j];
    }
}

/// Gather into head-major storage so the values for each head are contiguous.
__global__ __launch_bounds__(kBlock) void gather_heads_k(const float* src_,
                                                         float* out_, int src_head_dim, int off,
                                                         int n, int n_head, int n_tok) {
    const float* STRATA_PDL_RESTRICT src = src_;
    float* STRATA_PDL_RESTRICT out = out_;
    pdl_trigger();
    pdl_wait();
    const long long total = (long long) n * n_head * n_tok;
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const int j = (int) (i % n);
        const long long rest = i / n;
        const int t = (int) (rest % n_tok);
        const int h = (int) (rest / n_tok);
        out[i] = src[((long long) t * n_head + h) * src_head_dim + off + j];
    }
}

/// The scatter for EVERY head in one launch. `src` is [v_head, n_tok, n_head]; `out` is [v_head, n_head,
/// n_tok], which is what `mla_output` reads.
__global__ __launch_bounds__(kBlock) void scatter_heads_k(const float* src_,
                                                          float* out_, int v_head, int n_head,
                                                          int n_tok) {
    const float* STRATA_PDL_RESTRICT src = src_;
    float* STRATA_PDL_RESTRICT out = out_;
    pdl_trigger();
    pdl_wait();
    const long long total = (long long) v_head * n_tok * n_head;
    for (long long x = blockIdx.x * (long long) blockDim.x + threadIdx.x; x < total;
         x += (long long) gridDim.x * blockDim.x) {
        const int e = (int) (x % v_head);
        const long long rest = x / v_head;
        const int t = (int) (rest % n_tok);
        const int h = (int) (rest / n_tok);
        out[((long long) t * n_head + h) * v_head + e] = src[x];
    }
}

/// Quantize all columns in one launch with the same layout as individual column calls.
void quantize_cols(const float* x, void* out, int n_in, int n_cols, void* stream) {
    own::quantize_act(x, out, n_in, n_cols, stream);
}

bool attn_fuse_decode_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ATTN_FUSE_DECODE");
        return v == nullptr || (*v != '\0' && *v != '0');
    }();
    return on;
}

/// Fused in-place weighted RMS norm + Rule-E decode quantization (0-ULP bit-exact with rms_norm_k + quantize_act).
template <int kThreads>
__global__ __launch_bounds__(kThreads) void rms_norm_quant_k(float* x_, const float* __restrict__ w,
                                                             char* q8_out_, int cols, float eps,
                                                             std::size_t row_bytes, std::size_t dsz) {
    float* STRATA_PDL_RESTRICT x = x_;
    char* STRATA_PDL_RESTRICT q8_out = q8_out_;
    pdl_trigger();
    pdl_wait();
    extern __shared__ float sm[];
    __shared__ float warp_sum[kThreads / 32];
    const long long r = static_cast<long long>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    float* xr = x + r * cols;
    float acc = 0.0f;
    for (int c = tid; c < cols; c += kThreads) {
        const float v = xr[c];
        acc = __fmaf_rn(v, v, acc);
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if ((tid & 31) == 0) warp_sum[tid >> 5] = acc;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < (kThreads >> 5); ++i) total = __fadd_rn(total, warp_sum[i]);
    const float mean = __fdiv_rn(total, static_cast<float>(cols));
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    for (int c = tid; c < cols; c += kThreads) {
        float v = __fmul_rn(xr[c], inv);
        if (w != nullptr) v = __fmul_rn(v, w[c]);
        xr[c] = v;
        sm[c] = v;
    }
    __syncthreads();
    const int nb = cols >> 5;
    if (tid < nb) {
        const float* sp = sm + 32 * tid;
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(sp[i]));
        const bool live = amax >= own::kActFlush;
        const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
        const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
        char* col = q8_out + static_cast<std::size_t>(r) * row_bytes;
        int4* q_out = reinterpret_cast<int4*>(col + 32 * static_cast<std::size_t>(tid));
        int sum_q = 0;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            int pw[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const int base = 16 * half + 4 * w;
                unsigned word = 0;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float rv = own::round_half_away_dev(__fmul_rn(sp[base + b], id));
                    rv = fminf(127.0f, fmaxf(-127.0f, rv));
                    const int qi = static_cast<int>(rv);
                    sum_q += qi;
                    word |= (static_cast<unsigned>(qi) & 0xffu) << (8 * b);
                }
                pw[w] = static_cast<int>(word);
            }
            q_out[half] = make_int4(pw[0], pw[1], pw[2], pw[3]);
        }
        reinterpret_cast<float*>(col + cols)[tid] = d;
        reinterpret_cast<float*>(col + cols + dsz)[tid] = __fmul_rn(d, static_cast<float>(sum_q));
    }
}

/// Fused gather_slice + weighted RMS norm on kv_cmpr + RoPE on k_pe (0-ULP bit-exact).
template <int kThreads>
__global__ __launch_bounds__(kThreads) void kv_norm_rope_k(const float* kv_pe_, const float* __restrict__ w,
                                                           float* kv_cmpr_, float* k_pe_,
                                                           const int32_t* __restrict__ positions,
                                                           int kv_lora, int n_rot, float rms_eps,
                                                           float theta_scale) {
    const float* STRATA_PDL_RESTRICT kv_pe = kv_pe_;
    float* STRATA_PDL_RESTRICT kv_cmpr = kv_cmpr_;
    float* STRATA_PDL_RESTRICT k_pe = k_pe_;
    pdl_trigger();
    pdl_wait();
    __shared__ float warp_sum[kThreads / 32];
    const long long t = static_cast<long long>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int stride = kv_lora + n_rot;
    const float* src = kv_pe + t * stride;
    float* dst_lat = kv_cmpr + t * kv_lora;
    float acc = 0.0f;
    for (int c = tid; c < kv_lora; c += kThreads) {
        const float v = src[c];
        acc = __fmaf_rn(v, v, acc);
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if ((tid & 31) == 0) warp_sum[tid >> 5] = acc;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < (kThreads >> 5); ++i) total = __fadd_rn(total, warp_sum[i]);
    const float mean = __fdiv_rn(total, static_cast<float>(kv_lora));
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, rms_eps)));
    for (int c = tid; c < kv_lora; c += kThreads) {
        float v = __fmul_rn(src[c], inv);
        if (w != nullptr) v = __fmul_rn(v, w[c]);
        dst_lat[c] = v;
    }
    const int half_rot = n_rot >> 1;
    const int pos = positions[t];
    float* dst_pe = k_pe + t * n_rot;
    for (int j = tid; j < half_rot; j += kThreads) {
        const float theta = static_cast<float>(pos) * __powf(theta_scale, static_cast<float>(j));
        const float co = __cosf(theta), si = __sinf(theta);
        const float x0 = src[kv_lora + 2 * j];
        const float x1 = src[kv_lora + 2 * j + 1];
        dst_pe[2 * j] = x0 * co - x1 * si;
        dst_pe[2 * j + 1] = x0 * si + x1 * co;
    }
}

/// Fused head-major gather + Rule-E decode quantization for mla_absorb (0-ULP bit-exact).
template <bool VEC>
__global__ __launch_bounds__(128) void gather_heads_quant_k(const float* q_, char* out_,
                                                            int qk_head, int nope, int nb,
                                                            int n_head, int n_tok,
                                                            long long n_blocks, std::size_t row,
                                                            std::size_t dsz) {
    const float* STRATA_PDL_RESTRICT q = q_;
    char* STRATA_PDL_RESTRICT out = out_;
    pdl_trigger();
    pdl_wait();
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    const long long col = i / nb;
    const int b = static_cast<int>(i - col * nb);
    const int t = static_cast<int>(col % n_tok);
    const int h = static_cast<int>(col / n_tok);
    float v[32];
    own::load32<VEC>(q + ((long long) t * n_head + h) * qk_head + 32 * b, v);
    own::store_dec_block(out, i, nb, nope, row, dsz, v);
}

/// Fused sigmoid gate + Rule-E decode quantization for mla_output (0-ULP bit-exact).
template <bool VEC, bool WRITE_X>
__global__ __launch_bounds__(128) void sigmoid_gate_quant_k(float* x_, const float* g_, char* out_,
                                                            long long n_blocks, int nb, int K,
                                                            std::size_t row, std::size_t dsz) {
    float* STRATA_PDL_RESTRICT x = x_;
    const float* STRATA_PDL_RESTRICT g = g_;
    char* STRATA_PDL_RESTRICT out = out_;
    pdl_trigger();
    pdl_wait();
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    float vx[32];
    if constexpr (VEC) {
        const float4* xp = reinterpret_cast<const float4*>(x + i * 32);
        const float4* gp = reinterpret_cast<const float4*>(g + i * 32);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float4 a = xp[w], b = gp[w];
            vx[4 * w + 0] = a.x * __fdividef(1.f, 1.f + __expf(-b.x));
            vx[4 * w + 1] = a.y * __fdividef(1.f, 1.f + __expf(-b.y));
            vx[4 * w + 2] = a.z * __fdividef(1.f, 1.f + __expf(-b.z));
            vx[4 * w + 3] = a.w * __fdividef(1.f, 1.f + __expf(-b.w));
        }
        if constexpr (WRITE_X) {
            float4* xo = reinterpret_cast<float4*>(x + i * 32);
#pragma unroll
            for (int w = 0; w < 8; ++w)
                xo[w] = make_float4(vx[4 * w + 0], vx[4 * w + 1], vx[4 * w + 2], vx[4 * w + 3]);
        }
    } else {
#pragma unroll
        for (int e = 0; e < 32; ++e) {
            const float v = x[i * 32 + e] * __fdividef(1.f, 1.f + __expf(-g[i * 32 + e]));
            vx[e] = v;
            if constexpr (WRITE_X) x[i * 32 + e] = v;
        }
    }
    own::store_dec_block(out, i, nb, K, row, dsz, vx);
}

}  // namespace

void gather_slice(const float* src, float* out, int src_head_dim, int off, int n, int n_head, int n_tok,
                  void* stream) {
    if (src == nullptr || out == nullptr || stream == nullptr)
        throw std::invalid_argument("gather_slice: a stream and non-null buffers");
    if (src_head_dim <= 0 || n <= 0 || off < 0 || off + n > src_head_dim || n_head <= 0 || n_tok <= 0)
        throw std::invalid_argument("gather_slice: [off, off + n) must lie inside src_head_dim");
    launch_pdl(gather_slice_k, grid_for((long long) n * n_head * n_tok), kBlock, 0,
               static_cast<cudaStream_t>(stream), src, out, src_head_dim, off, n, n_head, n_tok);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gather_slice: ") + cudaGetErrorString(e));
}

std::size_t mla_project_scratch_bytes(int n_embd, int q_lora, int kv_lora, int qk_head, int n_rot, int n_head,
                                      int n_tok) {
    if (n_tok <= 0) return 0;
    const std::size_t f = sizeof(float);
    std::size_t bytes = 0;
    bytes += (std::size_t) q_lora * n_tok * f;                      // q_resid
    bytes += (std::size_t) qk_head * n_head * n_tok * f;            // q
    bytes += (std::size_t) n_rot * n_head * n_tok * f;              // q_pe
    bytes += (std::size_t) (kv_lora + n_rot) * n_tok * f;           // kv_pe
    bytes += (std::size_t) kv_lora * n_tok * f;                     // kv_cmpr
    bytes += (std::size_t) n_rot * n_tok * f;                       // k_pe
    // The Q8_1 staging for the three matvecs: one at a time, so the largest suffices.
    const int widest = n_embd > q_lora ? n_embd : q_lora;
    bytes += own::act_size(widest, n_tok);
    return bytes + 256;   // slack for the 16-byte alignment each slice is rounded up to
}

void mla_project(const float* cur, const void* wq_a, int wq_a_type, const float* q_a_norm, const void* wq_b,
                 int wq_b_type, const void* wkv_a_mqa, int wkv_a_mqa_type, const float* kv_a_norm, int n_embd,
                 int q_lora, int kv_lora, int qk_head, int n_rot, int n_head, int n_tok,
                 const int32_t* positions, float rms_eps, float rope_base, void* scratch, MlaProjected& out,
                 const MatIn& cur_in,
                 void* stream, ImageRope image) {
    if (cur == nullptr || wq_a == nullptr || wq_b == nullptr || wkv_a_mqa == nullptr || q_a_norm == nullptr ||
        kv_a_norm == nullptr || positions == nullptr || scratch == nullptr || stream == nullptr)
        throw std::invalid_argument("mla_project: a stream and non-null buffers");
    if (n_embd <= 0 || q_lora <= 0 || kv_lora <= 0 || qk_head <= 0 || n_rot <= 0 || n_rot >= qk_head ||
        n_head <= 0 || n_tok <= 0)
        throw std::invalid_argument("mla_project: positive extents, and n_rot below qk_head");

    // Slices of the caller's scratch, each 16-byte aligned.
    char* p = static_cast<char*>(scratch);
    auto take = [&p](std::size_t bytes) {
        float* at = reinterpret_cast<float*>(p);
        p += (bytes + 15) & ~(std::size_t) 15;
        return at;
    };
    const std::size_t f = sizeof(float);
    out.q_resid = take((std::size_t) q_lora * n_tok * f);
    out.q = take((std::size_t) qk_head * n_head * n_tok * f);
    out.q_pe = take((std::size_t) n_rot * n_head * n_tok * f);
    float* kv_pe = take((std::size_t) (kv_lora + n_rot) * n_tok * f);
    out.kv_cmpr = take((std::size_t) kv_lora * n_tok * f);
    out.k_pe = take((std::size_t) n_rot * n_tok * f);
    void* q8 = static_cast<void*>(p);

    // ---- q: wq_a, its norm, then wq_b. `cur_in` is the caller's images of `cur`; see the header. `q8` is
    // still this function's own scratch, for q_resid below.
    MatIn cur_im = cur_in;
    if (cur_im.q8 == nullptr)
        cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, n_tok, stream, kSiteQA);
    const bool fused_q_kv = (n_tok == 1 && wq_a_type == 8 && wkv_a_mqa_type == 8 &&
                             cur_im.q8 != nullptr && !mat_gemm_path(cur_in.mc, n_tok, kSiteQA) &&
                             !mat_gemm_path(cur_in.mc, n_tok, kSiteKVA) &&
                             own::mmvq_dual_q8(wq_a, wkv_a_mqa, cur_im.q8, out.q_resid, kv_pe,
                                               n_embd, q_lora, kv_lora + n_rot, stream));
    if (!fused_q_kv)
        mat_apply(cur_im, wq_a_type, wq_a, out.q_resid, n_embd, q_lora, n_tok, stream, kSiteQA);
    // Apply weighted RMS normalization in place.
    const bool fuse_decode = attn_fuse_decode_on();
    if (fuse_decode && q_lora <= 2048 && (q_lora % 32) == 0) {
        const std::size_t smem = static_cast<std::size_t>(q_lora) * sizeof(float);
        const std::size_t row = own::act_row_size(q_lora);
        const std::size_t dsz = own::row_dsz(q_lora);
        if (q_lora <= 256)
            launch_pdl(rms_norm_quant_k<64>, dim3(static_cast<unsigned>(n_tok)), dim3(64), smem,
                       static_cast<cudaStream_t>(stream), out.q_resid, q_a_norm, static_cast<char*>(q8),
                       q_lora, rms_eps, row, dsz);
        else
            launch_pdl(rms_norm_quant_k<256>, dim3(static_cast<unsigned>(n_tok)), dim3(256), smem,
                       static_cast<cudaStream_t>(stream), out.q_resid, q_a_norm, static_cast<char*>(q8),
                       q_lora, rms_eps, row, dsz);
    } else {
        own::rms_norm_quant_block(out.q_resid, q_a_norm, out.q_resid, q8, n_tok, q_lora, rms_eps, stream);
    }
    // Only stage the FP16 image here. The previous step already produced Q8_1.
    out.q_resid_q8 = cur_in.q8 != nullptr ? q8 : nullptr;
    const MatIn qr = mat_staged(cur_in.mc, out.q_resid, q8, q_lora, n_tok, stream, kSiteQB);
    mat_apply(qr, wq_b_type, wq_b, out.q, q_lora, qk_head * n_head, n_tok, stream, kSiteQB);

    // The rope half is channels [qk_head - n_rot, qk_head) of each head. Gathered contiguous first, which is
    // the shape the reference's roped view comes out as.
    const int nope = qk_head - n_rot;
    rope_norm(out.q, out.q_pe, n_rot, n_rot, n_head, n_tok, positions, rope_base, stream, qk_head, nope, image);

    // ---- kv: one projection giving the latent and the rope part side by side. The same `cur` as the q
    // half, so the same Q8 - but `q8` now holds q_resid's, hence `curq` and not `q8`.
    if (!fused_q_kv) {
        if (cur_in.q8 == nullptr)
            cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, n_tok, stream, kSiteKVA);
        mat_apply(cur_im, wkv_a_mqa_type, wkv_a_mqa, kv_pe, n_embd, kv_lora + n_rot, n_tok, stream, kSiteKVA);
    }
    // The latent is the FIRST kv_lora channels; only it is normed. Gathered rather than normed in place
    // because the rope part shares the row and must not be touched by the norm.
    if (fuse_decode && !image.axes && image.delta == 0 && (n_rot & 1) == 0 && rope_base > 0.f && kv_lora <= 2048) {
        const float theta_scale = powf(rope_base, -2.0f / static_cast<float>(n_rot));
        if (kv_lora <= 256)
            launch_pdl(kv_norm_rope_k<64>, dim3(static_cast<unsigned>(n_tok)), dim3(64), 0,
                       static_cast<cudaStream_t>(stream), kv_pe, kv_a_norm, out.kv_cmpr, out.k_pe,
                       positions, kv_lora, n_rot, rms_eps, theta_scale);
        else
            launch_pdl(kv_norm_rope_k<256>, dim3(static_cast<unsigned>(n_tok)), dim3(256), 0,
                       static_cast<cudaStream_t>(stream), kv_pe, kv_a_norm, out.kv_cmpr, out.k_pe,
                       positions, kv_lora, n_rot, rms_eps, theta_scale);
        const auto e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("mla_project: ") + cudaGetErrorString(e));
    } else {
        gather_slice(kv_pe, out.kv_cmpr, kv_lora + n_rot, 0, kv_lora, 1, n_tok, stream);
        own::rms_norm_weighted_wide(out.kv_cmpr, kv_a_norm, n_tok, kv_lora, rms_eps, stream);
        rope_norm(kv_pe, out.k_pe, n_rot, n_rot, 1, n_tok, positions, rope_base, stream, kv_lora + n_rot,
                  kv_lora, image);
    }
}

namespace {
__global__ void repeated_head_ids(int32_t* ids, int count, int tokens) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)ids[i]=i/tokens;
}
bool verify_heads(int type,int nt) {
    static const bool on=[] {const char* v=std::getenv("STRATA_HY4_FLASH_VERIFY_HEADS");return v==nullptr||std::atoi(v)!=0;}();
    return on && nt>1 && nt<=8 && type==8;
}
/// Report the operation that invalidates stream capture when the capture probe is enabled.
void capture_probe(void* stream, const char* where) {
    static const bool on=[] {const char* v=std::getenv("STRATA_HY4_FLASH_CAPTURE_PROBE");return v&&std::atoi(v)!=0;}();
    if(!on) return;
    cudaStreamCaptureStatus st{};
    if(cudaStreamGetCaptureInfo(static_cast<cudaStream_t>(stream),&st,nullptr)!=cudaSuccess) {
        cudaGetLastError();
        static int bad=0;
        if(bad++==0)std::fprintf(stderr,"HY4_FLASH_CAPTURE_PROBE(moe) query refused at %s\n",where);
        return;
    }
    if(st==cudaStreamCaptureStatusNone) return;        // not capturing: nothing to report
    if(st!=cudaStreamCaptureStatusActive) {
        static int said=0;
        if(said++==0)std::fprintf(stderr,"HY4_FLASH_CAPTURE_PROBE(moe) invalidated after %s\n",where);
    }
}
/// Reuse each head matrix across the verify window. Disable to use one group per row.
/// The mmvq_multi_parity test checks equivalence across window widths.
bool verify_heads_multi() {
    static const bool on=[] {const char* v=std::getenv("STRATA_HY4_FLASH_VERIFY_HEADS_MULTI");return !v||std::atoi(v)!=0;}();
    return on;
}
// Group queries that share a projection matrix while retaining their individual masks.
void per_query_heads_product(int type, const void* w, std::size_t head_stride, const void* q8,
                              std::size_t q8_col, float* out, int n_in, int n_out, int n_head,
                              int n_tok, const int32_t* head_of, void* stream) {
    const bool multi = verify_heads_multi() &&
        own::mmvq_grouped_multi(type, w, head_stride, q8, q8_col * (std::size_t) n_tok,
                                           out, n_in, n_out, n_head, n_tok, stream, nullptr);
    if (!multi)
        own::mmvq_grouped(type, w, head_stride, q8, q8_col, out, n_in, n_out,
                                     n_head * n_tok, stream, head_of);
}
/// The shared body of both per-head sites: `repeated_head_ids` + a grouped product, with the matrix read
/// once when the multi-column entry takes the shape and T times when it declines.
bool verify_heads_product(int type, const void* w, std::size_t head_stride, const void* q8,
                          std::size_t q8_col, float* out, int n_in, int n_out, int n_head, int n_tok,
                          int32_t* ids, void* stream, const char* site) {
    repeated_head_ids<<<(n_head*n_tok+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>(
        ids, n_head*n_tok, n_tok);
    const bool multi = verify_heads_multi() &&
        own::mmvq_grouped_multi(type, w, head_stride, q8, q8_col*(std::size_t)n_tok, out,
                                           n_in, n_out, n_head, n_tok, stream, nullptr);
    if (!multi)
        own::mmvq_grouped_context(type, w, head_stride, q8, q8_col, out, n_in, n_out,
                                             n_head*n_tok, stream, ids, n_tok);
    if (verify_heads_multi()) {
        static int said = 0;
        if (said++ < 2)
            std::fprintf(stderr, "HY4_FLASH_VERIFY_HEADS_MULTI %s at %s: type=%d %d->%d heads=%d T=%d\n",
                         multi ? "engaged" : "DECLINED -> grouped per row", site, type, n_in, n_out,
                         n_head, n_tok);
    }
    return multi;
}
}

std::size_t mla_absorb_scratch_bytes(int nope, int n_tok, int n_head) {
    if (nope <= 0 || n_tok <= 0 || n_head <= 0) return 0;
    // EVERY head's nope rows gathered contiguous, plus their Q8_1 form. Per head it was 2 launches x 2304
    // heads a token; batched it is one gather and n_head * n_tok / 8 quantise calls.
    return (std::size_t) nope * n_tok * n_head * sizeof(float) +
           (std::size_t) n_head * n_tok * own::act_size(nope, 1) +
           // the batched per-head product's own buffers, and ZERO at or below kMoeBatchMin tokens
           std::max(grouped_mmq_scratch_bytes(12, nope, n_head, n_tok),
                    grouped_mmq_scratch_bytes(30, nope, n_head, n_tok)) +
           (std::size_t)n_head*n_tok*4 + 64;
}

void mla_absorb(const float* q, const void* wk_b, int wk_b_type, int qk_head, int nope, int kv_lora,
                int n_head, int n_tok, float* out, void* scratch, void* stream, const MlaPerQuery* per_query) {
    if (q == nullptr || wk_b == nullptr || out == nullptr || scratch == nullptr || stream == nullptr)
        throw std::invalid_argument("mla_absorb: a stream and non-null buffers");
    if (qk_head <= 0 || nope <= 0 || nope > qk_head || kv_lora <= 0 || n_head <= 0 || n_tok <= 0)
        throw std::invalid_argument("mla_absorb: positive extents, and nope at most qk_head");

    char* p = static_cast<char*>(scratch);
    float* gathered = reinterpret_cast<float*>(p);
    p += ((std::size_t) nope * n_tok * n_head * sizeof(float) + 15) & ~(std::size_t) 15;
    void* q8 = static_cast<void*>(p);
    p += ((std::size_t) n_head * n_tok * own::act_size(nope, 1) + 15) & ~(std::size_t) 15;
    void* gsc = static_cast<void*>(p);   // the batched per-head product's, sized above

    // Respect the query and weight strides when indexing the per-head projections.
    const std::size_t gq = per_query == nullptr ? grouped_mmq_scratch_bytes(wk_b_type, nope, n_head, n_tok) : 0;
    const bool fuse_decode = attn_fuse_decode_on();
    if (fuse_decode && (nope % 32) == 0 && wk_b_type != 30 && (per_query != nullptr || gq == 0)) {
        const int nb = nope / 32;
        const long long n_blocks = (long long) n_head * n_tok * nb;
        const bool vec = ((reinterpret_cast<std::uintptr_t>(q) & 15u) == 0) && ((qk_head & 3) == 0);
        const unsigned grid = static_cast<unsigned>(std::max<long long>(1, (n_blocks + 127) / 128));
        const auto k = vec ? gather_heads_quant_k<true> : gather_heads_quant_k<false>;
        launch_pdl(k, dim3(grid), dim3(128), 0, static_cast<cudaStream_t>(stream), q, static_cast<char*>(q8),
                   qk_head, nope, nb, n_head, n_tok, n_blocks, own::act_row_size(nope), own::row_dsz(nope));
    } else {
        launch_pdl(gather_heads_k, grid_for((long long) nope * n_head * n_tok), kBlock, 0,
                   static_cast<cudaStream_t>(stream), q, gathered, qk_head, 0, nope, n_head, n_tok);
        if (wk_b_type != 30) quantize_cols(gathered, q8, nope, n_head * n_tok, stream);
    }

    const std::size_t head_stride = wk_b_type == 30 ? (std::size_t) nope * kv_lora * 2 :
        own::mmvq_weight_bytes(wk_b_type, nope, kv_lora);
    const std::size_t q8_col = own::act_size(nope, 1);
    // Every (head, token) column keeps the one-token reduction. Columns of a head
    // are contiguous, so a supported multi-column product reuses that head's
    // weights while preserving the [kv_lora, n_tok, n_head] output layout.
    if (per_query != nullptr) {
        if (per_query->head_of == nullptr || (wk_b_type != 30 && !own::mmvq_grouped_supported(wk_b_type, 1)))
            throw std::invalid_argument("mla_absorb: per-query mode needs head_of and a grouped wk_b type");
        if (wk_b_type == 30)
            own::bf16_gemv_grouped(gathered, wk_b, head_stride, out, nope, kv_lora, n_head, n_tok, stream);
        else
            per_query_heads_product(wk_b_type, wk_b, head_stride, q8, q8_col, out, nope, kv_lora,
                                    n_head, n_tok, per_query->head_of, stream);
        const auto e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("mla_absorb: ") + cudaGetErrorString(e));
        return;
    }
    // Each head uses its own matrix and activation.
    const std::size_t gq_cap = std::max(grouped_mmq_scratch_bytes(12, nope, n_head, n_tok),
                                        grouped_mmq_scratch_bytes(30, nope, n_head, n_tok));
    const bool grouped_batched =
        gq != 0 && gq <= gq_cap &&
        grouped_product_mmq(wk_b, wk_b_type, head_stride, gathered, nope, kv_lora, n_head, n_tok, out, gsc,
                            gq, stream);
    if (n_tok > 8) {
        static int said = 0;
        if (said++ == 0)
            std::fprintf(stderr, "hy4_flash: wk_b type %d (%d -> %d, %d heads, %d tokens) %s\n", wk_b_type,
                         nope, kv_lora, n_head, n_tok,
                         grouped_batched ? "BATCHED" : "on the per-head matvecs");
    }
    if (grouped_batched) {
        // nothing more
    } else if (verify_heads(wk_b_type,n_tok)) {
        auto* ids=static_cast<int32_t*>(gsc);
        verify_heads_product(wk_b_type,wk_b,head_stride,q8,q8_col,out,nope,kv_lora,n_head,n_tok,ids,
                             stream,"k_b");
    } else if (wk_b_type == 30) {
        own::bf16_gemv_grouped(gathered, wk_b, head_stride, out, nope, kv_lora, n_head, n_tok, stream);
    } else if (own::mmvq_grouped_supported(wk_b_type, n_tok)) {
        own::mmvq_grouped(wk_b_type, wk_b, head_stride, q8, n_tok * q8_col, out, nope, kv_lora,
                                     n_head, stream);
    } else {
        for (int h = 0; h < n_head; ++h)
            own::mmvq(wk_b_type, static_cast<const char*>(wk_b) + (std::size_t) h * head_stride,
                                 static_cast<const char*>(q8) + (std::size_t) h * n_tok * q8_col,
                                 out + (std::size_t) h * kv_lora * n_tok, nope, kv_lora, n_tok, stream);
    }
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mla_absorb: ") + cudaGetErrorString(e));
}

namespace {

/// Score and normalize visible keys with the attention sink for each head and query.
template <class KvT>
__global__ __launch_bounds__(kBlock) void mla_scores_k(const float* __restrict__ q_absorbed,
                                                       const float* __restrict__ q_pe,
                                                       const KvT* __restrict__ kv_cmpr,
                                                       const kv_pe_t<KvT>* __restrict__ k_pe,
                                                       const float* __restrict__ sinks, int kv_lora, int n_rot,
                                                       int n_head, int n_tok, int n_kv_max, int kv_stride,
                                                       const int32_t* __restrict__ d_n_kv,
                                                       const int32_t* __restrict__ q_pos,
                                                       const int32_t* __restrict__ kv_pos, int causal_window,
                                                       float kq_scale, float* __restrict__ prob) {
    // Read the live KV length from device memory during graph replay.
    const int n_kv = d_n_kv != nullptr ? min((int) *d_n_kv, n_kv_max) : n_kv_max;
    const int hi = (int) blockIdx.x;                 // head * n_tok + query
    const int h = hi / n_tok, i = hi % n_tok;
    if (h >= n_head) return;

    // q_absorbed is [kv_lora, n_tok, n_head] (heads slowest); q_pe is [n_rot, n_head, n_tok].
    const float* qa = q_absorbed + ((long long) h * n_tok + i) * kv_lora;
    const float* qp = q_pe + ((long long) i * n_head + h) * n_rot;
    float* p = prob + ((long long) h * n_tok + i) * kv_stride;
    const int pos_i = q_pos[i];

    __shared__ float s_max, s_sum;
    float local_max = -INFINITY;

    for (int j = threadIdx.x; j < n_kv; j += kBlock) {
        const int pos_j = kv_pos[j];
        // Causal, plus the window when one is given. `causal_window` counts the positions a query may see
        // INCLUDING itself, so 512 permits a lookback of 511 - which is what is_masked_swa does with
        // p1 - p0 >= n_swa.
        const bool masked = pos_j > pos_i || (causal_window > 0 && pos_i - pos_j >= causal_window);
        float s = -INFINITY;
        if (!masked) {
            float acc = 0.f;
            const KvT* kc = kv_row(kv_cmpr, j, kv_lora);
            for (int d = 0; d < kv_lora; ++d) acc += qa[d] * kv_lat(kc, d, kv_lora);
            for (int d = 0; d < n_rot; ++d) acc += qp[d] * kv_at(k_pe, (long long) j * n_rot + d);
            s = acc * kq_scale;
        }
        p[j] = s;
        local_max = fmaxf(local_max, s);
    }
    local_max = warp_max_f(local_max);
    __shared__ float warp_max_s[kBlock / 32];
    if ((threadIdx.x & 31) == 0) warp_max_s[threadIdx.x / 32] = local_max;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < kBlock / 32 ? warp_max_s[threadIdx.x] : -INFINITY;
        v = warp_max_f(v);
        if (threadIdx.x == 0) {
            // Fold the sink into the max BEFORE exponentiating.
            if (sinks != nullptr) v = fmaxf(v, sinks[h]);
            s_max = v;
        }
    }
    __syncthreads();

    float local_sum = 0.f;
    for (int j = threadIdx.x; j < n_kv; j += kBlock) {
        const float e = p[j] == -INFINITY ? 0.f : __expf(p[j] - s_max);
        p[j] = e;
        local_sum += e;
    }
    local_sum = warp_sum(local_sum);
    __shared__ float warp_sum_s[kBlock / 32];
    if ((threadIdx.x & 31) == 0) warp_sum_s[threadIdx.x / 32] = local_sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < kBlock / 32 ? warp_sum_s[threadIdx.x] : 0.f;
        v = warp_sum(v);
        if (threadIdx.x == 0) {
            // The sink adds to the DENOMINATOR only - it has no output slot.
            if (sinks != nullptr) v += __expf(sinks[h] - s_max);
            s_sum = v;
        }
    }
    __syncthreads();

    const float inv = s_sum > 0.f ? 1.f / s_sum : 0.f;
    for (int j = threadIdx.x; j < n_kv; j += kBlock) p[j] *= inv;
}

/// Fuse scoring, online softmax and latent reduction without storing the probability matrix.
template <class KvT, int kTile>
__global__ __launch_bounds__(kBlock) void mla_attend_k(
    const float* __restrict__ q_absorbed, const float* __restrict__ q_pe,
    const KvT* __restrict__ kv_cmpr, const kv_pe_t<KvT>* __restrict__ k_pe, const float* __restrict__ sinks,
    int kv_lora, int n_rot, int n_head, int n_tok, int n_kv_max, const int32_t* __restrict__ d_n_kv,
    const int32_t* __restrict__ q_pos, const int32_t* __restrict__ kv_pos, int causal_window,
    float kq_scale, float* __restrict__ latent) {
    const int n_kv = d_n_kv != nullptr ? min((int) *d_n_kv, n_kv_max) : n_kv_max;
    const int hi = (int) blockIdx.x;
    const int h = hi / n_tok, i = hi % n_tok;
    if (h >= n_head) return;

    extern __shared__ float sm[];
    float* qs = sm;                 // the absorbed query, read once per block instead of once per key
    float* qps = qs + kv_lora;      // and its rope half
    float* sc = qps + n_rot;        // one tile of scores
    __shared__ float m_run_s, den_s, scale_s;

    const float* qa = q_absorbed + ((long long) h * n_tok + i) * kv_lora;
    const float* qp = q_pe + ((long long) i * n_head + h) * n_rot;
    for (int d = threadIdx.x; d < kv_lora; d += kBlock) qs[d] = qa[d];
    for (int d = threadIdx.x; d < n_rot; d += kBlock) qps[d] = qp[d];
    if (threadIdx.x == 0) {
        m_run_s = sinks != nullptr ? sinks[h] : -INFINITY;
        den_s = sinks != nullptr ? 1.0f : 0.0f;
    }
    __syncthreads();

    const int pos_i = q_pos[i];
    const int lane = (int) (threadIdx.x & 31), wp = (int) (threadIdx.x >> 5);
    constexpr int kWarps = kBlock / 32;
    constexpr int kPerThread = 4;   // kv_lora <= kPerThread * kBlock
    float o[kPerThread] = {0.f, 0.f, 0.f, 0.f};

    for (int t0 = 0; t0 < n_kv; t0 += kTile) {
        const int nt = min(kTile, n_kv - t0);
        // ---- scores: a WARP to a key, each lane a slice of the dot.
        for (int jj = wp; jj < nt; jj += kWarps) {
            const int j = t0 + jj;
            const int pos_j = kv_pos[j];
            // Causal, plus the window when one is given. `causal_window` counts the positions a query may
            // see INCLUDING itself, so 512 permits a lookback of 511 - which is what is_masked_swa does
            // with p1 - p0 >= n_swa.
            const bool masked = pos_j > pos_i || (causal_window > 0 && pos_i - pos_j >= causal_window);
            float acc = 0.f;
            if (!masked) {
                const KvT* kc = kv_row(kv_cmpr, (long long) j, kv_lora);
                for (int d = lane; d < kv_lora; d += 32) acc += qs[d] * kv_lat(kc, d, kv_lora);
                const kv_pe_t<KvT>* kp = k_pe + (long long) j * n_rot;
                for (int d = lane; d < n_rot; d += 32) acc += qps[d] * kv_at(kp, d);
                acc = warp_sum(acc) * kq_scale;
            } else {
                acc = -INFINITY;
            }
            if (lane == 0) sc[jj] = acc;
        }
        __syncthreads();
        // ---- online softmax over this tile: one warp does the two reductions.
        if (threadIdx.x < 32) {
            float m = -INFINITY;
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, sc[j]);
            m = warp_max_f(m);
            const float m_new = fmaxf(m_run_s, m);
            // Everything masked so far: no rescale, no contribution, and no inf - inf.
            const float scale = (m_run_s == -INFINITY || m_new == -INFINITY) ? 1.0f : __expf(m_run_s - m_new);
            float sum = 0.f;
            for (int j = lane; j < nt; j += 32) {
                const float e = (sc[j] == -INFINITY || m_new == -INFINITY) ? 0.f : __expf(sc[j] - m_new);
                sc[j] = e;
                sum += e;
            }
            sum = warp_sum(sum);
            if (lane == 0) {
                den_s = den_s * scale + sum;
                m_run_s = m_new;
                scale_s = scale;
            }
        }
        __syncthreads();
        // ---- and the weighted sum, straight into registers.
        const float scale = scale_s;
#pragma unroll
        for (int r = 0; r < kPerThread; ++r) o[r] *= scale;
        for (int jj = 0; jj < nt; ++jj) {
            const float p = sc[jj];
            if (p == 0.f) continue;
            const KvT* kc = kv_row(kv_cmpr, (long long) (t0 + jj), kv_lora);
#pragma unroll
            for (int r = 0; r < kPerThread; ++r) {
                const int d = (int) threadIdx.x + r * kBlock;
                if (d < kv_lora) o[r] += p * kv_lat(kc, d, kv_lora);
            }
        }
        __syncthreads();
    }

    const float inv = den_s > 0.f ? 1.f / den_s : 0.f;
    float* out = latent + ((long long) h * n_tok + i) * kv_lora;
#pragma unroll
    for (int r = 0; r < kPerThread; ++r) {
        const int d = (int) threadIdx.x + r * kBlock;
        if (d < kv_lora) out[d] = o[r] * inv;
    }
}

/// Split the KV range across blocks and merge their partial softmax reductions.
template <class KvT, int kTile>
__global__ __launch_bounds__(kBlock) void mla_attend_split_k(
    const float* __restrict__ q_absorbed, const float* __restrict__ q_pe,
    const KvT* __restrict__ kv_cmpr, const kv_pe_t<KvT>* __restrict__ k_pe, int kv_lora, int n_rot, int n_head,
    int n_tok, int n_kv_max, int n_split, const int32_t* __restrict__ d_n_kv,
    const int32_t* __restrict__ q_pos, const int32_t* __restrict__ kv_pos, int causal_window,
    float kq_scale, float* __restrict__ part, float* __restrict__ pmd,
    const uint32_t* __restrict__ sel_mask, int mask_words) {
    const int n_kv = d_n_kv != nullptr ? min((int) *d_n_kv, n_kv_max) : n_kv_max;
    const int bi = (int) blockIdx.x;
    const int s = bi % n_split;
    const int hi = bi / n_split;
    const int h = hi / n_tok, i = hi % n_tok;
    if (h >= n_head) return;

    // Contiguous slices of the LIVE range, so a short sequence leaves the tail chunks empty instead of
    // interleaving and reading the cache with a stride.
    const int per = (n_kv + n_split - 1) / n_split;
    const int begin = s * per;
    const int end = min(n_kv, begin + per);
    const long long pm = ((long long) hi * n_split + s) * 2;
    if (begin >= end) {
        if (threadIdx.x == 0) {
            pmd[pm] = -INFINITY;
            pmd[pm + 1] = 0.f;
        }
        return;
    }

    extern __shared__ float sm[];
    float* qs = sm;                 // the absorbed query, read once per block instead of once per key
    float* qps = qs + kv_lora;      // and its rope half
    float* sc = qps + n_rot;        // one tile of scores
    __shared__ float m_run_s, den_s, scale_s;

    const float* qa = q_absorbed + ((long long) h * n_tok + i) * kv_lora;
    const float* qp = q_pe + ((long long) i * n_head + h) * n_rot;
    for (int d = threadIdx.x; d < kv_lora; d += kBlock) qs[d] = qa[d];
    for (int d = threadIdx.x; d < n_rot; d += kBlock) qps[d] = qp[d];
    if (threadIdx.x == 0) {
        // No sink: this is a PARTIAL, and the sink belongs to the whole row. See the note above.
        m_run_s = -INFINITY;
        den_s = 0.f;
    }
    __syncthreads();

    const int pos_i = q_pos[i];
    const int lane = (int) (threadIdx.x & 31), wp = (int) (threadIdx.x >> 5);
    constexpr int kWarps = kBlock / 32;
    constexpr int kPerThread = 4;   // kv_lora <= kPerThread * kBlock
    float o[kPerThread] = {0.f, 0.f, 0.f, 0.f};

    for (int t0 = begin; t0 < end; t0 += kTile) {
        const int nt = min(kTile, end - t0);
        // ---- scores: a WARP to a key, each lane a slice of the dot.
        for (int jj = wp; jj < nt; jj += kWarps) {
            const int j = t0 + jj;
            const int pos_j = kv_pos[j];
            const bool masked = pos_j > pos_i || (causal_window > 0 && pos_i - pos_j >= causal_window) ||
                (sel_mask != nullptr && !((sel_mask[(long long) i * mask_words + (j >> 5)] >> (j & 31)) & 1u));
            float acc = 0.f;
            if (!masked) {
                const KvT* kc = kv_row(kv_cmpr, (long long) j, kv_lora);
                for (int d = lane; d < kv_lora; d += 32) acc += qs[d] * kv_lat(kc, d, kv_lora);
                const kv_pe_t<KvT>* kp = k_pe + (long long) j * n_rot;
                for (int d = lane; d < n_rot; d += 32) acc += qps[d] * kv_at(kp, d);
                acc = warp_sum(acc) * kq_scale;
            } else {
                acc = -INFINITY;
            }
            if (lane == 0) sc[jj] = acc;
        }
        __syncthreads();
        // ---- online softmax over this tile: one warp does the two reductions.
        if (threadIdx.x < 32) {
            float m = -INFINITY;
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, sc[j]);
            m = warp_max_f(m);
            const float m_new = fmaxf(m_run_s, m);
            const float scale = (m_run_s == -INFINITY || m_new == -INFINITY) ? 1.0f : __expf(m_run_s - m_new);
            float sum = 0.f;
            for (int j = lane; j < nt; j += 32) {
                const float e = (sc[j] == -INFINITY || m_new == -INFINITY) ? 0.f : __expf(sc[j] - m_new);
                sc[j] = e;
                sum += e;
            }
            sum = warp_sum(sum);
            if (lane == 0) {
                den_s = den_s * scale + sum;
                m_run_s = m_new;
                scale_s = scale;
            }
        }
        __syncthreads();
        // ---- and the weighted sum, straight into registers.
        const float scale = scale_s;
#pragma unroll
        for (int r = 0; r < kPerThread; ++r) o[r] *= scale;
        for (int jj = 0; jj < nt; ++jj) {
            const float p = sc[jj];
            if (p == 0.f) continue;
            const KvT* kc = kv_row(kv_cmpr, (long long) (t0 + jj), kv_lora);
#pragma unroll
            for (int r = 0; r < kPerThread; ++r) {
                const int d = (int) threadIdx.x + r * kBlock;
                if (d < kv_lora) o[r] += p * kv_lat(kc, d, kv_lora);
            }
        }
        __syncthreads();
    }

    // UNNORMALISED, and with this chunk's own max: dividing here would throw away what the merge needs.
    if (threadIdx.x == 0) {
        pmd[pm] = m_run_s;
        pmd[pm + 1] = den_s;
    }
    if (m_run_s == -INFINITY) return;   // every key masked; the merge skips it and never reads `part`
    float* out = part + ((long long) hi * n_split + s) * kv_lora;
#pragma unroll
    for (int r = 0; r < kPerThread; ++r) {
        const int d = (int) threadIdx.x + r * kBlock;
        if (d < kv_lora) out[d] = o[r];
    }
}

/// Group heads within a block to share reads of the latent tile.
template <class KvT, int kTile, int kG>
__global__ __launch_bounds__(kBlock) void mla_attend_group_k(
    const float* __restrict__ q_absorbed, const float* __restrict__ q_pe,
    const KvT* __restrict__ kv_cmpr, const kv_pe_t<KvT>* __restrict__ k_pe, int kv_lora, int n_rot, int n_head,
    int n_tok, int n_kv_max, int n_split, const int32_t* __restrict__ d_n_kv,
    const int32_t* __restrict__ q_pos, const int32_t* __restrict__ kv_pos, int causal_window,
    float kq_scale, float* __restrict__ part, float* __restrict__ pmd,
    const uint32_t* __restrict__ sel_mask, int mask_words) {
    const int n_kv = d_n_kv != nullptr ? min((int) *d_n_kv, n_kv_max) : n_kv_max;
    const int bi = (int) blockIdx.x;
    const int s = bi % n_split;
    const int gi = bi / n_split;                  // (head group, token)
    const int grp = gi / n_tok, i = gi % n_tok;
    const int h0 = grp * kG;
    if (h0 >= n_head) return;

    const int per = (n_kv + n_split - 1) / n_split;
    const int begin = s * per;
    const int end = min(n_kv, begin + per);
    if (begin >= end) {
        if (threadIdx.x < kG) {
            const int h = h0 + (int) threadIdx.x;
            if (h < n_head) {
                const long long pm = ((long long) (h * n_tok + i) * n_split + s) * 2;
                pmd[pm] = -INFINITY;
                pmd[pm + 1] = 0.f;
            }
        }
        return;
    }

    extern __shared__ float sm[];
    float* qs = sm;                               // kG x (kv_lora + n_rot): the group's queries
    float* sc = qs + (std::size_t) kG * (kv_lora + n_rot);   // kG x kTile: their scores
    __shared__ float m_run_s[kG], den_s[kG], scale_s[kG];

    for (int g = 0; g < kG; ++g) {
        const int h = h0 + g;
        if (h >= n_head) break;
        const float* qa = q_absorbed + ((long long) h * n_tok + i) * kv_lora;
        const float* qp = q_pe + ((long long) i * n_head + h) * n_rot;
        float* dst = qs + (std::size_t) g * (kv_lora + n_rot);
        for (int d = threadIdx.x; d < kv_lora; d += kBlock) dst[d] = qa[d];
        for (int d = threadIdx.x; d < n_rot; d += kBlock) dst[kv_lora + d] = qp[d];
    }
    if (threadIdx.x < kG) {
        m_run_s[threadIdx.x] = -INFINITY;         // no sink: this is a partial, the merge folds it in
        den_s[threadIdx.x] = 0.f;
    }
    __syncthreads();

    const int pos_i = q_pos[i];
    const int lane = (int) (threadIdx.x & 31), wp = (int) (threadIdx.x >> 5);
    constexpr int kWarps = kBlock / 32;
    constexpr int kPerThread = 4;                 // kv_lora <= kPerThread * kBlock
    constexpr int kMaxLane = 18;                  // (kv_lora + n_rot) / 32, rounded up, at 576
    float o[kG][kPerThread] = {};

    for (int t0 = begin; t0 < end; t0 += kTile) {
        const int nt = min(kTile, end - t0);
        // ---- scores: a WARP owns one key, holds it in registers, and dots it against ALL kG queries.
        for (int jj = wp; jj < nt; jj += kWarps) {
            const int j = t0 + jj;
            const int pos_j = kv_pos[j];
            const bool masked = pos_j > pos_i || (causal_window > 0 && pos_i - pos_j >= causal_window) ||
                (sel_mask != nullptr && !((sel_mask[(long long) i * mask_words + (j >> 5)] >> (j & 31)) & 1u));
            if (masked) {
                if (lane == 0)
                    for (int g = 0; g < kG; ++g) sc[(std::size_t) g * kTile + jj] = -INFINITY;
                continue;
            }
            // ONE read of this key, reused kG times. `kv_cmpr` then `k_pe`, in the queries' own order.
            float kr[kMaxLane];
            const KvT* kc = kv_row(kv_cmpr, (long long) j, kv_lora);
            const kv_pe_t<KvT>* kp = k_pe + (long long) j * n_rot;
            const int ntot = kv_lora + n_rot;
#pragma unroll
            for (int r = 0; r < kMaxLane; ++r) {
                const int d = lane + r * 32;
                kr[r] = d < kv_lora ? kv_lat(kc, d, kv_lora) : (d < ntot ? kv_at(kp, d - kv_lora) : 0.f);
            }
            for (int g = 0; g < kG; ++g) {
                if (h0 + g >= n_head) break;
                const float* q = qs + (std::size_t) g * ntot;
                float acc = 0.f;
#pragma unroll
                for (int r = 0; r < kMaxLane; ++r) {
                    const int d = lane + r * 32;
                    if (d < ntot) acc += q[d] * kr[r];
                }
                acc = warp_sum(acc) * kq_scale;
                if (lane == 0) sc[(std::size_t) g * kTile + jj] = acc;
            }
        }
        __syncthreads();
        // ---- online softmax, one warp a head.
        if (wp < kG && h0 + wp < n_head) {
            float* row = sc + (std::size_t) wp * kTile;
            float m = -INFINITY;
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, row[j]);
            m = warp_max_f(m);
            const float m_old = m_run_s[wp];
            const float m_new = fmaxf(m_old, m);
            const float scale = (m_old == -INFINITY || m_new == -INFINITY) ? 1.0f : __expf(m_old - m_new);
            float sum = 0.f;
            for (int j = lane; j < nt; j += 32) {
                const float e = (row[j] == -INFINITY || m_new == -INFINITY) ? 0.f : __expf(row[j] - m_new);
                row[j] = e;
                sum += e;
            }
            sum = warp_sum(sum);
            if (lane == 0) {
                den_s[wp] = den_s[wp] * scale + sum;
                m_run_s[wp] = m_new;
                scale_s[wp] = scale;
            }
        }
        __syncthreads();
        // ---- the weighted sum, and the SAME read of the key serves kG accumulators.
#pragma unroll
        for (int g = 0; g < kG; ++g) {
            const float sg = scale_s[g];
#pragma unroll
            for (int r = 0; r < kPerThread; ++r) o[g][r] *= sg;
        }
        for (int jj = 0; jj < nt; ++jj) {
            bool any_p = false;
#pragma unroll
            for (int g = 0; g < kG; ++g)
                if (sc[(std::size_t) g * kTile + jj] != 0.f) any_p = true;
            if (!any_p) continue;
            const KvT* kc = kv_row(kv_cmpr, (long long) (t0 + jj), kv_lora);
#pragma unroll
            for (int r = 0; r < kPerThread; ++r) {
                const int d = (int) threadIdx.x + r * kBlock;
                if (d >= kv_lora) continue;
                const float kv = kv_lat(kc, d, kv_lora);
#pragma unroll
                for (int g = 0; g < kG; ++g) {
                    const float p = sc[(std::size_t) g * kTile + jj];
                    if (p != 0.f) o[g][r] += p * kv;
                }
            }
        }
        __syncthreads();
    }

    for (int g = 0; g < kG; ++g) {
        const int h = h0 + g;
        if (h >= n_head) break;
        const long long hi = (long long) h * n_tok + i;
        if (threadIdx.x == 0) {
            pmd[(hi * n_split + s) * 2] = m_run_s[g];
            pmd[(hi * n_split + s) * 2 + 1] = den_s[g];
        }
        if (m_run_s[g] == -INFINITY) continue;
        float* out = part + (hi * n_split + s) * kv_lora;
#pragma unroll
        for (int r = 0; r < kPerThread; ++r) {
            const int d = (int) threadIdx.x + r * kBlock;
            if (d < kv_lora) out[d] = o[g][r];
        }
    }
}

/// The tensor-core path is Strata's own kernel: strata/kernels/mla_latent_attn.hpp, src/kernels/cuda/mla_latent_attn.cu.
constexpr int kMmaH = 32;       ///< head multiple the path serves
constexpr int kMmaTile = 16;    ///< heads one kernel block takes
constexpr int kMmaC = 64;       ///< slots of one split-chunk unit (split counts are sized with it)
constexpr int kMmaV = 512;      ///< latent width the path serves
constexpr int kMmaRot = 64;     ///< rope width the path serves

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)

/// One bit a cache slot, rounded up to a 32-bit word, a query row.
__host__ __device__ inline int sel_mask_words(int n_kv) { return (n_kv + 31) / 32; }

/// Encode selected absolute positions (or pre-mapped local slot indices when `sel_is_slots` is true)
/// as a per-query mask over cache slots.
__global__ void sel_scatter_k(const int32_t* sel_, const int32_t* kv_pos_, uint32_t* mask_, int n_sel,
                              int n_tok, int n_kv_max, int words, const int32_t* d_n_kv_,
                              const int32_t* d_n_kv_q_, bool sel_is_slots) {
    const int32_t* STRATA_PDL_RESTRICT sel = sel_;
    const int32_t* STRATA_PDL_RESTRICT kv_pos = kv_pos_;
    uint32_t* STRATA_PDL_RESTRICT mask = mask_;
    const int32_t* STRATA_PDL_RESTRICT d_n_kv = d_n_kv_;
    const int32_t* STRATA_PDL_RESTRICT d_n_kv_q = d_n_kv_q_;   // MlaPerQuery::n_kv, or null
    pdl_trigger();
    pdl_wait();
    const int n_kv = d_n_kv_q != nullptr ? min((int) d_n_kv_q[blockIdx.x], n_kv_max)
                                         : d_n_kv != nullptr ? min((int) *d_n_kv, n_kv_max) : n_kv_max;
    // Clear the query mask before setting any bits within the block.
    const int i = (int) blockIdx.x;                      // the query
    uint32_t* row = mask + (long long) i * words;
    for (int w = (int) threadIdx.x; w < words; w += (int) blockDim.x) row[w] = 0u;
    __syncthreads();
    // Read each query's selection from contiguous memory.
    for (int t = (int) threadIdx.x; t < n_sel; t += (int) blockDim.x) {
        const int32_t val = sel[(long long) i * n_sel + t];
        if (val < 0) continue;                           // a padding slot in a row shorter than n_sel
        int slot = -1;
        if (sel_is_slots) {
            if (val < n_kv) slot = val;
        } else {
            slot = val < n_kv && kv_pos[val] == val ? val : -1;
            if (slot < 0)
                for (int j = 0; j < n_kv; ++j)
                    if (kv_pos[j] == val) { slot = j; break; }
        }
        if (slot >= 0) atomicOr(&row[slot >> 5], 1u << (slot & 31));
    }
}

/// Gather selected cache slots directly. A negative slot marks an invalid entry.
__global__ void sel_slots_k(const int32_t* sel_, const int32_t* kv_pos_, int32_t* slots_, int n_sel,
                            int n_tok, int n_kv_max, const int32_t* d_n_kv_, const int32_t* d_n_kv_q_) {
    const int32_t* STRATA_PDL_RESTRICT sel = sel_;
    const int32_t* STRATA_PDL_RESTRICT kv_pos = kv_pos_;
    int32_t* STRATA_PDL_RESTRICT slots = slots_;
    const int32_t* STRATA_PDL_RESTRICT d_n_kv = d_n_kv_;
    const int32_t* STRATA_PDL_RESTRICT d_n_kv_q = d_n_kv_q_;   // MlaPerQuery::n_kv, or null
    pdl_trigger();
    pdl_wait();
    const int n_kv_all = d_n_kv != nullptr ? min((int) *d_n_kv, n_kv_max) : n_kv_max;
    const long long n = (long long) n_sel * n_tok;
    for (long long x = (long long) blockIdx.x * blockDim.x + threadIdx.x; x < n;
         x += (long long) gridDim.x * blockDim.x) {
        const int n_kv = d_n_kv_q != nullptr ? d_n_kv_q[x / n_sel] : n_kv_all;
        const int32_t pos = sel[x];
        int slot = -1;
        if (pos >= 0) {
            // Same two-step as `sel_scatter_k`: the fast path for a cache filled in order, the search for
            // one that was ever rebased.
            if (pos < n_kv && kv_pos[pos] == pos) {
                slot = pos;
            } else {
                for (int j = 0; j < n_kv; ++j)
                    if (kv_pos[j] == pos) { slot = j; break; }
            }
        }
        slots[x] = (int32_t) slot;
    }
}

inline void sel_slots(const int32_t* sel, int n_sel, int n_tok, const int32_t* kv_pos, int n_kv,
                      int32_t* slots, void* stream, const int32_t* d_n_kv,
                      const int32_t* d_n_kv_q = nullptr) {
    launch_pdl(sel_slots_k, grid_for((long long) n_sel * n_tok), kBlock,
               0, static_cast<cudaStream_t>(stream), sel, kv_pos, slots, n_sel, n_tok, n_kv, d_n_kv,
               d_n_kv_q);
}

inline void sel_scatter(const int32_t* sel, int n_sel, int n_tok, const int32_t* kv_pos, int n_kv,
                        uint32_t* mask, int words, void* stream, const int32_t* d_n_kv,
                        const int32_t* d_n_kv_q = nullptr, bool sel_is_slots = false) {
    launch_pdl(sel_scatter_k, dim3((unsigned) n_tok), kBlock, 0, static_cast<cudaStream_t>(stream),
               sel, kv_pos, mask, n_sel, n_tok, n_kv, words, d_n_kv, d_n_kv_q, sel_is_slots);
}

#endif  // !HIP

/// The S partials of one (head, token) into one latent row, and the sink in exactly once.
///
/// M = max(sink, max_s m_s); den = exp(sink - M) + sum_s den_s * exp(m_s - M); out = sum_s o_s * exp(m_s - M) / den.
__global__ __launch_bounds__(kBlock) void mla_merge_k(const float* part_,
                                                      const float* pmd_,
                                                      const float* sinks_, int kv_lora,
                                                      int n_head, int n_tok, int n_split,
                                                      float* latent_) {
    const float* STRATA_PDL_RESTRICT part = part_;
    const float* STRATA_PDL_RESTRICT pmd = pmd_;
    const float* STRATA_PDL_RESTRICT sinks = sinks_;
    float* STRATA_PDL_RESTRICT latent = latent_;
    pdl_trigger();
    pdl_wait();
    const int hi = (int) blockIdx.x;
    const int h = hi / n_tok;
    if (h >= n_head) return;
    const float* md = pmd + (long long) hi * n_split * 2;

    // Merge chunk maxima and denominators before normalizing the weighted values.
    __shared__ float inv_s;
    __shared__ float w_s[kMaxSplit];   // exp(m_s - M) a chunk, 0 for one with nothing in it
    if (threadIdx.x < 32) {
        const int lane = (int) threadIdx.x;
        float m = -INFINITY;
        for (int s = lane; s < n_split; s += 32) m = fmaxf(m, md[(long long) s * 2]);
        m = warp_max_f(m);
        // Fold the sink into the max BEFORE exponentiating.
        if (sinks != nullptr) m = fmaxf(m, sinks[h]);
        float den = 0.f;
        for (int s = lane; s < n_split; s += 32) {
            const float ms = md[(long long) s * 2];
            const float w = (ms == -INFINITY || m == -INFINITY) ? 0.f : __expf(ms - m);
            w_s[s] = w;
            den += md[(long long) s * 2 + 1] * w;
        }
        den = warp_sum(den);
        if (lane == 0) {
            // The sink adds to the DENOMINATOR only - it has no output slot.
            if (sinks != nullptr && m != -INFINITY) den += __expf(sinks[h] - m);
            inv_s = den > 0.f ? 1.f / den : 0.f;
        }
    }
    __syncthreads();
    const float inv = inv_s;
    const long long base = (long long) hi * n_split * kv_lora;
    float* out = latent + (long long) hi * kv_lora;
    // Two floats a lane a chunk, so the n_split loads of one output pair are independent and their latency
    // overlaps. kv_lora is 512 on every model this path serves; the scalar form is here for any other.
    if ((kv_lora & 1) == 0) {
        for (int d2 = (int) threadIdx.x; d2 < kv_lora / 2; d2 += kBlock) {
            float2 acc = make_float2(0.f, 0.f);
            for (int s = 0; s < n_split; ++s) {
                const float w = w_s[s];
                if (w == 0.f) continue;   // uniform across the block: an empty chunk is read by nobody
                const float2 v = ((const float2*) (part + base + (long long) s * kv_lora))[d2];
                acc.x += v.x * w;
                acc.y += v.y * w;
            }
            ((float2*) out)[d2] = make_float2(acc.x * inv, acc.y * inv);
        }
    } else {
        for (int d = (int) threadIdx.x; d < kv_lora; d += kBlock) {
            float acc = 0.f;
            for (int s = 0; s < n_split; ++s) {
                const float w = w_s[s];
                if (w != 0.f) acc += part[base + (long long) s * kv_lora + d] * w;
            }
            out[d] = acc * inv;
        }
    }
}

/// latent[d, (h, i)] = sum_j prob[h, i, j] * kv_cmpr[d, j], laid out per head as [kv_lora, n_tok] blocks so
/// each head's slab can go straight into a matvec.
template <class KvT>
__global__ __launch_bounds__(kBlock) void mla_weighted_v_k(const float* __restrict__ prob,
                                                           const KvT* __restrict__ kv_cmpr, int kv_lora,
                                                           int n_head, int n_tok, int n_kv_max,
                                                           int kv_stride,
                                                           const int32_t* __restrict__ d_n_kv,
                                                           float* __restrict__ latent) {
    const int n_kv = d_n_kv != nullptr ? min((int) *d_n_kv, n_kv_max) : n_kv_max;
    const long long total = (long long) kv_lora * n_tok * n_head;
    for (long long x = blockIdx.x * (long long) blockDim.x + threadIdx.x; x < total;
         x += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (x % kv_lora);
        const long long rest = x / kv_lora;
        const int i = (int) (rest % n_tok);
        const int h = (int) (rest / n_tok);
        const float* p = prob + ((long long) h * n_tok + i) * kv_stride;
        float acc = 0.f;
        for (int j = 0; j < n_kv; ++j) acc += p[j] * kv_lat(kv_row(kv_cmpr, (long long) j, kv_lora), d, kv_lora);
        latent[x] = acc;
    }
}

/// out[i * v_head * n_head + h * v_head + e] = src[(h, i) block][e]: scatter each head's matvec result into
/// the token-major, head-consecutive layout attn_kqv has.

/// More heads per block share a latent read but reduce the number of independent blocks.
int mla_head_group(int n_head) {
    static const int want = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ATTN_HEADS");
        return v != nullptr ? std::atoi(v) : -1;
    }();
    const int g = want > 0 ? want : 1;   // MEASURED SLOWER at 2, 4 and 8; see the kernel comment
    if (g <= 1 || n_head % g != 0) return 1;
    return g == 2 || g == 4 || g == 8 ? g : 1;
}

/// Choose the split count from available SMs and the number of attention heads.
int mla_splits(int n_head, int n_tok, int n_kv_reserved, int head_group = 1) {
    if (mat_decode_equivalent() && n_tok <= 8) n_tok = 1;
    static const int override_to = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ATTN_SPLIT");
        return v != nullptr ? std::atoi(v) : -1;
    }();
    if (override_to >= 1) return override_to < kMaxSplit ? override_to : kMaxSplit;
    const int sms = strata::hy4_flash::own::sm_count();
    const long long rows = (long long) ((n_head + head_group - 1) / head_group) * n_tok;
    if (rows <= 0) return 1;
    const long long want = 13ll * sms;
    long long sp = (want + rows - 1) / rows;
    // A short final tile needs only the keys remaining in the chunk.
    const long long by_chunk = (n_kv_reserved + kAttnMinChunk - 1) / kAttnMinChunk;
    if (sp > by_chunk) sp = by_chunk;
    if (sp > kMaxSplit) sp = kMaxSplit;
    return sp < 1 ? 1 : (int) sp;
}

int mla_sm_count() {
    const int sms = strata::hy4_flash::own::sm_count();
    return sms;
}

/// Decode planes: the device's per-block shared-memory limit decides, as it did for the replaced kernel (two planes need 121,344 bytes, which the 99 KB parts - Ada,
/// consumer Blackwell, Ampere GA10x - do not have); cached per calling thread, refreshed when the thread changes device.
int mla_decode_planes() {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static thread_local int cached_device = -1, planes = 2;
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess && device != cached_device) {
        int bytes = 0;
        if (cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess) {
            planes = bytes >= 121344 ? 2 : 1;
            cached_device = device;
        }
    }
    return planes;
#else
    return 2;
#endif
}

/// Operand planes of the tensor-core kernel: 1 = every fp32 operand rounded to fp16, 2 = hi + lo split (about fp32 products).  Prompts (more than kGemmT tokens)
/// take 1 plane, decode and verify windows mla_decode_planes().  STRATA_HY4_FLASH_ATTN_MMA_PREC forces both (1..3; 3 behaves as 2),
/// STRATA_HY4_FLASH_ATTN_MMA_PREC_PREFILL sets the prompt value.
int mla_mma_prec(int n_tok) {
    static const int want = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ATTN_MMA_PREC");
        const int n = v != nullptr ? std::atoi(v) : 0;
        return n >= 1 && n <= 3 ? n : 0;
    }();
    if (want != 0) return want;
    static const int prompt = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ATTN_MMA_PREC_PREFILL");
        const int n = v != nullptr ? std::atoi(v) : 0;
        return n >= 1 && n <= 3 ? n : 1;
    }();
    return n_tok > kGemmT ? prompt : mla_decode_planes();
}

/// The tensor-core path serves the 512 + 64 geometry with a multiple of 32 heads.
bool mla_mma_usable(int kv_lora, int n_rot, int n_head, bool kv_fp16) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) kv_lora;
    (void) n_rot;
    (void) n_head;
    (void) kv_fp16;
    return false;
#else
    static const bool want = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ATTN_MMA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool sm80 = strata::hy4_flash::own::compute_major() >= 8;   // per device, not the first one asked
    return want && sm80 && kv_fp16 && kv_lora == kMmaV && n_rot == kMmaRot && n_head % kMmaH == 0;
#endif
}

/// Size splits for the number of heads processed per tensor-core block.
/// sel_cap > 0: a gathered selection of up to that many slots (the chunk count follows the selection, not the reserved cache).
int mla_mma_splits(int n_head, int n_tok, int n_kv_reserved, int sel_cap = 0) {
    if (mat_decode_equivalent() && n_tok <= 8) n_tok = 1;
    static const int override_to = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_ATTN_SPLIT");
        return v != nullptr ? std::atoi(v) : -1;
    }();
    if (override_to >= 1) return override_to < kMaxSplit ? override_to : kMaxSplit;
    // The planner of Strata's kernel (wave-aware, sized from the reserved length).  One assumption for sizing and for launching, whatever the cache format and plane
    // count of the call: the split count only has to be the same in mla_attention_scratch_bytes and in the launch (it is passed to the kernel explicitly).
    return std::min(kMaxSplit,
                    std::max(1, strata::kernels::mla_latent_suggest_splits(
                        n_head, n_tok, sel_cap > 0 ? sel_cap : n_kv_reserved,
                        strata::kernels::MlaCacheType::kF16,
                        strata::kernels::MlaPrecision::kTcFast, false)));
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)

template <class KvT>
constexpr int kv_legacy_fmt_id() {
    if constexpr (std::is_same<KvT, float>::value) return own::kMlaLegacyF32;
    else if constexpr (std::is_same<KvT, __half>::value) return own::kMlaLegacyF16;
    else if constexpr (std::is_same<KvT, KvQ8>::value) return own::kMlaLegacyQ8_0;
    else if constexpr (std::is_same<KvT, KvQ4>::value) return own::kMlaLegacyQ4_0;
    else return -1;
}

/// One call of Strata's mla_latent_attn partial kernel: per (head, query, split) the unnormalised weighted latent sum and (max, denominator), in the
/// layout mla_merge_k reads.  The reserved length `max_kv` sizes the chunks, never the live length, so a captured graph keeps its grid.
template <class KvT>
void mma_launch(int prec, int max_kv, const float* q_absorbed, const float* q_pe, const KvT* kv_cmpr, const kv_pe_t<KvT>* k_pe, int kv_lora, int n_rot,
                int n_head, int n_tok, int n_kv, int n_split, const int32_t* d_n_kv, const int32_t* q_pos, const int32_t* kv_pos,
                int causal_window, float kq_scale, float* part, float* pmd, void* stream, const uint32_t* sel_mask, int mask_words,
                const int32_t* sel_slots, int n_sel, bool per_query) {
    namespace sk = strata::kernels;
    sk::MlaLatentArgs a;
    a.n_head = n_head; a.n_tok = n_tok; a.R = kv_lora; a.P = n_rot; a.scale = kq_scale;
    a.q_abs = q_absorbed; a.qa_tok = kv_lora; a.qa_head = (int64_t) n_tok * kv_lora;
    a.q_rope = q_pe; a.qr_tok = (int64_t) n_head * n_rot; a.qr_head = n_rot;
    if constexpr (std::is_same<KvT, __half>::value) {
        a.type = sk::MlaCacheType::kF16;
        a.lat = kv_cmpr; a.lat_stride = kv_lora;
    } else if constexpr (std::is_same<KvT, KvQ8>::value) {
        a.type = sk::MlaCacheType::kQ8_0;
        a.lat = kv_cmpr; a.lat_stride = kv_lora + kv_lora / 16;
        a.lat_scales = reinterpret_cast<const char*>(kv_cmpr) + kv_lora; a.scale_stride = (kv_lora + kv_lora / 16) / 2;
    } else if constexpr (std::is_same<KvT, KvQ5>::value) {
        const int rb = kv_lora / 2 + kv_lora / 8 + kv_lora / 16;
        a.type = sk::MlaCacheType::kQ5_0;
        a.lat = kv_cmpr; a.lat_stride = rb;
        a.lat_scales = reinterpret_cast<const char*>(kv_cmpr) + kv_lora / 2 + kv_lora / 8; a.scale_stride = rb / 2;
    } else if constexpr (std::is_same<KvT, KvQ4>::value) {
        const int rb = kv_lora / 2 + kv_lora / 16;
        a.type = sk::MlaCacheType::kQ4_0;
        a.lat = kv_cmpr; a.lat_stride = rb;
        a.lat_scales = reinterpret_cast<const char*>(kv_cmpr) + kv_lora / 2; a.scale_stride = rb / 2;
    } else if constexpr (std::is_same<KvT, KvNvfp4>::value) {
        const int rb = kv_lora / 2 + kv_lora / 16;
        a.type = sk::MlaCacheType::kNvfp4;
        a.lat = kv_cmpr; a.lat_stride = rb;
        a.lat_scales = reinterpret_cast<const char*>(kv_cmpr) + kv_lora / 2; a.scale_stride = rb / 2;
    } else {
        throw std::runtime_error("mla_attention: the tensor-core kernel serves FP16, Q8_0, Q5_0, Q4_0 and NVFP4 latent rows only");
    }
    a.pe = k_pe; a.pe_stride = n_rot;
    a.n_kv = n_kv;
    if (d_n_kv != nullptr) { a.n_kv_dev = d_n_kv; a.n_kv_dev_stride = per_query ? 1 : 0; }
    a.n_kv_cap_by_qpos = mat_decode_equivalent() && n_tok <= 8;
    a.kv_pos = kv_pos; a.q_pos = q_pos; a.window = causal_window;
    a.max_kv = max_kv;
    a.sel = sel_slots; a.n_sel = n_sel; a.sel_tok = n_sel;
    a.sel_mask = sel_mask; a.mask_words = mask_words;
    a.part = part; a.pmd = pmd;
    a.n_split = n_split;
    a.bit_exact_per_query = per_query;
    a.precision = prec <= 1 ? sk::MlaPrecision::kTcFast : sk::MlaPrecision::kTcSplit;
    a.use_pdl = strata::kernels::pdl_scope();
    const cudaError_t e = sk::mla_latent_attn_partials(a, static_cast<cudaStream_t>(stream));
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("mla_attention: mla_latent_attn_partials failed: ") + cudaGetErrorString(e));
}

#endif  // !HIP

}  // namespace

namespace {

/// STRATA_HY4_FLASH_FUSED_ATTN: 0 takes the split path, which is what the fused kernel is compared against.
inline bool attn_fused_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_FUSED_ATTN");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return v;
}

/// STRATA_HY4_FLASH_FUSED_CHECK=1: run the two-pass kernels beside the fused one and compare.
inline bool attn_fused_check() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_FUSED_CHECK");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

/// STRATA_HY4_FLASH_ATTN_GATHER selects gathered slots or a bitmask scan.
inline int attn_gather() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_ATTN_GATHER");
        return e == nullptr || std::atoi(e) != 0 ? 1 : 0;
    }();
    return v;
}

/// Skip tiles invisible to all queries unless explicitly disabled.
inline int attn_skip_empty() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_ATTN_SKIP");
        return e == nullptr || std::atoi(e) != 0 ? 1 : 0;
    }();
    return v;
}

/// Reserve the probability matrix only for attention paths that materialize it.
inline bool attn_prob_needed(int kv_lora) {
    return !(attn_fused_on() && kv_lora <= 4 * kBlock) || attn_fused_check();
}

}  // namespace

std::size_t mla_attention_scratch_bytes(int kv_lora, int v_head, int n_head, int n_tok, int n_kv,
                                       int max_sel, bool per_query) {
    if (n_tok <= 0 || n_kv <= 0) return 0;
    const std::size_t f = sizeof(float);
    std::size_t b = 0;
    if (attn_prob_needed(kv_lora))
        b += (std::size_t) n_head * n_tok * n_kv * f;    // prob
    b += (std::size_t) kv_lora * n_tok * n_head * f;     // latent
    b += (std::size_t) v_head * n_tok * n_head * f;      // every head's v_mla result, scattered in one go
    b += (std::size_t) n_head * n_tok * own::act_size(kv_lora, 1);   // their Q8_1 staging
    // Reserve a per-query bitmask over cache slots only when sparse selection can use the bitmask path
    // (the default gathered tensor-core path uses sel_list and never allocates sel_mask).
    const bool mma_maybe = kv_lora == kMmaV && n_head % kMmaH == 0;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    const bool leg_hmma_maybe = mma_maybe && strata::hy4_flash::own::compute_major() < 8 &&
                                own::mla_hmma_legacy_supported(kv_lora, kMmaRot, n_head, own::kMlaLegacyF16);
    const bool p61_mla_maybe  = mma_maybe && strata::hy4_flash::own::compute_major() < 8 && !leg_hmma_maybe &&
                                own::sm61_mla_supported(kv_lora, kMmaRot, n_head, own::kSm61MlaQ8_0);
    const bool p60_mla_maybe  = mma_maybe && strata::hy4_flash::own::compute_major() < 8 && !leg_hmma_maybe && !p61_mla_maybe &&
                                sm60::sm60_hfma2_mla_supported(kv_lora, kMmaRot, n_head, sm60::kSm60MlaQ8_0);
#else
    const bool leg_hmma_maybe = false;
    const bool p61_mla_maybe  = false;
    const bool p60_mla_maybe  = false;
#endif
    const bool tc_gather_maybe = mma_maybe && (strata::hy4_flash::own::compute_major() >= 8 || leg_hmma_maybe || p61_mla_maybe || p60_mla_maybe);
    const bool bitmask_needed = max_sel > 0 && !(tc_gather_maybe && attn_gather() != 0);
    if (bitmask_needed)
        b += (std::size_t) n_tok * sel_mask_words(n_kv) * sizeof(uint32_t);
    // and the gathered path's slot list, one int a selected cell a query.
    if (max_sel > 0) b += (std::size_t) n_tok * max_sel * sizeof(int32_t);
    // Each split stores a latent sum, maximum score and softmax denominator.
    // A per-query call cuts each query's range the way a one-token call does, so it has that many chunks
    // for each of its n_tok queries - more than an n_tok call would.
    const int sp_tok = per_query ? 1 : n_tok;
    int sp = std::max(mla_splits(n_head, sp_tok, n_kv, mla_head_group(n_head)),
                      mma_maybe ? std::max(mla_mma_splits(n_head, sp_tok, n_kv), max_sel > 0 ? mla_mma_splits(n_head, sp_tok, n_kv, max_sel) : 0) : 0);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    if (leg_hmma_maybe) {
        sp = std::max(sp, own::mla_hmma_legacy_suggest_splits(n_head, sp_tok, n_kv, 0));
        if (max_sel > 0) sp = std::max(sp, own::mla_hmma_legacy_suggest_splits(n_head, sp_tok, n_kv, max_sel));
    }
    if (p61_mla_maybe) {
        sp = std::max(sp, own::sm61_mla_suggest_splits(n_head, sp_tok, n_kv, 0));
        if (max_sel > 0) sp = std::max(sp, own::sm61_mla_suggest_splits(n_head, sp_tok, n_kv, max_sel));
    }
    if (p60_mla_maybe) {
        sp = std::max(sp, sm60::sm60_hfma2_mla_suggest_splits(n_head, sp_tok, n_kv, 0));
        if (max_sel > 0) sp = std::max(sp, sm60::sm60_hfma2_mla_suggest_splits(n_head, sp_tok, n_kv, max_sel));
    }
#endif
    if (sp > 1 || mma_maybe) {
        b += (std::size_t) n_head * n_tok * sp * kv_lora * f;
        b += (std::size_t) n_head * n_tok * sp * 2 * f;
    }
    // the batched per-head wv_b product's own buffers, and ZERO at or below kMoeBatchMin tokens
    b += std::max(grouped_mmq_scratch_bytes(12, kv_lora, n_head, n_tok),
                  grouped_mmq_scratch_bytes(30, kv_lora, n_head, n_tok));
    return b + (std::size_t)n_head*n_tok*4 + 256;
}

bool mla_per_query_supported(int kv_lora, int n_rot, int n_head, bool kv_fp16, int wk_b_type, int wv_b_type) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    const bool tc_ok = mla_mma_usable(kv_lora, n_rot, n_head, kv_fp16) ||
                       own::mla_hmma_legacy_supported(kv_lora, n_rot, n_head,
                                                      kv_fp16 ? own::kMlaLegacyF16 : own::kMlaLegacyF32) ||
                       own::sm61_mla_supported(kv_lora, n_rot, n_head,
                                               kv_fp16 ? own::kSm61MlaF16 : own::kSm61MlaF32) ||
                       sm60::sm60_hfma2_mla_supported(kv_lora, n_rot, n_head,
                                                      kv_fp16 ? sm60::kSm60MlaF16 : sm60::kSm60MlaF32);
#else
    const bool tc_ok = mla_mma_usable(kv_lora, n_rot, n_head, kv_fp16);
#endif
    return attn_fused_on() && tc_ok &&
           (wk_b_type == 30 || own::mmvq_grouped_supported(wk_b_type, 1)) &&
           (wv_b_type == 30 || own::mmvq_grouped_supported(wv_b_type, 1));
}

namespace {
__global__ void per_query_meta_k(const int32_t* __restrict__ d_len, int32_t* __restrict__ n_kv,
                                 int32_t* __restrict__ head_of, int n_tok, int n_groups) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_tok) n_kv[i] = d_len[0] + i + 1;
    if (i < n_groups) head_of[i] = i / n_tok;
}
}  // namespace

void mla_per_query_meta(const int32_t* d_len, int32_t* n_kv, int32_t* head_of, int n_tok, int n_head,
                        void* stream) {
    if (d_len == nullptr || n_kv == nullptr || head_of == nullptr || n_tok < 1 || n_head < 1 || stream == nullptr)
        throw std::invalid_argument("mla_per_query_meta: device arrays, a stream and positive extents");
    const int n = std::max(n_tok, n_head * n_tok);
    per_query_meta_k<<<grid_for(n), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(d_len, n_kv, head_of, n_tok,
                                                                                    n_head * n_tok);
}

/// The body, once per cache element type. `mla_attention` below picks which.
template <class KvT>
void mla_attention_t(const float* q_absorbed, const float* q_pe, const KvT* kv_cmpr, const kv_pe_t<KvT>* k_pe,
                   const float* sinks, const void* wv_b, int wv_b_type, int kv_lora, int n_rot, int v_head,
                   int n_head, int n_tok, int n_kv, const int32_t* q_pos, const int32_t* kv_pos,
                   int causal_window, float kq_scale, float* out, void* scratch, void* stream,
                   int kv_stride, const int32_t* d_n_kv, const int32_t* sel, int n_sel, int max_sel,
                   const MlaPerQuery* pq, bool sel_is_slots = false) {
    if (q_absorbed == nullptr || q_pe == nullptr || kv_cmpr == nullptr || k_pe == nullptr || wv_b == nullptr ||
        q_pos == nullptr || kv_pos == nullptr || out == nullptr || scratch == nullptr || stream == nullptr)
        throw std::invalid_argument("mla_attention: a stream and non-null buffers");
    if (kv_lora <= 0 || n_rot <= 0 || v_head <= 0 || n_head <= 0 || n_tok <= 0 || n_kv <= 0 ||
        causal_window < 0)
        throw std::invalid_argument("mla_attention: positive extents, and a non-negative window");

    // `kv_stride` is how far apart `prob`'s rows are: the RESERVED context when the caller is going to
    // capture this, so neither the buffer nor the offsets inside it move as the sequence grows. 0 means
    // "as many as there are", which is what a one-shot caller wants.
    if (kv_stride <= 0) kv_stride = n_kv;
    if (kv_stride < n_kv) throw std::invalid_argument("mla_attention: kv_stride below n_kv");
    char* p = static_cast<char*>(scratch);
    auto take = [&p](std::size_t bytes) {
        float* at = reinterpret_cast<float*>(p);
        p += (bytes + 15) & ~(std::size_t) 15;
        return at;
    };
    // ONE kernel where there were two, unless the geometry outgrows its register budget - see mla_attend_k.
    constexpr int kTile = kAttnTile;
    const bool fused = attn_fused_on() && kv_lora <= 4 * kBlock;
    // Use tensor cores only for supported head geometry and device capabilities.
    const bool mma = fused && mla_mma_usable(kv_lora, n_rot, n_head, !std::is_same<KvT, float>::value);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    const int leg_fmt = kv_legacy_fmt_id<KvT>();
    // A2: Unlock Volta (sm_70) / Turing (sm_75) VerifyGraph & WindowGraph via per-query d_n_kv_q!
    const bool legacy_hmma = !mma && fused && leg_fmt >= 0 &&
                             own::mla_hmma_legacy_supported(kv_lora, n_rot, n_head, leg_fmt);
    // 46-7 & 46-8: Pascal sm_61 (G=8 __dp4a) & sm_60 (G=8 __hfma2) Split-K MLA with per-query d_n_kv_q!
    const int p_fmt = std::is_same<KvT, float>::value ? 0
                    : std::is_same<KvT, __half>::value ? 1
                    : std::is_same<KvT, KvQ8>::value ? 2
                    : std::is_same<KvT, KvQ4>::value ? 4 : -1;
    const bool pascal_sm61 = !mma && !legacy_hmma && fused && p_fmt >= 0 &&
                             own::sm61_mla_supported(kv_lora, n_rot, n_head, p_fmt);
    const bool pascal_sm60 = !mma && !legacy_hmma && !pascal_sm61 && fused && p_fmt >= 0 &&
                             sm60::sm60_hfma2_mla_supported(kv_lora, n_rot, n_head, p_fmt);
#else
    const bool legacy_hmma = false;
    const bool pascal_sm61 = false;
    const bool pascal_sm60 = false;
#endif
    // Sized from `kv_stride`, the reservation, because a captured graph bakes the grid; see `mla_splits`.
    const int n_group = (fused && !mma && !legacy_hmma && !pascal_sm61 && !pascal_sm60) ? mla_head_group(n_head) : 1;
    // Per-query: every query takes the chunk count and the precision of a ONE-token call, which is what
    // makes each of them that call's answer. Ampere+ MMA, Volta/Turing HMMA, and Pascal G=8 MLA all support it.
    if (pq != nullptr && (!(mma || legacy_hmma || pascal_sm61 || pascal_sm60) || pq->n_kv == nullptr || pq->head_of == nullptr ||
                          (wv_b_type != 30 && !own::mmvq_grouped_supported(wv_b_type, 1))))
        throw std::invalid_argument("mla_attention: the per-query mode needs a tensor-core or Pascal G=8 kernel, both "
                                    "device arrays and a grouped wv_b type (mla_per_query_supported)");
    const int q_tok = pq != nullptr ? 1 : n_tok;
    const int eff_sel_cap = (sel != nullptr && n_sel > 0) ? std::max(max_sel, n_sel) : 0;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    const int n_split = mma ? mla_mma_splits(n_head, q_tok, kv_stride, eff_sel_cap)
                            : (legacy_hmma ? own::mla_hmma_legacy_suggest_splits(n_head, q_tok, kv_stride, eff_sel_cap)
                                           : (pascal_sm61 ? own::sm61_mla_suggest_splits(n_head, q_tok, kv_stride, eff_sel_cap)
                                                          : (pascal_sm60 ? sm60::sm60_hfma2_mla_suggest_splits(n_head, q_tok, kv_stride, eff_sel_cap)
                                                                         : (fused ? mla_splits(n_head, n_tok, kv_stride, n_group) : 1))));
#else
    const int n_split = mma ? mla_mma_splits(n_head, q_tok, kv_stride, eff_sel_cap)
                            : (fused ? mla_splits(n_head, n_tok, kv_stride, n_group) : 1);
#endif
    const int32_t* d_n_kv_q = pq != nullptr ? pq->n_kv : nullptr;
    // Log the selected attention implementation once.
    [[maybe_unused]] static const bool said = [&] {
        std::fprintf(stderr, "hy4_flash attention: %s\n",
                     mma ? (mla_mma_prec(n_tok) <= 1 ? "tensor cores (Strata's mla_latent_attn, 16 heads a block, 1 FP16 plane)" : "tensor cores (Strata's mla_latent_attn, 16 heads a block, FP16 hi + lo planes)")
                     : legacy_hmma ? "legacy FP16 HMMA tensor cores (sm_70/sm_75 mla_hmma_legacy)"
                     : pascal_sm61 ? "Pascal sm_61 G=8 shared-KV __dp4a split-K MLA (46-7)"
                     : pascal_sm60 ? "Pascal sm_60 GP100 G=8 shared-KV __hfma2 split-K MLA (46-8)"
                     : fused ? "the scalar split-KV kernel"
                             : "the two-pass scalar kernels");
        return true;
    }();

    // Tensor-core and scalar split-KV paths both consume sparse selections via sel_list / sel_mask.
    if (sel != nullptr && n_sel > 0 && !mma && !fused)
        throw std::runtime_error(
            "mla_attention: this block is sparse (the compressed indexer selected its keys) but neither "
            "the tensor-core kernel nor the fused split-KV kernel was chosen. Leave STRATA_HY4_FLASH_FUSED_ATTN "
            "at its default, or set STRATA_HY4_FLASH_INDEXER=0 to accept dense sparse blocks.");

    const std::size_t f = sizeof(float);
    // Fused attention does not materialize probabilities.
    float* prob = attn_prob_needed(kv_lora)
                      ? take((std::size_t) n_head * n_tok * kv_stride * f)
                      : nullptr;
    float* latent = take((std::size_t) kv_lora * n_tok * n_head * f);
    float* head_out = take((std::size_t) v_head * n_tok * n_head * f);
    // Allocate sel_mask only for the bitmask path (gathered tensor-core sparse attention uses sel_list only,
    // allowing scratch to be sized by visible window rather than full kv_stride).
    const bool gathered = sel != nullptr && n_sel > 0 && (mma || legacy_hmma || pascal_sm61 || pascal_sm60) && max_sel > 0 && attn_gather() != 0;
    const int mask_words = (!gathered && sel != nullptr && n_sel > 0) ? sel_mask_words(kv_stride) : 0;
    uint32_t* sel_mask = mask_words > 0
                             ? (uint32_t*) take((std::size_t) n_tok * mask_words * sizeof(uint32_t))
                             : nullptr;
    // The selected-slot list shares the reserved workspace across layers.
    int32_t* sel_list = max_sel > 0 ? (int32_t*) take((std::size_t) n_tok * max_sel * sizeof(int32_t))
                                    : nullptr;
    if (sel != nullptr && max_sel > 0 && n_sel > max_sel)
        throw std::invalid_argument("mla_attention: n_sel above the max_sel the scratch was sized for");
    if (!gathered) sel_list = nullptr;
    // Allocate fixed-size buffers before giving the remaining space to q8.
    float* part = nullptr;
    float* pmd = nullptr;
    const bool split_path = mma || legacy_hmma || pascal_sm61 || pascal_sm60 || (fused && (n_split > 1 || sel_mask != nullptr));
    if (split_path) {
        part = take((std::size_t) n_head * n_tok * n_split * kv_lora * f);
        pmd = take((std::size_t) n_head * n_tok * n_split * 2 * f);
    }
    void* q8 = static_cast<void*>(p);
    p += ((std::size_t) n_head * n_tok * own::act_size(kv_lora, 1) + 15) & ~(std::size_t) 15;
    void* vsc = static_cast<void*>(p);   // the batched per-head wv_b product's, sized in the bytes function

    // When a device KV count is supplied (e.g. inside a captured CUDA graph), `n_kv` is only the
    // capture-time length, whereas the live length grows up to `kv_stride` on replay. Pass `kv_stride`
    // as the upper-bound capacity so `min(*d_n_kv, n_kv_max)` never clips newly generated tokens!
    const int n_kv_cap = (d_n_kv != nullptr || d_n_kv_q != nullptr) ? kv_stride : n_kv;
    if (split_path) {
        // The selection arrives as absolute positions. Expand it to one bit a cache slot ONCE here, so the
        // inner loop's test is the register-cheap thing it already does for causality instead of a search
        // through n_sel ids a key. `sel_mask == nullptr` means this block is dense and nothing is launched.
        if (sel_list != nullptr) {
            if (sel_is_slots) {
                // W2-2: `sel` already contains compact local slot indices [0..n_unique) into the 3-zone VRAM slab.
                sel_list = const_cast<int32_t*>(sel);
            } else {
                sel_slots(sel, n_sel, n_tok, kv_pos, n_kv_cap, sel_list, stream, d_n_kv, d_n_kv_q);
            }
            // Cross-check gathered slots against the bitmask for the same sparse selection.
            static const bool diag = [] {
                const char* v = std::getenv("STRATA_HY4_FLASH_SEL_DIAG");
                return v != nullptr && std::atoi(v) != 0;
            }();
            if (diag) {
                std::vector<uint32_t> mrow((std::size_t) mask_words);
                std::vector<int32_t> lrow((std::size_t) n_sel);
                uint32_t* tmp = nullptr;
                if (cudaMalloc(&tmp, (std::size_t) n_tok * mask_words * sizeof(uint32_t)) == cudaSuccess) {
                    sel_scatter(sel, n_sel, n_tok, kv_pos, n_kv, tmp, mask_words, stream, d_n_kv,
                                d_n_kv_q, sel_is_slots);
                    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
                    cudaMemcpy(mrow.data(), tmp + (long long) (n_tok - 1) * mask_words,
                               mrow.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                    cudaMemcpy(lrow.data(), sel_list + (long long) (n_tok - 1) * n_sel,
                               lrow.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
                    cudaFree(tmp);
                    long set = 0;
                    for (uint32_t w : mrow) set += popcount_u32(w);
                    long valid = 0, bad = 0, unsorted = 0;
                    int prev = -1;
                    for (int32_t slot : lrow) {
                        if (slot < 0) continue;
                        ++valid;
                        if (slot <= prev) ++unsorted;
                        prev = slot;
                        if (slot >= n_kv || !((mrow[(std::size_t) (slot >> 5)] >> (slot & 31)) & 1u)) ++bad;
                    }
                    std::fprintf(stderr,
                                 "sel diag: query %d of %d, n_kv %d, n_sel %d -> list %ld valid, mask %ld "
                                 "set, %ld not in mask, %ld out of order -> %s\n",
                                 n_tok - 1, n_tok, n_kv, n_sel, valid, set, bad, unsorted,
                                 (valid == set && bad == 0 && unsorted == 0) ? "SAME SET, ASCENDING"
                                                                            : "MISMATCH");
                }
            }
        }
        if (sel_mask != nullptr) {
            sel_scatter(sel, n_sel, n_tok, kv_pos, n_kv_cap, sel_mask, mask_words, stream, d_n_kv, d_n_kv_q,
                        sel_is_slots);
            // Count the last query's selected slots when selection diagnostics are enabled.
            static const bool diag = [] {
                const char* v = std::getenv("STRATA_HY4_FLASH_SEL_DIAG");
                return v != nullptr && std::atoi(v) != 0;
            }();
            if (diag) {
                std::vector<uint32_t> row((std::size_t) mask_words);
                cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
                cudaMemcpy(row.data(), sel_mask + (long long) (n_tok - 1) * mask_words,
                           row.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);
                long set = 0;
                for (uint32_t w : row) set += popcount_u32(w);
                std::fprintf(stderr, "sel diag: query %d of %d, n_kv %d, n_sel %d -> %ld slots set\n",
                             n_tok - 1, n_tok, n_kv, n_sel, set);
            }
        }
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        // ARCH-3: Whole-Row Zero-Merge 8-Warp D-Split TC MLA Prefill (sm_80+, opt-in via STRATA_HY4_FLASH_WHOLE_ROW_MLA=1).
        // Default OFF (Rule-2 PRO 6000 silicon evidence): BF16 2-plane PV split is 10.5% slower than Strata's native
        // 1-plane FP16 mla_latent_attn at 128K PP (3,691 vs 4,124 t/s) and adds 0.2909 KLD vs 0.00000000 baseline.
        static const bool whole_row_mla_on = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_WHOLE_ROW_MLA");
            return v != nullptr && std::atoi(v) != 0;
        }();
        bool whole_row_done = false;
        if (whole_row_mla_on && mma && pq == nullptr && n_tok >= 32 && sel_mask == nullptr &&
            kv_lora == 512 && n_rot == 64 && (n_head & 15) == 0 &&
            (std::is_same<KvT, __half>::value || std::is_same<KvT, float>::value || std::is_same<KvT, KvQ8>::value)) {
            own::MlaV2Args va{};
            va.q_absorbed = q_absorbed;
            va.q_pe = q_pe;
            va.kv_cmpr = kv_cmpr;
            va.k_pe = k_pe;
            va.sinks = sinks;
            va.kv_format = std::is_same<KvT, __half>::value ? own::kMlaV2FmtF16
                         : (std::is_same<KvT, KvQ8>::value ? own::kMlaV2FmtQ8 : own::kMlaV2FmtF32);
            va.kv_lora = kv_lora;
            va.n_rot = n_rot;
            va.n_head = n_head;
            va.n_tok = n_tok;
            va.n_kv = n_kv_cap;
            va.d_n_kv = d_n_kv;
            va.q_pos = q_pos;
            va.kv_pos = kv_pos;
            va.causal_window = causal_window;
            va.kq_scale = kq_scale;
            va.sel_slots = sel_list;
            va.n_sel = sel_list != nullptr ? n_sel : 0;
            va.latent_out = latent;
            whole_row_done = own::mla_prefill_whole_row_tc(va, stream);
        }
        if (whole_row_done) {
            // Whole-row TC kernel wrote normalized `latent` directly (0 partials, 0 merge launch!).
        } else if (mma && pq == nullptr && sel_mask == nullptr && kv_lora == 512 && n_rot == 64 &&
                   (n_head & 15) == 0 && n_tok <= 32 &&
                   (std::is_same<KvT, __half>::value || std::is_same<KvT, KvQ8>::value) &&
                   strata::hy4_flash::own::compute_major() == 8 &&
                   [] {
                       const char* v = std::getenv("STRATA_HY4_FLASH_SM86_XOR_MLA");
                       return v == nullptr || std::atoi(v) != 0;
                   }()) {
            // W2-5: Ampere (sm_80/sm_86) XOR-Swizzled cp.async.cg 2-stage + ldmatrix.x4.trans Split-KV MLA
            // (16-row panel dequant for Q8_0, exact sinks, W8A8=OFF strictly preserved!).
            own::MlaV2Args va{};
            va.q_absorbed = q_absorbed;
            va.q_pe = q_pe;
            va.kv_cmpr = kv_cmpr;
            va.k_pe = k_pe;
            va.sinks = sinks;
            va.kv_format = std::is_same<KvT, __half>::value ? own::kMlaV2FmtF16 : own::kMlaV2FmtQ8;
            va.kv_lora = kv_lora;
            va.n_rot = n_rot;
            va.n_head = n_head;
            va.n_tok = n_tok;
            va.n_kv = n_kv_cap;
            va.d_n_kv = d_n_kv;
            va.q_pos = q_pos;
            va.kv_pos = kv_pos;
            va.causal_window = causal_window;
            va.kq_scale = kq_scale;
            va.sel_slots = sel_list;
            va.n_sel = sel_list != nullptr ? n_sel : 0;
            va.latent_out = latent;
            va.part = part;
            va.pmd = pmd;
            va.n_split = n_split;
            if (own::mla_ampere_sm86_xor_attend(va, stream)) {
                whole_row_done = true;
            } else {
                mma_launch<KvT>(mla_mma_prec(q_tok), kv_stride, q_absorbed, q_pe, kv_cmpr, k_pe, kv_lora, n_rot, n_head, n_tok, n_kv, n_split,
                                pq != nullptr ? d_n_kv_q : d_n_kv, q_pos, kv_pos, causal_window, kq_scale, part, pmd,
                                stream, sel_mask, mask_words, sel_list, n_sel, pq != nullptr);
            }
        } else if (mma) {
            mma_launch<KvT>(mla_mma_prec(q_tok), kv_stride, q_absorbed, q_pe, kv_cmpr, k_pe, kv_lora, n_rot, n_head, n_tok, n_kv, n_split,
                            pq != nullptr ? d_n_kv_q : d_n_kv, q_pos, kv_pos, causal_window, kq_scale, part, pmd,
                            stream, sel_mask, mask_words, sel_list, n_sel, pq != nullptr);
        } else if (legacy_hmma) {
            own::MlaHmmaLegacyArgs la{};
            la.q_absorbed = q_absorbed;
            la.q_pe = q_pe;
            la.kv_cmpr = kv_cmpr;
            la.k_pe = k_pe;
            la.kv_format = leg_fmt;
            la.kv_lora = kv_lora;
            la.n_rot = n_rot;
            la.n_head = n_head;
            la.n_tok = n_tok;
            la.n_kv = n_kv;
            la.n_kv_max = kv_stride;
            la.d_n_kv = pq != nullptr ? nullptr : d_n_kv;
            la.d_n_kv_q = d_n_kv_q;
            la.q_pos = q_pos;
            la.kv_pos = kv_pos;
            la.causal_window = causal_window;
            la.kq_scale = kq_scale;
            la.sel_slots = sel_list;
            la.n_sel = sel_list != nullptr ? n_sel : 0;
            la.sel_mask = sel_mask;
            la.mask_words = mask_words;
            la.part = part;
            la.pmd = pmd;
            la.n_split = n_split;
            if (!own::mla_hmma_legacy_partials(la, stream))
                throw std::runtime_error("mla_attention: mla_hmma_legacy_partials failed");
        } else if (pascal_sm61) {
            own::Sm61MlaArgs pa{};
            pa.q_absorbed = q_absorbed;
            pa.q_pe = q_pe;
            pa.kv_cmpr = kv_cmpr;
            pa.k_pe = k_pe;
            pa.kv_format = p_fmt;
            pa.kv_lora = kv_lora;
            pa.n_rot = n_rot;
            pa.n_head = n_head;
            pa.n_tok = n_tok;
            pa.n_kv = n_kv;
            pa.n_kv_max = kv_stride;
            pa.d_n_kv = pq != nullptr ? nullptr : d_n_kv;
            pa.d_n_kv_q = d_n_kv_q;
            pa.q_pos = q_pos;
            pa.kv_pos = kv_pos;
            pa.causal_window = causal_window;
            pa.kq_scale = kq_scale;
            pa.sel_slots = sel_list;
            pa.n_sel = sel_list != nullptr ? n_sel : 0;
            pa.sel_mask = sel_mask;
            pa.mask_words = mask_words;
            pa.sinks = sinks;
            pa.part = part;
            pa.pmd = pmd;
            pa.latent_out = latent;
            pa.n_split = n_split;
            if (!own::sm61_mla_run(pa, stream))
                throw std::runtime_error("mla_attention: sm61_mla_run failed");
            whole_row_done = true;
        } else if (pascal_sm60) {
            sm60::Sm60MlaArgs pa{};
            pa.q_absorbed = q_absorbed;
            pa.q_pe = q_pe;
            pa.kv_cmpr = kv_cmpr;
            pa.k_pe = k_pe;
            pa.kv_format = p_fmt;
            pa.kv_lora = kv_lora;
            pa.n_rot = n_rot;
            pa.n_head = n_head;
            pa.n_tok = n_tok;
            pa.n_kv = n_kv;
            pa.n_kv_max = kv_stride;
            pa.d_n_kv = pq != nullptr ? nullptr : d_n_kv;
            pa.d_n_kv_q = d_n_kv_q;
            pa.q_pos = q_pos;
            pa.kv_pos = kv_pos;
            pa.causal_window = causal_window;
            pa.kq_scale = kq_scale;
            pa.sel_slots = sel_list;
            pa.n_sel = sel_list != nullptr ? n_sel : 0;
            pa.sel_mask = sel_mask;
            pa.mask_words = mask_words;
            pa.sinks = sinks;
            pa.part = part;
            pa.pmd = pmd;
            pa.latent_out = latent;
            pa.n_split = n_split;
            if (!sm60::sm60_hfma2_mla_run(pa, stream))
                throw std::runtime_error("mla_attention: sm60_hfma2_mla_run failed");
            whole_row_done = true;
        } else
#endif
        // Scalar split-KV kernels (sm_61 Pascal, sm_70 Volta, sm_75 Turing) consume sel_mask directly.
        if (n_group > 1) {
            // kG queries and their score rows in shared; the key goes to registers. See mla_attend_group_k.
            const std::size_t shm =
                (std::size_t) n_group * ((std::size_t) kv_lora + n_rot + kTile) * sizeof(float);
            const unsigned grid =
                (unsigned) (((n_head + n_group - 1) / n_group) * n_tok * n_split);
            const auto go = [&](auto tag) {
                constexpr int kG = decltype(tag)::value;
                mla_attend_group_k<KvT, kTile, kG><<<grid, kBlock, shm, static_cast<cudaStream_t>(stream)>>>(
                    q_absorbed, q_pe, kv_cmpr, k_pe, kv_lora, n_rot, n_head, n_tok, n_kv_cap, n_split, d_n_kv,
                    q_pos, kv_pos, causal_window, kq_scale, part, pmd, sel_mask, mask_words);
            };
            if (n_group == 2) go(std::integral_constant<int, 2>{});
            else if (n_group == 4) go(std::integral_constant<int, 4>{});
            else go(std::integral_constant<int, 8>{});
        } else {
        const std::size_t shm = ((std::size_t) kv_lora + n_rot + kTile) * sizeof(float);
        mla_attend_split_k<KvT, kTile><<<(unsigned) (n_head * n_tok * n_split), kBlock, shm,
                                    static_cast<cudaStream_t>(stream)>>>(
            q_absorbed, q_pe, kv_cmpr, k_pe, kv_lora, n_rot, n_head, n_tok, n_kv_cap, n_split, d_n_kv, q_pos,
            kv_pos, causal_window, kq_scale, part, pmd, sel_mask, mask_words);
        }
        if (!whole_row_done) {
            launch_pdl(mla_merge_k, (unsigned) (n_head * n_tok), kBlock, 0, static_cast<cudaStream_t>(stream),
                       part, pmd, sinks, kv_lora, n_head, n_tok, n_split, latent);
        }
        // STRATA_HY4_FLASH_SPLIT_CHECK=1: run the one-block kernel over the same inputs and compare the latent.
        // The only way to tell a summation-order difference from a wrong answer, and the tokens cannot do
        // it: this model's router amplifies 1e-6 into a different argmax within a few steps.
        static const bool scheck = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_SPLIT_CHECK");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (scheck && pq == nullptr) {   // the one-block kernel has no per-query count
            const std::size_t n = (std::size_t) kv_lora * n_tok * n_head;
            std::vector<float> a(n), b(n);
            cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
            cudaMemcpy(a.data(), latent, n * sizeof(float), cudaMemcpyDeviceToHost);
            const std::size_t shm_one = ((std::size_t) kv_lora + n_rot + kTile) * sizeof(float);
            mla_attend_k<KvT, kTile><<<(unsigned) (n_head * n_tok), kBlock, shm_one,
                                  static_cast<cudaStream_t>(stream)>>>(
                q_absorbed, q_pe, kv_cmpr, k_pe, sinks, kv_lora, n_rot, n_head, n_tok, n_kv, d_n_kv, q_pos,
                kv_pos, causal_window, kq_scale, latent);
            cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
            cudaMemcpy(b.data(), latent, n * sizeof(float), cudaMemcpyDeviceToHost);
            double worst = 0.0, mag = 1e-9;
            std::size_t at = 0;
            for (std::size_t x = 0; x < n; ++x) {
                const double d = std::fabs((double) a[x] - (double) b[x]);
                if (d > worst) { worst = d; at = x; }
                mag = std::max(mag, std::fabs((double) b[x]));
            }
            std::fprintf(stderr,
                         "split check: %s n_kv %d split %d worst %.3e rel %.3e at %zu (h %zu d %zu) "
                         "split %.6f one %.6f mag %.3e\n",
                         mma ? "mma" : "scalar", n_kv, n_split, worst, worst / mag, at,
                         at / (std::size_t) kv_lora, at % (std::size_t) kv_lora, (double) a[at],
                         (double) b[at], mag);
        }
    } else if (fused) {
        const std::size_t shm = ((std::size_t) kv_lora + n_rot + kTile) * sizeof(float);
        mla_attend_k<KvT, kTile><<<(unsigned) (n_head * n_tok), kBlock, shm,
                              static_cast<cudaStream_t>(stream)>>>(
            q_absorbed, q_pe, kv_cmpr, k_pe, sinks, kv_lora, n_rot, n_head, n_tok, n_kv_cap, d_n_kv, q_pos,
            kv_pos, causal_window, kq_scale, latent);
        // Run the split reference path when checking the fused attention output.
        if (attn_fused_check()) {
            const std::size_t n = (std::size_t) kv_lora * n_tok * n_head;
            std::vector<float> a(n), b(n);
            cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
            cudaMemcpy(a.data(), latent, n * sizeof(float), cudaMemcpyDeviceToHost);
            mla_scores_k<KvT><<<(unsigned) (n_head * n_tok), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
                q_absorbed, q_pe, kv_cmpr, k_pe, sinks, kv_lora, n_rot, n_head, n_tok, n_kv_cap, kv_stride,
                d_n_kv, q_pos, kv_pos, causal_window, kq_scale, prob);
            mla_weighted_v_k<KvT><<<grid_for((long long) kv_lora * n_tok * n_head), kBlock, 0,
                               static_cast<cudaStream_t>(stream)>>>(prob, kv_cmpr, kv_lora, n_head, n_tok,
                                                                    n_kv_cap, kv_stride, d_n_kv, latent);
            cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
            cudaMemcpy(b.data(), latent, n * sizeof(float), cudaMemcpyDeviceToHost);
            double worst = 0.0, mag = 1e-9;
            std::size_t at = 0;
            for (std::size_t x = 0; x < n; ++x) {
                const double d = std::fabs((double) a[x] - (double) b[x]);
                if (d > worst) { worst = d; at = x; }
                mag = std::max(mag, std::fabs((double) b[x]));
            }
            std::fprintf(stderr, "fused check: n_kv %d worst %.3e at %zu (fused %.6f split %.6f) mag %.3e\n",
                         n_kv, worst, at, (double) a[at], (double) b[at], mag);
        }
    } else {
        mla_scores_k<KvT><<<(unsigned) (n_head * n_tok), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
            q_absorbed, q_pe, kv_cmpr, k_pe, sinks, kv_lora, n_rot, n_head, n_tok, n_kv_cap, kv_stride, d_n_kv,
            q_pos, kv_pos, causal_window, kq_scale, prob);
        mla_weighted_v_k<KvT><<<grid_for((long long) kv_lora * n_tok * n_head), kBlock, 0,
                           static_cast<cudaStream_t>(stream)>>>(prob, kv_cmpr, kv_lora, n_head, n_tok,
                                                                n_kv_cap, kv_stride, d_n_kv, latent);
    }

    // Apply the head-specific value projection to the compressed latent.
    if (wv_b_type != 30) quantize_cols(latent, q8, kv_lora, n_head * n_tok, stream);
    const std::size_t head_stride = wv_b_type == 30 ? (std::size_t) kv_lora * v_head * 2 :
        own::mmvq_weight_bytes(wv_b_type, kv_lora, v_head);
    const std::size_t q8_col = own::act_size(kv_lora, 1);
    // The same batched product as mla_absorb's: 73,728 launches and 184 ms on a 256-token prompt before.
    const std::size_t vq = grouped_mmq_scratch_bytes(wv_b_type, kv_lora, n_head, n_tok);
    const std::size_t vq_cap = std::max(grouped_mmq_scratch_bytes(12, kv_lora, n_head, n_tok),
                                        grouped_mmq_scratch_bytes(30, kv_lora, n_head, n_tok));
    const bool wv_batched =
        pq == nullptr && vq != 0 && vq <= vq_cap &&
        grouped_product_mmq(wv_b, wv_b_type, head_stride, latent, kv_lora, v_head, n_head, n_tok, head_out,
                            vsc, vq, stream);
    if (n_tok > 8) {
        static int said = 0;
        if (said++ == 0)
            std::fprintf(stderr, "hy4_flash: wv_b type %d (%d -> %d, %d heads, %d tokens) %s\n", wv_b_type,
                         kv_lora, v_head, n_head, n_tok,
                         wv_batched ? "BATCHED" : "on the per-head matvecs");
    }
    if (wv_batched) {
        // nothing more
    } else if (pq != nullptr) {
        if (wv_b_type == 30)
            own::bf16_gemv_grouped(latent, wv_b, head_stride, head_out, kv_lora, v_head, n_head, n_tok, stream);
        else
            per_query_heads_product(wv_b_type, wv_b, head_stride, q8, q8_col, head_out, kv_lora, v_head,
                                    n_head, n_tok, pq->head_of, stream);
    } else if (verify_heads(wv_b_type,n_tok)) {
        auto* ids=static_cast<int32_t*>(vsc);
        verify_heads_product(wv_b_type,wv_b,head_stride,q8,q8_col,head_out,kv_lora,v_head,n_head,n_tok,ids,
                             stream,"v_b");
    } else if (wv_b_type == 30) {
        own::bf16_gemv_grouped(latent, wv_b, head_stride, head_out, kv_lora, v_head, n_head, n_tok, stream);
    } else if (own::mmvq_grouped_supported(wv_b_type, n_tok)) {
        own::mmvq_grouped(wv_b_type, wv_b, head_stride, q8, n_tok * q8_col, head_out, kv_lora,
                                     v_head, n_head, stream);
    } else {
        for (int h = 0; h < n_head; ++h)
            own::mmvq(wv_b_type, static_cast<const char*>(wv_b) + (std::size_t) h * head_stride,
                                 static_cast<const char*>(q8) + (std::size_t) h * n_tok * q8_col,
                                 head_out + (std::size_t) h * v_head * n_tok, kv_lora, v_head, n_tok,
                                 stream);
    }
    launch_pdl(scatter_heads_k, grid_for((long long) v_head * n_tok * n_head), kBlock, 0,
               static_cast<cudaStream_t>(stream), head_out, out, v_head, n_head, n_tok);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mla_attention: ") + cudaGetErrorString(e));
}

__device__ __forceinline__ float decode_e4m3_dev(uint8_t c) {
    const int sign = (c >> 7) & 1;
    const int exp  = (c >> 3) & 0xF;
    const int mant = c & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    float v;
    if (exp == 0) {
        v = ldexpf(static_cast<float>(mant), -9);
    } else {
        v = ldexpf(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
    }
    return sign ? -v : v;
}

/// Scalar/portable fallback MLA attention over FP8 E4M3 cache (`kv_cmpr[j][kv_lora+n_rot]`, `k_pe[j]` float scale).
/// Used on pre-Blackwell GPUs or when Blackwell `kv_fp8_sm120.cuh` declines (e.g., multi-token sparse prefill).
__global__ void __launch_bounds__(256) mla_fp8_attend_fallback_k(
    const float* __restrict__ q_absorbed, const float* __restrict__ q_pe,
    const uint8_t* __restrict__ kv_codes, const float* __restrict__ kv_scales,
    const float* __restrict__ sinks, int kv_lora, int n_rot, int n_head, int n_tok,
    int n_kv_cap, const int32_t* __restrict__ d_n_kv,
    const int32_t* __restrict__ q_pos, const int32_t* __restrict__ kv_pos,
    int causal_window, float kq_scale,
    const int32_t* __restrict__ sel_list, int n_sel, float* __restrict__ latent) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_head * n_tok) return;
    const int h = row / n_tok;
    const int t = row - h * n_tok;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_kv_live = d_n_kv != nullptr ? min(d_n_kv[0], n_kv_cap) : n_kv_cap;
    const int qp = q_pos ? q_pos[t] : (n_kv_live - n_tok + t);
    const float* ql = q_absorbed + (static_cast<std::size_t>(h) * n_tok + t) * kv_lora;
    const float* qr = q_pe + (static_cast<std::size_t>(t) * n_head + h) * n_rot;
    const int row_dim = kv_lora + n_rot;

    __shared__ float s_dot[8];
    __shared__ float s_scale_old;
    __shared__ float s_w;
    __shared__ float s_m;
    __shared__ float s_l;

    // Accumulate latent[kv_lora] across 256 threads (2 elems/thread for kv_lora == 512).
    float acc0 = 0.0f, acc1 = 0.0f;
    float acc2 = 0.0f, acc3 = 0.0f;
    if (tid == 0) {
        s_m = sinks != nullptr ? sinks[h] : -1e30f;
        s_l = sinks != nullptr ? 1.0f : 0.0f;
    }
    __syncthreads();

    const int count = (sel_list != nullptr && n_sel > 0) ? n_sel : n_kv_live;
    for (int i = 0; i < count; ++i) {
        const int j = (sel_list != nullptr && n_sel > 0) ? sel_list[t * n_sel + i] : i;
        if (j < 0 || j >= n_kv_live) continue;
        const int kp = kv_pos ? kv_pos[j] : j;
        if (kp > qp) continue;
        if (causal_window > 0 && (qp - kp) >= causal_window) continue;

        const uint8_t* crow = kv_codes + static_cast<std::size_t>(j) * row_dim;
        const float sc = kv_scales[j];
        float part = 0.0f;
        for (int d = tid; d < kv_lora; d += blockDim.x) {
            part = fmaf(ql[d], decode_e4m3_dev(crow[d]) * sc, part);
        }
        for (int r = tid; r < n_rot; r += blockDim.x) {
            part = fmaf(qr[r], decode_e4m3_dev(crow[kv_lora + r]) * sc, part);
        }
        // Warp + block reduction
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
        if ((tid & 31) == 0) s_dot[tid >> 5] = part;
        __syncthreads();
        if (tid == 0) {
            float dot = 0.0f;
            for (int w = 0; w < 8; ++w) dot += s_dot[w];
            const float score = dot * kq_scale;
            const float m_new = fmaxf(s_m, score);
            const float alpha = (s_l > 0.0f) ? expf(s_m - m_new) : 0.0f;
            const float w = expf(score - m_new);
            s_l = s_l * alpha + w;
            s_m = m_new;
            s_scale_old = alpha;
            s_w = w;
        }
        __syncthreads();
        const float alpha = s_scale_old;
        const float w_sc = s_w * sc;
        if (tid < kv_lora)             acc0 = fmaf(w_sc, decode_e4m3_dev(crow[tid]), acc0 * alpha);
        if (tid + 256 < kv_lora)       acc1 = fmaf(w_sc, decode_e4m3_dev(crow[tid + 256]), acc1 * alpha);
        if (tid + 512 < kv_lora)       acc2 = fmaf(w_sc, decode_e4m3_dev(crow[tid + 512]), acc2 * alpha);
        if (tid + 768 < kv_lora)       acc3 = fmaf(w_sc, decode_e4m3_dev(crow[tid + 768]), acc3 * alpha);
        __syncthreads();
    }
    const float inv_l = (s_l > 0.0f) ? (1.0f / s_l) : 0.0f;
    float* dst = latent + (static_cast<std::size_t>(h) * n_tok + t) * kv_lora;
    if (tid < kv_lora)       dst[tid] = acc0 * inv_l;
    if (tid + 256 < kv_lora) dst[tid + 256] = acc1 * inv_l;
    if (tid + 512 < kv_lora) dst[tid + 512] = acc2 * inv_l;
    if (tid + 768 < kv_lora) dst[tid + 768] = acc3 * inv_l;
}

/// Shared wv_b projection + scatter_heads_k epilogue used by Blackwell Task 18/18c & FP8 fallback paths.
void mla_project_values_epilogue(const float* latent, const void* wv_b, int wv_b_type,
                                 int kv_lora, int v_head, int n_head, int n_tok,
                                 float* head_out, void* q8, void* vsc, float* out,
                                 void* stream, const MlaPerQuery* pq) {
    if (wv_b_type != 30) quantize_cols(latent, q8, kv_lora, n_head * n_tok, stream);
    const std::size_t head_stride = wv_b_type == 30 ? (std::size_t) kv_lora * v_head * 2
                                                    : own::mmvq_weight_bytes(wv_b_type, kv_lora, v_head);
    const std::size_t q8_col = own::act_size(kv_lora, 1);
    const std::size_t vq = grouped_mmq_scratch_bytes(wv_b_type, kv_lora, n_head, n_tok);
    const std::size_t vq_cap = std::max(grouped_mmq_scratch_bytes(12, kv_lora, n_head, n_tok),
                                        grouped_mmq_scratch_bytes(30, kv_lora, n_head, n_tok));
    const bool wv_batched =
        pq == nullptr && vq != 0 && vq <= vq_cap &&
        grouped_product_mmq(wv_b, wv_b_type, head_stride, latent, kv_lora, v_head, n_head, n_tok, head_out,
                            vsc, vq, stream);
    if (wv_batched) {
        // done
    } else if (pq != nullptr) {
        if (wv_b_type == 30)
            own::bf16_gemv_grouped(latent, wv_b, head_stride, head_out, kv_lora, v_head, n_head, n_tok, stream);
        else
            per_query_heads_product(wv_b_type, wv_b, head_stride, q8, q8_col, head_out, kv_lora, v_head,
                                    n_head, n_tok, pq->head_of, stream);
    } else if (verify_heads(wv_b_type, n_tok)) {
        auto* ids = static_cast<int32_t*>(vsc);
        verify_heads_product(wv_b_type, wv_b, head_stride, q8, q8_col, head_out, kv_lora, v_head, n_head, n_tok, ids,
                             stream, "v_b");
    } else if (wv_b_type == 30) {
        own::bf16_gemv_grouped(latent, wv_b, head_stride, head_out, kv_lora, v_head, n_head, n_tok, stream);
    } else if (own::mmvq_grouped_supported(wv_b_type, n_tok)) {
        own::mmvq_grouped(wv_b_type, wv_b, head_stride, q8, n_tok * q8_col, head_out, kv_lora,
                          v_head, n_head, stream);
    } else {
        for (int h = 0; h < n_head; ++h)
            own::mmvq(wv_b_type, static_cast<const char*>(wv_b) + (std::size_t) h * head_stride,
                      static_cast<const char*>(q8) + (std::size_t) h * n_tok * q8_col,
                      head_out + (std::size_t) h * v_head * n_tok, kv_lora, v_head, n_tok, stream);
    }
    launch_pdl(scatter_heads_k, grid_for((long long) v_head * n_tok * n_head), kBlock, 0,
               static_cast<cudaStream_t>(stream), head_out, out, v_head, n_head, n_tok);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mla_attention: ") + cudaGetErrorString(e));
}

void mla_attention(const float* q_absorbed, const float* q_pe, const void* kv_cmpr, const void* k_pe,
                   int kv_format, const float* sinks, const void* wv_b, int wv_b_type, int kv_lora, int n_rot,
                   int v_head, int n_head, int n_tok, int n_kv, const int32_t* q_pos, const int32_t* kv_pos,
                   int causal_window, float kq_scale, float* out, void* scratch, void* stream,
                   int kv_stride, const int32_t* d_n_kv, const int32_t* sel, int n_sel, int max_sel,
                   const MlaPerQuery* per_query, const MlaSm120PlanarQ8* sm120_q8, bool sel_is_slots) {
    // Task 18 (--kv fp8) & Task 18c (opt-in Blackwell planar Q8_0): dispatch through Blackwell Wave-2 MLA kernels!
    const bool want_fp8 = (kv_format == kKvFp8);
    const bool want_sm120_q8 = (kv_format == kKvQ8 && sm120_q8 != nullptr && sm120_q8->codes != nullptr &&
                                sm120_q8->scales != nullptr && own::sm120_kv_q8_enabled() &&
                                kv_lora == 512 && n_rot == 64 && per_query == nullptr);
    if (want_fp8 || want_sm120_q8) {
        const int eff_stride = kv_stride > 0 ? kv_stride : n_kv;
        const int n_kv_cap = d_n_kv != nullptr ? eff_stride : n_kv;
        char* p = static_cast<char*>(scratch);
        auto take = [&p](std::size_t bytes) {
            void* at = p;
            p += (bytes + 15) & ~(std::size_t) 15;
            return at;
        };
        if (attn_prob_needed(kv_lora)) (void) take((std::size_t) n_head * n_tok * eff_stride * sizeof(float));
        float* latent = static_cast<float*>(take((std::size_t) kv_lora * n_tok * n_head * sizeof(float)));
        float* head_out = static_cast<float*>(take((std::size_t) v_head * n_tok * n_head * sizeof(float)));
        int32_t* sel_list = nullptr;
        if (sel != nullptr && n_sel > 0) {
            const int cap_sel = max_sel > 0 ? max_sel : n_sel;
            sel_list = static_cast<int32_t*>(take((std::size_t) n_tok * cap_sel * sizeof(int32_t)));
            if (sel_is_slots) {
                sel_list = const_cast<int32_t*>(sel);
            } else {
                sel_slots(sel, n_sel, n_tok, kv_pos, n_kv_cap, sel_list, stream, d_n_kv, nullptr);
            }
        }
        void* q8 = take((std::size_t) n_head * n_tok * own::act_size(kv_lora, 1));
        void* vsc = static_cast<void*>(p);

        bool sm120_done = false;
        if (want_fp8 && kv_lora == 512 && n_rot == 64 && per_query == nullptr) {
            sm120_done = own::sm120_mla_attention_fp8(
                q_absorbed, q_pe, static_cast<const uint8_t*>(kv_cmpr), static_cast<const float*>(k_pe),
                sinks, n_head, n_tok, n_kv_cap, causal_window, kq_scale,
                d_n_kv, sel_list, n_sel, latent, stream);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            if (!sm120_done && strata::hy4_flash::own::compute_major() >= 8 && (n_head & 15) == 0) {
                // ARCH-3: Native Ada/Ampere/Blackwell FP8 E4M3 TC MLA (replaces scalar unsplit fallback!).
                const int eff_kv = (sel_list != nullptr && n_sel > 0) ? n_sel : eff_stride;
                const int sp = (n_tok >= 32) ? 1 : own::mla_fp8_v2_suggest_splits(n_head, n_tok, eff_kv);
                float* part_fp8 = sp > 1 ? static_cast<float*>(take((std::size_t) n_head * n_tok * sp * kv_lora * sizeof(float))) : nullptr;
                float* pmd_fp8  = sp > 1 ? static_cast<float*>(take((std::size_t) n_head * n_tok * sp * 2 * sizeof(float))) : nullptr;
                q8 = take((std::size_t) n_head * n_tok * own::act_size(kv_lora, 1));
                vsc = static_cast<void*>(p);
                own::MlaV2Args va{};
                va.q_absorbed = q_absorbed;
                va.q_pe = q_pe;
                va.kv_cmpr = kv_cmpr;
                va.k_pe = k_pe;
                va.sinks = sinks;
                va.kv_format = own::kMlaV2FmtFp8;
                va.kv_lora = kv_lora;
                va.n_rot = n_rot;
                va.n_head = n_head;
                va.n_tok = n_tok;
                va.n_kv = n_kv_cap;
                va.d_n_kv = d_n_kv;
                va.q_pos = q_pos;
                va.kv_pos = kv_pos;
                va.causal_window = causal_window;
                va.kq_scale = kq_scale;
                va.sel_slots = sel_list;
                va.n_sel = sel_list != nullptr ? n_sel : 0;
                va.latent_out = latent;
                va.part = part_fp8;
                va.pmd = pmd_fp8;
                va.n_split = sp;
                sm120_done = (n_tok >= 32) ? own::mla_prefill_whole_row_tc(va, stream)
                                           : own::mla_fp8_attend_v2(va, stream);
            }
#endif
        } else if (want_sm120_q8) {
            sm120_done = own::sm120_mla_attention_q8_planar(
                q_absorbed, q_pe, sm120_q8->codes, sm120_q8->scales,
                sinks, n_head, n_tok, n_kv_cap, causal_window, kq_scale,
                d_n_kv, sel_list, n_sel, latent, stream);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            if (!sm120_done && strata::hy4_flash::own::compute_major() >= 8 && (n_head & 15) == 0) {
                // ARCH-3: Multi-token sparse Planar Q8_0 TC MLA (fixes SM120_KV_Q8 n_tok > 1 fallback!).
                const int eff_kv = (sel_list != nullptr && n_sel > 0) ? n_sel : eff_stride;
                const int sp = (n_tok >= 32) ? 1 : own::mla_fp8_v2_suggest_splits(n_head, n_tok, eff_kv);
                float* part_q8 = sp > 1 ? static_cast<float*>(take((std::size_t) n_head * n_tok * sp * kv_lora * sizeof(float))) : nullptr;
                float* pmd_q8  = sp > 1 ? static_cast<float*>(take((std::size_t) n_head * n_tok * sp * 2 * sizeof(float))) : nullptr;
                q8 = take((std::size_t) n_head * n_tok * own::act_size(kv_lora, 1));
                vsc = static_cast<void*>(p);
                own::MlaV2PlanarQ8Args qa{};
                qa.q_absorbed = q_absorbed;
                qa.q_pe = q_pe;
                qa.q8_codes = sm120_q8->codes;
                qa.q8_scales_f16 = sm120_q8->scales;
                qa.sinks = sinks;
                qa.n_head = n_head;
                qa.n_tok = n_tok;
                qa.n_kv = n_kv_cap;
                qa.d_n_kv = d_n_kv;
                qa.q_pos = q_pos;
                qa.kv_pos = kv_pos;
                qa.causal_window = causal_window;
                qa.kq_scale = kq_scale;
                qa.sel_slots = sel_list;
                qa.n_sel = sel_list != nullptr ? n_sel : 0;
                qa.part = part_q8;
                qa.pmd = pmd_q8;
                qa.n_split = sp;
                qa.latent_out = latent;
                sm120_done = own::mla_q8_planar_attend_v2(qa, stream);
            }
#endif
        }
        if (sm120_done) {
            mla_project_values_epilogue(latent, wv_b, wv_b_type, kv_lora, v_head, n_head, n_tok,
                                        head_out, q8, vsc, out, stream, per_query);
            return;
        }
        if (want_fp8) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
            // C7: Warp-cooperative FP8 E4M3 MLA attention (`mla_fp8_kv_attend_v2`) before scalar fallback!
            if (kv_lora == 512 && n_rot == 64 && causal_window == 0 && per_query == nullptr) {
                vmm_kv::MlaFp8KvV2Args fa{};
                fa.q_absorbed = q_absorbed;
                fa.q_pe = q_pe;
                fa.fp8_codes = kv_cmpr;
                fa.fp8_scales = static_cast<const float*>(k_pe);
                fa.sinks = sinks;
                fa.kv_lora = kv_lora;
                fa.n_rot = n_rot;
                fa.n_head = n_head;
                fa.n_tok = n_tok;
                fa.n_kv = n_kv_cap;
                fa.d_n_kv = d_n_kv;
                fa.q_pos = q_pos;
                fa.sel_slots = sel_list;
                fa.n_sel = sel_list != nullptr ? n_sel : 0;
                fa.kq_scale = kq_scale;
                fa.latent_out = latent;
                if (vmm_kv::mla_fp8_kv_attend_v2(fa, stream)) {
                    mla_project_values_epilogue(latent, wv_b, wv_b_type, kv_lora, v_head, n_head, n_tok,
                                                head_out, q8, vsc, out, stream, per_query);
                    return;
                }
            }
#endif
            // Portable FP8 E4M3 fallback kernel (pre-Blackwell GPUs or multi-token sparse prefill).
            mla_fp8_attend_fallback_k<<<static_cast<unsigned>(n_head * n_tok), 256, 0,
                                        static_cast<cudaStream_t>(stream)>>>(
                q_absorbed, q_pe, static_cast<const uint8_t*>(kv_cmpr), static_cast<const float*>(k_pe),
                sinks, kv_lora, n_rot, n_head, n_tok, n_kv_cap, d_n_kv, q_pos, kv_pos,
                causal_window, kq_scale, sel_list, n_sel, latent);
            mla_project_values_epilogue(latent, wv_b, wv_b_type, kv_lora, v_head, n_head, n_tok,
                                        head_out, q8, vsc, out, stream, per_query);
            return;
        }
        // If want_sm120_q8 declined (e.g. multi-token sparse), fall through to standard KvQ8 path below.
    }
    if (kv_format == kKvQ8) {
        if (kv_lora % 32 != 0) throw std::invalid_argument("mla_attention: a Q8_0 latent needs kv_lora % 32 == 0");
        mla_attention_t<KvQ8>(q_absorbed, q_pe, static_cast<const KvQ8*>(kv_cmpr),
                              static_cast<const __half*>(k_pe), sinks, wv_b, wv_b_type, kv_lora, n_rot,
                              v_head, n_head, n_tok, n_kv, q_pos, kv_pos, causal_window, kq_scale, out,
                              scratch, stream, kv_stride, d_n_kv, sel, n_sel, max_sel, per_query, sel_is_slots);
    } else if (kv_format == kKvQ5) {
        if (kv_lora % 32 != 0) throw std::invalid_argument("mla_attention: a Q5_0 latent needs kv_lora % 32 == 0");
        mla_attention_t<KvQ5>(q_absorbed, q_pe, static_cast<const KvQ5*>(kv_cmpr),
                              static_cast<const __half*>(k_pe), sinks, wv_b, wv_b_type, kv_lora, n_rot,
                              v_head, n_head, n_tok, n_kv, q_pos, kv_pos, causal_window, kq_scale, out,
                              scratch, stream, kv_stride, d_n_kv, sel, n_sel, max_sel, per_query, sel_is_slots);
    } else if (kv_format == kKvQ4) {
        if (kv_lora % 32 != 0) throw std::invalid_argument("mla_attention: a Q4_0 latent needs kv_lora % 32 == 0");
        mla_attention_t<KvQ4>(q_absorbed, q_pe, static_cast<const KvQ4*>(kv_cmpr),
                              static_cast<const __half*>(k_pe), sinks, wv_b, wv_b_type, kv_lora, n_rot,
                              v_head, n_head, n_tok, n_kv, q_pos, kv_pos, causal_window, kq_scale, out,
                              scratch, stream, kv_stride, d_n_kv, sel, n_sel, max_sel, per_query, sel_is_slots);
    } else if (kv_format == kKvNvfp4) {
        if (kv_lora % 32 != 0) throw std::invalid_argument("mla_attention: an NVFP4 latent needs kv_lora % 32 == 0");
        mla_attention_t<KvNvfp4>(q_absorbed, q_pe, static_cast<const KvNvfp4*>(kv_cmpr),
                                 static_cast<const __half*>(k_pe), sinks, wv_b, wv_b_type, kv_lora, n_rot,
                                 v_head, n_head, n_tok, n_kv, q_pos, kv_pos, causal_window, kq_scale, out,
                                 scratch, stream, kv_stride, d_n_kv, sel, n_sel, max_sel, per_query, sel_is_slots);
    } else if (kv_format == kKvF16) {
        mla_attention_t<__half>(q_absorbed, q_pe, static_cast<const __half*>(kv_cmpr),
                                static_cast<const __half*>(k_pe), sinks, wv_b, wv_b_type, kv_lora, n_rot,
                                v_head, n_head, n_tok, n_kv, q_pos, kv_pos, causal_window, kq_scale, out,
                                scratch, stream, kv_stride, d_n_kv, sel, n_sel, max_sel, per_query, sel_is_slots);
    } else {
        mla_attention_t<float>(q_absorbed, q_pe, static_cast<const float*>(kv_cmpr),
                               static_cast<const float*>(k_pe), sinks, wv_b, wv_b_type, kv_lora, n_rot,
                               v_head, n_head, n_tok, n_kv, q_pos, kv_pos, causal_window, kq_scale, out,
                               scratch, stream, kv_stride, d_n_kv, sel, n_sel, max_sel, per_query, sel_is_slots);
    }
}

namespace {

/// x *= sigmoid(g), elementwise over the whole [width, n_tok] block.
__global__ __launch_bounds__(kBlock) void sigmoid_gate_k(float* x_, const float* g_,
                                                         long long n) {
    float* STRATA_PDL_RESTRICT x = x_;
    const float* STRATA_PDL_RESTRICT g = g_;
    pdl_trigger();
    pdl_wait();
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x)
        x[i] *= __fdividef(1.f, 1.f + __expf(-g[i]));   // c50's divide, not IEEE: this TU has no --use_fast_math
}


}  // namespace

std::size_t mla_output_scratch_bytes(int n_embd, int attn_width, int n_tok) {
    if (n_tok <= 0) return 0;
    const std::size_t f = sizeof(float);
    std::size_t b = (std::size_t) attn_width * n_tok * f;                 // the gate
    const int widest = n_embd > attn_width ? n_embd : attn_width;
    b += own::act_size(widest, n_tok);
    return b + 128;
}

void mla_gate(const void* w_gate, int w_gate_type, const MatIn& cur_in, int n_embd, int attn_width,
              int n_tok, void* scratch, void* stream) {
    if (w_gate == nullptr || scratch == nullptr || stream == nullptr)
        throw std::invalid_argument("mla_gate: a stream and non-null buffers");
    if (n_embd <= 0 || attn_width <= 0 || n_tok <= 0)
        throw std::invalid_argument("mla_gate: positive extents");
    // The first region of mla_output's scratch - the same layout mla_output computes for itself.
    mat_apply(cur_in, w_gate_type, w_gate, reinterpret_cast<float*>(scratch), n_embd, attn_width, n_tok,
              stream, kSiteAttnGate);
}

void mla_output(float* attn_kqv, const float* cur, const void* w_gate, int w_gate_type, const void* wo,
                int wo_type, const float* post_norm, int n_embd, int attn_width, int n_tok, float rms_eps,
                float* out, void* scratch, void* stream, const MatIn& cur_in, void* gate_join) {
    if (attn_kqv == nullptr || cur == nullptr || w_gate == nullptr || wo == nullptr ||
        out == nullptr || scratch == nullptr || stream == nullptr)
        throw std::invalid_argument("mla_output: a stream and non-null buffers");
    if (n_embd <= 0 || attn_width <= 0 || n_tok <= 0)
        throw std::invalid_argument("mla_output: positive extents");

    char* p = static_cast<char*>(scratch);
    float* gate = reinterpret_cast<float*>(p);
    p += ((std::size_t) attn_width * n_tok * sizeof(float) + 15) & ~(std::size_t) 15;
    void* q8 = static_cast<void*>(p);

    // The gate is scored from the block's normed hidden, not from the attention output - the same hidden
    // mla_project read, so the same Q8 when the caller supplies one. With a fork the caller launched
    // `mla_gate` on a second stream after that Q8 existed; wait for it here instead of launching again.
    if (gate_join != nullptr) {
        if (cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(gate_join), 0) != cudaSuccess)
            throw std::runtime_error("mla_output: the forked gate could not join the pass");
    } else {
        MatIn cur_im = cur_in;
        if (cur_im.q8 == nullptr)
            cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, n_tok, stream, kSiteAttnGate);
        mat_apply(cur_im, w_gate_type, w_gate, gate, n_embd, attn_width, n_tok, stream, kSiteAttnGate);
    }
    MatIn kqv{};
    if (attn_fuse_decode_on() && (attn_width % 32) == 0 && wo_type != 30 && wo_type != 0) {
        const int nb = attn_width / 32;
        const long long n_blocks = (long long) n_tok * nb;
        const bool vec = ((reinterpret_cast<std::uintptr_t>(attn_kqv) | reinterpret_cast<std::uintptr_t>(gate)) & 15u) == 0;
        const bool need_f32 = mat_gemm_path(cur_in.mc, n_tok, kSiteWO);
        const unsigned grid = static_cast<unsigned>(std::max<long long>(1, (n_blocks + 127) / 128));
        const auto k = need_f32
            ? (vec ? sigmoid_gate_quant_k<true, true> : sigmoid_gate_quant_k<false, true>)
            : (vec ? sigmoid_gate_quant_k<true, false> : sigmoid_gate_quant_k<false, false>);
        launch_pdl(k, dim3(grid), dim3(128), 0, static_cast<cudaStream_t>(stream),
                   attn_kqv, gate, static_cast<char*>(q8), n_blocks, nb, attn_width,
                   own::act_row_size(attn_width), own::row_dsz(attn_width));
        kqv = mat_staged(cur_in.mc, attn_kqv, q8, attn_width, n_tok, stream, kSiteWO);
    } else {
        launch_pdl(sigmoid_gate_k, grid_for((long long) attn_width * n_tok), kBlock, 0,
                   static_cast<cudaStream_t>(stream), attn_kqv, gate, (long long) attn_width * n_tok);
        kqv = mat_stage(cur_in.mc, attn_kqv, q8, attn_width, n_tok, stream, kSiteWO);
    }
    mat_apply(kqv, wo_type, wo, out, attn_width, n_embd, n_tok, stream, kSiteWO);
    if (post_norm != nullptr) own::rms_norm_weighted_wide(out, post_norm, n_tok, n_embd, rms_eps, stream);

    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mla_output: ") + cudaGetErrorString(e));
}

namespace {

/// ff = silu(gate) * up, in place on `gate`. NO CLAMP - see the header for why this architecture's dense FFN
/// is the unclamped one while its routed experts are not.
__global__ __launch_bounds__(kBlock) void swiglu_plain_k(float* gate_,
                                                         const float* up_, long long n) {
    float* STRATA_PDL_RESTRICT gate = gate_;
    const float* STRATA_PDL_RESTRICT up = up_;
    pdl_trigger();
    pdl_wait();
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = gate[i];
        gate[i] = __fdividef(g, 1.f + __expf(-g)) * up[i];   // the fast divide, as c50
    }
}

}  // namespace

std::size_t dense_ffn_scratch_bytes(int n_embd, int n_ff, int n_tok) {
    if (n_tok <= 0) return 0;
    const std::size_t f = sizeof(float);
    std::size_t b = 2 * (std::size_t) n_ff * n_tok * f;     // gate and up
    const int widest = n_embd > n_ff ? n_embd : n_ff;
    b += own::act_size(widest, n_tok);
    return b + 128;
}

// Optional FP32 reference projection for the dense path.
bool f32_dense_enabled();
bool f32_matvec_dequant(const void* w, int type, const float* x, float* y, int n_in, int n_out, int n_tok,
                        void* stream);

void dense_ffn(const float* x, const void* w_gate, int w_gate_type, const void* w_up, int w_up_type,
               const void* w_down, int w_down_type, const float* post_norm, int n_embd, int n_ff, int n_tok,
               float rms_eps, float* out, void* scratch, void* stream, const MatIn& x_in) {
    if (x == nullptr || w_gate == nullptr || w_up == nullptr || w_down == nullptr ||
        out == nullptr || scratch == nullptr || stream == nullptr)
        throw std::invalid_argument("dense_ffn: a stream and non-null buffers");
    if (n_embd <= 0 || n_ff <= 0 || n_tok <= 0) throw std::invalid_argument("dense_ffn: positive extents");

    char* p = static_cast<char*>(scratch);
    const std::size_t ff_bytes = ((std::size_t) n_ff * n_tok * sizeof(float) + 15) & ~(std::size_t) 15;
    float* gate = reinterpret_cast<float*>(p);
    p += ff_bytes;
    float* up = reinterpret_cast<float*>(p);
    p += ff_bytes;
    void* q8 = static_cast<void*>(p);

    bool f32 = f32_dense_enabled();
    if (f32) {
        // All three or none: a half-converted FFN would attribute the difference to the wrong projection.
        f32 = f32_matvec_dequant(w_gate, w_gate_type, x, gate, n_embd, n_ff, n_tok, stream) &&
              f32_matvec_dequant(w_up, w_up_type, x, up, n_embd, n_ff, n_tok, stream);
    }
    bool fused_gu = false;
    if (!f32) {
        // One staging of x serves both projections - and when the caller already made one (the same images
        // its router and shared expert read), none at all.
        MatIn xi = x_in;
        if (xi.q8 == nullptr) xi = mat_stage(x_in.mc, x, q8, n_embd, n_tok, stream, kSiteFFNGU);
        if (fused_gu_swiglu_on() && !mat_gemm_path(xi.mc, n_tok, kSiteFFNGU) &&
            !mat_gemm_path(x_in.mc, n_tok, kSiteFFNDown) && w_gate_type == w_up_type &&
            w_down_type != 30 && w_down_type != 0 && xi.q8 != q8) {
            fused_gu = try_fused_gu_pair(w_gate_type, w_gate, w_up, xi.q8, q8, n_embd, n_ff, n_tok, 0.0f, stream);
        }
        // w13: gate and up read the same activation and have the same shape, so one launch does both. The
        // GEMM has no such pair, so there it is two products over the one activation image - which costs
        // nothing extra, the weights being read once each either way.
        if (!fused_gu && (mat_gemm_path(xi.mc, n_tok, kSiteFFNGU) || w_gate_type != w_up_type ||
            !own::mmvq_pair(w_gate_type, w_gate, w_up, xi.q8, gate, up, n_embd, n_ff, n_tok,
                                       stream))) {
            mat_apply(xi, w_gate_type, w_gate, gate, n_embd, n_ff, n_tok, stream, kSiteFFNGU);
            mat_apply(xi, w_up_type, w_up, up, n_embd, n_ff, n_tok, stream, kSiteFFNGU);
        }
    }
    // Fuse SwiGLU and Q8_1 quantization for the down projection.
    if (fused_gu) {
        mat_apply(mat_staged(x_in.mc,gate,q8,n_ff,n_tok,stream),w_down_type,w_down,out,n_ff,n_embd,n_tok,stream,kSiteFFNDown);
    } else if (f32) {
        launch_pdl(swiglu_plain_k, grid_for((long long) n_ff * n_tok), kBlock, 0,
                   static_cast<cudaStream_t>(stream), gate, up, (long long) n_ff * n_tok);
        if (!f32_matvec_dequant(w_down, w_down_type, gate, out, n_ff, n_embd, n_tok, stream)) {
            own::quantize_act(gate, q8, n_ff, n_tok, stream);
            mat_apply(mat_staged(x_in.mc,gate,q8,n_ff,n_tok,stream),w_down_type,w_down,out,n_ff,n_embd,n_tok,stream,kSiteFFNDown);
        }
    } else if (w_down_type == 30 || w_down_type == 0 || mat_gemm_path(x_in.mc, n_tok, kSiteFFNDown)) {
        // BF16/F32 down projections and GEMM consume FP32 SwiGLU output. The fused quantizer writes only Q8_1.
        launch_pdl(swiglu_plain_k, grid_for((long long) n_ff * n_tok), kBlock, 0,
                   static_cast<cudaStream_t>(stream), gate, up, (long long) n_ff * n_tok);
        const MatIn h = (w_down_type == 30 || w_down_type == 0)
                            ? mat_staged(x_in.mc, gate, q8, n_ff, n_tok, stream, kSiteFFNDown)
                            : mat_stage(x_in.mc, gate, q8, n_ff, n_tok, stream, kSiteFFNDown);
        mat_apply(h, w_down_type, w_down, out, n_ff, n_embd, n_tok, stream, kSiteFFNDown);
    } else {
        own::swiglu_quantize_act(gate, up, q8, n_ff, n_tok, stream);
        mat_apply(mat_staged(x_in.mc,gate,q8,n_ff,n_tok,stream),w_down_type,w_down,out,n_ff,n_embd,n_tok,stream,kSiteFFNDown);
    }
    if (post_norm != nullptr) own::rms_norm_weighted_wide(out, post_norm, n_tok, n_embd, rms_eps, stream);

    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("dense_ffn: ") + cudaGetErrorString(e));
}

namespace {

/// Clamp the routed gate and up inputs before SwiGLU and overwrite the gate buffer.
__global__ void expert_publish_k(ExpertAsyncMailbox* m, const int32_t* ids) {
    if (threadIdx.x == 0) {
        for (int j=0;j<16;++j) m->ids[j]=ids[j];
        __threadfence_system();
        m->request = m->request + 1;
    }
}
// Exact partial-residency fast plan. This remains an ordinary launch: it must observe the
// completed router and must finish writing both device indices before dependent expert kernels run.
// No host may mutate the map except while this stream is blocked at a real-miss A/B handshake.
__global__ void expert_publish_plan_k(ExpertAsyncMailbox* m, const int32_t* ids,
                                      const int32_t* slot_of, int n_expert, int permanent,
                                      int32_t* hit, int32_t* miss) {
    if (threadIdx.x != 0) return;
    const uint32_t epoch = m->request + 1;
    int selected[16], slots[16];
    bool all_hit = m->error == 0 && slot_of != nullptr && n_expert > 0 && permanent > 0;
    const volatile int32_t* map = slot_of;
#pragma unroll
    for (int j=0; j<16; ++j) {
        selected[j] = ids[j];
        const bool valid = selected[j] >= 0 && selected[j] < n_expert;
        slots[j] = valid && map != nullptr ? map[selected[j]] : -1;
        all_hit = all_hit && valid && slots[j] >= 0 && slots[j] < permanent;
        m->ids[j] = selected[j];
    }
    if (all_hit) {
#pragma unroll
        for (int j=0; j<16; ++j) {
            // Host snapshots are CPU validation inputs, not a second mutable plan.
            m->hit[j] = slots[j]; m->miss[j] = -1;
            hit[j] = slots[j]; miss[j] = -1;
        }
    }
    __threadfence_system();
    m->fast_epoch = all_hit ? epoch : 0;
    __threadfence_system();
    m->request = epoch;
}
// Warp-coalesced candidate: request is the only host publication. All payload writers execute
// a system fence, then the entire warp reconverges before lane0 publishes the new request.
__global__ void expert_publish_plan_warp_k(ExpertAsyncMailbox* m, const int32_t* ids,
                                           const int32_t* slot_of, int n_expert, int permanent,
                                           int32_t* hit, int32_t* miss) {
    const int lane=threadIdx.x;
    uint32_t epoch=lane==0?m->request+1:0;
    epoch=__shfl_sync(0xffffffffu,epoch,0);
    unsigned healthy=lane==0?(m->error==0):0;
    healthy=__shfl_sync(0xffffffffu,healthy,0);
    int id=-1,slot=-1;
    bool valid=true;
    if(lane<16) {
        id=ids[lane];
        const bool id_ok=id>=0 && id<n_expert && slot_of!=nullptr;
        const volatile int32_t* map=slot_of;
        slot=id_ok?map[id]:-1;
        valid=id_ok && slot>=0 && slot<permanent;
        m->ids[lane]=id;
    }
    const bool fast=healthy && __all_sync(0xffffffffu,valid);
    if(fast && lane<16) {
        m->hit[lane]=slot;
        hit[lane]=slot;miss[lane]=-1;
        // No CPU fast-path consumer reads mapped m->miss; slow CPU planning overwrites all entries.
    }
    if(lane==0)m->fast_epoch=fast?epoch:0;
    __threadfence_system();
    __syncwarp(0xffffffffu);
    if(lane==0)m->request=epoch;
}
__global__ void expert_wait_plan_k(ExpertAsyncMailbox* m, int32_t* hit, int32_t* miss) {
    if (threadIdx.x == 0) {
        const uint32_t e=m->request;
        while (m->plan_ready < e && !m->error) STRATA_HY4_NAP(128);
        __threadfence_system();
    }
    __syncthreads();
    const int j=threadIdx.x;
    const volatile int32_t* hp=m->hit;
    const volatile int32_t* mp=m->miss;
    if(j<16) { hit[j]=m->error?-1:hp[j]; miss[j]=m->error?-1:mp[j]; }
}
__global__ void expert_wait_miss_k(ExpertAsyncMailbox* m, int32_t* miss) {
    if(threadIdx.x==0) {
        const uint32_t e=m->request;
        while(m->miss_ready < e && !m->error) STRATA_HY4_NAP(128);
        __threadfence_system();
    }
    __syncthreads();
    if(m->error && threadIdx.x<16) miss[threadIdx.x]=-1;
}
__global__ void expert_wait_plan_device_k(ExpertAsyncMailbox* m, int32_t* hit, int32_t* miss) {
    unsigned fast = threadIdx.x == 0 ? (m->fast_epoch == m->request && !m->error) : 0;
    fast = __shfl_sync(0xffffffffu, fast, 0);
    if (fast) return; // warp-uniform; indices were already published by the GPU.
    if (threadIdx.x == 0) {
        const uint32_t e=m->request;
        while (m->plan_ready < e && !m->error) STRATA_HY4_NAP(128);
        __threadfence_system();
    }
    __syncthreads();
    const int j=threadIdx.x;
    const volatile int32_t* hp=m->hit;
    const volatile int32_t* mp=m->miss;
    if(j<16) { hit[j]=m->error?-1:hp[j]; miss[j]=m->error?-1:mp[j]; }
}
__global__ void expert_wait_miss_device_k(ExpertAsyncMailbox* m, int32_t* miss) {
    unsigned fast = threadIdx.x == 0 ? (m->fast_epoch == m->request && !m->error) : 0;
    fast = __shfl_sync(0xffffffffu, fast, 0);
    if (fast) return; // no DMA or CPU ready flag exists on this exact all-hit path.
    if(threadIdx.x==0) {
        const uint32_t e=m->request;
        while(m->miss_ready < e && !m->error) STRATA_HY4_NAP(128);
        __threadfence_system();
    }
    __syncthreads();
    if(m->error && threadIdx.x<16) miss[threadIdx.x]=-1;
}
// Ordinary launch: no PDL trigger before B. All expert indices/weight reads stay behind
// DMA+map completion on a real miss; exact all-hit publication can return immediately.
__global__ void expert_wait_all_device_k(ExpertAsyncMailbox* m, int32_t* complete_index) {
    unsigned fast=threadIdx.x==0 ? (m->fast_epoch==m->request && !m->error) : 0;
    fast=__shfl_sync(0xffffffffu,fast,0);
    if(fast)return;
    if(threadIdx.x==0) {
        const uint32_t epoch=m->request;
        while(m->miss_ready<epoch && !m->error)STRATA_HY4_NAP(128);
        __threadfence_system();
    }
    __syncthreads();
    const int j=threadIdx.x;
    const volatile int32_t* hp=m->hit;
    const volatile int32_t* mp=m->miss;
    if(j<16) {
        if(m->error)complete_index[j]=-1;
        else { const int h=hp[j];complete_index[j]=h>=0?h:mp[j]; }
    }
}
// Ordinary launches: publication/consumption must not cross the system-memory
// handshakes through an early PDL trigger. Exact all-hit epochs skip CPU traffic.
__global__ void peer_publish_k(PeerDecodeMailbox* m, const int32_t* ids, const float* rw,
                               const float* routed_in, float* host_in, int width, int k) {
    if (threadIdx.x < k) {
        m->ids[threadIdx.x] = ids[threadIdx.x];
        m->rw[threadIdx.x] = rw[threadIdx.x];
    }
    if ((width & 3) == 0) {
        const int w4 = width >> 2;
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(routed_in);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(host_in);
        for (int i = threadIdx.x; i < w4; i += blockDim.x) dst4[i] = src4[i];
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) host_in[i] = routed_in[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t next = m->request + 1u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&m->request), "r"(next) : "memory");
#else
        m->request = next;
        __threadfence_system();
#endif
    }
}

__global__ void peer_receive_k(PeerDecodeMailbox* m, const float* host_out, float* latent, int width) {
    __shared__ uint32_t failed;
    if (threadIdx.x == 0) {
        const uint32_t epoch = m->request;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint32_t rd = 0, er = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(rd) : "l"(&m->ready) : "memory");
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(er) : "l"(&m->error) : "memory");
            if (rd < epoch && !er) STRATA_HY4_NAP(32);
        } while (rd < epoch && !er);
        failed = er;
#else
        while (m->ready < epoch && !m->error) STRATA_HY4_NAP(32);
        __threadfence_system();
        failed = m->error;
#endif
    }
    __syncthreads();
    if (failed) return;
    if ((width & 3) == 0) {
        const int w4 = width >> 2;
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(host_out);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(latent);
        for (int i = threadIdx.x; i < w4; i += blockDim.x) dst4[i] = src4[i];
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) latent[i] = host_out[i];
    }
}

__global__ void expert_cpu_input_k(ExpertAsyncMailbox* m, const float* input,
                                   float* host_input, int width) {
    __shared__ int skip;
    if (threadIdx.x == 0) skip = m->error || m->fast_epoch == m->request;
    __syncthreads();
    if (skip) return;
    for (int i = threadIdx.x; i < width; i += blockDim.x) host_input[i] = input[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) m->input_ready = m->request;
}

__global__ void expert_cpu_merge_k(ExpertAsyncMailbox* m, const float* cpu_parts,
                                   float* parts, int width) {
    __shared__ unsigned mask;
    if (threadIdx.x == 0) {
        const uint32_t epoch = m->request;
        // A fast epoch bypasses CPU planning. Its previous mask may be stale.
        mask = m->fast_epoch == epoch ? 0u : m->cpu_mask;
        if (mask) {
            while (m->cpu_ready < epoch && !m->error) STRATA_HY4_NAP(128);
            __threadfence_system();
        }
        if (m->error) mask = 0;
    }
    __syncthreads();
    if (!mask) return;
    for (int i = threadIdx.x; i < 16 * width; i += blockDim.x)
        if (mask & (1u << (i / width))) parts[i] = cpu_parts[i];
}

// Ordinary launch: the complete predecessor and C must both precede combine.
// Direct-parts keeps the same epoch/fast/error handshake, with no staging copy.
__global__ void expert_cpu_wait_results_k(ExpertAsyncMailbox* m) {
    __shared__ unsigned mask;
    if (threadIdx.x == 0) {
        const uint32_t epoch = m->request;
        mask = m->fast_epoch == epoch ? 0u : m->cpu_mask;
        if (mask) {
            while (m->cpu_ready < epoch && !m->error) STRATA_HY4_NAP(128);
            __threadfence_system();
        }
        if (m->error) mask = 0;
    }
    __syncthreads();
}

__global__ void expert_done_k(ExpertAsyncMailbox* m) {
    if(threadIdx.x==0) { __threadfence_system(); m->done=m->request; }
}

/// Record device timestamps for estimating the CPU/GPU split.
__global__ void expert_split_stamp_k(unsigned long long* stats, int slot) {
    if (threadIdx.x == 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        stats[slot] = t;
        __threadfence_system();
    }
}
// Device-epoch variants retain all mapped CPU-authored fields and system fences.
__global__ void expert_publish_plan_warp_epoch_k(ExpertAsyncMailbox* m, const int32_t* ids,
                                           const int32_t* slot_of, int n_expert, int permanent,
                                           int32_t* hit, int32_t* miss, volatile uint32_t* shadow) {
    const int lane=threadIdx.x;
    uint32_t epoch=lane==0?shadow[0]+1:0;
    epoch=__shfl_sync(0xffffffffu,epoch,0);
    unsigned healthy=lane==0?(m->error==0):0;
    healthy=__shfl_sync(0xffffffffu,healthy,0);
    int id=-1,slot=-1;
    bool valid=true;
    if(lane<16) {
        id=ids[lane];
        const bool id_ok=id>=0 && id<n_expert && slot_of!=nullptr;
        const volatile int32_t* map=slot_of;
        slot=id_ok?map[id]:-1;
        valid=id_ok && slot>=0 && slot<permanent;
        m->ids[lane]=id;
    }
    const bool fast=healthy && __all_sync(0xffffffffu,valid);
    if(fast && lane<16) {
        m->hit[lane]=slot;
        hit[lane]=slot;miss[lane]=-1;
        // No CPU fast-path consumer reads mapped m->miss; slow CPU planning overwrites all entries.
    }
    if(lane==0) {
        m->fast_epoch=fast?epoch:0;
        shadow[0]=epoch;shadow[1]=fast?epoch:0;
    }
    __threadfence_system();
    __syncwarp(0xffffffffu);
    if(lane==0)m->request=epoch;
}
__global__ void expert_wait_plan_device_epoch_k(ExpertAsyncMailbox* m, int32_t* hit, int32_t* miss, volatile uint32_t* shadow) {
    unsigned fast = threadIdx.x == 0 ? (shadow[1] == shadow[0] && !m->error) : 0;
    fast = __shfl_sync(0xffffffffu, fast, 0);
    if (fast) return; // warp-uniform; indices were already published by the GPU.
    if (threadIdx.x == 0) {
        const uint32_t e=shadow[0];
        while (m->plan_ready < e && !m->error) STRATA_HY4_NAP(128);
        __threadfence_system();
    }
    __syncthreads();
    const int j=threadIdx.x;
    const volatile int32_t* hp=m->hit;
    const volatile int32_t* mp=m->miss;
    if(j<16) { hit[j]=m->error?-1:hp[j]; miss[j]=m->error?-1:mp[j]; }
}
__global__ void expert_wait_miss_device_epoch_k(ExpertAsyncMailbox* m, int32_t* miss, volatile uint32_t* shadow) {
    unsigned fast = threadIdx.x == 0 ? (shadow[1] == shadow[0] && !m->error) : 0;
    fast = __shfl_sync(0xffffffffu, fast, 0);
    if (fast) return; // no DMA or CPU ready flag exists on this exact all-hit path.
    if(threadIdx.x==0) {
        const uint32_t e=shadow[0];
        while(m->miss_ready < e && !m->error) STRATA_HY4_NAP(128);
        __threadfence_system();
    }
    __syncthreads();
    if(m->error && threadIdx.x<16) miss[threadIdx.x]=-1;
}
__global__ void expert_wait_all_device_epoch_k(ExpertAsyncMailbox* m, int32_t* complete_index, volatile uint32_t* shadow) {
    unsigned fast=threadIdx.x==0 ? (shadow[1]==shadow[0] && !m->error) : 0;
    fast=__shfl_sync(0xffffffffu,fast,0);
    if(fast)return;
    if(threadIdx.x==0) {
        const uint32_t epoch=shadow[0];
        while(m->miss_ready<epoch && !m->error)STRATA_HY4_NAP(128);
        __threadfence_system();
    }
    __syncthreads();
    const int j=threadIdx.x;
    const volatile int32_t* hp=m->hit;
    const volatile int32_t* mp=m->miss;
    if(j<16) {
        if(m->error)complete_index[j]=-1;
        else { const int h=hp[j];complete_index[j]=h>=0?h:mp[j]; }
    }
}
__global__ void expert_cpu_input_epoch_k(ExpertAsyncMailbox* m, const float* input,
                                   float* host_input, int width, volatile uint32_t* shadow) {
    __shared__ int skip;
    if (threadIdx.x == 0) skip = m->error || shadow[1] == shadow[0];
    __syncthreads();
    if (skip) return;
    for (int i = threadIdx.x; i < width; i += blockDim.x) host_input[i] = input[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) m->input_ready = shadow[0];
}
__global__ void expert_cpu_merge_epoch_k(ExpertAsyncMailbox* m, const float* cpu_parts,
                                   float* parts, int width, volatile uint32_t* shadow) {
    __shared__ unsigned mask;
    if (threadIdx.x == 0) {
        const uint32_t epoch = shadow[0];
        // A fast epoch bypasses CPU planning. Its previous mask may be stale.
        mask = shadow[1] == epoch ? 0u : m->cpu_mask;
        if (mask) {
            while (m->cpu_ready < epoch && !m->error) STRATA_HY4_NAP(128);
            __threadfence_system();
        }
        if (m->error) mask = 0;
    }
    __syncthreads();
    if (!mask) return;
    for (int i = threadIdx.x; i < 16 * width; i += blockDim.x)
        if (mask & (1u << (i / width))) parts[i] = cpu_parts[i];
}
__global__ void expert_cpu_wait_results_epoch_k(ExpertAsyncMailbox* m, volatile uint32_t* shadow) {
    __shared__ unsigned mask;
    if (threadIdx.x == 0) {
        const uint32_t epoch = shadow[0];
        mask = shadow[1] == epoch ? 0u : m->cpu_mask;
        if (mask) {
            while (m->cpu_ready < epoch && !m->error) STRATA_HY4_NAP(128);
            __threadfence_system();
        }
        if (m->error) mask = 0;
    }
    __syncthreads();
}
__global__ void expert_done_epoch_k(ExpertAsyncMailbox* m, volatile uint32_t* shadow) {
    if(threadIdx.x==0) { __threadfence_system(); m->done=shadow[0]; }
}
__global__ void expert_trace_masked_k(const float* g,const float* u,float* tg,float* tu,
                                     const int32_t* mask,int width) {
    if(mask[0]<0) return;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<width) { tg[i]=g[i]; tu[i]=u[i]; }
}

__global__ __launch_bounds__(kBlock) void swiglu_clamped_k(float* gate_,
                                                           const float* up_, float limit,
                                                           long long n) {
    float* STRATA_PDL_RESTRICT gate = gate_;
    const float* STRATA_PDL_RESTRICT up = up_;
    pdl_trigger();
    pdl_wait();
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        float g = gate[i], u = up[i];
        g = g < limit ? g : limit;
        u = u < -limit ? -limit : (u > limit ? limit : u);
        gate[i] = __fdividef(g, 1.f + __expf(-g)) * u;   // the fast divide, as c50
    }
}

/// out += add, elementwise.
__global__ __launch_bounds__(kBlock) void add_inplace_k(float* out_,
                                                        const float* add_, long long n) {
    float* STRATA_PDL_RESTRICT out = out_;
    const float* STRATA_PDL_RESTRICT add = add_;
    pdl_trigger();
    pdl_wait();
    for (long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x)
        out[i] += add[i];
}

/// Fused out = rms_norm(out + add, w, eps) (0-ULP bit-exact with add_inplace_k + own::rms_norm_k).
template <int kThreads>
__global__ __launch_bounds__(kThreads) void add_rms_norm_k(float* out_, const float* add_,
                                                           const float* __restrict__ w,
                                                           int cols, float eps) {
    float* STRATA_PDL_RESTRICT out = out_;
    const float* STRATA_PDL_RESTRICT add = add_;
    pdl_trigger();
    pdl_wait();
    __shared__ float warp_sum[kThreads / 32];
    const long long r = static_cast<long long>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    float* orow = out + r * cols;
    const float* arow = add + r * cols;
    float acc = 0.0f;
    for (int c = tid; c < cols; c += kThreads) {
        const float v = __fadd_rn(orow[c], arow[c]);
        acc = __fmaf_rn(v, v, acc);
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if ((tid & 31) == 0) warp_sum[tid >> 5] = acc;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < (kThreads >> 5); ++i) total = __fadd_rn(total, warp_sum[i]);
    const float mean = __fdiv_rn(total, static_cast<float>(cols));
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    for (int c = tid; c < cols; c += kThreads) {
        float v = __fmul_rn(__fadd_rn(orow[c], arow[c]), inv);
        if (w != nullptr) v = __fmul_rn(v, w[c]);
        orow[c] = v;
    }
}

/// Multiply FP32 weights by the activation rows.
/// Warp-per-row float4 F32 matvec for single-token projections (e.g. 512x3072 router -> 901 GB/s).
/// Fused add(out, shexp) + RMS norm(post_norm) + hc_post(residual, post) -> hc_out (3 kernels -> 1!).
/// Uses the exact scalar stride-512 reduction order of add_rms_norm_k<512> / own::rms_norm_k (0-ULP bit-exact).
__global__ void __launch_bounds__(512) add_post_rms_streams_k(
    const float* __restrict__ y, const float* __restrict__ shexp,
    const float* __restrict__ norm_w, const float* __restrict__ residual,
    const float* __restrict__ post, float* __restrict__ hc_out,
    int hidden, float eps) {
    __shared__ float s_wsum[16];
    const int t = static_cast<int>(blockIdx.x);
    y += static_cast<long long>(t) * hidden;
    shexp += static_cast<long long>(t) * hidden;
    residual += static_cast<long long>(t) * 4 * hidden;
    post += static_cast<long long>(t) * 4;
    hc_out += static_cast<long long>(t) * 4 * hidden;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float rv[8];
    float acc = 0.0f;
    int k = 0;
    for (int c = tid; c < hidden; c += 512) {
        const float v = __fadd_rn(__ldg(y + c), __ldg(shexp + c));
        rv[k++] = v;
        acc = __fmaf_rn(v, v, acc);
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    if (lane == 0) s_wsum[wid] = acc;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) tot = __fadd_rn(tot, s_wsum[i]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, (float) hidden), eps)));
    const float p0 = __ldg(post + 0), p1 = __ldg(post + 1), p2 = __ldg(post + 2), p3 = __ldg(post + 3);
    const float* r0 = residual;
    const float* r1 = residual + hidden;
    const float* r2 = residual + 2 * hidden;
    const float* r3 = residual + 3 * hidden;
    float* o0 = hc_out;
    float* o1 = hc_out + hidden;
    float* o2 = hc_out + 2 * hidden;
    float* o3 = hc_out + 3 * hidden;
    k = 0;
    for (int c = tid; c < hidden; c += 512) {
        float v = __fmul_rn(rv[k++], inv);
        if (norm_w != nullptr) v = __fmul_rn(v, __ldg(norm_w + c));
        o0[c] = __ldg(r0 + c) + v * p0;
        o1[c] = __ldg(r1 + c) + v * p1;
        o2[c] = __ldg(r2 + c) + v * p2;
        o3[c] = __ldg(r3 + c) + v * p3;
    }
}

__global__ __launch_bounds__(128, 8) void f32_mv_warp_k(const float* __restrict__ w,
                                                        const float* x_, float* y_,
                                                        int n_in, int n_out) {
    const float* STRATA_PDL_RESTRICT x = x_;
    float* STRATA_PDL_RESTRICT y = y_;
    pdl_trigger();
    pdl_wait();
    const int row = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int t = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x & 31;
    const float4* w4 = reinterpret_cast<const float4*>(w + (long long) row * n_in);
    const float4* x4 = reinterpret_cast<const float4*>(x + (long long) t * n_in);
    const int n4 = n_in >> 2;
    float acc = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        const float4 a = __ldg(w4 + i), b = __ldg(x4 + i);
        acc = __fmaf_rn(a.x, b.x, acc);
        acc = __fmaf_rn(a.y, b.y, acc);
        acc = __fmaf_rn(a.z, b.z, acc);
        acc = __fmaf_rn(a.w, b.w, acc);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(long long) t * n_out + row] = acc;
}

__global__ __launch_bounds__(kBlock) void f32_matvec_k(const float* __restrict__ w,
                                                       const float* x_, float* y_,
                                                       int n_in, int n_out, int n_tok) {
    // `w` is a weight and may be loaded before the wait; `x` is the activation the kernel in front wrote.
    const float* STRATA_PDL_RESTRICT x = x_;
    float* STRATA_PDL_RESTRICT y = y_;
    pdl_trigger();
    pdl_wait();
    const int ot = (int) blockIdx.x;
    const int o = ot % n_out, t = ot / n_out;
    if (t >= n_tok) return;
    const float* wr = w + (long long) o * n_in;
    const float* xr = x + (long long) t * n_in;
    float acc = 0.f;
    // Preserve the reference's two-value grouping in the FP32 accumulation.
    if ((n_in & 1) == 0 && ((std::uintptr_t) wr & 7) == 0 && ((std::uintptr_t) xr & 7) == 0) {
        const float2* w2 = (const float2*) wr;
        const float2* x2 = (const float2*) xr;
        for (int i = (int) threadIdx.x; i < n_in / 2; i += kBlock) {
            const float2 a = w2[i], b = x2[i];
            acc += a.x * b.x;
            acc += a.y * b.y;
        }
    } else {
        for (int i = (int) threadIdx.x; i < n_in; i += kBlock) acc += wr[i] * xr[i];
    }
    acc = warp_sum(acc);
    __shared__ float part[kBlock / 32];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < kBlock / 32 ? part[threadIdx.x] : 0.f;
        v = warp_sum(v);
        if (threadIdx.x == 0) y[(long long) t * n_out + o] = v;
    }
}

/// Gather one token's column out of a [width, n_tok] block.
__global__ __launch_bounds__(kBlock) void take_token_k(const float* __restrict__ src, float* __restrict__ dst,
                                                       int width, int t) {
    for (int i = (int) (blockIdx.x * blockDim.x + threadIdx.x); i < width;
         i += (int) (gridDim.x * blockDim.x))
        dst[i] = src[(long long) t * width + i];
}

/// Translate expert IDs to resident slots on device.
__global__ __launch_bounds__(kBlock) void map_slots_k(const int32_t* ids_,
                                                      const int32_t* __restrict__ slot_of,
                                                      int32_t* out_, int n, int n_expert) {
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;   // written by the routing kernel in front of this one
    int32_t* STRATA_PDL_RESTRICT out = out_;
    pdl_trigger();
    pdl_wait();
    for (int j = (int) (blockIdx.x * blockDim.x + threadIdx.x); j < n;
         j += (int) (gridDim.x * blockDim.x)) {
        const int e = ids[j];
        // A router that returned something out of range would otherwise index the table out of bounds; slot
        // 0 is wrong but bounded, and the parity tests compare ids directly so this cannot hide a bug.
        out[j] = e >= 0 && e < n_expert ? slot_of[e] : 0;
    }
}

}  // namespace

/// The diagnostic FP32 path dequantizes weights before the matvec.
bool f32_dense_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_F32_DENSE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

/// y[o, t] = sum_i w[o * n_in + i] * x[i, t], the weight dequantised from `type` first.
/// Returns false when the type cannot be dequantised here, so the caller keeps the MMVQ path.
bool f32_matvec_dequant(const void* w, int type, const float* x, float* y, int n_in, int n_out, int n_tok,
                        void* stream) {
    float* dw = nullptr;
    const std::size_t bytes = (std::size_t) n_in * n_out * sizeof(float);
    if (cudaMalloc(&dw, bytes) != cudaSuccess) return false;
    if (!own::dequant_f32(type, w, 0, n_out, n_in, dw, stream)) {
        cudaFree(dw);
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) {
        cudaFree(dw);
        return false;
    }
    launch_pdl(f32_matvec_k, (unsigned) (n_out * n_tok), kBlock, 0, static_cast<cudaStream_t>(stream),
               dw, x, y, n_in, n_out, n_tok);
    const auto e = cudaGetLastError();
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    cudaFree(dw);
    return e == cudaSuccess;
}

namespace {


}  // namespace

namespace {

/// Optionally overlap the shared expert with routed experts on a separate stream.
struct ShexpStream {
    cudaStream_t stream = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    bool ok = false;
};

bool shexp_stream_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HY4_FLASH_SHEXP_STREAM");
        return v == nullptr || *v != '0';
    }();
    return on;
}

/// One per thread: a forward pass is serial within an engine, and the fork and the join are balanced inside
/// one `latent_moe` call, so a single stream serves every block. Two engines on two threads get two.
ShexpStream* shexp_stream() {
    static thread_local ShexpStream s;
    if (!s.ok) {
        if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&s.join, cudaEventDisableTiming) != cudaSuccess)
            return nullptr;
        s.ok = true;
    }
    return &s;
}

}  // namespace

namespace {
#include "window_kernels.inc"

/// Sort the token-major tier slots for grouped window execution.
__global__ void moe_window_plan_k(const int32_t* slots, int n, int k, int32_t* w_index, int32_t* tok,
                                  int32_t* inv) {
    const int g = (int) threadIdx.x;
    if (g >= n) return;
    const int32_t s = slots[g];
    int r = 0;
    for (int o = 0; o < n; ++o) {
        const int32_t so = slots[o];
        r += so < s || (so == s && o < g);
    }
    w_index[r] = s;
    tok[r] = g / k;
    inv[g] = r;
}

}  // namespace

void latent_moe_route_sync_cost(double& secs, double& backlog, long& count) {
    secs = g_route_sync;
    backlog = g_route_backlog;
    count = g_route_syncs;
}

void mat_f32(const float* w, const float* x, float* y, int n_in, int n_out, int T, void* stream) {
    if (T >= 1 && T <= 16 && n_out >= 64 && (n_in & 3) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(w) | reinterpret_cast<std::uintptr_t>(x)) & 15u) == 0) {
        launch_pdl(f32_mv_warp_k, dim3((unsigned)((n_out + 3) / 4), (unsigned) T), 128, 0,
                   static_cast<cudaStream_t>(stream), w, x, y, n_in, n_out);
        return;
    }
    launch_pdl(f32_matvec_k, dim3((unsigned)(n_out*T)), kBlock, 0,
               static_cast<cudaStream_t>(stream), w, x, y, n_in, n_out, T);
}

/// Stripe groups for the resident verify window (default 16, zero disables striping).
/// A complete tier supplies the slots directly, so the stripe kernels can run without
/// the mailbox and staging used by the partial-resident window.
static int resident_stripe_groups() {
    static const int n = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_RESIDENT_STRIPES");
        const int v = e != nullptr ? std::atoi(e) : 16;
        return v < 0 ? 0 : (v > 32 ? 32 : v);
    }();
    return n;
}

std::size_t latent_moe_scratch_bytes(int n_embd, int expert_dim, int expert_ff, int n_expert, int k,
                                     int n_tok, int gate_type, int up_type, int down_type, int mmq_slots, int mmq_rows,
                                     bool exact_window) {
    if (n_tok <= 0) return 0;
    const std::size_t f = sizeof(float);
    std::size_t b = 0;
    b += (std::size_t) n_expert * n_tok * f;                    // router logits
    b += (std::size_t) k * n_tok * sizeof(int32_t);              // ids
    b += (std::size_t) k * n_tok * sizeof(int32_t);              // the resident path's ids -> slots
    b += (std::size_t) k * n_tok * f;                            // weights
    b += (std::size_t) 32 * n_tok * (sizeof(int32_t) + f);       // Y1/Y2 top-32 router ids + scores
    b += (std::size_t) expert_dim * n_tok * f;                   // routed_in
    b += (std::size_t) expert_dim * k * n_tok * f;               // the parts
    b += (std::size_t) expert_dim * n_tok * f;                   // the combined latent
    b += (std::size_t) n_embd * n_tok * f;                       // the shared expert's output
    b += 2 * (std::size_t) expert_ff * f;                        // one expert's gate / up (single token)
    b += (std::size_t) expert_dim * f;                           // one token of routed_in
    b += 2 * (std::size_t) expert_ff * n_tok * f;                // the shared expert's gate / up
    b += 2 * (std::size_t) expert_ff * f;                        // the traced first expert's gate / up
    const int widest = n_embd > expert_ff ? n_embd : expert_ff;
    b += own::act_size(widest, n_tok);
    b += own::act_size(expert_ff, n_tok);           // the shared expert's SwiGLU, its own buffer
    b += own::act_size(expert_dim, 1);              // the token's input, read by gate and up
    // k columns, sized one at a time (the size function is linear in the column count).
    b += (std::size_t) k * own::act_size(expert_ff, 1);   // all k SwiGLU outputs, read by down
    b += 2 * (std::size_t) k * expert_ff * f;                    // all k experts' gate / up, in one block
    // Reserve grouped prompt scratch only above the batching threshold.
    const bool use_fm2_sc = moe_fused_v2_usable(gate_type, up_type, down_type, expert_dim, expert_ff, n_tok);
    b += use_fm2_sc
             ? latent_moe_fused_v2_scratch_bytes(expert_dim, expert_ff, n_expert, k, n_tok)
             : latent_moe_mmq_scratch_bytes(expert_dim, expert_ff, std::max(n_expert, mmq_slots), k, n_tok, mmq_rows);
    // Append window scratch ONLY for W=2..8 verify windows (full stripe layout) or C11 W=9..32 compact wide-verify layout!
    if (resident_stripe_groups() > 0 && n_tok > 1 && n_tok <= 8) {
        const std::size_t wn = (std::size_t) k * (std::size_t) n_tok;
        b += wn * (std::size_t) expert_dim * f;                            // the activation, one per entry
        b += own::act_size(expert_dim, (int) wn);        // and its Q8_1 image
        b += 2 * wn * (std::size_t) expert_ff * f;                         // every entry's gate / up
        b += own::act_size(expert_ff, (int) wn);         // every entry's SwiGLU
    } else if (n_tok >= 9 && n_tok <= own::kWideMaxTokens) {
        const std::size_t wn = (std::size_t) k * (std::size_t) n_tok;
        b += own::wide_verify_plan_bytes((int) wn) + 64; // compact WideVerifyPlan (~37 KiB at W=32)
        b += own::act_size(expert_dim, n_tok);           // ONLY n_tok rows (16x less!)
        b += own::act_size(expert_ff, (int) wn);         // SwiGLU Q8_1 rows
    }
    // NO per-group expert arena any more: the matvecs read each expert where it already is, by index.
    (void) gate_type;
    (void) up_type;
    (void) down_type;
    // The exact window's own buffers, AFTER everything above so the default layout does not move.
    if (exact_window) {
        const std::size_t g = (std::size_t) k * n_tok;
        b += own::act_size(expert_dim, n_tok) + 16;    // every token's input
        b += g * own::act_size(expert_dim, 1) + 16;        // a copy a (token, pick)
        b += 2 * (g * expert_ff * f + 16);                              // gate / up
        b += g * own::act_size(expert_ff, 1) + 16;         // the SwiGLU's Q8_1
        b += g * expert_dim * f + 16;                                   // the parts, in sorted order
        b += 3 * (g * sizeof(int32_t) + 16);                            // the plan
    }
    return b + 1024;
}

void latent_moe(const float* cur, const LatentMoeWeights& w, int n_embd, int expert_dim, int expert_ff,
                int n_expert, int k, int n_tok, float routed_scale, float swiglu_clamp, float rms_eps,
                float* out, void* scratch, void* stream, LatentMoeTrace* trace, const MatIn& cur_in) {
    const int ctx_n_tok = w.context_n_tok > 0 ? w.context_n_tok : n_tok;
    const bool resident = w.resident != nullptr && w.resident_slot_of != nullptr;
    const bool asynchronous = !resident && w.async_group != nullptr;
    const bool single_phase=asynchronous && w.async_group->single_phase;
    if(single_phase && w.async_group->device_slot_of==nullptr)
        throw std::runtime_error("single-phase async requires device-plan");
    if (asynchronous && (n_tok != 1 || k != 16)) throw std::invalid_argument("async MoE requires T1 K16");
    const bool windowed = w.window != nullptr;
    const bool fetched = !windowed && !resident && !asynchronous && w.fetch_experts != nullptr;
    if (cur == nullptr || out == nullptr || scratch == nullptr || stream == nullptr || w.gate_inp == nullptr ||
        w.routed_down == nullptr || w.routed_up == nullptr || w.gate_shexp == nullptr ||
        w.up_shexp == nullptr || w.down_shexp == nullptr || w.post_norm == nullptr ||
        (!windowed && !fetched && !resident && !asynchronous && w.peer_gpu == nullptr && (w.gate_exps == nullptr || w.up_exps == nullptr || w.down_exps == nullptr)))
        throw std::invalid_argument("latent_moe: a stream and every weight (the expert tensors unless "
                                    "fetch_experts or resident is given)");
    if (n_embd <= 0 || expert_dim <= 0 || expert_ff <= 0 || n_expert <= 0 || k <= 0 || n_tok <= 0)
        throw std::invalid_argument("latent_moe: positive extents");
    if (swiglu_clamp <= 0.f)
        throw std::invalid_argument("latent_moe: this model's routed experts are clamped; a clamp of 0 would "
                                    "silently run the shared expert's activation on them");

    char* p = static_cast<char*>(scratch);
    auto take = [&p](std::size_t bytes) {
        void* at = p;
        p += (bytes + 15) & ~(std::size_t) 15;
        return at;
    };
    const std::size_t f = sizeof(float);
    float* logits = (float*) take((std::size_t) n_expert * n_tok * f);
    int32_t* ids = (int32_t*) take((std::size_t) k * n_tok * sizeof(int32_t));
    int32_t* slots = (int32_t*) take((std::size_t) k * n_tok * sizeof(int32_t));
    float* rw = (float*) take((std::size_t) k * n_tok * f);
    int32_t* ids32 = (int32_t*) take((std::size_t) 32 * n_tok * sizeof(int32_t));
    float* scores32 = (float*) take((std::size_t) 32 * n_tok * f);
    float* routed_in = (float*) take((std::size_t) expert_dim * n_tok * f);
    float* parts = (float*) take((std::size_t) expert_dim * k * n_tok * f);
    // Keep the original scratch reservation and every subsequent offset unchanged.
    // The per-layer result allocation is now final mixed output: CPU DMA writes only
    // CPU ranks, indexed GPU down kernels write only their other ranks.
    static const bool direct_cpu_parts = [] {
        const char* e = std::getenv("STRATA_HY4_FLASH_CPU_DIRECT_PARTS");
        return e == nullptr || std::atoi(e) != 0;
    }();
    const bool use_direct_cpu_parts = direct_cpu_parts && asynchronous &&
                                      w.async_group->cpu_parts != nullptr;
    if (use_direct_cpu_parts) {
        static int said = 0;
        if (said++ == 0) std::fprintf(stderr, "HY4_FLASH_CPU_DIRECT_PARTS engaged\n");
        if (n_tok != 1 || k != 16)
            throw std::invalid_argument("latent_moe: direct CPU parts requires T1/top16");
        parts = w.async_group->cpu_parts;
    }

    float* latent = (float*) take((std::size_t) expert_dim * n_tok * f);
    float* shexp = (float*) take((std::size_t) n_embd * n_tok * f);
    float* e_gate = (float*) take((std::size_t) k * expert_ff * f);   // ALL k experts' gates, one matvec
    float* e_up = (float*) take((std::size_t) k * expert_ff * f);
    float* one_in = (float*) take((std::size_t) expert_dim * f);
    float* sh_gate = (float*) take((std::size_t) expert_ff * n_tok * f);
    float* sh_up = (float*) take((std::size_t) expert_ff * n_tok * f);
    float* trace_gate = (float*) take((std::size_t) expert_ff * f);
    float* trace_up = (float*) take((std::size_t) expert_ff * f);
    void* q8 = take(own::act_size(n_embd > expert_ff ? n_embd : expert_ff, n_tok));
    // Give the shared expert its own Q8 buffer while it runs concurrently with routed experts.
    void* q8_sh = take(own::act_size(expert_ff, n_tok));
    // Keep q8_in separate from q8_ff so an expert's down projection cannot overwrite the input used by later
    // experts.
    void* q8_in = take(own::act_size(expert_dim, 1));
    void* q8_ff = take((std::size_t) k * own::act_size(expert_ff, 1));
    // Route tables are indexed by physical pool slots for the resident pass, not by model expert ID.
    // The caller reserves this extent separately from the model's n_expert dimension.
    const bool use_fm2_sc =
        moe_fused_v2_usable(w.gate_exps_type, w.up_exps_type, w.down_exps_type, expert_dim, expert_ff, n_tok);
    const std::size_t mmq_scratch_bytes = use_fm2_sc
        ? latent_moe_fused_v2_scratch_bytes(expert_dim, expert_ff, n_expert, k, n_tok)
        : latent_moe_mmq_scratch_bytes(expert_dim, expert_ff,
                                       std::max(n_expert, w.stage_scratch_slots), k, n_tok, w.stage_scratch_rows);
    void* mmq_scratch = mmq_scratch_bytes != 0 ? take(mmq_scratch_bytes) : nullptr;
    // Append resident-window buffers for W=2..8 (stripe/dedup) OR C11 W=9..32 compact wide-verify!
    const int w_entries = k * n_tok;
    const bool size_resident_window = resident_stripe_groups() > 0 && n_tok > 1 && n_tok <= 8;
    const bool size_wide_window = (n_tok >= 9 && n_tok <= own::kWideMaxTokens);
    const bool want_resident_window = (size_resident_window || size_wide_window) && w.verify_exact;
    float* w_x = nullptr; void* w_xq = nullptr;
    float* w_gate = nullptr; float* w_up = nullptr; void* w_hq = nullptr;
    void* w_wide_plan_ws = nullptr;
    if (size_resident_window) {
        w_x = (float*) take((std::size_t) w_entries * expert_dim * f);
        w_xq = take(own::act_size(expert_dim, w_entries));
        w_gate = (float*) take((std::size_t) w_entries * expert_ff * f);
        w_up = (float*) take((std::size_t) w_entries * expert_ff * f);
        w_hq = take(own::act_size(expert_ff, w_entries));
    } else if (size_wide_window) {
        w_wide_plan_ws = take(own::wide_verify_plan_bytes(w_entries) + 64);
        w_xq = take(own::act_size(expert_dim, n_tok));
        w_hq = take(own::act_size(expert_ff, w_entries));
    }
    // The exact window's buffers, taken last so nothing above moves (see latent_moe_scratch_bytes).
    const bool window = w.exact_window && w.context_n_tok == 1 && resident && !asynchronous && n_tok > 1 &&
                        trace == nullptr && n_tok <= 8 && (std::size_t) k * n_tok <= 1024;
    // The wide form: the same single-launch-per-stage shape as the window, but every (token, pick) group
    // keeps its own token's input and its own expert - no sorting, no sharing, the per-token kernels' grid.y
    // widened. Mutually exclusive with the window (the caller picks one).
    const bool wide = false;  // the old token-major wide pair launch is dropped (it already declined on the default build)
    void *wq8_all = nullptr, *wq8_rep = nullptr, *wq8_ff = nullptr;
    float *we_gate = nullptr, *we_up = nullptr, *wparts = nullptr;
    int32_t *w_idx = nullptr, *w_tok = nullptr, *w_inv = nullptr;
    if (window || wide) {
        const std::size_t g = (std::size_t) k * n_tok;
        wq8_all = take(own::act_size(expert_dim, n_tok));
        wq8_ff = take(g * own::act_size(expert_ff, 1));
        we_gate = (float*) take(g * expert_ff * f);
        we_up = (float*) take(g * expert_ff * f);
        wparts = (float*) take(g * expert_dim * f);
        if (window) {
            wq8_rep = take(g * own::act_size(expert_dim, 1));
            w_idx = (int32_t*) take(g * sizeof(int32_t));
            w_tok = (int32_t*) take(g * sizeof(int32_t));
            w_inv = (int32_t*) take(g * sizeof(int32_t));
        }
    }
    const std::size_t gu_b = own::mmvq_weight_bytes(w.gate_exps_type, expert_dim, expert_ff);
    const std::size_t up_b = own::mmvq_weight_bytes(w.up_exps_type, expert_dim, expert_ff);
    const std::size_t dn_b = own::mmvq_weight_bytes(w.down_exps_type, expert_ff, expert_dim);

    // ---- the router scores the FULL-WIDTH cur. gate_inp is F32 here, so this is a plain GEMV, not a matvec
    // through the quantised path.
    MatIn cur_im = cur_in;
    if (cur_im.q8 == nullptr) cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, n_tok, stream, kSiteRoutedDn);

    // Compute the unclamped shared expert from the original hidden state.
    const auto shared_expert = [&](void* st, void* branch_q8) {
        if (fused_gu_swiglu_on() && !mat_gemm_path(cur_im.mc, n_tok, kSiteShexpGU) &&
            !mat_gemm_path(cur_im.mc, n_tok, kSiteShexpDn) &&
            w.gate_shexp_type == w.up_shexp_type &&
            w.down_shexp_type != 30 && w.down_shexp_type != 0 &&
            cur_im.q8 != branch_q8 &&
            try_fused_gu_pair(w.gate_shexp_type, w.gate_shexp, w.up_shexp, cur_im.q8, branch_q8,
                              n_embd, expert_ff, n_tok, 0.0f, st)) {
            mat_apply(mat_staged(cur_im.mc,sh_gate,branch_q8,expert_ff,n_tok,st),w.down_shexp_type,
                      w.down_shexp,shexp,expert_ff,n_embd,n_tok,st,kSiteShexpDn);
            return;
        }
        // w13: gate and up read the same images of `cur` and have the same shape. The GEMM has no pair, so
        // there it is two products over one activation image.
        if (mat_gemm_path(cur_im.mc, n_tok, kSiteShexpGU) || w.gate_shexp_type != w.up_shexp_type ||
            !own::mmvq_pair(w.gate_shexp_type, w.gate_shexp, w.up_shexp, cur_im.q8, sh_gate,
                                       sh_up, n_embd, expert_ff, n_tok, st)) {
            mat_apply(cur_im, w.gate_shexp_type, w.gate_shexp, sh_gate, n_embd, expert_ff, n_tok, st, kSiteShexpGU);
            mat_apply(cur_im, w.up_shexp_type, w.up_shexp, sh_up, n_embd, expert_ff, n_tok, st, kSiteShexpGU);
        }
        // Produce FP32 SwiGLU output for BF16/F32 down projections and GEMM; Q8_1 for quantized matvec.
        if (w.down_shexp_type == 30 || w.down_shexp_type == 0 || mat_gemm_path(cur_im.mc, n_tok, kSiteShexpDn)) {
            launch_pdl(swiglu_plain_k, grid_for((long long) expert_ff * n_tok), kBlock, 0,
                       static_cast<cudaStream_t>(st), sh_gate, sh_up, (long long) expert_ff * n_tok);
            const MatIn h = (w.down_shexp_type == 30 || w.down_shexp_type == 0)
                                ? mat_staged(cur_im.mc, sh_gate, branch_q8, expert_ff, n_tok, st, kSiteShexpDn)
                                : mat_stage(cur_im.mc, sh_gate, branch_q8, expert_ff, n_tok, st, kSiteShexpDn);
            mat_apply(h, w.down_shexp_type, w.down_shexp, shexp, expert_ff, n_embd, n_tok, st, kSiteShexpDn);
        } else {
            own::swiglu_quantize_act(sh_gate, sh_up, branch_q8, expert_ff, n_tok, st);
            mat_apply(mat_staged(cur_im.mc,sh_gate,branch_q8,expert_ff,n_tok,st),w.down_shexp_type,
                      w.down_shexp,shexp,expert_ff,n_embd,n_tok,st,kSiteShexpDn);
        }
    };

    // Shadow shared_expert on peer GPU 1 (decode n_tok == 1 on non-peer MoE blocks):
    // kick immediately from cur_im.q8 so GPU 1 finishes ~42us while GPU 0 runs routed experts (~350us)!
    const bool use_peer_shexp = (n_tok == 1 && w.peer_gpu == nullptr && w.peer_shexp != nullptr && cur_im.q8 != nullptr);
    if (use_peer_shexp) {
        w.peer_shexp->kick(w.peer_shexp->ctx, w.peer_shexp->block, cur_im.q8, stream);
    }

    // Fork only when the caller supplies a separate Q8 copy of cur. The routed path
    // overwrites the fallback buffer while the shared stream would still be reading it.
    // Run the shared expert on exactly one branch to avoid adding its output twice.
    static const char* shared_stream_flag = std::getenv("STRATA_HY4_FLASH_ASYNC_SHARED_STREAM");
    const bool fork_shared = !use_peer_shexp && asynchronous && cur_in.q8 != nullptr &&
        (shared_stream_flag == nullptr || std::atoi(shared_stream_flag) != 0) && w.async_group->shared_stream &&
        w.async_group->shared_fork_event && w.async_group->shared_join_event && w.async_group->shared_q8;
    static const char* early_flag = std::getenv("STRATA_HY4_FLASH_ASYNC_SHARED_EARLY");
    const bool early_shared = !use_peer_shexp && !fork_shared && asynchronous && early_flag && std::atoi(early_flag) != 0;
    static const char* compact_flag = std::getenv("STRATA_HY4_FLASH_ASYNC_COMPACT_MISS");
    const bool compact_miss = asynchronous && (compact_flag == nullptr || std::atoi(compact_flag) != 0);

    // Keep GEMM on its bound stream when processing prompt chunks.
    ShexpStream* fork = nullptr;
    if (!use_peer_shexp && !asynchronous && w.peer_gpu == nullptr && shexp_stream_on() && cur_in.q8 != nullptr && !mat_gemm_path(cur_in.mc, n_tok))
        fork = shexp_stream();
    if (fork != nullptr) {
        if (cudaEventRecord(fork->fork, static_cast<cudaStream_t>(stream)) != cudaSuccess ||
            cudaStreamWaitEvent(fork->stream, fork->fork, 0) != cudaSuccess)
            throw std::runtime_error("latent_moe: the shared expert's stream could not join the pass");
        shared_expert(fork->stream, q8_sh);
    }
    // gate_inp is F32.
    if (!mat_router_f32(cur_im.mc, w.gate_inp, cur, logits, n_embd, n_expert, n_tok, stream))
        mat_f32(w.gate_inp, cur, logits, n_embd, n_expert, n_tok, stream);
    // The publication kernels below (one more launch than a router that publishes itself) update both copies.
    uint32_t* device_epoch=asynchronous?w.async_group->device_epoch:nullptr;
    if(device_epoch && (!w.async_group->device_slot_of || n_tok!=1 || !own::router_sigmoid_supported(n_expert,k)))
        throw std::runtime_error("latent_moe: invalid device-epoch descriptor");
    if (w.expert_mask != nullptr)
        own::router_sigmoid_masked(logits, w.exp_probs_b, w.expert_mask, ids, rw, n_expert, k, n_tok, routed_scale, stream);
    else if (w.route_prior_lambda > 0.0f && w.route_prior_slots != nullptr)
        own::router_sigmoid_prior(logits, w.exp_probs_b, w.route_prior_slots, w.route_prior_lambda,
                                  ids, rw, n_expert, k, n_tok, routed_scale, stream);
    else
        own::router_sigmoid(logits, w.exp_probs_b, ids, rw, n_expert, k, n_tok, routed_scale, stream);
    if (w.expert_stats_dev != nullptr && w.expert_stats_layer >= 0)
        own::record_expert_stats(ids, rw, w.expert_stats_dev, w.expert_stats_layer, n_expert, k, n_tok, routed_scale, stream);
    if (w.want_top32 && trace != nullptr && n_expert >= 32) {
        own::router_sigmoid_top32(logits, w.exp_probs_b, ids32, scores32, n_expert, n_tok, stream);
    }
    // Async uses only preallocated resources, with a later fork after the routing doorbell.
    // It must not execute the product's lazy TLS shared branch as well.
    if(windowed) {
        const int mid = w.window->stagger_mid;
        static const bool win_dev_plan = [] {
            const char* e = std::getenv("STRATA_HY4_FLASH_WINDOW_DEVICE_PLAN");
            return e == nullptr || std::atoi(e) != 0;
        }();
        static const bool c10_tier0_zd = [] {
            const char* e = std::getenv("STRATA_HY4_FLASH_C10_TIER0_ZD");
            return e == nullptr || std::atoi(e) != 0;
        }();
        if (mid > 0 && mid < n_tok && w.window->mailbox_b != nullptr) {
            window_publish_k<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(w.window->mailbox,ids,mid*k);
            window_publish_k<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(w.window->mailbox_b,ids+mid*k,(n_tok-mid)*k);
        } else if (win_dev_plan && w.window->device_slot_of != nullptr && w.window->permanent_slots > 0 &&
                   w.window->index != nullptr) {
            const int batches = (n_tok * k + kWindowStage - 1) / kWindowStage;
            window_publish_fast_k<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(
                w.window->mailbox, ids, w.window->index, w.window->device_slot_of,
                w.window->n_expert, w.window->permanent_slots, n_tok * k, batches,
                w.window->fast_counter, w.window->tier0_counter, c10_tier0_zd ? 1 : 0);
        } else {
            window_publish_k<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(w.window->mailbox,ids,n_tok*k);
        }
    }
    if (asynchronous) {
        const ExpertAsyncGroup& ag = *w.async_group;
        if (ag.device_slot_of != nullptr)
            {
            if(device_epoch) expert_publish_plan_warp_epoch_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
                ag.mailbox, ids, ag.device_slot_of, ag.n_expert, ag.permanent_slots,
                ag.hit_index, ag.miss_index,device_epoch);
            else expert_publish_plan_warp_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
                ag.mailbox, ids, ag.device_slot_of, ag.n_expert, ag.permanent_slots,
                ag.hit_index, ag.miss_index);
        }
        else
            expert_publish_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(ag.mailbox, ids);
    }
    // Time GPU work from publication through completion of the layer's branch.
    if (asynchronous && w.async_group->split_stats != nullptr)
        expert_split_stamp_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(w.async_group->split_stats, 0);
    if (fork_shared) {
        const auto fork_event = static_cast<cudaEvent_t>(w.async_group->shared_fork_event);
        const auto join_event = static_cast<cudaEvent_t>(w.async_group->shared_join_event);
        const auto sh_stream = static_cast<cudaStream_t>(w.async_group->shared_stream);
        if (cudaEventRecord(fork_event, static_cast<cudaStream_t>(stream)) != cudaSuccess ||
            cudaStreamWaitEvent(sh_stream, fork_event, 0) != cudaSuccess)
            throw std::runtime_error("latent_moe: async shared fork");
        shared_expert(w.async_group->shared_stream, w.async_group->shared_q8);
        if (cudaEventRecord(join_event, sh_stream) != cudaSuccess)
            throw std::runtime_error("latent_moe: async shared join event");
    }


    // ---- the experts work in the latent space
    capture_probe(stream, "latent_moe entry (router + gate_inp)");
    mat_apply(cur_im, w.routed_down_type, w.routed_down, routed_in, n_embd, expert_dim, n_tok, stream,
              kSiteRoutedDn);
    capture_probe(stream, "routed_down");

    if (asynchronous && w.async_group->cpu_input != nullptr)
        {
            if(device_epoch) expert_cpu_input_epoch_k<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(
            w.async_group->mailbox, routed_in, w.async_group->cpu_input, expert_dim,device_epoch);
            else expert_cpu_input_k<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(
            w.async_group->mailbox, routed_in, w.async_group->cpu_input, expert_dim);
        }

    // Group the chunk's routed rows by expert before running MMQ.
    bool batched = false;
    // Report the expert kernel actually selected for the prompt.
    if (n_tok > 1) {
        static int said = 0;
        if (said++ == 0)
            std::fprintf(stderr,
                         "HY4_FLASH_PREFILL_MOE_PATH resident=%d resident_base=%d slot_of=%d fetch=%d async=%d "
                         "gate_exps=%d n_tok=%d k=%d -> %s\n",
                         resident ? 1 : 0, w.resident_base, w.resident_slot_of != nullptr ? 1 : 0,
                         w.fetch_experts != nullptr ? 1 : 0, asynchronous ? 1 : 0,
                         w.gate_exps != nullptr ? 1 : 0, n_tok, k,
                         (resident && w.resident_base >= 0) ? "BATCHED-PACKED"
                         : resident                        ? "per-token resident"
                         : w.fetch_experts != nullptr      ? "per-token fetch"
                                                           : "per-token direct");
    }
    bool peer_ran_shared = false;
    if (w.peer_gpu != nullptr) {
        const auto st = static_cast<cudaStream_t>(stream);
        if (n_tok == 1) {
            peer_publish_k<<<1, 256, 0, st>>>(w.peer_gpu->mailbox_dev0, ids, rw, routed_in,
                                              w.peer_gpu->host_in_dev0, expert_dim, k);
            // Overlap shared_expert on primary GPU while peer GPU computes the 16 routed experts!
            if (fork == nullptr && !fork_shared && !early_shared) {
                if (cur_in.q8 == nullptr)
                    cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, n_tok, stream, kSiteShexpGU);
                shared_expert(stream, q8_sh);
                peer_ran_shared = true;
            }
            peer_receive_k<<<1, 256, 0, st>>>(w.peer_gpu->mailbox_dev0, w.peer_gpu->host_out_dev0,
                                              latent, expert_dim);
        } else {
            if (!w.peer_gpu->prefill_begin(w.peer_gpu->ctx, w.peer_gpu->block, routed_in, ids, rw, n_tok, stream))
                throw std::runtime_error("latent_moe: peer GPU prefill_begin failed");
            // Overlap shared_expert on primary GPU while peer GPU runs resident INT8 MMQ!
            if (fork == nullptr && !fork_shared && !early_shared) {
                if (cur_in.q8 == nullptr)
                    cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, n_tok, stream, kSiteShexpGU);
                shared_expert(stream, q8_sh);
                peer_ran_shared = true;
            }
            if (!w.peer_gpu->prefill_end(w.peer_gpu->ctx, latent, n_tok, stream))
                throw std::runtime_error("latent_moe: peer GPU prefill_end failed");
        }
        batched = true;
    }
    if (!batched && w.sm120_overlap != nullptr && n_tok == 1 && w.sm120_overlap_layer >= 0) {
        // D15: Guard w_xq (null when !windowed); fall back to q8 scratch when w_xq is null.
        void* sm120_xq = w_xq != nullptr ? w_xq : q8;
        if (sm120_xq != nullptr) {
            own::quantize_act(routed_in, sm120_xq, expert_dim, 1, stream);
            if (w.sm120_overlap->layer(stream, w.sm120_overlap_layer, logits, sm120_xq, latent)) {
                batched = true;
            }
        }
    }
    if(windowed) {
        window_experts(routed_in,parts,w,expert_dim,expert_ff,n_tok,swiglu_clamp,stream);
        own::moe_combine_multi(parts,rw,nullptr,latent,expert_dim,k,n_tok,stream);
        batched=true;
    }
    if (w.draft_cpu != nullptr) {
        // No hits to separate from misses and no victims to choose: every rank is a host row, so the
        // whole top-k is one request and the GPU's only job is to hand over the input and wait.
        if (n_tok != 1 || k != kWindowTopK)
            throw std::invalid_argument("latent_moe: draft CPU experts require one token and top-16");
        const auto st = static_cast<cudaStream_t>(stream);
        draft_cpu_publish_k<<<1, 256, 0, st>>>(w.draft_cpu->mailbox, ids, routed_in,
                                               w.draft_cpu->input, expert_dim, k);
        draft_cpu_parts_k<<<1, 256, 0, st>>>(w.draft_cpu->mailbox, w.draft_cpu->parts, parts,
                                             k * expert_dim);
        own::moe_combine_multi(parts,rw,nullptr,latent,expert_dim,k,n_tok,stream);
        batched=true;
    }
    if (resident && n_tok > 1 && w.resident_base >= 0 && !(w.verify_exact && n_tok <= own::kWideMaxTokens)) {
        const std::size_t need = use_fm2_sc
            ? latent_moe_fused_v2_scratch_bytes(expert_dim, expert_ff, n_expert, k, n_tok)
            : latent_moe_mmq_scratch_bytes(expert_dim, expert_ff, n_expert, k, n_tok);
        if (need != 0 && mmq_scratch != nullptr && mmq_scratch_bytes >= need)
            batched = latent_moe_experts_mmq(routed_in, *w.resident, w.resident_base, w.gate_exps_type,
                                             w.up_exps_type, w.down_exps_type, expert_dim, expert_ff,
                                             n_expert, k, n_tok, ids, rw, swiglu_clamp, latent,
                                             mmq_scratch, mmq_scratch_bytes, stream);
    }

    // The full tier consumes router IDs on device.
    if (!batched) {
    // The resident path keeps them there: one kernel turns the router's ids into slot numbers and the
    // matvecs index themselves off this block's planes. No host step, so nothing has to be waited for.
    if (resident) {
        const int n = k * n_tok;
        launch_pdl(map_slots_k, grid_for(n), kBlock, 0, static_cast<cudaStream_t>(stream),
                   ids, w.resident_slot_of, slots, n, n_expert);
        capture_probe(stream, "map_slots_k");
    }
    // Map each token's selected experts to slots even when all experts are resident.
    bool sm120_v3_done = false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // Wave-3 sm120_v3 xl_sm120 direct-load IQ2/IQ3/IQ4_XS MoE (ActQ16, cos=1.00000000 vs FP32):
    // Strictly scoped to plain AR decode (`n_tok == 1 && !w.verify_exact`) so DFly2.1 verify keeps
    // uniform Rule-E Q8_1 arithmetic across w=1 and w=2..8 (100% lossless bit-exact parity + verify_dedup_v2!).
    if (resident && !asynchronous && !fetched && trace == nullptr && !w.verify_exact &&
        n_tok == 1 && k <= 16 &&
        own::sm120_v3_xl_enabled() &&
        own::sm120_v3_moe_supported(w.gate_exps_type, w.up_exps_type, w.down_exps_type)) {
        sm120_v3_done = own::sm120_v3_moe_run(
            w.gate_exps_type, w.up_exps_type, w.down_exps_type,
            w.resident->gate, w.resident->gate_stride,
            w.resident->up, w.resident->up_stride,
            w.resident->down, w.resident->down_stride,
            routed_in, slots, rw, latent,
            expert_dim, expert_ff, k, n_tok, swiglu_clamp, stream);
        if (sm120_v3_done && early_shared) {
            shared_expert(stream, q8_sh);
        }
    }
#endif
    bool window_striped = false;
    if (!sm120_v3_done && resident && want_resident_window && k == kWindowTopK &&
        w.gate_exps_type == w.up_exps_type) {
        static const bool vdedup_on = [] {
            const char* e = std::getenv("STRATA_HY4_FLASH_VERIFY_DEDUP_V2");
            return !e || std::atoi(e) != 0;
        }();
        const auto st = static_cast<cudaStream_t>(stream);
        const auto xb = own::act_size(expert_dim, 1);
        const auto hb = own::act_size(expert_ff, 1);
        if (size_wide_window && w_wide_plan_ws != nullptr &&
            w_entries <= own::kWideMaxEntries &&
            own::wide_verify_supported(w.gate_exps_type) &&
            own::wide_verify_supported(w.down_exps_type)) {
            // C11: 0-ULP bit-exact W=9..32 deduplicated MoE for SuffixSamV2 exact-match bursts!
            own::quantize_act(routed_in, w_xq, expert_dim, n_tok, stream);
            const auto wplan = own::make_wide_verify_plan(w_wide_plan_ws, w_entries);
            window_striped = own::wide_verify_moe_run(
                w.gate_exps_type, w.up_exps_type, w.down_exps_type,
                w.resident->gate, w.resident->gate_stride,
                w.resident->up, w.resident->up_stride,
                w.resident->down, w.resident->down_stride,
                w_xq, slots, n_tok, k, expert_dim, expert_ff, swiglu_clamp,
                w_hq, parts, wplan, stream);
        } else if (vdedup_on && n_tok >= 2 && n_tok <= 8 &&
            w_entries <= own::kVerifyDedupMaxEntries &&
            own::verify_dedup_supported(w.gate_exps_type) &&
            own::verify_dedup_supported(w.down_exps_type)) {
            // Zero window_repeat_k: quantize ONLY n_tok rows (16x less quant work) and carve
            // the <=18 KiB VerifyDedupPlan out of unused w_x (100% CUDA Graph capture safe).
            own::quantize_act(routed_in, w_xq, expert_dim, n_tok, stream);
            const auto plan = own::make_verify_dedup_plan(w_x, w_entries);
            window_striped = own::verify_dedup_moe_run(
                w.gate_exps_type, w.up_exps_type, w.down_exps_type,
                w.resident->gate, w.resident->gate_stride,
                w.resident->up, w.resident->up_stride,
                w.resident->down, w.resident->down_stride,
                w_xq, slots, n_tok, k, expert_dim, expert_ff, swiglu_clamp,
                w_hq, parts, plan, stream);
        }
        if (!window_striped && size_resident_window) {
            const int stripes = resident_stripe_groups();
            window_repeat_k<<<grid_for((long long) w_entries * expert_dim), kBlock, 0, st>>>(
                routed_in, w_x, expert_dim, w_entries);
            own::quantize_act(w_x, w_xq, expert_dim, w_entries, stream);
            window_striped = own::mmvq_window_striped_pair(
                w.gate_exps_type, w.resident->gate, w.resident->gate_stride, w.resident->up,
                w.resident->up_stride, w_xq, xb, w_gate, w_up, expert_dim, expert_ff, w_entries, stream,
                slots, stripes);
            if (window_striped) {
                own::swiglu_clamp_quantize_act_masked(w_gate, w_up, w_hq, expert_ff, w_entries,
                                                                  swiglu_clamp, slots, stream);
                window_striped = own::mmvq_window_striped(
                    w.down_exps_type, w.resident->down, w.resident->down_stride, w_hq, hb, parts, expert_ff,
                    expert_dim, w_entries, stream, slots, stripes);
            }
        }
        // Fall back when the paired kernel declines the input shape.
        static int said = 0;
        if (said++ == 0)
            std::fprintf(stderr, "HY4_FLASH_RESIDENT_STRIPES %s: dedup_v2=%d entries=%d n_tok=%d k=%d\n",
                         window_striped ? "engaged" : "DECLINED -> per-token loop", vdedup_on ? 1 : 0, w_entries,
                         n_tok, k);
    }
    std::vector<int32_t> host_ids;
    if (fetched) {
        host_ids.resize((std::size_t) k * n_tok);
        // Reading the selected IDs on the host synchronizes the routing stream.
        const auto t0 = std::chrono::steady_clock::now();
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        const auto t1 = std::chrono::steady_clock::now();
        // Report the CUDA error at the synchronization point.
        cudaError_t rc = cudaMemcpyAsync(host_ids.data(), ids, host_ids.size() * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream));
        if (rc == cudaSuccess) rc = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (rc != cudaSuccess) {
            std::size_t mfree = 0, mtot = 0;
            strata::hy4_flash::own::mem_info(&mfree, &mtot);
            cudaGetLastError();
            throw std::runtime_error(std::string("latent_moe: reading the routed expert ids back: ") +
                                     cudaGetErrorString(rc) + " (" +
                                     std::to_string((long) (mfree / (1024 * 1024))) + " MiB free of " +
                                     std::to_string((long) (mtot / (1024 * 1024))) +
                                     "; this is the streaming expert path, which runs when the tier "
                                     "cannot hold every expert - raise --expert-vram or lower the context)");
        }
        const auto t2 = std::chrono::steady_clock::now();
        g_route_backlog += std::chrono::duration<double>(t1 - t0).count();
        g_route_sync += std::chrono::duration<double>(t2 - t1).count();
        ++g_route_syncs;
    }

    // Group prompt rows by expert and stage misses in batches that fit the ring.
    // Every distinct routed expert must belong to a batch: the combine skips entries
    // with inv == -1. Accumulate each batch into latent to recover the full sum.
    bool staged_batched = false;
    if (fetched && w.stage_experts != nullptr && w.stage_batch_max > 0 && n_tok > 1 &&
        moe_mmq_usable(w.gate_exps_type, w.up_exps_type, w.down_exps_type, expert_dim, expert_ff, n_tok)) {
        // The ring's slot count is the launch's expert count, so the scratch is sized for THAT, not for
        // `n_expert` - a 64-slot ring needs far less than 512 experts' worth of bounds and cursors.
        const std::size_t need = use_fm2_sc
            ? latent_moe_fused_v2_scratch_bytes(expert_dim, expert_ff, std::max(n_expert, w.stage_n_slot), k, n_tok)
            : latent_moe_mmq_scratch_bytes(expert_dim, expert_ff, w.stage_n_slot, k, n_tok, w.stage_scratch_rows);
        const bool room = need != 0 && mmq_scratch != nullptr && mmq_scratch_bytes >= need;
        // The distinct routed experts of this chunk, in ascending order so the partition is deterministic
        // and a batch's contents do not depend on routing order.
        std::vector<int32_t> distinct;
        distinct.reserve((std::size_t) w.stage_batch_max);
        {
            std::vector<uint8_t> seen((std::size_t) n_expert, 0);
            for (std::size_t i = 0; i < host_ids.size(); ++i) {
                const int32_t e = host_ids[i];
                if (e >= 0 && e < n_expert) seen[(std::size_t) e] = 1;
            }
            for (int e = 0; e < n_expert; ++e)
                if (seen[(std::size_t) e]) distinct.push_back(e);
        }
        // Resident experts and staged misses use separate weight planes. Run the resident
        // set directly and split the misses into ring-sized batches. Assign each expert to
        // exactly one pass so every (token, pick) contribution is scattered once.
        std::vector<int32_t> resident_ids, miss_ids, host_slot;
        if (w.stage_slot_of != nullptr && w.stage_resident != nullptr && w.stage_resident_slots > 0) {
            host_slot.resize((std::size_t) n_expert);
            if (cudaMemcpyAsync(host_slot.data(), w.stage_slot_of, host_slot.size() * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)) == cudaSuccess &&
                cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) == cudaSuccess) {
                for (int32_t e : distinct) {
                    if (host_slot[(std::size_t) e] >= 0) resident_ids.push_back(e);
                    else miss_ids.push_back(e);
                }
            } else {
                cudaGetLastError();
                miss_ids = distinct;   // could not read the map: stage everything, as before
            }
        } else {
            miss_ids = distinct;
        }
        if (room && !distinct.empty()) {
            // Rewrite #1 + #2 + #3 fast path: run fused_moe_v2 directly over resident TierPool pointers
            // (`gate_ptrs/up_ptrs/down_ptrs`) and staged miss batches, accumulating directly into `latent`
            // with ZERO `parts` scatter, ZERO `moe_combine_multi`, and ZERO `moe_prepare_batches`!
            const std::size_t fm2_need = latent_moe_fused_v2_scratch_bytes(
                expert_dim, expert_ff, std::max(n_expert, w.stage_n_slot), k, n_tok);
            const bool use_fm2_staged =
                moe_fused_v2_usable(w.gate_exps_type, w.up_exps_type, w.down_exps_type,
                                    expert_dim, expert_ff, n_tok) &&
                fm2_need != 0 && mmq_scratch != nullptr && mmq_scratch_bytes >= fm2_need;
            if (use_fm2_staged) {
                std::size_t covered = 0;
                bool ok = true;
                bool has_accum = false;
                if (!resident_ids.empty() && !host_slot.empty()) {
                    ok = latent_moe_experts_fused_v2_ptrs(
                        routed_in, *w.stage_resident, host_slot.data(),
                        w.gate_exps_type, w.up_exps_type, w.down_exps_type,
                        expert_dim, expert_ff, n_expert, k, n_tok, ids, rw, swiglu_clamp,
                        latent, mmq_scratch, mmq_scratch_bytes, stream, /*accumulate=*/false);
                    if (ok) {
                        covered += resident_ids.size();
                        has_accum = true;
                    }
                }
                if (ok && !miss_ids.empty() && w.stage_plan != nullptr)
                    w.stage_plan(w.stage_block, miss_ids.data(), (int) miss_ids.size(), stream, w.stage_user);
                for (std::size_t at = 0; at < miss_ids.size() && ok; at += (std::size_t) w.stage_batch_max) {
                    const std::size_t n = std::min((std::size_t) w.stage_batch_max, miss_ids.size() - at);
                    std::vector<int32_t> batch(miss_ids.begin() + (long) at, miss_ids.begin() + (long) (at + n));
                    ExpertGroup rg{};
                    const int32_t* slot_dev = nullptr;
                    if (!w.stage_experts(w.stage_block, batch.data(), (int) n, &rg, &slot_dev, stream,
                                         w.stage_user)) {
                        ok = false;
                        break;
                    }
                    ok = latent_moe_experts_mmq(routed_in, rg, 0, w.gate_exps_type, w.up_exps_type,
                                                w.down_exps_type, expert_dim, expert_ff, n_expert, k, n_tok,
                                                ids, rw, swiglu_clamp, latent, mmq_scratch, mmq_scratch_bytes,
                                                stream, slot_dev, w.stage_n_slot, /*accumulate=*/has_accum,
                                                /*parts_out=*/nullptr, /*plan=*/nullptr);
                    if (w.stage_release != nullptr) {
                        if (!ok) throw std::runtime_error("latent_moe: pipelined fused_moe_v2 failed after staging");
                        w.stage_release(stream, w.stage_user);
                    }
                    if (ok) {
                        covered += n;
                        has_accum = true;
                    }
                }
                if (ok && covered != distinct.size())
                    throw std::runtime_error("latent_moe: fused_moe_v2 batches did not cover routed set");
                staged_batched = ok;
            }
            if (!staged_batched) {
            // Scatter each batch's outputs into parts before reducing over expert ranks.
            if (cudaMemsetAsync(parts, 0, (std::size_t) expert_dim * k * n_tok * sizeof(float),
                                static_cast<cudaStream_t>(stream)) != cudaSuccess)
                throw std::runtime_error("latent_moe: cannot clear the expert parts");
            std::size_t covered = 0;
            bool ok = true;
            // Resolve the resident workspace fallback BEFORE publishing one immutable row plan.
            if (!resident_ids.empty()) {
                const std::size_t rneed = latent_moe_mmq_scratch_bytes(expert_dim, expert_ff,
                    w.stage_resident_slots, k, n_tok, w.stage_scratch_rows);
                if (rneed == 0 || mmq_scratch_bytes < rneed) {
                    miss_ids.insert(miss_ids.end(), resident_ids.begin(), resident_ids.end());
                    std::sort(miss_ids.begin(), miss_ids.end()); resident_ids.clear();
                }
            }
            static const bool plan_on = [] {
                const char* v = std::getenv("STRATA_HY4_FLASH_PREFILL_ROW_PLAN");
                return v == nullptr || std::atoi(v) != 0;
            }();
            std::vector<MoeBatchPlan> row_plans;
            std::size_t plan_at = 0;
            if (plan_on) {
                std::vector<MoeBatchSpec> specs;
                if (!resident_ids.empty()) specs.push_back({host_slot, w.stage_resident_slots});
                for (std::size_t at = 0; at < miss_ids.size(); at += (std::size_t) w.stage_batch_max) {
                    MoeBatchSpec spec; spec.n_slots = w.stage_n_slot;
                    spec.slot_of.assign((std::size_t) n_expert, -1);
                    const std::size_t end = std::min(at + (std::size_t) w.stage_batch_max, miss_ids.size());
                    for (std::size_t j = at; j < end; ++j) spec.slot_of[(std::size_t) miss_ids[j]] = (int32_t) (j - at);
                    specs.push_back(std::move(spec));
                }
                row_plans = moe_prepare_batches(host_ids, specs, n_expert, k, n_tok, routed_in,
                                                w.gate_exps_type, expert_dim, stream);
            }
            // Run resident experts directly from the tier.
            if (!resident_ids.empty()) {
                const std::size_t rneed = latent_moe_mmq_scratch_bytes(expert_dim, expert_ff,
                                                                       w.stage_resident_slots, k, n_tok, w.stage_scratch_rows);
                if (rneed != 0 && mmq_scratch != nullptr && mmq_scratch_bytes >= rneed) {
                    ok = latent_moe_experts_mmq(routed_in, *w.stage_resident, 0, w.gate_exps_type,
                                                w.up_exps_type, w.down_exps_type, expert_dim, expert_ff,
                                                n_expert, k, n_tok, ids, rw, swiglu_clamp, latent,
                                                mmq_scratch, mmq_scratch_bytes, stream, w.stage_slot_of,
                                                w.stage_resident_slots, false, parts,
                                                plan_on ? &row_plans.at(plan_at++) : nullptr);
                    if (ok) covered += resident_ids.size();
                } else {
                    // no room for the pool-wide launch: fold them back into the staged batches
                    miss_ids.insert(miss_ids.end(), resident_ids.begin(), resident_ids.end());
                    std::sort(miss_ids.begin(), miss_ids.end());
                    resident_ids.clear();
                }
            }
            if (ok && !miss_ids.empty() && w.stage_plan != nullptr)
                w.stage_plan(w.stage_block, miss_ids.data(), (int) miss_ids.size(), stream, w.stage_user);
            // ---- pass 2: the misses, in ring-sized batches.
            for (std::size_t at = 0; at < miss_ids.size() && ok; at += (std::size_t) w.stage_batch_max) {
                const std::size_t n = std::min((std::size_t) w.stage_batch_max, miss_ids.size() - at);
                std::vector<int32_t> batch(miss_ids.begin() + (long) at, miss_ids.begin() + (long) (at + n));
                ExpertGroup rg{};
                const int32_t* slot_dev = nullptr;
                if (!w.stage_experts(w.stage_block, batch.data(), (int) n, &rg, &slot_dev, stream,
                                     w.stage_user)) {
                    ok = false;
                    break;
                }
                ok = latent_moe_experts_mmq(routed_in, rg, 0, w.gate_exps_type, w.up_exps_type,
                                            w.down_exps_type, expert_dim, expert_ff, n_expert, k, n_tok,
                                            ids, rw, swiglu_clamp, latent, mmq_scratch, mmq_scratch_bytes,
                                            stream, slot_dev, w.stage_n_slot, /*accumulate=*/false,
                                            /*parts_out=*/parts, plan_on ? &row_plans.at(plan_at++) : nullptr);
                if (w.stage_release != nullptr) {
                    if (!ok) throw std::runtime_error("latent_moe: pipelined MMQ failed after staging");
                    w.stage_release(stream, w.stage_user);
                }
                if (ok) covered += n;
            }
            // ONE COMBINE, after every batch has scattered. This is the same call the per-token path makes,
            // so the weighted sum is the same function with the same rounding.
            if (ok)
                own::moe_combine_multi(parts, rw, nullptr, latent, expert_dim, k, n_tok, stream);
            if (plan_on) moe_finish_batches(stream);
            if (ok && covered != distinct.size())
                throw std::runtime_error("latent_moe: the expert batches did not cover the routed set (" +
                                         std::to_string(covered) + " of " +
                                         std::to_string(distinct.size()) + ") - the result would be a "
                                         "silently short weighted sum");
            staged_batched = ok;
            }
            // EVERY 41st CALL, i.e. once a chunk rather than once a process: the first chunk always finds
            // the cache empty, so "0 resident" there says nothing about whether the split works.
            static int said = 0;
            if (said++ % 41 == 0)
                std::fprintf(stderr,
                             "HY4_FLASH_PREFILL_BATCH %s: %zu distinct (%zu resident in place, %zu staged in "
                             "%zu batches of %d), n_tok=%d\n",
                             staged_batched ? "engaged" : "DECLINED -> per-token", distinct.size(),
                             resident_ids.size(), miss_ids.size(),
                             (miss_ids.size() + (std::size_t) w.stage_batch_max - 1) /
                                 (std::size_t) w.stage_batch_max,
                             w.stage_batch_max, n_tok);
        }
    }
    // The stripe path has already written every entry of `parts`; it still owes the weighted sum, and it
    // owes it through the SAME call the loop below makes so the rounding is one function, not two.
    if (window_striped)
        own::moe_combine_multi(parts, rw, nullptr, latent, expert_dim, k, n_tok, stream);
    capture_probe(stream, "the stripes decision / combine");
    if (!staged_batched && !window_striped && !sm120_v3_done) {
    const std::size_t q8_col = own::act_size(expert_ff, 1);
    if (window) {
        // Batch all token/expert pairs for exact window verification.
        const int G = k * n_tok;
        const std::size_t in_col = own::act_size(expert_dim, 1);
        own::quantize_act(routed_in, wq8_all, expert_dim, n_tok, stream);
        moe_window_plan_k<<<1, (G + 31) / 32 * 32, 0, static_cast<cudaStream_t>(stream)>>>(slots, G, k, w_idx,
                                                                                          w_tok, w_inv);
        kernels::gather_rows(static_cast<const uint8_t*>(wq8_all), (int64_t) in_col, w_tok, G,
                             static_cast<uint8_t*>(wq8_rep), stream);
        ExpertGroup grp = *w.resident;
        const bool fused_win = fused_gu_swiglu_on() && w.gate_exps_type == w.up_exps_type &&
            try_fused_gu_window_pair(w.gate_exps_type, grp.gate, grp.gate_stride, grp.up, grp.up_stride,
                                     wq8_rep, in_col, wq8_ff, expert_dim, expert_ff, G, swiglu_clamp,
                                     w_idx, n_tok, stream);
        if (!fused_win) {
            if (w.gate_exps_type != w.up_exps_type ||
                !own::mmvq_window(w.gate_exps_type, grp.gate, grp.gate_stride, wq8_rep, in_col,
                                             we_gate, expert_dim, expert_ff, G, stream, w_idx,
                                             grp.up, grp.up_stride, we_up)) {
                own::mmvq_grouped_context(w.gate_exps_type, grp.gate, grp.gate_stride, wq8_rep, in_col,
                                                     we_gate, expert_dim, expert_ff, G, stream, w_idx, 1);
                own::mmvq_grouped_context(w.up_exps_type, grp.up, grp.up_stride, wq8_rep, in_col, we_up,
                                                     expert_dim, expert_ff, G, stream, w_idx, 1);
            }
            own::swiglu_clamp_quantize_act(we_gate, we_up, wq8_ff, expert_ff, G, swiglu_clamp, stream);
        }
        if (!own::mmvq_window(w.down_exps_type, grp.down, grp.down_stride, wq8_ff, q8_col, wparts,
                                         expert_ff, expert_dim, G, stream, w_idx))
            own::mmvq_grouped_context(w.down_exps_type, grp.down, grp.down_stride, wq8_ff, q8_col,
                                                 wparts, expert_ff, expert_dim, G, stream, w_idx, 1);
        kernels::gather_rows(reinterpret_cast<const uint8_t*>(wparts), (int64_t) expert_dim * (int64_t) f, w_inv,
                             G, reinterpret_cast<uint8_t*>(parts), stream);
    }
    const bool wide_ok = false;  // the token-major wide pair form is not part of the own decode kernels
    if (window || wide_ok) {
        // STRATA_HY4_FLASH_DFLY_MOE_CHECK=1 (diagnostic; synchronises): the per-token resident calls the loop below
        // makes, on the same inputs, into the window's own buffers, and every part compared byte for byte.
        static const bool check = [] {
            const char* v = std::getenv("STRATA_HY4_FLASH_DFLY_MOE_CHECK");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (check) {
            const std::size_t G = (std::size_t) k * n_tok;
            const std::size_t np = (std::size_t) expert_dim * G;
            std::vector<uint32_t> got(np), ref(np);
            cudaMemcpyAsync(got.data(), parts, np * 4, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream));
            for (int t = 0; t < n_tok; ++t) {
                own::quantize_act(routed_in + (std::size_t) t * expert_dim, q8_in, expert_dim, 1, stream);
                const int32_t* idx = slots + (std::size_t) t * k;
                ExpertGroup lgrp = *w.resident;
                lgrp.index = idx;
                if (w.gate_exps_type != w.up_exps_type ||
                    !own::mmvq_grouped_pair(w.gate_exps_type, lgrp.gate, lgrp.gate_stride, lgrp.up,
                                                       lgrp.up_stride, q8_in, 0, e_gate, e_up, expert_dim, expert_ff,
                                                       k, stream, idx, 1)) {
                    own::mmvq_grouped_context(w.gate_exps_type, lgrp.gate, lgrp.gate_stride, q8_in, 0,
                                                         e_gate, expert_dim, expert_ff, k, stream, idx, 1);
                    own::mmvq_grouped_context(w.up_exps_type, lgrp.up, lgrp.up_stride, q8_in, 0, e_up,
                                                         expert_dim, expert_ff, k, stream, idx, 1);
                }
                own::swiglu_clamp_quantize_act(e_gate, e_up, q8_ff, expert_ff, k, swiglu_clamp, stream);
                own::mmvq_grouped_context(w.down_exps_type, lgrp.down, lgrp.down_stride, q8_ff, q8_col,
                                                     wparts + (std::size_t) t * k * expert_dim, expert_ff, expert_dim,
                                                     k, stream, idx, 1);
            }
            cudaMemcpyAsync(ref.data(), wparts, np * 4, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream));
            cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
            std::size_t bad = 0;
            for (std::size_t x = 0; x < np; ++x) bad += got[x] != ref[x];
            std::vector<int32_t> hs((std::size_t) G);
            cudaMemcpy(hs.data(), slots, hs.size() * 4, cudaMemcpyDeviceToHost);
            std::sort(hs.begin(), hs.end());
            const long distinct = std::unique(hs.begin(), hs.end()) - hs.begin();
            static std::size_t calls = 0, values = 0, bad_calls = 0;
            ++calls;
            values += np;
            bad_calls += bad != 0;
            std::fprintf(stderr, "DFLY_MOE_CHECK n_tok %d: %ld distinct of %zu picks, %zu/%zu parts differ "
                         "(%zu calls, %zu values, %zu calls differ)\n",
                         n_tok, distinct, G, bad, np, calls, values, bad_calls);
        }
    }
    for (int t = 0; t < ((window || wide_ok) ? 0 : n_tok); ++t) {
        // Token t's column is already contiguous in routed_in.
        (void) one_in;
        own::quantize_act(routed_in + (std::size_t) t * expert_dim, q8_in, expert_dim, 1,
                                      stream);

        // Resolve the selected experts to their resident or staged slots.
        ExpertGroup grp;
        if (asynchronous) {
            grp = w.async_group->planes;
            if(single_phase)
                {
            if(device_epoch) expert_wait_all_device_epoch_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
                    w.async_group->mailbox,w.async_group->hit_index,device_epoch);
            else expert_wait_all_device_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
                    w.async_group->mailbox,w.async_group->hit_index);
        }
            else if (w.async_group->device_slot_of != nullptr)
                {
            if(device_epoch) expert_wait_plan_device_epoch_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
                    w.async_group->mailbox,w.async_group->hit_index,w.async_group->miss_index,device_epoch);
            else expert_wait_plan_device_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
                    w.async_group->mailbox,w.async_group->hit_index,w.async_group->miss_index);
        }
            else
                expert_wait_plan_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
                    w.async_group->mailbox,w.async_group->hit_index,w.async_group->miss_index);
        } else if (resident) {
            grp = *w.resident;
            grp.index = slots + (std::size_t) t * k;
        } else if (fetched) {
            if (!w.fetch_experts(host_ids.data() + (std::size_t) t * k, k, &grp, stream, w.fetch_user))
                throw std::runtime_error("latent_moe: fetch_experts failed");
        } else {
            grp.gate = w.gate_exps;  grp.gate_stride = gu_b;
            grp.up = w.up_exps;      grp.up_stride = up_b;
            grp.down = w.down_exps;  grp.down_stride = dn_b;
            grp.index = ids + (std::size_t) t * k;
        }

        // Group the selected gate, up and down projections by expert.
        for (int phase=0;phase<(asynchronous && !single_phase?2:1);++phase) {
        if (asynchronous) {
            if (phase==1) {
                if (w.async_group->device_slot_of != nullptr)
                    {
            if(device_epoch) expert_wait_miss_device_epoch_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
                        w.async_group->mailbox,w.async_group->miss_index,device_epoch);
            else expert_wait_miss_device_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
                        w.async_group->mailbox,w.async_group->miss_index);
        }
                else
                    expert_wait_miss_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(
                        w.async_group->mailbox,w.async_group->miss_index);
            }
            grp.index=phase==0?w.async_group->hit_index:w.async_group->miss_index;
        }
        // w13: gate and up in one launch when they are the same type. Same activation, same shape, same
        // expert index - only the bank and the output differ.
        static const bool compact_pair_gu=[] {
            const char* e=std::getenv("STRATA_HY4_FLASH_COMPACT_PAIR_GU");return e==nullptr||std::atoi(e)!=0;
        }();
        static const bool resident_pair_gu=[] {
            const char* e=std::getenv("STRATA_HY4_FLASH_RESIDENT_PAIR_GU");return e==nullptr||std::atoi(e)!=0;
        }();
        // Contiguous [gate; up] Blackwell Wave-2 path (sm120_moe_gu): when TierPool provides a packed
        // [2*expert_ff, expert_dim] plane and STRATA_HY4_FLASH_SM120_MOE_GU=1, execute gate+up+SwiGLU+Q8
        // in one Blackwell grouped GEMV + fused quantize!
        const bool sm120_gu_done = (grp.gate_up != nullptr && grp.gate_up_stride != 0 &&
            own::sm120_moe_gu_enabled() && trace == nullptr &&
            w.gate_exps_type == w.up_exps_type && ctx_n_tok == 1 &&
            !(compact_miss && phase == 1) &&
            own::sm120_moe_gate_up_swiglu(
                w.gate_exps_type, grp.gate_up, grp.gate_up_stride, q8_in, 0,
                e_gate, q8_ff, expert_dim, expert_ff, k, swiglu_clamp, grp.index,
                asynchronous && (!single_phase || w.async_group->cpu_parts != nullptr), stream));
        // Separate opt-in for the resident half of the two-phase partial-cache path.
        // Single-phase and fully resident paths retain their original PDL dispatch.
        const bool fused_routed = sm120_gu_done || (fused_gu_swiglu_on() && trace == nullptr &&
            w.gate_exps_type == w.up_exps_type && ctx_n_tok == 1 &&
            try_fused_gu_grouped_pair(w.gate_exps_type, grp.gate, grp.gate_stride, grp.up, grp.up_stride,
                                      q8_in, 0, q8_ff, expert_dim, expert_ff, k, swiglu_clamp,
                                      grp.index, stream));
        if (!fused_routed) {
            const bool pair_requested=(compact_pair_gu && compact_miss && phase==1) ||
                (resident_pair_gu && asynchronous && !single_phase && phase==0);
            const bool compact_paired=pair_requested && w.gate_exps_type==w.up_exps_type &&
                own::mmvq_grouped_compact_pair(w.gate_exps_type,grp.gate,grp.gate_stride,
                    grp.up,grp.up_stride,q8_in,0,e_gate,e_up,expert_dim,expert_ff,k,stream,grp.index,ctx_n_tok);
            if (compact_paired) {
                static int said = 0;
                if (said++ == 0)
                    std::fprintf(stderr, "HY4_FLASH_PAIR_GU engaged: type %d, phase %d, %s\n", w.gate_exps_type, phase,
                                 asynchronous ? (single_phase ? "async single-phase" : "async two-phase")
                                              : "synchronous");
            }
            if (!compact_paired && ((compact_miss && phase == 1) || w.gate_exps_type != w.up_exps_type ||
                !own::mmvq_grouped_pair(w.gate_exps_type, grp.gate, grp.gate_stride, grp.up,
                                                   grp.up_stride, q8_in, 0, e_gate, e_up, expert_dim,
                                                   expert_ff, k, stream, grp.index, ctx_n_tok))) {
                (compact_miss && phase == 1 ? own::mmvq_grouped_compact_miss : own::mmvq_grouped_context)(w.gate_exps_type, grp.gate, grp.gate_stride, q8_in, 0,
                                                     e_gate, expert_dim, expert_ff, k, stream, grp.index, ctx_n_tok);
                (compact_miss && phase == 1 ? own::mmvq_grouped_compact_miss : own::mmvq_grouped_context)(w.up_exps_type, grp.up, grp.up_stride, q8_in, 0, e_up,
                                                     expert_dim, expert_ff, k, stream, grp.index, ctx_n_tok);
            }
            if (trace != nullptr && t == 0 && asynchronous) {
                expert_trace_masked_k<<<grid_for(expert_ff),kBlock,0,static_cast<cudaStream_t>(stream)>>>(
                    e_gate,e_up,trace_gate,trace_up,grp.index,expert_ff);
            }
            if (trace != nullptr && t == 0 && !asynchronous) {
                cudaMemcpyAsync(trace_gate, e_gate, (std::size_t) expert_ff * sizeof(float),
                                cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream));
                cudaMemcpyAsync(trace_up, e_up, (std::size_t) expert_ff * sizeof(float),
                                cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream));
            }
            if (asynchronous && (!single_phase || w.async_group->cpu_parts != nullptr))
                own::swiglu_clamp_quantize_act_masked(e_gate,e_up,q8_ff,expert_ff,k,swiglu_clamp,grp.index,stream);
            else own::swiglu_clamp_quantize_act(e_gate, e_up, q8_ff, expert_ff, k, swiglu_clamp, stream);
        }
        // The parts are [expert_dim, k, n_tok]: token-major with the k experts contiguous, which is both
        // what the grouped kernel writes and what own::moe_combine_multi reads.
        (compact_miss && phase == 1 ? own::mmvq_grouped_compact_miss : own::mmvq_grouped_context)(w.down_exps_type, grp.down, grp.down_stride, q8_ff, q8_col,
                                             parts + (std::size_t) t * k * expert_dim, expert_ff,
                                             expert_dim, k, stream, grp.index, w.verify_exact ? 1 : ctx_n_tok);
        if (early_shared && phase == 0) shared_expert(stream, q8_sh);
        } // original-rank resident/miss phases join before combine
        if (t == 0) capture_probe(stream, "the per-token loop's first token");
    }

    if (asynchronous && w.async_group->cpu_parts != nullptr) {
        // ...and stops here, BEFORE the join. Everything after this point is the GPU standing still until
        // the CPU's rows land, which is the other branch's time, not this one's.
        if (w.async_group->split_stats != nullptr)
            expert_split_stamp_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(w.async_group->split_stats, 1);
        if (use_direct_cpu_parts)
            {
            if(device_epoch) expert_cpu_wait_results_epoch_k<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(w.async_group->mailbox,device_epoch);
            else expert_cpu_wait_results_k<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(w.async_group->mailbox);
        }
        else
            {
            if(device_epoch) expert_cpu_merge_epoch_k<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(
                w.async_group->mailbox, w.async_group->cpu_parts, parts, expert_dim,device_epoch);
            else expert_cpu_merge_k<<<1,128,0,static_cast<cudaStream_t>(stream)>>>(
                w.async_group->mailbox, w.async_group->cpu_parts, parts, expert_dim);
        }
    }

    // The weighted sum, in the latent space. NO shared row here - the shared expert is added after
    // routed_up. The batched path has already written `latent`, in this same k order and rounding.
    own::moe_combine_multi(parts, rw, nullptr, latent, expert_dim, k, n_tok, stream);
    }  // !staged_batched: the per-token path
    }  // !batched

    // ---- back to full width, applied ONCE to the sum
    const MatIn lat = mat_stage(cur_in.mc, latent, q8, expert_dim, n_tok, stream, kSiteRoutedUp);
    capture_probe(stream, "the expert path (loop or stripes) + combine");
    mat_apply(lat, w.routed_up_type, w.routed_up, out, expert_dim, n_embd, n_tok, stream, kSiteRoutedUp);
    capture_probe(stream, "routed_up");

    // Start the shared expert here if it was not already dispatched to its own stream.
    if (!use_peer_shexp && fork == nullptr && !fork_shared && !early_shared && !peer_ran_shared) {
        if (cur_in.q8 == nullptr)
            cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, n_tok, stream, kSiteShexpGU);
        shared_expert(stream, q8_sh);
    }

    if (trace != nullptr) {
        trace->routed_in = routed_in;
        trace->parts = parts;
        trace->latent = latent;
        trace->shexp = shexp;
        trace->ids = ids;
        trace->weights = rw;
        trace->logits = logits;
        trace->first_gate = trace_gate;
        trace->first_up = trace_up;
        trace->ids32 = w.want_top32 ? ids32 : nullptr;
        trace->scores32 = w.want_top32 ? scores32 : nullptr;
    }

    // ---- JOIN, before `shexp` is read.
    if (fork != nullptr) {
        if (cudaEventRecord(fork->join, fork->stream) != cudaSuccess ||
            cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), fork->join, 0) != cudaSuccess)
            throw std::runtime_error("latent_moe: the shared expert's stream could not rejoin the pass");
    }
    if (fork_shared && cudaStreamWaitEvent(static_cast<cudaStream_t>(stream),
            static_cast<cudaEvent_t>(w.async_group->shared_join_event), 0) != cudaSuccess)
        throw std::runtime_error("latent_moe: async shared branch join");
    const bool fused_hc_out = w.hc_out != nullptr && w.hc_residual != nullptr && w.hc_post != nullptr &&
                              w.hc_streams == 4 && n_tok >= 1 && n_tok <= 16 && n_embd > 2048 && n_embd <= 4096;
    if (use_peer_shexp) {
        if (fused_hc_out && n_tok == 1 && trace == nullptr) {
            w.peer_shexp->receive_post_rms(w.peer_shexp->ctx, w.peer_shexp->block, out, w.post_norm,
                                           w.hc_residual, w.hc_post, w.hc_out, rms_eps, stream);
        } else {
            w.peer_shexp->receive_add_rms(w.peer_shexp->ctx, w.peer_shexp->block, out,
                                          trace != nullptr ? shexp : nullptr, w.post_norm, rms_eps, stream);
        }
    } else if (fused_hc_out) {
        add_post_rms_streams_k<<<static_cast<unsigned>(n_tok), 512, 0, static_cast<cudaStream_t>(stream)>>>(
            out, shexp, w.post_norm, w.hc_residual, w.hc_post, w.hc_out, n_embd, rms_eps);
    } else if (attn_fuse_decode_on()) {
        if (n_embd <= 256)
            launch_pdl(add_rms_norm_k<64>, dim3(static_cast<unsigned>(n_tok)), dim3(64), 0,
                       static_cast<cudaStream_t>(stream), out, shexp, w.post_norm, n_embd, rms_eps);
        else if (n_embd <= 2048)
            launch_pdl(add_rms_norm_k<256>, dim3(static_cast<unsigned>(n_tok)), dim3(256), 0,
                       static_cast<cudaStream_t>(stream), out, shexp, w.post_norm, n_embd, rms_eps);
        else
            launch_pdl(add_rms_norm_k<512>, dim3(static_cast<unsigned>(n_tok)), dim3(512), 0,
                       static_cast<cudaStream_t>(stream), out, shexp, w.post_norm, n_embd, rms_eps);
    } else {
        launch_pdl(add_inplace_k, grid_for((long long) n_embd * n_tok), kBlock, 0,
                   static_cast<cudaStream_t>(stream), out, shexp, (long long) n_embd * n_tok);
        own::rms_norm_weighted_wide(out, w.post_norm, n_tok, n_embd, rms_eps, stream);
    }

    if(windowed) {
        window_done_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(w.window->mailbox);
        if (w.window->stagger_mid > 0 && w.window->stagger_mid < n_tok && w.window->mailbox_b != nullptr)
            window_done_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(w.window->mailbox_b);
    }
    if (asynchronous) {
            if(device_epoch) expert_done_epoch_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(w.async_group->mailbox,device_epoch);
            else expert_done_k<<<1,32,0,static_cast<cudaStream_t>(stream)>>>(w.async_group->mailbox);
        }
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("latent_moe: ") + cudaGetErrorString(e));
}

void latent_moe_window_issue_group(const float* cur, const LatentMoeWeights& w, int n_embd, int expert_dim,
                                   int n_expert, int k, int nt_grp, int group_id, float routed_scale,
                                   float* routed_in_out, float* rw_out, void* scratch, void* stream,
                                   const MatIn& cur_in) {
    if (!w.window || nt_grp <= 0 || k != kWindowTopK)
        throw std::invalid_argument("latent_moe_window_issue_group: invalid window descriptor");
    char* p = static_cast<char*>(scratch);
    auto take = [&p](std::size_t bytes) { void* at = p; p += (bytes + 15) & ~(std::size_t) 15; return at; };
    float* logits = (float*) take((std::size_t) n_expert * nt_grp * sizeof(float));
    int32_t* ids = (int32_t*) take((std::size_t) k * nt_grp * sizeof(int32_t));
    void* q8 = take(own::act_size(n_embd, nt_grp));
    MatIn cur_im = cur_in;
    if (cur_im.q8 == nullptr) cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, nt_grp, stream, kSiteRoutedDn);
    if (!mat_router_f32(cur_im.mc, w.gate_inp, cur, logits, n_embd, n_expert, nt_grp, stream))
        mat_f32(w.gate_inp, cur, logits, n_embd, n_expert, nt_grp, stream);
    if (w.expert_mask != nullptr)
        own::router_sigmoid_masked(logits, w.exp_probs_b, w.expert_mask, ids, rw_out, n_expert, k, nt_grp, routed_scale, stream);
    else if (w.route_prior_lambda > 0.0f && w.route_prior_slots != nullptr)
        own::router_sigmoid_prior(logits, w.exp_probs_b, w.route_prior_slots, w.route_prior_lambda,
                                  ids, rw_out, n_expert, k, nt_grp, routed_scale, stream);
    else
        own::router_sigmoid(logits, w.exp_probs_b, ids, rw_out, n_expert, k, nt_grp, routed_scale, stream);
    if (w.expert_stats_dev != nullptr && w.expert_stats_layer >= 0)
        own::record_expert_stats(ids, rw_out, w.expert_stats_dev, w.expert_stats_layer, n_expert, k, nt_grp, routed_scale, stream);
    WindowMailbox* mb = (group_id == 0) ? w.window->mailbox : w.window->mailbox_b;
    float* cpu_in = (group_id == 0) ? w.window->cpu_input : w.window->cpu_input_b;
    auto s = static_cast<cudaStream_t>(stream);
    window_publish_k<<<1, 128, 0, s>>>(mb, ids, nt_grp * k);
    mat_apply(cur_im, w.routed_down_type, w.routed_down, routed_in_out, n_embd, expert_dim, nt_grp, stream,
              kSiteRoutedDn);
    if (cpu_in != nullptr)
        window_cpu_input_k<<<1, 256, 0, s>>>(mb, routed_in_out, cpu_in, nt_grp * expert_dim);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("latent_moe_window_issue_group: ") + cudaGetErrorString(e));
}

void latent_moe_window_collect_group(const float* cur, const float* routed_in, const float* rw,
                                     const LatentMoeWeights& w, int n_embd, int expert_dim, int expert_ff,
                                     int k, int nt_grp, int group_id, float swiglu_clamp, float rms_eps,
                                     float* out, void* scratch, void* stream, const MatIn& cur_in) {
    if (!w.window || nt_grp <= 0 || k != kWindowTopK)
        throw std::invalid_argument("latent_moe_window_collect_group: invalid window descriptor");
    auto& d = *w.window;
    const int n = nt_grp * kWindowTopK;
    auto s = static_cast<cudaStream_t>(stream);
    // Use Group A's or Group B's disjoint half of d.scratch so Group A and B never collide.
    const int mid = d.stagger_mid > 0 ? d.stagger_mid : nt_grp;
    const int total_n = kWindowEntries;
    char* wp = static_cast<char*>(d.scratch);
    auto wtake = [&](std::size_t b) { void* q = wp; wp += (b + 15) & ~std::size_t(15); return q; };
    float* wx = (float*) wtake((std::size_t) total_n * expert_dim * 4);
    float* wgate = (float*) wtake((std::size_t) total_n * expert_ff * 4);
    float* wup = (float*) wtake((std::size_t) total_n * expert_ff * 4);
    const auto xb = own::act_size(expert_dim, 1), hb = own::act_size(expert_ff, 1);
    void* wxq = wtake(total_n * xb);
    void* whq = wtake(total_n * hb);
    const int entry_off = (group_id == 0) ? 0 : (mid * kWindowTopK);

    char* p = static_cast<char*>(scratch);
    auto take = [&p](std::size_t bytes) { void* at = p; p += (bytes + 15) & ~(std::size_t) 15; return at; };
    float* parts = (float*) take((std::size_t) expert_dim * n * sizeof(float));
    float* latent = (float*) take((std::size_t) expert_dim * nt_grp * sizeof(float));
    float* shexp = (float*) take((std::size_t) n_embd * nt_grp * sizeof(float));
    float* sh_gate = (float*) take((std::size_t) expert_ff * nt_grp * sizeof(float));
    float* sh_up = (float*) take((std::size_t) expert_ff * nt_grp * sizeof(float));
    void* q8 = take(own::act_size(n_embd > expert_ff ? n_embd : expert_ff, nt_grp));
    void* q8_sh = take(own::act_size(expert_ff, nt_grp));

    float* gx = wx + (std::size_t) entry_off * expert_dim;
    void* gxq = (char*) wxq + (std::size_t) entry_off * xb;
    float* ggate = wgate + (std::size_t) entry_off * expert_ff;
    float* gup = wup + (std::size_t) entry_off * expert_ff;
    void* ghq = (char*) whq + (std::size_t) entry_off * hb;

    window_repeat_k<<<grid_for((long long) n * expert_dim), kBlock, 0, s>>>(routed_in, gx, expert_dim, n);
    own::quantize_act(gx, gxq, expert_dim, n, stream);
    WindowMailbox* mb = (group_id == 0) ? d.mailbox : d.mailbox_b;
    int32_t* dev_idx = (group_id == 0) ? d.index : d.index_b;
    const float* cpu_parts = (group_id == 0) ? d.cpu_parts : d.cpu_parts_b;
    window_experts_collect_group(mb, dev_idx, cpu_parts, parts, d, w, gxq, ggate, gup, ghq,
                                 expert_dim, expert_ff, nt_grp, kWindowStage / 2, swiglu_clamp, stream);
    own::moe_combine_multi(parts, rw, nullptr, latent, expert_dim, k, nt_grp, stream);

    // routed_up + shared_expert + add + post_norm (+ optional fused hc_post)
    const MatIn lat = mat_stage(cur_in.mc, latent, q8, expert_dim, nt_grp, stream, kSiteRoutedUp);
    mat_apply(lat, w.routed_up_type, w.routed_up, out, expert_dim, n_embd, nt_grp, stream, kSiteRoutedUp);
    MatIn cur_im = cur_in;
    if (cur_im.q8 == nullptr) cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, nt_grp, stream, kSiteShexpGU);
    if (mat_gemm_path(cur_im.mc, nt_grp, kSiteShexpGU) || w.gate_shexp_type != w.up_shexp_type ||
        !own::mmvq_pair(w.gate_shexp_type, w.gate_shexp, w.up_shexp, cur_im.q8, sh_gate,
                        sh_up, n_embd, expert_ff, nt_grp, stream)) {
        mat_apply(cur_im, w.gate_shexp_type, w.gate_shexp, sh_gate, n_embd, expert_ff, nt_grp, stream, kSiteShexpGU);
        mat_apply(cur_im, w.up_shexp_type, w.up_shexp, sh_up, n_embd, expert_ff, nt_grp, stream, kSiteShexpGU);
    }
    if (w.down_shexp_type == 30 || w.down_shexp_type == 0 || mat_gemm_path(cur_im.mc, nt_grp, kSiteShexpDn)) {
        launch_pdl(swiglu_plain_k, grid_for((long long) expert_ff * nt_grp), kBlock, 0, s,
                   sh_gate, sh_up, (long long) expert_ff * nt_grp);
        const MatIn h = (w.down_shexp_type == 30 || w.down_shexp_type == 0)
                            ? mat_staged(cur_im.mc, sh_gate, q8_sh, expert_ff, nt_grp, stream, kSiteShexpDn)
                            : mat_stage(cur_im.mc, sh_gate, q8_sh, expert_ff, nt_grp, stream, kSiteShexpDn);
        mat_apply(h, w.down_shexp_type, w.down_shexp, shexp, expert_ff, n_embd, nt_grp, stream, kSiteShexpDn);
    } else {
        own::swiglu_quantize_act(sh_gate, sh_up, q8_sh, expert_ff, nt_grp, stream);
        mat_apply(mat_staged(cur_im.mc, sh_gate, q8_sh, expert_ff, nt_grp, stream), w.down_shexp_type,
                  w.down_shexp, shexp, expert_ff, n_embd, nt_grp, stream, kSiteShexpDn);
    }
    const bool fused_hc_out = w.hc_out != nullptr && w.hc_residual != nullptr && w.hc_post != nullptr &&
                              w.hc_streams == 4 && nt_grp >= 1 && nt_grp <= 16 && n_embd > 2048 && n_embd <= 4096;
    if (fused_hc_out) {
        add_post_rms_streams_k<<<static_cast<unsigned>(nt_grp), 512, 0, s>>>(
            out, shexp, w.post_norm, w.hc_residual, w.hc_post, w.hc_out, n_embd, rms_eps);
    } else {
        launch_pdl(add_inplace_k, grid_for((long long) n_embd * nt_grp), kBlock, 0, s,
                   out, shexp, (long long) n_embd * nt_grp);
        own::rms_norm_weighted_wide(out, w.post_norm, nt_grp, n_embd, rms_eps, stream);
    }
    window_done_k<<<1, 32, 0, s>>>(mb);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("latent_moe_window_collect_group: ") + cudaGetErrorString(e));
}

void latent_moe_prepare(const float* cur, const LatentMoeWeights& w, int n_embd, int expert_dim,
                        int expert_ff, int n_expert, int k, int n_tok, float routed_scale,
                        float* routed_in_out, int32_t* ids_out, float* rw_out, float* shexp_out,
                        void* scratch, void* stream, const MatIn& cur_in) {
    char* p = static_cast<char*>(scratch);
    auto take = [&p](std::size_t bytes) {
        void* at = p;
        p += (bytes + 15) & ~(std::size_t) 15;
        return at;
    };
    const std::size_t f = sizeof(float);
    float* logits = (float*) take((std::size_t) n_expert * n_tok * f);
    float* sh_gate = (float*) take((std::size_t) expert_ff * n_tok * f);
    float* sh_up = (float*) take((std::size_t) expert_ff * n_tok * f);
    void* q8 = take(own::act_size(n_embd > expert_ff ? n_embd : expert_ff, n_tok));
    void* q8_sh = take(own::act_size(expert_ff, n_tok));
    MatIn cur_im = cur_in;
    if (cur_im.q8 == nullptr) cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, n_tok, stream, kSiteRoutedDn);
    if (!mat_router_f32(cur_im.mc, w.gate_inp, cur, logits, n_embd, n_expert, n_tok, stream))
        mat_f32(w.gate_inp, cur, logits, n_embd, n_expert, n_tok, stream);
    if (w.expert_mask != nullptr)
        own::router_sigmoid_masked(logits, w.exp_probs_b, w.expert_mask, ids_out, rw_out, n_expert, k, n_tok, routed_scale, stream);
    else if (w.route_prior_lambda > 0.0f && w.route_prior_slots != nullptr)
        own::router_sigmoid_prior(logits, w.exp_probs_b, w.route_prior_slots, w.route_prior_lambda,
                                  ids_out, rw_out, n_expert, k, n_tok, routed_scale, stream);
    else
        own::router_sigmoid(logits, w.exp_probs_b, ids_out, rw_out, n_expert, k, n_tok, routed_scale, stream);
    if (w.expert_stats_dev != nullptr && w.expert_stats_layer >= 0)
        own::record_expert_stats(ids_out, rw_out, w.expert_stats_dev, w.expert_stats_layer, n_expert, k, n_tok, routed_scale, stream);
    mat_apply(cur_im, w.routed_down_type, w.routed_down, routed_in_out, n_embd, expert_dim, n_tok, stream,
              kSiteRoutedDn);
    if (cur_in.q8 == nullptr)
        cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, n_tok, stream, kSiteShexpGU);
    if (mat_gemm_path(cur_im.mc, n_tok, kSiteShexpGU) || w.gate_shexp_type != w.up_shexp_type ||
        !own::mmvq_pair(w.gate_shexp_type, w.gate_shexp, w.up_shexp, cur_im.q8, sh_gate,
                        sh_up, n_embd, expert_ff, n_tok, stream)) {
        mat_apply(cur_im, w.gate_shexp_type, w.gate_shexp, sh_gate, n_embd, expert_ff, n_tok, stream,
                  kSiteShexpGU);
        mat_apply(cur_im, w.up_shexp_type, w.up_shexp, sh_up, n_embd, expert_ff, n_tok, stream,
                  kSiteShexpGU);
    }
    if (mat_gemm_path(cur_im.mc, n_tok, kSiteShexpDn)) {
        launch_pdl(swiglu_plain_k, grid_for((long long) expert_ff * n_tok), kBlock, 0,
                   static_cast<cudaStream_t>(stream), sh_gate, sh_up, (long long) expert_ff * n_tok);
        const MatIn h = mat_stage(cur_im.mc, sh_gate, q8_sh, expert_ff, n_tok, stream, kSiteShexpDn);
        mat_apply(h, w.down_shexp_type, w.down_shexp, shexp_out, expert_ff, n_embd, n_tok, stream, kSiteShexpDn);
    } else {
        own::swiglu_quantize_act(sh_gate, sh_up, q8_sh, expert_ff, n_tok, stream);
        mat_apply(mat_staged(cur_im.mc, sh_gate, q8_sh, expert_ff, n_tok, stream), w.down_shexp_type,
                  w.down_shexp, shexp_out, expert_ff, n_embd, n_tok, stream, kSiteShexpDn);
    }
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("latent_moe_prepare: ") + cudaGetErrorString(e));
}

void latent_moe_finish(const float* latent_in, const float* shexp_in, const LatentMoeWeights& w,
                       int n_embd, int expert_dim, int n_tok, float rms_eps, float* out,
                       void* scratch, void* stream, MatCtx* mc) {
    const MatIn lat = mat_stage(mc, latent_in, scratch, expert_dim, n_tok, stream, kSiteRoutedUp);
    mat_apply(lat, w.routed_up_type, w.routed_up, out, expert_dim, n_embd, n_tok, stream, kSiteRoutedUp);
    launch_pdl(add_inplace_k, grid_for((long long) n_embd * n_tok), kBlock, 0,
               static_cast<cudaStream_t>(stream), out, shexp_in, (long long) n_embd * n_tok);
    own::rms_norm_weighted_wide(out, w.post_norm, n_tok, n_embd, rms_eps, stream);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("latent_moe_finish: ") + cudaGetErrorString(e));
}

}  // namespace strata::hy4_flash
