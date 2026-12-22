// Xing4.0-29B-A4B's GPU MLA path, independent of the Hy4-Flash implementation.
// Copied from the engine's own MLA kernels for this model: q/kv LoRA projections, rope, absorb,
// latent attention and token embedding. No indexer, no sliding window, no attention gate.
#include "strata/xing4_gguf/attention.hpp"
#include "strata/xing4_gguf/kv_cache.hpp"

#include "strata/xing4_gguf/mat.hpp"
#include "strata/xing4_gguf/prefill_moe.hpp"

#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/xing4_gguf/own.hpp"
#include "strata/xing4_gguf/own_decode.hpp"
#include "own/device.hpp"
#include "own/host_alloc.hpp"
#include "strata/kernels/mla_latent_attn.hpp"
#include "strata/kernels/mla_prefill_unabsorbed.hpp"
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

namespace strata::xing4_0 {
namespace {

constexpr int kMlaPreHeadGroup = 8;

/// Portable popcount (MSVC has no __builtin_popcount).
inline int popcount_u32(uint32_t v) { int n = 0; while (v) { v &= v - 1; ++n; } return n; }


using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

constexpr int kBlock = 256;

constexpr int kAttnTile = 64;      ///< keys the scalar attention kernels score at once
constexpr int kAttnMinChunk = 16;  ///< and the fewest it is worth giving one
constexpr int kMaxSplit = 64;      ///< chunks the K/V range may be cut into; `mla_merge_k` sizes by it

/// Read latent rows from either FP16 or FP32 storage.
template <class T>
__device__ __forceinline__ float kv_at(const T* p, long long i) {
    return (float) p[i];
}

/// A KvQ8 pointer addresses raw Q8_0 blocks.
struct KvQ8 {
    unsigned char b;
};
template <class T> struct kv_pe { using type = T; };
template <> struct kv_pe<KvQ8> { using type = __half; };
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
                                                      int dst_head_dim, int dst_off, ImageRope image,
                                                      kernels::RopeKernelArgs scaling, int scaled) {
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
        }
        const float theta = (float) pos * __powf(theta_scale, (float) j);
        float c, s;
        if (scaled)
            kernels::yarn::scaled_angle(theta, scaling.freq_scale, scaling.corr_low, scaling.corr_high,
                                        scaling.ext_factor, scaling.attn_factor, j, c, s,
                                        scaling.magnitude != 0);
        else
            c = __cosf(theta), s = __sinf(theta);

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
    const kernels::RopeScaling sc = kernels::rope_scaling();
    const kernels::RopeKernelArgs scaling = sc.kernel_args(n_rot);
    const int scaled = sc.type != kernels::RopeScalingType::None;
    const auto kernel = image.axes ? rope_norm_k<true> : rope_norm_k<false>;
    launch_pdl(kernel, grid_for((long long) (n_rot / 2) * n_head * n_tok), kBlock, 0,
               static_cast<cudaStream_t>(stream), x, out, head_dim, n_rot, n_head, n_tok, positions,
               theta_scale, src_head_dim, src_off, head_dim, 0, image, scaling, scaled);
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
    const kernels::RopeScaling sc = kernels::rope_scaling();
    const kernels::RopeKernelArgs scaling = sc.kernel_args(n_rot);
    const int scaled = sc.type != kernels::RopeScalingType::None;
    // Both RoPE layouts share the same angle kernel.
    const auto kernel = image.axes ? rope_norm_k<true> : rope_norm_k<false>;
    launch_pdl(kernel, grid_for((long long) (n_rot / 2) * n_head * n_tok), kBlock, 0,
               static_cast<cudaStream_t>(stream), x, out, n_rot, n_rot, n_head, n_tok, positions,
               theta_scale, head_dim, nope, head_dim, nope, image, scaling, scaled);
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
    mat_apply(cur_im, wq_a_type, wq_a, out.q_resid, n_embd, q_lora, n_tok, stream, kSiteQA);
    // Apply weighted RMS normalization in place.
    own::rms_norm_weighted_wide(out.q_resid, q_a_norm, n_tok, q_lora, rms_eps, stream);
    own::quantize_act(out.q_resid, q8, q_lora, n_tok, stream);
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
    if (cur_in.q8 == nullptr)
        cur_im = mat_stage(cur_in.mc, cur, q8, n_embd, n_tok, stream, kSiteKVA);
    mat_apply(cur_im, wkv_a_mqa_type, wkv_a_mqa, kv_pe, n_embd, kv_lora + n_rot, n_tok, stream, kSiteKVA);
    // The latent is the FIRST kv_lora channels; only it is normed. Gathered rather than normed in place
    // because the rope part shares the row and must not be touched by the norm.
    gather_slice(kv_pe, out.kv_cmpr, kv_lora + n_rot, 0, kv_lora, 1, n_tok, stream);
    own::rms_norm_weighted_wide(out.kv_cmpr, kv_a_norm, n_tok, kv_lora, rms_eps, stream);
    rope_norm(kv_pe, out.k_pe, n_rot, n_rot, 1, n_tok, positions, rope_base, stream, kv_lora + n_rot,
              kv_lora, image);
}

namespace {
__global__ void repeated_head_ids(int32_t* ids, int count, int tokens) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)ids[i]=i/tokens;
}
bool verify_heads(int type,int nt) {
    static const bool on=[] {const char* v=std::getenv("STRATA_XING4_VERIFY_HEADS");return !v||std::atoi(v)!=0;}();
    return on && nt>1 && nt<=8 && (type==8 || type==12);
}
/// Report the operation that invalidates stream capture when the capture probe is enabled.
void capture_probe(void* stream, const char* where) {
    static const bool on=[] {const char* v=std::getenv("STRATA_XING4_CAPTURE_PROBE");return v&&std::atoi(v)!=0;}();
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
    static const bool on=[] {const char* v=std::getenv("STRATA_XING4_VERIFY_HEADS_MULTI");return !v||std::atoi(v)!=0;}();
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
           grouped_mmq_scratch_bytes(12, nope, n_head, n_tok) + (std::size_t)n_head*n_tok*4 + 64;
}

void mla_absorb(const float* q, const void* wk_b, int wk_b_type, int qk_head, int nope, int kv_lora,
                int n_head, int n_tok, float* out, void* scratch, void* stream, const MlaPerQuery* per_query,
                MatCtx* mc) {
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
    launch_pdl(gather_heads_k, grid_for((long long) nope * n_head * n_tok), kBlock, 0,
               static_cast<cudaStream_t>(stream), q, gathered, qk_head, 0, nope, n_head, n_tok);

    const std::size_t head_stride = wk_b_type == 30 ? (std::size_t) nope * kv_lora * 2 :
        own::mmvq_weight_bytes(wk_b_type, nope, kv_lora);
    // Every head has its own 128 -> 512 matrix; on a prompt the same dequantise + cuBLAS path the other
    // projections use is several times faster than the one-column grouped product.
    static const bool absorb_gemm = [] {
        const char* e = std::getenv("STRATA_XING4_ABSORB_GEMM");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (per_query == nullptr && absorb_gemm && wk_b_type != 30 && mc != nullptr &&
        mat_head_batched(mc, gathered, wk_b, wk_b_type, head_stride, out, nope, kv_lora, n_head, n_tok, stream)) {
        const auto e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("mla_absorb: ") + cudaGetErrorString(e));
        return;
    }
    quantize_cols(gathered, q8, nope, n_head * n_tok, stream);
    const std::size_t q8_col = own::act_size(nope, 1);
    // Every (head, token) column keeps the one-token reduction. Columns of a head
    // are contiguous, so a supported multi-column product reuses that head's
    // weights while preserving the [kv_lora, n_tok, n_head] output layout.
    if (per_query != nullptr) {
        if (per_query->head_of == nullptr || !own::mmvq_grouped_supported(wk_b_type, 1))
            throw std::invalid_argument("mla_absorb: per-query mode needs head_of and a grouped wk_b type");
        per_query_heads_product(wk_b_type, wk_b, head_stride, q8, q8_col, out, nope, kv_lora,
                                 n_head, n_tok, per_query->head_of, stream);
        const auto e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("mla_absorb: ") + cudaGetErrorString(e));
        return;
    }
    // Each head uses its own matrix and activation.
    const std::size_t gq = grouped_mmq_scratch_bytes(wk_b_type, nope, n_head, n_tok);
    const bool grouped_batched =
        gq != 0 && gq <= grouped_mmq_scratch_bytes(12, nope, n_head, n_tok) &&
        grouped_product_mmq(wk_b, wk_b_type, head_stride, gathered, nope, kv_lora, n_head, n_tok, out, gsc,
                            gq, stream);
    if (n_tok > 8) {
        static int said = 0;
        if (said++ == 0)
            std::fprintf(stderr, "xing4_0: wk_b type %d (%d -> %d, %d heads, %d tokens) %s\n", wk_b_type,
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
        for (int h = 0; h < n_head; ++h)
            own::bf16_gemv_cols(gathered + (std::size_t) h * nope * n_tok,
                reinterpret_cast<const uint16_t*>(static_cast<const char*>(wk_b) + h * head_stride),
                out + (std::size_t) h * kv_lora * n_tok, nope, kv_lora, n_tok, stream);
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

// ---- unabsorbed prompt attention: expand the latent cache into per-head k_nope / v, then flash.
// The absorbed path scores one 576-wide latent key shared by 32 heads; the unabsorbed one scores 192 + 128
// per head, so a prompt does about a third of the arithmetic.  The expansion is a prompt GEMM over the cache
// rows (W_kb: 4096 x 512, W_vb: 4096 x 512 per layer), which stays small against what it saves.
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
namespace {

/// Cache slot rows -> packed F32 [rows][w], read through the cache's own precision.
template <class KvT>
__global__ __launch_bounds__(kBlock) void dequant_latent_k(const KvT* __restrict__ src, float* __restrict__ dst,
                                                           int rows, int w) {
    const long long total = (long long) rows * w;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const int d = (int) (i % w);
        const long long r = i / w;
        dst[i] = kv_lat(kv_row(src, r, w), d, w);
    }
}

/// A prompt GEMM result [rows][n] F32 -> FP16 rows written `stride` elements apart.
__global__ __launch_bounds__(kBlock) void f32_to_half_rows_k(const float* __restrict__ src,
                                                             __half* __restrict__ dst, int rows, int n,
                                                             long long stride) {
    const long long total = (long long) rows * n;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const int c = (int) (i % n);
        const long long r = i / n;
        dst[r * stride + c] = __float2half(src[i]);
    }
}

bool mla_pre_strict() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_MLA_PRE_STRICT");
        return e != nullptr && *e != '\0' && *e != '0';
    }();
    return v;
}

int mla_pre_min_tok() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_XING4_MLA_PRE_MIN_TOK");
        return e != nullptr ? std::atoi(e) : 32;
    }();
    return v;
}

/// The expansion scratch is per process: one prefill request at a time, and it is reused by every chunk.
void*& pre_expand_slot() {
    static void* p = nullptr;
    return p;
}

std::size_t& pre_expand_cap() {
    static std::size_t cap = 0;
    return cap;
}

void pre_expand_drop() {
    void*& p = pre_expand_slot();
    if (p != nullptr) {
        (void) cudaFree(p);
        p = nullptr;
    }
    pre_expand_cap() = 0;
}

void* pre_expand_buf(std::size_t bytes, std::string& err) {
    void*& p = pre_expand_slot();
    std::size_t& cap = pre_expand_cap();
    if (cap >= bytes) return p;
    if (p != nullptr) {
        (void) cudaFree(p);
        p = nullptr;
        cap = 0;
    }
    (void) cudaGetLastError();   // a stale error must not be mistaken for this allocation's
    std::size_t free_bytes = 0, total_bytes = 0;
    (void) cudaMemGetInfo(&free_bytes, &total_bytes);
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        p = nullptr;
        char msg[512];
        if (free_bytes != 0) {
            std::snprintf(msg, sizeof(msg), "cannot reserve %.1f MiB MLA-prefill expansion scratch "
                          "(need %.1f MiB, %.1f MiB free): %s",
                          (double) bytes / 1048576.0, (double) bytes / 1048576.0,
                          (double) free_bytes / 1048576.0, cudaGetErrorString(e));
        } else {
            std::snprintf(msg, sizeof(msg), "cannot reserve %.1f MiB MLA-prefill expansion scratch: %s",
                          (double) bytes / 1048576.0, cudaGetErrorString(e));
        }
        err = msg;
        return nullptr;
    }
    cap = bytes;
    std::fprintf(stderr, "xing4 mla pre: reserved %.1f MiB expansion scratch (%.1f MiB free before it)\n",
                 (double) bytes / 1048576.0, (double) free_bytes / 1048576.0);
    return p;
}

}  // namespace
#endif  // !HIP

void mla_prefill_release() {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    pre_expand_drop();
#endif
}

std::size_t mla_prefill_scratch_bytes(int n_head, int kv_lora, int qk_nope, int n_rot, int v_head, int n_kv,
                                      int n_tok) {
    (void) n_rot;
    if (n_head <= 0 || kv_lora <= 0 || qk_nope <= 0 || v_head <= 0 || n_kv <= 0 || n_tok <= 0) return 0;
    const std::size_t tmax = (std::size_t) std::min(n_kv, n_tok);
    std::size_t b = (std::size_t) n_kv * (std::size_t) n_head * (std::size_t) (qk_nope + v_head) * 2;
    b += (std::size_t) n_kv * (std::size_t) kv_lora * 4;
    const int group = std::min(kMlaPreHeadGroup, n_head);
    b += tmax * (std::size_t) group * (std::size_t) (qk_nope + v_head) * 4;
    b += own::act_size(kv_lora, (int) tmax);
    return b + 1024;
}

bool mla_prefill_reserve(int n_head, int kv_lora, int qk_nope, int n_rot, int v_head, int n_kv, int n_tok,
                         std::string& err) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) n_head; (void) kv_lora; (void) qk_nope; (void) n_rot; (void) v_head; (void) n_kv; (void) n_tok;
    err.clear();
    return true;
#else
    const char* e = std::getenv("STRATA_XING4_MLA_PRE");
    if (e == nullptr || std::atoi(e) == 0) return true;
    if (n_tok < mla_pre_min_tok() || n_kv < n_tok) return true;
    if (n_head <= 0 || n_head % 8 != 0 || kv_lora <= 0 || n_rot != 64 || qk_nope != 128 || v_head != 128)
        return true;
    err.clear();
    const std::size_t need = mla_prefill_scratch_bytes(n_head, kv_lora, qk_nope, n_rot, v_head, n_kv, n_tok);
    if (need == 0) return true;
    if (pre_expand_buf(need, err) != nullptr) return true;
    if (mla_pre_strict()) return false;
    std::fprintf(stderr, "xing4 mla pre: %s; this chunk will use the absorbed path (set "
                 "STRATA_XING4_MLA_PRE_STRICT=1 to make that an error)\n", err.c_str());
    err.clear();
    return true;
#endif
}

bool mla_prefill_unabsorbed_only(int n_head, int kv_lora, int qk_nope, int n_rot, int v_head, int n_kv,
                                 int n_tok) {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    (void) n_head; (void) kv_lora; (void) qk_nope; (void) n_rot; (void) v_head; (void) n_kv; (void) n_tok;
    return false;
#else
    if (!mla_pre_strict()) return false;
    const char* e = std::getenv("STRATA_XING4_MLA_PRE");
    if (e == nullptr || std::atoi(e) == 0) return false;
    if (n_tok < mla_pre_min_tok() || n_kv < n_tok) return false;
    return n_head > 0 && n_head % 8 == 0 && kv_lora > 0 && n_rot == 64 && qk_nope == 128 && v_head == 128;
#endif
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
bool mla_prefill_attention(const void* kv_cmpr, const void* k_pe, int kv_format, const void* k_b, int k_b_type,
                           const void* v_b, int v_b_type, int kv_lora, int n_rot, int qk_nope, int v_head,
                           int n_head, int n_tok, int n_kv, const float* q, const float* q_pe, float kq_scale,
                           float* out, void* stream, MatCtx* mc) {
    if (kv_cmpr == nullptr || k_pe == nullptr || k_b == nullptr || v_b == nullptr || q == nullptr ||
        q_pe == nullptr || out == nullptr || stream == nullptr || mc == nullptr)
        return false;
    // The kernel serves Xing4's geometry and an FP16 rope key (a Q8_0 or FP16 cache).
    if (kv_lora <= 0 || n_rot != 64 || qk_nope != 128 || v_head != 128 || n_head <= 0 || n_head % 8 != 0)
        return false;
    if (n_tok < 2 || n_kv < n_tok || (kv_format != 2 && kv_format != 1))
        return false;

    const int tmax = std::min(n_kv, n_tok);
    const std::size_t need = mla_prefill_scratch_bytes(n_head, kv_lora, qk_nope, n_rot, v_head, n_kv, n_tok);
    std::string reserve_err;
    char* base = static_cast<char*>(pre_expand_buf(need, reserve_err));
    if (base == nullptr) {
        std::fprintf(stderr, "xing4 mla pre: %s; falling back to the absorbed path\n", reserve_err.c_str());
        return false;
    }
    static const bool prof = [] {
        const char* e = std::getenv("STRATA_XING4_MLA_PROF");
        return e != nullptr && *e != '\0' && *e != '0';
    }();
    cudaEvent_t pev[3] = {nullptr, nullptr, nullptr};
    if (prof) {
        for (int i = 0; i < 3; ++i) cudaEventCreate(&pev[i]);
        cudaEventRecord(pev[0], static_cast<cudaStream_t>(stream));
    }
    auto align16 = [](char* p) {
        return reinterpret_cast<char*>((reinterpret_cast<uintptr_t>(p) + 15) & ~static_cast<uintptr_t>(15));
    };
    __half* kbuf = reinterpret_cast<__half*>(base);                                    // [n_kv][head][nope]
    __half* vbuf = kbuf + (std::size_t) n_kv * n_head * qk_nope;                       // [n_kv][head][v_head]
    char* cur = align16(reinterpret_cast<char*>(vbuf + (std::size_t) n_kv * n_head * v_head));
    float* lat = reinterpret_cast<float*>(cur);                                        // [tmax][kv_lora]
    cur = align16(reinterpret_cast<char*>(lat + (std::size_t) tmax * kv_lora));
    void* q8 = cur;                                                                    // the staged activation
    cur = align16(cur + own::act_size(kv_lora, tmax));
    float* gout = reinterpret_cast<float*>(cur);                                       // [tmax][head group]

    const std::size_t hstride_k = own::mmvq_weight_bytes(k_b_type, qk_nope, kv_lora);
    const std::size_t hstride_v = own::mmvq_weight_bytes(v_b_type, kv_lora, v_head);
    for (int tb = 0; tb < n_kv; tb += tmax) {
        const int t = std::min(tmax, n_kv - tb);
        if (kv_format == 2) {
            const std::size_t row = (std::size_t) kv_lora + (std::size_t) kv_lora / 16;
            const KvQ8* src = static_cast<const KvQ8*>(kv_cmpr) + (std::size_t) tb * row;
            dequant_latent_k<KvQ8><<<grid_for((long long) t * kv_lora), kBlock, 0,
                                     static_cast<cudaStream_t>(stream)>>>(src, lat, t, kv_lora);
        } else {
            const __half* src = static_cast<const __half*>(kv_cmpr) + (std::size_t) tb * kv_lora;
            dequant_latent_k<__half><<<grid_for((long long) t * kv_lora), kBlock, 0,
                                       static_cast<cudaStream_t>(stream)>>>(src, lat, t, kv_lora);
        }
        MatIn in = mat_stage(mc, lat, q8, kv_lora, t, stream, kSiteKVE);
        for (int hg = 0; hg < n_head; hg += kMlaPreHeadGroup) {
            const int nh = std::min(kMlaPreHeadGroup, n_head - hg);
            const int nk = nh * qk_nope, nv = nh * v_head;
            mat_apply(in, k_b_type, static_cast<const char*>(k_b) + (std::size_t) hg * hstride_k, gout,
                      kv_lora, nk, t, stream, kSiteKVE);
            f32_to_half_rows_k<<<grid_for((long long) t * nk), kBlock, 0,
                                 static_cast<cudaStream_t>(stream)>>>(
                gout, kbuf + ((std::size_t) tb * n_head + hg) * qk_nope, t, nk,
                (long long) n_head * qk_nope);
            mat_apply(in, v_b_type, static_cast<const char*>(v_b) + (std::size_t) hg * hstride_v, gout,
                      kv_lora, nv, t, stream, kSiteKVE);
            f32_to_half_rows_k<<<grid_for((long long) t * nv), kBlock, 0,
                                 static_cast<cudaStream_t>(stream)>>>(
                gout, vbuf + ((std::size_t) tb * n_head + hg) * v_head, t, nv,
                (long long) n_head * v_head);
        }
    }
    auto e = cudaGetLastError();
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (prof) cudaEventRecord(pev[1], static_cast<cudaStream_t>(stream));
    strata::kernels::MlaPrefillArgs pa{};
    pa.n_head = n_head;
    pa.n_tok = n_tok;
    pa.n_kv = n_kv;
    pa.nope = qk_nope;
    pa.n_rot = n_rot;
    pa.v_head = v_head;
    pa.q = q;
    pa.q_pe = q_pe;
    pa.k = reinterpret_cast<const uint16_t*>(kbuf);
    pa.v = reinterpret_cast<const uint16_t*>(vbuf);
    pa.pe = static_cast<const uint16_t*>(k_pe);
    pa.out = out;
    pa.scale = kq_scale;
    pa.pos_base = n_kv - n_tok;
    e = strata::kernels::mla_prefill_unabsorbed(pa, static_cast<cudaStream_t>(stream));
    if (prof) {
        cudaEventRecord(pev[2], static_cast<cudaStream_t>(stream));
        cudaEventSynchronize(pev[2]);
        float expand_ms = 0.f, kernel_ms = 0.f;
        cudaEventElapsedTime(&expand_ms, pev[0], pev[1]);
        cudaEventElapsedTime(&kernel_ms, pev[1], pev[2]);
        std::fprintf(stderr, "xing4 mla pre: expand %.1f ms, kernel %.1f ms (tok %d kv %d)\n",
                     expand_ms, kernel_ms, n_tok, n_kv);
        for (int i = 0; i < 3; ++i) cudaEventDestroy(pev[i]);
    }
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}
#else
bool mla_prefill_attention(const void*, const void*, int, const void*, int, const void*, int, int, int, int, int,
                           int, int, int, const float*, const float*, float, float*, void*, MatCtx*) {
    return false;
}
#endif  // !HIP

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
    const int n_kv = d_n_kv != nullptr ? (int) *d_n_kv : n_kv_max;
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
            // ggml folds the sink into the max BEFORE exponentiating.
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
    const int n_kv = d_n_kv != nullptr ? (int) *d_n_kv : n_kv_max;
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
    float kq_scale, float* __restrict__ part, float* __restrict__ pmd) {
    const int n_kv = d_n_kv != nullptr ? (int) *d_n_kv : n_kv_max;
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
    float kq_scale, float* __restrict__ part, float* __restrict__ pmd) {
    const int n_kv = d_n_kv != nullptr ? (int) *d_n_kv : n_kv_max;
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
            const bool masked = pos_j > pos_i || (causal_window > 0 && pos_i - pos_j >= causal_window);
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

/// Encode selected absolute positions as a per-query mask over cache slots.
__global__ void sel_scatter_k(const int32_t* sel_, const int32_t* kv_pos_, uint32_t* mask_, int n_sel,
                              int n_tok, int n_kv_max, int words, const int32_t* d_n_kv_,
                              const int32_t* d_n_kv_q_) {
    const int32_t* STRATA_PDL_RESTRICT sel = sel_;
    const int32_t* STRATA_PDL_RESTRICT kv_pos = kv_pos_;
    uint32_t* STRATA_PDL_RESTRICT mask = mask_;
    const int32_t* STRATA_PDL_RESTRICT d_n_kv = d_n_kv_;
    const int32_t* STRATA_PDL_RESTRICT d_n_kv_q = d_n_kv_q_;   // MlaPerQuery::n_kv, or null
    pdl_trigger();
    pdl_wait();
    const int n_kv = d_n_kv_q != nullptr ? d_n_kv_q[blockIdx.x] : d_n_kv != nullptr ? *d_n_kv : n_kv_max;
    // Clear the query mask before setting any bits within the block.
    const int i = (int) blockIdx.x;                      // the query
    uint32_t* row = mask + (long long) i * words;
    for (int w = (int) threadIdx.x; w < words; w += (int) blockDim.x) row[w] = 0u;
    __syncthreads();
    // Read each query's selection from contiguous memory.
    for (int t = (int) threadIdx.x; t < n_sel; t += (int) blockDim.x) {
        const int32_t pos = sel[(long long) i * n_sel + t];
        if (pos < 0) continue;                           // a padding slot in a row shorter than n_sel
        int slot = pos < n_kv && kv_pos[pos] == pos ? pos : -1;
        if (slot < 0)
            for (int j = 0; j < n_kv; ++j)
                if (kv_pos[j] == pos) { slot = j; break; }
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
    const int n_kv_all = d_n_kv != nullptr ? *d_n_kv : n_kv_max;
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
                        const int32_t* d_n_kv_q = nullptr) {
    launch_pdl(sel_scatter_k, dim3((unsigned) n_tok), kBlock, 0, static_cast<cudaStream_t>(stream),
               sel, kv_pos, mask, n_sel, n_tok, n_kv, words, d_n_kv, d_n_kv_q);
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
        // ggml folds the sink into the max BEFORE exponentiating.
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
    const int n_kv = d_n_kv != nullptr ? (int) *d_n_kv : n_kv_max;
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
        const char* v = std::getenv("STRATA_XING4_ATTN_HEADS");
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
        const char* v = std::getenv("STRATA_XING4_ATTN_SPLIT");
        return v != nullptr ? std::atoi(v) : -1;
    }();
    if (override_to >= 1) return override_to < kMaxSplit ? override_to : kMaxSplit;
    const int sms = strata::xing4_0::own::sm_count();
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
    const int sms = strata::xing4_0::own::sm_count();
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
/// take 1 plane, decode and verify windows mla_decode_planes().  STRATA_XING4_ATTN_MMA_PREC forces both (1..3; 3 behaves as 2),
/// STRATA_XING4_ATTN_MMA_PREC_PREFILL sets the prompt value.
int mla_mma_prec(int n_tok) {
    static const int want = [] {
        const char* v = std::getenv("STRATA_XING4_ATTN_MMA_PREC");
        const int n = v != nullptr ? std::atoi(v) : 0;
        return n >= 1 && n <= 3 ? n : 0;
    }();
    if (want != 0) return want;
    static const int prompt = [] {
        const char* v = std::getenv("STRATA_XING4_ATTN_MMA_PREC_PREFILL");
        const int n = v != nullptr ? std::atoi(v) : 0;
        return n >= 1 && n <= 3 ? n : 1;
    }();
    return n_tok > kGemmT ? prompt : mla_decode_planes();
}

/// Whether this device is allowed to take the tensor-core MLA path.  The scratch sizer uses this too:
/// reserving the tensor-core split buffers on a card that must run the scalar path wastes most of the
/// remaining headroom on a 16 GiB card.
bool mla_mma_device() {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    return false;
#else
    static const bool want = [] {
        const char* v = std::getenv("STRATA_XING4_ATTN_MMA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // Lowest compute capability, as __CUDA_ARCH__ encodes it (major * 100 + minor * 10: 750 for sm_75, 800 for sm_80),
    // that may take the tensor-core path.  The default is 800, so an sm_75 card keeps the scalar split-KV kernel
    // unless a profile opts in with STRATA_XING4_ATTN_MMA_MIN_CC=750.
    static const int min_cc = [] {
        const char* v = std::getenv("STRATA_XING4_ATTN_MMA_MIN_CC");
        const int n = v != nullptr ? std::atoi(v) : 800;
        return n > 0 ? n : 800;
    }();
    const int cc = strata::xing4_0::own::compute_major() * 100 + strata::xing4_0::own::compute_minor() * 10;   // per device, not the first one asked
    return want && cc >= min_cc;
#endif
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
    return mla_mma_device() && kv_fp16 && kv_lora == kMmaV && n_rot == kMmaRot && n_head % kMmaH == 0;
#endif
}

/// Size splits for the number of heads processed per tensor-core block.
/// sel_cap > 0: a gathered selection of up to that many slots (the chunk count follows the selection, not the reserved cache).
int mla_mma_splits(int n_head, int n_tok, int n_kv_reserved, int sel_cap = 0) {
    if (mat_decode_equivalent() && n_tok <= 8) n_tok = 1;
    static const int override_to = [] {
        const char* v = std::getenv("STRATA_XING4_ATTN_SPLIT");
        return v != nullptr ? std::atoi(v) : -1;
    }();
    if (override_to >= 1) return override_to < kMaxSplit ? override_to : kMaxSplit;
    // A prompt already has one block per query token and 32 heads: with many more blocks than SMs a split
    // buys no parallelism, only a `part` buffer the merge has to write and read back.  The planner sizes its
    // chunks from the RESERVED stride (32K), so a 2K prompt is cut in two for nothing - measured ~10% slower
    // on a 4.3K prefill.  Keep the planner for decode and short verify windows, where blocks < SMs.
    if (sel_cap == 0 && n_tok * (n_head / kMmaH) >= 8 * mla_sm_count()) return 1;
    // The planner of Strata's kernel (wave-aware, sized from the reserved length).  One assumption for sizing and for launching, whatever the cache format and plane
    // count of the call: the split count only has to be the same in mla_attention_scratch_bytes and in the launch (it is passed to the kernel explicitly).
    return std::max(1, strata::kernels::mla_latent_suggest_splits(n_head, n_tok, sel_cap > 0 ? sel_cap : n_kv_reserved, strata::kernels::MlaCacheType::kF16,
                                                                  strata::kernels::MlaPrecision::kTcFast, false));
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)

/// One call of Strata's mla_latent_attn partial kernel: per (head, query, split) the unnormalised weighted latent sum and (max, denominator), in the
/// layout mla_merge_k reads.  The reserved length `max_kv` sizes the chunks, never the live length, so a captured graph keeps its grid.
template <class KvT>
void mma_launch(int prec, int max_kv, const float* q_absorbed, const float* q_pe, const KvT* kv_cmpr, const kv_pe_t<KvT>* k_pe, int kv_lora, int n_rot,
                int n_head, int n_tok, int n_kv, int n_split, const int32_t* d_n_kv, const int32_t* q_pos, const int32_t* kv_pos,
                int causal_window, float kq_scale, float* part, float* pmd, void* stream, const uint32_t* sel_mask, int mask_words,
                const int32_t* sel_slots, int n_sel, bool per_query, bool kv_pos_dense) {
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
    } else {
        throw std::runtime_error("mla_attention: the tensor-core kernel serves FP16 and Q8_0 latent rows only");
    }
    a.pe = k_pe; a.pe_stride = n_rot;
    a.n_kv = n_kv;
    if (d_n_kv != nullptr) { a.n_kv_dev = d_n_kv; a.n_kv_dev_stride = per_query ? 1 : 0; }
    a.n_kv_cap_by_qpos = mat_decode_equivalent() && n_tok <= 8;
    a.kv_pos = kv_pos; a.q_pos = q_pos; a.window = causal_window;
    a.kv_pos_dense = kv_pos_dense;
    a.max_kv = max_kv;
    a.sel = sel_slots; a.n_sel = n_sel; a.sel_tok = n_sel;
    a.sel_mask = sel_mask; a.mask_words = mask_words;
    a.part = part; a.pmd = pmd;
    a.n_split = n_split;
    a.bit_exact_per_query = per_query;
    a.precision = prec <= 1 ? sk::MlaPrecision::kTcFast : sk::MlaPrecision::kTcSplit;
    a.use_pdl = true;
    const cudaError_t e = sk::mla_latent_attn_partials(a, static_cast<cudaStream_t>(stream));
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("mla_attention: mla_latent_attn_partials failed: ") + cudaGetErrorString(e));
}

#endif  // !HIP

}  // namespace

namespace {

/// STRATA_XING4_FUSED_ATTN: 0 takes the split path, which is what the fused kernel is compared against.
inline bool attn_fused_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_FUSED_ATTN");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return v;
}

/// STRATA_XING4_FUSED_CHECK=1: run the two-pass kernels beside the fused one and compare.
inline bool attn_fused_check() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_FUSED_CHECK");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

/// STRATA_XING4_ATTN_SPLIT_LIVE=1: size the split count from the LIVE key count instead of the reserved stride.
/// A 32K reservation makes a 30-key decode attention launch 33 empty chunks; the scratch was sized for the
/// reservation, so a smaller live split only leaves part of it unused.  Off by default: a captured graph needs
/// the grid fixed, and the existing path keeps it that way.
inline bool attn_split_live() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_ATTN_SPLIT_LIVE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

/// STRATA_XING4_ATTN_GATHER selects gathered slots or a bitmask scan.
inline int attn_gather() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_XING4_ATTN_GATHER");
        return e == nullptr || std::atoi(e) != 0 ? 1 : 0;
    }();
    return v;
}

/// Skip tiles invisible to all queries unless explicitly disabled.
inline int attn_skip_empty() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_XING4_ATTN_SKIP");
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
    // Reserve a per-query bitmask over cache slots for sparse selection.
    b += (std::size_t) n_tok * sel_mask_words(n_kv) * sizeof(uint32_t);
    // and the gathered path's slot list, one int a selected cell a query.
    if (max_sel > 0) b += (std::size_t) n_tok * max_sel * sizeof(int32_t);
    // Each split stores a latent sum, maximum score and softmax denominator.
    const bool mma_maybe = (attn_split_live() ? mla_mma_device() : true) && kv_lora == kMmaV &&
                           n_head % kMmaH == 0;
    // A per-query call cuts each query's range the way a one-token call does, so it has that many chunks
    // for each of its n_tok queries - more than an n_tok call would.
    const int sp_tok = per_query ? 1 : n_tok;
    const int sp = std::max(mla_splits(n_head, sp_tok, n_kv, mla_head_group(n_head)),
                            mma_maybe ? std::max(mla_mma_splits(n_head, sp_tok, n_kv), max_sel > 0 ? mla_mma_splits(n_head, sp_tok, n_kv, max_sel) : 0) : 0);
    if (sp > 1 || mma_maybe) {
        b += (std::size_t) n_head * n_tok * sp * kv_lora * f;
        b += (std::size_t) n_head * n_tok * sp * 2 * f;
    }
    // the batched per-head wv_b product's own buffers, and ZERO at or below kMoeBatchMin tokens
    b += grouped_mmq_scratch_bytes(12, kv_lora, n_head, n_tok);
    return b + (std::size_t)n_head*n_tok*4 + 256;
}

bool mla_per_query_supported(int kv_lora, int n_rot, int n_head, bool kv_fp16, int wk_b_type, int wv_b_type) {
    return attn_fused_on() && mla_mma_usable(kv_lora, n_rot, n_head, kv_fp16) &&
           own::mmvq_grouped_supported(wk_b_type, 1) &&
           own::mmvq_grouped_supported(wv_b_type, 1);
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
                   const MlaPerQuery* pq, bool kv_pos_dense) {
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
    // Sized from `kv_stride`, the reservation, because a captured graph bakes the grid; see `mla_splits`.
    const int n_group = (fused && !mma) ? mla_head_group(n_head) : 1;
    // Per-query: every query takes the chunk count and the precision of a ONE-token call, which is what
    // makes each of them that call's answer. Only the tensor-core kernel has the per-query form.
    if (pq != nullptr && (!mma || pq->n_kv == nullptr || pq->head_of == nullptr ||
                          !own::mmvq_grouped_supported(wv_b_type, 1)))
        throw std::invalid_argument("mla_attention: the per-query mode needs the tensor-core kernel, both "
                                    "device arrays and a grouped wv_b type (mla_per_query_supported)");
    const int q_tok = pq != nullptr ? 1 : n_tok;
    // A device length counter exists so a captured graph can replay at new positions; its grid was captured from
    // the reserved stride, so the live length must not change the split count there.
    const int split_len = (pq == nullptr && attn_split_live() && d_n_kv == nullptr) ? n_kv : kv_stride;
    const int n_split = mma ? mla_mma_splits(n_head, q_tok, split_len, sel != nullptr && n_sel > 0 ? std::max(max_sel, n_sel) : 0)
                            : (fused ? mla_splits(n_head, n_tok, split_len, n_group) : 1);
    const int32_t* d_n_kv_q = pq != nullptr ? pq->n_kv : nullptr;
    // Log the selected attention implementation once.
    [[maybe_unused]] static const bool said = [&] {
        std::fprintf(stderr, "xing4_0 attention: %s\n",
                     mma ? (mla_mma_prec(n_tok) <= 1 ? "tensor cores (Strata's mla_latent_attn, 16 heads a block, 1 FP16 plane)" : "tensor cores (Strata's mla_latent_attn, 16 heads a block, FP16 hi + lo planes)")
                     : fused ? "the scalar split-KV kernel"
                             : "the two-pass scalar kernels");
        return true;
    }();

    // Only the tensor-core path consumes sparse selections here.
    if (sel != nullptr && n_sel > 0 && !mma)
        throw std::runtime_error(
            "mla_attention: this block is sparse (the compressed indexer selected its keys) but the "
            "tensor-core kernel was not chosen, and no other kernel here implements the selection - running "
            "them would attend the WHOLE cache and look like a result. Leave STRATA_XING4_FUSED_ATTN at its "
            "default on an sm_80-or-later card, or set STRATA_XING4_INDEXER=0 to accept dense sparse blocks.");

    const std::size_t f = sizeof(float);
    // Fused attention does not materialize probabilities.
    float* prob = attn_prob_needed(kv_lora)
                      ? take((std::size_t) n_head * n_tok * kv_stride * f)
                      : nullptr;
    float* latent = take((std::size_t) kv_lora * n_tok * n_head * f);
    float* head_out = take((std::size_t) v_head * n_tok * n_head * f);
    // Allocate from the reserved KV stride so graph replay keeps stable addresses.
    const int mask_words = sel_mask_words(kv_stride);
    uint32_t* sel_mask = (uint32_t*) take((std::size_t) n_tok * mask_words * sizeof(uint32_t));
    // The selected-slot list shares the reserved workspace across layers.
    int32_t* sel_list = max_sel > 0 ? (int32_t*) take((std::size_t) n_tok * max_sel * sizeof(int32_t))
                                    : nullptr;
    if (sel != nullptr && max_sel > 0 && n_sel > max_sel)
        throw std::invalid_argument("mla_attention: n_sel above the max_sel the scratch was sized for");
    const bool gathered = sel != nullptr && n_sel > 0 && mma && sel_list != nullptr && attn_gather() != 0;
    if (sel == nullptr || n_sel <= 0) sel_mask = nullptr;
    if (!gathered) sel_list = nullptr;
    else sel_mask = nullptr;   // never both: the slot list already says which keys are in
    // Allocate fixed-size buffers before giving the remaining space to q8.
    float* part = nullptr;
    float* pmd = nullptr;
    const bool split_path = mma || (fused && n_split > 1);
    if (split_path) {
        part = take((std::size_t) n_head * n_tok * n_split * kv_lora * f);
        pmd = take((std::size_t) n_head * n_tok * n_split * 2 * f);
    }
    void* q8 = static_cast<void*>(p);
    p += ((std::size_t) n_head * n_tok * own::act_size(kv_lora, 1) + 15) & ~(std::size_t) 15;
    void* vsc = static_cast<void*>(p);   // the batched per-head wv_b product's, sized in the bytes function

    if (split_path) {
        // The selection arrives as absolute positions. Expand it to one bit a cache slot ONCE here, so the
        // inner loop's test is the register-cheap thing it already does for causality instead of a search
        // through n_sel ids a key. `sel_mask == nullptr` means this block is dense and nothing is launched.
        if (sel_list != nullptr) {
            sel_slots(sel, n_sel, n_tok, kv_pos, n_kv, sel_list, stream, d_n_kv, d_n_kv_q);
            // Cross-check gathered slots against the bitmask for the same sparse selection.
            static const bool diag = [] {
                const char* v = std::getenv("STRATA_XING4_SEL_DIAG");
                return v != nullptr && std::atoi(v) != 0;
            }();
            if (diag) {
                std::vector<uint32_t> mrow((std::size_t) mask_words);
                std::vector<int32_t> lrow((std::size_t) n_sel);
                uint32_t* tmp = nullptr;
                if (cudaMalloc(&tmp, (std::size_t) n_tok * mask_words * sizeof(uint32_t)) == cudaSuccess) {
                    sel_scatter(sel, n_sel, n_tok, kv_pos, n_kv, tmp, mask_words, stream, d_n_kv,
                                d_n_kv_q);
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
            sel_scatter(sel, n_sel, n_tok, kv_pos, n_kv, sel_mask, mask_words, stream, d_n_kv, d_n_kv_q);
            // Count the last query's selected slots when selection diagnostics are enabled.
            static const bool diag = [] {
                const char* v = std::getenv("STRATA_XING4_SEL_DIAG");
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
        if (mma) {
            mma_launch<KvT>(mla_mma_prec(q_tok), kv_stride, q_absorbed, q_pe, kv_cmpr, k_pe, kv_lora, n_rot, n_head, n_tok, n_kv, n_split,
                            pq != nullptr ? d_n_kv_q : d_n_kv, q_pos, kv_pos, causal_window, kq_scale, part, pmd,
                            stream, sel_mask, mask_words, sel_list, n_sel, pq != nullptr, kv_pos_dense);
        } else
#endif
        // The scalar split kernels below do not read the mask; the check beside `mma` has already refused a
        // sparse block that would reach them, so there is nothing to guard here.
        if (n_group > 1) {
            // kG queries and their score rows in shared; the key goes to registers. See mla_attend_group_k.
            const std::size_t shm =
                (std::size_t) n_group * ((std::size_t) kv_lora + n_rot + kTile) * sizeof(float);
            const unsigned grid =
                (unsigned) (((n_head + n_group - 1) / n_group) * n_tok * n_split);
            const auto go = [&](auto tag) {
                constexpr int kG = decltype(tag)::value;
                mla_attend_group_k<KvT, kTile, kG><<<grid, kBlock, shm, static_cast<cudaStream_t>(stream)>>>(
                    q_absorbed, q_pe, kv_cmpr, k_pe, kv_lora, n_rot, n_head, n_tok, n_kv, n_split, d_n_kv,
                    q_pos, kv_pos, causal_window, kq_scale, part, pmd);
            };
            if (n_group == 2) go(std::integral_constant<int, 2>{});
            else if (n_group == 4) go(std::integral_constant<int, 4>{});
            else go(std::integral_constant<int, 8>{});
        } else {
        const std::size_t shm = ((std::size_t) kv_lora + n_rot + kTile) * sizeof(float);
        mla_attend_split_k<KvT, kTile><<<(unsigned) (n_head * n_tok * n_split), kBlock, shm,
                                    static_cast<cudaStream_t>(stream)>>>(
            q_absorbed, q_pe, kv_cmpr, k_pe, kv_lora, n_rot, n_head, n_tok, n_kv, n_split, d_n_kv, q_pos,
            kv_pos, causal_window, kq_scale, part, pmd);
        }
        launch_pdl(mla_merge_k, (unsigned) (n_head * n_tok), kBlock, 0, static_cast<cudaStream_t>(stream),
                   part, pmd, sinks, kv_lora, n_head, n_tok, n_split, latent);
        // STRATA_XING4_SPLIT_CHECK=1: run the one-block kernel over the same inputs and compare the latent.
        // The only way to tell a summation-order difference from a wrong answer, and the tokens cannot do
        // it: this model's router amplifies 1e-6 into a different argmax within a few steps.
        static const bool scheck = [] {
            const char* v = std::getenv("STRATA_XING4_SPLIT_CHECK");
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
            q_absorbed, q_pe, kv_cmpr, k_pe, sinks, kv_lora, n_rot, n_head, n_tok, n_kv, d_n_kv, q_pos,
            kv_pos, causal_window, kq_scale, latent);
        // Run the split reference path when checking the fused attention output.
        if (attn_fused_check()) {
            const std::size_t n = (std::size_t) kv_lora * n_tok * n_head;
            std::vector<float> a(n), b(n);
            cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
            cudaMemcpy(a.data(), latent, n * sizeof(float), cudaMemcpyDeviceToHost);
            mla_scores_k<KvT><<<(unsigned) (n_head * n_tok), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
                q_absorbed, q_pe, kv_cmpr, k_pe, sinks, kv_lora, n_rot, n_head, n_tok, n_kv, kv_stride,
                d_n_kv, q_pos, kv_pos, causal_window, kq_scale, prob);
            mla_weighted_v_k<KvT><<<grid_for((long long) kv_lora * n_tok * n_head), kBlock, 0,
                               static_cast<cudaStream_t>(stream)>>>(prob, kv_cmpr, kv_lora, n_head, n_tok,
                                                                    n_kv, kv_stride, d_n_kv, latent);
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
            q_absorbed, q_pe, kv_cmpr, k_pe, sinks, kv_lora, n_rot, n_head, n_tok, n_kv, kv_stride, d_n_kv,
            q_pos, kv_pos, causal_window, kq_scale, prob);
        mla_weighted_v_k<KvT><<<grid_for((long long) kv_lora * n_tok * n_head), kBlock, 0,
                           static_cast<cudaStream_t>(stream)>>>(prob, kv_cmpr, kv_lora, n_head, n_tok,
                                                                n_kv, kv_stride, d_n_kv, latent);
    }

    // Apply the head-specific value projection to the compressed latent.
    quantize_cols(latent, q8, kv_lora, n_head * n_tok, stream);
    const std::size_t head_stride = wv_b_type == 30 ? (std::size_t) kv_lora * v_head * 2 :
        own::mmvq_weight_bytes(wv_b_type, kv_lora, v_head);
    const std::size_t q8_col = own::act_size(kv_lora, 1);
    // The same batched product as mla_absorb's: 73,728 launches and 184 ms on a 256-token prompt before.
    const std::size_t vq = grouped_mmq_scratch_bytes(wv_b_type, kv_lora, n_head, n_tok);
    const bool wv_batched =
        pq == nullptr && vq != 0 && vq <= grouped_mmq_scratch_bytes(12, kv_lora, n_head, n_tok) &&
        grouped_product_mmq(wv_b, wv_b_type, head_stride, latent, kv_lora, v_head, n_head, n_tok, head_out,
                            vsc, vq, stream);
    if (n_tok > 8) {
        static int said = 0;
        if (said++ == 0)
            std::fprintf(stderr, "xing4_0: wv_b type %d (%d -> %d, %d heads, %d tokens) %s\n", wv_b_type,
                         kv_lora, v_head, n_head, n_tok,
                         wv_batched ? "BATCHED" : "on the per-head matvecs");
    }
    if (wv_batched) {
        // nothing more
    } else if (pq != nullptr) {
        per_query_heads_product(wv_b_type, wv_b, head_stride, q8, q8_col, head_out, kv_lora, v_head,
                                 n_head, n_tok, pq->head_of, stream);
    } else if (verify_heads(wv_b_type,n_tok)) {
        auto* ids=static_cast<int32_t*>(vsc);
        verify_heads_product(wv_b_type,wv_b,head_stride,q8,q8_col,head_out,kv_lora,v_head,n_head,n_tok,ids,
                             stream,"v_b");
    } else if (wv_b_type == 30) {
        for (int h = 0; h < n_head; ++h)
            own::bf16_gemv_cols(latent + (std::size_t) h * kv_lora * n_tok,
                reinterpret_cast<const uint16_t*>(static_cast<const char*>(wv_b) + h * head_stride),
                head_out + (std::size_t) h * v_head * n_tok, kv_lora, v_head, n_tok, stream);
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

void mla_attention(const float* q_absorbed, const float* q_pe, const void* kv_cmpr, const void* k_pe,
                   int kv_format, const float* sinks, const void* wv_b, int wv_b_type, int kv_lora, int n_rot,
                   int v_head, int n_head, int n_tok, int n_kv, const int32_t* q_pos, const int32_t* kv_pos,
                   int causal_window, float kq_scale, float* out, void* scratch, void* stream,
                   int kv_stride, const int32_t* d_n_kv, const int32_t* sel, int n_sel, int max_sel,
                   const MlaPerQuery* per_query, bool kv_pos_dense) {
    if (kv_format == kKvQ8) {
        if (kv_lora % 32 != 0) throw std::invalid_argument("mla_attention: a Q8_0 latent needs kv_lora % 32 == 0");
        mla_attention_t<KvQ8>(q_absorbed, q_pe, static_cast<const KvQ8*>(kv_cmpr),
                              static_cast<const __half*>(k_pe), sinks, wv_b, wv_b_type, kv_lora, n_rot,
                              v_head, n_head, n_tok, n_kv, q_pos, kv_pos, causal_window, kq_scale, out,
                              scratch, stream, kv_stride, d_n_kv, sel, n_sel, max_sel, per_query, kv_pos_dense);
    } else if (kv_format == kKvF16) {
        mla_attention_t<__half>(q_absorbed, q_pe, static_cast<const __half*>(kv_cmpr),
                                static_cast<const __half*>(k_pe), sinks, wv_b, wv_b_type, kv_lora, n_rot,
                                v_head, n_head, n_tok, n_kv, q_pos, kv_pos, causal_window, kq_scale, out,
                                scratch, stream, kv_stride, d_n_kv, sel, n_sel, max_sel, per_query, kv_pos_dense);
    } else {
        mla_attention_t<float>(q_absorbed, q_pe, static_cast<const float*>(kv_cmpr),
                               static_cast<const float*>(k_pe), sinks, wv_b, wv_b_type, kv_lora, n_rot,
                               v_head, n_head, n_tok, n_kv, q_pos, kv_pos, causal_window, kq_scale, out,
                               scratch, stream, kv_stride, d_n_kv, sel, n_sel, max_sel, per_query, kv_pos_dense);
    }
}

/// Multiply FP32 weights by the activation rows.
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

void mat_f32(const float* w, const float* x, float* y, int n_in, int n_out, int T, void* stream) {
    launch_pdl(f32_matvec_k, dim3((unsigned)(n_out*T)), kBlock, 0,
               static_cast<cudaStream_t>(stream), w, x, y, n_in, n_out, T);
}

}  // namespace strata::xing4_0
