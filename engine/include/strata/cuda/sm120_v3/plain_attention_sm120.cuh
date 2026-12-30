#pragma once
// plain_attention_sm120.cuh — Hy4.1's latent attention in the simplest form: FP32 sums, one block per head and token, no tensor cores. Only meant to be right.
// It has the interface agreed with Task 25j, whose kernels take its place.
//
//   launch_head()       rq = rms_1024(qa) * norm;  new cache row = rms_512(c') * norm | rotated k'
//   launch_attention()  q -> k_b, rotation, softmax with sink over the visible rows, v_b, sigmoid(gate), quantiser
//
// Cache rows: FP16 [rows][576]. Window layers: row = position & 1023, the token itself and 511 before it. Sparse layers: row = position; up to 2044 tokens every row
// is visible; longer texts need the index search, which this file does not have (launch_attention() refuses max_pos above that).

#include "glue_sm120.cuh"

namespace strata::cuda::sm120_v3::plain_attention {

constexpr int kRing = 1024, kWindow = 512, kMostRows = 2048, kNope = 192, kLatent = 512, kRow = 576, kHead = 256;

struct Layer {
    const std::uint8_t *k_b, *v_b;           // BF16 [heads][512][192], [heads][256][512]
    const float *q_norm, *c_norm, *sinks;
    void* cache;                             // [rows][576], FP16 or, if f32 is set, FP32: the reference for what the rounding of the rows costs
    const std::uint64_t* freq;               // [32]
    int heads;
    bool sparse, f32;
    bool latent_fp16;                        // with f32: only the rotary values keep FP32, the latent ones are rounded to FP16
};

namespace detail {

__device__ __forceinline__ int cache_row(bool sparse, int p) { return sparse ? p : p & (kRing - 1); }
__device__ __forceinline__ float cached(const Layer& y, std::size_t row, int i) { return y.f32 ? static_cast<const float*>(y.cache)[row * kRow + i] : __half2float(static_cast<const __half*>(y.cache)[row * kRow + i]); }
__device__ __forceinline__ float bf16(const std::uint16_t* p) { return __uint_as_float(static_cast<std::uint32_t>(*p) << 16); }

template <int = 0>
__global__ void head_kernel(Layer y, const float* qa, const float* kv, const std::int32_t* pos, float* rq, float eps) {
    __shared__ float chunk_q[glue::kMaxChunks], chunk_c[glue::kMaxChunks];
    pdl_wait_fence_trigger();
    const int t = static_cast<int>(threadIdx.x), m = static_cast<int>(blockIdx.x), p = *pos + m;
    const float4 v[1] = {glue::load4(qa, static_cast<std::size_t>(m) * 256 + t, true)};
    const float r = glue::inverse_rms<1>(v, chunk_q, 8, 1024, eps);
    reinterpret_cast<float4*>(rq)[static_cast<std::size_t>(m) * 256 + t] = glue::scale4(v[0], r, glue::load4(y.q_norm, t, true));
    const bool latent = t < kLatent / 4, live = t < kRow / 4;
    float4 c = glue::load4(kv, static_cast<std::size_t>(m) * (kRow / 4) + t, live);
    const float4 part[1] = {latent ? c : make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
    const float n = glue::inverse_rms<1>(part, chunk_c, kLatent / 128, kLatent, eps);
    if (latent) c = glue::scale4(c, n, glue::load4(y.c_norm, t, true));
    else if (live) c = glue::rotate_pairs(c, glue::Rope{y.freq, pos}, 2 * (t - kLatent / 4), p);
    if (latent && y.latent_fp16) c = make_float4(__half2float(__float2half(c.x)), __half2float(__float2half(c.y)), __half2float(__float2half(c.z)), __half2float(__float2half(c.w)));
    if (live && y.f32) {
        reinterpret_cast<float4*>(static_cast<float*>(y.cache) + static_cast<std::size_t>(cache_row(y.sparse, p)) * kRow)[t] = c;
    } else if (live) {
        __half2* to = reinterpret_cast<__half2*>(static_cast<__half*>(y.cache) + static_cast<std::size_t>(cache_row(y.sparse, p)) * kRow) + 2 * t;
        to[0] = __floats2half2_rn(c.x, c.y);
        to[1] = __floats2half2_rn(c.z, c.w);
    }
}

// Grid: x = head, y = token. 256 threads.
struct Shared {
    float q[kRow], raw[kHead], s[kMostRows], z[kLatent], o[kHead], red[8];
};
__device__ __forceinline__ float block_reduce(float v, float* red, bool largest) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float w = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        v = largest ? fmaxf(v, w) : v + w;
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = red[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) v = largest ? fmaxf(v, red[w]) : v + red[w];
    __syncthreads();
    return v;
}
template <int = 0>
__global__ void attention_kernel(Layer y, const float* q, const float* gate, const std::int32_t* pos, float* out, std::int16_t* oq, Q81Meta* om) {
    __shared__ __align__(16) Shared sm;
    pdl_wait_fence_trigger();
    const int t = static_cast<int>(threadIdx.x), h = static_cast<int>(blockIdx.x), m = static_cast<int>(blockIdx.y), p = *pos + m;
    const std::size_t at = static_cast<std::size_t>(m) * y.heads + h;
    sm.raw[t] = q[at * kHead + t];
    if (t < 16) reinterpret_cast<float4*>(sm.q + kLatent)[t] = glue::rotate_pairs(glue::load4(q, at * (kHead / 4) + kNope / 4 + t, true), glue::Rope{y.freq, pos}, 2 * t, p);
    __syncthreads();
    const std::uint16_t* kb = reinterpret_cast<const std::uint16_t*>(y.k_b) + static_cast<std::size_t>(h) * kLatent * kNope;
    for (int n = t; n < kLatent; n += 256) {
        float v = 0.0f;
        for (int i = 0; i < kNope; ++i) v = fmaf(bf16(kb + static_cast<std::size_t>(n) * kNope + i), sm.raw[i], v);
        sm.q[n] = v;
    }
    __syncthreads();
    const int first = y.sparse ? 0 : max(0, p - kWindow + 1), rows = p - first + 1;
    const float sink = y.sinks[h];
    float top = sink;
    for (int j = t; j < rows; j += 256) {
        const std::size_t r = static_cast<std::size_t>(cache_row(y.sparse, first + j));
        float v = 0.0f;
        for (int i = 0; i < kRow; ++i) v = fmaf(sm.q[i], cached(y, r, i), v);
        sm.s[j] = v * (1.0f / 16.0f);
        top = fmaxf(top, sm.s[j]);
    }
    top = block_reduce(top, sm.red, true);
    float sum = 0.0f;
    for (int j = t; j < rows; j += 256) sum += sm.s[j] = expf(sm.s[j] - top);
    const float den = block_reduce(sum, sm.red, false) + expf(sink - top);
    for (int n = t; n < kLatent; n += 256) {
        float v = 0.0f;
        for (int j = 0; j < rows; ++j) v = fmaf(sm.s[j], cached(y, static_cast<std::size_t>(cache_row(y.sparse, first + j)), n), v);
        sm.z[n] = v / den;
    }
    __syncthreads();
    const std::uint16_t* vb = reinterpret_cast<const std::uint16_t*>(y.v_b) + (static_cast<std::size_t>(h) * kHead + t) * kLatent;
    float v = 0.0f;
    for (int i = 0; i < kLatent; ++i) v = fmaf(bf16(vb + i), sm.z[i], v);
    sm.o[t] = v * glue::sigmoid(gate[at * kHead + t]);
    __syncthreads();
    if (t < kHead / 4) glue::emit4<std::int16_t>({out, oq, om}, at * (kHead / 4) + t, reinterpret_cast<const float4*>(sm.o)[t], true);
}

}  // namespace detail

inline cudaError_t launch_head(const Layer& y, const float* qa, const float* kv, const std::int32_t* pos, float* rq, int M, float eps, cudaStream_t s, bool pdl) {
    return launch(detail::head_kernel<>, dim3(static_cast<unsigned>(M)), dim3(256), 0, s, pdl, y, qa, kv, pos, rq, eps);
}
inline cudaError_t launch_attention(const Layer& y, const float* q, const float* gate, const std::int32_t* pos, int M, int max_pos, float* out, std::int16_t* oq, Q81Meta* om, cudaStream_t s, bool pdl) {
    if (y.sparse && max_pos > 2044) return cudaErrorNotSupported;
    return launch(detail::attention_kernel<>, dim3(static_cast<unsigned>(y.heads), static_cast<unsigned>(M)), dim3(256), 0, s, pdl, y, q, gate, pos, out, oq, om);
}

}  // namespace strata::cuda::sm120_v3::plain_attention
