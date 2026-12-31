// src/kernels/cuda/qsa_attn_heads.cu - see include/strata/kernels/qsa_attn.hpp: the first and the last of the three launches.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Compiled with --use_fast_math like the kernels whose arithmetic it repeats (norm_rope_kernel and qsa_gate_quantize_q8_1_kernel of native_rope.cu).  Where
// a value went through memory between two of the engine's kernels, `keep` stops the compiler from contracting across that point.  The two steps that come
// from files without fast math (the K/V append, the merge) have their rounding written out.
#include "strata/kernels/qsa_attn.hpp"

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::kernels {

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    !defined(SYCL_LANGUAGE_VERSION)
namespace {

constexpr int HD = 256, NH = 16, NKV = 2, G = NH / NKV, CHUNK = 64, kMaxChunks = 128;
constexpr uint32_t ALL = 0xffffffffu;
struct Q81Block { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81Block) == 36);

struct HeadsArgs {
    QsaHeads h;
    RopeKernelArgs rope;
    const int32_t* mtab;
    float theta_scale;
    int nq, early;   // q heads in front; trigger right after the wait
};
struct FinishArgs {
    const float *acc, *m, *l;
    long long stride;
    const int32_t* steps;
    const float* q_full;
    Q81Block* y;
    int n_chunks, early;
};

__device__ __forceinline__ void after_wait(int early) { if (early) { __threadfence(); pdl_trigger(); } }
__device__ __forceinline__ void at_end(int early) { if (!early) { __threadfence(); pdl_trigger(); } }
__device__ __forceinline__ float keep(float x) {   // as if the value had been stored and loaded
#if defined(__CUDA_ARCH__)
    asm volatile("mov.f32 %0, %1;" : "=f"(x) : "f"(x));
#endif
    return x;
}
__device__ __forceinline__ float fma_plain(float a, float b, float c) {   // as a file without fast math compiles fmaf (no flush of denormals)
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(ALL, v, o, 32);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(ALL, v, o, 32));
    return v;
}
__device__ __forceinline__ void quant32(float xi, Q81Block* y, int lane) {   // a warp holds one block
    const float amax = wmax(fabsf(xi)), sum = wsum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    y->qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y->ds = q8_1_ds(d, sum);
}

// norm_rope_kernel<false> for one head of 256 values, 64 of them rotated
template <class Put>
__device__ __forceinline__ void norm_rope_head(const float* in_row, const float* gamma, int position, const HeadsArgs& a, float* sums, int n_cols, Put put) {
    constexpr int half_rot = 32, n_rot = 64;
    const int tid = threadIdx.x, lane = tid & 31;
    const float x_tid = in_row[tid], x_hi = tid < half_rot ? in_row[tid + half_rot] : 0.0f;
    float partial = keep(x_tid * x_tid);   // (there a loop: the square is rounded before the first sum)
    partial = wsum(partial);
    if (lane == 0) sums[tid >> 5] = partial;
    __syncthreads();
    partial = lane < 8 ? sums[lane] : 0.0f;
    partial = wsum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + a.h.eps);
    if (tid >= n_rot) {
        put(tid, (scale * x_tid) * gamma[tid]);
    } else if (tid < half_rot) {
        const float ka = keep((scale * x_tid) * gamma[tid]), kb = keep((scale * x_hi) * gamma[tid + half_rot]);
        float c, s;
        const float theta_extrap = mrope_pos(a.mtab, position, tid) * powf(a.theta_scale, float(tid));
        rope_scaled_angle(theta_extrap, a.rope.freq_scale, a.rope.corr_low, a.rope.corr_high, a.rope.ext_factor, a.rope.attn_factor, tid, c, s);
        const float bs = keep(kb * s), bc = keep(kb * c);
        put(tid, fmaf(ka, c, -bs));
        put(tid + half_rot, fmaf(ka, s, bc));
    }
}

// blocks: the q heads, then K and V of every K/V head of every token
__global__ void __launch_bounds__(HD, 4) qsa_heads_kernel(const HeadsArgs a, int n_cols) {
    pdl_wait();
    after_wait(a.early);
    __shared__ float sums[32], val[HD], top[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int b = blockIdx.x;
    if (b < a.nq) {
        float* const out = a.h.q + (size_t) b * HD;
        norm_rope_head(a.h.q_full + (size_t) b * 2 * HD, a.h.g_q, a.h.pos_q[b], a, sums, n_cols, [&](int i, float v) { out[i] = v; });
        at_end(a.early);
        return;
    }
    b -= a.nq;
    const int t = b / (2 * NKV), h = (b >> 1) % NKV;
    const bool is_v = (b & 1) != 0;
    const float* const src = (is_v ? a.h.v : a.h.k) + ((size_t) t * NKV + h) * HD;
    float x;
    if (is_v) {
        x = src[tid];
    } else {
        norm_rope_head(src, a.h.g_k, a.h.pos_k[(size_t) t * NKV + h], a, sums, n_cols, [&](int i, float v) { val[i] = v; });
        __syncthreads();
        x = val[tid];
    }
    // kv_append_q8_body: one scale for 64 values, the codes against the stored (fp16) scale
    const int g = tid >> 6;
    const float w = wmax(fabsf(x));
    if (lane == 0) top[warp] = w;
    __syncthreads();
    const uint16_t sbits = f16_from_f32(__fdiv_rn(fmaxf(top[2 * g], top[2 * g + 1]), 127.0f));
    const float sf = f32_from_f16(sbits);
    int q = 0;
    if (sf > 0.0f) {   // |x / sf| <= 127 (1 + 2^-10): the addition rounds to the nearest integer, ties to even
        q = __float_as_int(__fadd_rn(__fdiv_rn(x, sf), 12582912.0f)) - 0x4B400000;
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const long long pos = a.h.step[(size_t) t * kStepCount + kStepPos], page = a.h.page_table[pos / a.h.page_size];
    if (page >= 0) {
        const long long row = (page * NKV + h) * a.h.page_size + (pos % a.h.page_size);
        (is_v ? a.h.v_q : a.h.k_q)[row * HD + tid] = (int8_t) q;
        if ((tid & 63) == 0) (is_v ? a.h.v_scale : a.h.k_scale)[row * (HD / 64) + g] = sbits;
    }
    at_end(a.early);
}

// attn_merge_v2_kernel, the output gate and the quantizer for one query head of one token (block (head, token)).  The chunks' weights are the same for all
// 256 values: they are computed once and shared; the first 16 chunks' values are on their way meanwhile.
__global__ void __launch_bounds__(HD, 4) qsa_finish_kernel(const FinishArgs a) {
    pdl_wait();
    after_wait(a.early);
    constexpr int U = 16;
    __shared__ float s_w[kMaxChunks], s_l[kMaxChunks], s_m[HD / 32];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, warp = d >> 5;
    const size_t at = (size_t) t * a.stride, base = (size_t) (h / G) * a.n_chunks * G + h % G;
    const float* const pa = a.acc + at + base * HD + d;
    float next[U];
    auto load = [&](int c0) {
#pragma unroll
        for (int u = 0; u < U; ++u) next[u] = c0 + u < a.n_chunks ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
    };
    load(0);
    const float raw = a.q_full[((size_t) t * NH + h) * 2 * HD + HD + d];
    const int width = a.steps[(size_t) t * kStepCount + kStepWidth];
    const bool one = d < min(a.n_chunks, kMaxChunks);
    const float mm = one ? a.m[at + base + (size_t) d * G] : 0.0f, ll = one ? a.l[at + base + (size_t) d * G] : 0.0f;
    const int n_act = width > 0 ? min(a.n_chunks, (width - 1) / CHUNK + 1) : 0;
    const float top = wmax(d < n_act ? mm : -FLT_MAX);
    if ((d & 31) == 0) s_m[warp] = top;
    __syncthreads();
    float M = -FLT_MAX;
#pragma unroll
    for (int i = 0; i < HD / 32; ++i) M = fmaxf(M, s_m[i]);
    if (d < n_act) {
        s_w[d] = mm == -FLT_MAX ? -1.0f : __expf(mm - M);   // -1: an empty chunk
        s_l[d] = ll;
    }
    __syncthreads();
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_act; c0 += U) {
        float cur[U];
#pragma unroll
        for (int u = 0; u < U; ++u) cur[u] = next[u];
        if (c0 + U < n_act) load(c0 + U);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float w = c0 + u < n_act ? s_w[c0 + u] : -1.0f;
            if (w >= 0.0f) {
                L = fma_plain(s_l[c0 + u], w, L);
                acc = fma_plain(cur[u], w, acc);
            }
        }
    }
    const float attn = keep(L > 0.0f ? __fdiv_rn(acc, L) : 0.0f);
    const float sigmoid = 1.0f / (1.0f + expf(-raw));
    quant32(keep(attn * sigmoid), a.y + ((size_t) t * NH + h) * (HD / 32) + warp, d & 31);
    at_end(a.early);
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
}  // namespace

bool qsa_heads_rope_ok(const RopeScaling& rope) { return rope_table_for(rope).cos == nullptr && rope_scaling_invalid(rope) == nullptr; }

void qsa_heads(const QsaHeads& h, const RopeScaling& rope, void* stream) {
    HeadsArgs a{h, rope.kernel_args(64), mrope_table(), powf((float) rope.freq_base, -2.0f / 64), h.q_full != nullptr ? h.T * NH : 0, qsa_attn_early() & 1};
    launch_pdl(qsa_heads_kernel, dim3((unsigned) (a.nq + 2 * NKV * h.T)), dim3(HD), 0, static_cast<cudaStream_t>(stream), a, HD);
    check("qsa_heads");
}

void qsa_finish(const float* scratch, const int32_t* steps, int64_t cap, const QsaShapes& s, const float* q_full, void* xq_out, int T, void* stream) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const float* const m = scratch + (size_t) n_chunks * NH * HD;
    const FinishArgs a{scratch, m, m + (size_t) n_chunks * NH, (long long) qsa_decode_attn_scratch_floats(cap, s), steps, q_full, static_cast<Q81Block*>(xq_out), n_chunks,
                       (qsa_attn_early() >> 2) & 1};
    launch_pdl(qsa_finish_kernel, dim3(NH, (unsigned) T), dim3(HD), 0, static_cast<cudaStream_t>(stream), a);
    check("qsa_finish");
}

#else
bool qsa_heads_rope_ok(const RopeScaling&) { return false; }
void qsa_heads(const QsaHeads&, const RopeScaling&, void*) {}
void qsa_finish(const float*, const int32_t*, int64_t, const QsaShapes&, const float*, void*, int, void*) {}
#endif

}  // namespace strata::kernels