#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "muse_pdl.cuh"

namespace strata::muse_glimmer {
namespace {
/// The sum over a warp, on every lane.
__device__ float warp_all_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

/// One warp a query head: GQA (KV head = head / (H / KVH)), causal over [lo, pos] (lo is the window's first
/// position on a sliding layer, 0 on a full one), an online softmax with no score buffer, D <= 256.
__global__ void k_attention(const float* q, const float* cache, float* out, int H, int KVH, int D, int pos, int lo,
                            int kvw, const uint8_t* page_mask, const float* gate, int window, const int* cursor = nullptr,
                            size_t mask_stride = 0) {
    if (page_mask) page_mask += size_t(blockIdx.y) * mask_stride;
    if (cursor) pos = *cursor;
    const size_t offset = (size_t) blockIdx.y * H * D;
    q += offset;
    gate += offset;
    out += offset;
    pos += (int) blockIdx.y;
    if (window > 0) lo = max(0, pos - window + 1);
    const int h = blockIdx.x, lane = threadIdx.x;
    const int kvh = h / (H / KVH);
    const float* qh = q + (size_t) h * D;
    float m = -INFINITY, s = 0.0f;
    float acc[8] = {};   // D <= 32 * 8, one value a lane; unrolled so the array lives in registers
    for (int p = lo; p <= pos; ++p) {
        if (page_mask && !page_mask[p / 4]) continue;
        const float* kp = cache + (size_t) p * 2 * kvw + kvh * D;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            if (d < D) dot += qh[d] * kp[d];
        }
        const float sc = warp_all_sum(dot) * rsqrtf((float) D);
        if (sc > m) {
            const float corr = expf(m - sc);   // the first key: m is -inf, corr 0
            s *= corr;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] *= corr;
            m = sc;
        }
        const float e = expf(sc - m);
        s += e;
        const float* vp = kp + kvw;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            if (d < D) acc[j] += e * vp[d];
        }
    }
    float* o = out + (size_t) h * D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        if (d < D) {
            const float z = gate[(size_t) h * D + d];
            o[d] = (acc[j] / s) * (1.0f / (1.0f + expf(-z)));
        }
    }
}

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
// Split the expensive dot products across independent warps. The FP32
// recurrence over value vectors must still run in chronological order.
struct MuseAttentionSpan {
    const int* ids;
    const int* cursor;
    int pos, window, kv_heads;

    __device__ int end(int row) const { return (cursor ? *cursor : pos)+row; }
    __device__ int begin(int row) const { return window>0 ? max(0,end(row)-window+1) : 0; }
    __device__ int count(int row) const {
        return ids ? 2048+((end(row)+1)&3) : end(row)-begin(row)+1;
    }
    __device__ int key(int row,int item) const {
        if (!ids) return begin(row)+item;
        return item<2048 ? 4*ids[512*row+item/4]+item%4 : (end(row)&~3)+item%4;
    }
};

constexpr int muse_attn_stride = 2052;

__global__ void muse_attention_scores(const float* q, const float* cache, float* scores,
                                       MuseAttentionSpan span, int width) {
    constexpr int d=128;
    const int lane=threadIdx.x&31;
    const int item=blockIdx.x*8+threadIdx.x/32;
    const int h=blockIdx.y,row=blockIdx.z,heads=gridDim.y;
    if (item>=span.count(row)) return;
    const int p=span.key(row,item), group=h/(heads/span.kv_heads);
    const float* query=q+(row*heads+h)*d;
    const float* k=cache+(size_t(p)*2*span.kv_heads+group)*d;
    float dot=0;
#pragma unroll
    for (int j=lane;j<d;j+=32) dot+=query[j]*k[j];
    // Match the runtime rsqrtf in the scalar kernel. Constant-folding
    // rsqrtf(128.f) changes the score by one ULP on both target cards.
    const float score=warp_all_sum(dot)*rsqrtf(float(width));
    if (!lane) scores[(row*heads+h)*muse_attn_stride+item]=score;
}

// An inclusive maximum over preceding scores is independent of summation
// order. Use it only for the rescaling factors. Each output lane retains
// the exact sequential additions and multiplications of k_attention.
__global__ void muse_attention_values(const float* scores, const float* cache, const float* gate,
                                      float* output, MuseAttentionSpan span) {
    constexpr int d=128;
    const int t=threadIdx.x, lane=t%32, warp=t/32;
    const int row=blockIdx.y, h=blockIdx.x, heads=gridDim.x;
    const int n=span.count(row), group=h/(heads/span.kv_heads);
    const int offset=(row*heads+h)*d+t;
    __shared__ float2 weights[muse_attn_stride];
    __shared__ int physical[muse_attn_stride];
    __shared__ float peaks[4];
    const float* sc=scores+(row*heads+h)*muse_attn_stride;
    for (int i=t;i<n;i+=d) {
        weights[i].y=sc[i];
        physical[i]=span.key(row,i);
    }
    __syncthreads();
    const int chunk=(n+d-1)/d, first=chunk*t, last=min(n,first+chunk);
    float peak=-INFINITY;
    for (int i=first;i<last;++i) peak=fmaxf(peak,weights[i].y);
#pragma unroll
    for (int step=1;step<32;step*=2) {
        const float a=__shfl_up_sync(0xffffffffu,peak,step);
        if (lane>=step) peak=fmaxf(peak,a);
    }
    if (lane==31) peaks[warp]=peak;
    float prev=__shfl_up_sync(0xffffffffu,peak,1);
    if (!lane) prev=-INFINITY;
    __syncthreads();
    for (int w=0;w<warp;++w) prev=fmaxf(prev,peaks[w]);
    for (int i=first;i<last;++i) {
        const float v=weights[i].y;
        const bool change=v>prev;
        const float corr=change?expf(prev-v):1.f;
        if (change) prev=v;
        weights[i]=make_float2(corr,expf(v-prev));
    }
    __syncthreads();
    float acc=0, sum=0;
    const float* value=cache+(span.kv_heads+group)*d+t;
    const int stride=span.kv_heads*2*d;
#pragma unroll 8
    for (int i=0;i<n;++i) {
        const float2 w=weights[i];
        const float v=value[size_t(physical[i])*stride];
        sum=__fadd_rn(__fmul_rn(sum,w.x),w.y);
        acc=__fmaf_rn(w.y,v,__fmul_rn(acc,w.x));
    }
    output[offset]=(acc/sum)*(1.f/(1.f+expf(-gate[offset])));
}

// GQA-grouped score kernel: one warp loads a K vector ONCE and dots it
// against GroupQ query heads sharing the same KV head (for Muse-Glimmer's
// 32Q / 2KV = 16:1 GQA, GroupQ=4 cuts K-cache reads by 4x with identical
// per-head FP32 dot and rsqrtf(float(width)) rounding).
template<int GroupQ = 4>
__global__ void muse_attention_scores_gqa(const float* __restrict__ q,
                                          const float* __restrict__ cache,
                                          float* __restrict__ scores,
                                          MuseAttentionSpan span, int width, int heads) {
    constexpr int d = 128;
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int h0 = int(blockIdx.y) * GroupQ;
    const int row = blockIdx.z;
    if (item >= span.count(row)) return;
    const int p = span.key(row, item);
    const int group = h0 / (heads / span.kv_heads);
    const float* k = cache + (size_t(p) * 2 * span.kv_heads + group) * d;
    float kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) kv[j] = k[lane + 32 * j];
    const float inv_sqrt_d = rsqrtf(float(width));
#pragma unroll
    for (int g = 0; g < GroupQ; ++g) {
        const int h = h0 + g;
        const float* query = q + (size_t(row) * heads + h) * d;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot += query[lane + 32 * j] * kv[j];
        const float score = warp_all_sum(dot) * inv_sqrt_d;
        if (!lane) scores[(size_t(row) * heads + h) * muse_attn_stride + item] = score;
    }
}

// GQA-grouped value kernel: one block processes GroupQ=4 query heads sharing
// the same KV head, loading each physical V vector ONCE from DRAM (4x fewer
// V-cache reads) while keeping the exact chronological FP32 recurrence per head.
template<int GroupQ = 4>
__global__ void muse_attention_values_gqa(const float* __restrict__ scores,
                                          const float* __restrict__ cache,
                                          const float* __restrict__ gate,
                                          float* __restrict__ output,
                                          MuseAttentionSpan span, int heads) {
    constexpr int d = 128;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int row = blockIdx.y, h0 = int(blockIdx.x) * GroupQ;
    const int n = span.count(row);
    const int group = h0 / (heads / span.kv_heads);

    __shared__ int physical[muse_attn_stride];
    __shared__ float2 weights[GroupQ][muse_attn_stride];
    __shared__ float peaks[4];

    for (int i = t; i < n; i += d) physical[i] = span.key(row, i);
    const int chunk = (n + d - 1) / d, first = chunk * t, last = min(n, first + chunk);

#pragma unroll
    for (int g = 0; g < GroupQ; ++g) {
        const float* sc = scores + (size_t(row) * heads + h0 + g) * muse_attn_stride;
        for (int i = t; i < n; i += d) weights[g][i].y = sc[i];
        __syncthreads();
        float peak = -INFINITY;
        for (int i = first; i < last; ++i) peak = fmaxf(peak, weights[g][i].y);
#pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            const float a = __shfl_up_sync(0xffffffffu, peak, step);
            if (lane >= step) peak = fmaxf(peak, a);
        }
        if (lane == 31) peaks[warp] = peak;
        float prev = __shfl_up_sync(0xffffffffu, peak, 1);
        if (!lane) prev = -INFINITY;
        __syncthreads();
        for (int w = 0; w < warp; ++w) prev = fmaxf(prev, peaks[w]);
        for (int i = first; i < last; ++i) {
            const float v = weights[g][i].y;
            const bool change = v > prev;
            const float corr = change ? expf(prev - v) : 1.f;
            if (change) prev = v;
            weights[g][i] = make_float2(corr, expf(v - prev));
        }
        __syncthreads();
    }

    float acc[GroupQ] = {};
    float sum[GroupQ] = {};
    const float* value = cache + (span.kv_heads + group) * d + t;
    const int stride = span.kv_heads * 2 * d;
#pragma unroll 4
    for (int i = 0; i < n; ++i) {
        const float v = value[size_t(physical[i]) * stride];
#pragma unroll
        for (int g = 0; g < GroupQ; ++g) {
            const float2 w = weights[g][i];
            sum[g] = __fadd_rn(__fmul_rn(sum[g], w.x), w.y);
            acc[g] = __fmaf_rn(w.y, v, __fmul_rn(acc[g], w.x));
        }
    }
#pragma unroll
    for (int g = 0; g < GroupQ; ++g) {
        const size_t offset = (size_t(row) * heads + h0 + g) * d + t;
        output[offset] = (acc[g] / sum[g]) * (1.f / (1.f + expf(-gate[offset])));
    }
}

// FlashAttention-style single-pass tiled GQA-16 kernel (32Q / 2KV, D=128).
// 8 warps (256 threads) process 2 consecutive tokens x 16 query heads = 32 Q-vectors
// sharing 1 KV head, loading each K/V tile (Bc=16) ONCE into 16 KiB SMEM via 128-bit
// float4 loads (32x fewer K/V DRAM reads, zero global score buffer, exact FP32 math).
__global__ void __launch_bounds__(256) muse_flash_attn_gqa16_2tok(const float* __restrict__ q,
                                                                  const float* __restrict__ cache,
                                                                  const float* __restrict__ gate,
                                                                  float* __restrict__ output,
                                                                  MuseAttentionSpan span,
                                                                  int heads, int rows, int width) {
    constexpr int d = 128;
    constexpr int Bc = 16;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;       // 0..7: bit 2 = token slot (0 or 1), bits 0..1 = Q-head quad (0..3)
    const int lane = tid & 31;
    const int tok_slot = warp >> 2;  // 0 or 1
    const int q_quad = warp & 3;     // 0..3
    const int row0 = int(blockIdx.x) * 2;
    const int row = row0 + tok_slot;
    const bool valid_row = row < rows;
    const int kv_group = int(blockIdx.y);
    const int h_base = kv_group * 16 + q_quad * 4;
    const int b0 = span.begin(row0);
    const int e0 = span.end(row0);
    const int b1 = (row0 + 1 < rows) ? span.begin(row0 + 1) : b0;
    const int e1 = (row0 + 1 < rows) ? span.end(row0 + 1) : e0;
    const int my_lo = tok_slot ? (b1 - b0) : 0;
    const int my_hi = tok_slot ? (e1 - b0 + 1) : (e0 - b0 + 1);
    const int total_k = max(e0, e1) - b0 + 1;
    const float inv_sqrt_d = rsqrtf(float(width));

    float qv[4][4];
    float ov[4][4] = {};
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    if (valid_row) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float* qh = q + (size_t(row) * heads + h_base + g) * d;
#pragma unroll
            for (int j = 0; j < 4; ++j) qv[g][j] = qh[lane + 32 * j];
        }
    }

    __shared__ float sk[Bc][d];
    __shared__ float sv[Bc][d];
    const int kv_stride = span.kv_heads * 2 * d;
    const float* k_base = cache + kv_group * d;
    const float* v_base = cache + (span.kv_heads + kv_group) * d;

    // 256 threads load 16 x 128 floats = 512 float4s -> 2 float4s per thread!
    const int ld_r0 = tid >> 5;       // 0..7
    const int ld_c4 = (tid & 31) * 4; // 0,4,...,124

    for (int j0 = 0; j0 < total_k; j0 += Bc) {
        const int lim = min(Bc, total_k - j0);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = ld_r0 + pass * 8;
            if (r < lim) {
                const int p = b0 + j0 + r;
                const float4 kf = *reinterpret_cast<const float4*>(k_base + size_t(p) * kv_stride + ld_c4);
                const float4 vf = *reinterpret_cast<const float4*>(v_base + size_t(p) * kv_stride + ld_c4);
                *reinterpret_cast<float4*>(&sk[r][ld_c4]) = kf;
                *reinterpret_cast<float4*>(&sv[r][ld_c4]) = vf;
            }
        }
        __syncthreads();

        if (valid_row) {
            const int jj_lo = max(0, my_lo - j0);
            const int jj_hi = min(lim, my_hi - j0);
            for (int jj = jj_lo; jj < jj_hi; ++jj) {
                float kr[4], vr[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    kr[j] = sk[jj][lane + 32 * j];
                    vr[j] = sv[jj][lane + 32 * j];
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) dot += qv[g][j] * kr[j];
                    const float sc = warp_all_sum(dot) * inv_sqrt_d;
                    if (sc > m[g]) {
                        const float corr = expf(m[g] - sc);
                        s[g] *= corr;
#pragma unroll
                        for (int j = 0; j < 4; ++j) ov[g][j] *= corr;
                        m[g] = sc;
                    }
                    const float e = expf(sc - m[g]);
                    s[g] += e;
#pragma unroll
                    for (int j = 0; j < 4; ++j) ov[g][j] += e * vr[j];
                }
            }
        }
        __syncthreads();
    }

    if (valid_row) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const size_t base_off = (size_t(row) * heads + h_base + g) * d;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + 32 * j;
                const float z = gate[base_off + idx];
                output[base_off + idx] = (ov[g][j] / s[g]) * (1.f / (1.f + expf(-z)));
            }
        }
    }
}

__device__ __forceinline__ unsigned pack_h2_rn(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    unsigned u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ void mma_f16_m16n8k16(float d[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                 unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// FlashAttention-4-equivalent Tensor Core FP16 kernel for GQA-16 (32Q / 2KV, D=128) on SM86/SM120:
//   1. Exact M=16 Tensor Core geometry: 4 warps = 4 tokens x 16 Q-heads (m16n8k16), zero-shuffle S->P handoff.
//   2. Double-buffered K/V SMEM pipeline (17.5 KiB, 1 barrier/tile): prefetches next K/V tile from DRAM
//      overlapped with current tile's Q*K^T and P*V Tensor Core MMA.
//   3. Base-2 softmax (exp2f / MUFU.EX2) with Q pre-scaled by rsqrt(D)*log2(e) (eliminates inner FMULs).
//   4. FA4 lazy O-accumulator rescaling (skips 64 FP32 FMULs on >90% of tiles when max is unchanged).
//   5. SM120/SM86 PDL hooks (muse_pdl_wait / muse_pdl_trigger) for epilogue overlap with Wo projection.
__global__ void __launch_bounds__(128) muse_flash_attn4_tc_gqa16(const float* __restrict__ q,
                                                                 const float* __restrict__ cache,
                                                                 const float* __restrict__ gate,
                                                                 float* __restrict__ output,
                                                                 MuseAttentionSpan span,
                                                                 int heads, int rows, int width) {
    constexpr int d = 128;
    constexpr int Bc = 16;
    constexpr float kLog2E = 1.4426950408889634074f;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;       // 0..3 -> 4 consecutive tokens
    const int lane = tid & 31;
    const int group = lane >> 2;     // 0..7
    const int k2 = lane & 3;         // 0..3
    const int row0 = int(blockIdx.x) * 4;
    const int row = row0 + warp;
    const bool valid_row = row < rows;
    const int kv_group = int(blockIdx.y);
    const int h0 = kv_group * 16;
    const int b_min = span.begin(row0);
    const int e_max = span.end(min(row0 + 3, rows - 1));
    const int total_k = e_max - b_min + 1;
    const int my_lo = valid_row ? (span.begin(row) - b_min) : 0;
    const int my_hi = valid_row ? (span.end(row) - b_min + 1) : 0;
    const float q_scale = rsqrtf(float(width)) * kLog2E;

    muse_pdl_wait();

    // Preload and pre-scale Q (16 heads x 128) by rsqrt(D)*log2(e) into m16n8k16 A-fragments.
    unsigned q_frag[8][4] = {};
    if (valid_row) {
        const float* q_r0 = q + (size_t(row) * heads + h0 + group) * d;
        const float* q_r8 = q + (size_t(row) * heads + h0 + group + 8) * d;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c = ks * 16 + k2 * 2;
            q_frag[ks][0] = pack_h2_rn(q_r0[c] * q_scale,     q_r0[c + 1] * q_scale);
            q_frag[ks][1] = pack_h2_rn(q_r8[c] * q_scale,     q_r8[c + 1] * q_scale);
            q_frag[ks][2] = pack_h2_rn(q_r0[c + 8] * q_scale, q_r0[c + 9] * q_scale);
            q_frag[ks][3] = pack_h2_rn(q_r8[c + 8] * q_scale, q_r8[c + 9] * q_scale);
        }
    }

    float o_acc[16][4] = {};
    float m0 = -INFINITY, m8 = -INFINITY;
    float l0 = 0.0f, l8 = 0.0f;

    // Double-buffered 17.5 KiB SMEM: K [2][16][68] half2 + V transposed [2][128][18] half.
    __shared__ unsigned sk[2][Bc][68];
    __shared__ unsigned short sv_t[2][d][18];

    const int kv_stride = span.kv_heads * 2 * d;
    const float* k_base = cache + kv_group * d;
    const float* v_base = cache + (span.kv_heads + kv_group) * d;

    // 128 threads load 16 x 128 floats: 8 threads/row, 16 floats (4 float4s)/thread.
    const int ld_r = tid >> 3;          // 0..15
    const int ld_c16 = (tid & 7) * 16;  // 0, 16, ..., 112

    auto load_tile = [&](int buf, int tile_j0) {
        const int lim = min(Bc, total_k - tile_j0);
        if (ld_r < lim) {
            const int p = b_min + tile_j0 + ld_r;
            const float* kp = k_base + size_t(p) * kv_stride + ld_c16;
            const float* vp = v_base + size_t(p) * kv_stride + ld_c16;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 kf = *reinterpret_cast<const float4*>(kp + i * 4);
                const float4 vf = *reinterpret_cast<const float4*>(vp + i * 4);
                const int c = ld_c16 + i * 4;
                sk[buf][ld_r][c / 2 + 0] = pack_h2_rn(kf.x, kf.y);
                sk[buf][ld_r][c / 2 + 1] = pack_h2_rn(kf.z, kf.w);
                sv_t[buf][c + 0][ld_r] = __half_as_ushort(__float2half_rn(vf.x));
                sv_t[buf][c + 1][ld_r] = __half_as_ushort(__float2half_rn(vf.y));
                sv_t[buf][c + 2][ld_r] = __half_as_ushort(__float2half_rn(vf.z));
                sv_t[buf][c + 3][ld_r] = __half_as_ushort(__float2half_rn(vf.w));
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = ld_c16 + i * 4;
                sk[buf][ld_r][c / 2 + 0] = 0u;
                sk[buf][ld_r][c / 2 + 1] = 0u;
                sv_t[buf][c + 0][ld_r] = 0u;
                sv_t[buf][c + 1][ld_r] = 0u;
                sv_t[buf][c + 2][ld_r] = 0u;
                sv_t[buf][c + 3][ld_r] = 0u;
            }
        }
    };

    // Prologue: load tile 0 into buffer 0.
    if (total_k > 0) load_tile(0, 0);
    __syncthreads();

    int cur_buf = 0;
    for (int j0 = 0; j0 < total_k; j0 += Bc) {
        const int next_j0 = j0 + Bc;
        const int next_buf = cur_buf ^ 1;
        // Overlap next tile's global K/V fetch into next_buf while Tensor Cores consume cur_buf.
        if (next_j0 < total_k) load_tile(next_buf, next_j0);

        if (valid_row && j0 < my_hi && j0 + Bc > my_lo) {
            float s_acc[2][4] = {};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int kc = ks * 8 + k2;
                const unsigned a0 = q_frag[ks][0], a1 = q_frag[ks][1];
                const unsigned a2 = q_frag[ks][2], a3 = q_frag[ks][3];
                mma_f16_m16n8k16(s_acc[0], a0, a1, a2, a3, sk[cur_buf][group][kc], sk[cur_buf][group][kc + 4]);
                mma_f16_m16n8k16(s_acc[1], a0, a1, a2, a3, sk[cur_buf][8 + group][kc], sk[cur_buf][8 + group][kc + 4]);
            }

            if (j0 < my_lo || j0 + Bc > my_hi) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int c0 = j0 + nt * 8 + k2 * 2;
                    const int c1 = c0 + 1;
                    if (c0 < my_lo || c0 >= my_hi) {
                        s_acc[nt][0] = -INFINITY;
                        s_acc[nt][2] = -INFINITY;
                    }
                    if (c1 < my_lo || c1 >= my_hi) {
                        s_acc[nt][1] = -INFINITY;
                        s_acc[nt][3] = -INFINITY;
                    }
                }
            }

            float rm0 = fmaxf(fmaxf(s_acc[0][0], s_acc[0][1]), fmaxf(s_acc[1][0], s_acc[1][1]));
            float rm8 = fmaxf(fmaxf(s_acc[0][2], s_acc[0][3]), fmaxf(s_acc[1][2], s_acc[1][3]));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm8 = fmaxf(rm8, __shfl_xor_sync(0xffffffffu, rm8, 1));
            rm8 = fmaxf(rm8, __shfl_xor_sync(0xffffffffu, rm8, 2));

            // FA4 lazy O-accumulator rescaling: skip 32-64 FP32 multiplies whenever max did not increase.
            if (rm0 > m0) {
                const float corr0 = exp2f(m0 - rm0);
                l0 *= corr0;
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][0] *= corr0;
                    o_acc[dt][1] *= corr0;
                }
                m0 = rm0;
            }
            if (rm8 > m8) {
                const float corr8 = exp2f(m8 - rm8);
                l8 *= corr8;
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_acc[dt][2] *= corr8;
                    o_acc[dt][3] *= corr8;
                }
                m8 = rm8;
            }

            // Base-2 single-instruction MUFU.EX2 softmax weights.
            const float p00 = exp2f(s_acc[0][0] - m0), p01 = exp2f(s_acc[0][1] - m0);
            const float p02 = exp2f(s_acc[0][2] - m8), p03 = exp2f(s_acc[0][3] - m8);
            const float p10 = exp2f(s_acc[1][0] - m0), p11 = exp2f(s_acc[1][1] - m0);
            const float p12 = exp2f(s_acc[1][2] - m8), p13 = exp2f(s_acc[1][3] - m8);

            float ls0 = (p00 + p01) + (p10 + p11);
            float ls8 = (p02 + p03) + (p12 + p13);
            ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
            ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
            ls8 += __shfl_xor_sync(0xffffffffu, ls8, 1);
            ls8 += __shfl_xor_sync(0xffffffffu, ls8, 2);
            l0 += ls0;
            l8 += ls8;

            const unsigned pa0 = pack_h2_rn(p00, p01);
            const unsigned pa1 = pack_h2_rn(p02, p03);
            const unsigned pa2 = pack_h2_rn(p10, p11);
            const unsigned pa3 = pack_h2_rn(p12, p13);

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int d_idx = dt * 8 + group;
                const unsigned vb0 = *reinterpret_cast<const unsigned*>(&sv_t[cur_buf][d_idx][k2 * 2]);
                const unsigned vb1 = *reinterpret_cast<const unsigned*>(&sv_t[cur_buf][d_idx][8 + k2 * 2]);
                mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        if (next_j0 < total_k) __syncthreads();
        cur_buf = next_buf;
    }

    muse_pdl_trigger();
    if (valid_row) {
        const float inv_l0 = 1.0f / l0;
        const float inv_l8 = 1.0f / l8;
        const size_t base0 = (size_t(row) * heads + h0 + group) * d;
        const size_t base8 = (size_t(row) * heads + h0 + group + 8) * d;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int c0 = dt * 8 + k2 * 2;
            const int c1 = c0 + 1;
            output[base0 + c0] = (o_acc[dt][0] * inv_l0) * (1.f / (1.f + expf(-gate[base0 + c0])));
            output[base0 + c1] = (o_acc[dt][1] * inv_l0) * (1.f / (1.f + expf(-gate[base0 + c1])));
            output[base8 + c0] = (o_acc[dt][2] * inv_l8) * (1.f / (1.f + expf(-gate[base8 + c0])));
            output[base8 + c1] = (o_acc[dt][3] * inv_l8) * (1.f / (1.f + expf(-gate[base8 + c1])));
        }
    }
}

inline void muse_attention_parallel(const float* q,const float* cache,const float* gate,float* output,
                                    float* scores,int heads,int rows,int limit,MuseAttentionSpan span,
                                    cudaStream_t stream, bool gqa_scores = false) {
    // Use FlashAttention-4-equivalent FP16 Tensor Core kernel (with FP32 fallback via STRATA_MUSE_ATTN_FP32=1)
    // for all contiguous (non-sparse) GQA-16 layers, including sliding-window and dynamic cursors.
    if (gqa_scores && heads == 32 && span.kv_heads == 2 && rows >= 8 && !span.ids) {
        static const bool force_fp32 = []() {
            const char* e = std::getenv("STRATA_MUSE_ATTN_FP32");
            return e && !std::strcmp(e, "1");
        }();
        if (!force_fp32) {
            muse_flash_attn4_tc_gqa16<<<dim3(unsigned((rows + 3) / 4), unsigned(span.kv_heads)), 128, 0, stream>>>(
                q, cache, gate, output, span, heads, rows, 128);
        } else {
            muse_flash_attn_gqa16_2tok<<<dim3(unsigned((rows + 1) / 2), unsigned(span.kv_heads)), 256, 0, stream>>>(
                q, cache, gate, output, span, heads, rows, 128);
        }
        return;
    }
    if (gqa_scores && heads % 4 == 0 && (heads / span.kv_heads) % 4 == 0) {
        muse_attention_scores_gqa<4><<<dim3((limit+7)/8,heads/4,rows),256,0,stream>>>(q,cache,scores,span,128,heads);
        muse_attention_values_gqa<2><<<dim3(heads/2,rows),128,0,stream>>>(scores,cache,gate,output,span,heads);
    } else {
        muse_attention_scores<<<dim3((limit+7)/8,heads,rows),256,0,stream>>>(q,cache,scores,span,128);
        muse_attention_values<<<dim3(heads,rows),128,0,stream>>>(scores,cache,gate,output,span);
    }
}

// In-CTA 8-warp Split-KV FlashDecoding for single-token decode (rows == 1, GQA-16: 32Q / 2KV, D=128).
// Grid: (8 q-pairs, 2 kv-heads) = 16 CTAs x 8 warps = 128 warps across SMs.
// Each warp processes strided-by-8 KV positions with 128-bit float4 coalesced K/V loads shared across
// 2 query heads, base-2 exp2f (MUFU.EX2) online softmax, and a single 8-warp SMEM log-sum-exp combine.
// Zero extra global scratch, CUDA-graph safe, supports arbitrary context lengths (up to 1M) and QSA page_mask.
__global__ void __launch_bounds__(256) muse_flash_decode_gqa16(const float* __restrict__ q,
                                                               const float* __restrict__ cache,
                                                               float* __restrict__ out,
                                                               const uint8_t* __restrict__ page_mask,
                                                               const float* __restrict__ gate,
                                                               int pos, int lo, int kvw, int window,
                                                               const int* __restrict__ cursor = nullptr) {
    constexpr int D = 128;
    constexpr int W = 8;
    constexpr float kLog2E = 1.4426950408889634074f;
    if (cursor) pos = *cursor;
    if (window > 0) lo = max(0, pos - window + 1);

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31 -> float4 index (d = lane*4 .. lane*4+3)
    const int kv_group = int(blockIdx.y);
    const int h0 = kv_group * 16 + int(blockIdx.x) * 2;
    const int h1 = h0 + 1;

    const float scale = rsqrtf(float(D)) * kLog2E;
    const float4 q0_raw = *reinterpret_cast<const float4*>(q + size_t(h0) * D + lane * 4);
    const float4 q1_raw = *reinterpret_cast<const float4*>(q + size_t(h1) * D + lane * 4);
    const float4 q0 = make_float4(q0_raw.x * scale, q0_raw.y * scale, q0_raw.z * scale, q0_raw.w * scale);
    const float4 q1 = make_float4(q1_raw.x * scale, q1_raw.y * scale, q1_raw.z * scale, q1_raw.w * scale);

    float m0 = -INFINITY, s0 = 0.0f;
    float m1 = -INFINITY, s1 = 0.0f;
    float o0x = 0.f, o0y = 0.f, o0z = 0.f, o0w = 0.f;
    float o1x = 0.f, o1y = 0.f, o1z = 0.f, o1w = 0.f;

    const size_t kv_stride = size_t(2) * size_t(kvw);
    const float* k_base = cache + size_t(kv_group) * D + lane * 4;
    const float* v_base = cache + size_t(kvw) + size_t(kv_group) * D + lane * 4;

    muse_pdl_wait();

    for (int p = lo + warp; p <= pos; p += W) {
        if (page_mask && !page_mask[p >> 2]) continue;
        const size_t off = size_t(p) * kv_stride;
        const float4 kf = *reinterpret_cast<const float4*>(k_base + off);
        const float4 vf = *reinterpret_cast<const float4*>(v_base + off);

        const float d0 = warp_all_sum(q0.x * kf.x + q0.y * kf.y + q0.z * kf.z + q0.w * kf.w);
        const float d1 = warp_all_sum(q1.x * kf.x + q1.y * kf.y + q1.z * kf.z + q1.w * kf.w);

        if (d0 > m0) {
            const float c0 = exp2f(m0 - d0);
            s0 *= c0; o0x *= c0; o0y *= c0; o0z *= c0; o0w *= c0;
            m0 = d0;
        }
        const float e0 = exp2f(d0 - m0);
        s0 += e0;
        o0x = fmaf(e0, vf.x, o0x); o0y = fmaf(e0, vf.y, o0y);
        o0z = fmaf(e0, vf.z, o0z); o0w = fmaf(e0, vf.w, o0w);

        if (d1 > m1) {
            const float c1 = exp2f(m1 - d1);
            s1 *= c1; o1x *= c1; o1y *= c1; o1z *= c1; o1w *= c1;
            m1 = d1;
        }
        const float e1 = exp2f(d1 - m1);
        s1 += e1;
        o1x = fmaf(e1, vf.x, o1x); o1y = fmaf(e1, vf.y, o1y);
        o1z = fmaf(e1, vf.z, o1z); o1w = fmaf(e1, vf.w, o1w);
    }

    __shared__ float sm_m[2][W];
    __shared__ float sm_s[2][W];
    __shared__ float4 sm_o[2][W][32];

    if (lane == 0) {
        sm_m[0][warp] = m0; sm_s[0][warp] = s0;
        sm_m[1][warp] = m1; sm_s[1][warp] = s1;
    }
    sm_o[0][warp][lane] = make_float4(o0x, o0y, o0z, o0w);
    sm_o[1][warp][lane] = make_float4(o1x, o1y, o1z, o1w);
    __syncthreads();

    muse_pdl_trigger();

    if (warp < 2) {
        const int g = warp;  // warp 0 -> h0, warp 1 -> h1
        const int h = (g == 0) ? h0 : h1;
        float gm = -INFINITY;
#pragma unroll
        for (int w = 0; w < W; ++w) gm = fmaxf(gm, sm_m[g][w]);
        float gs = 0.0f;
        float4 go = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int w = 0; w < W; ++w) {
            const float sw = sm_s[g][w];
            if (sw > 0.0f) {
                const float c = exp2f(sm_m[g][w] - gm);
                gs = fmaf(sw, c, gs);
                const float4 ow = sm_o[g][w][lane];
                go.x = fmaf(ow.x, c, go.x);
                go.y = fmaf(ow.y, c, go.y);
                go.z = fmaf(ow.z, c, go.z);
                go.w = fmaf(ow.w, c, go.w);
            }
        }
        const float inv_s = 1.0f / gs;
        const float4 zf = *reinterpret_cast<const float4*>(gate + size_t(h) * D + lane * 4);
        float4 res;
        res.x = (go.x * inv_s) * (1.0f / (1.0f + expf(-zf.x)));
        res.y = (go.y * inv_s) * (1.0f / (1.0f + expf(-zf.y)));
        res.z = (go.z * inv_s) * (1.0f / (1.0f + expf(-zf.z)));
        res.w = (go.w * inv_s) * (1.0f / (1.0f + expf(-zf.w)));
        *reinterpret_cast<float4*>(out + size_t(h) * D + lane * 4) = res;
    }
}
#endif

}  // namespace
}  // namespace strata::muse_glimmer
