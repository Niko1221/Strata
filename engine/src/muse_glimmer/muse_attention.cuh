#pragma once
#include <cuda_runtime.h>
#include <cstdint>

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

inline void muse_attention_parallel(const float* q,const float* cache,const float* gate,float* output,
                                    float* scores,int heads,int rows,int limit,MuseAttentionSpan span,
                                    cudaStream_t stream) {
    muse_attention_scores<<<dim3((limit+7)/8,heads,rows),256,0,stream>>>(q,cache,scores,span,128);
    muse_attention_values<<<dim3(heads,rows),128,0,stream>>>(scores,cache,gate,output,span);
}
#endif

}  // namespace
}  // namespace strata::muse_glimmer
