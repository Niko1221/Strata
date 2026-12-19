// Two-card SM75 attention. Extra warps evaluate query heads while the first HD threads load K/V.
#include "kernels.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace fnx {
namespace {
constexpr int ATT_SPLITS = 16, ATT_CH = 32, ATT_QPK = NQH / NKVH, ATT_MAXH = ATT_QPK, ATT_ROWS = 64;
constexpr int QSA_MAXSEL = QSA_TOP_K + 3;
struct AttPart {
    float m, z;
};
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ int kv_owned(int p, int card) {
    const int b = p / 4, blocks = (b + NCARD - 1 - card) / NCARD;
    return blocks * 4 + (kv_card(b) == card ? p % 4 + 1 : 0);
}
template <int BT>
__global__ void __launch_bounds__(BT)
    k_attn_warps(const float *qg, const __half *kc, const __half *vc, KvPages g, float *acc_out, AttPart *mz_out,
                 int nq, int q0, int nkv, int kv0, const int *pos0p, const int *__restrict__ cells,
                 const int *__restrict__ n_cells, int card, LaneRows lr) {
    // t: the window's row; its position and pages: its lane's (lr), or the sequence's *pos0p + t
    const int s = blockIdx.x, t = blockIdx.y, kvl = blockIdx.z, i = threadIdx.x, lane = i & 31, warp = i >> 5;
    g = row_pages(g, lr, t);
    // the attended positions (local indices on this card): the selection's list, or every owned one up to the row's
    const int *list = cells && n_cells[t] >= 0 ? cells + (size_t)t * QSA_MAXSEL : nullptr;
    const int ctx = list ? n_cells[t] : kv_owned(row_pos(lr, pos0p, t), card);
    // the local q heads of KV head kv0 + kvl: global heads [(kv0 + kvl) * QPK, + QPK) within [q0, q0 + nq)
    const int g0 = max(q0, (kv0 + kvl) * ATT_QPK), g1 = min(q0 + nq, (kv0 + kvl + 1) * ATT_QPK);
    const int h0 = g0 - q0, nh = g1 - g0;
    const int len = ((ctx + ATT_SPLITS - 1) / ATT_SPLITS + ATT_CH - 1) / ATT_CH * ATT_CH;
    const int p0 = s * len, p1 = min(ctx, p0 + len);
    __shared__ float q[ATT_MAXH][HD];
    __shared__ float kk[ATT_CH][HD + 1];
    __shared__ float e[ATT_MAXH][ATT_CH];
    __shared__ float scale[ATT_MAXH];
    for (int k = i; k < nh * HD; k += BT)
        q[k / HD][k % HD] = qg[((size_t)t * nq + h0 + k / HD) * 2 * HD + k % HD];
    constexpr int HPW = (ATT_MAXH + BT / 32 - 1) / (BT / 32); // heads per warp: warp w keeps heads w, w + 8
    float m[HPW], z[HPW];
#pragma unroll
    for (int k = 0; k < HPW; ++k) {
        m[k] = -INFINITY;
        z[k] = 0.f;
    }
    float acc[ATT_MAXH] = {};
    __syncthreads();
#pragma unroll 1
    for (int c0 = p0; c0 < p1; c0 += ATT_CH) {
        const int np = min(ATT_CH, p1 - c0);
        // the chunk's K rows into shared memory and this thread's dimension of its V rows into registers
        float vr[ATT_CH];
        if (i < HD) {

#pragma unroll
            for (int pp = 0; pp < ATT_CH; ++pp) {
                const int pos = pp < np ? (list ? list[c0 + pp] : c0 + pp) : 0;
                if (g.q8) {
                    const size_t r = kvq_row(g, pos) + (size_t)kvl * HD + i,
                                 sc = kvq_scale(g, pos) + ((size_t)kvl * HD + i) / KV8_GROUP;
                    kk[pp][i] = pp < np ? reinterpret_cast<const int8_t *>(kc)[r] * __half2float(kc[sc]) : 0.f;
                    vr[pp] = pp < np ? reinterpret_cast<const int8_t *>(vc)[r] * __half2float(vc[sc]) : 0.f;
                    continue;
                }
                const size_t r = kvp_row(g, pos) + (size_t)kvl * HD + i; // nkv == NKVH: a row holds both heads
                kk[pp][i] = pp < np ? __half2float(kc[r]) : 0.f;
                vr[pp] = pp < np ? __half2float(vc[r]) : 0.f;
            }
        }
        __syncthreads();
        // head warp + 8 k: lane = position; its score, then the head's online-softmax step
#pragma unroll
        for (int k = 0; k < HPW; ++k) {
            const int hh = warp + k * (BT / 32);
            if (hh >= nh)
                break;
            float sacc = 0.f;
#pragma unroll 8
            for (int d = 0; d < HD; ++d)
                sacc = fmaf(q[hh][d], kk[lane][d], sacc);
            const float sv = lane < np ? sacc * rsqrtf((float)HD) : -INFINITY;
            const float mn = fmaxf(m[k], wmax(sv));
            const float w = sv == -INFINITY ? 0.f : __expf(sv - mn);
            const float sc = m[k] == -INFINITY ? 0.f : __expf(m[k] - mn);
            z[k] = z[k] * sc + wsum(w);
            m[k] = mn;
            e[hh][lane] = w;
            if (lane == 0)
                scale[hh] = sc;
        }
        __syncthreads();
        if (i < HD) {
#pragma unroll
            for (int hh = 0; hh < ATT_MAXH; ++hh)
                if (hh < nh)
                    acc[hh] *= scale[hh];
#pragma unroll
            for (int pp = 0; pp < ATT_CH; ++pp)
#pragma unroll
                for (int hh = 0; hh < ATT_MAXH; ++hh)
                    if (hh < nh)
                        acc[hh] = fmaf(e[hh][pp], vr[pp], acc[hh]);
        }
    }
#pragma unroll
    for (int hh = 0; hh < ATT_MAXH; ++hh) {
        if (hh >= nh)
            break;
        const size_t slot = ((size_t)t * nq + h0 + hh) * ATT_SPLITS + s;
        if (i < HD)
            acc_out[slot * HD + i] = acc[hh];
    }
#pragma unroll
    for (int k = 0; k < HPW; ++k) {
        const int hh = warp + k * (BT / 32);
        if (hh < nh && lane == 0)
            mz_out[((size_t)t * nq + h0 + hh) * ATT_SPLITS + s] = AttPart{m[k], z[k]};
    }
}

} // namespace

void attn_warps_single(const float* qg, const uint16_t* kc, const uint16_t* vc, const KvPages& pages,
                       const int* pos, int rows, float* scratch, void* stream, const int* cells,
                       const int* n_cells, int card) {
    auto* mz = reinterpret_cast<AttPart*>(scratch + (size_t) ATT_ROWS * NQH * ATT_SPLITS * HD);
    constexpr int threads = 384;
    k_attn_warps<threads><<<dim3(ATT_SPLITS, rows, NKVH), threads, 0, (cudaStream_t) stream>>>(
        qg, reinterpret_cast<const __half*>(kc), reinterpret_cast<const __half*>(vc), pages,
        scratch, mz, NQH, 0, NKVH, 0, pos, cells, n_cells, card, LaneRows{});
}
} // namespace fnx
