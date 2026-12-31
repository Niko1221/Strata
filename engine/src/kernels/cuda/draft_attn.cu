// src/kernels/cuda/draft_attn.cu - see include/strata/kernels/draft_fuse.hpp.
//
// SPDX-License-Identifier: MIT
//
// STRATA_DRAFT_FUSE=1: the two kernels of the draft step whose originals are compiled WITHOUT fast math (qsa_decode_attn.cu, verify_kernels.cu,
// sampler.cu); this file must not get --use_fast_math either, or their bits change.
#include "strata/kernels/draft_fuse.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int HD = 256, NH = 16, NKV = 2, G = NH / NKV, CHUNK = 64;
constexpr uint32_t ALL = 0xffffffffu;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("draft fuse: ") + what + ": " + cudaGetErrorString(e));
}
// The programmatic trigger: early = behind the wait and a fence, before anything is read; late = behind the kernel's own output and a fence.  Never before the wait.
__device__ __forceinline__ void df_wait(int early) {
    pdl_wait();
    if (early) { __threadfence(); pdl_trigger(); }
}
__device__ __forceinline__ void df_done(int early) {
    if (!early) { __threadfence(); pdl_trigger(); }
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(ALL, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(ALL, v, o));
    return v;
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
#endif
}
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {   // two int8 -> two FP16, exact: 1024 + (c + 128) - 1152
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.0f), __float2half(1152.0f)));
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

// qsa_decode_attn.cu's attn_chunk_i8_fp16tc_kernel for one query.  There every chunk of 64 cells the capacity can hold has a block (1024 for 32,768 cells,
// most of them only to write "empty").  Here item i = 2 * chunk + K/V head, block b takes the items b, b + grid, ..: the grid is even, so a block stays with
// one K/V head and stages the queries once.
__global__ void __launch_bounds__(128, 8)   // (8: at most 64 registers a thread)
df_attn_kernel(const float* q_, QsaAttnPools p, const int32_t* ids_, const int32_t* step_, int page_size, float scale, float* part_acc_, float* part_m_,
               float* part_l_, int n_chunks, int early) {
    df_wait(early);
    const int n_ids = step_[kStepWidth];
    const int kvh = (int) blockIdx.x & 1, t = (int) threadIdx.x;
    int item = (int) blockIdx.x;
    if ((item >> 1) * CHUNK >= n_ids) return;
    const int warp = t >> 5, lane = t & 31, gid = lane >> 2, tig = lane & 3;

    __shared__ __align__(16) __half s_qh[G][HD + 8];
    __shared__ __align__(16) __half s_ql[G][HD + 8];
    __shared__ float s_sp[G][CHUNK + 1];
    __shared__ __align__(16) int8_t s_c[CHUNK][HD + 16];   // the chunk's K codes, later its V codes
    __shared__ float s_cs[CHUNK][4];                       // and their scales
    __shared__ long long s_row[CHUNK];
    __shared__ float s_qmax[4];

    const float* qm = q_ + (size_t) (kvh * G) * HD;
    float qm_val = 0.0f;
    for (int i = t; i < G * HD; i += 128) qm_val = fmaxf(qm_val, fabsf(qm[i]));
    qm_val = wmax(qm_val);
    if (lane == 0) s_qmax[warp] = qm_val;
    __syncthreads();
    const float qmax = fmaxf(fmaxf(s_qmax[0], s_qmax[1]), fmaxf(s_qmax[2], s_qmax[3]));
    int qe = 0;
    if (qmax > 0.0f) frexpf(qmax, &qe);
    const float qup = qmax > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
    const float qdown = qmax > 0.0f ? ldexpf(scale, qe - 14) : 0.0f;
    for (int i = t; i < G * HD; i += 128) {
        const int h = i / HD, d = i % HD;
        const float x = qm[i] * qup;
        const __half hi = __float2half_rn(x);
        s_qh[h][d] = hi;
        s_ql[h][d] = __float2half_rn(x - __half2float(hi));
    }

    for (; (item >> 1) * CHUNK < n_ids && (item >> 1) < n_chunks; item += (int) gridDim.x) {
        const int chunk = item >> 1, slot = kvh * n_chunks + chunk, c0 = chunk * CHUNK, n_here = min(CHUNK, n_ids - c0);
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int32_t cell = ids_[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * NKV + kvh) * page_size + (cell % page_size);
            }
            s_row[t] = r;
        }
        __syncthreads();
        uint4 in[8];
        float in_s[2];
        // the 64 cells' codes, eight loads a thread in flight at once (the engine's kernel loads them step by step and waits for memory in every step)
        auto fetch = [&](const int8_t* codes, const uint16_t* scales) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int i = t + j * 128;
                const long long r = s_row[i >> 4];
                in[j] = r >= 0 ? reinterpret_cast<const uint4*>(codes + r * HD)[i & 15] : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int i = t + j * 128;
                const long long r = s_row[i >> 2];
                in_s[j] = r >= 0 ? __half2float(__ushort_as_half(scales[r * 4 + (i & 3)])) : 0.0f;
            }
        };
        auto put = [&] {
#pragma unroll
            for (int j = 0; j < 8; ++j) { const int i = t + j * 128; *reinterpret_cast<uint4*>(&s_c[i >> 4][(i & 15) * 16]) = in[j]; }
#pragma unroll
            for (int j = 0; j < 2; ++j) { const int i = t + j * 128; s_cs[i >> 2][i & 3] = in_s[j]; }
        };
        fetch(p.k_q, p.k_scale);
        put();
        __syncthreads();

        // scores: a warp takes 16 cells against the 8 query heads
        const int c_base = warp * 16;
        const long long r0 = s_row[c_base + gid], r1 = s_row[c_base + gid + 8];
        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int d_sg = sg * 64;
            const float sc0 = s_cs[c_base + gid][sg], sc1 = s_cs[c_base + gid + 8][sg];
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int d0 = d_sg + ks * 16;
                const uint16_t* k0 = reinterpret_cast<const uint16_t*>(&s_c[c_base + gid][d0 + 2 * tig]);
                const uint16_t* k1 = reinterpret_cast<const uint16_t*>(&s_c[c_base + gid + 8][d0 + 2 * tig]);
                uint32_t ka[4];
                ka[0] = r0 >= 0 ? i8x2_to_h2((uint32_t) k0[0]) : 0u;
                ka[1] = r1 >= 0 ? i8x2_to_h2((uint32_t) k1[0]) : 0u;
                ka[2] = r0 >= 0 ? i8x2_to_h2((uint32_t) k0[4]) : 0u;
                ka[3] = r1 >= 0 ? i8x2_to_h2((uint32_t) k1[4]) : 0u;
                uint32_t bh[2], bl[2];
                bh[0] = *reinterpret_cast<const uint32_t*>(&s_qh[gid][d0 + 2 * tig]);
                bh[1] = *reinterpret_cast<const uint32_t*>(&s_qh[gid][d0 + 8 + 2 * tig]);
                bl[0] = *reinterpret_cast<const uint32_t*>(&s_ql[gid][d0 + 2 * tig]);
                bl[1] = *reinterpret_cast<const uint32_t*>(&s_ql[gid][d0 + 8 + 2 * tig]);
                mma_f16(acc, ka, bh);
                mma_f16(acc, ka, bl);
            }
            tot[0] = fmaf(acc[0], sc0, tot[0]);
            tot[1] = fmaf(acc[1], sc0, tot[1]);
            tot[2] = fmaf(acc[2], sc1, tot[2]);
            tot[3] = fmaf(acc[3], sc1, tot[3]);
        }
        const int h0 = 2 * tig;
        s_sp[h0][c_base + gid] = (r0 >= 0) ? (tot[0] * qdown) : -FLT_MAX;
        s_sp[h0 + 1][c_base + gid] = (r0 >= 0) ? (tot[1] * qdown) : -FLT_MAX;
        s_sp[h0][c_base + gid + 8] = (r1 >= 0) ? (tot[2] * qdown) : -FLT_MAX;
        s_sp[h0 + 1][c_base + gid + 8] = (r1 >= 0) ? (tot[3] * qdown) : -FLT_MAX;
        __syncthreads();

        fetch(p.v_q, p.v_scale);   // on their way during the softmax
        // the chunk's softmax, two heads a warp
        for (int h = warp; h < G; h += 4) {
            const float a = s_sp[h][lane], b = s_sp[h][lane + 32];
            const float mx = wmax(fmaxf(a, b));
            const bool va = (lane < n_here && s_row[lane] >= 0 && a > -FLT_MAX * 0.5f);
            const bool vb = (lane + 32 < n_here && s_row[lane + 32] >= 0 && b > -FLT_MAX * 0.5f);
            const float ea = va ? __expf(a - mx) : 0.0f, eb = vb ? __expf(b - mx) : 0.0f;
            s_sp[h][lane] = ea;
            s_sp[h][lane + 32] = eb;
            const float l = wsum(ea + eb);
            if (lane == 0) {
                part_m_[(size_t) slot * G + h] = (l > 0.0f) ? mx : -FLT_MAX;
                part_l_[(size_t) slot * G + h] = l;
            }
        }
        __syncthreads();

        put();
        __syncthreads();

        // the values: a warp owns 64 output dimensions
        float out_acc[8][2];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) { out_acc[nt][0] = 0.0f; out_acc[nt][1] = 0.0f; }
        for (int cc = 0; cc < n_here; cc += 16) {
            const int sg = warp;
            const float p0 = s_sp[gid][cc + 2 * tig] * s_cs[cc + 2 * tig][sg];
            const float p1 = s_sp[gid][cc + 2 * tig + 1] * s_cs[cc + 2 * tig + 1][sg];
            const float p2 = s_sp[gid][cc + 8 + 2 * tig] * s_cs[cc + 8 + 2 * tig][sg];
            const float p3 = s_sp[gid][cc + 8 + 2 * tig + 1] * s_cs[cc + 8 + 2 * tig + 1][sg];
            float pmx = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
            pmx = fmaxf(pmx, __shfl_xor_sync(ALL, pmx, 1));
            pmx = fmaxf(pmx, __shfl_xor_sync(ALL, pmx, 2));
            if (__any_sync(ALL, pmx > 0.0f)) {
                int pe = 0;
                if (pmx > 0.0f) frexpf(pmx, &pe);
                const float pup = pmx > 0.0f ? ldexpf(1.0f, 14 - pe) : 0.0f;
                const float pdown = pmx > 0.0f ? ldexpf(1.0f, pe - 14) : 0.0f;
                const float x0 = p0 * pup, x1 = p1 * pup, x2 = p2 * pup, x3 = p3 * pup;
                const __half h_0 = __float2half_rn(x0), h_1 = __float2half_rn(x1), h_2 = __float2half_rn(x2), h_3 = __float2half_rn(x3);
                uint32_t pa[4];
                __half2 hh0 = __halves2half2(h_0, h_1), hh1 = __halves2half2(h_2, h_3);
                pa[0] = *reinterpret_cast<uint32_t*>(&hh0);
                pa[1] = pack_h2(x0 - __half2float(h_0), x1 - __half2float(h_1));
                pa[2] = *reinterpret_cast<uint32_t*>(&hh1);
                pa[3] = pack_h2(x2 - __half2float(h_2), x3 - __half2float(h_3));
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col = sg * 64 + nt * 8 + gid;
                    const uint32_t v01 = ((uint32_t) (uint8_t) s_c[cc + 2 * tig][col]) | ((uint32_t) (uint8_t) s_c[cc + 2 * tig + 1][col] << 8);
                    const uint32_t v23 = ((uint32_t) (uint8_t) s_c[cc + 8 + 2 * tig][col]) | ((uint32_t) (uint8_t) s_c[cc + 8 + 2 * tig + 1][col] << 8);
                    const uint32_t bv[2] = {i8x2_to_h2(v01), i8x2_to_h2(v23)};
                    float vc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_f16(vc, pa, bv);
                    out_acc[nt][0] = fmaf(vc[0] + vc[2], pdown, out_acc[nt][0]);
                    out_acc[nt][1] = fmaf(vc[1] + vc[3], pdown, out_acc[nt][1]);
                }
            }
        }
        __syncthreads();   // the next chunk overwrites what this one reads
        float* dst = part_acc_ + ((size_t) slot * G + gid) * HD + warp * 64;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            dst[nt * 8 + 2 * tig] = out_acc[nt][0];
            dst[nt * 8 + 2 * tig + 1] = out_acc[nt][1];
        }
    }
    df_done(early);
}

// ---- the choice --------------------------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void merge_pick(float& av, int& ai, float& as, float ov, int oi, float os, int none) {
    if (oi >= none) return;
    if (ai >= none) { av = ov; ai = oi; as = os; return; }
    if (ov > av) {
        as = as * __expf(av - ov) + os;
        av = ov;
        ai = oi;
    } else if (ov == av) {
        if (oi < ai) ai = oi;
        as += os;
    } else {
        as += os * __expf(ov - av);
    }
}
__device__ __forceinline__ void scan_elem(float x, int i, int n_vocab, float& bv, int& bi, float& bs) {
    if (x > bv) {
        bs = (bi < n_vocab ? bs * __expf(bv - x) : 0.0f) + 1.0f;
        bv = x;
        bi = i;
    } else if (bi < n_vocab) {
        if (x == bv) {
            if (i < bi) bi = i;
            bs += 1.0f;
        } else {
            bs += __expf(x - bv);
        }
    }
}
constexpr int kPickCtas = 8, kPickThreads = 1024;
// mtp_greedy_select_prob_cond_cluster_kernel (sampler.cu; with handle 0 it is mtp_greedy_select_prob_cluster_kernel of verify_kernels.cu)
__global__ void __launch_bounds__(kPickThreads)
df_pick_kernel(const float* logits, int n_vocab, const int32_t* dvocab, int32_t* out_ids, float* out_probs, int32_t* tok_dst, int32_t* m_out, int j,
               float* m_prob, float* cum_dev, const float* m_gate, unsigned long long handle, int is_init) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ float sv[32], ss[32], cv[kPickCtas], cs[kPickCtas];
    __shared__ int si[32], ci[kPickCtas];
    unsigned rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    pdl_wait();
    const float ninf = __int_as_float(0xff800000);
    float bv = ninf, bs = 0.0f;
    int bi = n_vocab;
    constexpr int S = kPickCtas * kPickThreads;
    int v = (int) rank * kPickThreads + (int) threadIdx.x;
    for (; v + 3 * S < n_vocab; v += 4 * S) {
        const float x0 = logits[v], x1 = logits[v + S], x2 = logits[v + 2 * S], x3 = logits[v + 3 * S];
        float m4 = x0;
        int i4 = v;
        if (x1 > m4) { m4 = x1; i4 = v + S; }
        if (x2 > m4) { m4 = x2; i4 = v + 2 * S; }
        if (x3 > m4) { m4 = x3; i4 = v + 3 * S; }
        if (m4 > ninf) {
            const float s4 = __expf(x0 - m4) + __expf(x1 - m4) + __expf(x2 - m4) + __expf(x3 - m4);
            merge_pick(bv, bi, bs, m4, i4, s4, n_vocab);
        } else {
            scan_elem(x0, v, n_vocab, bv, bi, bs);
            scan_elem(x1, v + S, n_vocab, bv, bi, bs);
            scan_elem(x2, v + 2 * S, n_vocab, bv, bi, bs);
            scan_elem(x3, v + 3 * S, n_vocab, bv, bi, bs);
        }
    }
    for (; v < n_vocab; v += S) scan_elem(logits[v], v, n_vocab, bv, bi, bs);
    auto fold = [&](int from) {
        for (int off = from; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(ALL, bv, off);
            const int oi = __shfl_down_sync(ALL, bi, off);
            const float os = __shfl_down_sync(ALL, bs, off);
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
    };
    fold(16);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; ss[warp] = bs; }
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane]; bi = si[lane]; bs = ss[lane];
        fold(16);
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (threadIdx.x == 0) {
        uint64_t a;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cv[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bv;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &ci[rank]), "r"(0u));
        *reinterpret_cast<int*>(a) = bi;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cs[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bs;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (rank != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (warp != 0) return;
    bv = lane < kPickCtas ? cv[lane] : ninf;
    bi = lane < kPickCtas ? ci[lane] : n_vocab;
    bs = lane < kPickCtas ? cs[lane] : 0.0f;
    fold(4);
    if (lane != 0) return;
    const int raw = bi < n_vocab ? bi : 0;
    const float prob = (bi < n_vocab && bs > 0.0f) ? (1.0f / bs) : 0.0f;
    const int32_t tok = dvocab != nullptr ? dvocab[raw] : raw;
    out_ids[0] = tok;
    out_probs[0] = prob;
    *tok_dst = tok;
    ((volatile float*) m_prob)[j] = prob;
    if (handle != 0ull && cum_dev != nullptr) {   // the rule of mtp_cond_eval_and_set
        float min_p, tau;
        if (is_init && m_gate != nullptr) {
            min_p = ((const volatile float*) m_gate)[0];
            tau = ((const volatile float*) m_gate)[1];
            cum_dev[1] = min_p;
            cum_dev[2] = tau;
        } else {
            min_p = cum_dev[1];
            tau = cum_dev[2];
        }
        const float cum = is_init ? prob : (cum_dev[0] * prob);
        cum_dev[0] = cum;
        const bool go = (tau > 0.0f) ? (cum >= tau) : (min_p <= 0.0f || prob >= min_p);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(handle), go ? 1u : 0u);
#endif
        if (!go) ((volatile int32_t*) m_out)[j + 1] = -2;
    }
    __threadfence_system();
    ((volatile int32_t*) m_out)[j] = tok;
#else
    (void) logits; (void) n_vocab; (void) dvocab; (void) out_ids; (void) out_probs; (void) tok_dst; (void) m_out; (void) j; (void) m_prob;
    (void) cum_dev; (void) m_gate; (void) handle; (void) is_init;
#endif
}

}  // namespace

void draft_attn_chunks(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step, int64_t cap, int page_size, float* scratch,
                       int blocks, void* stream) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* m = scratch + (size_t) n_chunks * NH * HD;
    const int grid = std::max(2, std::min(blocks, 2 * n_chunks) & ~1);
    launch_pdl(df_attn_kernel, dim3((unsigned) grid), dim3(128), 0, (cudaStream_t) stream, q, pools, ids, step, page_size, 1.0f / sqrtf((float) HD), scratch, m,
               m + (size_t) n_chunks * NH, n_chunks, draft_trigger_early());
    check("attention");
}

void draft_pick(const float* logits, int n_vocab, const int32_t* dvocab, int32_t* out_ids, float* out_probs, int32_t* tok_dst, int32_t* m_out, int j,
                float* m_prob, const MtpCondTail* cond, void* stream) {
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12030
    const auto s = (cudaStream_t) stream;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kPickCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.numAttrs = 1;
    if (pdl_scope() && pdl_launch_ok((const void*) df_pick_kernel, s)) {
        at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.numAttrs = 2;
    }
    cfg.gridDim = dim3(kPickCtas);
    cfg.blockDim = dim3(kPickThreads);
    cfg.stream = s;
    cfg.attrs = at;
    const bool c = cond != nullptr && cond->handle != 0ull;
    (void) cudaLaunchKernelEx(&cfg, df_pick_kernel, logits, n_vocab, dvocab, out_ids, out_probs, tok_dst, m_out, j, m_prob, c ? cond->cum_dev : (float*) nullptr,
                              c ? cond->m_gate : (const float*) nullptr, c ? cond->handle : 0ull, c ? cond->is_init : 0);
#else
    (void) logits; (void) n_vocab; (void) dvocab; (void) out_ids; (void) out_probs; (void) tok_dst; (void) m_out; (void) j; (void) m_prob; (void) cond; (void) stream;
#endif
    check("pick");
}

}  // namespace strata::kernels
