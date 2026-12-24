// src/kernels/cuda/qsa_pattn.cu - see include/strata/kernels/qsa_pattn.hpp.
//
// Every value below is computed by the operation the production path uses, on the same operands, in the same order:
//   - score of (cell, head): each lane l's partial k8[0] * q[8l] + ... + k8[7] * q[8l + 7] with k8[e] = (float) code * sc,
//     the 32 partials summed in warp_sum's pairs (reduce12's tree), times `scale`;
//   - chunk softmax: m = warp_max over fmaxf(s[lane], s[lane + 32]); e = __expf(s - m) (0 for a masked or absent cell);
//     l = warp_sum(e[lane] + e[lane + 32]);
//   - chunk value: acc[h] = fmaf(e[c][h], v, acc[h]) over the chunk's cells in ascending order, masked cells skipped,
//     v = (float) code * sc;
//   - merge (attn_merge_kernel): M = fmaxf over the chunks' m; for each chunk in order with m != -FLT_MAX:
//     w = __expf(m - M), L = fmaf(l, w, L), acc = fmaf(acc_c, w, acc); out = L > 0 ? acc / L : 0.
// qsa_pattn_parity compares the outputs with qsa_decode_attn_batch's byte for byte on synthetic selections.
// Only the default variant of the contributor's PR (#3943) is kept: ps_score_x_kernel + ps_value_d4_kernel.
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if (!defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)) || (defined(__HIPCC__) && !defined(STRATA_HIP_GFX906))
#define STRATA_PATTN_BUILT 1   // CUDA sm_6x or HIP wave32 RDNA2 (gfx103x, #10133)
#include <cuda_fp16.h>
#else
#define STRATA_PATTN_BUILT 0
#endif

namespace strata::kernels {

// STRATA_PATTN_SM60=1 (or STRATA_PATTN_GATED=1 on HIP RDNA2) turns it on (read once).
int pattn_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_PATTN_SM60");
        int x = v != nullptr && *v != '\0' ? std::atoi(v) : 0;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        if (x == 0) {
            const char* g = std::getenv("STRATA_PATTN_GATED");
            x = g != nullptr && *g != '\0' ? std::atoi(g) : 0;
        }
#endif
        if (x == 0) return 0;
#if STRATA_PATTN_BUILT
        std::fprintf(stderr, "strata pattn: pattn_mode=%d: the prompt path's QSA attention on the score / "
                             "value kernels (bit for bit qsa_decode_attn_batch; int8 K/V)\n", x);
        return 1;
#else
        std::fprintf(stderr, "strata pattn: STRATA_PATTN_SM60 is set, but this build has no pattn kernels; "
                             "the usual attention runs\n");
        return 0;
#endif
    }();
    return m;
}

#if STRATA_PATTN_BUILT
namespace {

constexpr int HD = 256;
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;
static_assert(HD == strata::core::kCompiledGeometry.head_dim &&
              G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv,
              "qsa_pattn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NSC = HD / KV_Q8_GROUP;   // scales per row (4)

__device__ __forceinline__ float warp_sum_x(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16); v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4); v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}
__device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16)); v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4)); v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// pool row of cell `c0 + t` of query selection `ids` (attn_chunk_kernel_pre75's srow), -1 masked / absent
__device__ __forceinline__ long long cell_row(const QsaAttnPools& p, const int32_t* __restrict__ ids, int c0, int t,
                                              int n_here, int n_kv_heads, int kvh, int page_size) {
    long long r = -1;
    if (t < n_here) {
        const int cell = __ldg(ids + c0 + t);
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    }
    return r;
}

// the chunk's K codes (16-byte loads) and scales (as float) into shared memory; masked / absent cells read row 0
__device__ __forceinline__ void stage_rows(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                           const long long* srow, int n_here, int t, int8_t (*sk)[HD],
                                           float (*sks)[NSC]) {
    uint4 kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = t + THREADS * j, c = idx >> 4, part = idx & 15;
        const long long row = srow[c];
        const long long rr = (c < n_here && row >= 0) ? row : 0;
        kv[j] = __ldg(reinterpret_cast<const uint4*>(codes + rr * HD) + part);
    }
    float sc;
    {
        const int c = t >> 2, g = t & 3;
        const long long row = srow[c];
        const long long rr = (c < n_here && row >= 0) ? row : 0;
        sc = __half2float(__ushort_as_half(__ldg(scales + rr * NSC + g)));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) reinterpret_cast<uint4*>(&sk[0][0])[t + THREADS * j] = kv[j];
    sks[t >> 2][t & 3] = sc;
}

constexpr int PS_BLK = G * CHUNK + 2 * CHUNK + 2 * G;   // floats per (query, KV head, chunk): e, rows (int64), m, l
constexpr int NCM = 33;   // chunks the value kernel keeps (cap <= 2112)

// ---------------------------------------------------------------------------------------------------------------------
// ps_score_x_kernel: the score phase two cells at a time with a select-free reduce-scatter.  reduce12's selects exist
// because the two lanes of an exchange send different slots; here every lane keeps the same slots and sends the same
// slots, and the lane-dependent part is moved into which query head each register slot holds (q is loaded once, so the
// permutation costs nothing per cell) and which of the two cells is "first":
// For G=12 (b_k is bit k of lane L):
//   slot i (0..11) of lane L holds head P_L(i) = 6 ((i / 6) ^ b3) + ((i % 6 + 3 b2) % 6)
//   first = cell B if b4 else cell A, second = the other one; part1[i] / part2[i] = lane partials of (first / second,
//   head P_L(i)) - the same expression as attn_chunk_kernel_pre75.
//   level 16: r[i]  = part1[i] + shfl(part2[i], 16)   (partner: b4 flipped, so its second is my first, same P)
//   level 8 : r6[i] = r[i] + shfl(r[i + 6], 8)         (P_{L^8}(i) = P_L(i + 6))
//   level 4 : r3[i] = r6[i] + shfl(r6[i + 3], 4)       (P_{L^4}(i) = P_L(i + 3), i < 3)
//   level 2 / 1: reduce24's (heads 6 b3 + 3 b2 + {0, 1, 2}; o0 head +2 b1, o1 head +1 where b1 = 0)
// At every level the value at lane L is its partial at L plus its partial at L ^ o, the same operands warp_sum adds,
// so every score is reduce12's bit for bit.  A pair with an absent / masked cell runs the same code on row 0's staged
// codes and that cell's outputs are not stored (it gets -FLT_MAX).
// For G=8, P_L(i) = i ^ ((L >> 1) & 7). Flipping lane bit 4 still swaps the two cells. At the next three
// offsets o = 8, 4, 2, slot i ^ (o / 2) in lane L ^ o holds the same head as slot i in lane L. Halve the slots each time.
// The last XOR 1 joins identical head indices; the even lane writes head P_L(0) for its half-warp's cell.
__device__ __forceinline__ int px_head(int i, int lane) {
    if constexpr (G == 8) return i ^ ((lane >> 1) & 7);
    const int b3 = (lane >> 3) & 1, b2 = (lane >> 2) & 1;
    return 6 * ((i / 6) ^ b3) + ((i % 6 + 3 * b2) % 6);
}
__device__ __forceinline__ void load_q_perm(const float* __restrict__ qh, int lane, float4 (&qa)[G], float4 (&qb)[G]) {
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const float4* p4 = reinterpret_cast<const float4*>(qh + (size_t) px_head(i, lane) * HD + lane * 8);
        qa[i] = __ldg(p4);
        qb[i] = __ldg(p4 + 1);
    }
}
__device__ __forceinline__ void dequant8(const int8_t* krow, float sc, int lane, float (&k8)[8]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(krow + lane * 8);
    const int8_t* cb = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int e = 0; e < 8; ++e) k8[e] = (float) cb[e] * sc;
}
__device__ __forceinline__ float dot8(const float (&k8)[8], const float4& qa, const float4& qb) {
    return k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w + k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z +
           k8[7] * qb.w;
}
template <int UNR = 1>
__device__ __forceinline__ void score_chunk_x(const float4 (&qa)[G], const float4 (&qb)[G], const int8_t (*sk)[HD],
                                              const float (*sks)[NSC], const long long* srow, float (*sp)[CHUNK],
                                              int n_here, float scale, int warp, int lane) {
    const bool h16 = (lane & 16) != 0, even = (lane & 1) == 0;
#pragma unroll UNR
    for (int i = 0; i < CHUNK / WARPS; i += 2) {
        const int ca = warp + WARPS * i, cb = warp + WARPS * (i + 1);
        const bool va = ca < n_here && srow[ca] >= 0, vb = cb < n_here && srow[cb] >= 0;
        if (!va && !vb) {
            if (lane < G) { sp[lane][ca] = -FLT_MAX; sp[lane][cb] = -FLT_MAX; }
            continue;
        }
        const int c1 = h16 ? cb : ca, c2 = h16 ? ca : cb;   // first / second (the staged rows of absent cells are row 0's)
        float r[G];
        {
            float k8[8];
            dequant8(sk[c2], sks[c2][lane >> 3], lane, k8);
            float p2[G];
#pragma unroll
            for (int s = 0; s < G; ++s) p2[s] = dot8(k8, qa[s], qb[s]);
            dequant8(sk[c1], sks[c1][lane >> 3], lane, k8);
#pragma unroll
            for (int s = 0; s < G; ++s) r[s] = dot8(k8, qa[s], qb[s]) + __shfl_xor_sync(0xffffffffu, p2[s], 16);
        }
        const bool vmine = h16 ? vb : va;
        if constexpr (G == 8) {
            float r4[4], r2[2];
#pragma unroll
            for (int s = 0; s < 4; ++s) r4[s] = r[s] + __shfl_xor_sync(0xffffffffu, r[s + 4], 8);
#pragma unroll
            for (int s = 0; s < 2; ++s) r2[s] = r4[s] + __shfl_xor_sync(0xffffffffu, r4[s + 2], 4);
            const float x = r2[0] + __shfl_xor_sync(0xffffffffu, r2[1], 2);
            const float score = x + __shfl_xor_sync(0xffffffffu, x, 1);
            if (even && vmine) sp[px_head(0, lane)][c1] = score * scale;
        } else if constexpr (G == 12) {
            const bool h2 = (lane & 2) != 0;
            const int hb = px_head(0, lane);
            const int h0 = hb + (h2 ? 2 : 0), h1 = hb + 1;
            float r6[6];
#pragma unroll
            for (int s = 0; s < 6; ++s) r6[s] = r[s] + __shfl_xor_sync(0xffffffffu, r[s + 6], 8);
            float r3[3];
#pragma unroll
            for (int s = 0; s < 3; ++s) r3[s] = r6[s] + __shfl_xor_sync(0xffffffffu, r6[s + 3], 4);
            const float x0 = (h2 ? r3[2] : r3[0]) + __shfl_xor_sync(0xffffffffu, h2 ? r3[0] : r3[2], 2);
            const float x1 = r3[1] + __shfl_xor_sync(0xffffffffu, r3[1], 2);
            const float o0 = x0 + __shfl_xor_sync(0xffffffffu, x0, 1);
            const float o1 = x1 + __shfl_xor_sync(0xffffffffu, x1, 1);
            if (even && vmine) {
                sp[h0][c1] = o0 * scale;
                if (!h2) sp[h1][c1] = o1 * scale;
            }
        }
        if (lane < G) {
            if (!va) sp[lane][ca] = -FLT_MAX;
            if (!vb) sp[lane][cb] = -FLT_MAX;
        }
    }
}

// ps_score_kernel with score_chunk_x (q loaded in the permuted slot order)
template <int UNR>
__global__ void __launch_bounds__(THREADS, 2) ps_score_x_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                const int32_t* __restrict__ ids,
                                                                const int32_t* __restrict__ step, int n_kv_heads,
                                                                int page_size, float scale, float* __restrict__ blocks,
                                                                int n_chunks, int cap) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    float* const blk = blocks + (((size_t) blockIdx.z * n_kv_heads + kvh) * n_chunks + chunk) * PS_BLK;
    __shared__ __align__(16) int8_t sk[CHUNK][HD];
    __shared__ __align__(16) float sks[CHUNK][NSC];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) {
        if (t < G) { blk[G * CHUNK + 2 * CHUNK + t] = -FLT_MAX; blk[G * CHUNK + 2 * CHUNK + G + t] = 0.0f; }
        return;
    }
    if (t < CHUNK) {
        const long long r = cell_row(p, ids, c0, t, n_here, n_kv_heads, kvh, page_size);
        srow[t] = r;
        reinterpret_cast<long long*>(blk + G * CHUNK)[t] = r;
    }
    float4 qa[G], qb[G];
    load_q_perm(q + (size_t) (kvh * G) * HD, lane, qa, qb);
    __syncthreads();
    stage_rows(p.k_q, p.k_scale, srow, n_here, t, sk, sks);
    __syncthreads();
    score_chunk_x<UNR>(qa, qb, sk, sks, srow, sp, n_here, scale, warp, lane);
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        blk[h * CHUNK + lane] = ea;
        blk[h * CHUNK + lane + 32] = eb;
        const float l = warp_sum_x(ea + eb);
        if (lane == 0) { blk[G * CHUNK + 2 * CHUNK + h] = m; blk[G * CHUNK + 2 * CHUNK + G + h] = l; }
    }
}

// ps_score_x_dp4a_kernel (sm_61 opt-in via STRATA_QSA_INT8_DP4A=1):
// Quantizes each lane's 8 contiguous Q elements per head to int8 + 1 float scale (per-8-elem granularity,
// 0 shuffles, cuts Q registers from 64 -> 24 for G=8), then dots directly against staged int8 K via __dp4a.
// Fits <= 80 regs, 0 spills, 3 CTAs/SM on GP102 (19.5 KB * 3 = 58.5 KB <= 96 KB smem/SM).
__device__ __forceinline__ int qsa_dp4a_s8(uint32_t a, uint32_t b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(int(a), int(b), c);
#else
    const int8_t a0 = int8_t(a & 0xFFu), a1 = int8_t((a >> 8) & 0xFFu),
                 a2 = int8_t((a >> 16) & 0xFFu), a3 = int8_t(a >> 24);
    const int8_t b0 = int8_t(b & 0xFFu), b1 = int8_t((b >> 8) & 0xFFu),
                 b2 = int8_t((b >> 16) & 0xFFu), b3 = int8_t(b >> 24);
    return c + int(a0) * int(b0) + int(a1) * int(b1) + int(a2) * int(b2) + int(a3) * int(b3);
#endif
}

__device__ __forceinline__ uint32_t qsa_quant4_s8(float4 v, float inv) {
    auto q1 = [inv](float x) -> uint32_t {
        int q = __float2int_rn(x * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        return uint32_t(uint8_t(int8_t(q)));
    };
    return q1(v.x) | (q1(v.y) << 8) | (q1(v.z) << 16) | (q1(v.w) << 24);
}

__device__ __forceinline__ void load_q_perm_dp4a(const float* __restrict__ qh, int lane,
                                                 uint2 (&q_i8)[G], float (&q_sc)[G]) {
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const float4* p4 = reinterpret_cast<const float4*>(qh + (size_t) px_head(i, lane) * HD + lane * 8);
        const float4 a = __ldg(p4);
        const float4 b = __ldg(p4 + 1);
        const float ama = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        const float amb = fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w)));
        const float am = fmaxf(ama, amb);
        const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        q_i8[i] = make_uint2(qsa_quant4_s8(a, inv), qsa_quant4_s8(b, inv));
        q_sc[i] = sc;
    }
}

__device__ __forceinline__ void score_chunk_x_dp4a(const uint2 (&q_i8)[G], const float (&q_sc)[G],
                                                   const int8_t (*sk)[HD], const float (*sks)[NSC],
                                                   const long long* srow, float (*sp)[CHUNK],
                                                   int n_here, float scale, int warp, int lane) {
    const bool h16 = (lane & 16) != 0, h2 = (lane & 2) != 0, even = (lane & 1) == 0;
    const int hb = 6 * ((lane >> 3) & 1) + 3 * ((lane >> 2) & 1);
    const int h0 = (G == 8) ? ((lane >> 1) & 7) : (hb + (h2 ? 2 : 0));
    const int h1 = hb + 1;
    const int g_idx = lane >> 3;
#pragma unroll 1
    for (int i = 0; i < CHUNK / WARPS; i += 2) {
        const int ca = warp + WARPS * i, cb = warp + WARPS * (i + 1);
        const bool va = ca < n_here && srow[ca] >= 0, vb = cb < n_here && srow[cb] >= 0;
        if (!va && !vb) {
            if (lane < G) { sp[lane][ca] = -FLT_MAX; sp[lane][cb] = -FLT_MAX; }
            continue;
        }
        const int c1 = h16 ? cb : ca, c2 = h16 ? ca : cb;
        float r[G];
        {
            const uint2 k2 = *reinterpret_cast<const uint2*>(sk[c2] + lane * 8);
            const float ks2 = sks[c2][g_idx];
            float p2[G];
#pragma unroll
            for (int s = 0; s < G; ++s) {
                const int d2 = qsa_dp4a_s8(k2.x, q_i8[s].x, qsa_dp4a_s8(k2.y, q_i8[s].y, 0));
                p2[s] = (ks2 * q_sc[s]) * float(d2);
            }
            const uint2 k1 = *reinterpret_cast<const uint2*>(sk[c1] + lane * 8);
            const float ks1 = sks[c1][g_idx];
#pragma unroll
            for (int s = 0; s < G; ++s) {
                const int d1 = qsa_dp4a_s8(k1.x, q_i8[s].x, qsa_dp4a_s8(k1.y, q_i8[s].y, 0));
                r[s] = fmaf(ks1 * q_sc[s], float(d1), __shfl_xor_sync(0xffffffffu, p2[s], 16));
            }
        }
        const bool vmine = h16 ? vb : va;
        if constexpr (G == 8) {
            float r4[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) r4[s] = r[s] + __shfl_xor_sync(0xffffffffu, r[s + 4], 8);
            float r2[2];
#pragma unroll
            for (int s = 0; s < 2; ++s) r2[s] = r4[s] + __shfl_xor_sync(0xffffffffu, r4[s + 2], 4);
            const float r1 = r2[0] + __shfl_xor_sync(0xffffffffu, r2[1], 2);
            const float o0 = r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
            if (even && vmine) sp[h0][c1] = o0 * scale;
        } else {
            float r6[6];
#pragma unroll
            for (int s = 0; s < 6; ++s) r6[s] = r[s] + __shfl_xor_sync(0xffffffffu, r[s + 6], 8);
            float r3[3];
#pragma unroll
            for (int s = 0; s < 3; ++s) r3[s] = r6[s] + __shfl_xor_sync(0xffffffffu, r6[s + 3], 4);
            const float x0 = (h2 ? r3[2] : r3[0]) + __shfl_xor_sync(0xffffffffu, h2 ? r3[0] : r3[2], 2);
            const float x1 = r3[1] + __shfl_xor_sync(0xffffffffu, r3[1], 2);
            const float o0 = x0 + __shfl_xor_sync(0xffffffffu, x0, 1);
            const float o1 = x1 + __shfl_xor_sync(0xffffffffu, x1, 1);
            if (even && vmine) {
                sp[h0][c1] = o0 * scale;
                if (!h2) sp[h1][c1] = o1 * scale;
            }
        }
        if (lane < G) {
            if (!va) sp[lane][ca] = -FLT_MAX;
            if (!vb) sp[lane][cb] = -FLT_MAX;
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
#define STRATA_QSA_DP4A_MIN_BLKS 3
#else
#define STRATA_QSA_DP4A_MIN_BLKS 2
#endif
__global__ void __launch_bounds__(THREADS, STRATA_QSA_DP4A_MIN_BLKS)
ps_score_x_dp4a_kernel(const float* __restrict__ q, QsaAttnPools p,
                       const int32_t* __restrict__ ids,
                       const int32_t* __restrict__ step, int n_kv_heads,
                       int page_size, float scale, float* __restrict__ blocks,
                       int n_chunks, int cap) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    float* const blk = blocks + (((size_t) blockIdx.z * n_kv_heads + kvh) * n_chunks + chunk) * PS_BLK;
    __shared__ __align__(16) int8_t sk[CHUNK][HD];
    __shared__ __align__(16) float sks[CHUNK][NSC];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) {
        if (t < G) { blk[G * CHUNK + 2 * CHUNK + t] = -FLT_MAX; blk[G * CHUNK + 2 * CHUNK + G + t] = 0.0f; }
        return;
    }
    if (t < CHUNK) {
        const long long r = cell_row(p, ids, c0, t, n_here, n_kv_heads, kvh, page_size);
        srow[t] = r;
        reinterpret_cast<long long*>(blk + G * CHUNK)[t] = r;
    }
    uint2 q_i8[G];
    float q_sc[G];
    load_q_perm_dp4a(q + (size_t) (kvh * G) * HD, lane, q_i8, q_sc);
    __syncthreads();
    stage_rows(p.k_q, p.k_scale, srow, n_here, t, sk, sks);
    __syncthreads();
    score_chunk_x_dp4a(q_i8, q_sc, sk, sks, srow, sp, n_here, scale, warp, lane);
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        blk[h * CHUNK + lane] = ea;
        blk[h * CHUNK + lane + 32] = eb;
        const float l = warp_sum_x(ea + eb);
        if (lane == 0) { blk[G * CHUNK + 2 * CHUNK + h] = m; blk[G * CHUNK + 2 * CHUNK + G + h] = l; }
    }
}
#undef STRATA_QSA_DP4A_MIN_BLKS

// ps_value_d4_kernel: the value kernel with four dims a thread (64 threads, one CTA per (KV head, query)): a cell's four
// codes are one 32-bit load (a warp reads 128 contiguous bytes), its weights G / 4 broadcast float4 reads.
// V loads run four cells ahead. Per (dim, head) the fold and the merge are ps_value_kernel's.
template <bool GATED = false, bool QF16 = false>
__global__ void __launch_bounds__(64) ps_value_d4_kernel(QsaAttnPools p, const int32_t* __restrict__ steps,
                                                         const float* __restrict__ blocks, int n_kv_heads, int n_chunks,
                                                         float* __restrict__ attn,
                                                         const float* __restrict__ q_full = nullptr,
                                                         uint16_t* __restrict__ attn_h = nullptr,
                                                         int64_t ld16 = 0) {
    constexpr int NT = 64;
    static_assert(G % 4 == 0 && (G * CHUNK) % NT == 0, "aligned float4 weight rows and whole transpose passes");
    static_assert(PS_BLK % 2 == 0 && (G * CHUNK) % 2 == 0, "aligned int64 row indices in every chunk");
    const int kvh = blockIdx.x, z = blockIdx.y;
    const int t = threadIdx.x;
    const float* const blk0 = blocks + ((size_t) z * n_kv_heads + kvh) * n_chunks * PS_BLK;
    __shared__ float sm_m[NCM][G], sm_w[NCM][G], sm_l[NCM][G];
    __shared__ float sL[G];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    const int width = __ldg(steps + (size_t) z * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    for (int i = t; i < n_act * G; i += NT) {
        const int c = i / G, h = i % G;
        sm_m[c][h] = __ldg(blk0 + (size_t) c * PS_BLK + G * CHUNK + 2 * CHUNK + h);
        sm_l[c][h] = __ldg(blk0 + (size_t) c * PS_BLK + G * CHUNK + 2 * CHUNK + G + h);
    }
    __syncthreads();
    if (t < G) {
        float M = -FLT_MAX;
        for (int c = 0; c < n_act; ++c) M = fmaxf(M, sm_m[c][t]);
        float L = 0.0f;
        for (int c = 0; c < n_act; ++c) {
            const float m = sm_m[c][t];
            const float w = __expf(m - M);
            sm_w[c][t] = w;
            const float L_next = fmaf(sm_l[c][t], w, L);
            L = (m == -FLT_MAX) ? L : L_next;
        }
        sL[t] = L;
    }
    const int d0 = 4 * t, g = d0 / KV_Q8_GROUP;
    float acc[4][G];
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d][h] = 0.0f;
    for (int c = 0; c < n_act; ++c) {
        const float* blk = blk0 + (size_t) c * PS_BLK;
        const int n_here = min(CHUNK, width - c * CHUNK);
        __syncthreads();
        const long long row = __ldg(reinterpret_cast<const long long*>(blk + G * CHUNK) + t);
        srow[t] = row;
#pragma unroll
        for (int j = 0; j < G * CHUNK / NT; ++j) {
            const int idx = t + NT * j, h = idx / CHUNK, cell = idx % CHUNK;
            spt[cell][h] = __ldg(blk + idx);
        }
        const bool masked = __syncthreads_or(t < n_here && row < 0);
        float a[4][G];
#pragma unroll
        for (int h = 0; h < G; ++h)
#pragma unroll
            for (int d = 0; d < 4; ++d) a[d][h] = 0.0f;
        const auto fold4 = [&](int cl, uint32_t codes, float sc) {
            const float v0 = (float) (int8_t) (codes & 0xFF) * sc, v1 = (float) (int8_t) ((codes >> 8) & 0xFF) * sc;
            const float v2 = (float) (int8_t) ((codes >> 16) & 0xFF) * sc, v3 = (float) (int8_t) (codes >> 24) * sc;
            const float v[4] = {v0, v1, v2, v3};
            const float4* w4 = reinterpret_cast<const float4*>(spt[cl]);
#pragma unroll
            for (int h = 0; h < G; h += 4) {
                const float4 w = w4[h / 4];
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    a[d][h]     = fmaf(w.x, v[d], a[d][h]);
                    a[d][h + 1] = fmaf(w.y, v[d], a[d][h + 1]);
                    a[d][h + 2] = fmaf(w.z, v[d], a[d][h + 2]);
                    a[d][h + 3] = fmaf(w.w, v[d], a[d][h + 3]);
                }
            }
        };
        const auto vld = [&](int cl, uint32_t& codes, float& sc) {
            const long long r = srow[cl];
            const long long rr = r >= 0 ? r : 0;
            codes = __ldg(reinterpret_cast<const uint32_t*>(p.v_q + rr * HD + d0));
            sc = __half2float(__ushort_as_half(__ldg(p.v_scale + rr * NSC + g)));
        };
        if (!masked) {
            int cl = 0;
            for (; cl + 4 <= n_here; cl += 4) {
                uint32_t k0, k1, k2, k3;
                float s0, s1, s2, s3;
                vld(cl, k0, s0); vld(cl + 1, k1, s1); vld(cl + 2, k2, s2); vld(cl + 3, k3, s3);
                fold4(cl, k0, s0);
                fold4(cl + 1, k1, s1);
                fold4(cl + 2, k2, s2);
                fold4(cl + 3, k3, s3);
            }
            for (; cl < n_here; ++cl) {
                uint32_t k0;
                float s0;
                vld(cl, k0, s0);
                fold4(cl, k0, s0);
            }
        } else {
            for (int cl = 0; cl < n_here; ++cl) {
                if (srow[cl] < 0) continue;
                uint32_t k0;
                float s0;
                vld(cl, k0, s0);
                fold4(cl, k0, s0);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const bool live = !(sm_m[c][h] == -FLT_MAX);
            const float w = sm_w[c][h];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const float acc_next = fmaf(a[d][h], w, acc[d][h]);
                acc[d][h] = live ? acc_next : acc[d][h];
            }
        }
    }
    __syncthreads();
    if constexpr (GATED) {
        const int64_t width = (int64_t) n_kv_heads * G * HD;
        const int64_t out_stride = ld16 > 0 ? ld16 : width;
        uint16_t* out16 = attn_h + (size_t) z * out_stride + (size_t) (kvh * G) * HD;
        const uint16_t* qf16 = QF16 ? reinterpret_cast<const uint16_t*>(q_full) : nullptr;
        auto to_h = [](float v) -> uint16_t { return __half_as_ushort(__float2half_rn(v)); };
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float L = sL[h];
            const int64_t gh = (int64_t) kvh * G + h;
            float g0, g1, g2, g3;
            if constexpr (QF16) {
                const uint2 raw = *reinterpret_cast<const uint2*>(qf16 + (size_t) z * (4 * width) + (size_t) gh * (2 * HD) + HD + d0);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                g0 = f0.x; g1 = f0.y; g2 = f1.x; g3 = f1.y;
            } else {
                const float4 gv = *reinterpret_cast<const float4*>(q_full + (size_t) z * (2 * width) + (size_t) gh * (2 * HD) + HD + d0);
                g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
            }
            const float a0 = L > 0.0f ? acc[0][h] / L : 0.0f;
            const float a1 = L > 0.0f ? acc[1][h] / L : 0.0f;
            const float a2 = L > 0.0f ? acc[2][h] / L : 0.0f;
            const float a3 = L > 0.0f ? acc[3][h] / L : 0.0f;
            const uint16_t o0 = to_h(a0 * (1.0f / (1.0f + expf(-g0))));
            const uint16_t o1 = to_h(a1 * (1.0f / (1.0f + expf(-g1))));
            const uint16_t o2 = to_h(a2 * (1.0f / (1.0f + expf(-g2))));
            const uint16_t o3 = to_h(a3 * (1.0f / (1.0f + expf(-g3))));
            *reinterpret_cast<uint2*>(out16 + (size_t) h * HD + d0) =
                make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
        }
    } else {
        float* out = attn + ((size_t) z * n_kv_heads + kvh) * G * HD;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float L = sL[h];
            *reinterpret_cast<float4*>(out + (size_t) h * HD + d0) =
                make_float4(L > 0.0f ? acc[0][h] / L : 0.0f, L > 0.0f ? acc[1][h] / L : 0.0f,
                            L > 0.0f ? acc[2][h] / L : 0.0f, L > 0.0f ? acc[3][h] / L : 0.0f);
        }
    }
}

bool sm6x_device() {
    static int eligible[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (eligible[dev] == 0) {
#if defined(__HIPCC__)
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        const bool is_rdna2 = prop.warpSize == 32 &&
                              (std::strncmp(prop.gcnArchName, "gfx1030", 7) == 0 ||
                               std::strncmp(prop.gcnArchName, "gfx1031", 7) == 0 ||
                               std::strncmp(prop.gcnArchName, "gfx1032", 7) == 0);
        eligible[dev] = is_rdna2 ? 1 : -1;
#else
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        eligible[dev] = (major == 6) ? 1 : -1;
#endif
    }
    return eligible[dev] == 1;
}

bool sm61_device() {
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = maj * 10 + mnr;
    }
    return cc[dev] == 61;
}

bool qsa_int8_dp4a_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QSA_INT8_DP4A");
        const bool yes = v != nullptr && v[0] == '1' && v[1] == '\0';
        if (yes && sm61_device()) {
            std::fprintf(stderr, "strata pattn: sm_61 3-CTA INT8 DP4A score kernel active (STRATA_QSA_INT8_DP4A=1)\n");
        }
        return yes;
    }();
    return on && sm61_device();
}

}  // namespace

bool qsa_pattn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                     const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                     void* stream) {
    return sm6x_device() && qsa_pattn_batch_any_arch(q, pools, ids, steps, cap, s, scratch, scratch_floats, attn, n_q, stream);
}

bool qsa_pattn_batch_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats,
                           const float* q_full, bool qf_f16, uint16_t* attn_h, int64_t ld16, int64_t n_q,
                           void* stream) {
    if (!sm6x_device()) return false;
    if (n_q <= 0) return true;
    if constexpr (G != 8 && G != 12) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !q_full || !attn_h || !pools.page_table || qsa_pools_fp8(pools) || pools.k_q == nullptr ||
        pools.v_q == nullptr || pools.k_q4 != nullptr || pools.v_q4 != nullptr || !pools.k_scale || !pools.v_scale)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const float scale = 1.0f / sqrtf((float) HD);
    if (n_chunks > NCM) return false;
    const uint64_t per_q = (uint64_t) s.n_head_kv * (uint64_t) n_chunks * PS_BLK;
    const int64_t max_batch = (int64_t) (scratch_floats / per_q);
    if (max_batch < 1) return false;
    const int64_t n_batches = (n_q + max_batch - 1) / max_batch;
    const int64_t batch = (n_q + n_batches - 1) / n_batches;
    const int64_t width = (int64_t) s.n_head * HD;
    const int64_t out_stride = ld16 > 0 ? ld16 : width;
    for (int64_t t0 = 0; t0 < n_q; t0 += batch) {
        const int64_t nb = n_q - t0 < batch ? n_q - t0 : batch;
        const dim3 g1((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) nb);
        const dim3 g2((unsigned) s.n_head_kv, (unsigned) nb);
        const float* qb = q + (size_t) t0 * width;
        const int32_t* ib = ids + (size_t) t0 * cap;
        const int32_t* sb = steps + (size_t) t0 * kStepCount;
        const float* qfb = q_full + (size_t) t0 * (2 * width);
        uint16_t* ohb = attn_h + (size_t) t0 * out_stride;
        ps_score_x_kernel<1><<<g1, THREADS, 0, st>>>(qb, pools, ib, sb, (int) s.n_head_kv, (int) s.page_size, scale,
                                                     scratch, n_chunks, (int) cap);
        if (qf_f16)
            ps_value_d4_kernel<true, true><<<g2, 64, 0, st>>>(pools, sb, scratch, (int) s.n_head_kv, n_chunks,
                                                              nullptr, qfb, ohb, out_stride);
        else
            ps_value_d4_kernel<true, false><<<g2, 64, 0, st>>>(pools, sb, scratch, (int) s.n_head_kv, n_chunks,
                                                               nullptr, qfb, ohb, out_stride);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "strata pattn (gated): launch failed (%s); the usual attention runs instead\n",
                         cudaGetErrorString(e));
        }
        return false;
    }
    return true;
}

bool qsa_pattn_batch_any_arch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                              int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn,
                              int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if constexpr (G != 8 && G != 12) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || qsa_pools_fp8(pools) || pools.k_q == nullptr || pools.v_q == nullptr || pools.k_q4 != nullptr ||
        pools.v_q4 != nullptr || !pools.k_scale || !pools.v_scale)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const float scale = 1.0f / sqrtf((float) HD);
    if (n_chunks > NCM) return false;   // a longer selection keeps the usual path
    // the scratch holds the blocks of one batch of queries (probabilities, rows, m and l of every chunk), evenly split
    const uint64_t per_q = (uint64_t) s.n_head_kv * (uint64_t) n_chunks * PS_BLK;
    const int64_t max_batch = (int64_t) (scratch_floats / per_q);
    if (max_batch < 1) return false;
    const int64_t n_batches = (n_q + max_batch - 1) / max_batch;
    const int64_t batch = (n_q + n_batches - 1) / n_batches;
    for (int64_t t0 = 0; t0 < n_q; t0 += batch) {
        const int64_t nb = n_q - t0 < batch ? n_q - t0 : batch;
        const dim3 g1((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) nb);
        const dim3 g2((unsigned) s.n_head_kv, (unsigned) nb);
        const float* qb = q + (size_t) t0 * s.n_head * HD;
        const int32_t* ib = ids + (size_t) t0 * cap;
        const int32_t* sb = steps + (size_t) t0 * kStepCount;
        if (qsa_int8_dp4a_on()) {
            ps_score_x_dp4a_kernel<<<g1, THREADS, 0, st>>>(qb, pools, ib, sb, (int) s.n_head_kv, (int) s.page_size, scale,
                                                           scratch, n_chunks, (int) cap);
        } else {
            ps_score_x_kernel<1><<<g1, THREADS, 0, st>>>(qb, pools, ib, sb, (int) s.n_head_kv, (int) s.page_size, scale,
                                                         scratch, n_chunks, (int) cap);
        }
        ps_value_d4_kernel<<<g2, 64, 0, st>>>(pools, sb, scratch, (int) s.n_head_kv, n_chunks,
                                              attn + (size_t) t0 * s.n_head * HD);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        // a launch that did not start: say so once, and let the caller run the usual attention over the whole chunk
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "strata pattn: launch failed (%s); the usual attention runs instead\n", cudaGetErrorString(e));
        }
        return false;
    }
    return true;
}

#else  // not built
bool qsa_pattn_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                     float*, uint64_t, float*, int64_t, void*) { return false; }
bool qsa_pattn_batch_gated(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                           float*, uint64_t, const float*, bool, uint16_t*, int64_t, int64_t, void*) { return false; }
bool qsa_pattn_batch_any_arch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                              float*, uint64_t, float*, int64_t, void*) { return false; }
#endif

}  // namespace strata::kernels
