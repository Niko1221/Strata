// src/kernels/cuda/qsa_attn.cu - see include/strata/kernels/qsa_attn.hpp: the attention over the chosen cells, the switch and the guard.
//
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Must be compiled WITHOUT fast math, like qsa_decode_attn.cu, whose attn_chunk_i8_fp16tc_kernel this repeats operation by operation: per chunk of 64
// cells the scores of 8 query heads (FP16 tensor cores on the exact int8 values, the query split into a high and a low half), the chunk's softmax, and
// the values in four portions of 16 cells.  Those chunk results decide the bits, so they stay as they are.
//
// What changes is the waiting.  There one chunk needs nine loads one behind the other (the list's length, the query, the cells, their pages, the keys, and
// four times 16 cells of values), and with the K/V in the card's memory each of them costs one to two microseconds.  Here
//   - length, query and cells are fetched together, then the pages, then keys and values of all 64 cells at once: three waits;
//   - a block stays with one token and one K/V head, stages the query once and goes on to its next chunk, whose keys are fetched while the values of this
//     one are multiplied, and whose values while its own scores are computed: from the second chunk on hardly any wait;
//   - as many blocks as two per unit hold, instead of one for every chunk the capacity could have.
#include "strata/kernels/qsa_attn.hpp"

#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::kernels {

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    !defined(SYCL_LANGUAGE_VERSION)
namespace {

constexpr int HD = 256, NH = 16, NKV = 2, G = NH / NKV, CHUNK = 64, kMaxChunks = 128, kMaxT = 32;
constexpr int KS = HD + 16;   // a row of codes in shared memory: neighbouring rows start in other banks
constexpr int RC = 8;         // chunks whose rows are looked up at once
constexpr uint32_t ALL = 0xffffffffu;

struct ChunkArgs {
    const float* q;
    const int8_t *k_q, *v_q;
    const uint16_t *k_scale, *v_scale;
    const int32_t *table, *ids, *steps;
    float *acc, *m, *l;
    long long stride;
    float scale;
    int cap, n_chunks, page_shift, groups, early;   // groups = 2 T: (token, K/V head)
};

__device__ __forceinline__ void after_wait(int early) { if (early) { __threadfence(); pdl_trigger(); } }
__device__ __forceinline__ void at_end(int early) { if (!early) { __threadfence(); pdl_trigger(); } }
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define STRATA_QA_BODY 1
__device__ __forceinline__ uint32_t sm_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sm_addr(s)), "l"(g) : "memory"); }
__device__ __forceinline__ void cp8(void* s, const void* g) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(sm_addr(s)), "l"(g) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait_but_one() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#else
#define STRATA_QA_BODY 0
#endif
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

__global__ void __launch_bounds__(128, 8) qsa_chunks_kernel(const ChunkArgs a) {
#if STRATA_QA_BODY
    __shared__ __align__(16) __half s_qh[G][HD + 8], s_ql[G][HD + 8];
    __shared__ __align__(16) int8_t s_k[CHUNK][KS], s_v[CHUNK][KS];
    __shared__ __align__(8) uint16_t s_ks[CHUNK][4], s_vs[CHUNK][4];
    __shared__ float s_sp[G][CHUNK + 1];
    __shared__ int s_row[RC][CHUNK];   // row of a cell in the pools, -1: none
    __shared__ float s_qmax[4];
    const int t = (int) threadIdx.x, warp = t >> 5, lane = t & 31, gid = lane >> 2, tig = lane & 3;
    const int group = (int) blockIdx.x % a.groups, m = group >> 1, kvh = group & 1;
    const int j0 = (int) blockIdx.x / a.groups, step = (int) gridDim.x / a.groups;   // its chunks: j0, j0 + step, ..
    pdl_wait();
    after_wait(a.early);

    // the list's length, the queries and the first cells
    const float* const qm = a.q + ((size_t) m * NH + kvh * G) * HD;
    const int32_t* const ids = a.ids + (size_t) m * a.cap;
    float x[G * HD / 128];
#pragma unroll
    for (int i = 0; i < G * HD / 128; ++i) x[i] = qm[t + i * 128];
    auto cells = [&](int c, int (&cell)[4]) {   // of the block's chunks c .. c + RC - 1
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = t + i * 128, at = (j0 + (c + (e >> 6)) * step) * CHUNK + (e & 63);
            cell[i] = at < a.cap ? ids[at] : -1;
        }
    };
    auto rows = [&](int c, const int (&cell)[4], int n_ids) {
        int page[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = t + i * 128, at = (j0 + (c + (e >> 6)) * step) * CHUNK + (e & 63);
            page[i] = at < n_ids && at < a.cap ? a.table[cell[i] >> a.page_shift] : -1;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = t + i * 128;
            s_row[e >> 6][e & 63] = page[i] >= 0 ? ((page[i] * NKV + kvh) << a.page_shift) + (cell[i] & ((1 << a.page_shift) - 1)) : -1;
        }
    };
    int cell[4];
    cells(0, cell);
    const int n_ids = a.steps[(size_t) m * kStepCount + kStepWidth];
    if (j0 * CHUNK >= n_ids || j0 >= a.n_chunks) { at_end(a.early); return; }
    rows(0, cell, n_ids);
    float qm_val = 0.0f;
#pragma unroll
    for (int i = 0; i < G * HD / 128; ++i) qm_val = fmaxf(qm_val, fabsf(x[i]));
    qm_val = wmax(qm_val);
    if (lane == 0) s_qmax[warp] = qm_val;
    __syncthreads();

    // the codes of the block's chunk c; a cell without a row gets no codes and the scale 0
    auto fetch = [&](int c, const int8_t* codes, const uint16_t* scales, int8_t (*sc)[KS], uint16_t (*ss)[4]) {
        const int* const row = s_row[c % RC];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = t + i * 128, r = row[e >> 4];
            if (r >= 0) cp16(&sc[e >> 4][(e & 15) * 16], codes + (size_t) r * HD + (e & 15) * 16);
        }
        if (t < CHUNK) {
            const int r = row[t];
            if (r >= 0) cp8(ss[t], scales + (size_t) r * 4);
            else *reinterpret_cast<uint2*>(ss[t]) = make_uint2(0u, 0u);
        }
        cp_commit();
    };
    fetch(0, a.k_q, a.k_scale, s_k, s_ks);
    fetch(0, a.v_q, a.v_scale, s_v, s_vs);

    const float qmax = fmaxf(fmaxf(s_qmax[0], s_qmax[1]), fmaxf(s_qmax[2], s_qmax[3]));
    int qe = 0;
    if (qmax > 0.0f) frexpf(qmax, &qe);
    const float qup = qmax > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
    const float qdown = qmax > 0.0f ? ldexpf(a.scale, qe - 14) : 0.0f;
#pragma unroll
    for (int i = 0; i < G * HD / 128; ++i) {
        const int e = t + i * 128;
        const float v = x[i] * qup;
        const __half hi = __float2half_rn(v);
        s_qh[e >> 8][e & 255] = hi;
        s_ql[e >> 8][e & 255] = __float2half_rn(v - __half2float(hi));
    }

    for (int c = 0;; ++c) {
        const int chunk = j0 + c * step, n_here = min(CHUNK, n_ids - chunk * CHUNK), slot = kvh * a.n_chunks + chunk;
        cp_wait_but_one();   // this chunk's keys (its values may still be on their way)
        __syncthreads();

        // ---- scores: a warp takes 16 cells against the 8 query heads
        {
            const int c0 = warp * 16 + gid, c1 = c0 + 8;
            const bool in0 = s_row[c % RC][c0] >= 0, in1 = s_row[c % RC][c1] >= 0;
            float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int sg = 0; sg < 4; ++sg) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int d0 = sg * 64 + ks * 16 + 2 * tig;
                    uint32_t ka[4], bh[2], bl[2];
                    ka[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&s_k[c0][d0]));
                    ka[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&s_k[c1][d0]));
                    ka[2] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&s_k[c0][d0 + 8]));
                    ka[3] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&s_k[c1][d0 + 8]));
                    bh[0] = *reinterpret_cast<const uint32_t*>(&s_qh[gid][d0]);
                    bh[1] = *reinterpret_cast<const uint32_t*>(&s_qh[gid][d0 + 8]);
                    bl[0] = *reinterpret_cast<const uint32_t*>(&s_ql[gid][d0]);
                    bl[1] = *reinterpret_cast<const uint32_t*>(&s_ql[gid][d0 + 8]);
                    mma_f16(acc, ka, bh);
                    mma_f16(acc, ka, bl);
                }
                const float sc0 = __half2float(__ushort_as_half(s_ks[c0][sg])), sc1 = __half2float(__ushort_as_half(s_ks[c1][sg]));
                tot[0] = fmaf(acc[0], sc0, tot[0]);
                tot[1] = fmaf(acc[1], sc0, tot[1]);
                tot[2] = fmaf(acc[2], sc1, tot[2]);
                tot[3] = fmaf(acc[3], sc1, tot[3]);
            }
            const int h0 = 2 * tig;
            s_sp[h0][c0] = in0 ? tot[0] * qdown : -FLT_MAX;
            s_sp[h0 + 1][c0] = in0 ? tot[1] * qdown : -FLT_MAX;
            s_sp[h0][c1] = in1 ? tot[2] * qdown : -FLT_MAX;
            s_sp[h0 + 1][c1] = in1 ? tot[3] * qdown : -FLT_MAX;
        }
        __syncthreads();

        // ---- the chunk's softmax, two heads a warp
#pragma unroll
        for (int h = warp; h < G; h += 4) {
            const float p = s_sp[h][lane], q = s_sp[h][lane + 32];
            const float mx = wmax(fmaxf(p, q));
            const bool vp = lane < n_here && s_row[c % RC][lane] >= 0 && p > -FLT_MAX * 0.5f;
            const bool vq = lane + 32 < n_here && s_row[c % RC][lane + 32] >= 0 && q > -FLT_MAX * 0.5f;
            const float ep = vp ? __expf(p - mx) : 0.0f, eq = vq ? __expf(q - mx) : 0.0f;
            s_sp[h][lane] = ep;
            s_sp[h][lane + 32] = eq;
            const float l = wsum(ep + eq);
            if (lane == 0) {
                a.m[(size_t) m * a.stride + slot * G + h] = l > 0.0f ? mx : -FLT_MAX;
                a.l[(size_t) m * a.stride + slot * G + h] = l;
            }
        }
        __syncthreads();

        // the next chunk's keys take the place of this one's
        const bool more = (chunk + step) * CHUNK < n_ids && chunk + step < a.n_chunks;
        if (more) {
            if ((c + 1) % RC == 0) {
                cells(c + 1, cell);
                rows(c + 1, cell, n_ids);
                __syncthreads();
            }
            fetch(c + 1, a.k_q, a.k_scale, s_k, s_ks);
        } else {
            cp_commit();   // (the count of what is under way stays the same)
        }
        cp_wait_but_one();   // this chunk's values
        __syncthreads();

        // ---- the values: a warp owns 64 output dimensions
        float out[8][2];
#pragma unroll
        for (int n = 0; n < 8; ++n) out[n][0] = out[n][1] = 0.0f;
#pragma unroll 1
        for (int cc = 0; cc < n_here; cc += 16) {
            const int e0 = cc + 2 * tig, e1 = e0 + 8;
            const float p0 = s_sp[gid][e0] * __half2float(__ushort_as_half(s_vs[e0][warp]));
            const float p1 = s_sp[gid][e0 + 1] * __half2float(__ushort_as_half(s_vs[e0 + 1][warp]));
            const float p2 = s_sp[gid][e1] * __half2float(__ushort_as_half(s_vs[e1][warp]));
            const float p3 = s_sp[gid][e1 + 1] * __half2float(__ushort_as_half(s_vs[e1 + 1][warp]));
            float pmx = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
            pmx = fmaxf(pmx, __shfl_xor_sync(ALL, pmx, 1));
            pmx = fmaxf(pmx, __shfl_xor_sync(ALL, pmx, 2));
            if (__any_sync(ALL, pmx > 0.0f)) {
                int pe = 0;
                if (pmx > 0.0f) frexpf(pmx, &pe);
                const float pup = pmx > 0.0f ? ldexpf(1.0f, 14 - pe) : 0.0f, pdown = pmx > 0.0f ? ldexpf(1.0f, pe - 14) : 0.0f;
                const float x0 = p0 * pup, x1 = p1 * pup, x2 = p2 * pup, x3 = p3 * pup;
                const __half h_0 = __float2half_rn(x0), h_1 = __float2half_rn(x1), h_2 = __float2half_rn(x2), h_3 = __float2half_rn(x3);
                uint32_t pa[4];
                __half2 hh0 = __halves2half2(h_0, h_1), hh1 = __halves2half2(h_2, h_3);
                pa[0] = *reinterpret_cast<uint32_t*>(&hh0);
                pa[1] = pack_h2(x0 - __half2float(h_0), x1 - __half2float(h_1));
                pa[2] = *reinterpret_cast<uint32_t*>(&hh1);
                pa[3] = pack_h2(x2 - __half2float(h_2), x3 - __half2float(h_3));
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int col = warp * 64 + n * 8 + gid;
                    const uint32_t v01 = (uint32_t) (uint8_t) s_v[e0][col] | (uint32_t) (uint8_t) s_v[e0 + 1][col] << 8;
                    const uint32_t v23 = (uint32_t) (uint8_t) s_v[e1][col] | (uint32_t) (uint8_t) s_v[e1 + 1][col] << 8;
                    const uint32_t bv[2] = {i8x2_to_h2(v01), i8x2_to_h2(v23)};
                    float vc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma_f16(vc, pa, bv);
                    out[n][0] = fmaf(vc[0] + vc[2], pdown, out[n][0]);
                    out[n][1] = fmaf(vc[1] + vc[3], pdown, out[n][1]);
                }
            }
        }
        float* const dst = a.acc + (size_t) m * a.stride + ((size_t) slot * G + gid) * HD + warp * 64 + 2 * tig;
#pragma unroll
        for (int n = 0; n < 8; ++n) { dst[n * 8] = out[n][0]; dst[n * 8 + 1] = out[n][1]; }
        if (!more) break;
        __syncthreads();
        fetch(c + 1, a.v_q, a.v_scale, s_v, s_vs);
    }
    at_end(a.early);
#endif
}

// ================================================================== host side ==================================================================
int env_int(const char* k, int d) { const char* v = std::getenv(k); return v != nullptr && v[0] != '\0' ? std::atoi(v) : d; }
int g_on = -1, g_early = -1;
bool wanted() { static const bool e = env_int("STRATA_QSA_ATTN_FUSE", 0) != 0; return g_on >= 0 ? g_on != 0 : e; }
struct Device { bool tried = false, ok = false; int units = 0; };
Device g_dev[64];
std::mutex g_mu;
Device* this_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64) { (void) cudaGetLastError(); return nullptr; }
    return &g_dev[d];
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
bool shapes_ok(const QsaShapes& s, const RopeScaling& rope) {
    return s.n_head == NH && s.n_head_kv == NKV && s.head_dim == HD && s.n_rot == 64 && s.page_size > 0 && (s.page_size & (s.page_size - 1)) == 0 && qsa_heads_rope_ok(rope) &&
           native_norm_rope_usable(HD, 64);
}
bool aligned(const void* p, size_t n) { return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % n == 0; }

struct Rng {
    uint32_t s = 98765;
    uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    float unit() { return (float) (next() >> 8) * (1.0f / 16777216.0f); }
    float normal() { float t = 0; for (int i = 0; i < 6; ++i) t += unit(); return (t - 3.0f) * 1.41f; }
};
struct Buf {
    void* p = nullptr;
    explicit Buf(size_t n) { if (cudaMalloc(&p, n) != cudaSuccess) { p = nullptr; (void) cudaGetLastError(); } else (void) cudaMemset(p, 0, n); }
    ~Buf() { if (p != nullptr) cudaFree(p); }
    Buf(const Buf&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
};
template <class T> bool up(const Buf& b, const std::vector<T>& v) { return cudaMemcpy(b.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess; }
bool same(const Buf& a, const Buf& b, size_t bytes) {
    std::vector<uint8_t> x(bytes), y(bytes);
    return cudaMemcpy(x.data(), a.p, bytes, cudaMemcpyDeviceToHost) == cudaSuccess && cudaMemcpy(y.data(), b.p, bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
           std::memcmp(x.data(), y.data(), bytes) == 0;
}

// a small conversation: `cells` cells, windows of 1, 4, 12 and 32 tokens at its end, against the engine's kernels token by token
bool compare(const QsaShapes& s, const RopeScaling& rope, cudaStream_t st) {
    constexpr int cells = 2600, cap = 2112;
    const int pages = (int) ((cells + s.page_size - 1) / s.page_size), rows = (int) (pages * s.page_size) * NKV;
    const int n_chunks = cap / CHUNK;
    const size_t stride = (size_t) qsa_decode_attn_scratch_floats(cap, s);
    Rng r;
    auto floats = [&](size_t n, float f) { std::vector<float> v(n); for (float& x : v) x = r.normal() * f; return v; };
    std::vector<int8_t> kq((size_t) rows * HD), vq((size_t) rows * HD);
    for (int8_t& c : kq) c = (int8_t) ((int) (r.next() >> 9) % 255 - 127);
    for (int8_t& c : vq) c = (int8_t) ((int) (r.next() >> 9) % 255 - 127);
    std::vector<uint16_t> ks((size_t) rows * 4), vs((size_t) rows * 4);
    auto half = [](float f) { const __half h = __float2half(f); uint16_t u; std::memcpy(&u, &h, 2); return u; };
    for (uint16_t& u : ks) u = half(0.002f + 0.01f * r.unit());
    for (uint16_t& u : vs) u = half(0.002f + 0.02f * r.unit());
    std::vector<int32_t> table(pages), step(kMaxT * kStepCount), pos_q(kMaxT * NH), pos_k(kMaxT * NKV), ids((size_t) kMaxT * cap);
    for (int i = 0; i < pages; ++i) table[i] = pages - 1 - i;   // (any order)
    const int first = cells - kMaxT;
    for (int t = 0; t < kMaxT; ++t) {
        const int pos = first + t, width = t % 5 == 3 ? 70 + t : t % 5 == 4 ? 5 : cap - 61;   // full and short lists
        step[t * kStepCount + kStepPos] = pos; step[t * kStepCount + kStepNKv] = pos + 1;
        step[t * kStepCount + kStepNBid] = (pos + 1) / 4; step[t * kStepCount + kStepWidth] = width;
        for (int h = 0; h < NH; ++h) pos_q[t * NH + h] = pos;
        for (int h = 0; h < NKV; ++h) pos_k[t * NKV + h] = pos;
        for (int i = 0; i < cap; ++i) ids[(size_t) t * cap + i] = i < width ? (int32_t) ((long long) (i + 1) * (pos + 1) / width - 1) : 0;   // ascending, the new cell last
    }
    Buf k0(kq.size()), k1(kq.size()), v0(vq.size()), v1(vq.size()), ks0(ks.size() * 2), ks1(ks.size() * 2), vs0(vs.size() * 2), vs1(vs.size() * 2), tb(table.size() * 4), sp(step.size() * 4),
        pq(pos_q.size() * 4), pk(pos_k.size() * 4), id(ids.size() * 4), qf((size_t) kMaxT * NH * 2 * HD * 4), kc((size_t) kMaxT * NKV * HD * 4), kn((size_t) kMaxT * NKV * HD * 4),
        vc((size_t) kMaxT * NKV * HD * 4), gq(HD * 4), gk(HD * 4), q0((size_t) kMaxT * NH * HD * 4), q1((size_t) kMaxT * NH * HD * 4), scr(stride * kMaxT * 4), at((size_t) kMaxT * NH * HD * 4),
        ag((size_t) kMaxT * NH * HD * 4), y0((size_t) kMaxT * NH * HD / 32 * 36), y1((size_t) kMaxT * NH * HD / 32 * 36);
    for (const Buf* b : {&k0, &k1, &v0, &v1, &ks0, &ks1, &vs0, &vs1, &tb, &sp, &pq, &pk, &id, &qf, &kc, &kn, &vc, &gq, &gk, &q0, &q1, &scr, &at, &ag, &y0, &y1}) if (b->p == nullptr) return false;
    if (!up(tb, table) || !up(sp, step) || !up(pq, pos_q) || !up(pk, pos_k) || !up(id, ids) || !up(qf, floats((size_t) kMaxT * NH * 2 * HD, 1.0f)) || !up(kc, floats((size_t) kMaxT * NKV * HD, 1.0f)) ||
        !up(vc, floats((size_t) kMaxT * NKV * HD, 1.0f)) || !up(gq, floats(HD, 1.0f)) || !up(gk, floats(HD, 1.0f)))
        return false;
    QsaAttnPools p0, p1;
    p0.k_q = k0.as<int8_t>(); p0.v_q = v0.as<int8_t>(); p0.k_scale = ks0.as<uint16_t>(); p0.v_scale = vs0.as<uint16_t>(); p0.page_table = tb.as<int32_t>();
    p1.k_q = k1.as<int8_t>(); p1.v_q = v1.as<int8_t>(); p1.k_scale = ks1.as<uint16_t>(); p1.v_scale = vs1.as<uint16_t>(); p1.page_table = tb.as<int32_t>();
#if defined(STRATA_KV_FP8)
    p0.fp8 = p1.fp8 = false;
#endif
    for (int T : {1, 4, 12, 32}) {
        for (const Buf* b : {&k0, &k1}) if (!up(*b, kq)) return false;
        for (const Buf* b : {&v0, &v1}) if (!up(*b, vq)) return false;
        for (const Buf* b : {&ks0, &ks1}) if (!up(*b, ks)) return false;
        for (const Buf* b : {&vs0, &vs1}) if (!up(*b, vs)) return false;
        if (cudaDeviceSynchronize() != cudaSuccess) return false;   // fills run on the default stream, which the kernels' stream does not wait for
        // the engine: the window's norms and appends, then the attention, gate and quantizer
        native_qsa_rms_norm_rope(qf.as<float>(), 2 * HD, gq.as<float>(), q0.as<float>(), T * NH, HD, 64, 1e-6f, rope, pq.as<int32_t>(), st);
        native_qsa_rms_norm_rope(kc.as<float>(), HD, gk.as<float>(), kn.as<float>(), T * NKV, HD, 64, 1e-6f, rope, pk.as<int32_t>(), st);
        kv_append_q8_steps(k0.as<int8_t>(), v0.as<int8_t>(), ks0.as<uint16_t>(), vs0.as<uint16_t>(), tb.as<int32_t>(), sp.as<int32_t>(), kStepCount, kn.as<float>(), vc.as<float>(), NKV * HD, T, s, st, nullptr);
        for (int t = 0; t < T; ++t)
            qsa_decode_attn_batch(q0.as<float>() + (size_t) t * NH * HD, p0, id.as<int32_t>() + (size_t) t * cap, sp.as<int32_t>() + t * kStepCount, cap, s, scr.as<float>(),
                                  at.as<float>() + (size_t) t * NH * HD, 1, st);
        native_qsa_gate_apply(at.as<float>(), qf.as<float>(), ag.as<float>(), T * NH, HD, st);
        native_quantize_q8_1(ag.as<float>(), y0.p, NH * HD, T, st);
        // the three new ones
        QsaHeads h;
        h.q_full = qf.as<float>(); h.g_q = gq.as<float>(); h.q = q1.as<float>(); h.pos_q = pq.as<int32_t>(); h.k = kc.as<float>(); h.v = vc.as<float>(); h.g_k = gk.as<float>();
        h.pos_k = pk.as<int32_t>(); h.step = sp.as<int32_t>(); h.k_q = k1.as<int8_t>(); h.v_q = v1.as<int8_t>(); h.k_scale = ks1.as<uint16_t>(); h.v_scale = vs1.as<uint16_t>();
        h.page_table = tb.as<int32_t>(); h.page_size = (int) s.page_size; h.T = T; h.eps = 1e-6f;
        (void) cudaMemsetAsync(scr.p, 0xff, stride * kMaxT * 4, st);
        qsa_heads(h, rope, st);
        qsa_chunks(q1.as<float>(), p1, id.as<int32_t>(), sp.as<int32_t>(), cap, s, scr.as<float>(), T, st);
        qsa_finish(scr.as<float>(), sp.as<int32_t>(), cap, s, qf.as<float>(), y1.p, T, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        const bool ok = same(q0, q1, (size_t) T * NH * HD * 4) && same(k0, k1, kq.size()) && same(v0, v1, vq.size()) && same(ks0, ks1, ks.size() * 2) && same(vs0, vs1, vs.size() * 2) &&
                        same(y0, y1, (size_t) T * NH * HD / 32 * 36);
        if (!ok) return false;
    }
    (void) n_chunks;
    return true;
}
}  // namespace

int qsa_attn_early() { static const int e = env_int("STRATA_QSA_ATTN_EARLY", 0); return g_early >= 0 ? g_early : e; }
void qsa_attn_force(int on, int early) { g_on = on; g_early = early; }

void qsa_attn_prepare(const QsaShapes& s, const RopeScaling& rope, void* stream) {
    if (!wanted()) return;
    std::lock_guard<std::mutex> lock(g_mu);
    Device* const d = this_device();
    if (d == nullptr || d->tried || stream == nullptr) return;
    d->tried = true;
    int dev = 0;
    cudaFuncAttributes fa{};
    if (!shapes_ok(s, rope) || cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&d->units, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaFuncGetAttributes(&fa, qsa_chunks_kernel) != cudaSuccess || fa.binaryVersion < 80 || fa.ptxVersion < 80) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata qsa_attn: STRATA_QSA_ATTN_FUSE is off: not made for this model, rope setting or card\n");
        return;
    }
    if (env_int("STRATA_QSA_ATTN_CHECK", 1) == 0) { d->ok = true; return; }
    try {
        d->ok = compare(s, rope, static_cast<cudaStream_t>(stream));
    } catch (const std::exception& e) {
        d->ok = false;
        std::fprintf(stderr, "strata qsa_attn: the comparison stopped: %s\n", e.what());
    }
    (void) cudaGetLastError();
    std::fprintf(stderr, d->ok ? "strata qsa_attn: CUDA%d: heads + append, attention, merge + gate + quantizer: equal to the engine's kernels bit for bit (1, 4, 12, 32 tokens)\n"
                               : "strata qsa_attn: CUDA%d: NOT equal to the engine's kernels, off\n", dev);
}

bool qsa_attn_ready(const QsaShapes& s, const RopeScaling& rope, const QsaAttnPools& p, int64_t cap, int T) {
    const Device* const d = this_device();
    return wanted() && d != nullptr && d->ok && shapes_ok(s, rope) && T >= 1 && T <= kMaxT && cap > 0 && (cap + CHUNK - 1) / CHUNK <= kMaxChunks && !qsa_pools_fp8(p) && aligned(p.k_q, 16) &&
           aligned(p.v_q, 16) && aligned(p.k_scale, 8) && aligned(p.v_scale, 8) && p.k_q4 == nullptr && p.v_q4 == nullptr && p.page_table != nullptr;
}

void qsa_chunks(const float* q, const QsaAttnPools& p, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, int T, void* stream) {
    const Device* const d = this_device();
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK), groups = NKV * T, units = d != nullptr && d->units > 0 ? d->units : 128;
    float* const m = scratch + (size_t) n_chunks * NH * HD;
    int shift = 0;
    while ((1ll << shift) < s.page_size) ++shift;
    const ChunkArgs a{q, p.k_q, p.v_q, p.k_scale, p.v_scale, p.page_table, ids, steps, scratch, m, m + (size_t) n_chunks * NH, (long long) qsa_decode_attn_scratch_floats(cap, s),
                      1.0f / sqrtf((float) HD), (int) cap, n_chunks, shift, groups, (qsa_attn_early() >> 1) & 1};
    const int each = std::max(1, std::min(n_chunks, 2 * units / groups));   // blocks for one token and K/V head: two blocks fit in a unit
    launch_pdl(qsa_chunks_kernel, dim3((unsigned) (each * groups)), dim3(128), 0, static_cast<cudaStream_t>(stream), a);
    check("qsa_chunks");
    strata::dispatch::note("qsa_attn: heads, chunks, finish");
}

#else

int qsa_attn_early() { return 0; }
void qsa_attn_force(int, int) {}
void qsa_attn_prepare(const QsaShapes&, const RopeScaling&, void*) {}
bool qsa_attn_ready(const QsaShapes&, const RopeScaling&, const QsaAttnPools&, int64_t, int) { return false; }
void qsa_chunks(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*, int, void*) {}

#endif

}  // namespace strata::kernels