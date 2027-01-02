#pragma once
// A prompt's attention on RDNA2 (gfx103x: packed dot products, no matrix cores) for Glimmer's shape: 128 dims a head, 16 query heads per KV
// head, keys = the contiguous cells up to the query (or its sliding window).  After the one-wave kernel of upstream PR #10118
// (WhatIsMyOldUserName): one wave32 per (query, KV head), lane = key cell for q.k and lane = 4 dims for p.v, an online softmax over chunks of
// 32 cells, q read with scalar loads as the uniform operand of the dot products.
//   KV8 = false: K/V are FP16.  KV8 = true: int8 codes with an FP16 scale per 32 dims (k_qk_norm_rope_kv8's cells).
// q is rounded to FP16 (per query and KV head times a power of two), v_dot2_f32_f16; p and code x scale of V each take one FP16 rounding; all sums are FP32.
#include "glimmer_hip_compat.hpp"

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace strata::glimmer::hip_pa {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || defined(__gfx1034__) || \
    defined(__gfx1035__) || defined(__gfx1036__)
#define GLIMMER_PA_RDNA2 1
#else
#define GLIMMER_PA_RDNA2 0
#endif
constexpr int G = 16, HD = 128, CH = 32;   // query heads per KV head, dims a head, cells per chunk = lanes
constexpr int kMaxSplit = 256;             // runs of the cells in the split form
constexpr int KST = HD + 8;                // staged K row stride in bytes: 34 dwords, so 32 lanes spread over the LDS banks
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef uint32_t u16x __attribute__((ext_vector_type(16)));

__device__ __forceinline__ h2 as_h2(uint32_t x) { return __builtin_bit_cast(h2, x); }
__device__ __forceinline__ uint32_t perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if GLIMMER_PA_RDNA2
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    return hi ^ lo ^ sel;
#endif
}
// two int8 codes as an exact FP16 pair: bytes [x, 0, y, 0], xor makes 0x64XX = 1024 + (code + 128), minus 1152
__device__ __forceinline__ h2 codes(uint32_t hi, uint32_t lo, uint32_t sel) {
    return as_h2(perm(hi, lo, sel) ^ 0x64806480u) - h2{(_Float16) 1152.0f, (_Float16) 1152.0f};
}
__device__ __forceinline__ float dot2(uint32_t a, h2 b, float c) {
#if GLIMMER_PA_RDNA2
    return __builtin_amdgcn_fdot2(as_h2(a), b, c, false);
#else
    __builtin_trap(); return c;
#endif
}
// the workgroup is one wave, whose LDS accesses run in order: a wave barrier with wavefront fences is enough
__device__ __forceinline__ void wsync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
// lane ^ M in registers: DPP row_xmask inside 16 lanes, permlanex16 across (a shuffle would go through the LDS crossbar)
template <int M> __device__ __forceinline__ float lane_x(float v) {
#if GLIMMER_PA_RDNA2
#if defined(_WIN32)
    if constexpr (M == 16) return __shfl_xor(v, 16, 32);
    else return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x160 | M, 0xF, 0xF, false));
#else
    const int i = __builtin_bit_cast(int, v);
    if constexpr (M == 16) return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false));
    else return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(i, i, 0x160 | M, 0xF, 0xF, false));
#endif
#else
    return __shfl_xor_sync(0xffffffffu, v, M);
#endif
}
__device__ __forceinline__ float wmax(float v) {
    v = fmaxf(v, lane_x<1>(v)); v = fmaxf(v, lane_x<2>(v)); v = fmaxf(v, lane_x<4>(v)); v = fmaxf(v, lane_x<8>(v));
    return fmaxf(v, lane_x<16>(v));
}
__device__ __forceinline__ float wsum(float v) {
    v += lane_x<1>(v); v += lane_x<2>(v); v += lane_x<4>(v); v += lane_x<8>(v);
    return v + lane_x<16>(v);
}
__device__ __forceinline__ float first(float v) { return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v))); }

// q [T][n_kv * 16][128] f32 -> qx [T][n_kv][64 dim pairs][16 heads] FP16: the 16 heads of a KV head side by side, so that one 16-dword scalar load feeds all of
// them; qs [T][n_kv] = scale_log2 x 2^(e - 14), max|q| < 2^e
__global__ void __launch_bounds__(256) k_pa_q(const float* __restrict__ q, uint32_t* __restrict__ qx, float* __restrict__ qs, int n_kv, float scale_log2) {   // n_kv: the KV heads whose queries q holds
    const int t = threadIdx.x;
    const size_t cell = (size_t) blockIdx.x * n_kv + blockIdx.y;
    q += cell * G * HD;
    float v[G * HD / 256];
    __shared__ float sm[8];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < G * HD / 256; ++i) { v[i] = q[t + 256 * i]; m = fmaxf(m, fabsf(v[i])); }
    m = wmax(m);
    if ((t & 31) == 0) sm[t >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
    int e = 0;
    if (m > 0.0f) frexpf(m, &e);
    const float up = ldexpf(1.0f, 14 - e);
    _Float16* o = reinterpret_cast<_Float16*>(qx + cell * (HD / 2) * G);
#pragma unroll
    for (int i = 0; i < G * HD / 256; ++i) {
        const int at = t + 256 * i, h = at / HD, d = at % HD;
        o[(d >> 1) * G * 2 + h * 2 + (d & 1)] = (_Float16) (v[i] * up);
    }
    if (t == 0) qs[cell] = ldexpf(scale_log2, e - 14);
}

// PART: a few queries over many cells (decoding): the cells are cut into n_split runs, one wave each (blockIdx.z), which leave their sums in
// part_o [T][kvn][n_split][16][128], the log2 maximum in part_m and the weights' sum in part_l [T][kvn][n_split][16] for k_pa_join
template <bool KV8, bool PART = false>
__global__ void __launch_bounds__(CH) k_pa_rdna2(const uint32_t* __restrict__ qx, const float* __restrict__ qs, const char* __restrict__ ck, const char* __restrict__ cv,
                                                 float* __restrict__ out, const int* __restrict__ d_pos, int n_kv, int sw_win, int kv_cap,
                                                 int kv0 = 0, int n_split = 1, float* __restrict__ part_m = nullptr, float* __restrict__ part_l = nullptr) {
#if GLIMMER_PA_RDNA2
    __shared__ __align__(16) char kst[CH * KST];        // the chunk's K (FP16: half of it), one row per cell
    __shared__ __align__(16) uint32_t ps[CH / 2][G];    // p of cells (2j, 2j + 1) per head, an FP16 pair
    __shared__ __align__(16) uint32_t vsc[4][CH / 2];   // V scales of cells (2j, 2j + 1) per 32 dims, an FP16 pair
    const int row = blockIdx.x, kvh = blockIdx.y + kv0, lane = threadIdx.x;
    const size_t cell = (size_t) row * gridDim.y + blockIdx.y;   // q, out and the parts hold the launched KV heads only
    int end = *d_pos + row + 1, beg = sw_win > 0 && end > sw_win ? end - sw_win : 0;
    const size_t part = PART ? (cell * n_split + blockIdx.z) * G : 0;
    if constexpr (PART) {
        const int run = ((end - beg + n_split - 1) / n_split + CH - 1) & ~(CH - 1);
        beg = min(end, beg + (int) blockIdx.z * run);
        end = min(end, beg + run);
        if (beg >= end) {
            if (lane < G) { part_m[part + lane] = -INFINITY; part_l[part + lane] = 0.0f; }
            return;
        }
    }
    const int mask = kv_cap > 0 && (kv_cap & (kv_cap - 1)) == 0 ? kv_cap - 1 : 0;
    const int stride = KV8 ? n_kv * (HD + 8) : n_kv * HD * 2, head_off = kvh * (KV8 ? HD : HD * 2), scale_off = n_kv * HD + kvh * 8;
    const auto at = [&](int c, int c0) -> long long {   // byte offset of a cell's row; past the end: the chunk's first cell, weight 0
        c = c < end ? c : c0;
        return (long long) (kv_cap <= 0 ? c : mask > 0 ? c & mask : (int) ((unsigned) c % (unsigned) kv_cap)) * stride;
    };
    const u16x* qr = reinterpret_cast<const u16x*>(qx + cell * (HD / 2) * G);
    const float qdown = qs[cell];
    float acc[G][4], lsum[G], mrun[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        lsum[h] = 0.0f; mrun[h] = -INFINITY;
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[h][k] = 0.0f;
    }
#pragma unroll 1
    for (int c0 = beg; c0 < end; c0 += CH) {
        const long long mine = at(c0 + lane, c0);
        uint2 ksr = make_uint2(0, 0);
        if constexpr (KV8) {
            ksr = *reinterpret_cast<const uint2*>(ck + mine + scale_off);
            const uint2 vsr = *reinterpret_cast<const uint2*>(cv + mine + scale_off);
            uint16_t* vh = reinterpret_cast<uint16_t*>(&vsc[0][0]);
            vh[lane] = (uint16_t) vsr.x; vh[CH + lane] = (uint16_t) (vsr.x >> 16);
            vh[2 * CH + lane] = (uint16_t) vsr.y; vh[3 * CH + lane] = (uint16_t) (vsr.y >> 16);
        }
        using VT = std::conditional_t<KV8, uint32_t, uint2>;   // this lane's 4 dims of one cell's V
        const auto load_v = [&](int c) -> VT { return reinterpret_cast<const VT*>(cv + at(c0 + c, c0) + head_off)[lane]; };
        VT vn[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) vn[c] = load_v(c);
        const auto stage_k = [&](int half) {   // 128 bytes of 32 rows: 8 lanes a row, four rows a step
            uint4 x[8];
            const int off = (lane & 7) * 16;
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = *reinterpret_cast<const uint4*>(ck + at(c0 + 4 * i + (lane >> 3), c0) + head_off + half * HD + off);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint2* d = reinterpret_cast<uint2*>(kst + (4 * i + (lane >> 3)) * KST + off);
                d[0] = make_uint2(x[i].x, x[i].y); d[1] = make_uint2(x[i].z, x[i].w);
            }
        };
        stage_k(0);
        wsync();
        // ---- q.k: lane = cell
        float sc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) sc[h] = 0.0f;
        const char* kr = kst + lane * KST;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float ks = KV8 ? (float) __builtin_bit_cast(_Float16, (uint16_t) ((g < 2 ? ksr.x : ksr.y) >> (16 * (g & 1)))) : 1.0f;
            float part[G];
#pragma unroll
            for (int h = 0; h < G; ++h) part[h] = KV8 ? 0.0f : sc[h];
            if (!KV8 && g == 2) { wsync(); stage_k(1); wsync(); }
#pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                h2 k[4];
                if constexpr (KV8) {
                    const uint2 kw = *reinterpret_cast<const uint2*>(kr + g * 32 + s * 8);
                    k[0] = codes(kw.x, kw.x, 0x0c010c00u); k[1] = codes(kw.x, kw.x, 0x0c030c02u);
                    k[2] = codes(kw.y, kw.y, 0x0c010c00u); k[3] = codes(kw.y, kw.y, 0x0c030c02u);
                } else {
                    const uint2 a = *reinterpret_cast<const uint2*>(kr + (g & 1) * 64 + s * 16), b = *reinterpret_cast<const uint2*>(kr + (g & 1) * 64 + s * 16 + 8);
                    k[0] = as_h2(a.x); k[1] = as_h2(a.y); k[2] = as_h2(b.x); k[3] = as_h2(b.y);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const u16x qv = qr[g * 16 + s * 4 + j];
#pragma unroll
                    for (int h = 0; h < G; ++h) part[h] = dot2(qv[h], k[j], part[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h] = KV8 ? fmaf(part[h], ks, sc[h]) : part[h];
        }
        // ---- online softmax per head, log2 domain
        float alpha[G];
        bool rescale = false;
        const bool ok = c0 + lane < end;
        _Float16* ph = reinterpret_cast<_Float16*>(&ps[0][0]);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float s = ok ? sc[h] * qdown : -INFINITY;
            const float mnew = first(fmaxf(mrun[h], wmax(s)));
            const float a = exp2f(mrun[h] - mnew);
            const _Float16 p = (_Float16) exp2f(s - mnew);
            mrun[h] = mnew;
            lsum[h] = fmaf(lsum[h], a, (float) p);
            ph[((lane >> 1) * G + h) * 2 + (lane & 1)] = p;
            alpha[h] = a;
            rescale = rescale || a != 1.0f;
        }
        if (rescale) {
#pragma unroll
            for (int h = 0; h < G; ++h)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[h][k] *= alpha[h];
        }
        wsync();
        // ---- p.v: lane = 4 dims, cells in pairs
        const auto pair = [&](int j, VT a, VT b) {
            h2 v[4];
            if constexpr (KV8) {
                const h2 vs = as_h2(vsc[lane >> 3][j]);
#pragma unroll
                for (int k = 0; k < 4; ++k) v[k] = codes(b, a, 0x0c000c00u | (uint32_t) k | ((uint32_t) (4 + k) << 16)) * vs;
            } else {
                v[0] = as_h2(perm(b.x, a.x, 0x05040100u)); v[1] = as_h2(perm(b.x, a.x, 0x07060302u));
                v[2] = as_h2(perm(b.y, a.y, 0x05040100u)); v[3] = as_h2(perm(b.y, a.y, 0x07060302u));
            }
            uint4 pw[G / 4];
#pragma unroll
            for (int i = 0; i < G / 4; ++i) pw[i] = reinterpret_cast<const uint4*>(&ps[j][0])[i];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const uint4 w = pw[h >> 2];
                const uint32_t p = (h & 3) == 0 ? w.x : (h & 3) == 1 ? w.y : (h & 3) == 2 ? w.z : w.w;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[h][k] = dot2(p, v[k], acc[h][k]);
            }
        };
#pragma unroll 1
        for (int j = 0; j < CH / 2; j += 2) {
            const VT a0 = vn[0], b0 = vn[1], a1 = vn[2], b1 = vn[3];
            if (j + 2 < CH / 2) {
#pragma unroll
                for (int c = 0; c < 4; ++c) vn[c] = load_v(2 * j + 4 + c);
            }
            pair(j, a0, b0);
            pair(j + 1, a1, b1);
        }
        wsync();
    }
    if constexpr (PART) {
        float4* o = reinterpret_cast<float4*>(out + part * HD) + lane;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            o[h * CH] = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
            const float l = wsum(lsum[h]);
            if (lane == 0) { part_m[part + h] = mrun[h]; part_l[part + h] = l; }
        }
        return;
    }
    float4* o = reinterpret_cast<float4*>(out + cell * G * HD) + lane;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = wsum(lsum[h]), inv = l > 0.0f ? 1.0f / l : 0.0f;
        o[h * CH] = make_float4(acc[h][0] * inv, acc[h][1] * inv, acc[h][2] * inv, acc[h][3] * inv);
    }
#else
    __builtin_trap();
#endif
}

// the runs of one (query, head) put together: block = (query, head), 256 threads = 128 dims x the even / odd runs
__global__ void __launch_bounds__(256) k_pa_join(const float* __restrict__ part_o, const float* __restrict__ part_m, const float* __restrict__ part_l,
                                                 float* __restrict__ out, int n_split) {
    __shared__ float w[kMaxSplit], half[HD];
    __shared__ float wm[8], wl[8];
    const int h = blockIdx.y & 15, t = threadIdx.x;
    const size_t cell = (size_t) blockIdx.x * (gridDim.y >> 4) + (blockIdx.y >> 4), base = cell * n_split;
    float m = -INFINITY, l = 0.0f;
    if (t < n_split) { m = part_m[(base + t) * G + h]; l = part_l[(base + t) * G + h]; }
    const float mine = m;
    m = wmax(m);
    if ((t & 31) == 0) wm[t >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, wm[i]);
    const float a = mine > -INFINITY ? exp2f(mine - m) : 0.0f, d = wsum(a * l);
    if (t < n_split) w[t] = a;
    if ((t & 31) == 0) wl[t >> 5] = d;
    __syncthreads();
    float den = 0.0f, v = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) den += wl[i];
    const int dim = t & (HD - 1);
    for (int s = t >> 7; s < n_split; s += 2) {
        const float ws = w[s];
        if (ws != 0.0f) v = fmaf(part_o[((base + s) * G + h) * HD + dim], ws, v);
    }
    if (t >= HD) half[dim] = v;
    __syncthreads();
    if (t < HD) out[(cell * G + h) * HD + dim] = den > 0.0f ? (v + half[dim]) / den : 0.0f;
}

// bytes of scratch one launch of up to T queries needs (64-byte aligned; the scales follow the largest qx)
inline size_t scratch_bytes(int T, int n_kv) { return (size_t) T * n_kv * (G * HD * 2 + 64); }
inline bool device_ok() {   // the current device is gfx103x
    int d = 0;
    hipDeviceProp_t p{};
    return hipGetDevice(&d) == hipSuccess && hipGetDeviceProperties(&p, d) == hipSuccess && std::strncmp(p.gcnArchName, "gfx103", 6) == 0;
}
// kv_fmt: 0 FP16, 1 int8 (KvCacheFmt).  False when it does not apply (the caller keeps its path).
inline bool launch(int kv_fmt, const float* q, const void* ck, const void* cv, float* out, const int* d_pos, int T, int n_head, int n_kv, int head_dim, int sw_win,
                   int kv_cap, float scale, void* scratch, hipStream_t s) {
    if (kv_fmt > 1 || kv_fmt < 0 || head_dim != HD || n_kv <= 0 || n_head != n_kv * G || T < 1 || scratch == nullptr) return false;
    uint32_t* qx = static_cast<uint32_t*>(scratch);
    float* qs = reinterpret_cast<float*>(static_cast<char*>(scratch) + (size_t) T * n_kv * G * HD * 2);
    const float sl = scale * 1.4426950408889634f;
    const dim3 g((unsigned) T, (unsigned) n_kv);
    const char *k = static_cast<const char*>(ck), *v = static_cast<const char*>(cv);
    k_pa_q<<<g, 256, 0, s>>>(q, qx, qs, n_kv, sl);
    if (kv_fmt == 1) k_pa_rdna2<true><<<g, CH, 0, s>>>(qx, qs, k, v, out, d_pos, n_kv, sw_win, kv_cap);
    else k_pa_rdna2<false><<<g, CH, 0, s>>>(qx, qs, k, v, out, d_pos, n_kv, sw_win, kv_cap);
    return hipGetLastError() == hipSuccess;
}
// T queries (a decode step: 1 to 16) of the KV heads [kv0, kv0 + kvn), the cells in n_split runs; q and out [T][kvn x 16][128], part_* T x kvn x
// n_split x 16 (x 128)
inline int splits(int T, int sw_win) { return T == 1 ? (sw_win > 0 ? 64 : 256) : (sw_win > 0 ? 32 : 64); }
inline bool launch_split(int kv_fmt, const float* q, const void* ck, const void* cv, float* out, const int* d_pos, int T, int n_kv, int sw_win, int kv_cap, float scale,
                         void* scratch, float* part_o, float* part_m, float* part_l, int n_split, int kv0, int kvn, hipStream_t s) {
    if (kv_fmt > 1 || kv_fmt < 0 || T < 1 || n_split < 1 || n_split > kMaxSplit || scratch == nullptr || part_o == nullptr) return false;
    uint32_t* qx = static_cast<uint32_t*>(scratch);
    float* qs = reinterpret_cast<float*>(static_cast<char*>(scratch) + (size_t) T * kvn * G * HD * 2);
    const dim3 g((unsigned) T, (unsigned) kvn), gs((unsigned) T, (unsigned) kvn, (unsigned) n_split);
    const char *k = static_cast<const char*>(ck), *v = static_cast<const char*>(cv);
    k_pa_q<<<g, 256, 0, s>>>(q, qx, qs, kvn, scale * 1.4426950408889634f);
    if (kv_fmt == 1) k_pa_rdna2<true, true><<<gs, CH, 0, s>>>(qx, qs, k, v, part_o, d_pos, n_kv, sw_win, kv_cap, kv0, n_split, part_m, part_l);
    else k_pa_rdna2<false, true><<<gs, CH, 0, s>>>(qx, qs, k, v, part_o, d_pos, n_kv, sw_win, kv_cap, kv0, n_split, part_m, part_l);
    k_pa_join<<<dim3((unsigned) T, (unsigned) (kvn * G)), 256, 0, s>>>(part_o, part_m, part_l, out, n_split);
    return hipGetLastError() == hipSuccess;
}
}  // namespace strata::glimmer::hip_pa
