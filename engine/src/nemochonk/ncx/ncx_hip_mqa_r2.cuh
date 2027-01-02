// ncx_hip_mqa_r2.cuh - a prompt's DSA attention over a Q8_0 K/V cache on RDNA2 (gfx103x: packed dot products, no matrix cores).
//
// Shape: 16 query heads share one K/V head of 256 dims; the keys of a query are its top-k selection (sparse_idx) or the prefix up to it.
// Layout after the one-wave kernel of upstream PR #10118 (WhatIsMyOldUserName), as used for Glimmer (glimmer_hip_prompt_attn_rdna2.cuh):
// one wave32 per (query, 8 heads); a chunk is 32 keys. q.k runs with lane = key and q as the uniform (scalar) operand of v_dot2_f32_f16,
// p.v with lane = 8 dims and the keys in pairs; an online softmax in the log2 domain per chunk.
//   Q8_0 row (nc_kernels.cu, k_kv_cache_append_q8_0): 8 x [FP16 scale, 32 int8 codes] = 272 bytes.
// Numerics: q is rounded to FP16 (per query, times a power of two); the int8 codes become FP16 exactly; p and code x scale of V take one FP16
// rounding each; every sum is FP32. Not bit-identical to k_mqa_attn_mqa16<Q8_0> (FP32 throughout): the unit test (ncx mqatest) reports the error.
// Default ON on RDNA2 (gfx103x, prompt chunks T > 8, --kv q8_0); NCX_MQA_R2=0 disables.
#pragma once
#if defined(STRATA_USE_HIP)

namespace ncx {
namespace mqar2 {

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__))
#define NCX_MQA_R2_DEV 1
#else
#define NCX_MQA_R2_DEV 0
#endif

constexpr int HEADS = 16, G = 8, HD = 256, CH = 32, NB = HD / 32, ROW = NB * 34;
constexpr int KST = HD + 8;   // staged K row stride in bytes: 66 dwords, so the 32 lanes spread over the LDS banks
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef uint32_t u8x __attribute__((ext_vector_type(8)));
struct __attribute__((packed)) U4u { uint4 v; };   // the code runs start 2 bytes into a 34-byte block: unaligned loads
struct __attribute__((packed)) U2u { uint2 v; };

__device__ __forceinline__ h2 as_h2(uint32_t x) { return __builtin_bit_cast(h2, x); }
__device__ __forceinline__ uint32_t perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if NCX_MQA_R2_DEV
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
#if NCX_MQA_R2_DEV
    return __builtin_amdgcn_fdot2(as_h2(a), b, c, false);
#else
    (void) a; (void) b; return c;
#endif
}
// the workgroup is one wave, whose LDS accesses run in order: a wave barrier with wavefront fences is enough
__device__ __forceinline__ void wsync() {
#if NCX_MQA_R2_DEV
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#endif
}
template <int M> __device__ __forceinline__ float lane_x(float v) {
#if NCX_MQA_R2_DEV
    const int i = __builtin_bit_cast(int, v);
    if constexpr (M == 16) return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false));
    else return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(i, i, 0x160 | M, 0xF, 0xF, false));
#else
    return v;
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
__device__ __forceinline__ float first(float v) {
#if NCX_MQA_R2_DEV
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v)));
#else
    return v;
#endif
}

// q [T][16][256] bf16 -> qx [T][128 dim pairs][16 heads] FP16 pairs: the heads side by side, so that one 8-dword scalar load feeds a wave's 8 heads;
// qs [T] = scale_log2 x 2^(e - 14), max|q| < 2^e
__global__ void __launch_bounds__(256) k_mqa_r2_q(const __nv_bfloat16* __restrict__ q, uint32_t* __restrict__ qx, float* __restrict__ qs, float scale_log2) {
    const int t = threadIdx.x;   // the dim; this thread takes it for all 16 heads
    const size_t row = blockIdx.x;
    q += row * HEADS * HD;
    float v[HEADS];
    __shared__ float sm[8];
    float m = 0.0f;
#pragma unroll
    for (int h = 0; h < HEADS; ++h) { v[h] = __bfloat162float(q[h * HD + t]); m = fmaxf(m, fabsf(v[h])); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((t & 31) == 0) sm[t >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
    int e = 0;
    if (m > 0.0f) frexpf(m, &e);
    const float up = ldexpf(1.0f, 14 - e);
    _Float16* o = reinterpret_cast<_Float16*>(qx + row * (HD / 2) * HEADS);
#pragma unroll
    for (int h = 0; h < HEADS; ++h) o[((t >> 1) * HEADS + h) * 2 + (t & 1)] = (_Float16) (v[h] * up);
    if (t == 0) qs[row] = ldexpf(scale_log2, e - 14);
}

// grid (T, 2): blockIdx.y = which 8 of the 16 heads
__global__ void __launch_bounds__(CH) k_mqa_r2_q8(const uint32_t* __restrict__ qx, const float* __restrict__ qs, const uint8_t* __restrict__ ck,
                                                  const uint8_t* __restrict__ cv, const int32_t* __restrict__ sparse_idx, int topk,
                                                  __nv_bfloat16* __restrict__ out, int pos_start) {
#if NCX_MQA_R2_DEV
    __shared__ __align__(16) char kst[CH * KST];         // the chunk's K codes, one row per key
    __shared__ __align__(16) uint32_t ps[CH / 2][G];     // p of keys (2j, 2j + 1) per head, an FP16 pair
    __shared__ __align__(16) uint32_t vsc[NB][CH / 2];   // V scales of keys (2j, 2j + 1) per 32 dims, an FP16 pair
    __shared__ __align__(16) int coff[CH];               // byte offset of each key's row
    const int row = blockIdx.x, hg = blockIdx.y, lane = threadIdx.x;
    const int kv_len = sparse_idx ? topk : pos_start + row + 1;
    const int32_t* sp = sparse_idx ? sparse_idx + (size_t) row * topk : nullptr;
    const u8x* qr = reinterpret_cast<const u8x*>(qx + (size_t) row * (HD / 2) * HEADS + hg * G);   // + pair * 2 (u8x = 8 dwords, a pair's 16 heads = 2 of them)
    const float qdown = qs[row];
    float acc[G][8], lsum[G], mrun[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        lsum[h] = 0.0f; mrun[h] = -INFINITY;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[h][k] = 0.0f;
    }
#pragma unroll 1
    for (int c0 = 0; c0 < kv_len; c0 += CH) {
        // ---- this lane's key: its row, its K and V scales
        const int c = c0 + lane;
        int r = -1;
        if (c < kv_len) r = sp ? sp[c] : c;
        const bool ok = r >= 0;
        const int mine = ok ? r * ROW : 0;   // an absent key reads row 0 with weight 0
        coff[lane] = mine;
        float ksf[NB];
        uint16_t* vh = reinterpret_cast<uint16_t*>(&vsc[0][0]);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            ksf[b] = (float) __builtin_bit_cast(_Float16, *reinterpret_cast<const uint16_t*>(ck + (size_t) mine + b * 34));
            vh[b * CH + lane] = *reinterpret_cast<const uint16_t*>(cv + (size_t) mine + b * 34);
        }
        wsync();
        // ---- V of the first four keys (this lane's 8 dims), then K into the LDS: 8 lanes a row (one 32-code block each), four rows a step
        const auto load_v = [&](int key) -> uint2 { return reinterpret_cast<const U2u*>(cv + (size_t) coff[key] + (lane >> 2) * 34 + 2 + (lane & 3) * 8)->v; };
        uint2 vn[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) vn[i] = load_v(i);
        {
            uint4 x[8][2];
            const int blk = lane & 7;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint8_t* src = ck + (size_t) coff[4 * i + (lane >> 3)] + blk * 34 + 2;
                x[i][0] = reinterpret_cast<const U4u*>(src)->v;
                x[i][1] = reinterpret_cast<const U4u*>(src + 16)->v;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint2* d = reinterpret_cast<uint2*>(kst + (4 * i + (lane >> 3)) * KST + blk * 32);
                d[0] = make_uint2(x[i][0].x, x[i][0].y); d[1] = make_uint2(x[i][0].z, x[i][0].w);
                d[2] = make_uint2(x[i][1].x, x[i][1].y); d[3] = make_uint2(x[i][1].z, x[i][1].w);
            }
        }
        wsync();
        // ---- q.k: lane = key
        float sc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) sc[h] = 0.0f;
        const char* kr = kst + lane * KST;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float part[G];
#pragma unroll
            for (int h = 0; h < G; ++h) part[h] = 0.0f;
#pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                const uint2 kw = *reinterpret_cast<const uint2*>(kr + b * 32 + s * 8);
                h2 k[4];
                k[0] = codes(kw.x, kw.x, 0x0c010c00u); k[1] = codes(kw.x, kw.x, 0x0c030c02u);
                k[2] = codes(kw.y, kw.y, 0x0c010c00u); k[3] = codes(kw.y, kw.y, 0x0c030c02u);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const u8x qv = qr[(b * 16 + s * 4 + j) * 2];
#pragma unroll
                    for (int h = 0; h < G; ++h) part[h] = dot2(qv[h], k[j], part[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h] = fmaf(part[h], ksf[b], sc[h]);
        }
        // ---- online softmax per head, log2 domain
        float alpha[G];
        bool rescale = false;
        _Float16* ph = reinterpret_cast<_Float16*>(&ps[0][0]);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float s = ok ? sc[h] * qdown : -INFINITY;
            const float mnew = first(fmaxf(mrun[h], wmax(s)));
            const float a = mrun[h] == mnew ? 1.0f : exp2f(mrun[h] - mnew);   // also the chunk with no key at all (-inf, -inf)
            const _Float16 p = ok ? (_Float16) exp2f(s - mnew) : (_Float16) 0.0f;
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
                for (int k = 0; k < 8; ++k) acc[h][k] *= alpha[h];
        }
        wsync();
        // ---- p.v: lane = 8 dims, keys in pairs
        const auto pair = [&](int j, uint2 a, uint2 b) {
            const h2 vs = as_h2(vsc[lane >> 2][j]);
            h2 v[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t sel = 0x0c000c00u | (uint32_t) k | ((uint32_t) (4 + k) << 16);
                v[k] = codes(b.x, a.x, sel) * vs;
                v[4 + k] = codes(b.y, a.y, sel) * vs;
            }
            const uint4 pw0 = reinterpret_cast<const uint4*>(&ps[j][0])[0], pw1 = reinterpret_cast<const uint4*>(&ps[j][0])[1];
            const uint32_t p[G] = {pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w};
#pragma unroll
            for (int h = 0; h < G; ++h)
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[h][k] = dot2(p[h], v[k], acc[h][k]);
        };
#pragma unroll 1
        for (int j = 0; j < CH / 2; j += 2) {
            const uint2 a0 = vn[0], b0 = vn[1], a1 = vn[2], b1 = vn[3];
            if (j + 2 < CH / 2) {
#pragma unroll
                for (int i = 0; i < 4; ++i) vn[i] = load_v(2 * j + 4 + i);
            }
            pair(j, a0, b0);
            pair(j + 1, a1, b1);
        }
        wsync();
    }
    __nv_bfloat16* o = out + ((size_t) row * HEADS + hg * G) * HD + lane * 8;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = wsum(lsum[h]), inv = l > 0.0f ? 1.0f / l : 0.0f;
        __nv_bfloat16 ob[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) ob[k] = __float2bfloat16_rn(acc[h][k] * inv);
        *reinterpret_cast<uint4*>(o + (size_t) h * HD) = *reinterpret_cast<const uint4*>(ob);
    }
#else
    (void) qx; (void) qs; (void) ck; (void) cv; (void) sparse_idx; (void) topk; (void) out; (void) pos_start;
#endif
}

inline bool device_ok(int d) {   // gfx103x
    hipDeviceProp_t p{};
    return hipGetDeviceProperties(&p, d) == hipSuccess && std::strncmp(p.gcnArchName, "gfx103", 6) == 0;
}

// Scratch per card (a layer split runs each stage on its own card, one thread a card): qx 8 KiB a query + its scale. The card is the one the K cache
// lives on, not the calling thread's current device: the scratch must sit beside the data the kernel reads.
struct Scratch { uint32_t* qx = nullptr; float* qs = nullptr; int cap = 0, ok = -1; };
inline Scratch& scratch(int dev) { static Scratch s[16]; return s[dev & 15]; }

// False when it does not apply (the caller keeps its path).
static bool launch_impl(const __nv_bfloat16* q, const void* k_cache, const void* v_cache, const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                        int pos_start, int T, int n_heads, cudaStream_t st) {
    if (T <= 8 || n_heads != HEADS) return false;
    hipPointerAttribute_t at{};
    if (hipPointerGetAttributes(&at, k_cache) != hipSuccess) { (void) hipGetLastError(); return false; }
    const int dev = at.device;
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess || dev < 0 || dev > 15) return false;
    Scratch& s = scratch(dev);
    if (s.ok < 0) s.ok = device_ok(dev) ? 1 : 0;
    if (s.ok != 1) return false;
    if (T > s.cap) {
        if (cur != dev) (void) hipSetDevice(dev);
        if (s.qx) cudaFree(s.qx);
        if (s.qs) cudaFree(s.qs);
        s.qx = nullptr; s.qs = nullptr; s.cap = 0;
        const int cap = (T + 1023) & ~1023;
        void *a = nullptr, *b = nullptr;
        const bool got = cudaMalloc(&a, (size_t) cap * (HD / 2) * HEADS * 4) == cudaSuccess && cudaMalloc(&b, (size_t) cap * 4) == cudaSuccess;
        if (!got && a) cudaFree(a);
        if (cur != dev) (void) hipSetDevice(cur);
        if (!got) {
            (void) cudaGetLastError();
            s.ok = 0;
            std::fprintf(stderr, "[ncx] NCX_MQA_R2: no memory for the query scratch (%d rows) on GPU %d, the prompt attention keeps the portable kernel\n", cap, dev);
            return false;
        }
        s.qx = static_cast<uint32_t*>(a); s.qs = static_cast<float*>(b); s.cap = cap;
        std::fprintf(stderr, "[ncx] RDNA2 one-wave Q8_0 MQA prefill active on GPU %d (query scratch %.1f MiB; calling dev %d)\n",
                     dev, (double) cap * ((HD / 2) * HEADS * 4 + 4) / 1048576.0, cur);
    }
    k_mqa_r2_q<<<T, 256, 0, st>>>(q, s.qx, s.qs, 0.0625f * 1.4426950408889634f);
    k_mqa_r2_q8<<<dim3(T, HEADS / G), CH, 0, st>>>(s.qx, s.qs, static_cast<const uint8_t*>(k_cache), static_cast<const uint8_t*>(v_cache), sparse_idx, topk, out, pos_start);
    return true;
}

// Opt-in split-K one-wave fdot2 Q8_0 decode/verify MQA (T=1..8, constant N_SPLITS=16 -> 0-ULP row-invariant T=1==T=2..8).
// Uses the same FP16 dot2 math as prefill k_mqa_r2_q8 (#12018); gated strictly behind NCX_MQA_DEC_R2=1 (default OFF).
__global__ void __launch_bounds__(CH) k_mqa_dec_r2_q8(
    const uint32_t* __restrict__ qx, const float* __restrict__ qs,
    const uint8_t* __restrict__ ck, const uint8_t* __restrict__ cv,
    const int32_t* __restrict__ sparse_idx, int topk,
    float* __restrict__ po, float* __restrict__ pml,
    int pos_start, int n_splits) {
#if NCX_MQA_R2_DEV
    __shared__ __align__(16) char kst[CH * KST];
    __shared__ __align__(16) uint32_t ps[CH / 2][G];
    __shared__ __align__(16) uint32_t vsc[NB][CH / 2];
    __shared__ __align__(16) int coff[CH];
    const int row = blockIdx.x, hg = blockIdx.y, sp_id = blockIdx.z, lane = threadIdx.x;
    const int kv_len = sparse_idx ? topk : (pos_start + row + 1);
    const int chunk = ((kv_len + n_splits - 1) / n_splits + 31) & ~31;
    const int i0 = sp_id * chunk;
    const int i1 = min(i0 + chunk, kv_len);
    const int32_t* sp = sparse_idx ? sparse_idx + (size_t) row * topk : nullptr;
    const u8x* qr = reinterpret_cast<const u8x*>(qx + (size_t) row * (HD / 2) * HEADS + hg * G);
    const float qdown = qs[row];
    float acc[G][8], lsum[G], mrun[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        lsum[h] = 0.0f; mrun[h] = -INFINITY;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[h][k] = 0.0f;
    }
#pragma unroll 1
    for (int c0 = i0; c0 < i1; c0 += CH) {
        const int c = c0 + lane;
        const int r = (c < i1) ? (sp ? sp[c] : c) : -1;
        const bool ok = (r >= 0);
        const int mine = ok ? r * ROW : 0;
        coff[lane] = mine;
        float ksf[NB];
        uint16_t* vh = reinterpret_cast<uint16_t*>(&vsc[0][0]);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            ksf[b] = (float) __builtin_bit_cast(_Float16, *reinterpret_cast<const uint16_t*>(ck + (size_t) mine + b * 34));
            vh[b * CH + lane] = *reinterpret_cast<const uint16_t*>(cv + (size_t) mine + b * 34);
        }
        wsync();
        const auto load_v = [&](int key) -> uint2 { return reinterpret_cast<const U2u*>(cv + (size_t) coff[key] + (lane >> 2) * 34 + 2 + (lane & 3) * 8)->v; };
        uint2 vn[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) vn[i] = load_v(i);
        {
            uint4 x[8][2];
            const int blk = lane & 7;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint8_t* src = ck + (size_t) coff[4 * i + (lane >> 3)] + blk * 34 + 2;
                x[i][0] = reinterpret_cast<const U4u*>(src)->v;
                x[i][1] = reinterpret_cast<const U4u*>(src + 16)->v;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint2* d = reinterpret_cast<uint2*>(kst + (4 * i + (lane >> 3)) * KST + blk * 32);
                d[0] = make_uint2(x[i][0].x, x[i][0].y); d[1] = make_uint2(x[i][0].z, x[i][0].w);
                d[2] = make_uint2(x[i][1].x, x[i][1].y); d[3] = make_uint2(x[i][1].z, x[i][1].w);
            }
        }
        wsync();
        float sc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) sc[h] = 0.0f;
        const char* kr = kst + lane * KST;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            float part[G];
#pragma unroll
            for (int h = 0; h < G; ++h) part[h] = 0.0f;
#pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                const uint2 kw = *reinterpret_cast<const uint2*>(kr + b * 32 + s * 8);
                h2 k[4];
                k[0] = codes(kw.x, kw.x, 0x0c010c00u); k[1] = codes(kw.x, kw.x, 0x0c030c02u);
                k[2] = codes(kw.y, kw.y, 0x0c010c00u); k[3] = codes(kw.y, kw.y, 0x0c030c02u);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const u8x qv = qr[(b * 16 + s * 4 + j) * 2];
#pragma unroll
                    for (int h = 0; h < G; ++h) part[h] = dot2(qv[h], k[j], part[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h] = fmaf(part[h], ksf[b], sc[h]);
        }
        float alpha[G];
        bool rescale = false;
        _Float16* ph = reinterpret_cast<_Float16*>(&ps[0][0]);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float s = ok ? sc[h] * qdown : -INFINITY;
            const float mnew = first(fmaxf(mrun[h], wmax(s)));
            const float a = mrun[h] == mnew ? 1.0f : exp2f(mrun[h] - mnew);
            const _Float16 p = ok ? (_Float16) exp2f(s - mnew) : (_Float16) 0.0f;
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
                for (int k = 0; k < 8; ++k) acc[h][k] *= alpha[h];
        }
        wsync();
        const auto pair = [&](int j, uint2 a, uint2 b) {
            const h2 vs = as_h2(vsc[lane >> 2][j]);
            h2 v[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t sel = 0x0c000c00u | (uint32_t) k | ((uint32_t) (4 + k) << 16);
                v[k] = codes(b.x, a.x, sel) * vs;
                v[4 + k] = codes(b.y, a.y, sel) * vs;
            }
            const uint4 pw0 = reinterpret_cast<const uint4*>(&ps[j][0])[0], pw1 = reinterpret_cast<const uint4*>(&ps[j][0])[1];
            const uint32_t p[G] = {pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w};
#pragma unroll
            for (int h = 0; h < G; ++h)
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[h][k] = dot2(p[h], v[k], acc[h][k]);
        };
#pragma unroll 1
        for (int j = 0; j < CH / 2; j += 2) {
            const uint2 a0 = vn[0], b0 = vn[1], a1 = vn[2], b1 = vn[3];
            if (j + 2 < CH / 2) {
#pragma unroll
                for (int i = 0; i < 4; ++i) vn[i] = load_v(2 * j + 4 + i);
            }
            pair(j, a0, b0);
            pair(j + 1, a1, b1);
        }
        wsync();
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int th = row * HEADS + hg * G + h;
        const float l = wsum(lsum[h]);
        float* dst = po + ((size_t) th * n_splits + sp_id) * HD + lane * 8;
        *reinterpret_cast<float4*>(dst) = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
        if (lane == 0) {
            const size_t mi = ((size_t) th * n_splits + sp_id) * 2;
            pml[mi] = mrun[h];
            pml[mi + 1] = l;
        }
    }
#else
    (void) qx; (void) qs; (void) ck; (void) cv; (void) sparse_idx; (void) topk; (void) po; (void) pml; (void) pos_start; (void) n_splits;
#endif
}

__global__ void __launch_bounds__(256) k_mqa_dec_r2_merge(
    const float* __restrict__ po, const float* __restrict__ pml,
    __nv_bfloat16* __restrict__ out, int n_splits) {
    const int th = blockIdx.x, d = threadIdx.x;
    float gm = -INFINITY;
    for (int s = 0; s < n_splits; ++s) gm = fmaxf(gm, pml[((size_t) th * n_splits + s) * 2]);
    float gs = 0.0f, ga = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float m = pml[((size_t) th * n_splits + s) * 2];
        const float l = pml[((size_t) th * n_splits + s) * 2 + 1];
        if (l > 0.0f) {
            const float w = exp2f(m - gm);
            gs = fmaf(l, w, gs);
            ga = fmaf(po[((size_t) th * n_splits + s) * HD + d], w, ga);
        }
    }
    out[(size_t) th * HD + d] = __float2bfloat16_rn(gs > 0.0f ? (ga / gs) : 0.0f);
}

static bool launch_decode_impl(
    const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
    const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
    float* split_out, float* split_ml,
    int pos_start, int T, int n_heads, cudaStream_t st) {
    static const bool dec_r2_on = std::getenv("NCX_MQA_DEC_R2") && std::atoi(std::getenv("NCX_MQA_DEC_R2")) != 0;
    if (!dec_r2_on || T < 1 || T > 8 || n_heads != HEADS || !split_out || !split_ml) return false;
    hipPointerAttribute_t at{};
    if (hipPointerGetAttributes(&at, k_cache) != hipSuccess) { (void) hipGetLastError(); return false; }
    const int dev = at.device;
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess || dev < 0 || dev > 15) return false;
    Scratch& s = scratch(dev);
    if (s.ok < 0) s.ok = device_ok(dev) ? 1 : 0;
    if (s.ok != 1) return false;
    if (T > s.cap) {
        if (cur != dev) (void) hipSetDevice(dev);
        if (s.qx) cudaFree(s.qx);
        if (s.qs) cudaFree(s.qs);
        s.qx = nullptr; s.qs = nullptr; s.cap = 0;
        const int cap = (T + 1023) & ~1023;
        void *a = nullptr, *b = nullptr;
        const bool got = cudaMalloc(&a, (size_t) cap * (HD / 2) * HEADS * 4) == cudaSuccess && cudaMalloc(&b, (size_t) cap * 4) == cudaSuccess;
        if (!got && a) cudaFree(a);
        if (cur != dev) (void) hipSetDevice(cur);
        if (!got) { (void) cudaGetLastError(); s.ok = 0; return false; }
        s.qx = static_cast<uint32_t*>(a); s.qs = static_cast<float*>(b); s.cap = cap;
    }
    constexpr int N_SPLITS = 16;
    k_mqa_r2_q<<<T, 256, 0, st>>>(q, s.qx, s.qs, 0.0625f * 1.4426950408889634f);
    k_mqa_dec_r2_q8<<<dim3(T, HEADS / G, N_SPLITS), CH, 0, st>>>(
        s.qx, s.qs, static_cast<const uint8_t*>(k_cache), static_cast<const uint8_t*>(v_cache),
        sparse_idx, topk, split_out, split_ml, pos_start, N_SPLITS);
    k_mqa_dec_r2_merge<<<T * HEADS, HD, 0, st>>>(split_out, split_ml, out, N_SPLITS);
    return true;
}

}  // namespace mqar2
}  // namespace ncx
#endif  // STRATA_USE_HIP
