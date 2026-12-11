// engine/src/q4lite/q4_qsa_tc_bw.cu
//
// Strata-native Blackwell sm_120 GQA-16 Tensor-Core QSA Prompt Attention.
// Pairs 2 adjacent query tokens (8 GQA heads each = 16 real rows = 1 full m16n8k16 M-tile)
// with an in-CTA streaming two-pointer merge over their ascending selected KV cell lists,
// cp.async.cg KV staging, 2 CTAs/SM occupancy, and fused FP32 sigmoid output gating.

#include "q4_qsa_tc_bw.hpp"
#include "q4_attn.hpp"

#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace strata::q4lite::gpu {

#if defined(STRATA_USE_HIP)

bool bw_qsa_prompt_tc_gqa16(const float*, const strata::kernels::QsaAttnPools&, int, const int32_t*, const int32_t*,
                            int64_t, const strata::kernels::QsaShapes&, int, const float*, float*, bool, cudaStream_t) {
    return false;
}

#else

namespace K = strata::kernels;

namespace {

constexpr int HD = 256;
constexpr int G = 8;              // Qwen4 GQA group: 16 Q heads / 2 KV heads = 8
constexpr int CH = 32;            // merged unique KV cells per chunk
constexpr int THREADS = 128;      // 4 warps
constexpr int QS = HD + 8;        // 264 halves: 16B aligned, bank-conflict-free

__device__ __forceinline__ unsigned saddr(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void cp16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(src));
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void cp_wait0() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)c; (void)a; (void)b; __trap();
#endif
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ float ex2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint4 fp8_to_h8(const int8_t* codes, const uint16_t* scales, long long r, int pc) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(codes + r * HD) + pc);
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__) && __CUDA_ARCH__ >= 890
    const __half sc_h = __ushort_as_half(__ldg(scales + r * 4 + (pc >> 3)));
    const __half2 sc2 = __half2half2(sc_h);
    const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
    uint4 o;
    __half2* h = reinterpret_cast<__half2*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        h[j] = __hmul2(K::kv_fp8x2_to_half2(pairs[j]), sc2);
    }
    return o;
#else
    const float sc = __half2float(__ushort_as_half(__ldg(scales + r * 4 + (pc >> 3))));
    const uint8_t* c = reinterpret_cast<const uint8_t*>(&raw);
    uint4 o;
    __half2* h = reinterpret_cast<__half2*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        h[j] = __floats2half2_rn(K::kv_fp8_to_f32(c[2 * j]) * sc, K::kv_fp8_to_f32(c[2 * j + 1]) * sc);
    }
    return o;
#endif
}

// KV_MODE: 0 = FP16, 1 = INT8 (per-64 fp16 scales), 2 = FP8 E4M3 (decoded to fp16 during gather)
// HI_LO=true overlays K and V for FP16/FP8 to stay <= 37 KiB SMEM (2 CTAs/SM on sm_120).
template <int KV_MODE, bool HI_LO>
struct Gqa16Smem {
    static constexpr bool IS_I8 = (KV_MODE == 1);
    static constexpr bool OVERLAY_KV = (!IS_I8 && HI_LO);
    static constexpr int KV_STRIDE = IS_I8 ? (HD + 16) : (HD + 8);
    using Elem = typename std::conditional<IS_I8, int8_t, __half>::type;

    alignas(16) __half qh[16][QS];
    alignas(16) __half ql[HI_LO ? 16 : 1][QS];

    struct SepKV {
        alignas(16) Elem k[CH][KV_STRIDE];
        alignas(16) Elem v[CH][KV_STRIDE];
    };
    struct OvlKV {
        union {
            alignas(16) Elem k[CH][KV_STRIDE];
            alignas(16) Elem v[CH][KV_STRIDE];
        };
    };
    typename std::conditional<OVERLAY_KV, OvlKV, SepKV>::type kv;

    float ks[IS_I8 ? CH : 1][4];
    float vs[IS_I8 ? CH : 1][4];
    float s[16][CH + 1];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    float qmax[2][4];
    long long row[CH];
    int cell[CH];
    int cnt;
    uint32_t m0;
    uint32_t m1;
};

template <int KV_MODE, bool GATE, bool HI_LO>
__global__ void __launch_bounds__(THREADS, 2)
k_bw_qsa_gqa16_tc(const float* __restrict__ q, K::QsaAttnPools p, const int32_t* __restrict__ ids,
                  const int32_t* __restrict__ steps, int n_q, int n_kv_heads, int page_size,
                  int cap, const float* __restrict__ q_proj, float* __restrict__ out) {
    using Sm = Gqa16Smem<KV_MODE, HI_LO>;
    constexpr bool IS_I8 = Sm::IS_I8;
    constexpr bool OVERLAY_KV = Sm::OVERLAY_KV;
    constexpr float kScaleLog2 = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)

    __shared__ Sm S;

    const int pair = (int)gridDim.x - 1 - (int)blockIdx.x;      // longest causal pairs launch first
    const int kvh = (int)blockIdx.y;
    const int q0 = pair * 2;
    const int q1 = q0 + 1;
    const bool has1 = (q1 < n_q);
    const int n_head = n_kv_heads * G;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int n0 = __ldg(steps + (size_t)q0 * K::kStepCount + K::kStepWidth);
    const int n1 = has1 ? __ldg(steps + (size_t)q1 * K::kStepCount + K::kStepWidth) : 0;
    const int32_t* ids0 = ids + (size_t)q0 * cap;
    const int32_t* ids1 = has1 ? (ids + (size_t)q1 * cap) : ids0;

    // 1. Load Q for both tokens into S.qh (and S.ql when HI_LO)
    float qdown0 = kScaleLog2, qdown1 = kScaleLog2;
    if constexpr (HI_LO) {
        // Compute per-token max abs over each token's 8 GQA heads (2048 floats)
        float m0 = 0.0f, m1 = 0.0f;
        const float* qb0 = q + ((size_t)q0 * n_head + kvh * G) * HD;
        const float* qb1 = has1 ? (q + ((size_t)q1 * n_head + kvh * G) * HD) : nullptr;
        for (int i = t; i < G * (HD / 4); i += THREADS) {
            const float4 v0 = __ldg(reinterpret_cast<const float4*>(qb0) + i);
            m0 = fmaxf(m0, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
            if (has1) {
                const float4 v1 = __ldg(reinterpret_cast<const float4*>(qb1) + i);
                m1 = fmaxf(m1, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
        }
        if (lane == 0) { S.qmax[0][warp] = m0; S.qmax[1][warp] = m1; }
        __syncthreads();
        m0 = fmaxf(fmaxf(S.qmax[0][0], S.qmax[0][1]), fmaxf(S.qmax[0][2], S.qmax[0][3]));
        m1 = fmaxf(fmaxf(S.qmax[1][0], S.qmax[1][1]), fmaxf(S.qmax[1][2], S.qmax[1][3]));
        int qe0 = 0, qe1 = 0;
        if (m0 > 0.0f) frexpf(m0, &qe0);
        if (m1 > 0.0f) frexpf(m1, &qe1);
        const float qup0 = ldexpf(1.0f, 14 - qe0);
        const float qup1 = ldexpf(1.0f, 14 - qe1);
        qdown0 = ldexpf(kScaleLog2, qe0 - 14);
        qdown1 = ldexpf(kScaleLog2, qe1 - 14);

        for (int i = t; i < 16 * (HD / 4); i += THREADS) {
            const int r = i / (HD / 4);
            const int d = (i % (HD / 4)) * 4;
            const bool is_t1 = (r >= 8);
            const int h = r & 7;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float qup = is_t1 ? qup1 : qup0;
            if (!is_t1) {
                v = __ldg(reinterpret_cast<const float4*>(qb0 + h * HD + d));
            } else if (has1) {
                v = __ldg(reinterpret_cast<const float4*>(qb1 + h * HD + d));
            }
            const float x0 = v.x * qup, x1 = v.y * qup, x2 = v.z * qup, x3 = v.w * qup;
            const __half2 h01 = __floats2half2_rn(x0, x1);
            const __half2 h23 = __floats2half2_rn(x2, x3);
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            const __half2 l01 = __floats2half2_rn(x0 - f01.x, x1 - f01.y);
            const __half2 l23 = __floats2half2_rn(x2 - f23.x, x3 - f23.y);
            *reinterpret_cast<__half2*>(&S.qh[r][d])     = h01;
            *reinterpret_cast<__half2*>(&S.qh[r][d + 2]) = h23;
            *reinterpret_cast<__half2*>(&S.ql[r][d])     = l01;
            *reinterpret_cast<__half2*>(&S.ql[r][d + 2]) = l23;
        }
    } else {
        const float* qb0 = q + ((size_t)q0 * n_head + kvh * G) * HD;
        const float* qb1 = has1 ? (q + ((size_t)q1 * n_head + kvh * G) * HD) : nullptr;
        for (int i = t; i < 16 * (HD / 4); i += THREADS) {
            const int r = i / (HD / 4);
            const int d = (i % (HD / 4)) * 4;
            const bool is_t1 = (r >= 8);
            const int h = r & 7;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (!is_t1) {
                v = __ldg(reinterpret_cast<const float4*>(qb0 + h * HD + d));
            } else if (has1) {
                v = __ldg(reinterpret_cast<const float4*>(qb1 + h * HD + d));
            }
            *reinterpret_cast<__half2*>(&S.qh[r][d])     = __floats2half2_rn(v.x, v.y);
            *reinterpret_cast<__half2*>(&S.qh[r][d + 2]) = __floats2half2_rn(v.z, v.w);
        }
    }

    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    auto stage_k = [&]() {
        if constexpr (KV_MODE == 0) {
            // FP16 K: 16B cp.async.cg (32 rows * 32 pieces = 1024 pieces / 128 threads = 8/thread)
            for (int i = t; i < CH * (HD / 8); i += THREADS) {
                const int c = i / (HD / 8), pc = i % (HD / 8);
                const long long r = S.row[c];
                void* dst = &S.kv.k[c][pc * 8];
                if (r >= 0) cp16_cg(dst, p.k_pool + r * HD + pc * 8);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        } else if constexpr (KV_MODE == 1) {
            // INT8 K: 16B cp.async.cg (32 rows * 16 pieces = 512 pieces / 128 threads = 4/thread)
            for (int i = t; i < CH * (HD / 16); i += THREADS) {
                const int c = i / (HD / 16), pc = i % (HD / 16);
                const long long r = S.row[c];
                void* dst = &S.kv.k[c][pc * 16];
                if (r >= 0) cp16_cg(dst, p.k_q + r * HD + pc * 16);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
            const int c = t >> 2, g = t & 3;
            const long long r = S.row[c];
            S.ks[c][g] = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * 4 + g))) : 0.0f;
        } else {
            // FP8 K: decode E4M3 -> FP16 into S.kv.k
            for (int i = t; i < CH * (HD / 8); i += THREADS) {
                const int c = i / (HD / 8), pc = i % (HD / 8);
                const long long r = S.row[c];
                *reinterpret_cast<uint4*>(&S.kv.k[c][pc * 8]) =
                    r >= 0 ? fp8_to_h8(p.k_q, p.k_scale, r, pc) : make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto stage_v = [&]() {
        if constexpr (KV_MODE == 0) {
            for (int i = t; i < CH * (HD / 8); i += THREADS) {
                const int c = i / (HD / 8), pc = i % (HD / 8);
                const long long r = S.row[c];
                void* dst = &S.kv.v[c][pc * 8];
                if (r >= 0) cp16_cg(dst, p.v_pool + r * HD + pc * 8);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        } else if constexpr (KV_MODE == 1) {
            for (int i = t; i < CH * (HD / 16); i += THREADS) {
                const int c = i / (HD / 16), pc = i % (HD / 16);
                const long long r = S.row[c];
                void* dst = &S.kv.v[c][pc * 16];
                if (r >= 0) cp16_cg(dst, p.v_q + r * HD + pc * 16);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
            const int c = t >> 2, g = t & 3;
            const long long r = S.row[c];
            S.vs[c][g] = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * 4 + g))) : 0.0f;
        } else {
            for (int i = t; i < CH * (HD / 8); i += THREADS) {
                const int c = i / (HD / 8), pc = i % (HD / 8);
                const long long r = S.row[c];
                *reinterpret_cast<uint4*>(&S.kv.v[c][pc * 8]) =
                    r >= 0 ? fp8_to_h8(p.v_q, p.v_scale, r, pc) : make_uint4(0, 0, 0, 0);
            }
        }
    };

    // 2. Streaming two-pointer merge over ascending ids0[0..n0) and ids1[0..n1)
    int p0 = 0, p1 = 0;
    while (true) {
        __syncthreads();
        if (t == 0) {
            int cnt = 0;
            uint32_t bm0 = 0u, bm1 = 0u;
            while (cnt < CH && (p0 < n0 || p1 < n1)) {
                const int c0 = (p0 < n0) ? __ldg(ids0 + p0) : 0x7fffffff;
                const int c1 = (p1 < n1) ? __ldg(ids1 + p1) : 0x7fffffff;
                const int cm = c0 < c1 ? c0 : c1;
                S.cell[cnt] = cm;
                if (c0 == cm) { bm0 |= (1u << cnt); ++p0; }
                if (c1 == cm) { bm1 |= (1u << cnt); ++p1; }
                ++cnt;
            }
            S.cnt = cnt;
            S.m0 = bm0;
            S.m1 = bm1;
        }
        __syncthreads();
        const int cnt = S.cnt;
        if (cnt == 0) break;
        const uint32_t bm0 = S.m0;
        const uint32_t bm1 = S.m1;

        if (t < CH) {
            long long r = -1;
            if (t < cnt) {
                const int cell = S.cell[t];
                const long long page = (long long)__ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[t] = r;
        }
        __syncthreads();

        // Stage K (and overlap V with QK when K & V are separate buffers)
        stage_k();
        if constexpr (KV_MODE == 0 || KV_MODE == 1) cp_commit();
        if constexpr (KV_MODE == 0 || KV_MODE == 1) cp_wait0();
        __syncthreads();

        if constexpr (!OVERLAY_KV) {
            stage_v();
            if constexpr (KV_MODE == 0 || KV_MODE == 1) cp_commit();
        }

        // 3. QK^T via mma.sync.aligned.m16n8k16 (4 warps x 8 cells = 32 cells, all 16 M-rows real!)
        {
            const int cb = warp * 8;
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (IS_I8) {
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float tg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const int k0 = (g * 4 + kk) * 16;
                        uint32_t ah[4], b[2];
                        ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                        ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                        ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                        ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]));
                        mma16816(tg, ah, b);
                        if constexpr (HI_LO) {
                            uint32_t al[4];
                            al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                            al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                            al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                            al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                            mma16816(tg, al, b);
                        }
                    }
                    const float s0 = S.ks[cb + 2 * tig][g], s1 = S.ks[cb + 2 * tig + 1][g];
                    sc[0] = fmaf(tg[0], s0, sc[0]);
                    sc[1] = fmaf(tg[1], s1, sc[1]);
                    sc[2] = fmaf(tg[2], s0, sc[2]);
                    sc[3] = fmaf(tg[3], s1, sc[3]);
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < 16; ++kk) {
                    const int k0 = kk * 16;
                    uint32_t ah[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                    b[0] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]);
                    mma16816(sc, ah, b);
                    if constexpr (HI_LO) {
                        uint32_t al[4];
                        al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                        al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                        al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                        al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                        mma16816(sc, al, b);
                    }
                }
            }
            const int c = cb + 2 * tig;
            S.s[gid][c]         = (bm0 & (1u << c))       ? sc[0] * qdown0 : -INFINITY;
            S.s[gid][c + 1]     = (bm0 & (1u << (c + 1))) ? sc[1] * qdown0 : -INFINITY;
            S.s[gid + 8][c]     = (bm1 & (1u << c))       ? sc[2] * qdown1 : -INFINITY;
            S.s[gid + 8][c + 1] = (bm1 & (1u << (c + 1))) ? sc[3] * qdown1 : -INFINITY;
        }
        __syncthreads();

        // When K and V share SMEM (FP16/FP8 HI_LO), issue V cp.async NOW to overlap with online softmax!
        if constexpr (OVERLAY_KV) {
            stage_v();
            if constexpr (KV_MODE == 0) cp_commit();
        }

        // 4. Online softmax across 16 rows x 32 cells (8 threads per row)
        {
            const int r = t >> 3;
            const int sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x[j] = S.s[r][sub * 4 + j];
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float e = 0.0f;
                if (x[j] != -INFINITY) {
                    if constexpr (HI_LO) e = exp2f(x[j] - m_new);
                    else e = ex2_fast(x[j] - m_new);
                }
                S.s[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                float a = 0.0f;
                if (m_old != -INFINITY) {
                    if constexpr (HI_LO) a = exp2f(m_old - m_new);
                    else a = ex2_fast(m_old - m_new);
                }
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        if constexpr (KV_MODE == 0 || KV_MODE == 1) cp_wait0();
        __syncthreads();

        // 5. P * V via mma.sync.aligned.m16n8k16 (warp w owns dims [64w .. 64w + 63] = 8 n-tiles)
        {
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;

            float vup = 1.0f, vdown = 1.0f;
            if constexpr (IS_I8) {
                float vmax = fabsf(S.vs[lane][warp]);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
                vup = vmax > 0.0f ? (16384.0f / vmax) : 0.0f;
                vdown = vmax * (1.0f / 16384.0f);
            } else if constexpr (HI_LO) {
                vup = 16384.0f;
                vdown = 1.0f / 16384.0f;
            }

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = IS_I8 ? (S.vs[cA][warp] * vup) : vup;
                const float w1 = IS_I8 ? (S.vs[cA + 1][warp] * vup) : vup;
                const float w2 = IS_I8 ? (S.vs[cB][warp] * vup) : vup;
                const float w3 = IS_I8 ? (S.vs[cB + 1][warp] * vup) : vup;

                const float p00 = S.s[gid][cA] * w0,     p01 = S.s[gid][cA + 1] * w1;
                const float p10 = S.s[gid + 8][cA] * w0, p11 = S.s[gid + 8][cA + 1] * w1;
                const float p02 = S.s[gid][cB] * w2,     p03 = S.s[gid][cB + 1] * w3;
                const float p12 = S.s[gid + 8][cB] * w2, p13 = S.s[gid + 8][cB + 1] * w3;

                uint32_t ah[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);

                uint32_t al[4];
                if constexpr (HI_LO) {
                    const __half2* hp = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(hp[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(hp[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(hp[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(hp[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }

#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = warp * 64 + j * 8 + gid;
                    uint32_t b[2];
                    if constexpr (IS_I8) {
                        const uint32_t x0 = (uint8_t)S.kv.v[cA][d] | ((uint32_t)(uint8_t)S.kv.v[cA + 1][d] << 8);
                        const uint32_t x1 = (uint8_t)S.kv.v[cB][d] | ((uint32_t)(uint8_t)S.kv.v[cB + 1][d] << 8);
                        b[0] = i8x2_to_h2(x0);
                        b[1] = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.kv.v[cA][d], S.kv.v[cA + 1][d]);
                        const __half2 h1 = __halves2half2(S.kv.v[cB][d], S.kv.v[cB + 1][d]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    mma16816(tmp[j], ah, b);
                    if constexpr (HI_LO) mma16816(tmp[j], al, b);
                }
            }

            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
    }

    // 6. Normalize & store (with optional fused FP32 sigmoid output gate)
    const float inv0 = S.lsum[gid] > 0.0f ? (1.0f / S.lsum[gid]) : 0.0f;
    const float inv1 = (has1 && S.lsum[gid + 8] > 0.0f) ? (1.0f / S.lsum[gid + 8]) : 0.0f;
    const int h_global = kvh * G + gid;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        {
            const size_t at0 = ((size_t)q0 * n_head + h_global) * HD + d;
            float o0 = acc[j][0] * inv0;
            float o1 = acc[j][1] * inv0;
            if constexpr (GATE) {
                const size_t gat0 = ((size_t)q0 * n_head + h_global) * (2 * HD) + HD + d;
                const float2 g0 = *reinterpret_cast<const float2*>(q_proj + gat0);
                o0 *= (1.0f / (1.0f + expf(-g0.x)));
                o1 *= (1.0f / (1.0f + expf(-g0.y)));
            }
            *reinterpret_cast<float2*>(out + at0) = make_float2(o0, o1);
        }
        if (has1) {
            const size_t at1 = ((size_t)q1 * n_head + h_global) * HD + d;
            float o2 = acc[j][2] * inv1;
            float o3 = acc[j][3] * inv1;
            if constexpr (GATE) {
                const size_t gat1 = ((size_t)q1 * n_head + h_global) * (2 * HD) + HD + d;
                const float2 g1 = *reinterpret_cast<const float2*>(q_proj + gat1);
                o2 *= (1.0f / (1.0f + expf(-g1.x)));
                o3 *= (1.0f / (1.0f + expf(-g1.y)));
            }
            *reinterpret_cast<float2*>(out + at1) = make_float2(o2, o3);
        }
    }
}

template <int KV_MODE, bool GATE, bool HI_LO>
bool launch_gqa16(const float* q, const K::QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                  int n_q, const K::QsaShapes& s, int cap, const float* q_proj, float* out, cudaStream_t st) {
    const unsigned pairs = static_cast<unsigned>((n_q + 1) / 2);
    k_bw_qsa_gqa16_tc<KV_MODE, GATE, HI_LO>
        <<<dim3(pairs, static_cast<unsigned>(s.n_head_kv)), THREADS, 0, st>>>(
            q, pools, ids, steps, n_q, static_cast<int>(s.n_head_kv), static_cast<int>(s.page_size),
            cap, q_proj, out);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool bw_qsa_prompt_tc_gqa16(const float* q,
                            const K::QsaAttnPools& pools,
                            int kv_fmt,
                            const int32_t* ids,
                            const int32_t* steps,
                            int64_t cap,
                            const K::QsaShapes& s,
                            int n_q,
                            const float* q_proj,
                            float* attn_or_out,
                            bool exact_hilo,
                            cudaStream_t stream) {
    if (n_q < 2 || !q || !ids || !steps || !pools.page_table || !attn_or_out) return false;
    if (s.head_dim != HD || s.n_head != (int64_t)G * s.n_head_kv || cap <= 0) return false;

    int kv_mode = -1;
    if (kv_fmt == kKvFp16) {
        if (!pools.k_pool || !pools.v_pool) return false;
        kv_mode = 0;
    } else if (kv_fmt == kKvInt8) {
        if (!pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        kv_mode = 1;
    } else if (kv_fmt == kKvFp8) {
        if (!pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        kv_mode = 2;
    } else {
        return false;
    }

    const bool gate = (q_proj != nullptr);
    if (kv_mode == 0) {
        if (gate) return exact_hilo ? launch_gqa16<0, true, true>(q, pools, ids, steps, n_q, s, (int)cap, q_proj, attn_or_out, stream)
                                    : launch_gqa16<0, true, false>(q, pools, ids, steps, n_q, s, (int)cap, q_proj, attn_or_out, stream);
        return exact_hilo ? launch_gqa16<0, false, true>(q, pools, ids, steps, n_q, s, (int)cap, nullptr, attn_or_out, stream)
                          : launch_gqa16<0, false, false>(q, pools, ids, steps, n_q, s, (int)cap, nullptr, attn_or_out, stream);
    } else if (kv_mode == 1) {
        if (gate) return exact_hilo ? launch_gqa16<1, true, true>(q, pools, ids, steps, n_q, s, (int)cap, q_proj, attn_or_out, stream)
                                    : launch_gqa16<1, true, false>(q, pools, ids, steps, n_q, s, (int)cap, q_proj, attn_or_out, stream);
        return exact_hilo ? launch_gqa16<1, false, true>(q, pools, ids, steps, n_q, s, (int)cap, nullptr, attn_or_out, stream)
                          : launch_gqa16<1, false, false>(q, pools, ids, steps, n_q, s, (int)cap, nullptr, attn_or_out, stream);
    } else {
        if (gate) return exact_hilo ? launch_gqa16<2, true, true>(q, pools, ids, steps, n_q, s, (int)cap, q_proj, attn_or_out, stream)
                                    : launch_gqa16<2, true, false>(q, pools, ids, steps, n_q, s, (int)cap, q_proj, attn_or_out, stream);
        return exact_hilo ? launch_gqa16<2, false, true>(q, pools, ids, steps, n_q, s, (int)cap, nullptr, attn_or_out, stream)
                          : launch_gqa16<2, false, false>(q, pools, ids, steps, n_q, s, (int)cap, nullptr, attn_or_out, stream);
    }
}

#endif

}  // namespace strata::q4lite::gpu
