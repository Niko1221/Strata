// Strata's own prompt GEMM for the Xing4.0-29B-A4B GGUF engine (clean-room: written from FORMAT-SPEC.md, act_format.hpp
// (rule E) and the call contracts of prompt_gemm.hpp; no third-party kernel source was read).
//
// Shape of the computation. For each weight matrix z (w_rows x w_cols, in GGUF Q4_K / Q6_K / Q8_0 / IQ4_XS blocks, read in
// place and never past its end) and each activation row r in [bounds[z], bounds[z+1]):
//     dst[ids[r] * ld_dst + j] = sum over the 32-value activation blocks b of
//         Q8_0 : d_w * d_a * isum_b
//         Q4_K : (d * sc_j) * d_a * isum_b  -  (dmin * m_j) * s_a           (j = the 32-value sub-block)
//         Q6_K : d_a * ( (d * sc_lo) * isum_lo + (d * sc_hi) * isum_hi )     (two 16-value halves)
//         IQ4_XS: (d * (ls - 32)) * d_a * isum_b                           (one 32-value sub-block)
// with isum the EXACT int32 sum of weight-quant x activation-quant over the block (int8 tensor-core mma on sm_80+,
// dp4a on sm_61..sm_79), and the float scales applied in fp32 in one fixed order (block 0, 1, 2, ...): every output
// element runs the same instruction sequence whatever tile, configuration, path or batch it lands in, so a row's bits
// do not depend on its batch-mates.
//
// Tile: BM weight rows x BN activation rows; each CTA walks K in stages of 256 values (8 activation blocks), staging
//  - the weight rows' raw GGUF bytes into shared memory (Q4_K / Q6_K as they are, Q8_0 re-packed so that each block's
//    quants are 4-byte aligned), plus per-(row, block) float factors decoded from the block headers,
//  - the activation rows' blocks (d, s, 32 quants) into shared memory.
// The mma fragments are then built from the shared copies (nibble / 6-bit expansion happens in registers).
#include "prompt_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <type_traits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "own/act_format.hpp"
#include "own/iq4_xs.cuh"

namespace strata::xing4_0::pgemm {

namespace {

using own::ActBlock;

/// STRATA_XING4_PGEMM_PROFILE: each launch records a start/end event on the caller's stream; `profile_dump` reads
/// them later. Recording never synchronises, so the pipeline of a prefill chunk is unchanged while it runs.
struct ProfEv {
    cudaEvent_t a;
    cudaEvent_t b;
};

std::mutex g_prof_mu;
std::vector<ProfEv> g_prof_ev;

bool prof_on() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_XING4_PGEMM_PROFILE");
        return e != nullptr && *e != 0 && *e != '0';
    }();
    return v;
}

constexpr int kStageBlocks = 8;   // activation blocks (32 values) per stage
constexpr int kActWords = 10;     // words per activation block: d, s, 8 quant words
constexpr int kAsw = 84;          // activation row stride in shared words (8 blocks x 10 + 4: conflict-free fragments)

constexpr __host__ __device__ int kBlockBytes(int type) {
    return type == kTypeQ8_0 ? 34 : (type == kTypeQ4_K ? 144 : (type == kTypeQ6_K ? 210 : 136));
}
constexpr __host__ __device__ int kBlockElems(int type) { return type == kTypeQ8_0 ? 32 : 256; }
// bytes of one stage of one weight row, and the shared row stride in words
constexpr __host__ __device__ int kStageBytes(int type) {
    return type == kTypeQ8_0 ? 8 * 34 : (type == kTypeQ4_K ? 144 : (type == kTypeQ6_K ? 210 : 136));
}
constexpr __host__ __device__ int kWsw(int type) {
    return type == kTypeQ8_0 ? 68 : (type == kTypeQ4_K ? 36 : (type == kTypeQ6_K ? 60 : 34));
}

struct Params {
    const std::uint8_t* w;
    std::int64_t w_rows;
    std::int64_t row_bytes;
    std::size_t expert_bytes;
    int kb_total;               // K / 32
    const std::uint8_t* xq;
    std::int64_t act_row_bytes;
    const std::int32_t* bounds;
    const std::int32_t* ids;
    float* dst;
    std::int64_t ld_dst;
};

__device__ __forceinline__ std::uint32_t ld16(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(p));
}

__device__ __forceinline__ int dp4a_(std::uint32_t a, std::uint32_t b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
#else
    for (int i = 0; i < 4; ++i)
        c += static_cast<int>(static_cast<std::int8_t>(a >> (8 * i))) * static_cast<int>(static_cast<std::int8_t>(b >> (8 * i)));
    return c;
#endif
}

/// The 4 weight quants (as int8x4) of block `kb`, values 4*widx..4*widx+3, from the shared row `wr`.
template <int TYPE>
__device__ __forceinline__ std::uint32_t wword(const std::uint32_t* wr, int kb, int widx) {
    if constexpr (TYPE == kTypeQ8_0) {
        const int off = kb * 34 + 2 + 4 * widx;   // byte offset in the raw row-stage; even blocks start 2 bytes into a word
        return __funnelshift_r(wr[off >> 2], wr[(off >> 2) + 1], (off & 2) << 3);
    } else if constexpr (TYPE == kTypeQ4_K) {
        const std::uint32_t raw = wr[4 + 8 * (kb >> 1) + widx];
        return (raw >> (4 * (kb & 1))) & 0x0f0f0f0fu;
    } else if constexpr (TYPE == kTypeQ6_K) {
        const int n = kb >> 2, p = kb & 3, h = widx >> 2, t = widx & 3;
        const std::uint32_t ql = wr[16 * n + 8 * (p & 1) + 4 * h + t];
        const std::uint32_t qh = wr[32 + 8 * n + 4 * h + t];
        const std::uint32_t v = ((ql >> (4 * (p >> 1))) & 0x0f0f0f0fu) | (((qh >> (2 * p)) & 0x03030303u) << 4);
        return __vsub4(v, 0x20202020u);
    } else {
        const std::uint32_t raw = wr[2 + 4 * kb + (widx & 3)];
        return own::iq4_xs::lookup((raw >> (4 * (widx >> 2))) & 0x0f0f0f0fu);
    }
}

/// One block's contribution to one output element. The only place the float scales are applied.
template <int TYPE>
__device__ __forceinline__ void elem(float& F, int isum, float f1, float f2, float da, float sa) {
    const float p = __fmul_rn(f1, da);
    F = __fmaf_rn(__int2float_rn(isum), p, F);
    if constexpr (TYPE == kTypeQ4_K) F = __fmaf_rn(-f2, sa, F);
}
/// Q6_K: one 16-value half.
__device__ __forceinline__ void elem6(float& F, int isum, float f1, float da) {
    F = __fmaf_rn(__int2float_rn(isum), __fmul_rn(f1, da), F);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_k32(int (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}
__device__ __forceinline__ void mma_k16(int (&c)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}
#endif

template <int TYPE, int BM, int BN>
struct Smem {
    static constexpr int words_w = BM * kWsw(TYPE);
    static constexpr int words_a = BN * kAsw;
    static constexpr std::size_t bytes = 4u * (words_w + words_a) + 8u * kStageBlocks * BM;
};

template <int TYPE, int BM, int BN, int WM, int WN, bool MMA>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32)
pg_kernel(const Params p) {
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    constexpr int WSW = kWsw(TYPE);
    constexpr int SB = kStageBytes(TYPE);
    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::uint32_t* sW = reinterpret_cast<std::uint32_t*>(smem_raw);   // raw GGUF words of BM row-stages
    std::uint32_t* sA = sW + BM * WSW;                                 // raw activation words of BN row-stages (kActWords per block)
    float2* sWf = reinterpret_cast<float2*>(sA + BN * kAsw);           // [kb][BM] weight factors

    const int z = blockIdx.z;
    const int row0 = p.bounds[z];
    const int rows = p.bounds[z + 1] - row0;
    const int tok0 = blockIdx.y * BN;
    if (tok0 >= rows) return;
    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;

    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int wm = wid / (BN / WN), wn = wid % (BN / WN);
    const std::uint8_t* wbase = p.w + static_cast<std::size_t>(z) * p.expert_bytes;
    const std::uint8_t* xbase = p.xq + static_cast<std::int64_t>(row0 + tok0) * p.act_row_bytes;

    constexpr int NACC = WM * WN / 32;
    float F[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) F[i] = 0.f;

    const int nstage = (p.kb_total + kStageBlocks - 1) / kStageBlocks;

    // The global -> shared staging runs one stage ahead: `fetch(kt)` loads the stage's raw words into registers (issued
    // before the integer products of the previous stage, so their latency hides behind them), `commit(kt)` stores them
    // unchanged. Full stages (8 blocks, every stage but the last of a Q8_0 row whose K is not a multiple of 256) use
    // compile-time row lengths.
    constexpr int NUW = TYPE == kTypeQ8_0 ? 68 : (TYPE == kTypeQ4_K ? 36 : (TYPE == kTypeQ6_K ? 53 : 34));
    constexpr int ITW = (BM * NUW + NT - 1) / NT;
    constexpr int ITA = (BN * kStageBlocks * kActWords + NT - 1) / NT;
    std::uint32_t pw[ITW], pa[ITA];
    const auto fetch = [&](auto full, int kt_, int nb_) {
        constexpr bool FULL = decltype(full)::value;
        const int nu = FULL ? NUW : (nb_ * 17 + 1) >> 1;     // only Q8_0 has a short stage
        const int nh = FULL ? 2 * NUW : nb_ * 17;
        const int nhr = TYPE == kTypeQ6_K ? 105 : (TYPE == kTypeQ4_K ? 72 : nh);   // halfwords in a row-stage
#pragma unroll
        for (int i = 0; i < ITW; ++i) {
            const int u = tid + i * NT;
            std::uint32_t v = 0;
            if (u < BM * nu) {
                const int row = u / nu, w = u - row * nu;
                const std::int64_t jr = j0 + row;
                if (jr < p.w_rows) {
                    const std::uint8_t* ptr = wbase + jr * p.row_bytes + static_cast<std::int64_t>(kt_) * SB + 4 * w;
                    if (2 * w + 1 < nhr) {
                        if (reinterpret_cast<std::uintptr_t>(ptr) & 3) v = ld16(ptr) | (ld16(ptr + 2) << 16);
                        else v = *reinterpret_cast<const std::uint32_t*>(ptr);
                    } else {
                        v = ld16(ptr);
                    }
                }
            }
            pw[i] = v;
        }
        const int nw = FULL ? kStageBlocks * kActWords : nb_ * kActWords;
#pragma unroll
        for (int i = 0; i < ITA; ++i) {
            const int u = tid + i * NT;
            std::uint32_t v = 0;
            if (u < BN * nw) {
                const int tk = u / nw, wi = u - tk * nw;
                if (tok0 + tk < rows)
                    v = *reinterpret_cast<const std::uint32_t*>(xbase + static_cast<std::int64_t>(tk) * p.act_row_bytes +
                                                                 static_cast<std::int64_t>(kt_) * (kStageBlocks * 40) + 4 * wi);
            }
            pa[i] = v;
        }
    };
    const auto commit = [&](auto full, int nb_) {
        constexpr bool FULL = decltype(full)::value;
        const int nu = FULL ? NUW : (nb_ * 17 + 1) >> 1;
#pragma unroll
        for (int i = 0; i < ITW; ++i) {
            const int u = tid + i * NT;
            if (u < BM * nu) {
                const int row = u / nu, w = u - row * nu;
                sW[row * WSW + w] = pw[i];
            }
        }
        const int nw = FULL ? kStageBlocks * kActWords : nb_ * kActWords;
#pragma unroll
        for (int i = 0; i < ITA; ++i) {
            const int u = tid + i * NT;
            if (u < BN * nw) {
                const int tk = u / nw, wi = u - tk * nw;
                sA[tk * kAsw + wi] = pa[i];
            }
        }
    };

    {
        const int nb0 = min(kStageBlocks, p.kb_total);
        if (nb0 == kStageBlocks) fetch(std::true_type{}, 0, nb0);
        else fetch(std::false_type{}, 0, nb0);
    }
    for (int kt = 0; kt < nstage; ++kt) {
        const int nb = min(kStageBlocks, p.kb_total - kt * kStageBlocks);
        __syncthreads();
        if (nb == kStageBlocks) commit(std::true_type{}, nb);
        else commit(std::false_type{}, nb);
        __syncthreads();
        // ---- the per-(row, block) factors, from the raw headers
        for (int u = tid; u < BM * nb; u += NT) {
            const int kb = u / BM, row = u - kb * BM;
            const std::uint32_t* wr = sW + row * WSW;
            float2 f;
            if constexpr (TYPE == kTypeQ8_0) {
                const int hw = 17 * kb;
                f = make_float2(__half2float(__ushort_as_half(static_cast<unsigned short>((wr[hw >> 1] >> ((hw & 1) * 16)) & 0xffffu))), 0.f);
            } else if constexpr (TYPE == kTypeQ4_K) {
                const std::uint32_t w0 = wr[0];
                const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(w0 & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(w0 >> 16)));
                auto sb = [&](int i) { return (wr[1 + (i >> 2)] >> (8 * (i & 3))) & 0xffu; };
                int sc, m;
                if (kb < 4) {
                    sc = static_cast<int>(sb(kb) & 63u);
                    m = static_cast<int>(sb(kb + 4) & 63u);
                } else {
                    sc = static_cast<int>((sb(kb + 4) & 0x0fu) | ((sb(kb - 4) >> 6) << 4));
                    m = static_cast<int>((sb(kb + 4) >> 4) | ((sb(kb) >> 6) << 4));
                }
                f = make_float2(d * static_cast<float>(sc), dmin * static_cast<float>(m));
            } else if constexpr (TYPE == kTypeQ6_K) {
                const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(wr[52] & 0xffffu)));
                const int s0 = static_cast<std::int8_t>((wr[48 + ((2 * kb) >> 2)] >> (8 * ((2 * kb) & 3))) & 0xffu);
                const int s1 = static_cast<std::int8_t>((wr[48 + ((2 * kb + 1) >> 2)] >> (8 * ((2 * kb + 1) & 3))) & 0xffu);
                f = make_float2(d * static_cast<float>(s0), d * static_cast<float>(s1));
            } else {
                const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(wr[0] & 0xffffu)));
                const std::uint32_t sh = wr[0] >> 16;
                const int lo = static_cast<int>((wr[1] >> (8 * (kb >> 1) + 4 * (kb & 1))) & 0x0fu);
                const int hi = static_cast<int>((sh >> (2 * kb)) & 3u);
                f = make_float2(d * static_cast<float>((lo | (hi << 4)) - 32), 0.f);
            }
            sWf[kb * BM + row] = f;
        }
        __syncthreads();

        if (kt + 1 < nstage) {
            const int nbn = min(kStageBlocks, p.kb_total - (kt + 1) * kStageBlocks);
            if (nbn == kStageBlocks) fetch(std::true_type{}, kt + 1, nbn);
            else fetch(std::false_type{}, kt + 1, nbn);
        }

        // ---- the integer products and the float scales
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (MMA) {
            constexpr int MI = WM / 16, NI = WN / 8;
            const int g = lane >> 2, t = lane & 3;
            for (int kb = 0; kb < nb; ++kb) {
                std::uint32_t a[MI][4];
                float2 wf[MI][2];
#pragma unroll
                for (int im = 0; im < MI; ++im) {
                    const int r = wm * WM + im * 16 + g;
                    const std::uint32_t* wr0 = sW + r * WSW;
                    const std::uint32_t* wr1 = sW + (r + 8) * WSW;
                    a[im][0] = wword<TYPE>(wr0, kb, t);
                    a[im][1] = wword<TYPE>(wr1, kb, t);
                    a[im][2] = wword<TYPE>(wr0, kb, 4 + t);
                    a[im][3] = wword<TYPE>(wr1, kb, 4 + t);
                    wf[im][0] = sWf[kb * BM + r];
                    wf[im][1] = sWf[kb * BM + r + 8];
                }
#pragma unroll
                for (int in = 0; in < NI; ++in) {
                    const int tk = wn * WN + in * 8 + g;
                    const std::uint32_t b0 = sA[tk * kAsw + kb * kActWords + 2 + t];
                    const std::uint32_t b1 = sA[tk * kAsw + kb * kActWords + 6 + t];
                    const int tc = wn * WN + in * 8 + 2 * t;
                    const float2 da0 = *reinterpret_cast<const float2*>(&sA[tc * kAsw + kb * kActWords]);
                    const float2 da1 = *reinterpret_cast<const float2*>(&sA[(tc + 1) * kAsw + kb * kActWords]);
                    const float4 af = make_float4(da0.x, da0.y, da1.x, da1.y);  // d0 s0 d1 s1
#pragma unroll
                    for (int im = 0; im < MI; ++im) {
                        float* f = &F[(im * NI + in) * 4];
                        if constexpr (TYPE == kTypeQ6_K) {
                            int c[4];
                            mma_k16(c, a[im][0], a[im][1], b0);
                            elem6(f[0], c[0], wf[im][0].x, af.x);
                            elem6(f[1], c[1], wf[im][0].x, af.z);
                            elem6(f[2], c[2], wf[im][1].x, af.x);
                            elem6(f[3], c[3], wf[im][1].x, af.z);
                            mma_k16(c, a[im][2], a[im][3], b1);
                            elem6(f[0], c[0], wf[im][0].y, af.x);
                            elem6(f[1], c[1], wf[im][0].y, af.z);
                            elem6(f[2], c[2], wf[im][1].y, af.x);
                            elem6(f[3], c[3], wf[im][1].y, af.z);
                        } else {
                            int c[4];
                            mma_k32(c, a[im], b0, b1);
                            elem<TYPE>(f[0], c[0], wf[im][0].x, wf[im][0].y, af.x, af.y);
                            elem<TYPE>(f[1], c[1], wf[im][0].x, wf[im][0].y, af.z, af.w);
                            elem<TYPE>(f[2], c[2], wf[im][1].x, wf[im][1].y, af.x, af.y);
                            elem<TYPE>(f[3], c[3], wf[im][1].x, wf[im][1].y, af.z, af.w);
                        }
                    }
                }
            }
        } else
#endif
        {
            constexpr int RI = WM / 4, TJ = WN / 8;
            const int rg = lane >> 3, tg = lane & 7;
            for (int kb = 0; kb < nb; ++kb) {
                std::uint32_t ta[TJ][8];
                float2 af[TJ];
#pragma unroll
                for (int jj = 0; jj < TJ; ++jj) {
                    const int tk = wn * WN + tg + 8 * jj;
#pragma unroll
                    for (int w8 = 0; w8 < 8; ++w8) ta[jj][w8] = sA[tk * kAsw + kb * kActWords + 2 + w8];
                    af[jj] = *reinterpret_cast<const float2*>(&sA[tk * kAsw + kb * kActWords]);
                }
#pragma unroll
                for (int i = 0; i < RI; ++i) {
                    const int r = wm * WM + rg + 4 * i;
                    const std::uint32_t* wr = sW + r * WSW;
                    std::uint32_t wv[8];
#pragma unroll
                    for (int w8 = 0; w8 < 8; ++w8) wv[w8] = wword<TYPE>(wr, kb, w8);
                    const float2 wf = sWf[kb * BM + r];
#pragma unroll
                    for (int jj = 0; jj < TJ; ++jj) {
                        float& f = F[i * TJ + jj];
                        if constexpr (TYPE == kTypeQ6_K) {
                            int s0 = 0, s1 = 0;
#pragma unroll
                            for (int w8 = 0; w8 < 4; ++w8) s0 = dp4a_(wv[w8], ta[jj][w8], s0);
#pragma unroll
                            for (int w8 = 4; w8 < 8; ++w8) s1 = dp4a_(wv[w8], ta[jj][w8], s1);
                            elem6(f, s0, wf.x, af[jj].x);
                            elem6(f, s1, wf.y, af[jj].x);
                        } else {
                            int s = 0;
#pragma unroll
                            for (int w8 = 0; w8 < 8; ++w8) s = dp4a_(wv[w8], ta[jj][w8], s);
                            elem<TYPE>(f, s, wf.x, wf.y, af[jj].x, af[jj].y);
                        }
                    }
                }
            }
        }
    }

    // ---- store (overwrite)
    auto put = [&](std::int64_t j, int tk, float v) {
        if (j < p.w_rows && tok0 + tk < rows) {
            const int r = row0 + tok0 + tk;
            const std::int64_t o = p.ids != nullptr ? p.ids[r] : r;
            p.dst[o * p.ld_dst + j] = v;
        }
    };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (MMA) {
        constexpr int MI = WM / 16, NI = WN / 8;
        const int g = lane >> 2, t = lane & 3;
#pragma unroll
        for (int im = 0; im < MI; ++im)
#pragma unroll
            for (int in = 0; in < NI; ++in) {
                const std::int64_t j = j0 + wm * WM + im * 16 + g;
                const int tc = wn * WN + in * 8 + 2 * t;
                const float* f = &F[(im * NI + in) * 4];
                put(j, tc, f[0]);
                put(j, tc + 1, f[1]);
                put(j + 8, tc, f[2]);
                put(j + 8, tc + 1, f[3]);
            }
    } else
#endif
    {
        constexpr int RI = WM / 4, TJ = WN / 8;
        const int rg = lane >> 3, tg = lane & 7;
#pragma unroll
        for (int i = 0; i < RI; ++i)
#pragma unroll
            for (int jj = 0; jj < TJ; ++jj)
                put(j0 + wm * WM + rg + 4 * i, wn * WN + tg + 8 * jj, F[i * TJ + jj]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The activation quantiser (rule E: s = d * the exact integer sum of the rounded quants). One warp per 32-value block; same bytes as
// own::quantize_act_block, so the bytes equal the host reference's.

__device__ __forceinline__ float round_half_away_dev(float v) {
    return v >= 0.f ? floorf(__fadd_rn(v, 0.5f)) : -floorf(__fadd_rn(-v, 0.5f));
}

struct QBlock {
    float d, s;
    std::uint32_t qword;   // meaningful in lanes 0..7
};

__device__ __forceinline__ QBlock quant_block(float v, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const bool live = amax >= own::kActFlush;   // below it the block is flushed to zero (act_format.hpp)
    const float id = live ? __fdiv_rn(127.f, amax) : 0.f;
    float r = round_half_away_dev(__fmul_rn(v, id));
    r = fminf(127.f, fmaxf(-127.f, r));
    const int q = static_cast<int>(r);
    int sq = q;   // the sum of the rounded integers: exact in any order
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    std::uint32_t w = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int qq = __shfl_sync(0xffffffffu, q, 4 * (lane & 7) + k);
        w |= (static_cast<std::uint32_t>(qq) & 0xffu) << (8 * k);
    }
    QBlock out;
    out.d = live ? __fdiv_rn(amax, 127.f) : 0.f;
    out.s = __fmul_rn(out.d, __int2float_rn(sq));
    out.qword = w;
    return out;
}

__device__ __forceinline__ void put_block(std::uint8_t* dst, const QBlock& b, int lane) {
    if (lane == 0) {
        reinterpret_cast<float*>(dst)[0] = b.d;
        reinterpret_cast<float*>(dst)[1] = b.s;
    }
    if (lane < 8) reinterpret_cast<std::uint32_t*>(dst + 8)[lane] = b.qword;
}

__global__ void quant_k(const float* __restrict__ x, const std::int32_t* __restrict__ ids, std::uint8_t* __restrict__ out,
                        std::int64_t cols, std::int64_t ld, std::int64_t rows, int nblk) {
    const std::int64_t gw = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= rows * nblk) return;
    const int lane = threadIdx.x & 31;
    const std::int64_t row = gw / nblk;
    const int b = static_cast<int>(gw - row * nblk);
    const std::int64_t srow = ids != nullptr ? ids[row] : row;
    const std::int64_t col = static_cast<std::int64_t>(b) * 32 + lane;
    const float v = col < cols ? x[srow * ld + col] : 0.f;
    const QBlock qb = quant_block(v, lane);
    put_block(out + gw * 40, qb, lane);
}

__global__ void quant_scatter_k(const float* __restrict__ x, const std::int32_t* __restrict__ slot, std::uint8_t* __restrict__ out,
                                std::int64_t cols, std::int64_t ld, std::int64_t tokens, int k_used, int nblk) {
    const std::int64_t gw = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= tokens * nblk) return;
    const int lane = threadIdx.x & 31;
    const std::int64_t t = gw / nblk;
    const int b = static_cast<int>(gw - t * nblk);
    const std::int64_t col = static_cast<std::int64_t>(b) * 32 + lane;
    const float v = col < cols ? x[t * ld + col] : 0.f;
    const QBlock qb = quant_block(v, lane);
    for (int j = 0; j < k_used; ++j) {
        const std::int32_t r = slot[t * k_used + j];
        if (r < 0) continue;
        put_block(out + (static_cast<std::int64_t>(r) * nblk + b) * 40, qb, lane);
    }
}

__global__ void iota_k(std::int32_t* dst, std::int64_t n) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
        dst[i] = static_cast<std::int32_t>(i);
}

// ---------------------------------------------------------------------------------------------------------------
// Host side.

std::atomic<int> g_force_path{0};   // 0 auto, 1 dp4a
std::atomic<int> g_force_cfg{-1};   // -1 auto, else the tile configuration

constexpr int kMaxDev = 32;

int device_cc(int dev) {
    static std::atomic<int> cache[kMaxDev];   // 0 = unknown
    if (dev < 0 || dev >= kMaxDev) return 0;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
            return 0;
        v = maj * 10 + min;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

/// The compute capability of the CURRENT device (0 when it cannot be read). Per device, not the minimum over the visible ones: a device that
/// is not the engine's must not switch the prompt GEMM off for the one that is.
int cur_cc() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return device_cc(dev);
}

bool type_ok(int t) { return t == kTypeQ8_0 || t == kTypeQ4_K || t == kTypeQ6_K || t == kTypeIQ4_XS; }

template <int TYPE, int BM, int BN, int WM, int WN, bool MMA>
bool launch_cfg(const Params& p, int n, std::int64_t w_rows, std::int64_t max_rows, cudaStream_t st) {
    constexpr std::size_t bytes = Smem<TYPE, BM, BN>::bytes;
    constexpr int NT = (BM / WM) * (BN / WN) * 32;
    if (bytes > 48 * 1024) {
        static std::atomic<unsigned> done{0};
        int dev = 0;
        cudaGetDevice(&dev);
        const unsigned bit = 1u << (dev & 31);
        if (!(done.load() & bit)) {
            if (cudaFuncSetAttribute(pg_kernel<TYPE, BM, BN, WM, WN, MMA>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(bytes)) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            done.fetch_or(bit);
        }
    }
    const std::int64_t gy = (max_rows + BN - 1) / BN;
    const std::int64_t gx = (w_rows + BM - 1) / BM;
    if (gy > 65535 || n > 65535 || gx > 2147483647) return false;
    dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(n));
    pg_kernel<TYPE, BM, BN, WM, WN, MMA><<<grid, NT, bytes, st>>>(p);
    return true;
}

template <int TYPE, bool MMA>
bool launch_type(const Params& p, int cfg, int n, std::int64_t w_rows, std::int64_t max_rows, cudaStream_t st) {
    switch (cfg) {
        case 0: return launch_cfg<TYPE, 64, 32, 16, 32, MMA>(p, n, w_rows, max_rows, st);
        case 1: return launch_cfg<TYPE, 64, 64, 32, 32, MMA>(p, n, w_rows, max_rows, st);
        default:
            // A 128x128 tile needs more dynamic shared memory than some cards (T4's 64 KiB) can opt into. The
            // narrower tile is slower but valid for every row count; falling through keeps a long prompt on the
            // prompt GEMM instead of returning a silently zero result.
            if (launch_cfg<TYPE, 128, 128, 64, 32, MMA>(p, n, w_rows, max_rows, st)) return true;
            if (launch_cfg<TYPE, 64, 64, 32, 32, MMA>(p, n, w_rows, max_rows, st)) return true;
            return launch_cfg<TYPE, 64, 32, 16, 32, MMA>(p, n, w_rows, max_rows, st);
    }
}

template <bool MMA>
bool launch_dispatch(int type, const Params& p, int cfg, int n, std::int64_t w_rows, std::int64_t max_rows, cudaStream_t st) {
    switch (type) {
        case kTypeQ8_0: return launch_type<kTypeQ8_0, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeQ4_K: return launch_type<kTypeQ4_K, MMA>(p, cfg, n, w_rows, max_rows, st);
        case kTypeIQ4_XS: return launch_type<kTypeIQ4_XS, MMA>(p, cfg, n, w_rows, max_rows, st);
        default: return launch_type<kTypeQ6_K, MMA>(p, cfg, n, w_rows, max_rows, st);
    }
}

int pick_cfg(std::int64_t w_rows, std::int64_t rows_typ) {
    const int forced = g_force_cfg.load();
    if (forced >= 0) return forced > 2 ? 2 : forced;
    if (rows_typ <= 32) return 0;
    if (rows_typ <= 192 || w_rows < 128) return 1;
    return 2;
}

}  // namespace

bool built() { return cur_cc() >= 61; }

bool supported(int t) { return type_ok(t); }

bool fits(int t, std::int64_t w_rows) { return type_ok(t) && w_rows > 0 && w_rows <= (1ll << 24) && cur_cc() >= 61; }

static bool dense_force_int8() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_PGEMM_DENSE_INT8");
        return e != nullptr && *e != 0 && *e != 0x30;
    }();
    return v;
}

bool dense_int8_possible() { return dense_force_int8(); }

bool dense_fits(int t, std::int64_t w_rows, std::int64_t w_cols) {
    if (!fits(t, w_rows) || w_cols <= 0) return false;
    return dense_force_int8();
}

std::size_t q8_bytes(std::int64_t rows, std::int64_t cols) {
    if (rows <= 0 || cols <= 0) return 0;
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>((cols + 31) / 32) * own::kActBlockBytes;
}

std::size_t matrix_bytes(int type, std::int64_t rows, std::int64_t cols) {
    if (!type_ok(type) || rows <= 0 || cols <= 0) return 0;
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / kBlockElems(type)) * kBlockBytes(type);
}

void quantize(const float* x, const std::int32_t* ids, void* xq, int, std::int64_t cols, std::int64_t ld,
              std::int64_t rows, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const int nblk = static_cast<int>((cols + 31) / 32);
    const std::int64_t warps = rows * nblk;
    const std::int64_t blocks = (warps + 3) / 4;
    quant_k<<<static_cast<unsigned>(blocks), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, ids, static_cast<std::uint8_t*>(xq), cols, ld, rows, nblk);
}

void quantize_scatter(const float* x, const std::int32_t* slot, const std::int32_t*, void* xq, int, std::int64_t cols,
                      std::int64_t ld, std::int64_t tokens, int k_used, void* stream) {
    if (tokens <= 0 || cols <= 0 || k_used <= 0) return;
    const int nblk = static_cast<int>((cols + 31) / 32);
    const std::int64_t warps = tokens * nblk;
    const std::int64_t blocks = (warps + 3) / 4;
    quant_scatter_k<<<static_cast<unsigned>(blocks), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, slot, static_cast<std::uint8_t*>(xq), cols, ld, tokens, k_used, nblk);
}

void iota(std::int32_t* dst, std::int64_t n, void* stream) {
    if (n <= 0) return;
    const std::int64_t g = (n + 255) / 256;
    iota_k<<<static_cast<unsigned>(g > 65535 ? 65535 : g), 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, n);
}

std::size_t overread_bytes(int, std::int64_t) { return 0; }

void test_force(int path, int cfg) {
    g_force_path.store(path);
    g_force_cfg.store(cfg);
}

bool Context::can_run(const Product& p) const {
    if (!type_ok(p.type) || p.w == nullptr || p.xq == nullptr || p.bounds == nullptr || p.dst == nullptr) return false;
    if (p.n <= 0 || p.w_rows <= 0 || p.w_cols <= 0 || p.max_rows <= 0 || p.ld_dst <= 0) return false;
    if (p.w_cols % kBlockElems(p.type) != 0) return false;
    if (reinterpret_cast<std::uintptr_t>(p.w) & 1) return false;
    if (p.expert_bytes & 1) return false;
    if (reinterpret_cast<std::uintptr_t>(p.xq) & 3) return false;
    return cur_cc() >= 61;
}

Context::Context() = default;
Context::~Context() = default;

bool Context::run(const Product& p, void* stream) {
    if (!can_run(p)) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) == 0)
            std::fprintf(stderr, "xing4_0 pgemm: a product was refused (type %d, K %lld, rows %lld, n %d); nothing was launched\n",
                         p.type, static_cast<long long>(p.w_cols), static_cast<long long>(p.w_rows), p.n);
        return false;
    }
    Params q;
    q.w = static_cast<const std::uint8_t*>(p.w);
    q.w_rows = p.w_rows;
    q.row_bytes = static_cast<std::int64_t>(matrix_bytes(p.type, 1, p.w_cols));
    q.expert_bytes = p.expert_bytes;
    q.kb_total = static_cast<int>(p.w_cols / 32);
    q.xq = static_cast<const std::uint8_t*>(p.xq);
    q.act_row_bytes = static_cast<std::int64_t>(own::act_row_bytes(p.w_cols));
    q.bounds = p.bounds;
    q.ids = p.ids;
    q.dst = p.dst;
    q.ld_dst = p.ld_dst;
    int dev = 0;
    cudaGetDevice(&dev);
    const bool mma = device_cc(dev) >= 80 && g_force_path.load() == 0;
    const std::int64_t typ = p.opt_rows > 0 ? p.opt_rows : p.max_rows;
    const int cfg = pick_cfg(p.w_rows, typ);
    const auto st = static_cast<cudaStream_t>(stream);
    cudaEvent_t pev[2] = {nullptr, nullptr};
    if (prof_on()) {
        if (cudaEventCreate(&pev[0]) == cudaSuccess && cudaEventCreate(&pev[1]) == cudaSuccess) {
            if (cudaEventRecord(pev[0], st) != cudaSuccess) {
                cudaEventDestroy(pev[0]);
                cudaEventDestroy(pev[1]);
                pev[0] = pev[1] = nullptr;
            }
        } else {
            if (pev[0] != nullptr) cudaEventDestroy(pev[0]);
            if (pev[1] != nullptr) cudaEventDestroy(pev[1]);
            pev[0] = pev[1] = nullptr;
        }
    }
    const bool ok = mma ? launch_dispatch<true>(p.type, q, cfg, p.n, p.w_rows, p.max_rows, st)
                        : launch_dispatch<false>(p.type, q, cfg, p.n, p.w_rows, p.max_rows, st);
    if (pev[0] != nullptr) {
        if (ok && cudaEventRecord(pev[1], st) == cudaSuccess) {
            std::lock_guard<std::mutex> lk(g_prof_mu);
            g_prof_ev.push_back({pev[0], pev[1]});
        } else {
            cudaEventDestroy(pev[0]);
            cudaEventDestroy(pev[1]);
        }
    }
    if (!ok) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) == 0) std::fprintf(stderr, "xing4_0 pgemm: the launch was refused (grid or shared memory)\n");
    }
    return ok;
}

void profile_dump() {
    if (!prof_on()) return;
    std::vector<ProfEv> ev;
    {
        std::lock_guard<std::mutex> lk(g_prof_mu);
        ev.swap(g_prof_ev);
    }
    if (ev.empty()) return;
    double total = 0.0;
    std::size_t done = 0;
    for (const ProfEv& e : ev) {
        if (cudaEventSynchronize(e.b) == cudaSuccess) {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, e.a, e.b) == cudaSuccess) {
                total += ms;
                ++done;
            }
        }
        cudaEventDestroy(e.a);
        cudaEventDestroy(e.b);
    }
    std::fprintf(stderr, "xing4_0 pgemm profile: %zu launches, %.1f ms GPU (%.2f ms/launch)\n", done, total,
                 done ? total / static_cast<double>(done) : 0.0);
}

}  // namespace strata::xing4_0::pgemm
