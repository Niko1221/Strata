#include "../../backends/cuda/native_bf16.cuh"
#include "strata/core/dispatch_stats.hpp"
// src/kernels/cuda/qsa_prompt_attn.cu - see include/strata/kernels/qsa_prompt_attn.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/halo_env.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/core/q4_opt.hpp"
#include "../../backends/cuda/schedule_scope.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#include "strata/prefill/rtx30_pf_exp.hpp"
#endif  // STRATA_RTX30_CUDA
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/pdl.hpp"
#define STRATA_Q81_FASTMATH_DIV
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

#include <atomic>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>

// The gfx12 matrix-core prompt attention (STRATA_HIP_WMMA) with nothing set: on in a Linux build (kGfx12PromptDefaultsOn), and on Windows too in the
// HIP Qwen4-35B-A3B (q4_lite) build.  Measured on a Windows R9700, b1 tree, 3 rounds: Ultra 4K / 16K prompts 2,099 / 2,257 -> 2,501 / 3,039 tok/s,
// Balanced 2,264 / 2,407 -> 2,681 / 3,190, decode unchanged; golden (36 probes, 5,760 tokens vs BF16) within the WMMA margins (R9700-DEC, 2026-12-16).
// STRATA_HIP_WMMA=0 still turns it off.  Every other build reads kGfx12PromptDefaultsOn as before.
#if defined(STRATA_Q4_OPT) && defined(STRATA_USE_HIP)
#define STRATA_PA_GFX12_DEFAULT true
#else
#define STRATA_PA_GFX12_DEFAULT strata::core::kGfx12PromptDefaultsOn
#endif

// The Volta (sm_70) prompt-attention kernels (m8n8k4, further down) are compiled into the experimental CUDA build
// (STRATA_EXPERIMENTAL_SM60) and into strata-q4-lite's packages that carry an sm_70 image (its CMake defines
// STRATA_PA_VOLTA_KERNELS for this file alone).  Without them an sm_70 card has no kernel here: m16n8k8 / m16n8k16 are
// sm_75+ and compile to a trap, so the host must not launch them (qsa_prompt_attn_batch returns false below sm_75).
#if defined(STRATA_EXPERIMENTAL_SM60) || defined(STRATA_PA_VOLTA_KERNELS)
#define STRATA_PA_VOLTA_BUILD 1
#endif

namespace strata::kernels {
namespace {

constexpr int HD = 256;           // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next); the tiles pad the rows to 16, so G <= 16
static_assert(G >= 1 && G <= 16, "qsa_prompt_attn: query heads per KV head must be 1..16 (one M16 tile)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_prompt_attn is compiled for core/geometry.hpp");
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// The MMA below needs sm_75 or newer (Turing runs it as two k=8 steps); cp.async needs sm_80. Builds for pre-sm_75
// cards compile the MMA to a trap; qsa_prompt_attn_batch refuses such a device at run time, so the old kernel runs
// there.  Turing compiles cp_async16 to a trap as well and takes the v1 kernel instead of launch_i8.
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the old kernel (below)
#define STRATA_PA_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_PA_SM80 1
#else
#define STRATA_PA_SM80 0
#endif

// m16n8k16 with f16 inputs needs sm_80.  Turing (sm_75) has m16n8k8 with the SAME A/B/C register mapping, so the
// k=16 step is two k=8 steps on the fragments as they are already laid out: a[0]/a[1] are rows gid/gid+8 at k columns
// 2*tig..2*tig+1 (b[0]'s k rows), a[2]/a[3] the same rows at k columns 2*tig+8..2*tig+9 (b[1]'s k rows).  The
// products then add into the same FP32 C registers in the order hi-part-0, hi-part-1, which is the order the k16
// instruction accumulates in as well - but the sum now rounds twice, so the two paths do not agree bit for bit.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80 && (defined(__HIPCC__) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750)
    __trap();   // AMD and pre-Turing builds: no mma.sync (the host keeps the old kernel there)
#elif !STRATA_PA_SM80
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

// KV_MODE 1: int8 codes + fp16 scale per 64 values. KV_MODE 0: fp16 values (scales 1).
// KV_MODE 3 (hybrid K8V4): K as mode 1, V as mode 0 - the row's q4_0 blocks are dequantized to fp16 at
// gather, so everything downstream of the load is the mode-0 V path; the caller un-rotates the output.
// KV_MODE 4 (Q4_0 K and V, `--kv q4_0`): mode 1 with a scale per 32 values - each q4_0 block's codes enter as exact
// int8 (code - 8) and its fp16 scale is applied in FP32, as mode 1's are; the caller rotates q and un-rotates the
// output (kv_q4.hpp).
// KV_MODE 5 (`--kv fp8`, kv_fp8.hpp; lane Q4-KV): mode 0's shared-memory layout (fp16 K and V rows, scales 1) filled at the gather
// from E4M3 bytes x the group's fp16 scale; everything after the gather is mode 0's.
__device__ __forceinline__ uint4 fp8_piece_h8(const int8_t* codes, const uint16_t* scale, long long r, int pc) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(codes + r * HD) + pc);
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__) && __CUDA_ARCH__ >= 890
    const __half sc_h = __ushort_as_half(__ldg(scale + r * (HD / KV_Q8_GROUP) + (pc * 8) / KV_Q8_GROUP));
    const __half2 sc2 = __half2half2(sc_h);
    const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
    uint4 o;
    __half2* h = reinterpret_cast<__half2*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __hmul2(kv_fp8x2_to_half2(pairs[j]), sc2);
    return o;
#else
    const float sc = __half2float(__ushort_as_half(__ldg(scale + r * (HD / KV_Q8_GROUP) + (pc * 8) / KV_Q8_GROUP)));
    const uint8_t* c = reinterpret_cast<const uint8_t*>(&raw);
    uint4 o;
    __half2* h = reinterpret_cast<__half2*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __floats2half2_rn(kv_fp8_to_f32(c[2 * j]) * sc, kv_fp8_to_f32(c[2 * j + 1]) * sc);
    return o;
#endif
}

template <int KV_MODE, bool PF = false>
struct Smem {
    using KElem = typename std::conditional<KV_MODE == 0 || KV_MODE == 5, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1 || KV_MODE == 4, int8_t, __half>::type;
    static constexpr int KROW = (KV_MODE == 0 || KV_MODE == 5) ? HD + 8 : HD + 16;   // elements; 16-byte aligned rows, banks spread
    static constexpr int VROW = (KV_MODE == 1 || KV_MODE == 4) ? HD + 16 : HD + 8;
    static constexpr int NG = KV_MODE == 4 ? HD / QK4_0 : 4;      // scale groups per row (q4_0: 8 of 32, else 4 of 64)
    __half qh[16][QS];
    __half ql[16][QS];
    // int8 K/V (mode 1): K is read only by the scores and V only by p.v, so they share one buffer - V is stored over K
    // after the scores (prompt_attn_kernel).  37.9 -> 29.2 KB: two blocks fit an SM's 64 KB on Turing instead of one.
    struct Rows { KElem k[CH][KROW]; VElem v[CH][VROW]; };
    struct SharedRows { union { KElem k[CH][KROW]; VElem v[CH][VROW]; }; };
    typename std::conditional<KV_MODE == 1 && PF, SharedRows, Rows>::type kv;
    float ks[CH][NG];
    float vs[CH][NG];
    float s[16][CH + 1];
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[CH];
};

template <int KV_MODE, bool PF = false>
__global__ void __launch_bounds__(THREADS) prompt_attn_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                              const int32_t* __restrict__ ids,
                                                              const int32_t* __restrict__ steps, int n_kv_heads,
                                                              int page_size, float scale_log2, float* __restrict__ attn,
                                                              int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem<KV_MODE, PF>& S = *reinterpret_cast<Smem<KV_MODE, PF>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    // int8 K/V: the next chunk's rows are loaded into registers while this chunk computes (Turing has no cp.async, and
    // at 1 block per SM the gather's latency was the kernel's largest stall), then stored to shared memory exactly as
    // the gather below stores them: the same bytes in the same places, the same arithmetic after.
    constexpr bool PREFETCH = KV_MODE == 1 && PF;
    constexpr int KP = HD / 16;                               // 16-byte pieces per int8 row
    constexpr int PPT = PREFETCH ? CH * KP / THREADS : 1;     // pieces per thread
    static_assert(!PREFETCH || (CH * KP) % THREADS == 0 && CH * 4 == THREADS, "prefetch layout");
    uint4 pk[PPT], pv[PPT];
    float pa = 0.0f, pb = 0.0f;
    auto row_of = [&](int c0, int c) -> long long {          // as S.row below; -1 past the chunk's cells
        if (c >= min(CH, n - c0)) return -1;
        const int cell = ids[c0 + c];
        const long long page = (long long) p.page_table[cell / page_size];
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto fetch = [&](int c0) {
        if constexpr (PREFETCH) {
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                const long long r = row_of(c0, c);
                pk[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
                pv[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
            }
            const int c = t / 4, g = t % 4;
            const long long r = row_of(c0, c);
            pa = r >= 0 ? __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g])) : 0.0f;
            pb = r >= 0 ? __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g])) : 0.0f;
        }
    };
    if constexpr (PREFETCH) fetch(0);

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if constexpr (PREFETCH) {
            __syncthreads();   // the previous chunk's p.v is done with k, v, s
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = pk[j];
            }
            S.ks[t / 4][t % 4] = pa;
            S.vs[t / 4][t % 4] = pb;
            __syncthreads();
        } else {
        if (t < CH) {
            long long r = -1;
            if (t < nh) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[t] = r;
        }
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v, s
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        if constexpr (KV_MODE == 4) {
            // q4_0 K and V: one (K or V, cell, block) per item - the block's 16 code bytes (2-byte aligned: eight
            // 16-bit loads) become 32 exact int8 codes (element j in the low nibble of byte j, j + 16 in the high
            // one), its fp16 scale goes to ks/vs
            constexpr int BLKS = HD / QK4_0;
            constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
            for (int i = t; i < 2 * CH * BLKS; i += THREADS) {
                const int kv = i / (CH * BLKS), rem = i % (CH * BLKS), c = rem / BLKS, b = rem % BLKS;
                const long long r = S.row[c];
                uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
                float d = 0.0f;
                if (r >= 0) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((kv == 0 ? p.k_q4 : p.v_q4) + r * BYTES) + b;
                    d = __half2float(__ushort_as_half(__ldg(&blk->d)));
                    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
                    uint32_t w[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        w[j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
                    // per byte: the low nibble minus 8 is element j, the high one minus 8 element j + 16
                    lo = make_uint4(__vsub4(w[0] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[1] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(w[2] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[3] & 0x0F0F0F0Fu, 0x08080808u));
                    hi = make_uint4(__vsub4((w[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
                }
                int8_t* dst = kv == 0 ? &S.kv.k[c][b * QK4_0] : &S.kv.v[c][b * QK4_0];
                reinterpret_cast<uint4*>(dst)[0] = lo;
                reinterpret_cast<uint4*>(dst)[1] = hi;
                (kv == 0 ? S.ks : S.vs)[c][b] = d;
            }
        } else {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            for (int i = t; i < CH * KPIECES; i += THREADS) {
                const int c = i / KPIECES, pc = i % KPIECES;
                const long long r = S.row[c];
                uint4 kx = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + pc);
                    else if constexpr (KV_MODE == 5)
                        kx = fp8_piece_h8(p.k_q, p.k_scale, r, pc);
                    else   // modes 1 and 3: the K side is INT8
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc);
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = kx;
            }
            if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.kv.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.kv.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.kv.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            } else {
                constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
                for (int i = t; i < CH * VPIECES; i += THREADS) {
                    const int c = i / VPIECES, pc = i % VPIECES;
                    const long long r = S.row[c];
                    uint4 vx = make_uint4(0, 0, 0, 0);
                    if (r >= 0) {
                        if constexpr (KV_MODE == 1)
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc);
                        else if constexpr (KV_MODE == 5)
                            vx = fp8_piece_h8(p.v_q, p.v_scale, r, pc);
                        else
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + pc);
                    }
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = vx;
                }
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        }
        // scores: warp w takes cells 8w..8w+7 (one n-tile) over all 256 dims, per scale group (64 dims; q4_0's 32)
        constexpr int NG = Smem<KV_MODE>::NG, KPG = HD / 16 / NG;   // groups per row, 16-dim MMA steps per group
#pragma unroll
        for (int nt = 0; nt < CH / 32; ++nt) {
            const int cb = (warp + 4 * nt) * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < KPG; ++kk) {
                    const int k0 = (g * KPG + kk) * 16;
                    uint32_t ah[4], al[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                    al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                    al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                    al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                    al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                    if constexpr (KV_MODE != 0 && KV_MODE != 5) {   // modes 1 and 3: the K side is INT8 codes
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]));
                    } else {
                        b[0] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]);
                    }
                    mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                    mma16816(tg, al, b);
#endif
                }
                const float s0 = S.ks[cb + 2 * tig][g], s1 = S.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
            const int c = cb + 2 * tig;
            S.s[gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();
        if constexpr (PREFETCH) {   // the scores are done with K: V goes over it (read after the softmax's barrier)
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = pv[j];
            }
            if (c0 + CH < n) fetch(c0 + CH);   // the next chunk's rows, in flight while this one finishes
        }
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) { x[j] = S.s[r][sub * PER + j]; mx = fmaxf(mx, x[j]); }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64), which is int8 scale group w (q4_0: groups 2w and 2w+1, four n-tiles
        // each). A group's scale is folded into p relative to the chunk's largest magnitude (q4_0's scales are signed:
        // ggml's d = max / -8), times 2^14 (|p'| <= 2^14: inside FP16's range, its lo half out of the subnormals); the
        // chunk's sum is then added to the running one in FP32 with the factor taken back out
        {
            constexpr int GPW = NG / 4, JPG = 8 / GPW;   // scale groups per warp, n-tiles per group
            float vdown_g[GPW];
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int gi = 0; gi < GPW; ++gi) {
            const int vg = warp * GPW + gi;
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, fabsf(S.vs[c][vg]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
            vdown_g[gi] = vmax * (1.0f / 16384.0f);
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.vs[cA][vg] * vup, w1 = S.vs[cA + 1][vg] * vup, w2 = S.vs[cB][vg] * vup,
                            w3 = S.vs[cB + 1][vg] * vup;
                const float p00 = S.s[gid][cA] * w0, p01 = S.s[gid][cA + 1] * w1;
                const float p10 = S.s[gid + 8][cA] * w0, p11 = S.s[gid + 8][cA + 1] * w1;
                const float p02 = S.s[gid][cB] * w2, p03 = S.s[gid][cB + 1] * w3;
                const float p12 = S.s[gid + 8][cB] * w2, p13 = S.s[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int jj = 0; jj < JPG; ++jj) {
                    const int j = gi * JPG + jj;
                    const int d = warp * 64 + j * 8 + gid;
                    uint32_t b[2];
                    if constexpr (KV_MODE == 1 || KV_MODE == 4) {
                        const uint32_t x0 = (uint8_t) S.kv.v[cA][d] | ((uint32_t) (uint8_t) S.kv.v[cA + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.kv.v[cB][d] | ((uint32_t) (uint8_t) S.kv.v[cB + 1][d] << 8);
                        b[0] = i8x2_to_h2(x0);
                        b[1] = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.kv.v[cA][d], S.kv.v[cA + 1][d]);
                        const __half2 h1 = __halves2half2(S.kv.v[cB][d], S.kv.v[cB + 1][d]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
                    mma16816(tmp[j], al, b);
#endif
                }
            }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vdown = vdown_g[j / JPG];
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

// ---- v2 (int8 KV): warp w owns dims [64w, 64w+64) for both q.k and p.v, which is also int8 scale group w. So a
// warp needs only its own 64-byte slice of each K and V row: it gathers it itself with cp.async into its own
// double-buffered stage while it computes the previous chunk, and q stays in registers. Only the q.k partial sums
// (one per dim group) cross warps, and they are added in a fixed order: the result is deterministic.
constexpr int CH2 = 32;

struct Smem2 {
    int8_t kv[2][4][2][CH2][64];   // stage, warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[2][4][2][CH2];        // stage, warp, K/V scale of the cell for the warp's group
    float part[4][16][CH2 + 1];    // q.k per dim group
    float p[16][CH2 + 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
// Turing (register staging): one stage - the next chunk's pieces wait in registers until this chunk's p.v is done -
// and the q.k partials of cell group nt (8 cells) in the 512 bytes of the warp's own K slice that held those cells
// (read by then), so a block takes ~19.7 KB and three fit a Turing SM (one did, at 45.6 KB: four warps on four
// schedulers, every latency exposed)
struct Smem2T {
    int8_t kv[1][4][2][CH2][64];
    float sc[1][4][2][CH2];
    float2 p2[16][CH2 / 2 + 4];   // the chunk's probabilities as (even, odd) cell pairs: p.v's 64-bit loads, rows 4 pairs apart, are conflict-free
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__device__ __forceinline__ int swz(int cell, int byte) {   // byte offset of (cell, byte) in a stage slice
    return cell * 64 + ((((byte >> 4) ^ (cell >> 1)) & 3) << 4) + (byte & 15);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem; (void) gmem; (void) valid;
    __trap();   // not reached on Turing (the register-staged pipeline replaces it there)
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if STRATA_PA_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_async_wait1() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

__global__ void __launch_bounds__(THREADS) prompt_attn_i8_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                 const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ steps, int n_kv_heads,
                                                                 int page_size, float scale_log2,
                                                                 float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
#if STRATA_PA_SM80
    Smem2& S = *reinterpret_cast<Smem2*>(smem_raw);
#define PA2_PART(w, r, c) S.part[w][r][c]
#else
    Smem2T& S = *reinterpret_cast<Smem2T*>(smem_raw);
    // the partial of (row r, cell c) of warp w: cell group c / 8's 512 bytes of w's K slice, [row][cell % 8]
    // (row r's 8 cells rotated by the group, so the softmax's reads of four groups at once hit 32 different banks)
#define PA2_PART(w, r, c) reinterpret_cast<const float*>(&S.kv[0][w][0][0][0])[((c) >> 3) * 128 + (r) * 8 + ((((c) & 7) + ((c) >> 3)) & 7)]
#endif
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;

    // q: the power-of-two prescale over all 12 heads (as v1), then this warp's 64 dims as hi/lo A fragments
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    uint32_t qh[4][4], ql[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = gid + (r & 1) * 8, col = dim0 + kk * 16 + 2 * tig + (r >> 1) * 8;
            float2 x = make_float2(0.f, 0.f);
            if (row < G) x = *reinterpret_cast<const float2*>(q + (size_t) row * HD + col);
            x.x *= qup;
            x.y *= qup;
            const __half2 hi = __floats2half2_rn(x.x, x.y);
            const float2 hf = __half22float2(hi);
            const __half2 lo = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
            qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
            ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
        }
    }

    // the chunk pipeline: cells two chunks ahead, their pool rows one chunk ahead, the data (cp.async) one ahead
    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
#if !STRATA_PA_SM80
    // Turing (no cp.async): the warp's next pieces wait in registers and are stored into their stage after this
    // chunk's p.v (store_stage) - the same bytes in the same places as the cp.async pipeline
    uint4 rk[4], rv[4];
    auto store_stage = [&](int st) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            *reinterpret_cast<uint4*>(&S.kv[st][warp][0][0][0] + swz(cell, pc * 16)) = rk[j];
            *reinterpret_cast<uint4*>(&S.kv[st][warp][1][0][0] + swz(cell, pc * 16)) = rv[j];
        }
    };
#endif
    auto issue = [&](long long r, int st, float& ksr, float& vsr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
#if STRATA_PA_SM80
            cp_async16(&S.kv[st][warp][0][0][0] + swz(cell, pc * 16), p.k_q + off, ok);
            cp_async16(&S.kv[st][warp][1][0][0] + swz(cell, pc * 16), p.v_q + off, ok);
#else
            (void) st;
            rk[j] = ok ? __ldg(reinterpret_cast<const uint4*>(p.k_q + off)) : make_uint4(0, 0, 0, 0);
            rv[j] = ok ? __ldg(reinterpret_cast<const uint4*>(p.v_q + off)) : make_uint4(0, 0, 0, 0);
#endif
        }
        ksr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        vsr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    float ksn, vsn;
    issue(row_of(cell_of(lane)), 0, ksn, vsn);
    cp_async_commit();
#if !STRATA_PA_SM80
    store_stage(0);
#endif
    S.sc[0][warp][0][lane] = ksn;
    S.sc[0][warp][1][lane] = vsn;
    long long r_next = row_of(cell_of(CH2 + lane));
    int cell_next2 = cell_of(2 * CH2 + lane);

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int ci = 0; ci < n_chunks; ++ci) {
#if STRATA_PA_SM80
        const int st = ci & 1, nst = st ^ 1, c0 = ci * CH2;
#else
        const int st = 0, nst = 0, c0 = ci * CH2;
#endif
        const bool more = ci + 1 < n_chunks;
        if (more) issue(r_next, nst, ksn, vsn);
        cp_async_commit();
        r_next = row_of(cell_next2);
        cell_next2 = cell_of((ci + 3) * CH2 + lane);
        cp_async_wait1();
        __syncwarp();
        const int8_t* K = &S.kv[st][warp][0][0][0];
        const int8_t* V = &S.kv[st][warp][1][0][0];
        // q.k over this warp's 64 dims, times the cell's K scale for this group
#pragma unroll 1
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            float tg[4] = {0.f, 0.f, 0.f, 0.f};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b[2];
                b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig)));
                b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig + 8)));
                mma16816(tg, qh[kk], b);
                mma16816(tg, ql[kk], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[st][warp][0][c], s1 = S.sc[st][warp][0][c + 1];
#if STRATA_PA_SM80
            S.part[warp][gid][c] = tg[0] * s0;
            S.part[warp][gid][c + 1] = tg[1] * s1;
            S.part[warp][gid + 8][c] = tg[2] * s0;
            S.part[warp][gid + 8][c + 1] = tg[3] * s1;
#else
            __syncwarp();   // every lane has read the group's cells: their 512 bytes take its partials
            float* pp = reinterpret_cast<float*>(&S.kv[0][warp][0][0][0]) + nt * 128;
            const int o0 = (2 * tig + nt) & 7, o1 = (2 * tig + 1 + nt) & 7;   // PA2_PART's rotation
            pp[gid * 8 + o0] = tg[0] * s0;
            pp[gid * 8 + o1] = tg[1] * s1;
            pp[(gid + 8) * 8 + o0] = tg[2] * s0;
            pp[(gid + 8) * 8 + o1] = tg[3] * s1;
#endif
        }
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((PA2_PART(0, r, c) + PA2_PART(1, r, c)) + PA2_PART(2, r, c)) + PA2_PART(3, r, c)) * qdown
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#if STRATA_PA_SM80
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#else
            float e4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                e4[j] = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                sum += e4[j];
            }
            *reinterpret_cast<float4*>(&S.p2[r][sub * 2]) = make_float4(e4[0], e4[1], e4[2], e4[3]);
#endif
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v over this warp's 64 dims (as v1)
        {
            float vmax = S.sc[st][warp][1][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH2 / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.sc[st][warp][1][cA] * vup, w1 = S.sc[st][warp][1][cA + 1] * vup,
                            w2 = S.sc[st][warp][1][cB] * vup, w3 = S.sc[st][warp][1][cB + 1] * vup;
#if STRATA_PA_SM80
                const float p00 = S.p[gid][cA] * w0, p01 = S.p[gid][cA + 1] * w1;
                const float p10 = S.p[gid + 8][cA] * w0, p11 = S.p[gid + 8][cA + 1] * w1;
                const float p02 = S.p[gid][cB] * w2, p03 = S.p[gid][cB + 1] * w3;
                const float p12 = S.p[gid + 8][cB] * w2, p13 = S.p[gid + 8][cB + 1] * w3;
#else
                const float2 qA0 = S.p2[gid][cA >> 1], qA1 = S.p2[gid + 8][cA >> 1];
                const float2 qB0 = S.p2[gid][cB >> 1], qB1 = S.p2[gid + 8][cB >> 1];
                const float p00 = qA0.x * w0, p01 = qA0.y * w1;
                const float p10 = qA1.x * w0, p11 = qA1.y * w1;
                const float p02 = qB0.x * w2, p03 = qB0.y * w3;
                const float p12 = qB1.x * w2, p13 = qB1.y * w3;
#endif
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = j * 8 + gid;
                    const uint32_t x0 = (uint8_t) V[swz(cA, d)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d)] << 8);
                    const uint32_t x1 = (uint8_t) V[swz(cB, d)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d)] << 8);
                    uint32_t b[2];
                    b[0] = i8x2_to_h2(x0);
                    b[1] = i8x2_to_h2(x1);
                    mma16816(tmp[j], ah, b);
                    mma16816(tmp[j], al, b);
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
        if (more) {
            S.sc[nst][warp][0][lane] = ksn;
            S.sc[nst][warp][1][lane] = vsn;
#if !STRATA_PA_SM80
            store_stage(nst);
#endif
        }
        __syncwarp();
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = dim0 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

#undef PA2_PART
__global__ void __launch_bounds__(THREADS) decode_attn_i8_split_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                 const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ steps, int n_kv_heads,
                                                                 int page_size, float scale_log2,
                                                                 float* __restrict__ part, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem2& S = *reinterpret_cast<Smem2*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, nsp = gridDim.z;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    // partials of (query, split): acc [n_head][HD] unnormalized, then m / l [n_head][2]
    float* pacc = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) kvh * G * HD;
    float* pml = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) n_head * HD + (size_t) kvh * G * 2;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    // this split's chunks: [ci0, ci1) of the query's ceil(n / CH2)
    const int n_all = (n + CH2 - 1) / CH2, per = (n_all + nsp - 1) / nsp;
    const int ci0 = sp * per, ci1 = min(n_all, ci0 + per);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;

    // q: the power-of-two prescale over all 12 heads (as v1), then this warp's 64 dims as hi/lo A fragments
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    uint32_t qh[4][4], ql[4][4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = gid + (r & 1) * 8, col = dim0 + kk * 16 + 2 * tig + (r >> 1) * 8;
            float2 x = make_float2(0.f, 0.f);
            if (row < G) x = *reinterpret_cast<const float2*>(q + (size_t) row * HD + col);
            x.x *= qup;
            x.y *= qup;
            const __half2 hi = __floats2half2_rn(x.x, x.y);
            const float2 hf = __half22float2(hi);
            const __half2 lo = __floats2half2_rn(x.x - hf.x, x.y - hf.y);
            qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
            ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
        }
    }

    if (ci0 >= ci1) {   // an empty split: m = -inf, l = 0, acc = 0
        pdl_trigger();
        for (int i = t; i < G * HD; i += THREADS) pacc[(size_t) (i / HD) * HD + i % HD] = 0.0f;
        if (t < G) { pml[2 * t] = -INFINITY; pml[2 * t + 1] = 0.0f; }
        return;
    }
    // the chunk pipeline: cells two chunks ahead, their pool rows one chunk ahead, the data (cp.async) one ahead
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto issue = [&](long long r, int st, float& ksr, float& vsr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.kv[st][warp][0][0][0] + swz(cell, pc * 16), p.k_q + off, ok);
            cp_async16(&S.kv[st][warp][1][0][0] + swz(cell, pc * 16), p.v_q + off, ok);
        }
        ksr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        vsr = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    float ksn, vsn;
    issue(row_of(cell_of(ci0 * CH2 + lane)), 0, ksn, vsn);
    cp_async_commit();
    S.sc[0][warp][0][lane] = ksn;
    S.sc[0][warp][1][lane] = vsn;
    long long r_next = row_of(cell_of((ci0 + 1) * CH2 + lane));
    int cell_next2 = cell_of((ci0 + 2) * CH2 + lane);

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    for (int ci = ci0; ci < ci1; ++ci) {
        const int st = (ci - ci0) & 1, c0 = ci * CH2;
        const bool more = ci + 1 < ci1;
        if (more) issue(r_next, st ^ 1, ksn, vsn);
        cp_async_commit();
        r_next = row_of(cell_next2);
        cell_next2 = cell_of((ci + 3) * CH2 + lane);
        cp_async_wait1();
        __syncwarp();
        const int8_t* K = &S.kv[st][warp][0][0][0];
        const int8_t* V = &S.kv[st][warp][1][0][0];
        // q.k over this warp's 64 dims, times the cell's K scale for this group
#pragma unroll 1
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            float tg[4] = {0.f, 0.f, 0.f, 0.f};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b[2];
                b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig)));
                b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell, kk * 16 + 2 * tig + 8)));
                mma16816(tg, qh[kk], b);
                mma16816(tg, ql[kk], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[st][warp][0][c], s1 = S.sc[st][warp][0][c + 1];
            S.part[warp][gid][c] = tg[0] * s0;
            S.part[warp][gid][c + 1] = tg[1] * s1;
            S.part[warp][gid + 8][c] = tg[2] * s0;
            S.part[warp][gid + 8][c + 1] = tg[3] * s1;
        }
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v over this warp's 64 dims (as v1)
        {
            float vmax = S.sc[st][warp][1][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH2 / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.sc[st][warp][1][cA] * vup, w1 = S.sc[st][warp][1][cA + 1] * vup,
                            w2 = S.sc[st][warp][1][cB] * vup, w3 = S.sc[st][warp][1][cB + 1] * vup;
                const float p00 = S.p[gid][cA] * w0, p01 = S.p[gid][cA + 1] * w1;
                const float p10 = S.p[gid + 8][cA] * w0, p11 = S.p[gid + 8][cA + 1] * w1;
                const float p02 = S.p[gid][cB] * w2, p03 = S.p[gid][cB + 1] * w3;
                const float p12 = S.p[gid + 8][cB] * w2, p13 = S.p[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = j * 8 + gid;
                    const uint32_t x0 = (uint8_t) V[swz(cA, d)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d)] << 8);
                    const uint32_t x1 = (uint8_t) V[swz(cB, d)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d)] << 8);
                    uint32_t b[2];
                    b[0] = i8x2_to_h2(x0);
                    b[1] = i8x2_to_h2(x1);
                    mma16816(tmp[j], ah, b);
                    mma16816(tmp[j], al, b);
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
        if (more) {
            S.sc[st ^ 1][warp][0][lane] = ksn;
            S.sc[st ^ 1][warp][1][lane] = vsn;
        }
        __syncwarp();
    }
    __syncthreads();
    pdl_trigger();
    // the split's unnormalized sums and each head row's maximum and sum (the merge rescales and divides)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = dim0 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pacc + (size_t) gid * HD + d) = make_float2(acc[j][0], acc[j][1]);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(pacc + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2], acc[j][3]);
    }
    if (t < G) { pml[2 * t] = S.mrow[t]; pml[2 * t + 1] = S.lsum[t]; }
}

// the splits of each (query, head) merged with the log-sum-exp rescale (base 2, as the kernel's online softmax), in
// split order; a block per (query, head), a thread per dimension
__global__ void __launch_bounds__(HD) decode_attn_merge_kernel(const float* part_, int n_head, int nsp,
                                                               float* attn_) {
    const float* STRATA_PDL_RESTRICT part = part_;
    float* STRATA_PDL_RESTRICT attn = attn_;
    pdl_wait();
    const int qi = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t qs = (size_t) qi * nsp * n_head * (HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < nsp; ++s) M = fmaxf(M, part[qs + (size_t) s * n_head * (HD + 2) + (size_t) n_head * HD + 2 * h]);
    float L = 0.0f, o = 0.0f;
    for (int s = 0; s < nsp; ++s) {
        const float* ps = part + qs + (size_t) s * n_head * (HD + 2);
        const float m = ps[(size_t) n_head * HD + 2 * h], l = ps[(size_t) n_head * HD + 2 * h + 1];
        const float w = m == -INFINITY ? 0.0f : exp2f(m - M);
        L = fmaf(l, w, L);
        o = fmaf(ps[(size_t) h * HD + d], w, o);
    }
    attn[((size_t) qi * n_head + h) * HD + d] = L > 0.0f ? o * (1.0f / L) : 0.0f;
}

struct QsaQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QsaQ81Block) == 36 && alignof(QsaQ81Block) == 4);

// Fused split-K merge + QSA output gate + warp-local Q8_1 quantization directly into xq_out (eliminates separate
// native_qsa_gate_apply + native_quantize_q8_1 launches and FP32 attn_/attn32_ traffic).
__global__ void __launch_bounds__(HD) decode_attn_merge_gated_q8_kernel(const float* part_, int n_head, int nsp,
                                                                        const float* __restrict__ q_full,
                                                                        void* xq_out_) {
    const float* STRATA_PDL_RESTRICT part = part_;
    QsaQ81Block* STRATA_PDL_RESTRICT xq_out = reinterpret_cast<QsaQ81Block*>(xq_out_);
    const int qi = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    // q_full was written prior to split attention: prefetch gate & compute sigmoid before pdl_wait()!
    const float raw = __ldg(q_full + ((size_t) qi * n_head + h) * (2 * HD) + HD + d);
    const float sig = 1.0f / (1.0f + expf(-raw));
    pdl_wait();
    pdl_trigger();   // allow subsequent wo projection to launch & prefetch weights (REVIEW-NV S4: wait before trigger)
    const size_t qs = (size_t) qi * nsp * n_head * (HD + 2);
    float M = -INFINITY;
    for (int s = 0; s < nsp; ++s) M = fmaxf(M, part[qs + (size_t) s * n_head * (HD + 2) + (size_t) n_head * HD + 2 * h]);
    float L = 0.0f, o = 0.0f;
    for (int s = 0; s < nsp; ++s) {
        const float* ps = part + qs + (size_t) s * n_head * (HD + 2);
        const float m = ps[(size_t) n_head * HD + 2 * h], l = ps[(size_t) n_head * HD + 2 * h + 1];
        const float w = m == -INFINITY ? 0.0f : exp2f(m - M);
        L = fmaf(l, w, L);
        o = fmaf(ps[(size_t) h * HD + d], w, o);
    }
    const float xi = (L > 0.0f ? o * (1.0f / L) : 0.0f) * sig;
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    const float dq = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t qv = q8_1_quant(xi, dq, amax);
    QsaQ81Block* y = xq_out + ((size_t) qi * n_head + h) * (HD / 32) + (d >> 5);
    y->qs[d & 31] = qv;
    if ((d & 31) == 0) y->ds = q8_1_ds(dq, sum);
}



bool launch_i8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};   // the shared-memory opt-in is per device (a layer split runs this on several)
    static int t75[64] = {};     // 1: Turing (the kernel's single-stage layout, Smem2T), 2: not
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!t75[dev]) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        t75[dev] = strata::cc_major_of(major) < 8 ? 1 : 2;   // STRATA_EMULATE_CC counts
    }
    const int bytes = (int) (t75[dev] == 1 ? sizeof(Smem2T) : sizeof(Smem2));
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// ---- v3 (int8 KV, opt-in STRATA_PROMPT_ATTN_IMMA=1): v2's block, pipeline and online softmax, with both products on
// INT8 tensor cores (mma m16n8k32 s8, int32 accumulation).  K and V enter as the int8 codes they are - no int8 -> fp16
// conversion - and the other operand as THREE 8-bit parts: q per (head, 64-dim group) and p * v_scale per (head, chunk)
// scaled to 127, then X = rint(x * 65536) split exactly into h (signed), l (signed) and m (unsigned) bytes - 24 bits,
// as fine as FP32 itself and finer than the FP16 hi + lo split v2 uses (~22 bits).  Each part's int32 sum is exact; the three meet in
// FP32 as h + (l * 256 + m) / 65536 (m unsigned: a u8 x s8 MMA).  INT8 MMA runs ~3.1x FP16's rate on sm_120 (732 vs 233 measured), so three INT8
// MMAs cost about one FP16 MMA where v2 spends two.  p.v takes each thread's 8 consecutive dims across the 8 n-tiles
// (n-tile j, column n = dim n * 8 + j), so a thread reads 8 bytes of a V row per cell and byte-transposes 4 cells.
__device__ __forceinline__ void imma16832(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// the low part's MMA: unsigned A (m in 0..255), signed B
__device__ __forceinline__ void imma16832_us(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// signed A (s8), unsigned B (m in 0..255) for transposed 3-pass Q.K
__device__ __forceinline__ void imma16832_su(int* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
// x (|x| <= 127) as X = rint(x * 65536) = h * 65536 + l * 256 + m exactly: h, l signed bytes, m an unsigned one
__device__ __forceinline__ void split3(float x, int& h, int& l, int& m) {
    const int X = __float2int_rn(x * 65536.0f);
    h = (X + 32768) >> 16;
    const int r = X - (h << 16);   // -32768 .. 32767
    l = r >> 8;                    // -128 .. 127
    m = r & 255;                   // 0 .. 255
}
__device__ __forceinline__ uint32_t pack4(int a, int b, int c, int d) {
    return (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) | ((uint32_t) (d & 0xff) << 24);
}
__device__ __forceinline__ float join3(int h, int l, int m) {   // the parts' exact int32 sums -> h + (l*256 + m)/65536
    return (float) h + (float) ((l << 8) + m) * (1.0f / 65536.0f);
}
// 2-pass exact 16-bit signed split (|x| <= 127 -> X = rint(x * 256) = h * 256 + l, h in -127..127, l in -128..127):
// 8 full bits finer than INT8 KV while cutting IMMA count by 33% and eliminating the 40-byte stack spill in i8v3.
__device__ __forceinline__ void split2(float x, int& h, int& l) {
    const int X = __float2int_rn(x * 256.0f);
    h = (X + 128) >> 8;
    l = X - (h << 8);
}
__device__ __forceinline__ float join2(int h, int l) {
    return (float) h + (float) l * (1.0f / 256.0f);
}
__device__ __forceinline__ void cp_async16_i8_ca(void* dst, const void* src, bool ok) {
#if !STRATA_PA_SM80
    (void) dst; (void) src; (void) ok;
    __trap();
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
#endif
}
// four words of four bytes each (word i = cell i) -> four words of the same byte position across the cells
__device__ __forceinline__ void tr4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t* o) {
    const uint32_t t0 = __byte_perm(w0, w1, 0x5140), t1 = __byte_perm(w0, w1, 0x7362);
    const uint32_t t2 = __byte_perm(w2, w3, 0x5140), t3 = __byte_perm(w2, w3, 0x7362);
    o[0] = __byte_perm(t0, t2, 0x5410);
    o[1] = __byte_perm(t0, t2, 0x7632);
    o[2] = __byte_perm(t1, t3, 0x5410);
    o[3] = __byte_perm(t1, t3, 0x7632);
}

// v3's shared memory: ONE stage of K and one of V per warp (a warp gathers and reads only its own 64-dim slices, so
// reusing a buffer needs only that warp's own order): K(c + 1) is gathered while the block runs softmax(c) and
// p.v(c), V(c + 1) while it runs q.k(c + 1) and softmax(c + 1); and only the 12 real head rows of the partial sums
// and p.  25.5 KB instead of v2's 45.6 KB: three blocks an SM instead of two (one block an SM ran 1.54x slower than
// two - this kernel waits on latency, not on its MMAs).
struct Smem3 {
    int8_t kv[4][2][CH2][64];   // warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[4][2][CH2];        // warp, K/V scale of the cell for the warp's group
    float part[4][G][CH2 + 1];  // q.k per dim group (the 12 head rows)
    float p[G][CH2 + 1];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__global__ void __launch_bounds__(THREADS, 3) prompt_attn_i8v3_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                      const int32_t* __restrict__ ids,
                                                                      const int32_t* __restrict__ steps, int n_kv_heads,
                                                                      int page_size, float scale_log2,
                                                                      float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3& S = *reinterpret_cast<Smem3*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    // q: rows gid / gid + 8 (heads; 12..15 are pad), this warp's 64 dims as the A fragments of two k-steps of 32,
    // three 8-bit parts with a scale per (row, 64-dim group)
    constexpr bool HALF_G = (G <= 8);
    // When G <= 8, rows 8..15 of m16n8k32 are unused; pack h (rows 0..7) + l (rows 8..15) into qa[0]
    // and m (rows 0..7) into qa[1], cutting 1/3 of all IMMAs and eliminating stack spills (0-ULP bit-exact).
    uint32_t qa[HALF_G ? 2 : 3][2][4];
    float qinv[HALF_G ? 1 : 2];
    {
        float x[HALF_G ? 1 : 2][2][2][4];
        float mx[HALF_G ? 1 : 2];
#pragma unroll
        for (int rh = 0; rh < (HALF_G ? 1 : 2); ++rh) {
            mx[rh] = 0.0f;
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < G) v = *reinterpret_cast<const float4*>(q + (size_t) row * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[rh][ks][kh][0] = v.x; x[rh][ks][kh][1] = v.y; x[rh][ks][kh][2] = v.z; x[rh][ks][kh][3] = v.w;
                    mx[rh] = fmaxf(mx[rh], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
        }
        float up[HALF_G ? 1 : 2];
#pragma unroll
        for (int rh = 0; rh < (HALF_G ? 1 : 2); ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
        if constexpr (HALF_G) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[0][ks][kh][e] * up[0], hh[e], ll[e], mm[e]);
                    qa[0][ks][kh * 2 + 0] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[0][ks][kh * 2 + 1] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qa[1][ks][kh * 2 + 0] = pack4(mm[0], mm[1], mm[2], mm[3]);
                    qa[1][ks][kh * 2 + 1] = 0u;
                }
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int rh = r & 1, kh = r >> 1;
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[rh][ks][kh][e] * up[rh], hh[e], ll[e], mm[e]);
                    qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qa[2][ks][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
        }
    }

    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    // this warp's 64-dim slice of K (kv = 0) or V (1) of the chunk whose rows the lanes hold, and the cells' scales
    auto issue = [&](long long r, int kv) {
        const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.kv[warp][kv][0][0] + swz(cell, pc * 16), pool + off, ok);
        }
        const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
        S.sc[warp][kv][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(sc + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    long long r_nxt = row_of(cell_of(lane));   // chunk 0
    issue(r_nxt, 0);
    cp_async_commit();
    issue(r_nxt, 1);
    cp_async_commit();
    r_nxt = row_of(cell_of(CH2 + lane));       // chunk 1
    int cell_nn = cell_of(2 * CH2 + lane);     // chunk 2
    __syncthreads();

    float acc[8][HALF_G ? 2 : 4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f;
        if constexpr (!HALF_G) { acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
    }
    const int8_t* K = &S.kv[warp][0][0][0];
    const int8_t* V = &S.kv[warp][1][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait1();   // K(ci) is in (pending: V(ci))
        __syncwarp();
        // q.k over this warp's 64 dims: n-tile nt holds cells nt * 8 .. + 7 (column n = cell nt * 8 + n)
#pragma unroll 1
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            const int cell = nt * 8 + gid;
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[warp][0][c], s1 = S.sc[warp][0][c + 1];
            if constexpr (HALF_G) {
                int chl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                    b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                    imma16832(chl, qa[0][ks], b);
                    imma16832_us(cm, qa[1][ks], b);
                }
                S.part[warp][gid][c] = join3(chl[0], chl[2], cm[0]) * qinv[0] * s0;
                S.part[warp][gid][c + 1] = join3(chl[1], chl[3], cm[1]) * qinv[0] * s1;
            } else {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                    b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                    imma16832(ch, qa[0][ks], b);
                    imma16832(cl, qa[1][ks], b);
                    imma16832_us(cm, qa[2][ks], b);
                }
                S.part[warp][gid][c] = join3(ch[0], cl[0], cm[0]) * qinv[0] * s0;
                S.part[warp][gid][c + 1] = join3(ch[1], cl[1], cm[1]) * qinv[0] * s1;
                if (gid + 8 < G) {
                    S.part[warp][gid + 8][c] = join3(ch[2], cl[2], cm[2]) * qinv[1] * s0;
                    S.part[warp][gid + 8][c + 1] = join3(ch[3], cl[3], cm[3]) * qinv[1] * s1;
                }
            }
        }
        __syncwarp();   // every lane has read K(ci) and its scales
        if (more) issue(r_nxt, 0);
        cp_async_commit();
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): rows 0..11, 8 threads a row (warp 3 idles)
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        cp_async_wait1();   // V(ci) is in (pending: K(ci + 1))
        __syncwarp();
        // p.v over this warp's 64 dims: A = p * v_scale (rows gid / gid + 8, k = the chunk's 32 cells) in three parts
        // scaled per row; B = V (k = cells, n-tile j column n = dim n * 8 + j)
        {
            uint32_t pa[HALF_G ? 2 : 3][4];
            float pinv[HALF_G ? 1 : 2];
            if constexpr (HALF_G) {
                float a[2][4], mx = 0.0f;
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int cb = kh * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        a[kh][e] = S.p[gid][cb + e] * S.sc[warp][1][cb + e];
                        mx = fmaxf(mx, a[kh][e]);
                    }
                }
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
                pinv[0] = mx * (1.0f / 127.0f);
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(a[kh][e] * up, hh[e], ll[e], mm[e]);
                    pa[0][kh * 2 + 0] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[0][kh * 2 + 1] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    pa[1][kh * 2 + 0] = pack4(mm[0], mm[1], mm[2], mm[3]);
                    pa[1][kh * 2 + 1] = 0u;
                }
            } else {
                float a[4][4], mx[2] = {0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        a[r][e] = row < G ? S.p[row][cb + e] * S.sc[warp][1][cb + e] : 0.0f;
                        mx[r & 1] = fmaxf(mx[r & 1], a[r][e]);
                    }
                }
                float up[2];
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
                    up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                    pinv[rh] = mx[rh] * (1.0f / 127.0f);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(a[r][e] * up[r & 1], hh[e], ll[e], mm[e]);
                    pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    pa[2][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
            }
            uint32_t bv[2][8];
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint2 w = *reinterpret_cast<const uint2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                    lo[e] = w.x;
                    hi[e] = w.y;
                }
                tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
            }
            __syncwarp();
            if (more) issue(r_nxt, 1);
            cp_async_commit();
            const float a0 = S.alpha[gid];
            if constexpr (HALF_G) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int chl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    const uint32_t b[2] = {bv[0][j], bv[1][j]};
                    imma16832(chl, pa[0], b);
                    imma16832_us(cm, pa[1], b);
                    acc[j][0] = fmaf(acc[j][0], a0, join3(chl[0], chl[2], cm[0]) * pinv[0]);
                    acc[j][1] = fmaf(acc[j][1], a0, join3(chl[1], chl[3], cm[1]) * pinv[0]);
                }
            } else {
                const float a1 = S.alpha[gid + 8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    const uint32_t b[2] = {bv[0][j], bv[1][j]};
                    imma16832(ch, pa[0], b);
                    imma16832(cl, pa[1], b);
                    imma16832_us(cm, pa[2], b);
                    acc[j][0] = fmaf(acc[j][0], a0, join3(ch[0], cl[0], cm[0]) * pinv[0]);
                    acc[j][1] = fmaf(acc[j][1], a0, join3(ch[1], cl[1], cm[1]) * pinv[0]);
                    acc[j][2] = fmaf(acc[j][2], a1, join3(ch[2], cl[2], cm[2]) * pinv[1]);
                    acc[j][3] = fmaf(acc[j][3], a1, join3(ch[3], cl[3], cm[3]) * pinv[1]);
                }
            }
        }
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * CH2 + lane);
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = gid + 8 < G ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {   // column 2 * tig is dim 16 * tig + j, column 2 * tig + 1 dim 16 * tig + 8 + j
        const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
        attn[(size_t) gid * HD + d0] = acc[j][0] * i0;
        attn[(size_t) gid * HD + d1] = acc[j][1] * i0;
        if constexpr (!HALF_G) {
            if (gid + 8 < G) {
                attn[(size_t) (gid + 8) * HD + d0] = acc[j][2] * i1;
                attn[(size_t) (gid + 8) * HD + d1] = acc[j][3] * i1;
            }
        }
    }
}

#if !defined(__HIPCC__) && defined(STRATA_Q4_OPT)
struct Stripe {
    int8_t kv[4][2][CH2][64];   // warp, K/V, cell, 64 dims in 16-byte pieces XOR-swizzled by the cell
    float sc[4][2][CH2];        // warp, K/V scale of the cell for the warp's group
    alignas(16) float part[4][G][CH2];  // q.k per dim group (the 12 head rows)
    alignas(16) float p[G][CH2];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

template<bool Gated>
__global__ void __launch_bounds__(THREADS, 3) staged_attention(const float* __restrict__ q, QsaAttnPools p,
                                                                      const int32_t* __restrict__ ids,
                                                                      const int32_t* __restrict__ steps, int,
                                                                      int, float scale_log2,
                                                                      float* __restrict__ attn, int cap, const float* __restrict__ qf, uint16_t* __restrict__ o16, int ld) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr int page_size=4,n_kv_heads=2;
    static_assert(G==8);
    Stripe& S = *reinterpret_cast<Stripe*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr(!Gated) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    static_assert(G==8 && CH2==32);
    float run_max=-INFINITY, run_sum=0.0f;

    // q: rows gid / gid + 8 (heads; 12..15 are pad), this warp's 64 dims as the A fragments of two k-steps of 32,
    // three 8-bit parts with a scale per (row, 64-dim group)
    constexpr bool HALF_G = (G <= 8);
    // When G <= 8, rows 8..15 of m16n8k32 are unused; pack h (rows 0..7) + l (rows 8..15) into qa[0]
    // and m (rows 0..7) into qa[1], cutting 1/3 of all IMMAs and eliminating stack spills (0-ULP bit-exact).
    uint32_t qa[HALF_G ? 2 : 3][2][4];
    float qinv[HALF_G ? 1 : 2];
    {
        float x[HALF_G ? 1 : 2][2][2][4];
        float mx[HALF_G ? 1 : 2];
#pragma unroll
        for (int rh = 0; rh < (HALF_G ? 1 : 2); ++rh) {
            mx[rh] = 0.0f;
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < G) v = *reinterpret_cast<const float4*>(q + (size_t) row * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[rh][ks][kh][0] = v.x; x[rh][ks][kh][1] = v.y; x[rh][ks][kh][2] = v.z; x[rh][ks][kh][3] = v.w;
                    mx[rh] = fmaxf(mx[rh], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
        }
        float up[HALF_G ? 1 : 2];
#pragma unroll
        for (int rh = 0; rh < (HALF_G ? 1 : 2); ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
        if constexpr (HALF_G) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[0][ks][kh][e] * up[0], hh[e], ll[e], mm[e]);
                    qa[0][ks][kh * 2 + 0] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[0][ks][kh * 2 + 1] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qa[1][ks][kh * 2 + 0] = pack4(mm[0], mm[1], mm[2], mm[3]);
                    qa[1][ks][kh * 2 + 1] = 0u;
                }
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int rh = r & 1, kh = r >> 1;
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[rh][ks][kh][e] * up[rh], hh[e], ll[e], mm[e]);
                    qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qa[2][ks][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
        }
    }

    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> int {
        if (cell < 0) return -1;
        const int page = (int) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    // this warp's 64-dim slice of K (kv = 0) or V (1) of the chunk whose rows the lanes hold, and the cells' scales
    auto issue = [&](int r, int kv) {
        const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const int rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.kv[warp][kv][0][0] + swz(cell, pc * 16), pool + off, ok);
        }
        const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
        S.sc[warp][kv][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(sc + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    int r_nxt = row_of(cell_of(lane));   // chunk 0
    issue(r_nxt, 0);
    cp_async_commit();
    issue(r_nxt, 1);
    cp_async_commit();
    r_nxt = row_of(cell_of(CH2 + lane));       // chunk 1
    int cell_nn = cell_of(2 * CH2 + lane);     // chunk 2
    __syncthreads();

    float acc[8][HALF_G ? 2 : 4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f;
        if constexpr (!HALF_G) { acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
    }
    const int8_t* K = &S.kv[warp][0][0][0];
    const int8_t* V = &S.kv[warp][1][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait1();   // K(ci) is in (pending: V(ci))
        __syncwarp();
        // q.k over this warp's 64 dims: n-tile nt holds cells nt * 8 .. + 7 (column n = cell nt * 8 + n)
#pragma unroll 1
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            const int cell = nt * 8 + gid;
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[warp][0][c], s1 = S.sc[warp][0][c + 1];
            if constexpr (HALF_G) {
                int chl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                    b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                    imma16832(chl, qa[0][ks], b);
                    imma16832_us(cm, qa[1][ks], b);
                }
                const float x0=join3(chl[0], chl[2], cm[0]) * qinv[0] * s0;
                const float x1=join3(chl[1], chl[3], cm[1]) * qinv[0] * s1;
                *reinterpret_cast<float2*>(&S.part[warp][gid][c ^ ((gid & 3)<<3)])=make_float2(x0,x1);
            } else {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                    b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                    imma16832(ch, qa[0][ks], b);
                    imma16832(cl, qa[1][ks], b);
                    imma16832_us(cm, qa[2][ks], b);
                }
                S.part[warp][gid][c] = join3(ch[0], cl[0], cm[0]) * qinv[0] * s0;
                S.part[warp][gid][c + 1] = join3(ch[1], cl[1], cm[1]) * qinv[0] * s1;
                if (gid + 8 < G) {
                    S.part[warp][gid + 8][c] = join3(ch[2], cl[2], cm[2]) * qinv[1] * s0;
                    S.part[warp][gid + 8][c + 1] = join3(ch[3], cl[3], cm[3]) * qinv[1] * s1;
                }
            }
        }
        __syncwarp();   // every lane has read K(ci) and its scales
        if (more) issue(r_nxt, 0);
        cp_async_commit();
        __syncthreads();
        if (t < 64) {
            const int r=t>>3, sub=t&7;
            const int where=(sub^((r&3)<<1))*4;
            float4 u[4];
#pragma unroll
            for (int k=0;k<4;k++) u[k]=*reinterpret_cast<const float4*>(&S.part[k][r][where]);
            float x[4]={
                (((u[0].x+u[1].x)+u[2].x)+u[3].x)*scale_log2,
                (((u[0].y+u[1].y)+u[2].y)+u[3].y)*scale_log2,
                (((u[0].z+u[1].z)+u[2].z)+u[3].z)*scale_log2,
                (((u[0].w+u[1].w)+u[2].w)+u[3].w)*scale_log2};
            float mx=-INFINITY;
#pragma unroll
            for(int j=0;j<4;j++){
                if(c0+sub*4+j>=n)x[j]=-INFINITY;
                mx=fmaxf(mx,x[j]);
            }
#pragma unroll
            for(int o=1;o<8;o<<=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,o));
            const float m_new=fmaxf(run_max,mx);
            float sum=0.0f,pr[4];
#pragma unroll
            for(int j=0;j<4;j++){
                pr[j]=x[j]==-INFINITY?0.0f:exp2f(x[j]-m_new);
                sum+=pr[j];
            }
            *reinterpret_cast<float4*>(&S.p[r][(sub^((r&1)<<2))*4])=make_float4(pr[0],pr[1],pr[2],pr[3]);
#pragma unroll
            for(int o=1;o<8;o<<=1)sum+=__shfl_xor_sync(0xffffffffu,sum,o);
            if(sub==0){
                const float a=run_max==-INFINITY?0.0f:exp2f(run_max-m_new);
                S.alpha[r]=a;
                run_sum=fmaf(run_sum,a,sum);
            }
            run_max=m_new;
        }
        __syncthreads();
        cp_async_wait1();   // V(ci) is in (pending: K(ci + 1))
        __syncwarp();
        // p.v over this warp's 64 dims: A = p * v_scale (rows gid / gid + 8, k = the chunk's 32 cells) in three parts
        // scaled per row; B = V (k = cells, n-tile j column n = dim n * 8 + j)
        {
            uint32_t pa[HALF_G ? 2 : 3][4];
            float pinv[HALF_G ? 1 : 2];
            if constexpr (HALF_G) {
                float a[2][4], mx = 0.0f;
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int cb=kh*16+tig*4;
                    const float4 p4=*reinterpret_cast<float4*>(&S.p[gid][cb ^ ((gid&1)<<4)]);
                    const float4 v4=*reinterpret_cast<float4*>(&S.sc[warp][1][cb]);
                    a[kh][0]=p4.x*v4.x;a[kh][1]=p4.y*v4.y;
                    a[kh][2]=p4.z*v4.z;a[kh][3]=p4.w*v4.w;
#pragma unroll
                    for(int j=0;j<4;j++)mx=fmaxf(mx,a[kh][j]);
                }
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
                pinv[0] = mx * (1.0f / 127.0f);
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(a[kh][e] * up, hh[e], ll[e], mm[e]);
                    pa[0][kh * 2 + 0] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[0][kh * 2 + 1] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    pa[1][kh * 2 + 0] = pack4(mm[0], mm[1], mm[2], mm[3]);
                    pa[1][kh * 2 + 1] = 0u;
                }
            } else {
                float a[4][4], mx[2] = {0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        a[r][e] = row < G ? S.p[row][cb + e] * S.sc[warp][1][cb + e] : 0.0f;
                        mx[r & 1] = fmaxf(mx[r & 1], a[r][e]);
                    }
                }
                float up[2];
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
                    up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                    pinv[rh] = mx[rh] * (1.0f / 127.0f);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(a[r][e] * up[r & 1], hh[e], ll[e], mm[e]);
                    pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    pa[2][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
            }
            uint32_t bv[2][8];
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint2 w = *reinterpret_cast<const uint2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                    lo[e] = w.x;
                    hi[e] = w.y;
                }
                tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
            }
            __syncwarp();
            if (more) issue(r_nxt, 1);
            cp_async_commit();
            const float a0 = S.alpha[gid];
            if constexpr (HALF_G) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int chl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    const uint32_t b[2] = {bv[0][j], bv[1][j]};
                    imma16832(chl, pa[0], b);
                    imma16832_us(cm, pa[1], b);
                    acc[j][0] = fmaf(acc[j][0], a0, join3(chl[0], chl[2], cm[0]) * pinv[0]);
                    acc[j][1] = fmaf(acc[j][1], a0, join3(chl[1], chl[3], cm[1]) * pinv[0]);
                }
            } else {
                const float a1 = S.alpha[gid + 8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    const uint32_t b[2] = {bv[0][j], bv[1][j]};
                    imma16832(ch, pa[0], b);
                    imma16832(cl, pa[1], b);
                    imma16832_us(cm, pa[2], b);
                    acc[j][0] = fmaf(acc[j][0], a0, join3(ch[0], cl[0], cm[0]) * pinv[0]);
                    acc[j][1] = fmaf(acc[j][1], a0, join3(ch[1], cl[1], cm[1]) * pinv[0]);
                    acc[j][2] = fmaf(acc[j][2], a1, join3(ch[2], cl[2], cm[2]) * pinv[1]);
                    acc[j][3] = fmaf(acc[j][3], a1, join3(ch[3], cl[3], cm[3]) * pinv[1]);
                }
            }
        }
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * CH2 + lane);
    }
    if(t<64 && !(t&7))S.lsum[t>>3]=run_sum;
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = gid + 8 < G ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {   // column 2 * tig is dim 16 * tig + j, column 2 * tig + 1 dim 16 * tig + 8 + j
        const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
        const float r0=acc[j][0]*i0, r1=acc[j][1]*i0;
        if constexpr(Gated){
            const int h=kvh*G+gid;
            const float *gates=qf+((size_t)qi*n_head+h)*2*HD+HD;
            uint16_t *out=o16+(size_t)qi*ld+h*HD;
            out[d0]=__half_as_ushort(__float2half_rn(r0*(1.0f/(1.0f+expf(-gates[d0])))));
            out[d1]=__half_as_ushort(__float2half_rn(r1*(1.0f/(1.0f+expf(-gates[d1])))));
        } else {
            attn[(size_t)gid*HD+d0]=r0;
            attn[(size_t)gid*HD+d1]=r1;
        }
    }
}




#endif
bool launch_i8v3(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8v3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        // the shared-memory side of the L1 split as large as it goes, so three blocks fit an SM
        cudaFuncSetAttribute(prompt_attn_i8v3_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (v3): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

#if !defined(__HIPCC__)
// PR 3.1 (STRATA_QSA_K8V4_TC): hybrid k8v4 prompt attention using m16n8k32 INT8 Tensor Core QK^T (cp.async pipelined)
// + register-unpacked 4-bit Q4_0 V with pre-scaled hi+lo FP16 m16n8k16 PV.
struct Smem3K8V4 {
    int8_t k[4][CH2][64];        // warp, cell, 64 dims XOR-swizzled by cell (8 KiB)
    __half vh[4][CH2][64 + 8];   // warp, cell, 64 pre-scaled FP16 V dims + 8 pad (18 KiB)
    float sc[4][CH2];            // warp, K scale per cell
    float part[4][G][CH2 + 1];   // q.k partials per dim group
    float p[G][CH2 + 1];         // softmax weights
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__device__ __forceinline__ void cp_async_wait0() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__global__ void __launch_bounds__(THREADS, 2)
prompt_attn_i8v3_k8v4_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                             const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                             float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3K8V4& S = *reinterpret_cast<Smem3K8V4*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    // Q quantized into 3 8-bit parts per (row, 64-dim group) for exact m16n8k32 IMMA QK^T
    uint32_t qa[3][2][4];
    float qinv[2];
    {
        float x[2][2][2][4];
        float mx[2] = {0.0f, 0.0f};
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < G) v = *reinterpret_cast<const float4*>(q + (size_t) row * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[rh][ks][kh][0] = v.x; x[rh][ks][kh][1] = v.y; x[rh][ks][kh][2] = v.z; x[rh][ks][kh][3] = v.w;
                    mx[rh] = fmaxf(mx[rh], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
        }
        float up[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rh = r & 1, kh = r >> 1;
                int hh[4], ll[4], mm[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) split3(x[rh][ks][kh][e] * up[rh], hh[e], ll[e], mm[e]);
                qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                qa[2][ks][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
            }
    }

    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto issue_k = [&](long long r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.k[warp][0][0] + swz(cell, pc * 16), p.k_q + off, ok);
        }
        S.sc[warp][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };

    constexpr int Q4_BLKS = HD / QK4_0;
    constexpr int Q4_ROW_BYTES = Q4_BLKS * (int) sizeof(block_q4_0);
    auto unpack_v_q4 = [&](long long r) {
        __half* dst = &S.vh[warp][lane][0];
        if (r < 0) {
            uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int i = 0; i < 8; ++i) reinterpret_cast<uint4*>(dst)[i] = z;
            return;
        }
        // 2 consecutive block_q4_0 = 36 bytes = 9 x uint32_t (4-byte aligned since Q4_ROW_BYTES=144, warp*36 % 4 == 0).
        // Cuts 18 x 16-bit global loads to 9 x 32-bit loads and writes 16 packed __half2 SMEM stores (bit-exact RN-FP16).
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(p.v_q4 + (size_t) r * Q4_ROW_BYTES + (size_t) warp * 36);
        uint32_t raw[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) raw[k] = __ldg(w32 + k);
        const float d0 = __half2float(__ushort_as_half((uint16_t) (raw[0] & 0xFFFFu)));
        const float d1 = __half2float(__ushort_as_half((uint16_t) (raw[4] >> 16)));
        __half2* out2 = reinterpret_cast<__half2*>(dst);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q0 = __byte_perm(raw[j], raw[j + 1], 0x5432u);
            const uint8_t b0 = (uint8_t) (q0 & 0xFFu), b1 = (uint8_t) ((q0 >> 8) & 0xFFu);
            const uint8_t b2 = (uint8_t) ((q0 >> 16) & 0xFFu), b3 = (uint8_t) (q0 >> 24);
            out2[2 * j]         = __float22half2_rn(make_float2((float) ((int) (b0 & 0x0Fu) - 8) * d0, (float) ((int) (b1 & 0x0Fu) - 8) * d0));
            out2[2 * j + 1]     = __float22half2_rn(make_float2((float) ((int) (b2 & 0x0Fu) - 8) * d0, (float) ((int) (b3 & 0x0Fu) - 8) * d0));
            out2[2 * j + 8]     = __float22half2_rn(make_float2((float) ((int) (b0 >> 4) - 8) * d0, (float) ((int) (b1 >> 4) - 8) * d0));
            out2[2 * j + 8 + 1] = __float22half2_rn(make_float2((float) ((int) (b2 >> 4) - 8) * d0, (float) ((int) (b3 >> 4) - 8) * d0));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q1 = raw[5 + j];
            const uint8_t b0 = (uint8_t) (q1 & 0xFFu), b1 = (uint8_t) ((q1 >> 8) & 0xFFu);
            const uint8_t b2 = (uint8_t) ((q1 >> 16) & 0xFFu), b3 = (uint8_t) (q1 >> 24);
            out2[16 + 2 * j]         = __float22half2_rn(make_float2((float) ((int) (b0 & 0x0Fu) - 8) * d1, (float) ((int) (b1 & 0x0Fu) - 8) * d1));
            out2[16 + 2 * j + 1]     = __float22half2_rn(make_float2((float) ((int) (b2 & 0x0Fu) - 8) * d1, (float) ((int) (b3 & 0x0Fu) - 8) * d1));
            out2[16 + 2 * j + 8]     = __float22half2_rn(make_float2((float) ((int) (b0 >> 4) - 8) * d1, (float) ((int) (b1 >> 4) - 8) * d1));
            out2[16 + 2 * j + 8 + 1] = __float22half2_rn(make_float2((float) ((int) (b2 >> 4) - 8) * d1, (float) ((int) (b3 >> 4) - 8) * d1));
        }
    };

    long long r_cur = row_of(cell_of(lane));
    long long r_nxt = row_of(cell_of(CH2 + lane));
    int cell_nn = cell_of(2 * CH2 + lane);
    if (n_chunks > 0) {
        issue_k(r_cur);
        cp_async_commit();
    }
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int8_t* K = &S.k[warp][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait0();
        __syncwarp();
        // 1. INT8 m16n8k32 IMMA QK^T
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                imma16832(ch, qa[0][ks], b);
                imma16832(cl, qa[1][ks], b);
                imma16832_us(cm, qa[2][ks], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[warp][c], s1 = S.sc[warp][c + 1];
            S.part[warp][gid][c] = join3(ch[0], cl[0], cm[0]) * qinv[0] * s0;
            S.part[warp][gid][c + 1] = join3(ch[1], cl[1], cm[1]) * qinv[0] * s1;
            if (gid + 8 < G) {
                S.part[warp][gid + 8][c] = join3(ch[2], cl[2], cm[2]) * qinv[1] * s0;
                S.part[warp][gid + 8][c + 1] = join3(ch[3], cl[3], cm[3]) * qinv[1] * s1;
            }
        }
        __syncwarp();
        if (more) {
            issue_k(r_nxt);
            cp_async_commit();
        }
        __syncthreads();
        // 2. Online softmax over the 4 dim groups
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        // Unpack V(ci) in parallel with next-chunk K cp.async (separate SMEM buffer S.vh)
        unpack_v_q4(r_cur);
        __syncthreads();

        // 3. Pre-scaled FP16 PV via hi+lo m16n8k16 MMA
        uint32_t pah[2][4], pal[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16 + 2 * tig;
            const int k1 = k0 + 8;
            auto pack_hl = [&](int row, int kc, uint32_t& hi_out, uint32_t& lo_out) {
                const float v0 = row < G ? S.p[row][kc] : 0.0f;
                const float v1 = row < G ? S.p[row][kc + 1] : 0.0f;
                const __half h0 = __float2half_rn(v0), h1 = __float2half_rn(v1);
                const __half l0 = __float2half_rn(v0 - __half2float(h0));
                const __half l1 = __float2half_rn(v1 - __half2float(h1));
                const __half2 h2 = __halves2half2(h0, h1);
                const __half2 l2 = __halves2half2(l0, l1);
                hi_out = *reinterpret_cast<const uint32_t*>(&h2);
                lo_out = *reinterpret_cast<const uint32_t*>(&l2);
            };
            pack_hl(gid,     k0, pah[ks][0], pal[ks][0]);
            pack_hl(gid + 8, k0, pah[ks][1], pal[ks][1]);
            pack_hl(gid,     k1, pah[ks][2], pal[ks][2]);
            pack_hl(gid + 8, k1, pah[ks][3], pal[ks][3]);
        }
        const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int dn = j * 8 + gid;
            float pv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k0 = ks * 16 + 2 * tig;
                const int k1 = k0 + 8;
                const __half2 b0h = __halves2half2(S.vh[warp][k0][dn], S.vh[warp][k0 + 1][dn]);
                const __half2 b1h = __halves2half2(S.vh[warp][k1][dn], S.vh[warp][k1 + 1][dn]);
                const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(&b0h), *reinterpret_cast<const uint32_t*>(&b1h)};
                mma16816(pv, pah[ks], b);
                mma16816(pv, pal[ks], b);
            }
            acc[j][0] = fmaf(acc[j][0], a0, pv[0]);
            acc[j][1] = fmaf(acc[j][1], a0, pv[1]);
            acc[j][2] = fmaf(acc[j][2], a1, pv[2]);
            acc[j][3] = fmaf(acc[j][3], a1, pv[3]);
        }
        r_cur = r_nxt;
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * CH2 + lane);
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = gid + 8 < G ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d0 = dim0 + j * 8 + 2 * tig;
        attn[(size_t) gid * HD + d0]     = acc[j][0] * i0;
        attn[(size_t) gid * HD + d0 + 1] = acc[j][1] * i0;
        if (gid + 8 < G) {
            attn[(size_t) (gid + 8) * HD + d0]     = acc[j][2] * i1;
            attn[(size_t) (gid + 8) * HD + d0 + 1] = acc[j][3] * i1;
        }
    }
}

bool k8v4_tc_enabled() {
    auto flag_on = [](const char* k) -> bool {
        const char* v = std::getenv(k);
        return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
    };
    if (flag_on("STRATA_EXACT") || flag_on("STRATA_Q4_ARCH_EXACT") || flag_on("STRATA_QSA_K8V4_TC_EXACT")) return false;
    const char* v = std::getenv("STRATA_QSA_K8V4_TC");
    if (v && v[0]) return flag_on("STRATA_QSA_K8V4_TC");
    return flag_on("STRATA_Q4_ARCH");
}

bool launch_i8v3_k8v4(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                      const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3K8V4);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8v3_k8v4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cudaFuncSetAttribute(prompt_attn_i8v3_k8v4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_k8v4_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (i8v3_k8v4): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif

#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
// K1 (STRATA_QSA_Q4_I8V3): native m16n8k32 INT8 Tensor Core prompt attention for --kv q4_0 (KV_MODE=4).
// Unpacks 2 consecutive block_q4_0 (36 bytes = 9 x uint32_t coalesced __ldg) straight into exact int8 [-8,+7]
// in XOR-swizzled shared memory (shared K/V buffer -> 17.3 KiB SMEM -> 3+ CTAs/SM), using 16-bit signed split2
// (12 bits finer than 4-bit KV, 33% fewer IMMAs than split3, 0 stack spills) for both QK^T and per-32-scale PV.
struct Smem3Q4 {
    int8_t kv[4][CH2][64];       // warp, cell, 64 dims XOR-swizzled by cell (8 KiB, reused for K then V)
    float sc[4][2][CH2];         // warp, half (0=dims 0..31, 1=dims 32..63), cell (1 KiB, reused K then V)
    float part[4][G][CH2 + 1];   // q.k partials per dim group
    float p[G][CH2 + 1];         // softmax weights
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__global__ void __launch_bounds__(THREADS, 3)
prompt_attn_i8v3_q4_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                           const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                           float* __restrict__ attn, int cap) {
#if STRATA_PA_SM80
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3Q4& S = *reinterpret_cast<Smem3Q4*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    // Q quantized into 2 signed 8-bit parts (16-bit exact split2) per (row, 64-dim group)
    uint32_t qa[2][2][4];
    float qinv[2];
    {
        float x[2][2][2][4];
        float mx[2] = {0.0f, 0.0f};
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < G) v = *reinterpret_cast<const float4*>(q + (size_t) row * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[rh][ks][kh][0] = v.x; x[rh][ks][kh][1] = v.y; x[rh][ks][kh][2] = v.z; x[rh][ks][kh][3] = v.w;
                    mx[rh] = fmaxf(mx[rh], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
        }
        float up[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rh = r & 1, kh = r >> 1;
                int hh[4], ll[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) split2(x[rh][ks][kh][e] * up[rh], hh[e], ll[e]);
                qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
            }
    }

    constexpr int Q4_BLKS = HD / QK4_0;
    constexpr int Q4_ROW_BYTES = Q4_BLKS * (int) sizeof(block_q4_0);
    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto unpack_q4_i8 = [&](const uint8_t* pool, long long r) {
        int8_t* dst = &S.kv[warp][0][0];
        if (r < 0) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst + swz(lane, 0))  = z;
            *reinterpret_cast<uint4*>(dst + swz(lane, 16)) = z;
            *reinterpret_cast<uint4*>(dst + swz(lane, 32)) = z;
            *reinterpret_cast<uint4*>(dst + swz(lane, 48)) = z;
            S.sc[warp][0][lane] = 0.0f;
            S.sc[warp][1][lane] = 0.0f;
            return;
        }
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(pool + (size_t) r * Q4_ROW_BYTES + (size_t) warp * 36);
        uint32_t raw[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) raw[k] = __ldg(w32 + k);
        S.sc[warp][0][lane] = __half2float(__ushort_as_half((uint16_t) (raw[0] & 0xFFFFu)));
        S.sc[warp][1][lane] = __half2float(__ushort_as_half((uint16_t) (raw[4] >> 16)));
        uint32_t q0[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) q0[j] = __byte_perm(raw[j], raw[j + 1], 0x5432u);
        const uint4 lo0 = make_uint4(
            __vsub4(q0[0] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(q0[1] & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4(q0[2] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(q0[3] & 0x0F0F0F0Fu, 0x08080808u));
        const uint4 hi0 = make_uint4(
            __vsub4((q0[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((q0[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4((q0[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((q0[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
        const uint4 lo1 = make_uint4(
            __vsub4(raw[5] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(raw[6] & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4(raw[7] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(raw[8] & 0x0F0F0F0Fu, 0x08080808u));
        const uint4 hi1 = make_uint4(
            __vsub4((raw[5] >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((raw[6] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4((raw[7] >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((raw[8] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
        *reinterpret_cast<uint4*>(dst + swz(lane, 0))  = lo0;
        *reinterpret_cast<uint4*>(dst + swz(lane, 16)) = hi0;
        *reinterpret_cast<uint4*>(dst + swz(lane, 32)) = lo1;
        *reinterpret_cast<uint4*>(dst + swz(lane, 48)) = hi1;
    };

    long long r_cur = row_of(cell_of(lane));
    long long r_nxt = row_of(cell_of(CH2 + lane));
    int cell_nn = cell_of(2 * CH2 + lane);
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int8_t* KV = &S.kv[warp][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        // 1. Unpack K(ci) into warp's shared buffer and compute QK^T via INT8 m16n8k32 IMMA
        unpack_q4_i8(p.k_q4, r_cur);
        __syncwarp();
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            int ch0[4] = {0, 0, 0, 0}, cl0[4] = {0, 0, 0, 0};
            int ch1[4] = {0, 0, 0, 0}, cl1[4] = {0, 0, 0, 0};
            const int cell = nt * 8 + gid;
            {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(KV + swz(cell, tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(KV + swz(cell, 16 + tig * 4));
                imma16832(ch0, qa[0][0], b);
                imma16832(cl0, qa[1][0], b);
            }
            {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(KV + swz(cell, 32 + tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(KV + swz(cell, 48 + tig * 4));
                imma16832(ch1, qa[0][1], b);
                imma16832(cl1, qa[1][1], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0a = S.sc[warp][0][c], s0b = S.sc[warp][1][c];
            const float s1a = S.sc[warp][0][c + 1], s1b = S.sc[warp][1][c + 1];
            S.part[warp][gid][c]     = (join2(ch0[0], cl0[0]) * s0a + join2(ch1[0], cl1[0]) * s0b) * qinv[0];
            S.part[warp][gid][c + 1] = (join2(ch0[1], cl0[1]) * s1a + join2(ch1[1], cl1[1]) * s1b) * qinv[0];
            if (gid + 8 < G) {
                S.part[warp][gid + 8][c]     = (join2(ch0[2], cl0[2]) * s0a + join2(ch1[2], cl1[2]) * s0b) * qinv[1];
                S.part[warp][gid + 8][c + 1] = (join2(ch0[3], cl0[3]) * s1a + join2(ch1[3], cl1[3]) * s1b) * qinv[1];
            }
        }
        __syncthreads();

        // 2. Online softmax over the 4 dim groups + unpack V(ci) into S.kv[warp]
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        unpack_q4_i8(p.v_q4, r_cur);
        __syncthreads();

        // 3. INT8 m16n8k32 IMMA PV in two 32-dim scale halves (exact per-32 q4_0 V scales)
        const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t pa[2][4];
            float pinv[2];
            {
                float a[4][4], mx[2] = {0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float val = row < G ? S.p[row][cb + e] * S.sc[warp][half][cb + e] : 0.0f;
                        a[r][e] = val;
                        mx[r & 1] = fmaxf(mx[r & 1], fabsf(val));
                    }
                }
                float up[2];
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
                    up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                    pinv[rh] = mx[rh] * (1.0f / 127.0f);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int hh[4], ll[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(a[r][e] * up[r & 1], hh[e], ll[e]);
                    pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                }
            }
            uint32_t bv[2][4];
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    w[e] = *reinterpret_cast<const uint32_t*>(KV + swz(kh * 16 + tig * 4 + e, half * 32 + gid * 4));
                tr4x4(w[0], w[1], w[2], w[3], &bv[kh][0]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
                const uint32_t b[2] = {bv[0][j], bv[1][j]};
                imma16832(ch, pa[0], b);
                imma16832(cl, pa[1], b);
                const int idx = half * 4 + j;
                acc[idx][0] = fmaf(acc[idx][0], a0, join2(ch[0], cl[0]) * pinv[0]);
                acc[idx][1] = fmaf(acc[idx][1], a0, join2(ch[1], cl[1]) * pinv[0]);
                acc[idx][2] = fmaf(acc[idx][2], a1, join2(ch[2], cl[2]) * pinv[1]);
                acc[idx][3] = fmaf(acc[idx][3], a1, join2(ch[3], cl[3]) * pinv[1]);
            }
        }
        __syncwarp();
        r_cur = r_nxt;
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * CH2 + lane);
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = gid + 8 < G ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d0 = dim0 + half * 32 + 8 * tig + j;
            const int d1 = d0 + 4;
            const int idx = half * 4 + j;
            attn[(size_t) gid * HD + d0] = acc[idx][0] * i0;
            attn[(size_t) gid * HD + d1] = acc[idx][1] * i0;
            if (gid + 8 < G) {
                attn[(size_t) (gid + 8) * HD + d0] = acc[idx][2] * i1;
                attn[(size_t) (gid + 8) * HD + d1] = acc[idx][3] * i1;
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2; (void) attn; (void) cap;
    __trap();
#endif
}

bool q4_i8v3_enabled() {
    auto flag_on = [](const char* k) -> bool {
        const char* v = std::getenv(k);
        return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
    };
    if (flag_on("STRATA_EXACT")) return false;
    const char* v = std::getenv("STRATA_QSA_Q4_I8V3");
    if (v && v[0]) return flag_on("STRATA_QSA_Q4_I8V3");
    return false;   // opt-in: an unmeasured perf path must leave the default launch<4> untouched
}

bool launch_i8v3_q4(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                    const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3Q4);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        cudaFuncAttributes fa = {};
        if (cudaFuncGetAttributes(&fa, prompt_attn_i8v3_q4_kernel) != cudaSuccess || fa.binaryVersion < 80) {
            cudaGetLastError();
            return false;   // no sm_80+ SASS in this build: fall back to the FP16 mode-4 kernel
        }
        if (cudaFuncSetAttribute(prompt_attn_i8v3_q4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cudaFuncSetAttribute(prompt_attn_i8v3_q4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_q4_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (i8v3_q4): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif


#if !defined(__HIPCC__)
// R36 (P4, STRATA_PA_I8_TR=1..4, G == 8, sm_80+): transposed native mma.m16n8k32 (129.6 TOPS vs 64.8 TOPS m8n8k16)
// single-query 24-bit INT8 KV prompt attention.
//   - K * Q^T: A = K[16,32] (2 m-tiles) x B = Q[8,32] (all G=8 heads) -> 12 native m16n8k32 instead of 48 m8n8k16.
//   - V^T * P^T: A = V^T[16,32] (4 m-tiles covering 64 dims) x B = P^T[8,32] -> 12 native m16n8k32 instead of 48 m8n8k16.
//   - Unsigned 24-bit split3_u on non-negative P * v_scale (2x finer resolution, half the ALU, s8*u8 MMA).
//   - Non-blocking k_scale / v_scale prefetch into registers overlapped with cp.async + compute.
//   - Power-of-two page_size shift/mask, 32-bit row shuffles, 0-bank-conflict float4 S.part[36] / S.p[48] (4 CTAs/SM).
//   - Mode 1: cp.async.cg no-swz | Mode 2: cp.async.ca + 4-CTA/SM swizzle | Mode 3: cp.async.ca no-swz | Mode 4: cg + swz.
template <bool USE_CA>
__device__ __forceinline__ void cp_async16_tr(void* smem, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem; (void) gmem; (void) valid;
    __trap();
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    if constexpr (USE_CA) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    }
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x4_v3(uint32_t* a, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) a; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_addr) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ uint32_t swz_p2t(int row, int c16) {
    return (uint32_t) ((row << 6) | (((c16 ^ ((row >> 1) & 3) ^ ((row >> 3) & 1)) & 3) << 4));
}
__device__ __forceinline__ float pa_rcp_exact(float d) {
#if STRATA_PA_SM80
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.0f), r);
    return fmaf(r, fmaf(-d, r, 1.0f), r);
#else
    return 1.0f / d;
#endif
}
__device__ __forceinline__ void split3_u(float x_u24, uint32_t& h, uint32_t& l, uint32_t& m) {
    const uint32_t X = min(__float2uint_rn(x_u24), 0x00ffffffu);
    h = X >> 16;
    l = (X >> 8) & 255u;
    m = X & 255u;
}
__device__ __forceinline__ uint32_t pack4_u(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return a | (b << 8) | (c << 16) | (d << 24);
}
struct Smem3Tr {
    int8_t kv[4][2][CH2][64];   // 16,384 B
    float part[4][8][36];       //  4,608 B (0-bank-conflict STS.32 & float4 LDS.128)
    float p[8][48];             //  1,536 B (0-bank-conflict float4 STS.128 & LDS.128)
    float alpha[8];             //     32 B
    float lsum[8];              //     32 B
    float mrow[8];              //     32 B
};

template <bool GATED = false, bool USE_CA = false>
__global__ void __launch_bounds__(THREADS, 4) prompt_attn_i8v3_tr_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_kv_heads, int page_size, float scale_log2, float* __restrict__ attn, int cap, int nb, int swz_wave, int n_sms,
    const float* __restrict__ gate_qf = nullptr, uint16_t* __restrict__ gate_o16 = nullptr, int gate_ld = 0,
    const float* __restrict__ gate_ws = nullptr, const float* __restrict__ gate_xs = nullptr) {
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        Smem3Tr& S = *reinterpret_cast<Smem3Tr*>(smem_raw);
        int qi = (int) blockIdx.x;
        if (swz_wave > 0) {
            const int full_end = (nb / swz_wave) * swz_wave;
            if (qi < full_end) {
                const int wave = qi / swz_wave;
                const int rem = qi - wave * swz_wave;
                const int sm = rem % n_sms;
                const int slot = rem / n_sms;
                qi = wave * swz_wave + sm * 4 + slot;
            }
        }
        const int kvh = (int) blockIdx.y;
        const int n_head = n_kv_heads * G;
        q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        if constexpr (!GATED) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        ids += (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;
        if (t < 8) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

        // Q: head gid, warp's 64 dims -> B fragments of m16n8k32 for 2 k-steps (3 parts: s8, s8, u8)
        uint32_t qa[3][2][2];
        float qinv;
        {
            float x[2][2][4];
            float mx = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const float4 v = *reinterpret_cast<const float4*>(q + (size_t) gid * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[ks][kh][0] = v.x; x[ks][kh][1] = v.y; x[ks][kh][2] = v.z; x[ks][kh][3] = v.w;
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float up = mx > 1e-30f ? 127.0f * pa_rcp_exact(mx) : 0.0f;
            qinv = mx * (1.0f / 127.0f);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[ks][kh][e] * up, hh[e], ll[e], mm[e]);
                    qa[0][ks][kh] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[1][ks][kh] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qa[2][ks][kh] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
        }
        const float qinv_0 = __shfl_sync(0xffffffffu, qinv, (2 * tig) * 4);
        const float qinv_1 = __shfl_sync(0xffffffffu, qinv, (2 * tig + 1) * 4);

        const int n_chunks = (n + CH2 - 1) / CH2;
        const bool pow2_pg = (page_size & (page_size - 1)) == 0;
        const int pg_shift = __ffs(page_size) - 1;
        const int pg_mask = page_size - 1;
        auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
        auto row_of = [&](int cell) -> int32_t {
            if (cell < 0) return -1;
            const int pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
            const int pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
            const int page = __ldg(p.page_table + pg_idx);
            return page >= 0 ? (int32_t) ((page * n_kv_heads + kvh) * page_size + pg_off) : -1;
        };
        const uint32_t k_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][0][0][0]);
        const int matrix = lane >> 3, mrow = lane & 7;
        auto issue_kv = [&](int32_t r, int kv, uint16_t& sc_pend) {
            const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
                const int32_t rr = __shfl_sync(0xffffffffu, r, cell);
                const bool ok = rr >= 0;
                const size_t off = ok ? (size_t) (uint32_t) rr * HD + dim0 + pc * 16 : 0;
                const uint32_t swz_off = kv == 0 ? swz_p2t(cell, pc) : (uint32_t) swz(cell, pc * 16);
                cp_async16_tr<USE_CA>(&S.kv[warp][kv][0][0] + swz_off, pool + off, ok);
            }
            const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
            sc_pend = r >= 0 ? __ldg(sc + (size_t) (uint32_t) r * (HD / KV_Q8_GROUP) + warp) : (uint16_t) 0;
        };

        uint16_t ksc_pend = 0, vsc_pend = 0;
        int32_t r_nxt = row_of(cell_of(lane));   // chunk 0
        issue_kv(r_nxt, 0, ksc_pend);
        cp_async_commit();
        issue_kv(r_nxt, 1, vsc_pend);
        cp_async_commit();
        r_nxt = row_of(cell_of(CH2 + lane));     // chunk 1
        int cell_nn = cell_of(2 * CH2 + lane);   // chunk 2
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
        const int8_t* V = &S.kv[warp][1][0][0];

        for (int ci = 0; ci < n_chunks; ++ci) {
            const int c0 = ci * CH2;
            const bool more = ci + 1 < n_chunks;
            cp_async_wait1();   // K(ci) is in (pending: V(ci))
            const float ksc_f = __half2float(__ushort_as_half(ksc_pend));
            __syncwarp();
            // Transposed K * Q^T: A = K[16,32] (2 m-tiles) x B = Q[8,32] -> 12 native m16n8k32
#pragma unroll
            for (int mt = 0; mt < CH2 / 16; ++mt) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                const int c0_m = mt * 16 + gid;
                const int c1_m = c0_m + 8;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t a[4];
                    const int k_row = mt * 16 + (matrix & 1) * 8 + mrow;
                    const int k_c16 = ks * 2 + (matrix >> 1);
                    ldmatrix_x4_v3(a, k_base + swz_p2t(k_row, k_c16));
                    imma16832(ch, a, qa[0][ks]);
                    imma16832(cl, a, qa[1][ks]);
                    imma16832_su(cm, a, qa[2][ks]);
                }
                const float sc0 = __shfl_sync(0xffffffffu, ksc_f, c0_m);
                const float sc1 = __shfl_sync(0xffffffffu, ksc_f, c1_m);
                const int h0 = 2 * tig, h1 = h0 + 1;
                S.part[warp][h0][c0_m] = join3(ch[0], cl[0], cm[0]) * qinv_0 * sc0;
                S.part[warp][h1][c0_m] = join3(ch[1], cl[1], cm[1]) * qinv_1 * sc0;
                S.part[warp][h0][c1_m] = join3(ch[2], cl[2], cm[2]) * qinv_0 * sc1;
                S.part[warp][h1][c1_m] = join3(ch[3], cl[3], cm[3]) * qinv_1 * sc1;
            }
            __syncwarp();   // every lane has read K(ci)
            if (more) issue_kv(r_nxt, 0, ksc_pend);
            cp_async_commit();
            __syncthreads();
            // Online softmax over the four groups' sum (fixed order): rows 0..7, 8 threads/row, float4 LDS/STS
            if (t < 64) {
                const int r = t >> 3, sub = t & 7, cb = sub * 4;
                const float4 p0 = *reinterpret_cast<const float4*>(&S.part[0][r][cb]);
                const float4 p1 = *reinterpret_cast<const float4*>(&S.part[1][r][cb]);
                const float4 p2 = *reinterpret_cast<const float4*>(&S.part[2][r][cb]);
                const float4 p3 = *reinterpret_cast<const float4*>(&S.part[3][r][cb]);
                float x[4];
                x[0] = c0 + cb + 0 < n ? (((p0.x + p1.x) + p2.x) + p3.x) * scale_log2 : -INFINITY;
                x[1] = c0 + cb + 1 < n ? (((p0.y + p1.y) + p2.y) + p3.y) * scale_log2 : -INFINITY;
                x[2] = c0 + cb + 2 < n ? (((p0.z + p1.z) + p2.z) + p3.z) * scale_log2 : -INFINITY;
                x[3] = c0 + cb + 3 < n ? (((p0.w + p1.w) + p2.w) + p3.w) * scale_log2 : -INFINITY;
                float mx = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                const float e0 = x[0] == -INFINITY ? 0.0f : exp2f(x[0] - m_new);
                const float e1 = x[1] == -INFINITY ? 0.0f : exp2f(x[1] - m_new);
                const float e2 = x[2] == -INFINITY ? 0.0f : exp2f(x[2] - m_new);
                const float e3 = x[3] == -INFINITY ? 0.0f : exp2f(x[3] - m_new);
                *reinterpret_cast<float4*>(&S.p[r][cb]) = make_float4(e0, e1, e2, e3);
                float sum = ((e0 + e1) + e2) + e3;
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                if (sub == 0) {
                    const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            __syncthreads();
            cp_async_wait1();   // V(ci) is in (pending: K(ci + 1))
            const float vsc_f = __half2float(__ushort_as_half(vsc_pend));
            __syncwarp();
            // Transposed V^T * P^T: A = V^T[16,32] (4 m-tiles covering 64 dims) x B = P^T[8,32] (u8 24-bit)
            {
                uint32_t pa[3][2];
                float pinv;
                {
                    float a[2][4];
                    float mx = 0.0f;
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int cb = kh * 16 + tig * 4;
                        const float4 pv = *reinterpret_cast<const float4*>(&S.p[gid][cb]);
                        const float sv0 = __shfl_sync(0xffffffffu, vsc_f, cb + 0);
                        const float sv1 = __shfl_sync(0xffffffffu, vsc_f, cb + 1);
                        const float sv2 = __shfl_sync(0xffffffffu, vsc_f, cb + 2);
                        const float sv3 = __shfl_sync(0xffffffffu, vsc_f, cb + 3);
                        a[kh][0] = pv.x * sv0;
                        a[kh][1] = pv.y * sv1;
                        a[kh][2] = pv.z * sv2;
                        a[kh][3] = pv.w * sv3;
                        mx = fmaxf(mx, fmaxf(fmaxf(a[kh][0], a[kh][1]), fmaxf(a[kh][2], a[kh][3])));
                    }
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float up_u24 = mx > 1e-30f ? (255.0f * 65536.0f) * pa_rcp_exact(mx) : 0.0f;
                    pinv = mx * (1.0f / 255.0f);
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        uint32_t hh[4], ll[4], mm[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) split3_u(a[kh][e] * up_u24, hh[e], ll[e], mm[e]);
                        pa[0][kh] = pack4_u(hh[0], hh[1], hh[2], hh[3]);
                        pa[1][kh] = pack4_u(ll[0], ll[1], ll[2], ll[3]);
                        pa[2][kh] = pack4_u(mm[0], mm[1], mm[2], mm[3]);
                    }
                }
                uint32_t bv[2][8];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t lo[4], hi[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint2 w = *reinterpret_cast<const uint2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                        lo[e] = w.x;
                        hi[e] = w.y;
                    }
                    tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                    tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
                }
                __syncwarp();   // every lane has read V(ci) and its scales
                if (more) issue_kv(r_nxt, 1, vsc_pend);
                cp_async_commit();
                const float pinv_0 = __shfl_sync(0xffffffffu, pinv, (2 * tig) * 4);
                const float pinv_1 = __shfl_sync(0xffffffffu, pinv, (2 * tig + 1) * 4);
                const float a0 = S.alpha[2 * tig];
                const float a1 = S.alpha[2 * tig + 1];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    const uint32_t va[4] = {bv[0][2 * mt], bv[0][2 * mt + 1], bv[1][2 * mt], bv[1][2 * mt + 1]};
                    imma16832_su(ch, va, pa[0]);
                    imma16832_su(cl, va, pa[1]);
                    imma16832_su(cm, va, pa[2]);
                    acc[mt][0] = fmaf(acc[mt][0], a0, join3(ch[0], cl[0], cm[0]) * pinv_0);
                    acc[mt][1] = fmaf(acc[mt][1], a1, join3(ch[1], cl[1], cm[1]) * pinv_1);
                    acc[mt][2] = fmaf(acc[mt][2], a0, join3(ch[2], cl[2], cm[2]) * pinv_0);
                    acc[mt][3] = fmaf(acc[mt][3], a1, join3(ch[3], cl[3], cm[3]) * pinv_1);
                }
            }
            r_nxt = row_of(cell_nn);
            cell_nn = cell_of((ci + 3) * CH2 + lane);
        }
        cp_async_wait0();
        __syncthreads();
        const int h0 = 2 * tig, h1 = h0 + 1;
        const float l0 = S.lsum[h0], l1 = S.lsum[h1];
        const float i0 = l0 > 0.0f ? pa_rcp_exact(l0) : 0.0f;
        const float i1 = l1 > 0.0f ? pa_rcp_exact(l1) : 0.0f;
        if constexpr (GATED) {
            // Stage [8 heads][64 dims] through S.kv[warp][0..1] (2,176 B <= 4,096 B), then iterate h = 0..G-1
            // with #pragma unroll 1 and coalesced float2 gate/store ops to match gate_attn_kernel bit-for-bit.
            float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int d0_local = gid * 8 + 2 * mt;
                *reinterpret_cast<float2*>(&ep[h0][d0_local]) = make_float2(acc[mt][0] * i0, acc[mt][2] * i0);
                *reinterpret_cast<float2*>(&ep[h1][d0_local]) = make_float2(acc[mt][1] * i1, acc[mt][3] * i1);
            }
            __syncwarp();
            const int d_abs = dim0 + 2 * lane;
            const size_t qf_base = ((size_t) qi * (n_kv_heads * G) + (size_t) kvh * G) * (size_t) (2 * HD);
            const size_t col_base = (size_t) kvh * G * (size_t) (2 * HD);
            const size_t o_base = (size_t) qi * (size_t) gate_ld + (size_t) kvh * (G * HD);
            const float g_xs = gate_xs ? gate_xs[qi] : 1.0f;
#pragma unroll 1
            for (int h = 0; h < G; ++h) {
                const float2 av = *reinterpret_cast<const float2*>(&ep[h][2 * lane]);
                const size_t g_off = (size_t) h * (2 * HD) + HD + d_abs;
                float2 g2;
                if (gate_ws) {
                    const int2 q2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(gate_qf) + qf_base + g_off);
                    const float2 ws2 = *reinterpret_cast<const float2*>(gate_ws + col_base + g_off);
                    g2 = make_float2((float) q2.x * ws2.x * g_xs, (float) q2.y * ws2.y * g_xs);
                } else {
                    g2 = *reinterpret_cast<const float2*>(gate_qf + qf_base + g_off);
                }
                const float sig0 = 1.0f / (1.0f + expf(-g2.x));
                const float sig1 = 1.0f / (1.0f + expf(-g2.y));
                const uint32_t out32 = (uint32_t) __half_as_ushort(__float2half_rn(av.x * sig0)) |
                                       ((uint32_t) __half_as_ushort(__float2half_rn(av.y * sig1)) << 16);
                *reinterpret_cast<uint32_t*>(gate_o16 + o_base + (size_t) h * HD + d_abs) = out32;
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int d0 = dim0 + gid * 8 + 2 * mt;
                *reinterpret_cast<float2*>(attn + (size_t) h0 * HD + d0) = make_float2(acc[mt][0] * i0, acc[mt][2] * i0);
                *reinterpret_cast<float2*>(attn + (size_t) h1 * HD + d0) = make_float2(acc[mt][1] * i1, acc[mt][3] * i1);
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) nb; (void) swz_wave; (void) n_sms;
    (void) gate_qf; (void) gate_o16; (void) gate_ld; (void) gate_ws; (void) gate_xs;
    __trap();
#endif
}

template <bool GATED, bool USE_CA>
bool launch_i8v3_tr_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                         const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, bool use_swz,
                         const float* gate_qf, uint16_t* gate_o16, int64_t gate_ld,
                         const float* gate_ws, const float* gate_xs) {
    static bool attr[64] = {};
    static int sms[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3Tr);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8v3_tr_kernel<GATED, USE_CA>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cudaFuncSetAttribute(prompt_attn_i8v3_tr_kernel<GATED, USE_CA>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
        attr[dev] = true;
    }
    const int n_sms = sms[dev] > 0 ? sms[dev] : 1;
    const int swz_wave = use_swz ? (n_sms * 4) : 0;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_tr_kernel<GATED, USE_CA><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATED ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
            swz_wave, n_sms,
            GATED ? (gate_qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
            GATED ? (gate_o16 + (size_t) q0 * gate_ld) : nullptr, (int) gate_ld,
            GATED ? gate_ws : nullptr,
            (GATED && gate_xs != nullptr) ? (gate_xs + q0) : nullptr);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (v3 tr): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif



#if !defined(__HIPCC__)
// ---- v3-p2 (STRATA_PROMPT_ATTN_P2=1|2|3, sm_80+): 2-pass 16-bit signed Q.K + G<=8 half-register elimination + L1-cached cp.async.ca.
//   PV_U8=false (P2=1): Free-Half fused 16-bit signed P.V (16 IMMAs/chunk vs 32 prior, 3x fewer than i8v3)
//   PV_U8=true  (P2=2): Free-Half 16-bit unsigned u16 (p_hi in rows 0..7, p_lo in idle rows 8..15) x s8 P.V (0 extra IMMAs)
template <bool HALF_ONLY, bool PV_U8 = false, int MIN_BLK = 3>
__global__ void __launch_bounds__(THREADS, MIN_BLK) prompt_attn_i8v3_p2_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_kv_heads, int page_size, float scale_log2, float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3& S = *reinterpret_cast<Smem3*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    constexpr int NRH = HALF_ONLY ? 1 : 2;
    uint32_t qa[2][2][HALF_ONLY ? 2 : 4];
    float qinv[NRH];
    {
        float x[NRH][2][2][4];
        float mx[NRH];
#pragma unroll
        for (int rh = 0; rh < NRH; ++rh) {
            mx[rh] = 0.0f;
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < G)
                        v = *reinterpret_cast<const float4*>(q + (size_t) row * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[rh][ks][kh][0] = v.x; x[rh][ks][kh][1] = v.y; x[rh][ks][kh][2] = v.z; x[rh][ks][kh][3] = v.w;
                    mx[rh] = fmaxf(mx[rh], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
        }
        float up[NRH];
#pragma unroll
        for (int rh = 0; rh < NRH; ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if constexpr (HALF_ONLY) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(x[0][ks][kh][e] * up[0], hh[e], ll[e]);
                    qa[0][ks][kh] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[1][ks][kh] = pack4(ll[0], ll[1], ll[2], ll[3]);
                }
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int rh = r & 1, kh = r >> 1;
                    int hh[4], ll[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(x[rh][ks][kh][e] * up[rh], hh[e], ll[e]);
                    qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                }
            }
        }
    }

    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto issue = [&](long long r, int kv) {
        const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16_i8_ca(&S.kv[warp][kv][0][0] + swz(cell, pc * 16), pool + off, ok);
        }
        const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
        S.sc[warp][kv][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(sc + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    long long r_nxt = -1;
    int cell_nn = -1;
    if (n_chunks > 0) {
        r_nxt = row_of(cell_of(lane));
        issue(r_nxt, 0);
        cp_async_commit();
        issue(r_nxt, 1);
        cp_async_commit();
        r_nxt = row_of(cell_of(CH2 + lane));
        cell_nn = cell_of(2 * CH2 + lane);
    }
    __syncthreads();

    float acc[8][HALF_ONLY ? 2 : 4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f;
        if constexpr (!HALF_ONLY) { acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
    }
    const int8_t* K = &S.kv[warp][0][0][0];
    const int8_t* V = &S.kv[warp][1][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait1();
        __syncwarp();
#pragma unroll 1
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                if constexpr (HALF_ONLY) {
                    const uint32_t ahl[4] = {qa[0][ks][0], qa[1][ks][0], qa[0][ks][1], qa[1][ks][1]};
                    int chl[4] = {0, 0, 0, 0};
                    imma16832(chl, ahl, b);
                    ch[0] += chl[0]; ch[1] += chl[1];
                    cl[0] += chl[2]; cl[1] += chl[3];
                } else {
                    imma16832(ch, qa[0][ks], b);
                    imma16832(cl, qa[1][ks], b);
                }
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[warp][0][c], s1 = S.sc[warp][0][c + 1];
            if (gid < G) {
                S.part[warp][gid][c] = join2(ch[0], cl[0]) * qinv[0] * s0;
                S.part[warp][gid][c + 1] = join2(ch[1], cl[1]) * qinv[0] * s1;
            }
            if constexpr (!HALF_ONLY) {
                if (gid + 8 < G) {
                    S.part[warp][gid + 8][c] = join2(ch[2], cl[2]) * qinv[1] * s0;
                    S.part[warp][gid + 8][c + 1] = join2(ch[3], cl[3]) * qinv[1] * s1;
                }
            }
        }
        __syncwarp();
        if (more) issue(r_nxt, 0);
        cp_async_commit();
        __syncthreads();
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        cp_async_wait1();
        __syncwarp();
        {
            uint32_t pa[(PV_U8 && !HALF_ONLY) ? 1 : 2][HALF_ONLY ? 2 : 4];
            float pinv[NRH];
            {
                float a[HALF_ONLY ? 2 : 4][4];
                float mx[NRH];
#pragma unroll
                for (int rh = 0; rh < NRH; ++rh) mx[rh] = 0.0f;
                if constexpr (HALF_ONLY) {
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int cb = kh * 16 + tig * 4;
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            a[kh][e] = gid < G ? S.p[gid][cb + e] * S.sc[warp][1][cb + e] : 0.0f;
                            mx[0] = fmaxf(mx[0], a[kh][e]);
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            a[r][e] = row < G ? S.p[row][cb + e] * S.sc[warp][1][cb + e] : 0.0f;
                            mx[r & 1] = fmaxf(mx[r & 1], a[r][e]);
                        }
                    }
                }
                float up[NRH];
#pragma unroll
                for (int rh = 0; rh < NRH; ++rh) {
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
                    if constexpr (PV_U8 && HALF_ONLY) {
                        up[rh] = mx[rh] > 0.0f ? 65535.0f / mx[rh] : 0.0f;
                        pinv[rh] = mx[rh] * (1.0f / 65535.0f);
                    } else if constexpr (PV_U8) {
                        up[rh] = mx[rh] > 0.0f ? 255.0f / mx[rh] : 0.0f;
                        pinv[rh] = mx[rh] * (1.0f / 255.0f);
                    } else {
                        up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                        pinv[rh] = mx[rh] * (1.0f / 127.0f);
                    }
                }
                if constexpr (PV_U8) {
                    if constexpr (HALF_ONLY) {
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            const int q0 = min(65535, max(0, __float2int_rn(a[kh][0] * up[0])));
                            const int q1 = min(65535, max(0, __float2int_rn(a[kh][1] * up[0])));
                            const int q2 = min(65535, max(0, __float2int_rn(a[kh][2] * up[0])));
                            const int q3 = min(65535, max(0, __float2int_rn(a[kh][3] * up[0])));
                            pa[0][kh] = pack4(q0 >> 8, q1 >> 8, q2 >> 8, q3 >> 8);
                            pa[1][kh] = pack4(q0 & 255, q1 & 255, q2 & 255, q3 & 255);
                        }
                    } else {
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int u0 = min(255, max(0, __float2int_rn(a[r][0] * up[r & 1])));
                            const int u1 = min(255, max(0, __float2int_rn(a[r][1] * up[r & 1])));
                            const int u2 = min(255, max(0, __float2int_rn(a[r][2] * up[r & 1])));
                            const int u3 = min(255, max(0, __float2int_rn(a[r][3] * up[r & 1])));
                            pa[0][r] = pack4(u0, u1, u2, u3);
                        }
                    }
                } else if constexpr (HALF_ONLY) {
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        int hh[4], ll[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) split2(a[kh][e] * up[0], hh[e], ll[e]);
                        pa[0][kh] = pack4(hh[0], hh[1], hh[2], hh[3]);
                        pa[1][kh] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int hh[4], ll[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) split2(a[r][e] * up[r & 1], hh[e], ll[e]);
                        pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                        pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    }
                }
            }
            uint32_t bv[2][8];
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint2 w = *reinterpret_cast<const uint2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                    lo[e] = w.x;
                    hi[e] = w.y;
                }
                tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
            }
            __syncwarp();
            if (more) issue(r_nxt, 1);
            cp_async_commit();
            const float a0 = gid < G ? S.alpha[gid] : 0.0f;
            [[maybe_unused]] const float a1 = (!HALF_ONLY && gid + 8 < G) ? S.alpha[gid + 8] : 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ch[4] = {0, 0, 0, 0};
                const uint32_t b[2] = {bv[0][j], bv[1][j]};
                if constexpr (PV_U8) {
                    if constexpr (HALF_ONLY) {
                        const uint32_t au[4] = {pa[0][0], pa[1][0], pa[0][1], pa[1][1]};
                        imma16832_us(ch, au, b);
                        acc[j][0] = fmaf(acc[j][0], a0, (float) (ch[0] * 256 + ch[2]) * pinv[0]);
                        acc[j][1] = fmaf(acc[j][1], a0, (float) (ch[1] * 256 + ch[3]) * pinv[0]);
                    } else {
                        imma16832_us(ch, pa[0], b);
                        acc[j][0] = fmaf(acc[j][0], a0, (float) ch[0] * pinv[0]);
                        acc[j][1] = fmaf(acc[j][1], a0, (float) ch[1] * pinv[0]);
                        acc[j][2] = fmaf(acc[j][2], a1, (float) ch[2] * pinv[1]);
                        acc[j][3] = fmaf(acc[j][3], a1, (float) ch[3] * pinv[1]);
                    }
                } else if constexpr (HALF_ONLY) {
                    const uint32_t ahl[4] = {pa[0][0], pa[1][0], pa[0][1], pa[1][1]};
                    imma16832(ch, ahl, b);
                    acc[j][0] = fmaf(acc[j][0], a0, join2(ch[0], ch[2]) * pinv[0]);
                    acc[j][1] = fmaf(acc[j][1], a0, join2(ch[1], ch[3]) * pinv[0]);
                } else {
                    int cl[4] = {0, 0, 0, 0};
                    imma16832(ch, pa[0], b);
                    imma16832(cl, pa[1], b);
                    acc[j][0] = fmaf(acc[j][0], a0, join2(ch[0], cl[0]) * pinv[0]);
                    acc[j][1] = fmaf(acc[j][1], a0, join2(ch[1], cl[1]) * pinv[0]);
                    acc[j][2] = fmaf(acc[j][2], a1, join2(ch[2], cl[2]) * pinv[1]);
                    acc[j][3] = fmaf(acc[j][3], a1, join2(ch[3], cl[3]) * pinv[1]);
                }
            }
        }
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * CH2 + lane);
    }
    __syncthreads();
    const float l0 = gid < G ? S.lsum[gid] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    [[maybe_unused]] const float l1 = (!HALF_ONLY && gid + 8 < G) ? S.lsum[gid + 8] : 0.0f;
    [[maybe_unused]] const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
        if (gid < G) {
            attn[(size_t) gid * HD + d0] = acc[j][0] * i0;
            attn[(size_t) gid * HD + d1] = acc[j][1] * i0;
        }
        if constexpr (!HALF_ONLY) {
            if (gid + 8 < G) {
                attn[(size_t) (gid + 8) * HD + d0] = acc[j][2] * i1;
                attn[(size_t) (gid + 8) * HD + d1] = acc[j][3] * i1;
            }
        }
    }
}

template <bool PV_U8, int MIN_BLK>
bool launch_i8v3_p2_inst(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static std::atomic<int> attr[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    const int bytes = (int) sizeof(Smem3);
    constexpr bool kHalf = (G <= 8);
    int st_dev = attr[dev].load(std::memory_order_acquire);
    if (st_dev == 0) {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, prompt_attn_i8v3_p2_kernel<kHalf, PV_U8, MIN_BLK>) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                        cudaFuncSetAttribute(prompt_attn_i8v3_p2_kernel<kHalf, PV_U8, MIN_BLK>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
        if (ok) {
            cudaFuncSetAttribute(prompt_attn_i8v3_p2_kernel<kHalf, PV_U8, MIN_BLK>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        cudaGetLastError();
        st_dev = ok ? 1 : -1;
        attr[dev].store(st_dev, std::memory_order_release);
    }
    if (st_dev < 0) return false;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_p2_kernel<kHalf, PV_U8, MIN_BLK><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (v3-p2): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool launch_i8v3_p2(int mode, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                    int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    if (mode >= 2) return launch_i8v3_p2_inst<true, 3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    return launch_i8v3_p2_inst<false, 3>(q, pools, ids, steps, cap, s, attn, n_q, st);
}


// ---- v3 (FP16 KV, G == 8, sm_80+): transposed 1-warp-per-query m16n8k16 with cp.async.ca 2 KiB K/V ring ----
// Placing 16 KV cells on m16n8k16 A-rows and all G = 8 query heads on B-cols eliminates the 2x M-row padding
// waste of prompt_attn_kernel<0>, keeps zero __syncthreads() in the K/V loop, transposes V in hardware via
// ldmatrix.m8n8.x4.trans, caches cross-query KV gathers in L1 (cp.async.ca), and fuses the CUDA output gate
// (qsa_prompt_attn_batch_gated) directly into the FP16 epilogue (eliminating the FP32 attn round-trip).
// STRATA_QSA_PA_V3: 1 = Ozaki hi+lo (FP32-level accuracy), 2 = single-FP16 (FlashAttention accuracy), unset or 0 = off.
// REVIEW-NV B2c: its bits differ from launch<0>, so it is opt-in on every card (it ran by default with --kv fp16 and n_q >= 256 on sm_80+).
[[maybe_unused]] constexpr int V3_WARPS = 4;
[[maybe_unused]] constexpr int V3_THREADS = V3_WARPS * 32;
[[maybe_unused]] constexpr int V3_BLOCK = 16;
[[maybe_unused]] constexpr int V3_SLICE = 64;
[[maybe_unused]] constexpr int V3_SLICES = HD / V3_SLICE;
[[maybe_unused]] constexpr int V3_AHEAD = 1;
[[maybe_unused]] constexpr int V3_RING = V3_AHEAD + 1;
[[maybe_unused]] constexpr int64_t V3_MIN_Q = 256;

[[maybe_unused]] __device__ __forceinline__ void cp_async16_ca(uint32_t smem_addr, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem_addr; (void) gmem; (void) valid;
    __trap();
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(valid ? 16 : 0) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_commit_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_wait1_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_wait0_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x4_trans_v3(uint32_t* a, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) a; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_addr) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x2_v3(uint32_t* b, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) b; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(smem_addr) : "memory");
#endif
}

[[maybe_unused]] __device__ __forceinline__ float rcp_exact_v3(float d) {
#if STRATA_PA_SM80
    // 2-step Newton-Raphson from rcp.approx.ftz.f32: <=0.5 ULP exact for normal d >= 1 without div.rn reg spike.
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.0f), r);
    return fmaf(r, fmaf(-d, r, 1.0f), r);
#else
    return 1.0f / d;
#endif
}
[[maybe_unused]] __device__ __forceinline__ float sigmoid_gate_v3(float g) {
    // Matches engine/src/prefill/kernels.cu gate_attn_kernel to <=0.5 ULP FP16 without CALL.REL.NOINC or reg spill.
    const float e = exp2f(-fabsf(g) * 1.4426950408889634f);
    const float r = rcp_exact_v3(1.0f + e);
    return g >= 0.0f ? r : e * r;
}

template <bool OZAKI>
struct SmemFp16V3 {
    __align__(16) __half kv[V3_WARPS][V3_RING][V3_BLOCK][V3_SLICE];
    __align__(16) __half ql[V3_WARPS][8][HD];
};
template <>
struct SmemFp16V3<false> {
    __align__(16) __half kv[V3_WARPS][V3_RING][V3_BLOCK][V3_SLICE];
};

template <bool GATE, bool OZAKI>
__global__ void __launch_bounds__(V3_THREADS, 3)
prompt_attn_fp16_v3_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                           const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                           float* __restrict__ attn, int cap, int n_q_chunk, const float* __restrict__ qf,
                           uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
        (void) attn; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        SmemFp16V3<OZAKI>& S = *reinterpret_cast<SmemFp16V3<OZAKI>*>(smem_raw);
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int qi = (int) blockIdx.x * V3_WARPS + warp;
        const int kvh = (int) blockIdx.y;
        if (qi >= n_q_chunk) return;

        const int n_head = n_kv_heads * G;
        const float* const q_row = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        const int32_t* const id_row = ids + (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int gid = lane >> 2;
        const int tig = lane & 3;

        // Power-of-two prescale of q into [8192, 16384) so hi/lo halves avoid FP16 overflow and subnormals.
        float qm = 0.0f;
#pragma unroll
        for (int i = 0; i < (G * HD) / (32 * 4); ++i) {
            const float4 v = *reinterpret_cast<const float4*>(q_row + (size_t) (i * 32 + lane) * 4);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = qm > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
        const float qdown = qm > 0.0f ? ldexpf(scale_log2, qe - 14) : 0.0f;

        uint32_t qh_reg[HD / 8];
#pragma unroll
        for (int i = 0; i < HD / 8; ++i) {
            const int col = 8 * i + 2 * tig;
            float2 v = *reinterpret_cast<const float2*>(q_row + (size_t) gid * HD + col);
            v.x *= qup;
            v.y *= qup;
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qh_reg[i] = *reinterpret_cast<const uint32_t*>(&hi);
            if constexpr (OZAKI) {
                const float2 hf = __half22float2(hi);
                const __half2 lo = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
                const int swz_c16 = i ^ gid;
                *reinterpret_cast<uint32_t*>(&S.ql[warp][gid][swz_c16 * 8 + 2 * tig]) =
                    *reinterpret_cast<const uint32_t*>(&lo);
            }
        }
        if constexpr (OZAKI) __syncwarp();

        float acc[HD / 16][4];
#pragma unroll
        for (int dt = 0; dt < HD / 16; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.0f;
        float m_row0 = -INFINITY, m_row1 = -INFINITY;
        float l_sum0 = 0.0f, l_sum1 = 0.0f;

        if (n > 0) {
            const uint32_t ring_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][0][0][0]);
            const int matrix = lane >> 3;
            const int matrix_row = lane & 7;
            long long row_id[4] = {-1, -1, -1, -1};
            int issued = 0;

            auto issue = [&]() {
                const int slice = issued++;
                if (((slice >> 3) << 4) < n) {
                    const int part = slice & (2 * V3_SLICES - 1);
                    if (part == 0) {
                        const int blk = slice / (2 * V3_SLICES);
                        const bool pow2_pg = (page_size & (page_size - 1)) == 0;
                        const int pg_shift = __ffs(page_size) - 1;
                        const int pg_mask = page_size - 1;
                        const int base_c = blk * V3_BLOCK + matrix * 4;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int c = base_c + i;
                            long long r = -1;
                            if (c < n) {
                                const int cell = __ldg(id_row + c);
                                if (cell >= 0) {
                                    const int pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
                                    const int pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
                                    const long long page = (long long) __ldg(p.page_table + pg_idx);
                                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + pg_off;
                                }
                            }
                            row_id[i] = r;
                        }
                    }
                    const uint16_t* const pool =
                        (part < V3_SLICES ? p.k_pool : p.v_pool) + (part & (V3_SLICES - 1)) * V3_SLICE + matrix_row * 8;
                    const uint32_t slot = ring_base + (uint32_t) (slice & 1) * (V3_BLOCK * V3_SLICE * 2);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int row = matrix * 4 + i;
                        const long long r = row_id[i];
                        const bool ok = r >= 0;
                        const uint32_t dst = slot + (uint32_t) (row * (V3_SLICE * 2) + ((matrix_row ^ (row & 7)) << 4));
                        const void* src = pool + (ok ? (size_t) r * HD : (size_t) 0);
                        cp_async16_ca(dst, src, ok);
                    }
                }
                cp_async_commit_v3();
            };

            issue();  // prime slice 0 into slot 0
            for (int c0 = 0; c0 < n; c0 += V3_BLOCK) {
                float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int sl = 0; sl < V3_SLICES; ++sl) {
                    issue();
                    cp_async_wait1_v3();
                    __syncwarp();
                    const uint32_t slot = ring_base + (uint32_t) (issued & 1) * (V3_BLOCK * V3_SLICE * 2);
                    float sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float slo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int tl = 0; tl < 4; ++tl) {
                        uint32_t ka[4];
                        const uint32_t k_row_off = (uint32_t) (((matrix & 1) * 8 + matrix_row) * (V3_SLICE * 2));
                        ldmatrix_x4_v3(ka, slot + k_row_off + (uint32_t) (((2 * tl + (matrix >> 1)) ^ matrix_row) << 4));
                        if(p.storage==memory::KvFormat::Bf16)kv16::to_mma(ka);
                        const int chunk = sl * 4 + tl;
                        const uint32_t qb_hi[2] = {qh_reg[2 * chunk], qh_reg[2 * chunk + 1]};
                        if constexpr (OZAKI) {
                            mma16816(sh, ka, qb_hi);
                            uint32_t qb_lo[2];
                            const int swz_c16 = (2 * chunk + (matrix & 1)) ^ matrix_row;
                            const uint32_t ql_base = (uint32_t) __cvta_generic_to_shared(&S.ql[warp][0][0]);
                            ldmatrix_x2_v3(qb_lo, ql_base + (uint32_t) (matrix_row * HD * 2) + (uint32_t) (swz_c16 << 4));
                            mma16816(slo, ka, qb_lo);
                        } else {
                            mma16816(sc, ka, qb_hi);
                        }
                    }
                    if constexpr (OZAKI) {
                        sc[0] += sh[0] + slo[0];
                        sc[1] += sh[1] + slo[1];
                        sc[2] += sh[2] + slo[2];
                        sc[3] += sh[3] + slo[3];
                    }
                    __syncwarp();
                }

                // Online softmax across the 16 cells of this block in registers (8 lanes per head via xor 4/8/16).
                const bool v0 = (c0 + gid) < n;
                const bool v1 = (c0 + gid + 8) < n;
                const float s00 = v0 ? sc[0] * qdown : -INFINITY;
                const float s01 = v0 ? sc[1] * qdown : -INFINITY;
                const float s10 = v1 ? sc[2] * qdown : -INFINITY;
                const float s11 = v1 ? sc[3] * qdown : -INFINITY;

                float mx0 = fmaxf(s00, s10);
                float mx1 = fmaxf(s01, s11);
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                }
                const float m_old0 = m_row0, m_old1 = m_row1;
                m_row0 = fmaxf(m_old0, mx0);
                m_row1 = fmaxf(m_old1, mx1);
                const float a0 = m_old0 == -INFINITY ? 0.0f : exp2f(m_old0 - m_row0);
                const float a1 = m_old1 == -INFINITY ? 0.0f : exp2f(m_old1 - m_row1);
                const float p00 = s00 == -INFINITY ? 0.0f : exp2f(s00 - m_row0);
                const float p01 = s01 == -INFINITY ? 0.0f : exp2f(s01 - m_row1);
                const float p10 = s10 == -INFINITY ? 0.0f : exp2f(s10 - m_row0);
                const float p11 = s11 == -INFINITY ? 0.0f : exp2f(s11 - m_row1);

                float sum0 = p00 + p10;
                float sum1 = p01 + p11;
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
                    sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
                }
                l_sum0 = fmaf(l_sum0, a0, sum0);
                l_sum1 = fmaf(l_sum1, a1, sum1);

                // Scale P by 2^14 (exact IEEE-754 exponent shift) to keep small weights & Ozaki lo halves out of subnormals.
                const float sp00 = p00 * 16384.0f, sp01 = p01 * 16384.0f;
                const float sp10 = p10 * 16384.0f, sp11 = p11 * 16384.0f;
                const __half2 h0 = __floats2half2_rn(sp00, sp01);
                const __half2 h1 = __floats2half2_rn(sp10, sp11);
                const uint32_t rh0 = *reinterpret_cast<const uint32_t*>(&h0);
                const uint32_t rh1 = *reinterpret_cast<const uint32_t*>(&h1);
                const int src0 = (tig << 3) | (gid >> 1);
                const int src1 = src0 | 4;
                const uint32_t prmt_sel = (gid & 1) ? 0x7632u : 0x5410u;
                uint32_t pbh[2];
                pbh[0] = __byte_perm(__shfl_sync(0xffffffffu, rh0, src0), __shfl_sync(0xffffffffu, rh0, src1), prmt_sel);
                pbh[1] = __byte_perm(__shfl_sync(0xffffffffu, rh1, src0), __shfl_sync(0xffffffffu, rh1, src1), prmt_sel);
                uint32_t pbl[2] = {0u, 0u};
                if constexpr (OZAKI) {
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    const __half2 l0 = __floats2half2_rn(sp00 - f0.x, sp01 - f0.y);
                    const __half2 l1 = __floats2half2_rn(sp10 - f1.x, sp11 - f1.y);
                    const uint32_t rl0 = *reinterpret_cast<const uint32_t*>(&l0);
                    const uint32_t rl1 = *reinterpret_cast<const uint32_t*>(&l1);
                    pbl[0] = __byte_perm(__shfl_sync(0xffffffffu, rl0, src0), __shfl_sync(0xffffffffu, rl0, src1), prmt_sel);
                    pbl[1] = __byte_perm(__shfl_sync(0xffffffffu, rl1, src0), __shfl_sync(0xffffffffu, rl1, src1), prmt_sel);
                }

                if (c0 > 0 && __any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
                    for (int dt = 0; dt < HD / 16; ++dt) {
                        acc[dt][0] *= a0;
                        acc[dt][1] *= a1;
                        acc[dt][2] *= a0;
                        acc[dt][3] *= a1;
                    }
                }

#pragma unroll
                for (int sl = 0; sl < V3_SLICES; ++sl) {
                    issue();
                    cp_async_wait1_v3();
                    __syncwarp();
                    const uint32_t slot = ring_base + (uint32_t) (issued & 1) * (V3_BLOCK * V3_SLICE * 2);
#pragma unroll
                    for (int tl = 0; tl < 4; ++tl) {
                        uint32_t va[4];
                        const uint32_t v_row_off = (uint32_t) (((matrix >> 1) * 8 + matrix_row) * (V3_SLICE * 2));
                        ldmatrix_x4_trans_v3(va, slot + v_row_off + (uint32_t) (((2 * tl + (matrix & 1)) ^ matrix_row) << 4));
                        if(p.storage==memory::KvFormat::Bf16)kv16::to_mma(va);
                        const int dt = sl * 4 + tl;
                        if constexpr (OZAKI) {
                            float tmph[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            float tmpl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(tmph, va, pbh);
                            mma16816(tmpl, va, pbl);
                            acc[dt][0] += tmph[0] + tmpl[0];
                            acc[dt][1] += tmph[1] + tmpl[1];
                            acc[dt][2] += tmph[2] + tmpl[2];
                            acc[dt][3] += tmph[3] + tmpl[3];
                        } else {
                            mma16816(acc[dt], va, pbh);
                        }
                    }
                    __syncwarp();
                }
            }
            cp_async_wait0_v3();
            __syncwarp();
        }

        // Coalesced epilogue staged through warp-private 4 KiB kv ring buffer (8 x 68 floats = 2,176 B <= 4,096 B).
        const float inv0 = l_sum0 > 0.0f ? rcp_exact_v3(l_sum0) * (1.0f / 16384.0f) : 0.0f;
        const float inv1 = l_sum1 > 0.0f ? rcp_exact_v3(l_sum1) * (1.0f / 16384.0f) : 0.0f;
        float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
        int qi_e = (int) blockIdx.x * V3_WARPS + warp;
        asm("" : "+r"(qi_e));
        const int kvh_e = (int) blockIdx.y;
        const int nh_e = n_kv_heads * G;
        float* const attn_row = GATE ? nullptr : (attn + (size_t) qi_e * nh_e * HD + (size_t) kvh_e * G * HD);
        const float* const qf_base = GATE ? (qf + (size_t) qi_e * nh_e * (2 * HD) + (size_t) kvh_e * G * (2 * HD) + HD) : nullptr;
        uint16_t* const o16_base = GATE ? (o16 + (size_t) qi_e * ld16 + (size_t) kvh_e * G * HD) : nullptr;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int tile = pass * 4 + dt;
                const int dl0 = dt * 16 + gid;
                const int dl1 = dl0 + 8;
                ep[2 * tig][dl0] = acc[tile][0] * inv0;
                ep[2 * tig + 1][dl0] = acc[tile][1] * inv1;
                ep[2 * tig][dl1] = acc[tile][2] * inv0;
                ep[2 * tig + 1][dl1] = acc[tile][3] * inv1;
            }
            __syncwarp();
            const int d_abs = pass * 64 + 2 * lane;
#pragma unroll 1
            for (int h = 0; h < G; ++h) {
                const float a0 = ep[h][2 * lane];
                const float a1 = ep[h][2 * lane + 1];
                if constexpr (GATE) {
                    const float2 gv = *reinterpret_cast<const float2*>(qf_base + (size_t) h * (2 * HD) + d_abs);
                    const uint16_t u0 = __half_as_ushort(__float2half_rn(a0 * sigmoid_gate_v3(gv.x)));
                    const uint16_t u1 = __half_as_ushort(__float2half_rn(a1 * sigmoid_gate_v3(gv.y)));
                    uint16_t* const op = o16_base + (size_t) h * HD + d_abs;
                    op[0] = u0;
                    op[1] = u1;
                } else {
                    *reinterpret_cast<float2*>(attn_row + (size_t) h * HD + d_abs) = make_float2(a0, a1);
                }
            }
            __syncwarp();
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
    __trap();
#endif
}

[[maybe_unused]] inline int pa_v3_mode() {
    static const int mode = [] {
        const char* e = std::getenv("STRATA_QSA_PA_V3");
        if (e == nullptr || e[0] == '\0') return 0;   // opt-in (REVIEW-NV B2c)
        return std::atoi(e);
    }();
    return mode;
}

template <bool GATE, bool OZAKI>
bool launch_fp16_v3(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                    const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* qf = nullptr,
                    uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    if constexpr (G != 8) {
        (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) st;
        (void) qf; (void) o16; (void) ld16;
        return false;
    } else {
        static std::atomic<int> ready[64]{};   // 0 unknown, 1 ok (binaryVersion >= 80), -1 unavailable
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            cudaGetLastError();
            return false;
        }
        int st_dev = ready[dev].load(std::memory_order_acquire);
        if (st_dev == 0) {
            cudaFuncAttributes fa{};
            const bool ok = cudaFuncGetAttributes(&fa, prompt_attn_fp16_v3_kernel<GATE, OZAKI>) == cudaSuccess &&
                            fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
            if (ok) {
                cudaFuncSetAttribute(prompt_attn_fp16_v3_kernel<GATE, OZAKI>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, OZAKI ? 100 : 50);
            }
            cudaGetLastError();
            st_dev = ok ? 1 : -1;
            ready[dev].store(st_dev, std::memory_order_release);
        }
        if (st_dev < 0 || n_q < V3_MIN_Q) return false;
        const int bytes = (int) sizeof(SmemFp16V3<OZAKI>);
        const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
        constexpr int64_t MAX_Q = 65535LL * V3_WARPS;
        for (int64_t q0 = 0; q0 < n_q; q0 += MAX_Q) {
            const int64_t nb = n_q - q0 < MAX_Q ? n_q - q0 : MAX_Q;
            const unsigned gx = (unsigned) ((nb + V3_WARPS - 1) / V3_WARPS);
            strata::dispatch::Stats::get().note(pools.storage==memory::KvFormat::Bf16?"kv_v3_bf16":"kv_v3_fp16");
            prompt_attn_fp16_v3_kernel<GATE, OZAKI><<<dim3(gx, (unsigned) s.n_head_kv), V3_THREADS, bytes, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
                GATE ? (qf + q0 * s.n_head * 2 * HD) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "qsa_prompt_attn_batch (fp16 v3): %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return true;
    }
}

// ---- i8v3-p2t (INT8 KV, G == 8, sm_80+, STRATA_PROMPT_ATTN_P2=3): 4-warp parallel cp.async.ca + transposed M=16xN=8 IMMA + fused gate ----
// Combines 4-warp parallel K/V slice staging (2 global waits per 32 cells, 22.3 KiB SMEM -> 4 blocks/SM) with:
//   - Transposed Q.K (M=16 K cells x N=8 G heads, ldmatrix.m8n8.x4 on K): 3-pass split3(Q) s8x u8 imma16832_su (24-bit Q dynamic range)
//   - Transposed P.V (M=16 V dims x N=8 G heads, Free-Half u16 p_hi/p_lo in imma16832_us): 8 IMMAs/warp/chunk (0 extra IMMAs vs u8)
//   - 0-bank-conflict XOR swizzle for cp.async, ldmatrix.x4, and V^T loads
//   - Coalesced epilogue with fused qsa_gate_apply (GATE=true -> FP16 o16, skipping separate gate_attn + 5.1 GB FP32 attn round-trip).
template <bool GATE>
__global__ void __launch_bounds__(THREADS, 4)
prompt_attn_i8v3_p2t_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                            const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                            float* __restrict__ attn, int cap, const float* __restrict__ qf,
                            uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
        (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        Smem3& S = *reinterpret_cast<Smem3*>(smem_raw);
        const int qi = blockIdx.x, kvh = blockIdx.y;
        const int n_head = n_kv_heads * G;
        q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        ids += (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;
        if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

        // Quantize this warp's 64 dims of all G=8 query heads into split2 B-fragments qb[2][2][2] (8 regs total).
        uint32_t qb[3][2][2];
        float qinv0, qinv1;
        {
            float x[2][2][4];
            float mx = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const float4 v = *reinterpret_cast<const float4*>(q + (size_t) gid * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[ks][kh][0] = v.x; x[ks][kh][1] = v.y; x[ks][kh][2] = v.z; x[ks][kh][3] = v.w;
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
            const float qinv_h = mx * (1.0f / 127.0f);
            qinv0 = __shfl_sync(0xffffffffu, qinv_h, (2 * tig) << 2);
            qinv1 = __shfl_sync(0xffffffffu, qinv_h, (2 * tig + 1) << 2);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[ks][kh][e] * up, hh[e], ll[e], mm[e]);
                    qb[0][ks][kh] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qb[1][ks][kh] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qb[2][ks][kh] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
            }
        }

        const int n_chunks = (n + CH2 - 1) / CH2;
        const bool pow2_pg = (page_size & (page_size - 1)) == 0;
        const int pg_shift = __ffs(page_size) - 1;
        const int pg_mask = page_size - 1;
        auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
        auto row_of = [&](int cell) -> long long {
            if (cell < 0) return -1;
            const int pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
            const int pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            return page >= 0 ? (page * n_kv_heads + kvh) * page_size + pg_off : -1;
        };
        const uint32_t k_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][0][0][0]);
        const uint32_t v_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][1][0][0]);
        auto issue = [&](long long r, int kv) {
            const int8_t* pool = (kv == 0 ? p.k_q : p.v_q) + dim0;
            const uint32_t dst_base = kv == 0 ? k_base : v_base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + 32 * j, cell = idx >> 2, c16 = idx & 3;
                const long long rr = __shfl_sync(0xffffffffu, r, cell);
                const bool ok = rr >= 0;
                const size_t off = ok ? (size_t) rr * HD + c16 * 16 : 0;
                const uint32_t swz_off = kv == 0 ? swz_p2t(cell, c16) : (uint32_t) swz(cell, c16 * 16);
                cp_async16_ca(dst_base + swz_off, pool + off, ok);
            }
            const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
            S.sc[warp][kv][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(sc + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        };
        long long r_nxt = -1;
        int cell_nn = -1;
        if (n_chunks > 0) {
            r_nxt = row_of(cell_of(lane));
            issue(r_nxt, 0);
            cp_async_commit();
            issue(r_nxt, 1);
            cp_async_commit();
            r_nxt = row_of(cell_of(CH2 + lane));
            cell_nn = cell_of(2 * CH2 + lane);
        }
        __syncthreads();

        float acc[8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; }
        const int8_t* const V = &S.kv[warp][1][0][0];
        const int matrix = lane >> 3, mrow = lane & 7;

        for (int ci = 0; ci < n_chunks; ++ci) {
            const int c0 = ci * CH2;
            const bool more = ci + 1 < n_chunks;
            cp_async_wait1();
            __syncwarp();
        // Transposed Q.K: K [16 cells x 32 dims] (ldmatrix.x4) x Q [32 dims x 8 heads] -> 8 IMMAs/warp/chunk!
#pragma unroll 1
            for (int nt = 0; nt < 2; ++nt) {
                int sh[4] = {0, 0, 0, 0}, slo[4] = {0, 0, 0, 0}, sm[4] = {0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t ka[4];
                    const int k_row = nt * 16 + (matrix & 1) * 8 + mrow;
                    const int k_c16 = ks * 2 + (matrix >> 1);
                    ldmatrix_x4_v3(ka, k_base + swz_p2t(k_row, k_c16));
                    imma16832(sh, ka, qb[0][ks]);
                    imma16832(slo, ka, qb[1][ks]);
                    imma16832_su(sm, ka, qb[2][ks]);
                }
                const int cell0 = nt * 16 + gid, cell1 = cell0 + 8;
                const float s0 = S.sc[warp][0][cell0], s1 = S.sc[warp][0][cell1];
                const int h0 = 2 * tig, h1 = h0 + 1;
                S.part[warp][h0][cell0] = join3(sh[0], slo[0], sm[0]) * qinv0 * s0;
                S.part[warp][h1][cell0] = join3(sh[1], slo[1], sm[1]) * qinv1 * s0;
                S.part[warp][h0][cell1] = join3(sh[2], slo[2], sm[2]) * qinv0 * s1;
                S.part[warp][h1][cell1] = join3(sh[3], slo[3], sm[3]) * qinv1 * s1;
            }
            __syncwarp();
            if (more) issue(r_nxt, 0);
            cp_async_commit();
            __syncthreads();
            if (t < G * 8) {
                const int r = t >> 3, sub = t & 7;
                float x[4], mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = sub * 4 + j;
                    x[j] = c0 + c < n
                               ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                               : -INFINITY;
                    mx = fmaxf(mx, x[j]);
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                    S.p[r][sub * 4 + j] = e;
                    sum += e;
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                __syncwarp();
                if (sub == 0) {
                    const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            __syncthreads();
            cp_async_wait1();
            __syncwarp();
            {
                // 1x-read V path (8x LD.SHARED.64 + 2x tr4x4 + 8x u8 x s8 imma16832_us): reads the 2 KiB V tile exactly once!
                float a[2][4];
                float mx = 0.0f;
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int cb = kh * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        a[kh][e] = S.p[gid][cb + e] * S.sc[warp][1][cb + e];
                        mx = fmaxf(mx, a[kh][e]);
                    }
                }
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                // Free-Half u16 P.V: pack p_hi in rows 0..7 and p_lo in the unused bottom rows 8..15
                // of the same m16n8k32 u8xs8 MMA (0 extra IMMAs, 256x finer softmax resolution).
                const float up = mx > 0.0f ? 65535.0f / mx : 0.0f;
                const float pinv = mx * (1.0f / 65535.0f);
                uint32_t pa[2], pa_lo[2];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int q0 = min(65535, max(0, __float2int_rn(a[kh][0] * up)));
                    const int q1 = min(65535, max(0, __float2int_rn(a[kh][1] * up)));
                    const int q2 = min(65535, max(0, __float2int_rn(a[kh][2] * up)));
                    const int q3 = min(65535, max(0, __float2int_rn(a[kh][3] * up)));
                    pa[kh] = pack4(q0 >> 8, q1 >> 8, q2 >> 8, q3 >> 8);
                    pa_lo[kh] = pack4(q0 & 255, q1 & 255, q2 & 255, q3 & 255);
                }
                uint32_t bv[2][8];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t lo[4], hi[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint2 w = *reinterpret_cast<const uint2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                        lo[e] = w.x;
                        hi[e] = w.y;
                    }
                    tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                    tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
                }
                __syncwarp();
                if (more) issue(r_nxt, 1);
                cp_async_commit();
                const float a0 = S.alpha[gid];
                const uint32_t au[4] = {pa[0], pa_lo[0], pa[1], pa_lo[1]};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int ch[4] = {0, 0, 0, 0};
                    const uint32_t b[2] = {bv[0][j], bv[1][j]};
                    imma16832_us(ch, au, b);
                    acc[j][0] = fmaf(acc[j][0], a0, (float) (ch[0] * 256 + ch[2]) * pinv);
                    acc[j][1] = fmaf(acc[j][1], a0, (float) (ch[1] * 256 + ch[3]) * pinv);
                }
            }
            r_nxt = row_of(cell_nn);
            cell_nn = cell_of((ci + 3) * CH2 + lane);
        }
        __syncthreads();

        // Coalesced epilogue staged through warp-private 4 KiB S.kv[warp] (8 x 68 floats = 2,176 B <= 4,096 B).
        const float l0 = S.lsum[gid];
        const float i0 = l0 > 0.0f ? rcp_exact_v3(l0) : 0.0f;
        float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            ep[gid][16 * tig + j] = acc[j][0] * i0;
            ep[gid][16 * tig + 8 + j] = acc[j][1] * i0;
        }
        __syncwarp();
        const int d_abs = dim0 + 2 * lane;
        float* const attn_row = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
        const float* const qf_base = GATE ? (qf + (size_t) qi * n_head * (2 * HD) + (size_t) kvh * G * (2 * HD) + HD) : nullptr;
        uint16_t* const o16_base = GATE ? (o16 + (size_t) qi * ld16 + (size_t) kvh * G * HD) : nullptr;
#pragma unroll 1
        for (int h = 0; h < G; ++h) {
            const float a0 = ep[h][2 * lane];
            const float a1 = ep[h][2 * lane + 1];
            if constexpr (GATE) {
                const float2 gv = *reinterpret_cast<const float2*>(qf_base + (size_t) h * (2 * HD) + d_abs);
                const uint16_t u0 = __half_as_ushort(__float2half_rn(a0 * sigmoid_gate_v3(gv.x)));
                const uint16_t u1 = __half_as_ushort(__float2half_rn(a1 * sigmoid_gate_v3(gv.y)));
                uint16_t* const op = o16_base + (size_t) h * HD + d_abs;
                op[0] = u0;
                op[1] = u1;
            } else {
                *reinterpret_cast<float2*>(attn_row + (size_t) h * HD + d_abs) = make_float2(a0, a1);
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
    __trap();
#endif
}

template <bool GATE>
bool launch_i8_v4(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                  const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* qf = nullptr,
                  uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    if constexpr (G != 8) {
        (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) st;
        (void) qf; (void) o16; (void) ld16;
        return false;
    } else {
        static std::atomic<int> ready[64]{};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            cudaGetLastError();
            return false;
        }
        const int bytes = (int) sizeof(Smem3);
        int st_dev = ready[dev].load(std::memory_order_acquire);
        if (st_dev == 0) {
            cudaFuncAttributes fa{};
            const bool ok = cudaFuncGetAttributes(&fa, prompt_attn_i8v3_p2t_kernel<GATE>) == cudaSuccess &&
                            fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                            cudaFuncSetAttribute(prompt_attn_i8v3_p2t_kernel<GATE>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
            if (ok) {
                cudaFuncSetAttribute(prompt_attn_i8v3_p2t_kernel<GATE>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
            cudaGetLastError();
            st_dev = ok ? 1 : -1;
            ready[dev].store(st_dev, std::memory_order_release);
        }
        if (st_dev < 0) return false;
        const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
        for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
            const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
            prompt_attn_i8v3_p2t_kernel<GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
                GATE ? (qf + q0 * s.n_head * 2 * HD) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "qsa_prompt_attn_batch (i8v3 p2t): %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return true;
    }
}

// Split-K decode variant of prompt_attn_i8v3_p2t_kernel (INT8 KV, G == 8, sm_80+, STRATA_QSA_SPLIT_ATTN=2):
// 22.3 KiB SMEM (4 blocks/SM), ldmatrix.x4 transposed Q.K (8 IMMAs/warp/chunk), 1x-read u8 x s8 P.V (8 IMMAs/warp/chunk).
__global__ void __launch_bounds__(THREADS, 4)
decode_attn_i8_split_p2t_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                                const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                                float* __restrict__ part, int cap) {
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
        (void) part; (void) cap;
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        Smem3& S = *reinterpret_cast<Smem3*>(smem_raw);
        const int qi = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, nsp = gridDim.z;
        const int n_head = n_kv_heads * G;
        q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        float* pacc = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) kvh * G * HD;
        float* pml = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) n_head * HD + (size_t) kvh * G * 2;
        ids += (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int n_all = (n + CH2 - 1) / CH2, per = (n_all + nsp - 1) / nsp;
        const int ci0 = sp * per, ci1 = min(n_all, ci0 + per);
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;

        if (ci0 >= ci1) {
            pdl_trigger();
            for (int i = t; i < G * HD; i += THREADS) pacc[(size_t) (i / HD) * HD + i % HD] = 0.0f;
            if (t < G) { pml[2 * t] = -INFINITY; pml[2 * t + 1] = 0.0f; }
            return;
        }
        if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

        uint32_t qb[3][2][2];
        float qinv0, qinv1;
        {
            float x[2][2][4];
            float mx = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const float4 v = *reinterpret_cast<const float4*>(q + (size_t) gid * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[ks][kh][0] = v.x; x[ks][kh][1] = v.y; x[ks][kh][2] = v.z; x[ks][kh][3] = v.w;
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
            const float qinv_h = mx * (1.0f / 127.0f);
            qinv0 = __shfl_sync(0xffffffffu, qinv_h, (2 * tig) << 2);
            qinv1 = __shfl_sync(0xffffffffu, qinv_h, (2 * tig + 1) << 2);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[ks][kh][e] * up, hh[e], ll[e], mm[e]);
                    qb[0][ks][kh] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qb[1][ks][kh] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qb[2][ks][kh] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
            }
        }

        const bool pow2_pg = (page_size & (page_size - 1)) == 0;
        const int pg_shift = __ffs(page_size) - 1;
        const int pg_mask = page_size - 1;
        auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
        auto row_of = [&](int cell) -> long long {
            if (cell < 0) return -1;
            const int pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
            const int pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            return page >= 0 ? (page * n_kv_heads + kvh) * page_size + pg_off : -1;
        };
        const uint32_t k_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][0][0][0]);
        const uint32_t v_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][1][0][0]);
        auto issue = [&](long long r, int kv) {
            const int8_t* pool = (kv == 0 ? p.k_q : p.v_q) + dim0;
            const uint32_t dst_base = kv == 0 ? k_base : v_base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + 32 * j, cell = idx >> 2, c16 = idx & 3;
                const long long rr = __shfl_sync(0xffffffffu, r, cell);
                const bool ok = rr >= 0;
                const size_t off = ok ? (size_t) rr * HD + c16 * 16 : 0;
                const uint32_t swz_off = kv == 0 ? swz_p2t(cell, c16) : (uint32_t) swz(cell, c16 * 16);
                cp_async16_ca(dst_base + swz_off, pool + off, ok);
            }
            const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
            S.sc[warp][kv][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(sc + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        };
        long long r_nxt = row_of(cell_of(ci0 * CH2 + lane));
        issue(r_nxt, 0);
        cp_async_commit();
        issue(r_nxt, 1);
        cp_async_commit();
        r_nxt = row_of(cell_of((ci0 + 1) * CH2 + lane));
        int cell_nn = cell_of((ci0 + 2) * CH2 + lane);
        __syncthreads();

        float acc[8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; }
        const int8_t* const V = &S.kv[warp][1][0][0];
        const int matrix = lane >> 3, mrow = lane & 7;

        for (int ci = ci0; ci < ci1; ++ci) {
            const int c0 = ci * CH2;
            const bool more = ci + 1 < ci1;
            cp_async_wait1();
            __syncwarp();
#pragma unroll 1
            for (int nt = 0; nt < 2; ++nt) {
                int sh[4] = {0, 0, 0, 0}, slo[4] = {0, 0, 0, 0}, sm[4] = {0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t ka[4];
                    const int k_row = nt * 16 + (matrix & 1) * 8 + mrow;
                    const int k_c16 = ks * 2 + (matrix >> 1);
                    ldmatrix_x4_v3(ka, k_base + swz_p2t(k_row, k_c16));
                    imma16832(sh, ka, qb[0][ks]);
                    imma16832(slo, ka, qb[1][ks]);
                    imma16832_su(sm, ka, qb[2][ks]);
                }
                const int cell0 = nt * 16 + gid, cell1 = cell0 + 8;
                const float s0 = S.sc[warp][0][cell0], s1 = S.sc[warp][0][cell1];
                const int h0 = 2 * tig, h1 = h0 + 1;
                S.part[warp][h0][cell0] = join3(sh[0], slo[0], sm[0]) * qinv0 * s0;
                S.part[warp][h1][cell0] = join3(sh[1], slo[1], sm[1]) * qinv1 * s0;
                S.part[warp][h0][cell1] = join3(sh[2], slo[2], sm[2]) * qinv0 * s1;
                S.part[warp][h1][cell1] = join3(sh[3], slo[3], sm[3]) * qinv1 * s1;
            }
            __syncwarp();
            if (more) issue(r_nxt, 0);
            cp_async_commit();
            __syncthreads();
            if (t < G * 8) {
                const int r = t >> 3, sub = t & 7;
                float x[4], mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = sub * 4 + j;
                    x[j] = c0 + c < n
                               ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                               : -INFINITY;
                    mx = fmaxf(mx, x[j]);
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                    S.p[r][sub * 4 + j] = e;
                    sum += e;
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                __syncwarp();
                if (sub == 0) {
                    const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            __syncthreads();
            cp_async_wait1();
            __syncwarp();
            {
                float a[2][4];
                float mx = 0.0f;
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int cb = kh * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        a[kh][e] = S.p[gid][cb + e] * S.sc[warp][1][cb + e];
                        mx = fmaxf(mx, a[kh][e]);
                    }
                }
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                // Free-Half u16 P.V: pack p_hi in rows 0..7 and p_lo in the unused bottom rows 8..15
                // of the same m16n8k32 u8xs8 MMA (0 extra IMMAs, 256x finer softmax resolution).
                const float up = mx > 0.0f ? 65535.0f / mx : 0.0f;
                const float pinv = mx * (1.0f / 65535.0f);
                uint32_t pa[2], pa_lo[2];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int q0 = min(65535, max(0, __float2int_rn(a[kh][0] * up)));
                    const int q1 = min(65535, max(0, __float2int_rn(a[kh][1] * up)));
                    const int q2 = min(65535, max(0, __float2int_rn(a[kh][2] * up)));
                    const int q3 = min(65535, max(0, __float2int_rn(a[kh][3] * up)));
                    pa[kh] = pack4(q0 >> 8, q1 >> 8, q2 >> 8, q3 >> 8);
                    pa_lo[kh] = pack4(q0 & 255, q1 & 255, q2 & 255, q3 & 255);
                }
                uint32_t bv[2][8];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t lo[4], hi[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint2 w = *reinterpret_cast<const uint2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                        lo[e] = w.x;
                        hi[e] = w.y;
                    }
                    tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                    tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
                }
                __syncwarp();
                if (more) issue(r_nxt, 1);
                cp_async_commit();
                const float a0 = S.alpha[gid];
                const uint32_t au[4] = {pa[0], pa_lo[0], pa[1], pa_lo[1]};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int ch[4] = {0, 0, 0, 0};
                    const uint32_t b[2] = {bv[0][j], bv[1][j]};
                    imma16832_us(ch, au, b);
                    acc[j][0] = fmaf(acc[j][0], a0, (float) (ch[0] * 256 + ch[2]) * pinv);
                    acc[j][1] = fmaf(acc[j][1], a0, (float) (ch[1] * 256 + ch[3]) * pinv);
                }
            }
            r_nxt = row_of(cell_nn);
            cell_nn = cell_of((ci + 3) * CH2 + lane);
        }
        __syncthreads();
        pdl_trigger();
        float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            ep[gid][16 * tig + j] = acc[j][0];
            ep[gid][16 * tig + 8 + j] = acc[j][1];
        }
        __syncwarp();
        const int d_abs = dim0 + 2 * lane;
#pragma unroll 1
        for (int h = 0; h < G; ++h) {
            *reinterpret_cast<float2*>(pacc + (size_t) h * HD + d_abs) = make_float2(ep[h][2 * lane], ep[h][2 * lane + 1]);
        }
        if (t < G) { pml[2 * t] = S.mrow[t]; pml[2 * t + 1] = S.lsum[t]; }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) part; (void) cap;
    __trap();
#endif
}

// Transposed G == 8 22-bit Ozaki 2xFP16 split-K decode kernel (Smem3 = 22.3 KiB, 4 blocks/SM, 32 MMAs/warp/chunk
// instead of 64: half the MMAs, half the registers, 2x SM occupancy, while keeping full 22-bit Ozaki FP32-exact precision!).
__global__ void __launch_bounds__(THREADS, 4)
decode_attn_i8_split_ozaki_g8_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                                     const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                                     float* __restrict__ part, int cap) {
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
        (void) part; (void) cap;
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        Smem3& S = *reinterpret_cast<Smem3*>(smem_raw);
        const int qi = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, nsp = gridDim.z;
        const int n_head = n_kv_heads * G;
        q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        float* pacc = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) kvh * G * HD;
        float* pml = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) n_head * HD + (size_t) kvh * G * 2;
        ids += (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int n_all = (n + CH2 - 1) / CH2, per = (n_all + nsp - 1) / nsp;
        const int ci0 = sp * per, ci1 = min(n_all, ci0 + per);
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;

        if (ci0 >= ci1) {
            pdl_trigger();
            for (int i = t; i < G * HD; i += THREADS) pacc[(size_t) (i / HD) * HD + i % HD] = 0.0f;
            if (t < G) { pml[2 * t] = -INFINITY; pml[2 * t + 1] = 0.0f; }
            return;
        }
        if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

        // Per-warp 64-dim power-of-two Ozaki prescale into B-fragments qh[4][2], ql[4][2] (16 regs total!).
        float2 qv[4][2];
        float qm = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int kb = dim0 + kk * 16 + 2 * tig;
            qv[kk][0] = *reinterpret_cast<const float2*>(q + (size_t) gid * HD + kb);
            qv[kk][1] = *reinterpret_cast<const float2*>(q + (size_t) gid * HD + kb + 8);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(qv[kk][0].x), fabsf(qv[kk][0].y)),
                                 fmaxf(fabsf(qv[kk][1].x), fabsf(qv[kk][1].y))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = ldexpf(1.0f, 14 - qe);
        const float qdown = ldexpf(1.0f, qe - 14);
        uint32_t qh[4][2], ql[4][2];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float x0 = qv[kk][r].x * qup, x1 = qv[kk][r].y * qup;
                const __half2 hi = __floats2half2_rn(x0, x1);
                const float2 hf = __half22float2(hi);
                const __half2 lo = __floats2half2_rn(x0 - hf.x, x1 - hf.y);
                qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
                ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
            }
        }

        const bool pow2_pg = (page_size & (page_size - 1)) == 0;
        const int pg_shift = __ffs(page_size) - 1;
        const int pg_mask = page_size - 1;
        auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
        auto row_of = [&](int cell) -> long long {
            if (cell < 0) return -1;
            const int pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
            const int pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            return page >= 0 ? (page * n_kv_heads + kvh) * page_size + pg_off : -1;
        };
        const uint32_t k_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][0][0][0]);
        const uint32_t v_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][1][0][0]);
        auto issue = [&](long long r, int kv) {
            const int8_t* pool = (kv == 0 ? p.k_q : p.v_q) + dim0;
            const uint32_t dst_base = kv == 0 ? k_base : v_base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + 32 * j, cell = idx >> 2, c16 = idx & 3;
                const long long rr = __shfl_sync(0xffffffffu, r, cell);
                const bool ok = rr >= 0;
                const size_t off = ok ? (size_t) rr * HD + c16 * 16 : 0;
                cp_async16_ca(dst_base + (uint32_t) swz(cell, c16 * 16), pool + off, ok);
            }
            const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
            S.sc[warp][kv][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(sc + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        };
        long long r_nxt = row_of(cell_of(ci0 * CH2 + lane));
        issue(r_nxt, 0);
        cp_async_commit();
        issue(r_nxt, 1);
        cp_async_commit();
        r_nxt = row_of(cell_of((ci0 + 1) * CH2 + lane));
        int cell_nn = cell_of((ci0 + 2) * CH2 + lane);
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        const int8_t* const K = &S.kv[warp][0][0][0];
        const int8_t* const V = &S.kv[warp][1][0][0];

        for (int ci = ci0; ci < ci1; ++ci) {
            const int c0 = ci * CH2;
            const bool more = ci + 1 < ci1;
            cp_async_wait1();
            __syncwarp();
            // Transposed Q.K: K [16 cells x 16 dims] x Q [16 dims x 8 heads] -> 16 FP16 MMAs/warp/chunk (2x fewer!)
#pragma unroll 1
            for (int nt = 0; nt < 2; ++nt) {
                float tg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int cell0 = nt * 16 + gid, cell1 = cell0 + 8;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int col = kk * 16 + 2 * tig;
                    uint32_t a[4];
                    a[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell0, col)));
                    a[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell1, col)));
                    a[2] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell0, col + 8)));
                    a[3] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell1, col + 8)));
                    mma16816(tg, a, qh[kk]);
                    mma16816(tg, a, ql[kk]);
                }
                const float s0 = S.sc[warp][0][cell0] * qdown;
                const float s1 = S.sc[warp][0][cell1] * qdown;
                const int h0 = 2 * tig, h1 = h0 + 1;
                S.part[warp][h0][cell0] = tg[0] * s0;
                S.part[warp][h1][cell0] = tg[1] * s0;
                S.part[warp][h0][cell1] = tg[2] * s1;
                S.part[warp][h1][cell1] = tg[3] * s1;
            }
            __syncwarp();
            if (more) issue(r_nxt, 0);
            cp_async_commit();
            __syncthreads();
            if (t < G * 8) {
                const int r = t >> 3, sub = t & 7;
                float x[4], mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = sub * 4 + j;
                    x[j] = c0 + c < n
                               ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                               : -INFINITY;
                    mx = fmaxf(mx, x[j]);
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                    S.p[r][sub * 4 + j] = e;
                    sum += e;
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                __syncwarp();
                if (sub == 0) {
                    const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            __syncthreads();
            cp_async_wait1();
            __syncwarp();
            // Transposed P.V: V^T [16 dims x 16 cells] x P [16 cells x 8 heads] -> 16 FP16 MMAs/warp/chunk (2x fewer!)
            {
                float vmax = S.sc[warp][1][lane];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
                const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
                const float vdown = vmax * (1.0f / 16384.0f);
                float tmp[4][4];
#pragma unroll
                for (int j = 0; j < 4; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                    const float w0 = S.sc[warp][1][cA] * vup, w1 = S.sc[warp][1][cA + 1] * vup;
                    const float w2 = S.sc[warp][1][cB] * vup, w3 = S.sc[warp][1][cB + 1] * vup;
                    const float p0 = S.p[gid][cA] * w0, p1 = S.p[gid][cA + 1] * w1;
                    const float p2 = S.p[gid][cB] * w2, p3 = S.p[gid][cB + 1] * w3;
                    uint32_t ph[2], pl[2];
                    ph[0] = pack_h2(p0, p1);
                    ph[1] = pack_h2(p2, p3);
                    {
                        const __half2* h = reinterpret_cast<const __half2*>(ph);
                        float2 f = __half22float2(h[0]); pl[0] = pack_h2(p0 - f.x, p1 - f.y);
                        f = __half22float2(h[1]); pl[1] = pack_h2(p2 - f.x, p3 - f.y);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int d0 = j * 16 + gid, d1 = d0 + 8;
                        uint32_t a[4];
                        a[0] = i8x2_to_h2((uint8_t) V[swz(cA, d0)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d0)] << 8));
                        a[1] = i8x2_to_h2((uint8_t) V[swz(cA, d1)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d1)] << 8));
                        a[2] = i8x2_to_h2((uint8_t) V[swz(cB, d0)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d0)] << 8));
                        a[3] = i8x2_to_h2((uint8_t) V[swz(cB, d1)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d1)] << 8));
                        mma16816(tmp[j], a, ph);
                        mma16816(tmp[j], a, pl);
                    }
                }
                __syncwarp();
                if (more) issue(r_nxt, 1);
                cp_async_commit();
                const float a0 = S.alpha[2 * tig], a1 = S.alpha[2 * tig + 1];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                    acc[j][1] = fmaf(acc[j][1], a1, tmp[j][1] * vdown);
                    acc[j][2] = fmaf(acc[j][2], a0, tmp[j][2] * vdown);
                    acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
                }
            }
            r_nxt = row_of(cell_nn);
            cell_nn = cell_of((ci + 3) * CH2 + lane);
        }
        __syncthreads();
        pdl_trigger();
        float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
        const int h0 = 2 * tig, h1 = h0 + 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ep[h0][j * 16 + gid] = acc[j][0];
            ep[h1][j * 16 + gid] = acc[j][1];
            ep[h0][j * 16 + gid + 8] = acc[j][2];
            ep[h1][j * 16 + gid + 8] = acc[j][3];
        }
        __syncwarp();
        const int d_abs = dim0 + 2 * lane;
#pragma unroll 1
        for (int h = 0; h < G; ++h) {
            *reinterpret_cast<float2*>(pacc + (size_t) h * HD + d_abs) = make_float2(ep[h][2 * lane], ep[h][2 * lane + 1]);
        }
        if (t < G) { pml[2 * t] = S.mrow[t]; pml[2 * t + 1] = S.lsum[t]; }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) part; (void) cap;
    __trap();
#endif
}

[[maybe_unused]] inline int pa_device_cc_v3() {
    static std::atomic<int> cc[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int cur = cc[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        const char* w = std::getenv("STRATA_QSA_WARP");
        const int real_cc = strata::cc_of(major, minor);
        cur = w && (!std::strcmp(w, "1") || !std::strcmp(w, "attn")) && real_cc >= 75 ? 75 : real_cc;
        cc[dev].store(cur, std::memory_order_release);
    }
    return cur;
}
#endif  // !__HIPCC__

template <int KV_MODE, bool PF = false>
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem<KV_MODE, PF>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_kernel<KV_MODE, PF>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_kernel<KV_MODE, PF><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}


// PR #600: compiled only into the experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON), the one build that runs on a
// Volta card; the ready-made engine has none of it (no extra kernels to load, the same code as before).
#if !defined(__HIPCC__) && defined(STRATA_PA_VOLTA_BUILD)
// ---- sm_70 (Volta): v1's structure on mma.m8n8k4 ------------------------------------------------------------------
// Volta's tensor cores only have m8n8k4 (FP16 in, FP32 accumulate): per warp FOUR independent 8x8x4 products, one per
// quad-pair (QP q = lanes 4q..4q+3 and 4q+16..4q+19; thread j = (lane & 3) + 4 * (lane >> 4) within it). Layout, measured on
// a V100 (tools-free microtest, and equal to turbomind's SM70_MMA_884): the thread holds row j of A (k 0..3 as two
// registers) and column j of B (k 0..3); C register i is row (lane & 1) + 4 * (lane >> 4) + 2 * ((i >> 1) & 1),
// column (lane & 2) + 4 * (i >> 2) + (i & 1) of its QP's 8x8 tile.
//   q.k: warp w owns dims [64w, 64w+64) = int8 scale group w; QP q takes cells 8q..8q+7 of the 32-cell chunk; 16 k-steps
//        of 4 dims, two 8-row blocks (12 heads + 4 zero rows), q as hi + lo halves. The warp's partial (times the
//        cells' K scale) goes to S.part[w]; the softmax adds the four groups in a fixed order (deterministic).
//   p.v: warp w owns dims [64w, 64w+64) again; QP q takes the 16 dims 64w+16q.. (two n-tiles of 8); k = the 32 cells in
//        steps of 4; p carries the V scale (as v1) and is split into hi + lo halves.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define STRATA_PA_VOLTA 1
#else
#define STRATA_PA_VOLTA 0
#endif

__device__ __forceinline__ void mma884(float* c, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if STRATA_PA_VOLTA
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    __trap();   // m8n8k4 is a Volta instruction; the host only launches this kernel on sm_70
#endif
}

template <int KV_MODE>
struct Smem70 {
    using KElem = typename std::conditional<KV_MODE == 0, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1 || KV_MODE == 4, int8_t, __half>::type;
    static constexpr int KROW = KV_MODE == 0 ? HD + 8 : HD + 16;
    static constexpr int VROW = (KV_MODE == 1 || KV_MODE == 4) ? HD + 16 : HD + 8;
    static constexpr int SCALE_GROUPS = KV_MODE == 4 ? HD / QK4_0 : 4;
    __half qh[16][QS];
    __half ql[16][QS];
    // Q4_0 gathers K and V together. The other modes reuse one buffer after the score tile (#5523).
    struct Rows { KElem k[CH][KROW]; VElem v[CH][VROW]; };
    struct SharedRows { union { KElem k[CH][KROW]; VElem v[CH][VROW]; }; };
    alignas(16) typename std::conditional<KV_MODE == 4, Rows, SharedRows>::type kv;
    float ks[CH][SCALE_GROUPS];
    float vs[CH][SCALE_GROUPS];
    float part[4][16][CH + 4];   // q.k per dim group (scaled by the cell's K scale)
    float s[16][CH + 4];         // the chunk's probabilities
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[2][CH];        // double-buffered pool rows: the next chunk's lookups hide under p.v
};

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) prompt_attn_v70_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ steps, int n_kv_heads,
                                                                  int page_size, float scale_log2,
                                                                  float* __restrict__ attn, int cap) {
#if STRATA_PA_VOLTA   // the sm_70 image only: the sm_75+ and sm_6x images of this file keep an empty kernel (the host launches it on sm_70 alone)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem70<KV_MODE>& S = *reinterpret_cast<Smem70<KV_MODE>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);   // quad-pair, thread within it
    const int crow = (lane & 1) + 4 * (lane >> 4);                        // C row of register 0 (+2 per register pair)
    const int ccol = lane & 2;                                           // C column of register 0 (+4 per half, +1 per reg)

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[2][2][8];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[rb][nt][i] = 0.0f;

    // the pool rows of a chunk: -1 past the selection and for a page the KV streaming left non-resident (the
    // decode kernel masks those, so this kernel does too).  Chunk 0's rows fill one buffer here; every later
    // chunk's lookups fill the other just before the previous p.v, where their global latency hides.
    int rbuf = 0;
    if (t < CH) {
        long long r = -1;
        if (t < min(CH, n)) {
            const int cell = ids[t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        S.row[0][t] = r;
    }
    for (int c0 = 0; c0 < n; c0 += CH, rbuf ^= 1) {
        const int nh = min(CH, n - c0);
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        if constexpr (KV_MODE == 4) {
            // q4_0 K and V: one (K or V, cell, block) per item - the block's 16 code bytes (2-byte aligned: eight
            // 16-bit loads) become 32 exact int8 codes (element j in the low nibble of byte j, j + 16 in the high
            // one), its fp16 scale goes to ks/vs
            constexpr int BLKS = HD / QK4_0;
            constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
            for (int i = t; i < 2 * CH * BLKS; i += THREADS) {
                const int kv = i / (CH * BLKS), rem = i % (CH * BLKS), c = rem / BLKS, b = rem % BLKS;
                const long long r = S.row[rbuf][c];
                uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
                float d = 0.0f;
                if (r >= 0) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((kv == 0 ? p.k_q4 : p.v_q4) + r * BYTES) + b;
                    d = __half2float(__ushort_as_half(__ldg(&blk->d)));
                    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
                    uint32_t w[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        w[j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
                    // per byte: the low nibble minus 8 is element j, the high one minus 8 element j + 16
                    lo = make_uint4(__vsub4(w[0] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[1] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(w[2] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[3] & 0x0F0F0F0Fu, 0x08080808u));
                    hi = make_uint4(__vsub4((w[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
                }
                int8_t* dst = kv == 0 ? &S.kv.k[c][b * QK4_0] : &S.kv.v[c][b * QK4_0];
                reinterpret_cast<uint4*>(dst)[0] = lo;
                reinterpret_cast<uint4*>(dst)[1] = hi;
                (kv == 0 ? S.ks : S.vs)[c][b] = d;
            }
        } else {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            constexpr int KPT = (CH * KPIECES + THREADS - 1) / THREADS;
            static_assert((CH * KPIECES) % THREADS == 0, "the staging pieces divide evenly");
            // issue every global load of a thread before any of its stores: they then overlap each other instead
            // of paying the HBM latency one at a time
            uint4 kx[KPT];
            int kc[KPT], kp[KPT];
#pragma unroll
            for (int s = 0; s < KPT; ++s) {
                const int i = t + s * THREADS;
                kc[s] = i / KPIECES; kp[s] = i % KPIECES;
                const long long r = S.row[rbuf][kc[s]];
                kx[s] = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx[s] = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + kp[s]);
                    else   // modes 1 and 3: the K side is INT8
                        kx[s] = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + kp[s]);
                }
            }
#pragma unroll
            for (int s = 0; s < KPT; ++s)
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[kc[s]][0]) + kp[s] * 16) = kx[s];
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[rbuf][c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        // scores: warp w = dim group w (64 dims), QP q = cells 8q..8q+7. The hi and lo halves of q accumulate in
        // separate m8n8k4 chains (tg, tgl), added in FP32 at the end: Volta's tensor cores truncate as they
        // accumulate, and in one chain behind the hi products most of the lo half was lost (error vs FP64 at 32K
        // 5.1e-6 -> 2.3e-6, the FP32 kernel's level). The same for p.v below.
        {
            constexpr int groups_per_warp = KV_MODE == 4 ? 2 : 1;
#pragma unroll
            for (int group = 0; group < groups_per_warp; ++group) {
                float tg[2][8], tgl[2][8];
#pragma unroll
                for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                    for (int i = 0; i < 8; ++i) tg[rb][i] = tgl[rb][i] = 0.0f;
                const int cell_b = qp * 8 + jj;
#pragma unroll
                for (int step = 0; step < 16 / groups_per_warp; ++step) {
                    const int d0 = warp * 64 + group * (64 / groups_per_warp) + step * 4;
                    uint32_t b0, b1;
                    if constexpr (KV_MODE != 0) {   // quantized K codes are exact in FP16
                        const uint32_t raw = *reinterpret_cast<const uint32_t*>(&S.kv.k[cell_b][d0]);
                        b0 = i8x2_to_h2(raw & 0xffffu);
                        b1 = i8x2_to_h2(raw >> 16);
                    } else {
                        const uint2 raw = *reinterpret_cast<const uint2*>(&S.kv.k[cell_b][d0]);
                        b0 = raw.x;
                        b1 = raw.y;
                    }
#pragma unroll
                    for (int rb = 0; rb < 2; ++rb) {
                        const uint2 ah = *reinterpret_cast<const uint2*>(&S.qh[rb * 8 + jj][d0]);
                        const uint2 al = *reinterpret_cast<const uint2*>(&S.ql[rb * 8 + jj][d0]);
                        mma884(tg[rb], ah.x, ah.y, b0, b1);
                        mma884(tgl[rb], al.x, al.y, b0, b1);
                    }
                }
#pragma unroll
                for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = rb * 8 + crow + 2 * ((i >> 1) & 1);
                        const int cell = qp * 8 + ccol + 4 * (i >> 2) + (i & 1);
                        const float part = (tg[rb][i] + tgl[rb][i]) * S.ks[cell][warp * groups_per_warp + group];
                        if (group == 0) S.part[warp][row][cell] = part;
                        else S.part[warp][row][cell] += part;
                    }
            }
        }
        __syncthreads();
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = sub * PER + j;
                const float sum4 = ((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c];
                const bool valid = c < nh && (KV_MODE != 4 || S.row[rbuf][c] >= 0);
                x[j] = valid ? sum4 * qdown : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        // #5523: scores are finished (syncthreads above) — now gather V into the shared K/V union before p.v.
        if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
            constexpr int BLKS = HD / QK4_0;
            constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
            for (int i = t; i < CH * BLKS; i += THREADS) {
                const int c = i / BLKS, b = i % BLKS;
                const long long r = S.row[rbuf][c];
#pragma unroll
                for (int j = 0; j < QK4_0; ++j) S.kv.v[c][b * QK4_0 + j] = __half(0);
                if (r >= 0) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                    const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                    for (int j = 0; j < QK4_0 / 2; ++j) {
                        S.kv.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                        S.kv.v[c][b * QK4_0 + j + QK4_0 / 2] =
                            __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                    }
                }
            }
        } else if constexpr (KV_MODE != 4) {
            constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
            constexpr int VPT = (CH * VPIECES + THREADS - 1) / THREADS;
            static_assert((CH * VPIECES) % THREADS == 0, "the staging pieces divide evenly");
            uint4 vx[VPT];
            int vc[VPT], vp[VPT];
#pragma unroll
            for (int s = 0; s < VPT; ++s) {
                const int i = t + s * THREADS;
                vc[s] = i / VPIECES; vp[s] = i % VPIECES;
                const long long r = S.row[rbuf][vc[s]];
                vx[s] = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 1)
                        vx[s] = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + vp[s]);
                    else
                        vx[s] = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + vp[s]);
                }
            }
#pragma unroll
            for (int s = 0; s < VPT; ++s)
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[vc[s]][0]) + vp[s] * 16) = vx[s];
        }
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64) (int8 scale group w), QP q its 16 dims 64w+16q..; the V scale is folded
        // into p relative to the chunk's largest, times 2^14 (as v1)
        {
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) {
                if constexpr (KV_MODE == 4)
                    vmax = fmaxf(vmax, fmaxf(fabsf(S.vs[c][2 * warp]), fabsf(S.vs[c][2 * warp + 1])));
                else
                    vmax = fmaxf(vmax, S.vs[c][warp]);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[2][2][8], tmpl[2][2][8];   // the hi and lo halves of p in separate chains (see the scores)
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[rb][nt][i] = tmpl[rb][nt][i] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 4; ++ks) {
                const int c0 = ks * 4;
                float w[4];
#pragma unroll
                // A quad-pair's 16 output dimensions use one of the two Q4_0 scales in the warp.
                for (int e = 0; e < 4; ++e) w[e] = S.vs[c0 + e][KV_MODE == 4 ? 2 * warp + qp / 2 : warp] * vup;
                uint2 ah[2], al[2];
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const float4 pv = *reinterpret_cast<const float4*>(&S.s[rb * 8 + jj][c0]);
                    const float p0 = pv.x * w[0], p1 = pv.y * w[1], p2 = pv.z * w[2], p3 = pv.w * w[3];
                    ah[rb].x = pack_h2(p0, p1);
                    ah[rb].y = pack_h2(p2, p3);
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ah[rb].x));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&ah[rb].y));
                    al[rb].x = pack_h2(p0 - f01.x, p1 - f01.y);
                    al[rb].y = pack_h2(p2 - f23.x, p3 - f23.y);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int d = warp * 64 + qp * 16 + nt * 8 + jj;
                    uint32_t b0, b1;
                    if constexpr (KV_MODE == 1 || KV_MODE == 4) {
                        const uint32_t x0 = (uint8_t) S.kv.v[c0][d] | ((uint32_t) (uint8_t) S.kv.v[c0 + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.kv.v[c0 + 2][d] | ((uint32_t) (uint8_t) S.kv.v[c0 + 3][d] << 8);
                        b0 = i8x2_to_h2(x0);
                        b1 = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.kv.v[c0][d], S.kv.v[c0 + 1][d]);
                        const __half2 h1 = __halves2half2(S.kv.v[c0 + 2][d], S.kv.v[c0 + 3][d]);
                        b0 = *reinterpret_cast<const uint32_t*>(&h0);
                        b1 = *reinterpret_cast<const uint32_t*>(&h1);
                    }
#pragma unroll
                    for (int rb = 0; rb < 2; ++rb) {
                        mma884(tmp[rb][nt], ah[rb].x, ah[rb].y, b0, b1);
                        mma884(tmpl[rb][nt], al[rb].x, al[rb].y, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                float a_[2];
                a_[0] = S.alpha[rb * 8 + crow];
                a_[1] = S.alpha[rb * 8 + crow + 2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        acc[rb][nt][i] = fmaf(acc[rb][nt][i], a_[(i >> 1) & 1], (tmp[rb][nt][i] + tmpl[rb][nt][i]) * vdown);
            }
        }
        // the next chunk's pool rows, into the other buffer: the two global lookups per cell hide under p.v
        if (c0 + CH < n && t < CH) {
            long long r = -1;
            const int idx = c0 + CH + t;
            if (idx < n) {
                const int cell = ids[idx];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[rbuf ^ 1][t] = r;
        }
    }
    __syncthreads();
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = rb * 8 + crow + 2 * h;
            if (row >= G) continue;
            const float l = S.lsum[row];
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int i = hh * 4 + h * 2;               // registers i, i+1: row h, columns ccol + 4 * hh + {0, 1}
                    const int d = warp * 64 + qp * 16 + nt * 8 + ccol + 4 * hh;
                    *reinterpret_cast<float2*>(attn + (size_t) row * HD + d) =
                        make_float2(acc[rb][nt][i] * inv, acc[rb][nt][i + 1] * inv);
                }
        }
#endif  // STRATA_PA_VOLTA
}

template <int KV_MODE>
bool launch70(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
              const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem70<KV_MODE>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if constexpr (KV_MODE == 4) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            if (major != 7 || minor != 0) return false;
        }
        if (cudaFuncSetAttribute(prompt_attn_v70_kernel<KV_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_v70_kernel<KV_MODE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (sm_70): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#else   // AMD, or a build without the Volta kernels (STRATA_PA_VOLTA_BUILD): no m8n8k4 kernel (the caller keeps the old one)
template <int KV_MODE>
bool launch70(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*,
              int64_t, cudaStream_t) {
    return false;
}
#endif  // !__HIPCC__ && STRATA_PA_VOLTA_BUILD

#if defined(__HIPCC__)
// ---- S6: the int8-KV prompt attention on RDNA4 matrix cores (opt-in: STRATA_HIP_WMMA=1, gfx12 only). The design of
// the v2 kernel above with gfx12's v_wmma_f32_16x16x16_f16 (wave32) in place of m16n8k16: wave w owns dims
// [64w, 64w+64) (int8 scale group w) for q.k and p.v; q and p are split into FP16 hi + lo parts, the int8 codes enter
// exactly as FP16, the scales are applied in FP32 and the four groups' q.k partials are added in a fixed order.
// FP32-level accuracy, deterministic, but not bitwise equal to qsa_decode_attn_batch (another summation order).
// Fragment layout (16x16x16, wave32, checked on gfx1201): A lane l holds A[l % 16][(l / 16) * 8 + i], B lane l holds
// B[(l / 16) * 8 + i][l % 16], C/D lane l holds D[(l / 16) * 8 + i][l % 16], i = 0..7.
// gfx11 (RDNA3 / RDNA3.5: gfx110x, gfx115x) has the same instruction with another layout: A lane l holds all 16 k of
// row l % 16 (lanes 16..31 repeat lanes 0..15), B lane l all 16 k of column l % 16, and C/D lane l holds
// D[2 * i + l / 16][l % 16]. PA_KL is the k values per lane (8 or 16), PA_KOFF(half) the first one, PA_ROW the C row.
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_PA_WMMA 1
#define STRATA_PA_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__) || defined(__gfx1152__)
#define STRATA_PA_WMMA 1
#define STRATA_PA_GFX11 1
#else
#define STRATA_PA_WMMA 0
#define STRATA_PA_GFX11 0
#endif
#if STRATA_PA_GFX11
constexpr int PA_KL = 16;
#define PA_KOFF(half) 0
#define PA_ROW(i, half) (2 * (i) + (half))
#else
constexpr int PA_KL = 8;
#define PA_KOFF(half) ((half) * 8)
#define PA_ROW(i, half) ((half) * 8 + (i))
#endif
typedef _Float16 wh8 __attribute__((ext_vector_type(PA_KL)));
typedef float wf8 __attribute__((ext_vector_type(8)));
constexpr int WCH = 32;          // cells per chunk (two 16-cell tiles)
constexpr int WVS = 80;          // staged V row stride in bytes (64 codes, 16-byte aligned, banks spread)
// TR (STRATA_PA_TRIM, experiment): rows = G (12) instead of 16 in part and p. The WMMA's rows 12..15 are zero queries whose scores
// nothing reads; the kernel never stores or reads them then, and the 12 real rows see the same values in the same order.
// Less LDS a block = more blocks resident (LDS, not VGPRs, limits the occupancy here: 5 waves a SIMD).
template <int R, int VS = WVS>
struct alignas(16) SmemWT {
    float part[4][R][WCH + 1];   // q.k per dim group
    float p[R][WCH + 1];
    float vs[4][WCH];            // V scale per (group, cell)
    int valid[WCH];              // the cell has a resident pool row
    uint8_t v[4][WCH][VS];       // per wave: the chunk's V codes of its group, one row per cell
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
// R9700 Phase 17 compact LDS (13,040 B <= 13,107 B -> 5 CTAs/CU = +25% occupancy, 0 ULP!):
// p aliases part[0] (guarded by sync before next chunk writes part), v has 64B rows (0-conflict uint4 swizzle).
template <int R>
struct alignas(16) SmemWCompact {
    float part[4][R][WCH];       // 4,096 B (p aliases part[0])
    float vs[4][WCH];            //   512 B
    uint8_t v[4][WCH][64];       // 8,192 B
    uint8_t valid[WCH];          //    32 B
    float qmax[4];               //    16 B
    float alpha[16];             //    64 B
    float lsum[16];              //    64 B
    float mrow[16];              //    64 B
};
template <int TR, int R> struct SmemWSelect { using Type = SmemWT<R, TR == 3 ? 80 : ((TR == 2 || TR == 5) ? 72 : WVS)>; };
template <int R> struct SmemWSelect<4, R> { using Type = SmemWCompact<R>; };
using SmemW = SmemWT<16>;

__device__ __forceinline__ wf8 wmma_f16(wh8 a, wh8 b, wf8 c) {
#if STRATA_PA_WMMA && STRATA_PA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif STRATA_PA_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ wh8 i8_to_h(const uint32_t* x) {   // PA_KL codes, exact: |code| <= 128
#if !STRATA_PA_GFX11 && defined(__GFX12__)
    typedef _Float16 wh2 __attribute__((ext_vector_type(2)));
    const wh2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
    const uint32_t u0 = x[0] ^ 0x80808080u;
    const uint32_t u1 = x[1] ^ 0x80808080u;
    const wh2 h0 = __builtin_bit_cast(wh2, __builtin_amdgcn_perm(0x64646464u, u0, 0x07010700u)) + off;
    const wh2 h1 = __builtin_bit_cast(wh2, __builtin_amdgcn_perm(0x64646464u, u0, 0x07030702u)) + off;
    const wh2 h2 = __builtin_bit_cast(wh2, __builtin_amdgcn_perm(0x64646464u, u1, 0x07010700u)) + off;
    const wh2 h3 = __builtin_bit_cast(wh2, __builtin_amdgcn_perm(0x64646464u, u1, 0x07030702u)) + off;
    return wh8{h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1]};
#else
    wh8 h;
#pragma unroll
    for (int i = 0; i < PA_KL; ++i) h[i] = (_Float16) (int) (int8_t) (x[i / 4] >> (8 * (i % 4)));
    return h;
#endif
}

__device__ __forceinline__ void pa_lds_barrier() {
#if defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// SPLIT = true (default): q and p carried as FP16 hi + lo pairs (two WMMAs each: FP32-level). S23 (opt-in
// STRATA_PA_FAST=1): SPLIT = false, one FP16 image each - half the matrix work, rounding-level (FP16 attention as the
// usual flash-attention kernels), quality-gated
// GATE = true (STRATA_QSA_FUSE_GATE): the attention output gate of the QSA layer in the epilogue - o16[qi * ld16 + h * HD + d] =
// half(a * (1 / (1 + expf(-qf[qi * n_head * 2 * HD + h * 2 * HD + HD + d])))) with a the value `attn` would have held: the
// expressions of the prefill's gate_attn_kernel, so the FP16 image is the same bits and `attn` is neither written nor read back.
// RPF (STRATA_PA_RPF, experiment): chunk ci + 1's id and page-table reads are issued before chunk ci's compute.  The kernel
// body is shared by prompt_attn_wmma_kernel and the VGPR-capped copies prompt_attn_wmma_nv<N> (STRATA_PA_NV, experiment:
// amdgpu_num_vgpr(N) needs a literal, so one stamped kernel per cap).  They only move loads and registers around: the
// arithmetic, its order and the output bits are the same.
template <bool SPLIT, bool GATE, bool RPF, int TR, bool OUT_BF16 = false>
__device__ __forceinline__ void prompt_attn_wmma_body(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps, int n_kv_heads,
                                                                   int page_size, float scale_log2,
                                                                   float* __restrict__ attn, int cap,
                                                                   const float* __restrict__ qf,
                                                                   uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_WMMA
    __shared__ typename SmemWSelect<TR, TR ? G : 16>::Type S;
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;   // fragment column / k half
    const int dim0 = warp * 64;

    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    // q A fragments of this wave's 64 dims: row = col (heads 12..15 zero), k = dim0 + kk*16 + PA_KOFF(half) + i
    wh8 qh[4], ql[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float x[PA_KL];
        if (col < G) {
            const float4* src = reinterpret_cast<const float4*>(q + (size_t) col * HD + dim0 + kk * 16 + PA_KOFF(half));
#pragma unroll
            for (int j = 0; j < PA_KL / 4; ++j) {
                const float4 a = src[j];
                x[4 * j] = a.x; x[4 * j + 1] = a.y; x[4 * j + 2] = a.z; x[4 * j + 3] = a.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < PA_KL; ++i) x[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < PA_KL; ++i) {
            const float v = x[i] * qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            ql[kk][i] = (_Float16) (v - (float) hi);
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + WCH - 1) / WCH;
    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;
    // chunk ci's cell for this lane (lane = cell index): its pool row, or -1 (past the selection, or a block the KV
    // streaming left non-resident: masked as in the decode kernel)
    auto row_of = [&](int ci) -> long long {
        const int c0 = ci * WCH;
        long long r = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const int pg_idx = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
            const int pg_off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + pg_off;
        }
        return r;
    };
    // a chunk's global reads: this wave's V slice (64 bytes of each row) and V scale, and the K fragments (8 or 16
    // consecutive codes per lane) and K scales of its two 16-cell tiles
    struct Chunk {
        long long row;
        uint4 v[4];
        float vsc, ksc[2];
        uint32_t kx[2][4][PA_KL / 4];
    };
    auto fetch_v = [&](long long row, Chunk& d) {
        d.row = row;
        d.v[0] = d.v[1] = d.v[2] = d.v[3] = make_uint4(0, 0, 0, 0);
        d.vsc = 0.0f;
        if (row >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(p.v_q + row * HD + dim0);
            d.v[0] = __ldg(src); d.v[1] = __ldg(src + 1); d.v[2] = __ldg(src + 2); d.v[3] = __ldg(src + 3);
            d.vsc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / KV_Q8_GROUP) + warp)));
        }
    };
    auto fetch_k = [&](long long row, Chunk& d) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            d.ksc[nt] = 0.0f;
            if (rr >= 0) d.ksc[nt] = __half2float(__ushort_as_half(__ldg(p.k_scale + rr * (HD / KV_Q8_GROUP) + warp)));
#if !STRATA_PA_GFX11
            if constexpr (TR == 5) {
                // R9700 Phase 20: 2 x uint4 (16B global_load_b128) + 1-cycle __shfl_xor(..., 16) instead of 4 x uint2!
                const uint4* kbase = rr >= 0 ? reinterpret_cast<const uint4*>(p.k_q + rr * HD + dim0 + half * 16) : nullptr;
                const uint4 v0 = kbase ? __ldg(kbase + 0) : make_uint4(0, 0, 0, 0);
                const uint4 v1 = kbase ? __ldg(kbase + 2) : make_uint4(0, 0, 0, 0);
                const uint32_t s0x = __shfl_xor(half == 0 ? v0.z : v0.x, 16);
                const uint32_t s0y = __shfl_xor(half == 0 ? v0.w : v0.y, 16);
                const uint32_t s1x = __shfl_xor(half == 0 ? v1.z : v1.x, 16);
                const uint32_t s1y = __shfl_xor(half == 0 ? v1.w : v1.y, 16);
                d.kx[nt][0][0] = half == 0 ? v0.x : s0x; d.kx[nt][0][1] = half == 0 ? v0.y : s0y;
                d.kx[nt][1][0] = half == 0 ? s0x : v0.z; d.kx[nt][1][1] = half == 0 ? s0y : v0.w;
                d.kx[nt][2][0] = half == 0 ? v1.x : s1x; d.kx[nt][2][1] = half == 0 ? v1.y : s1y;
                d.kx[nt][3][0] = half == 0 ? s1x : v1.z; d.kx[nt][3][1] = half == 0 ? s1y : v1.w;
            } else
#endif
            {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
                    for (int i = 0; i < PA_KL / 4; ++i) d.kx[nt][kk][i] = 0;
                    if (rr >= 0) {
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(p.k_q + rr * HD + dim0 + kk * 16 + PA_KOFF(half));
#if STRATA_PA_GFX11
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(src));
                        d.kx[nt][kk][0] = v.x; d.kx[nt][kk][1] = v.y; d.kx[nt][kk][2] = v.z; d.kx[nt][kk][3] = v.w;
#else
                        const uint2 v = __ldg(reinterpret_cast<const uint2*>(src));
                        d.kx[nt][kk][0] = v.x; d.kx[nt][kk][1] = v.y;
#endif
                    }
                }
            }
        }
    };
    auto fetch = [&](long long row, Chunk& d) { fetch_v(row, d); fetch_k(row, d); };
    auto chunk = [&](const Chunk& cd) {
        // stage this wave's V slice and scale
        {
            if constexpr (TR == 3) {
#if !STRATA_PA_GFX11 && defined(__GFX12__)
                // 4x4 in-register byte transpose: S.v[warp] reinterpreted as uint32_t[64][10] (stride 10 = 0 bank conflicts on ds_load_b64!)
                const int c4 = lane >> 2, sub = lane & 3;
                const uint32_t s_lo = (uint32_t) sub | ((uint32_t) (4 + sub) << 8);
                uint32_t* vt = reinterpret_cast<uint32_t*>(&S.v[warp][0][0]);
                uint32_t vw[16];
                vw[0] = cd.v[0].x; vw[1] = cd.v[0].y; vw[2] = cd.v[0].z; vw[3] = cd.v[0].w;
                vw[4] = cd.v[1].x; vw[5] = cd.v[1].y; vw[6] = cd.v[1].z; vw[7] = cd.v[1].w;
                vw[8] = cd.v[2].x; vw[9] = cd.v[2].y; vw[10] = cd.v[2].z; vw[11] = cd.v[2].w;
                vw[12] = cd.v[3].x; vw[13] = cd.v[3].y; vw[14] = cd.v[3].z; vw[15] = cd.v[3].w;
#pragma unroll
                for (int dw = 0; dw < 16; ++dw) {
                    const uint32_t w = vw[dw];
                    const uint32_t w0 = __shfl(w, (c4 << 2) | 0);
                    const uint32_t w1 = __shfl(w, (c4 << 2) | 1);
                    const uint32_t w2 = __shfl(w, (c4 << 2) | 2);
                    const uint32_t w3 = __shfl(w, (c4 << 2) | 3);
                    const uint32_t p01 = __builtin_amdgcn_perm(w1, w0, s_lo);
                    const uint32_t p23 = __builtin_amdgcn_perm(w3, w2, s_lo);
                    vt[(4 * dw + sub) * 10 + c4] = __builtin_amdgcn_perm(p23, p01, 0x05040100u);
                }
#else
                uint4* dst = reinterpret_cast<uint4*>(&S.v[warp][lane][0]);
                dst[0] = cd.v[0]; dst[1] = cd.v[1]; dst[2] = cd.v[2]; dst[3] = cd.v[3];
#endif
            } else if constexpr (TR == 2 || TR == 5) {   // 72-byte rows (8-byte aligned): 1,024 bytes less LDS a block
                uint2* dst = reinterpret_cast<uint2*>(&S.v[warp][lane][0]);
                dst[0] = make_uint2(cd.v[0].x, cd.v[0].y); dst[1] = make_uint2(cd.v[0].z, cd.v[0].w);
                dst[2] = make_uint2(cd.v[1].x, cd.v[1].y); dst[3] = make_uint2(cd.v[1].z, cd.v[1].w);
                dst[4] = make_uint2(cd.v[2].x, cd.v[2].y); dst[5] = make_uint2(cd.v[2].z, cd.v[2].w);
                dst[6] = make_uint2(cd.v[3].x, cd.v[3].y); dst[7] = make_uint2(cd.v[3].z, cd.v[3].w);
            } else if constexpr (TR == 4) {
                // 0-bank-conflict uint4 swizzle: 4 chunks of 16 bytes per cell, swizzled by (lane & 3)
                uint4* dst = reinterpret_cast<uint4*>(&S.v[warp][lane][0]);
                const int swz = lane & 3;
                dst[0 ^ swz] = cd.v[0]; dst[1 ^ swz] = cd.v[1]; dst[2 ^ swz] = cd.v[2]; dst[3 ^ swz] = cd.v[3];
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&S.v[warp][lane][0]);
                dst[0] = cd.v[0]; dst[1] = cd.v[1]; dst[2] = cd.v[2]; dst[3] = cd.v[3];
            }
            S.vs[warp][lane] = cd.vsc;
            if (warp == 0) S.valid[lane] = cd.row >= 0;
        }
        // When TR == 4, S.p aliases S.part[0], so wait until all warps finish previous chunk's P*V before writing S.part.
        if constexpr (TR == 4) __syncthreads();
        // q.k over this wave's 64 dims for two 16-cell tiles, times the cell's K scale for this group
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const wh8 b = i8_to_h(cd.kx[nt][kk]);
                s = wmma_f16(qh[kk], b, s);
                if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
            }
            // the WMMA needs the whole wave: pin s here, so a store guard that only one half of the wave passes
            // (G <= 8: rows 8..15 are all padding) cannot pull the WMMAs into that branch
#pragma unroll
            for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s[i]));
#pragma unroll
            for (int i = 0; i < 8; ++i) if (!TR || PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i] * cd.ksc[nt];
        }
        if constexpr (TR == 5) pa_lds_barrier(); else __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        if (!TR || t < G * 8) {   // (TR: the 4th wave has only the padding rows 12..15 and skips: a whole wave, so the shuffles stay uniform)
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                // past the selection, or a masked cell (non-resident page, as in the decode kernel): no weight
                x[j] = S.valid[c] ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                if constexpr (TR == 4) S.part[0][r][sub * 4 + j] = e;
                else S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        if constexpr (TR == 5) pa_lds_barrier(); else __syncthreads();
        // p.v over this wave's 64 dims: 4 tiles of 16 dims, 2 k-steps of 16 cells
        {
            float vmax = S.vs[warp][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            wf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16 + PA_KOFF(half);   // this lane's PA_KL cells
                wh8 ah, al;
#pragma unroll
                for (int i = 0; i < PA_KL; ++i) {
                    float pval = 0.0f;
                    if (!TR || col < G) {
                        if constexpr (TR == 4) pval = S.part[0][col][cb + i];
                        else pval = S.p[col][cb + i];
                    }
                    const float pv = pval * (S.vs[warp][cb + i] * vup);
                    const _Float16 hi = (_Float16) pv;
                    ah[i] = hi;
                    al[i] = (_Float16) (pv - (float) hi);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * 16 + col;
                    wh8 b;
                    if constexpr (TR == 4) {
#pragma unroll
                        for (int i = 0; i < PA_KL; ++i) {
                            const int cell = cb + i;
                            const int ds = ((j ^ (cell & 3)) << 4) + col;
                            b[i] = (_Float16) (int) (int8_t) S.v[warp][cell][ds];
                        }
                    } else if constexpr (TR == 3) {
#if !STRATA_PA_GFX11 && defined(__GFX12__)
                        const uint32_t* vt = reinterpret_cast<const uint32_t*>(&S.v[warp][0][0]);
                        const uint2 v2 = *reinterpret_cast<const uint2*>(&vt[d * 10 + 2 * (2 * ks + half)]);
                        const uint32_t vx[2] = {v2.x, v2.y};
                        b = i8_to_h(vx);
#else
#pragma unroll
                        for (int i = 0; i < PA_KL; ++i) b[i] = (_Float16) (int) (int8_t) S.v[warp][cb + i][d];
#endif
                    } else {
#pragma unroll
                        for (int i = 0; i < PA_KL; ++i) b[i] = (_Float16) (int) (int8_t) S.v[warp][cb + i][d];
                    }
                    tmp[j] = wmma_f16(ah, b, tmp[j]);
                    if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[PA_ROW(i, half)];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
        }
        // no barrier here: `v`/`vs` are this wave's own, and `p`/`alpha`/`valid` are rewritten only after the next
        // chunk's first barrier (which every wave reaches after its p.v)
    };
    // all of a chunk's reads are issued before its compute (they were interleaved with the q.k WMMAs and the V
    // staging): 32K context, 2,048 queries, gfx1151, STRATA_PA_FAST=1: 12.49 -> 11.27 ms; the same bits
    if constexpr (RPF) {
        long long nrow = n_chunks > 0 ? row_of(0) : -1;
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(nrow, d);
            if (ci + 1 < n_chunks) nrow = row_of(ci + 1);
            chunk(d);
        }
    } else {
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(row_of(ci), d);
            chunk(d);
        }
    }
    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[PA_ROW(i, half)];
        inv[i] = l > 0.0f ? 1.0f / l : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = PA_ROW(i, half);
            if (row < G) {
                if constexpr (GATE) {
                    const int h = kvh * G + row, d = dim0 + j * 16 + col;
                    const float a = acc[j][i] * inv[i];
                    const float qg = qf[(size_t) qi * n_head * 2 * HD + (size_t) h * 2 * HD + HD + d];
                    const float gv = a * (1.0f / (1.0f + expf(-qg)));
                    if constexpr (OUT_BF16) {
                        const uint32_t bits = __float_as_uint(gv);
                        o16[(size_t) qi * ld16 + (size_t) h * HD + d] = (uint16_t) ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
                    } else {
                        o16[(size_t) qi * ld16 + (size_t) h * HD + d] = __half_as_ushort(__float2half_rn(gv));
                    }
                } else {
                    attn[(size_t) row * HD + dim0 + j * 16 + col] = acc[j][i] * inv[i];
                }
            }
        }
#else
    __builtin_trap();
#endif
}

// STRATA_R9700_Q4 (gfx1201, G == 8): 2-query-per-CTA exact Wave32 FP16 WMMA prompt attention.
// Packs two consecutive queries (qi0 -> WMMA rows 0..7, qi1 -> WMMA rows 8..15) into ONE 16x16x16 WMMA tile
// (100% WMMA row utilization vs 50% wasted padding!) and merges their sorted ascending top-2048 KV cell lists
// on-the-fly into WCH=32 union chunks with exact per-query bitmasks (um0, um1).
// 100% mathematically identical attention (exact same KV selections, exact same per-query qmax scaling, exact
// same masking and softmax) with ~1.7x-2.0x fewer K/V loads and WMMA ops across 4K..128K!
struct alignas(16) SmemWQ2 {
    float part[4][16][WCH + 1];
    float p[16][WCH + 1];
    int8_t v[4][WCH][72];
    float vs[4][WCH];
    uint8_t valid[WCH];
    float qmax[2][4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int32_t ucell[2][WCH];
    int32_t sA[WCH];
    int32_t sB[WCH];
    int32_t ubuf[96];
    uint8_t uflg[96];
    uint32_t um0[2], um1[2];
    int32_t ulen[2];
};

template <bool SPLIT, bool GATE>
__global__ void __launch_bounds__(THREADS)
prompt_attn_wmma_q2_r9700_kernel(const float* __restrict__ q, QsaAttnPools p,
                                 const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                 int n_q, int n_kv_heads, int page_size, float scale_log2,
                                 float* __restrict__ attn, int cap,
                                 const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_WMMA && !STRATA_PA_GFX11
    if constexpr (G != 8) { return; }   // Qwen4 (G == 8) only: the dispatch checks G == 8, so other geometries compile it but never launch it
    __shared__ SmemWQ2 S;
    const int qi0 = 2 * (int) blockIdx.x;
    const int qi1 = qi0 + 1;
    const bool has_q1 = qi1 < n_q;
    const int kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    const float* q0 = q + (size_t) qi0 * n_head * HD + (size_t) kvh * G * HD;
    const float* q1 = has_q1 ? (q + (size_t) qi1 * n_head * HD + (size_t) kvh * G * HD) : q0;
    const int32_t* ids0 = ids + (size_t) qi0 * cap;
    const int32_t* ids1 = has_q1 ? (ids + (size_t) qi1 * cap) : ids0;
    const int n0 = __ldg(steps + (size_t) qi0 * kStepCount + kStepWidth);
    const int n1 = has_q1 ? __ldg(steps + (size_t) qi1 * kStepCount + kStepWidth) : 0;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int dim0 = warp * 64;

    float qm0 = 0.0f, qm1 = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) {
        qm0 = fmaxf(qm0, fabsf(q0[i]));
        if (has_q1) qm1 = fmaxf(qm1, fabsf(q1[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        qm0 = fmaxf(qm0, __shfl_xor_sync(0xffffffffu, qm0, o));
        qm1 = fmaxf(qm1, __shfl_xor_sync(0xffffffffu, qm1, o));
    }
    if (lane == 0) { S.qmax[0][warp] = qm0; S.qmax[1][warp] = qm1; }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();

    qm0 = fmaxf(fmaxf(S.qmax[0][0], S.qmax[0][1]), fmaxf(S.qmax[0][2], S.qmax[0][3]));
    qm1 = fmaxf(fmaxf(S.qmax[1][0], S.qmax[1][1]), fmaxf(S.qmax[1][2], S.qmax[1][3]));
    int qe0 = 0, qe1 = 0;
    if (qm0 > 0.0f) frexpf(qm0, &qe0);
    if (qm1 > 0.0f) frexpf(qm1, &qe1);
    const float qup0 = ldexpf(1.0f, 14 - qe0), qdown0 = ldexpf(scale_log2, qe0 - 14);
    const float qup1 = ldexpf(1.0f, 14 - qe1), qdown1 = ldexpf(scale_log2, qe1 - 14);

    wh8 qh[4], ql[4];
    const bool col_q1 = col >= 8;
    const float my_qup = col_q1 ? qup1 : qup0;
    const float* my_q = col_q1 ? q1 : q0;
    const int my_h = col & 7;
    const bool my_live = !col_q1 || has_q1;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float x[PA_KL];
        if (my_live) {
            const float4* src = reinterpret_cast<const float4*>(my_q + (size_t) my_h * HD + dim0 + kk * 16 + PA_KOFF(half));
#pragma unroll
            for (int j = 0; j < PA_KL / 4; ++j) {
                const float4 a = src[j];
                x[4 * j] = a.x; x[4 * j + 1] = a.y; x[4 * j + 2] = a.z; x[4 * j + 3] = a.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < PA_KL; ++i) x[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < PA_KL; ++i) {
            const float v = x[i] * my_qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            ql[kk][i] = (_Float16) (v - (float) hi);
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Dense-causal fast path: when both queries attend to contiguous [0..n-1] (e.g. 4K / early chunks), zero ids loads!
    const bool dense_causal = (n0 > 0) && (!has_q1 || n1 > 0) &&
                              (__ldg(ids0) == 0 && __ldg(ids0 + n0 - 1) == n0 - 1) &&
                              (!has_q1 || (__ldg(ids1) == 0 && __ldg(ids1 + n1 - 1) == n1 - 1));
    int p0 = 0, p1 = 0, u_head = 0, u_tail = 0;
    const int n_max_dense = has_q1 ? max(n0, n1) : n0;

    auto merge_slot = [&](int sl) {
        if (dense_causal) {
            if (warp == 0) {
                const int ulen = p0 < n_max_dense ? min(WCH, n_max_dense - p0) : 0;
                if (lane < ulen) S.ucell[sl][lane] = p0 + lane;
                if (lane == 0) {
                    S.ulen[sl] = ulen;
                    const int r0 = n0 - p0;
                    const int r1 = has_q1 ? (n1 - p0) : 0;
                    S.um0[sl] = r0 >= WCH ? 0xffffffffu : (r0 > 0 ? ((1u << r0) - 1u) : 0u);
                    S.um1[sl] = r1 >= WCH ? 0xffffffffu : (r1 > 0 ? ((1u << r1) - 1u) : 0u);
                }
            }
            p0 += WCH;
        } else {
            if (warp == 0) {
                if (u_tail - u_head < WCH && (p0 < n0 || p1 < n1)) {
                    const int rem = u_tail - u_head;
                    if (rem > 0) {
                        const int32_t vc = lane < rem ? S.ubuf[u_head + lane] : 0;
                        const uint8_t vf = lane < rem ? S.uflg[u_head + lane] : 0;
                        __syncwarp();
                        if (lane < rem) { S.ubuf[lane] = vc; S.uflg[lane] = vf; }
                    }
                    u_head = 0;
                    u_tail = rem;
                    const int32_t a = (p0 + lane < n0) ? __ldg(ids0 + p0 + lane) : 0x7fffffff;
                    const int32_t b = (has_q1 && p1 + lane < n1) ? __ldg(ids1 + p1 + lane) : 0x7fffffff;
                    S.sA[lane] = a;
                    S.sB[lane] = b;
                    __syncwarp();
                    const int32_t cut = min(S.sA[WCH - 1], S.sB[WCH - 1]);
                    const bool a_in = (a < 0x7fffffff) && (a <= cut);
                    const bool b_in = (b < 0x7fffffff) && (b <= cut);
                    const int na = __popc(__ballot_sync(0xffffffffu, a_in));
                    const int nb = __popc(__ballot_sync(0xffffffffu, b_in));
                    int lo_b = 0;
                    if (S.sB[lo_b + 16] <= a) lo_b += 16;
                    if (S.sB[lo_b + 8]  <= a) lo_b += 8;
                    if (S.sB[lo_b + 4]  <= a) lo_b += 4;
                    if (S.sB[lo_b + 2]  <= a) lo_b += 2;
                    if (S.sB[lo_b + 1]  <= a) lo_b += 1;
                    const bool a_in_b = a_in && (S.sB[lo_b] == a);
                    int lo_a = 0;
                    if (S.sA[lo_a + 16] <= b) lo_a += 16;
                    if (S.sA[lo_a + 8]  <= b) lo_a += 8;
                    if (S.sA[lo_a + 4]  <= b) lo_a += 4;
                    if (S.sA[lo_a + 2]  <= b) lo_a += 2;
                    if (S.sA[lo_a + 1]  <= b) lo_a += 1;
                    const bool b_only = b_in && (S.sA[lo_a] != b);
                    const uint32_t bo_mask = __ballot_sync(0xffffffffu, b_only);
                    const int nb_only = __popc(bo_mask);
                    const int bo_rank = __popc(bo_mask & ((1u << lane) - 1u));
                    if (a_in) {
                        S.ubuf[u_tail + lane] = a;
                        S.uflg[u_tail + lane] = (uint8_t) (a_in_b ? 3 : 1);
                    }
                    if (b_only) {
                        S.ubuf[u_tail + na + bo_rank] = b;
                        S.uflg[u_tail + na + bo_rank] = 2;
                    }
                    u_tail += na + nb_only;
                    p0 += na;
                    p1 += nb;
                    __syncwarp();
                }
                const int ulen = min(WCH, u_tail - u_head);
                const uint8_t f = lane < ulen ? S.uflg[u_head + lane] : 0;
                if (lane < ulen) S.ucell[sl][lane] = S.ubuf[u_head + lane];
                const uint32_t m0 = __ballot_sync(0xffffffffu, (f & 1) != 0);
                const uint32_t m1 = __ballot_sync(0xffffffffu, (f & 2) != 0);
                if (lane == 0) {
                    S.ulen[sl] = ulen;
                    S.um0[sl] = m0;
                    S.um1[sl] = m1;
                }
                u_head += ulen;
            }
        }
    };

    struct Q2Chunk {
        long long row;
        uint4 v[4];
        float vsc, ksc[2];
        uint32_t kx[2][4][PA_KL / 4];
    };
    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;
    auto fetch_slot = [&](int sl, int ulen, Q2Chunk& d) {
        long long row = -1;
        if (lane < ulen) {
            const int cell = S.ucell[sl][lane];
            const int pg_idx = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
            const int pg_off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + pg_off;
        }
        d.row = row;
        d.v[0] = d.v[1] = d.v[2] = d.v[3] = make_uint4(0, 0, 0, 0);
        d.vsc = 0.0f;
        if (row >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(p.v_q + row * HD + dim0);
            d.v[0] = __ldg(src); d.v[1] = __ldg(src + 1); d.v[2] = __ldg(src + 2); d.v[3] = __ldg(src + 3);
            d.vsc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / KV_Q8_GROUP) + warp)));
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            d.ksc[nt] = 0.0f;
            if (rr >= 0) d.ksc[nt] = __half2float(__ushort_as_half(__ldg(p.k_scale + rr * (HD / KV_Q8_GROUP) + warp)));
            const uint4* kbase = rr >= 0 ? reinterpret_cast<const uint4*>(p.k_q + rr * HD + dim0 + half * 16) : nullptr;
            const uint4 v0 = kbase ? __ldg(kbase + 0) : make_uint4(0, 0, 0, 0);
            const uint4 v1 = kbase ? __ldg(kbase + 2) : make_uint4(0, 0, 0, 0);
            const uint32_t s0x = __shfl_xor(half == 0 ? v0.z : v0.x, 16);
            const uint32_t s0y = __shfl_xor(half == 0 ? v0.w : v0.y, 16);
            const uint32_t s1x = __shfl_xor(half == 0 ? v1.z : v1.x, 16);
            const uint32_t s1y = __shfl_xor(half == 0 ? v1.w : v1.y, 16);
            d.kx[nt][0][0] = half == 0 ? v0.x : s0x; d.kx[nt][0][1] = half == 0 ? v0.y : s0y;
            d.kx[nt][1][0] = half == 0 ? s0x : v0.z; d.kx[nt][1][1] = half == 0 ? s0y : v0.w;
            d.kx[nt][2][0] = half == 0 ? v1.x : s1x; d.kx[nt][2][1] = half == 0 ? v1.y : s1y;
            d.kx[nt][3][0] = half == 0 ? s1x : v1.z; d.kx[nt][3][1] = half == 0 ? s1y : v1.w;
        }
    };

    int slot = 0;
    merge_slot(0);
    pa_lds_barrier();
    int cur_ulen = S.ulen[0];

    while (cur_ulen > 0) {
        {
            Q2Chunk cur;
            fetch_slot(slot, cur_ulen, cur);
            {
                uint2* dst = reinterpret_cast<uint2*>(&S.v[warp][lane][0]);
                dst[0] = make_uint2(cur.v[0].x, cur.v[0].y); dst[1] = make_uint2(cur.v[0].z, cur.v[0].w);
                dst[2] = make_uint2(cur.v[1].x, cur.v[1].y); dst[3] = make_uint2(cur.v[1].z, cur.v[1].w);
                dst[4] = make_uint2(cur.v[2].x, cur.v[2].y); dst[5] = make_uint2(cur.v[2].z, cur.v[2].w);
                dst[6] = make_uint2(cur.v[3].x, cur.v[3].y); dst[7] = make_uint2(cur.v[3].z, cur.v[3].w);
                S.vs[warp][lane] = cur.vsc;
                if (warp == 0) S.valid[lane] = cur.row >= 0;
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const wh8 b = i8_to_h(cur.kx[nt][kk]);
                    s = wmma_f16(qh[kk], b, s);
                    if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i] * cur.ksc[nt];
            }
        }
        const int next = slot ^ 1;
        merge_slot(next);
        pa_lds_barrier();
        const int next_ulen = S.ulen[next];

        // Online softmax across ALL 16 rows (rows 0..7 = qi0, rows 8..15 = qi1), 8 threads/row
        {
            const int r = t >> 3, sub = t & 7;
            const bool is_q1 = r >= 8;
            const uint32_t um = is_q1 ? S.um1[slot] : S.um0[slot];
            const float qdn = is_q1 ? qdown1 : qdown0;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                const bool ok = S.valid[c] && (((um >> c) & 1u) != 0u);
                x[j] = ok ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdn
                          : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        pa_lds_barrier();

        {
            float vmax = S.vs[warp][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            wf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16 + PA_KOFF(half);
                wh8 ah, al;
#pragma unroll
                for (int i = 0; i < PA_KL; ++i) {
                    const float pv = S.p[col][cb + i] * (S.vs[warp][cb + i] * vup);
                    const _Float16 hi = (_Float16) pv;
                    ah[i] = hi;
                    al[i] = (_Float16) (pv - (float) hi);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * 16 + col;
                    wh8 b;
#pragma unroll
                    for (int i = 0; i < PA_KL; ++i) b[i] = (_Float16) (int) (int8_t) S.v[warp][cb + i][d];
                    tmp[j] = wmma_f16(ah, b, tmp[j]);
                    if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[PA_ROW(i, half)];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
        }
        slot = next;
        cur_ulen = next_ulen;
    }

    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[PA_ROW(i, half)];
        inv[i] = l > 0.0f ? 1.0f / l : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = PA_ROW(i, half);
            if (row >= 8 && !has_q1) continue;
            const int qi = row < 8 ? qi0 : qi1;
            const int hl = row & 7;
            if constexpr (GATE) {
                const int h = kvh * G + hl, d = dim0 + j * 16 + col;
                const float a = acc[j][i] * inv[i];
                o16[(size_t) qi * ld16 + (size_t) h * HD + d] =
                    __half_as_ushort(__float2half_rn(a * (1.0f / (1.0f + expf(-qf[(size_t) qi * n_head * 2 * HD + (size_t) h * 2 * HD + HD + d])))));
            } else {
                attn[(size_t) qi * n_head * HD + (size_t) (kvh * G + hl) * HD + dim0 + j * 16 + col] = acc[j][i] * inv[i];
            }
        }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_q; (void) n_kv_heads; (void) page_size;
    (void) scale_log2; (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
    __builtin_trap();
#endif
}


// ---- R9700 Phase 22: gfx1201 INT8/UINT8 WMMA (382 TOPS = 2x FP16 WMMA) QSA Prompt Attention ----
// Q*K: int8 per-head Q (1-slice or 2-slice via Q_SPLIT) x int8 K (ZERO i8_to_h unpacks, exact int32 accum).
// P*V: uint8 per-head P [0..255] x transposed int8 V in LDS (9-stride 0-bank-conflict ds_load_b64, 4x fewer LDS loads,
//      ZERO ds_load_i8, ZERO i8_to_h unpacks, 2x WMMA throughput, 15,040 B LDS -> 4 CTAs/CU!).
// Optional OUT_BF16 epilogue writes BF16 directly into m.attn_h so attn_output.weight runs BF16 145 TFLOPS hipBLASLt.
typedef int pa_i2 __attribute__((ext_vector_type(2)));
typedef int pa_i8 __attribute__((ext_vector_type(8)));

template <bool A_SIGNED, bool B_SIGNED>
__device__ __forceinline__ pa_i8 wmma_iu8(pa_i2 a, pa_i2 b, pa_i8 c) {
#if STRATA_PA_WMMA && !STRATA_PA_GFX11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(A_SIGNED, a, B_SIGNED, b, c, false);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

struct alignas(16) SmemWI8 {
    float part[4][G][WCH];        // 4,096 B
    float p[G][WCH];              // 1,024 B
    float vs[4][WCH];             //   512 B
    uint32_t vt[4][64][9];        // 9,216 B (64 dims x 8 cell-quads, stride 9 = 0 LDS bank conflicts!)
    uint8_t valid[WCH];           //    32 B
    float qinv[G];                //    32 B
    float qsc[G];                 //    32 B
    float qdown[G];               //    32 B
    float alpha[G];               //    32 B
    float lsum[G];                //    32 B
    float mrow[G];                //    32 B
};                                // Total: 15,072 B <= 16,384 B -> 4 CTAs/CU!

template <bool GATE, bool OUT_BF16, bool Q_SPLIT>
__global__ void __launch_bounds__(THREADS, 4)
prompt_attn_wmma_iu8_r9700_kernel(const float* __restrict__ q, QsaAttnPools p,
                                  const int32_t* __restrict__ ids_in, const int32_t* __restrict__ steps,
                                  int n_kv_heads, int page_size, float scale_log2,
                                  float* __restrict__ attn, int cap,
                                  const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_WMMA && !STRATA_PA_GFX11
    if constexpr (G != 8) { return; }   // Qwen4 (G == 8) only: the dispatch checks G == 8, so other geometries compile it but never launch it
    __shared__ SmemWI8 S;
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    const float* qh0 = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    const int32_t* ids = ids_in + (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int dim0 = warp * 64;
    const int grp = lane >> 2, sub4 = lane & 3;
    const int d_off = ((sub4 & 1) << 1) | (sub4 >> 1);

    // Per-head Q max across all 256 dims (16 threads/head within a half-warp -> zero cross-warp sync!)
    {
        const int hl = t >> 4, hsub = t & 15;
        const float4* q4 = reinterpret_cast<const float4*>(qh0 + (size_t) hl * HD + hsub * 16);
        float qm = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 a = q4[j];
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        if (hsub == 0) {
            const float inv = qm > 0.0f ? 127.0f / qm : 0.0f;
            const float sc = qm * (1.0f / 127.0f);
            S.qinv[hl] = inv;
            S.qsc[hl] = sc;
            S.qdown[hl] = sc * scale_log2;
        }
    }
    if (t < G) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    pa_lds_barrier();

    pa_i2 qh_i8[4];
    pa_i2 ql_i8[Q_SPLIT ? 4 : 1];
    {
        const float my_qinv = col < G ? S.qinv[col] : 0.0f;
        const float my_qsc = col < G ? S.qsc[col] : 0.0f;
        const float my_qinv_lo = my_qinv * 127.0f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            if (col < G) {
                const float4* src = reinterpret_cast<const float4*>(qh0 + (size_t) col * HD + dim0 + kk * 16 + half * 8);
                const float4 a0 = src[0], a1 = src[1];
                const float x[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                uint32_t w0 = 0, w1 = 0, l0 = 0, l1 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int q0 = __float2int_rn(x[i]     * my_qinv);
                    const int q1 = __float2int_rn(x[i + 4] * my_qinv);
                    w0 |= ((uint32_t) (uint8_t) (int8_t) q0) << (8 * i);
                    w1 |= ((uint32_t) (uint8_t) (int8_t) q1) << (8 * i);
                    if constexpr (Q_SPLIT) {
                        const int r0 = max(-127, min(127, __float2int_rn(fmaf(-(float) q0, my_qsc, x[i])     * my_qinv_lo)));
                        const int r1 = max(-127, min(127, __float2int_rn(fmaf(-(float) q1, my_qsc, x[i + 4]) * my_qinv_lo)));
                        l0 |= ((uint32_t) (uint8_t) (int8_t) r0) << (8 * i);
                        l1 |= ((uint32_t) (uint8_t) (int8_t) r1) << (8 * i);
                    }
                }
                qh_i8[kk] = pa_i2{(int) w0, (int) w1};
                if constexpr (Q_SPLIT) ql_i8[kk] = pa_i2{(int) l0, (int) l1};
            } else {
                qh_i8[kk] = pa_i2{0, 0};
                if constexpr (Q_SPLIT) ql_i8[kk] = pa_i2{0, 0};
            }
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + WCH - 1) / WCH;
    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * WCH;
        long long row = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const int pg_idx = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
            const int pg_off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + pg_off;
        }

        // Fetch V (4 x uint4 = 64 bytes/cell) + vsc
        uint4 vv[4];
        vv[0] = vv[1] = vv[2] = vv[3] = make_uint4(0, 0, 0, 0);
        float vsc = 0.0f;
        if (row >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(p.v_q + row * HD + dim0);
            vv[0] = __ldg(src); vv[1] = __ldg(src + 1); vv[2] = __ldg(src + 2); vv[3] = __ldg(src + 3);
            vsc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / KV_Q8_GROUP) + warp)));
        }
        S.vs[warp][lane] = vsc;
        if (warp == 0) S.valid[lane] = row >= 0;

        // Fetch K (2 x uint4 + 1-cycle __shfl_xor(..., 16)) & compute Q*K directly in INT8 WMMA (0 unpacks!)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            float ksc = 0.0f;
            if (rr >= 0) ksc = __half2float(__ushort_as_half(__ldg(p.k_scale + rr * (HD / KV_Q8_GROUP) + warp)));
            const uint4* kbase = rr >= 0 ? reinterpret_cast<const uint4*>(p.k_q + rr * HD + dim0 + half * 16) : nullptr;
            const uint4 v0 = kbase ? __ldg(kbase + 0) : make_uint4(0, 0, 0, 0);
            const uint4 v1 = kbase ? __ldg(kbase + 2) : make_uint4(0, 0, 0, 0);
            const uint32_t s0x = __shfl_xor(half == 0 ? v0.z : v0.x, 16);
            const uint32_t s0y = __shfl_xor(half == 0 ? v0.w : v0.y, 16);
            const uint32_t s1x = __shfl_xor(half == 0 ? v1.z : v1.x, 16);
            const uint32_t s1y = __shfl_xor(half == 0 ? v1.w : v1.y, 16);
            const pa_i2 kb0 = pa_i2{(int) (half == 0 ? v0.x : s0x), (int) (half == 0 ? v0.y : s0y)};
            const pa_i2 kb1 = pa_i2{(int) (half == 0 ? s0x : v0.z), (int) (half == 0 ? s0y : v0.w)};
            const pa_i2 kb2 = pa_i2{(int) (half == 0 ? v1.x : s1x), (int) (half == 0 ? v1.y : s1y)};
            const pa_i2 kb3 = pa_i2{(int) (half == 0 ? s1x : v1.z), (int) (half == 0 ? s1y : v1.w)};

            pa_i8 s_hi = pa_i8{0, 0, 0, 0, 0, 0, 0, 0};
            s_hi = wmma_iu8<true, true>(qh_i8[0], kb0, s_hi);
            s_hi = wmma_iu8<true, true>(qh_i8[1], kb1, s_hi);
            s_hi = wmma_iu8<true, true>(qh_i8[2], kb2, s_hi);
            s_hi = wmma_iu8<true, true>(qh_i8[3], kb3, s_hi);
#pragma unroll
            for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s_hi[i]));
            if constexpr (Q_SPLIT) {
                pa_i8 s_lo = pa_i8{0, 0, 0, 0, 0, 0, 0, 0};
                s_lo = wmma_iu8<true, true>(ql_i8[0], kb0, s_lo);
                s_lo = wmma_iu8<true, true>(ql_i8[1], kb1, s_lo);
                s_lo = wmma_iu8<true, true>(ql_i8[2], kb2, s_lo);
                s_lo = wmma_iu8<true, true>(ql_i8[3], kb3, s_lo);
#pragma unroll
                for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s_lo[i]));
                if (half == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        S.part[warp][i][nt * 16 + col] = fmaf((float) s_lo[i], (1.0f / 127.0f), (float) s_hi[i]) * ksc;
                }
            } else {
                if (half == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) S.part[warp][i][nt * 16 + col] = (float) s_hi[i] * ksc;
                }
            }
        }

        // 4x4 in-register byte transpose of V into S.vt[warp][64][9] (0 bank conflicts on P*V ds_load_b64!)
        {
            const uint32_t vu[16] = {
                vv[0].x, vv[0].y, vv[0].z, vv[0].w,
                vv[1].x, vv[1].y, vv[1].z, vv[1].w,
                vv[2].x, vv[2].y, vv[2].z, vv[2].w,
                vv[3].x, vv[3].y, vv[3].z, vv[3].w
            };
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const uint32_t a = vu[m];
                const uint32_t b = __shfl_xor(a, 1);
                const uint32_t t0 = (sub4 & 1) == 0 ? __builtin_amdgcn_perm(b, a, 0x05010400u)
                                                    : __builtin_amdgcn_perm(a, b, 0x07030602u);
                const uint32_t c = __shfl_xor(t0, 2);
                const uint32_t out = (sub4 & 2) == 0 ? __builtin_amdgcn_perm(c, t0, 0x05040100u)
                                                     : __builtin_amdgcn_perm(t0, c, 0x07060302u);
                S.vt[warp][4 * m + d_off][grp] = out;
            }
        }

        pa_lds_barrier();

        // Online softmax over 4 warps' partial sums (rows 0..7, 8 threads/row -> warps 0..1 active)
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            const float qdn = S.qdown[r];
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c] ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdn
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        pa_lds_barrier();

        // P*V in UINT8 x INT8 WMMA (382 TOPS = 2x FP16 WMMA, 8 x ds_load_b64, 0 unpacks!)
        {
            float pv0[8], pv1[8];
            float pvm = 0.0f;
            if (col < G) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int c0 = half * 8 + i;
                    const int c1 = 16 + half * 8 + i;
                    pv0[i] = S.p[col][c0] * S.vs[warp][c0];
                    pv1[i] = S.p[col][c1] * S.vs[warp][c1];
                    pvm = fmaxf(pvm, fmaxf(pv0[i], pv1[i]));
                }
            }
            pvm = fmaxf(pvm, __shfl_xor(pvm, 16));
            const float inv_pv = pvm > 0.0f ? 255.0f / pvm : 0.0f;
            const float pv_down = pvm * (1.0f / 255.0f);
            pa_i2 p_u8[2];
            if (col < G) {
                uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w0 |= ((uint32_t) __float2int_rn(pv0[i]     * inv_pv) & 0xffu) << (8 * i);
                    w1 |= ((uint32_t) __float2int_rn(pv0[i + 4] * inv_pv) & 0xffu) << (8 * i);
                    w2 |= ((uint32_t) __float2int_rn(pv1[i]     * inv_pv) & 0xffu) << (8 * i);
                    w3 |= ((uint32_t) __float2int_rn(pv1[i + 4] * inv_pv) & 0xffu) << (8 * i);
                }
                p_u8[0] = pa_i2{(int) w0, (int) w1};
                p_u8[1] = pa_i2{(int) w2, (int) w3};
            } else {
                p_u8[0] = pa_i2{0, 0};
                p_u8[1] = pa_i2{0, 0};
            }
            pa_i8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = pa_i8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t* vp = &S.vt[warp][j * 16 + col][ks * 4 + half * 2];
                    const pa_i2 b_i8 = pa_i2{(int) vp[0], (int) vp[1]};
                    tmp[j] = wmma_iu8<false, true>(p_u8[ks], b_i8, tmp[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(tmp[j][i]));
            float pvd[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) pvd[i] = __shfl(pv_down, i);
            if (half == 0) {
                float a[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) a[i] = S.alpha[i];
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], (float) tmp[j][i] * pvd[i]);
            }
        }
    }

    if (half == 0) {
        float inv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float l = S.lsum[i];
            inv[i] = l > 0.0f ? 1.0f / l : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = kvh * G + i, d = dim0 + j * 16 + col;
                const float a = acc[j][i] * inv[i];
                if constexpr (GATE) {
                    const float gv = a * (1.0f / (1.0f + expf(-qf[(size_t) qi * n_head * 2 * HD + (size_t) h * 2 * HD + HD + d])));
                    if constexpr (OUT_BF16) {
                        const uint32_t bits = __float_as_uint(gv);
                        o16[(size_t) qi * ld16 + (size_t) h * HD + d] = (uint16_t) ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
                    } else {
                        o16[(size_t) qi * ld16 + (size_t) h * HD + d] = __half_as_ushort(__float2half_rn(gv));
                    }
                } else {
                    attn[(size_t) qi * n_head * HD + (size_t) h * HD + d] = a;
                }
            }
    }
#else
    (void) q; (void) p; (void) ids_in; (void) steps; (void) n_kv_heads; (void) page_size;
    (void) scale_log2; (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
    __builtin_trap();
#endif
}

template <bool SPLIT, bool GATE = false, bool RPF = false, int TR = 0, bool OUT_BF16 = false>
__global__ void __launch_bounds__(THREADS) prompt_attn_wmma_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps, int n_kv_heads,
                                                                   int page_size, float scale_log2,
                                                                   float* __restrict__ attn, int cap,
                                                                   const float* __restrict__ qf = nullptr,
                                                                   uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    prompt_attn_wmma_body<SPLIT, GATE, RPF, TR, OUT_BF16>(q, p, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16);
}

// gfx12 (RDNA4): on by default on Linux (148-amd; STRATA_HIP_WMMA=0 turns it off; Windows: opt-in with =1 until tested there).  gfx11 (RDNA3 / RDNA3.5): only on request
// (STRATA_HIP_WMMA=1).  STRATA_HIP_WMMA=auto (151-amd) takes the matrix-core kernel on a gfx12 card for a batch of
// STRATA_HIP_WMMA_MIN_Q (64) or more queries and keeps the FP32 kernel for smaller calls.  The output differs from the
// old kernel's in its last bits (FP32-level accuracy, another summation order): teacher-forced KL against the old kernel
// 0.0003 (28 prompts) / 0.0014 (8 long documents) on an R9700.  A launch that fails switches the path off for the rest of
// the process (the caller then runs the FP32 kernel) instead of ending it.
int hip_wmma_mode_env() {   // -1 unset (the arch default), 0 off, 1 forced, 2 auto
    static const int mode = [] {
        const char* e = std::getenv("STRATA_HIP_WMMA");
        if (e == nullptr || e[0] == '\0') return -1;
        if (e[0] == '1') return 1;
        if (!std::strcmp(e, "auto")) return 2;
        return 0;
    }();
    return mode;
}
std::atomic<bool> g_wmma_failed{false};
// STRATA_HALO_Q4=1 (the Strix Halo switch, OFF by default; STRATA_HALO_Q4_EXACT=1 its exact form): 0 off, 1 exact, 2 fast
// for device `dev`.  Only a real Strix Halo answers non-zero: gcnArchName gfx1151, 40 compute units and
// hipDeviceAttributeIntegrated == 1.  The same rule as q4lite/q4_halo.hpp, kept local so the shared kernels need no
// q4lite header.  The fast form takes the gfx11 matrix-core prompt attention below (another summation order than the
// FP32 kernel: FP32-level, not bitwise); the exact form keeps the FP32 kernel.  A STRATA_HIP_WMMA the user set wins.
int pa_halo_mode(int dev) {
    static const int env = [] {
        const char* e = std::getenv("STRATA_HALO_Q4");
        if (e != nullptr && e[0] != '\0' && !strata::core::halo_env_truthy(e)) return 0;
        const char* x = std::getenv("STRATA_HALO_Q4_EXACT");
        return strata::core::halo_env_truthy(x) ? 1 : 2;
    }();
    if (env == 0 || dev < 0 || dev >= 64) return 0;
    static int ok[64] = {};   // per device: 0 unknown, 1 Strix Halo, 2 not
    if (ok[dev] == 0) {
        hipDeviceProp_t p{};
        int integ = 0;
        const bool got = hipGetDeviceProperties(&p, dev) == hipSuccess && hipDeviceGetAttribute(&integ, hipDeviceAttributeIntegrated, dev) == hipSuccess;
        (void) hipGetLastError();
        ok[dev] = got && strata::kernels::gfx_arch_is_gfx1151(p.gcnArchName) && (p.multiProcessorCount == 20 || p.multiProcessorCount == 40) && integ == 1 ? 1 : 2;
#if defined(STRATA_HIP_GFX1150)
        if (got && integ == 1 && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1150")) ok[dev] = 1;   // Strix Point (890M / 880M)
#endif
        if (ok[dev] == 1 && env == 2)
            std::fprintf(stderr, "strata: STRATA_HALO_Q4: the prompt attention on matrix cores (int8 K/V) on the Strix Halo (%s, fast form)\n", p.gcnArchName);
    }
    return ok[dev] == 1 ? env : 0;
}
// the device's class: 1 gfx11 matrix-core part, 2 gfx12 (RDNA4), 3 anything else
int hip_wmma_arch(int dev) {
    static int arch[64] = {};
    if (dev < 0 || dev >= 64) return 3;
    if (arch[dev] == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return 3; }
        arch[dev] = std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 ? 2
                    : strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) ? 1 : 3;
        const int mode = hip_wmma_mode_env();
        const bool arch_fast = strata::core::q4_arch_fast();
        static bool told = false;
        if (!told && (mode >= 1 || arch[dev] == 2 || (arch_fast && arch[dev] == 1))) {
            told = true;
            const bool on = (arch[dev] == 2 && (mode >= 1 || STRATA_PA_GFX12_DEFAULT || (mode < 0 && arch_fast))) ||
                            (arch[dev] == 1 && (mode >= 1 || (mode < 0 && arch_fast)));
            if (mode >= 1 || on)
                std::fprintf(stderr, "strata: %sthe prompt attention on matrix cores %s (%s)%s\n", mode >= 1 ? "STRATA_HIP_WMMA: " : "",
                             !on ? "unavailable" : ((mode == 2 || (mode < 0 && arch_fast && !(arch[dev] == 2 && STRATA_PA_GFX12_DEFAULT))) ? "chosen per call" : "on"),
                             prop.gcnArchName,
                             mode >= 1 ? "" : " by default; STRATA_HIP_WMMA=0 turns it off");
            else
                std::fprintf(stderr, "strata: the prompt attention on matrix cores is off by default on Windows (opt-in until tested on Windows); "
                                     "STRATA_HIP_WMMA=1 turns it on (%s)\n", prop.gcnArchName);
        }
    }
    return arch[dev];
}
// auto: where the matrix-core kernel beats the FP32 one (gfx12 RDNA4; also gfx11 RDNA3 / gfx1151 Strix Halo under STRATA_HIP_WMMA=auto or STRATA_Q4_ARCH=1 fast).
bool hip_wmma_auto_pick(int arch, int64_t n_q, int64_t cap) {
    if (arch != 1 && arch != 2) return false;
    if (arch == 1 && hip_wmma_mode_env() != 2 && !strata::core::q4_arch_fast()) return false;
    static const int64_t min_q = [] { const char* e = std::getenv("STRATA_HIP_WMMA_MIN_Q"); return e ? (int64_t) std::atoll(e) : (int64_t) 64; }();
    static const int64_t min_cap = [] { const char* e = std::getenv("STRATA_HIP_WMMA_MIN_CAP"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return n_q >= min_q && cap >= min_cap;
}
bool hip_wmma_usable(int64_t n_q, int64_t cap) {
    const int mode = hip_wmma_mode_env();
    if (mode == 0 || g_wmma_failed.load(std::memory_order_relaxed)) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    const int arch = hip_wmma_arch(dev);
    if (arch == 3) return false;
    if (mode == 1) return true;
    if (mode == 2) return hip_wmma_auto_pick(arch, n_q, cap);
    if (arch == 1 && pa_halo_mode(dev) == 2) return true;   // STRATA_HALO_Q4 fast form, Strix Halo only (switch off: false, the old rule below)
    if (arch == 2 && STRATA_PA_GFX12_DEFAULT) return true;   // unset: the gfx12 default (Linux; Windows is opt-in until tested there)
    if (strata::core::q4_arch_fast()) return hip_wmma_auto_pick(arch, n_q, cap);   // STRATA_Q4_ARCH=1 fast: auto-pick on gfx11 / gfx1151 and Windows gfx12
    return false;
}

// STRATA_PA_TRIM (0 off, 1 padding rows out of LDS, 2 also 72-byte V rows; default PA_TRIM_DEFAULT) and STRATA_PA_RPF (0/1; default on):
// the kernel's LDS and load-order variants.  The same arithmetic in the same order: the output bits are the same (the
// checksum of hip_prompt_attn_wmma is equal across them), only the blocks resident a WGP and the load timing change.
constexpr int PA_TRIM_DEFAULT = 2;
template <bool SPLIT, bool GATE>
void pa_launch(dim3 grid, cudaStream_t st, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
               int n_kv_heads, int page_size, float scale_log2, float* attn, int cap, const float* qf, uint16_t* o16, int64_t ld16) {
    static const int trim = [] { const char* e = std::getenv("STRATA_PA_TRIM"); return e != nullptr && e[0] != '\0' ? std::atoi(e) : PA_TRIM_DEFAULT; }();
    static const bool rpf = [] { const char* e = std::getenv("STRATA_PA_RPF"); return !(e != nullptr && e[0] == '0'); }();
#define STRATA_PA_L(R, T) prompt_attn_wmma_kernel<SPLIT, GATE, R, T><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16)
    static const bool r97_pipe_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_PIPE", true);
    static const bool r97_5cta_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_5CTA", false);
    static const bool r97_vtr_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_VTR", false);
    bool use_tr5 = false, use_tr4 = false, use_tr3 = false;
    if (trim >= 2 && (r97_pipe_sub || r97_5cta_sub || r97_vtr_sub)) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess && strata::core::r9700_pf_active(dev)) {
            use_tr5 = r97_pipe_sub;
            use_tr4 = !use_tr5 && r97_5cta_sub;
            use_tr3 = !use_tr5 && !use_tr4 && r97_vtr_sub;
        } else (void) hipGetLastError();
    }
    if (use_tr5) { if (rpf) STRATA_PA_L(true, 5); else STRATA_PA_L(false, 5); }
    else if (use_tr4) { if (rpf) STRATA_PA_L(true, 4); else STRATA_PA_L(false, 4); }
    else if (use_tr3) { if (rpf) STRATA_PA_L(true, 3); else STRATA_PA_L(false, 3); }
    else if (trim >= 2) { if (rpf) STRATA_PA_L(true, 2); else STRATA_PA_L(false, 2); }
    else if (trim == 1) { if (rpf) STRATA_PA_L(true, 1); else STRATA_PA_L(false, 1); }
    else { if (rpf) STRATA_PA_L(true, 0); else STRATA_PA_L(false, 0); }
#undef STRATA_PA_L
}

bool launch_wmma(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* gate_qf = nullptr,
                 uint16_t* gate_o16 = nullptr, int64_t gate_ld = 0, bool* out_bf16 = nullptr) {
    {   // STRATA_QSA_STAT=1 (diagnostic): how much consecutive queries' selections overlap (the row-union attention's sharing factor)
        static const bool stat_on = std::getenv("STRATA_QSA_STAT") != nullptr;
        static int stat_calls = 0;
        if (stat_on && n_q >= 2048 && stat_calls < 4) {
            ++stat_calls;
            cudaStreamSynchronize(st);
            std::vector<int32_t> h((size_t) (n_q * cap)), hs((size_t) (n_q * kStepCount));
            cudaMemcpy(h.data(), ids, h.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hs.data(), steps, hs.size() * 4, cudaMemcpyDeviceToHost);
            for (int R : {4, 8, 16, 32}) {
                double mean_n = 0, mean_u = 0; int64_t groups = 0;
                for (int64_t g0 = n_q / 2; g0 + R <= n_q; g0 += 4 * R) {   // the second half of the chunk (longer contexts)
                    std::vector<int32_t> all;
                    int64_t sum_n = 0;
                    for (int r = 0; r < R; ++r) {
                        const int n = hs[(size_t) (g0 + r) * kStepCount + kStepWidth];
                        sum_n += n;
                        all.insert(all.end(), h.begin() + (size_t) (g0 + r) * cap, h.begin() + (size_t) (g0 + r) * cap + n);
                    }
                    std::sort(all.begin(), all.end());
                    const int64_t u = std::unique(all.begin(), all.end()) - all.begin();
                    mean_n += (double) sum_n / R; mean_u += (double) u; ++groups;
                }
                if (groups) std::fprintf(stderr, "strata qsa stat: call %d n_q %lld cap %lld rows/group %d: mean selection %.0f, mean union %.0f (x%.2f; K/V reads per row %.2fx lower)\n",
                                         stat_calls, (long long) n_q, (long long) cap, R, mean_n / groups, mean_u / groups, mean_u / mean_n, R * mean_n / mean_u);
            }
        }
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    // STRATA_PA_FAST unset on a Strix Halo with STRATA_HALO_Q4 in its fast form: the single-FP16 q / p kernel (SPLIT = false), as
    // the GGUF engine's gfx1151 prompt set runs it; STRATA_HALO_Q4_PA_FAST=0 keeps the hi + lo split.  A STRATA_PA_FAST the user
    // set wins; with the Halo switch off nothing changes.
    static const int pa_fast_env = [] { const char* e = std::getenv("STRATA_PA_FAST"); return e == nullptr || e[0] == '\0' ? -1 : (e[0] == '1' ? 1 : 0); }();
    static const bool halo_pa_fast_sub = [] { const char* e = std::getenv("STRATA_HALO_Q4_PA_FAST"); return !(e != nullptr && e[0] == '0'); }();
    bool halo_fast = false;
    if (pa_fast_env < 0 && halo_pa_fast_sub) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) halo_fast = pa_halo_mode(dev) == 2;
        else (void) hipGetLastError();
    }
    static const bool r9700_pa_fast_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_FAST", true);
    bool r9700_fast = false;
    if (pa_fast_env < 0 && r9700_pa_fast_sub) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) r9700_fast = strata::core::r9700_pf_fast(dev);
        else (void) hipGetLastError();
    }
    static const bool r9700_pa_q2_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_Q2", false);
    bool r9700_q2 = false;
    if (r9700_pa_q2_sub && G == 8 && n_q >= 2) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) r9700_q2 = strata::core::r9700_pf_fast(dev);
        else (void) hipGetLastError();
    }
    static const bool r9700_pa_iu8_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_IU8", false);
    static const bool r9700_pa_iu8_qsplit = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_IU8_QSPLIT", false);
    static const bool r9700_pa_bf16_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
    static const int64_t min_t_iu8 = [] { const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    const bool fast_top = pa_fast_env == 1 || halo_fast || r9700_fast;
    bool r9700_iu8 = false;
    if (r9700_pa_iu8_sub && !r9700_q2 && fast_top && n_q >= min_t_iu8 && G == 8) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) r9700_iu8 = strata::core::r9700_pf_fast(dev) && hip_wmma_arch(dev) == 2;
        else (void) hipGetLastError();
    }
    bool r9700_tr5_bf16 = false;
    if (!r9700_iu8 && !r9700_q2 && fast_top && n_q >= min_t_iu8 && (gate_qf != nullptr) && (out_bf16 != nullptr) && r9700_pa_bf16_sub) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) r9700_tr5_bf16 = strata::core::r9700_pf_fast(dev) && hip_wmma_arch(dev) == 2;
        else (void) hipGetLastError();
    }
    const bool do_bf16 = (r9700_iu8 && (gate_qf != nullptr) && (out_bf16 != nullptr) && r9700_pa_bf16_sub) || r9700_tr5_bf16;
    for (int64_t q0 = 0; q0 < n_q; q0 += 65534) {
        const int64_t nb = n_q - q0 < 65534 ? n_q - q0 : 65534;
        const bool fast = fast_top;
        static const int64_t min_t = [] { const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
        const float* qq = q + q0 * s.n_head * HD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        if (r9700_iu8) {
            const dim3 grid_i8((unsigned) nb, (unsigned) s.n_head_kv);
            if (gate_qf != nullptr) {
                const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
                uint16_t* oq = gate_o16 + (size_t) q0 * gate_ld;
                if (do_bf16) {
                    if (r9700_pa_iu8_qsplit)
                        prompt_attn_wmma_iu8_r9700_kernel<true, true, true><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                    else
                        prompt_attn_wmma_iu8_r9700_kernel<true, true, false><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                } else {
                    if (r9700_pa_iu8_qsplit)
                        prompt_attn_wmma_iu8_r9700_kernel<true, false, true><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                    else
                        prompt_attn_wmma_iu8_r9700_kernel<true, false, false><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                }
            } else {
                if (r9700_pa_iu8_qsplit)
                    prompt_attn_wmma_iu8_r9700_kernel<false, false, true><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
                else
                    prompt_attn_wmma_iu8_r9700_kernel<false, false, false><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
            }
            continue;
        }
        if (r9700_q2) {
            const dim3 grid2((unsigned) ((nb + 1) / 2), (unsigned) s.n_head_kv);
            if (gate_qf != nullptr) {
                const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
                uint16_t* o16q = gate_o16 + (size_t) q0 * gate_ld;
                if (fast && n_q >= min_t)
                    prompt_attn_wmma_q2_r9700_kernel<false, true><<<grid2, THREADS, 0, st>>>(qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
                else
                    prompt_attn_wmma_q2_r9700_kernel<true, true><<<grid2, THREADS, 0, st>>>(qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            } else if (fast && n_q >= min_t) {
                prompt_attn_wmma_q2_r9700_kernel<false, false><<<grid2, THREADS, 0, st>>>(qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
            } else {
                prompt_attn_wmma_q2_r9700_kernel<true, false><<<grid2, THREADS, 0, st>>>(qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
            }
            continue;
        }
        const dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        if (gate_qf != nullptr) {   // STRATA_QSA_FUSE_GATE: the gated FP16 image straight from the epilogue (the same SPLIT choice)
            const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
            uint16_t* o16q = gate_o16 + (size_t) q0 * gate_ld;
            if (r9700_tr5_bf16)
                prompt_attn_wmma_kernel<false, true, true, 5, true><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            else if (fast && n_q >= min_t)
                pa_launch<false, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            else
                pa_launch<true, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
        } else if (fast && n_q >= min_t)
            pa_launch<false, false>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
        else
            pa_launch<true, false>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (wmma): %s; the FP32 prompt attention runs from here on\n", cudaGetErrorString(e));
        g_wmma_failed.store(true);
        return false;
    }
    if (do_bf16 && out_bf16) *out_bf16 = true;
    return true;
}

// STRATA_HALO_Q4 fast form (Strix Halo gfx1151 only): Wave32 WMMA prompt attention for fp16 (KV_MODE=0), q4_0 (KV_MODE=2),
// and k8v4 (KV_MODE=3) KV pools so --kv fp16/q4_0/k8v4 do not fall back to the 32-query decode-kernel loop.
// Unused when STRATA_HALO_Q4 is off, in EXACT=1 mode, or on any non-Strix device.
template <int KV_MODE>
struct alignas(16) SmemWHalo {
    float part[4][G][WCH + 1];
    float p[G][WCH + 1];
    float vs[4][2][WCH];
    int valid[WCH];
    uint16_t vf16[KV_MODE == 0 ? 4 : 1][KV_MODE == 0 ? WCH : 1][KV_MODE == 0 ? 68 : 1];
    uint8_t vq4[KV_MODE != 0 ? 4 : 1][KV_MODE != 0 ? WCH : 1][KV_MODE != 0 ? 36 : 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

template <int KV_MODE, bool SPLIT>
__global__ void __launch_bounds__(THREADS) prompt_attn_wmma_halo_kv_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                           const int32_t* __restrict__ ids,
                                                                           const int32_t* __restrict__ steps, int n_kv_heads,
                                                                           int page_size, float scale_log2,
                                                                           float* __restrict__ attn, int cap) {
#if STRATA_PA_WMMA && STRATA_PA_GFX11
    __shared__ SmemWHalo<KV_MODE> S;
    constexpr int kQ4RowBytes = (HD / QK4_0) * sizeof(block_q4_0);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int dim0 = warp * 64;

    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    wh8 qh[4];
    wh8 ql[SPLIT ? 4 : 1];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float x[16];
        if (col < G) {
            const float4* src = reinterpret_cast<const float4*>(q + (size_t) col * HD + dim0 + kk * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 a = src[j];
                x[4 * j] = a.x; x[4 * j + 1] = a.y; x[4 * j + 2] = a.z; x[4 * j + 3] = a.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = x[i] * qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            if constexpr (SPLIT) ql[kk][i] = (_Float16) (v - (float) hi);
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + WCH - 1) / WCH;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * WCH;
        long long row = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        if (warp == 0) S.valid[lane] = row >= 0;

        // Stage V slice into LDS
        if constexpr (KV_MODE == 0) {
            uint4* dst = reinterpret_cast<uint4*>(&S.vf16[warp][lane][0]);
            if (row >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(p.v_pool + row * HD + dim0);
#pragma unroll
                for (int w = 0; w < 8; ++w) dst[w] = __ldg(src + w);
            } else {
#pragma unroll
                for (int w = 0; w < 8; ++w) dst[w] = make_uint4(0, 0, 0, 0);
            }
        } else {
            if (row >= 0) {
                const uint8_t* vb0 = p.v_q4 + row * kQ4RowBytes + (size_t) (warp * 2) * sizeof(block_q4_0);
                const uint8_t* vb1 = vb0 + sizeof(block_q4_0);
                const uint16_t d0 = static_cast<uint16_t>(vb0[0]) | (static_cast<uint16_t>(vb0[1]) << 8);
                const uint16_t d1 = static_cast<uint16_t>(vb1[0]) | (static_cast<uint16_t>(vb1[1]) << 8);
                S.vs[warp][0][lane] = __half2float(__ushort_as_half(d0));
                S.vs[warp][1][lane] = __half2float(__ushort_as_half(d1));
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    S.vq4[warp][lane][i] = vb0[2 + i];
                    S.vq4[warp][lane][16 + i] = vb1[2 + i];
                }
            } else {
                S.vs[warp][0][lane] = 0.0f;
                S.vs[warp][1][lane] = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) S.vq4[warp][lane][i] = 0;
            }
        }

        // q.k over this wave's 64 dims for two 16-cell tiles
#pragma unroll 1
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            if constexpr (KV_MODE == 0) {
                wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    wh8 b;
                    if (rr >= 0) {
                        const uint4* src = reinterpret_cast<const uint4*>(p.k_pool + rr * HD + dim0 + kk * 16);
                        uint4 u[2] = {__ldg(src), __ldg(src + 1)};
                        __builtin_memcpy(&b, u, 32);
                    } else {
#pragma unroll
                        for (int i = 0; i < 16; ++i) b[i] = (_Float16) 0.0f;
                    }
                    s = wmma_f16(qh[kk], b, s);
                    if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s[i]));
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i];
            } else if constexpr (KV_MODE == 2) {
                float kd0 = 0.0f, kd1 = 0.0f;
                wf8 s0 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                wf8 s1 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const uint8_t* kb0 = rr >= 0 ? (p.k_q4 + rr * kQ4RowBytes + (size_t) (warp * 2) * sizeof(block_q4_0)) : nullptr;
                const uint8_t* kb1 = kb0 ? (kb0 + sizeof(block_q4_0)) : nullptr;
                if (kb0) {
                    const uint16_t d0 = static_cast<uint16_t>(kb0[0]) | (static_cast<uint16_t>(kb0[1]) << 8);
                    const uint16_t d1 = static_cast<uint16_t>(kb1[0]) | (static_cast<uint16_t>(kb1[1]) << 8);
                    kd0 = __half2float(__ushort_as_half(d0));
                    kd1 = __half2float(__ushort_as_half(d1));
                }
                wh8 bk;
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb0 ? (_Float16) ((int) (kb0[2 + i] & 0x0Fu) - 8) : (_Float16) 0.0f;
                s0 = wmma_f16(qh[0], bk, s0); if constexpr (SPLIT) s0 = wmma_f16(ql[0], bk, s0);
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb0 ? (_Float16) ((int) (kb0[2 + i] >> 4) - 8) : (_Float16) 0.0f;
                s0 = wmma_f16(qh[1], bk, s0); if constexpr (SPLIT) s0 = wmma_f16(ql[1], bk, s0);
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb1 ? (_Float16) ((int) (kb1[2 + i] & 0x0Fu) - 8) : (_Float16) 0.0f;
                s1 = wmma_f16(qh[2], bk, s1); if constexpr (SPLIT) s1 = wmma_f16(ql[2], bk, s1);
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb1 ? (_Float16) ((int) (kb1[2 + i] >> 4) - 8) : (_Float16) 0.0f;
                s1 = wmma_f16(qh[3], bk, s1); if constexpr (SPLIT) s1 = wmma_f16(ql[3], bk, s1);
#pragma unroll
                for (int i = 0; i < 8; ++i) { asm volatile("" : "+v"(s0[i])); asm volatile("" : "+v"(s1[i])); }
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s0[i] * kd0 + s1[i] * kd1;
            } else {   // KV_MODE == 3 (k8v4): int8 K
                const float ksc = rr >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + rr * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
                wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t kx[4] = {0, 0, 0, 0};
                    if (rr >= 0) {
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.k_q + rr * HD + dim0 + kk * 16));
                        kx[0] = v.x; kx[1] = v.y; kx[2] = v.z; kx[3] = v.w;
                    }
                    const wh8 b = i8_to_h(kx);
                    s = wmma_f16(qh[kk], b, s);
                    if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s[i]));
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i] * ksc;
            }
        }
        __syncthreads();

        // Online softmax
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c] ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();

        // p.v over this wave's 64 dims
        {
            wf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float vdown = 1.0f;
            if constexpr (KV_MODE == 0) {
                constexpr float kPup = 1024.0f;
                vdown = 1.0f / kPup;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int cb = ks * 16;
                    wh8 ah, al;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const float pv = (col < G ? S.p[col][cb + i] : 0.0f) * kPup;
                        const _Float16 hi = (_Float16) pv;
                        ah[i] = hi;
                        al[i] = (_Float16) (pv - (float) hi);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int d = j * 16 + col;
                        wh8 b;
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            _Float16 h;
                            const uint16_t raw = S.vf16[warp][cb + i][d];
                            __builtin_memcpy(&h, &raw, 2);
                            b[i] = h;
                        }
                        tmp[j] = wmma_f16(ah, b, tmp[j]);
                        if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
                    }
                }
            } else {
#ifdef STRATA_Q4_LITE
                // Gate #3 fix: Q4_0 block scales (d = max / -8.0f) are signed; without fabsf(), a chunk
                // with mixed-sign or negative scales makes vmax tiny or <= 0, overflowing (vs * 16384 / vmax)
                // to +-Inf in FP16 and producing NaN in WMMA (caught live on Strix Halo gfx1151 --kv q4_0).
                float vmax = fmaxf(fabsf(S.vs[warp][0][lane]), fabsf(S.vs[warp][1][lane]));
#else
                float vmax = fmaxf(S.vs[warp][0][lane], S.vs[warp][1][lane]);
#endif
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
                const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
                vdown = vmax * (1.0f / 16384.0f);
#pragma unroll 1
                for (int ks = 0; ks < 2; ++ks) {
                    const int cb = ks * 16;
#pragma unroll 1
                    for (int hb = 0; hb < 2; ++hb) {
                        wh8 ah;
                        wh8 al;
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            const float pv = (col < G ? S.p[col][cb + i] : 0.0f) * (S.vs[warp][hb][cb + i] * vup);
                            const _Float16 hi = (_Float16) pv;
                            ah[i] = hi;
                            if constexpr (SPLIT) al[i] = (_Float16) (pv - (float) hi);
                        }
                        const int bidx = hb * 16 + col;
                        wh8 bv;
#pragma unroll
                        for (int i = 0; i < 16; ++i) bv[i] = (_Float16) ((int) (S.vq4[warp][cb + i][bidx] & 0x0Fu) - 8);
                        tmp[hb * 2 + 0] = wmma_f16(ah, bv, tmp[hb * 2 + 0]);
                        if constexpr (SPLIT) tmp[hb * 2 + 0] = wmma_f16(al, bv, tmp[hb * 2 + 0]);
#pragma unroll
                        for (int i = 0; i < 16; ++i) bv[i] = (_Float16) ((int) (S.vq4[warp][cb + i][bidx] >> 4) - 8);
                        tmp[hb * 2 + 1] = wmma_f16(ah, bv, tmp[hb * 2 + 1]);
                        if constexpr (SPLIT) tmp[hb * 2 + 1] = wmma_f16(al, bv, tmp[hb * 2 + 1]);
                    }
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[PA_ROW(i, half)];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
        }
    }
    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[PA_ROW(i, half)];
        inv[i] = l > 0.0f ? 1.0f / l : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = PA_ROW(i, half);
            if (row < G) attn[(size_t) row * HD + dim0 + j * 16 + col] = acc[j][i] * inv[i];
        }
#else
    __builtin_trap();
#endif
}

template <int KV_MODE>
bool launch_wmma_halo_kv(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                         const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    static const bool halo_pa_fast_sub = [] { const char* e = std::getenv("STRATA_HALO_Q4_PA_FAST"); return !(e != nullptr && e[0] == '0'); }();
    static const int pa_fast_env = [] { const char* e = std::getenv("STRATA_PA_FAST"); return e == nullptr || e[0] == '\0' ? -1 : (e[0] == '1' ? 1 : 0); }();
    const bool fast = pa_fast_env == 1 || (pa_fast_env < 0 && halo_pa_fast_sub);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        const dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        const float* qq = q + q0 * s.n_head * HD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        float* ao = attn + q0 * s.n_head * HD;
        if (fast)
            prompt_attn_wmma_halo_kv_kernel<KV_MODE, false><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, ao, (int) cap);
        else
            prompt_attn_wmma_halo_kv_kernel<KV_MODE, true><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, ao, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (halo wmma kv=%d): %s; the FP32 prompt attention runs from here on\n", KV_MODE, cudaGetErrorString(e));
        g_wmma_failed.store(true);
        return false;
    }
    return true;
}
#endif

#if !defined(__HIPCC__)
// 8-query-per-CTA Block-Union QSA Prompt Attention (sm_80+, G==8, HD==256, KV_MODE==1).
// Streams an exact 8-way sorted merge over 8 adjacent queries' ascending selected cell lists in 32-cell chunks,
// loading each unique K/V cell ONCE per CTA (4-6x fewer KV DRAM reads at 32K-512K) and computing Q*K^T and P*V
// on FP16 Tensor Cores (mma.sync.m16n8k16) with hi+lo FP16 split and offset-binary INT8->FP16 unpack.
struct UnionI8Smem {
    __half qh[8][8][HD + 8];
    __half ql[8][8][HD + 8];
    int8_t kv[32][HD + 16];
    float sc[32][4];
    float sp[8][8][33];
    long long row[32];
    uint8_t mask[32];
    float mrow[8][8];
    float lsum[8][8];
    float alpha[8][8];
    float qdown[8];
    int n_here;
};

__global__ void __launch_bounds__(256)
prompt_attn_i8_union_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                            const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                            float* __restrict__ attn, int cap, int n_q_total) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64) {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        UnionI8Smem& S = *reinterpret_cast<UnionI8Smem*>(smem_raw);
        const int q0 = (int) blockIdx.x * 8;
        const int nq = min(8, n_q_total - q0);
        if (nq <= 0) return;
        const int kvh = (int) blockIdx.y;
        const int t = (int) threadIdx.x;
        const int warp = t >> 5;
        const int lane = t & 31;
        const int gid = lane >> 2;
        const int tig = lane & 3;
        const int n_head = n_kv_heads * G;

        // Warp m stages query q0 + m into S.qh[m] / S.ql[m] with exact power-of-2 scaling.
        const int m = warp;
        if (m < nq) {
            const float* qm = q + (size_t) (q0 + m) * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
            float qmv = 0.0f;
            for (int i = lane; i < G * HD; i += 32) qmv = fmaxf(qmv, fabsf(qm[i]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qmv = fmaxf(qmv, __shfl_xor_sync(0xffffffffu, qmv, o));
            int qe = 0;
            if (qmv > 0.0f) frexpf(qmv, &qe);
            const float qup = qmv > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
            if (lane == 0) S.qdown[m] = qmv > 0.0f ? ldexpf(scale_log2, qe - 14) : 0.0f;
            for (int i = lane; i < G * HD; i += 32) {
                const int h = i / HD;
                const int d = i % HD;
                const float x = qm[i] * qup;
                const __half hi = __float2half_rn(x);
                S.qh[m][h][d] = hi;
                S.ql[m][h][d] = __float2half_rn(x - __half2float(hi));
            }
            if (lane < G) {
                S.mrow[m][lane] = -INFINITY;
                S.lsum[m][lane] = 0.0f;
                S.alpha[m][lane] = 0.0f;
            }
        }

        // Streaming 8-way sorted merge state held in threads 0..7.
        int u_ptr = 0;
        const int u_len = (t < 8 && t < nq) ? __ldg(steps + (size_t) (q0 + t) * kStepCount + kStepWidth) : 0;
        const int32_t* u_ids = (t < 8 && t < nq) ? (ids + (size_t) (q0 + t) * cap) : nullptr;
        int32_t u_cur = (t < 8 && t < nq && u_ptr < u_len) ? __ldg(u_ids + u_ptr) : 0x7fffffff;

        float acc[32][2];
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; }

        __syncthreads();
        const float my_qdown = (m < nq) ? S.qdown[m] : 0.0f;

        for (;;) {
            if (t < 8) {
                int nh = 0;
                for (int c = 0; c < 32; ++c) {
                    int32_t mn = u_cur;
                    mn = min(mn, __shfl_xor_sync(0xffu, mn, 4));
                    mn = min(mn, __shfl_xor_sync(0xffu, mn, 2));
                    mn = min(mn, __shfl_xor_sync(0xffu, mn, 1));
                    if (mn == 0x7fffffff) break;
                    const uint32_t bm = __ballot_sync(0xffu, u_cur == mn) & 0xffu;
                    if (u_cur == mn) {
                        ++u_ptr;
                        u_cur = (u_ptr < u_len) ? __ldg(u_ids + u_ptr) : 0x7fffffff;
                    }
                    if (t == 0) {
                        const long long pg = (long long) __ldg(p.page_table + mn / page_size);
                        S.row[c] = (pg >= 0) ? (pg * n_kv_heads + kvh) * page_size + (mn % page_size) : -1;
                        S.mask[c] = (uint8_t) bm;
                    }
                    ++nh;
                }
                if (t == 0) S.n_here = nh;
            }
            __syncthreads();
            const int n_here = S.n_here;
            if (n_here == 0) break;

            // Load up to 32 unique K rows ONCE for all 8 queries.
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = t + j * 256;
                const int ci = idx >> 4;
                const int pc = idx & 15;
                const long long r = (ci < n_here) ? S.row[ci] : -1;
                *reinterpret_cast<uint4*>(&S.kv[ci][pc * 16]) =
                    (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (t < 128) {
                const int ci = t >> 2;
                const int sgi = t & 3;
                const long long r = (ci < n_here) ? S.row[ci] : -1;
                S.sc[ci][sgi] = (r >= 0) ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * 4 + sgi))) : 0.0f;
            }
            __syncthreads();

            const bool has_any = (m < nq) && (__ballot_sync(0xffffffffu, lane < n_here && ((S.mask[lane] >> m) & 1u) != 0) != 0u);
            if (has_any) {
#pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    const int c_base = ch * 16;
                    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int sg = 0; sg < 4; ++sg) {
                        const int d_sg = sg * 64;
                        const float sc0 = S.sc[c_base + gid][sg];
                        const float sc1 = S.sc[c_base + gid + 8][sg];
                        float sa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const int d0 = d_sg + ks * 16;
                            uint32_t ka[4];
                            ka[0] = i8x2_to_h2((uint32_t) *reinterpret_cast<const uint16_t*>(&S.kv[c_base + gid][d0 + 2 * tig]));
                            ka[1] = i8x2_to_h2((uint32_t) *reinterpret_cast<const uint16_t*>(&S.kv[c_base + gid + 8][d0 + 2 * tig]));
                            ka[2] = i8x2_to_h2((uint32_t) *reinterpret_cast<const uint16_t*>(&S.kv[c_base + gid][d0 + 8 + 2 * tig]));
                            ka[3] = i8x2_to_h2((uint32_t) *reinterpret_cast<const uint16_t*>(&S.kv[c_base + gid + 8][d0 + 8 + 2 * tig]));
                            uint32_t bh[2], bl[2];
                            bh[0] = *reinterpret_cast<const uint32_t*>(&S.qh[m][gid][d0 + 2 * tig]);
                            bh[1] = *reinterpret_cast<const uint32_t*>(&S.qh[m][gid][d0 + 8 + 2 * tig]);
                            bl[0] = *reinterpret_cast<const uint32_t*>(&S.ql[m][gid][d0 + 2 * tig]);
                            bl[1] = *reinterpret_cast<const uint32_t*>(&S.ql[m][gid][d0 + 8 + 2 * tig]);
                            mma16816(sa, ka, bh);
                            mma16816(sa, ka, bl);
                        }
                        tot[0] = fmaf(sa[0], sc0, tot[0]);
                        tot[1] = fmaf(sa[1], sc0, tot[1]);
                        tot[2] = fmaf(sa[2], sc1, tot[2]);
                        tot[3] = fmaf(sa[3], sc1, tot[3]);
                    }
                    const int c0 = c_base + gid;
                    const int c1 = c_base + gid + 8;
                    const bool ok0 = (c0 < n_here && S.row[c0] >= 0 && ((S.mask[c0] >> m) & 1u) != 0);
                    const bool ok1 = (c1 < n_here && S.row[c1] >= 0 && ((S.mask[c1] >> m) & 1u) != 0);
                    const int h0 = 2 * tig;
                    S.sp[m][h0][c0] = ok0 ? (tot[0] * my_qdown) : -INFINITY;
                    S.sp[m][h0 + 1][c0] = ok0 ? (tot[1] * my_qdown) : -INFINITY;
                    S.sp[m][h0][c1] = ok1 ? (tot[2] * my_qdown) : -INFINITY;
                    S.sp[m][h0 + 1][c1] = ok1 ? (tot[3] * my_qdown) : -INFINITY;
                }
                __syncwarp();
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float x = (lane < n_here) ? S.sp[m][h][lane] : -INFINITY;
                    float mx = x;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float m_old = S.mrow[m][h];
                    const float m_new = fmaxf(m_old, mx);
                    const float e = (x > -INFINITY) ? exp2f(x - m_new) : 0.0f;
                    S.sp[m][h][lane] = e;
                    float sum = e;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    if (lane == 0) {
                        const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                        S.alpha[m][h] = a;
                        S.lsum[m][h] = fmaf(S.lsum[m][h], a, sum);
                        S.mrow[m][h] = m_new;
                    }
                }
                __syncwarp();
            }
            __syncthreads();

            // Load up to 32 unique V rows ONCE for all 8 queries.
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = t + j * 256;
                const int ci = idx >> 4;
                const int pc = idx & 15;
                const long long r = (ci < n_here) ? S.row[ci] : -1;
                *reinterpret_cast<uint4*>(&S.kv[ci][pc * 16]) =
                    (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (t < 128) {
                const int ci = t >> 2;
                const int sgi = t & 3;
                const long long r = (ci < n_here) ? S.row[ci] : -1;
                S.sc[ci][sgi] = (r >= 0) ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * 4 + sgi))) : 0.0f;
            }
            __syncthreads();

            if (has_any) {
                const float a0 = S.alpha[m][gid];
#pragma unroll
                for (int nt = 0; nt < 32; ++nt) {
                    acc[nt][0] *= a0;
                    acc[nt][1] *= a0;
                }
#pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
#pragma unroll
                    for (int ch = 0; ch < 2; ++ch) {
                        const int cc = ch * 16;
                        if (cc >= n_here) break;
                        const float p0 = S.sp[m][gid][cc + 2 * tig] * S.sc[cc + 2 * tig][sg];
                        const float p1 = S.sp[m][gid][cc + 2 * tig + 1] * S.sc[cc + 2 * tig + 1][sg];
                        const float p2 = S.sp[m][gid][cc + 8 + 2 * tig] * S.sc[cc + 8 + 2 * tig][sg];
                        const float p3 = S.sp[m][gid][cc + 8 + 2 * tig + 1] * S.sc[cc + 8 + 2 * tig + 1][sg];
                        float pmx = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
                        pmx = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 1));
                        pmx = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 2));
                        if (__any_sync(0xffffffffu, pmx > 0.0f)) {
                            int pe = 0;
                            if (pmx > 0.0f) frexpf(pmx, &pe);
                            const float pup = pmx > 0.0f ? ldexpf(1.0f, 14 - pe) : 0.0f;
                            const float pdown = pmx > 0.0f ? ldexpf(1.0f, pe - 14) : 0.0f;
                            const float x0 = p0 * pup, x1 = p1 * pup, x2 = p2 * pup, x3 = p3 * pup;
                            const __half h_0 = __float2half_rn(x0), h_1 = __float2half_rn(x1);
                            const __half h_2 = __float2half_rn(x2), h_3 = __float2half_rn(x3);
                            __half2 hh0 = __halves2half2(h_0, h_1), hh1 = __halves2half2(h_2, h_3);
                            uint32_t pa[4];
                            pa[0] = *reinterpret_cast<uint32_t*>(&hh0);
                            pa[1] = pack_h2(x0 - __half2float(h_0), x1 - __half2float(h_1));
                            pa[2] = *reinterpret_cast<uint32_t*>(&hh1);
                            pa[3] = pack_h2(x2 - __half2float(h_2), x3 - __half2float(h_3));
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int nt = sg * 8 + j;
                                const int col = nt * 8 + gid;
                                const uint32_t v01 = ((uint32_t) (uint8_t) S.kv[cc + 2 * tig][col]) |
                                                     ((uint32_t) (uint8_t) S.kv[cc + 2 * tig + 1][col] << 8);
                                const uint32_t v23 = ((uint32_t) (uint8_t) S.kv[cc + 8 + 2 * tig][col]) |
                                                     ((uint32_t) (uint8_t) S.kv[cc + 8 + 2 * tig + 1][col] << 8);
                                const uint32_t bv[2] = {i8x2_to_h2(v01), i8x2_to_h2(v23)};
                                float vc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma16816(vc, pa, bv);
                                acc[nt][0] = fmaf(vc[0] + vc[2], pdown, acc[nt][0]);
                                acc[nt][1] = fmaf(vc[1] + vc[3], pdown, acc[nt][1]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (m < nq) {
            const float l = S.lsum[m][gid];
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
            float* dst = attn + (size_t) (q0 + m) * (size_t) n_head * HD + (size_t) (kvh * G + gid) * HD;
#pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                dst[nt * 8 + 2 * tig] = acc[nt][0] * inv;
                dst[nt * 8 + 2 * tig + 1] = acc[nt][1] * inv;
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size;
    (void) scale_log2; (void) attn; (void) cap; (void) n_q_total;
    __trap();
#endif
}

bool launch_i8_union(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                     int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    if constexpr (G != 8 || HD != 256 || KV_Q8_GROUP != 64) return false;
    if (n_q < 8 || cap <= 0) return false;
    static int dev_ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (dev_ok[dev] == 0) {
        cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
        cudaFuncAttributes fa{};
        const int bytes = (int) sizeof(UnionI8Smem);
        const bool ok = cudaFuncGetAttributes(&fa, prompt_attn_i8_union_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                        cudaFuncSetAttribute(prompt_attn_i8_union_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
        if (ok) {
            cudaFuncSetAttribute(prompt_attn_i8_union_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        if (!ok) (void) cudaGetLastError();
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev);
        dev_ok[dev] = ok ? 1 : -1;
    }
    if (dev_ok[dev] < 0) return false;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535 * 8) {
        const int64_t nb = (n_q - q0) < (65535 * 8) ? (n_q - q0) : (65535 * 8);
        const dim3 grid((unsigned) ((nb + 7) / 8), (unsigned) s.n_head_kv);
        prompt_attn_i8_union_kernel<<<grid, 256, sizeof(UnionI8Smem), st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount,
            (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, (int) nb);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (i8_union): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    strata::dispatch::Stats::get().note("kv_prompt_int8_union8");
    return true;
}
#endif

int g_pa_imma = -1;   // STRATA_PROMPT_ATTN_IMMA: -1 not read yet; qsa_prompt_attn_set_imma (tests) overrides it
#if defined(STRATA_USE_HIP) && defined(STRATA_Q4_OPT)
// #11425 (X7): RDNA2 (gfx1030/1031/1032) wave32 INT8-KV prompt attention (sdot2 Q.K + fdot2 P.V, one wave per query and KV head).
typedef _Float16 rh2 __attribute__((ext_vector_type(2)));
constexpr int RCH = 32;          // cells per chunk = lanes
constexpr int RKS = HD / 2 + 8;  // staged K row stride in bytes

__device__ __forceinline__ rh2 r2_h2(uint32_t x) { return __builtin_bit_cast(rh2, x); }
__device__ __forceinline__ rh2 r2_codes(uint32_t hi, uint32_t lo, uint32_t sel) {
    const uint32_t y = __builtin_amdgcn_perm(hi, lo, sel) ^ 0x64806480u;
    return r2_h2(y) - rh2{(_Float16) 1152.0f, (_Float16) 1152.0f};
}
__device__ __forceinline__ float r2_dot(uint32_t a, rh2 b, float c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return __builtin_amdgcn_fdot2(r2_h2(a), b, c, false);
#else
    __builtin_trap();
#endif
}
__device__ __forceinline__ void r2_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
__device__ __forceinline__ float r2_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float r2_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ int r2_qi16(float v) { return min(max(__float2int_rn(v), -32767), 32767); }
__device__ __forceinline__ int r2_idot(uint32_t a, uint32_t b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    typedef short rs2 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_sdot2(__builtin_bit_cast(rs2, a), __builtin_bit_cast(rs2, b), c, false);
#else
    __builtin_trap();
#endif
}
__device__ __forceinline__ int r2_exponent(const float* q) {
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) m = fmaxf(m, fabsf(q[k]));
    int e;
    frexpf(r2_max(m), &e);
    return e - 15;
}

__global__ void q_to_i16x2_rdna2_kernel(const float* q, int16_t* hi, int16_t* lo) {
    const size_t off = (size_t) blockIdx.x * HD + threadIdx.x * 8;
    const float up = ldexpf(1.0f, -r2_exponent(q + off));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float x = q[off + k] * up;
        const int a = r2_qi16(x);
        hi[off + k] = (int16_t) a;
        lo[off + k] = (int16_t) __float2int_rn((x - a) * 32768.0f);
    }
}

__global__ void __launch_bounds__(RCH) __attribute__((amdgpu_waves_per_eu(5))) prompt_attn_rdna2_kernel(
    const float* __restrict__ q, const uint32_t* __restrict__ q16, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2, float* __restrict__ attn,
    int cap, const uint32_t* __restrict__ q16lo) {
    __shared__ __align__(16) int8_t kst[RCH * RKS];
    __shared__ __align__(16) uint32_t ps4[4][RCH / 2][G];
    __shared__ __align__(16) uint32_t ps4lo[4][RCH / 2][G];
    __shared__ long long srow[RCH];
    const int qi = blockIdx.x, kvh = blockIdx.y, lane = threadIdx.x;
    const size_t qoff = (size_t) qi * n_kv_heads * G * HD + (size_t) kvh * G * HD;
    q += qoff;
    q16 += qoff / 2;
    q16lo += qoff / 2;
    attn += qoff;
    ids += (size_t) qi * cap;
    const int n = steps[(size_t) qi * kStepCount + kStepWidth];
    float qdh[G], acc[G][8] = {}, lsum[G] = {}, mrun[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        qdh[h] = ldexpf(scale_log2, r2_exponent(q + h * HD + lane * 8));
        mrun[h] = -INFINITY;
    }
    const auto row_of = [&](int c) -> long long {
        if (c >= n || ids[c] < 0) return -1;
        const int cell = ids[c];
        const long long page = p.page_table[cell / page_size];
        return page < 0 ? -1 : (page * n_kv_heads + kvh) * page_size + cell % page_size;
    };
    const int grp = lane >> 3;
    long long r = row_of(lane);
    for (int c0 = 0; c0 < n; c0 += RCH) {
        const long long rc = r;
        uint2 ksr = *reinterpret_cast<const uint2*>(p.k_scale + (rc >= 0 ? rc : 0) * 4);
        uint2 vsr = *reinterpret_cast<const uint2*>(p.v_scale + (rc >= 0 ? rc : 0) * 4);
        if (rc < 0) ksr = vsr = make_uint2(0, 0);
        srow[lane] = rc;
        r2_sync();
        const auto load_v = [&](int c) -> uint2 {
            const long long rr = srow[c];
            const uint2 x = *reinterpret_cast<const uint2*>(p.v_q + (rr >= 0 ? rr : 0) * HD + lane * 8);
            return rr >= 0 ? x : make_uint2(0, 0);
        };
        uint2 vn[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) vn[c] = load_v(c);
        const auto stage_k = [&](int hk) {
            uint4 x[8];
            long long rr[8];
            const int off = (lane & 7) * 16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                rr[i] = srow[4 * i + (lane >> 3)];
                x[i] = *reinterpret_cast<const uint4*>(p.k_q + (rr[i] >= 0 ? rr[i] : 0) * HD + hk * (HD / 2) + off);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (rr[i] < 0) x[i] = make_uint4(0, 0, 0, 0);
                uint2* dst = reinterpret_cast<uint2*>(kst + (4 * i + (lane >> 3)) * RKS + off);
                dst[0] = make_uint2(x[i].x, x[i].y);
                dst[1] = make_uint2(x[i].z, x[i].w);
            }
        };
        stage_k(0);
        r = row_of(c0 + RCH + lane);
        r2_sync();
        float sc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) sc[h] = 0.0f;
        const int8_t* kr = kst + lane * RKS;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g == 2) {
                r2_sync();
                stage_k(1);
                r2_sync();
            }
            int ip[G], il[G];
#pragma unroll
            for (int h = 0; h < G; ++h) ip[h] = il[h] = 0;
#pragma unroll 1
            for (int s8 = 0; s8 < 8; ++s8) {
                const int d0 = g * 64 + s8 * 8;
                const uint2 kw = *reinterpret_cast<const uint2*>(kr + d0 % (HD / 2));
                const uint32_t sx = kw.x << 8, sy = kw.y << 8;
                const uint32_t k0 = __builtin_amdgcn_perm(sx, kw.x, 0x08010a00u), k1 = __builtin_amdgcn_perm(sx, kw.x, 0x09030b02u);
                const uint32_t k2 = __builtin_amdgcn_perm(sy, kw.y, 0x08010a00u), k3 = __builtin_amdgcn_perm(sy, kw.y, 0x09030b02u);
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const auto dot = [&](const uint32_t* src, int a) {
                        const uint4 v = *reinterpret_cast<const uint4*>(src + h * (HD / 2) + d0 / 2);
                        a = r2_idot(v.x, k0, a);
                        a = r2_idot(v.y, k1, a);
                        a = r2_idot(v.z, k2, a);
                        return r2_idot(v.w, k3, a);
                    };
                    ip[h] = dot(q16, ip[h]);
                    il[h] = dot(q16lo, il[h]);
                }
            }
            const uint32_t sbi = (g < 2 ? ksr.x : ksr.y) >> (16 * (g & 1));
            const float ksi = __half2float(__ushort_as_half((unsigned short) (sbi & 0xffffu)));
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h] = fmaf(fmaf((float) il[h], 1.0f / 32768.0f, (float) ip[h]), ksi, sc[h]);
        }
        float alpha[G];
        bool rescale = false;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float s = rc >= 0 ? sc[h] * qdh[h] : -INFINITY;
            const float mnew = fmaxf(mrun[h], r2_max(s));
            float a = 1.0f, pr = 0.0f;
            if (mnew != -INFINITY) {
                a = exp2f(mrun[h] - mnew);
                pr = exp2f(s - mnew);
            }
            mrun[h] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, mnew)));
            lsum[h] = fmaf(lsum[h], a, pr);
            const int at = ((lane >> 1) * G + h) * 2 + (lane & 1);
            const float pk = pr * 1024.0f;
            const uint32_t vw[4] = {vsr.x & 0xffffu, vsr.x >> 16, vsr.y & 0xffffu, vsr.y >> 16};
#pragma unroll
            for (int g4 = 0; g4 < 4; ++g4) {
                const float x = pk * __half2float(__ushort_as_half((unsigned short) vw[g4]));
                const _Float16 hi = (_Float16) x;
                reinterpret_cast<_Float16*>(&ps4[g4][0][0])[at] = hi;
                reinterpret_cast<_Float16*>(&ps4lo[g4][0][0])[at] = (_Float16) (x - (float) hi);
            }
            alpha[h] = a;
            rescale = rescale || a != 1.0f;
        }
        if (rescale) {
#pragma unroll
            for (int h = 0; h < G; ++h)
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[h][k] *= alpha[h];
        }
        r2_sync();
        const auto pv_pair = [&](int j, uint2 a, uint2 b) {
            rh2 v8[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t sel = 0x0c000c00u | (uint32_t) k | ((uint32_t) (4 + k) << 16);
                v8[k] = r2_codes(b.x, a.x, sel);
                v8[4 + k] = r2_codes(b.y, a.y, sel);
            }
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const auto* pl = reinterpret_cast<const uint4*>(part ? &ps4lo[grp][j][0] : &ps4[grp][j][0]);
#pragma unroll
                for (int q4 = 0; q4 < G / 4; ++q4) {
                    const uint4 pq = pl[q4];
                    const uint32_t lw[4] = {pq.x, pq.y, pq.z, pq.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int k = 0; k < 8; ++k) acc[4 * q4 + i][k] = r2_dot(lw[i], v8[k], acc[4 * q4 + i][k]);
                }
            }
        };
#pragma unroll 1
        for (int j = 0; j < RCH / 2; j += 2) {
            const uint2 a0 = vn[0], b0 = vn[1], a1 = vn[2], b1 = vn[3];
            if (j + 2 < RCH / 2) {
#pragma unroll
                for (int c = 0; c < 4; ++c) vn[c] = load_v(2 * j + 4 + c);
            }
            pv_pair(j, a0, b0);
            pv_pair(j + 1, a1, b1);
        }
        r2_sync();
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = r2_sum(lsum[h]);
        const float inv = l > 0.0f ? (1.0f / 1024.0f) / l : 0.0f;
        float4* dst = reinterpret_cast<float4*>(attn + h * HD + lane * 8);
        dst[0] = make_float4(acc[h][0] * inv, acc[h][1] * inv, acc[h][2] * inv, acc[h][3] * inv);
        dst[1] = make_float4(acc[h][4] * inv, acc[h][5] * inv, acc[h][6] * inv, acc[h][7] * inv);
    }
}
#endif
}  // namespace

// STRATA_QSA_SPLIT_ATTN=1 (the idea of fork Eddoursul fd23d91): the decode attention through the
// prompt path's int8 tensor-core kernel with each query's cells split among up to 20 blocks (one wave), merged with the
// log-sum-exp rescale.  int8 KV on sm_80+ only (false otherwise: the caller keeps qsa_decode_attn_batch).  The
// partials live in the decode scratch (n_q x splits x n_head x (HD + 2) floats, within qsa_decode_attn_scratch_floats).
static bool qsa_decode_attn_split_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                       int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn,
                                       const float* q_full, void* xq_out, int64_t n_q, void* stream) {
#if defined(__HIPCC__)
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) scratch; (void) scratch_floats;
    (void) attn; (void) q_full; (void) xq_out; (void) n_q; (void) stream;
    return false;
#else
    if (n_q <= 0) return true;
    const bool fused_q8 = (q_full != nullptr && xq_out != nullptr);
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table ||
        qsa_pools_fp8(pools) || pools.k_q == nullptr || pools.v_q == nullptr || pools.k_scale == nullptr || pools.v_scale == nullptr ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr)
        return false;
    static std::atomic<int> cc[64]{}, sms[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int cur_cc = cc[dev].load(std::memory_order_acquire);
    if (cur_cc == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, minor = 0, dev_sms = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&dev_sms, cudaDevAttrMultiProcessorCount, dev);
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        sms[dev].store(dev_sms, std::memory_order_relaxed);
        cur_cc = strata::cc_of(major, minor);
        cc[dev].store(cur_cc, std::memory_order_release);
    }
    if (cur_cc < 80) return false;
    const int dev_sms = sms[dev].load(std::memory_order_relaxed);
    static const int split_mode = [] {
        const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN");
        return v ? std::atoi(v) : 1;
    }();
    static const int64_t max_sp_env = [] {
        const char* v = std::getenv("STRATA_QSA_SPLIT_MAX_SP");
        const int x = v ? std::atoi(v) : 32;
        return (int64_t) std::max(1, std::min(32, x));
    }();
    static std::atomic<int> attr_oz[64]{};
    int bytes = (int) sizeof(Smem2);
    int kernel_kind = 0;   // 0 = Smem2 Ozaki, 1 = Smem3 Ozaki G=8, 2 = Smem3 p2t
    if constexpr (G == 8) {
        static std::atomic<int> attr_oz8[64]{}, attr_p2t[64]{};
        const bool use_p2t = (split_mode >= 2);
        const bool use_oz_g8 = (!use_p2t && split_mode == 1);
        if (use_p2t) {
            int st_p2t = attr_p2t[dev].load(std::memory_order_acquire);
            if (st_p2t == 0) {
                cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
                const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
                cudaFuncAttributes fa{};
                const int b3 = (int) sizeof(Smem3);
                const bool ok = cudaFuncGetAttributes(&fa, decode_attn_i8_split_p2t_kernel) == cudaSuccess &&
                                fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                                cudaFuncSetAttribute(decode_attn_i8_split_p2t_kernel,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize, b3) == cudaSuccess;
                if (ok) {
                    cudaFuncSetAttribute(decode_attn_i8_split_p2t_kernel,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
                cudaGetLastError();
                if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
                st_p2t = ok ? 1 : -1;
                attr_p2t[dev].store(st_p2t, std::memory_order_release);
            }
            if (st_p2t > 0) {
                kernel_kind = 2;
                bytes = (int) sizeof(Smem3);
            }
        } else if (use_oz_g8) {
            int st_oz8 = attr_oz8[dev].load(std::memory_order_acquire);
            if (st_oz8 == 0) {
                cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
                const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
                cudaFuncAttributes fa{};
                const int b3 = (int) sizeof(Smem3);
                const bool ok = cudaFuncGetAttributes(&fa, decode_attn_i8_split_ozaki_g8_kernel) == cudaSuccess &&
                                fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                                cudaFuncSetAttribute(decode_attn_i8_split_ozaki_g8_kernel,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize, b3) == cudaSuccess;
                if (ok) {
                    cudaFuncSetAttribute(decode_attn_i8_split_ozaki_g8_kernel,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
                cudaGetLastError();
                if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
                st_oz8 = ok ? 1 : -1;
                attr_oz8[dev].store(st_oz8, std::memory_order_release);
            }
            if (st_oz8 > 0) {
                kernel_kind = 1;
                bytes = (int) sizeof(Smem3);
            }
        }
    }
    if (kernel_kind == 0) {
        int st_oz = attr_oz[dev].load(std::memory_order_acquire);
        if (st_oz == 0) {
            cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
            const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
            cudaFuncAttributes fa{};
            const bool ok = cudaFuncGetAttributes(&fa, decode_attn_i8_split_kernel) == cudaSuccess &&
                            fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                            cudaFuncSetAttribute(decode_attn_i8_split_kernel,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
            cudaGetLastError();
            if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
            st_oz = ok ? 1 : -1;
            attr_oz[dev].store(st_oz, std::memory_order_release);
        }
        if (st_oz < 0) return false;
    }
    const uint64_t per_sp = (uint64_t) n_q * (uint64_t) s.n_head * (uint64_t) (HD + 2);
    if (per_sp == 0 || scratch_floats < per_sp) return false;
    const int64_t max_sp_scratch = (int64_t) (scratch_floats / per_sp);
    const int64_t chunks_cap = (cap + CH2 - 1) / CH2;
    const int64_t wave_mult = kernel_kind > 0 ? 3 : 2;
    int64_t nsp = (wave_mult * (int64_t) dev_sms + n_q * s.n_head_kv - 1) / (n_q * s.n_head_kv);
    nsp = std::max<int64_t>(1, std::min<int64_t>({nsp, max_sp_env, chunks_cap, max_sp_scratch}));
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    cudaStream_t st = (cudaStream_t) stream;
    if constexpr (G == 8) {
        if (kernel_kind == 2) {
            decode_attn_i8_split_p2t_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale_log2, scratch, (int) cap);
        } else if (kernel_kind == 1) {
            decode_attn_i8_split_ozaki_g8_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale_log2, scratch, (int) cap);
        } else {
            decode_attn_i8_split_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale_log2, scratch, (int) cap);
        }
    } else {
        decode_attn_i8_split_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale_log2, scratch, (int) cap);
    }
    if (fused_q8) {
        launch_pdl(decode_attn_merge_gated_q8_kernel, dim3((unsigned) n_q, (unsigned) s.n_head), dim3(HD), 0, st,
                   scratch, (int) s.n_head, (int) nsp, q_full, xq_out);
    } else {
        launch_pdl(decode_attn_merge_kernel, dim3((unsigned) n_q, (unsigned) s.n_head), dim3(HD), 0, st,
                   scratch, (int) s.n_head, (int) nsp, attn);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_split: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}

bool qsa_decode_attn_split(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                           void* stream) {
    return qsa_decode_attn_split_impl(q, pools, ids, steps, cap, s, scratch, scratch_floats, attn, nullptr, nullptr, n_q, stream);
}

bool qsa_decode_attn_split_gated_q8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                    int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats,
                                    const float* q_full, void* xq_out, int64_t n_q, void* stream) {
    return qsa_decode_attn_split_impl(q, pools, ids, steps, cap, s, scratch, scratch_floats, nullptr, q_full, xq_out, n_q, stream);
}
void qsa_prompt_attn_set_imma(int on) { g_pa_imma = on < 0 ? -1 : (on ? 1 : 0); }

namespace {
// Parity-only GPU reference matching prefill's gate_attn_kernel (kernels.cu:4227) bit-for-bit.
__global__ void qsa_gate_attn_ref_kernel(const float* __restrict__ a, const float* __restrict__ qf,
                                         uint16_t* __restrict__ o16, int64_t n, int64_t n_head,
                                         int64_t head_dim, int64_t ld16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t width = n_head * head_dim;
    const int64_t qf_off = (i / head_dim) * (2 * head_dim) + head_dim + (i % head_dim);
    const int64_t o_off = (i / width) * ld16 + (i % width);
    const float gate = qf[qf_off];
    o16[o_off] = __half_as_ushort(__float2half_rn(a[i] * (1.0f / (1.0f + expf(-gate)))));
}
}  // namespace

void qsa_prompt_attn_gate_ref_for_parity(const float* a, const float* qf, uint16_t* o16,
                                         int64_t nq, int64_t n_head, int64_t head_dim,
                                         int64_t ld16, void* stream) {
    const int64_t n = nq * n_head * head_dim;
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    qsa_gate_attn_ref_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(a, qf, o16, n, n_head, head_dim, ld16);
}

bool qsa_prompt_attn_matrix_cores_requested() {
#if defined(__HIPCC__)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    const int mode = hip_wmma_mode_env(), arch = hip_wmma_arch(dev);
    return mode != 0 && arch != 3 && !g_wmma_failed.load(std::memory_order_relaxed) &&
           (mode >= 1 || (arch == 2 && STRATA_PA_GFX12_DEFAULT) || (arch == 1 && pa_halo_mode(dev) == 2) ||
            (mode < 0 && strata::core::q4_arch_fast()));
#else
    return false;
#endif
}

bool qsa_prompt_attn_matrix_cores_gfx12() {
#if defined(__HIPCC__)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    return qsa_prompt_attn_matrix_cores_requested() && hip_wmma_arch(dev) == 2;
#else
    return false;
#endif
}

bool qsa_hip_wmma_active() { return qsa_prompt_attn_matrix_cores_requested(); }

bool qsa_prompt_attn_batch_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, const float* qf, uint16_t* o16, int64_t ld16, int64_t n_q,
                                 void* stream, bool* out_bf16) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_q <= 0 || qf == nullptr || o16 == nullptr || ld16 < s.n_head * HD) return false;
    if (!qsa_pools_fp8(pools) && pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
        pools.k_q4 == nullptr && pools.v_q4 == nullptr && s.head_dim == HD && s.n_head == (int64_t) G * s.n_head_kv &&
        cap > 0 && ids && steps && pools.page_table && hip_wmma_usable(n_q, cap))
        return launch_wmma(q, pools, ids, steps, cap, s, nullptr, n_q, (cudaStream_t) stream, qf, o16, ld16, out_bf16);
#elif !defined(__HIPCC__)
    if constexpr (G == 8) {
        if (n_q <= 0 || qf == nullptr || o16 == nullptr || ld16 < s.n_head * HD) return false;
        if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
            return false;
        if (pools.k_pool != nullptr && pools.v_pool != nullptr && pools.k_q == nullptr && pools.k_q4 == nullptr &&
            pools.v_q4 == nullptr && !qsa_pools_fp8(pools)) {
            const int mode = pa_v3_mode();
            if (mode > 0 && pa_device_cc_v3() >= 80) {
                cudaStream_t st = (cudaStream_t) stream;
                if (mode == 2) return launch_fp16_v3<true, false>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16);
                return launch_fp16_v3<true, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16);
            }
        }
        if (pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
            pools.k_q4 == nullptr && pools.v_q4 == nullptr && !qsa_pools_fp8(pools)) {
#ifdef STRATA_RTX30_CUDA
            static const int p2_env = [] { const char* v = std::getenv("STRATA_PROMPT_ATTN_P2"); return (v && v[0]) ? std::atoi(v) : -1; }();
            const int p2_mode = p2_env >= 0 ? p2_env : (strata::prefill::rtx30_q4_pf_exp() ? 3 : 0);
#else  // not STRATA_RTX30_CUDA: the base text
            static const int p2_mode = [] { const char* v = std::getenv("STRATA_PROMPT_ATTN_P2"); return v ? std::atoi(v) : 0; }();
#endif  // STRATA_RTX30_CUDA
            static const bool i8_gated_on = [] {
                const char* v = std::getenv("STRATA_PA_I8_GATED");
                return v != nullptr && v[0] == '1';
            }();
            if (i8_gated_on && p2_mode == 0 && pa_device_cc_v3() >= 80) {
                cudaStream_t st = (cudaStream_t) stream;
#if defined(STRATA_Q4_OPT)
                if (cuda_provider::active_schedule.int8_staged && strata::core::q4_opt_enabled() &&
                    s.page_size == 4 && s.n_head_kv == 2 && cap > 0 && cap <= 2051 &&
                    n_q >= 128 && n_q <= 65535 && pa_device_cc_v3() == 120) {
                    static thread_local int configured_g = -1;
                    int dev = -1;
                    if (cudaGetDevice(&dev) == cudaSuccess && dev != configured_g) {
                        if (cudaFuncSetAttribute(staged_attention<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Stripe)) == cudaSuccess &&
                            cudaFuncSetAttribute(staged_attention<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess)
                            configured_g = dev;
                        else cudaGetLastError();
                    }
                    if (dev >= 0 && dev == configured_g) {
                        strata::dispatch::Stats::get().note("qsa_prompt_staged_gated");
                        const float scale = 1.4426950408889634f / sqrtf((float) HD);
                        staged_attention<true><<<dim3((unsigned) n_q, 2), THREADS, sizeof(Stripe), st>>>(
                            q, pools, ids, steps, 2, 4, scale, nullptr, (int) cap, qf, o16, (int) ld16);
                        if (cudaGetLastError() != cudaSuccess) std::abort();
                        return true;
                    }
                }
#endif
                static const int tr_mode = [] {
                    const char* v = std::getenv("STRATA_PA_I8_TR");
                    return v != nullptr ? std::atoi(v) : 0;
                }();
                if (tr_mode > 0) {
                    const bool use_ca = (tr_mode == 2 || tr_mode == 3);
                    const bool use_swz = (tr_mode == 2 || tr_mode == 4);
                    if (use_ca) {
                        if (launch_i8v3_tr_impl<true, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, use_swz, qf, o16, ld16, nullptr, nullptr)) return true;
                    } else {
                        if (launch_i8v3_tr_impl<true, false>(q, pools, ids, steps, cap, s, nullptr, n_q, st, use_swz, qf, o16, ld16, nullptr, nullptr)) return true;
                    }
                }
            }
            if (p2_mode >= 3 && pa_device_cc_v3() >= 80)
                return launch_i8_v4<true>(q, pools, ids, steps, cap, s, nullptr, n_q, (cudaStream_t) stream, qf, o16, ld16);
        }
    } else {
        (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) qf; (void) o16; (void) ld16; (void) n_q; (void) stream;
    }
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) qf; (void) o16; (void) ld16; (void) n_q; (void) stream;
#endif
    return false;
}

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    bool volta = false, turing = false, t75 = false;   // per call, from the CURRENT device (a layer split can mix Turing with newer cards)
    {   // sm_75 or newer: the MMA above compiles for both.  sm_80+ runs the cp.async kernel (launch_i8); Turing has
        // no cp.async, so it runs the v1 kernel (launch<1>, same accuracy, another summation order).  An older card
        // keeps the old kernel.
        // #371: the compute capability with its minor - sm_70 (V100) has no m16n8k8 (the kernels trap below sm_75)
#if defined(STRATA_HIP_GFX906)
        return false;   // gfx906: the tensor-core and WMMA kernels are not for it; the FP32 kernel runs
#endif
        static int cc[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        if (cc[dev] == 0) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            // STRATA_QSA_WARP=1|attn (an A/B arm): the pre-sm_80 kernels on any card that has the Turing MMA (sm_75
            // and newer), as RTX 20 runs them.  A card below sm_75 has no m16n8k8: its builds hold a __trap() in those
            // kernels, so forcing them there killed the engine ("prefill copy_i32: unspecified launch failure" on a
            // Tesla P100); such a card ignores the switch and keeps the kernel it runs without it.
            const char* w = std::getenv("STRATA_QSA_WARP");
            const int real_cc = strata::cc_of(major, minor);
            cc[dev] = w && (!std::strcmp(w, "1") || !std::strcmp(w, "attn")) && real_cc >= 75 ? 75 : real_cc;
        }
        if (cc[dev] < 70) return false;
#if defined(STRATA_PA_VOLTA_BUILD)
        volta = cc[dev] < 75;     // sm_70: the m8n8k4 kernel (STRATA_PA_VOLTA); STRATA_QSA_WARP=1 still forces the old one
#else
        volta = false;            // CUDA 13 builds without STRATA_EXPERIMENTAL_SM60 keep Tensor Core prompt attention
        if (cc[dev] < 75) return false;   // no Volta kernels in this build and the MMA kernels trap below sm_75: the caller's decode kernel runs (sm_70 in a q4-lite build without them)
#endif
        turing = cc[dev] < 80;
        t75 = cc[dev] == 75;      // a Turing card, or one run as such (STRATA_EMULATE_CC=75, STRATA_QSA_WARP=1)
    }
#if defined(__HIPCC__)
    // the tensor-core kernels are compiled out on AMD (its major version is not a CUDA sm); RDNA4 has its own int8-KV
    // matrix-core kernel, opt-in (STRATA_HIP_WMMA=1); everything else keeps the old kernel
    (void) turing; (void) volta;
    if (s.head_dim == HD && s.n_head == (int64_t) G * s.n_head_kv && cap > 0 && ids && steps && pools.page_table && hip_wmma_usable(n_q, cap)) {
        if (!qsa_pools_fp8(pools) && pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
            pools.k_q4 == nullptr && pools.v_q4 == nullptr)
            return launch_wmma(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess && hip_wmma_arch(dev) == 1 && pa_halo_mode(dev) == 2 && !qsa_pools_fp8(pools)) {
            if (pools.k_q4 != nullptr && pools.v_q4 != nullptr)
                return launch_wmma_halo_kv<2>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
            if (pools.k_q != nullptr && pools.k_scale != nullptr && pools.v_q4 != nullptr)
                return launch_wmma_halo_kv<3>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
            // Halo's 16-bit WMMA path loads raw FP16. Keep BF16 on the format-aware fallback.
            if (pools.storage == memory::KvFormat::Fp16 && pools.k_pool != nullptr && pools.v_pool != nullptr &&
                pools.k_q == nullptr && pools.k_q4 == nullptr)
                return launch_wmma_halo_kv<0>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
        }
    }
    if (n_q >= 16 && qsa_prompt_attn_rx6700_batch(q, pools, ids, steps, cap, s, attn, n_q, stream))
        return true;
    return false;
#endif
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q4 != nullptr) {   // Q4_0 K and V (--kv q4_0): mode 4.  STRATA_PROMPT_ATTN_Q4=0: the old kernel (A/B)
        static const bool q4_off = [] {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_Q4");
            return v != nullptr && v[0] == '0';
        }();
        // Turing runs mode 4 as pairs of m16n8k8 MMAs (another summation order than the FP32 kernel it replaces): manual
        // opt-in STRATA_PROMPT_ATTN_Q4_TC=1 (#1581, c3c: qsa_prompt_attn_parity at 4096/512 and 1500/512 on an RTX 2080 Super).
        static const bool q4_tc = [] {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_Q4_TC");
            return v != nullptr && v[0] == '1';
        }();
        if (q4_off || pools.v_q4 == nullptr) return false;
        if (volta) {
#if defined(STRATA_PA_VOLTA_BUILD) && !defined(__HIPCC__)
            static const bool volta_q4 = [] {
                const char* v = std::getenv("STRATA_PROMPT_ATTN_VOLTA_Q4");
                return std::strcmp(strata::core::kGeometryName, "flash_next") == 0 &&
                       v != nullptr && std::strcmp(v, "1") == 0;
            }();
            if (volta_q4 && launch70<4>(q, pools, ids, steps, cap, s, attn, n_q, st)) {
                static std::atomic<bool> reported{false};
                if (!reported.exchange(true, std::memory_order_relaxed))
                    std::fprintf(stderr, "strata qsa: Volta Q4 prompt Tensor Core path dispatched\n");
                return true;
            }
#endif
            return false;
        }
        if (turing && !q4_tc) return false;
#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
        if (!turing && q4_i8v3_enabled()) {
            if (launch_i8v3_q4(q, pools, ids, steps, cap, s, attn, n_q, st)) return true;
        }
#endif
        return launch<4>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
#if defined(STRATA_KV_FP8)
    if (qsa_pools_fp8(pools) && pools.k_q != nullptr && pools.v_q4 == nullptr) {   // --kv fp8: E4M3 bytes, mode 5 (fp16 tensor-core kernel; Volta: the decode path)
        if (!pools.v_q || !pools.k_scale || !pools.v_scale || volta) return false;
        return launch<5>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
#endif
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        if (volta) return launch70<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
#if !defined(__HIPCC__)
        if (!turing && k8v4_tc_enabled()) {
            if (launch_i8v3_k8v4(q, pools, ids, steps, cap, s, attn, n_q, st)) return true;
        }
#endif
        return launch<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        // STRATA_PROMPT_ATTN_V1=1 (debug): the first version, same accuracy, another summation order - the control
        // for how far the model amplifies an FP32-level change.  Turing always takes it: v2's cp.async does not
        // exist before sm_80.
        static const bool v1 = std::getenv("STRATA_PROMPT_ATTN_V1") != nullptr;
        if (volta) return launch70<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        // Turing: v2 with register staging instead of cp.async, opt-in (STRATA_PA_V2T=1) until measured
        static const bool v2t = [] { const char* e = std::getenv("STRATA_PA_V2T"); return e != nullptr && e[0] == '1'; }();
        if (v1 || (turing && !v2t)) {
            // #1821 (xrip): v1 with the next chunk's rows prefetched in registers and K/V sharing one buffer (two blocks an
            // SM), the same bits.  STRATA_PA_V1_PREFETCH=0 / 1 forces it off / on; unset: a Turing card with
            // STRATA_SM75_PERF=1.
            static const int pf_env = [] { const char* e = std::getenv("STRATA_PA_V1_PREFETCH"); return e ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
            if (pf_env == 1 || (pf_env < 0 && t75 && strata::sm75_series())) return launch<1, true>(q, pools, ids, steps, cap, s, attn, n_q, st);
            return launch<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        }
        // STRATA_PROMPT_ATTN_IMMA (sm_80+): both products on INT8 tensor cores (prompt_attn_i8v3_kernel).  ON by default since 0.2.7 on every
        // card that has them (Ampere and newer, CUDA builds; not Turing, Volta or Pascal, which have no int8 m16n8k32 MMA this kernel needs):
        // +1.6% / +1.8% prompt at 8K / 16K on the RTX PRO 5000 (sm_120) and +1.1% / +1.3% at 8K / 16K on 2x RTX A4000 (sm_86), decode unchanged,
        // 5 pairs each; another summation order (~1e-7), so a near-tie can flip a prompt's first token.  Sm_80, 8.9, 9.0 and the datacentre
        // Blackwells run the same kernel unmeasured.  STRATA_PROMPT_ATTN_IMMA=0 is the off switch (the v2 i8 kernel of 0.2.6), =1 as the default.
        if (g_pa_imma < 0) {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_IMMA");
            g_pa_imma = v == nullptr ? 2 : (v[0] == '1' ? 1 : 0);   // 2: the default (on where the kernel can run)
        }
        if (!turing && (g_pa_imma == 1 || (g_pa_imma == 2 && strata::prompt_attn_imma_default(false, 80, strata::qwen_defaults_026())))) {
#ifdef STRATA_RTX30_CUDA
            static const int p2_env = [] { const char* v = std::getenv("STRATA_PROMPT_ATTN_P2"); return (v && v[0]) ? std::atoi(v) : -1; }();
            const int p2_mode = p2_env >= 0 ? p2_env : (strata::prefill::rtx30_q4_pf_exp() ? 3 : 0);
#else  // not STRATA_RTX30_CUDA: the base text
            static const int p2_mode = [] { const char* v = std::getenv("STRATA_PROMPT_ATTN_P2"); return v ? std::atoi(v) : 0; }();
#endif  // STRATA_RTX30_CUDA
#if !defined(__HIPCC__)
            if constexpr (G == 8) {
                static const int union_env = [] {
                    const char* v = std::getenv("STRATA_PA_I8_UNION");
                    return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
                }();
                const bool try_union = (union_env > 0);
                if (try_union && launch_i8_union(q, pools, ids, steps, cap, s, attn, n_q, st)) return true;
#if defined(STRATA_Q4_OPT)
                if (cuda_provider::active_schedule.int8_staged && strata::core::q4_opt_enabled() &&
                    p2_mode == 0 && s.page_size == 4 && s.n_head_kv == 2 && cap > 0 && cap <= 2051 &&
                    n_q >= 128 && n_q <= 65535 && pa_device_cc_v3() == 120) {
                    static thread_local int configured=-1;
                    int dev=-1;
                    if (cudaGetDevice(&dev)==cudaSuccess && dev!=configured) {
                        if (cudaFuncSetAttribute(staged_attention<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Stripe))==cudaSuccess &&
                            cudaFuncSetAttribute(staged_attention<false>,cudaFuncAttributePreferredSharedMemoryCarveout,100)==cudaSuccess)
                            configured=dev;
                        else cudaGetLastError();
                    }
                    if (dev>=0 && dev==configured) {
                        strata::dispatch::Stats::get().note("qsa_prompt_staged");
                        const float scale=1.4426950408889634f/sqrtf((float)HD);
                        staged_attention<false><<<dim3((unsigned)n_q,2),THREADS,sizeof(Stripe),st>>>(
                            q,pools,ids,steps,2,4,scale,attn,(int)cap,nullptr,nullptr,0);
                        if (cudaGetLastError()!=cudaSuccess) std::abort();
                        return true;
                    }
                }
#endif
                static const int tr_mode = [] {
                    const char* v = std::getenv("STRATA_PA_I8_TR");
                    return v != nullptr ? std::atoi(v) : 0;
                }();
                if (tr_mode > 0) {
                    const bool use_ca = (tr_mode == 2 || tr_mode == 3);
                    const bool use_swz = (tr_mode == 2 || tr_mode == 4);
                    if (use_ca) {
                        if (launch_i8v3_tr_impl<false, true>(q, pools, ids, steps, cap, s, attn, n_q, st, use_swz, nullptr, nullptr, 0, nullptr, nullptr)) return true;
                    } else {
                        if (launch_i8v3_tr_impl<false, false>(q, pools, ids, steps, cap, s, attn, n_q, st, use_swz, nullptr, nullptr, 0, nullptr, nullptr)) return true;
                    }
                }
            }
#endif
#if !defined(__HIPCC__)
            if constexpr (G == 8) {
                if (p2_mode >= 3 && launch_i8_v4<false>(q, pools, ids, steps, cap, s, attn, n_q, st)) return true;
            }
            if (p2_mode > 0 && launch_i8v3_p2(p2_mode, q, pools, ids, steps, cap, s, attn, n_q, st)) return true;
#else
            (void) p2_mode;
#endif
            strata::dispatch::Stats::get().note("kv_prompt_int8_imma");
            return launch_i8v3(q, pools, ids, steps, cap, s, attn, n_q, st);
        }
        strata::dispatch::Stats::get().note("kv_prompt_int8");
        return launch_i8(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    if (volta && pools.storage==memory::KvFormat::Bf16)return false;
    if (volta) return launch70<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
#if !defined(__HIPCC__)
    if constexpr (G == 8) {
        const int mode = pa_v3_mode();
        if (!turing && mode > 0) {
            const bool ok = (mode == 2) ? launch_fp16_v3<false, false>(q, pools, ids, steps, cap, s, attn, n_q, st)
                                        : launch_fp16_v3<false, true>(q, pools, ids, steps, cap, s, attn, n_q, st);
            if (ok) return true;
        }
    }
#endif
    // Return to the format-aware decode fallback. The legacy v1 kernel interprets every word as FP16.
    if(pools.storage==memory::KvFormat::Bf16)return false;
    return launch<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
}

#if defined(STRATA_USE_HIP) && defined(STRATA_Q4_OPT)
bool qsa_prompt_attn_rdna2_enabled() {
    static const bool env_on = [] {
        const char* opt = std::getenv("STRATA_Q4_OPT");
        if (opt && opt[0] == '0') return false;
        const char* e = std::getenv("STRATA_RDNA2_PA_I8");
        if (e && e[0] != '\0') return e[0] == '1';
        return false;
    }();
    if (!env_on) return false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= 64) { (void) hipGetLastError(); return false; }
    static int match[64] = {};
    if (match[device] == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) { (void) hipGetLastError(); return false; }
        const bool rdna2 = prop.warpSize == 32 &&
                           (std::strncmp(prop.gcnArchName, "gfx1030", 7) == 0 ||
                            std::strncmp(prop.gcnArchName, "gfx1031", 7) == 0 ||
                            std::strncmp(prop.gcnArchName, "gfx1032", 7) == 0);
        match[device] = rdna2 ? 1 : -1;
    }
    return match[device] == 1;
}

bool qsa_prompt_attn_rdna2(const float* q, uint16_t* q16, int16_t* q_lo, const QsaAttnPools& pools, const int32_t* ids,
                           const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (!qsa_prompt_attn_rdna2_enabled()) return false;
    if (n_q <= 0) return true;
    if (G != 8 || q16 == nullptr || pools.k_q == nullptr || pools.v_q == nullptr || pools.k_scale == nullptr ||
        pools.v_scale == nullptr || pools.k_q4 != nullptr || pools.v_q4 != nullptr || s.head_dim != HD ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table || !q_lo ||
        s.n_head_kv <= 0 || s.page_size <= 0 || cap > INT32_MAX)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::fprintf(stderr, "strata prefill: RDNA2 INT8 prompt attention ON (qsa_prompt_attn_rdna2, STRATA_RDNA2_PA_I8=1)\n");
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_q, (unsigned) s.n_head_kv);
    q_to_i16x2_rdna2_kernel<<<(unsigned) (n_q * s.n_head), RCH, 0, st>>>(q, reinterpret_cast<int16_t*>(q16), q_lo);
    prompt_attn_rdna2_kernel<<<grid, RCH, 0, st>>>(q, reinterpret_cast<const uint32_t*>(q16), pools, ids, steps,
                                                   (int) s.n_head_kv, (int) s.page_size, scale_log2, attn, (int) cap,
                                                   reinterpret_cast<const uint32_t*>(q_lo));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_rdna2: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif

}  // namespace strata::kernels
