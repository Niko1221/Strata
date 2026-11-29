// sk_cmp_core_cuda.hip.h - the shared core of the opt-in tensor-core decode kernels (STRATA_HY4_CMP=1, compute capability 8.0) for cards whose scalar FP32 rate
// is low next to their tensor cores (CMP 170HX: FFMA ~10 TFLOPS, mma f16 ~163 TFLOPS).
// Self-contained (only hy4_gpu.h): used by sk_cmp_cuda.hip.h (GEMV), sk_cmp_moe_cuda.hip.h (experts) and mla_attn.hip.cpp (MLA projections).
// Formats are the .strata S_K codes 4 / 5 / 6 / 8 (S4_K .. S8_K); a super-block = 6-byte header (D fp16, 4 x u8 sub-group scales) + 256 weights.
//
// The weights are decoded exactly into mma.m16n8k16 A fragments (fp16 small integers; S8: XOR + PRMT + HSUB2, S4/S5/S6: LOP3 + HSUB2), the activations are
// the B fragments (8 tokens per mma), fp32 accumulation, and the sub-group scale is applied to the fp32 result of each 64-weight sub-group. A warp owns a
// 16-row tile: lane (g = lane / 4, c = lane % 4) decodes 16 contiguous weights of rows g and g + 8 per sub-group; the k order inside a sub-group is
// permuted and the activations are permuted the same way. A (token, row) result never depends on the other tokens, so it does not depend on M.
#pragma once
#include "hy4_gpu.h"
#include <cstdint>
#include <cstdlib>

namespace hy4 {
namespace skd {

constexpr int cmp_sb_bytes(int f) { return f == 4 ? 134 : f == 5 ? 166 : f == 6 ? 198 : 262; }

// STRATA_HY4_CMP=1 and compute capability 8.0 (read once, on the device current at the first call)
inline bool& cmp_tc_on() {
    static bool v = [] {
        const char* e = getenv("STRATA_HY4_CMP");
        if (!e || atoi(e) == 0) return false;
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
        return major == 8 && minor == 0;
    }();
    return v;
}

__device__ __forceinline__ void mma16816_acc(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    __trap();
#endif
}

// N dwords starting at byte address p (any alignment): N + 1 aligned loads + funnel shifts
template <int N>
__device__ __forceinline__ void cmp_ld(const uint8_t* p, uint32_t (&o)[N]) {
    const uintptr_t a = (uintptr_t)p;
    const uint32_t sh = (uint32_t)(a & 3) * 8u;
    const uint32_t* q = (const uint32_t*)(a & ~(uintptr_t)3);
    uint32_t d[N + 1];
#pragma unroll
    for (int i = 0; i <= N; ++i) d[i] = __ldg(q + i);
#pragma unroll
    for (int i = 0; i < N; ++i) o[i] = __funnelshift_r(d[i], d[i + 1], sh);
}

// 16 bytes at p (2-byte aligned or any): two aligned 128-bit loads + a dword rotate (k = 0..3 by selects, no local memory) + funnel shifts
__device__ __forceinline__ void cmp_ld16(const uint8_t* p, uint32_t (&o)[4]) {
    const uintptr_t a = (uintptr_t)p;
    const uint4* q = (const uint4*)(a & ~(uintptr_t)15);
    const uint4 v0 = __ldg(q), v1 = __ldg(q + 1);
    const uint32_t ob = (uint32_t)(a & 15), sh = (ob & 3) * 8u;
    const uint32_t d[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    uint32_t e[6], f[5];
#pragma unroll
    for (int j = 0; j < 6; ++j) e[j] = (ob & 8) ? d[j + 2] : d[j];
#pragma unroll
    for (int j = 0; j < 5; ++j) f[j] = (ob & 4) ? e[j + 1] : e[j];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = __funnelshift_r(f[i], f[i + 1], sh);
}
// 8 bytes at p: two aligned 64-bit loads
__device__ __forceinline__ void cmp_ld8(const uint8_t* p, uint32_t (&o)[2]) {
    const uintptr_t a = (uintptr_t)p;
    const uint2* q = (const uint2*)(a & ~(uintptr_t)7);
    const uint2 v0 = __ldg(q), v1 = __ldg(q + 1);
    const uint32_t ob = (uint32_t)(a & 7), sh = (ob & 3) * 8u;
    const uint32_t e0 = (ob & 4) ? v0.y : v0.x, e1 = (ob & 4) ? v1.x : v0.y, e2 = (ob & 4) ? v1.y : v1.x;
    o[0] = __funnelshift_r(e0, e1, sh);
    o[1] = __funnelshift_r(e1, e2, sh);
}

// one 64-weight sub-group scale D * u[sg] / 255 (same expression as sk_eff)
__device__ __forceinline__ float cmp_eff1(const uint8_t* blk, int sg) {
    uint32_t h[2];
    cmp_ld<2>(blk, h);
    const float D = __half2float(__ushort_as_half((uint16_t)(h[0] & 0xFFFFu)));
    const uint32_t u = sg < 2 ? (h[0] >> (16 + 8 * sg)) & 0xFFu : (h[1] >> (8 * (sg - 2))) & 0xFFu;
    return D * ((float)u * (1.0f / 255.0f));
}

template <int K>
__device__ __forceinline__ uint32_t cmp_shift(uint32_t v) { return K >= 0 ? (v << K) : (v >> -K); }
__device__ __forceinline__ uint32_t cmp_lop_or_and(uint32_t a, uint32_t b, uint32_t c) {  // a | (b & c)
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ uint32_t cmp_lop_and_or(uint32_t a, uint32_t b, uint32_t c) {  // (a & b) | c
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// the 16 weights 16c..16c+15 of sub-group sg of a super-block as 8 packed fp16 pairs w[p] (exact small integers), and the matching activation order (cmp_x16)
//   S8:       w[p] = (q[2p], q[2p+1])                          (byte ^ 0x80 -> 1024 + q + 128 -> - 1152)
//   S4/S5/S6: Marlin order, pairs (j, j + 4), j = 0..3 from weights 0..7, then 8..11 from weights 8..15, of 2 q - (2 H) = 2 (q - H): the 1/2 goes into the scale
//             (S4: 2q - 15, S5: 2q - 31, S6: 2q - 63; 1024 + 2q is built with LOP3 from the low nibbles and the high bits)
template <int FMT>
__device__ __forceinline__ void cmp_w16(const uint8_t* blk, int sg, int c, uint32_t (&w)[8]) {
    if constexpr (FMT == 8) {
        uint32_t r[4];
        cmp_ld16(blk + 6 + 64 * sg + 16 * c, r);
        const uint32_t mag = 0x64806480u;  // 1152, 1152
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = r[i] ^ 0x80808080u;
            w[2 * i] = h2_sub(__byte_perm(u, 0x64646464u, 0x4140), mag);
            w[2 * i + 1] = h2_sub(__byte_perm(u, 0x64646464u, 0x4342), mag);
        }
    } else {
        const uint8_t* pl = blk + 6;
        uint32_t r[2];
        cmp_ld8(pl + 32 * sg + 8 * c, r);  // low nibbles (S4 = the whole weight)
        uint32_t hi = 0;
        if constexpr (FMT == 5) { uint32_t h[1]; cmp_ld<1>(pl + 128 + 8 * sg + 2 * c, h); hi = h[0] & 0xFFFFu; }   // 1 bit per weight
        if constexpr (FMT == 6) { uint32_t h[1]; cmp_ld<1>(pl + 128 + 16 * sg + 4 * c, h); hi = h[0]; }           // 2 bits per weight
        const uint32_t mag = FMT == 4 ? 0x640F640Fu : FMT == 5 ? 0x641F641Fu : 0x643F643Fu;  // 1024 + 2H
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t v = r[i];
            uint32_t t[4];
            t[0] = cmp_lop_and_or(v << 1, 0x001E001Eu, 0x64006400u);
            t[1] = cmp_lop_and_or(v >> 3, 0x001E001Eu, 0x64006400u);
            t[2] = cmp_lop_and_or(v >> 7, 0x001E001Eu, 0x64006400u);
            t[3] = cmp_lop_and_or(v >> 11, 0x001E001Eu, 0x64006400u);
            if constexpr (FMT == 5) {  // bit k of weight 8i+k -> bit 5 (low half) / bit 21 (high half, weight k+4)
                const uint32_t hb = (hi >> (8 * i)) & 0xFFu;
                const uint32_t hx = (hb & 0xFu) | ((hb & 0xF0u) << 12);
                t[0] = cmp_lop_or_and(t[0], cmp_shift<5>(hx), 0x00200020u);
                t[1] = cmp_lop_or_and(t[1], cmp_shift<4>(hx), 0x00200020u);
                t[2] = cmp_lop_or_and(t[2], cmp_shift<3>(hx), 0x00200020u);
                t[3] = cmp_lop_or_and(t[3], cmp_shift<2>(hx), 0x00200020u);
            }
            if constexpr (FMT == 6) {  // bits 2k..2k+1 of weight 8i+k -> bits 5..6 / 21..22
                const uint32_t hw = (hi >> (16 * i)) & 0xFFFFu;
                const uint32_t hx = (hw & 0xFFu) | ((hw & 0xFF00u) << 8);
                t[0] = cmp_lop_or_and(t[0], cmp_shift<5>(hx), 0x00600060u);
                t[1] = cmp_lop_or_and(t[1], cmp_shift<3>(hx), 0x00600060u);
                t[2] = cmp_lop_or_and(t[2], cmp_shift<1>(hx), 0x00600060u);
                t[3] = cmp_lop_or_and(t[3], cmp_shift<-1>(hx), 0x00600060u);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) w[4 * i + k] = h2_sub(t[k], mag);
        }
    }
}

// activations x[16c .. 16c + 15] of sub-group sg (fp16 row xr, K-offset k0 = 256 s) in the weight order of cmp_w16 (S8: natural, S4/S5/S6: Marlin pairs)
template <int FMT>
__device__ __forceinline__ void cmp_xperm(uint4 v0, uint4 v1, uint32_t (&b)[8]) {
    if constexpr (FMT == 8) {
        b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
        b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
    } else {  // (x0,x4) (x1,x5) (x2,x6) (x3,x7) | (x8,x12) ...
        b[0] = __byte_perm(v0.x, v0.z, 0x5410); b[1] = __byte_perm(v0.x, v0.z, 0x7632);
        b[2] = __byte_perm(v0.y, v0.w, 0x5410); b[3] = __byte_perm(v0.y, v0.w, 0x7632);
        b[4] = __byte_perm(v1.x, v1.z, 0x5410); b[5] = __byte_perm(v1.x, v1.z, 0x7632);
        b[6] = __byte_perm(v1.y, v1.w, 0x5410); b[7] = __byte_perm(v1.y, v1.w, 0x7632);
    }
}
template <int FMT>
__device__ __forceinline__ void cmp_x16(const __half* xr, int k0, int sg, int c, bool live, uint32_t (&b)[8]) {
    uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
    if (live) {
        const uint4* p = (const uint4*)(xr + k0 + 64 * sg + 16 * c);
        v0 = __ldg(p);
        v1 = __ldg(p + 1);
    }
    cmp_xperm<FMT>(v0, v1, b);
}
// One warp, the 16-row tile with A rows g at pa and g + 8 at pb, K split by 64-weight sub-group: units u = wave, wave + NW, ... < nu. B column g (+ 8 j) is the
// fp16 activation row xh[j] (zero when !live[j]). acc[j][0..1] = row a, tokens 8j + 2c, +1; acc[j][2..3] = row b. (GEMV, MLA vup)
template <int FMT, int NB, int NW>
__device__ __forceinline__ void cmp_tile_dot(const uint8_t* pa, const uint8_t* pb, int nu, const __half* const (&xh)[NB], const bool (&live)[NB], float (&acc)[NB][4]) {
    constexpr int SB = cmp_sb_bytes(FMT);
    constexpr float ESC = FMT == 8 ? 1.0f : 0.5f;  // S4/S5/S6 weights are decoded as 2 (q - H)
    const int wave = threadIdx.x >> 5, c = threadIdx.x & 3;
#pragma unroll
    for (int j = 0; j < NB; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
#pragma unroll 2
    for (int u = wave; u < nu; u += NW) {
        const int s = u >> 2, sg = u & 3;
        const uint8_t* ba = pa + (size_t)s * SB;
        const uint8_t* bb = pb + (size_t)s * SB;
        const float ea = cmp_eff1(ba, sg) * ESC, eb = cmp_eff1(bb, sg) * ESC;
        uint32_t wa[8], wb[8];
        cmp_w16<FMT>(ba, sg, c, wa);
        cmp_w16<FMT>(bb, sg, c, wb);
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            uint32_t xb[8];
            cmp_x16<FMT>(xh[j], s << 8, sg, c, live[j], xb);
            float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int t = 0; t < 4; ++t) mma16816_acc(d, wa[2 * t], wb[2 * t], wa[2 * t + 1], wb[2 * t + 1], xb[2 * t], xb[2 * t + 1]);
            acc[j][0] += ea * d[0];
            acc[j][1] += ea * d[1];
            acc[j][2] += eb * d[2];
            acc[j][3] += eb * d[3];
        }
    }
}

// The same with K split by super-block (s = wave, wave + NW, ... < nsb): the header is read once for the 4 sub-groups. One B tile (8 tokens). (experts)
template <int FMT, int NW>
__device__ __forceinline__ void cmp_tile_dot_sb(const uint8_t* pa, const uint8_t* pb, int nsb, const __half* xh, bool live, float (&acc)[4]) {
    constexpr int SB = cmp_sb_bytes(FMT);
    constexpr float ESC = FMT == 8 ? 1.0f : 0.5f;
    const int wave = threadIdx.x >> 5, c = threadIdx.x & 3;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = 0.f;
    for (int s = wave; s < nsb; s += NW) {
        const uint8_t* ba = pa + (size_t)s * SB;
        const uint8_t* bb = pb + (size_t)s * SB;
        uint32_t ha[2], hb[2];
        cmp_ld<2>(ba, ha);
        cmp_ld<2>(bb, hb);
        const float Da = __half2float(__ushort_as_half((uint16_t)(ha[0] & 0xFFFFu))) * ESC * (1.0f / 255.0f);
        const float Db = __half2float(__ushort_as_half((uint16_t)(hb[0] & 0xFFFFu))) * ESC * (1.0f / 255.0f);
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const uint32_t ua = sg < 2 ? (ha[0] >> (16 + 8 * sg)) & 0xFFu : (ha[1] >> (8 * (sg - 2))) & 0xFFu;
            const uint32_t ub = sg < 2 ? (hb[0] >> (16 + 8 * sg)) & 0xFFu : (hb[1] >> (8 * (sg - 2))) & 0xFFu;
            const float ea = Da * (float)ua, eb = Db * (float)ub;
            uint32_t wa[8], wb[8], xb[8];
            cmp_w16<FMT>(ba, sg, c, wa);
            cmp_w16<FMT>(bb, sg, c, wb);
            cmp_x16<FMT>(xh, s << 8, sg, c, live, xb);
            float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int t = 0; t < 4; ++t) mma16816_acc(d, wa[2 * t], wb[2 * t], wa[2 * t + 1], wb[2 * t + 1], xb[2 * t], xb[2 * t + 1]);
            acc[0] += ea * d[0];
            acc[1] += ea * d[1];
            acc[2] += eb * d[2];
            acc[3] += eb * d[3];
        }
    }
}

// Sum of the NW warps' partial sums into warp 0 (fixed order); returns true on warp 0. red: (NW - 1) * 32 * 4 * NB floats of shared memory.
template <int NB, int NW>
__device__ __forceinline__ bool cmp_tile_reduce(float (&acc)[NB][4], float* red) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (wave > 0) {
#pragma unroll
        for (int j = 0; j < NB; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) red[((wave - 1) * 32 + lane) * 4 * NB + 4 * j + i] = acc[j][i];
    }
    __syncthreads();
    if (wave != 0) return false;
#pragma unroll
    for (int w = 0; w < NW - 1; ++w)
#pragma unroll
        for (int j = 0; j < NB; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] += red[(w * 32 + lane) * 4 * NB + 4 * j + i];
    return true;
}

}  // namespace skd
}  // namespace hy4
