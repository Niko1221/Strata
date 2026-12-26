// gfx906_wide.cu - AMD gfx906 (Radeon VII / Radeon Pro VII / MI50 / MI60: wave64, v_dot4_i32_i8, no matrix cores): the
// weight products of a WIDE verify window (more than 8 rows, prompt lookup on copied text) as tile kernels.
//
// The multi-column GEMV kernels decode every weight once per 8 or 16 columns and re-read the activations for every row, so a
// window's time grows linearly with its rows.  Here a 256-thread block owns a tile of 64 weight rows x C window rows
// (C = 16 or 32): it stages steps of decoded weights and of activations in LDS, and every lane multiplies 8 weight rows x
// C / 8 window rows out of 16-byte LDS loads.  The next step's global loads are issued into
// registers before the current step's math.
//
// Numerics.  Dense: the weights, the q8_1 activations and every integer dot product are the GEMV kernels' own (nothing is
// quantized again); only the ORDER of the float sums differs (one term per 32 weights, in weight order).  Hyper-connections:
// the same fp32 x bf16 products, summed in another order.  Outputs differ from the narrow kernels in the last bits, so each
// path has a switch: STRATA_GFX906_WIDE_DENSE=1, STRATA_GFX906_WIDE_HC=1, STRATA_GFX906_WIDE_ROUTER=1 and STRATA_GFX906_WIDE_BF16=1
// enable the tile kernels (all default off, as the other gfx906 switches in this tree); ..._MIN_T (default 9)
// is the smallest window that takes them.  Windows of up to 8 rows never come here.
#include "strata/kernels/gfx906_wide.hpp"

#if defined(STRATA_HIP_GFX906)
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {
constexpr int Q8K = 32;
struct Q81Block { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81Block) == 36, "q8_1");

// the nonlinear IQ4 codebook lookup of native_mmvq.cu (llama.cpp's HIP form)
__device__ __align__(4) int8_t iq4nl_values_w[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    const uint32_t* v32 = reinterpret_cast<const uint32_t*>(iq4nl_values_w);
    const uint32_t q_even = (uint32_t) q4, q_odd = (uint32_t) q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(v32[1], v32[0], q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(v32[1], v32[0], q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(v32[3], v32[2], q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(v32[3], v32[2], q_odd & 0x07070707u);
    return make_int2((int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
                     (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)));
}
inline int env_min_t(const char* sw, const char* mn) {
    const char* on = std::getenv(sw);
    if (on == nullptr || on[0] != '1' || on[1] != '\0') return 1 << 30;
    const char* e = std::getenv(mn);
    return e != nullptr && std::atoi(e) > 0 ? std::atoi(e) : 9;
}


struct Raw { int4 a[6]; int4 hdr; };   // the global loads of one lane for one step (what each format uses of it)

// Every decoder: a lane (row, quarter q) produces the units 2q and 2q + 1 (32 weights each) of one 256-weight super-block:
// 16 dwords of int8 weights in activation order, the units' float scales, min factors (KM) or half-unit int scales (KH).
struct DIq4xs {
    static constexpr int BYTES = 136; static constexpr bool KM = false, KH = false;
    __device__ __forceinline__ static void load(const uint8_t* b, int q, Raw& r) {
        r.hdr.x = *(const int*) b; r.hdr.y = *(const int*) (b + 4);
        r.a[0] = *(const int4*) (b + 8 + 32 * q); r.a[1] = *(const int4*) (b + 24 + 32 * q);
    }
    __device__ __forceinline__ static void decode(const Raw& r, int q, int (&w)[16], float (&s)[2], float (&m)[2], int (&h)[2]) {
        const uint32_t sh = uint32_t(r.hdr.x) >> 16, sl = uint32_t(r.hdr.y);
        const float d = __half2float(__ushort_as_half((unsigned short) (uint32_t(r.hdr.x) & 0xffffu)));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = 2 * q + i, v[4] = {r.a[i].x, r.a[i].y, r.a[i].z, r.a[i].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) { const int2 t = iq4_table_lookup(v[j]); w[8 * i + j] = t.x; w[8 * i + j + 4] = t.y; }
            const int ls = int((sl >> (4 * u)) & 0x0fu) | (int((sh >> (2 * u)) & 0x03u) << 4);
            s[i] = d * float(ls - 32);
        }
        (void) m; (void) h;
    }
};
template <bool Q5>
struct DKq {   // Q4_K (144 B) / Q5_K (176 B)
    static constexpr int BYTES = Q5 ? 176 : 144; static constexpr bool KM = true, KH = false;
    __device__ __forceinline__ static void load(const uint8_t* b, int q, Raw& r) {
        r.hdr = *(const int4*) b;   // dm (4 B), scales (12 B)
        const uint8_t* qs = b + (Q5 ? 48 : 16) + 32 * q;
        r.a[0] = *(const int4*) qs; r.a[1] = *(const int4*) (qs + 16);
        if constexpr (Q5) { r.a[2] = *(const int4*) (b + 16); r.a[3] = *(const int4*) (b + 32); }
    }
    __device__ __forceinline__ static void decode(const Raw& r, int q, int (&w)[16], float (&s)[2], float (&m)[2], int (&h)[2]) {
        const int l[8] = {r.a[0].x, r.a[0].y, r.a[0].z, r.a[0].w, r.a[1].x, r.a[1].y, r.a[1].z, r.a[1].w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int lo = l[k] & 0x0f0f0f0f, hi = (l[k] >> 4) & 0x0f0f0f0f;
            if constexpr (Q5) {
                const int4 hv = r.a[2 + k / 4];
                const int t = (k & 3) == 0 ? hv.x : (k & 3) == 1 ? hv.y : (k & 3) == 2 ? hv.z : hv.w, vh = t >> (2 * q);
                lo |= (vh << 4) & 0x10101010; hi |= ((vh >> 1) << 4) & 0x10101010;
            }
            w[k] = lo; w[8 + k] = hi;
        }
        const uint32_t sw[3] = {uint32_t(r.hdr.y), uint32_t(r.hdr.z), uint32_t(r.hdr.w)};
        const int sh = 16 * (q & 1);   // the traits' scales[jm], [jm + 2], [jm + 4]
        const uint32_t s0 = (sw[0] >> sh) & 0xffffu, s2 = (sw[1] >> sh) & 0xffffu, s4 = (sw[2] >> sh) & 0xffffu;
        const uint32_t a0 = q >= 2 ? ((s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) : (s0 & 0x3f3fu);
        const uint32_t a1 = q >= 2 ? (((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) : (s2 & 0x3f3fu);
        const float dx = __half2float(__ushort_as_half((unsigned short) (uint32_t(r.hdr.x) & 0xffffu)));
        const float dy = __half2float(__ushort_as_half((unsigned short) (uint32_t(r.hdr.x) >> 16)));
        s[0] = dx * float(a0 & 0xffu); s[1] = dx * float(a0 >> 8);
        m[0] = -dy * float(a1 & 0xffu); m[1] = -dy * float(a1 >> 8);
        (void) h;
    }
};
struct DQ6 {   // Q6_K (210 B): a scale per 16 weights, applied to the integer sums
    static constexpr int BYTES = 210; static constexpr bool KM = false, KH = true;
    __device__ __forceinline__ static void load(const uint8_t* b, int q, Raw& r) {
        const int hh = q >> 1;
        r.a[0] = *(const int4*) (b + 64 * hh); r.a[1] = *(const int4*) (b + 64 * hh + 16);
        r.a[2] = *(const int4*) (b + 64 * hh + 32); r.a[3] = *(const int4*) (b + 64 * hh + 48);
        r.a[4] = *(const int4*) (b + 128 + 32 * hh); r.a[5] = *(const int4*) (b + 144 + 32 * hh);
        r.hdr.x = *(const int*) (b + 192 + 4 * q);          // the four scales of units 2q, 2q + 1
        r.hdr.y = *(const uint16_t*) (b + 208);
    }
    __device__ __forceinline__ static void decode(const Raw& r, int q, int (&w)[16], float (&s)[2], float (&m)[2], int (&h)[2]) {
        const int i4 = 4 * (q & 1);
        const int ql[16] = {r.a[0].x, r.a[0].y, r.a[0].z, r.a[0].w, r.a[1].x, r.a[1].y, r.a[1].z, r.a[1].w,
                            r.a[2].x, r.a[2].y, r.a[2].z, r.a[2].w, r.a[3].x, r.a[3].y, r.a[3].z, r.a[3].w};
        const int qh[8] = {r.a[4].x, r.a[4].y, r.a[4].z, r.a[4].w, r.a[5].x, r.a[5].y, r.a[5].z, r.a[5].w};
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int v = ((ql[8 * a + k] >> i4) & 0x0f0f0f0f) | ((((qh[k] >> (2 * a)) >> i4) << 4) & 0x30303030);
                w[8 * a + k] = ((v | int(0x80808080)) - 0x20202020) ^ int(0x80808080);   // bytes 0..63 minus 32
            }
        s[0] = s[1] = __half2float(__ushort_as_half((unsigned short) r.hdr.y));
        h[0] = r.hdr.x & 0xffff; h[1] = int(uint32_t(r.hdr.x) >> 16);
        (void) m;
    }
};
struct DQ8 {   // Q8_0: 8 blocks of 34 B a step
    static constexpr int BYTES = 272; static constexpr bool KM = false, KH = false;
    __device__ __forceinline__ static void load(const uint8_t* b, int q, Raw& r) {
        const uint8_t* p = b + 68 * q;
        r.hdr.x = *(const uint16_t*) p; r.hdr.y = *(const uint16_t*) (p + 34);
        r.a[0] = *(const int4*) (p + 2); r.a[1] = *(const int4*) (p + 18);
        r.a[2] = *(const int4*) (p + 36); r.a[3] = *(const int4*) (p + 52);
    }
    __device__ __forceinline__ static void decode(const Raw& r, int, int (&w)[16], float (&s)[2], float (&m)[2], int (&h)[2]) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { w[4 * i] = r.a[i].x; w[4 * i + 1] = r.a[i].y; w[4 * i + 2] = r.a[i].z; w[4 * i + 3] = r.a[i].w; }
        s[0] = __half2float(__ushort_as_half((unsigned short) r.hdr.x));
        s[1] = __half2float(__ushort_as_half((unsigned short) r.hdr.y));
        (void) m; (void) h;
    }
};

// A block is 4 wavefronts on one tile of 64 weight rows x C window rows (C = 32 or 16); wavefront q takes the q-th quarter of
// the row (a K split), so a wavefront stages and multiplies its own 64-weight steps and never waits for the others before the
// final sum.  Two blocks fit a CU (LDS and VGPRs): the second one hides the first one's memory and LDS latencies.  A lane holds
// 8 weight rows x C / 8 window rows: 32 dot products per three 16-byte LDS reads.
template <class D, int TN>
struct Lds {
    static constexpr int C = 8 * TN, SU = D::KH ? 4 : 2;   // scale units of a step (Q6_K: one per 16 weights)
    struct Wave { int4 w[16][16]; int x[16][C]; float sw[SU][64]; float dx[2][32]; float mw[D::KM ? 2 : 1][64]; float bx[D::KM ? 2 : 1][32]; };
    union { Wave v[4]; float part[3][64][C]; };
};
__device__ __forceinline__ void wave_fence() { __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront"); }

template <class D, int TN>
__launch_bounds__(256, 2)
__global__ void tile_kernel(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_in,
                            int n_out, int ncols) {
    using L = Lds<D, TN>;
    constexpr int C = L::C, TM = 8, SU = L::SU, SD = 16 / SU;
    __shared__ __align__(16) L ls;
    const int tid = int(threadIdx.x), l64 = tid & 63, wv = tid >> 6, tr = l64 & 7, tc = l64 >> 3;
    auto& s = ls.v[wv];
    const int row0 = int(blockIdx.x) * 64, c0 = int(blockIdx.y) * C, sbs = n_in / 256, xb = n_in / Q8K, np = n_in / 256;   // np: steps a wavefront
    const int rw = row0 + l64 < n_out ? row0 + l64 : n_out - 1;
    const uint8_t* wr = w + size_t(rw) * sbs * D::BYTES;
    const int xc = c0 + (l64 & 31), xu = l64 >> 5;   // the column and unit this lane stages
    const bool xl = (l64 & 31) < C && xc < ncols;
    const Q81Block* xr = x + size_t(xl ? xc : 0) * xb + xu;
    Raw r; int4 a0, a1; int ads;
    auto fetch = [&](int p) {   // step p of this wavefront: units 2p, 2p + 1 counted from its quarter of the row
        const int pp = wv * np + p;
        D::load(wr + size_t(pp >> 2) * D::BYTES, pp & 3, r);
        const Q81Block* b = xr + 2 * pp;
        ads = *(const int*) b; a0 = *(const int4*) b->qs; a1 = *(const int4*) (b->qs + 16);
    };
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    fetch(0);
    for (int p = 0; p < np; ++p) {
        {
            int v[16], h[2] = {0, 0}; float sc[2], m[2] = {0.0f, 0.0f};
            D::decode(r, (wv * np + p) & 3, v, sc, m, h);
#pragma unroll
            for (int d = 0; d < 16; ++d) reinterpret_cast<int*>(s.w[d])[l64] = v[d];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if constexpr (D::KH) {
                    s.sw[2 * i][l64] = sc[i] * float(int(int8_t(h[i] & 0xff)));
                    s.sw[2 * i + 1][l64] = sc[i] * float(int(int8_t((h[i] >> 8) & 0xff)));
                } else s.sw[i][l64] = sc[i];
                if constexpr (D::KM) s.mw[i][l64] = m[i];
            }
            const int e[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float d = xl ? __half2float(__ushort_as_half((unsigned short) (uint32_t(ads) & 0xffffu))) : 0.0f;
            int b = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if ((l64 & 31) < C) s.x[8 * xu + j][l64 & 31] = e[j];
                if constexpr (D::KM) b = STRATA_DP4A(0x01010101, e[j], b);
            }
            s.dx[xu][l64 & 31] = d;
            if constexpr (D::KM) s.bx[xu][l64 & 31] = d * float(b);
        }
        if (p + 1 < np) fetch(p + 1);
        wave_fence();
#pragma unroll 1
        for (int u = 0; u < SU; ++u) {   // (not unrolled: the scheduler would hoist the next unit's reads and spill)
            int t[TM][TN];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) t[i][j] = 0;
#pragma unroll
            for (int d = 0; d < SD; ++d) {
                const int4 w0 = s.w[SD * u + d][2 * tr], w1 = s.w[SD * u + d][2 * tr + 1];
                const int wa[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                int xa[TN];
                if constexpr (TN == 4) {
                    const int4 xv = *reinterpret_cast<const int4*>(&s.x[SD * u + d][4 * tc]);
                    xa[0] = xv.x; xa[1] = xv.y; xa[2] = xv.z; xa[3] = xv.w;
                } else {
                    const int2 xv = *reinterpret_cast<const int2*>(&s.x[SD * u + d][2 * tc]);
                    xa[0] = xv.x; xa[1] = xv.y;
                }
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j) t[i][j] = STRATA_DP4A(wa[i], xa[j], t[i][j]);
            }
            const int un = SU == 4 ? u >> 1 : u;
            const float4 s0 = *reinterpret_cast<const float4*>(&s.sw[u][8 * tr]), s1 = *reinterpret_cast<const float4*>(&s.sw[u][8 * tr + 4]);
            const float sc[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
            float dx[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) dx[j] = s.dx[un][TN * tc + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(float(t[i][j]) * dx[j], sc[i], acc[i][j]);
            if constexpr (D::KM) {
                const float4 m0 = *reinterpret_cast<const float4*>(&s.mw[un][8 * tr]), m1 = *reinterpret_cast<const float4*>(&s.mw[un][8 * tr + 4]);
                const float m[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
                float bx[TN];
#pragma unroll
                for (int j = 0; j < TN; ++j) bx[j] = s.bx[un][TN * tc + j];
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(m[i], bx[j], acc[i][j]);
            }
        }
        wave_fence();
    }
    __syncthreads();   // the staging area is free: the wavefronts' quarter sums go through it
    if (wv > 0) {
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) ls.part[wv - 1][8 * tr + i][TN * tc + j] = acc[i][j];
    }
    __syncthreads();
    if (wv == 0) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int c = c0 + TN * tc + j;
            float v[8];
#pragma unroll
            for (int i = 0; i < TM; ++i)
                v[i] = (acc[i][j] + ls.part[0][8 * tr + i][TN * tc + j]) + (ls.part[1][8 * tr + i][TN * tc + j] + ls.part[2][8 * tr + i][TN * tc + j]);
            if (c < ncols && row0 + 8 * tr + 7 < n_out) {   // n_out is a multiple of 8
                float* o = y + size_t(c) * n_out + row0 + 8 * tr;
                *reinterpret_cast<float4*>(o) = make_float4(v[0], v[1], v[2], v[3]);
                *reinterpret_cast<float4*>(o + 4) = make_float4(v[4], v[5], v[6], v[7]);
            }
        }
    }
}

template <class D>
void dense_launch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t st) {
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* xb = static_cast<const Q81Block*>(x);
    const unsigned gr = unsigned((n_out + 63) / 64);
    if (ncols > 16) tile_kernel<D, 4><<<dim3(gr, unsigned((ncols + 31) / 32)), 256, 0, st>>>(wb, xb, y, n_in, n_out, ncols);
    else tile_kernel<D, 2><<<dim3(gr, 1), 256, 0, st>>>(wb, xb, y, n_in, n_out, ncols);
}

// ---------------------------------------------------------------- the hyper-connection read
constexpr int HN = 2048, HS = 4, HD = HN * HS, HLR = 256;   // q4_lite: n_embd, streams, their product, the low rank
constexpr int HKS = 512, HSL = HD / HKS;                    // the down projection's K slices (16 of 512)

__device__ __forceinline__ float sig(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ void bf8(const uint4& v, float (&f)[8]) {   // 8 bf16 -> fp32
    const uint32_t d[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) { f[2 * i] = __uint_as_float(d[i] << 16); f[2 * i + 1] = __uint_as_float(d[i] & 0xffff0000u); }
}

// block (window row t, stream c): r = R + bo * 2 sigmoid(inj / 4) (written back), rs = rsqrt(mean(r^2) + eps), xn = r * w_norm * rs
__launch_bounds__(256)
__global__ void hc_norm_kernel(const float* __restrict__ R, float* R_out, const float* __restrict__ bo, const float* __restrict__ inj,
                               const float* __restrict__ wn, float eps, float* __restrict__ rs, float* __restrict__ xn, int64_t r_stride,
                               bool apply) {
    __shared__ float part[256];
    const int c = int(blockIdx.x), t = int(blockIdx.y), tid = int(threadIdx.x);
    const float* r0 = R + size_t(t) * r_stride + c * HN;
    const float gw = apply ? 2.0f * sig(inj[t * HS + c] / float(HS)) : 0.0f;
    float4 r[2];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int d = 4 * tid + 1024 * i;
        r[i] = *reinterpret_cast<const float4*>(r0 + d);
        if (apply) {
            const float4 b = *reinterpret_cast<const float4*>(bo + size_t(t) * HN + d);
            r[i].x = fmaf(b.x, gw, r[i].x); r[i].y = fmaf(b.y, gw, r[i].y); r[i].z = fmaf(b.z, gw, r[i].z); r[i].w = fmaf(b.w, gw, r[i].w);
            *reinterpret_cast<float4*>(R_out + size_t(t) * r_stride + c * HN + d) = r[i];
        }
        ss += r[i].x * r[i].x + r[i].y * r[i].y + r[i].z * r[i].z + r[i].w * r[i].w;
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) ss += __shfl_xor(ss, o, 64);
    if ((tid & 63) == 0) part[tid >> 6] = ss;
    __syncthreads();
    const float s = rsqrtf(((part[0] + part[1]) + (part[2] + part[3])) / float(HN) + eps);
    if (tid == 0) rs[t * HS + c] = s;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int d = 4 * tid + 1024 * i;
        const float4 g = *reinterpret_cast<const float4*>(wn + c * HN + d);
        *reinterpret_cast<float4*>(xn + size_t(t) * HD + c * HN + d) = make_float4(r[i].x * g.x * s, r[i].y * g.y * s, r[i].z * g.z * s, r[i].w * g.w * s);
    }
}

// The same wave-local tile for bf16 weight rows x fp32 window rows: wavefront `wv` multiplies `steps` steps of 16 values from k0
template <int TN> struct HcLds { struct Wave { float4 w[16][16]; float x[16][8 * TN]; }; union { Wave v[4]; float part[3][64][8 * TN]; }; };

template <int TN, class RowW>
__device__ __forceinline__ void hc_tile(typename HcLds<TN>::Wave& s, RowW row_w, const float* x, int64_t xs, int k0, int steps, int c0,
                                        int ncols, float (&acc)[8][TN]) {
    constexpr int C = 8 * TN;
    const int l64 = int(threadIdx.x) & 63, tr = l64 & 7, tc = l64 >> 3, xc = c0 + (l64 & 31), xh = l64 >> 5;
    const uint16_t* wr = row_w(l64) + k0;
    const bool xl = (l64 & 31) < C && xc < ncols;
    const float* xr = x + size_t(xl ? xc : 0) * xs + k0 + 8 * xh;
    uint4 w0, w1; float4 a0, a1;
    auto fetch = [&](int st) {
        w0 = *reinterpret_cast<const uint4*>(wr + 16 * st); w1 = *reinterpret_cast<const uint4*>(wr + 16 * st + 8);
        a0 = *reinterpret_cast<const float4*>(xr + 16 * st); a1 = *reinterpret_cast<const float4*>(xr + 16 * st + 4);
    };
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    fetch(0);
    for (int st = 0; st < steps; ++st) {
        float f[8], g[8]; bf8(w0, f); bf8(w1, g);
        const float e[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            reinterpret_cast<float*>(s.w[i])[l64] = f[i]; reinterpret_cast<float*>(s.w[8 + i])[l64] = g[i];
            if ((l64 & 31) < C) s.x[8 * xh + i][l64 & 31] = e[i];
        }
        if (st + 1 < steps) fetch(st + 1);
        wave_fence();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float4 p = s.w[k][2 * tr], q = s.w[k][2 * tr + 1];
            const float wa[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
            float v[TN];
            if constexpr (TN == 4) { const float4 t = *reinterpret_cast<const float4*>(&s.x[k][4 * tc]); v[0] = t.x; v[1] = t.y; v[2] = t.z; v[3] = t.w; }
            else { const float2 t = *reinterpret_cast<const float2*>(&s.x[k][2 * tc]); v[0] = t.x; v[1] = t.y; }
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(wa[i], v[j], acc[i][j]);
        }
        wave_fence();
    }
}
// the wavefronts' K quarters summed into wavefront 0's accumulators
template <int TN>
__device__ __forceinline__ void hc_quarters(HcLds<TN>& ls, float (&acc)[8][TN]) {
    const int l64 = int(threadIdx.x) & 63, wv = int(threadIdx.x) >> 6, tr = l64 & 7, tc = l64 >> 3;
    __syncthreads();
    if (wv > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) ls.part[wv - 1][8 * tr + i][TN * tc + j] = acc[i][j];
    }
    __syncthreads();
    if (wv == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j)
                acc[i][j] = (acc[i][j] + ls.part[0][8 * tr + i][TN * tc + j]) + (ls.part[1][8 * tr + i][TN * tc + j] + ls.part[2][8 * tr + i][TN * tc + j]);
    }
}

// part[slice][window row][256]: 256 weight rows of `dim` values (the down projection, 8192; the router, 2048), one K slice of 512
template <int TN>
__launch_bounds__(256, 2)
__global__ void hc_down_kernel(const uint16_t* __restrict__ wd, const float* __restrict__ xn, float* __restrict__ part, int ncols, int dim) {
    __shared__ __align__(16) HcLds<TN> ls;
    const int rb = int(blockIdx.x), sl = int(blockIdx.z), c0 = int(blockIdx.y) * 8 * TN;
    const int tid = int(threadIdx.x), l64 = tid & 63, wv = tid >> 6, tr = l64 & 7, tc = l64 >> 3;
    float acc[8][TN];
    hc_tile<TN>(ls.v[wv], [&](int r) { return wd + size_t(64 * rb + r) * dim; }, xn, dim, sl * HKS + wv * (HKS / 4), HKS / 64, c0, ncols, acc);
    hc_quarters<TN>(ls, acc);
    if (wv != 0) return;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int c = c0 + TN * tc + j;
        if (c >= ncols) continue;
        float* p = part + (size_t(sl) * ncols + c) * HLR + 64 * rb + 8 * tr;
        *reinterpret_cast<float4*>(p) = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
        *reinterpret_cast<float4*>(p + 4) = make_float4(acc[4][j], acc[5][j], acc[6][j], acc[7][j]);
    }
}
// one block a window row: lo = silu(sum of the slices / 4), and the row's 4 inject products (4 bf16 rows of 8192)
__launch_bounds__(256)
__global__ void hc_down_sum_kernel(const float* __restrict__ part, const uint16_t* __restrict__ wi, const float* __restrict__ xn,
                                   float* __restrict__ lo, float* __restrict__ inj_out, int ncols) {
    __shared__ float ip[4][HS];
    const int t = int(blockIdx.x), i = int(threadIdx.x);
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < HSL; ++k) s += part[(size_t(k) * ncols + t) * HLR + i];
    const float x = s / float(HS);
    lo[t * HLR + i] = x / (1.0f + __expf(-x));
    if (wi == nullptr) return;
    float e[HS] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int q = 0; q < HD / 2048; ++q) {
        const float4 a = *reinterpret_cast<const float4*>(xn + size_t(t) * HD + 2048 * q + 8 * i), b = *reinterpret_cast<const float4*>(xn + size_t(t) * HD + 2048 * q + 8 * i + 4);
#pragma unroll
        for (int c = 0; c < HS; ++c) {
            float f[8]; bf8(*reinterpret_cast<const uint4*>(wi + size_t(c) * HD + 2048 * q + 8 * i), f);
            e[c] += (f[0] * a.x + f[1] * a.y + f[2] * a.z + f[3] * a.w) + (f[4] * b.x + f[5] * b.y + f[6] * b.z + f[7] * b.w);
        }
    }
#pragma unroll
    for (int c = 0; c < HS; ++c) {
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) e[c] += __shfl_xor(e[c], o, 64);
        if ((i & 63) == 0) ip[i >> 6][c] = e[c];
    }
    __syncthreads();
    if (i < HS) inj_out[t * HS + i] = (ip[0][i] + ip[1][i]) + (ip[2][i] + ip[3][i]);
}
// one block a window row: the router's logits (the sum of its slices) and the shared expert's gate product (one bf16 row of 2048)
__launch_bounds__(256)
__global__ void router_sum_kernel(const float* __restrict__ part, const uint16_t* __restrict__ wg, const float* __restrict__ x, float* __restrict__ logits,
                                  float* __restrict__ sg, int ncols) {
    __shared__ float gp[4];
    const int t = int(blockIdx.x), i = int(threadIdx.x);
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < HN / HKS; ++k) s += part[(size_t(k) * ncols + t) * HLR + i];
    logits[t * HLR + i] = s;
    if (wg == nullptr) return;
    const float4 a = *reinterpret_cast<const float4*>(x + size_t(t) * HN + 8 * i), b = *reinterpret_cast<const float4*>(x + size_t(t) * HN + 8 * i + 4);
    float f[8]; bf8(*reinterpret_cast<const uint4*>(wg + 8 * i), f);
    float e = (f[0] * a.x + f[1] * a.y + f[2] * a.z + f[3] * a.w) + (f[4] * b.x + f[5] * b.y + f[6] * b.z + f[7] * b.w);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) e += __shfl_xor(e, o, 64);
    if ((i & 63) == 0) gp[i >> 6] = e;
    __syncthreads();
    if (i == 0) sg[t] = (gp[0] + gp[1]) + (gp[2] + gp[3]);
}
// 16 columns of `mixed` x C window rows: tile row r is stream r & 3 of column r >> 2, so a lane's 8 rows are the 4 streams of two
// columns and it finishes `mixed` itself
template <int TN>
__launch_bounds__(256, 2)
__global__ void hc_up_kernel(const uint16_t* __restrict__ wu, const float* __restrict__ lo, const float* __restrict__ xn, float* __restrict__ mixed,
                             int ncols) {
    __shared__ __align__(16) HcLds<TN> ls;
    const int d0 = int(blockIdx.x) * 16, c0 = int(blockIdx.y) * 8 * TN;
    const int tid = int(threadIdx.x), l64 = tid & 63, wv = tid >> 6, tr = l64 & 7, tc = l64 >> 3;
    float acc[8][TN];
    hc_tile<TN>(ls.v[wv], [&](int r) { return wu + size_t((r & 3) * HN + d0 + (r >> 2)) * HLR; }, lo, HLR, wv * (HLR / 4), HLR / 64, c0, ncols, acc);
    hc_quarters<TN>(ls, acc);
    if (wv != 0) return;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int c = c0 + TN * tc + j;
        if (c >= ncols) continue;
#pragma unroll
        for (int d = 0; d < 2; ++d) {
            float v = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) v += xn[size_t(c) * HD + i * HN + d0 + 2 * tr + d] * sig(acc[4 * d + i][j]);
            mixed[size_t(c) * HN + d0 + 2 * tr + d] = v / float(HS);
        }
    }
}

// y[t][row] = bf16 rows (n_out) . fp32 window rows, the whole row in one block (a K quarter a wavefront): the PLE key / value, the K / V and the
// indexer projections
template <int TN>
__launch_bounds__(256, 2)
__global__ void bf16_tile_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w, float* __restrict__ y, int64_t ldy, int n_in,
                                 int n_out, int ncols) {
    __shared__ __align__(16) HcLds<TN> ls;
    const int row0 = int(blockIdx.x) * 64, c0 = int(blockIdx.y) * 8 * TN;
    const int tid = int(threadIdx.x), l64 = tid & 63, wv = tid >> 6, tr = l64 & 7, tc = l64 >> 3;
    float acc[8][TN];
    hc_tile<TN>(ls.v[wv], [&](int r) { return w + size_t(row0 + r) * n_in; }, x, ldx, wv * (n_in / 4), n_in / 64, c0, ncols, acc);
    hc_quarters<TN>(ls, acc);
    if (wv != 0) return;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int c = c0 + TN * tc + j;
        if (c >= ncols) continue;
        float* p = y + size_t(c) * ldy + row0 + 8 * tr;
        *reinterpret_cast<float4*>(p) = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
        *reinterpret_cast<float4*>(p + 4) = make_float4(acc[4][j], acc[5][j], acc[6][j], acc[7][j]);
    }
}

float* g_hc_part = nullptr;   // the K slices' partial sums (1 MiB at 64 rows): allocated at start (gfx906_wide_init), never in a graph capture
void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "gfx906 wide window, %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
}  // namespace

bool gfx906_wide_mmvq(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    static const int mn = env_min_t("STRATA_GFX906_WIDE_DENSE", "STRATA_GFX906_WIDE_DENSE_MIN_T");
    if (ncols < mn || ncols > 64 || n_in < 256 || n_in % 256 != 0 || n_out < 64 || n_out % 8 != 0) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    switch (type) {
        case 8: dense_launch<DQ8>(w, x, y, n_in, n_out, ncols, st); break;
        case 12: dense_launch<DKq<false>>(w, x, y, n_in, n_out, ncols, st); break;
        case 13: dense_launch<DKq<true>>(w, x, y, n_in, n_out, ncols, st); break;
        case 14: dense_launch<DQ6>(w, x, y, n_in, n_out, ncols, st); break;
        case 23: dense_launch<DIq4xs>(w, x, y, n_in, n_out, ncols, st); break;
        default: return false;
    }
    check_launch("dense");
    return true;
}

bool gfx906_wide_bf16(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out, int T, void* stream) {
    static const int mn = env_min_t("STRATA_GFX906_WIDE_BF16", "STRATA_GFX906_WIDE_BF16_MIN_T");
    if (T < mn || T > 64 || n_in < 256 || n_in % 64 != 0 || n_out < 128 || n_out % 64 != 0) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    const dim3 g((unsigned) (n_out / 64), T > 16 ? (unsigned) ((T + 31) / 32) : 1u);
    if (T > 16) bf16_tile_kernel<4><<<g, 256, 0, st>>>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, T);
    else bf16_tile_kernel<2><<<g, 256, 0, st>>>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, T);
    check_launch("bf16 projection");
    return true;
}

bool gfx906_wide_router(const float* x, const uint16_t* w, float* logits, const uint16_t* w_gate, float* gate, int n_in, int n_out, int T, void* stream) {
    static const int mn = env_min_t("STRATA_GFX906_WIDE_ROUTER", "STRATA_GFX906_WIDE_ROUTER_MIN_T");
    if (T < mn || T > 64 || n_in != HN || n_out != HLR || g_hc_part == nullptr) return false;
    const auto st = static_cast<cudaStream_t>(stream);   // (the hyper-connection reads' stream: they share the partial sums' buffer)
    const dim3 gd(HLR / 64, T > 16 ? (unsigned) ((T + 31) / 32) : 1u, HN / HKS);
    if (T > 16) hc_down_kernel<4><<<gd, 256, 0, st>>>(w, x, g_hc_part, T, HN);
    else hc_down_kernel<2><<<gd, 256, 0, st>>>(w, x, g_hc_part, T, HN);
    router_sum_kernel<<<(unsigned) T, 256, 0, st>>>(g_hc_part, gate != nullptr ? w_gate : nullptr, x, logits, gate, T);
    check_launch("router");
    return true;
}

void gfx906_wide_init() {
    if (g_hc_part != nullptr || kWindowMaxT <= 8 || env_min_t("STRATA_GFX906_WIDE_HC", "STRATA_GFX906_WIDE_HC_MIN_T") > kWindowMaxT) return;
    if (cudaMalloc((void**) &g_hc_part, size_t(HSL) * kWindowMaxT * HLR * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        g_hc_part = nullptr;
        std::fprintf(stderr, "gfx906 wide window: no VRAM for the hyper-connection sums, the narrow read is kept\n");
    }
}

bool gfx906_wide_hc_read(const FusedGrArgs* a, int T, float* xn, void* stream, bool* q8_done) {
    static const int mn = env_min_t("STRATA_GFX906_WIDE_HC", "STRATA_GFX906_WIDE_HC_MIN_T");
    if (T < mn || T > 64 || a[0].w_down == nullptr || a[0].w_up == nullptr || a[0].q8_down != nullptr || a[0].s_down != nullptr ||
        a[0].s_up != nullptr) return false;
    const FusedGrArgs& z = a[0];
    const ptrdiff_t rst = a[1].R - z.R;
    for (int t = 0; t < T; ++t) {   // one conversation's window: every per-row buffer is one array
        const FusedGrArgs& b = a[t];
        if (b.R != z.R + t * rst || b.R_out != z.R_out + t * rst || b.apply != z.apply || b.w_norm != z.w_norm || b.w_down != z.w_down || b.w_up != z.w_up ||
            b.w_inject != z.w_inject || b.lo != z.lo + t * HLR || b.rs != z.rs + t * HS || b.mixed != z.mixed + (ptrdiff_t) t * HN ||
            (z.w_inject != nullptr && b.inject_out != z.inject_out + t * HS) ||
            (z.apply && (b.bo_prev != z.bo_prev + (ptrdiff_t) t * HN || b.inj_prev != z.inj_prev + t * HS)) ||
            (z.q8_mixed != nullptr && b.q8_mixed != z.q8_mixed + (ptrdiff_t) t * (HN / 32) * 36)) return false;
    }
    float* const part = g_hc_part;
    if (part == nullptr) return false;
    const auto st = static_cast<cudaStream_t>(stream);
    hc_norm_kernel<<<dim3(HS, (unsigned) T), 256, 0, st>>>(z.R, z.R_out, z.bo_prev, z.inj_prev, z.w_norm, z.eps, z.rs, xn, (int64_t) rst, z.apply);
    const unsigned gc = T > 16 ? (unsigned) ((T + 31) / 32) : 1u;
    const dim3 gd(HLR / 64, gc, HSL), gu(HN / 16, gc);
    if (T > 16) hc_down_kernel<4><<<gd, 256, 0, st>>>(z.w_down, xn, part, T, HD);
    else hc_down_kernel<2><<<gd, 256, 0, st>>>(z.w_down, xn, part, T, HD);
    hc_down_sum_kernel<<<(unsigned) T, 256, 0, st>>>(part, z.w_inject, xn, z.lo, z.inject_out, T);   // (no inject rows: the final mixer)
    if (T > 16) hc_up_kernel<4><<<gu, 256, 0, st>>>(z.w_up, z.lo, xn, z.mixed, T);
    else hc_up_kernel<2><<<gu, 256, 0, st>>>(z.w_up, z.lo, xn, z.mixed, T);
    check_launch("hyper-connection read");
    if (z.q8_mixed != nullptr) native_quantize_q8_1(z.mixed, z.q8_mixed, HN, T, stream);
    *q8_done = z.q8_mixed != nullptr;
    return true;
}
}  // namespace strata::kernels
#else
namespace strata::kernels {
void gfx906_wide_init() {}
bool gfx906_wide_bf16(const float*, int64_t, const uint16_t*, float*, int64_t, int64_t, int64_t, int, void*) { return false; }
bool gfx906_wide_router(const float*, const uint16_t*, float*, const uint16_t*, float*, int, int, int, void*) { return false; }
bool gfx906_wide_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool gfx906_wide_hc_read(const FusedGrArgs*, int, float*, void*, bool*) { return false; }
}  // namespace strata::kernels
#endif
