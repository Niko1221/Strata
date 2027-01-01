// ncx_s60_trunk.cuh - S8_K trunk GEMV of the decode step for sm_60 (Tesla P100), 1..8 activation rows.
// GP100 has no dp4a, and int8 -> float runs at a quarter of the FMA rate, so the float GEMV spends most of its issue slots converting weights.
// Here the activations are rounded once per call to 16 bits (one scale per 128 values), the weight bytes are split into 16-bit halves and
// every product is one 16 x 16 + 32 bit integer multiply-add (XMAD), which Pascal issues at full rate.
// Weights are biased to 0..255; 128 * sum(a) of each 16 columns is prepared with the activations and is the start value of the sum.
// |sum| <= 16 * 255 * 32767 < 2^31. One int -> float conversion per 16 weights.
// Opt-in: NCX_TRUNK_S16=1 (rounding differs from the FP32 kernels).
// Included from ncx_kernels.cu inside namespace ncx (uses warp_fwht128, act_relu2, cvt_out and WrArgs).
#pragma once
static int g_trunk_s16 = 0;
void set_trunk_s16(bool on) { g_trunk_s16 = on ? 1 : 0; }

namespace s60t {
struct XHead { int start; float scale; };   // per 16 columns: -128 * sum(a), scale of the 128 block
// out per row of K values: K/4 pairs {a0 | a2 << 16, a1 | a3 << 16} in groups of 16 columns: [even x4][odd x4]; head: K/16 entries
template <bool ACT>
__global__ void k_prep(const __nv_bfloat16* __restrict__ x, int K, int fwht, float cs, uint32_t* __restrict__ xp, XHead* __restrict__ xhd) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 600  // the bodies exist in the sm_60 image only
    const int m = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int ch = blockIdx.y * 8 + warp; ch < K / 128; ch += gridDim.y * 8) {
        const __nv_bfloat16* xr = x + (size_t)m * K + ch * 128 + lane * 4;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { const float f = __bfloat162float(xr[i]); v[i] = ACT ? act_relu2(f, cs) : f; }
        if (fwht) warp_fwht128(v, lane);
        float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const bool ok = mx > 1e-30f;        // an all-zero (or denormal) block stays zero instead of dividing by it
        const float inv = ok ? 32767.f / mx : 0.f, scale = ok ? mx / 32767.f : 0.f;
        int a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = max(-32767, min(32767, __float2int_rn(v[i] * inv)));
        int s = a[0] + a[1] + a[2] + a[3];
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        uint32_t* o16 = xp + (size_t)m * (K / 2) + ch * 64 + (lane >> 2) * 8;
        o16[lane & 3] = (uint32_t)(a[0] & 0xffff) | ((uint32_t)a[2] << 16);
        o16[4 + (lane & 3)] = (uint32_t)(a[1] & 0xffff) | ((uint32_t)a[3] << 16);
        if ((lane & 3) == 0) xhd[(size_t)m * (K / 16) + ch * 8 + (lane >> 2)] = {-128 * s, scale};
    }
#endif
}
__device__ __forceinline__ int s16l(uint32_t v) { return (int)(short)v; }
__device__ __forceinline__ int s16h(uint32_t v) { return (int)(short)(v >> 16); }
__device__ __forceinline__ int dot4(uint32_t we, uint32_t wo, uint32_t xe, uint32_t xo, int s) {
    s += s16l(we) * s16l(xe); s += s16h(we) * s16h(xe); s += s16l(wo) * s16l(xo); s += s16h(wo) * s16h(xo); return s;
}
template <int MT, int KT, int RW, typename OutT, bool WR = false>
__global__ void k_gemv(const int8_t* __restrict__ q, const float* __restrict__ sc, const uint32_t* __restrict__ xp, const XHead* __restrict__ xhd,
                       int N, OutT* __restrict__ y, WrArgs wr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ == 600  // the bodies exist in the sm_60 image only
    constexpr int NC = KT / 512;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * RW;
    if (row0 >= N) return;
    float acc[RW][MT];
    const int8_t* qr[RW]; const float* sr[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
        const int row = min(row0 + r, N - 1);
        qr[r] = q + (size_t)row * KT; sr[r] = sc + (size_t)row * (KT >> 6);
    }
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        uint4 we[RW], wo[RW]; float e[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            const uint4 w = *reinterpret_cast<const uint4*>(qr[r] + base);
            e[r] = sr[r][base >> 6];
            const uint32_t B = 0x80808080u, L = 0x00ff00ffu;
            we[r] = make_uint4((w.x ^ B) & L, (w.y ^ B) & L, (w.z ^ B) & L, (w.w ^ B) & L);
            wo[r] = make_uint4(((w.x ^ B) >> 8) & L, ((w.y ^ B) >> 8) & L, ((w.z ^ B) >> 8) & L, ((w.w ^ B) >> 8) & L);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint4* p = reinterpret_cast<const uint4*>(xp + (size_t)m * (KT / 2) + (base >> 1));
            const uint4 xe = p[0], xo = p[1];
            const XHead h = xhd[(size_t)m * (KT / 16) + (base >> 4)];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                int s = dot4(we[r].x, wo[r].x, xe.x, xo.x, h.start);
                s = dot4(we[r].y, wo[r].y, xe.y, xo.y, s);
                s = dot4(we[r].z, wo[r].z, xe.z, xo.z, s);
                s = dot4(we[r].w, wo[r].w, xe.w, xo.w, s);
                acc[r][m] = fmaf(e[r] * h.scale, (float)s, acc[r][m]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float a = acc[r][m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0 && row0 + r < N) {
                const int row = row0 + r;
                if constexpr (WR) {   // the residual write of k_gemv_q8f<WR>, same arithmetic
                    float u = __bfloat162float(__float2bfloat16_rn(a));
                    if (wr.extra) u += __bfloat162float(wr.extra[row]);
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        const float w = 2.0f * (1.0f / (1.0f + expf(-wr.wp[k])));
                        const float g = 1.0f - wr.mf + wr.mf * (1.0f / (1.0f + expf(-wr.rp[k])));
                        wr.streams[(size_t)k * N + row] = fmaf(wr.streams[(size_t)k * N + row], g, w * u);
                    }
                } else y[(size_t)m * N + row] = cvt_out<OutT>(a);
            }
        }
    }
#endif
}
// decode shapes: one row 2 weight rows per warp, windows 4
template <int KT, typename OutT>
static void launch_k(const int8_t* q, const float* sc, const uint32_t* xp, const XHead* h, int M, int N, OutT* y, cudaStream_t st) {
    for (int m0 = 0; m0 < M; m0 += 4) {
        const int mm = std::min(4, M - m0), rw = mm == 1 ? 2 : 4;
        const dim3 g((N + 8 * rw - 1) / (8 * rw));
        const uint32_t* p = xp + (size_t)m0 * (KT / 2);
        const XHead* hh = h + (size_t)m0 * (KT / 16);
        OutT* yy = y + (size_t)m0 * N;
        switch (mm) {
            case 1: k_gemv<1, KT, 2, OutT><<<g, 256, 0, st>>>(q, sc, p, hh, N, yy, WrArgs{}); break;
            case 2: k_gemv<2, KT, 4, OutT><<<g, 256, 0, st>>>(q, sc, p, hh, N, yy, WrArgs{}); break;
            case 3: k_gemv<3, KT, 4, OutT><<<g, 256, 0, st>>>(q, sc, p, hh, N, yy, WrArgs{}); break;
            default: k_gemv<4, KT, 4, OutT><<<g, 256, 0, st>>>(q, sc, p, hh, N, yy, WrArgs{});
        }
    }
}
static bool takes(int K) { return g_trunk_s16 && (K == 1536 || K == 3072 || K == 4096 || K == 6144 || K == 12288); }
// the prepared rows live in the caller's float [M][K] scratch: K / 2 words per row, then the heads of all rows (2.5 K of 4 K bytes per row)
static uint32_t* words(const float* xh) { return reinterpret_cast<uint32_t*>(const_cast<float*>(xh)); }
static XHead* heads(const float* xh, int M, int K) { return reinterpret_cast<XHead*>(words(xh) + (size_t)M * (K / 2)); }
static void prep(const __nv_bfloat16* x, int M, int K, bool fwht, bool act, float cs, float* xh, cudaStream_t st) {
    const dim3 g(M, K > 3072 ? 4 : 2);
    if (act) k_prep<true><<<g, 256, 0, st>>>(x, K, fwht ? 1 : 0, cs, words(xh), heads(xh, M, K));
    else k_prep<false><<<g, 256, 0, st>>>(x, K, fwht ? 1 : 0, cs, words(xh), heads(xh, M, K));
}
template <typename OutT>
static void gemv(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, OutT* y, cudaStream_t st) {
    const uint32_t* p = words(xh);
    const XHead* h = heads(xh, M, K);
    switch (K) {
        case 1536: launch_k<1536>(q, sc, p, h, M, N, y, st); break;
        case 3072: launch_k<3072>(q, sc, p, h, M, N, y, st); break;
        case 4096: launch_k<4096>(q, sc, p, h, M, N, y, st); break;
        case 6144: launch_k<6144>(q, sc, p, h, M, N, y, st); break;
        default: launch_k<12288>(q, sc, p, h, M, N, y, st);
    }
}
// scratch of the fused single-row calls: one row buffer per stream (the mixer branch runs on a second one)
static float* g_slots = nullptr;
static void init_slots() {   // at load, before the expert pool fills the card
    if (g_trunk_s16 && !g_slots && cudaMalloc(&g_slots, (size_t)8 * 12288 * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); g_slots = nullptr; }
}
static float* slot(cudaStream_t st) {   // nullptr: no scratch, the caller keeps the FP32 kernel
    static cudaStream_t key[8];
    static int n = 0;
    if (!g_slots) return nullptr;
    int i = 0;
    while (i < n && key[i] != st) ++i;
    if (i == 8) return nullptr;
    if (i == n) key[n++] = st;
    return g_slots + (size_t)i * 12288;
}
template <typename OutT>
static bool fused(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, OutT* y, const WrArgs* wr, cudaStream_t st) {
    if (!takes(K) || K == 12288) return false;
    float* xh = slot(st);
    if (!xh) return false;
    prep(x, 1, K, fwht, act, cs, xh, st);
    if (!wr) { gemv<OutT>(q, sc, xh, 1, N, K, y, st); return true; }
    const dim3 g((N + 15) / 16);
    const uint32_t* p = words(xh);
    const XHead* h = heads(xh, 1, K);
    switch (K) {
        case 1536: k_gemv<1, 1536, 2, OutT, true><<<g, 256, 0, st>>>(q, sc, p, h, N, y, *wr); break;
        case 3072: k_gemv<1, 3072, 2, OutT, true><<<g, 256, 0, st>>>(q, sc, p, h, N, y, *wr); break;
        case 4096: k_gemv<1, 4096, 2, OutT, true><<<g, 256, 0, st>>>(q, sc, p, h, N, y, *wr); break;
        default: k_gemv<1, 6144, 2, OutT, true><<<g, 256, 0, st>>>(q, sc, p, h, N, y, *wr);
    }
    return true;
}
}  // namespace s60t
