// ncx_expert_grouped_r2.inc - RDNA2 (gfx103x: v_dot4_i32_i8, no WMMA) grouped prefill experts. Included by ncx_expert_grouped.inc (HIP only).
//
// On RDNA2 the prefill ran the per-pair int8 kernels (sm86q::launch_pairs_q): every (token, expert) pair decoded the expert's weights again.
// These kernels take the work items of k_group_pairs_t (up to R2_GPC pairs of ONE expert), decode each 8-weight chunk ONCE and multiply it
// with every token of the item: the activations of the item's tokens sit in LDS, the products run on sdot4 into int32 accumulators. The numerics are the per-pair int8 path's (sm86q, expert_i8 = 2): activations
// quantised per (token, 128 values) into two int8 planes (q = hi * 256 + lo), exact int8 weights, the weight scale applied per 32 (MXFP4) or
// 64 (S3_K / E8P) weights, the activation scale per 128.
#pragma once

#ifndef R2_GPC
#define R2_GPC 16  // pairs per work item (token rows held in registers per thread)
#endif

template <int C>
__device__ __forceinline__ void r2_dec(const SbRaw& r, const uint32_t* lut, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == DC_MX) {
        w0 = (uint32_t)sm86q::mx4_i8(r.a);
        w1 = (uint32_t)sm86q::mx4_i8(r.a >> 16);
    } else if constexpr (C == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        w0 = neg_bytes(r.b, sign_mask4(sg & 0xFu));
        w1 = neg_bytes(r.c, sign_mask4((sg >> 4) & 0xFu));
    } else {
        w0 = lut[(r.a & 0xFFu) | ((r.b & 0xFu) << 8)];
        w1 = lut[((r.a >> 8) & 0xFFu) | ((r.b >> 4) << 8)];
    }
}
template <int C>
__device__ __forceinline__ float r2_wscale(const SbRaw& r) { return C == DC_E8P ? r.eff : 0.5f * r.eff; }  // MXFP4 / S3_K ints are 2x the value

// latent quantisation once per token (variant 0 plain, 1 with the H-transform): zq[tok][var][plane][768], zs[tok][var][8]; grid ntok, 192 threads
__global__ void __launch_bounds__(192) k_r2_zq(const __nv_bfloat16* __restrict__ zb, int8_t* __restrict__ zq, float* __restrict__ zs) {
    const int tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v0[4];
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + warp * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v0[i] = __bfloat162float(zr[i]);
    #pragma unroll
    for (int var = 0; var < 2; ++var) {
        float v[4] = {v0[0], v0[1], v0[2], v0[3]};
        if (var) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        sm86q::quant128<true>(v, sc, wh, wl);
        int8_t* o = zq + ((size_t)tok * 2 + var) * 1536;
        *reinterpret_cast<uint32_t*>(o + warp * 128 + lane * 4) = wh;
        *reinterpret_cast<uint32_t*>(o + 768 + warp * 128 + lane * 4) = wl;
        if (lane == 0) zs[((size_t)tok * 2 + var) * 8 + warp] = sc;
    }
}

// relu^2 of the w1 outputs, H-transform when the second matrix is rotated, quantisation per 128 -> aq[p][plane][4096], as[p][32]; grid (4096 / 512, pairs), 128 threads
__global__ void __launch_bounds__(128) k_r2_act_q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl, const float* __restrict__ h,
                                                   float clamp_scale, int8_t* __restrict__ aq, float* __restrict__ asc) {
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = blockIdx.x * 4 + warp;
    const float4 hv = *reinterpret_cast<const float4*>(h + (size_t)p * 4096 + chunk * 128 + lane * 4);
    float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
    if (d.flags & 2) warp_fwht128(v, lane);
    float sc;
    uint32_t wh, wl;
    sm86q::quant128<true>(v, sc, wh, wl);
    int8_t* ap = aq + (size_t)p * 8192;
    *reinterpret_cast<uint32_t*>(ap + chunk * 128 + lane * 4) = wh;
    *reinterpret_cast<uint32_t*>(ap + 4096 + chunk * 128 + lane * 4) = wl;
    if (lane == 0) asc[(size_t)p * 32 + chunk] = sc;
}

// Weight-stationary layout (as the NVIDIA int8 grouped kernels): lane (g, t) owns rows g and g + 8 of the wave's 16 and chunks t, t+4, ... of every
// superblock; per weight-scale group the decoded words stay in registers and the token loop is innermost (scalar int accumulators); the
// partial sums over t are reduced once at the end. Weight loads keep the codecs' coalesced layout; the S3_K table is global.
template <int C>
__device__ __forceinline__ void r2g_sb(const uint8_t* __restrict__ base, int rows, int K, int row0, int sbi, int t, const uint32_t* __restrict__ lut,
                                       const uint8_t* e8p, const int8_t* xh, const int8_t* xl, int xs, int kloc, const float* xsc, int sblk, int cnt,
                                       float (&acc)[2][R2_GPC]) {
    SbRaw ra[8], rb[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        sb_load1(C, base, rows, K, row0, sbi, t + 4 * r, ra[r]);
        sb_load1(C, base, rows, K, row0 + 8, sbi, t + 4 * r, rb[r]);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) { sb_load2(C, ra[r], e8p); sb_load2(C, rb[r], e8p); }
    constexpr int SPG = (C == DC_MX) ? 1 : 2;  // steps (4 chunks each, one per t) per weight-scale group
    #pragma unroll
    for (int g0 = 0; g0 < 8; g0 += SPG) {
        uint32_t wa[2 * SPG], wb[2 * SPG];
        #pragma unroll
        for (int s = 0; s < SPG; ++s) { r2_dec<C>(ra[g0 + s], lut, wa[2 * s], wa[2 * s + 1]); r2_dec<C>(rb[g0 + s], lut, wb[2 * s], wb[2 * s + 1]); }
        const float fa = r2_wscale<C>(ra[g0]), fb = r2_wscale<C>(rb[g0]);
        const int b = sblk + (g0 >> 2);
        #pragma unroll
        for (int q = 0; q < R2_GPC; ++q) {
            if (q < cnt) {
                int cha = 0, cla = 0, chb = 0, clb = 0;
                #pragma unroll
                for (int s = 0; s < SPG; ++s) {
                    const int off = q * xs + kloc + 32 * (g0 + s) + 8 * t;
                    const int2 hv = *reinterpret_cast<const int2*>(xh + off);
                    const int2 lv = *reinterpret_cast<const int2*>(xl + off);
                    cha = __dp4a((int)wa[2 * s], hv.x, cha); cha = __dp4a((int)wa[2 * s + 1], hv.y, cha);
                    cla = __dp4a((int)wa[2 * s], lv.x, cla); cla = __dp4a((int)wa[2 * s + 1], lv.y, cla);
                    chb = __dp4a((int)wb[2 * s], hv.x, chb); chb = __dp4a((int)wb[2 * s + 1], hv.y, chb);
                    clb = __dp4a((int)wb[2 * s], lv.x, clb); clb = __dp4a((int)wb[2 * s + 1], lv.y, clb);
                }
                const float as = xsc[q * 8 + b];
                acc[0][q] = fmaf((float)(cha * 256 + cla), fa * as, acc[0][q]);
                acc[1][q] = fmaf((float)(chb * 256 + clb), fb * as, acc[1][q]);
            }
        }
    }
}

__device__ __forceinline__ void r2g_reduce_store(float (&acc)[2][R2_GPC], int t, int cnt, const int* __restrict__ order, int s0, int ROWS, int row0, float* __restrict__ out) {
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int q = 0; q < R2_GPC; ++q) {
            float v = acc[i][q];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            acc[i][q] = v;
        }
    #pragma unroll
    for (int q = 0; q < R2_GPC; ++q) {
        if ((q & 3) == t && q < cnt) {
            float* o = out + (size_t)order[s0 + q] * ROWS + row0;
            o[0] = acc[0][q];
            o[8] = acc[1][q];
        }
    }
}

__global__ void k_r2_lut_init(uint32_t* lut) { sm86q::init_s3_lut(lut); }

// W1: grid (4096 / 128, work items), 256 threads (8 waves x 16 rows)
__global__ void __launch_bounds__(256) k_r2g_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                                 const int* __restrict__ wl_c, const int* __restrict__ ng, const int8_t* __restrict__ zq, const float* __restrict__ zs,
                                                 const uint8_t* __restrict__ e8p, const uint32_t* __restrict__ lut, int K10, float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768, XS = 768 + 32;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) int8_t xh[R2_GPC * XS];
    __shared__ __align__(16) int8_t xl[R2_GPC * XS];
    __shared__ float xsc[R2_GPC * 8];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int var = d.flags & 1;
    for (int i = threadIdx.x; i < R2_GPC * 48; i += 256) {
        const int q = i / 48, c16 = i - q * 48;
        uint4 vh = make_uint4(0, 0, 0, 0), vl = vh;
        if (q < cnt) {
            const int8_t* zp = zq + ((size_t)(order[s0 + q] / K10) * 2 + var) * 1536 + c16 * 16;
            vh = *reinterpret_cast<const uint4*>(zp);
            vl = *reinterpret_cast<const uint4*>(zp + 768);
        }
        *reinterpret_cast<uint4*>(xh + q * XS + c16 * 16) = vh;
        *reinterpret_cast<uint4*>(xl + q * XS + c16 * 16) = vl;
    }
    for (int i = threadIdx.x; i < R2_GPC * 8; i += 256) {
        const int q = i >> 3, j = i & 7;
        xsc[i] = q < cnt ? zs[((size_t)(order[s0 + q] / K10) * 2 + var) * 8 + j] : 1.0f;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 128 + warp * 16 + g;
    float acc[2][R2_GPC];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int q = 0; q < R2_GPC; ++q) acc[i][q] = 0.f;
    #pragma unroll 1
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        if (d.c1 == DC_MX) r2g_sb<DC_MX>(d.base, ROWS, COLS, row0, sbi, t, lut, e8p, xh, xl, XS, sbi * 256, xsc, sbi * 2, cnt, acc);
        else if (d.c1 == DC_E8P) r2g_sb<DC_E8P>(d.base, ROWS, COLS, row0, sbi, t, lut, e8p, xh, xl, XS, sbi * 256, xsc, sbi * 2, cnt, acc);
        else r2g_sb<DC_S3>(d.base, ROWS, COLS, row0, sbi, t, lut, e8p, xh, xl, XS, sbi * 256, xsc, sbi * 2, cnt, acc);
    }
    r2g_reduce_store(acc, t, cnt, order, s0, ROWS, row0, h);
}

// W2: grid (768 / 128, work items), 256 threads; input staged in tiles of R2_KT2
template <int R2_KT2>
__global__ void __launch_bounds__(256) k_r2g_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                                 const int* __restrict__ wl_c, const int* __restrict__ ng, const int8_t* __restrict__ aq, const float* __restrict__ asc,
                                                 const uint8_t* __restrict__ e8p, const uint32_t* __restrict__ lut, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096, XS = R2_KT2 + 32, SBT = R2_KT2 / 256, C16 = R2_KT2 / 16;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) int8_t xh[R2_GPC * XS];
    __shared__ __align__(16) int8_t xl[R2_GPC * XS];
    __shared__ float xsc[R2_GPC * 8];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 128 + warp * 16 + g;
    float acc[2][R2_GPC];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int q = 0; q < R2_GPC; ++q) acc[i][q] = 0.f;
    #pragma unroll 1
    for (int kt = 0; kt < COLS / R2_KT2; ++kt) {
        __syncthreads();
        for (int i = threadIdx.x; i < R2_GPC * C16; i += 256) {
            const int q = i / C16, c16 = i - q * C16;
            uint4 vh = make_uint4(0, 0, 0, 0), vl = vh;
            if (q < cnt) {
                const int8_t* ap = aq + (size_t)order[s0 + q] * 8192 + kt * R2_KT2 + c16 * 16;
                vh = *reinterpret_cast<const uint4*>(ap);
                vl = *reinterpret_cast<const uint4*>(ap + 4096);
            }
            *reinterpret_cast<uint4*>(xh + q * XS + c16 * 16) = vh;
            *reinterpret_cast<uint4*>(xl + q * XS + c16 * 16) = vl;
        }
        for (int i = threadIdx.x; i < R2_GPC * 8; i += 256) {
            const int q = i >> 3, j = i & 7;
            xsc[i] = (q < cnt && j < SBT * 2) ? asc[(size_t)order[s0 + q] * 32 + kt * (SBT * 2) + j] : 1.0f;
        }
        __syncthreads();
        #pragma unroll 1
        for (int s = 0; s < SBT; ++s) {
            const int sbi = kt * SBT + s;
            if (d.c2 == DC_MX) r2g_sb<DC_MX>(base, ROWS, COLS, row0, sbi, t, lut, e8p, xh, xl, XS, s * 256, xsc, s * 2, cnt, acc);
            else if (d.c2 == DC_E8P) r2g_sb<DC_E8P>(base, ROWS, COLS, row0, sbi, t, lut, e8p, xh, xl, XS, s * 256, xsc, s * 2, cnt, acc);
            else r2g_sb<DC_S3>(base, ROWS, COLS, row0, sbi, t, lut, e8p, xh, xl, XS, s * 256, xsc, s * 2, cnt, acc);
        }
    }
    r2g_reduce_store(acc, t, cnt, order, s0, ROWS, row0, y);
}
static uint32_t* g_r2_lut = nullptr;

static int8_t* g_r2_zq = nullptr;
static float* g_r2_zs = nullptr;
static int g_r2_zq_cap = 0;
static int g_r2_dev = -1;  // -1: decided on first use; 1: RDNA2 (gfx103x: sdot4, no WMMA)
static inline bool r2_device() {
    if (g_r2_dev < 0) {
        int dev = 0;
        cudaDeviceProp p{};
        g_r2_dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx103", 6) == 0) g_r2_dev = 1;
    }
    return g_r2_dev == 1;
}
static inline bool r2_enabled() {  // the sdot4 grouped experts, unless NCX_NO_R2
    static const bool no_r2 = std::getenv("NCX_NO_R2") != nullptr;
    return !no_r2 && r2_device();
}
