// ncx_expert_grouped_hip.inc - AMD prefill experts grouped by expert: f16 WMMA on RDNA3 / RDNA3.5 / RDNA4 (sp-hip lane), int8 sdot4 on RDNA2 (gfx103x). Included by ncx_expert_grouped.inc.
//
// The same plan as the TF32 mma.sync kernels (k_group_pairs sorts the pairs of a chunk by expert into work items of up to 16 pairs of ONE expert): one weight decode per
// expert and token group instead of one per (token, expert) pair. A 16-token activation tile is the A matrix (M = 16), 16 decoded weight rows are the B matrix, the
// result is the 16 x 16 float accumulator of v_wmma_f32_16x16x16_f16 (f16 inputs, f32 accumulation; weights = decoded value x scale rounded to f16, activations rounded to
// f16: 11 mantissa bits against TF32's 10).
//   gfx12 (RDNA4): A / B fragments are 8 halves per lane: lane l holds row (A) / column (B) l % 16 and k = 8 * (l / 16) .. +7; C: 8 floats, token m = 8 * (l / 16) + i, column l % 16.
//   gfx11 (RDNA3, 3.5): A / B fragments are 16 halves per lane (lanes 16..31 repeat lanes 0..15), k = 0..15; C: token m = 2 * i + l / 16, column l % 16 (checked on the RX 7900 XT).
// A lane's 8 consecutive k of a tile are exactly one codec chunk (8 weights of a 256-weight superblock): tile t of a superblock covers chunks 2t and 2t+1, gfx12 lane half h takes
// chunk 2t + h, gfx11 lanes take both. Weights of 64 / 32 consecutive k share one scale, so the scale is applied at decode time (no int accumulators to rescale).
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX12__) || defined(__GFX11__))
#define NCX_HAVE_WMMA 1
typedef _Float16 ncx_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 ncx_h16 __attribute__((ext_vector_type(16)));
typedef float ncx_f8 __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
typedef ncx_h8 ncx_frag;
constexpr int NCX_CPT = 1;  // codec chunks a lane supplies per 16 x 16 tile
__device__ __forceinline__ ncx_f8 ncx_wmma(const ncx_frag& a, const ncx_frag& b, const ncx_f8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
__device__ __forceinline__ int ncx_tok(int i, int h) { return 8 * h + i; }
#else
typedef ncx_h16 ncx_frag;
constexpr int NCX_CPT = 2;
__device__ __forceinline__ ncx_f8 ncx_wmma(const ncx_frag& a, const ncx_frag& b, const ncx_f8& c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ int ncx_tok(int i, int h) { return 2 * i + h; }
#endif
#endif

constexpr int NCX_WXS1 = 768 + 8;    // halves per activation row in shared memory (w1); 16-byte aligned rows, shifted banks
constexpr int NCX_WXS2 = 1024 + 8;   // w2: one 1024-wide tile of the 4096 activations

// one 16 x 16 tile of one lane: A fragment from the shared tile (row m, k0 + ...), B fragment from the chunk(s) the lane decoded
#if defined(NCX_HAVE_WMMA)
__device__ __forceinline__ ncx_frag ncx_load_a(const _Float16* xs, int stride, int m, int k0, int h) {
#if defined(__GFX12__)
    return *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0 + 8 * h);
#else
    (void)h;
    const ncx_h8 lo = *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0), hi = *reinterpret_cast<const ncx_h8*>(xs + m * stride + k0 + 8);
    ncx_frag f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { f[j] = lo[j]; f[8 + j] = hi[j]; }
    return f;
#endif
}
__device__ __forceinline__ void ncx_pack8(ncx_frag& b, int off, const float (&w)[8]) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) b[off + j] = (_Float16)w[j];
}
#endif

#if !defined(NCX_HAVE_WMMA)
// gfx103x (RDNA2: v_dot4_i32_i8, no WMMA): the same work items as the WMMA kernels. A wave walks one weight row at a time
// with lane t on chunk t of every 256-weight superblock (the codecs' own coalesced layout, as sm86q::k_w1q), decodes the chunk once to packed int8 and dots it
// with the 16-bit activations (two int8 planes, quantised per 128-block as sm86q::quant128<true>) of ALL pairs of the item: one decode per 16 pairs instead of
// one per pair. The 16 per-lane partial sums are reduced across the wave with a halving butterfly (16 shuffles per row instead of 16 x 5).
__device__ __forceinline__ uint32_t ncx_sign_bytes(uint32_t m, uint32_t s4) {  // byte k negated when bit k of s4 is set (E8P magnitudes 0..4)
    uint32_t o = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int v = (int)((m >> (8 * k)) & 255u);
        if ((s4 >> k) & 1u) v = -v;
        o |= (uint32_t)(v & 255) << (8 * k);
    }
    return o;
}
// S3_K: 4 two-bit fields (x) + 4 high bits (hb) -> 4 signed bytes 2q - 7, q = field + 4 * high (the sm86q LUT values, computed in SWAR)
__device__ __forceinline__ uint32_t ncx_s3_bytes(uint32_t x, uint32_t hb) {
    const uint32_t lo = (x & 3u) | ((x & 0xCu) << 6) | ((x & 0x30u) << 12) | ((x & 0xC0u) << 18);
    const uint32_t hi = ((hb & 1u) | ((hb & 2u) << 7) | ((hb & 4u) << 14) | ((hb & 8u) << 21)) << 2;
    return ((((lo | hi) << 1) | 0x80808080u) - 0x07070707u) ^ 0x80808080u;  // per byte 128 + 2q - 7 (no borrow), then back to two's complement
}
// chunk u (0..31) of superblock sbi of one row -> 8 signed int8 weights (w0: k 0..3, w1: k 4..7) and the float that scales their integer dot
template <int code>
__device__ __forceinline__ void ncx_chunk_i8(const uint8_t* base, int rows, int K, int row, int sbi, int u, const uint8_t* e8p, int& w0, int& w1,
                                             float& ws) {
    if constexpr (code == DC_MX) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(base + (size_t)row * (K >> 1) + (size_t)sbi * 128 + u * 4);
        const uint32_t e = base[(size_t)rows * (K >> 1) + (size_t)row * (K >> 5) + (size_t)sbi * 8 + (u >> 2)];
        w0 = sm86q::mx4_i8(w);
        w1 = sm86q::mx4_i8(w >> 16);
        ws = e == 255u ? 0.f : 0.5f * __uint_as_float(e << 23);  // as sm86q::mx_val: values are 2 x E2M1, UE8M0 255 = 0
        return;
    } else {
    SbRaw r;
    sb_load1(code, base, rows, K, row, sbi, u, r);
    sb_load2(code, r, e8p);
    if constexpr (code == DC_E8P) {
        const uint32_t sg = r.a >> 8;
        w0 = (int)ncx_sign_bytes(r.b, sg & 15u);
        w1 = (int)ncx_sign_bytes(r.c, (sg >> 4) & 15u);
        ws = r.eff;
    } else {
        w0 = (int)ncx_s3_bytes(r.a & 0xFFu, r.b & 0xFu);
        w1 = (int)ncx_s3_bytes((r.a >> 8) & 0xFFu, r.b >> 4);
        ws = 0.5f * r.eff;
    }
    }
}
// per-lane partial dots of R rows (row, row + 1, ..) with the cnt pairs of the shared activation tile (NSB superblocks from sb0; tile row stride xs, NB scales per
// pair): one activation read serves R rows
template <int code, int NSB, int NB, int R>
__device__ __forceinline__ void ncx_row_part(const uint8_t* base, int rows, int K, int row, int sb0, int lane, const int8_t* xq, const int8_t* xr, int xs,
                                             const float* xsc, int cnt, const uint8_t* e8p, float (&acc)[R][NCX_GPC]) {
    int w0[R][NSB], w1[R][NSB];
    float ws[R][NSB];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int s = 0; s < NSB; ++s) ncx_chunk_i8<code>(base, rows, K, row + r, sb0 + s, lane, e8p, w0[r][s], w1[r][s], ws[r][s]);
    #pragma unroll
    for (int s = 0; s < NSB; ++s) {
        const int kl = s * 256 + lane * 8, blk = s * 2 + (lane >> 4);
        #pragma unroll
        for (int q = 0; q < NCX_GPC; ++q) {
            if (q < cnt) {
                const int2 xh = *reinterpret_cast<const int2*>(xq + q * xs + kl);
                const int2 xl = *reinterpret_cast<const int2*>(xr + q * xs + kl);
                const float xf = xsc[q * NB + blk];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int a = __dp4a(w1[r][s], xh.y, __dp4a(w0[r][s], xh.x, 0));
                    const int b = __dp4a(w1[r][s], xl.y, __dp4a(w0[r][s], xl.x, 0));
                    acc[r][q] = fmaf((float)(a * 256 + b), ws[r][s] * xf, acc[r][q]);
                }
            }
        }
    }
}
// v[q] summed over the 32 lanes; lane l returns the total of pair l >> 1
template <int W>
__device__ __forceinline__ void ncx_bfly_step(float (&v)[NCX_GPC], int lane) {  // W compile-time: a runtime index into v[] becomes a select chain
    const bool up = (lane & (2 * W)) != 0;
    #pragma unroll
    for (int i = 0; i < W; ++i) {
        const float send = up ? v[i] : v[i + W], keep = up ? v[i + W] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, 2 * W);
    }
}
__device__ __forceinline__ float ncx_bfly16(float (&v)[NCX_GPC], int lane) {
    ncx_bfly_step<8>(v, lane);
    ncx_bfly_step<4>(v, lane);
    ncx_bfly_step<2>(v, lane);
    ncx_bfly_step<1>(v, lane);
    return v[0] + __shfl_xor_sync(0xffffffffu, v[0], 1);
}
// the 16 rows of this wave in the block's 128 (r0 ..), NCX_GR at a time: partial dots, butterfly, total of (pair, row) into ys[pair][row] (ADD: accumulate over K tiles)
#ifndef NCX_GR
#define NCX_GR 4
#endif
template <int code, int NSB, int NB, bool ADD>
__device__ __forceinline__ void ncx_rows(const uint8_t* base, int rows, int K, int r0, int sb0, int warp, int lane, const int8_t* xq, const int8_t* xr, int xs,
                                         const float* xsc, int cnt, const uint8_t* e8p, float* ys) {
    constexpr int R = NCX_GR;
    #pragma unroll 1
    for (int rr = 0; rr < 16; rr += R) {
        const int rl = warp * 16 + rr;
        float acc[R][NCX_GPC];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int q = 0; q < NCX_GPC; ++q) acc[r][q] = 0.f;
        ncx_row_part<code, NSB, NB, R>(base, rows, K, r0 + rl, sb0, lane, xq, xr, xs, xsc, cnt, e8p, acc);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = ncx_bfly16(acc[r], lane);
            if (!(lane & 1)) {
                if constexpr (ADD) ys[(lane >> 1) * 128 + rl + r] += v;  // one lane per (pair, row) in every tile: no race
                else ys[(lane >> 1) * 128 + rl + r] = v;
            }
        }
    }
}
#endif

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x_p) for the pairs of one expert; grid (4096 / 128, work items), 256 threads (8 warps x 16 weight rows)
__global__ void __launch_bounds__(256) k_expert_w1_w(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
                                                      float* __restrict__ h) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) _Float16 xs[NCX_GPC * NCX_WXS1];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    if (warp < COLS / 128) {  // warp w owns latent chunk w of every token row
        for (int q = 0; q < NCX_GPC; ++q) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                const __nv_bfloat16* zr = zb + (size_t)tok * COLS + warp * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
                if (d.flags & 1) warp_fwht128(v, lane);
            }
            _Float16* xp = &xs[q * NCX_WXS1 + warp * 128 + lane * 4];
            xp[0] = (_Float16)v[0]; xp[1] = (_Float16)v[1]; xp[2] = (_Float16)v[2]; xp[3] = (_Float16)v[3];
        }
    }
    __syncthreads();
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    ncx_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        #pragma unroll 1
        for (int kg = 0; kg < 2; ++kg) {  // 8 tiles (128 k) per pass
            SbRaw rr[8 * NCX_CPT];
            #pragma unroll
            for (int t = 0; t < 8; ++t)
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c1, d.base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
            #pragma unroll
            for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c1, rr[i], e8p);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                ncx_frag b;
                #pragma unroll
                for (int u = 0; u < NCX_CPT; ++u) { float w[8]; sb_decode8(d.c1, rr[t * NCX_CPT + u], w); ncx_pack8(b, 8 * u, w); }
                const ncx_frag a = ncx_load_a(xs, NCX_WXS1, n, sbi * 256 + kg * 128 + 16 * t, hh);
                c = ncx_wmma(a, b, c);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = ncx_tok(i, hh);
        if (m < cnt) h[(size_t)order[s0 + m] * ROWS + r0 + n] = c[i];
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    constexpr int ROWS = 4096, COLS = 768;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) int8_t xq[NCX_GPC * COLS];
    __shared__ __align__(16) int8_t xr[NCX_GPC * COLS];
    __shared__ float xsc[NCX_GPC * 6];
    __shared__ float ys[NCX_GPC * 128];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int task = warp; task < cnt * 6; task += 8) {  // (pair, 128-block) quantisation, as k_w1q's prologue
        const int q = task / 6, b = task - 6 * (task / 6);
        const __nv_bfloat16* zr = zb + (size_t)(order[s0 + q] / K10) * COLS + b * 128 + lane * 4;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
        if (d.flags & 1) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        sm86q::quant128<true>(v, sc, wh, wl);
        *reinterpret_cast<uint32_t*>(xq + q * COLS + b * 128 + lane * 4) = wh;
        *reinterpret_cast<uint32_t*>(xr + q * COLS + b * 128 + lane * 4) = wl;
        if (lane == 0) xsc[q * 6 + b] = sc;
    }
    __syncthreads();
    const int r0 = blockIdx.x * 128;
    if (d.c1 == DC_MX) ncx_rows<DC_MX, 3, 6, false>(d.base, ROWS, COLS, r0, 0, warp, lane, xq, xr, COLS, xsc, cnt, e8p, ys);
    else if (d.c1 == DC_E8P) ncx_rows<DC_E8P, 3, 6, false>(d.base, ROWS, COLS, r0, 0, warp, lane, xq, xr, COLS, xsc, cnt, e8p, ys);
    else ncx_rows<DC_S3, 3, 6, false>(d.base, ROWS, COLS, r0, 0, warp, lane, xq, xr, COLS, xsc, cnt, e8p, ys);
    __syncthreads();
    for (int i = threadIdx.x; i < cnt * 128; i += 256) h[(size_t)order[s0 + (i >> 7)] * ROWS + r0 + (i & 127)] = ys[i];
#endif
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a_p), a from k_expert_act; grid (768 / 128, work items), 256 threads; the 4096 activations go through shared memory in 4 tiles of 1024
__global__ void __launch_bounds__(256) k_expert_w2_w(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
                                                      const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
                                                      const float* __restrict__ abuf, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA)
    constexpr int ROWS = 768, COLS = 4096;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) _Float16 xs[NCX_GPC * NCX_WXS2];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    const int r0 = blockIdx.x * 128 + warp * 16;
    const int row = r0 + n;
    ncx_f8 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 1024; ++kt) {
        __syncthreads();
        for (int i = threadIdx.x; i < NCX_GPC * 256; i += 256) {  // 16 rows x 256 float4
            const int q = i >> 8, c4 = i & 255;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (q < cnt) v = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * 1024 + c4 * 4);
            _Float16* xp = &xs[q * NCX_WXS2 + c4 * 4];
            xp[0] = (_Float16)v.x; xp[1] = (_Float16)v.y; xp[2] = (_Float16)v.z; xp[3] = (_Float16)v.w;
        }
        __syncthreads();
        #pragma unroll 1
        for (int sl = 0; sl < 4; ++sl) {
            const int sbi = kt * 4 + sl;
            #pragma unroll 1
            for (int kg = 0; kg < 2; ++kg) {
                SbRaw rr[8 * NCX_CPT];
                #pragma unroll
                for (int t = 0; t < 8; ++t)
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) sb_load1(d.c2, base, ROWS, COLS, row, sbi, 16 * kg + 2 * t + (NCX_CPT == 1 ? hh : u), rr[t * NCX_CPT + u]);
                #pragma unroll
                for (int i = 0; i < 8 * NCX_CPT; ++i) sb_load2(d.c2, rr[i], e8p);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    ncx_frag b;
                    #pragma unroll
                    for (int u = 0; u < NCX_CPT; ++u) { float w[8]; sb_decode8(d.c2, rr[t * NCX_CPT + u], w); ncx_pack8(b, 8 * u, w); }
                    const ncx_frag a = ncx_load_a(xs, NCX_WXS2, n, sl * 256 + kg * 128 + 16 * t, hh);
                    c = ncx_wmma(a, b, c);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = ncx_tok(i, hh);
        if (m < cnt) y[(size_t)order[s0 + m] * ROWS + r0 + n] = c[i];
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    constexpr int ROWS = 768, COLS = 4096;
    const int it = blockIdx.y;
    if (it >= *ng) return;
    __shared__ __align__(16) int8_t xq[NCX_GPC * 1024];
    __shared__ __align__(16) int8_t xr[NCX_GPC * 1024];
    __shared__ float xsc[NCX_GPC * 8];
    __shared__ float ys[NCX_GPC * 128];
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * 128;
    for (int i = threadIdx.x; i < NCX_GPC * 128; i += 256) ys[i] = 0.f;
    #pragma unroll 1
    for (int kt = 0; kt < COLS / 1024; ++kt) {  // activations (already relu^2 / H-transformed by k_expert_act) in 1024-wide tiles
        __syncthreads();
        for (int task = warp; task < cnt * 8; task += 8) {
            const int q = task >> 3, b = task & 7;
            const float4 f = *reinterpret_cast<const float4*>(abuf + (size_t)order[s0 + q] * COLS + kt * 1024 + b * 128 + lane * 4);
            const float v[4] = {f.x, f.y, f.z, f.w};
            float sc;
            uint32_t wh, wl;
            sm86q::quant128<true>(v, sc, wh, wl);
            *reinterpret_cast<uint32_t*>(xq + q * 1024 + b * 128 + lane * 4) = wh;
            *reinterpret_cast<uint32_t*>(xr + q * 1024 + b * 128 + lane * 4) = wl;
            if (lane == 0) xsc[q * 8 + b] = sc;
        }
        __syncthreads();
        if (d.c2 == DC_MX) ncx_rows<DC_MX, 4, 8, true>(base, ROWS, COLS, r0, kt * 4, warp, lane, xq, xr, 1024, xsc, cnt, e8p, ys);
        else if (d.c2 == DC_E8P) ncx_rows<DC_E8P, 4, 8, true>(base, ROWS, COLS, r0, kt * 4, warp, lane, xq, xr, 1024, xsc, cnt, e8p, ys);
        else ncx_rows<DC_S3, 4, 8, true>(base, ROWS, COLS, r0, kt * 4, warp, lane, xq, xr, 1024, xsc, cnt, e8p, ys);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < cnt * 128; i += 256) y[(size_t)order[s0 + (i >> 7)] * ROWS + r0 + (i & 127)] = ys[i];
#endif
}
