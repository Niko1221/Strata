// src/ling32/ling32_wmma2.inc - AMD WMMA GEMM for the S_K trunk projections, version 2 (included by ling32_kernels.cu inside the anonymous namespace, HIP only).
//
// No LDS and no barriers: a wave owns 32 weight rows (two 16-row WMMA tiles) and a tile of up to 64 tokens; the S_K weights are decoded straight into the A fragments
// (exact small integers in fp16, the group scale is applied to the fp32 group sums, as in the CUDA kernels), the activations arrive as pre-split hi / lo (/ mid) fp16
// rows (one tiny kernel before the GEMM, so no conversion in the main loop) and are read into the B fragments from global memory (L2 hits: the activation tile is
// shared by every row block).  Same arithmetic as gemm_sk_tc_kernel: products of exact integers and a 22 (or 33) bit split of the float activation, fp32 accumulation.

// The activation rows are split per 64-wide group: the group is scaled by a power of two that brings its maximum into [2^10, 2^11) (exact), the hi / (mid) / lo fp16 terms come from the scaled values, and the exact
// inverse scale of the group goes to isc[row * K / 64 + group]; the GEMM multiplies it into the group's fp32 sum together with the weight group scale (group_pow2 in ling32_dev.cuh: the same arithmetic as the CUDA kernels).
template <bool THREE>
__global__ void __launch_bounds__(256) split_x_kernel(const float* __restrict__ x, __half* __restrict__ xh, __half* __restrict__ xl, __half* __restrict__ xm, float* __restrict__ isc_out, size_t n4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float4 f = i < n4 ? reinterpret_cast<const float4*>(x)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    float am = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, m, 16));   // 16 lanes x 4 floats = one 64-group
    float sc, isc;
    group_pow2(am, sc, isc);
    if (i >= n4) return;
    if ((threadIdx.x & 15) == 0) isc_out[i >> 4] = isc;
    f.x *= sc; f.y *= sc; f.z *= sc; f.w *= sc;
    uint2 hi, mid, lo;
    split_x4<THREE>(f, hi, mid, lo);
    reinterpret_cast<uint2*>(xh)[i] = hi;
    reinterpret_cast<uint2*>(xl)[i] = lo;
    if (THREE) reinterpret_cast<uint2*>(xm)[i] = mid;
}

// W2_SUNROLL (defined by the including file): unroll of the k16 loop; 4 for the trunk GEMM, 2 for the experts (4 spills registers there)

// ---- fast decode of the S_K weights into exact fp16 integers (AMD: dword loads + byte permutes + packed fp16 arithmetic)
typedef _Float16 w2h2_t __attribute__((ext_vector_type(2)));

// 4 bytes at any address with at most 2-byte misalignment of the data's start (the superblock stride is even): two dword loads + a funnel shift
__device__ __forceinline__ uint32_t w2_ldu32(const uint8_t* p) {
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    const uint32_t* q = reinterpret_cast<const uint32_t*>(u & ~static_cast<uintptr_t>(3));
    return __builtin_amdgcn_alignbyte(q[1], q[0], static_cast<uint32_t>(u & 3));
}

// 8 weights idx0 .. idx0 + 7 (idx0 % 8 == 0) of the payload as two words of 4 q bytes (the same words as load_w8)
template <int CODE>
__device__ __forceinline__ void w2_bytes8(const uint8_t* pl, int idx0, uint32_t& a, uint32_t& b) {
    if (CODE == 8) {
        a = w2_ldu32(pl + idx0);
        b = w2_ldu32(pl + idx0 + 4);
        return;
    }
    if (CODE == 2 || CODE == 3) {   // the MTP sidecar's experts: 2-bit planes (byte b = weights 4b .. 4b + 3, low bits first); S3_K adds one bit plane at pl[64 + idx0 / 8]
        const uint32_t v2 = w2_ldu32(pl + (idx0 >> 2)), c0 = v2 & 0xFFu, c1 = (v2 >> 8) & 0xFFu;   // (idx0 >> 2) is even and the superblock stride is even: within the 2-byte misalignment of w2_ldu32
        a = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) | (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        b = (c1 & 3u) | (((c1 >> 2) & 3u) << 8) | (((c1 >> 4) & 3u) << 16) | (((c1 >> 6) & 3u) << 24);
        if (CODE == 3) {
            const uint32_t hb = pl[64 + (idx0 >> 3)];
            a |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
            b |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
        }
        return;
    }
    const uint32_t v = w2_ldu32(pl + (idx0 >> 1));            // 8 nibbles
    const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
    a = __builtin_amdgcn_perm(hi, lo, 0x05010400u);          // [lo0 hi0 lo1 hi1]
    b = __builtin_amdgcn_perm(hi, lo, 0x07030602u);          // [lo2 hi2 lo3 hi3]
    if (CODE == 5) {
        const uint32_t hb = pl[128 + (idx0 >> 3)];
        a |= ((hb & 0xFu) * 0x00204081u & 0x01010101u) << 4;
        b |= ((hb >> 4) * 0x00204081u & 0x01010101u) << 4;
    } else if (CODE == 6) {
        const uint32_t h0 = pl[128 + (idx0 >> 2)], h1 = pl[128 + (idx0 >> 2) + 1];
        a |= ((h0 & 3u) | ((h0 & 0xCu) << 6) | ((h0 & 0x30u) << 12) | ((h0 & 0xC0u) << 18)) << 4;
        b |= ((h1 & 3u) | ((h1 & 0xCu) << 6) | ((h1 & 0x30u) << 12) | ((h1 & 0xC0u) << 18)) << 4;
    }
}

// 4 q bytes -> two packed fp16 pairs holding the exact weight integers (S8_K: q as int8; S4 / 5 / 6_K: 2 q - 15 / 31 / 63)
template <int CODE>
__device__ __forceinline__ void w2_ints4(uint32_t w, uint32_t& h01, uint32_t& h23) {
    if (CODE == 8) w ^= 0x80808080u;   // int8 -> q + 128
    const uint32_t m01 = __builtin_amdgcn_perm(0x64646464u, w, 0x05010400u), m23 = __builtin_amdgcn_perm(0x64646464u, w, 0x07030602u);   // 1024 + u as fp16
    const w2h2_t x01 = __builtin_bit_cast(w2h2_t, m01), x23 = __builtin_bit_cast(w2h2_t, m23);
    w2h2_t r01, r23;
    if (CODE == 8) {
        const w2h2_t c = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
        r01 = x01 + c;
        r23 = x23 + c;
    } else {
        const w2h2_t two = {static_cast<_Float16>(2.0f), static_cast<_Float16>(2.0f)}, c0 = {static_cast<_Float16>(-2048.0f), static_cast<_Float16>(-2048.0f)};
        const _Float16 k = static_cast<_Float16>(CODE == 2 ? -3.0f : CODE == 3 ? -7.0f : CODE == 4 ? -15.0f : CODE == 5 ? -31.0f : -63.0f);
        const w2h2_t c1 = {k, k};
        r01 = (x01 * two + c0) + c1;   // 2 (1024 + q) - 2048 = 2 q, exact; then - K
        r23 = (x23 * two + c0) + c1;
    }
    h01 = __builtin_bit_cast(uint32_t, r01);
    h23 = __builtin_bit_cast(uint32_t, r23);
}

template <int CODE>
__device__ __forceinline__ uint4 w2_dec8(const uint8_t* pl, int idx0) {
    uint32_t a, b;
    w2_bytes8<CODE>(pl, idx0, a, b);
    uint4 r;
    w2_ints4<CODE>(a, r.x, r.y);
    w2_ints4<CODE>(b, r.z, r.w);
    return r;
}

// the A fragment of weight row `blk` (one superblock) for the 16 k of position kk (0..255, multiple of 16)
template <int CODE>
__device__ __forceinline__ wfrag_t w2_afrag(const uint8_t* blk, int kk, int lane) {
    wfrag_t f;
#if defined(__GFX12__)
    const uint4 d = w2_dec8<CODE>(blk + 6, kk + 8 * (lane >> 4));
    __builtin_memcpy(&f, &d, 16);
#else
    const uint4 d0 = w2_dec8<CODE>(blk + 6, kk), d1 = w2_dec8<CODE>(blk + 6, kk + 8);
    __builtin_memcpy(reinterpret_cast<char*>(&f), &d0, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &d1, 16);
#endif
    return f;
}

constexpr int kW2Rows = 32;      // weight rows per wave
constexpr int kW2Waves = 4;      // waves per block
constexpr int kW2NT = 2;         // 16-token tiles per block (trunk GEMM)
constexpr int kW2Tok = 16 * kW2NT;       // tokens per block

// One wave: 32 weight rows (rows row0 .. row0 + 31 of the matrix W, K wide) times NT tiles of 16 activation rows.  xrow[nt] = this lane's activation row (hi part) of tile nt, the lo / mid parts
// sit dl / dm halves further.  ntv = how many of the NT tiles are real.  tot[t][nt][i]: row row0 + 16 t + wmma_row_of(i), token (lane & 15) of tile nt.
template <int CODE, int MODE, int NT, bool FULL = false>   // FULL: all NT tiles are real (ntv == NT): no per-tile branch in the k loop
__device__ __forceinline__ void w2_core(const uint8_t* __restrict__ W, int rows, int K, int row0, int ntv, const __half* const (&xrow)[NT], const float* const (&iscrow)[NT], size_t dl, size_t dm, wacc_t (&tot)[2][NT], int lane) {
    constexpr int KB = Sk<CODE>::kBytes;
    const int nsb = K >> 8;
    const uint8_t* wrow[2];   // the row this lane decodes for A tile t
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + t * 16 + (lane & 15);
        wrow[t] = W + static_cast<size_t>(r < rows ? r : rows - 1) * nsb * KB;
    }
    uint32_t roff[2][8];      // byte offset of the row of accumulator element i (clamped: rows past the end read the last row, their results are dropped)
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = row0 + t * 16 + wmma_row_of(i, lane);
            roff[t][i] = static_cast<uint32_t>(static_cast<size_t>(r < rows ? r : rows - 1) * nsb * KB);
        }
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) tot[t][nt] = wacc_t{0, 0, 0, 0, 0, 0, 0, 0};

    for (int sb = 0; sb < nsb; ++sb) {
        float Dh[2][8];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint8_t* b = W + roff[t][i] + static_cast<size_t>(sb) * KB;
                Dh[t][i] = __half2float(__ushort_as_half(static_cast<unsigned short>(b[0] | (b[1] << 8))));
            }
        const uint8_t* blk0 = wrow[0] + static_cast<size_t>(sb) * KB;
        const uint8_t* blk1 = wrow[1] + static_cast<size_t>(sb) * KB;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            wacc_t cg[2][NT];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) cg[t][nt] = wacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll (NT >= 4 ? 2 : W2_SUNROLL)
            for (int s = 0; s < 4; ++s) {
                const int kk = g * 64 + s * 16;
                const wfrag_t a0 = w2_afrag<CODE>(blk0, kk, lane), a1 = w2_afrag<CODE>(blk1, kk, lane);
                const int k0 = sb * 256 + kk;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (FULL || nt < ntv) {
                        const __half* p = xrow[nt] + k0;
                        const wfrag_t bh = wmma_load(p, lane), bl = wmma_load(p + dl, lane);
                        wacc_t c0 = (MODE & 2) ? wacc_t{0, 0, 0, 0, 0, 0, 0, 0} : cg[0][nt];
                        wacc_t c1 = (MODE & 2) ? wacc_t{0, 0, 0, 0, 0, 0, 0, 0} : cg[1][nt];
                        c0 = wmma_f16(a0, bh, c0);
                        c1 = wmma_f16(a1, bh, c1);
                        if (MODE & 1) {
                            const wfrag_t bm = wmma_load(p + dm, lane);
                            c0 = wmma_f16(a0, bm, c0);
                            c1 = wmma_f16(a1, bm, c1);
                        }
                        c0 = wmma_f16(a0, bl, c0);
                        c1 = wmma_f16(a1, bl, c1);
                        cg[0][nt] = (MODE & 2) ? cg[0][nt] + c0 : c0;
                        cg[1][nt] = (MODE & 2) ? cg[1][nt] + c1 : c1;
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                float eff[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) eff[i] = group_scale<CODE>(W + roff[t][i] + static_cast<size_t>(sb) * KB, Dh[t][i], g);
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const float is = (FULL || nt < ntv) ? iscrow[nt][sb * 4 + g] : 1.0f;   // the inverse power-of-two scale of this token's group
#pragma unroll
                    for (int i = 0; i < 8; ++i) tot[t][nt][i] += (eff[i] * is) * cg[t][nt][i];
                }
            }
        }
    }
}

template <int CODE, int MODE, int NTK>
__global__ void __launch_bounds__(128) gemm_sk_w2_kernel(const uint8_t* __restrict__ W, int rows, int K, const __half* __restrict__ xh, const __half* __restrict__ xl, const __half* __restrict__ xm, const float* __restrict__ isc,
                                                         int N, float* __restrict__ out, int out_stride, int accumulate) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kW2Waves + warp) * kW2Rows;
    if (row0 >= rows) return;
    const int tok0 = blockIdx.y * (16 * NTK);
    const int ntv = min(NTK, (N - tok0 + 15) >> 4);   // valid 16-token tiles of this block
    const __half* xrow[NTK];                          // this lane's activation row (token) in each 16-token tile
    const float* iscrow[NTK];                         // and its inverse group scales
#pragma unroll
    for (int nt = 0; nt < NTK; ++nt) {
        const int tk = tok0 + nt * 16 + (lane & 15);
        xrow[nt] = xh + static_cast<size_t>(tk < N ? tk : N - 1) * K;
        iscrow[nt] = isc + static_cast<size_t>(tk < N ? tk : N - 1) * (K >> 6);
    }
    wacc_t tot[2][NTK];
    if (ntv == NTK) w2_core<CODE, MODE, NTK, true>(W, rows, K, row0, ntv, xrow, iscrow, static_cast<size_t>(xl - xh), xm ? static_cast<size_t>(xm - xh) : 0, tot, lane);
    else w2_core<CODE, MODE, NTK, false>(W, rows, K, row0, ntv, xrow, iscrow, static_cast<size_t>(xl - xh), xm ? static_cast<size_t>(xm - xh) : 0, tot, lane);
#pragma unroll
    for (int nt = 0; nt < NTK; ++nt) {
        const int tk = tok0 + nt * 16 + (lane & 15);
        if (nt < ntv && tk < N) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + t * 16 + wmma_row_of(i, lane);
                    if (r < rows) {
                        float* o = out + static_cast<size_t>(tk) * out_stride + r;
                        *o = accumulate ? *o + tot[t][nt][i] : tot[t][nt][i];
                    }
                }
        }
    }
}

// ---- coalesced repack of the S8 trunk weights (STRATA_L32_W2_PACK=1, tc-mode 2): the S8_K matrix (a 262-byte superblock per row: fp16 D, 4 group-scale bytes, 256 q) is rewritten, per GEMM call, into a scratch laid
// out for the A fragments, so that one 16-byte load per lane (512 contiguous bytes per wave) delivers two k16 steps, and the 32 group scales (float, Dh * u / 255 computed by the same expression as the unpacked kernel) of a
// superblock's 32 rows are consecutive.  Per 32-row wave tile and superblock:  q part 8192 bytes at [(s2 * 2 + t) * 512 + lane * 16 + sub * 8]  (k16 step 2 s2 + sub, row tile t, lane = 16 h + row of the tile; the 8 bytes
// are q bytes 16 (2 s2 + sub) + 8 h ..+7 of the row);  scale part 4 groups x 32 floats [g * 32 + row of the wave tile].  Same bytes, same fragments, same arithmetic: bit-identical to w2_core.
constexpr size_t kW2PackBytes = static_cast<size_t>(128) << 20;   // scratch per stream; a matrix larger than this goes through in row blocks

__global__ void __launch_bounds__(256) w2_pack_q_kernel(const uint8_t* __restrict__ W, int rows, int nsb, int row0, int nrows_pad, uint8_t* __restrict__ dst) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (gid >= static_cast<size_t>(nrows_pad / 32) * nsb * 1024) return;
    const int q8 = static_cast<int>(gid & 1023);
    const size_t blk = gid >> 10;
    const int sb = static_cast<int>(blk % nsb), wt = static_cast<int>(blk / nsb);
    const int sub = q8 & 1, l = (q8 >> 1) & 31, st = q8 >> 6, t = st & 1, s2 = st >> 1;
    const int s = 2 * s2 + sub, h = l >> 4, r16 = l & 15;
    int row = row0 + wt * 32 + t * 16 + r16;
    if (row >= rows) row = rows - 1;
    const uint8_t* src = W + (static_cast<size_t>(row) * nsb + sb) * 262 + 6 + 8 * (2 * s + h);
    uint2 v;
    v.x = w2_ldu32(src);
    v.y = w2_ldu32(src + 4);
    reinterpret_cast<uint2*>(dst)[gid] = v;
}

__global__ void __launch_bounds__(256) w2_pack_eff_kernel(const uint8_t* __restrict__ W, int rows, int nsb, int row0, int nrows_pad, float* __restrict__ dst) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (gid >= static_cast<size_t>(nrows_pad / 32) * nsb * 128) return;
    const int rl = static_cast<int>(gid & 31), g = static_cast<int>((gid >> 5) & 3);
    const size_t blk = gid >> 7;
    const int sb = static_cast<int>(blk % nsb), wt = static_cast<int>(blk / nsb);
    int row = row0 + wt * 32 + rl;
    if (row >= rows) row = rows - 1;
    const uint8_t* b = W + (static_cast<size_t>(row) * nsb + sb) * 262;
    const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(b[0] | (b[1] << 8))));
    dst[gid] = group_scale<8>(b, Dh, g);
}

__device__ __forceinline__ wfrag_t w2_afrag_q8(uint32_t x, uint32_t y) {
    uint4 r;
    w2_ints4<8>(x, r.x, r.y);
    w2_ints4<8>(y, r.z, r.w);
    wfrag_t f;
    __builtin_memcpy(&f, &r, 16);
    return f;
}

// qp / effp: the repacked block of rows_blk rows (out is already offset to its first row)
__global__ void __launch_bounds__(128) gemm_sk_w2p_kernel(const uint8_t* __restrict__ qp, const float* __restrict__ effp, int rows_blk, int K, const __half* __restrict__ xh, const __half* __restrict__ xl,
                                                          const float* __restrict__ isc, int N, float* __restrict__ out, int out_stride, int accumulate) {
    constexpr int NT = 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, h = lane >> 4;
    const int wt = blockIdx.x * kW2Waves + warp;
    const int row0 = wt * 32;
    if (row0 >= rows_blk) return;
    const int tok0 = blockIdx.y * 64;
    const int ntv = min(NT, (N - tok0 + 15) >> 4);
    const size_t dl = static_cast<size_t>(xl - xh);
    const __half* xrow[NT];
    const float* iscrow[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tk = tok0 + nt * 16 + (lane & 15);
        xrow[nt] = xh + static_cast<size_t>(tk < N ? tk : N - 1) * K;
        iscrow[nt] = isc + static_cast<size_t>(tk < N ? tk : N - 1) * (K >> 6);
    }
    const int nsb = K >> 8;
    wacc_t tot[2][NT];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) tot[t][nt] = wacc_t{0, 0, 0, 0, 0, 0, 0, 0};
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* qb = qp + (static_cast<size_t>(wt) * nsb + sb) * 8192 + lane * 16;
        const float* eb = effp + (static_cast<size_t>(wt) * nsb + sb) * 128;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            wacc_t cg[2][NT];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) cg[t][nt] = wacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int sp = 0; sp < 2; ++sp) {
                const int s2 = g * 2 + sp;
                const uint4 v0 = *reinterpret_cast<const uint4*>(qb + (s2 * 2 + 0) * 512), v1 = *reinterpret_cast<const uint4*>(qb + (s2 * 2 + 1) * 512);
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const wfrag_t a0 = sub ? w2_afrag_q8(v0.z, v0.w) : w2_afrag_q8(v0.x, v0.y);
                    const wfrag_t a1 = sub ? w2_afrag_q8(v1.z, v1.w) : w2_afrag_q8(v1.x, v1.y);
                    const int k0 = sb * 256 + g * 64 + (sp * 2 + sub) * 16;
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        if (nt < ntv) {
                            const __half* p = xrow[nt] + k0;
                            const wfrag_t bh = wmma_load(p, lane), bl = wmma_load(p + dl, lane);
                            wacc_t c0 = wmma_f16(a0, bh, wacc_t{0, 0, 0, 0, 0, 0, 0, 0}), c1 = wmma_f16(a1, bh, wacc_t{0, 0, 0, 0, 0, 0, 0, 0});
                            c0 = wmma_f16(a0, bl, c0);
                            c1 = wmma_f16(a1, bl, c1);
                            cg[0][nt] = cg[0][nt] + c0;
                            cg[1][nt] = cg[1][nt] + c1;
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const float4* e4 = reinterpret_cast<const float4*>(eb + g * 32 + t * 16 + h * 8);
                const float4 e0 = e4[0], e1 = e4[1];
                const float eff[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const float is = nt < ntv ? iscrow[nt][sb * 4 + g] : 1.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) tot[t][nt][i] += (eff[i] * is) * cg[t][nt][i];
                }
            }
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tk = tok0 + nt * 16 + (lane & 15);
        if (nt < ntv && tk < N) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + t * 16 + wmma_row_of(i, lane);
                    if (r < rows_blk) {
                        float* o = out + static_cast<size_t>(tk) * out_stride + r;
                        *o = accumulate ? *o + tot[t][nt][i] : tot[t][nt][i];
                    }
                }
        }
    }
}

// Routed experts of a token batch, grouped by expert (tile = one expert, up to 16 pairs).  DN: the activation rows are the pairs themselves (act [P][K]), else the token of the pair (x [N][K], token = pair / top_k).
// xh / xl / xm: the split activations; out [P][rows].
template <int CODE, bool DN, int MODE, int NT>
__device__ __forceinline__ void w2_expert_tiles(const uint8_t* wbase, int rows, int K, const __half* xh, size_t dl, size_t dm, const int* pairs, int nt_pairs, int top_k, float* out, int row0, int lane) {
    int pr[NT];
    const __half* xrow[NT];
    const float* iscrow[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int pn = nt * 16 + (lane & 15) < nt_pairs ? nt * 16 + (lane & 15) : 0;
        pr[nt] = pairs[pn];
        const size_t arow = static_cast<size_t>(DN ? pr[nt] : pr[nt] / top_k);
        xrow[nt] = xh + arow * K;
        iscrow[nt] = reinterpret_cast<const float*>(xh + 3 * dl) + arow * (K >> 6);   // the scales sit after the hi / lo / mid arrays
    }
    wacc_t tot[2][NT];
    w2_core<CODE, MODE, NT, true>(wbase, rows, K, row0, NT, xrow, iscrow, dl, dm, tot, lane);   // every tile of the instantiation is real (the caller picks NT from the pair count)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if (nt * 16 + (lane & 15) < nt_pairs) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + t * 16 + wmma_row_of(i, lane);
                    if (r < rows) out[static_cast<size_t>(pr[nt]) * rows + r] = tot[t][nt][i];
                }
        }
    }
}

// a tile of up to 16 * NTE pairs of one expert: the k loop runs with the number of 16-pair tiles that the pair count needs (one or NTE), never with a per-tile branch inside
template <int CODE, bool DN, int MODE, int NTE>
__device__ __forceinline__ void w2_expert_body(const uint8_t* wbase, int rows, int K, const __half* xh, size_t dl, size_t dm, const int* pairs, int nt_pairs, int top_k, float* out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kW2Waves + warp) * kW2Rows;
    if (row0 >= rows) return;
    if (NTE == 1 || nt_pairs <= 16) w2_expert_tiles<CODE, DN, MODE, 1>(wbase, rows, K, xh, dl, dm, pairs, nt_pairs, top_k, out, row0, lane);
    else w2_expert_tiles<CODE, DN, MODE, NTE>(wbase, rows, K, xh, dl, dm, pairs, nt_pairs, top_k, out, row0, lane);
}

// one launch per S_K code (a switch over the four decoders in one kernel spills): the blocks of tiles with another code leave at once
template <bool DN, int MODE, int CODE, int NTE>
__global__ void __launch_bounds__(128) moe_w2_kernel(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                      const int* __restrict__ perm, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, const int* __restrict__ tile_e,
                                                      const int* __restrict__ tile_j, const int* __restrict__ ntiles, int top_k, int rows, int K, const __half* __restrict__ xh, size_t dl, size_t dm,
                                                      float* __restrict__ out) {
    const int t = blockIdx.y;
    if (t >= ntiles[0]) return;
    const int e = tile_e[t], j = tile_j[t];
    const ExpertDesc d = desc[layer_base + e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    const int first = exp_start[e] + j * (16 * NTE), nt = min(16 * NTE, exp_cnt[e] - j * (16 * NTE));
    const uint8_t* wbase = slab + (DN ? d.dn_off : rows);   // gate/up rows follow the S_xd vector (rows = 2I bytes of fp16 I)
    const int code = DN ? d.dn_code : d.gu_code;
    if (code != CODE && !(CODE == 8 && code != 2 && code != 3 && code != 4 && code != 5 && code != 6)) return;
    w2_expert_body<CODE, DN, MODE, NTE>(wbase, rows, K, xh, dl, dm, perm + first, nt, top_k, out);
}

// scratch for the split activations (hi | lo | mid), one per stream (the shared expert and the routed experts run on two streams); the buffers are reserved by Ling32Engine::init for the largest case
// (a captured graph must not allocate).
struct W2Scratch {
    __half* p = nullptr;
    size_t cap = 0;   // halves per array
};
static std::map<cudaStream_t, W2Scratch>& w2_map() { static std::map<cudaStream_t, W2Scratch> m; return m; }
static std::mutex& w2_mu() { static std::mutex m; return m; }

static size_t w2_scratch_halves(size_t cap) { return 3 * cap + cap / 32 + 64; }   // hi | lo | mid | the inverse group scales (floats, one per 64 values)

static std::map<cudaStream_t, uint8_t*>& w2p_map() { static std::map<cudaStream_t, uint8_t*> m; return m; }

// the repack scratch of a stream (kW2PackBytes, allocated once; nullptr if the card has no room: the launch then takes the unpacked kernel)
static uint8_t* w2p_scratch(cudaStream_t s) {
    std::lock_guard<std::mutex> lk(w2_mu());
    uint8_t*& p = w2p_map()[s];
    if (!p && cudaMalloc(reinterpret_cast<void**>(&p), kW2PackBytes) != cudaSuccess) p = nullptr;
    return p;
}

template <int MODE>
static const __half* w2_split_impl(const float* x, size_t rows_n, int K, cudaStream_t s, size_t* dl, size_t* dm) {
    const size_t per = rows_n * K;
    W2Scratch* sc;
    {
        std::lock_guard<std::mutex> lk(w2_mu());
        sc = &w2_map()[s];
        if (!sc->p || per > sc->cap) {
            if (sc->p) cudaFree(sc->p);
            sc->cap = std::max<size_t>(per, static_cast<size_t>(1024) * 8192);
            if (cudaMalloc(reinterpret_cast<void**>(&sc->p), w2_scratch_halves(sc->cap) * sizeof(__half)) != cudaSuccess) { std::fprintf(stderr, "ling32: no memory for the split activations\n"); std::abort(); }
        }
    }
    __half *xh = sc->p, *xl = xh + sc->cap, *xm = xl + sc->cap;
    float* isc = reinterpret_cast<float*>(xh + 3 * sc->cap);
    const size_t n4 = per / 4;
    split_x_kernel<(MODE & 1) != 0><<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, s>>>(x, xh, xl, xm, isc, n4);
    *dl = sc->cap;
    *dm = 2 * sc->cap;
    return xh;
}

#if defined(Q4LITE_TRUNK_TILE)
// ---- q4-lite HIP builds (opt-in at run time, STRATA_Q4_TRUNK_TILE=1): a prompt batch's S_K GEMM as an LDS-tiled FP16 WMMA GEMM.  Each 16-byte piece of the weight tile is decoded
// from the S_K bytes (w2_dec8, group_scale: the integer code times the group scale, rounded once to FP16) straight into the tile; the activations are rounded to FP16 once per call
// (no group scaling).  128 weight rows x 256 tokens per block (each weight read N / 256 times, as S_K bytes), 8 waves of 64 x 64, BK = 32, the next k tile read into registers while
// the current one is multiplied.  Changes bits against w2_core (the activations lose the lo term).
int g_q4_trunk_tile = [] { const char* e = std::getenv("STRATA_Q4_TRUNK_TILE"); return e && e[0] == '1'; }();

__global__ void __launch_bounds__(256) w2_f16_kernel(const float* __restrict__ x, __half* __restrict__ y, size_t n4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n4) return;
    const float4 f = reinterpret_cast<const float4*>(x)[i];
    const w2h2_t a = {static_cast<_Float16>(f.x), static_cast<_Float16>(f.y)}, b = {static_cast<_Float16>(f.z), static_cast<_Float16>(f.w)};
    reinterpret_cast<uint2*>(y)[i] = make_uint2(__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b));
}

template <int BM, int BN, int WR, int WT, int BK, int CODE>   // W: the raw S_K matrix (decoded into the tile)
__global__ void __launch_bounds__(WR * WT * 32) w2_tile_gemm(const uint8_t* __restrict__ W, const __half* __restrict__ Xf, int rows, int N, int K, float* __restrict__ out, int out_stride, int accumulate) {
    constexpr int NTH = WR * WT * 32, LD = BK + 8, MI = BM / WR / 16, NI = BN / WT / 16, CPR = BK / 8;   // CPR: 16-byte chunks per tile row
    constexpr int LW = BM * CPR / NTH, LX = BN * CPR / NTH;
    static_assert(LW * NTH == BM * CPR && LX * NTH == BN * CPR, "tile loads divide evenly");
    __shared__ alignas(16) __half sW[2][BM * LD];
    __shared__ alignas(16) __half sX[2][BN * LD];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15;
    const int wr = wave % WR, wt = wave / WR;
    const int r_blk = blockIdx.x * BM, t_blk = blockIdx.y * BN;
    uint4 rw[LW], rx[LX];
    auto gload = [&](int k0) {
#pragma unroll
        for (int j = 0; j < LW; ++j) {
            const int idx = tid + j * NTH, r = idx / CPR, c = (idx % CPR) * 8, gr = r_blk + r;
            if (gr < rows) {
                constexpr int KB = Sk<CODE>::kBytes;
                const int k = k0 + c, kk = k & 255;
                const uint8_t* blk = W + (static_cast<size_t>(gr) * (K >> 8) + (k >> 8)) * KB;
                const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
                const float eff = group_scale<CODE>(blk, Dh, kk >> 6);
                const uint4 d = w2_dec8<CODE>(blk + 6, kk);
                const uint32_t wv[4] = {d.x, d.y, d.z, d.w};
                uint32_t o[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const w2h2_t v = __builtin_bit_cast(w2h2_t, wv[q]);
                    const w2h2_t r2 = {static_cast<_Float16>(static_cast<float>(v.x) * eff), static_cast<_Float16>(static_cast<float>(v.y) * eff)};
                    o[q] = __builtin_bit_cast(uint32_t, r2);
                }
                rw[j] = make_uint4(o[0], o[1], o[2], o[3]);
            } else {
                rw[j] = make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int j = 0; j < LX; ++j) {
            const int idx = tid + j * NTH, r = idx / CPR, c = (idx % CPR) * 8, gt = t_blk + r;
            rx[j] = gt < N ? *reinterpret_cast<const uint4*>(Xf + static_cast<size_t>(gt) * K + k0 + c) : make_uint4(0, 0, 0, 0);
        }
    };
    auto sstore = [&](int b) {
#pragma unroll
        for (int j = 0; j < LW; ++j) {
            const int idx = tid + j * NTH, r = idx / CPR, c = (idx % CPR) * 8;
            *reinterpret_cast<uint4*>(&sW[b][r * LD + c]) = rw[j];
        }
#pragma unroll
        for (int j = 0; j < LX; ++j) {
            const int idx = tid + j * NTH, r = idx / CPR, c = (idx % CPR) * 8;
            *reinterpret_cast<uint4*>(&sX[b][r * LD + c]) = rx[j];
        }
    };
    wacc_t acc[MI][NI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) acc[mi][ni] = wacc_t{0, 0, 0, 0, 0, 0, 0, 0};
    gload(0);
    sstore(0);
    __syncthreads();
    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) gload(k0 + BK);
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            wfrag_t a[MI], b[NI];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) a[mi] = wmma_load(&sW[buf][(wr * (BM / WR) + mi * 16 + l16) * LD + kk * 16], lane);
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) b[ni] = wmma_load(&sX[buf][(wt * (BN / WT) + ni * 16 + l16) * LD + kk * 16], lane);
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) acc[mi][ni] = wmma_f16(a[mi], b[ni], acc[mi][ni]);
        }
        if (more) sstore(buf ^ 1);
        __syncthreads();
        buf ^= 1;
    }
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
        const int t = t_blk + wt * (BN / WT) + ni * 16 + l16;
        if (t >= N) continue;
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = r_blk + wr * (BM / WR) + mi * 16 + wmma_row_of(i, lane);
                if (r < rows) {
                    float* o = out + static_cast<size_t>(t) * out_stride + r;
                    *o = accumulate ? *o + acc[mi][ni][i] : acc[mi][ni][i];
                }
            }
    }
}

struct W2Tile { __half* x = nullptr; size_t xcap = 0; };
static std::mutex& w2t_mu() { static std::mutex m; return m; }
static std::map<cudaStream_t, W2Tile>& w2t_map() { static std::map<cudaStream_t, W2Tile> m; return m; }   // one activation scratch per stream (the shared expert runs on a second one)

template <int CODE>
static bool w2_tile_gemm_run(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    if ((K & 255) != 0 || N < 8 || rows < 16) return false;
    W2Tile* t;
    {
        std::lock_guard<std::mutex> lk(w2t_mu());
        t = &w2t_map()[s];
        const size_t need = static_cast<size_t>(N) * K;
        if (!t->x || need > t->xcap) {
            if (t->x) cudaFree(t->x);
            t->x = nullptr;
            t->xcap = need;
            if (cudaMalloc(reinterpret_cast<void**>(&t->x), need * sizeof(__half)) != cudaSuccess) { t->x = nullptr; t->xcap = 0; return false; }
        }
    }
    const size_t n4 = static_cast<size_t>(N) * K / 4;
    w2_f16_kernel<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, s>>>(x, t->x, n4);
    const dim3 grid((rows + 127) / 128, (N + 255) / 256);
    w2_tile_gemm<128, 256, 2, 4, 32, CODE><<<grid, 256, 0, s>>>(W, t->x, rows, N, K, out, out_stride, accumulate ? 1 : 0);
    return true;
}
#endif

template <int CODE, int MODE>
static void launch_w2(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
#if defined(Q4LITE_TRUNK_TILE)
    if (g_q4_trunk_tile && w2_tile_gemm_run<CODE>(W, rows, K, x, N, out, out_stride, accumulate, s)) return;
#endif
    size_t dl, dm;
    const __half* xh = w2_split_impl<MODE>(x, static_cast<size_t>(N), K, s, &dl, &dm);
    if constexpr (CODE == 8) {
        if (g_w2_pack > 0 && g_w2_nt >= 4 && MODE == 2 && N >= 128) {   // S8 trunk matrices: repack the weights into the fragment layout, then the packed GEMM (row blocks if the repack exceeds the scratch)
            uint8_t* scr = w2p_scratch(s);
            if (scr) {
                const int nsb = K >> 8;
                const int rb = static_cast<int>(kW2PackBytes / (static_cast<size_t>(nsb) * 320) / 32 * 32);
                for (int r0 = 0; r0 < rows; r0 += rb) {
                    const int nr = std::min(rb, rows - r0), nrp = (nr + 31) / 32 * 32;
                    float* effp = reinterpret_cast<float*>(scr + static_cast<size_t>(nrp) * nsb * 256);
                    w2_pack_q_kernel<<<static_cast<unsigned>((static_cast<size_t>(nrp / 32) * nsb * 1024 + 255) / 256), 256, 0, s>>>(W, rows, nsb, r0, nrp, scr);
                    w2_pack_eff_kernel<<<static_cast<unsigned>((static_cast<size_t>(nrp / 32) * nsb * 128 + 255) / 256), 256, 0, s>>>(W, rows, nsb, r0, nrp, effp);
                    const dim3 grid((nrp / 32 + kW2Waves - 1) / kW2Waves, (N + 63) / 64);
                    gemm_sk_w2p_kernel<<<grid, 128, 0, s>>>(scr, effp, nr, K, xh, xh + dl, reinterpret_cast<const float*>(xh + 3 * dl), N, out + r0, out_stride, accumulate ? 1 : 0);
                }
                return;
            }
        }
    }
    if (g_w2_nt >= 4) {   // 64 tokens per block: every decoded weight fragment feeds twice the WMMAs (gfx12 only by default)
        const dim3 grid((rows + kW2Rows * kW2Waves - 1) / (kW2Rows * kW2Waves), (N + 63) / 64);
        gemm_sk_w2_kernel<CODE, MODE, 4><<<grid, 128, 0, s>>>(W, rows, K, xh, xh + dl, (MODE & 1) ? xh + dm : nullptr, reinterpret_cast<const float*>(xh + 3 * dl), N, out, out_stride, accumulate ? 1 : 0);
        return;
    }
    const dim3 grid((rows + kW2Rows * kW2Waves - 1) / (kW2Rows * kW2Waves), (N + kW2Tok - 1) / kW2Tok);
    gemm_sk_w2_kernel<CODE, MODE, 2><<<grid, 128, 0, s>>>(W, rows, K, xh, xh + dl, (MODE & 1) ? xh + dm : nullptr, reinterpret_cast<const float*>(xh + 3 * dl), N, out, out_stride, accumulate ? 1 : 0);
}
