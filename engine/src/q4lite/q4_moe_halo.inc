// src/q4lite/q4_moe_halo.inc - HIP (Strix Halo gfx1151, STRATA_HALO_Q4=1):
//   1. k_i8_dir_wire_halo<C, NQ, NS>: register-direct Wave32 INT8 WMMA dense GEMM reading .strata S4_K/S5_K/S6_K/S8_K
//      wire superblocks straight into iu8frag_t registers.  0 B ws->dq/ws->de scratch, 0 dir_decode launches, low-VGPR
//      loop (q outside sl: cg[2] instead of cg[2][NQ] -> 48 fewer VGPRs at NQ=4, 0 spills), hoisted scale shuffles.
//      Exact bit-for-bit integer dot products and FP32 accumulation order as dir_decode<C> + k_i8_dir (safe in EXACT=1).
//   2. k_i8_dirx_halo<C, DN, NS, NQ>: low-VGPR routed-expert Wave32 INT8 WMMA (q outside sl, fast aligned(2) loads for
//      S4_K / S8_K, hoisted eff[2][8] scale shuffles).  Bit-identical to k_i8_dirx (safe in EXACT=1).
//
// Included by q4_moe.cu inside its anonymous namespace under #if defined(STRATA_USE_HIP), right after q4_moe_i8_direct.inc.

typedef uint32_t halo_u32_a2_t __attribute__((aligned(2)));
typedef uint2 halo_u64_a2_t __attribute__((aligned(2)));
typedef uint4 halo_u128_a2_t __attribute__((aligned(2)));

__device__ __forceinline__ uint32_t halo_ld32_a2(const uint8_t* p) {
    return *reinterpret_cast<const halo_u32_a2_t*>(p);
}
__device__ __forceinline__ uint2 halo_ld64_a2(const uint8_t* p) {
    return *reinterpret_cast<const halo_u64_a2_t*>(p);
}
__device__ __forceinline__ uint4 halo_ld128_a2(const uint8_t* p) {
    return *reinterpret_cast<const halo_u128_a2_t*>(p);
}

// 16 wire weights of group g (0..3), k-slice j (0..3) directly into a gfx11 Wave32 iu8frag_t.
// Bit-identical to unpack8<C> + i8_decode8<C>; uses aligned(2) vector loads for S8_K / S4_K / S6_K.
template <int C>
__device__ __forceinline__ iu8frag_t halo_wire_afrag(const uint8_t* blk, int g, int j, const uint32_t* s_tab) {
#if defined(__GFX11__)
    if constexpr (C == 8) {
        const uint4 v = halo_ld128_a2(blk + 6 + g * 64 + j * 16);
        iu8frag_t f;
        __builtin_memcpy(&f, &v, 16);
        return f;
    } else if constexpr (C == 4) {
        const uint2 p = halo_ld64_a2(blk + 6 + g * 32 + j * 8);
        auto unpack4 = [](uint32_t pk, uint32_t& o0, uint32_t& o1) {
            const uint32_t b0 = pk & 0xFFu, b1 = (pk >> 8) & 0xFFu, b2 = (pk >> 16) & 0xFFu, b3 = (pk >> 24) & 0xFFu;
            const uint32_t w0 = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
            const uint32_t w1 = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
            constexpr uint32_t Kc = (0x80u - 15u) * 0x01010101u;
            o0 = ((w0 << 1) + Kc) ^ 0x80808080u;
            o1 = ((w1 << 1) + Kc) ^ 0x80808080u;
        };
        uint32_t u[4];
        unpack4(p.x, u[0], u[1]);
        unpack4(p.y, u[2], u[3]);
        iu8frag_t f;
        __builtin_memcpy(&f, u, 16);
        return f;
    } else if constexpr (C == 6) {
        const uint8_t* pl = blk + 6;
        const int idx0 = g * 64 + j * 16;
        const uint2 p = halo_ld64_a2(pl + (idx0 >> 1));
        const uint32_t ph = halo_ld32_a2(pl + 128 + (idx0 >> 2));
        auto unpack6 = [](uint32_t pk, uint32_t h16, uint32_t& o0, uint32_t& o1) {
            const uint32_t b0 = pk & 0xFFu, b1 = (pk >> 8) & 0xFFu, b2 = (pk >> 16) & 0xFFu, b3 = (pk >> 24) & 0xFFu;
            const uint32_t h0 = h16 & 0xFFu, h1 = (h16 >> 8) & 0xFFu;
            uint32_t w0 = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
            uint32_t w1 = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
            w0 |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
            w1 |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
            constexpr uint32_t Kc = (0x80u - 63u) * 0x01010101u;
            o0 = ((w0 << 1) + Kc) ^ 0x80808080u;
            o1 = ((w1 << 1) + Kc) ^ 0x80808080u;
        };
        uint32_t u[4];
        unpack6(p.x, ph & 0xFFFFu, u[0], u[1]);
        unpack6(p.y, ph >> 16, u[2], u[3]);
        iu8frag_t f;
        __builtin_memcpy(&f, u, 16);
        return f;
    } else {
        return dirx_afrag<C>(blk, g, 0, j, s_tab);
    }
#else
    return dirx_afrag<C>(blk, g, 0, j, s_tab);
#endif
}

template <int C, int NQ, int NS>
__global__ void __launch_bounds__(128) k_i8_dir_wire_halo(const uint8_t* __restrict__ W, int rows, int K, int N,
                                                          const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                          const float* __restrict__ xs, float* __restrict__ out,
                                                          int out_stride, size_t zstride, uint16_t* __restrict__ out_h16 = nullptr) {
#if defined(__GFX11__)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // L2 block swizzle (same as k_i8_dir): group kSwizM M-tiles across N so CUs share x1/x2 in L2.
    constexpr int kSwizM = 4;
    const int nmb = static_cast<int>(gridDim.x), nnb = static_cast<int>(gridDim.y);
    const int bid = static_cast<int>(blockIdx.y) * nmb + static_cast<int>(blockIdx.x);
    const int grp_sz = kSwizM * nnb;
    const int grp = bid / grp_sz, rem = bid - grp * grp_sz;
    const int m_in_grp = min(kSwizM, nmb - grp * kSwizM);
    const int bx = grp * kSwizM + (rem % m_in_grp);
    const int by = rem / m_in_grp;
    const int row0 = (bx * 4 + warp) * 32;
    if (row0 >= rows) return;
    const int tok0 = by * (NQ * 16);
    const int ntv = min(NQ, (N - tok0 + 15) >> 4);
    const int nsb = K >> 8, ngr = K >> 6;
    const int per = nsb / static_cast<int>(gridDim.z);
    const int sb0 = static_cast<int>(blockIdx.z) * per, sb1 = sb0 + per;
    const int l16 = lane & 15;
    constexpr int SBB = sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

    const uint8_t* blk[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        blk[t] = W + (static_cast<size_t>(r < rows ? r : rows - 1) * nsb + static_cast<size_t>(sb0)) * SBB;
    }
    const int r0_base = lane >> 4;   // gfx11 wmma_row_of(i, lane) == 2 * i + (lane >> 4) (saves 7 VGPRs)
    const ptrdiff_t x2_delta = NS >= 2 ? (x2 - x1) : 0;

    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;

#pragma unroll 1
    for (int sb = sb0; sb < sb1; ++sb, blk[0] += SBB, blk[1] += SBB) {
        const float Dh[2] = {__half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[0])))),
                             __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[1]))))};
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            const float eown[2] = {Dh[0] * div255(blk[0][2 + g]) * kHalfScale, Dh[1] * div255(blk[1][2 + g]) * kHalfScale};
            float eff[2][8];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) eff[t][i] = __shfl(eown[t], 2 * i + r0_base);

            iu8frag_t af[2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) af[t][j] = halo_wire_afrag<C>(blk[t], g, j, nullptr);

            // q outside sl: keeps only cg[2] (16 VGPRs) live instead of cg[2][NQ] (64 VGPRs at NQ=4) -> 0 spills on gfx1151
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if (q < ntv) {
                    int tk = tok0 + 16 * q + l16;
                    tk = tk < N ? tk : N - 1;
                    const size_t tr = static_cast<size_t>(tk);
                    const float isq = xs[tr * ngr + gi];
                    const int8_t* b1 = x1 + tr * K + gi * 64;
                    iacc_t cg0 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                    iacc_t cg1 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                    {
                        uint4 vb[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) vb[j] = *reinterpret_cast<const uint4*>(b1 + j * 16);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            iu8frag_t bf;
                            __builtin_memcpy(&bf, &vb[j], 16);
                            cg0 = wmma_iu8(af[0][j], bf, cg0);
                            cg1 = wmma_iu8(af[1][j], bf, cg1);
                        }
                    }
                    if constexpr (NS >= 2) {
                        cg0 = cg0 * 254;
                        cg1 = cg1 * 254;
                        uint4 vb[4];
                        const int8_t* b2 = b1 + x2_delta;
#pragma unroll
                        for (int j = 0; j < 4; ++j) vb[j] = *reinterpret_cast<const uint4*>(b2 + j * 16);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            iu8frag_t bf;
                            __builtin_memcpy(&bf, &vb[j], 16);
                            cg0 = wmma_iu8(af[0][j], bf, cg0);
                            cg1 = wmma_iu8(af[1][j], bf, cg1);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tot[0][q][i] += (eff[0][i] * isq) * static_cast<float>(cg0[i]);
                        tot[1][q][i] += (eff[1][i] * isq) * static_cast<float>(cg1[i]);
                    }
                }
            }
        }
    }

    out += static_cast<size_t>(blockIdx.z) * zstride;
    // Coalesced epilogue store: transpose each 16-token x 32-row tile through LDS (bank-conflict-free stride 33)
    // so lanes 0..31 write 32 contiguous rows (128 B cache line) per token instead of 16 strided 4-byte scatters.
    __shared__ float sout[4][16][33];
    const int out_r = row0 + lane;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        if (q < ntv) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sout[warp][l16][16 * t + (2 * i + r0_base)] = tot[t][q][i];
                }
            __builtin_amdgcn_wave_barrier();
            if (out_r < rows) {
                const int t_end = min(16, N - (tok0 + 16 * q));
                for (int ti = 0; ti < t_end; ++ti) {
                    if (out_h16) out_h16[static_cast<size_t>(tok0 + 16 * q + ti) * out_stride + out_r] = __half_as_ushort(__float2half_rn(sout[warp][ti][lane]));
                    else out[static_cast<size_t>(tok0 + 16 * q + ti) * out_stride + out_r] = sout[warp][ti][lane];
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
#endif
}

template <int C, int NQ, int NS>
void halo_dir_wire_run(const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s, uint16_t* out_h16 = nullptr) {
    const dim3 grid(static_cast<unsigned>((rows + 127) / 128), static_cast<unsigned>((N + NQ * 16 - 1) / (NQ * 16)), static_cast<unsigned>(nz));
    k_i8_dir_wire_halo<C, NQ, NS><<<grid, 128, 0, s>>>(W, rows, K, N, reinterpret_cast<const int8_t*>(g.xh), reinterpret_cast<const int8_t*>(g.xl), g.xs, out, out_stride, zstride, out_h16);
}
template <int NS>
void halo_dir_wire_code(int code, int nq, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s, uint16_t* out_h16 = nullptr) {
    auto go = [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        if (nq == 4) halo_dir_wire_run<C, 4, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s, out_h16);
        else if (nq == 2) halo_dir_wire_run<C, 2, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s, out_h16);
        else halo_dir_wire_run<C, 1, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s, out_h16);
    };
    switch (code) {
    case 4: go(std::integral_constant<int, 4>()); break;
    case 5: go(std::integral_constant<int, 5>()); break;
    case 6: go(std::integral_constant<int, 6>()); break;
    default: go(std::integral_constant<int, 8>()); break;
    }
}

// Low-VGPR register-direct routed experts for gfx1151 (same exact math and bit order as k_i8_dirx).
// min_nt > 0 (fast-mode hybrid bucketed C64): skips tiles with nt < min_nt (handled by k_halo_bucketed_moe_vdot4).
template <int C, bool DN, int NS, int NQ>
__global__ void __launch_bounds__(128) k_i8_dirx_halo(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                      const int* __restrict__ perm, const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start,
                                                      const int* __restrict__ exp_cnt, const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const int8_t* __restrict__ x1,
                                                      const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p, int min_nt = 0) {
#if defined(__GFX11__)
    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], jt = tile_j[tile];
    const int ecnt = exp_cnt[e];
    if (ecnt < min_nt) return;
    const int first = exp_start[e] + jt * (NQ * 16), nt = min(NQ * 16, ecnt - jt * (NQ * 16));
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    fill_tab<C>(s_tab, e8p, threadIdx.x, 128);
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 32;
    if (row0 >= rows) return;
    const int ntv = (nt + 15) >> 4;
    const int nsb = K >> 8, ngr = K >> 6;
    const int l16 = lane & 15;
    constexpr int SBB = sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

    const uint8_t* wrow[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        wrow[t] = wbase + static_cast<size_t>(r < rows ? r : rows - 1) * nsb * SBB;
    }
    const int* pairs = perm + first;
    int trow[NQ];
    int opair[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int ix = 16 * q + l16;
        const int p = pairs[ix < nt ? ix : nt - 1];
        opair[q] = ix < nt ? p : -1;
        trow[q] = DN ? p : p / top_k;
    }
    const int r0_base = lane >> 4;   // gfx11 wmma_row_of(i, lane) == 2 * i + (lane >> 4) (saves 7 VGPRs -> 0 spills on C=6!)

    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk[2] = {wrow[0] + static_cast<size_t>(sb) * SBB, wrow[1] + static_cast<size_t>(sb) * SBB};
        const float Dh[2] = {__half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[0])))),
                             __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk[1]))))};
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            const float eown[2] = {Dh[0] * div255(blk[0][2 + g]) * kHalfScale, Dh[1] * div255(blk[1][2 + g]) * kHalfScale};
            float eff[2][8];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) eff[t][i] = __shfl(eown[t], 2 * i + r0_base);

            iu8frag_t af[2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) af[t][j] = halo_wire_afrag<C>(blk[t], g, j, s_tab);

#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if (q < ntv) {
                    const size_t tr = static_cast<size_t>(trow[q]);
                    const float isq = xs[tr * ngr + gi];
                    iacc_t cg0 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
                    iacc_t cg1 = iacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int sl = 0; sl < NS; ++sl) {
                        if (sl == 1) {
                            cg0 = cg0 * 254;
                            cg1 = cg1 * 254;
                        }
                        const uint4* bp = reinterpret_cast<const uint4*>((sl == 0 ? x1 : x2) + tr * K + gi * 64);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint4 vj = bp[j];
                            iu8frag_t bf;
                            __builtin_memcpy(&bf, &vj, 16);
                            cg0 = wmma_iu8(af[0][j], bf, cg0);
                            cg1 = wmma_iu8(af[1][j], bf, cg1);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tot[0][q][i] += (eff[0][i] * isq) * static_cast<float>(cg0[i]);
                        tot[1][q][i] += (eff[1][i] * isq) * static_cast<float>(cg1[i]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        if (opair[q] >= 0) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + 16 * t + (2 * i + r0_base);
                    if (r < rows) out[static_cast<size_t>(opair[q]) * rows + r] = tot[t][q][i];
                }
        }
    }
#endif
}

// STRATA_HALO_Q4 (fast form): Bucketed Wave32 v_dot4_i32_iu8 (__dp4a) grouped MoE for sparse tiles.
// ONLY_LT8 = true  : hybrid C64 mode (processes ONLY tiles with cnt in 1..7, leaving cnt >= 8 to k_i8_dirx_halo WMMA; 0 padding waste!).
// ONLY_LT8 = false : grouped_gu/dn mode (processes ALL cnt in 1..16 in chunks of 8 via v_dot4 instead of FP32 scalar k_grouped).
template <bool DN, bool ONLY_LT8>
__global__ void __launch_bounds__(128) k_halo_bucketed_moe_vdot4(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base,
                                                                 const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                                                 const int* __restrict__ tile_e, const int* __restrict__ tile_j,
                                                                 const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
                                                                 const int* __restrict__ ntiles, int tile_stride, int top_k, int rows, int K, int I,
                                                                 const Q8Blk* __restrict__ act_q8, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], jt = tile_j[tile];
    const int ecnt = exp_cnt[e];
    if constexpr (ONLY_LT8) {
        if (ecnt >= 8) return;
    }
    const int start = exp_start[e] + jt * tile_stride;
    const int cnt = min(tile_stride, ecnt - jt * tile_stride);
    const int e_glob = layer_base + e;
    const ExpertDesc d = desc[e_glob];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e_glob] : sec4 + d.off;
    if (!slab) return;
    const int code = DN ? d.dn_code : d.gu_code;
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * 4 + warp) * kGRB;
    const int nsb = K >> 8, ngr = K >> 6;
    constexpr int kChunk = ONLY_LT8 ? 7 : 8;

    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        const uint8_t* rp[kGRB];
#pragma unroll
        for (int r = 0; r < kGRB; ++r) rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
        for (int t0 = 0; t0 < cnt; t0 += kChunk) {
            const int n_here = min(kChunk, cnt - t0);
            const void* ap[kChunk];
            int pp[kChunk];
#pragma unroll
            for (int t = 0; t < kChunk; ++t) {
                pp[t] = t < n_here ? perm[start + t0 + t] : perm[start + t0];
                ap[t] = act_q8 + static_cast<size_t>(DN ? pp[t] : pp[t] / top_k) * ngr;
            }
            float acc[kGRB][kChunk];
            row_dot<C, true, kGRB, kChunk>(rp, nsb, ap, n_here, lane, s_tab, acc);
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < kGRB; ++r)
                    if (row0 + r < rows)
#pragma unroll
                        for (int t = 0; t < kChunk; ++t)
                            if (t < n_here) out[static_cast<size_t>(pp[t]) * rows + row0 + r] = acc[r][t];
            }
            if constexpr (ONLY_LT8) break;
        }
    });
}

struct HaloQ8Ws {
    Q8Blk* buf = nullptr;
    size_t cap = 0;
};
std::mutex g_hq8_mu;
std::map<cudaStream_t, HaloQ8Ws>& halo_q8_map() {
    static std::map<cudaStream_t, HaloQ8Ws> m;
    return m;
}
inline Q8Blk* halo_q8_quant(const float* x, size_t n_rows, int K, cudaStream_t s) {
    const size_t need = n_rows * static_cast<size_t>(K >> 6);
    HaloQ8Ws* ws;
    {
        std::lock_guard<std::mutex> lk(g_hq8_mu);
        ws = &halo_q8_map()[s];
    }
    if (need > ws->cap) {
        cudaFree(ws->buf);
        ws->buf = nullptr;
        ws->cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&ws->buf), need * sizeof(Q8Blk)) != cudaSuccess) {
            ws->buf = nullptr;
            return nullptr;
        }
        ws->cap = need;
    }
    strata::q4lite::gpu::quant_q8(x, ws->buf, static_cast<int>(n_rows), K, false, s);
    return ws->buf;
}
inline void halo_q8_release() {
    std::lock_guard<std::mutex> lk(g_hq8_mu);
    for (auto& kv : halo_q8_map()) cudaFree(kv.second.buf);
    halo_q8_map().clear();
}

// STRATA_HALO_Q4 (exact & fast): wire-direct S8_K small-row GEMM (rows <= 8, e.g. hc_pre inject [4 x 8192]).
// One warp per token, reads x [N][K] ONCE coalesced across all R rows, reads wire S8_K directly (works when qp == nullptr!),
// eliminates 16x-padded FP16 WMMA fallback (launch_w2) on hc_pre inject (80x per chunk). Exact FP32 arithmetic.
template <int R>
__global__ void __launch_bounds__(128) k_halo_s8_rows_tok(const uint8_t* __restrict__ W, int rows, int K, int N,
                                                          const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    const int t = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= N) return;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    constexpr int SBB = sb_bytes(8);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const float* xr = x + static_cast<size_t>(t) * K;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const float4 xa = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0);
        const float4 xb = *reinterpret_cast<const float4*>(xr + sb * 256 + idx0 + 4);
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = r < rows ? r : rows - 1;
            const uint8_t* blk = W + (static_cast<size_t>(rr) * nsb + sb) * SBB;
            const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
            const float eff = Dh * div255(blk[2 + g]);
            const uint32_t ww[2] = {halo_ld32_a2(blk + 6 + idx0), halo_ld32_a2(blk + 6 + idx0 + 4)};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                s = fmaf(static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)), xs[j], s);
            acc[r] = fmaf(eff, s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            float v = acc[r];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
            if (lane == 0) out[static_cast<size_t>(t) * out_stride + r] = v;
        }
    }
}

// STRATA_HALO_Q4: Fused FWHT-128 + INT8 activation split (FP32 or FP16 input -> q1, [q2], sc) in 1 kernel.
// Eliminates intermediate rotated float buffer (pj_r_: 128 MB/layer) and GDN y16->f32 widening (96 MB/layer)!
// FP32 path is bit-identical to fwht128 + k_split_act_i8<NS>.
template <bool FROM_H16, int NS>
__global__ void __launch_bounds__(128) k_halo_fwht_split_i8(const void* __restrict__ x_in, size_t n128,
                                                            int8_t* __restrict__ q1, int8_t* __restrict__ q2,
                                                            float* __restrict__ sc_out) {
    const size_t blk = static_cast<size_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (blk >= n128) return;
    const int lane = threadIdx.x & 31;
    float v[4];
    if constexpr (FROM_H16) {
        const uint2 h4 = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(x_in) + blk * 128 + lane * 4);
        v[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(h4.x & 0xFFFFu)));
        v[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(h4.x >> 16)));
        v[2] = __half2float(__ushort_as_half(static_cast<unsigned short>(h4.y & 0xFFFFu)));
        v[3] = __half2float(__ushort_as_half(static_cast<unsigned short>(h4.y >> 16)));
    } else {
        const float4 f = *reinterpret_cast<const float4*>(static_cast<const float*>(x_in) + blk * 128 + lane * 4);
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    }
    dk::fwht128_warp(v, lane);
    // Half-warp max reduction: lanes 0..15 = group 0 (64 vals), lanes 16..31 = group 1 (64 vals)
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, off));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    uint32_t h = 0, l = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u = v[i] * inv;
        const float r = rintf(u);
        h |= (static_cast<uint32_t>(static_cast<int>(r)) & 0xFFu) << (8 * i);
        if constexpr (NS >= 2) {
            const float d = rintf((u - r) * 254.0f);
            l |= (static_cast<uint32_t>(static_cast<int>(d)) & 0xFFu) << (8 * i);
        }
    }
    *reinterpret_cast<uint32_t*>(q1 + blk * 128 + lane * 4) = h;
    if constexpr (NS >= 2) *reinterpret_cast<uint32_t*>(q2 + blk * 128 + lane * 4) = l;
    if ((lane & 15) == 0) {
        sc_out[blk * 2 + (lane >> 4)] = (NS >= 2) ? (am / (127.0f * 254.0f)) : (am / 127.0f);
    }
}
