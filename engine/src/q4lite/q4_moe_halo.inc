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

__device__ __forceinline__ uint32_t halo_ld32_a2(const uint8_t* p) {
    return *reinterpret_cast<const halo_u32_a2_t*>(p);
}

// 16 wire weights of group g (0..3), k-slice j (0..3) directly into a gfx11 Wave32 iu8frag_t.
// Bit-identical to unpack8<C> + i8_decode8<C>; uses single 32-bit aligned(2) loads for S8_K / S4_K / S6_K.
template <int C>
__device__ __forceinline__ iu8frag_t halo_wire_afrag(const uint8_t* blk, int g, int j, const uint32_t* s_tab) {
#if defined(__GFX11__)
    if constexpr (C == 8) {
        const uint8_t* pl = blk + 6 + g * 64 + j * 16;
        uint32_t u[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) u[w] = halo_ld32_a2(pl + w * 4);
        iu8frag_t f;
        __builtin_memcpy(&f, u, 16);
        return f;
    } else if constexpr (C == 4) {
        const uint8_t* pl = blk + 6 + g * 32 + j * 8;
        const uint32_t p0 = halo_ld32_a2(pl);
        const uint32_t p1 = halo_ld32_a2(pl + 4);
        auto unpack4 = [](uint32_t pk, uint32_t& o0, uint32_t& o1) {
            const uint32_t b0 = pk & 0xFFu, b1 = (pk >> 8) & 0xFFu, b2 = (pk >> 16) & 0xFFu, b3 = (pk >> 24) & 0xFFu;
            const uint32_t w0 = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
            const uint32_t w1 = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
            constexpr uint32_t Kc = (0x80u - 15u) * 0x01010101u;
            o0 = ((w0 << 1) + Kc) ^ 0x80808080u;
            o1 = ((w1 << 1) + Kc) ^ 0x80808080u;
        };
        uint32_t u[4];
        unpack4(p0, u[0], u[1]);
        unpack4(p1, u[2], u[3]);
        iu8frag_t f;
        __builtin_memcpy(&f, u, 16);
        return f;
    } else if constexpr (C == 6) {
        const uint8_t* pl = blk + 6;
        const int idx0 = g * 64 + j * 16;
        const uint32_t p0 = halo_ld32_a2(pl + (idx0 >> 1));
        const uint32_t p1 = halo_ld32_a2(pl + (idx0 >> 1) + 4);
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
        unpack6(p0, ph & 0xFFFFu, u[0], u[1]);
        unpack6(p1, ph >> 16, u[2], u[3]);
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
                                                          int out_stride, size_t zstride) {
#if defined(__GFX11__)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 32;
    if (row0 >= rows) return;
    const int tok0 = static_cast<int>(blockIdx.y) * (NQ * 16);
    const int ntv = min(NQ, (N - tok0 + 15) >> 4);
    const int nsb = K >> 8, ngr = K >> 6;
    const int per = nsb / static_cast<int>(gridDim.z);
    const int sb0 = static_cast<int>(blockIdx.z) * per, sb1 = sb0 + per;
    const int l16 = lane & 15;
    constexpr int SBB = sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

    const uint8_t* wrow[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        wrow[t] = W + static_cast<size_t>(r < rows ? r : rows - 1) * nsb * SBB;
    }
    int trow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = tok0 + 16 * q + l16;
        trow[q] = tk < N ? tk : N - 1;
    }
    int srow[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) srow[i] = dk::wmma_row_of(i, lane);

    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;

#pragma unroll 1
    for (int sb = sb0; sb < sb1; ++sb) {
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
                for (int i = 0; i < 8; ++i) eff[t][i] = __shfl(eown[t], srow[i]);

            iu8frag_t af[2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) af[t][j] = halo_wire_afrag<C>(blk[t], g, j, nullptr);

            // q outside sl: keeps only cg[2] (16 VGPRs) live instead of cg[2][NQ] (64 VGPRs at NQ=4) -> 0 spills on gfx1151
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

    out += static_cast<size_t>(blockIdx.z) * zstride;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = tok0 + 16 * q + l16;
        if (q < ntv && tk < N) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + 16 * t + srow[i];
                    if (r < rows) out[static_cast<size_t>(tk) * out_stride + r] = tot[t][q][i];
                }
        }
    }
#endif
}

template <int C, int NQ, int NS>
void halo_dir_wire_run(const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 127) / 128), static_cast<unsigned>((N + NQ * 16 - 1) / (NQ * 16)), static_cast<unsigned>(nz));
    k_i8_dir_wire_halo<C, NQ, NS><<<grid, 128, 0, s>>>(W, rows, K, N, reinterpret_cast<const int8_t*>(g.xh), reinterpret_cast<const int8_t*>(g.xl), g.xs, out, out_stride, zstride);
}
template <int NS>
void halo_dir_wire_code(int code, int nq, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    auto go = [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        if (nq == 4) halo_dir_wire_run<C, 4, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
        else if (nq == 2) halo_dir_wire_run<C, 2, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
        else halo_dir_wire_run<C, 1, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    };
    switch (code) {
    case 4: go(std::integral_constant<int, 4>()); break;
    case 5: go(std::integral_constant<int, 5>()); break;
    case 6: go(std::integral_constant<int, 6>()); break;
    default: go(std::integral_constant<int, 8>()); break;
    }
}

// Low-VGPR register-direct routed experts for gfx1151 (same exact math and bit order as k_i8_dirx)
template <int C, bool DN, int NS, int NQ>
__global__ void __launch_bounds__(128) k_i8_dirx_halo(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                      const int* __restrict__ perm, const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start,
                                                      const int* __restrict__ exp_cnt, const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const int8_t* __restrict__ x1,
                                                      const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
#if defined(__GFX11__)
    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], jt = tile_j[tile];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    fill_tab<C>(s_tab, e8p, threadIdx.x, 128);
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 32;
    if (row0 >= rows) return;
    const int first = exp_start[e] + jt * (NQ * 16), nt = min(NQ * 16, exp_cnt[e] - jt * (NQ * 16));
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
    int srow[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) srow[i] = dk::wmma_row_of(i, lane);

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
                for (int i = 0; i < 8; ++i) eff[t][i] = __shfl(eown[t], srow[i]);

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
                    const int r = row0 + 16 * t + srow[i];
                    if (r < rows) out[static_cast<size_t>(opair[q]) * rows + r] = tot[t][q][i];
                }
        }
    }
#endif
}
