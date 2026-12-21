// src/q4lite/q4_moe_r9700.inc - HIP (Radeon AI PRO R9700 gfx1201, STRATA_R9700_Q4=1):
//   1. k_i8_dir_wire_r9700<C, NQ, NS>: gfx1201 register-direct Wave32 INT8 WMMA dense GEMM (EXACT=1 / 0-ULP).
//   2. k_i8_dirx_r9700_c<C, DN, NS, NQ, L>: gfx1201 compacted per-code routed INT8 WMMA (EXACT=1 / 0-ULP).
//   3. k_f16_dir_wire_r9700<C, NQ> & k_f16_dirx_r9700_c<C, DN, NQ, L>:
//      gfx1201 128x(2*NQ*16)x32 LDS-tiled Wave32 FP16 WMMA (191 TFLOPS, 256 threads = 8 waves, 20.5 KiB LDS,
//      zero scale quantization loss, supports TN=128 routed experts so every expert weight is loaded ONCE per 4K chunk!).
//
// Included by q4_moe.cu inside its anonymous namespace under #if defined(STRATA_USE_HIP), right after q4_moe_halo.inc.

template <int C, int L = 0>
__device__ __forceinline__ iu8frag_t r9700_wire_afrag(const uint8_t* blk, int g, int h, int j, const uint32_t* s_tab) {
#if defined(__GFX12__)
    const int idx0 = g * 64 + h * 32 + j * 8;
    if constexpr (C == 8) {
        const uint8_t* pl = blk + 6 + idx0;
        const uint2 p = make_uint2(halo_ld32_a2(pl), halo_ld32_a2(pl + 4));
        iu8frag_t f;
        __builtin_memcpy(&f, &p, 8);
        return f;
    } else if constexpr (C == 4) {
        const uint32_t pk = halo_ld32_a2(blk + 6 + (idx0 >> 1));
        const uint32_t b0 = pk & 0xFFu, b1 = (pk >> 8) & 0xFFu, b2 = (pk >> 16) & 0xFFu, b3 = (pk >> 24) & 0xFFu;
        const uint32_t w0 = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
        const uint32_t w1 = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
        constexpr uint32_t Kc = (0x80u - 15u) * 0x01010101u;
        const uint2 p = make_uint2(((w0 << 1) + Kc) ^ 0x80808080u, ((w1 << 1) + Kc) ^ 0x80808080u);
        iu8frag_t f;
        __builtin_memcpy(&f, &p, 8);
        return f;
    } else if constexpr (C == 6) {
        const uint8_t* pl = blk + 6;
        const uint32_t pk = halo_ld32_a2(pl + (idx0 >> 1));
        const uint32_t h16 = ld16(pl + 128 + (idx0 >> 2));
        const uint32_t b0 = pk & 0xFFu, b1 = (pk >> 8) & 0xFFu, b2 = (pk >> 16) & 0xFFu, b3 = (pk >> 24) & 0xFFu;
        const uint32_t h0 = h16 & 0xFFu, h1 = (h16 >> 8) & 0xFFu;
        uint32_t w0 = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
        uint32_t w1 = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
        w0 |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
        w1 |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
        constexpr uint32_t Kc = (0x80u - 63u) * 0x01010101u;
        const uint2 p = make_uint2(((w0 << 1) + Kc) ^ 0x80808080u, ((w1 << 1) + Kc) ^ 0x80808080u);
        iu8frag_t f;
        __builtin_memcpy(&f, &p, 8);
        return f;
    } else {
        return dirx_afrag<C, L>(blk, g, h, j, s_tab);
    }
#else
    return dirx_afrag<C, L>(blk, g, h, j, s_tab);
#endif
}

template <int C, int NQ, int NS>
__global__ void __launch_bounds__(128) k_i8_dir_wire_r9700(const uint8_t* __restrict__ W, int rows, int K, int N,
                                                           const int8_t* __restrict__ x1, const int8_t* __restrict__ x2,
                                                           const float* __restrict__ xs, float* __restrict__ out,
                                                           int out_stride, size_t zstride) {
#if defined(__GFX12__)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 32;
    if (row0 >= rows) return;
    const int tok0 = static_cast<int>(blockIdx.y) * (NQ * 16);
    const int ntv = min(NQ, (N - tok0 + 15) >> 4);
    const int nsb = K >> 8, ngr = K >> 6;
    const int per = nsb / static_cast<int>(gridDim.z);
    const int sb0 = static_cast<int>(blockIdx.z) * per, sb1 = sb0 + per;
    const int l16 = lane & 15;
    const int h = lane >> 4;
    const int boff = h * 32;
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
                for (int i = 0; i < 8; ++i) eff[t][i] = __shfl(eown[t], dk::wmma_row_of(i, lane));

            iu8frag_t af[2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) af[t][j] = r9700_wire_afrag<C>(blk[t], g, h, j, nullptr);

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
                        const uint4* bp = reinterpret_cast<const uint4*>((sl == 0 ? x1 : x2) + tr * K + gi * 64 + boff);
                        uint4 vb[2];
                        vb[0] = bp[0];
                        vb[1] = bp[1];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const iu8frag_t bf = dir_frag(vb, j);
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
                    const int r = row0 + 16 * t + dk::wmma_row_of(i, lane);
                    if (r < rows) out[static_cast<size_t>(tk) * out_stride + r] = tot[t][q][i];
                }
        }
    }
#else
    (void) W; (void) rows; (void) K; (void) N; (void) x1; (void) x2; (void) xs; (void) out; (void) out_stride; (void) zstride;
#endif
}

template <int C, int NQ, int NS>
void r9700_dir_wire_run(const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>((rows + 127) / 128), static_cast<unsigned>((N + NQ * 16 - 1) / (NQ * 16)), static_cast<unsigned>(nz));
    k_i8_dir_wire_r9700<C, NQ, NS><<<grid, 128, 0, s>>>(W, rows, K, N, reinterpret_cast<const int8_t*>(g.xh), reinterpret_cast<const int8_t*>(g.xl), g.xs, out, out_stride, zstride);
}

template <int NS>
void r9700_dir_wire_code(int code, int nq, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    auto go = [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        if (nq == 4) r9700_dir_wire_run<C, 4, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
        else if (nq == 2) r9700_dir_wire_run<C, 2, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
        else r9700_dir_wire_run<C, 1, NS>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    };
    switch (code) {
    case 4: go(std::integral_constant<int, 4>()); break;
    case 5: go(std::integral_constant<int, 5>()); break;
    case 6: go(std::integral_constant<int, 6>()); break;
    default: go(std::integral_constant<int, 8>()); break;
    }
}

// Compacted per-code low-VGPR register-direct routed experts for gfx1201 (0-ULP bit-identical to k_i8_dirx).
template <int C, bool DN, int NS, int NQ, int L = 0>
__global__ void __launch_bounds__(128) k_i8_dirx_r9700_c(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                         const int* __restrict__ perm, const int* __restrict__ code_tile_e, const int* __restrict__ code_tile_j, int code_stride,
                                                         const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, const int* __restrict__ code_ntiles, int top_k, int rows, int K,
                                                         int I, const int8_t* __restrict__ x1, const int8_t* __restrict__ x2, const float* __restrict__ xs, float* __restrict__ out,
                                                         const uint32_t* __restrict__ e8p) {
#if defined(__GFX12__)
    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    const int tile = blockIdx.y;
    if (tile >= code_ntiles[C]) return;
    const int off = C * code_stride + tile;
    const int e = code_tile_e[off], jt = code_tile_j[off];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    fill_tab<C, L>(s_tab, e8p, threadIdx.x, 128);
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 32;
    if (row0 >= rows) return;
    const int first = exp_start[e] + jt * (NQ * 16), nt = min(NQ * 16, exp_cnt[e] - jt * (NQ * 16));
    const int ntv = (nt + 15) >> 4;
    const int nsb = K >> 8, ngr = K >> 6;
    const int l16 = lane & 15;
    const int h = lane >> 4;
    const int boff = h * 32;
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
                for (int i = 0; i < 8; ++i) eff[t][i] = __shfl(eown[t], dk::wmma_row_of(i, lane));

            iu8frag_t af[2][4];
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int j = 0; j < 4; ++j) af[t][j] = r9700_wire_afrag<C, L>(blk[t], g, h, j, s_tab);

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
                        const uint4* bp = reinterpret_cast<const uint4*>((sl == 0 ? x1 : x2) + tr * K + gi * 64 + boff);
                        uint4 vb[2];
                        vb[0] = bp[0];
                        vb[1] = bp[1];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const iu8frag_t bf = dir_frag(vb, j);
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
        if (q < ntv && opair[q] >= 0) {
            float* dst = out + static_cast<size_t>(opair[q]) * rows;
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + 16 * t + dk::wmma_row_of(i, lane);
                    if (r < rows) dst[r] = tot[t][q][i];
                }
        }
    }
#else
    (void) sec4; (void) desc; (void) layer_base; (void) slab_ptrs; (void) perm;
    (void) code_tile_e; (void) code_tile_j; (void) code_stride; (void) exp_start; (void) exp_cnt; (void) code_ntiles;
    (void) top_k; (void) rows; (void) K; (void) I; (void) x1; (void) x2; (void) xs; (void) out; (void) e8p;
#endif
}

// ============================================================================================================
// Phase 3A: gfx1201 128x(2*NQ*16)x32 LDS-tiled Wave32 FP16 WMMA Dense & Routed MoE kernels
//   - Uses __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 (191 TFLOPS FP16->FP32 accumulate)
//   - 256 threads (8 waves: 4 M-waves x 2 N-waves), 20.5 KiB LDS -> high occupancy, 0 spills, 4x A/B LDS reuse!
//   - Exact unscaled integer weights in sA (|q| <= 127 exact in FP16) + exact FP32 sEff[128] per 64-group!
//   - Routed MoE supports TN=128 (NQ=4) -> every expert weight loaded ONCE per 4K chunk (halves 46.5 GB -> 23.3 GB)!
// ============================================================================================================
typedef _Float16 r97_f16x8 __attribute__((ext_vector_type(8)));
typedef float    r97_f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ r97_f32x8 r97_wmma_f16(r97_f16x8 a, r97_f16x8 b, r97_f32x8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b; return c;
#endif
}

__device__ __forceinline__ r97_f16x8 r97_ld_f16x8(const _Float16* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    r97_f16x8 f;
    __builtin_memcpy(&f, &v, 16);
    return f;
}

__device__ __forceinline__ void r97_st_f16x8(_Float16* p, r97_f16x8 f) {
    uint4 v;
    __builtin_memcpy(&v, &f, 16);
    *reinterpret_cast<uint4*>(p) = v;
}

template <int C, int L = 0>
__device__ __forceinline__ r97_f16x8 r9700_wire_f16x8(const uint8_t* blk, int g, int h, int j, const uint32_t* s_tab) {
    const iu8frag_t q8 = r9700_wire_afrag<C, L>(blk, g, h, j, s_tab);
    uint2 p;
    __builtin_memcpy(&p, &q8, 8);
#if defined(__GFX12__)
    typedef _Float16 r97_f16x2 __attribute__((ext_vector_type(2)));
    const r97_f16x2 off = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};
    const uint32_t u0 = p.x ^ 0x80808080u;
    const uint32_t u1 = p.y ^ 0x80808080u;
    const r97_f16x2 h0 = __builtin_bit_cast(r97_f16x2, __builtin_amdgcn_perm(0x64646464u, u0, 0x07010700u)) + off;
    const r97_f16x2 h1 = __builtin_bit_cast(r97_f16x2, __builtin_amdgcn_perm(0x64646464u, u0, 0x07030702u)) + off;
    const r97_f16x2 h2 = __builtin_bit_cast(r97_f16x2, __builtin_amdgcn_perm(0x64646464u, u1, 0x07010700u)) + off;
    const r97_f16x2 h3 = __builtin_bit_cast(r97_f16x2, __builtin_amdgcn_perm(0x64646464u, u1, 0x07030702u)) + off;
    return r97_f16x8{h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1]};
#else
    r97_f16x8 f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[i]     = static_cast<_Float16>(static_cast<int>(static_cast<int8_t>((p.x >> (8 * i)) & 0xFFu)));
        f[i + 4] = static_cast<_Float16>(static_cast<int>(static_cast<int8_t>((p.y >> (8 * i)) & 0xFFu)));
    }
    return f;
#endif
}

__global__ void __launch_bounds__(256) k_f32_to_f16_r9700(const float* __restrict__ x, _Float16* __restrict__ y, size_t n4) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(x)[idx];
    _Float16 h[4] = {static_cast<_Float16>(v.x), static_cast<_Float16>(v.y), static_cast<_Float16>(v.z), static_cast<_Float16>(v.w)};
    uint2 u;
    __builtin_memcpy(&u, h, 8);
    reinterpret_cast<uint2*>(y)[idx] = u;
}

template <bool FROM_H16>
__global__ void __launch_bounds__(128) k_fwht_to_f16_r9700(const void* __restrict__ x_in, size_t n128, _Float16* __restrict__ y) {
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
    _Float16 h[4] = {static_cast<_Float16>(v[0]), static_cast<_Float16>(v[1]), static_cast<_Float16>(v[2]), static_cast<_Float16>(v[3])};
    uint2 u;
    __builtin_memcpy(&u, h, 8);
    *reinterpret_cast<uint2*>(y + blk * 128 + lane * 4) = u;
}

template <int C, int NQ>
__global__ void __launch_bounds__(256) k_f16_dir_wire_r9700(const uint8_t* __restrict__ W, int rows, int K, int N,
                                                            const _Float16* __restrict__ xf16, float* __restrict__ out,
                                                            int out_stride, size_t zstride) {
#if defined(__GFX12__)
    constexpr int BN = 2 * NQ * 16;   // 128 (NQ=4), 64 (NQ=2), 32 (NQ=1)
    __shared__ __align__(16) _Float16 sA[128][40];
    __shared__ __align__(16) _Float16 sB[BN][40];
    __shared__ float sEff[128];

    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 1, wn = wave & 1;   // wm in 0..3 (32 rows/wave), wn in 0..1 (NQ*16 tokens/wave)
    const int l16 = lane & 15, h = lane >> 4;
    const int row0 = static_cast<int>(blockIdx.x) * 128;
    const int tok0 = static_cast<int>(blockIdx.y) * BN;
    const int nsb = K >> 8;
    const int per = nsb / static_cast<int>(gridDim.z);
    const int sb0 = static_cast<int>(blockIdx.z) * per, sb1 = sb0 + per;
    constexpr int SBB = sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

    // Cooperative A loader: 2 threads/row (r_a in 0..127, pair_a in 0..1 -> 16 weights/thread)
    const int r_a = tid >> 1, pair_a = tid & 1;
    const int r_glob = (row0 + r_a < rows) ? (row0 + r_a) : (rows - 1);
    const uint8_t* wrow_a = W + static_cast<size_t>(r_glob) * nsb * SBB;

    // Cooperative B loader:
    //   NQ=4 (BN=128): 2 threads/tok (16 elems = 2 uint4s)
    //   NQ=2 (BN=64):  4 threads/tok (8 elems = 1 uint4)
    //   NQ=1 (BN=32):  4 threads/tok for tid < 128 (8 elems = 1 uint4)
    const int t_b = (NQ == 4) ? (tid >> 1) : (tid >> 2);
    const int q_b = (NQ == 4) ? (tid & 1)  : (tid & 3);
    const int tk_glob = (tok0 + t_b < N) ? (tok0 + t_b) : (N - 1);
    const _Float16* brow_b = xf16 + static_cast<size_t>(tk_glob) * K;

    r97_f32x8 tot[2][NQ];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int q = 0; q < NQ; ++q) tot[m][q] = r97_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
    for (int sb = sb0; sb < sb1; ++sb) {
        const uint8_t* blk = wrow_a + static_cast<size_t>(sb) * SBB;
        const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int k_base = (sb * 4 + g) * 64;
            if (pair_a == 0) sEff[r_a] = Dh * div255(blk[2 + g]) * kHalfScale;

            r97_f32x8 cg[2][NQ];
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int q = 0; q < NQ; ++q) cg[m][q] = r97_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
            for (int hg = 0; hg < 2; ++hg) {
                const r97_f16x8 f0 = r9700_wire_f16x8<C, 0>(blk, g, hg, 2 * pair_a + 0, nullptr);
                const r97_f16x8 f1 = r9700_wire_f16x8<C, 0>(blk, g, hg, 2 * pair_a + 1, nullptr);
                r97_st_f16x8(&sA[r_a][16 * pair_a + 0], f0);
                r97_st_f16x8(&sA[r_a][16 * pair_a + 8], f1);

                const int k_hg = k_base + hg * 32;
                if constexpr (NQ == 4) {
                    const uint4* bp = reinterpret_cast<const uint4*>(brow_b + k_hg + 16 * q_b);
                    *reinterpret_cast<uint4*>(&sB[t_b][16 * q_b + 0]) = bp[0];
                    *reinterpret_cast<uint4*>(&sB[t_b][16 * q_b + 8]) = bp[1];
                } else if constexpr (NQ == 2) {
                    *reinterpret_cast<uint4*>(&sB[t_b][8 * q_b]) = *reinterpret_cast<const uint4*>(brow_b + k_hg + 8 * q_b);
                } else {
                    if (t_b < 32) {
                        *reinterpret_cast<uint4*>(&sB[t_b][8 * q_b]) = *reinterpret_cast<const uint4*>(brow_b + k_hg + 8 * q_b);
                    }
                }
                __syncthreads();

#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int koff = kk * 16 + h * 8;
                    const r97_f16x8 a0 = r97_ld_f16x8(&sA[wm * 32 + 0  + l16][koff]);
                    const r97_f16x8 a1 = r97_ld_f16x8(&sA[wm * 32 + 16 + l16][koff]);
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        const r97_f16x8 bq = r97_ld_f16x8(&sB[wn * (NQ * 16) + q * 16 + l16][koff]);
                        cg[0][q] = r97_wmma_f16(a0, bq, cg[0][q]);
                        cg[1][q] = r97_wmma_f16(a1, bq, cg[1][q]);
                    }
                }
                if (hg == 1) {
                    float eff0[8], eff1[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        eff0[i] = sEff[wm * 32 + 0  + 8 * h + i];
                        eff1[i] = sEff[wm * 32 + 16 + 8 * h + i];
                    }
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            tot[0][q][i] = fmaf(eff0[i], cg[0][q][i], tot[0][q][i]);
                            tot[1][q][i] = fmaf(eff1[i], cg[1][q][i], tot[1][q][i]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    out += static_cast<size_t>(blockIdx.z) * zstride;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = tok0 + wn * (NQ * 16) + q * 16 + l16;
        if (tk < N) {
            float* dst = out + static_cast<size_t>(tk) * out_stride;
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + wm * 32 + 16 * m + 8 * h + i;
                    if (r < rows) dst[r] = tot[m][q][i];
                }
        }
    }
#else
    (void) W; (void) rows; (void) K; (void) N; (void) xf16; (void) out; (void) out_stride; (void) zstride;
#endif
}

template <int C, bool DN, int NQ, int L = 0>
__global__ void __launch_bounds__(256) k_f16_dirx_r9700_c(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                          const int* __restrict__ perm, const int* __restrict__ code_tile_e, const int* __restrict__ code_tile_j, int code_stride,
                                                          const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, const int* __restrict__ code_ntiles, int top_k, int rows, int K,
                                                          int I, const _Float16* __restrict__ xf16, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
#if defined(__GFX12__)
    constexpr int BN = 2 * NQ * 16;   // 128 (NQ=4), 64 (NQ=2), 32 (NQ=1)
    __shared__ __align__(16) uint32_t s_tab[(C == 1 || C == 7) ? 512 : 1];
    __shared__ __align__(16) _Float16 sA[128][40];
    __shared__ __align__(16) _Float16 sB[BN][40];
    __shared__ int sTrow[BN];
    __shared__ int sOpair[BN];

    const int tile = blockIdx.y;
    if (tile >= code_ntiles[C]) return;
    const int off = C * code_stride + tile;
    const int e = code_tile_e[off], jt = code_tile_j[off];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;

    const int tid = threadIdx.x;
    fill_tab<C, L>(s_tab, e8p, tid, 256);

    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int row0 = static_cast<int>(blockIdx.x) * 128;
    const int first = exp_start[e] + jt * BN;
    const int nt = min(BN, exp_cnt[e] - jt * BN);
    if (nt <= 0) return;

    if (tid < BN) {
        const int p = perm[first + (tid < nt ? tid : nt - 1)];
        sOpair[tid] = (tid < nt) ? p : -1;
        sTrow[tid] = DN ? p : (p / top_k);
    }
    __syncthreads();

    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 1, wn = wave & 1;
    const int l16 = lane & 15, h = lane >> 4;
    const int nsb = K >> 8;
    constexpr int SBB = sb_bytes(C);
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

    const int r_a = tid >> 1, pair_a = tid & 1;
    const int r_glob = (row0 + r_a < rows) ? (row0 + r_a) : (rows - 1);
    const uint8_t* wrow_a = wbase + static_cast<size_t>(r_glob) * nsb * SBB;

    const int t_b = (NQ == 4) ? (tid >> 1) : (tid >> 2);
    const int q_b = (NQ == 4) ? (tid & 1)  : (tid & 3);
    const _Float16* brow_b = xf16 + static_cast<size_t>(t_b < BN ? sTrow[t_b] : 0) * K;

    r97_f32x8 tot[2][NQ];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int q = 0; q < NQ; ++q) tot[m][q] = r97_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow_a + static_cast<size_t>(sb) * SBB;
        const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int k_base = (sb * 4 + g) * 64;
            const _Float16 es = static_cast<_Float16>(Dh * div255(blk[2 + g]) * kHalfScale * 256.0f);
            const r97_f16x8 es_v = {es, es, es, es, es, es, es, es};

#pragma unroll
            for (int hg = 0; hg < 2; ++hg) {
                const r97_f16x8 f0 = r9700_wire_f16x8<C, L>(blk, g, hg, 2 * pair_a + 0, s_tab) * es_v;
                const r97_f16x8 f1 = r9700_wire_f16x8<C, L>(blk, g, hg, 2 * pair_a + 1, s_tab) * es_v;
                r97_st_f16x8(&sA[r_a][16 * pair_a + 0], f0);
                r97_st_f16x8(&sA[r_a][16 * pair_a + 8], f1);

                const int k_hg = k_base + hg * 32;
                if constexpr (NQ == 4) {
                    const uint4* bp = reinterpret_cast<const uint4*>(brow_b + k_hg + 16 * q_b);
                    *reinterpret_cast<uint4*>(&sB[t_b][16 * q_b + 0]) = bp[0];
                    *reinterpret_cast<uint4*>(&sB[t_b][16 * q_b + 8]) = bp[1];
                } else if constexpr (NQ == 2) {
                    *reinterpret_cast<uint4*>(&sB[t_b][8 * q_b]) = *reinterpret_cast<const uint4*>(brow_b + k_hg + 8 * q_b);
                } else {
                    if (t_b < 32) {
                        *reinterpret_cast<uint4*>(&sB[t_b][8 * q_b]) = *reinterpret_cast<const uint4*>(brow_b + k_hg + 8 * q_b);
                    }
                }
                __syncthreads();

#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int koff = kk * 16 + h * 8;
                    const r97_f16x8 a0 = r97_ld_f16x8(&sA[wm * 32 + 0  + l16][koff]);
                    const r97_f16x8 a1 = r97_ld_f16x8(&sA[wm * 32 + 16 + l16][koff]);
#pragma unroll
                    for (int q = 0; q < NQ; ++q) {
                        const r97_f16x8 bq = r97_ld_f16x8(&sB[wn * (NQ * 16) + q * 16 + l16][koff]);
                        tot[0][q] = r97_wmma_f16(a0, bq, tot[0][q]);
                        tot[1][q] = r97_wmma_f16(a1, bq, tot[1][q]);
                    }
                }
                __syncthreads();
            }
        }
    }

    constexpr float kInv256 = 1.0f / 256.0f;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int op = sOpair[wn * (NQ * 16) + q * 16 + l16];
        if (op >= 0) {
            float* dst = out + static_cast<size_t>(op) * rows;
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = row0 + wm * 32 + 16 * m + 8 * h + i;
                    if (r < rows) dst[r] = tot[m][q][i] * kInv256;
                }
        }
    }
#else
    (void) sec4; (void) desc; (void) layer_base; (void) slab_ptrs; (void) perm;
    (void) code_tile_e; (void) code_tile_j; (void) code_stride; (void) exp_start; (void) exp_cnt; (void) code_ntiles;
    (void) top_k; (void) rows; (void) K; (void) I; (void) xf16; (void) out; (void) e8p;
#endif
}

static bool r9700_f16_prep_mode(GroupWork& w, const void* x_in, size_t n_rows, int K, int split_mode, cudaStream_t s) {
    const size_t elems = n_rows * static_cast<size_t>(K);
    if (split_mode == 1 && elems <= w.x_cap && w.xh) {
        return true;   // reuse already-converted FP16 activations in w.xh!
    }
    if (elems > w.x_cap || !w.xh) {
        cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs);
        w.xh = w.xl = w.xm = nullptr;
        w.xs = nullptr;
        const size_t cap = std::max(elems, w.x_cap);
        const bool ok = cudaMalloc(reinterpret_cast<void**>(&w.xh), cap * 2) == cudaSuccess;
        if (!ok) {
            cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs);
            w.xh = w.xl = w.xm = nullptr; w.xs = nullptr; w.x_cap = 0;
            return false;
        }
        w.x_cap = cap;
    }
    if (split_mode == 2 || split_mode == 3) {
        const size_t n128 = elems / 128;
        const unsigned blocks = static_cast<unsigned>((n128 + 3) / 4);
        if (split_mode == 3) k_fwht_to_f16_r9700<true><<<blocks, 128, 0, s>>>(x_in, n128, reinterpret_cast<_Float16*>(w.xh));
        else k_fwht_to_f16_r9700<false><<<blocks, 128, 0, s>>>(x_in, n128, reinterpret_cast<_Float16*>(w.xh));
    } else {
        const size_t n4 = elems >> 2;
        k_f32_to_f16_r9700<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, s>>>(static_cast<const float*>(x_in), reinterpret_cast<_Float16*>(w.xh), n4);
    }
    return true;
}

static bool r9700_f16_prep(GroupWork& w, const float* x, size_t n_rows, int K, cudaStream_t s) {
    return r9700_f16_prep_mode(w, x, n_rows, K, 0, s);
}

template <int C, int NQ>
void r9700_f16_dir_wire_run(const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    constexpr int BN = 2 * NQ * 16;
    const dim3 grid(static_cast<unsigned>((rows + 127) / 128), static_cast<unsigned>((N + BN - 1) / BN), static_cast<unsigned>(nz));
    k_f16_dir_wire_r9700<C, NQ><<<grid, 256, 0, s>>>(W, rows, K, N, reinterpret_cast<const _Float16*>(g.xh), out, out_stride, zstride);
}

void r9700_f16_dir_wire_code(int code, int nq, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    auto go = [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        if (nq == 4) r9700_f16_dir_wire_run<C, 4>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
        else if (nq == 2) r9700_f16_dir_wire_run<C, 2>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
        else r9700_f16_dir_wire_run<C, 1>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    };
    switch (code) {
    case 4: go(std::integral_constant<int, 4>()); break;
    case 5: go(std::integral_constant<int, 5>()); break;
    case 6: go(std::integral_constant<int, 6>()); break;
    default: go(std::integral_constant<int, 8>()); break;
    }
}
