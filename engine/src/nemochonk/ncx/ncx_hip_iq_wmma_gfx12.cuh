// ncx_hip_iq_wmma_gfx12.cuh - RDNA4 (gfx1200/gfx1201) fused MoE grouped prefill kernels for all
// 6 GSQ-RCO IQ codecs (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S).
// Included from ncx_hip_iq.cuh (namespace ncx::hipiq, STRATA_USE_HIP).
//
// Design summary (covers 100% of MoE layers / independent c1 & c2 dispatch):
// 1. k_quant_zb_i8_gfx12: quantizes zb[T, 768] once per layer into INT8 (reusing the head of sc.h,
//    requiring 0 extra VRAM; sc.h is allocated for T*10*4096 floats >> T*(768+24) bytes).
// 2. Stages per-codec LUTs (1-8 KiB) in LDS to eliminate global LUT random gathers.
// 3. Cooperative half-warp 3-5 VMEM loads + permlanex16 / v_perm_b32 reduce per-superblock VMEM
//    instructions by up to 24x.
// 4. Exact int32 accumulation of (2*sc4 + 1) sub-scales per 128-element half-superblock cuts xsc
//    loads and FP32 conversions by 4x-8x.
// 5. Fuses act_relu2 + optional fwht128 + quant128 directly into the W1 epilogue, eliminating the
//    sc.h intermediate round-trip and separate k_expert_act_q8_hip launch.
// 6. Uses KT=256 staging with 3-bucket (NT_M = 1, 2, 4) grouped dispatch.
#pragma once

#if defined(__GFX12__)

__device__ __forceinline__ uint4 iq_rd128_u(const uint8_t* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint2 iq_rd64_u(const uint8_t* p) {
    uint2 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t iq_swap16(uint32_t v) {
    return __builtin_amdgcn_permlanex16(0, v, 0x76543210, 0xfedcba98, false, false);
}

// Cooperatively load a 32-byte array (1 byte per lane_sb) via 1 x uint4 per half-warp
// and distribute this half-warp's 16 bytes into my[0..3].
__device__ __forceinline__ void iq_split_32b_u8(const uint4 raw, int hh, uint32_t (&my)[4]) {
    const uint32_t even0 = __builtin_amdgcn_perm(raw.y, raw.x, 0x06040200u);
    const uint32_t even1 = __builtin_amdgcn_perm(raw.w, raw.z, 0x06040200u);
    const uint32_t odd0  = __builtin_amdgcn_perm(raw.y, raw.x, 0x07050301u);
    const uint32_t odd1  = __builtin_amdgcn_perm(raw.w, raw.z, 0x07050301u);
    const uint32_t send0 = (hh == 0) ? odd0 : even0;
    const uint32_t send1 = (hh == 0) ? odd1 : even1;
    const uint32_t recv0 = iq_swap16(send0);
    const uint32_t recv1 = iq_swap16(send1);
    if (hh == 0) {
        my[0] = even0; my[1] = even1; my[2] = recv0; my[3] = recv1;
    } else {
        my[0] = recv0; my[1] = recv1; my[2] = odd0;  my[3] = odd1;
    }
}

// Cooperatively load a 64-byte array (2 bytes per lane_sb) via 2 x uint4 per half-warp
// and distribute this half-warp's 16 x uint16 values into my[0..7].
__device__ __forceinline__ void iq_split_64b_u16(const uint4 r0, const uint4 r1, int hh, uint32_t (&my)[8]) {
    const uint32_t e0 = __builtin_amdgcn_perm(r0.y, r0.x, 0x05040100u);
    const uint32_t e1 = __builtin_amdgcn_perm(r0.w, r0.z, 0x05040100u);
    const uint32_t e2 = __builtin_amdgcn_perm(r1.y, r1.x, 0x05040100u);
    const uint32_t e3 = __builtin_amdgcn_perm(r1.w, r1.z, 0x05040100u);
    const uint32_t o0 = __builtin_amdgcn_perm(r0.y, r0.x, 0x07060302u);
    const uint32_t o1 = __builtin_amdgcn_perm(r0.w, r0.z, 0x07060302u);
    const uint32_t o2 = __builtin_amdgcn_perm(r1.y, r1.x, 0x07060302u);
    const uint32_t o3 = __builtin_amdgcn_perm(r1.w, r1.z, 0x07060302u);
    const uint32_t s0 = (hh == 0) ? o0 : e0;
    const uint32_t s1 = (hh == 0) ? o1 : e1;
    const uint32_t s2 = (hh == 0) ? o2 : e2;
    const uint32_t s3 = (hh == 0) ? o3 : e3;
    const uint32_t rv0 = iq_swap16(s0);
    const uint32_t rv1 = iq_swap16(s1);
    const uint32_t rv2 = iq_swap16(s2);
    const uint32_t rv3 = iq_swap16(s3);
    if (hh == 0) {
        my[0] = e0;  my[1] = e1;  my[2] = e2;  my[3] = e3;
        my[4] = rv0; my[5] = rv1; my[6] = rv2; my[7] = rv3;
    } else {
        my[0] = rv0; my[1] = rv1; my[2] = rv2; my[3] = rv3;
        my[4] = o0;  my[5] = o1;  my[6] = o2;  my[7] = o3;
    }
}

template <int CODE>
constexpr int iq_lds_grid_bytes() {
    if constexpr (CODE == DC_IQ2_S)        return 1024 * 8;  // 8,192 B
    else if constexpr (CODE == DC_IQ2_XS)  return  512 * 8;  // 4,096 B
    else if constexpr (CODE == DC_IQ2_XXS) return  256 * 8;  // 2,048 B
    else if constexpr (CODE == DC_IQ3_S)   return  512 * 4;  // 2,048 B
    else if constexpr (CODE == DC_IQ3_XXS) return  256 * 4;  // 1,024 B
    else                                   return 16;        // dummy
}

template <int CODE>
__device__ __forceinline__ void iq_load_lds_grid(uint8_t* grid_buf, int tid) {
    if constexpr (CODE == DC_IQ2_S) {
        auto* dst = reinterpret_cast<uint64_t*>(grid_buf);
        #pragma unroll
        for (int k = 0; k < 4; ++k) dst[tid + k * 256] = iqtab::iq2s_grid[tid + k * 256];
    } else if constexpr (CODE == DC_IQ2_XS) {
        auto* dst = reinterpret_cast<uint64_t*>(grid_buf);
        #pragma unroll
        for (int k = 0; k < 2; ++k) dst[tid + k * 256] = iqtab::iq2xs_grid[tid + k * 256];
    } else if constexpr (CODE == DC_IQ2_XXS) {
        auto* dst = reinterpret_cast<uint64_t*>(grid_buf);
        dst[tid] = iqtab::iq2xxs_grid[tid];
    } else if constexpr (CODE == DC_IQ3_S) {
        auto* dst = reinterpret_cast<uint32_t*>(grid_buf);
        #pragma unroll
        for (int k = 0; k < 2; ++k) dst[tid + k * 256] = iqtab::iq3s_grid[tid + k * 256];
    } else if constexpr (CODE == DC_IQ3_XXS) {
        auto* dst = reinterpret_cast<uint32_t*>(grid_buf);
        dst[tid] = iqtab::iq3xxs_grid[tid];
    }
}

// Decode one 256-element superblock and accumulate INT8 WMMA tiles into facc.
template <int CODE, int NT_M, int XSC_STRIDE>
__device__ __forceinline__ void iq_accum_sb_gfx12(
    const uint8_t* __restrict__ sb,
    const uint8_t* __restrict__ grid_buf,
    const int8_t* __restrict__ xs, int xs_stride,
    const float* __restrict__ xsc,
    int n, int hh,
    float (&facc)[NT_M][8]) {

    if constexpr (CODE == DC_IQ2_S) {
        const auto* s_grid = reinterpret_cast<const uint64_t*>(grid_buf);
        const float d_scale = iq_fp16(rd16_a2(sb)) * 0.125f;
        uint32_t my_qs[4], my_sgn[4];
        iq_split_32b_u8(iq_rd128_u(sb + 2 + hh * 16), hh, my_qs);
        iq_split_32b_u8(iq_rd128_u(sb + 34 + hh * 16), hh, my_sgn);
        const uint2 qhsc = iq_rd64_u(sb + 66 + hh * 8);
        const uint32_t px = iq_swap16(qhsc.x), py = iq_swap16(qhsc.y);
        const uint32_t qh0 = (hh == 0) ? qhsc.x : px, qh1 = (hh == 0) ? qhsc.y : py;
        const uint32_t sc0 = (hh == 0) ? px : qhsc.x, sc1 = (hh == 0) ? py : qhsc.y;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            ncx_i8 iacc[NT_M];
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) iacc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int sub16 = half * 8 + s;
                const int widx = sub16 >> 2, bsh = (sub16 & 3) * 8;
                const uint32_t qsb  = (my_qs[widx]  >> bsh) & 0xFFu;
                const uint32_t sgnb = (my_sgn[widx] >> bsh) & 0xFFu;
                const int ib = sub16 >> 1, ib_sh = (ib & 3) * 8;
                const uint32_t qhb = (((ib < 4) ? qh0 : qh1) >> ib_sh) & 0xFFu;
                const uint32_t scb = (((ib < 4) ? sc0 : sc1) >> ib_sh) & 0xFFu;
                const int l = (sub16 & 1) * 2 + hh;
                const uint32_t idx = qsb | ((qhb << (8 - 2 * l)) & 0x300u);
                const int isc = static_cast<int>(2u * ((sub16 & 1) ? (scb >> 4) : (scb & 0x0Fu)) + 1u);
                const uint64_t gval = s_grid[idx];
                const ncx_ifrag b = ncx_i2{
                    sign_negate4(static_cast<uint32_t>(gval), sgnb & 0xFu),
                    sign_negate4(static_cast<uint32_t>(gval >> 32), sgnb >> 4)
                };
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
                __builtin_amdgcn_s_setprio(1);
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    const ncx_ifrag a = ncx_load_a_i8_swz(xs, xs_stride, mi * 16 + n, sub16 * 16, hh);
                    itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                }
                __builtin_amdgcn_s_setprio(0);
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) iacc[mi][i] += isc * itile[mi][i];
            }
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi)
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q = mi * 16 + ncx_tok(i, hh);
                    facc[mi][i] = fmaf(static_cast<float>(iacc[mi][i]), d_scale * xsc[q * XSC_STRIDE + half], facc[mi][i]);
                }
        }
    } else if constexpr (CODE == DC_IQ3_XXS) {
        const auto* s_grid = reinterpret_cast<const uint32_t*>(grid_buf);
        const float d_scale = iq_fp16(rd16_a2(sb)) * 0.25f;
        uint32_t my_q16[8];
        iq_split_64b_u16(iq_rd128_u(sb + 2 + hh * 32), iq_rd128_u(sb + 18 + hh * 32), hh, my_q16);
        const uint4 aux_half = iq_rd128_u(sb + 66 + hh * 16);
        const uint32_t apx = iq_swap16(aux_half.x), apy = iq_swap16(aux_half.y);
        const uint32_t apz = iq_swap16(aux_half.z), apw = iq_swap16(aux_half.w);
        const uint32_t aux_lo[4] = {
            (hh == 0) ? aux_half.x : apx, (hh == 0) ? aux_half.y : apy,
            (hh == 0) ? aux_half.z : apz, (hh == 0) ? aux_half.w : apw
        };
        const uint32_t aux_hi[4] = {
            (hh == 1) ? aux_half.x : apx, (hh == 1) ? aux_half.y : apy,
            (hh == 1) ? aux_half.z : apz, (hh == 1) ? aux_half.w : apw
        };

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            ncx_i8 iacc[NT_M];
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) iacc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ib = half * 4 + s;
                const uint32_t aux = (half == 0) ? aux_lo[s] : aux_hi[s];
                const int isc = static_cast<int>(2u * (aux >> 28) + 1u);
                const uint32_t qp = my_q16[ib];  // t=0 in low 16b, t=1 in high 16b
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int sub16 = ib * 2 + t;
                    const int l = t * 2 + hh;
                    const uint32_t q16 = (t == 0) ? (qp & 0xFFFFu) : (qp >> 16);
                    const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
                    const ncx_ifrag b = ncx_i2{
                        sign_negate4(s_grid[q16 & 0xFFu], sgn & 0xFu),
                        sign_negate4(s_grid[q16 >> 8],    sgn >> 4)
                    };
                    __builtin_amdgcn_s_setprio(1);
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, xs_stride, mi * 16 + n, sub16 * 16, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
                    __builtin_amdgcn_s_setprio(0);
                }
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) iacc[mi][i] += isc * itile[mi][i];
            }
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi)
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q = mi * 16 + ncx_tok(i, hh);
                    facc[mi][i] = fmaf(static_cast<float>(iacc[mi][i]), d_scale * xsc[q * XSC_STRIDE + half], facc[mi][i]);
                }
        }
    } else if constexpr (CODE == DC_IQ2_XS) {
        const auto* s_grid = reinterpret_cast<const uint64_t*>(grid_buf);
        const float d_scale = iq_fp16(rd16_a2(sb)) * 0.125f;
        uint32_t my_q16[8];
        iq_split_64b_u16(iq_rd128_u(sb + 2 + hh * 32), iq_rd128_u(sb + 18 + hh * 32), hh, my_q16);
        const uint2 sc_all = iq_rd64_u(sb + 66);

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            ncx_i8 iacc[NT_M];
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) iacc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint32_t sc_word = (half == 0) ? sc_all.x : sc_all.y;
            #pragma unroll 2
            for (int s = 0; s < 8; ++s) {
                const int sub16 = half * 8 + s;
                const int ib = sub16 >> 1;
                const uint32_t scb = (sc_word >> ((ib & 3) * 8)) & 0xFFu;
                const int isc = static_cast<int>(2u * ((sub16 & 1) ? (scb >> 4) : (scb & 0x0Fu)) + 1u);
                const uint32_t qw = (sub16 & 1) ? (my_q16[ib] >> 16) : (my_q16[ib] & 0xFFFFu);
                const uint64_t gval = s_grid[qw & 511u];
                const uint8_t sgn = r4_ksigns(qw >> 9);
                const ncx_ifrag b = ncx_i2{
                    sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu),
                    sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4)
                };
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
                __builtin_amdgcn_s_setprio(1);
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) {
                    const ncx_ifrag a = ncx_load_a_i8_swz(xs, xs_stride, mi * 16 + n, sub16 * 16, hh);
                    itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                }
                __builtin_amdgcn_s_setprio(0);
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) iacc[mi][i] += isc * itile[mi][i];
            }
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi)
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q = mi * 16 + ncx_tok(i, hh);
                    facc[mi][i] = fmaf(static_cast<float>(iacc[mi][i]), d_scale * xsc[q * XSC_STRIDE + half], facc[mi][i]);
                }
        }
    } else if constexpr (CODE == DC_IQ2_XXS) {
        const auto* s_grid = reinterpret_cast<const uint64_t*>(grid_buf);
        const float d_scale = iq_fp16(rd16_a2(sb)) * 0.125f;
        const uint4 r0 = iq_rd128_u(sb + 2 + hh * 32);
        const uint4 r1 = iq_rd128_u(sb + 18 + hh * 32);
        // Each 8B group holds (gidx_u32, aux_u32): hh=0 loads ib=0..3, hh=1 loads ib=4..7
        const uint32_t gx_h[4] = {r0.x, r0.z, r1.x, r1.z};
        const uint32_t ax_h[4] = {r0.y, r0.w, r1.y, r1.w};

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            ncx_i8 iacc[NT_M];
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) iacc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ib = half * 4 + s;
                const uint32_t gx_p  = iq_swap16(gx_h[s]);
                const uint32_t aux_p = iq_swap16(ax_h[s]);
                const uint32_t gx  = (hh == half) ? gx_h[s] : gx_p;
                const uint32_t aux = (hh == half) ? ax_h[s] : aux_p;
                const int isc = static_cast<int>(2u * (aux >> 28) + 1u);
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int sub16 = ib * 2 + t;
                    const int l = t * 2 + hh;
                    const uint32_t idx = (gx >> (8 * l)) & 0xFFu;
                    const uint64_t gval = s_grid[idx];
                    const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
                    const ncx_ifrag b = ncx_i2{
                        sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu),
                        sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4)
                    };
                    __builtin_amdgcn_s_setprio(1);
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, xs_stride, mi * 16 + n, sub16 * 16, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
                    __builtin_amdgcn_s_setprio(0);
                }
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) iacc[mi][i] += isc * itile[mi][i];
            }
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi)
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q = mi * 16 + ncx_tok(i, hh);
                    facc[mi][i] = fmaf(static_cast<float>(iacc[mi][i]), d_scale * xsc[q * XSC_STRIDE + half], facc[mi][i]);
                }
        }
    } else if constexpr (CODE == DC_IQ3_S) {
        const auto* s_grid = reinterpret_cast<const uint32_t*>(grid_buf);
        const float d_scale = iq_fp16(rd16_a2(sb));
        uint32_t my_q16[8], my_sgn[4];
        iq_split_64b_u16(iq_rd128_u(sb + 2 + hh * 32), iq_rd128_u(sb + 18 + hh * 32), hh, my_q16);
        iq_split_32b_u8(iq_rd128_u(sb + 74 + hh * 16), hh, my_sgn);
        const uint2 qh_all = iq_rd64_u(sb + 66);
        const uint32_t sc_all = rd32_a2(sb + 106);

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            ncx_i8 iacc[NT_M];
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) iacc[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint32_t qh_word = (half == 0) ? qh_all.x : qh_all.y;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ib = half * 4 + s;
                const uint32_t qhb = (qh_word >> (s * 8)) & 0xFFu;
                const uint32_t scb = (sc_all >> ((ib >> 1) * 8)) & 0xFFu;
                const int isc = static_cast<int>(1u + 2u * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
                const uint32_t qp = my_q16[ib];
                ncx_i8 itile[NT_M];
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const int sub16 = ib * 2 + t;
                    const int l = t * 2 + hh;
                    const uint32_t q16 = (t == 0) ? (qp & 0xFFFFu) : (qp >> 16);
                    const uint32_t sgnb = (my_sgn[sub16 >> 2] >> ((sub16 & 3) * 8)) & 0xFFu;
                    const uint32_t i0 = (q16 & 0xFFu) | ((qhb << (8 - 2 * l)) & 256u);
                    const uint32_t i1 = (q16 >> 8)    | ((qhb << (7 - 2 * l)) & 256u);
                    const ncx_ifrag b = ncx_i2{
                        sign_negate4(s_grid[i0], sgnb & 0xFu),
                        sign_negate4(s_grid[i1], sgnb >> 4)
                    };
                    __builtin_amdgcn_s_setprio(1);
                    #pragma unroll
                    for (int mi = 0; mi < NT_M; ++mi) {
                        const ncx_ifrag a = ncx_load_a_i8_swz(xs, xs_stride, mi * 16 + n, sub16 * 16, hh);
                        itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
                    }
                    __builtin_amdgcn_s_setprio(0);
                }
                #pragma unroll
                for (int mi = 0; mi < NT_M; ++mi)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) iacc[mi][i] += isc * itile[mi][i];
            }
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi)
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q = mi * 16 + ncx_tok(i, hh);
                    facc[mi][i] = fmaf(static_cast<float>(iacc[mi][i]), d_scale * xsc[q * XSC_STRIDE + half], facc[mi][i]);
                }
        }
    } else {
        // Generic fallback (e.g., DC_IQ1_M) retaining pre-quantized zb, fused W1 epilogue, and 3-bucket dispatch
        #pragma unroll 1
        for (int sub16 = 0; sub16 < 16; ++sub16) {
            float wsc = 0.0f;
            const ncx_ifrag b = load_iq_ifrag<CODE>(sb, sub16, hh, wsc);
            ncx_i8 itile[NT_M];
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) itile[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
            __builtin_amdgcn_s_setprio(1);
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) {
                const ncx_ifrag a = ncx_load_a_i8_swz(xs, xs_stride, mi * 16 + n, sub16 * 16, hh);
                itile[mi] = ncx_wmma_i8(a, b, itile[mi]);
            }
            __builtin_amdgcn_s_setprio(0);
            const int half = sub16 >> 3;
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi)
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q = mi * 16 + ncx_tok(i, hh);
                    facc[mi][i] = fmaf(static_cast<float>(itile[mi][i]), wsc * xsc[q * XSC_STRIDE + half], facc[mi][i]);
                }
        }
    }
}

#endif  // __GFX12__

// 1. Per-layer pre-quantization of zb[T, 768] into INT8 (once per MoE layer).
__global__ void __launch_bounds__(192) k_quant_zb_i8_gfx12(
    const __nv_bfloat16* __restrict__ zb, int T,
    int8_t* __restrict__ zq, float* __restrict__ zsc) {
#if defined(__GFX12__)
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= T) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col0 = warp * 128 + lane * 4;
    const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * 768 + col0;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
    float sc = 0.f;
    uint32_t wh = 0u, wl = 0u;
    sm86q::quant128<false>(v, sc, wh, wl);
    *reinterpret_cast<uint32_t*>(zq + static_cast<size_t>(tok) * 768 + col0) = wh;
    if (lane == 0) zsc[static_cast<size_t>(tok) * 6 + warp] = sc;
#else
    (void)zb; (void)T; (void)zq; (void)zsc;
#endif
}

// 2. Fused W1 + act_relu2 + optional fwht128 + quant128 grouped prefill kernel.
template <int CODE, int NT_M>
__global__ void __launch_bounds__(256) k_expert_iq_w1_fused_gfx12(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ zq, const float* __restrict__ zsc, int K10, float clamp_scale,
    int8_t* __restrict__ aq, float* __restrict__ asc) {
#if defined(__GFX12__)
    constexpr int COLS = 768, KT = 256, GM = 16 * NT_M;
    constexpr int SBB = (CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 : 82);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;

    __shared__ union {
        struct {
            alignas(16) uint8_t grid[iq_lds_grid_bytes<CODE>()];
            alignas(16) int8_t xs[GM * KT];
            float xsc[GM * 2];
        } comp;
        alignas(16) float s_out[16][128];
    } sh;

    iq_load_lds_grid<CODE>(sh.comp.grid, tid);

    const int r0 = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int row = r0 + n;
    const uint8_t* rowp = d.base + static_cast<size_t>(row) * static_cast<size_t>(3 * SBB);

    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int sbi = 0; sbi < 3; ++sbi) {
        if (sbi > 0) __syncthreads();
        #pragma unroll
        for (int k = 0; k < NT_M; ++k) {
            const int idx = tid + k * 256;
            const int q = idx >> 4;
            const int c16 = idx & 15;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (q < cnt) {
                const int tok = order[s0 + q] / K10;
                v = *reinterpret_cast<const uint4*>(zq + static_cast<size_t>(tok) * COLS + sbi * KT + c16 * 16);
            }
            const int c8_0 = c16 * 2, c8_1 = c16 * 2 + 1;
            *reinterpret_cast<uint2*>(sh.comp.xs + q * KT + ((c8_0 ^ (q & 15)) << 3)) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(sh.comp.xs + q * KT + ((c8_1 ^ (q & 15)) << 3)) = make_uint2(v.z, v.w);
        }
        if (tid < GM * 2) {
            const int q = tid >> 1, c2 = tid & 1;
            sh.comp.xsc[tid] = (q < cnt) ? zsc[static_cast<size_t>(order[s0 + q] / K10) * 6 + sbi * 2 + c2] : 0.f;
        }
        __syncthreads();

        iq_accum_sb_gfx12<CODE, NT_M, 2>(rowp + static_cast<size_t>(sbi * SBB), sh.comp.grid, sh.comp.xs, KT, sh.comp.xsc, n, hh, facc);
    }

    const bool fw = (d.flags & 2) != 0;
    const int ch = static_cast<int>(blockIdx.x);
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) {
        __syncthreads();
        const int col_local = warp * 16 + n;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sh.s_out[ncx_tok(i, hh)][col_local] = act_relu2(facc[mi][i], clamp_scale);
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int ql = warp + pass * 8;
            const int m = mi * 16 + ql;
            if (m < cnt) {
                const int p = order[s0 + m];
                const float4 hv = *reinterpret_cast<const float4*>(&sh.s_out[ql][lane * 4]);
                float v[4] = {hv.x, hv.y, hv.z, hv.w};
                if (fw) warp_fwht128(v, lane);
                float sc = 0.f;
                uint32_t wh = 0u, wl = 0u;
                sm86q::quant128<false>(v, sc, wh, wl);
                *reinterpret_cast<uint32_t*>(aq + static_cast<size_t>(p) * 4096 + ch * 128 + lane * 4) = wh;
                if (lane == 0) asc[static_cast<size_t>(p) * 32 + ch] = sc;
            }
        }
    }
#else
    (void)tab; (void)order; (void)wl_e; (void)wl_s; (void)wl_c; (void)ng;
    (void)zq; (void)zsc; (void)K10; (void)clamp_scale; (void)aq; (void)asc;
#endif
}

// 3. Fast W2 grouped prefill kernel.
template <int CODE, int NT_M>
__global__ void __launch_bounds__(256) k_expert_iq_w2_fast_gfx12(
    const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e,
    const int* __restrict__ wl_s, const int* __restrict__ wl_c, const int* __restrict__ ng,
    const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(__GFX12__)
    constexpr int ROWS = 768, COLS = 4096, KT = 256, GM = 16 * NT_M;
    constexpr int SBB = (CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 : 82);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *ng) return;
    const int cnt = wl_c[it], s0 = wl_s[it];
    const ExpDesc d = tab[wl_e[it]];
    if (d.base == nullptr) return;
    const uint8_t* base = d.base + d.w2off;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;

    alignas(16) __shared__ uint8_t s_grid[iq_lds_grid_bytes<CODE>()];
    alignas(16) __shared__ int8_t xs[GM * KT];
    __shared__ float xsc[GM * 2];

    iq_load_lds_grid<CODE>(s_grid, tid);

    const int r0 = static_cast<int>(blockIdx.x) * 128 + warp * 16;
    const int row = r0 + n;
    const uint8_t* rowp = base + static_cast<size_t>(row) * static_cast<size_t>(16 * SBB);

    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;

    #pragma unroll 1
    for (int sbi = 0; sbi < 16; ++sbi) {
        if (sbi > 0) __syncthreads();
        #pragma unroll
        for (int k = 0; k < NT_M; ++k) {
            const int idx = tid + k * 256;
            const int q = idx >> 4;
            const int c16 = idx & 15;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (q < cnt) {
                v = *reinterpret_cast<const uint4*>(aq + static_cast<size_t>(order[s0 + q]) * COLS + sbi * KT + c16 * 16);
            }
            const int c8_0 = c16 * 2, c8_1 = c16 * 2 + 1;
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_0 ^ (q & 15)) << 3)) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(xs + q * KT + ((c8_1 ^ (q & 15)) << 3)) = make_uint2(v.z, v.w);
        }
        if (tid < GM * 2) {
            const int q = tid >> 1, c2 = tid & 1;
            xsc[tid] = (q < cnt) ? asc[static_cast<size_t>(order[s0 + q]) * 32 + sbi * 2 + c2] : 0.f;
        }
        __syncthreads();

        iq_accum_sb_gfx12<CODE, NT_M, 2>(rowp + static_cast<size_t>(sbi * SBB), s_grid, xs, KT, xsc, n, hh, facc);
    }

    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) y[static_cast<size_t>(order[s0 + m]) * ROWS + row] = facc[mi][i];
        }
#else
    (void)tab; (void)order; (void)wl_e; (void)wl_s; (void)wl_c; (void)ng;
    (void)aq; (void)asc; (void)y;
#endif
}

inline bool is_iq_fast_gfx12_code(int code) {
    return code == DC_IQ1_M || code == DC_IQ2_XXS || code == DC_IQ2_XS ||
           code == DC_IQ2_S || code == DC_IQ3_XXS || code == DC_IQ3_S;
}

template <int CODE>
inline void launch_iq_w1_fused_bkt3(
    const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
    int stride, const int* ng, int np, const int8_t* zq, const float* zsc, int K10, float cs,
    int8_t* aq, float* asc, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = std::min(512, np / 17 + 1);
    const int g2 = np / 33 + 1;
    k_expert_iq_w1_fused_gfx12<CODE, 1><<<dim3(4096 / 128, g0), 256, 0, st>>>(
        tab, order, b_e, b_s, b_c, ng + 0, zq, zsc, K10, cs, aq, asc);
    if (np > 16) k_expert_iq_w1_fused_gfx12<CODE, 2><<<dim3(4096 / 128, g1), 256, 0, st>>>(
        tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, zq, zsc, K10, cs, aq, asc);
    if (np > 32) k_expert_iq_w1_fused_gfx12<CODE, 4><<<dim3(4096 / 128, g2), 256, 0, st>>>(
        tab, order, b_e + 2 * stride, b_s + 2 * stride, b_c + 2 * stride, ng + 2, zq, zsc, K10, cs, aq, asc);
}

template <int CODE>
inline void launch_iq_w2_fast_bkt3(
    const ExpDesc* tab, const int* order, const int* b_e, const int* b_s, const int* b_c,
    int stride, const int* ng, int np, const int8_t* aq, const float* asc, float* y, cudaStream_t st) {
    const int g0 = std::min(512, np);
    const int g1 = std::min(512, np / 17 + 1);
    const int g2 = np / 33 + 1;
    k_expert_iq_w2_fast_gfx12<CODE, 1><<<dim3(768 / 128, g0), 256, 0, st>>>(
        tab, order, b_e, b_s, b_c, ng + 0, aq, asc, y);
    if (np > 16) k_expert_iq_w2_fast_gfx12<CODE, 2><<<dim3(768 / 128, g1), 256, 0, st>>>(
        tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, aq, asc, y);
    if (np > 32) k_expert_iq_w2_fast_gfx12<CODE, 4><<<dim3(768 / 128, g2), 256, 0, st>>>(
        tab, order, b_e + 2 * stride, b_s + 2 * stride, b_c + 2 * stride, ng + 2, aq, asc, y);
}

#define NCX_IQ_FAST_SWITCH(CODE_VAR, FN, ...) \
    switch (CODE_VAR) { \
        case DC_IQ1_M:   FN<DC_IQ1_M>(__VA_ARGS__);   break; \
        case DC_IQ2_XXS: FN<DC_IQ2_XXS>(__VA_ARGS__); break; \
        case DC_IQ2_XS:  FN<DC_IQ2_XS>(__VA_ARGS__);  break; \
        case DC_IQ2_S:   FN<DC_IQ2_S>(__VA_ARGS__);   break; \
        case DC_IQ3_XXS: FN<DC_IQ3_XXS>(__VA_ARGS__); break; \
        case DC_IQ3_S:   FN<DC_IQ3_S>(__VA_ARGS__);   break; \
        default: break; \
    }

inline void launch_iq_fast_w1_w2_gfx12(
    int c1, int c2,
    const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
    ExpertScratch& sc, int* order, int* b_e, int* b_s, int* b_c, int stride, int* ng,
    int cur_T, cudaStream_t st) {
    k_group_pairs_bucket_hip<<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, order, b_e, b_s, b_c, stride, ng);

    int8_t* zq = reinterpret_cast<int8_t*>(sc.h);
    const size_t zq_bytes = ((static_cast<size_t>(cur_T) * 768 + 255u) & ~255u);
    float* zsc = reinterpret_cast<float*>(zq + zq_bytes);
    k_quant_zb_i8_gfx12<<<cur_T, 192, 0, st>>>(sc.z, cur_T, zq, zsc);

    NCX_IQ_FAST_SWITCH(c1, launch_iq_w1_fused_bkt3, tab, order, b_e, b_s, b_c, stride, ng, np, zq, zsc, K10, clamp_scale, sc.aq, sc.as, st);
    if (g_probe) g_probe("x_w1");

    NCX_IQ_FAST_SWITCH(c2, launch_iq_w2_fast_bkt3, tab, order, b_e, b_s, b_c, stride, ng, np, sc.aq, sc.as, sc.y, st);
    if (g_probe) g_probe("x_w2");
}
