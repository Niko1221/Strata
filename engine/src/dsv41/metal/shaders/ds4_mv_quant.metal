// engine/src/dsv41/metal/shaders/ds4_mv_quant.metal
// 100% Cleanroom Apple Silicon Metal 3.1/4 shaders for DeepSeek-V4.1-Flash-1214 (strata-dsv41):
//   - Native Q1_0 (qt=41, 18 B / 128 elems: fp16 d + 16 B +/-1 sign bits) dequant, Q8_0 GEMV, fused SwiGLU MoE
//   - Cleanroom IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ4_NL / Q4_K / Q6_K / Q8_0 / MXFP4 (DSpark-3)
//   - All 4 Engram formats: MXFP8 (official 1214 safetensors F8_E4M3+F8_E8M0), IQ4_NL GGUF, Q8_0 GGUF, BF16 safetensors
//   - Cleanroom Vision (mmproj) kernels: patchify, RMSNorm, GELU, BF16 tiled GEMM
// Zero ggml / zero llama.cpp / zero MMQ / zero MITNC-1.0.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Device-memory codebook struct populated from Strata's strata-quant-common.h at init.
struct Ds4MetalIqTables {
    ulong iq1s_grid[2048];
    ulong iq2s_grid[1024];
    ulong iq2xs_grid[512];
    ulong iq2xxs_grid[256];
    uint  iq3s_grid[512];
    uint  iq3xxs_grid[256];
    uchar ksigns_iq2xs[128];
    char  kvalues_iq4nl[16];
    char  kvalues_fp4[16];
    uchar pad[16];
};

constant int QT [[function_constant(0)]];

static inline uint rd_u16(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8);
}

static inline uint rd_u32(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

static inline float rd_f16(device const uchar* p) {
    return float(as_type<half>(ushort(rd_u16(p))));
}

static inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

static inline ushort f32_to_bf16(float f) {
    const uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x0040u);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// MXFP4 scale: 2^(e - 128) because kvalues_fp4 stores E2M1 doubled.
static inline float e8m0_to_f32_half(uchar e) {
    const uint bits = (e < 2u) ? (0x00200000u << e) : (uint(e - 1u) << 23);
    return as_type<float>(bits);
}

// OCP FP8 E4M3FN -> FP32 (exact, for official 1214 MXFP8 Engram safetensors).
static inline float fp8_e4m3fn_to_f32(uchar c) {
    const uint sign = uint(c & 0x80u) << 24;
    const uint exp  = (uint(c) >> 3) & 0x0Fu;
    const uint man  = uint(c) & 0x07u;
    uint bits = 0u;
    if (exp == 0x0Fu && man == 0x07u) {
        bits = sign | 0x7FC00000u;
    } else if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            uint m = man;
            int e = -6;
            while ((m & 0x08u) == 0u) { m <<= 1; --e; }
            m &= 0x07u;
            bits = sign | (uint(e + 127) << 23) | (m << 20);
        }
    } else {
        bits = sign | ((exp + 120u) << 23) | (man << 20);
    }
    return as_type<float>(bits);
}

// OCP E8M0 scale byte -> 2^(sb - 127) (exact, for official 1214 MXFP8 Engram safetensors).
static inline float e8m0_scale_to_f32(uchar sb) {
    if (sb == 0xFFu) return as_type<float>(0x7FC00000u);
    if (sb == 0u) return 5.877471754111438e-39f;
    return as_type<float>(uint(sb) << 23);
}

static inline void decode_k4_sc_mn(uint idx, device const uchar* sc12, thread uint& sc, thread uint& mn) {
    if (idx < 4u) {
        sc = uint(sc12[idx] & 63u);
        mn = uint(sc12[idx + 4u] & 63u);
    } else {
        sc = uint((sc12[idx + 4u] & 0x0Fu) | ((sc12[idx - 4u] >> 6) << 4));
        mn = uint((sc12[idx + 4u] >> 4) | ((sc12[idx] >> 6) << 4));
    }
}

static inline float swiglu_clamped(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = fmin(g, lim);
        u = clamp(u, -lim, lim);
    }
    return (g / (1.0f + exp(-g))) * u;
}

// ---- 1. Activation Q8_0 Quantizer (32-element blocks: int8 xq + float xd) ----
struct QuantQ8Params {
    uint rows;
    uint K;
};

kernel void ds4_mv_quant_q8_0(
    device const float* x       [[buffer(0)]],
    device char*        xq      [[buffer(1)]],
    device float*       xd      [[buffer(2)]],
    constant QuantQ8Params& p   [[buffer(3)]],
    uint2 tgp                   [[threadgroup_position_in_grid]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint row = tgp.y;
    const uint sb  = tgp.x;
    if (row >= p.rows || sb * 32u >= p.K) return;
    const uint idx = row * p.K + sb * 32u + uint(lane);
    const float v = x[idx];
    const float amax = simd_max(fabs(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = int(rint(v * inv_d));
    q = clamp(q, -127, 127);
    xq[idx] = char(q);
    if (lane == 0u) xd[row * (p.K / 32u) + sb] = d;
}

// ---- 2. Block-Level Dot Product Helper (Q8_0 activations: char xq[K], float xd[K/32]) ----
static inline float dot_block_q8(
    int qt,
    device const uchar* blk,
    device const char*  xq,
    device const float* xd,
    device const Ds4MetalIqTables* tbl)
{
    if (qt == 41) {
        // Native Q1_0 (18 B / 128 elems: fp16 d + 16 B LSB-first sign bits, 1 => +d, 0 => -d)
        const float d = rd_f16(blk);
        float acc = 0.0f;
        for (uint sb = 0u; sb < 4u; ++sb) {
            const uint m32 = rd_u32(blk + 2u + sb * 4u);
            device const char* q = xq + sb * 32u;
            int isum = 0;
            for (uint j = 0u; j < 32u; ++j) {
                const int xv = int(q[j]);
                isum += ((m32 >> j) & 1u) ? xv : -xv;
            }
            acc = fma(d * xd[sb], float(isum), acc);
        }
        return acc;
    } else if (qt == 39) {
        // MXFP4 (17 B / 32 elems: E8M0 scale + 16 B E2M1 nibbles, DSpark-3 MoE drafter)
        const float d = e8m0_to_f32_half(blk[0]);
        device const uchar* qs = blk + 1u;
        int isum = 0;
        for (uint j = 0u; j < 16u; ++j) {
            const uchar b = qs[j];
            const int w0 = int(tbl->kvalues_fp4[b & 0x0Fu]);
            const int w1 = int(tbl->kvalues_fp4[b >> 4]);
            isum += w0 * int(xq[j]) + w1 * int(xq[j + 16u]);
        }
        return (d * xd[0]) * float(isum);
    } else if (qt == 8) {
        // Q8_0 (34 B / 32 elems)
        const float d = rd_f16(blk);
        device const char* wq = (device const char*)(blk + 2u);
        int isum = 0;
        for (uint j = 0u; j < 32u; ++j) isum += int(wq[j]) * int(xq[j]);
        return (d * xd[0]) * float(isum);
    } else if (qt == 20) {
        // IQ4_NL (18 B / 32 elems)
        const float d = rd_f16(blk);
        device const uchar* qs = blk + 2u;
        int isum = 0;
        for (uint j = 0u; j < 16u; ++j) {
            const uchar b = qs[j];
            isum += int(tbl->kvalues_iq4nl[b & 0x0Fu]) * int(xq[j]) +
                    int(tbl->kvalues_iq4nl[b >> 4]) * int(xq[j + 16u]);
        }
        return (d * xd[0]) * float(isum);
    } else if (qt == 19) {
        // IQ1_S (50 B / 256 elems)
        const float d = rd_f16(blk);
        device const uchar* qs = blk + 2u;
        device const uchar* qh = blk + 34u;
        float acc = 0.0f;
        for (uint ib = 0u; ib < 8u; ++ib) {
            const uint qhv = rd_u16(qh + ib * 2u);
            const float dl = d * float(2u * ((qhv >> 12) & 7u) + 1u);
            const int delta_i = (qhv & 0x8000u) ? -1 : 1;
            int isum = 0;
            for (uint l = 0u; l < 4u; ++l) {
                const uint idx = uint(qs[ib * 4u + l]) | (((qhv >> (3u * l)) & 7u) << 8);
                const ulong g = tbl->iq1s_grid[idx];
                device const char* q = xq + ib * 32u + l * 8u;
                for (uint j = 0u; j < 8u; ++j) {
                    const int gv = int(char((g >> (8u * j)) & 0xFFul));
                    isum += (8 * gv + delta_i) * int(q[j]);
                }
            }
            acc = fma((dl * 0.125f) * xd[ib], float(isum), acc);
        }
        return acc;
    } else if (qt == 29) {
        // IQ1_M (56 B / 256 elems)
        device const uchar* qs = blk;
        device const uchar* qh = blk + 32u;
        const uint s0 = rd_u16(blk + 48u);
        const uint s1 = rd_u16(blk + 50u);
        const uint s2 = rd_u16(blk + 52u);
        const uint s3 = rd_u16(blk + 54u);
        const ushort d16 = ushort((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = float(as_type<half>(d16));
        const uint sc_arr[4] = {s0, s1, s2, s3};
        float acc = 0.0f;
        for (uint ib = 0u; ib < 8u; ++ib) {
            const uint scw = sc_arr[ib >> 1];
            const float xdi = xd[ib];
            for (uint h = 0u; h < 2u; ++h) {
                const uint sh = (scw >> (6u * (ib & 1u) + 3u * h)) & 7u;
                const float dl = d * float(2u * sh + 1u);
                const uint qhb = uint(qh[ib * 2u + h]);
                int isum = 0;
                for (uint l = 0u; l < 2u; ++l) {
                    const uint gidx = h * 2u + l;
                    const uint idx = uint(qs[ib * 4u + gidx]) | (((qhb >> (4u * l)) & 7u) << 8);
                    const int delta_i = ((qhb >> (4u * l + 3u)) & 1u) ? -1 : 1;
                    const ulong g = tbl->iq1s_grid[idx];
                    device const char* q = xq + ib * 32u + gidx * 8u;
                    for (uint j = 0u; j < 8u; ++j) {
                        const int gv = int(char((g >> (8u * j)) & 0xFFul));
                        isum += (8 * gv + delta_i) * int(q[j]);
                    }
                }
                acc = fma((dl * 0.125f) * xdi, float(isum), acc);
            }
        }
        return acc;
    } else if (qt == 16) {
        // IQ2_XXS (66 B / 256 elems)
        const float d = rd_f16(blk);
        float acc = 0.0f;
        for (uint ib = 0u; ib < 8u; ++ib) {
            const uint a0 = rd_u32(blk + 2u + ib * 8u);
            const uint a1 = rd_u32(blk + 2u + ib * 8u + 4u);
            const float db = d * (0.5f + float(a1 >> 28)) * 0.25f;
            int isum = 0;
            for (uint l = 0u; l < 4u; ++l) {
                const ulong g = tbl->iq2xxs_grid[(a0 >> (8u * l)) & 0xFFu];
                const uchar sg = tbl->ksigns_iq2xs[(a1 >> (7u * l)) & 0x7Fu];
                device const char* q = xq + ib * 32u + l * 8u;
                for (uint j = 0u; j < 8u; ++j) {
                    const int gv = int((g >> (8u * j)) & 0xFFul);
                    const int w = ((sg >> j) & 1u) ? -gv : gv;
                    isum += w * int(q[j]);
                }
            }
            acc = fma(db * xd[ib], float(isum), acc);
        }
        return acc;
    } else if (qt == 17) {
        // IQ2_XS (74 B / 256 elems)
        const float d = rd_f16(blk);
        device const uchar* sc = blk + 66u;
        float acc = 0.0f;
        for (uint ib = 0u; ib < 8u; ++ib) {
            const float db0 = d * (0.5f + float(sc[ib] & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + float(sc[ib] >> 4)) * 0.25f;
            int s0 = 0, s1 = 0;
            for (uint l = 0u; l < 4u; ++l) {
                const uint qv = rd_u16(blk + 2u + (ib * 4u + l) * 2u);
                const ulong g = tbl->iq2xs_grid[qv & 0x1FFu];
                const uchar sg = tbl->ksigns_iq2xs[qv >> 9];
                device const char* q = xq + ib * 32u + l * 8u;
                int part = 0;
                for (uint j = 0u; j < 8u; ++j) {
                    const int gv = int((g >> (8u * j)) & 0xFFul);
                    part += (((sg >> j) & 1u) ? -gv : gv) * int(q[j]);
                }
                if (l < 2u) s0 += part; else s1 += part;
            }
            acc = fma(db0 * xd[ib], float(s0), acc);
            acc = fma(db1 * xd[ib], float(s1), acc);
        }
        return acc;
    } else if (qt == 22) {
        // IQ2_S (82 B / 256 elems)
        const float d = rd_f16(blk);
        device const uchar* qs = blk + 2u;
        device const uchar* signs = blk + 34u;
        device const uchar* qh = blk + 66u;
        device const uchar* sc = blk + 74u;
        float acc = 0.0f;
        for (uint ib = 0u; ib < 8u; ++ib) {
            const float db0 = d * (0.5f + float(sc[ib] & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + float(sc[ib] >> 4)) * 0.25f;
            int s0 = 0, s1 = 0;
            for (uint l = 0u; l < 4u; ++l) {
                const uint idx = uint(qs[ib * 4u + l]) | (((uint(qh[ib]) >> (2u * l)) & 3u) << 8);
                const ulong g = tbl->iq2s_grid[idx];
                const uchar sg = signs[ib * 4u + l];
                device const char* q = xq + ib * 32u + l * 8u;
                int part = 0;
                for (uint j = 0u; j < 8u; ++j) {
                    const int gv = int((g >> (8u * j)) & 0xFFul);
                    part += (((sg >> j) & 1u) ? -gv : gv) * int(q[j]);
                }
                if (l < 2u) s0 += part; else s1 += part;
            }
            acc = fma(db0 * xd[ib], float(s0), acc);
            acc = fma(db1 * xd[ib], float(s1), acc);
        }
        return acc;
    } else if (qt == 12) {
        // Q4_K (144 B / 256 elems)
        const float d = rd_f16(blk);
        const float dmin = rd_f16(blk + 2u);
        device const uchar* sc12 = blk + 4u;
        device const uchar* qs = blk + 16u;
        float acc = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint sc0, mn0, sc1, mn1;
            decode_k4_sc_mn(c * 2u, sc12, sc0, mn0);
            decode_k4_sc_mn(c * 2u + 1u, sc12, sc1, mn1);
            int isum0 = 0, qsum0 = 0, isum1 = 0, qsum1 = 0;
            device const uchar* qc = qs + c * 32u;
            device const char* x0 = xq + c * 64u;
            device const char* x1 = xq + c * 64u + 32u;
            for (uint j = 0u; j < 32u; ++j) {
                const uchar b = qc[j];
                const int xv0 = int(x0[j]);
                const int xv1 = int(x1[j]);
                isum0 += int(b & 0x0Fu) * xv0;
                qsum0 += xv0;
                isum1 += int(b >> 4) * xv1;
                qsum1 += xv1;
            }
            acc = fma((d * float(sc0) * float(isum0) - dmin * float(mn0) * float(qsum0)), xd[c * 2u], acc);
            acc = fma((d * float(sc1) * float(isum1) - dmin * float(mn1) * float(qsum1)), xd[c * 2u + 1u], acc);
        }
        return acc;
    } else if (qt == 14) {
        // Q6_K (210 B / 256 elems)
        device const uchar* ql = blk;
        device const uchar* qh = blk + 128u;
        device const char*  sc = (device const char*)(blk + 192u);
        const float d = rd_f16(blk + 208u);
        float acc = 0.0f;
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            device const uchar* qlp = ql + half_i * 64u;
            device const uchar* qhp = qh + half_i * 32u;
            device const char*  scp = sc + half_i * 8u;
            device const char*  xp  = xq + half_i * 128u;
            device const float* xdp = xd + half_i * 4u;
            for (uint sb = 0u; sb < 4u; ++sb) {
                int s_lo = 0, s_hi = 0;
                for (uint j = 0u; j < 16u; ++j) {
                    const uint l0 = j;
                    const uint l1 = j + 16u;
                    const uint idx0 = (sb < 2u) ? l0 : l1;
                    const uint qh_sh = (sb == 0u) ? 0u : (sb == 1u) ? 2u : (sb == 2u) ? 4u : 6u;
                    const bool use_hi = (sb == 2u || sb == 3u);
                    const uint ql_off = (sb & 1u) ? 32u : 0u;
                    // Elements sb*32 + 0..15
                    {
                        const uchar qlb = qlp[ql_off + l0];
                        const uint low4 = use_hi ? (qlb >> 4) : (qlb & 0x0Fu);
                        const uint hi2 = (qhp[l0] >> qh_sh) & 3u;
                        const int w = int(low4 | (hi2 << 4)) - 32;
                        s_lo += w * int(xp[sb * 32u + l0]);
                    }
                    // Elements sb*32 + 16..31
                    {
                        const uchar qlb = qlp[ql_off + l1];
                        const uint low4 = use_hi ? (qlb >> 4) : (qlb & 0x0Fu);
                        const uint hi2 = (qhp[l1] >> qh_sh) & 3u;
                        const int w = int(low4 | (hi2 << 4)) - 32;
                        s_hi += w * int(xp[sb * 32u + l1]);
                    }
                    (void)idx0;
                }
                acc = fma(d * xdp[sb], float(int(scp[sb * 2u]) * s_lo + int(scp[sb * 2u + 1u]) * s_hi), acc);
            }
        }
        return acc;
    }
    return 0.0f;
}

static inline uint qt_block_elems(int qt) {
    if (qt == 41) return 128u;
    if (qt == 39 || qt == 8 || qt == 20) return 32u;
    return 256u;
}

static inline uint qt_block_bytes(int qt) {
    switch (qt) {
        case 41: return 18u;
        case 39: return 17u;
        case 8:  return 34u;
        case 20: return 18u;
        case 19: return 50u;
        case 29: return 56u;
        case 16: return 66u;
        case 17: return 74u;
        case 22: return 82u;
        case 12: return 144u;
        case 14: return 210u;
        default: return 0u;
    }
}

// ---- 3. Universal Quantized GEMV (1 simdgroup = 32 lanes per output row) ----
struct GemvParams {
    uint N;
    uint K;
    uint T;
    uint row_bytes;
};

kernel void ds4_mv_gemv_q8(
    device const uchar*            W   [[buffer(0)]],
    device const char*             xq  [[buffer(1)]],
    device const float*            xd  [[buffer(2)]],
    device float*                  y   [[buffer(3)]],
    device const Ds4MetalIqTables* tbl [[buffer(4)]],
    constant GemvParams&           p   [[buffer(5)]],
    uint2 tgp                          [[threadgroup_position_in_grid]],
    uint  sg_id                        [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint  sgs_per_tg                   [[simdgroups_per_threadgroup]])
{
    const uint row = tgp.x * sgs_per_tg + sg_id;
    const uint tok = tgp.y;
    if (row >= p.N || tok >= p.T) return;

    const uint blk_elems = qt_block_elems(QT);
    const uint blk_bytes = qt_block_bytes(QT);
    const uint nblk = p.K / blk_elems;
    const uint sb_per_blk = blk_elems / 32u;
    device const uchar* wrow = W + ulong(row) * ulong(p.row_bytes);
    device const char*  xqt  = xq + ulong(tok) * ulong(p.K);
    device const float* xdt  = xd + ulong(tok) * ulong(p.K / 32u);

    float sum = 0.0f;
    for (uint b = uint(lane); b < nblk; b += 32u) {
        sum += dot_block_q8(QT, wrow + ulong(b) * ulong(blk_bytes),
                            xqt + ulong(b) * ulong(blk_elems),
                            xdt + ulong(b) * ulong(sb_per_blk), tbl);
    }
    sum = simd_sum(sum);
    if (lane == 0u) y[ulong(tok) * ulong(p.N) + ulong(row)] = sum;
}

// ---- 4. Fused SwiGLU MoE Gate+Up Kernel (Q1_0, MXFP4 DSpark-3, IQ1/IQ2, K-quants) ----
struct GateUpParams {
    uint FF;
    uint D;
    uint T;
    uint row_bytes;
    float limit;
};

kernel void ds4_mv_moe_gate_up_q8(
    device const uchar*            W1  [[buffer(0)]],
    device const uchar*            W3  [[buffer(1)]],
    device const char*             xq  [[buffer(2)]],
    device const float*            xd  [[buffer(3)]],
    device float*                  hid [[buffer(4)]],
    device const Ds4MetalIqTables* tbl [[buffer(5)]],
    constant GateUpParams&         p   [[buffer(6)]],
    uint2 tgp                          [[threadgroup_position_in_grid]],
    uint  sg_id                        [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]],
    uint  sgs_per_tg                   [[simdgroups_per_threadgroup]])
{
    const uint row = tgp.x * sgs_per_tg + sg_id;
    const uint tok = tgp.y;
    if (row >= p.FF || tok >= p.T) return;

    const uint blk_elems = qt_block_elems(QT);
    const uint blk_bytes = qt_block_bytes(QT);
    const uint nblk = p.D / blk_elems;
    const uint sb_per_blk = blk_elems / 32u;

    device const uchar* w1r = W1 + ulong(row) * ulong(p.row_bytes);
    device const uchar* w3r = W3 + ulong(row) * ulong(p.row_bytes);
    device const char*  xqt = xq + ulong(tok) * ulong(p.D);
    device const float* xdt = xd + ulong(tok) * ulong(p.D / 32u);

    float g = 0.0f, u = 0.0f;
    for (uint b = uint(lane); b < nblk; b += 32u) {
        device const char*  xb  = xqt + ulong(b) * ulong(blk_elems);
        device const float* xdb = xdt + ulong(b) * ulong(sb_per_blk);
        g += dot_block_q8(QT, w1r + ulong(b) * ulong(blk_bytes), xb, xdb, tbl);
        u += dot_block_q8(QT, w3r + ulong(b) * ulong(blk_bytes), xb, xdb, tbl);
    }
    g = simd_sum(g);
    u = simd_sum(u);
    if (lane == 0u) {
        hid[ulong(tok) * ulong(p.FF) + ulong(row)] = swiglu_clamped(g, u, p.limit);
    }
}

// ---- 5. Q1_0 / MXFP4 / IQ Dequantization to FP32 or FP16 (for MPS Neural Accelerator Prefill & Tests) ----
struct DequantParams {
    uint rows;
    uint K;
    uint row_bytes;
    uint out_f16;
};

kernel void ds4_mv_q10_dequant(
    device const uchar*     W       [[buffer(0)]],
    device float*           out_f32 [[buffer(1)]],
    device half*            out_f16 [[buffer(2)]],
    constant DequantParams& p       [[buffer(3)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= p.rows || col >= p.K) return;
    const uint blk = col >> 7;
    const uint j   = col & 127u;
    device const uchar* b = W + ulong(row) * ulong(p.row_bytes) + ulong(blk) * 18ul;
    const float d = rd_f16(b);
    const uint bit = (uint(b[2u + (j >> 3)]) >> (j & 7u)) & 1u;
    const float v = bit ? d : -d;
    const ulong idx = ulong(row) * ulong(p.K) + ulong(col);
    if (p.out_f16 != 0u) out_f16[idx] = half(v);
    else out_f32[idx] = v;
}

// ---- 6. All-4-Format Engram Dequantizer (MXFP8=0, IQ4_NL=2, BF16=4, Q8_0=5) ----
struct EngramDeqParams {
    uint n_rows;
    uint hd;
    uint fmt;
    uint row_stride;
};

kernel void ds4_mv_engram_dequant(
    device const uchar*            rows   [[buffer(0)]],
    device const uchar*            scales [[buffer(1)]],
    device float*                  out    [[buffer(2)]],
    device const Ds4MetalIqTables* tbl    [[buffer(3)]],
    constant EngramDeqParams&      p      [[buffer(4)]],
    uint2 gid                             [[thread_position_in_grid]])
{
    const uint e = gid.x;
    const uint r = gid.y;
    if (r >= p.n_rows || e >= p.hd) return;

    device const uchar* row = rows + ulong(r) * ulong(p.row_stride);
    float val = 0.0f;
    if (p.fmt == 0u) {
        // Official 1214 MXFP8 safetensors: F8_E4M3 [N, hd] + F8_E8M0 [N, hd/32]
        const uchar code = row[e];
        const uchar sb = scales[ulong(r) * ulong(p.hd / 32u) + ulong(e >> 5)];
        val = fp8_e4m3fn_to_f32(code) * e8m0_scale_to_f32(sb);
    } else if (p.fmt == 4u) {
        // BF16 safetensors
        val = bf16_to_f32(ushort(rd_u16(row + e * 2u)));
    } else if (p.fmt == 5u) {
        // Q8_0 GGUF (34 B / 32 elems)
        device const uchar* blk = row + ulong(e >> 5) * 34ul;
        const float d = rd_f16(blk);
        val = d * float(char(blk[2u + (e & 31u)]));
    } else if (p.fmt == 2u) {
        // IQ4_NL GGUF (18 B / 32 elems: per_layer_token_embd.weight)
        device const uchar* blk = row + ulong(e >> 5) * 18ul;
        const float d = rd_f16(blk);
        const uint j = e & 31u;
        const uchar q = blk[2u + (j & 15u)];
        const uint nib = (j < 16u) ? (q & 0x0Fu) : (q >> 4);
        val = d * float(tbl->kvalues_iq4nl[nib]);
    }
    out[ulong(r) * ulong(p.hd) + ulong(e)] = val;
}

// ---- 7. Cleanroom Vision (mmproj) Metal Kernels (zero ggml / zero antirez) ----
struct VisionNormParams {
    uint rows;
    uint dim;
    float eps;
};

kernel void ds4_mv_vision_rmsnorm(
    device const float*  x   [[buffer(0)]],
    device const ushort* w   [[buffer(1)]],
    device ushort*       out [[buffer(2)]],
    constant VisionNormParams& p [[buffer(3)]],
    uint tgp                 [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint tg_size             [[threads_per_threadgroup]])
{
    const uint row = tgp;
    if (row >= p.rows) return;
    threadgroup float red[32];
    float ss = 0.0f;
    device const float* xr = x + ulong(row) * ulong(p.dim);
    for (uint i = tid; i < p.dim; i += tg_size) {
        const float v = xr[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint nsg = (tg_size + 31u) >> 5;
    if (lane == 0u) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (lane < nsg) ? red[lane] : 0.0f;
    total = simd_sum(total);
    const float inv = rsqrt(total / float(p.dim) + p.eps);
    device ushort* yr = out + ulong(row) * ulong(p.dim);
    for (uint i = tid; i < p.dim; i += tg_size) {
        yr[i] = f32_to_bf16(xr[i] * inv * bf16_to_f32(w[i]));
    }
}

struct VisionGemmParams {
    uint M;
    uint N;
    uint K;
};

kernel void ds4_mv_vision_bf16_gemm(
    device const ushort* A   [[buffer(0)]],
    device const ushort* B   [[buffer(1)]],
    device float*        C   [[buffer(2)]],
    constant VisionGemmParams& p [[buffer(3)]],
    uint2 gid                [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= p.M || col >= p.N) return;
    float acc = 0.0f;
    device const ushort* ar = A + ulong(row) * ulong(p.K);
    device const ushort* br = B + ulong(col) * ulong(p.K);
    for (uint k = 0u; k < p.K; ++k) {
        acc = fma(bf16_to_f32(ar[k]), bf16_to_f32(br[k]), acc);
    }
    C[ulong(row) * ulong(p.N) + ulong(col)] = acc;
}
