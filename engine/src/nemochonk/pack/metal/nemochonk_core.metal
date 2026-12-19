// =============================================================================
// engine/src/nemochonk/metal/nemochonk_core.metal
//
// Apple Silicon Metal Shading Language 3.1+ core kernels for NemoChonk-Nano-95B-A7B:
//   - ld32_u16: unaligned-safe 32-bit load across BS == 2 mod 4 superblocks
//   - CODEC_MXFP4 (9): planar [E2M1 | UE8M0] unpack into simdgroup_matrix<float, 8, 8> / simdgroup_half8x8
//   - CODEC_S2_E8P (7): 8D Gosset 2*E8 lattice via threadgroup uchar e8p_lut[256][8]
//   - CODEC_S3_K..S8_K: GEMV and multi-row simdgroup_matrix GEMM
//   - 3-stream WideResidual fused wide_write_read_rmsnorm
//   - Split 4b+4b Cauchy-Schwarz Bitplane LM Head Pass-1 & Pass-2
// =============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

#ifndef NEMOCHONK_CORE_MSL_DEFINED
#define NEMOCHONK_CORE_MSL_DEFINED 1

constant float kMxfp4Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline constexpr int nc_sb_bytes(int code) {
    return (code == 1) ? 58 :
           (code == 2) ? 70 :
           (code == 3) ? 102 :
           (code == 4) ? 134 :
           (code == 5) ? 166 :
           (code == 6) ? 198 :
           (code == 7) ? 70 :
           (code == 8) ? 262 :
           (code == 9) ? 136 : 0;
}

// BS == 2 mod 4 unaligned-safe 32-bit load (2 x 16-bit loads on 2-byte aligned address)
inline uint ld32_u16(device const uchar* p) {
    device const ushort* q = (device const ushort*)p;
    return uint(q[0]) | (uint(q[1]) << 16);
}

inline ushort ld16_u8(device const uchar* p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline float nc_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float nc_silu(float x) { return x / (1.0f + exp(-x)); }
inline float nc_bf16_to_f32(ushort b) { return as_type<float>(uint(b) << 16); }

inline float nc_ue8m0_to_f32(uchar e) {
    if (e == 255u) return 0.0f;
    if (e == 0u) return as_type<float>(0x00400000u); // 2^-127
    return as_type<float>(uint(e) << 23);
}

inline float nc_tg_sum(float v, threadgroup float* sm, uint tid, uint nthreads) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    const uint nw = (nthreads + 31u) >> 5;
    for (uint i = 0; i < nw; ++i) acc += sm[i];
    return acc;
}

inline float nc_tg_max(float v, threadgroup float* sm, uint tid, uint nthreads) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = -FLT_MAX;
    const uint nw = (nthreads + 31u) >> 5;
    for (uint i = 0; i < nw; ++i) acc = max(acc, sm[i]);
    return acc;
}

inline float nc_sk_eff(device const uchar* blk, int g) {
    const float d = float(as_type<half>(*(device const ushort*)blk));
    return d * (float(blk[2 + g]) / 255.0f);
}

template <int CODE>
inline void nc_sk_load8(device const uchar* pl, int idx0, thread float* q) {
    if (CODE == 8) {
        const uint w0 = ld32_u16(pl + idx0);
        const uint w1 = ld32_u16(pl + idx0 + 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[j]     = float(int8_t((w0 >> (8 * j)) & 0xFFu));
            q[j + 4] = float(int8_t((w1 >> (8 * j)) & 0xFFu));
        }
        return;
    }
    if (CODE == 2 || CODE == 3) {
        const ushort u = *(device const ushort*)(pl + (idx0 >> 2));
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = float((u >> (2 * j)) & 3u);
        if (CODE == 3) {
            const uint hb = pl[64 + (idx0 >> 3)];
#pragma unroll
            for (int j = 0; j < 8; ++j) q[j] += float(((hb >> j) & 1u) << 2);
        }
        const float half_v = (CODE == 2) ? 1.5f : 3.5f;
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] -= half_v;
        return;
    }
    // CODE == 4, 5, 6
    const uint w = ld32_u16(pl + (idx0 >> 1));
#pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = float((w >> (4 * j)) & 0xFu);
    if (CODE == 5) {
        const uint hb = pl[128 + (idx0 >> 3)];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] += float(((hb >> j) & 1u) << 4);
    } else if (CODE == 6) {
        const ushort hh = *(device const ushort*)(pl + 128 + (idx0 >> 2));
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] += float(((uint(hh) >> (2 * j)) & 3u) << 4);
    }
    const float half_v = (CODE == 4) ? 7.5f : (CODE == 5) ? 15.5f : 31.5f;
#pragma unroll
    for (int j = 0; j < 8; ++j) q[j] -= half_v;
}

template <int CODE, int NT>
inline void nc_sk_row_dot(device const uchar* rowp, int nsb, device const float* x, int K, int N, int t0, uint lane, thread float* acc) {
    const int g = int(lane >> 3);
    const int in_g = int(lane & 7u) * 8;
    const int idx0 = g * 64 + in_g;
    constexpr int SBB = nc_sb_bytes(CODE);
    for (int sb = 0; sb < nsb; ++sb) {
        device const uchar* blk = rowp + ulong(sb) * SBB;
        const float eff = nc_sk_eff(blk, g);
        float q[8];
        nc_sk_load8<CODE>(blk + 6, idx0, q);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            device const float4* xp = (device const float4*)(x + ulong(t0 + t) * K + sb * 256 + idx0);
            const float4 xa = xp[0];
            const float4 xb = xp[1];
            float s = q[0] * xa.x + q[1] * xa.y + q[2] * xa.z + q[3] * xa.w
                    + q[4] * xb.x + q[5] * xb.y + q[6] * xb.z + q[7] * xb.w;
            acc[t] += eff * s;
        }
    }
}

#endif // NEMOCHONK_CORE_MSL_DEFINED

// -----------------------------------------------------------------------------
// 1. S3_K .. S8_K GEMV (decode / small batch C1..C8)
// -----------------------------------------------------------------------------
template <int CODE, int NT>
kernel void gemv_sk(device const uchar* W        [[buffer(0)]],
                    device const float* x        [[buffer(1)]],
                    device float* out            [[buffer(2)]],
                    constant int& rows           [[buffer(3)]],
                    constant int& K              [[buffer(4)]],
                    constant int& N              [[buffer(5)]],
                    constant int& out_stride     [[buffer(6)]],
                    constant int& accumulate     [[buffer(7)]],
                    uint2 gid                    [[threadgroup_position_in_grid]],
                    uint tid                     [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= rows) return;
    const uint lane = tid & 31u;
    const int t0 = int(gid.y) * NT;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    nc_sk_row_dot<CODE, NT>(W + ulong(row) * nsb * nc_sb_bytes(CODE), nsb, x, K, N, t0, lane, acc);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = simd_sum(acc[t]);
    if (lane == 0u) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t < N) {
                device float* o = out + ulong(t0 + t) * out_stride + row;
                *o = accumulate ? (*o + acc[t]) : acc[t];
            }
        }
    }
}

#define NC_INST_GEMV_SK(C, NT) \
    template [[host_name("nc_gemv_sk_" #C "_" #NT)]] \
    kernel void gemv_sk<C, NT>(device const uchar*, device const float*, device float*, \
                               constant int&, constant int&, constant int&, constant int&, constant int&, uint2, uint);

NC_INST_GEMV_SK(3, 1) NC_INST_GEMV_SK(3, 4) NC_INST_GEMV_SK(3, 8)
NC_INST_GEMV_SK(4, 1) NC_INST_GEMV_SK(4, 4) NC_INST_GEMV_SK(4, 8)
NC_INST_GEMV_SK(5, 1) NC_INST_GEMV_SK(5, 4) NC_INST_GEMV_SK(5, 8)
NC_INST_GEMV_SK(6, 1) NC_INST_GEMV_SK(6, 4) NC_INST_GEMV_SK(6, 8)
NC_INST_GEMV_SK(8, 1) NC_INST_GEMV_SK(8, 4) NC_INST_GEMV_SK(8, 8)

// -----------------------------------------------------------------------------
// 2. CODEC_S2_E8P (code=7): 8D Gosset 2*E8 Lattice via threadgroup uchar e8p_lut[256][8]
// -----------------------------------------------------------------------------
kernel void gemv_s2_e8p(device const uchar* W        [[buffer(0)]],
                        device const uchar* e8p_tbl  [[buffer(1)]],
                        device const float* x        [[buffer(2)]],
                        device float* out            [[buffer(3)]],
                        constant int& rows           [[buffer(4)]],
                        constant int& K              [[buffer(5)]],
                        constant int& N              [[buffer(6)]],
                        constant int& accumulate     [[buffer(7)]],
                        uint2 gid                    [[threadgroup_position_in_grid]],
                        uint tid                     [[thread_index_in_threadgroup]]) {
    threadgroup uchar e8p_lut[256][8];
    for (uint i = tid; i < 2048u; i += 128u) {
        e8p_lut[i >> 3][i & 7u] = e8p_tbl[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = int(gid.x) * 4 + int(tid >> 5);
    const int t = int(gid.y);
    if (row >= rows || t >= N) return;

    const uint lane = tid & 31u;
    const int g = int(lane >> 3);
    const int in_g = int(lane & 7u) * 8;
    const int idx0 = g * 64 + in_g;
    const int nsb = K >> 8;

    float acc = 0.0f;
    device const uchar* rowp = W + ulong(row) * nsb * 70u;
    for (int sb = 0; sb < nsb; ++sb) {
        device const uchar* blk = rowp + ulong(sb) * 70u;
        const float eff = nc_sk_eff(blk, g);
        // BS == 70 == 2 mod 4: use ld32_u16 / ushort on even offsets
        const ushort cw = *(device const ushort*)(blk + 6 + (idx0 >> 2));
        const uint cb = uint(cw) & 0xFFu;
        const uint signs = (uint(cw) >> 8) & 0xFFu;

        device const float4* xp = (device const float4*)(x + ulong(t) * K + sb * 256 + idx0);
        const float4 xa = xp[0];
        const float4 xb = xp[1];
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};

        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mag = float(e8p_lut[cb][j]) + 0.5f;
            const float w = ((signs >> j) & 1u) ? -mag : mag;
            s += w * xv[j];
        }
        acc += eff * s;
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        device float* o = out + ulong(t) * rows + row;
        *o = accumulate ? (*o + acc) : acc;
    }
}

// -----------------------------------------------------------------------------
// 3. CODEC_MXFP4 (code=9): Planar [E2M1 | UE8M0] GEMV and simdgroup_matrix GEMM
// -----------------------------------------------------------------------------
kernel void gemv_mxfp4(device const uchar* W_e2m1   [[buffer(0)]],
                       device const uchar* W_ue8m0  [[buffer(1)]],
                       device const float* x        [[buffer(2)]],
                       device float* out            [[buffer(3)]],
                       constant int& rows           [[buffer(4)]],
                       constant int& K              [[buffer(5)]],
                       constant int& N              [[buffer(6)]],
                       constant int& accumulate     [[buffer(7)]],
                       uint2 gid                    [[threadgroup_position_in_grid]],
                       uint tid                     [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5);
    const int t = int(gid.y);
    if (row >= rows || t >= N) return;

    const uint lane = tid & 31u;
    const int nblk32 = K >> 5;
    device const uchar* row_q = W_e2m1 + ulong(row) * (K >> 1);
    device const uchar* row_s = W_ue8m0 + ulong(row) * nblk32;
    device const float* xr = x + ulong(t) * K;

    float acc = 0.0f;
    for (int b = int(lane); b < nblk32; b += 32) {
        const float sc = nc_ue8m0_to_f32(row_s[b]);
        device const uint4* qp = (device const uint4*)(row_q + b * 16);
        const uint4 qv = *qp;
        const uint words[4] = {qv.x, qv.y, qv.z, qv.w};
        float bs = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint word = words[w];
            device const float4* xp0 = (device const float4*)(xr + b * 32 + w * 8);
            const float4 xa = xp0[0];
            const float4 xb = xp0[1];
            bs += kMxfp4Lut[(word >>  0) & 0xFu] * xa.x
                + kMxfp4Lut[(word >>  4) & 0xFu] * xa.y
                + kMxfp4Lut[(word >>  8) & 0xFu] * xa.z
                + kMxfp4Lut[(word >> 12) & 0xFu] * xa.w
                + kMxfp4Lut[(word >> 16) & 0xFu] * xb.x
                + kMxfp4Lut[(word >> 20) & 0xFu] * xb.y
                + kMxfp4Lut[(word >> 24) & 0xFu] * xb.z
                + kMxfp4Lut[(word >> 28) & 0xFu] * xb.w;
        }
        acc += sc * bs;
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        device float* o = out + ulong(t) * rows + row;
        *o = accumulate ? (*o + acc) : acc;
    }
}

// Planar [E2M1 | UE8M0] unpack into simdgroup_half8x8 / simdgroup_matrix<float, 8, 8>
// Threadgroup: 4 simdgroups (128 threads), computes 32 output rows x 32 tokens per tile.
kernel void gemm_mxfp4_mma(device const uchar* W_e2m1  [[buffer(0)]],
                           device const uchar* W_ue8m0 [[buffer(1)]],
                           device const float* x       [[buffer(2)]],
                           device float* out           [[buffer(3)]],
                           constant int& rows          [[buffer(4)]],
                           constant int& K             [[buffer(5)]],
                           constant int& N             [[buffer(6)]],
                           constant int& accumulate    [[buffer(7)]],
                           uint2 gid                   [[threadgroup_position_in_grid]],
                           uint tid                    [[thread_index_in_threadgroup]],
                           uint sg                     [[simdgroup_index_in_threadgroup]]) {
    // Shared tile staging: 32 rows x 32 K (half), 32 tokens x 32 K (half)
    threadgroup half sW[32][32];
    threadgroup half sX[32][32];
    threadgroup float sOut[32][32];

    const int row_base = int(gid.x) * 32;
    const int tok_base = int(gid.y) * 32;
    const int sg_r = int(sg & 1u) * 16;
    const int sg_t = int(sg >> 1u) * 16;

    simdgroup_matrix<float, 8, 8> acc[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const int nblk32 = K >> 5;
    for (int kb = 0; kb < nblk32; ++kb) {
        // 128 threads unpack 32 rows x 32 weights = 1024 half weights (8 weights per thread)
        {
            const int r = int(tid >> 2);         // 0..31
            const int sub = int(tid & 3u);       // 0..3 (8 weights per chunk)
            const int grow = row_base + r;
            if (grow < rows) {
                const float sc = nc_ue8m0_to_f32(W_ue8m0[ulong(grow) * nblk32 + kb]);
                device const uchar* qp = W_e2m1 + ulong(grow) * (K >> 1) + kb * 16 + sub * 4;
                const uint packed = uint(qp[0]) | (uint(qp[1]) << 8) | (uint(qp[2]) << 16) | (uint(qp[3]) << 24);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint nib = (packed >> (4 * j)) & 0xFu;
                    sW[r][sub * 8 + j] = half(kMxfp4Lut[nib] * sc);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) sW[r][sub * 8 + j] = half(0.0h);
            }
        }
        // 128 threads stage 32 tokens x 32 K into sX
        {
            const int t_loc = int(tid >> 2);
            const int sub = int(tid & 3u);
            const int gtok = tok_base + t_loc;
            if (gtok < N) {
                device const float4* xp = (device const float4*)(x + ulong(gtok) * K + kb * 32 + sub * 8);
                const float4 x0 = xp[0];
                const float4 x1 = xp[1];
                sX[t_loc][sub * 8 + 0] = half(x0.x);
                sX[t_loc][sub * 8 + 1] = half(x0.y);
                sX[t_loc][sub * 8 + 2] = half(x0.z);
                sX[t_loc][sub * 8 + 3] = half(x0.w);
                sX[t_loc][sub * 8 + 4] = half(x1.x);
                sX[t_loc][sub * 8 + 5] = half(x1.y);
                sX[t_loc][sub * 8 + 6] = half(x1.z);
                sX[t_loc][sub * 8 + 7] = half(x1.w);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) sX[t_loc][sub * 8 + j] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 8) {
            simdgroup_half8x8 xf0, xf1, wf0, wf1;
            simdgroup_load(xf0, &sX[sg_t + 0][k0], 32);
            simdgroup_load(xf1, &sX[sg_t + 8][k0], 32);
            simdgroup_load(wf0, &sW[sg_r + 0][k0], 32, ulong2(0, 0), true);
            simdgroup_load(wf1, &sW[sg_r + 8][k0], 32, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], xf0, wf0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], xf0, wf1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], xf1, wf0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], xf1, wf1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sOut[sg_t + 0][sg_r + 0], 32);
    simdgroup_store(acc[0][1], &sOut[sg_t + 0][sg_r + 8], 32);
    simdgroup_store(acc[1][0], &sOut[sg_t + 8][sg_r + 0], 32);
    simdgroup_store(acc[1][1], &sOut[sg_t + 8][sg_r + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 128u) {
        const int t_loc = int(i >> 5);
        const int r_loc = int(i & 31u);
        const int gtok = tok_base + t_loc;
        const int grow = row_base + r_loc;
        if (gtok < N && grow < rows) {
            device float* o = out + ulong(gtok) * rows + grow;
            *o = accumulate ? (*o + sOut[t_loc][r_loc]) : sOut[t_loc][r_loc];
        }
    }
}

// Multi-row S_K GEMM via simdgroup_matrix<float, 8, 8> / simdgroup_half8x8
template <int CODE>
kernel void gemm_sk_mma(device const uchar* W        [[buffer(0)]],
                        device const float* x        [[buffer(1)]],
                        device float* out            [[buffer(2)]],
                        constant int& rows           [[buffer(3)]],
                        constant int& K              [[buffer(4)]],
                        constant int& N              [[buffer(5)]],
                        constant int& accumulate     [[buffer(6)]],
                        uint2 gid                    [[threadgroup_position_in_grid]],
                        uint tid                     [[thread_index_in_threadgroup]],
                        uint sg                      [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sW[32][32];
    threadgroup half sX[32][32];
    threadgroup float sOut[32][32];

    const int row_base = int(gid.x) * 32;
    const int tok_base = int(gid.y) * 32;
    const int sg_r = int(sg & 1u) * 16;
    const int sg_t = int(sg >> 1u) * 16;
    constexpr int SBB = nc_sb_bytes(CODE);
    const int nsb = K >> 8;

    simdgroup_matrix<float, 8, 8> acc[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int sb = 0; sb < nsb; ++sb) {
        for (int chunk = 0; chunk < 256; chunk += 32) {
            const int r = int(tid >> 2);
            const int sub = int(tid & 3u);
            const int grow = row_base + r;
            const int idx0 = chunk + sub * 8;
            const int g = idx0 >> 6;
            if (grow < rows) {
                device const uchar* blk = W + (ulong(grow) * nsb + sb) * SBB;
                const float eff = nc_sk_eff(blk, g);
                float q[8];
                nc_sk_load8<CODE>(blk + 6, idx0, q);
#pragma unroll
                for (int j = 0; j < 8; ++j) sW[r][sub * 8 + j] = half(q[j] * eff);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) sW[r][sub * 8 + j] = half(0.0h);
            }
            const int t_loc = int(tid >> 2);
            const int gtok = tok_base + t_loc;
            if (gtok < N) {
                device const float4* xp = (device const float4*)(x + ulong(gtok) * K + sb * 256 + idx0);
                const float4 x0 = xp[0], x1 = xp[1];
                sX[t_loc][sub * 8 + 0] = half(x0.x);
                sX[t_loc][sub * 8 + 1] = half(x0.y);
                sX[t_loc][sub * 8 + 2] = half(x0.z);
                sX[t_loc][sub * 8 + 3] = half(x0.w);
                sX[t_loc][sub * 8 + 4] = half(x1.x);
                sX[t_loc][sub * 8 + 5] = half(x1.y);
                sX[t_loc][sub * 8 + 6] = half(x1.z);
                sX[t_loc][sub * 8 + 7] = half(x1.w);
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) sX[t_loc][sub * 8 + j] = half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 8) {
                simdgroup_half8x8 xf0, xf1, wf0, wf1;
                simdgroup_load(xf0, &sX[sg_t + 0][k0], 32);
                simdgroup_load(xf1, &sX[sg_t + 8][k0], 32);
                simdgroup_load(wf0, &sW[sg_r + 0][k0], 32, ulong2(0, 0), true);
                simdgroup_load(wf1, &sW[sg_r + 8][k0], 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], xf0, wf0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], xf0, wf1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], xf1, wf0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], xf1, wf1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(acc[0][0], &sOut[sg_t + 0][sg_r + 0], 32);
    simdgroup_store(acc[0][1], &sOut[sg_t + 0][sg_r + 8], 32);
    simdgroup_store(acc[1][0], &sOut[sg_t + 8][sg_r + 0], 32);
    simdgroup_store(acc[1][1], &sOut[sg_t + 8][sg_r + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024u; i += 128u) {
        const int t_loc = int(i >> 5), r_loc = int(i & 31u);
        const int gtok = tok_base + t_loc, grow = row_base + r_loc;
        if (gtok < N && grow < rows) {
            device float* o = out + ulong(gtok) * rows + grow;
            *o = accumulate ? (*o + sOut[t_loc][r_loc]) : sOut[t_loc][r_loc];
        }
    }
}

#define NC_INST_GEMM_SK(C) \
    template [[host_name("nc_gemm_sk_mma_" #C)]] \
    kernel void gemm_sk_mma<C>(device const uchar*, device const float*, device float*, \
                               constant int&, constant int&, constant int&, constant int&, uint2, uint, uint);

NC_INST_GEMM_SK(3) NC_INST_GEMM_SK(4) NC_INST_GEMM_SK(6) NC_INST_GEMM_SK(8)

// -----------------------------------------------------------------------------
// 4. 3-Stream WideResidual Fused `wide_write_read_rmsnorm`
//    Streams H[t, 3, D]:
//      Step A (write previous sublayer output y[t, D] into streams):
//        H[t, s, d] = gamma_ret[s] * H[t, s, d] + w[s] * y[t, d]  (if do_write)
//      Step B (read mix + RMSNorm for next sublayer):
//        h_in[d] = sum_s alpha[s] * H[t, s, d]
//        norm_out[t, d] = h_in[d] * rsqrt(mean(h_in^2) + eps) * gamma[d]
// -----------------------------------------------------------------------------
kernel void wide_write_read_rmsnorm(device float* H_streams       [[buffer(0)]], // [N, 3, D]
                                    device const float* sub_out   [[buffer(1)]], // [N, D]
                                    device const float* norm_w    [[buffer(2)]], // [D]
                                    device float* norm_out        [[buffer(3)]], // [N, D]
                                    constant float3& alpha        [[buffer(4)]],
                                    constant float3& w_write      [[buffer(5)]],
                                    constant float3& gamma_ret    [[buffer(6)]],
                                    constant int& D               [[buffer(7)]],
                                    constant float& eps           [[buffer(8)]],
                                    constant int& do_write        [[buffer(9)]],
                                    uint t                        [[threadgroup_position_in_grid]],
                                    uint tid                      [[thread_index_in_threadgroup]]) {
    threadgroup float sm[32];
    device float* h0 = H_streams + (ulong(t) * 3u + 0u) * D;
    device float* h1 = H_streams + (ulong(t) * 3u + 1u) * D;
    device float* h2 = H_streams + (ulong(t) * 3u + 2u) * D;
    device const float* yr = sub_out + ulong(t) * D;
    device float* out_r = norm_out + ulong(t) * D;

    float ss = 0.0f;
    for (int d = int(tid); d < D; d += 256) {
        float s0 = h0[d], s1 = h1[d], s2 = h2[d];
        if (do_write) {
            const float yv = yr[d];
            s0 = gamma_ret.x * s0 + w_write.x * yv;
            s1 = gamma_ret.y * s1 + w_write.y * yv;
            s2 = gamma_ret.z * s2 + w_write.z * yv;
            h0[d] = s0;
            h1[d] = s1;
            h2[d] = s2;
        }
        const float mix = alpha.x * s0 + alpha.y * s1 + alpha.z * s2;
        ss += mix * mix;
    }
    ss = nc_tg_sum(ss, sm, tid, 256u);
    const float inv_rms = rsqrt(ss / float(D) + eps);
    for (int d = int(tid); d < D; d += 256) {
        const float mix = alpha.x * h0[d] + alpha.y * h1[d] + alpha.z * h2[d];
        out_r[d] = mix * inv_rms * norm_w[d];
    }
}

// -----------------------------------------------------------------------------
// 5. Split 4b+4b Cauchy-Schwarz Bitplane LM Head (Pass-1 Prune + Pass-2 Exact)
//    Pass-1 scans MSB 4-bit nibble plane `W_hi` [V, D/2] + per-row residual norm `cs_err_norm[V]`
//    and filters rows whose Cauchy-Schwarz upper bound >= *tau_bound into `surv_ids`.
// -----------------------------------------------------------------------------
kernel void lm_head_bitplane_pass1(device const uchar* W_hi        [[buffer(0)]], // [V, D/2] packed signed 4-bit MSB
                                   device const float* row_scale   [[buffer(1)]], // [V] MSB dequant scale
                                   device const float* cs_err_norm [[buffer(2)]], // [V] ||W_lo_err||_2 bound
                                   device const float* x           [[buffer(3)]], // [D] hidden vector
                                   constant float& x_l2_norm       [[buffer(4)]], // ||x||_2
                                   constant float& tau_bound       [[buffer(5)]], // pruning threshold
                                   device int* surv_ids            [[buffer(6)]], // surviving vocab row IDs
                                   device float* surv_hi_scores    [[buffer(7)]], // Pass-1 MSB partial dots
                                   device atomic_uint* surv_count  [[buffer(8)]],
                                   constant int& V                 [[buffer(9)]],
                                   constant int& D                 [[buffer(10)]],
                                   constant int& max_surv          [[buffer(11)]],
                                   uint2 gid                       [[threadgroup_position_in_grid]],
                                   uint tid                        [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= V) return;
    const uint lane = tid & 31u;
    device const uchar* rp = W_hi + ulong(row) * (D >> 1);

    float dot_hi = 0.0f;
    for (int k = int(lane) * 8; k < D; k += 256) {
        const uint p = ld32_u16(rp + (k >> 1));
        device const float4* xp = (device const float4*)(x + k);
        const float4 xa = xp[0];
        const float4 xb = xp[1];
        // Signed 4-bit MSB nibble [-8..7] encoded as excess-8 (u - 8)
        float acc = 0.0f;
        acc += (float((p >>  0) & 0xFu) - 8.0f) * xa.x;
        acc += (float((p >>  4) & 0xFu) - 8.0f) * xa.y;
        acc += (float((p >>  8) & 0xFu) - 8.0f) * xa.z;
        acc += (float((p >> 12) & 0xFu) - 8.0f) * xa.w;
        acc += (float((p >> 16) & 0xFu) - 8.0f) * xb.x;
        acc += (float((p >> 20) & 0xFu) - 8.0f) * xb.y;
        acc += (float((p >> 24) & 0xFu) - 8.0f) * xb.z;
        acc += (float((p >> 28) & 0xFu) - 8.0f) * xb.w;
        dot_hi += acc;
    }
    dot_hi = simd_sum(dot_hi) * row_scale[row];
    if (lane == 0u) {
        const float upper_bound = dot_hi + x_l2_norm * cs_err_norm[row];
        if (upper_bound >= tau_bound) {
            const uint slot = atomic_fetch_add_explicit(surv_count, 1u, memory_order_relaxed);
            if (int(slot) < max_surv) {
                surv_ids[slot] = row;
                surv_hi_scores[slot] = dot_hi;
            }
        }
    }
}

kernel void lm_head_bitplane_pass2(device const uchar* W_lo        [[buffer(0)]], // [V, D/2] packed 4-bit LSB
                                   device const float* lo_scale    [[buffer(1)]], // [V] LSB scale
                                   device const float* x           [[buffer(2)]], // [D]
                                   device const int* surv_ids      [[buffer(3)]],
                                   device const float* surv_hi     [[buffer(4)]],
                                   device const uint* surv_count_p [[buffer(5)]],
                                   device float* out_logits        [[buffer(6)]], // [max_surv]
                                   constant int& D                 [[buffer(7)]],
                                   constant int& max_surv          [[buffer(8)]],
                                   uint gid                        [[threadgroup_position_in_grid]],
                                   uint tid                        [[thread_index_in_threadgroup]]) {
    const int n_surv = min(int(*surv_count_p), max_surv);
    const int idx = int(gid) * 4 + int(tid >> 5);
    if (idx >= n_surv) return;
    const uint lane = tid & 31u;
    const int row = surv_ids[idx];
    device const uchar* rp = W_lo + ulong(row) * (D >> 1);

    float dot_lo = 0.0f;
    for (int k = int(lane) * 8; k < D; k += 256) {
        const uint p = ld32_u16(rp + (k >> 1));
        device const float4* xp = (device const float4*)(x + k);
        const float4 xa = xp[0];
        const float4 xb = xp[1];
        float acc = 0.0f;
        acc += (float((p >>  0) & 0xFu) - 7.5f) * xa.x;
        acc += (float((p >>  4) & 0xFu) - 7.5f) * xa.y;
        acc += (float((p >>  8) & 0xFu) - 7.5f) * xa.z;
        acc += (float((p >> 12) & 0xFu) - 7.5f) * xa.w;
        acc += (float((p >> 16) & 0xFu) - 7.5f) * xb.x;
        acc += (float((p >> 20) & 0xFu) - 7.5f) * xb.y;
        acc += (float((p >> 24) & 0xFu) - 7.5f) * xb.z;
        acc += (float((p >> 28) & 0xFu) - 7.5f) * xb.w;
        dot_lo += acc;
    }
    dot_lo = simd_sum(dot_lo) * lo_scale[row];
    if (lane == 0u) {
        out_logits[idx] = surv_hi[idx] + dot_lo;
    }
}
