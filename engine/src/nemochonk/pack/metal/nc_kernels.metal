// =============================================================================
// engine/src/nemochonk/metal/nc_kernels.metal
//
// NemoChonk-Nano-95B-A7B Apple Silicon Metal kernels (MSL 3.1). Written against the Python reference
// forward (nemochonk_engine_v31.py) and the .strata v3.1 wire spec. Activations are float32 row-major
// [M, K]. Weights are read in place from the zero-copy mapped pack (codec decode inside the kernels).
//
// Codec ids: 3 S3_K, 4 S4_K, 6 S6_K, 7 S2_E8P, 8 S8_K, 9 MXFP4, 100 BF16.
// Trunk tensors and experts that carry the fwht128 flag are stored in a rotated basis (W = W' * H, H the
// normalized 128-block Walsh-Hadamard): y = W x is computed as W' (H x), so the activation is rotated
// once (fwht128 kernel) and the quantized matrix is applied as stored.
// =============================================================================
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#ifndef NC_UC
#define NC_UC 1
#endif
#ifndef NC_UCR
#define NC_UCR 1
#endif
#ifndef NC_UNR
#define NC_UNR 1
#endif
#ifndef NC_RB
#define NC_RB 64   // output rows per threadgroup of the tensor-op expert GEMM (64 or 128)
#endif
#ifndef NC_NTH
#define NC_NTH (NC_RB * 2)
#endif
#ifndef NC_BKM
#define NC_BKM 64  // K step of the tensor-op expert GEMM
#endif
constant uint NC_S3 = 3, NC_S4 = 4, NC_S6 = 6, NC_E8P = 7, NC_S8 = 8, NC_MX = 9, NC_BF16 = 100;

inline uint nc_sbb(uint code) {
    switch (code) {
        case 3: return 102;
        case 4: return 134;
        case 6: return 198;
        case 7: return 70;
        case 8: return 262;
        default: return 0;
    }
}

// bytes per matrix row of K weights (plane 0 only for MXFP4)
inline ulong nc_row_bytes(uint code, uint K) {
    if (code == NC_MX) return K >> 1;
    if (code == NC_BF16) return ulong(K) * 2;
    return ulong(K >> 8) * nc_sbb(code);
}

inline uint nc_ld32(device const uchar* p) {  // 2-byte aligned 32-bit load (BS == 2 mod 4 superblocks)
    device const ushort* q = (device const ushort*)p;
    return uint(q[0]) | (uint(q[1]) << 16);
}

constant float NC_MXLUT[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Decode the 8 consecutive weights [sb*256 + lane*8, +8) of one matrix row, WITHOUT the group scale: the real weights are
// w[j] * returned_scale (the scale is applied once to the dot product by the decode GEMVs instead of eight times).
//   rp : row start (superblock codes / bf16 / mxfp4 plane 0)
//   sp : mxfp4 scale-plane row start (unused otherwise)
template <uint code>
inline float nc_dec8t(device const uchar* rp, device const uchar* sp, uint sb, uint lane,
                      device const uchar* e8p, thread float* w) {
    const uint idx0 = lane * 8u;
    if (code == NC_MX) {
        const uint k0 = sb * 256u + idx0;
        device const uchar* p = rp + (k0 >> 1);
        const uint v = nc_ld32(p);
        // e2m1 -> float without a table: put (e,m) into the exponent/mantissa bits of a half; the half is 2^-14 times the e2m1 value
        // (checked for e=0 (0 / 0.5) and e>=1), so the 2^14 goes into the block scale
        const float sc = as_type<float>(uint(sp[k0 >> 5]) << 23) * 16384.0f;
        for (int j = 0; j < 4; ++j) {
            const uint b = (v >> (8 * j)) & 0xFFu;
            const uint n0 = b & 15u, n1 = b >> 4;
            w[2 * j] = float(as_type<half>(ushort(((n0 & 7u) << 9) | ((n0 & 8u) << 12))));
            w[2 * j + 1] = float(as_type<half>(ushort(((n1 & 7u) << 9) | ((n1 & 8u) << 12))));
        }
        return sc;
    }
    if (code == NC_BF16) {
        device const ushort* q = (device const ushort*)(rp + ulong(sb * 256u + idx0) * 2);
        for (int j = 0; j < 8; ++j) w[j] = as_type<float>(uint(q[j]) << 16);
        return 1.0f;
    }
    device const uchar* blk = rp + ulong(sb) * nc_sbb(code);
    const float d = float(as_type<half>(*(device const ushort*)blk));
    const float eff = d * (float(blk[2 + (lane >> 3)]) * (1.0f / 255.0f));
    device const uchar* pl = blk + 6;
    if (code == NC_S8) {
#if defined(NC_X2)
        const uint a = 0x01020304u + sb, b = 0x05060708u + lane;  // probe: no weight loads
#elif defined(NC_X1)
        const uint a = nc_ld32(pl + idx0);
        const uint b = a ^ 0x01010101u;  // probe: half the weight loads
#else
        // 2-byte aligned vector loads (the superblock stride is 262): char2 -> float2 conversions, no shift/or reassembly
        device const char2* q2 = (device const char2*)(pl + idx0);
        const float2 c0 = float2(q2[0]), c1 = float2(q2[1]), c2 = float2(q2[2]), c3 = float2(q2[3]);
        w[0] = c0.x; w[1] = c0.y; w[2] = c1.x; w[3] = c1.y; w[4] = c2.x; w[5] = c2.y; w[6] = c3.x; w[7] = c3.y;
#endif
#if defined(NC_X1) || defined(NC_X2)
        for (int j = 0; j < 4; ++j) {
            w[j] = float(char((a >> (8 * j)) & 0xFFu));
            w[4 + j] = float(char((b >> (8 * j)) & 0xFFu));
        }
#endif
    } else if (code == NC_E8P) {
        const uint iv = uint(*(device const ushort*)(pl + 2 * lane));
        const uint idx8 = iv & 0xFFu;
        const uint sg = iv >> 8;
        device const uint* tr = (device const uint*)(e8p + idx8 * 8u);
        const uint t0 = tr[0], t1 = tr[1];
        for (int j = 0; j < 4; ++j) {
            const float m0 = float((t0 >> (8 * j)) & 0xFFu);
            const float m1 = float((t1 >> (8 * j)) & 0xFFu);
            w[j] = ((sg >> j) & 1u) ? -m0 : m0;
            w[4 + j] = ((sg >> (4 + j)) & 1u) ? -m1 : m1;
        }
    } else if (code == NC_S4) {
        const uint v = nc_ld32(pl + (idx0 >> 1));
        for (int j = 0; j < 4; ++j) {
            const uint b = (v >> (8 * j)) & 0xFFu;
            w[2 * j] = float(b & 15u) - 7.5f;
            w[2 * j + 1] = float(b >> 4) - 7.5f;
        }
    } else if (code == NC_S3) {
        const uint lo = uint(*(device const ushort*)(pl + 2 * lane));
        const uint hi = pl[64 + lane];
        for (int j = 0; j < 8; ++j) {
            const uint q = ((lo >> (2 * j)) & 3u) | (((hi >> j) & 1u) << 2);
            w[j] = float(q) - 3.5f;
        }
    } else {  // S6
        const uint v = nc_ld32(pl + (idx0 >> 1));
        const uint hi = uint(*(device const ushort*)(pl + 128 + 2 * lane));
        for (int j = 0; j < 4; ++j) {
            const uint b = (v >> (8 * j)) & 0xFFu;
            const uint q0 = (b & 15u) | (((hi >> (4 * j)) & 3u) << 4);
            const uint q1 = (b >> 4) | (((hi >> (4 * j + 2)) & 3u) << 4);
            w[2 * j] = float(q0) - 31.5f;
            w[2 * j + 1] = float(q1) - 31.5f;
        }
    }
    return eff;
}

// runtime-code form (uniform branch per call); the hot loops use NC_FOR_CODE below to hoist the switch out of the loop
inline float nc_dec8e(uint code, device const uchar* rp, device const uchar* sp, uint sb, uint lane,
                      device const uchar* e8p, thread float* w) {
    switch (code) {
        case 3: return nc_dec8t<3>(rp, sp, sb, lane, e8p, w);
        case 4: return nc_dec8t<4>(rp, sp, sb, lane, e8p, w);
        case 6: return nc_dec8t<6>(rp, sp, sb, lane, e8p, w);
        case 7: return nc_dec8t<7>(rp, sp, sb, lane, e8p, w);
        case 9: return nc_dec8t<9>(rp, sp, sb, lane, e8p, w);
        case 100: return nc_dec8t<100>(rp, sp, sb, lane, e8p, w);
        default: return nc_dec8t<8>(rp, sp, sb, lane, e8p, w);
    }
}

// run the statements once per codec with NCC as a compile-time constant (the codec is uniform over the whole simdgroup)
#define NC_FOR_CODE(code, ...)                                  \
    switch (code) {                                             \
        case 3: { constexpr uint NCC = 3; __VA_ARGS__ } break;   \
        case 4: { constexpr uint NCC = 4; __VA_ARGS__ } break;   \
        case 6: { constexpr uint NCC = 6; __VA_ARGS__ } break;   \
        case 7: { constexpr uint NCC = 7; __VA_ARGS__ } break;   \
        case 9: { constexpr uint NCC = 9; __VA_ARGS__ } break;   \
        case 100: { constexpr uint NCC = 100; __VA_ARGS__ } break; \
        default: { constexpr uint NCC = 8; __VA_ARGS__ } break;  \
    }

// Decode the 8 consecutive weights [sb*256 + lane*8, +8) of one matrix row.
//   rp : row start (superblock codes / bf16 / mxfp4 plane 0)
//   sp : mxfp4 scale-plane row start (unused otherwise)
inline void nc_dec8(uint code, device const uchar* rp, device const uchar* sp, uint sb, uint lane,
                    device const uchar* e8p, thread float* w) {
    const uint idx0 = lane * 8u;
    if (code == NC_MX) {
        const uint k0 = sb * 256u + idx0;
        device const uchar* p = rp + (k0 >> 1);
        const uint v = nc_ld32(p);
        const float sc = as_type<float>(uint(sp[k0 >> 5]) << 23);
        for (int j = 0; j < 4; ++j) {
            const uint b = (v >> (8 * j)) & 0xFFu;
            w[2 * j] = NC_MXLUT[b & 15u] * sc;
            w[2 * j + 1] = NC_MXLUT[b >> 4] * sc;
        }
        return;
    }
    if (code == NC_BF16) {
        device const ushort* q = (device const ushort*)(rp + ulong(sb * 256u + idx0) * 2);
        for (int j = 0; j < 8; ++j) w[j] = as_type<float>(uint(q[j]) << 16);
        return;
    }
    device const uchar* blk = rp + ulong(sb) * nc_sbb(code);
    const float d = float(as_type<half>(*(device const ushort*)blk));
    const float eff = d * (float(blk[2 + (lane >> 3)]) / 255.0f);
    device const uchar* pl = blk + 6;
    if (code == NC_S8) {
        const uint a = nc_ld32(pl + idx0);
        const uint b = nc_ld32(pl + idx0 + 4);
        for (int j = 0; j < 4; ++j) {
            w[j] = float(char((a >> (8 * j)) & 0xFFu)) * eff;
            w[4 + j] = float(char((b >> (8 * j)) & 0xFFu)) * eff;
        }
    } else if (code == NC_E8P) {
        const uint idx8 = pl[2 * lane];
        const uint sg = pl[2 * lane + 1];
        device const uchar* tr = e8p + idx8 * 8u;
        for (int j = 0; j < 8; ++j) {
            const float m = float(tr[j]);
            w[j] = ((sg >> j) & 1u) && m != 0.0f ? -m * eff : m * eff;
        }
    } else if (code == NC_S4) {
        const uint v = nc_ld32(pl + (idx0 >> 1));
        for (int j = 0; j < 4; ++j) {
            const uint b = (v >> (8 * j)) & 0xFFu;
            w[2 * j] = (float(b & 15u) - 7.5f) * eff;
            w[2 * j + 1] = (float(b >> 4) - 7.5f) * eff;
        }
    } else if (code == NC_S3) {
        const uint lo = uint(pl[idx0 >> 2]) | (uint(pl[(idx0 >> 2) + 1]) << 8);
        const uint hi = pl[64 + (idx0 >> 3)];
        for (int j = 0; j < 8; ++j) {
            const uint q = ((lo >> (2 * j)) & 3u) | (((hi >> j) & 1u) << 2);
            w[j] = (float(q) - 3.5f) * eff;
        }
    } else {  // S6
        const uint v = nc_ld32(pl + (idx0 >> 1));
        const uint hi = uint(pl[128 + (idx0 >> 2)]) | (uint(pl[128 + (idx0 >> 2) + 1]) << 8);
        for (int j = 0; j < 4; ++j) {
            const uint b = (v >> (8 * j)) & 0xFFu;
            const uint q0 = (b & 15u) | (((hi >> (4 * j)) & 3u) << 4);
            const uint q1 = (b >> 4) | (((hi >> (4 * j + 2)) & 3u) << 4);
            w[2 * j] = (float(q0) - 31.5f) * eff;
            w[2 * j + 1] = (float(q1) - 31.5f) * eff;
        }
    }
}

// ----------------------------------------------------------------------------------------------
// Quantized / BF16 GEMV: y[t, row] (+)= W[row, :] . x[t, :]      for t in [0, M)   (NT tokens per pass)
// One simdgroup per output row, four rows per threadgroup (128 threads).
// ----------------------------------------------------------------------------------------------
struct GemvP {
    uint rows;
    uint K;
    uint ldx;
    uint ldy;
    uint M;
    uint acc;
    uint code;
    uint pad;
};

template <uint code, int NT>
inline void nc_row_dot_t(device const uchar* W, uint row, uint rows, uint K, device const uchar* e8p, uint lane, int M,
                         device const float* x, uint ldx, uint t0, thread float* acc) {
    device const uchar* rp = W + ulong(row) * nc_row_bytes(code, K);
    device const uchar* sp = W + ulong(rows) * nc_row_bytes(code, K) + ulong(row) * (K >> 5);
    const uint nsb = K >> 8;
#if NC_UCR > 1
#pragma clang loop unroll_count(NC_UCR)
#endif
    for (uint sb = 0; sb < nsb; ++sb) {
        if (code == NC_S4) {
            device const uchar* blk = rp + ulong(sb) * 134ul;
            const float d = float(as_type<half>(*(device const ushort*)blk));
            const float sc = d * (float(blk[2 + (lane >> 3)]) * (1.0f / 255.0f));
            const uint v = nc_ld32(blk + 6 + (lane << 2));
            const float4 q0 = float4(float(v & 15u), float((v >> 4) & 15u), float((v >> 8) & 15u), float((v >> 12) & 15u));
            const float4 q1 = float4(float((v >> 16) & 15u), float((v >> 20) & 15u), float((v >> 24) & 15u), float((v >> 28) & 15u));
            for (int t = 0; t < NT; ++t) {
                if (int(t0) + t >= M) break;
                device const float4* xp = (device const float4*)(x + ulong(t0 + t) * ldx + sb * 256u + lane * 8u);
                const float4 a = xp[0], b = xp[1];
                const float xsum = (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
                acc[t] += sc * (dot(q0, a) + dot(q1, b) - 7.5f * xsum);
            }
        } else {
            float w[8];
            const float sc = nc_dec8t<code>(rp, sp, sb, lane, e8p, w);
            const float4 w0 = float4(w[0], w[1], w[2], w[3]);
            const float4 w1 = float4(w[4], w[5], w[6], w[7]);
            for (int t = 0; t < NT; ++t) {
                if (int(t0) + t >= M) break;
                device const float4* xp = (device const float4*)(x + ulong(t0 + t) * ldx + sb * 256u + lane * 8u);
                acc[t] += sc * (dot(w0, xp[0]) + dot(w1, xp[1]));
            }
        }
    }
}

// Two adjacent output rows (row0, row0 + 1) sharing the same activation loads
template <uint code, int NT>
inline void nc_row_dot2_t(device const uchar* W, uint row0, uint rows, uint K, device const uchar* e8p, uint lane, int M,
                          device const float* x, uint ldx, uint t0, thread float* acc0, thread float* acc1) {
    const ulong rb = nc_row_bytes(code, K);
    const uint sbytes = K >> 5;
    device const uchar* rp0 = W + ulong(row0) * rb;
    device const uchar* rp1 = rp0 + rb;
    device const uchar* sp0 = W + ulong(rows) * rb + ulong(row0) * sbytes;
    device const uchar* sp1 = sp0 + sbytes;
    const uint nsb = K >> 8;
#if NC_UCR > 1
#pragma clang loop unroll_count(NC_UCR)
#endif
    for (uint sb = 0; sb < nsb; ++sb) {
        if (code == NC_S4) {
            device const uchar* b0 = rp0 + ulong(sb) * 134ul;
            device const uchar* b1 = rp1 + ulong(sb) * 134ul;
            const float s0 = float(as_type<half>(*(device const ushort*)b0)) * (float(b0[2 + (lane >> 3)]) * (1.0f / 255.0f));
            const float s1 = float(as_type<half>(*(device const ushort*)b1)) * (float(b1[2 + (lane >> 3)]) * (1.0f / 255.0f));
            const uint v0 = nc_ld32(b0 + 6 + (lane << 2));
            const uint v1 = nc_ld32(b1 + 6 + (lane << 2));
            const float4 q0a = float4(float(v0 & 15u), float((v0 >> 4) & 15u), float((v0 >> 8) & 15u), float((v0 >> 12) & 15u));
            const float4 q0b = float4(float((v0 >> 16) & 15u), float((v0 >> 20) & 15u), float((v0 >> 24) & 15u), float((v0 >> 28) & 15u));
            const float4 q1a = float4(float(v1 & 15u), float((v1 >> 4) & 15u), float((v1 >> 8) & 15u), float((v1 >> 12) & 15u));
            const float4 q1b = float4(float((v1 >> 16) & 15u), float((v1 >> 20) & 15u), float((v1 >> 24) & 15u), float((v1 >> 28) & 15u));
            for (int t = 0; t < NT; ++t) {
                if (int(t0) + t >= M) break;
                device const float4* xp = (device const float4*)(x + ulong(t0 + t) * ldx + sb * 256u + lane * 8u);
                const float4 a = xp[0], b = xp[1];
                const float xsum75 = 7.5f * ((a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w));
                acc0[t] += s0 * (dot(q0a, a) + dot(q0b, b) - xsum75);
                acc1[t] += s1 * (dot(q1a, a) + dot(q1b, b) - xsum75);
            }
        } else {
            float wa[8], wb[8];
            const float s0 = nc_dec8t<code>(rp0, sp0, sb, lane, e8p, wa);
            const float s1 = nc_dec8t<code>(rp1, sp1, sb, lane, e8p, wb);
            const float4 w0a = float4(wa[0], wa[1], wa[2], wa[3]), w0b = float4(wa[4], wa[5], wa[6], wa[7]);
            const float4 w1a = float4(wb[0], wb[1], wb[2], wb[3]), w1b = float4(wb[4], wb[5], wb[6], wb[7]);
            for (int t = 0; t < NT; ++t) {
                if (int(t0) + t >= M) break;
                device const float4* xp = (device const float4*)(x + ulong(t0 + t) * ldx + sb * 256u + lane * 8u);
                const float4 a = xp[0], b = xp[1];
                acc0[t] += s0 * (dot(w0a, a) + dot(w0b, b));
                acc1[t] += s1 * (dot(w1a, a) + dot(w1b, b));
            }
        }
    }
}

template <int NT>
inline void nc_row_dot_n(uint code, device const uchar* W, uint row, uint rows, uint K, device const uchar* e8p, uint lane, int M,
                         device const float* x, uint ldx, uint t0, thread float* acc) {
    NC_FOR_CODE(code, nc_row_dot_t<NCC, NT>(W, row, rows, K, e8p, lane, M, x, ldx, t0, acc);)
}

template <int NT>
inline void nc_row_dot2_n(uint code, device const uchar* W, uint row0, uint rows, uint K, device const uchar* e8p, uint lane, int M,
                          device const float* x, uint ldx, uint t0, thread float* acc0, thread float* acc1) {
    NC_FOR_CODE(code, nc_row_dot2_t<NCC, NT>(W, row0, rows, K, e8p, lane, M, x, ldx, t0, acc0, acc1);)
}

template <int NT>
kernel void nc_gemv(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                    device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                    device const uchar* e8p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    if (row0 + 1u < p.rows) {
        nc_row_dot2_n<NT>(p.code, W, row0, p.rows, p.K, e8p, lane, int(p.M), x, p.ldx, t0, acc0, acc1);
        for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
        if (lane == 0u) {
            for (int t = 0; t < NT; ++t) {
                if (t0 + uint(t) < p.M) {
                    device float* o = y + ulong(t0 + t) * p.ldy + row0;
                    o[0] = p.acc ? (o[0] + acc0[t]) : acc0[t];
                    o[1] = p.acc ? (o[1] + acc1[t]) : acc1[t];
                }
            }
        }
    } else {
        nc_row_dot_n<NT>(p.code, W, row0, p.rows, p.K, e8p, lane, int(p.M), x, p.ldx, t0, acc0);
        for (int t = 0; t < NT; ++t) acc0[t] = simd_sum(acc0[t]);
        if (lane == 0u) {
            for (int t = 0; t < NT; ++t) {
                if (t0 + uint(t) < p.M) {
                    device float* o = y + ulong(t0 + t) * p.ldy + row0;
                    o[0] = p.acc ? (o[0] + acc0[t]) : acc0[t];
                }
            }
        }
    }
}
template [[host_name("nc_gemv_1")]] kernel void nc_gemv<1>(device const uchar*, device const float*, device float*,
                                                          constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_2")]] kernel void nc_gemv<2>(device const uchar*, device const float*, device float*,
                                                          constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_3")]] kernel void nc_gemv<3>(device const uchar*, device const float*, device float*,
                                                          constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_4")]] kernel void nc_gemv<4>(device const uchar*, device const float*, device float*,
                                                          constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_8")]] kernel void nc_gemv<8>(device const uchar*, device const float*, device float*,
                                                          constant GemvP&, device const uchar*, uint2, uint, uint);

// ----------------------------------------------------------------------------------------------
// Small elementwise / reduction kernels
// ----------------------------------------------------------------------------------------------
inline float nc_sigmoid(float v) { return 1.0f / (1.0f + exp(-v)); }
inline float nc_silu(float v) { return v / (1.0f + exp(-v)); }
inline float nc_relu2(float v) {
    const float c = 16.0f * tanh(v * (1.0f / 16.0f));
    const float r = max(c, 0.0f);
    return r * r;
}

// block-wide sum for <= 1024 threads
inline float nc_tg_sum(float v, threadgroup float* sm, uint tid, uint nthr) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a = 0.0f;
    const uint nw = (nthr + 31u) >> 5;
    for (uint i = 0; i < nw; ++i) a += sm[i];
    return a;
}

// out[t,:] = rms( sum_s sigmoid(rl[s]) * st[t,s,:] ) * nw     (D = 3072, 256 threads)
kernel void nc_wide_read_rms(device const float* st [[buffer(0)]], device const float* rl [[buffer(1)]],
                             device const float* nw [[buffer(2)]], device float* out [[buffer(3)]],
                             constant float& eps [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const float a0 = nc_sigmoid(rl[0]), a1 = nc_sigmoid(rl[1]), a2 = nc_sigmoid(rl[2]);
    device const float* s = st + ulong(t) * 3 * 3072;
    float v[12];
    float ss = 0.0f;
    for (int i = 0; i < 12; ++i) {
        const uint e = tid + i * 256u;
        v[i] = a0 * s[e] + a1 * s[3072 + e] + a2 * s[6144 + e];
        ss += v[i] * v[i];
    }
    ss = nc_tg_sum(ss, sm, tid, 256);
    const float r = 1.0f / sqrt(ss * (1.0f / 3072.0f) + eps);
    for (int i = 0; i < 12; ++i) {
        const uint e = tid + i * 256u;
        out[ulong(t) * 3072 + e] = v[i] * r * nw[e];
    }
}

// out[t,s,:] = gamma_s * pre[t,s,:] + w_s * upd[t,:]
kernel void nc_wide_write(device const float* pre [[buffer(0)]], device const float* upd [[buffer(1)]],
                          device const float* wl [[buffer(2)]], device const float* rt [[buffer(3)]],
                          device float* out [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint e = gid % 3072u;
    const uint s = (gid / 3072u) % 3u;
    const uint t = gid / (3072u * 3u);
    const float w = 2.0f * nc_sigmoid(wl[s]);
    const float g = 1.0f - 0.1f * nc_sigmoid(-rt[s]);
    out[gid] = g * pre[gid] + w * upd[ulong(t) * 3072 + e];
}

// Normalized 128-block Walsh-Hadamard along rows of [M, K]; optional relu2 before the transform.
// grid (K/128, M), 128 threads.

// 128-point normalized Walsh-Hadamard of one block held by a simdgroup (4 consecutive elements per lane)
inline float4 nc_fwht128_sg(float4 v, uint lane) {
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
    for (uint h = 4; h < 128u; h <<= 1) {
        const uint m = h >> 2;
        const float4 o = simd_shuffle_xor(v, ushort(m));
        v = ((lane & m) != 0u) ? (o - v) : (v + o);
    }
    return v * 0.08838834764831845f;
}

// Normalized 128-block Walsh-Hadamard along rows of [M, K]; optional relu2 before the transform.
// One simdgroup per 128-block: dispatchThreads(M * K / 128 * 32).
kernel void nc_fwht128(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                       constant uint& K [[buffer(2)]], constant uint& relu2 [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
    const uint g = gid >> 5, lane = gid & 31u;
    const uint nb = K >> 7;
    const ulong base = ulong(g / nb) * K + ulong(g % nb) * 128u + lane * 4u;
    float4 v = *(device const float4*)(in + base);
    if (relu2) v = float4(nc_relu2(v.x), nc_relu2(v.y), nc_relu2(v.z), nc_relu2(v.w));
    *(device float4*)(out + base) = nc_fwht128_sg(v, lane);
}

// after expert stage 1: a = relu2(h) and its rotated copy. dispatchThreads(nwork * 32 blocks * 32 lanes)
kernel void nc_expert_act(device const float* h [[buffer(0)]], device float* a [[buffer(1)]],
                          device float* ah [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint g = gid >> 5, lane = gid & 31u;
    const ulong base = ulong(g >> 5) * 4096 + ulong(g & 31u) * 128u + lane * 4u;
    float4 v = *(device const float4*)(h + base);
    v = float4(nc_relu2(v.x), nc_relu2(v.y), nc_relu2(v.z), nc_relu2(v.w));
    *(device float4*)(a + base) = v;
    *(device float4*)(ah + base) = nc_fwht128_sg(v, lane);
}
// prefill: the tensor-op stage 2 converts its activations to half anyway, so store them in half (identical values, a third less traffic)
kernel void nc_expert_act_h(device const float* h [[buffer(0)]], device half* a [[buffer(1)]],
                            device half* ah [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint g = gid >> 5, lane = gid & 31u;
    const ulong base = ulong(g >> 5) * 4096 + ulong(g & 31u) * 128u + lane * 4u;
    float4 v = *(device const float4*)(h + base);
    v = float4(nc_relu2(v.x), nc_relu2(v.y), nc_relu2(v.z), nc_relu2(v.w));
    const float4 r = nc_fwht128_sg(v, lane);
    *(device half4*)(a + base) = half4(half(v.x), half(v.y), half(v.z), half(v.w));
    *(device half4*)(ah + base) = half4(half(r.x), half(r.y), half(r.z), half(r.w));
}

// out[i] = relu2(in[i]) (plain, used when no rotation is wanted)
kernel void nc_relu2(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
    out[gid] = nc_relu2(in[gid]);
}

// LayerNorm over D (<= 4096) with weight+bias, eps; one threadgroup per row, 256 threads
kernel void nc_layernorm(device const float* in [[buffer(0)]], device const float* w [[buffer(1)]],
                         device const float* b [[buffer(2)]], device float* out [[buffer(3)]],
                         constant uint& D [[buffer(4)]], constant float& eps [[buffer(5)]],
                         uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    float s = 0.0f;
    for (uint e = tid; e < D; e += 256u) s += in[ulong(t) * D + e];
    const float mu = nc_tg_sum(s, sm, tid, 256) / float(D);
    float q = 0.0f;
    for (uint e = tid; e < D; e += 256u) {
        const float d = in[ulong(t) * D + e] - mu;
        q += d * d;
    }
    const float var = nc_tg_sum(q, sm, tid, 256) / float(D);
    const float r = 1.0f / sqrt(var + eps);
    for (uint e = tid; e < D; e += 256u) out[ulong(t) * D + e] = (in[ulong(t) * D + e] - mu) * r * w[e] + b[e];
}

// Plain RMSNorm over D with optional weight (null weight -> pass a ones buffer); one TG per row, 256 threads
kernel void nc_rmsnorm(device const float* in [[buffer(0)]], device const float* w [[buffer(1)]],
                       device float* out [[buffer(2)]], constant uint& D [[buffer(3)]],
                       constant float& eps [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    float s = 0.0f;
    for (uint e = tid; e < D; e += 256u) {
        const float v = in[ulong(t) * D + e];
        s += v * v;
    }
    const float r = 1.0f / sqrt(nc_tg_sum(s, sm, tid, 256) / float(D) + eps);
    for (uint e = tid; e < D; e += 256u) out[ulong(t) * D + e] = in[ulong(t) * D + e] * r * w[e];
}

// Embedding: token ids -> streams [T,3,3072] (all three streams = the embedding), rotated back if fwht.
// grid T, 384 threads (one 8-weight chunk per thread).
kernel void nc_embed(device const uchar* W [[buffer(0)]], device const int* ids [[buffer(1)]],
                     device float* st [[buffer(2)]], device const uchar* e8p [[buffer(3)]],
                     constant uint& code [[buffer(4)]], constant uint& fwht [[buffer(5)]],
                     uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s[3072];
    const uint tok = uint(ids[t]);
    device const uchar* rp = W + ulong(tok) * nc_row_bytes(code, 3072);
    float w[8];
    nc_dec8(code, rp, rp, tid >> 5, tid & 31u, e8p, w);
    for (int j = 0; j < 8; ++j) s[tid * 8u + j] = w[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (fwht) {
        for (uint h = 1; h < 128u; h <<= 1) {
            for (uint i = tid; i < 1536u; i += 384u) {
                const uint blk = i >> 6, j = i & 63u;
                const uint lo = (j / h) * 2u * h + (j % h);
                const float a = s[blk * 128u + lo];
                const float b = s[blk * 128u + lo + h];
                s[blk * 128u + lo] = a + b;
                s[blk * 128u + lo + h] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    const float sc = fwht ? 0.08838834764831845f : 1.0f;
    for (uint e = tid; e < 3072u; e += 384u) {
        const float v = s[e] * sc;
        device float* o = st + ulong(t) * 9216;
        o[e] = v;
        o[3072 + e] = v;
        o[6144 + e] = v;
    }
}

// ----------------------------------------------------------------------------------------------
// GDP (Gated DeltaProduct, P = 3)
// ----------------------------------------------------------------------------------------------
// proj [T,18528]: qkv = [0,16896), z = [16896,18432), a = [18432,18456), b = [18456,18528)
// causal depthwise conv (kernel 4) + silu on the 16896 channels; state [16896,3] persists.
// grid (16896, ceil(T / 128)): chunk ci handles tokens [128 ci, 128 ci + 128); its history is the three previous raw inputs (the persistent state for the
// first chunk). The first chunk also writes the new state (the last three inputs), read from proj, so no chunk waits for another.
kernel void nc_gdp_conv(device const float* proj [[buffer(0)]], device const uchar* wconv [[buffer(1)]],
                        device float* state [[buffer(2)]], device float* co [[buffer(3)]],
                        constant uint& T [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    if (c >= 16896u) return;
    const uint t0 = gid.y * 128u;
    if (t0 >= T) return;
    device const ushort* wq = (device const ushort*)wconv;
    const float w0 = as_type<float>(uint(wq[c * 4 + 0]) << 16);
    const float w1 = as_type<float>(uint(wq[c * 4 + 1]) << 16);
    const float w2 = as_type<float>(uint(wq[c * 4 + 2]) << 16);
    const float w3 = as_type<float>(uint(wq[c * 4 + 3]) << 16);
    float p0, p1, p2;
    if (t0 == 0u) {
        p0 = state[c * 3 + 0]; p1 = state[c * 3 + 1]; p2 = state[c * 3 + 2];
    } else {
        p0 = proj[ulong(t0 - 3u) * 18528 + c]; p1 = proj[ulong(t0 - 2u) * 18528 + c]; p2 = proj[ulong(t0 - 1u) * 18528 + c];
    }
    const uint t1 = min(t0 + 128u, T);
    for (uint t = t0; t < t1; ++t) {
        const float x = proj[ulong(t) * 18528 + c];
        const float v = p0 * w0 + p1 * w1 + p2 * w2 + x * w3;
        co[ulong(t) * 16896 + c] = nc_silu(v);
        p0 = p1;
        p1 = p2;
        p2 = x;
    }
    if (t0 == 0u) {
        // new state: the last three inputs (older ones from the old state when T < 3)
        float s0, s1, s2;
        const float o0 = state[c * 3 + 0], o1 = state[c * 3 + 1], o2 = state[c * 3 + 2];
        const float xa = (T >= 3u) ? proj[ulong(T - 3u) * 18528 + c] : 0.0f;
        const float xb = (T >= 2u) ? proj[ulong(T - 2u) * 18528 + c] : 0.0f;
        const float xc = proj[ulong(T - 1u) * 18528 + c];
        if (T >= 3u) { s0 = xa; s1 = xb; s2 = xc; }
        else if (T == 2u) { s0 = o2; s1 = xb; s2 = xc; }
        else { s0 = o1; s1 = o2; s2 = xc; }
        state[c * 3 + 0] = s0; state[c * 3 + 1] = s1; state[c * 3 + 2] = s2;
    }
}

// q/k L2 normalization, beta, decay.  grid (T, 24), 128 threads
//   qn [T,24,128] (scaled 128^-0.5), kn [T,24,3,128], beta [T,24,3], decay [T,24]
kernel void nc_gdp_prep(device const float* co [[buffer(0)]], device const float* proj [[buffer(1)]],
                        device const float* alog [[buffer(2)]], device const float* dtb [[buffer(3)]],
                        device float* qn [[buffer(4)]], device float* kn [[buffer(5)]],
                        device float* beta [[buffer(6)]], device float* decay [[buffer(7)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[4];
    const uint t = tg.x, h = tg.y;
    for (uint v = 0; v < 4; ++v) {
        const float x = (v == 0) ? co[ulong(t) * 16896 + h * 128 + tid]
                                 : co[ulong(t) * 16896 + 3072 + (h * 3 + (v - 1)) * 128 + tid];
        const float ss = nc_tg_sum(x * x, sm, tid, 128);
        const float r = 1.0f / sqrt(ss + 1e-6f);
        if (v == 0) {
            qn[(ulong(t) * 24 + h) * 128 + tid] = x * r * 0.08838834764831845f;
        } else {
            kn[((ulong(t) * 24 + h) * 3 + (v - 1)) * 128 + tid] = x * r;
        }
    }
    if (tid < 3) beta[(ulong(t) * 24 + h) * 3 + tid] = nc_sigmoid(proj[ulong(t) * 18528 + 18456 + h * 3 + tid]);
    if (tid == 3) {
        const float a = proj[ulong(t) * 18528 + 18432 + h] + dtb[h];
        const float sp = (a > 20.0f) ? a : log(1.0f + exp(a));
        decay[ulong(t) * 24 + h] = exp(-exp(alog[h]) * sp);
    }
}

// sequential scan; one simdgroup per value row, 8 rows per threadgroup; grid (8, 24)
// Same recurrence as nc_gdp_scan with 8 lanes per state row (a simdgroup holds 4 rows, a lane 16 of the 128 floats): the four dependent
// reductions per token are 3 xor-shuffles instead of a 32-lane simd_sum, and the FMA / load work per row is shared 4 rows to a simdgroup.
// grid (4, 24), 128 threads: row = tg.x * 16 + simdgroup * 4 + lane / 8. The inputs of step t + 1 are loaded while step t computes.
kernel void nc_gdp_scan8(device const float* qn [[buffer(0)]], device const float* kn [[buffer(1)]],
                         device const float* co [[buffer(2)]], device const float* beta [[buffer(3)]],
                         device const float* decay [[buffer(4)]], device float* state [[buffer(5)]],
                         device float* o [[buffer(6)]], constant uint& T [[buffer(7)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.y;
    const uint part = lane & 7u;
    const uint row = tg.x * 16u + sg * 4u + (lane >> 3);
    device float4* sp4 = (device float4*)(state + (ulong(h) * 64 + row) * 128) + part * 4u;
    float4 s[4];
    for (uint j = 0; j < 4u; ++j) s[j] = sp4[j];
    float4 kn_[3][4], qn_[4];
    float dec_n = 0.0f, v_n[3] = {0.0f, 0.0f, 0.0f}, b_n[3] = {0.0f, 0.0f, 0.0f};
    if (T > 0u) {
        device const float4* k4 = (device const float4*)(kn + (ulong(0) * 24 + h) * 3 * 128) + part * 4u;
        device const float4* q4 = (device const float4*)(qn + (ulong(0) * 24 + h) * 128) + part * 4u;
        dec_n = decay[h];
        for (uint p = 0; p < 3u; ++p) {
            for (uint j = 0; j < 4u; ++j) kn_[p][j] = k4[p * 32u + j];
            v_n[p] = co[12288 + (h * 3 + p) * 64 + row];
            b_n[p] = beta[h * 3 + p];
        }
        for (uint j = 0; j < 4u; ++j) qn_[j] = q4[j];
    }
    for (uint t = 0; t < T; ++t) {
        const float dec = dec_n;
        float4 kc[3][4], qc[4];
        float vc[3], bc[3];
        for (uint p = 0; p < 3u; ++p) {
            for (uint j = 0; j < 4u; ++j) kc[p][j] = kn_[p][j];
            vc[p] = v_n[p];
            bc[p] = b_n[p];
        }
        for (uint j = 0; j < 4u; ++j) qc[j] = qn_[j];
        if (t + 1u < T) {
            const uint tn = t + 1u;
            device const float4* k4 = (device const float4*)(kn + (ulong(tn) * 24 + h) * 3 * 128) + part * 4u;
            device const float4* q4 = (device const float4*)(qn + (ulong(tn) * 24 + h) * 128) + part * 4u;
            dec_n = decay[ulong(tn) * 24 + h];
            for (uint p = 0; p < 3u; ++p) {
                for (uint j = 0; j < 4u; ++j) kn_[p][j] = k4[p * 32u + j];
                v_n[p] = co[ulong(tn) * 16896 + 12288 + (h * 3 + p) * 64 + row];
                b_n[p] = beta[(ulong(tn) * 24 + h) * 3 + p];
            }
            for (uint j = 0; j < 4u; ++j) qn_[j] = q4[j];
        }
        for (uint j = 0; j < 4u; ++j) s[j] *= dec;
        for (uint p = 0; p < 3u; ++p) {
            float d = dot(s[0], kc[p][0]) + dot(s[1], kc[p][1]) + dot(s[2], kc[p][2]) + dot(s[3], kc[p][3]);
            d += simd_shuffle_xor(d, 1u);
            d += simd_shuffle_xor(d, 2u);
            d += simd_shuffle_xor(d, 4u);
            const float coef = (vc[p] - d) * bc[p];
            for (uint j = 0; j < 4u; ++j) s[j] += coef * kc[p][j];
        }        float ov = dot(s[0], qc[0]) + dot(s[1], qc[1]) + dot(s[2], qc[2]) + dot(s[3], qc[3]);
        ov += simd_shuffle_xor(ov, 1u);
        ov += simd_shuffle_xor(ov, 2u);
        ov += simd_shuffle_xor(ov, 4u);
        if (part == 0u) o[ulong(t) * 1536 + h * 64 + row] = ov;
    }
    for (uint j = 0; j < 4u; ++j) sp4[j] = s[j];
}

kernel void nc_gdp_scan(device const float* qn [[buffer(0)]], device const float* kn [[buffer(1)]],
                        device const float* co [[buffer(2)]], device const float* beta [[buffer(3)]],
                        device const float* decay [[buffer(4)]], device float* state [[buffer(5)]],
                        device float* o [[buffer(6)]], constant uint& T [[buffer(7)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint h = tg.y;
    const uint row = tg.x * 8u + sg;
    device float4* sp4 = (device float4*)(state + (ulong(h) * 64 + row) * 128);
    float4 s = sp4[lane];
    // software-pipelined: the inputs of step t+1 are loaded while step t computes
    float dec_n = 0.0f;
    float4 k_n[3], q_n = float4(0.0f);
    float v_n[3] = {0.0f, 0.0f, 0.0f}, b_n[3] = {0.0f, 0.0f, 0.0f};
    if (T > 0u) {
        dec_n = decay[h];
        device const float4* k4 = (device const float4*)(kn + (ulong(h)) * 3 * 128);
        for (uint p = 0; p < 3; ++p) {
            k_n[p] = k4[p * 32 + lane];
            v_n[p] = co[12288 + (h * 3 + p) * 64 + row];
            b_n[p] = beta[h * 3 + p];
        }
        q_n = ((device const float4*)(qn + ulong(h) * 128))[lane];
    }
    for (uint t = 0; t < T; ++t) {
        const float dec = dec_n;
        const float4 kc0 = k_n[0], kc1 = k_n[1], kc2 = k_n[2], qc = q_n;
        const float vc0 = v_n[0], vc1 = v_n[1], vc2 = v_n[2], bc0 = b_n[0], bc1 = b_n[1], bc2 = b_n[2];
        if (t + 1u < T) {
            const uint tn = t + 1u;
            dec_n = decay[ulong(tn) * 24 + h];
            device const float4* k4 = (device const float4*)(kn + (ulong(tn) * 24 + h) * 3 * 128);
            for (uint p = 0; p < 3; ++p) {
                k_n[p] = k4[p * 32 + lane];
                v_n[p] = co[ulong(tn) * 16896 + 12288 + (h * 3 + p) * 64 + row];
                b_n[p] = beta[(ulong(tn) * 24 + h) * 3 + p];
            }
            q_n = ((device const float4*)(qn + (ulong(tn) * 24 + h) * 128))[lane];
        }
        s *= dec;
        s += ((vc0 - simd_sum(dot(s, kc0))) * bc0) * kc0;
        s += ((vc1 - simd_sum(dot(s, kc1))) * bc1) * kc1;
        s += ((vc2 - simd_sum(dot(s, kc2))) * bc2) * kc2;
        const float ov = simd_sum(dot(s, qc));
        if (lane == 0u) o[ulong(t) * 1536 + h * 64 + row] = ov;
    }
    sp4[lane] = s;
}

// u = o * silu(z); per-head rms over 64; * o_norm[1536].  grid (T, 24), 64 threads
kernel void nc_gdp_post(device const float* o [[buffer(0)]], device const float* proj [[buffer(1)]],
                        device const float* onorm [[buffer(2)]], device float* u [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[2];
    const uint t = tg.x, h = tg.y;
    const float z = proj[ulong(t) * 18528 + 16896 + h * 64 + tid];
    const float v = o[ulong(t) * 1536 + h * 64 + tid] * nc_silu(z);
    const float ss = nc_tg_sum(v * v, sm, tid, 64);
    const float r = 1.0f / sqrt(ss * (1.0f / 64.0f) + 1e-5f);
    u[ulong(t) * 1536 + h * 64 + tid] = v * r * onorm[h * 64 + tid];
}

// ----------------------------------------------------------------------------------------------
// DSA / Sparse-MQA (NoPE, 16 query heads share one 256-wide K and V; 128-wide indexer key)
// ----------------------------------------------------------------------------------------------
// write k, v (half) and indexer key ik = LayerNorm(ikraw) (half) at cache position pos0 + t
kernel void nc_dsa_kv_write(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                            device const float* ikraw [[buffer(2)]], device const float* ikw [[buffer(3)]],
                            device const float* ikb [[buffer(4)]], device half* kc [[buffer(5)]],
                            device half* vc [[buffer(6)]], device half* ikc [[buffer(7)]],
                            constant uint& pos0 [[buffer(8)]], uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const ulong pos = ulong(pos0) + t;
    kc[pos * 256 + tid] = half(k[ulong(t) * 256 + tid]);
    vc[pos * 256 + tid] = half(v[ulong(t) * 256 + tid]);
    float x = (tid < 128u) ? ikraw[ulong(t) * 128 + tid] : 0.0f;
    const float mu = nc_tg_sum(x, sm, tid, 256) * (1.0f / 128.0f);
    const float d = (tid < 128u) ? (x - mu) : 0.0f;
    const float var = nc_tg_sum(d * d, sm, tid, 256) * (1.0f / 128.0f);
    const float r = 1.0f / sqrt(var + 1e-6f);
    if (tid < 128u) ikc[pos * 128 + tid] = half(d * r * ikw[tid] + ikb[tid]);
}

// scores[q, j] = sum_h w[q,h] * relu(qi[q,h,:] . ik[j,:]),  j in [0, n_q), n_q = pos0 + q + 1.
// grid (ceil(nmax/256), Bq), 256 threads: one key per thread
kernel void nc_dsa_scores(device const float* qi [[buffer(0)]], device const float* wi [[buffer(1)]],
                          device const half* ikc [[buffer(2)]], device float* scores [[buffer(3)]],
                          constant uint& pos0 [[buffer(4)]], constant uint& q0 [[buffer(5)]],
                          constant uint& nstride [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sq[512];
    const uint q = tg.y;
    const uint gq = q0 + q;  // index within the chunk
    const uint n = pos0 + gq + 1u;
    const uint j = tg.x * 256u + tid;
    if (tg.x * 256u >= n) return;
    sq[tid] = qi[ulong(gq) * 512 + tid];
    sq[256 + tid] = qi[ulong(gq) * 512 + 256 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= n) return;
    device const half4* kp = (device const half4*)(ikc + ulong(j) * 128);
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (uint c = 0; c < 32u; ++c) {
        const float4 kv = float4(kp[c]);
        const uint b = c * 4u;
        d0 += sq[b] * kv.x + sq[b + 1] * kv.y + sq[b + 2] * kv.z + sq[b + 3] * kv.w;
        d1 += sq[128 + b] * kv.x + sq[128 + b + 1] * kv.y + sq[128 + b + 2] * kv.z + sq[128 + b + 3] * kv.w;
        d2 += sq[256 + b] * kv.x + sq[256 + b + 1] * kv.y + sq[256 + b + 2] * kv.z + sq[256 + b + 3] * kv.w;
        d3 += sq[384 + b] * kv.x + sq[384 + b + 1] * kv.y + sq[384 + b + 2] * kv.z + sq[384 + b + 3] * kv.w;
    }
    const float sc = (max(d0, 0.0f) * wi[gq * 4 + 0] + max(d1, 0.0f) * wi[gq * 4 + 1] +
                      max(d2, 0.0f) * wi[gq * 4 + 2] + max(d3, 0.0f) * wi[gq * 4 + 3]) *
                     0.044194173824159216f;  // 512^-0.5 (indexer weights scale)
    scores[ulong(q) * nstride + j] = sc;
}

inline uint nc_f2key(float f) {
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline uint nc_tg_scan_inc_1024(uint val, threadgroup uint* sg_tot, uint tid) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint s = simd_prefix_inclusive_sum(val);
    if (lane == 31u) sg_tot[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        sg_tot[lane] = simd_prefix_inclusive_sum(sg_tot[lane]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s + (sg > 0u ? sg_tot[sg - 1u] : 0u);
}

// top-2048 of scores[q, 0:n) by radix select; writes indices to sel[q0+q, 0:2048). one TG (1024 threads) per query
kernel void nc_dsa_topk(device const float* scores [[buffer(0)]], device int* sel [[buffer(1)]],
                        constant uint& pos0 [[buffer(2)]], constant uint& q0 [[buffer(3)]],
                        constant uint& nstride [[buffer(4)]], uint q [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint shared_thr[4];
    threadgroup uint sg_tot[32];
    const uint gq = q0 + q;
    const uint n = pos0 + gq + 1u;
    device const float* sc = scores + ulong(q) * nstride;
    const uint K = min(2048u, n);
    uint prefix = 0u;      // selected high bits of the k-th key
    uint prefix_mask = 0u;
    uint remaining = K;    // how many of the top-K are still to be found among keys matching the prefix
    for (int pass = 0; pass < 4; ++pass) {
        const uint shift = 24u - 8u * uint(pass);
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < n; j += 1024u) {
            const uint key = nc_f2key(sc[j]);
            if ((key & prefix_mask) == prefix) atomic_fetch_add_explicit(&hist[(key >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            uint bin = 255u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= remaining) {
                    bin = uint(b);
                    shared_thr[0] = bin;
                    shared_thr[1] = remaining - acc;
                    break;
                }
                acc += c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint bin = shared_thr[0];
        remaining = shared_thr[1];
        prefix |= bin << shift;
        prefix_mask |= 255u << shift;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Position-stable compaction: contiguous chunks make membership and output order independent of atomic arrival.
    const uint eq_slots = remaining;
    const uint chunk = (n + 1023u) / 1024u;
    const uint begin = tid * chunk;
    const uint end = min(n, begin + chunk);
    uint gt_count = 0u, eq_count = 0u;
    for (uint j = begin; j < end; ++j) {
        const uint key = nc_f2key(sc[j]);
        gt_count += key > prefix;
        eq_count += key == prefix;
    }
    const uint eq_inc = nc_tg_scan_inc_1024(eq_count, sg_tot, tid);
    uint eq_before = eq_inc - eq_count;
    const uint eq_take = min(eq_count, eq_before < eq_slots ? eq_slots - eq_before : 0u);
    const uint take_count = gt_count + eq_take;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint take_inc = nc_tg_scan_inc_1024(take_count, sg_tot, tid);
    uint out_pos = take_inc - take_count;
    device int* o = sel + ulong(gq) * 2048u;
    for (uint j = begin; j < end; ++j) {
        const uint key = nc_f2key(sc[j]);
        if (key > prefix || (key == prefix && eq_before < eq_slots)) {
            o[out_pos++] = int(j);
            eq_before += key == prefix;
        }
    }
}

// attention for one query token per threadgroup; 16 simdgroups = 16 query heads share K,V.
// If n <= 2048: keys 0..n-1; otherwise the 2048 selected keys. q [T,4096] fp32, out [T,4096] fp32
kernel void nc_dsa_attn(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]],
                        device const half* vc [[buffer(2)]], device const int* sel [[buffer(3)]],
                        device float* out [[buffer(4)]], constant uint& pos0 [[buffer(5)]],
                        uint t [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint n = pos0 + t + 1u;
    const bool use_sel = n > 2048u;
    const uint cnt = use_sel ? 2048u : n;
    const uint h = sg;  // head
    float qv[8];
    for (int j = 0; j < 8; ++j) qv[j] = q[ulong(t) * 4096 + h * 256 + lane * 8 + j];
    float m = -INFINITY, l = 0.0f;
    float acc[8];
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    const float scale = 0.0625f;
    // four keys per iteration: the four K/V loads and the four 32-lane reductions are independent (they overlap), and the running
    // softmax maximum / rescale is updated once per group (one exp for the rescale, four for the weights) instead of once per key
    for (uint i = 0; i < cnt; i += 4u) {
        float dd[4];
        float4 v0[4], v1[4];
        for (uint g = 0; g < 4u; ++g) {
            const uint ii = min(i + g, cnt - 1u);
            const uint kj = use_sel ? uint(sel[ulong(t) * 2048 + ii]) : ii;
            device const half4* kp = (device const half4*)(kc + ulong(kj) * 256 + lane * 8);
            const float4 k0 = float4(kp[0]), k1 = float4(kp[1]);
            dd[g] = qv[0] * k0.x + qv[1] * k0.y + qv[2] * k0.z + qv[3] * k0.w + qv[4] * k1.x + qv[5] * k1.y + qv[6] * k1.z + qv[7] * k1.w;
            device const half4* vp = (device const half4*)(vc + ulong(kj) * 256 + lane * 8);
            v0[g] = float4(vp[0]);
            v1[g] = float4(vp[1]);
        }
        float mn = m;
        for (uint g = 0; g < 4u; ++g) {
            dd[g] = simd_sum(dd[g]) * scale;
            if (i + g >= cnt) dd[g] = -INFINITY;
            mn = max(mn, dd[g]);
        }
        const float corr = exp(m - mn);
        float pw[4];
        float psum = 0.0f;
        for (uint g = 0; g < 4u; ++g) {
            pw[g] = exp(dd[g] - mn);
            psum += pw[g];
        }
        l = l * corr + psum;
        float4 a0 = float4(acc[0], acc[1], acc[2], acc[3]) * corr, a1 = float4(acc[4], acc[5], acc[6], acc[7]) * corr;
        for (uint g = 0; g < 4u; ++g) {
            a0 += pw[g] * v0[g];
            a1 += pw[g] * v1[g];
        }
        acc[0] = a0.x; acc[1] = a0.y; acc[2] = a0.z; acc[3] = a0.w;
        acc[4] = a1.x; acc[5] = a1.y; acc[6] = a1.z; acc[7] = a1.w;
        m = mn;
    }
    const float inv = 1.0f / l;
    for (int j = 0; j < 8; ++j) out[ulong(t) * 4096 + h * 256 + lane * 8 + j] = acc[j] * inv;
}

// ----------------------------------------------------------------------------------------------
// MoE
// ----------------------------------------------------------------------------------------------
// router: logits [T,512] -> top-10 (score + bias), weights = sigmoid / sum * 3.16. one TG (512 threads) per token
kernel void nc_route(device const float* rl [[buffer(0)]], device const float* bias [[buffer(1)]],
                     device int* idx [[buffer(2)]], device float* wout [[buffer(3)]],
                     constant float& rscale [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smv[16];
    threadgroup uint smi[16];
    threadgroup int chosen[10];
    threadgroup float chosen_w[10];
    const float sc = nc_sigmoid(rl[ulong(t) * 512 + tid]);
    const float selv = sc + bias[tid];
    bool taken = false;
    for (int r = 0; r < 10; ++r) {
        float v = taken ? -INFINITY : selv;
        const float mx = simd_max(v);
        const uint cand = (v == mx) ? tid : 100000u;
        const uint mi = simd_min(cand);
        if ((tid & 31u) == 0u) {
            smv[tid >> 5] = mx;
            smi[tid >> 5] = mi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float bm = smv[0];
        uint bi = smi[0];
        for (uint i = 1; i < 16u; ++i) {
            if (smv[i] > bm || (smv[i] == bm && smi[i] < bi)) {
                bm = smv[i];
                bi = smi[i];
            }
        }
        if (tid == bi) {
            taken = true;
            chosen[r] = int(tid);
            chosen_w[r] = sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float sum = 0.0f;
        for (int r = 0; r < 10; ++r) sum += chosen_w[r];
        sum = max(sum, 1e-20f);
        for (int r = 0; r < 10; ++r) {
            idx[t * 10 + r] = chosen[r];
            wout[t * 10 + r] = chosen_w[r] / sum * rscale;
        }
    }
}

struct ExpertEntry {  // GPU runtime descriptor (32 bytes): direct chunked pointers for multi-buffer Section 4
    device const uchar* w1_ptr;
    device const uchar* w2_ptr;
    uint w1_code;
    uint w2_code;
    uint flags;       // bit 0: w1 fwht (cleared for MXFP4), bit 1: w2 fwht (cleared for MXFP4)
    uint pad;
};

struct ExpertP {
    uint stage;      // 1: w1 [4096 x 768], 2: w2 [768 x 4096]
    uint moe_slot;
    uint nwork;      // T * 10
    uint pad;
};

// one row's partial dot product (this lane's 8 weights of every superblock) against one x vector, codec fixed at compile time
template <uint code>
inline float nc_dot1_t(device const uchar* rp, device const uchar* sp, uint nsb, device const float* xs, uint lane,
                       device const uchar* e8p) {
    float acc = 0.0f;
#if NC_UC > 1
#pragma clang loop unroll_count(NC_UC)
#endif
    for (uint sb = 0; sb < nsb; ++sb) {
        float w[8];
        const float sc = nc_dec8t<code>(rp, sp, sb, lane, e8p, w);
        device const float4* xp = (device const float4*)(xs + sb * 256u + lane * 8u);
        const float4 a = xp[0], b = xp[1];
        acc += sc * (w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w);
    }
    return acc;
}
// two adjacent rows against the same x (x loaded once per superblock)
template <uint code>
inline float2 nc_dot2_t(device const uchar* rp, device const uchar* sp, ulong rb, uint sbytes, uint nsb, device const float* xs, uint lane,
                        device const uchar* e8p) {
    float2 acc = float2(0.0f);
#if NC_UC > 1
#pragma clang loop unroll_count(NC_UC)
#endif
    for (uint sb = 0; sb < nsb; ++sb) {
        float w0[8], w1[8];
        const float s0 = nc_dec8t<code>(rp, sp, sb, lane, e8p, w0);
        const float s1 = nc_dec8t<code>(rp + rb, sp + sbytes, sb, lane, e8p, w1);
        device const float4* xp = (device const float4*)(xs + sb * 256u + lane * 8u);
        const float4 a = xp[0], b = xp[1];
        acc.x += s0 * (w0[0] * a.x + w0[1] * a.y + w0[2] * a.z + w0[3] * a.w + w0[4] * b.x + w0[5] * b.y + w0[6] * b.z + w0[7] * b.w);
        acc.y += s1 * (w1[0] * a.x + w1[1] * a.y + w1[2] * a.z + w1[3] * a.w + w1[4] * b.x + w1[5] * b.y + w1[6] * b.z + w1[7] * b.w);
    }
    return acc;
}
inline float2 nc_dot2(uint code, device const uchar* rp, device const uchar* sp, ulong rb, uint sbytes, uint nsb, device const float* xs,
                      uint lane, device const uchar* e8p) {
    float2 r = float2(0.0f);
    NC_FOR_CODE(code, r = nc_dot2_t<NCC>(rp, sp, rb, sbytes, nsb, xs, lane, e8p);)
    return r;
}
inline float nc_dot1(uint code, device const uchar* rp, device const uchar* sp, uint nsb, device const float* xs, uint lane,
                     device const uchar* e8p) {
    float r = 0.0f;
    NC_FOR_CODE(code, r = nc_dot1_t<NCC>(rp, sp, nsb, xs, lane, e8p);)
    return r;
}

// Batched expert GEMV. Work item q = t*10 + j reads expert idx[q]; grid (rowtiles, nwork), 128 threads.
//  stage 1: x = zin(q/10) (rotated copy chosen by the w1 flag), y = h[q, 4096]
//  stage 2: x = a(q) (rotated copy chosen by the w2 flag), y = yq[q, 768]
kernel void nc_expert_gemv(device const ExpertEntry* dir [[buffer(1)]],
                           device const int* idx [[buffer(2)]], device const float* x_raw [[buffer(3)]],
                           device const float* x_rot [[buffer(4)]], device float* y [[buffer(5)]],
                           constant ExpertP& p [[buffer(6)]], device const uchar* e8p [[buffer(7)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint q = tg.y;
    const uint rows = (p.stage == 1u) ? 4096u : 768u;
    const uint K = (p.stage == 1u) ? 768u : 4096u;
    const uint row = tg.x * 4u + sg;
    if (row >= rows) return;
    const ExpertEntry e = dir[p.moe_slot * 512u + uint(idx[q])];
    const bool rot = (p.stage == 1u) ? ((e.flags & 1u) != 0u) : ((e.flags & 2u) != 0u);
    const uint code = (p.stage == 1u) ? e.w1_code : e.w2_code;
    device const uchar* W = (p.stage == 1u) ? e.w1_ptr : e.w2_ptr;
    device const float* xs = (p.stage == 1u) ? ((rot ? x_rot : x_raw) + ulong(q / 10u) * 768)
                                              : ((rot ? x_rot : x_raw) + ulong(q) * 4096);
    device const uchar* rp = W + ulong(row) * nc_row_bytes(code, K);
    device const uchar* sp = W + ulong(rows) * nc_row_bytes(code, K) + ulong(row) * (K >> 5);
    float acc = nc_dot1(code, rp, sp, K >> 8, xs, lane, e8p);
    acc = simd_sum(acc);
    if (lane == 0u) y[ulong(q) * rows + row] = acc;
}


// ---- decode (T = 1): routed expert stage + the shared expert's matching matrix in ONE dispatch ----
// 1-D grid: the first `nrouted` threadgroups are routed work (10 experts, R rows per simdgroup), the rest are shared-expert rows
// (S8_K / dense, 4 rows per threadgroup). The shared matrix is read at full bandwidth while the routed kernels are latency bound.
struct FusedP {
    uint stage;      // 1: routed w1 [4096 x 768], 2: routed w2 [768 x 4096]
    uint moe_slot;
    uint nrouted;    // number of routed threadgroups
    uint T;          // tokens (1 or 2)
    uint sh_rows;
    uint sh_K;
    uint sh_code;
    uint R;          // routed rows per simdgroup (1 or 2)
};
kernel void nc_moe_fused(device const ExpertEntry* dir [[buffer(1)]],
                         device const int* idx [[buffer(2)]], device const float* x_raw [[buffer(3)]],
                         device const float* x_rot [[buffer(4)]], device float* y [[buffer(5)]],
                         constant FusedP& p [[buffer(6)]], device const uchar* e8p [[buffer(7)]],
                         device const uchar* shw [[buffer(8)]], device const float* shx [[buffer(9)]],
                         device float* shy [[buffer(10)]], uint tgid [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= p.nrouted) {
        const uint row = (tgid - p.nrouted) * 4u + sg;
        if (row >= p.sh_rows) return;
        float acc[2] = {0.0f, 0.0f};
        if (p.T == 1u) nc_row_dot_n<1>(p.sh_code, shw, row, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, acc);
        else nc_row_dot_n<2>(p.sh_code, shw, row, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, acc);
        const float s0 = simd_sum(acc[0]), s1 = simd_sum(acc[1]);
        if (lane == 0u) {
            shy[row] = s0;
            if (p.T == 2u) shy[p.sh_rows + row] = s1;
        }
        return;
    }
    const uint rows = (p.stage == 1u) ? 4096u : 768u;
    const uint K = (p.stage == 1u) ? 768u : 4096u;
    const uint R = (p.R == 4u) ? 4u : (p.R == 2u) ? 2u : 1u;
    const uint per_q = rows / (4u * R);
    const uint q = tgid / per_q;
    const uint row0 = ((tgid - q * per_q) * 4u + sg) * R;
    const ExpertEntry e = dir[p.moe_slot * 512u + uint(idx[q])];
    const bool rot = (p.stage == 1u) ? ((e.flags & 1u) != 0u) : ((e.flags & 2u) != 0u);
    const uint code = (p.stage == 1u) ? e.w1_code : e.w2_code;
    device const uchar* W = (p.stage == 1u) ? e.w1_ptr : e.w2_ptr;
    device const float* xs = (p.stage == 1u) ? ((rot ? x_rot : x_raw) + ulong(q / 10u) * 768)
                                              : ((rot ? x_rot : x_raw) + ulong(q) * 4096);
    const ulong rb = nc_row_bytes(code, K);
    device const uchar* rp = W + ulong(row0) * rb;
    device const uchar* sp = W + ulong(rows) * rb + ulong(row0) * (K >> 5);
    if (R == 4u) {
        const float2 v = nc_dot2(code, rp, sp, rb, K >> 5, K >> 8, xs, lane, e8p);
        const float2 u = nc_dot2(code, rp + 2 * rb, sp + 2 * (K >> 5), rb, K >> 5, K >> 8, xs, lane, e8p);
        const float s0 = simd_sum(v.x), s1 = simd_sum(v.y), s2 = simd_sum(u.x), s3 = simd_sum(u.y);
        if (lane == 0u) {
            y[ulong(q) * rows + row0] = s0; y[ulong(q) * rows + row0 + 1u] = s1;
            y[ulong(q) * rows + row0 + 2u] = s2; y[ulong(q) * rows + row0 + 3u] = s3;
        }
        return;
    }
    if (R == 2u) {
        const float2 v = nc_dot2(code, rp, sp, rb, K >> 5, K >> 8, xs, lane, e8p);
        const float s0 = simd_sum(v.x), s1 = simd_sum(v.y);
        if (lane == 0u) { y[ulong(q) * rows + row0] = s0; y[ulong(q) * rows + row0 + 1u] = s1; }
        return;
    }
    const float s = simd_sum(nc_dot1(code, rp, sp, K >> 8, xs, lane, e8p));
    if (lane == 0u) y[ulong(q) * rows + row0] = s;
}

// ---- Small-batch expert deduplication (T = 2..4 verify) + fused routed/shared dispatch ----
struct SmallExpGroup {
    uint expert_id;
    uint count;      // 1..4
    uint q[4];       // work item indices 0 .. T*10 - 1
};

// 1 threadgroup (32 threads): deduplicate n = T*10 (<= 40) routed expert slots into unique groups in SRAM
kernel void nc_moe_dedup_small(device const int* idx [[buffer(0)]], device SmallExpGroup* groups [[buffer(1)]],
                               device uint* meta [[buffer(2)]], constant uint& n [[buffer(3)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0u) return;
    threadgroup uint ge[40], gc[40], gq[40][4];
    uint U = 0u;
    for (uint i = 0u; i < n; ++i) {
        const uint e = uint(idx[i]);
        uint found = U;
        for (uint g = 0u; g < U; ++g) {
            if (ge[g] == e) { found = g; break; }
        }
        if (found == U) {
            ge[U] = e;
            gc[U] = 1u;
            gq[U][0] = i; gq[U][1] = 0u; gq[U][2] = 0u; gq[U][3] = 0u;
            ++U;
        } else if (gc[found] < 4u) {
            const uint c = gc[found];
            gq[found][c] = i;
            gc[found] = c + 1u;
        }
    }
    for (uint g = 0u; g < U; ++g) {
        groups[g].expert_id = ge[g];
        groups[g].count = gc[g];
        groups[g].q[0] = gq[g][0];
        groups[g].q[1] = gq[g][1];
        groups[g].q[2] = gq[g][2];
        groups[g].q[3] = gq[g][3];
    }
    meta[0] = U;
}

template <uint code, uint CNT>
inline void nc_dot2_multi_k(device const uchar* rp, device const uchar* sp, ulong rb, uint sbytes, uint nsb,
                            device const float* xbase, uint xstride, const thread uint* xidx,
                            uint lane, device const uchar* e8p, thread float* acc0, thread float* acc1) {
    for (uint c = 0u; c < CNT; ++c) { acc0[c] = 0.0f; acc1[c] = 0.0f; }
    for (uint sb = 0u; sb < nsb; ++sb) {
        float w0[8], w1[8];
        const float s0 = nc_dec8t<code>(rp, sp, sb, lane, e8p, w0);
        const float s1 = nc_dec8t<code>(rp + rb, sp + sbytes, sb, lane, e8p, w1);
        const float4 w0a = float4(w0[0], w0[1], w0[2], w0[3]), w0b = float4(w0[4], w0[5], w0[6], w0[7]);
        const float4 w1a = float4(w1[0], w1[1], w1[2], w1[3]), w1b = float4(w1[4], w1[5], w1[6], w1[7]);
        for (uint c = 0u; c < CNT; ++c) {
            device const float4* xp = (device const float4*)(xbase + ulong(xidx[c]) * xstride + sb * 256u + lane * 8u);
            const float4 a = xp[0], b = xp[1];
            acc0[c] += s0 * (dot(w0a, a) + dot(w0b, b));
            acc1[c] += s1 * (dot(w1a, a) + dot(w1b, b));
        }
    }
}

template <uint code>
inline void nc_dot2_multi_t(device const uchar* rp, device const uchar* sp, ulong rb, uint sbytes, uint nsb,
                            device const float* xbase, uint xstride, uint cnt, const thread uint* xidx,
                            uint lane, device const uchar* e8p, thread float* acc0, thread float* acc1) {
    if (cnt == 1u) nc_dot2_multi_k<code, 1u>(rp, sp, rb, sbytes, nsb, xbase, xstride, xidx, lane, e8p, acc0, acc1);
    else if (cnt == 2u) nc_dot2_multi_k<code, 2u>(rp, sp, rb, sbytes, nsb, xbase, xstride, xidx, lane, e8p, acc0, acc1);
    else if (cnt == 3u) nc_dot2_multi_k<code, 3u>(rp, sp, rb, sbytes, nsb, xbase, xstride, xidx, lane, e8p, acc0, acc1);
    else nc_dot2_multi_k<code, 4u>(rp, sp, rb, sbytes, nsb, xbase, xstride, xidx, lane, e8p, acc0, acc1);
}

// Fused deduplicated routed + shared MoE for T in {2, 3, 4} (verify).
// Each unique expert's weights are read ONCE for all tokens (1..4) that routed to it.
kernel void nc_moe_fused_dedup(device const ExpertEntry* dir [[buffer(1)]],
                               device const SmallExpGroup* groups [[buffer(2)]], device const uint* meta [[buffer(3)]],
                               device const float* x_raw [[buffer(4)]], device const float* x_rot [[buffer(5)]],
                               device float* y [[buffer(6)]], constant FusedP& p [[buffer(7)]],
                               device const uchar* e8p [[buffer(8)]], device const uchar* shw [[buffer(9)]],
                               device const float* shx [[buffer(10)]], device float* shy [[buffer(11)]],
                               uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= p.nrouted) {
        const uint row0 = ((tgid - p.nrouted) * 4u + sg) * 2u;
        if (row0 >= p.sh_rows) return;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p.T == 2u) nc_row_dot2_n<2>(p.sh_code, shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
        else if (p.T == 3u) nc_row_dot2_n<3>(p.sh_code, shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);
        else nc_row_dot2_n<4>(p.sh_code, shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);
        for (uint t = 0u; t < p.T; ++t) { a0[t] = simd_sum(a0[t]); a1[t] = simd_sum(a1[t]); }
        if (lane == 0u) {
            for (uint t = 0u; t < p.T; ++t) {
                shy[ulong(t) * p.sh_rows + row0] = a0[t];
                if (row0 + 1u < p.sh_rows) shy[ulong(t) * p.sh_rows + row0 + 1u] = a1[t];
            }
        }
        return;
    }
    const uint rows = (p.stage == 1u) ? 4096u : 768u;
    const uint K = (p.stage == 1u) ? 768u : 4096u;
    const uint R = 2u;
    const uint per_g = rows / (4u * R);
    const uint g = tgid / per_g;
    if (g >= meta[0]) return;
    const SmallExpGroup grp = groups[g];
    const uint row0 = ((tgid - g * per_g) * 4u + sg) * R;
    const ExpertEntry e = dir[p.moe_slot * 512u + grp.expert_id];
    const bool s1 = (p.stage == 1u);
    const bool rot = s1 ? ((e.flags & 1u) != 0u) : ((e.flags & 2u) != 0u);
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    device const float* xbase = rot ? x_rot : x_raw;
    const ulong rb = nc_row_bytes(code, K);
    device const uchar* rp = W + ulong(row0) * rb;
    device const uchar* sp = W + ulong(rows) * rb + ulong(row0) * (K >> 5);
    const uint qidx[4] = {grp.q[0], grp.q[1], grp.q[2], grp.q[3]};
    const uint xidx[4] = {
        s1 ? (qidx[0] / 10u) : qidx[0],
        s1 ? (qidx[1] / 10u) : qidx[1],
        s1 ? (qidx[2] / 10u) : qidx[2],
        s1 ? (qidx[3] / 10u) : qidx[3]
    };
    float acc0[4], acc1[4];
    NC_FOR_CODE(code, nc_dot2_multi_t<NCC>(rp, sp, rb, K >> 5, K >> 8, xbase, K, grp.count, xidx, lane, e8p, acc0, acc1);)
    for (uint c = 0u; c < grp.count; ++c) {
        const float v0 = simd_sum(acc0[c]);
        const float v1 = simd_sum(acc1[c]);
        if (lane == 0u) {
            const ulong o = ulong(qidx[c]) * rows + row0;
            y[o] = v0;
            y[o + 1u] = v1;
        }
    }
}

// after stage 1: a = relu2(h) and its rotated copy.  grid (4096/128, nwork)

// z[t,:] = rms( sum_j w[t,j] * yq[t*10+j, :] )   (768, parameter free) ; one TG (768 threads) per token
kernel void nc_moe_combine(device const float* yq [[buffer(0)]], device const float* w [[buffer(1)]],
                           device float* z [[buffer(2)]], constant float& eps [[buffer(3)]],
                           uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[32];
    float s = 0.0f;
    for (int j = 0; j < 10; ++j) s += w[t * 10 + j] * yq[(ulong(t) * 10 + j) * 768 + tid];
    const float ss = nc_tg_sum(s * s, sm, tid, 768);
    z[ulong(t) * 768 + tid] = s / sqrt(ss * (1.0f / 768.0f) + eps);
}

// ----------------------------------------------------------------------------------------------
// final: argmax over logits [N] (two stages)
// ----------------------------------------------------------------------------------------------
kernel void nc_argmax1(device const float* lg [[buffer(0)]], device float* pv [[buffer(1)]],
                       device int* pi [[buffer(2)]], constant uint& N [[buffer(3)]],
                       uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sv[32];
    threadgroup int si[32];
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (uint i = b * 1024u + tid; i < N && i < (b + 1) * 1024u; i += 1024u) {
        const float v = lg[i];
        if (v > best) {
            best = v;
            bi = int(i);
        }
    }
    const float mx = simd_max(best);
    const int mi = simd_min(best == mx ? bi : 0x7fffffff);
    if ((tid & 31u) == 0u) {
        sv[tid >> 5] = mx;
        si[tid >> 5] = mi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bm = sv[0];
        int bj = si[0];
        for (int i = 1; i < 32; ++i)
            if (sv[i] > bm || (sv[i] == bm && si[i] < bj)) {
                bm = sv[i];
                bj = si[i];
            }
        pv[b] = bm;
        pi[b] = bj;
    }
}

kernel void nc_argmax2(device const float* pv [[buffer(0)]], device const int* pi [[buffer(1)]],
                       device int* out [[buffer(2)]], constant uint& nb [[buffer(3)]],
                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sv[32];
    threadgroup int si[32];
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (uint i = tid; i < nb; i += 1024u) {
        if (pv[i] > best || (pv[i] == best && pi[i] < bi)) {
            best = pv[i];
            bi = pi[i];
        }
    }
    const float mx = simd_max(best);
    const int mi = simd_min(best == mx ? bi : 0x7fffffff);
    if ((tid & 31u) == 0u) {
        sv[tid >> 5] = mx;
        si[tid >> 5] = mi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bm = sv[0];
        int bj = si[0];
        for (int i = 1; i < 32; ++i)
            if (sv[i] > bm || (sv[i] == bm && si[i] < bj)) {
                bm = sv[i];
                bj = si[i];
            }
        out[0] = bj;
    }
}

// ==============================================================================================
// Tiled GEMM on simdgroup matrices (prefill / batched verify).  Y[q, row] (+)= W[row,:] . A[q,:]
// Tile BM tokens x 64 rows (BM = 32: K step 128, BM = 128: K step 64); each weight tile is decoded once into
// half and reused for the BM tokens; fp32 accumulation. 128 threads = 4 simdgroups (2x2).
// ==============================================================================================
#include <metal_simdgroup_matrix>

template <int BM>
inline void nc_gemm_core(uint code, device const uchar* W, uint rows, uint K, uint row0, device const uchar* e8p,
                         device const float* A, uint lda, threadgroup const uint* qlist, uint nq, uint a_div,
                         threadgroup half* As, threadgroup half* Bs, device float* Y, uint ldy, uint acc,
                         uint tid, uint sg, uint lane) {
    constexpr int BK = (BM == 32) ? 128 : 64;
    constexpr int AST = BK + 8;
    constexpr int MI = BM / 16;
    const ulong rb = nc_row_bytes(code, K);
    simdgroup_float8x8 c[MI][4];
    for (int i = 0; i < MI; ++i)
        for (int j = 0; j < 4; ++j) c[i][j] = simdgroup_float8x8(0.0f);
    const uint mh = sg >> 1, nh = sg & 1u;
    for (uint kb = 0; kb < K; kb += BK) {
        for (uint i = 0; i < uint(BK / 16); ++i) {  // B: 64 rows x BK weights in chunks of 8
            const uint ci = tid + i * 128u;
            const uint r = ci / uint(BK / 8), cc = ci % uint(BK / 8);
            float w[8];
            const uint row = row0 + r;
            if (row < rows) {
                device const uchar* rp = W + ulong(row) * rb;
                device const uchar* sp = W + ulong(rows) * rb + ulong(row) * (K >> 5);
                nc_dec8(code, rp, sp, kb >> 8, ((kb & 255u) >> 3) + cc, e8p, w);
            } else {
                for (int j = 0; j < 8; ++j) w[j] = 0.0f;
            }
            threadgroup half* d = Bs + (cc * 8u) * 72u + r;
            for (int j = 0; j < 8; ++j) d[j * 72] = half(w[j]);
        }
        for (uint i = 0; i < uint(BM * BK / 512); ++i) {  // A: BM tokens x BK
            const uint ai = tid + i * 128u;
            const uint tk = ai / uint(BK / 4), c4 = ai % uint(BK / 4);
            float4 v = float4(0.0f);
            if (tk < nq) v = *(device const float4*)(A + ulong(qlist[tk] / a_div) * lda + kb + c4 * 4u);
            threadgroup half* d = As + tk * AST + c4 * 4u;
            d[0] = half(v.x); d[1] = half(v.y); d[2] = half(v.z); d[3] = half(v.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0; ks < uint(BK / 8); ++ks) {
            const uint kk = ks * 8u;
            simdgroup_half8x8 b[4];
            for (int j = 0; j < 4; ++j) simdgroup_load(b[j], Bs + kk * 72u + nh * 32u + j * 8u, 72);
            for (int i = 0; i < MI; ++i) {
                simdgroup_half8x8 a;
                simdgroup_load(a, As + (mh * (BM / 2) + i * 8u) * AST + kk, AST);
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(c[i][j], a, b[j], c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = (threadgroup float*)As;
    constexpr int PASSES = (BM == 32) ? 1 : (BM / 32);
    constexpr int PT = 32;  // tokens per pass
    for (int pass = 0; pass < PASSES; ++pass) {
        if (BM == 32 || int(mh) == pass) {
            for (int i = 0; i < MI; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_store(c[i][j], Cs + ((BM == 32 ? mh * 16u : 0u) + i * 8u) * 68u + nh * 32u + j * 8u, 68);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < uint(PT) * 64u; idx += 128u) {
            const uint tl = idx >> 6, col = idx & 63u;
            const uint tk = uint(pass) * PT + tl;
            const uint row = row0 + col;
            if (tk < nq && row < rows) {
                device float* y = Y + ulong(qlist[tk]) * ldy + row;
                const float v = Cs[tl * 68u + col];
                *y = acc ? (*y + v) : v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <int BM>
kernel void nc_gemm(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                    device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                    device const uchar* e8p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr int AST = ((BM == 32) ? 128 : 64) + 8;
    threadgroup half As[BM * AST];
    threadgroup half Bs[((BM == 32) ? 128 : 64) * 72];
    threadgroup uint ql[BM];
    const uint m0 = tg.y * BM;
    const uint nq = min(uint(BM), p.M - m0);
    for (uint i = tid; i < uint(BM); i += 128u) ql[i] = m0 + i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nc_gemm_core<BM>(p.code, W, p.rows, p.K, tg.x * 64u, e8p, x, p.ldx, ql, nq, 1u, As, Bs, y, p.ldy, p.acc, tid, sg, lane);
}
template [[host_name("nc_gemm_32")]] kernel void nc_gemm<32>(device const uchar*, device const float*, device float*,
    constant GemvP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_gemm_64")]] kernel void nc_gemm<64>(device const uchar*, device const float*, device float*,
    constant GemvP&, device const uchar*, uint2, uint, uint, uint);

// ---- grouped expert GEMM (tokens bucketed by expert) ----
struct MoeTile {
    uint expert;
    uint start;
    uint count;
    uint pad;
};

kernel void nc_moe_clear(device atomic_uint* counts [[buffer(0)]], device atomic_uint* cursor [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
    atomic_store_explicit(&counts[i], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[i], 0u, memory_order_relaxed);
}

kernel void nc_moe_count(device const int* idx [[buffer(0)]], device atomic_uint* counts [[buffer(1)]],
                         constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) atomic_fetch_add_explicit(&counts[uint(idx[i])], 1u, memory_order_relaxed);
}

// single thread: offsets + tile list. meta[0] = number of tiles, offs[e] = start of expert e
kernel void nc_moe_scan(device const uint* counts [[buffer(0)]], device uint* offs [[buffer(1)]],
                        device MoeTile* tiles [[buffer(2)]], device uint* meta [[buffer(3)]],
                        constant uint& ts [[buffer(4)]], uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0u) return;
    uint off = 0u, nt = 0u;
    for (uint e = 0; e < 512u; ++e) {
        offs[e] = off;
        const uint c = counts[e];
        for (uint s = 0; s < c; s += ts) {
            MoeTile t;
            t.expert = e;
            t.start = off + s;
            t.count = min(ts, c - s);
            t.pad = 0u;
            tiles[nt++] = t;
        }
        off += c;
    }
    meta[0] = nt;
}

kernel void nc_moe_scatter(device const int* idx [[buffer(0)]], device const uint* offs [[buffer(1)]],
                           device atomic_uint* cursor [[buffer(2)]], device uint* order [[buffer(3)]],
                           constant uint& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const uint e = uint(idx[i]);
    const uint p = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
    order[offs[e] + p] = i;
}

template <int BM>
kernel void nc_expert_gemm(device const ExpertEntry* dir [[buffer(1)]],
                           device const MoeTile* tiles [[buffer(2)]], device const uint* meta [[buffer(3)]],
                           device const uint* order [[buffer(4)]], device const float* x_raw [[buffer(5)]],
                           device const float* x_rot [[buffer(6)]], device float* y [[buffer(7)]],
                           constant ExpertP& p [[buffer(8)]], device const uchar* e8p [[buffer(9)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= meta[0]) return;
    constexpr int AST = ((BM == 32) ? 128 : 64) + 8;
    threadgroup half As[BM * AST];
    threadgroup half Bs[((BM == 32) ? 128 : 64) * 72];
    threadgroup uint ql[BM];
    const MoeTile t = tiles[tg.y];
    for (uint i = tid; i < uint(BM); i += 128u) ql[i] = (i < t.count) ? order[t.start + i] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ExpertEntry e = dir[p.moe_slot * 512u + t.expert];
    const bool s1 = (p.stage == 1u);
    const bool rot = s1 ? ((e.flags & 1u) != 0u) : ((e.flags & 2u) != 0u);
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    nc_gemm_core<BM>(code, W, rows, K, tg.x * 64u, e8p, rot ? x_rot : x_raw, K, ql, t.count, s1 ? 10u : 1u, As, Bs, y, rows, 0u,
                     tid, sg, lane);
}
template [[host_name("nc_expert_gemm_32")]] kernel void nc_expert_gemm<32>(device const ExpertEntry*,
    device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device float*,
    constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_64")]] kernel void nc_expert_gemm<64>(device const ExpertEntry*,
    device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device float*,
    constant ExpertP&, device const uchar*, uint2, uint, uint, uint);

// ==============================================================================================
// Fused decode / small-batch path (T <= 16): fewer dispatches per block, same math.
// ==============================================================================================

// element map for a 3072-wide row: simdgroup sg (8), k (3): block b = sg + 8k, e = b*128 + lane*4 (+0..3)

// out[t,:] = rms( sum_s sigmoid(rl[s]) st[t,s,:] ) * nw ;  outh = fwht128(out) when want_h.  256 threads / token
kernel void nc_read_rms2(device const float* st [[buffer(0)]], device const float* rl [[buffer(1)]],
                         device const float* nw [[buffer(2)]], device float* out [[buffer(3)]],
                         device float* outh [[buffer(4)]], constant float& eps [[buffer(5)]],
                         constant uint& want_h [[buffer(6)]], uint t [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8];
    const float a0 = nc_sigmoid(rl[0]), a1 = nc_sigmoid(rl[1]), a2 = nc_sigmoid(rl[2]);
    device const float* s = st + ulong(t) * 9216;
    float4 v[3];
    float ss = 0.0f;
    for (uint k = 0; k < 3; ++k) {
        const uint e = (sg + 8u * k) * 128u + lane * 4u;
        v[k] = a0 * *(device const float4*)(s + e) + a1 * *(device const float4*)(s + 3072 + e) +
               a2 * *(device const float4*)(s + 6144 + e);
        ss += dot(v[k], v[k]);
    }
    ss = nc_tg_sum(ss, sm, tid, 256);
    const float r = 1.0f / sqrt(ss * (1.0f / 3072.0f) + eps);
    for (uint k = 0; k < 3; ++k) {
        const uint e = (sg + 8u * k) * 128u + lane * 4u;
        const float4 y = v[k] * r * *(device const float4*)(nw + e);
        *(device float4*)(out + ulong(t) * 3072 + e) = y;
        if (want_h) *(device float4*)(outh + ulong(t) * 3072 + e) = nc_fwht128_sg(y, lane);
    }
}

// outst[t,s,:] = g_s pre[t,s,:] + w_s upd[t,:]  followed by the next read: X = rms(sum a_s outst) * nw2, XH = fwht(X)
kernel void nc_write_read(device const float* pre [[buffer(0)]], device const float* upd [[buffer(1)]],
                          device const float* wl [[buffer(2)]], device const float* rt [[buffer(3)]],
                          device float* outst [[buffer(4)]], device const float* rl2 [[buffer(5)]],
                          device const float* nw2 [[buffer(6)]], device float* X [[buffer(7)]],
                          device float* XH [[buffer(8)]], constant float& eps [[buffer(9)]],
                          device const float* upd2 [[buffer(10)]], constant uint& has2 [[buffer(11)]],
                          device const float* rl3 [[buffer(12)]], device const float* nw3 [[buffer(13)]],
                          device float* XS3 [[buffer(14)]], constant uint& has3 [[buffer(15)]],
                          uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8];
    threadgroup float sm3[8];
    float w[3], g[3], a[3], a3[3] = {0.0f, 0.0f, 0.0f};
    for (int s = 0; s < 3; ++s) {
        w[s] = 2.0f * nc_sigmoid(wl[s]);
        g[s] = 1.0f - 0.1f * nc_sigmoid(-rt[s]);
        a[s] = nc_sigmoid(rl2[s]);
        if (has3) a3[s] = nc_sigmoid(rl3[s]);
    }
    float4 v[3], v3[3];
    float ss = 0.0f, ss3 = 0.0f;
    for (uint k = 0; k < 3; ++k) {
        const uint e = (sg + 8u * k) * 128u + lane * 4u;
        float4 u = *(device const float4*)(upd + ulong(t) * 3072 + e);
        if (has2) u += *(device const float4*)(upd2 + ulong(t) * 3072 + e);
        float4 acc = float4(0.0f), acc3 = float4(0.0f);
        for (int s = 0; s < 3; ++s) {
            const ulong o = ulong(t) * 9216 + s * 3072 + e;
            const float4 n = g[s] * *(device const float4*)(pre + o) + w[s] * u;
            *(device float4*)(outst + o) = n;
            acc += a[s] * n;
            acc3 += a3[s] * n;
        }
        v[k] = acc;
        v3[k] = acc3;
        ss += dot(acc, acc);
        ss3 += dot(acc3, acc3);
    }
    ss = nc_tg_sum(ss, sm, tid, 256);
    const float r = 1.0f / sqrt(ss * (1.0f / 3072.0f) + eps);
    float r3 = 0.0f;
    if (has3) {
        ss3 = nc_tg_sum(ss3, sm3, tid, 256);
        r3 = 1.0f / sqrt(ss3 * (1.0f / 3072.0f) + eps);
    }
    for (uint k = 0; k < 3; ++k) {
        const uint e = (sg + 8u * k) * 128u + lane * 4u;
        const float4 y = v[k] * r * *(device const float4*)(nw2 + e);
        *(device float4*)(X + ulong(t) * 3072 + e) = y;
        *(device float4*)(XH + ulong(t) * 3072 + e) = nc_fwht128_sg(y, lane);
        // the next MoE block's shortcut read of this state (read2 of the block input) computed here
        if (has3) *(device float4*)(XS3 + ulong(t) * 3072 + e) = v3[k] * r3 * *(device const float4*)(nw3 + e);
    }
}

// GDP step: conv + silu, q/k normalisation, beta/decay, delta-product scan and gated output norm for T tokens.
// One threadgroup (1024 threads) per head; head state lives in registers for the whole call.
kernel void nc_gdp_step(device const float* proj [[buffer(0)]], device const uchar* wconv [[buffer(1)]],
                        device float* cstate [[buffer(2)]], device float* rstate [[buffer(3)]],
                        device const float* alog [[buffer(4)]], device const float* dtb [[buffer(5)]],
                        device const float* onorm [[buffer(6)]], device float* U [[buffer(7)]],
                        constant uint& T [[buffer(8)]], device float* rhist [[buffer(9)]],
                        device float* chist [[buffer(10)]], constant uint& hflag [[buffer(11)]],
                        constant uint& li [[buffer(12)]], uint h [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 qk4[128];
    threadgroup float* qk = (threadgroup float*)qk4;
    threadgroup float vs[192];
    threadgroup float ob[64];
    threadgroup float sc[4];
    threadgroup float psum[2];
    uint chan = 0;
    if (tid < 128u) chan = h * 128u + tid;
    else if (tid < 512u) chan = 3072u + h * 384u + (tid - 128u);
    else chan = 12288u + h * 192u + (tid - 512u);
    const bool conv_thr = tid < 704u;
    float w0 = 0, w1 = 0, w2 = 0, w3 = 0, p0 = 0, p1 = 0, p2 = 0;
    if (conv_thr) {
        device const ushort* wq = (device const ushort*)wconv;
        w0 = as_type<float>(uint(wq[chan * 4 + 0]) << 16);
        w1 = as_type<float>(uint(wq[chan * 4 + 1]) << 16);
        w2 = as_type<float>(uint(wq[chan * 4 + 2]) << 16);
        w3 = as_type<float>(uint(wq[chan * 4 + 3]) << 16);
        p0 = cstate[chan * 3 + 0];
        p1 = cstate[chan * 3 + 1];
        p2 = cstate[chan * 3 + 2];
    }
    const uint row0 = sg * 2u;
    device float4* sa_p = (device float4*)(rstate + (ulong(h) * 64 + row0) * 128);
    device float4* sb_p = (device float4*)(rstate + (ulong(h) * 64 + row0 + 1) * 128);
    float4 s_a = sa_p[lane], s_b = sb_p[lane];
    for (uint t = 0; t < T; ++t) {
        device const float* pr = proj + ulong(t) * 18528;
        if (conv_thr) {
            const float x = pr[chan];
            const float co = nc_silu(p0 * w0 + p1 * w1 + p2 * w2 + x * w3);
            p0 = p1; p1 = p2; p2 = x;
            if (tid < 512u) qk[tid] = co; else vs[tid - 512u] = co;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 4u) {
            threadgroup float4* xp = (threadgroup float4*)(qk + sg * 128u + lane * 4u);
            const float4 x = *xp;
            const float ssq = simd_sum(dot(x, x));
            float r = 1.0f / sqrt(ssq + 1e-6f);
            if (sg == 0u) r *= 0.08838834764831845f;
            *xp = x * r;
        } else if (sg == 4u) {
            if (lane < 3u) sc[lane] = nc_sigmoid(pr[18456 + h * 3 + lane]);
            if (lane == 3u) {
                const float a = pr[18432 + h] + dtb[h];
                const float sp = (a > 20.0f) ? a : log(1.0f + exp(a));
                sc[3] = exp(-exp(alog[h]) * sp);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float dec = sc[3];
        s_a *= dec;
        s_b *= dec;
        for (uint p = 0; p < 3; ++p) {
            const float4 kv = *(threadgroup float4*)(qk + 128u + p * 128u + lane * 4u);
            const float b = sc[p];
            const float pa = simd_sum(dot(s_a, kv));
            const float pb = simd_sum(dot(s_b, kv));
            s_a += ((vs[p * 64u + row0] - pa) * b) * kv;
            s_b += ((vs[p * 64u + row0 + 1u] - pb) * b) * kv;
        }
        const float4 qv = *(threadgroup float4*)(qk + lane * 4u);
        const float oa = simd_sum(dot(s_a, qv));
        const float obv = simd_sum(dot(s_b, qv));
        if (lane == 0u) {
            ob[row0] = oa;
            ob[row0 + 1u] = obv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vpost = 0.0f;
        if (tid < 64u) {
            const float z = pr[16896 + h * 64 + tid];
            vpost = ob[tid] * nc_silu(z);
            const float ssq = simd_sum(vpost * vpost);
            if (lane == 0u) psum[sg] = ssq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            const float r = 1.0f / sqrt((psum[0] + psum[1]) * (1.0f / 64.0f) + 1e-5f);
            U[ulong(t) * 1536 + h * 64 + tid] = vpost * r * onorm[h * 64 + tid];
        }
        if (hflag) {  // state after token t (speculative verification rolls back to one of these)
            device float4* ha = (device float4*)(rhist + ((ulong(t) * 32 + li) * 24 * 64 + ulong(h) * 64 + row0) * 128);
            ha[lane] = s_a;
            ha[32 + lane] = s_b;
            if (conv_thr) {
                device float* hc = chist + (ulong(t) * 32 + li) * 16896 * 3 + chan * 3;
                hc[0] = p0; hc[1] = p1; hc[2] = p2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sa_p[lane] = s_a;
    sb_p[lane] = s_b;
    if (conv_thr) {
        cstate[chan * 3 + 0] = p0;
        cstate[chan * 3 + 1] = p1;
        cstate[chan * 3 + 2] = p2;
    }
}

// ---- split-key decode attention (16 heads x nsplit key ranges), merge writes ATT and its rotated copy ----
kernel void nc_dsa_attn_part(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]],
                             device const half* vc [[buffer(2)]], device const int* sel [[buffer(3)]],
                             device float* part_acc [[buffer(4)]], device float* part_ml [[buffer(5)]],
                             constant uint& pos0 [[buffer(6)]], constant uint& nsplit [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x, sp = tg.y, h = sg;
    const uint n = pos0 + t + 1u;
    const bool use_sel = n > 2048u;
    const uint cnt = use_sel ? 2048u : n;
    const uint lo = (sp * cnt) / nsplit, hi = ((sp + 1u) * cnt) / nsplit;
    const float4 qa = *(device const float4*)(q + ulong(t) * 4096 + h * 256 + lane * 4);
    const float4 qb = *(device const float4*)(q + ulong(t) * 4096 + h * 256 + 128 + lane * 4);
    float m = -INFINITY, l = 0.0f;
    float4 acc_a = float4(0.0f), acc_b = float4(0.0f);
    for (uint i = lo; i < hi; ++i) {
        const uint kj = use_sel ? uint(sel[ulong(t) * 2048 + i]) : i;
        const float4 ka = float4(*(device const half4*)(kc + ulong(kj) * 256 + lane * 4));
        const float4 kb = float4(*(device const half4*)(kc + ulong(kj) * 256 + 128 + lane * 4));
        const float d = simd_sum(dot(qa, ka) + dot(qb, kb)) * 0.0625f;
        const float mn = max(m, d);
        const float corr = exp(m - mn);
        const float p = exp(d - mn);
        l = l * corr + p;
        const float4 va = float4(*(device const half4*)(vc + ulong(kj) * 256 + lane * 4));
        const float4 vb = float4(*(device const half4*)(vc + ulong(kj) * 256 + 128 + lane * 4));
        acc_a = acc_a * corr + p * va;
        acc_b = acc_b * corr + p * vb;
        m = mn;
    }
    const ulong base = (ulong(t) * nsplit + sp) * 16 + h;
    *(device float4*)(part_acc + base * 256 + lane * 4) = acc_a;
    *(device float4*)(part_acc + base * 256 + 128 + lane * 4) = acc_b;
    if (lane == 0u) {
        part_ml[base * 2] = m;
        part_ml[base * 2 + 1] = l;
    }
}

kernel void nc_dsa_attn_merge(device const float* part_acc [[buffer(0)]], device const float* part_ml [[buffer(1)]],
                              device float* att [[buffer(2)]], device float* atth [[buffer(3)]],
                              constant uint& nsplit [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = sg;
    float M = -INFINITY;
    for (uint s = 0; s < nsplit; ++s) M = max(M, part_ml[((ulong(t) * nsplit + s) * 16 + h) * 2]);
    float L = 0.0f;
    float4 a = float4(0.0f), b = float4(0.0f);
    for (uint s = 0; s < nsplit; ++s) {
        const ulong base = (ulong(t) * nsplit + s) * 16 + h;
        const float ms = part_ml[base * 2];
        const float w = (ms == -INFINITY) ? 0.0f : exp(ms - M);
        L += part_ml[base * 2 + 1] * w;
        a += w * *(device const float4*)(part_acc + base * 256 + lane * 4);
        b += w * *(device const float4*)(part_acc + base * 256 + 128 + lane * 4);
    }
    const float inv = 1.0f / L;
    a *= inv;
    b *= inv;
    const ulong o = ulong(t) * 4096 + h * 256;
    *(device float4*)(att + o + lane * 4) = a;
    *(device float4*)(att + o + 128 + lane * 4) = b;
    *(device float4*)(atth + o + lane * 4) = nc_fwht128_sg(a, lane);
    *(device float4*)(atth + o + 128 + lane * 4) = nc_fwht128_sg(b, lane);
}

// ---- several GEMVs over the trunk section in one dispatch (distinct matrices, shared tile grid) ----
struct MJob {
    uint w_lo, w_hi, rows, K, code, xsel, y_off, ldy, tile0, pad0, pad1, pad2;
};
struct MultiP {
    uint njobs, M, ldx0, ldx1;
    MJob jobs[4];
};

template <int NT>
kernel void nc_multi_gemv(device const uchar* W [[buffer(0)]], device const float* x0 [[buffer(1)]],
                          device const float* x1 [[buffer(2)]], device float* y [[buffer(3)]],
                          constant MultiP& p [[buffer(4)]], device const uchar* e8p [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint j = 0;
    for (uint i = 1; i < p.njobs; ++i)
        if (tg.x >= p.jobs[i].tile0) j = i;
    const MJob jb = p.jobs[j];
    const uint row = (tg.x - jb.tile0) * 4u + sg;
    if (row >= jb.rows) return;
    device const float* x = jb.xsel ? x1 : x0;
    const uint ldx = jb.xsel ? p.ldx1 : p.ldx0;
    device const uchar* base = W + (ulong(jb.w_hi) << 32 | ulong(jb.w_lo));
    const ulong rb = nc_row_bytes(jb.code, jb.K);
    const uint t0 = tg.y * NT;
    float acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    nc_row_dot_n<NT>(jb.code, base, row, jb.rows, jb.K, e8p, lane, int(p.M), x, ldx, t0, acc);
    for (int t = 0; t < NT; ++t) acc[t] = simd_sum(acc[t]);
    if (lane == 0u)
        for (int t = 0; t < NT; ++t)
            if (t0 + uint(t) < p.M) y[ulong(t0 + t) * jb.ldy + jb.y_off + row] = acc[t];
}
template [[host_name("nc_multi_gemv_1")]] kernel void nc_multi_gemv<1>(device const uchar*, device const float*, device const float*,
    device float*, constant MultiP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv_2")]] kernel void nc_multi_gemv<2>(device const uchar*, device const float*, device const float*,
    device float*, constant MultiP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv_3")]] kernel void nc_multi_gemv<3>(device const uchar*, device const float*, device const float*,
    device float*, constant MultiP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv_4")]] kernel void nc_multi_gemv<4>(device const uchar*, device const float*, device const float*,
    device float*, constant MultiP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv_8")]] kernel void nc_multi_gemv<8>(device const uchar*, device const float*, device const float*,
    device float*, constant MultiP&, device const uchar*, uint2, uint, uint);

// ---- GEMV with relu2 + FWHT-128 epilogue (dense w1, shared w1): 128 rows per threadgroup (1024 threads) ----
template <int NT>
kernel void nc_gemv_act_rot(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                            device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                            device const uchar* e8p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 hs4[NT][32];
    threadgroup float* hsf = (threadgroup float*)hs4;
    const uint t0 = tg.y * NT;
    const ulong rb = nc_row_bytes(p.code, p.K);
    const uint nsb = p.K >> 8;
    float acc[4][NT];
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    NC_FOR_CODE(p.code, for (uint sb = 0; sb < nsb; ++sb) {
        float w[4][8];
        float sc[4];
        for (uint r = 0; r < 4u; ++r) {
            const uint row = tg.x * 128u + sg * 4u + r;
            device const uchar* rp = W + ulong(row) * rb;
            device const uchar* sp = W + ulong(p.rows) * rb + ulong(row) * (p.K >> 5);
            sc[r] = nc_dec8t<NCC>(rp, sp, sb, lane, e8p, w[r]);
        }
        for (int t = 0; t < NT; ++t) {
            if (t0 + uint(t) >= p.M) break;
            device const float4* xp = (device const float4*)(x + ulong(t0 + t) * p.ldx + sb * 256u + lane * 8u);
            const float4 a = xp[0], b = xp[1];
            for (int r = 0; r < 4; ++r)
                acc[r][t] += sc[r] * (w[r][0] * a.x + w[r][1] * a.y + w[r][2] * a.z + w[r][3] * a.w + w[r][4] * b.x + w[r][5] * b.y +
                                      w[r][6] * b.z + w[r][7] * b.w);
        }
    })
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < NT; ++t) {
            const float s = simd_sum(acc[r][t]);
            if (lane == 0u) hsf[t * 128u + sg * 4u + uint(r)] = s;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < uint(NT) && t0 + sg < p.M) {
        float4 v = hs4[sg][lane];
        v = float4(nc_relu2(v.x), nc_relu2(v.y), nc_relu2(v.z), nc_relu2(v.w));
        *(device float4*)(y + ulong(t0 + sg) * p.ldy + tg.x * 128u + lane * 4u) = nc_fwht128_sg(v, lane);
    }
}
template [[host_name("nc_gemv_act_rot_1")]] kernel void nc_gemv_act_rot<1>(device const uchar*, device const float*, device float*,
    constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_act_rot_2")]] kernel void nc_gemv_act_rot<2>(device const uchar*, device const float*, device float*,
    constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_act_rot_3")]] kernel void nc_gemv_act_rot<3>(device const uchar*, device const float*, device float*,
    constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_act_rot_4")]] kernel void nc_gemv_act_rot<4>(device const uchar*, device const float*, device float*,
    constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_act_rot_8")]] kernel void nc_gemv_act_rot<8>(device const uchar*, device const float*, device float*,
    constant GemvP&, device const uchar*, uint2, uint, uint);

// ---- MoE: router + rotation of the latent input (one threadgroup of 512 threads per token) ----
kernel void nc_route2(device const float* rl [[buffer(0)]], device const float* bias [[buffer(1)]],
                      device int* idx [[buffer(2)]], device float* wout [[buffer(3)]],
                      constant float& rscale [[buffer(4)]], device const float* zin [[buffer(5)]],
                      device float* zinh [[buffer(6)]], constant uint& fixexp [[buffer(7)]], uint t [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    // threadgroup of 192 threads: simdgroup 0 selects the top-10 experts alone (16 experts per lane, no barriers in the
    // rounds); simdgroups 0..5 rotate the 6 blocks of the latent input
    threadgroup int chosen[10];
    threadgroup float chosen_w[10];
    if (sg == 0u) {
        float sv[16], sel[16];
        for (uint i = 0; i < 16u; ++i) {
            const uint e = lane * 16u + i;
            sv[i] = nc_sigmoid(rl[ulong(t) * 512 + e]);
            sel[i] = sv[i] + bias[e];
        }
        uint taken = 0u;
        for (int r = 0; r < 10; ++r) {
            float lm = -INFINITY, lsv = 0.0f;
            int li = -1;
            for (uint i = 0; i < 16u; ++i)
                if (((taken >> i) & 1u) == 0u && sel[i] > lm) {
                    lm = sel[i];
                    lsv = sv[i];
                    li = int(i);
                }
            const float gm = simd_max(lm);
            const uint cand = (lm == gm && li >= 0) ? (lane * 16u + uint(li)) : 100000u;
            const uint gi = simd_min(cand);
            if ((gi >> 4) == lane) {
                const uint il = gi & 15u;
                taken |= 1u << il;
                chosen[r] = int(gi);
                chosen_w[r] = lsv;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sum = 0.0f;
        for (int r = 0; r < 10; ++r) sum += chosen_w[r];
        sum = max(sum, 1e-20f);
        for (int r = 0; r < 10; ++r) {
            idx[t * 10 + r] = (fixexp == 1u) ? int(r) : (fixexp == 2u) ? 0 : chosen[r];  // debug: NC_FIXEXP reads experts 0..9 (locality probe)
            wout[t * 10 + r] = chosen_w[r] / sum * rscale;
        }
    }
    const ulong o = ulong(t) * 768 + sg * 128u + lane * 4u;
    *(device float4*)(zinh + o) = nc_fwht128_sg(*(device const float4*)(zin + o), lane);
}

// ---- routed expert stage 1 fused with relu2 + FWHT: 128 rows per threadgroup (1024 threads), one (token, slot) item ----
kernel void nc_expert_s1(device const ExpertEntry* dir [[buffer(1)]],
                         device const int* idx [[buffer(2)]], device const float* z_raw [[buffer(3)]],
                         device const float* z_rot [[buffer(4)]], device float* a_out [[buffer(5)]],
                         device float* ah_out [[buffer(6)]], constant ExpertP& p [[buffer(7)]],
                         device const uchar* e8p [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 hs4[32];
    threadgroup float* hs = (threadgroup float*)hs4;
    const uint q = tg.y;
    const ExpertEntry e = dir[p.moe_slot * 512u + uint(idx[q])];
    const bool rot = ((e.flags & 1u) != 0u);
    const uint code = e.w1_code;
    device const uchar* W = e.w1_ptr;
    device const float* xs = (rot ? z_rot : z_raw) + ulong(q / 10u) * 768;
    const ulong rb = nc_row_bytes(code, 768);
    float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint sb = 0; sb < 3u; ++sb) {
        const float4 xa = *(device const float4*)(xs + sb * 256u + lane * 8u);
        const float4 xb = *(device const float4*)(xs + sb * 256u + lane * 8u + 4u);
        float w4[4][8];
        float sc4[4];
        for (uint r = 0; r < 4u; ++r) {
            const uint row = tg.x * 128u + sg * 4u + r;
            device const uchar* rp = W + ulong(row) * rb;
            device const uchar* sp = W + 4096ul * rb + ulong(row) * (768u >> 5);
            sc4[r] = nc_dec8e(code, rp, sp, sb, lane, e8p, w4[r]);
        }
        for (uint r = 0; r < 4u; ++r)
            acc4[r] += sc4[r] * (w4[r][0] * xa.x + w4[r][1] * xa.y + w4[r][2] * xa.z + w4[r][3] * xa.w + w4[r][4] * xb.x + w4[r][5] * xb.y +
                                 w4[r][6] * xb.z + w4[r][7] * xb.w);
    }
    for (uint r = 0; r < 4u; ++r) {
        const float s = simd_sum(acc4[r]);
        if (lane == 0u) hs[sg * 4u + r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v = hs4[lane];
        v = float4(nc_relu2(v.x), nc_relu2(v.y), nc_relu2(v.z), nc_relu2(v.w));
        const ulong o = ulong(q) * 4096 + tg.x * 128u + lane * 4u;
        *(device float4*)(a_out + o) = v;
        *(device float4*)(ah_out + o) = nc_fwht128_sg(v, lane);
    }
}

// combine the 10 routed outputs, parameter-free rms over 768, then the up projection (BF16 [3072, 768]).
// grid (3072/8, T), 128 threads (2 rows per simdgroup, vectorized BF16)
kernel void nc_up_combine(device const float* yq [[buffer(0)]], device const float* wgt [[buffer(1)]],
                          device const uchar* upw [[buffer(2)]], device float* upd [[buffer(3)]],
                          constant float& eps [[buffer(4)]], device const uchar* e8p [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float z[768];
    threadgroup float ps[4];
    const uint t = tg.y;
    float loc[6];
    float ss = 0.0f;
    for (uint i = 0; i < 6u; ++i) {
        const uint e = tid + i * 128u;
        float s = 0.0f;
        for (int j = 0; j < 10; ++j) s += wgt[t * 10 + j] * yq[(ulong(t) * 10 + j) * 768 + e];
        loc[i] = s;
        ss += s * s;
    }
    const float tot = nc_tg_sum(ss, ps, tid, 128);
    const float r = 1.0f / sqrt(tot * (1.0f / 768.0f) + eps);
    for (uint i = 0; i < 6u; ++i) z[tid + i * 128u] = loc[i] * r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = (tg.x * 4u + sg) * 2u;
    device const ushort4* rp0 = (device const ushort4*)(upw + ulong(row0) * 1536ul);
    device const ushort4* rp1 = (device const ushort4*)(upw + ulong(row0 + 1u) * 1536ul);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint sb = 0; sb < 3u; ++sb) {
        const uint k0 = sb * 256u + lane * 8u;
        const float4 za = *(threadgroup const float4*)(z + k0);
        const float4 zb = *(threadgroup const float4*)(z + k0 + 4u);
        const ushort4 u0a = rp0[k0 >> 2], u0b = rp0[(k0 >> 2) + 1u];
        const ushort4 u1a = rp1[k0 >> 2], u1b = rp1[(k0 >> 2) + 1u];
        const float4 w0a = float4(as_type<float>(uint(u0a.x) << 16), as_type<float>(uint(u0a.y) << 16),
                                  as_type<float>(uint(u0a.z) << 16), as_type<float>(uint(u0a.w) << 16));
        const float4 w0b = float4(as_type<float>(uint(u0b.x) << 16), as_type<float>(uint(u0b.y) << 16),
                                  as_type<float>(uint(u0b.z) << 16), as_type<float>(uint(u0b.w) << 16));
        const float4 w1a = float4(as_type<float>(uint(u1a.x) << 16), as_type<float>(uint(u1a.y) << 16),
                                  as_type<float>(uint(u1a.z) << 16), as_type<float>(uint(u1a.w) << 16));
        const float4 w1b = float4(as_type<float>(uint(u1b.x) << 16), as_type<float>(uint(u1b.y) << 16),
                                  as_type<float>(uint(u1b.z) << 16), as_type<float>(uint(u1b.w) << 16));
        acc0 += dot(w0a, za) + dot(w0b, zb);
        acc1 += dot(w1a, za) + dot(w1b, zb);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        upd[ulong(t) * 3072 + row0] = acc0;
        upd[ulong(t) * 3072 + row0 + 1u] = acc1;
    }
}

// ==============================================================================================
// DMTP-5 / MTP drafter kernels
// ==============================================================================================

// pair[t, :] = [ rms(e[t]) * norm_e , rms(h[t]) * norm_h ]  (6144 wide) and its rotated copy; e = stream 0 of the embedded
// token rows (st), h = main final hidden rows. 256 threads per row, one simdgroup per 128-block.
kernel void nc_mtp_pair(device const float* st [[buffer(0)]], device const float* h [[buffer(1)]],
                        device const float* nwe [[buffer(2)]], device const float* nwh [[buffer(3)]],
                        device float* pair [[buffer(4)]], device float* pairh [[buffer(5)]],
                        constant float& eps [[buffer(6)]], uint t [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8];
    for (uint half_i = 0; half_i < 2; ++half_i) {
        device const float* src = (half_i == 0) ? (st + ulong(t) * 9216) : (h + ulong(t) * 3072);
        device const float* nw = (half_i == 0) ? nwe : nwh;
        float4 v[3];
        float ss = 0.0f;
        for (uint k = 0; k < 3; ++k) {
            const uint e = (sg + 8u * k) * 128u + lane * 4u;
            v[k] = *(device const float4*)(src + e);
            ss += dot(v[k], v[k]);
        }
        ss = nc_tg_sum(ss, sm, tid, 256);
        const float r = 1.0f / sqrt(ss * (1.0f / 3072.0f) + eps);
        for (uint k = 0; k < 3; ++k) {
            const uint e = (sg + 8u * k) * 128u + lane * 4u;
            const float4 y = v[k] * r * *(device const float4*)(nw + e);
            const ulong o = ulong(t) * 6144 + half_i * 3072u + e;
            *(device float4*)(pair + o) = y;
            *(device float4*)(pairh + o) = nc_fwht128_sg(y, lane);
        }
    }
}

kernel void nc_add2(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* o [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    o[i] = a[i] + b[i];
}

// out[t, :] = rms(in[t, :]) * w  and its rotated copy (D = 3072): used for the MTP pre-norms
kernel void nc_rms_rot(device const float* in [[buffer(0)]], device const float* nw [[buffer(1)]],
                       device float* out [[buffer(2)]], device float* outh [[buffer(3)]], constant float& eps [[buffer(4)]],
                       uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8];
    float4 v[3];
    float ss = 0.0f;
    for (uint k = 0; k < 3; ++k) {
        const uint e = (sg + 8u * k) * 128u + lane * 4u;
        v[k] = *(device const float4*)(in + ulong(t) * 3072 + e);
        ss += dot(v[k], v[k]);
    }
    ss = nc_tg_sum(ss, sm, tid, 256);
    const float r = 1.0f / sqrt(ss * (1.0f / 3072.0f) + eps);
    for (uint k = 0; k < 3; ++k) {
        const uint e = (sg + 8u * k) * 128u + lane * 4u;
        const float4 y = v[k] * r * *(device const float4*)(nw + e);
        *(device float4*)(out + ulong(t) * 3072 + e) = y;
        *(device float4*)(outh + ulong(t) * 3072 + e) = nc_fwht128_sg(y, lane);
    }
}

// token id of the winner of the 32K draft head: ids_out[slot] = table[idx]; idx comes from argmax2
kernel void nc_map_token(device const int* idx [[buffer(0)]], device const int* table [[buffer(1)]],
                         device int* ids_out [[buffer(2)]], constant uint& slot [[buffer(3)]]) {
    ids_out[slot] = table[idx[0]];
}

kernel void nc_tok_to_ids(device const int* tok [[buffer(0)]], device int* ids [[buffer(1)]]) { ids[0] = tok[0]; }

kernel void nc_copy_rows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                         constant uint& n4 [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n4) ((device float4*)dst)[i] = ((device const float4*)src)[i];
}

// roll the GDP states back to the history slot `m` (0-based token index inside the verified batch)
kernel void nc_restore_state(device const float* rhist [[buffer(0)]], device float* rall [[buffer(1)]],
                             device const float* chist [[buffer(2)]], device float* call_ [[buffer(3)]],
                             device const uint* mbuf [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    // rall/call_: [32 layers][...]; hist: [8 slots][32 layers][...]
    const uint m = mbuf[0];
    if (m == 0xFFFFFFFFu) return;  // nothing to restore
    constexpr uint RN4 = (24u * 64u * 128u) / 4u;   // float4 per layer (recurrent)
    constexpr uint CN4 = (16896u * 3u) / 4u;        // float4 per layer (conv): 50688 / 4 = 12672
    constexpr uint RT = 32u * RN4;
    constexpr uint CT = 32u * CN4;
    if (i < RT) {
        ((device float4*)rall)[i] = ((device const float4*)rhist)[ulong(m) * RT + i];
    } else if (i < RT + CT) {
        const uint j = i - RT;
        ((device float4*)call_)[j] = ((device const float4*)chist)[ulong(m) * CT + j];
    }
}

// ==============================================================================================
// prefill GEMM helpers for the MPS fp16 path: dequantize a weight matrix to half, convert activations to half
// ==============================================================================================
kernel void nc_dequant_h(device const uchar* W [[buffer(0)]], device half* out [[buffer(1)]], constant GemvP& p [[buffer(2)]],
                         device const uchar* e8p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint chunks = p.K >> 3;
    const uint row = gid / chunks;
    if (row >= p.rows) return;
    const uint c = gid - row * chunks;
    const ulong rb = nc_row_bytes(p.code, p.K);
    device const uchar* rp = W + ulong(row) * rb;
    device const uchar* sp = W + ulong(p.rows) * rb + ulong(row) * (p.K >> 5);
    float w[8];
    { const float sc = nc_dec8e(p.code, rp, sp, c >> 5, c & 31u, e8p, w); for (int j = 0; j < 8; ++j) w[j] *= sc; }
    half4 a = half4(half(w[0]), half(w[1]), half(w[2]), half(w[3]));
    half4 b = half4(half(w[4]), half(w[5]), half(w[6]), half(w[7]));
    device half4* o = (device half4*)(out + ulong(row) * p.K + c * 8u);
    o[0] = a;
    o[1] = b;
}

// float [M, K] (leading dim ldx) -> half [M, K]
kernel void nc_f2h(device const float* x [[buffer(0)]], device half* out [[buffer(1)]], constant GemvP& p [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
    const uint q4 = p.K >> 2;
    const uint m = gid / q4;
    if (m >= p.M) return;
    const uint c = gid - m * q4;
    const float4 v = *(device const float4*)(x + ulong(m) * p.ldx + c * 4u);
    *(device half4*)(out + ulong(m) * p.K + c * 4u) = half4(half(v.x), half(v.y), half(v.z), half(v.w));
}

// ==============================================================================================
// Tensor-op (matmul2d, neural accelerator) version of the tiled GEMM core: same gather / decode / scatter structure,
// the K loop runs on threadgroup tensors. BM tokens x 64 rows, K step 64, 4 simdgroups.
// ==============================================================================================
inline float4 nc_ld4(device const float* p) { return *(device const float4*)p; }
inline float4 nc_ld4(device const half* p) { return float4(*(device const half4*)p); }
template <int BM, typename AT>
inline void nc_gemm_core_mpp(uint code, device const uchar* W, uint rows, uint K, uint row0, device const uchar* e8p,
                             device const AT* A, uint lda, threadgroup const uint* qlist, uint nq, uint a_div,
                             threadgroup half* smem, device float* Y, uint ldy, uint acc, uint tid, uint sg, uint lane) {
    constexpr int BK = NC_BKM;
    constexpr int AST = BK + 8;
    threadgroup half* As = smem;
    threadgroup half* Bs = smem + BM * AST;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(BM, NC_RB, BK, false, true, false,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NC_NTH / 32>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(As, dextents<int32_t, 2>(BK, BM), array<int32_t, 2>{1, AST});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(Bs, dextents<int32_t, 2>(BK, NC_RB), array<int32_t, 2>{1, AST});
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    const ulong rb = nc_row_bytes(code, K);
    // the codec switch sits outside the K loop (NC_FOR_CODE) and the group scale is a multiply (no per-chunk division): the weight decode
    // into the half tile was the ALU-bound part of this kernel
    NC_FOR_CODE(code, for (uint kb = 0; kb < K; kb += BK) {
        for (uint i = 0; i < uint((NC_RB * BK / 8) / NC_NTH); ++i) {  // B: NC_RB rows x BK weights in chunks of 8
            const uint ci = tid + i * uint(NC_NTH);
            const uint r = ci / uint(BK / 8), cc = ci % uint(BK / 8);
            float w[8];
            float eff = 0.0f;
            const uint row = row0 + r;
            if (row < rows) {
                device const uchar* rp = W + ulong(row) * rb;
                device const uchar* sp = W + ulong(rows) * rb + ulong(row) * (K >> 5);
#if defined(NC_PX1)
                eff = 1.0f; for (int j = 0; j < 8; ++j) w[j] = float(row + j);  // probe: no weight decode
#else
                eff = nc_dec8t<NCC>(rp, sp, kb >> 8, ((kb & 255u) >> 3) + cc, e8p, w);
#endif
            } else {
                for (int j = 0; j < 8; ++j) w[j] = 0.0f;
            }
            threadgroup half4* d4 = (threadgroup half4*)(Bs + r * AST + cc * 8u);
            d4[0] = half4(half(w[0] * eff), half(w[1] * eff), half(w[2] * eff), half(w[3] * eff));
            d4[1] = half4(half(w[4] * eff), half(w[5] * eff), half(w[6] * eff), half(w[7] * eff));
        }
        for (uint i = 0; i < uint((BM * BK / 4) / NC_NTH); ++i) {  // A: BM tokens x BK
            const uint ai = tid + i * uint(NC_NTH);
            const uint tk = ai / uint(BK / 4), c4 = ai % uint(BK / 4);
            float4 v = float4(0.0f);
            if (tk < nq) v = nc_ld4(A + ulong(qlist[tk] / a_div) * lda + kb + c4 * 4u);
            *(threadgroup half4*)(As + tk * AST + c4 * 4u) = half4(half(v.x), half(v.y), half(v.z), half(v.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if !defined(NC_PX2)
        op.run(tA, tB, cT);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    })
    // scatter the accumulator straight from the cooperative tensor (no staging tile)
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            const auto ix = cT.get_multidimensional_index(i);
            const uint col = uint(ix[0]), tk = uint(ix[1]);
            const uint row = row0 + col;
            if (tk < nq && row < rows) {
                device float* y = Y + ulong(qlist[tk]) * ldy + row;
                *y = acc ? (*y + cT[i]) : cT[i];
            }
        }
    }
}

template <int BM, typename AT>
kernel void nc_expert_gemm_mpp(device const ExpertEntry* dir [[buffer(1)]],
                               device const MoeTile* tiles [[buffer(2)]], device const uint* meta [[buffer(3)]],
                               device const uint* order [[buffer(4)]], device const AT* x_raw [[buffer(5)]],
                               device const AT* x_rot [[buffer(6)]], device float* y [[buffer(7)]],
                               constant ExpertP& p [[buffer(8)]], device const uchar* e8p [[buffer(9)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= meta[0]) return;
    constexpr int AST = NC_BKM + 8;
    threadgroup half smem[(BM + NC_RB) * AST];
    threadgroup uint ql[BM];
    const MoeTile t = tiles[tg.y];
    for (uint i = tid; i < uint(BM); i += uint(NC_NTH)) ql[i] = (i < t.count) ? order[t.start + i] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ExpertEntry e = dir[p.moe_slot * 512u + t.expert];
    const bool s1 = (p.stage == 1u);
    const bool rot = s1 ? ((e.flags & 1u) != 0u) : ((e.flags & 2u) != 0u);
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    nc_gemm_core_mpp<BM, AT>(code, W, rows, K, tg.x * uint(NC_RB), e8p, rot ? x_rot : x_raw, K, ql, t.count, s1 ? 10u : 1u, smem, y, rows, 0u,
                         tid, sg, lane);
}
template [[host_name("nc_expert_gemm_mpp_32")]] kernel void nc_expert_gemm_mpp<32, float>(device const ExpertEntry*,
    device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device float*,
    constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_128")]] kernel void nc_expert_gemm_mpp<128, float>(device const ExpertEntry*,
    device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device float*,
    constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_32h")]] kernel void nc_expert_gemm_mpp<32, half>(device const ExpertEntry*,
    device const MoeTile*, device const uint*, device const uint*, device const half*, device const half*, device float*,
    constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_16")]] kernel void nc_expert_gemm_mpp<16, float>(device const ExpertEntry*,
    device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device float*,
    constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_64")]] kernel void nc_expert_gemm_mpp<64, float>(device const ExpertEntry*,
    device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device float*,
    constant ExpertP&, device const uchar*, uint2, uint, uint, uint);

template <int BM>
kernel void nc_dense_gemm_mpp(device const uchar* W [[buffer(0)]], device const float* A [[buffer(1)]],
                              device float* Y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                              device const uchar* e8p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr int BK = NC_BKM;
    constexpr int AST = BK + 8;
    threadgroup half smem[(BM + NC_RB) * AST];
    threadgroup half* As = smem;
    threadgroup half* Bs = smem + BM * AST;
    const uint m0 = tg.y * uint(BM);
    const uint row0 = tg.x * uint(NC_RB);
    const uint nq = min(uint(BM), p.M - m0);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(BM, NC_RB, BK, false, true, false,
                                                               mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NC_NTH / 32>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(As, dextents<int32_t, 2>(BK, BM), array<int32_t, 2>{1, AST});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(Bs, dextents<int32_t, 2>(BK, NC_RB), array<int32_t, 2>{1, AST});
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    const ulong rb = nc_row_bytes(p.code, p.K);
    NC_FOR_CODE(p.code, for (uint kb = 0; kb < p.K; kb += BK) {
        for (uint i = 0; i < uint((NC_RB * BK / 8) / NC_NTH); ++i) {
            const uint ci = tid + i * uint(NC_NTH);
            const uint r = ci / uint(BK / 8), cc = ci % uint(BK / 8);
            float w[8];
            float eff = 0.0f;
            const uint row = row0 + r;
            if (row < p.rows) {
                device const uchar* rp = W + ulong(row) * rb;
                device const uchar* sp = W + ulong(p.rows) * rb + ulong(row) * (p.K >> 5);
                eff = nc_dec8t<NCC>(rp, sp, kb >> 8, ((kb & 255u) >> 3) + cc, e8p, w);
            } else {
                for (int j = 0; j < 8; ++j) w[j] = 0.0f;
            }
            threadgroup half4* d4 = (threadgroup half4*)(Bs + r * AST + cc * 8u);
            d4[0] = half4(half(w[0] * eff), half(w[1] * eff), half(w[2] * eff), half(w[3] * eff));
            d4[1] = half4(half(w[4] * eff), half(w[5] * eff), half(w[6] * eff), half(w[7] * eff));
        }
        for (uint i = 0; i < uint((BM * BK / 4) / NC_NTH); ++i) {
            const uint ai = tid + i * uint(NC_NTH);
            const uint tk = ai / uint(BK / 4), c4 = ai % uint(BK / 4);
            float4 v = float4(0.0f);
            if (tk < nq) v = *(device const float4*)(A + ulong(m0 + tk) * p.ldx + kb + c4 * 4u);
            *(threadgroup half4*)(As + tk * AST + c4 * 4u) = half4(half(v.x), half(v.y), half(v.z), half(v.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    })
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            const auto ix = cT.get_multidimensional_index(i);
            const uint col = uint(ix[0]), tk = uint(ix[1]);
            const uint row = row0 + col;
            if (tk < nq && row < p.rows) {
                device float* y = Y + ulong(m0 + tk) * p.ldy + row;
                *y = p.acc ? (*y + cT[i]) : cT[i];
            }
        }
    }
}
template [[host_name("nc_dense_gemm_mpp_64")]] kernel void nc_dense_gemm_mpp<64>(device const uchar*, device const float*,
    device float*, constant GemvP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_dense_gemm_mpp_32")]] kernel void nc_dense_gemm_mpp<32>(device const uchar*, device const float*,
    device float*, constant GemvP&, device const uchar*, uint2, uint, uint, uint);

// out = g_s * pre + w_s * upd, float4, constants precomputed on the host: c = {w0, w1, w2, g0, g1, g2}
kernel void nc_wide_write4(device const float4* pre [[buffer(0)]], device const float4* upd [[buffer(1)]],
                           device float4* out [[buffer(2)]], constant float* c [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint e4 = gid % 768u;
    const uint s = (gid / 768u) % 3u;
    const uint t = gid / 2304u;
    out[gid] = c[3 + s] * pre[gid] + c[s] * upd[t * 768u + e4];
}

// dequantize a weight matrix to float (exact router / indexer matrices on the MPS fp32 path)
kernel void nc_dequant_f(device const uchar* W [[buffer(0)]], device float* out [[buffer(1)]], constant GemvP& p [[buffer(2)]],
                         device const uchar* e8p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint chunks = p.K >> 3;
    const uint row = gid / chunks;
    if (row >= p.rows) return;
    const uint c = gid - row * chunks;
    const ulong rb = nc_row_bytes(p.code, p.K);
    device const uchar* rp = W + ulong(row) * rb;
    device const uchar* sp = W + ulong(p.rows) * rb + ulong(row) * (p.K >> 5);
    float w[8];
    { const float sc = nc_dec8e(p.code, rp, sp, c >> 5, c & 31u, e8p, w); for (int j = 0; j < 8; ++j) w[j] *= sc; }
    device float4* o = (device float4*)(out + ulong(row) * p.K + c * 8u);
    o[0] = float4(w[0], w[1], w[2], w[3]);
    o[1] = float4(w[4], w[5], w[6], w[7]);
}

// float4 write with the sigmoids computed on the device (3 write / 3 retention logits per block)
kernel void nc_wide_write4d(device const float4* pre [[buffer(0)]], device const float4* upd [[buffer(1)]],
                            device const float* wl [[buffer(2)]], device const float* rt [[buffer(3)]],
                            device float4* out [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint e4 = gid % 768u;
    const uint s = (gid / 768u) % 3u;
    const uint t = gid / 2304u;
    const float w = 2.0f * nc_sigmoid(wl[s]);
    const float g = 1.0f - 0.1f * nc_sigmoid(-rt[s]);
    out[gid] = g * pre[gid] + w * upd[t * 768u + e4];
}
