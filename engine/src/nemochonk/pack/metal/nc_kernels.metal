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
constant uint NC_S3 = 3, NC_S4 = 4, NC_S6 = 6, NC_E8P = 7, NC_S8 = 8, NC_MX = 9, NC_BF16 = 100, NC_F32 = 101;
constant uint NC_IQ1_S = 31, NC_IQ1_M = 32, NC_IQ2_XXS = 33, NC_IQ2_XS = 34, NC_IQ2_S = 35;
constant uint NC_IQ3_XXS = 36, NC_IQ3_S = 37, NC_IQ4_XS = 38, NC_Q4_K = 39, NC_Q8_0 = 40;
constant uint NC_RP_Q2 = 42, NC_RP_Q3 = 43, NC_RP_Q4_3S = 44, NC_RP_Q4_3XXS = 45, NC_RP_Q8_0 = 46;
constant uint NC_MXB = 47;

// Cleanroom device-memory IQ codebook table stored at offset +2048 inside E8F (100% L1/L2 resident)
struct DeviceIqTables {
    ulong iq1s_grid[2048];
    ulong iq2s_grid[1024];
    ulong iq2xs_grid[512];
    ulong iq2xxs_grid[256];
    uint  iq3s_grid[512];
    uint  iq3xxs_grid[256];
    uchar ksigns_iq2xs[128];
    char  kvalues_iq4nl[16];
    uchar kmask_iq2xs[8];
    uchar pad[8];
};

constant float NC_IQ4NL_F[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};
constant float NC_RP_IQ2_F[8] = {8.0f, 25.0f, 43.0f, 0.0f, -8.0f, -25.0f, -43.0f, 0.0f};
constant float NC_RP_IQ3XXS_F[16] = {
     4.0f,  12.0f,  20.0f,  28.0f,  36.0f,  44.0f,  52.0f,  62.0f,
    -4.0f, -12.0f, -20.0f, -28.0f, -36.0f, -44.0f, -52.0f, -62.0f
};

inline uint nc_sbb(uint code) {
    switch (code) {
        case 3: return 102;
        case 4: return 134;
        case 6: return 198;
        case 7: return 70;
        case 8: return 262;
        case 31: return 50;
        case 32: return 56;
        case 33: return 66;
        case 34: return 74;
        case 35: return 82;
        case 36: return 98;
        case 37: return 110;
        case 38: return 136;
        case 39: return 144;
        case 40: return 272;
        case 42: return 80;
        case 43: return 108;
        case 44: return 136;
        case 45: return 136;
        case 46: return 272;
        case 47: return 136;
        default: return 0;
    }
}

// bytes per matrix row of K weights (plane 0 only for MXFP4)
inline ulong nc_row_bytes(uint code, uint K) {
    if (code == NC_MX) return K >> 1;
    if (code == NC_BF16) return ulong(K) * 2;
    if (code == NC_F32) return ulong(K) * 4;
    return ulong(K >> 8) * nc_sbb(code);
}

inline uint nc_ld16(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8);
}

inline uint nc_ld32(device const uchar* p) {  // 2-byte aligned 32-bit load (BS == 2 mod 4 superblocks)
    device const ushort* q = (device const ushort*)p;
    return uint(q[0]) | (uint(q[1]) << 16);
}

inline float nc_f16_2b(device const uchar* p) {
    return float(*(device const half*)p);
}

inline void nc_k4_sc_mn(uint idx, device const uchar* sc12, thread uint& sc, thread uint& mn) {
    if (idx < 4u) {
        sc = uint(sc12[idx] & 63u);
        mn = uint(sc12[idx + 4u] & 63u);
    } else {
        sc = uint((sc12[idx + 4u] & 0x0Fu) | ((sc12[idx - 4u] >> 6) << 4));
        mn = uint((sc12[idx + 4u] >> 4) | ((sc12[idx] >> 6) << 4));
    }
}

constant float NC_MXLUT[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Fast constant-cache decoders (100% exact for all entries including 0 in IQ2 grids)
inline float4 nc_rp_q3_dec4(uint b12) {
    return float4(NC_RP_IQ2_F[b12 & 7u], NC_RP_IQ2_F[(b12 >> 3) & 7u],
                  NC_RP_IQ2_F[(b12 >> 6) & 7u], NC_RP_IQ2_F[(b12 >> 9) & 7u]);
}

inline float4 nc_rp_q4_3xxs_dec4(uint e) {
    return float4(NC_RP_IQ3XXS_F[e & 15u], NC_RP_IQ3XXS_F[(e >> 8) & 15u],
                  NC_RP_IQ3XXS_F[(e >> 16) & 15u], NC_RP_IQ3XXS_F[(e >> 24) & 15u]);
}

inline float4 nc_iq4nl_poly4(uint e) {
    return float4(NC_IQ4NL_F[e & 15u], NC_IQ4NL_F[(e >> 8) & 15u],
                  NC_IQ4NL_F[(e >> 16) & 15u], NC_IQ4NL_F[(e >> 24) & 15u]);
}

// Decode the 8 consecutive weights [sb*256 + lane*8, +8) of one matrix row, WITHOUT the group scale: the real weights are
// w[j] * returned_scale (the scale is applied once to the dot product by the decode GEMVs instead of eight times).
//   rp : row start (superblock codes / bf16 / f32 / mxfp4 plane 0)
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
    if (code == NC_F32) {
        device const float4* p = (device const float4*)(rp + ulong(sb * 256u + idx0) * 4ul);
        const float4 a = p[0], b = p[1];
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
        w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
        return 1.0f;
    }
    if (code == NC_MXB) {
        device const uchar* blk = rp + ulong(sb) * 136ul + (lane >> 2) * 17u;
        const uint l = lane & 3u;
        const uint o = (lane >> 2) * 17u + 1u + (l & 1u) * 8u, sh = 8u * (o & 3u);
        device const uint* q = (device const uint*)(rp + ulong(sb) * 136ul + (o & ~3u));
        uint2 v = uint2(q[0], q[1]);
        if (sh != 0u) v = uint2((v.x >> sh) | (v.y << (32u - sh)), (v.y >> sh) | (q[2] << (32u - sh)));
        if (l >= 2u) v >>= 4u;
        const ushort4 a = ushort4(as_type<uchar4>(v.x)), b = ushort4(as_type<uchar4>(v.y));
        const float4 fa = float4(as_type<half4>(((a & 7) << 9) | ((a & 8) << 12)));
        const float4 fb = float4(as_type<half4>(((b & 7) << 9) | ((b & 8) << 12)));
        for (int j = 0; j < 4; ++j) { w[j] = fa[j]; w[4 + j] = fb[j]; }
        return as_type<float>(uint(blk[0]) << 23) * 16384.0f;
    }
    if (code == NC_RP_Q2) {  // Lossless repacked IQ1_M (80 B/256, 4B aligned, 0 LUT)
        device const uchar* blk = rp + ulong(sb) * 80ul;
        const uint ib = lane >> 2, l = lane & 3u;
        const uint dmask = *(device const uint*)(blk + 64u);
        const uchar scb = blk[68u + ib];
        const float dl = float(*(device const half*)(blk + 76u)) *
                         float(2u * ((l < 2u) ? (scb & 0x0Fu) : (scb >> 4)) + 1u);
        const float delta = ((dmask >> lane) & 1u) ? -0.125f : 0.125f;
        const uint raw = uint(*(device const ushort*)(blk + lane * 2u));
        for (uint k = 0; k < 8u; ++k) w[k] = float(int((raw >> (2u * k)) & 3u) - 1) + delta;
        return dl;
    }
    if (code == NC_RP_Q3) {  // Lossless repacked IQ2_XXS/XS/S (108 B/256, 4B aligned, 0 LUT SWAR)
        device const uchar* blk = rp + ulong(sb) * 108ul;
        const uint ib = lane >> 2, l = lane & 3u;
        const uchar scb = blk[96u + ib];
        const float dl = float(*(device const half*)(blk + 104u)) *
                         (0.5f + float((l < 2u) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        device const uint* up = (device const uint*)(blk + ib * 12u);
        uint bits;
        if (l == 0u) bits = up[0];
        else if (l == 1u) bits = (up[0] >> 24) | (up[1] << 8);
        else if (l == 2u) bits = (up[1] >> 16) | (up[2] << 16);
        else bits = up[2] >> 8;
        const float4 va = nc_rp_q3_dec4(bits);
        const float4 vb = nc_rp_q3_dec4(bits >> 12);
        w[0] = va.x; w[1] = va.y; w[2] = va.z; w[3] = va.w;
        w[4] = vb.x; w[5] = vb.y; w[6] = vb.z; w[7] = vb.w;
        return dl;
    }
    if (code == NC_RP_Q4_3S) {  // Lossless repacked IQ3_S (136 B/256, 4B aligned, 0 LUT)
        device const uchar* blk = rp + ulong(sb) * 136ul;
        const uint ib = lane >> 2;
        const uint scw = *(device const uint*)(blk + 128u);
        const float dl = float(*(device const half*)(blk + 132u)) * float(1u + 2u * ((scw >> (4u * ib)) & 0x0Fu));
        const uint v = *(device const uint*)(blk + lane * 4u);
        const float4 qe = float4(as_type<uchar4>(v & 0x0F0F0F0Fu)) - float4(7.5f);
        const float4 qo = float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
        w[0] = qe.x; w[1] = qo.x; w[2] = qe.y; w[3] = qo.y;
        w[4] = qe.z; w[5] = qo.z; w[6] = qe.w; w[7] = qo.w;
        return 2.0f * dl;
    }
    if (code == NC_RP_Q4_3XXS) {  // Lossless repacked IQ3_XXS (136 B/256, 4B aligned, 0 LUT SWAR)
        device const uchar* blk = rp + ulong(sb) * 136ul;
        const uint ib = lane >> 2;
        const uint sc8 = *(device const uint*)(blk + 128u);
        const float dl = float(*(device const half*)(blk + 132u)) * (0.5f + float((sc8 >> (4u * ib)) & 0x0Fu)) * 0.5f;
        const uint v = *(device const uint*)(blk + lane * 4u);
        const float4 we = nc_rp_q4_3xxs_dec4(v & 0x0F0F0F0Fu);
        const float4 wo = nc_rp_q4_3xxs_dec4((v >> 4) & 0x0F0F0F0Fu);
        w[0] = we.x; w[1] = wo.x; w[2] = we.y; w[3] = wo.y;
        w[4] = we.z; w[5] = wo.z; w[6] = we.w; w[7] = wo.w;
        return dl;
    }
    if (code == NC_IQ4_XS) {  // 136 B/256, 8B-aligned header+qs, 0 LUT exact polynomial
        device const uchar* blk = rp + ulong(sb) * 136ul;
        const uint ib = lane >> 2, l = lane & 3u;
        const uint2 hdr = *(device const uint2*)blk;
        const float d = float(as_type<half>(ushort(hdr.x & 0xFFFFu)));
        const uint sch = hdr.x >> 16;
        const uint scl = (hdr.y >> (4u * ib)) & 0x0Fu;
        const int ls = int(scl | (((sch >> (2u * ib)) & 3u) << 4));
        const float dl = d * float(ls - 32);
        const uint2 q2 = *(device const uint2*)(blk + 8u + ib * 16u + (l & 1u) * 8u);
        const uint sh = (l < 2u) ? 0u : 4u;
        const float4 va = nc_iq4nl_poly4((q2.x >> sh) & 0x0F0F0F0Fu);
        const float4 vb = nc_iq4nl_poly4((q2.y >> sh) & 0x0F0F0F0Fu);
        w[0] = va.x; w[1] = va.y; w[2] = va.z; w[3] = va.w;
        w[4] = vb.x; w[5] = vb.y; w[6] = vb.z; w[7] = vb.w;
        return dl;
    }
    if (code == NC_Q4_K) {  // 144 B/256
        device const uchar* blk = rp + ulong(sb) * 144ul;
        const uint ib = lane >> 2, l = lane & 3u;
        const uint d_pair = *(device const uint*)blk;
        const float d = float(as_type<half>(ushort(d_pair & 0xFFFFu)));
        const float dmin = float(as_type<half>(ushort(d_pair >> 16)));
        uint sc = 0u, mn = 0u;
        nc_k4_sc_mn(ib, blk + 4u, sc, mn);
        const float dl = d * float(sc);
        const float ml = -dmin * float(mn);
        const uint2 q2 = *(device const uint2*)(blk + 16u + ((ib >> 1) << 5) + l * 8u);
        const uint sh = (ib & 1u) ? 4u : 0u;
        const float4 v0 = fma(float4(dl), float4(as_type<uchar4>((q2.x >> sh) & 0x0F0F0F0Fu)), float4(ml));
        const float4 v1 = fma(float4(dl), float4(as_type<uchar4>((q2.y >> sh) & 0x0F0F0F0Fu)), float4(ml));
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
        w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
        return 1.0f;
    }
    if (code == NC_Q8_0) {  // 8 x 34 B = 272 B/256
        const uint ib = lane >> 2, l = lane & 3u;
        device const uchar* blk = rp + ulong(sb) * 272ul + ib * 34u;
        const float d = nc_f16_2b(blk);
        device const char2* q2 = (device const char2*)(blk + 2u + l * 8u);
        const float2 c0 = float2(q2[0]), c1 = float2(q2[1]), c2 = float2(q2[2]), c3 = float2(q2[3]);
        w[0] = c0.x; w[1] = c0.y; w[2] = c1.x; w[3] = c1.y; w[4] = c2.x; w[5] = c2.y; w[6] = c3.x; w[7] = c3.y;
        return d;
    }
    if (code == NC_RP_Q8_0) {  // 8B-aligned repacked Q8_0: [256 int8 qs][8 half scales] = 272 B/256
        device const uchar* blk = rp + ulong(sb) * 272ul;
        const uint ib = lane >> 2;
        const float d = float(((device const half*)(blk + 256u))[ib]);
        const uint2 q = *(device const uint2*)(blk + lane * 8u);
        const float4 va = float4(as_type<char4>(q.x));
        const float4 vb = float4(as_type<char4>(q.y));
        w[0] = va.x; w[1] = va.y; w[2] = va.z; w[3] = va.w;
        w[4] = vb.x; w[5] = vb.y; w[6] = vb.z; w[7] = vb.w;
        return d;
    }
    if (code == NC_IQ1_S) {  // 50 B/256
        device const DeviceIqTables* iq = (device const DeviceIqTables*)(e8p + 2048u);
        device const uchar* blk = rp + ulong(sb) * 50ul;
        const uint ib = lane >> 2, l = lane & 3u;
        const float d = nc_f16_2b(blk);
        const uint hw = nc_ld16(blk + 34u + ib * 2u);
        const float dl = d * float(2u * ((hw >> 12) & 7u) + 1u);
        const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
        const uint idx = uint(blk[2u + ib * 4u + l]) | (((hw >> (3u * l)) & 7u) << 8);
        const uint2 gv = as_type<uint2>(iq->iq1s_grid[idx]);
        const float4 v0 = float4(as_type<char4>(gv.x)) + float4(delta);
        const float4 v1 = float4(as_type<char4>(gv.y)) + float4(delta);
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
        w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
        return dl;
    }
    if (code == NC_IQ1_M) {  // 56 B/256 (8B aligned)
        device const DeviceIqTables* iq = (device const DeviceIqTables*)(e8p + 2048u);
        device const uchar* blk = rp + ulong(sb) * 56ul;
        const uint ib = lane >> 2, l = lane & 3u;
        const uint2 sp2 = *(device const uint2*)(blk + 48u);
        const uint s0 = sp2.x & 0xFFFFu, s1 = sp2.x >> 16, s2 = sp2.y & 0xFFFFu, s3 = sp2.y >> 16;
        const ushort d_bits = ushort((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = float(as_type<half>(d_bits));
        const uint sw = (ib < 2u) ? s0 : (ib < 4u) ? s1 : (ib < 6u) ? s2 : s3;
        const uint sh = 6u * (ib & 1u) + ((l >= 2u) ? 3u : 0u);
        const float dl = d * float(2u * ((sw >> sh) & 7u) + 1u);
        const uchar hb = blk[32u + ib * 2u + (l >> 1)];
        const uint idx = uint(blk[ib * 4u + l]) | ((uint(hb) << ((l & 1u) ? 4u : 8u)) & 0x700u);
        const float delta = (hb & ((l & 1u) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const uint2 gv = as_type<uint2>(iq->iq1s_grid[idx]);
        const float4 v0 = float4(as_type<char4>(gv.x)) + float4(delta);
        const float4 v1 = float4(as_type<char4>(gv.y)) + float4(delta);
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
        w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
        return dl;
    }
    if (code == NC_IQ2_XXS) {  // 66 B/256
        device const DeviceIqTables* iq = (device const DeviceIqTables*)(e8p + 2048u);
        device const uchar* blk = rp + ulong(sb) * 66ul;
        const uint ib = lane >> 2, l = lane & 3u;
        const float d = nc_f16_2b(blk);
        device const uchar* gidx = blk + 2u + ib * 8u;
        const uint aux = nc_ld32(gidx + 4u);
        const float db = d * (0.5f + float(aux >> 28)) * 0.25f;
        const uint2 gv = as_type<uint2>(iq->iq2xxs_grid[gidx[l]]);
        const uchar sgn = iq->ksigns_iq2xs[(aux >> (7u * l)) & 127u];
        const float4 m0 = float4(as_type<uchar4>(gv.x));
        const float4 m1 = float4(as_type<uchar4>(gv.y));
        const float4 v0 = select(m0, -m0, bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
        const float4 v1 = select(m1, -m1, bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
        w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
        return db;
    }
    if (code == NC_IQ2_XS) {  // 74 B/256
        device const DeviceIqTables* iq = (device const DeviceIqTables*)(e8p + 2048u);
        device const uchar* blk = rp + ulong(sb) * 74ul;
        const uint ib = lane >> 2, l = lane & 3u;
        const float d = nc_f16_2b(blk);
        const uchar scb = blk[66u + ib];
        const float dl = d * (0.5f + float((l < 2u) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint qw = nc_ld16(blk + 2u + lane * 2u);
        const uint2 gv = as_type<uint2>(iq->iq2xs_grid[qw & 511u]);
        const uchar sgn = iq->ksigns_iq2xs[qw >> 9];
        const float4 m0 = float4(as_type<uchar4>(gv.x));
        const float4 m1 = float4(as_type<uchar4>(gv.y));
        const float4 v0 = select(m0, -m0, bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
        const float4 v1 = select(m1, -m1, bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
        w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
        return dl;
    }
    if (code == NC_IQ2_S) {  // 82 B/256
        device const DeviceIqTables* iq = (device const DeviceIqTables*)(e8p + 2048u);
        device const uchar* blk = rp + ulong(sb) * 82ul;
        const uint ib = lane >> 2, l = lane & 3u;
        const float d = nc_f16_2b(blk);
        const uchar scb = blk[74u + ib];
        const float dl = d * (0.5f + float((l < 2u) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint idx = uint(blk[2u + lane]) | ((uint(blk[66u + ib]) << (8u - 2u * l)) & 0x300u);
        const uint2 gv = as_type<uint2>(iq->iq2s_grid[idx]);
        const uchar sgn = blk[34u + lane];
        const float4 m0 = float4(as_type<uchar4>(gv.x));
        const float4 m1 = float4(as_type<uchar4>(gv.y));
        const float4 v0 = select(m0, -m0, bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
        const float4 v1 = select(m1, -m1, bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
        w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
        return dl;
    }
    if (code == NC_IQ3_XXS) {  // 98 B/256
        device const DeviceIqTables* iq = (device const DeviceIqTables*)(e8p + 2048u);
        device const uchar* blk = rp + ulong(sb) * 98ul;
        const uint ib = lane >> 2, l = lane & 3u;
        const float d = nc_f16_2b(blk);
        const uint aux = nc_ld32(blk + 66u + ib * 4u);
        const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        const uchar sgn = iq->ksigns_iq2xs[(aux >> (7u * l)) & 127u];
        const uint idx2 = nc_ld16(blk + 2u + lane * 2u);
        const uint g0 = iq->iq3xxs_grid[idx2 & 0xFFu];
        const uint g1 = iq->iq3xxs_grid[idx2 >> 8];
        const float4 m0 = float4(as_type<uchar4>(g0));
        const float4 m1 = float4(as_type<uchar4>(g1));
        const float4 v0 = select(m0, -m0, bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
        const float4 v1 = select(m1, -m1, bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
        w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
        return db;
    }
    if (code == NC_IQ3_S) {  // 110 B/256
        device const DeviceIqTables* iq = (device const DeviceIqTables*)(e8p + 2048u);
        device const uchar* blk = rp + ulong(sb) * 110ul;
        const uint ib = lane >> 2, l = lane & 3u;
        const float d = nc_f16_2b(blk);
        const uchar scb = blk[106u + (ib >> 1)];
        const float dl = d * float(1u + 2u * ((ib & 1u) ? (scb >> 4) : (scb & 0x0Fu)));
        const uchar hb = blk[66u + ib];
        const uint idx2 = nc_ld16(blk + 2u + lane * 2u);
        const uint i0 = (idx2 & 0xFFu) | ((uint(hb) << (8u - 2u * l)) & 256u);
        const uint i1 = (idx2 >> 8) | ((uint(hb) << (7u - 2u * l)) & 256u);
        const uint g0 = iq->iq3s_grid[i0];
        const uint g1 = iq->iq3s_grid[i1];
        const uchar sgn = blk[74u + lane];
        const float4 m0 = float4(as_type<uchar4>(g0));
        const float4 m1 = float4(as_type<uchar4>(g1));
        const float4 v0 = select(m0, -m0, bool4(sgn & 1u, sgn & 2u, sgn & 4u, sgn & 8u));
        const float4 v1 = select(m1, -m1, bool4(sgn & 16u, sgn & 32u, sgn & 64u, sgn & 128u));
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
        w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
        return dl;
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

// runtime-code form (uniform branch per call); the hot loops use NC_FOR_* macros below to hoist the switch out of the loop
inline float nc_dec8e(uint code, device const uchar* rp, device const uchar* sp, uint sb, uint lane,
                      device const uchar* e8p, thread float* w) {
    switch (code) {
        case 3: return nc_dec8t<3>(rp, sp, sb, lane, e8p, w);
        case 4: return nc_dec8t<4>(rp, sp, sb, lane, e8p, w);
        case 6: return nc_dec8t<6>(rp, sp, sb, lane, e8p, w);
        case 7: return nc_dec8t<7>(rp, sp, sb, lane, e8p, w);
        case 9: return nc_dec8t<9>(rp, sp, sb, lane, e8p, w);
        case 31: return nc_dec8t<31>(rp, sp, sb, lane, e8p, w);
        case 32: return nc_dec8t<32>(rp, sp, sb, lane, e8p, w);
        case 33: return nc_dec8t<33>(rp, sp, sb, lane, e8p, w);
        case 34: return nc_dec8t<34>(rp, sp, sb, lane, e8p, w);
        case 35: return nc_dec8t<35>(rp, sp, sb, lane, e8p, w);
        case 36: return nc_dec8t<36>(rp, sp, sb, lane, e8p, w);
        case 37: return nc_dec8t<37>(rp, sp, sb, lane, e8p, w);
        case 38: return nc_dec8t<38>(rp, sp, sb, lane, e8p, w);
        case 39: return nc_dec8t<39>(rp, sp, sb, lane, e8p, w);
        case 40: return nc_dec8t<40>(rp, sp, sb, lane, e8p, w);
        case 42: return nc_dec8t<42>(rp, sp, sb, lane, e8p, w);
        case 43: return nc_dec8t<43>(rp, sp, sb, lane, e8p, w);
        case 44: return nc_dec8t<44>(rp, sp, sb, lane, e8p, w);
        case 45: return nc_dec8t<45>(rp, sp, sb, lane, e8p, w);
        case 46: return nc_dec8t<46>(rp, sp, sb, lane, e8p, w);
        case 47: return nc_dec8t<47>(rp, sp, sb, lane, e8p, w);
        case 100: return nc_dec8t<100>(rp, sp, sb, lane, e8p, w);
        case 101: return nc_dec8t<101>(rp, sp, sb, lane, e8p, w);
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

#define NC_FOR_EXP_CODE(code, ...)                              \
    switch (code) {                                             \
        case 3: { constexpr uint NCC = 3; __VA_ARGS__ } break;   \
        case 4: { constexpr uint NCC = 4; __VA_ARGS__ } break;   \
        case 7: { constexpr uint NCC = 7; __VA_ARGS__ } break;   \
        default: { constexpr uint NCC = 9; __VA_ARGS__ } break;  \
    }

#define NC_FOR_TRUNK_CODE(code, ...)                            \
    switch (code) {                                             \
        case 4: { constexpr uint NCC = 4; __VA_ARGS__ } break;   \
        case 100: { constexpr uint NCC = 100; __VA_ARGS__ } break; \
        default: { constexpr uint NCC = 8; __VA_ARGS__ } break;  \
    }

#define NC_FOR_RP_EXP_CODE(code, ...)                            \
    switch (code) {                                              \
        case 42: { constexpr uint NCC = 42; __VA_ARGS__ } break; \
        case 43: { constexpr uint NCC = 43; __VA_ARGS__ } break; \
        case 44: { constexpr uint NCC = 44; __VA_ARGS__ } break; \
        default: { constexpr uint NCC = 45; __VA_ARGS__ } break; \
    }

#define NC_FOR_RAW_EXP_CODE(code, ...)                           \
    switch (code) {                                              \
        case 31: { constexpr uint NCC = 31; __VA_ARGS__ } break; \
        case 32: { constexpr uint NCC = 32; __VA_ARGS__ } break; \
        case 33: { constexpr uint NCC = 33; __VA_ARGS__ } break; \
        case 34: { constexpr uint NCC = 34; __VA_ARGS__ } break; \
        case 35: { constexpr uint NCC = 35; __VA_ARGS__ } break; \
        case 36: { constexpr uint NCC = 36; __VA_ARGS__ } break; \
        case 37: { constexpr uint NCC = 37; __VA_ARGS__ } break; \
        case 38: { constexpr uint NCC = 38; __VA_ARGS__ } break; \
        case 47: { constexpr uint NCC = 47; __VA_ARGS__ } break; \
        default: { constexpr uint NCC = 39; __VA_ARGS__ } break; \
    }

#define NC_FOR_GGUF_FAST_CODE(code, ...)                          \
    switch (code) {                                               \
        case 42: { constexpr uint NCC = 42; __VA_ARGS__ } break;  \
        case 43: { constexpr uint NCC = 43; __VA_ARGS__ } break;  \
        case 44: { constexpr uint NCC = 44; __VA_ARGS__ } break;  \
        case 45: { constexpr uint NCC = 45; __VA_ARGS__ } break;  \
        case 46: { constexpr uint NCC = 46; __VA_ARGS__ } break;  \
        case 38: { constexpr uint NCC = 38; __VA_ARGS__ } break;  \
        case 39: { constexpr uint NCC = 39; __VA_ARGS__ } break;  \
        case 40: { constexpr uint NCC = 40; __VA_ARGS__ } break;  \
        case 100: { constexpr uint NCC = 100; __VA_ARGS__ } break;\
        default: { constexpr uint NCC = 101; __VA_ARGS__ } break; \
    }

#define NC_FOR_GGUF_RAW_CODE(code, ...)                           \
    switch (code) {                                               \
        case 31: { constexpr uint NCC = 31; __VA_ARGS__ } break;  \
        case 32: { constexpr uint NCC = 32; __VA_ARGS__ } break;  \
        case 33: { constexpr uint NCC = 33; __VA_ARGS__ } break;  \
        case 34: { constexpr uint NCC = 34; __VA_ARGS__ } break;  \
        case 35: { constexpr uint NCC = 35; __VA_ARGS__ } break;  \
        case 36: { constexpr uint NCC = 36; __VA_ARGS__ } break;  \
        case 37: { constexpr uint NCC = 37; __VA_ARGS__ } break;  \
        case 38: { constexpr uint NCC = 38; __VA_ARGS__ } break;  \
        case 39: { constexpr uint NCC = 39; __VA_ARGS__ } break;  \
        case 40: { constexpr uint NCC = 40; __VA_ARGS__ } break;  \
        case 42: { constexpr uint NCC = 42; __VA_ARGS__ } break;  \
        case 43: { constexpr uint NCC = 43; __VA_ARGS__ } break;  \
        case 44: { constexpr uint NCC = 44; __VA_ARGS__ } break;  \
        case 45: { constexpr uint NCC = 45; __VA_ARGS__ } break;  \
        case 46: { constexpr uint NCC = 46; __VA_ARGS__ } break;  \
        case 47: { constexpr uint NCC = 47; __VA_ARGS__ } break;  \
        case 100: { constexpr uint NCC = 100; __VA_ARGS__ } break;\
        default: { constexpr uint NCC = 101; __VA_ARGS__ } break; \
    }

#define NC_FOR_ALL_CODE(code, ...)                                \
    switch (code) {                                               \
        case 3: { constexpr uint NCC = 3; __VA_ARGS__ } break;    \
        case 4: { constexpr uint NCC = 4; __VA_ARGS__ } break;    \
        case 6: { constexpr uint NCC = 6; __VA_ARGS__ } break;    \
        case 7: { constexpr uint NCC = 7; __VA_ARGS__ } break;    \
        case 9: { constexpr uint NCC = 9; __VA_ARGS__ } break;    \
        case 31: { constexpr uint NCC = 31; __VA_ARGS__ } break;  \
        case 32: { constexpr uint NCC = 32; __VA_ARGS__ } break;  \
        case 33: { constexpr uint NCC = 33; __VA_ARGS__ } break;  \
        case 34: { constexpr uint NCC = 34; __VA_ARGS__ } break;  \
        case 35: { constexpr uint NCC = 35; __VA_ARGS__ } break;  \
        case 36: { constexpr uint NCC = 36; __VA_ARGS__ } break;  \
        case 37: { constexpr uint NCC = 37; __VA_ARGS__ } break;  \
        case 38: { constexpr uint NCC = 38; __VA_ARGS__ } break;  \
        case 39: { constexpr uint NCC = 39; __VA_ARGS__ } break;  \
        case 40: { constexpr uint NCC = 40; __VA_ARGS__ } break;  \
        case 42: { constexpr uint NCC = 42; __VA_ARGS__ } break;  \
        case 43: { constexpr uint NCC = 43; __VA_ARGS__ } break;  \
        case 44: { constexpr uint NCC = 44; __VA_ARGS__ } break;  \
        case 45: { constexpr uint NCC = 45; __VA_ARGS__ } break;  \
        case 46: { constexpr uint NCC = 46; __VA_ARGS__ } break;  \
        case 47: { constexpr uint NCC = 47; __VA_ARGS__ } break;  \
        case 100: { constexpr uint NCC = 100; __VA_ARGS__ } break;\
        case 101: { constexpr uint NCC = 101; __VA_ARGS__ } break;\
        default: { constexpr uint NCC = 8; __VA_ARGS__ } break;   \
    }

// Decode the 8 consecutive weights [sb*256 + lane*8, +8) of one matrix row.
inline void nc_dec8(uint code, device const uchar* rp, device const uchar* sp, uint sb, uint lane,
                    device const uchar* e8p, thread float* w) {
    const float sc = nc_dec8e(code, rp, sp, sb, lane, e8p, w);
    for (int j = 0; j < 8; ++j) w[j] *= sc;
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
                const float4 xe = float4(a.x, a.z, b.x, b.z);
                const float4 xo_v = float4(a.y, a.w, b.y, b.w);
                const float4 qe = float4(q0.x, q0.z, q1.x, q1.z) - float4(7.5f);
                const float4 qo = float4(q0.y, q0.w, q1.y, q1.w) - float4(7.5f);
                acc[t] = fma(sc, dot(qe, xe) + dot(qo, xo_v), acc[t]);
            }
        } else if (code == NC_RP_Q4_3S) {
            device const uchar* blk = rp + ulong(sb) * 136ul;
            const uint sc_sh = 4u * (lane >> 2);
            const float sc = 2.0f * float(*(device const half*)(blk + 132u)) * float(1u + 2u * ((*(device const uint*)(blk + 128u) >> sc_sh) & 0x0Fu));
            const uint v = *(device const uint*)(blk + lane * 4u);
            const float4 qe = float4(as_type<uchar4>(v & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 qo = float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            for (int t = 0; t < NT; ++t) {
                if (int(t0) + t >= M) break;
                device const float4* xp = (device const float4*)(x + ulong(t0 + t) * ldx + sb * 256u + lane * 8u);
                const float4 a = xp[0], b = xp[1];
                const float4 xe = float4(a.x, a.z, b.x, b.z);
                const float4 xo_v = float4(a.y, a.w, b.y, b.w);
                acc[t] = fma(sc, dot(qe, xe) + dot(qo, xo_v), acc[t]);
            }
        } else {
            float w[8];
            const float sc = nc_dec8t<code>(rp, sp, sb, lane, e8p, w);
            const float4 w0 = float4(w[0], w[1], w[2], w[3]);
            const float4 w1 = float4(w[4], w[5], w[6], w[7]);
            for (int t = 0; t < NT; ++t) {
                if (int(t0) + t >= M) break;
                device const float4* xp = (device const float4*)(x + ulong(t0 + t) * ldx + sb * 256u + lane * 8u);
                acc[t] = fma(sc, dot(w0, xp[0]) + dot(w1, xp[1]), acc[t]);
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
    const bool full = (int(t0) + NT <= M);
    if (code == NC_S4 && full) {
        const uint su = 2u + (lane >> 3);
        const uint po = 6u + (lane << 2);
        const uint xo = lane * 8u;
#if NC_UCR > 1
#pragma clang loop unroll_count(NC_UCR)
#endif
        for (uint sb = 0; sb < nsb; ++sb) {
            device const uchar* b0 = rp0 + ulong(sb) * 134ul;
            device const uchar* b1 = rp1 + ulong(sb) * 134ul;
            const float s0 = float(as_type<half>(*(device const ushort*)b0)) * (float(b0[su]) * (1.0f / 255.0f));
            const float s1 = float(as_type<half>(*(device const ushort*)b1)) * (float(b1[su]) * (1.0f / 255.0f));
            const uint v0 = nc_ld32(b0 + po);
            const uint v1 = nc_ld32(b1 + po);
            const float4 q0e = float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q0o = float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1e = float4(as_type<uchar4>(v1 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1o = float4(as_type<uchar4>((v1 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            const uint xbase_sb = sb * 256u + xo;
#pragma clang loop unroll(full)
            for (int t = 0; t < NT; ++t) {
                device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * ldx + xbase_sb);
                const float4 a = xp[0], b = xp[1];
                const float4 xe = float4(a.x, a.z, b.x, b.z);
                const float4 xo_v = float4(a.y, a.w, b.y, b.w);
                acc0[t] = fma(s0, dot(q0e, xe) + dot(q0o, xo_v), acc0[t]);
                acc1[t] = fma(s1, dot(q1e, xe) + dot(q1o, xo_v), acc1[t]);
            }
        }
        return;
    }
    if (code == NC_RP_Q4_3S && full) {
        const uint sc_sh = 4u * (lane >> 2);
        const uint po = lane * 4u;
        const uint xo = lane * 8u;
        for (uint sb = 0u; sb < nsb; ++sb) {
            device const uchar* b0 = rp0 + ulong(sb) * 136ul;
            device const uchar* b1 = rp1 + ulong(sb) * 136ul;
            const float s0 = 2.0f * float(*(device const half*)(b0 + 132u)) * float(1u + 2u * ((*(device const uint*)(b0 + 128u) >> sc_sh) & 0x0Fu));
            const float s1 = 2.0f * float(*(device const half*)(b1 + 132u)) * float(1u + 2u * ((*(device const uint*)(b1 + 128u) >> sc_sh) & 0x0Fu));
            const uint v0 = *(device const uint*)(b0 + po);
            const uint v1 = *(device const uint*)(b1 + po);
            const float4 q0e = float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q0o = float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1e = float4(as_type<uchar4>(v1 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1o = float4(as_type<uchar4>((v1 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            const uint xbase_sb = sb * 256u + xo;
#pragma clang loop unroll(full)
            for (int t = 0; t < NT; ++t) {
                device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * ldx + xbase_sb);
                const float4 a = xp[0], b = xp[1];
                const float4 xe = float4(a.x, a.z, b.x, b.z);
                const float4 xo_v = float4(a.y, a.w, b.y, b.w);
                acc0[t] = fma(s0, dot(q0e, xe) + dot(q0o, xo_v), acc0[t]);
                acc1[t] = fma(s1, dot(q1e, xe) + dot(q1o, xo_v), acc1[t]);
            }
        }
        return;
    }
    if (code == NC_RP_Q8_0 && full) {
        const uint ib = lane >> 2;
        const uint po = lane * 8u;
        const uint xo = lane * 8u;
        for (uint sb = 0u; sb < nsb; ++sb) {
            device const uchar* b0 = rp0 + ulong(sb) * 272ul;
            device const uchar* b1 = rp1 + ulong(sb) * 272ul;
            const float d0 = float(((device const half*)(b0 + 256u))[ib]);
            const float d1 = float(((device const half*)(b1 + 256u))[ib]);
            const uint2 q0 = *(device const uint2*)(b0 + po);
            const uint2 q1 = *(device const uint2*)(b1 + po);
            const float4 w0a = float4(as_type<char4>(q0.x)), w0b = float4(as_type<char4>(q0.y));
            const float4 w1a = float4(as_type<char4>(q1.x)), w1b = float4(as_type<char4>(q1.y));
            const uint xbase_sb = sb * 256u + xo;
#pragma clang loop unroll(full)
            for (int t = 0; t < NT; ++t) {
                device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * ldx + xbase_sb);
                const float4 a = xp[0], b = xp[1];
                acc0[t] = fma(d0, dot(w0a, a) + dot(w0b, b), acc0[t]);
                acc1[t] = fma(d1, dot(w1a, a) + dot(w1b, b), acc1[t]);
            }
        }
        return;
    }
    if (code == NC_RP_Q3 && full) {
        const uint ib = lane >> 2, l = lane & 3u;
        const uint uoff = ib * 12u + min(l, 2u) * 4u;
        const uint sh_hi = l << 3;
        const uint sh_lo = (4u - l) << 3;
        const uint sc_off = 96u + ib;
        const uint xo = lane * 8u;
#pragma clang loop unroll_count(2)
        for (uint sb = 0u; sb < nsb; ++sb) {
            device const uchar* b0 = rp0 + ulong(sb) * 108ul;
            device const uchar* b1 = rp1 + ulong(sb) * 108ul;
            const uchar sc0 = b0[sc_off], sc1 = b1[sc_off];
            const float s0 = float(*(device const half*)(b0 + 104u)) * (0.5f + float((l < 2u) ? (sc0 & 0x0Fu) : (sc0 >> 4))) * 0.25f;
            const float s1 = float(*(device const half*)(b1 + 104u)) * (0.5f + float((l < 2u) ? (sc1 & 0x0Fu) : (sc1 >> 4))) * 0.25f;
            const uint w0 = *(device const uint*)(b0 + uoff);
            const uint w1 = *(device const uint*)(b1 + uoff);
            const uint w0p = simd_shuffle_up(w0, 1);
            const uint w1p = simd_shuffle_up(w1, 1);
            const uint bits0 = (l == 0u) ? w0 : ((w0p >> sh_lo) | (w0 << sh_hi));
            const uint bits1 = (l == 0u) ? w1 : ((w1p >> sh_lo) | (w1 << sh_hi));
            const float4 w0a = nc_rp_q3_dec4(bits0), w0b = nc_rp_q3_dec4(bits0 >> 12);
            const float4 w1a = nc_rp_q3_dec4(bits1), w1b = nc_rp_q3_dec4(bits1 >> 12);
            const uint xbase_sb = sb * 256u + xo;
#pragma clang loop unroll(full)
            for (int t = 0; t < NT; ++t) {
                device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * ldx + xbase_sb);
                const float4 a = xp[0], b = xp[1];
                acc0[t] = fma(s0, dot(w0a, a) + dot(w0b, b), acc0[t]);
                acc1[t] = fma(s1, dot(w1a, a) + dot(w1b, b), acc1[t]);
            }
        }
        return;
    }
    if (code == NC_RP_Q4_3XXS && full) {
        const uint sc_sh = 4u * (lane >> 2);
        const uint po = lane * 4u;
        const uint xo = lane * 8u;
        for (uint sb = 0u; sb < nsb; ++sb) {
            device const uchar* b0 = rp0 + ulong(sb) * 136ul;
            device const uchar* b1 = rp1 + ulong(sb) * 136ul;
            const float s0 = float(*(device const half*)(b0 + 132u)) * (0.5f + float((*(device const uint*)(b0 + 128u) >> sc_sh) & 0x0Fu)) * 0.5f;
            const float s1 = float(*(device const half*)(b1 + 132u)) * (0.5f + float((*(device const uint*)(b1 + 128u) >> sc_sh) & 0x0Fu)) * 0.5f;
            const uint v0 = *(device const uint*)(b0 + po);
            const uint v1 = *(device const uint*)(b1 + po);
            const float4 w0e = nc_rp_q4_3xxs_dec4(v0 & 0x0F0F0F0Fu);
            const float4 w0o = nc_rp_q4_3xxs_dec4((v0 >> 4) & 0x0F0F0F0Fu);
            const float4 w1e = nc_rp_q4_3xxs_dec4(v1 & 0x0F0F0F0Fu);
            const float4 w1o = nc_rp_q4_3xxs_dec4((v1 >> 4) & 0x0F0F0F0Fu);
            const float4 w0a = float4(w0e.x, w0o.x, w0e.y, w0o.y), w0b = float4(w0e.z, w0o.z, w0e.w, w0o.w);
            const float4 w1a = float4(w1e.x, w1o.x, w1e.y, w1o.y), w1b = float4(w1e.z, w1o.z, w1e.w, w1o.w);
            const uint xbase_sb = sb * 256u + xo;
#pragma clang loop unroll(full)
            for (int t = 0; t < NT; ++t) {
                device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * ldx + xbase_sb);
                const float4 a = xp[0], b = xp[1];
                acc0[t] = fma(s0, dot(w0a, a) + dot(w0b, b), acc0[t]);
                acc1[t] = fma(s1, dot(w1a, a) + dot(w1b, b), acc1[t]);
            }
        }
        return;
    }
    if (code == NC_IQ4_XS && full) {
        const uint ib = lane >> 2, l = lane & 3u;
        const uint qoff = 8u + ib * 16u + (l & 1u) * 8u;
        const uint sh = (l < 2u) ? 0u : 4u;
        const uint scl_sh = 4u * ib, sch_sh = 2u * ib;
        const uint xo = lane * 8u;
        for (uint sb = 0u; sb < nsb; ++sb) {
            device const uchar* b0 = rp0 + ulong(sb) * 136ul;
            device const uchar* b1 = rp1 + ulong(sb) * 136ul;
            const uint2 h0 = *(device const uint2*)b0;
            const uint2 h1 = *(device const uint2*)b1;
            const float s0 = float(as_type<half>(ushort(h0.x & 0xFFFFu))) * float(int(((h0.y >> scl_sh) & 0x0Fu) | ((((h0.x >> 16) >> sch_sh) & 3u) << 4)) - 32);
            const float s1 = float(as_type<half>(ushort(h1.x & 0xFFFFu))) * float(int(((h1.y >> scl_sh) & 0x0Fu) | ((((h1.x >> 16) >> sch_sh) & 3u) << 4)) - 32);
            const uint2 q0 = *(device const uint2*)(b0 + qoff);
            const uint2 q1 = *(device const uint2*)(b1 + qoff);
            const float4 w0a = nc_iq4nl_poly4((q0.x >> sh) & 0x0F0F0F0Fu);
            const float4 w0b = nc_iq4nl_poly4((q0.y >> sh) & 0x0F0F0F0Fu);
            const float4 w1a = nc_iq4nl_poly4((q1.x >> sh) & 0x0F0F0F0Fu);
            const float4 w1b = nc_iq4nl_poly4((q1.y >> sh) & 0x0F0F0F0Fu);
            const uint xbase_sb = sb * 256u + xo;
#pragma clang loop unroll(full)
            for (int t = 0; t < NT; ++t) {
                device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * ldx + xbase_sb);
                const float4 a = xp[0], b = xp[1];
                acc0[t] = fma(s0, dot(w0a, a) + dot(w0b, b), acc0[t]);
                acc1[t] = fma(s1, dot(w1a, a) + dot(w1b, b), acc1[t]);
            }
        }
        return;
    }
    if (code == NC_Q4_K && full) {
        const uint ib = lane >> 2, l = lane & 3u;
        const uint qoff = 16u + ((ib >> 1) << 5) + l * 8u;
        const uint sh = (ib & 1u) ? 4u : 0u;
        const uint xo = lane * 8u;
        for (uint sb = 0u; sb < nsb; ++sb) {
            device const uchar* b0 = rp0 + ulong(sb) * 144ul;
            device const uchar* b1 = rp1 + ulong(sb) * 144ul;
            const uint dp0 = *(device const uint*)b0, dp1 = *(device const uint*)b1;
            uint sc0 = 0u, mn0 = 0u, sc1 = 0u, mn1 = 0u;
            nc_k4_sc_mn(ib, b0 + 4u, sc0, mn0);
            nc_k4_sc_mn(ib, b1 + 4u, sc1, mn1);
            const float dl0 = float(as_type<half>(ushort(dp0 & 0xFFFFu))) * float(sc0);
            const float ml0 = -float(as_type<half>(ushort(dp0 >> 16))) * float(mn0);
            const float dl1 = float(as_type<half>(ushort(dp1 & 0xFFFFu))) * float(sc1);
            const float ml1 = -float(as_type<half>(ushort(dp1 >> 16))) * float(mn1);
            const uint2 q0 = *(device const uint2*)(b0 + qoff);
            const uint2 q1 = *(device const uint2*)(b1 + qoff);
            const float4 w0a = fma(float4(dl0), float4(as_type<uchar4>((q0.x >> sh) & 0x0F0F0F0Fu)), float4(ml0));
            const float4 w0b = fma(float4(dl0), float4(as_type<uchar4>((q0.y >> sh) & 0x0F0F0F0Fu)), float4(ml0));
            const float4 w1a = fma(float4(dl1), float4(as_type<uchar4>((q1.x >> sh) & 0x0F0F0F0Fu)), float4(ml1));
            const float4 w1b = fma(float4(dl1), float4(as_type<uchar4>((q1.y >> sh) & 0x0F0F0F0Fu)), float4(ml1));
            const uint xbase_sb = sb * 256u + xo;
#pragma clang loop unroll(full)
            for (int t = 0; t < NT; ++t) {
                device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * ldx + xbase_sb);
                const float4 a = xp[0], b = xp[1];
                acc0[t] = fma(1.0f, dot(w0a, a) + dot(w0b, b), acc0[t]);
                acc1[t] = fma(1.0f, dot(w1a, a) + dot(w1b, b), acc1[t]);
            }
        }
        return;
    }
    if (code == NC_Q8_0 && full) {
        const uint ib = lane >> 2, l = lane & 3u;
        const uint boff = ib * 34u;
        const uint qoff = 2u + l * 8u;
        const uint xo = lane * 8u;
        for (uint sb = 0u; sb < nsb; ++sb) {
            device const uchar* b0 = rp0 + ulong(sb) * 272ul + boff;
            device const uchar* b1 = rp1 + ulong(sb) * 272ul + boff;
            const float d0 = nc_f16_2b(b0), d1 = nc_f16_2b(b1);
            device const char2* q0 = (device const char2*)(b0 + qoff);
            device const char2* q1 = (device const char2*)(b1 + qoff);
            const float4 w0a = float4(float2(q0[0]), float2(q0[1])), w0b = float4(float2(q0[2]), float2(q0[3]));
            const float4 w1a = float4(float2(q1[0]), float2(q1[1])), w1b = float4(float2(q1[2]), float2(q1[3]));
            const uint xbase_sb = sb * 256u + xo;
#pragma clang loop unroll(full)
            for (int t = 0; t < NT; ++t) {
                device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * ldx + xbase_sb);
                const float4 a = xp[0], b = xp[1];
                acc0[t] = fma(d0, dot(w0a, a) + dot(w0b, b), acc0[t]);
                acc1[t] = fma(d1, dot(w1a, a) + dot(w1b, b), acc1[t]);
            }
        }
        return;
    }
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
            const float4 q0e = float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q0o = float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1e = float4(as_type<uchar4>(v1 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1o = float4(as_type<uchar4>((v1 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            for (int t = 0; t < NT; ++t) {
                if (int(t0) + t >= M) break;
                device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * ldx + sb * 256u + lane * 8u);
                const float4 a = xp[0], b = xp[1];
                const float4 xe = float4(a.x, a.z, b.x, b.z);
                const float4 xo_v = float4(a.y, a.w, b.y, b.w);
                acc0[t] = fma(s0, dot(q0e, xe) + dot(q0o, xo_v), acc0[t]);
                acc1[t] = fma(s1, dot(q1e, xe) + dot(q1o, xo_v), acc1[t]);
            }
        } else {
            float wa[8], wb[8];
            const float s0 = nc_dec8t<code>(rp0, sp0, sb, lane, e8p, wa);
            const float s1 = nc_dec8t<code>(rp1, sp1, sb, lane, e8p, wb);
            const float4 w0a = float4(wa[0], wa[1], wa[2], wa[3]), w0b = float4(wa[4], wa[5], wa[6], wa[7]);
            const float4 w1a = float4(wb[0], wb[1], wb[2], wb[3]), w1b = float4(wb[4], wb[5], wb[6], wb[7]);
            for (int t = 0; t < NT; ++t) {
                if (!full && int(t0) + t >= M) break;
                device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * ldx + sb * 256u + lane * 8u);
                const float4 a = xp[0], b = xp[1];
                acc0[t] = fma(s0, dot(w0a, a) + dot(w0b, b), acc0[t]);
                acc1[t] = fma(s1, dot(w1a, a) + dot(w1b, b), acc1[t]);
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

// Dedicated lean S4_K GEMV (zero multi-codec switch bloat, barrier-free vectorized uchar4 unpack + exact FP32 accumulation)
template <int NT>
kernel void nc_gemv_s4(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    const uint nsb = p.K >> 8;
    const ulong rb = ulong(nsb) * 134ul;
    device const uchar* rp0 = W + ulong(row0) * rb;
    device const uchar* rp1 = rp0 + rb;
    const uint su = 2u + (lane >> 3);
    const uint po = 6u + (lane << 2);
    const uint xo = lane * 8u;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (uint sb = 0; sb < nsb; ++sb) {
        device const uchar* b0 = rp0 + ulong(sb) * 134ul;
        device const uchar* b1 = rp1 + ulong(sb) * 134ul;
        const float s0 = float(as_type<half>(*(device const ushort*)b0)) * (float(b0[su]) * (1.0f / 255.0f));
        const float s1 = float(as_type<half>(*(device const ushort*)b1)) * (float(b1[su]) * (1.0f / 255.0f));
        const uint v0 = nc_ld32(b0 + po);
        const uint v1 = nc_ld32(b1 + po);
        const float4 q0e = float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu)) - float4(7.5f);
        const float4 q0o = float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
        const float4 q1e = float4(as_type<uchar4>(v1 & 0x0F0F0F0Fu)) - float4(7.5f);
        const float4 q1o = float4(as_type<uchar4>((v1 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
        const uint xbase = sb * 256u + xo;
#pragma clang loop unroll(full)
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * p.ldx + xbase);
            const float4 a = xp[0], b = xp[1];
            const float4 xe = float4(a.x, a.z, b.x, b.z);
            const float4 xo_v = float4(a.y, a.w, b.y, b.w);
            acc0[t] = fma(s0, dot(q0e, xe) + dot(q0o, xo_v), acc0[t]);
            acc1[t] = fma(s1, dot(q1e, xe) + dot(q1o, xo_v), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
    if (lane == 0u) {
        for (int t = 0; t < NT; ++t) {
            if (t0 + uint(t) < p.M) {
                device float* o = y + ulong(t0 + uint(t)) * p.ldy + row0;
                o[0] = p.acc ? (o[0] + acc0[t]) : acc0[t];
                o[1] = p.acc ? (o[1] + acc1[t]) : acc1[t];
            }
        }
    }
}
template [[host_name("nc_gemv_s4_1")]] kernel void nc_gemv_s4<1>(device const uchar*, device const float*, device float*,
    constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_s4_2")]] kernel void nc_gemv_s4<2>(device const uchar*, device const float*, device float*,
    constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_s4_3")]] kernel void nc_gemv_s4<3>(device const uchar*, device const float*, device float*,
    constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_s4_4")]] kernel void nc_gemv_s4<4>(device const uchar*, device const float*, device float*,
    constant GemvP&, uint2, uint, uint);

// Dedicated lean S8_K GEMV (zero multi-codec switch bloat, exact FP32 accumulation)
template <int NT>
kernel void nc_gemv_s8(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    const uint nsb = p.K >> 8;
    const ulong rb = ulong(nsb) * 262ul;
    device const uchar* rp0 = W + ulong(row0) * rb;
    device const uchar* rp1 = rp0 + rb;
    const uint su = 2u + (lane >> 3);
    const uint po = 6u + lane * 8u;
    const uint xo = lane * 8u;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (uint sb = 0; sb < nsb; ++sb) {
        device const uchar* b0 = rp0 + ulong(sb) * 262ul;
        device const uchar* b1 = rp1 + ulong(sb) * 262ul;
        const float s0 = float(as_type<half>(*(device const ushort*)b0)) * (float(b0[su]) * (1.0f / 255.0f));
        const float s1 = float(as_type<half>(*(device const ushort*)b1)) * (float(b1[su]) * (1.0f / 255.0f));
        device const char2* q0 = (device const char2*)(b0 + po);
        device const char2* q1 = (device const char2*)(b1 + po);
        const float4 w0a = float4(float2(q0[0]), float2(q0[1])), w0b = float4(float2(q0[2]), float2(q0[3]));
        const float4 w1a = float4(float2(q1[0]), float2(q1[1])), w1b = float4(float2(q1[2]), float2(q1[3]));
        const uint xbase = sb * 256u + xo;
#pragma clang loop unroll(full)
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * p.ldx + xbase);
            const float4 a = xp[0], b = xp[1];
            acc0[t] = fma(s0, dot(w0a, a) + dot(w0b, b), acc0[t]);
            acc1[t] = fma(s1, dot(w1a, a) + dot(w1b, b), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
    if (lane == 0u) {
        for (int t = 0; t < NT; ++t) {
            if (t0 + uint(t) < p.M) {
                device float* o = y + ulong(t0 + uint(t)) * p.ldy + row0;
                o[0] = p.acc ? (o[0] + acc0[t]) : acc0[t];
                o[1] = p.acc ? (o[1] + acc1[t]) : acc1[t];
            }
        }
    }
}
template [[host_name("nc_gemv_s8_1")]] kernel void nc_gemv_s8<1>(device const uchar*, device const float*, device float*,
    constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_s8_2")]] kernel void nc_gemv_s8<2>(device const uchar*, device const float*, device float*,
    constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_s8_3")]] kernel void nc_gemv_s8<3>(device const uchar*, device const float*, device float*,
    constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_s8_4")]] kernel void nc_gemv_s8<4>(device const uchar*, device const float*, device float*,
    constant GemvP&, uint2, uint, uint);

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

// out[t,:] = rms( sum_s a_s * st[t,s,:] ) * nw     (D = 3072, 256 threads)
kernel void nc_wide_read_rms(device const float* st [[buffer(0)]], device const float* rl [[buffer(1)]],
                             device const float* nw [[buffer(2)]], device float* out [[buffer(3)]],
                             constant float& eps [[buffer(4)]], constant uint& prebaked [[buffer(5)]],
                             uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const float a0 = prebaked ? rl[0] : nc_sigmoid(rl[0]);
    const float a1 = prebaked ? rl[1] : nc_sigmoid(rl[1]);
    const float a2 = prebaked ? rl[2] : nc_sigmoid(rl[2]);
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
// GGUF prefill: relu2 -> half ONLY (no FWHT, no AH write)
kernel void nc_expert_act_h_norot(device const float* h [[buffer(0)]], device half* a [[buffer(1)]],
                                  uint gid [[thread_position_in_grid]]) {
    const ulong base = ulong(gid) * 4ul;
    const float4 v = *(device const float4*)(h + base);
    *(device half4*)(a + base) = half4(half(nc_relu2(v.x)), half(nc_relu2(v.y)), half(nc_relu2(v.z)), half(nc_relu2(v.w)));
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

// #11505: Patch encoded Pixtral vision embeddings (f32 [n_patch, 3072]) into wide-residual stream Sa [T, 3, 3072].
kernel void nc_embed_patch_img(device const float* src [[buffer(0)]], device const uint* rows [[buffer(1)]],
                               device float* st [[buffer(2)]],
                               uint k [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint row = rows[k];
    device const float* s = src + ulong(k) * 3072u;
    device float* o = st + ulong(row) * 9216u;
    for (uint e = tid; e < 3072u; e += 384u) {
        const float v = s[e];
        o[e] = v;
        o[3072u + e] = v;
        o[6144u + e] = v;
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
                        constant uint& T [[buffer(4)]], constant uint& wconv_f32 [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    if (c >= 16896u) return;
    const uint t0 = gid.y * 128u;
    if (t0 >= T) return;
    float w0, w1, w2, w3;
    if (wconv_f32) {
        device const float* wf = (device const float*)wconv;
        w0 = wf[c * 4 + 0]; w1 = wf[c * 4 + 1]; w2 = wf[c * 4 + 2]; w3 = wf[c * 4 + 3];
    } else {
        device const ushort* wq = (device const ushort*)wconv;
        w0 = as_type<float>(uint(wq[c * 4 + 0]) << 16);
        w1 = as_type<float>(uint(wq[c * 4 + 1]) << 16);
        w2 = as_type<float>(uint(wq[c * 4 + 2]) << 16);
        w3 = as_type<float>(uint(wq[c * 4 + 3]) << 16);
    }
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
template <bool Q8> inline ulong nc_kv_row(uint n) { return Q8 ? ulong(n + n / 16u) : ulong(n) * 2ul; }
template <bool Q8> inline float4 nc_kv4(device const uchar* row, uint n, uint c) {
    if (Q8) return float4(*(device const char4*)(row + c)) * float(((device const half*)(row + n))[c >> 5]);
    return float4(*(device const half4*)(row + 2u * c));
}
template <bool Q8> inline void nc_kv_put(device uchar* row, uint n, uint c, float v) {
    if (!Q8) { ((device half*)row)[c] = half(v); return; }
    const half sc = half(simd_max(fabs(v)) / 127.0f);
    row[c] = as_type<uchar>(char(sc > 0.0h ? clamp(rint(v / float(sc)), -127.0f, 127.0f) : 0.0f));
    if ((c & 31u) == 0u) ((device half*)(row + n))[c >> 5] = sc;
}

// write k, v and indexer key ik = LayerNorm(ikraw) at cache position pos0 + t
template <bool Q8>
kernel void nc_dsa_kv_write(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                            device const float* ikraw [[buffer(2)]], device const float* ikw [[buffer(3)]],
                            device const float* ikb [[buffer(4)]], device uchar* kc [[buffer(5)]],
                            device uchar* vc [[buffer(6)]], device uchar* ikc [[buffer(7)]],
                            constant uint& pos0 [[buffer(8)]], uint t [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const ulong pos = ulong(pos0) + t;
    nc_kv_put<Q8>(kc + pos * nc_kv_row<Q8>(256), 256, tid, k[ulong(t) * 256 + tid]);
    nc_kv_put<Q8>(vc + pos * nc_kv_row<Q8>(256), 256, tid, v[ulong(t) * 256 + tid]);
    float x = (tid < 128u) ? ikraw[ulong(t) * 128 + tid] : 0.0f;
    const float mu = nc_tg_sum(x, sm, tid, 256) * (1.0f / 128.0f);
    const float d = (tid < 128u) ? (x - mu) : 0.0f;
    const float var = nc_tg_sum(d * d, sm, tid, 256) * (1.0f / 128.0f);
    const float r = 1.0f / sqrt(var + 1e-6f);
    if (tid < 128u) nc_kv_put<Q8>(ikc + pos * nc_kv_row<Q8>(128), 128, tid, d * r * ikw[tid] + ikb[tid]);
}
template [[host_name("nc_dsa_kv_write")]] kernel void nc_dsa_kv_write<false>(device const float*, device const float*, device const float*,
    device const float*, device const float*, device uchar*, device uchar*, device uchar*, constant uint&, uint, uint);
template [[host_name("nc_dsa_kv_write_q8")]] kernel void nc_dsa_kv_write<true>(device const float*, device const float*, device const float*,
    device const float*, device const float*, device uchar*, device uchar*, device uchar*, constant uint&, uint, uint);

// scores[q, j] = sum_h w[q,h] * relu(qi[q,h,:] . ik[j,:]),  j in [0, n_q), n_q = pos0 + q + 1.
// grid (ceil(nmax/256), Bq), 256 threads: one key per thread
template <bool Q8>
kernel void nc_dsa_scores(device const float* qi [[buffer(0)]], device const float* wi [[buffer(1)]],
                          device const uchar* ikc [[buffer(2)]], device float* scores [[buffer(3)]],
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
    device const uchar* kr = ikc + ulong(j) * nc_kv_row<Q8>(128);
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (uint c = 0; c < 32u; ++c) {
        const uint b = c * 4u;
        const float4 kv = nc_kv4<Q8>(kr, 128, b);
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
template [[host_name("nc_dsa_scores")]] kernel void nc_dsa_scores<false>(device const float*, device const float*, device const uchar*,
    device float*, constant uint&, constant uint&, constant uint&, uint2, uint);
template [[host_name("nc_dsa_scores_q8")]] kernel void nc_dsa_scores<true>(device const float*, device const float*, device const uchar*,
    device float*, constant uint&, constant uint&, constant uint&, uint2, uint);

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

// ---- Parallel Multi-Threadgroup Exact DSA Top-2048 (P26 #1: 100% bit-exact ascending pos order!) ----
// 32 threadgroups x 256 threads per query scan scores[q, 0..n) in parallel across 32 GPU cores (2 reads vs 5 reads on 1 core).
struct TopkMeta {
    uint b11;
    uint rem11;
    uint b11_cnt;
    atomic_uint gt_cnt;
    atomic_uint eq_cnt;
    uint pad0, pad1, pad2;
};

// Pass 1: Grid (32, bq, 1), 256 threads/TG -> 2048-bin (top 11 bits) parallel histogram
kernel void nc_dsa_topk_p1(device const float* scores [[buffer(0)]], device atomic_uint* ghist [[buffer(1)]],
                           constant uint& pos0 [[buffer(2)]], constant uint& q0 [[buffer(3)]],
                           constant uint& nstride [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint lhist[2048];
    for (uint b = tid; b < 2048u; b += 256u) atomic_store_explicit(&lhist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint q = tg.y;
    const uint n = pos0 + q0 + q + 1u;
    const uint slice = (n + 31u) >> 5;
    const uint beg = tg.x * slice;
    const uint end = min(n, beg + slice);
    device const float* sc = scores + ulong(q) * nstride;
    for (uint j = beg + tid; j < end; j += 256u) {
        const uint b = nc_f2key(sc[j]) >> 21;
        atomic_fetch_add_explicit(&lhist[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint* gh = ghist + ulong(q) * 2048ul;
    for (uint b = tid; b < 2048u; b += 256u) {
        const uint c = atomic_load_explicit(&lhist[b], memory_order_relaxed);
        if (c > 0u) atomic_fetch_add_explicit(&gh[b], c, memory_order_relaxed);
    }
}

// Pass 2: Grid (bq, 1, 1), 256 threads -> parallel 2048-bin prefix sum (zero serial loops!), reset ghist & meta counters
kernel void nc_dsa_topk_p2(device atomic_uint* ghist [[buffer(0)]], device TopkMeta* metas [[buffer(1)]],
                           constant uint& pos0 [[buffer(2)]], constant uint& q0 [[buffer(3)]],
                           uint q [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint sg_tot[8];
    device atomic_uint* gh = ghist + ulong(q) * 2048ul;
    // Thread tid handles 8 contiguous bins in descending order: 2047 - (tid*8 + k)
    uint c8[8];
    uint s8 = 0u;
    const uint base = 2047u - tid * 8u;
#pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; ++k) {
        const uint b = base - k;
        const uint v = atomic_load_explicit(&gh[b], memory_order_relaxed);
        atomic_store_explicit(&gh[b], 0u, memory_order_relaxed);
        c8[k] = v;
        s8 += v;
    }
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint p_inc = simd_prefix_inclusive_sum(s8);
    if (lane == 31u) sg_tot[sg] = p_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u) {
        sg_tot[lane] = simd_prefix_inclusive_sum(sg_tot[lane]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi = p_inc + (sg > 0u ? sg_tot[sg - 1u] : 0u);
    const uint lo = hi - s8;
    const uint n = pos0 + q0 + q + 1u;
    const uint K = min(2048u, n);
    if (lo < K && hi >= K) {
        uint acc = lo;
        uint b_thr = base, b_cnt = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            if (acc + c8[k] >= K) {
                b_thr = base - k;
                b_cnt = c8[k];
                break;
            }
            acc += c8[k];
        }
        metas[q].b11 = b_thr;
        metas[q].rem11 = K - acc;
        metas[q].b11_cnt = b_cnt;
        atomic_store_explicit(&metas[q].gt_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&metas[q].eq_cnt, 0u, memory_order_relaxed);
    }
}

// Pass 3: Grid (32, bq, 1), 256 threads/TG -> parallel filter into GT (<=2048) and EQ (<=8192) candidate buffers
kernel void nc_dsa_topk_p3(device const float* scores [[buffer(0)]], device TopkMeta* metas [[buffer(1)]],
                           device int* gt_idx [[buffer(2)]], device uint* eq_key [[buffer(3)]],
                           device int* eq_idx [[buffer(4)]], constant uint& pos0 [[buffer(5)]],
                           constant uint& q0 [[buffer(6)]], constant uint& nstride [[buffer(7)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint q = tg.y;
    const uint b11_cnt = metas[q].b11_cnt;
    if (b11_cnt > 8192u) return;  // degenerate tie bucket -> Pass 4 falls back cleanly to exact single-TG radix select
    const uint b11 = metas[q].b11;
    const uint n = pos0 + q0 + q + 1u;
    const uint slice = (n + 31u) >> 5;
    const uint beg = tg.x * slice;
    const uint end = min(n, beg + slice);
    device const float* sc = scores + ulong(q) * nstride;

    threadgroup atomic_uint tg_gt, tg_eq;
    threadgroup uint base_gt, base_eq;
    if (tid == 0u) {
        atomic_store_explicit(&tg_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_eq, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint l_gt = 0u, l_eq = 0u;
    for (uint j = beg + tid; j < end; j += 256u) {
        const uint b = nc_f2key(sc[j]) >> 21;
        l_gt += (b > b11);
        l_eq += (b == b11);
    }
    if (l_gt > 0u) atomic_fetch_add_explicit(&tg_gt, l_gt, memory_order_relaxed);
    if (l_eq > 0u) atomic_fetch_add_explicit(&tg_eq, l_eq, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const uint n_gt = atomic_load_explicit(&tg_gt, memory_order_relaxed);
        const uint n_eq = atomic_load_explicit(&tg_eq, memory_order_relaxed);
        base_gt = n_gt ? atomic_fetch_add_explicit(&metas[q].gt_cnt, n_gt, memory_order_relaxed) : 0u;
        base_eq = n_eq ? atomic_fetch_add_explicit(&metas[q].eq_cnt, n_eq, memory_order_relaxed) : 0u;
        atomic_store_explicit(&tg_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_eq, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (l_gt == 0u && l_eq == 0u) return;
    device int* go = gt_idx + ulong(q) * 2048ul;
    device uint* ek = eq_key + ulong(q) * 8192ul;
    device int* ei = eq_idx + ulong(q) * 8192ul;
    for (uint j = beg + tid; j < end; j += 256u) {
        const uint key = nc_f2key(sc[j]);
        const uint b = key >> 21;
        if (b > b11) {
            const uint off = base_gt + atomic_fetch_add_explicit(&tg_gt, 1u, memory_order_relaxed);
            if (off < 2048u) go[off] = int(j);
        } else if (b == b11) {
            const uint off = base_eq + atomic_fetch_add_explicit(&tg_eq, 1u, memory_order_relaxed);
            if (off < 8192u) { ek[off] = key; ei[off] = int(j); }
        }
    }
}

// Pass 4: Grid (bq, 1, 1), 1024 threads -> exact radix select on <=8192 EQ candidates, exact lower-pos tie-break,
// and 2048-element SRAM bitonic sort for 100% bit-identical ascending position order!
kernel void nc_dsa_topk_p4(device const float* scores [[buffer(0)]], device TopkMeta* metas [[buffer(1)]],
                           device const int* gt_idx [[buffer(2)]], device const uint* eq_key [[buffer(3)]],
                           device const int* eq_idx [[buffer(4)]], device int* sel [[buffer(5)]],
                           constant uint& pos0 [[buffer(6)]], constant uint& q0 [[buffer(7)]],
                           constant uint& nstride [[buffer(8)]], uint q [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint shared_thr[4];
    threadgroup uint sg_tot[32];
    threadgroup int s_out[2048];
    const uint gq = q0 + q;
    const uint n = pos0 + gq + 1u;
    const uint K = min(2048u, n);
    device int* o = sel + ulong(gq) * 2048ul;

    if (metas[q].b11_cnt > 8192u) {
        // Exact single-TG fallback for degenerate distributions with >8192 items in the threshold 11-bit bucket
        device const float* sc = scores + ulong(q) * nstride;
        uint prefix = 0u, prefix_mask = 0u, remaining = K;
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
                for (int b = 255; b >= 0; --b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= remaining) { shared_thr[0] = uint(b); shared_thr[1] = remaining - acc; break; }
                    acc += c;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= shared_thr[0] << shift;
            remaining = shared_thr[1];
            prefix_mask |= 255u << shift;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint eq_slots = remaining;
        const uint chunk = (n + 1023u) / 1024u;
        const uint begin = tid * chunk, end = min(n, begin + chunk);
        uint gt_c = 0u, eq_c = 0u;
        for (uint j = begin; j < end; ++j) {
            const uint key = nc_f2key(sc[j]);
            gt_c += key > prefix;
            eq_c += key == prefix;
        }
        const uint eq_inc = nc_tg_scan_inc_1024(eq_c, sg_tot, tid);
        uint eq_before = eq_inc - eq_c;
        const uint take_c = gt_c + min(eq_c, eq_before < eq_slots ? eq_slots - eq_before : 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint out_pos = nc_tg_scan_inc_1024(take_c, sg_tot, tid) - take_c;
        for (uint j = begin; j < end; ++j) {
            const uint key = nc_f2key(sc[j]);
            if (key > prefix || (key == prefix && eq_before < eq_slots)) {
                o[out_pos++] = int(j);
                eq_before += key == prefix;
            }
        }
        return;
    }

    const uint gt_n = atomic_load_explicit(&metas[q].gt_cnt, memory_order_relaxed);
    const uint eq_n = atomic_load_explicit(&metas[q].eq_cnt, memory_order_relaxed);
    const uint rem11 = metas[q].rem11;
    device const int* go = gt_idx + ulong(q) * 2048ul;
    device const uint* ek = eq_key + ulong(q) * 8192ul;
    device const int* ei = eq_idx + ulong(q) * 8192ul;

    // Resolve remaining 21 bits of threshold key over <=8192 EQ candidates (3 parallel passes: bits 20..16, 15..8, 7..0)
    uint prefix = metas[q].b11 << 21;
    uint prefix_mask = 0xFFE00000u;
    uint remaining = rem11;
    if (remaining > 0u) {
        const uint shifts[3] = {16u, 8u, 0u};
        const uint masks[3]  = {31u, 255u, 255u};
        const uint nbins[3]  = {32u, 256u, 256u};
        for (int pass = 0; pass < 3; ++pass) {
            const uint sh = shifts[pass], msk = masks[pass], nb = nbins[pass];
            if (tid < nb) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < eq_n; i += 1024u) {
                const uint key = ek[i];
                if ((key & prefix_mask) == prefix) atomic_fetch_add_explicit(&hist[(key >> sh) & msk], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Parallel 256-bin descending prefix sum (zero serial loops!)
            uint c_val = 0u, inc = 0u;
            const uint sg = tid >> 5, lane = tid & 31u;
            if (tid < 256u) {
                c_val = (tid < nb) ? atomic_load_explicit(&hist[nb - 1u - tid], memory_order_relaxed) : 0u;
                inc = simd_prefix_inclusive_sum(c_val);
                if (lane == 31u) sg_tot[sg] = inc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane < 8u) sg_tot[lane] = simd_prefix_inclusive_sum(sg_tot[lane]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < nb) {
                const uint hi = inc + (sg > 0u ? sg_tot[sg - 1u] : 0u);
                const uint lo = hi - c_val;
                if (lo < remaining && hi >= remaining) {
                    shared_thr[0] = nb - 1u - tid;
                    shared_thr[1] = remaining - lo;
                    shared_thr[2] = c_val;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix |= shared_thr[0] << sh;
            remaining = shared_thr[1];
            prefix_mask |= msk << sh;
        }
    } else {
        if (tid == 0u) shared_thr[2] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint eq_slots = remaining;
    const uint tie_tot = shared_thr[2];
    // If more candidates tie at exact 32-bit key `prefix` than `eq_slots`, pick the `eq_slots` with SMALLEST position `j`
    uint j_thr = 0xFFFFFFFFu;
    if (tie_tot > eq_slots && eq_slots > 0u) {
        uint jp = 0u, jmask = 0u, jrem = eq_slots;
        for (int pass = 0; pass < 3; ++pass) {
            const uint sh = 16u - 8u * uint(pass);  // supports positions up to 16M
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < eq_n; i += 1024u) {
                if (ek[i] == prefix) {
                    const uint jj = uint(ei[i]);
                    if ((jj & jmask) == jp) atomic_fetch_add_explicit(&hist[(jj >> sh) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint c_val = 0u, inc = 0u;
            const uint sg = tid >> 5, lane = tid & 31u;
            if (tid < 256u) {
                c_val = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                inc = simd_prefix_inclusive_sum(c_val);
                if (lane == 31u) sg_tot[sg] = inc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane < 8u) sg_tot[lane] = simd_prefix_inclusive_sum(sg_tot[lane]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 256u) {
                const uint hi = inc + (sg > 0u ? sg_tot[sg - 1u] : 0u);
                const uint lo = hi - c_val;
                if (lo < jrem && hi >= jrem) {
                    shared_thr[0] = tid;
                    shared_thr[1] = jrem - lo;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            jp |= shared_thr[0] << sh;
            jrem = shared_thr[1];
            jmask |= 255u << sh;
        }
        j_thr = jp;  // all positions j are unique, so j <= j_thr selects the exact `eq_slots` smallest positions!
    }

    // Gather exact 2048 indices into s_out[0..2047]
    for (uint i = tid; i < 2048u; i += 1024u) s_out[i] = (i < gt_n) ? go[i] : 0x7FFFFFFF;
    if (tid == 0u) atomic_store_explicit(&hist[0], gt_n, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rem11 > 0u) {
        for (uint i = tid; i < eq_n; i += 1024u) {
            const uint key = ek[i];
            if (key > prefix || (key == prefix && uint(ei[i]) <= j_thr)) {
                const uint dst = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                if (dst < 2048u) s_out[dst] = ei[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2048-element ascending bitonic sort in threadgroup SRAM (1024 threads):
    // All steps with stride <= 32 stay within each 32-lane simdgroup's 64-element slice -> simdgroup_barrier only (cuts 66 -> 20 TG barriers!)
    for (uint sz = 2u; sz <= 64u; sz <<= 1) {
        for (uint stride = sz >> 1; stride > 0u; stride >>= 1) {
            const uint block = tid / stride;
            const uint i0 = block * (stride << 1) + (tid & (stride - 1u));
            const uint i1 = i0 + stride;
            const bool asc = (i0 & sz) == 0u;
            const int a = s_out[i0], b = s_out[i1];
            if (asc ? (a > b) : (a < b)) { s_out[i0] = b; s_out[i1] = a; }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint sz = 128u; sz <= 2048u; sz <<= 1) {
        for (uint stride = sz >> 1; stride >= 64u; stride >>= 1) {
            const uint block = tid / stride;
            const uint i0 = block * (stride << 1) + (tid & (stride - 1u));
            const uint i1 = i0 + stride;
            const bool asc = (i0 & sz) == 0u;
            const int a = s_out[i0], b = s_out[i1];
            if (asc ? (a > b) : (a < b)) { s_out[i0] = b; s_out[i1] = a; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint stride = 32u; stride > 0u; stride >>= 1) {
            const uint block = tid / stride;
            const uint i0 = block * (stride << 1) + (tid & (stride - 1u));
            const uint i1 = i0 + stride;
            const bool asc = (i0 & sz) == 0u;
            const int a = s_out[i0], b = s_out[i1];
            if (asc ? (a > b) : (a < b)) { s_out[i0] = b; s_out[i1] = a; }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sz < 2048u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < K; i += 1024u) o[i] = s_out[i];
}

// attention for one query token per threadgroup; 16 simdgroups = 16 query heads share K,V.
// If n <= 2048: keys 0..n-1; otherwise the 2048 selected keys. q [T,4096] fp32, out [T,4096] fp32
template <bool Q8>
kernel void nc_dsa_attn(device const float* q [[buffer(0)]], device const uchar* kc [[buffer(1)]],
                        device const uchar* vc [[buffer(2)]], device const int* sel [[buffer(3)]],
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
            device const uchar* kr = kc + ulong(kj) * nc_kv_row<Q8>(256);
            const float4 k0 = nc_kv4<Q8>(kr, 256, lane * 8), k1 = nc_kv4<Q8>(kr, 256, lane * 8 + 4);
            dd[g] = qv[0] * k0.x + qv[1] * k0.y + qv[2] * k0.z + qv[3] * k0.w + qv[4] * k1.x + qv[5] * k1.y + qv[6] * k1.z + qv[7] * k1.w;
            device const uchar* vr = vc + ulong(kj) * nc_kv_row<Q8>(256);
            v0[g] = nc_kv4<Q8>(vr, 256, lane * 8);
            v1[g] = nc_kv4<Q8>(vr, 256, lane * 8 + 4);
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
template [[host_name("nc_dsa_attn")]] kernel void nc_dsa_attn<false>(device const float*, device const uchar*, device const uchar*,
    device const int*, device float*, constant uint&, uint, uint, uint);
template [[host_name("nc_dsa_attn_q8")]] kernel void nc_dsa_attn<true>(device const float*, device const uchar*, device const uchar*,
    device const int*, device float*, constant uint&, uint, uint, uint);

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
        if (code == NC_S4) {
            device const uchar* b0 = rp + ulong(sb) * 134ul;
            const float s0 = float(as_type<half>(*(device const ushort*)b0)) * (float(b0[2 + (lane >> 3)]) * (1.0f / 255.0f));
            const uint v0 = nc_ld32(b0 + 6 + (lane << 2));
            const float4 q0e = float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q0o = float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            device const float4* xp = (device const float4*)(xs + sb * 256u + lane * 8u);
            const float4 a = xp[0], b = xp[1];
            const float4 xe = float4(a.x, a.z, b.x, b.z);
            const float4 xo = float4(a.y, a.w, b.y, b.w);
            acc = fma(s0, dot(q0e, xe) + dot(q0o, xo), acc);
        } else {
            float w[8];
            const float sc = nc_dec8t<code>(rp, sp, sb, lane, e8p, w);
            device const float4* xp = (device const float4*)(xs + sb * 256u + lane * 8u);
            const float4 a = xp[0], b = xp[1];
            acc = fma(sc, dot(float4(w[0], w[1], w[2], w[3]), a) + dot(float4(w[4], w[5], w[6], w[7]), b), acc);
        }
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
        if (code == NC_S4) {
            device const uchar* b0 = rp + ulong(sb) * 134ul;
            device const uchar* b1 = rp + rb + ulong(sb) * 134ul;
            const float s0 = float(as_type<half>(*(device const ushort*)b0)) * (float(b0[2 + (lane >> 3)]) * (1.0f / 255.0f));
            const float s1 = float(as_type<half>(*(device const ushort*)b1)) * (float(b1[2 + (lane >> 3)]) * (1.0f / 255.0f));
            const uint v0 = nc_ld32(b0 + 6 + (lane << 2));
            const uint v1 = nc_ld32(b1 + 6 + (lane << 2));
            const float4 q0e = float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q0o = float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1e = float4(as_type<uchar4>(v1 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1o = float4(as_type<uchar4>((v1 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            device const float4* xp = (device const float4*)(xs + sb * 256u + lane * 8u);
            const float4 a = xp[0], b = xp[1];
            const float4 xe = float4(a.x, a.z, b.x, b.z);
            const float4 xo = float4(a.y, a.w, b.y, b.w);
            acc.x = fma(s0, dot(q0e, xe) + dot(q0o, xo), acc.x);
            acc.y = fma(s1, dot(q1e, xe) + dot(q1o, xo), acc.y);
        } else {
            device const float4* xp = (device const float4*)(xs + sb * 256u + lane * 8u);
            const float4 a = xp[0], b = xp[1];
            float w[8];
            const float s0 = nc_dec8t<code>(rp, sp, sb, lane, e8p, w);
            acc.x = fma(s0, dot(float4(w[0], w[1], w[2], w[3]), a) + dot(float4(w[4], w[5], w[6], w[7]), b), acc.x);
            const float s1 = nc_dec8t<code>(rp + rb, sp + sbytes, sb, lane, e8p, w);
            acc.y = fma(s1, dot(float4(w[0], w[1], w[2], w[3]), a) + dot(float4(w[4], w[5], w[6], w[7]), b), acc.y);
        }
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
        const uint row0 = ((tgid - p.nrouted) * 4u + sg) * 2u;
        if (row0 >= p.sh_rows) return;
        float a0[2] = {0.0f, 0.0f}, a1[2] = {0.0f, 0.0f};
        if (p.T == 1u) nc_row_dot2_n<1>(p.sh_code, shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);
        else nc_row_dot2_n<2>(p.sh_code, shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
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
        if (code == NC_S4) {
            device const uchar* b0 = rp + ulong(sb) * 134ul;
            device const uchar* b1 = rp + rb + ulong(sb) * 134ul;
            const float s0 = float(as_type<half>(*(device const ushort*)b0)) * (float(b0[2 + (lane >> 3)]) * (1.0f / 255.0f));
            const float s1 = float(as_type<half>(*(device const ushort*)b1)) * (float(b1[2 + (lane >> 3)]) * (1.0f / 255.0f));
            const uint v0 = nc_ld32(b0 + 6 + (lane << 2));
            const uint v1 = nc_ld32(b1 + 6 + (lane << 2));
            const float4 q0e = float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q0o = float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1e = float4(as_type<uchar4>(v1 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1o = float4(as_type<uchar4>((v1 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            for (uint c = 0u; c < CNT; ++c) {
                device const float4* xp = (device const float4*)(xbase + ulong(xidx[c]) * xstride + sb * 256u + lane * 8u);
                const float4 a = xp[0], b = xp[1];
                const float4 xe = float4(a.x, a.z, b.x, b.z);
                const float4 xo = float4(a.y, a.w, b.y, b.w);
                acc0[c] = fma(s0, dot(q0e, xe) + dot(q0o, xo), acc0[c]);
                acc1[c] = fma(s1, dot(q1e, xe) + dot(q1o, xo), acc1[c]);
            }
        } else {
            float4 xa[CNT], xb[CNT];
#pragma clang loop unroll(full)
            for (uint c = 0u; c < CNT; ++c) {
                device const float4* xp = (device const float4*)(xbase + ulong(xidx[c]) * xstride + sb * 256u + lane * 8u);
                xa[c] = xp[0]; xb[c] = xp[1];
            }
            float w[8];
            const float s0 = nc_dec8t<code>(rp, sp, sb, lane, e8p, w);
            const float4 w0a = float4(w[0], w[1], w[2], w[3]), w0b = float4(w[4], w[5], w[6], w[7]);
#pragma clang loop unroll(full)
            for (uint c = 0u; c < CNT; ++c) acc0[c] = fma(s0, dot(w0a, xa[c]) + dot(w0b, xb[c]), acc0[c]);
            const float s1 = nc_dec8t<code>(rp + rb, sp + sbytes, sb, lane, e8p, w);
            const float4 w1a = float4(w[0], w[1], w[2], w[3]), w1b = float4(w[4], w[5], w[6], w[7]);
#pragma clang loop unroll(full)
            for (uint c = 0u; c < CNT; ++c) acc1[c] = fma(s1, dot(w1a, xa[c]) + dot(w1b, xb[c]), acc1[c]);
        }
    }
}

template <uint code, uint CNT>
inline void nc_dot4_multi_k(device const uchar* rp, device const uchar* sp, ulong rb, uint sbytes, uint nsb,
                            device const float* xbase, uint xstride, const thread uint* xidx,
                            uint lane, device const uchar* e8p, thread float* acc0, thread float* acc1,
                            thread float* acc2, thread float* acc3) {
    for (uint c = 0u; c < CNT; ++c) { acc0[c] = 0.0f; acc1[c] = 0.0f; acc2[c] = 0.0f; acc3[c] = 0.0f; }
    for (uint sb = 0u; sb < nsb; ++sb) {
        if (code == NC_S4) {
            device const uchar* b0 = rp + ulong(sb) * 134ul;
            device const uchar* b1 = b0 + rb;
            device const uchar* b2 = b1 + rb;
            device const uchar* b3 = b2 + rb;
            const uint su = 2u + (lane >> 3);
            const float s0 = float(as_type<half>(*(device const ushort*)b0)) * (float(b0[su]) * (1.0f / 255.0f));
            const float s1 = float(as_type<half>(*(device const ushort*)b1)) * (float(b1[su]) * (1.0f / 255.0f));
            const float s2 = float(as_type<half>(*(device const ushort*)b2)) * (float(b2[su]) * (1.0f / 255.0f));
            const float s3 = float(as_type<half>(*(device const ushort*)b3)) * (float(b3[su]) * (1.0f / 255.0f));
            const uint po = 6u + (lane << 2);
            const uint v0 = nc_ld32(b0 + po), v1 = nc_ld32(b1 + po), v2 = nc_ld32(b2 + po), v3 = nc_ld32(b3 + po);
            const float4 q0e = float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q0o = float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1e = float4(as_type<uchar4>(v1 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q1o = float4(as_type<uchar4>((v1 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q2e = float4(as_type<uchar4>(v2 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q2o = float4(as_type<uchar4>((v2 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q3e = float4(as_type<uchar4>(v3 & 0x0F0F0F0Fu)) - float4(7.5f);
            const float4 q3o = float4(as_type<uchar4>((v3 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
            for (uint c = 0u; c < CNT; ++c) {
                device const float4* xp = (device const float4*)(xbase + ulong(xidx[c]) * xstride + sb * 256u + lane * 8u);
                const float4 a = xp[0], b = xp[1];
                const float4 xe = float4(a.x, a.z, b.x, b.z);
                const float4 xo = float4(a.y, a.w, b.y, b.w);
                acc0[c] = fma(s0, dot(q0e, xe) + dot(q0o, xo), acc0[c]);
                acc1[c] = fma(s1, dot(q1e, xe) + dot(q1o, xo), acc1[c]);
                acc2[c] = fma(s2, dot(q2e, xe) + dot(q2o, xo), acc2[c]);
                acc3[c] = fma(s3, dot(q3e, xe) + dot(q3o, xo), acc3[c]);
            }
        } else {
            float4 xa[CNT], xb[CNT];
#pragma clang loop unroll(full)
            for (uint c = 0u; c < CNT; ++c) {
                device const float4* xp = (device const float4*)(xbase + ulong(xidx[c]) * xstride + sb * 256u + lane * 8u);
                xa[c] = xp[0]; xb[c] = xp[1];
            }
            float w[8];
            {
                const float s0 = nc_dec8t<code>(rp, sp, sb, lane, e8p, w);
                const float4 wa = float4(w[0], w[1], w[2], w[3]), wb = float4(w[4], w[5], w[6], w[7]);
#pragma clang loop unroll(full)
                for (uint c = 0u; c < CNT; ++c) acc0[c] = fma(s0, dot(wa, xa[c]) + dot(wb, xb[c]), acc0[c]);
            }
            {
                const float s1 = nc_dec8t<code>(rp + rb, sp + sbytes, sb, lane, e8p, w);
                const float4 wa = float4(w[0], w[1], w[2], w[3]), wb = float4(w[4], w[5], w[6], w[7]);
#pragma clang loop unroll(full)
                for (uint c = 0u; c < CNT; ++c) acc1[c] = fma(s1, dot(wa, xa[c]) + dot(wb, xb[c]), acc1[c]);
            }
            {
                const float s2 = nc_dec8t<code>(rp + 2ul * rb, sp + 2u * sbytes, sb, lane, e8p, w);
                const float4 wa = float4(w[0], w[1], w[2], w[3]), wb = float4(w[4], w[5], w[6], w[7]);
#pragma clang loop unroll(full)
                for (uint c = 0u; c < CNT; ++c) acc2[c] = fma(s2, dot(wa, xa[c]) + dot(wb, xb[c]), acc2[c]);
            }
            {
                const float s3 = nc_dec8t<code>(rp + 3ul * rb, sp + 3u * sbytes, sb, lane, e8p, w);
                const float4 wa = float4(w[0], w[1], w[2], w[3]), wb = float4(w[4], w[5], w[6], w[7]);
#pragma clang loop unroll(full)
                for (uint c = 0u; c < CNT; ++c) acc3[c] = fma(s3, dot(wa, xa[c]) + dot(wb, xb[c]), acc3[c]);
            }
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

template <uint code>
inline void nc_dot4_multi_t(device const uchar* rp, device const uchar* sp, ulong rb, uint sbytes, uint nsb,
                            device const float* xbase, uint xstride, uint cnt, const thread uint* xidx,
                            uint lane, device const uchar* e8p, thread float* acc0, thread float* acc1,
                            thread float* acc2, thread float* acc3) {
    if (cnt == 1u) nc_dot4_multi_k<code, 1u>(rp, sp, rb, sbytes, nsb, xbase, xstride, xidx, lane, e8p, acc0, acc1, acc2, acc3);
    else if (cnt == 2u) nc_dot4_multi_k<code, 2u>(rp, sp, rb, sbytes, nsb, xbase, xstride, xidx, lane, e8p, acc0, acc1, acc2, acc3);
    else if (cnt == 3u) nc_dot4_multi_k<code, 3u>(rp, sp, rb, sbytes, nsb, xbase, xstride, xidx, lane, e8p, acc0, acc1, acc2, acc3);
    else nc_dot4_multi_k<code, 4u>(rp, sp, rb, sbytes, nsb, xbase, xstride, xidx, lane, e8p, acc0, acc1, acc2, acc3);
}

// Fused deduplicated routed + shared MoE for T in {2, 3, 4} (verify).
// Each unique expert's weights are read ONCE for all tokens (1..4) that routed to it.
// p.R = 4 (stage 1: 16 rows/TG) or p.R = 2 (stage 2: 8 rows/TG).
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
    const uint R = (p.R == 4u) ? 4u : 2u;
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
    if (R == 4u) {
        float acc0[4], acc1[4], acc2[4], acc3[4];
        NC_FOR_EXP_CODE(code, nc_dot4_multi_t<NCC>(rp, sp, rb, K >> 5, K >> 8, xbase, K, grp.count, xidx, lane, e8p, acc0, acc1, acc2, acc3);)
        for (uint c = 0u; c < grp.count; ++c) {
            const float v0 = simd_sum(acc0[c]), v1 = simd_sum(acc1[c]), v2 = simd_sum(acc2[c]), v3 = simd_sum(acc3[c]);
            if (lane == 0u) {
                const ulong o = ulong(qidx[c]) * rows + row0;
                y[o] = v0; y[o + 1u] = v1; y[o + 2u] = v2; y[o + 3u] = v3;
            }
        }
        return;
    }
    float acc0[4], acc1[4];
    NC_FOR_EXP_CODE(code, nc_dot2_multi_t<NCC>(rp, sp, rb, K >> 5, K >> 8, xbase, K, grp.count, xidx, lane, e8p, acc0, acc1);)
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

// z[t,:] = rms( sum_j w[t,j] * yq[t*10+j, :] ) * lnorm  (768) ; one TG (768 threads) per token
kernel void nc_moe_combine(device const float* yq [[buffer(0)]], device const float* w [[buffer(1)]],
                           device float* z [[buffer(2)]], constant float& eps [[buffer(3)]],
                           device const float* lnorm [[buffer(4)]],
                           uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[32];
    float s = 0.0f;
    for (int j = 0; j < 10; ++j) s += w[t * 10 + j] * yq[(ulong(t) * 10 + j) * 768 + tid];
    const float ss = nc_tg_sum(s * s, sm, tid, 768);
    z[ulong(t) * 768 + tid] = s / sqrt(ss * (1.0f / 768.0f) + eps) * lnorm[tid];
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
// Dedicated zero-switch F32/BF16 GEMM (BM=64, BN=64, BK=64) for small prefill projections (wdecay, wbeta)
kernel void nc_gemm_f32_64(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                           device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int BM = 64, BK = 64, AST = 72, MI = 4;
    threadgroup half As[BM * AST];
    threadgroup half Bs[BK * 72];
    const uint m0 = tg.y * 64u;
    const uint nq = min(64u, p.M - m0);
    const uint row0 = tg.x * 64u;
    simdgroup_float8x8 c[MI][4];
    for (int i = 0; i < MI; ++i)
        for (int j = 0; j < 4; ++j) c[i][j] = simdgroup_float8x8(0.0f);
    const uint mh = sg >> 1, nh = sg & 1u;
    const bool is_bf16 = (p.code == NC_BF16);
    device const float* Wf = (device const float*)W;
    device const ushort* Wb = (device const ushort*)W;
    for (uint kb = 0u; kb < p.K; kb += 64u) {
        for (uint i = 0u; i < 4u; ++i) {
            const uint ci = tid + i * 128u;
            const uint r = ci >> 3, cc = ci & 7u;
            const uint row = row0 + r;
            float4 v0 = float4(0.0f), v1 = float4(0.0f);
            if (row < p.rows) {
                if (is_bf16) {
                    device const ushort4* wp = (device const ushort4*)(Wb + ulong(row) * p.K + kb + cc * 8u);
                    const ushort4 b0 = wp[0], b1 = wp[1];
                    v0 = float4(as_type<float>(uint(b0.x) << 16), as_type<float>(uint(b0.y) << 16),
                                as_type<float>(uint(b0.z) << 16), as_type<float>(uint(b0.w) << 16));
                    v1 = float4(as_type<float>(uint(b1.x) << 16), as_type<float>(uint(b1.y) << 16),
                                as_type<float>(uint(b1.z) << 16), as_type<float>(uint(b1.w) << 16));
                } else {
                    device const float4* wp = (device const float4*)(Wf + ulong(row) * p.K + kb + cc * 8u);
                    v0 = wp[0]; v1 = wp[1];
                }
            }
            threadgroup half* d = Bs + (cc * 8u) * 72u + r;
            d[0 * 72] = half(v0.x); d[1 * 72] = half(v0.y); d[2 * 72] = half(v0.z); d[3 * 72] = half(v0.w);
            d[4 * 72] = half(v1.x); d[5 * 72] = half(v1.y); d[6 * 72] = half(v1.z); d[7 * 72] = half(v1.w);
        }
        for (uint i = 0u; i < 8u; ++i) {
            const uint ai = tid + i * 128u;
            const uint tk = ai >> 4, c4 = ai & 15u;
            float4 v = float4(0.0f);
            if (tk < nq) v = *(device const float4*)(x + ulong(m0 + tk) * p.ldx + kb + c4 * 4u);
            *(threadgroup half4*)(As + tk * AST + c4 * 4u) = half4(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ks = 0u; ks < 8u; ++ks) {
            const uint kk = ks * 8u;
            simdgroup_half8x8 b[4];
            for (int j = 0; j < 4; ++j) simdgroup_load(b[j], Bs + kk * 72u + nh * 32u + j * 8u, 72);
            for (int i = 0; i < MI; ++i) {
                simdgroup_half8x8 a;
                simdgroup_load(a, As + (mh * 32u + i * 8u) * AST + kk, AST);
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(c[i][j], a, b[j], c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* Cs = (threadgroup float*)As;
    for (int pass = 0; pass < 2; ++pass) {
        if (int(mh) == pass) {
            for (int i = 0; i < MI; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_store(c[i][j], Cs + (i * 8u) * 68u + nh * 32u + j * 8u, 68);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            const uint tl = idx >> 6, col = idx & 63u;
            const uint tk = uint(pass) * 32u + tl;
            const uint row = row0 + col;
            if (tk < nq && row < p.rows) {
                device float* o = y + ulong(m0 + tk) * p.ldy + row;
                const float v = Cs[tl * 68u + col];
                *o = p.acc ? (*o + v) : v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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

// out[t,:] = rms( sum_s a_s st[t,s,:] ) * nw ;  outh = fwht128(out) when want_h.  256 threads / token
kernel void nc_read_rms2(device const float* st [[buffer(0)]], device const float* rl [[buffer(1)]],
                         device const float* nw [[buffer(2)]], device float* out [[buffer(3)]],
                         device float* outh [[buffer(4)]], constant float& eps [[buffer(5)]],
                         constant uint& want_h [[buffer(6)]], constant uint& prebaked [[buffer(7)]],
                         uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8];
    const float a0 = prebaked ? rl[0] : nc_sigmoid(rl[0]);
    const float a1 = prebaked ? rl[1] : nc_sigmoid(rl[1]);
    const float a2 = prebaked ? rl[2] : nc_sigmoid(rl[2]);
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
                          constant uint& prebaked [[buffer(16)]],
                          uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sm[8];
    threadgroup float sm3[8];
    float w[3], g[3], a[3], a3[3] = {0.0f, 0.0f, 0.0f};
    for (int s = 0; s < 3; ++s) {
        w[s] = prebaked ? wl[s] : (2.0f * nc_sigmoid(wl[s]));
        g[s] = prebaked ? rt[s] : (1.0f - 0.1f * nc_sigmoid(-rt[s]));
        a[s] = prebaked ? rl2[s] : nc_sigmoid(rl2[s]);
        if (has3) a3[s] = prebaked ? rl3[s] : nc_sigmoid(rl3[s]);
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
        if (!prebaked) *(device float4*)(XH + ulong(t) * 3072 + e) = nc_fwht128_sg(y, lane);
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
                        constant uint& li [[buffer(12)]], constant uint& wconv_f32 [[buffer(13)]],
                        uint h [[threadgroup_position_in_grid]],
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
        if (wconv_f32) {
            device const float* wf = (device const float*)wconv;
            w0 = wf[chan * 4 + 0]; w1 = wf[chan * 4 + 1]; w2 = wf[chan * 4 + 2]; w3 = wf[chan * 4 + 3];
        } else {
            device const ushort* wq = (device const ushort*)wconv;
            w0 = as_type<float>(uint(wq[chan * 4 + 0]) << 16);
            w1 = as_type<float>(uint(wq[chan * 4 + 1]) << 16);
            w2 = as_type<float>(uint(wq[chan * 4 + 2]) << 16);
            w3 = as_type<float>(uint(wq[chan * 4 + 3]) << 16);
        }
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

// ---- split-key decode attention (16 heads x nsplit key ranges) with cooperative BK=16 SRAM K/V staging ----
template <bool Q8>
kernel void nc_dsa_attn_part(device const float* q [[buffer(0)]], device const uchar* kc [[buffer(1)]],
                             device const uchar* vc [[buffer(2)]], device const int* sel [[buffer(3)]],
                             device float* part_acc [[buffer(4)]], device float* part_ml [[buffer(5)]],
                             constant uint& pos0 [[buffer(6)]], constant uint& nsplit [[buffer(7)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BK = 16u;
    const uint t = tg.x, sp = tg.y, h = sg;
    const uint n = pos0 + t + 1u;
    const bool use_sel = n > 2048u;
    const uint cnt = use_sel ? 2048u : n;
    const uint lo = (sp * cnt) / nsplit, hi = ((sp + 1u) * cnt) / nsplit;
    const float4 qa = *(device const float4*)(q + ulong(t) * 4096 + h * 256 + lane * 4) * 0.0625f;
    const float4 qb = *(device const float4*)(q + ulong(t) * 4096 + h * 256 + 128 + lane * 4) * 0.0625f;
    float m = -INFINITY, l = 0.0f;
    float4 acc_a = float4(0.0f), acc_b = float4(0.0f);
    threadgroup half sm_k[BK][256];
    threadgroup half sm_v[BK][256];
    const uint ld_r = tid >> 5;
    const uint ld_c = (tid & 31u) * 4u;
    for (uint base = lo; base < hi; base += BK) {
        const uint count = min(BK, hi - base);
        if (ld_r < count) {
            const uint kj = use_sel ? uint(sel[ulong(t) * 2048 + base + ld_r]) : (base + ld_r);
            device const uchar* kr = kc + ulong(kj) * nc_kv_row<Q8>(256);
            device const uchar* vr = vc + ulong(kj) * nc_kv_row<Q8>(256);
            *(threadgroup half4*)(&sm_k[ld_r][ld_c]) = half4(nc_kv4<Q8>(kr, 256, ld_c));
            *(threadgroup half4*)(&sm_k[ld_r][128u + ld_c]) = half4(nc_kv4<Q8>(kr, 256, 128u + ld_c));
            *(threadgroup half4*)(&sm_v[ld_r][ld_c]) = half4(nc_kv4<Q8>(vr, 256, ld_c));
            *(threadgroup half4*)(&sm_v[ld_r][128u + ld_c]) = half4(nc_kv4<Q8>(vr, 256, 128u + ld_c));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < count; ++r) {
            const float4 ka = float4(*(threadgroup const half4*)(&sm_k[r][lane * 4u]));
            const float4 kb = float4(*(threadgroup const half4*)(&sm_k[r][128u + lane * 4u]));
            const float d = simd_sum(dot(qa, ka) + dot(qb, kb));
            const float mn = max(m, d);
            const float corr = (m == -INFINITY) ? 0.0f : exp(m - mn);
            const float p = exp(d - mn);
            l = l * corr + p;
            const float4 va = float4(*(threadgroup const half4*)(&sm_v[r][lane * 4u]));
            const float4 vb = float4(*(threadgroup const half4*)(&sm_v[r][128u + lane * 4u]));
            acc_a = acc_a * corr + p * va;
            acc_b = acc_b * corr + p * vb;
            m = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const ulong base = (ulong(t) * nsplit + sp) * 16 + h;
    *(device float4*)(part_acc + base * 256 + lane * 4) = acc_a;
    *(device float4*)(part_acc + base * 256 + 128 + lane * 4) = acc_b;
    if (lane == 0u) {
        part_ml[base * 2] = m;
        part_ml[base * 2 + 1] = l;
    }
}

template [[host_name("nc_dsa_attn_part")]] kernel void nc_dsa_attn_part<false>(device const float*, device const uchar*, device const uchar*,
    device const int*, device float*, device float*, constant uint&, constant uint&, uint2, uint, uint, uint);
template [[host_name("nc_dsa_attn_part_q8")]] kernel void nc_dsa_attn_part<true>(device const float*, device const uchar*, device const uchar*,
    device const int*, device float*, device float*, constant uint&, constant uint&, uint2, uint, uint, uint);

kernel void nc_dsa_attn_merge(device const float* part_acc [[buffer(0)]], device const float* part_ml [[buffer(1)]],
                              device float* att [[buffer(2)]], device float* atth [[buffer(3)]],
                              constant uint& nsplit [[buffer(4)]], constant uint& want_h [[buffer(5)]],
                              uint t [[threadgroup_position_in_grid]],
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
    if (want_h) {
        *(device float4*)(atth + o + lane * 4) = nc_fwht128_sg(a, lane);
        *(device float4*)(atth + o + 128 + lane * 4) = nc_fwht128_sg(b, lane);
    }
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
    const uint row0 = ((tg.x - jb.tile0) * 4u + sg) * 2u;
    if (row0 >= jb.rows) return;
    device const float* x = jb.xsel ? x1 : x0;
    const uint ldx = jb.xsel ? p.ldx1 : p.ldx0;
    device const uchar* base = W + (ulong(jb.w_hi) << 32 | ulong(jb.w_lo));
    const uint t0 = tg.y * NT;
    if (row0 + 1u < jb.rows) {
        float acc0[NT], acc1[NT];
        for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        NC_FOR_TRUNK_CODE(jb.code, nc_row_dot2_t<NCC, NT>(base, row0, jb.rows, jb.K, e8p, lane, int(p.M), x, ldx, t0, acc0, acc1);)
        for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
        if (lane == 0u) {
            for (int t = 0; t < NT; ++t) {
                if (t0 + uint(t) < p.M) {
                    const ulong o = ulong(t0 + t) * jb.ldy + jb.y_off + row0;
                    y[o] = acc0[t];
                    y[o + 1u] = acc1[t];
                }
            }
        }
    } else {
        float acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        NC_FOR_TRUNK_CODE(jb.code, nc_row_dot_t<NCC, NT>(base, row0, jb.rows, jb.K, e8p, lane, int(p.M), x, ldx, t0, acc);)
        for (int t = 0; t < NT; ++t) acc[t] = simd_sum(acc[t]);
        if (lane == 0u)
            for (int t = 0; t < NT; ++t)
                if (t0 + uint(t) < p.M) y[ulong(t0 + t) * jb.ldy + jb.y_off + row0] = acc[t];
    }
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

// Fused router + optional latent FWHT-128 + O(1) small-batch expert deduplication for T in {2, 3, 4} (1 TG, 256 threads)
kernel void nc_route2_dedup(device const float* rl [[buffer(0)]], device const float* bias [[buffer(1)]],
                            device int* idx [[buffer(2)]], device float* wout [[buffer(3)]],
                            constant float& rscale [[buffer(4)]], device const float* zin [[buffer(5)]],
                            device float* zinh [[buffer(6)]], constant uint& fixexp [[buffer(7)]],
                            device SmallExpGroup* groups [[buffer(8)]], device uint* meta [[buffer(9)]],
                            constant uint& T [[buffer(10)]], constant uint& want_h [[buffer(11)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup int s_idx[40];
    threadgroup float s_w[40];
    threadgroup short slot_of[512];

    for (uint i = tid; i < 512u; i += 256u) slot_of[i] = -1;

    // Simdgroups 0..T-1 route tokens 0..T-1 in parallel (no barriers in top-10 loop)
    if (sg < T) {
        const uint t = sg;
        float sv[16], sel[16];
        for (uint i = 0u; i < 16u; ++i) {
            const uint e = lane * 16u + i;
            sv[i] = nc_sigmoid(rl[ulong(t) * 512ul + e]);
            sel[i] = sv[i] + bias[e];
        }
        uint taken = 0u;
        for (int r = 0; r < 10; ++r) {
            float lm = -INFINITY, lsv = 0.0f;
            int li = -1;
            for (uint i = 0u; i < 16u; ++i)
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
                s_idx[t * 10u + uint(r)] = (fixexp == 1u) ? r : (fixexp == 2u) ? 0 : int(gi);
                s_w[t * 10u + uint(r)] = lsv;
            }
        }
    }

    // All 8 simdgroups cooperatively rotate T * 6 blocks of 128 floats (zin -> zinh) when FWHT is needed
    if (want_h) {
        for (uint blk = sg; blk < T * 6u; blk += 8u) {
            const ulong o = ulong(blk) * 128ul + lane * 4u;
            *(device float4*)(zinh + o) = nc_fwht128_sg(*(device const float4*)(zin + o), lane);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simdgroups 0..T-1 write normalized weights + idx in parallel (lane 0..9)
    if (sg < T) {
        const uint t = sg;
        const float wv = (lane < 10u) ? s_w[t * 10u + lane] : 0.0f;
        const float sum = max(simd_sum(wv), 1e-20f);
        if (lane < 10u) {
            idx[t * 10u + lane] = s_idx[t * 10u + lane];
            wout[t * 10u + lane] = wv / sum * rscale;
        }
    }

    // Thread 0 performs O(n) deduplication (n <= 40) with O(1) slot_of[512] lookup
    if (tid == 0u) {
        const uint n = T * 10u;
        uint U = 0u;
        for (uint i = 0u; i < n; ++i) {
            const uint e = uint(s_idx[i]);
            const short f = slot_of[e];
            if (f < 0) {
                slot_of[e] = short(U);
                groups[U].expert_id = e;
                groups[U].count = 1u;
                groups[U].q[0] = i;
                groups[U].q[1] = 0u;
                groups[U].q[2] = 0u;
                groups[U].q[3] = 0u;
                ++U;
            } else {
                const uint g = uint(f);
                const uint c = groups[g].count;
                if (c < 4u) {
                    groups[g].q[c] = i;
                    groups[g].count = c + 1u;
                }
            }
        }
        meta[0] = U;
    }
}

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
    if (sg == 0u) {
        const float wv = (lane < 10u) ? chosen_w[lane] : 0.0f;
        const float sum = max(simd_sum(wv), 1e-20f);
        if (lane < 10u) {
            idx[t * 10 + lane] = (fixexp == 1u) ? int(lane) : (fixexp == 2u) ? 0 : chosen[lane];  // debug: NC_FIXEXP reads experts 0..9 (locality probe)
            wout[t * 10 + lane] = wv / sum * rscale;
        }
    }
    const ulong o = ulong(t) * 768 + sg * 128u + lane * 4u;
    *(device float4*)(zinh + o) = nc_fwht128_sg(*(device const float4*)(zin + o), lane);
}

// Barrier-free single-simdgroup router for GGUF (no FWHT rotation, 32 threads / token)
kernel void nc_route2_norot(device const float* rl [[buffer(0)]], device const float* bias [[buffer(1)]],
                            device int* idx [[buffer(2)]], device float* wout [[buffer(3)]],
                            constant float& rscale [[buffer(4)]], constant uint& fixexp [[buffer(5)]],
                            uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float sv[16], sel[16];
    for (uint i = 0u; i < 16u; ++i) {
        const uint e = lane * 16u + i;
        sv[i] = nc_sigmoid(rl[ulong(t) * 512ul + e]);
        sel[i] = sv[i] + bias[e];
    }
    uint taken = 0u;
    int my_idx = 0;
    float my_w = 0.0f;
    for (uint r = 0u; r < 10u; ++r) {
        float lm = -INFINITY, lsv = 0.0f;
        int li = -1;
        for (uint i = 0u; i < 16u; ++i)
            if (((taken >> i) & 1u) == 0u && sel[i] > lm) {
                lm = sel[i]; lsv = sv[i]; li = int(i);
            }
        const float gm = simd_max(lm);
        const uint cand = (lm == gm && li >= 0) ? (lane * 16u + uint(li)) : 100000u;
        const uint gi = simd_min(cand);
        const float w_win = simd_broadcast(lsv, ushort(gi >> 4));
        if ((gi >> 4) == lane) taken |= 1u << (gi & 15u);
        if (lane == r) {
            my_idx = (fixexp == 1u) ? int(r) : (fixexp == 2u) ? 0 : int(gi);
            my_w = w_win;
        }
    }
    const float sum = max(simd_sum(lane < 10u ? my_w : 0.0f), 1e-20f);
    if (lane < 10u) {
        idx[t * 10u + lane] = my_idx;
        wout[t * 10u + lane] = my_w / sum * rscale;
    }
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

// combine the 10 routed outputs, rms(768) * lnorm, then up projection ([3072, 768], BF16 / Q8_0 / any codec).
// grid (3072/8, T), 128 threads (2 rows per simdgroup)
kernel void nc_up_combine(device const float* yq [[buffer(0)]], device const float* wgt [[buffer(1)]],
                          device const uchar* upw [[buffer(2)]], device float* upd [[buffer(3)]],
                          constant float& eps [[buffer(4)]], device const uchar* e8p [[buffer(5)]],
                          device const float* lnorm [[buffer(6)]], constant uint& up_code [[buffer(7)]],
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
    for (uint i = 0; i < 6u; ++i) {
        const uint e = tid + i * 128u;
        z[e] = loc[i] * r * lnorm[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row0 = (tg.x * 4u + sg) * 2u;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (up_code == NC_BF16) {
        device const ushort4* rp0 = (device const ushort4*)(upw + ulong(row0) * 1536ul);
        device const ushort4* rp1 = (device const ushort4*)(upw + ulong(row0 + 1u) * 1536ul);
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
    } else if (up_code == NC_RP_Q8_0) {
        const ulong rb = 3ul * 272ul;
        device const uchar* rp0 = upw + ulong(row0) * rb;
        device const uchar* rp1 = rp0 + rb;
        const uint ib = lane >> 2;
        const uint po = lane * 8u;
        for (uint sb = 0u; sb < 3u; ++sb) {
            const uint k0 = sb * 256u + lane * 8u;
            const float4 za = *(threadgroup const float4*)(z + k0);
            const float4 zb = *(threadgroup const float4*)(z + k0 + 4u);
            device const uchar* b0 = rp0 + ulong(sb) * 272ul;
            device const uchar* b1 = rp1 + ulong(sb) * 272ul;
            const float d0 = float(((device const half*)(b0 + 256u))[ib]);
            const float d1 = float(((device const half*)(b1 + 256u))[ib]);
            const uint2 q0 = *(device const uint2*)(b0 + po);
            const uint2 q1 = *(device const uint2*)(b1 + po);
            const float4 w0a = float4(as_type<char4>(q0.x)), w0b = float4(as_type<char4>(q0.y));
            const float4 w1a = float4(as_type<char4>(q1.x)), w1b = float4(as_type<char4>(q1.y));
            acc0 = fma(d0, dot(w0a, za) + dot(w0b, zb), acc0);
            acc1 = fma(d1, dot(w1a, za) + dot(w1b, zb), acc1);
        }
    } else if (up_code == NC_Q8_0) {
        const ulong rb = 3ul * 272ul;
        device const uchar* rp0 = upw + ulong(row0) * rb;
        device const uchar* rp1 = rp0 + rb;
        const uint ib = lane >> 2, l = lane & 3u;
        for (uint sb = 0u; sb < 3u; ++sb) {
            const uint k0 = sb * 256u + lane * 8u;
            const float4 za = *(threadgroup const float4*)(z + k0);
            const float4 zb = *(threadgroup const float4*)(z + k0 + 4u);
            device const uchar* b0 = rp0 + ulong(sb) * 272ul + ib * 34u;
            device const uchar* b1 = rp1 + ulong(sb) * 272ul + ib * 34u;
            const float d0 = nc_f16_2b(b0), d1 = nc_f16_2b(b1);
            device const char2* q0 = (device const char2*)(b0 + 2u + l * 8u);
            device const char2* q1 = (device const char2*)(b1 + 2u + l * 8u);
            const float4 w0a = float4(float2(q0[0]), float2(q0[1])), w0b = float4(float2(q0[2]), float2(q0[3]));
            const float4 w1a = float4(float2(q1[0]), float2(q1[1])), w1b = float4(float2(q1[2]), float2(q1[3]));
            acc0 = fma(d0, dot(w0a, za) + dot(w0b, zb), acc0);
            acc1 = fma(d1, dot(w1a, za) + dot(w1b, zb), acc1);
        }
    } else {
        const ulong rb = nc_row_bytes(up_code, 768u);
        device const uchar* rp0 = upw + ulong(row0) * rb;
        device const uchar* rp1 = rp0 + rb;
        device const uchar* sp0 = upw + 3072ul * rb + ulong(row0) * 24ul;
        device const uchar* sp1 = sp0 + 24ul;
        for (uint sb = 0u; sb < 3u; ++sb) {
            float w0[8], w1[8];
            const float s0 = nc_dec8e(up_code, rp0, sp0, sb, lane, e8p, w0);
            const float s1 = nc_dec8e(up_code, rp1, sp1, sb, lane, e8p, w1);
            const uint k0 = sb * 256u + lane * 8u;
            const float4 za = *(threadgroup const float4*)(z + k0);
            const float4 zb = *(threadgroup const float4*)(z + k0 + 4u);
            acc0 += s0 * (w0[0] * za.x + w0[1] * za.y + w0[2] * za.z + w0[3] * za.w +
                          w0[4] * zb.x + w0[5] * zb.y + w0[6] * zb.z + w0[7] * zb.w);
            acc1 += s1 * (w1[0] * za.x + w1[1] * za.y + w1[2] * za.z + w1[3] * za.w +
                          w1[4] * zb.x + w1[5] * zb.y + w1[6] * zb.z + w1[7] * zb.w);
        }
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

// float4 write with the sigmoids computed on the device (3 write / 3 retention logits per block, or prebaked)
kernel void nc_wide_write4d(device const float4* pre [[buffer(0)]], device const float4* upd [[buffer(1)]],
                            device const float* wl [[buffer(2)]], device const float* rt [[buffer(3)]],
                            device float4* out [[buffer(4)]], constant uint& prebaked [[buffer(5)]],
                            uint gid [[thread_position_in_grid]]) {
    const uint e4 = gid % 768u;
    const uint s = (gid / 768u) % 3u;
    const uint t = gid / 2304u;
    const float w = prebaked ? wl[s] : (2.0f * nc_sigmoid(wl[s]));
    const float g = prebaked ? rt[s] : (1.0f - 0.1f * nc_sigmoid(-rt[s]));
    out[gid] = g * pre[gid] + w * upd[t * 768u + e4];
}

// ==============================================================================================
// Cleanroom Fast Partial-MTP Kernels (Hot-64 MXFP4 + top-K router, INT8 NoPE MQA ring,
// 2-bit unshrunk least-squares proxy draft head + 512 dynamic context arena + exact top-64 rescore)
// ==============================================================================================

struct MtpRouteP {
    uint K;          // 1..10 (default 6 for Hot-64)
    uint mode;       // 0: mask before top-K, 1: top-K then zero non-resident
    uint has_mask;
    float rscale;
};

// Resident-masked top-K router for MTP (E = 512, K <= 10). 1 TG (256 threads) per token.
kernel void nc_mtp_route(device const float* rl [[buffer(0)]], device const float* bias [[buffer(1)]],
                         device const uchar* res_mask [[buffer(2)]], device int* idx [[buffer(3)]],
                         device float* wout [[buffer(4)]], constant MtpRouteP& p [[buffer(5)]],
                         uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float s_prob[512];
    threadgroup float s_sel[512];
    threadgroup float s_wmax[8];
    threadgroup int s_widx[8];
    threadgroup int s_cid[16];
    threadgroup float s_cprob[16];

    const bool mask_before = (p.mode == 0u) && (p.has_mask != 0u);
    device const float* row = rl + ulong(t) * 512ul;
    for (uint e = tid; e < 512u; e += 256u) {
        const bool ok = (!mask_before) || (res_mask[e] != 0u);
        if (ok) {
            const float pr = nc_sigmoid(row[e]);
            s_prob[e] = pr;
            s_sel[e] = pr + bias[e];
        } else {
            s_prob[e] = 0.0f;
            s_sel[e] = -3.4e38f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.K; ++k) {
        float bv = -3.4e38f;
        int bi = -1;
        for (uint e = tid; e < 512u; e += 256u) {
            const float v = s_sel[e];
            if (v > bv || (v == bv && (bi < 0 || int(e) < bi))) {
                bv = v;
                bi = int(e);
            }
        }
        const float mx = simd_max(bv);
        const int mi = simd_min((bv == mx && bi >= 0) ? bi : 0x7fffffff);
        if (lane == 0u) {
            s_wmax[sg] = mx;
            s_widx[sg] = (mi == 0x7fffffff) ? -1 : mi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gm = -3.4e38f;
            int gi = 0;
            for (uint w = 0u; w < 8u; ++w) {
                const float ov = s_wmax[w];
                const int oi = s_widx[w];
                if (oi >= 0 && (ov > gm || (ov == gm && oi < gi))) {
                    gm = ov;
                    gi = oi;
                }
            }
            s_cid[k] = gi;
            s_cprob[k] = s_prob[gi];
            s_sel[gi] = -3.4e38f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float sum_p = 0.0f;
        for (uint k = 0u; k < p.K; ++k) sum_p += s_cprob[k];
        const float inv = p.rscale / max(sum_p, 1e-20f);
        for (uint k = 0u; k < p.K; ++k) {
            const int eid = s_cid[k];
            idx[ulong(t) * p.K + k] = eid;
            const bool keep = (p.has_mask == 0u) || (res_mask[eid] != 0u);
            wout[ulong(t) * p.K + k] = keep ? (s_cprob[k] * inv) : 0.0f;
        }
    }
}

struct MtpRingP {
    uint pos0;
    uint pos_lo;
    uint W_mtp;
    uint nsplit;
};

// Bounded power-of-2 symmetric-INT8 NoPE KV ring append (HD = 256, 1 KV head). Grid T, 256 threads.
kernel void nc_mtp_kv_ring_append_i8(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                                     device char* kc [[buffer(2)]], device char* vc [[buffer(3)]],
                                     device float* ks [[buffer(4)]], device float* vs [[buffer(5)]],
                                     constant MtpRingP& p [[buffer(6)]], uint t [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sk[8], sv[8];
    const uint slot = (p.pos0 + t) & (p.W_mtp - 1u);
    const float kv = k[ulong(t) * 256ul + tid];
    const float vv = v[ulong(t) * 256ul + tid];
    const float ak = simd_max(abs(kv));
    const float av = simd_max(abs(vv));
    if (lane == 0u) { sk[sg] = ak; sv[sg] = av; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float bk = simd_max(lane < 8u ? sk[lane] : 0.0f);
        const float bv = simd_max(lane < 8u ? sv[lane] : 0.0f);
        if (lane == 0u) { sk[0] = bk; sv[0] = bv; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax_k = sk[0], amax_v = sv[0];
    const float ksc = (amax_k > 0.0f) ? (amax_k * (1.0f / 127.0f)) : 1.0f;
    const float vsc = (amax_v > 0.0f) ? (amax_v * (1.0f / 127.0f)) : 1.0f;
    const float iks = (amax_k > 0.0f) ? (127.0f / amax_k) : 0.0f;
    const float ivs = (amax_v > 0.0f) ? (127.0f / amax_v) : 0.0f;
    const int qk = clamp(int(rint(kv * iks)), -127, 127);
    const int qv = clamp(int(rint(vv * ivs)), -127, 127);
    kc[ulong(slot) * 256ul + tid] = char(qk);
    vc[ulong(slot) * 256ul + tid] = char(qv);
    if (tid == 0u) { ks[slot] = ksc; vs[slot] = vsc; }
}

// Dense 16:1 NoPE INT8-KV MQA ring attention (split-KV or direct when nsplit==1). Grid (T, nsplit), 512 threads.
kernel void nc_mtp_mqa_ring_part_i8(device const float* q [[buffer(0)]], device const char* kc [[buffer(1)]],
                                    device const char* vc [[buffer(2)]], device const float* ks [[buffer(3)]],
                                    device const float* vs [[buffer(4)]], device float* part_acc [[buffer(5)]],
                                    device float* part_ml [[buffer(6)]], device float* att [[buffer(7)]],
                                    device float* atth [[buffer(8)]], constant MtpRingP& p [[buffer(9)]],
                                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BK = 16u;
    const uint t = tg.x, sp = tg.y, h = sg;
    const uint q_pos = p.pos0 + t;
    const uint hi = q_pos + 1u;
    uint lo = (hi > p.W_mtp) ? (hi - p.W_mtp) : 0u;
    if (p.pos_lo > lo) lo = p.pos_lo;
    if (lo > q_pos) lo = q_pos;
    const uint total_kv = hi - lo;
    const uint per = (total_kv + p.nsplit - 1u) / p.nsplit;
    const uint s_beg = sp * per;
    const uint s_end = min(total_kv, s_beg + per);

    if (s_beg >= s_end) {
        if (p.nsplit > 1u) {
            const ulong base = (ulong(t) * p.nsplit + sp) * 16ul + h;
            *(device float4*)(part_acc + base * 256ul + lane * 4u) = float4(0.0f);
            *(device float4*)(part_acc + base * 256ul + 128u + lane * 4u) = float4(0.0f);
            if (lane == 0u) { part_ml[base * 2ul] = -INFINITY; part_ml[base * 2ul + 1ul] = 0.0f; }
        }
        return;
    }

    const float4 qa = *(device const float4*)(q + ulong(t) * 4096ul + h * 256u + lane * 4u) * 0.0625f;
    const float4 qb = *(device const float4*)(q + ulong(t) * 4096ul + h * 256u + 128u + lane * 4u) * 0.0625f;

    float m_i = -INFINITY, l_i = 0.0f;
    float4 acc_a = float4(0.0f), acc_b = float4(0.0f);

    threadgroup char sm_k[BK][256];
    threadgroup char sm_v[BK][256];
    threadgroup float sm_ks[BK];
    threadgroup float sm_vs[BK];

    const uint ld_r = tid >> 5;
    const uint ld_c = (tid & 31u) * 4u;
    const uint mask = p.W_mtp - 1u;

    for (uint base = s_beg; base < s_end; base += BK) {
        const uint count = min(BK, s_end - base);
        if (ld_r < count) {
            const uint slot = (lo + base + ld_r) & mask;
            *(threadgroup char4*)(&sm_k[ld_r][ld_c]) = *(device const char4*)(kc + ulong(slot) * 256ul + ld_c);
            *(threadgroup char4*)(&sm_k[ld_r][128u + ld_c]) = *(device const char4*)(kc + ulong(slot) * 256ul + 128u + ld_c);
            *(threadgroup char4*)(&sm_v[ld_r][ld_c]) = *(device const char4*)(vc + ulong(slot) * 256ul + ld_c);
            *(threadgroup char4*)(&sm_v[ld_r][128u + ld_c]) = *(device const char4*)(vc + ulong(slot) * 256ul + 128u + ld_c);
            if ((tid & 31u) == 0u) {
                sm_ks[ld_r] = ks[slot];
                sm_vs[ld_r] = vs[slot];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < count; ++r) {
            const float4 ka = float4(*(threadgroup const char4*)(&sm_k[r][lane * 4u]));
            const float4 kb = float4(*(threadgroup const char4*)(&sm_k[r][128u + lane * 4u]));
            const float score = simd_sum(dot(qa, ka) + dot(qb, kb)) * sm_ks[r];
            const float mn = max(m_i, score);
            const float corr = (m_i == -INFINITY) ? 0.0f : exp(m_i - mn);
            const float pw = exp(score - mn);
            l_i = l_i * corr + pw;
            m_i = mn;
            const float pv = pw * sm_vs[r];
            const float4 va = float4(*(threadgroup const char4*)(&sm_v[r][lane * 4u]));
            const float4 vb = float4(*(threadgroup const char4*)(&sm_v[r][128u + lane * 4u]));
            acc_a = acc_a * corr + pv * va;
            acc_b = acc_b * corr + pv * vb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.nsplit == 1u) {
        const float inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        acc_a *= inv;
        acc_b *= inv;
        const ulong o = ulong(t) * 4096ul + h * 256u;
        *(device float4*)(att + o + lane * 4u) = acc_a;
        *(device float4*)(att + o + 128u + lane * 4u) = acc_b;
        *(device float4*)(atth + o + lane * 4u) = nc_fwht128_sg(acc_a, lane);
        *(device float4*)(atth + o + 128u + lane * 4u) = nc_fwht128_sg(acc_b, lane);
    } else {
        const ulong base = (ulong(t) * p.nsplit + sp) * 16ul + h;
        *(device float4*)(part_acc + base * 256ul + lane * 4u) = acc_a;
        *(device float4*)(part_acc + base * 256ul + 128u + lane * 4u) = acc_b;
        if (lane == 0u) {
            part_ml[base * 2ul] = m_i;
            part_ml[base * 2ul + 1ul] = l_i;
        }
    }
}

// MTP fused routed (K_exp <= 10) + shared expert stage for T in 1..4
struct MtpFusedP {
    uint stage;    // 1: [4096 x 768], 2: [768 x 4096]
    uint nrouted;
    uint T;        // 1..4
    uint K_exp;    // e.g. 6
    uint sh_rows;
    uint sh_K;
    uint sh_code;
    uint pad;
};

kernel void nc_mtp_moe_fused(device const ExpertEntry* dir [[buffer(1)]],
                             device const int* idx [[buffer(2)]], device const float* x_raw [[buffer(3)]],
                             device const float* x_rot [[buffer(4)]], device float* y [[buffer(5)]],
                             constant MtpFusedP& p [[buffer(6)]], device const uchar* e8p [[buffer(7)]],
                             device const uchar* shw [[buffer(8)]], device const float* shx [[buffer(9)]],
                             device float* shy [[buffer(10)]], uint tgid [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (tgid >= p.nrouted) {
        const uint row0 = ((tgid - p.nrouted) * 4u + sg) * 2u;
        if (row0 >= p.sh_rows) return;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p.T == 1u) nc_row_dot2_n<1>(p.sh_code, shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);
        else if (p.T == 2u) nc_row_dot2_n<2>(p.sh_code, shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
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
    const bool s1 = (p.stage == 1u);
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    const uint per_q = rows / 8u;  // R = 2 rows per simdgroup, 8 rows per TG
    const uint q = tgid / per_q;
    const uint row0 = ((tgid - q * per_q) * 4u + sg) * 2u;
    const ExpertEntry e = dir[uint(idx[q])];
    const bool rot = s1 ? ((e.flags & 1u) != 0u) : ((e.flags & 2u) != 0u);
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    device const float* xs = s1 ? ((rot ? x_rot : x_raw) + ulong(q / p.K_exp) * 768ul)
                                : ((rot ? x_rot : x_raw) + ulong(q) * 4096ul);
    const ulong rb = nc_row_bytes(code, K);
    device const uchar* rp = W + ulong(row0) * rb;
    device const uchar* sp = W + ulong(rows) * rb + ulong(row0) * (K >> 5);
    const float2 v = nc_dot2(code, rp, sp, rb, K >> 5, K >> 8, xs, lane, e8p);
    const float s0 = simd_sum(v.x), s1v = simd_sum(v.y);
    if (lane == 0u) {
        y[ulong(q) * rows + row0] = s0;
        y[ulong(q) * rows + row0 + 1u] = s1v;
    }
}

// MTP combine (K_exp <= 10) + parameter-free rms(768) + up_proj(3072x768, any codec + optional fwht) + 3-way residual (u1 + shared + routed)
// grid (3072/8 = 384, T), 128 threads
struct MtpUpP {
    uint K_exp;
    uint up_code;
    uint up_fwht;
    float eps;
};
kernel void nc_mtp_up_combine_res(device const float* yq [[buffer(0)]], device const float* wgt [[buffer(1)]],
                                  device const uchar* upw [[buffer(2)]], device const float* u1 [[buffer(3)]],
                                  device const float* sh_out [[buffer(4)]], device float* out [[buffer(5)]],
                                  constant MtpUpP& p [[buffer(6)]], device const uchar* e8p [[buffer(7)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float z[768];
    threadgroup float ps[4];
    const uint t = tg.y;
    float loc[6];
    float ss = 0.0f;
    for (uint i = 0u; i < 6u; ++i) {
        const uint e = tid + i * 128u;
        float s = 0.0f;
        for (uint j = 0u; j < p.K_exp; ++j) s += wgt[ulong(t) * p.K_exp + j] * yq[(ulong(t) * p.K_exp + j) * 768ul + e];
        loc[i] = s;
        ss += s * s;
    }
    const float tot = nc_tg_sum(ss, ps, tid, 128);
    const float r = 1.0f / sqrt(tot * (1.0f / 768.0f) + p.eps);
    for (uint i = 0u; i < 6u; ++i) z[tid + i * 128u] = loc[i] * r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.up_fwht != 0u) {
        // 6 blocks of 128: 4 simdgroups do blocks 0..3, then sg 0..1 do blocks 4..5
        const uint b0 = sg * 128u + lane * 4u;
        *(threadgroup float4*)(z + b0) = nc_fwht128_sg(*(threadgroup const float4*)(z + b0), lane);
        if (sg < 2u) {
            const uint b1 = (4u + sg) * 128u + lane * 4u;
            *(threadgroup float4*)(z + b1) = nc_fwht128_sg(*(threadgroup const float4*)(z + b1), lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint row0 = (tg.x * 4u + sg) * 2u;
    const ulong rb = nc_row_bytes(p.up_code, 768u);
    device const uchar* rp0 = upw + ulong(row0) * rb;
    device const uchar* rp1 = rp0 + rb;
    device const uchar* sp0 = upw + 3072ul * rb + ulong(row0) * (768u >> 5);
    device const uchar* sp1 = sp0 + (768u >> 5);
    float acc0 = 0.0f, acc1 = 0.0f;
    NC_FOR_CODE(p.up_code, for (uint sb = 0u; sb < 3u; ++sb) {
        float w0[8], w1[8];
        const float s0 = nc_dec8t<NCC>(rp0, sp0, sb, lane, e8p, w0);
        const float s1 = nc_dec8t<NCC>(rp1, sp1, sb, lane, e8p, w1);
        const uint k0 = sb * 256u + lane * 8u;
        const float4 za = *(threadgroup const float4*)(z + k0);
        const float4 zb = *(threadgroup const float4*)(z + k0 + 4u);
        acc0 += s0 * (w0[0] * za.x + w0[1] * za.y + w0[2] * za.z + w0[3] * za.w +
                      w0[4] * zb.x + w0[5] * zb.y + w0[6] * zb.z + w0[7] * zb.w);
        acc1 += s1 * (w1[0] * za.x + w1[1] * za.y + w1[2] * za.z + w1[3] * za.w +
                      w1[4] * zb.x + w1[5] * zb.y + w1[6] * zb.z + w1[7] * zb.w);
    })
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        const ulong o = ulong(t) * 3072ul + row0;
        out[o] = u1[o] + sh_out[o] + acc0;
        out[o + 1u] = u1[o + 1u] + sh_out[o + 1u] + acc1;
    }
}

// MTP general K_exp combine (for batched tail prefill T > 4)
kernel void nc_mtp_combine(device const float* yq [[buffer(0)]], device const float* w [[buffer(1)]],
                           device float* z [[buffer(2)]], constant uint& K_exp [[buffer(3)]],
                           constant float& eps [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[32];
    float s = 0.0f;
    for (uint j = 0u; j < K_exp; ++j) s += w[ulong(t) * K_exp + j] * yq[(ulong(t) * K_exp + j) * 768ul + tid];
    const float ss = nc_tg_sum(s * s, sm, tid, 768);
    z[ulong(t) * 768ul + tid] = s / sqrt(ss * (1.0f / 768.0f) + eps);
}

// MTP general expert GEMM/GEMV for batched tail prefill (arbitrary K_exp)
kernel void nc_mtp_expert_gemm_mpp_32(device const ExpertEntry* dir [[buffer(1)]],
                                      device const MoeTile* tiles [[buffer(2)]], device const uint* meta [[buffer(3)]],
                                      device const uint* order [[buffer(4)]], device const float* x_raw [[buffer(5)]],
                                      device const float* x_rot [[buffer(6)]], device float* y [[buffer(7)]],
                                      constant ExpertP& p [[buffer(8)]], device const uchar* e8p [[buffer(9)]],
                                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= meta[0]) return;
    constexpr int BM = 32;
    constexpr int AST = NC_BKM + 8;
    threadgroup half smem[(BM + NC_RB) * AST];
    threadgroup uint ql[BM];
    const MoeTile t = tiles[tg.y];
    for (uint i = tid; i < uint(BM); i += uint(NC_NTH)) ql[i] = (i < t.count) ? order[t.start + i] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ExpertEntry e = dir[t.expert];
    const bool s1 = (p.stage == 1u);
    const bool rot = s1 ? ((e.flags & 1u) != 0u) : ((e.flags & 2u) != 0u);
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    const uint a_div = s1 ? p.pad : 1u;  // p.pad carries K_exp
    nc_gemm_core_mpp<32, float>(code, W, rows, K, tg.x * uint(NC_RB), e8p, rot ? x_rot : x_raw, K, ql, t.count, a_div,
                                smem, y, rows, 0u, tid, sg, lane);
}

// Metal 3.2 fallback twin for MTP batched tail prefill (arbitrary K_exp; simdgroup_half8x8)
kernel void nc_mtp_expert_gemm_32(device const ExpertEntry* dir [[buffer(1)]],
                                  device const MoeTile* tiles [[buffer(2)]], device const uint* meta [[buffer(3)]],
                                  device const uint* order [[buffer(4)]], device const float* x_raw [[buffer(5)]],
                                  device const float* x_rot [[buffer(6)]], device float* y [[buffer(7)]],
                                  constant ExpertP& p [[buffer(8)]], device const uchar* e8p [[buffer(9)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= meta[0]) return;
    constexpr int BM = 32, BK = 128, AST = BK + 8;
    threadgroup half As[BM * AST], Bs[64 * AST];
    threadgroup uint ql[BM];
    const MoeTile t = tiles[tg.y];
    for (uint i = tid; i < uint(BM); i += 128u) ql[i] = (i < t.count) ? order[t.start + i] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ExpertEntry e = dir[t.expert];
    const bool s1 = (p.stage == 1u);
    const bool rot = s1 ? ((e.flags & 1u) != 0u) : ((e.flags & 2u) != 0u);
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    const uint a_div = s1 ? p.pad : 1u;
    nc_gemm_core<32>(code, W, rows, K, tg.x * 64u, e8p, rot ? x_rot : x_raw, K, ql, t.count, a_div,
                     As, Bs, y, rows, 0u, tid, sg, lane);
}

// ---- Cleanroom 2-Bit Unshrunk Least-Squares Proxy Draft Head (16,384 Base + 512 Ctx = 16,896 rows) ----
struct MtpProxyPackP {
    uint lm_rows;
    uint lm_code;
    uint has_rows;
    uint pad;
};

struct MtpProxyResult {
    int tok;
    float prob;
    float logit;
    int row;
};

// Pack n_rows rows from target lm_head (any codec: S8_K, S4_K, S3_K, MXFP4, BF16) into tiled 2-bit unshrunk proxy.
// Grid: n_rows, 96 threads (each thread packs 32 weights of K = 3072).
kernel void nc_mtp_proxy_pack_rows(device const uchar* lm_w [[buffer(0)]], device const uchar* e8p [[buffer(1)]],
                                   device const int* d_rows [[buffer(2)]], device const int* d_toks [[buffer(3)]],
                                   device int* d_dvocab [[buffer(4)]], device uint2* proxy_codes_u2 [[buffer(5)]],
                                   device half* proxy_scales_h [[buffer(6)]], constant MtpProxyPackP& p [[buffer(7)]],
                                   uint bid [[threadgroup_position_in_grid]], uint g [[thread_index_in_threadgroup]]) {
    const int row = (p.has_rows != 0u) ? d_rows[bid] : int(bid);
    const int tok = d_toks[bid];
    if (g == 0u) d_dvocab[row] = tok;

    const uint tile = uint(row) >> 5;
    const uint lane = uint(row) & 31u;
    const uint gp = g >> 1;
    const uint half_idx = g & 1u;
    const ulong pair_idx = (ulong(tile) * 48ul + ulong(gp)) * 32ul + ulong(lane);

    if (tok < 0) {
        proxy_codes_u2[pair_idx * 2ul + half_idx] = uint2(0u, 0u);
        proxy_scales_h[pair_idx * 2ul + half_idx] = half(0.0f);
        return;
    }

    const ulong rb = nc_row_bytes(p.lm_code, 3072u);
    device const uchar* rp = lm_w + ulong(tok) * rb;
    device const uchar* sp = lm_w + ulong(p.lm_rows) * rb + ulong(tok) * (3072u >> 5);
    const uint sb = g >> 3;
    const uint lane0 = (g & 7u) * 4u;

    float w[32];
    NC_FOR_ALL_CODE(p.lm_code, for (uint c = 0u; c < 4u; ++c) {
        float w8[8];
        const float sc = nc_dec8t<NCC>(rp, sp, sb, lane0 + c, e8p, w8);
        for (uint j = 0u; j < 8u; ++j) w[c * 8u + j] = w8[j] * sc;
    })

    float amax = 0.0f, norm2 = 0.0f;
    for (uint l = 0u; l < 32u; ++l) {
        amax = max(amax, abs(w[l]));
        norm2 = fma(w[l], w[l], norm2);
    }
    if (amax <= 0.0f || norm2 <= 0.0f) {
        proxy_codes_u2[pair_idx * 2ul + half_idx] = uint2(0u, 0u);
        proxy_scales_h[pair_idx * 2ul + half_idx] = half(0.0f);
        return;
    }

    float best_err = 3.4e38f;
    float best_s = amax * (1.0f / 1.5f);
    for (int t = 0; t < 6; ++t) {
        const float st_s = (amax * (1.0f / 1.5f)) * (1.0f - 0.1f * float(t));
        const float inv_s = 1.0f / st_s;
        float err = 0.0f;
        for (uint l = 0u; l < 32u; ++l) {
            const int c = clamp(int(floor(w[l] * inv_s + 2.0f)), 0, 3);
            const float diff = (float(c) - 1.5f) * st_s - w[l];
            err = fma(diff, diff, err);
        }
        if (err < best_err) { best_err = err; best_s = st_s; }
    }

    const float inv_s = 1.0f / best_s;
    uchar cc[32];
    float norm_c2 = 0.0f;
    for (uint l = 0u; l < 32u; ++l) {
        const int c = clamp(int(floor(w[l] * inv_s + 2.0f)), 0, 3);
        cc[l] = uchar(c);
        const float cf = float(c) - 1.5f;
        norm_c2 = fma(cf, cf, norm_c2);
    }
    const float s_stored = (norm_c2 > 0.0f) ? sqrt(norm2 / norm_c2) : 0.0f;

    uint u0 = 0u, u1 = 0u;
    for (uint b = 0u; b < 4u; ++b) {
        const uint b0 = uint(cc[b]) | (uint(cc[b + 4u]) << 2) | (uint(cc[b + 8u]) << 4) | (uint(cc[b + 12u]) << 6);
        const uint b1 = uint(cc[16u + b]) | (uint(cc[20u + b]) << 2) | (uint(cc[24u + b]) << 4) | (uint(cc[28u + b]) << 6);
        u0 |= b0 << (8u * b);
        u1 |= b1 << (8u * b);
    }
    proxy_codes_u2[pair_idx * 2ul + half_idx] = uint2(u0, u1);
    proxy_scales_h[pair_idx * 2ul + half_idx] = half(s_stored);
}

// Rotate hidden vector (if lm_head.fwht), convert to half for fast 2-bit proxy scoring, and precompute -1.5 * sum(x) per 32-group.
// Grid: 24 (128-element chunks), 32 threads.
kernel void nc_mtp_proxy_prep_x(device const float* x [[buffer(0)]], device float* x_rot [[buffer(1)]],
                                device half* x_h [[buffer(2)]], device float* x_sum [[buffer(3)]],
                                constant uint& fwht [[buffer(4)]], uint ch [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint off = ch * 128u + lane * 4u;
    float4 v = *(device const float4*)(x + off);
    if (fwht != 0u) v = nc_fwht128_sg(v, lane);
    *(device float4*)(x_rot + off) = v;
    *(device half4*)(x_h + off) = half4(half(v.x), half(v.y), half(v.z), half(v.w));
    // Sum each 32-element sub-group (8 lanes x 4 floats)
    float s = v.x + v.y + v.z + v.w;
    s += simd_shuffle_xor(s, 1u);
    s += simd_shuffle_xor(s, 2u);
    s += simd_shuffle_xor(s, 4u);
    if ((lane & 7u) == 0u) x_sum[ch * 4u + (lane >> 3)] = -1.5f * s;
}

// Score 528 tiles x 32 rows (16,896 rows) using native FP16 half4 dot products on 2-bit unshrunk codes.
// Grid: n_tiles (528), 128 threads (4 simdgroups, 1 lane = 1 row).
kernel void nc_mtp_proxy_score(device const half4* x_h [[buffer(0)]], device const float* x_sum [[buffer(1)]],
                               device const int* d_dvocab [[buffer(2)]], device const uint4* proxy_codes [[buffer(3)]],
                               device const half2* proxy_scales [[buffer(4)]], device float* tile_m [[buffer(5)]],
                               device float* tile_z [[buffer(6)]], device float* cand_val [[buffer(7)]],
                               device int* cand_row [[buffer(8)]], uint tile [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half4 sm_xh[768];
    threadgroup float sm_xs[96];
    threadgroup float part[4][32];

    for (uint i = tid; i < 768u; i += 128u) sm_xh[i] = x_h[i];
    if (tid < 96u) sm_xs[tid] = x_sum[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc = 0.0f;
    const uint gp0 = sg * 12u;
    for (uint k = 0u; k < 12u; ++k) {
        const uint gp = gp0 + k;
        const ulong idx = (ulong(tile) * 48ul + ulong(gp)) * 32ul + ulong(lane);
        const uint4 cw = proxy_codes[idx];
        const half2 sh = proxy_scales[idx];

        const uint g0 = gp * 2u;
        const uint b0 = g0 * 8u;
        half dp0 = dot(half4(as_type<uchar4>(cw.x & 0x03030303u)), sm_xh[b0 + 0u]);
        dp0 += dot(half4(as_type<uchar4>((cw.x >> 2) & 0x03030303u)), sm_xh[b0 + 1u]);
        dp0 += dot(half4(as_type<uchar4>((cw.x >> 4) & 0x03030303u)), sm_xh[b0 + 2u]);
        dp0 += dot(half4(as_type<uchar4>((cw.x >> 6) & 0x03030303u)), sm_xh[b0 + 3u]);
        dp0 += dot(half4(as_type<uchar4>(cw.y & 0x03030303u)), sm_xh[b0 + 4u]);
        dp0 += dot(half4(as_type<uchar4>((cw.y >> 2) & 0x03030303u)), sm_xh[b0 + 5u]);
        dp0 += dot(half4(as_type<uchar4>((cw.y >> 4) & 0x03030303u)), sm_xh[b0 + 6u]);
        dp0 += dot(half4(as_type<uchar4>((cw.y >> 6) & 0x03030303u)), sm_xh[b0 + 7u]);
        acc = fma(float(sh.x), float(dp0) + sm_xs[g0], acc);

        const uint g1 = g0 + 1u;
        const uint b1 = g1 * 8u;
        half dp1 = dot(half4(as_type<uchar4>(cw.z & 0x03030303u)), sm_xh[b1 + 0u]);
        dp1 += dot(half4(as_type<uchar4>((cw.z >> 2) & 0x03030303u)), sm_xh[b1 + 1u]);
        dp1 += dot(half4(as_type<uchar4>((cw.z >> 4) & 0x03030303u)), sm_xh[b1 + 2u]);
        dp1 += dot(half4(as_type<uchar4>((cw.z >> 6) & 0x03030303u)), sm_xh[b1 + 3u]);
        dp1 += dot(half4(as_type<uchar4>(cw.w & 0x03030303u)), sm_xh[b1 + 4u]);
        dp1 += dot(half4(as_type<uchar4>((cw.w >> 2) & 0x03030303u)), sm_xh[b1 + 5u]);
        dp1 += dot(half4(as_type<uchar4>((cw.w >> 4) & 0x03030303u)), sm_xh[b1 + 6u]);
        dp1 += dot(half4(as_type<uchar4>((cw.w >> 6) & 0x03030303u)), sm_xh[b1 + 7u]);
        acc = fma(float(sh.y), float(dp1) + sm_xs[g1], acc);
    }

    part[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const int row = int(tile * 32u + lane);
        const int tok = d_dvocab[row];
        const float y = (tok >= 0) ? (part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane]) : -3.4e38f;
        const float mt = simd_max(y);
        const float zt = simd_sum((tok >= 0 && mt > -3.0e38f) ? exp(y - mt) : 0.0f);
        if (lane == 0u) { tile_m[tile] = mt; tile_z[tile] = zt; }

        float yt = y;
        int rt = (tok >= 0) ? row : -1;
        for (uint k = 0u; k < 4u; ++k) {
            const float mx = simd_max(yt);
            const int mr = simd_min((yt == mx && rt >= 0) ? rt : 0x7fffffff);
            const int br = (mr == 0x7fffffff) ? -1 : mr;
            if (lane == 0u) {
                cand_val[tile * 4u + k] = mx;
                cand_row[tile * 4u + k] = br;
            }
            if (rt == br) { yt = -3.4e38f; rt = -1; }
        }
    }
}

struct MtpRescoreP {
    uint n_tiles;
    uint lm_rows;
    uint lm_code;
    uint slot_a;
    uint slot_b;
    uint write_ids;
};

// Select global top-64 candidates, exact-rescore against target lm_head (any codec), compute calibrated top-1 prob.
// Grid: 1, 512 threads (16 simdgroups).
kernel void nc_mtp_proxy_rescore(device const float* x_rot [[buffer(0)]], device const uchar* lm_w [[buffer(1)]],
                                 device const uchar* e8p [[buffer(2)]], device const int* d_dvocab [[buffer(3)]],
                                 device const float* tile_m [[buffer(4)]], device const float* tile_z [[buffer(5)]],
                                 device const float* cand_val [[buffer(6)]], device const int* cand_row [[buffer(7)]],
                                 device MtpProxyResult* d_out [[buffer(8)]], device int* ids_a [[buffer(9)]],
                                 device int* ids_b [[buffer(10)]], constant MtpRescoreP& p [[buffer(11)]],
                                 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sx[3072];
    threadgroup float s_cval[128];
    threadgroup int s_crow[128];
    threadgroup float s_exact[64];
    threadgroup float s_wz[16];
    threadgroup int s_ncand;
    threadgroup float s_best_exact;
    threadgroup int s_best_tok;
    threadgroup int s_best_row;
    if (tid == 0u) { s_ncand = 0; s_best_exact = -3.4e38f; s_best_tok = 0; s_best_row = 0; }

    for (uint i = tid; i < 3072u; i += 512u) sx[i] = x_rot[i];

    const uint total_cands = p.n_tiles * 4u;
    float lv[16];
    int lr[16];
    int nloc = 0;
    for (uint idx = tid; idx < total_cands && nloc < 16; idx += 512u) {
        lv[nloc] = cand_val[idx];
        lr[nloc] = cand_row[idx];
        ++nloc;
    }
    for (uint k = 0u; k < 8u; ++k) {
        float bv = -3.4e38f;
        int br = -1, bi = -1;
        for (int j = 0; j < nloc; ++j) {
            if (lr[j] >= 0 && (lv[j] > bv || (lv[j] == bv && (br < 0 || lr[j] < br)))) {
                bv = lv[j]; br = lr[j]; bi = j;
            }
        }
        const float wv = simd_max(bv);
        const int mr = simd_min((bv == wv && br >= 0) ? br : 0x7fffffff);
        const int wr = (mr == 0x7fffffff) ? -1 : mr;
        if (lane == 0u) {
            s_cval[sg * 8u + k] = wv;
            s_crow[sg * 8u + k] = wr;
        }
        if (bi >= 0 && lr[bi] == wr) { lv[bi] = -3.4e38f; lr[bi] = -1; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128-element descending bitonic sort -> top 64 candidates
    for (uint sz = 2u; sz <= 128u; sz <<= 1) {
        for (uint stride = sz >> 1; stride > 0u; stride >>= 1) {
            if (tid < 128u) {
                const uint ixj = tid ^ stride;
                if (ixj > tid) {
                    const bool desc = (tid & sz) == 0u;
                    const float va = s_cval[tid], vb = s_cval[ixj];
                    const int ra = s_crow[tid], rb = s_crow[ixj];
                    const bool a_better = (va > vb) || (va == vb && ra >= 0 && (rb < 0 || ra < rb));
                    if (desc ? (!a_better) : a_better) {
                        s_cval[tid] = vb; s_crow[tid] = rb;
                        s_cval[ixj] = va; s_crow[ixj] = ra;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        int nc = 0;
        for (int c = 0; c < 64; ++c) {
            if (s_crow[c] >= 0 && s_cval[c] > -3.0e38f) ++nc;
            else break;
        }
        s_ncand = nc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n_cand = s_ncand;
    const ulong rb = nc_row_bytes(p.lm_code, 3072u);
    NC_FOR_ALL_CODE(p.lm_code, for (int c = int(sg); c < n_cand; c += 16) {
        const int tok = d_dvocab[s_crow[c]];
        device const uchar* rp = lm_w + ulong(tok) * rb;
        device const uchar* sp = lm_w + ulong(p.lm_rows) * rb + ulong(tok) * (3072u >> 5);
        float acc = 0.0f;
        for (uint sb = 0u; sb < 12u; ++sb) {
            float w[8];
            const float sc = nc_dec8t<NCC>(rp, sp, sb, lane, e8p, w);
            const uint x0 = sb * 256u + lane * 8u;
            const float4 a = *(threadgroup const float4*)(sx + x0);
            const float4 b = *(threadgroup const float4*)(sx + x0 + 4u);
            acc += sc * (w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w +
                         w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w);
        }
        acc = simd_sum(acc);
        if (lane == 0u) s_exact[c] = acc;
    })
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bx = -3.4e38f;
        int bc = 0;
        for (int c = 0; c < n_cand; ++c) {
            if (s_exact[c] > bx) { bx = s_exact[c]; bc = c; }
        }
        s_best_exact = bx;
        s_best_row = (n_cand > 0) ? s_crow[bc] : 0;
        s_best_tok = (n_cand > 0) ? d_dvocab[s_best_row] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float best_ex = s_best_exact;
    float z_part = 0.0f;
    for (uint t = tid; t < p.n_tiles; t += 512u) {
        const float zt = tile_z[t];
        if (zt > 0.0f) z_part += zt * exp(tile_m[t] - best_ex);
    }
    z_part = simd_sum(z_part);
    if (lane == 0u) s_wz[sg] = z_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float z_tot = 0.0f;
        for (uint w = 0u; w < 16u; ++w) z_tot += s_wz[w];
        for (int c = 0; c < n_cand; ++c) {
            z_tot += exp(s_exact[c] - best_ex) - exp(s_cval[c] - best_ex);
        }
        const float prob = 1.0f / max(1.0f, z_tot);
        d_out->tok = s_best_tok;
        d_out->prob = prob;
        d_out->logit = best_ex;
        d_out->row = s_best_row;
        if (p.write_ids != 0u) {
            ids_a[p.slot_a] = s_best_tok;
            ids_b[p.slot_b] = s_best_tok;
        }
    }
}


// ==============================================================================================
// Cleanroom GGUF IQ*/K-Quant & Lossless Zero-LUT Repacked (RP_Q2 / RP_Q3 / RP_Q4) Kernels
// ==============================================================================================

struct RepackIqP {
    uint nsb;
    uint src_code;
    uint pad0;
    uint pad1;
};

inline uchar nc_rp_iq2_enc(uchar mag, bool neg) {
    const uchar m = (mag == 8u) ? 0u : ((mag == 25u) ? 1u : 2u);
    return uchar(m | (neg ? 4u : 0u));
}

// GPU load-time 100% lossless IQ* -> zero-LUT 4B-aligned repacker (1 thread per 256-weight superblock)
//   IQ1_M  (32, 56 B) -> RP_Q2      (42,  80 B)
//   IQ2_*  (33/34/35) -> RP_Q3      (43, 108 B)
//   IQ3_S  (37, 110B) -> RP_Q4_3S   (44, 136 B)
//   IQ3_XXS(36,  98B) -> RP_Q4_3XXS (45, 136 B)
kernel void nc_repack_iq(device const uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]],
                         device const uchar* e8p [[buffer(2)]], constant RepackIqP& p [[buffer(3)]],
                         uint sb [[thread_position_in_grid]]) {
    if (sb >= p.nsb) return;
    device const DeviceIqTables* iq = (device const DeviceIqTables*)(e8p + 2048u);

    if (p.src_code == NC_IQ1_S) {
        device const uchar* blk = src + ulong(sb) * 50ul;
        device uchar* out = dst + ulong(sb) * 80ul;
        const ushort d_u16 = ushort(nc_ld16(blk));
        uint dmask = 0u;
        for (uint ib = 0u; ib < 8u; ++ib) {
            const uint hw = nc_ld16(blk + 34u + ib * 2u);
            const uchar ls = uchar((hw >> 12) & 7u);
            out[68u + ib] = uchar(ls | (ls << 4));
            if ((hw & 0x8000u) != 0u) dmask |= (0xFu << (ib * 4u));
            for (uint l = 0u; l < 4u; ++l) {
                const uint idx = uint(blk[2u + ib * 4u + l]) | (((hw >> (3u * l)) & 7u) << 8);
                const ulong gv = iq->iq1s_grid[idx];
                ushort raw = 0u;
                for (uint k = 0u; k < 8u; ++k) {
                    const uint c = uint(int(as_type<char>(uchar((gv >> (8u * k)) & 0xFFu))) + 1);
                    raw |= ushort(c << (2u * k));
                }
                *(device ushort*)(out + (ib * 4u + l) * 2u) = raw;
            }
        }
        *(device uint*)(out + 64u) = dmask;
        *(device ushort*)(out + 76u) = d_u16;
        *(device ushort*)(out + 78u) = 0u;
        return;
    }

    if (p.src_code == NC_IQ1_M) {
        device const uchar* blk = src + ulong(sb) * 56ul;
        device uchar* out = dst + ulong(sb) * 80ul;
        const uint s0 = nc_ld16(blk + 48u), s1 = nc_ld16(blk + 50u);
        const uint s2 = nc_ld16(blk + 52u), s3 = nc_ld16(blk + 54u);
        const ushort d_u16 = ushort((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        uint dmask = 0u;
        for (uint ib = 0u; ib < 8u; ++ib) {
            const uint sw = (ib < 2u) ? s0 : ((ib < 4u) ? s1 : ((ib < 6u) ? s2 : s3));
            const uint sh = 6u * (ib & 1u);
            out[68u + ib] = uchar(((sw >> sh) & 7u) | (((sw >> (sh + 3u)) & 7u) << 4));
            for (uint l = 0u; l < 4u; ++l) {
                const uchar qhb = blk[32u + ib * 2u + (l >> 1)];
                const uint idx = uint(blk[ib * 4u + l]) | ((uint(qhb) << ((l & 1u) ? 4u : 8u)) & 0x700u);
                if ((qhb & ((l & 1u) ? 0x80u : 0x08u)) != 0u) dmask |= (1u << (ib * 4u + l));
                const ulong gv = iq->iq1s_grid[idx];
                ushort raw = 0u;
                for (uint k = 0u; k < 8u; ++k) {
                    const uint c = uint(int(as_type<char>(uchar((gv >> (8u * k)) & 0xFFu))) + 1);
                    raw |= ushort(c << (2u * k));
                }
                *(device ushort*)(out + (ib * 4u + l) * 2u) = raw;
            }
        }
        *(device uint*)(out + 64u) = dmask;
        *(device ushort*)(out + 76u) = d_u16;
        *(device ushort*)(out + 78u) = 0u;
        return;
    }

    if (p.src_code == NC_IQ2_XXS || p.src_code == NC_IQ2_XS || p.src_code == NC_IQ2_S) {
        const ulong src_b = (p.src_code == NC_IQ2_XXS) ? 66ul : ((p.src_code == NC_IQ2_XS) ? 74ul : 82ul);
        device const uchar* blk = src + ulong(sb) * src_b;
        device uchar* out = dst + ulong(sb) * 108ul;
        const ushort d_u16 = ushort(nc_ld16(blk));
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint g24[4];
            uchar scb = 0u;
            if (p.src_code == NC_IQ2_XXS) {
                device const uchar* gidx = blk + 2u + ib * 8u;
                const uint aux = nc_ld32(gidx + 4u);
                const uchar sc4 = uchar(aux >> 28);
                scb = uchar(sc4 | (sc4 << 4));
                for (uint l = 0u; l < 4u; ++l) {
                    const ulong gv = iq->iq2xxs_grid[gidx[l]];
                    const uchar sgn = iq->ksigns_iq2xs[(aux >> (7u * l)) & 127u];
                    uint bits = 0u;
                    for (uint j = 0u; j < 8u; ++j)
                        bits |= uint(nc_rp_iq2_enc(uchar((gv >> (8u * j)) & 0xFFu), (sgn & (1u << j)) != 0u)) << (3u * j);
                    g24[l] = bits;
                }
            } else if (p.src_code == NC_IQ2_XS) {
                scb = blk[66u + ib];
                for (uint l = 0u; l < 4u; ++l) {
                    const uint qw = nc_ld16(blk + 2u + (ib * 4u + l) * 2u);
                    const ulong gv = iq->iq2xs_grid[qw & 511u];
                    const uchar sgn = iq->ksigns_iq2xs[qw >> 9];
                    uint bits = 0u;
                    for (uint j = 0u; j < 8u; ++j)
                        bits |= uint(nc_rp_iq2_enc(uchar((gv >> (8u * j)) & 0xFFu), (sgn & (1u << j)) != 0u)) << (3u * j);
                    g24[l] = bits;
                }
            } else {
                scb = blk[74u + ib];
                const uchar hb = blk[66u + ib];
                for (uint l = 0u; l < 4u; ++l) {
                    const uint idx = uint(blk[2u + ib * 4u + l]) | ((uint(hb) << (8u - 2u * l)) & 0x300u);
                    const ulong gv = iq->iq2s_grid[idx];
                    const uchar sgn = blk[34u + ib * 4u + l];
                    uint bits = 0u;
                    for (uint j = 0u; j < 8u; ++j)
                        bits |= uint(nc_rp_iq2_enc(uchar((gv >> (8u * j)) & 0xFFu), (sgn & (1u << j)) != 0u)) << (3u * j);
                    g24[l] = bits;
                }
            }
            device uint* up = (device uint*)(out + ib * 12u);
            up[0] = g24[0] | (g24[1] << 24);
            up[1] = (g24[1] >> 8) | (g24[2] << 16);
            up[2] = (g24[2] >> 16) | (g24[3] << 8);
            out[96u + ib] = scb;
        }
        *(device ushort*)(out + 104u) = d_u16;
        *(device ushort*)(out + 106u) = 0u;
        return;
    }

    if (p.src_code == NC_IQ3_S) {
        device const uchar* blk = src + ulong(sb) * 110ul;
        device uchar* out = dst + ulong(sb) * 136ul;
        const ushort d_u16 = ushort(nc_ld16(blk));
        const uint scw = nc_ld32(blk + 106u);
        for (uint ib = 0u; ib < 8u; ++ib) {
            const uchar hb = blk[66u + ib];
            for (uint l = 0u; l < 4u; ++l) {
                const uint lane = ib * 4u + l;
                const uint i0 = uint(blk[2u + lane * 2u + 0u]) | ((uint(hb) << (8u - 2u * l)) & 256u);
                const uint i1 = uint(blk[2u + lane * 2u + 1u]) | ((uint(hb) << (7u - 2u * l)) & 256u);
                const uint g0 = iq->iq3s_grid[i0];
                const uint g1 = iq->iq3s_grid[i1];
                const uchar s = blk[74u + lane];
                uint v = 0u;
                for (uint j = 0u; j < 4u; ++j) {
                    const int m0 = int((g0 >> (8u * j)) & 0xFFu);
                    const int m1 = int((g1 >> (8u * j)) & 0xFFu);
                    const uint q0 = uint(((s & (1u << j)) ? -m0 : m0) + 15) >> 1;
                    const uint q1 = uint(((s & (1u << (j + 4u))) ? -m1 : m1) + 15) >> 1;
                    v |= (q0 << (4u * j)) | (q1 << (16u + 4u * j));
                }
                *(device uint*)(out + lane * 4u) = v;
            }
        }
        *(device uint*)(out + 128u) = scw;
        *(device ushort*)(out + 132u) = d_u16;
        *(device ushort*)(out + 134u) = 0u;
        return;
    }

    if (p.src_code == NC_IQ3_XXS) {
        device const uchar* blk = src + ulong(sb) * 98ul;
        device uchar* out = dst + ulong(sb) * 136ul;
        const ushort d_u16 = ushort(nc_ld16(blk));
        uint sc8 = 0u;
        for (uint ib = 0u; ib < 8u; ++ib) {
            const uint aux = nc_ld32(blk + 66u + ib * 4u);
            sc8 |= ((aux >> 28) << (4u * ib));
            for (uint l = 0u; l < 4u; ++l) {
                const uint lane = ib * 4u + l;
                const uchar s = iq->ksigns_iq2xs[(aux >> (7u * l)) & 127u];
                const uint g0 = iq->iq3xxs_grid[blk[2u + lane * 2u + 0u]];
                const uint g1 = iq->iq3xxs_grid[blk[2u + lane * 2u + 1u]];
                uint v = 0u;
                for (uint j = 0u; j < 4u; ++j) {
                    const uint m0 = (g0 >> (8u * j)) & 0xFFu;
                    const uint m1 = (g1 >> (8u * j)) & 0xFFu;
                    const uint idx0 = (m0 == 62u) ? 7u : ((m0 - 4u) >> 3);
                    const uint idx1 = (m1 == 62u) ? 7u : ((m1 - 4u) >> 3);
                    const uint q0 = idx0 | ((s & (1u << j)) ? 8u : 0u);
                    const uint q1 = idx1 | ((s & (1u << (j + 4u))) ? 8u : 0u);
                    v |= (q0 << (4u * j)) | (q1 << (16u + 4u * j));
                }
                *(device uint*)(out + lane * 4u) = v;
            }
        }
        *(device uint*)(out + 128u) = sc8;
        *(device ushort*)(out + 132u) = d_u16;
        *(device ushort*)(out + 134u) = 0u;
        return;
    }
}

// ---- Dedicated Zero-Switch Fast Decode GEMVs for IQ4_XS, Q8_0, RP_Q4_3S, RP_Q3 (T = 1..4) ----

template <int NT>
kernel void nc_gemv_iq4xs(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    const uint nsb = p.K >> 8;
    const ulong rb = ulong(nsb) * 136ul;
    device const uchar* rp0 = W + ulong(row0) * rb;
    device const uchar* rp1 = rp0 + rb;
    const uint ib = lane >> 2, l = lane & 3u;
    const uint qoff = 8u + ib * 16u + (l & 1u) * 8u;
    const uint sh = (l < 2u) ? 0u : 4u;
    const uint scl_sh = 4u * ib;
    const uint sch_sh = 2u * ib;
    const uint xo = lane * 8u;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (uint sb = 0u; sb < nsb; ++sb) {
        device const uchar* b0 = rp0 + ulong(sb) * 136ul;
        device const uchar* b1 = rp1 + ulong(sb) * 136ul;
        const uint2 h0 = *(device const uint2*)b0;
        const uint2 h1 = *(device const uint2*)b1;
        const float d0 = float(as_type<half>(ushort(h0.x & 0xFFFFu)));
        const float d1 = float(as_type<half>(ushort(h1.x & 0xFFFFu)));
        const int ls0 = int(((h0.y >> scl_sh) & 0x0Fu) | ((((h0.x >> 16) >> sch_sh) & 3u) << 4));
        const int ls1 = int(((h1.y >> scl_sh) & 0x0Fu) | ((((h1.x >> 16) >> sch_sh) & 3u) << 4));
        const float s0 = d0 * float(ls0 - 32);
        const float s1 = d1 * float(ls1 - 32);
        const uint2 q0 = *(device const uint2*)(b0 + qoff);
        const uint2 q1 = *(device const uint2*)(b1 + qoff);
        const float4 w0a = nc_iq4nl_poly4((q0.x >> sh) & 0x0F0F0F0Fu);
        const float4 w0b = nc_iq4nl_poly4((q0.y >> sh) & 0x0F0F0F0Fu);
        const float4 w1a = nc_iq4nl_poly4((q1.x >> sh) & 0x0F0F0F0Fu);
        const float4 w1b = nc_iq4nl_poly4((q1.y >> sh) & 0x0F0F0F0Fu);
        const uint xbase = sb * 256u + xo;
#pragma clang loop unroll(full)
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * p.ldx + xbase);
            const float4 a = xp[0], b = xp[1];
            acc0[t] = fma(s0, dot(w0a, a) + dot(w0b, b), acc0[t]);
            acc1[t] = fma(s1, dot(w1a, a) + dot(w1b, b), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
    if (lane == 0u) {
        for (int t = 0; t < NT; ++t) {
            if (t0 + uint(t) < p.M) {
                device float* o = y + ulong(t0 + uint(t)) * p.ldy + row0;
                const float v0 = p.pad ? nc_relu2(acc0[t]) : acc0[t];
                const float v1 = p.pad ? nc_relu2(acc1[t]) : acc1[t];
                o[0] = p.acc ? (o[0] + v0) : v0;
                o[1] = p.acc ? (o[1] + v1) : v1;
            }
        }
    }
}
template [[host_name("nc_gemv_iq4xs_1")]] kernel void nc_gemv_iq4xs<1>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_iq4xs_2")]] kernel void nc_gemv_iq4xs<2>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_iq4xs_3")]] kernel void nc_gemv_iq4xs<3>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_iq4xs_4")]] kernel void nc_gemv_iq4xs<4>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);

template <int NT>
kernel void nc_gemv_q8_0(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                         device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    const uint nsb = p.K >> 8;
    const ulong rb = ulong(nsb) * 272ul;
    device const uchar* rp0 = W + ulong(row0) * rb;
    device const uchar* rp1 = rp0 + rb;
    const uint ib = lane >> 2, l = lane & 3u;
    const uint boff = ib * 34u;
    const uint qoff = 2u + l * 8u;
    const uint xo = lane * 8u;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (uint sb = 0u; sb < nsb; ++sb) {
        device const uchar* b0 = rp0 + ulong(sb) * 272ul + boff;
        device const uchar* b1 = rp1 + ulong(sb) * 272ul + boff;
        const float d0 = nc_f16_2b(b0), d1 = nc_f16_2b(b1);
        device const char2* q0 = (device const char2*)(b0 + qoff);
        device const char2* q1 = (device const char2*)(b1 + qoff);
        const float4 w0a = float4(float2(q0[0]), float2(q0[1])), w0b = float4(float2(q0[2]), float2(q0[3]));
        const float4 w1a = float4(float2(q1[0]), float2(q1[1])), w1b = float4(float2(q1[2]), float2(q1[3]));
        const uint xbase = sb * 256u + xo;
#pragma clang loop unroll(full)
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * p.ldx + xbase);
            const float4 a = xp[0], b = xp[1];
            acc0[t] = fma(d0, dot(w0a, a) + dot(w0b, b), acc0[t]);
            acc1[t] = fma(d1, dot(w1a, a) + dot(w1b, b), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
    if (lane == 0u) {
        for (int t = 0; t < NT; ++t) {
            if (t0 + uint(t) < p.M) {
                device float* o = y + ulong(t0 + uint(t)) * p.ldy + row0;
                const float v0 = p.pad ? nc_relu2(acc0[t]) : acc0[t];
                const float v1 = p.pad ? nc_relu2(acc1[t]) : acc1[t];
                o[0] = p.acc ? (o[0] + v0) : v0;
                o[1] = p.acc ? (o[1] + v1) : v1;
            }
        }
    }
}
template [[host_name("nc_gemv_q8_0_1")]] kernel void nc_gemv_q8_0<1>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_q8_0_2")]] kernel void nc_gemv_q8_0<2>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_q8_0_3")]] kernel void nc_gemv_q8_0<3>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_q8_0_4")]] kernel void nc_gemv_q8_0<4>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);

template <int NT>
kernel void nc_gemv_rp_q4_3s(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                             device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    const uint nsb = p.K >> 8;
    const ulong rb = ulong(nsb) * 136ul;
    device const uchar* rp0 = W + ulong(row0) * rb;
    device const uchar* rp1 = rp0 + rb;
    const uint sc_sh = 4u * (lane >> 2);
    const uint po = lane * 4u;
    const uint xo = lane * 8u;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (uint sb = 0u; sb < nsb; ++sb) {
        device const uchar* b0 = rp0 + ulong(sb) * 136ul;
        device const uchar* b1 = rp1 + ulong(sb) * 136ul;
        const float s0 = 2.0f * float(*(device const half*)(b0 + 132u)) * float(1u + 2u * ((*(device const uint*)(b0 + 128u) >> sc_sh) & 0x0Fu));
        const float s1 = 2.0f * float(*(device const half*)(b1 + 132u)) * float(1u + 2u * ((*(device const uint*)(b1 + 128u) >> sc_sh) & 0x0Fu));
        const uint v0 = *(device const uint*)(b0 + po);
        const uint v1 = *(device const uint*)(b1 + po);
        const float4 q0e = float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu)) - float4(7.5f);
        const float4 q0o = float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
        const float4 q1e = float4(as_type<uchar4>(v1 & 0x0F0F0F0Fu)) - float4(7.5f);
        const float4 q1o = float4(as_type<uchar4>((v1 >> 4) & 0x0F0F0F0Fu)) - float4(7.5f);
        const uint xbase = sb * 256u + xo;
#pragma clang loop unroll(full)
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * p.ldx + xbase);
            const float4 a = xp[0], b = xp[1];
            const float4 xe = float4(a.x, a.z, b.x, b.z);
            const float4 xo_v = float4(a.y, a.w, b.y, b.w);
            acc0[t] = fma(s0, dot(q0e, xe) + dot(q0o, xo_v), acc0[t]);
            acc1[t] = fma(s1, dot(q1e, xe) + dot(q1o, xo_v), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
    if (lane == 0u) {
        for (int t = 0; t < NT; ++t) {
            if (t0 + uint(t) < p.M) {
                device float* o = y + ulong(t0 + uint(t)) * p.ldy + row0;
                const float v0 = p.pad ? nc_relu2(acc0[t]) : acc0[t];
                const float v1 = p.pad ? nc_relu2(acc1[t]) : acc1[t];
                o[0] = p.acc ? (o[0] + v0) : v0;
                o[1] = p.acc ? (o[1] + v1) : v1;
            }
        }
    }
}
template [[host_name("nc_gemv_rp_q4_3s_1")]] kernel void nc_gemv_rp_q4_3s<1>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q4_3s_2")]] kernel void nc_gemv_rp_q4_3s<2>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q4_3s_3")]] kernel void nc_gemv_rp_q4_3s<3>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q4_3s_4")]] kernel void nc_gemv_rp_q4_3s<4>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);

template <int NT>
kernel void nc_gemv_rp_q8_0(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                            device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    const uint nsb = p.K >> 8;
    const ulong rb = ulong(nsb) * 272ul;
    device const uchar* rp0 = W + ulong(row0) * rb;
    device const uchar* rp1 = rp0 + rb;
    const uint ib = lane >> 2;
    const uint po = lane * 8u;
    const uint xo = lane * 8u;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
#pragma clang loop unroll_count(2)
    for (uint sb = 0u; sb < nsb; ++sb) {
        device const uchar* b0 = rp0 + ulong(sb) * 272ul;
        device const uchar* b1 = rp1 + ulong(sb) * 272ul;
        const float d0 = float(((device const half*)(b0 + 256u))[ib]);
        const float d1 = float(((device const half*)(b1 + 256u))[ib]);
        const uint2 q0 = *(device const uint2*)(b0 + po);
        const uint2 q1 = *(device const uint2*)(b1 + po);
        const float4 w0a = float4(as_type<char4>(q0.x)), w0b = float4(as_type<char4>(q0.y));
        const float4 w1a = float4(as_type<char4>(q1.x)), w1b = float4(as_type<char4>(q1.y));
        const uint xbase = sb * 256u + xo;
#pragma clang loop unroll(full)
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * p.ldx + xbase);
            const float4 a = xp[0], b = xp[1];
            acc0[t] = fma(d0, dot(w0a, a) + dot(w0b, b), acc0[t]);
            acc1[t] = fma(d1, dot(w1a, a) + dot(w1b, b), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
    if (lane == 0u) {
        for (int t = 0; t < NT; ++t) {
            if (t0 + uint(t) < p.M) {
                device float* o = y + ulong(t0 + uint(t)) * p.ldy + row0;
                const float v0 = p.pad ? nc_relu2(acc0[t]) : acc0[t];
                const float v1 = p.pad ? nc_relu2(acc1[t]) : acc1[t];
                o[0] = p.acc ? (o[0] + v0) : v0;
                o[1] = p.acc ? (o[1] + v1) : v1;
            }
        }
    }
}
template [[host_name("nc_gemv_rp_q8_0_1")]] kernel void nc_gemv_rp_q8_0<1>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q8_0_2")]] kernel void nc_gemv_rp_q8_0<2>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q8_0_3")]] kernel void nc_gemv_rp_q8_0<3>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q8_0_4")]] kernel void nc_gemv_rp_q8_0<4>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);

template <int NT>
kernel void nc_gemv_rp_q3(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    const uint nsb = p.K >> 8;
    const ulong rb = ulong(nsb) * 108ul;
    device const uchar* rp0 = W + ulong(row0) * rb;
    device const uchar* rp1 = rp0 + rb;
    const uint ib = lane >> 2, l = lane & 3u;
    const uint uoff = ib * 12u + min(l, 2u) * 4u;
    const uint sh_hi = l << 3;
    const uint sh_lo = (4u - l) << 3;
    const uint sc_off = 96u + ib;
    const uint xo = lane * 8u;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
#pragma clang loop unroll_count(2)
    for (uint sb = 0u; sb < nsb; ++sb) {
        device const uchar* b0 = rp0 + ulong(sb) * 108ul;
        device const uchar* b1 = rp1 + ulong(sb) * 108ul;
        const uchar sc0 = b0[sc_off], sc1 = b1[sc_off];
        const float s0 = float(*(device const half*)(b0 + 104u)) * (0.5f + float((l < 2u) ? (sc0 & 0x0Fu) : (sc0 >> 4))) * 0.25f;
        const float s1 = float(*(device const half*)(b1 + 104u)) * (0.5f + float((l < 2u) ? (sc1 & 0x0Fu) : (sc1 >> 4))) * 0.25f;
        const uint w0 = *(device const uint*)(b0 + uoff);
        const uint w1 = *(device const uint*)(b1 + uoff);
        const uint w0p = simd_shuffle_up(w0, 1);
        const uint w1p = simd_shuffle_up(w1, 1);
        const uint bits0 = (l == 0u) ? w0 : ((w0p >> sh_lo) | (w0 << sh_hi));
        const uint bits1 = (l == 0u) ? w1 : ((w1p >> sh_lo) | (w1 << sh_hi));
        const float4 w0a = nc_rp_q3_dec4(bits0), w0b = nc_rp_q3_dec4(bits0 >> 12);
        const float4 w1a = nc_rp_q3_dec4(bits1), w1b = nc_rp_q3_dec4(bits1 >> 12);
        const uint xbase = sb * 256u + xo;
#pragma clang loop unroll(full)
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * p.ldx + xbase);
            const float4 a = xp[0], b = xp[1];
            acc0[t] = fma(s0, dot(w0a, a) + dot(w0b, b), acc0[t]);
            acc1[t] = fma(s1, dot(w1a, a) + dot(w1b, b), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
    if (lane == 0u) {
        for (int t = 0; t < NT; ++t) {
            if (t0 + uint(t) < p.M) {
                device float* o = y + ulong(t0 + uint(t)) * p.ldy + row0;
                const float v0 = p.pad ? nc_relu2(acc0[t]) : acc0[t];
                const float v1 = p.pad ? nc_relu2(acc1[t]) : acc1[t];
                o[0] = p.acc ? (o[0] + v0) : v0;
                o[1] = p.acc ? (o[1] + v1) : v1;
            }
        }
    }
}
template [[host_name("nc_gemv_rp_q3_1")]] kernel void nc_gemv_rp_q3<1>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q3_2")]] kernel void nc_gemv_rp_q3<2>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q3_3")]] kernel void nc_gemv_rp_q3<3>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q3_4")]] kernel void nc_gemv_rp_q3<4>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);

template <int NT>
kernel void nc_gemv_rp_q4_3xxs(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                               device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                               uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    const uint nsb = p.K >> 8;
    const ulong rb = ulong(nsb) * 136ul;
    device const uchar* rp0 = W + ulong(row0) * rb;
    device const uchar* rp1 = rp0 + rb;
    const uint sc_sh = 4u * (lane >> 2);
    const uint po = lane * 4u;
    const uint xo = lane * 8u;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
#pragma clang loop unroll_count(2)
    for (uint sb = 0u; sb < nsb; ++sb) {
        device const uchar* b0 = rp0 + ulong(sb) * 136ul;
        device const uchar* b1 = rp1 + ulong(sb) * 136ul;
        const float s0 = float(*(device const half*)(b0 + 132u)) * (0.5f + float((*(device const uint*)(b0 + 128u) >> sc_sh) & 0x0Fu)) * 0.5f;
        const float s1 = float(*(device const half*)(b1 + 132u)) * (0.5f + float((*(device const uint*)(b1 + 128u) >> sc_sh) & 0x0Fu)) * 0.5f;
        const uint v0 = *(device const uint*)(b0 + po);
        const uint v1 = *(device const uint*)(b1 + po);
        const float4 w0e = nc_rp_q4_3xxs_dec4(v0 & 0x0F0F0F0Fu), w0o = nc_rp_q4_3xxs_dec4((v0 >> 4) & 0x0F0F0F0Fu);
        const float4 w1e = nc_rp_q4_3xxs_dec4(v1 & 0x0F0F0F0Fu), w1o = nc_rp_q4_3xxs_dec4((v1 >> 4) & 0x0F0F0F0Fu);
        const float4 w0a = float4(w0e.x, w0o.x, w0e.y, w0o.y), w0b = float4(w0e.z, w0o.z, w0e.w, w0o.w);
        const float4 w1a = float4(w1e.x, w1o.x, w1e.y, w1o.y), w1b = float4(w1e.z, w1o.z, w1e.w, w1o.w);
        const uint xbase = sb * 256u + xo;
#pragma clang loop unroll(full)
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * p.ldx + xbase);
            const float4 a = xp[0], b = xp[1];
            acc0[t] = fma(s0, dot(w0a, a) + dot(w0b, b), acc0[t]);
            acc1[t] = fma(s1, dot(w1a, a) + dot(w1b, b), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
    if (lane == 0u) {
        for (int t = 0; t < NT; ++t) {
            if (t0 + uint(t) < p.M) {
                device float* o = y + ulong(t0 + uint(t)) * p.ldy + row0;
                const float v0 = p.pad ? nc_relu2(acc0[t]) : acc0[t];
                const float v1 = p.pad ? nc_relu2(acc1[t]) : acc1[t];
                o[0] = p.acc ? (o[0] + v0) : v0;
                o[1] = p.acc ? (o[1] + v1) : v1;
            }
        }
    }
}
template [[host_name("nc_gemv_rp_q4_3xxs_1")]] kernel void nc_gemv_rp_q4_3xxs<1>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q4_3xxs_2")]] kernel void nc_gemv_rp_q4_3xxs<2>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q4_3xxs_3")]] kernel void nc_gemv_rp_q4_3xxs<3>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_rp_q4_3xxs_4")]] kernel void nc_gemv_rp_q4_3xxs<4>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);

template <int NT>
kernel void nc_gemv_q4_k(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                         device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    const uint nsb = p.K >> 8;
    const ulong rb = ulong(nsb) * 144ul;
    device const uchar* rp0 = W + ulong(row0) * rb;
    device const uchar* rp1 = rp0 + rb;
    const uint ib = lane >> 2, l = lane & 3u;
    const uint qoff = 16u + ((ib >> 1) << 5) + l * 8u;
    const uint sh = (ib & 1u) ? 4u : 0u;
    const uint xo = lane * 8u;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
#pragma clang loop unroll_count(2)
    for (uint sb = 0u; sb < nsb; ++sb) {
        device const uchar* b0 = rp0 + ulong(sb) * 144ul;
        device const uchar* b1 = rp1 + ulong(sb) * 144ul;
        const uint dp0 = *(device const uint*)b0, dp1 = *(device const uint*)b1;
        uint sc0 = 0u, mn0 = 0u, sc1 = 0u, mn1 = 0u;
        nc_k4_sc_mn(ib, b0 + 4u, sc0, mn0);
        nc_k4_sc_mn(ib, b1 + 4u, sc1, mn1);
        const float dl0 = float(as_type<half>(ushort(dp0 & 0xFFFFu))) * float(sc0);
        const float ml0 = -float(as_type<half>(ushort(dp0 >> 16))) * float(mn0);
        const float dl1 = float(as_type<half>(ushort(dp1 & 0xFFFFu))) * float(sc1);
        const float ml1 = -float(as_type<half>(ushort(dp1 >> 16))) * float(mn1);
        const uint2 q0 = *(device const uint2*)(b0 + qoff);
        const uint2 q1 = *(device const uint2*)(b1 + qoff);
        const float4 w0a = fma(float4(dl0), float4(as_type<uchar4>((q0.x >> sh) & 0x0F0F0F0Fu)), float4(ml0));
        const float4 w0b = fma(float4(dl0), float4(as_type<uchar4>((q0.y >> sh) & 0x0F0F0F0Fu)), float4(ml0));
        const float4 w1a = fma(float4(dl1), float4(as_type<uchar4>((q1.x >> sh) & 0x0F0F0F0Fu)), float4(ml1));
        const float4 w1b = fma(float4(dl1), float4(as_type<uchar4>((q1.y >> sh) & 0x0F0F0F0Fu)), float4(ml1));
        const uint xbase = sb * 256u + xo;
#pragma clang loop unroll(full)
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + ulong(t0 + uint(t)) * p.ldx + xbase);
            const float4 a = xp[0], b = xp[1];
            acc0[t] = fma(1.0f, dot(w0a, a) + dot(w0b, b), acc0[t]);
            acc1[t] = fma(1.0f, dot(w1a, a) + dot(w1b, b), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
    if (lane == 0u) {
        for (int t = 0; t < NT; ++t) {
            if (t0 + uint(t) < p.M) {
                device float* o = y + ulong(t0 + uint(t)) * p.ldy + row0;
                const float v0 = p.pad ? nc_relu2(acc0[t]) : acc0[t];
                const float v1 = p.pad ? nc_relu2(acc1[t]) : acc1[t];
                o[0] = p.acc ? (o[0] + v0) : v0;
                o[1] = p.acc ? (o[1] + v1) : v1;
            }
        }
    }
}
template [[host_name("nc_gemv_q4_k_1")]] kernel void nc_gemv_q4_k<1>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_q4_k_2")]] kernel void nc_gemv_q4_k<2>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_q4_k_3")]] kernel void nc_gemv_q4_k<3>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);
template [[host_name("nc_gemv_q4_k_4")]] kernel void nc_gemv_q4_k<4>(device const uchar*, device const float*, device float*, constant GemvP&, uint2, uint, uint);

// ---- GGUF Fast (Zero-LUT Repacked) & Raw IQ GEMV / Multi-GEMV-6 / Act ----

template <int NT>
kernel void nc_gemv_gguf(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                         device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                         device const uchar* e8p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    if (row0 + 1u < p.rows) {
        NC_FOR_GGUF_FAST_CODE(p.code, nc_row_dot2_t<NCC, NT>(W, row0, p.rows, p.K, e8p, lane, int(p.M), x, p.ldx, t0, acc0, acc1);)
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
        NC_FOR_GGUF_FAST_CODE(p.code, nc_row_dot_t<NCC, NT>(W, row0, p.rows, p.K, e8p, lane, int(p.M), x, p.ldx, t0, acc0);)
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
template [[host_name("nc_gemv_gguf_1")]] kernel void nc_gemv_gguf<1>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_gguf_2")]] kernel void nc_gemv_gguf<2>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_gguf_3")]] kernel void nc_gemv_gguf<3>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_gguf_4")]] kernel void nc_gemv_gguf<4>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_gguf_8")]] kernel void nc_gemv_gguf<8>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);

template <int NT>
kernel void nc_gemv_iq(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                       device const uchar* e8p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    if (row0 + 1u < p.rows) {
        NC_FOR_GGUF_RAW_CODE(p.code, nc_row_dot2_t<NCC, NT>(W, row0, p.rows, p.K, e8p, lane, int(p.M), x, p.ldx, t0, acc0, acc1);)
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
        NC_FOR_GGUF_RAW_CODE(p.code, nc_row_dot_t<NCC, NT>(W, row0, p.rows, p.K, e8p, lane, int(p.M), x, p.ldx, t0, acc0);)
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
template [[host_name("nc_gemv_iq_1")]] kernel void nc_gemv_iq<1>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_iq_2")]] kernel void nc_gemv_iq<2>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_iq_3")]] kernel void nc_gemv_iq<3>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_iq_4")]] kernel void nc_gemv_iq<4>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_iq_8")]] kernel void nc_gemv_iq<8>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);

struct MultiP6 {
    uint njobs, M, ldx0, ldx1;
    MJob jobs[6];
};

template <int NT>
kernel void nc_multi_gemv6_gguf(device const uchar* W [[buffer(0)]], device const float* x0 [[buffer(1)]],
                                device const float* x1 [[buffer(2)]], device float* y [[buffer(3)]],
                                constant MultiP6& p [[buffer(4)]], device const uchar* e8p [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint j = 0u;
    for (uint i = 1u; i < p.njobs; ++i)
        if (tg.x >= p.jobs[i].tile0) j = i;
    const MJob jb = p.jobs[j];
    const uint row0 = ((tg.x - jb.tile0) * 4u + sg) * 2u;
    if (row0 >= jb.rows) return;
    device const float* x = jb.xsel ? x1 : x0;
    const uint ldx = jb.xsel ? p.ldx1 : p.ldx0;
    device const uchar* base = W + (ulong(jb.w_hi) << 32 | ulong(jb.w_lo));
    const uint t0 = tg.y * NT;
    if (row0 + 1u < jb.rows) {
        float acc0[NT], acc1[NT];
        for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        NC_FOR_GGUF_FAST_CODE(jb.code, nc_row_dot2_t<NCC, NT>(base, row0, jb.rows, jb.K, e8p, lane, int(p.M), x, ldx, t0, acc0, acc1);)
        for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
        if (lane == 0u) {
            for (int t = 0; t < NT; ++t) {
                if (t0 + uint(t) < p.M) {
                    const ulong o = ulong(t0 + t) * jb.ldy + jb.y_off + row0;
                    y[o] = acc0[t];
                    y[o + 1u] = acc1[t];
                }
            }
        }
    } else {
        float acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        NC_FOR_GGUF_FAST_CODE(jb.code, nc_row_dot_t<NCC, NT>(base, row0, jb.rows, jb.K, e8p, lane, int(p.M), x, ldx, t0, acc);)
        for (int t = 0; t < NT; ++t) acc[t] = simd_sum(acc[t]);
        if (lane == 0u)
            for (int t = 0; t < NT; ++t)
                if (t0 + uint(t) < p.M) y[ulong(t0 + t) * jb.ldy + jb.y_off + row0] = acc[t];
    }
}
template [[host_name("nc_multi_gemv6_gguf_1")]] kernel void nc_multi_gemv6_gguf<1>(device const uchar*, device const float*, device const float*, device float*, constant MultiP6&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv6_gguf_2")]] kernel void nc_multi_gemv6_gguf<2>(device const uchar*, device const float*, device const float*, device float*, constant MultiP6&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv6_gguf_3")]] kernel void nc_multi_gemv6_gguf<3>(device const uchar*, device const float*, device const float*, device float*, constant MultiP6&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv6_gguf_4")]] kernel void nc_multi_gemv6_gguf<4>(device const uchar*, device const float*, device const float*, device float*, constant MultiP6&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv6_gguf_8")]] kernel void nc_multi_gemv6_gguf<8>(device const uchar*, device const float*, device const float*, device float*, constant MultiP6&, device const uchar*, uint2, uint, uint);

template <int NT>
kernel void nc_multi_gemv6_iq(device const uchar* W [[buffer(0)]], device const float* x0 [[buffer(1)]],
                              device const float* x1 [[buffer(2)]], device float* y [[buffer(3)]],
                              constant MultiP6& p [[buffer(4)]], device const uchar* e8p [[buffer(5)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint j = 0u;
    for (uint i = 1u; i < p.njobs; ++i)
        if (tg.x >= p.jobs[i].tile0) j = i;
    const MJob jb = p.jobs[j];
    const uint row0 = ((tg.x - jb.tile0) * 4u + sg) * 2u;
    if (row0 >= jb.rows) return;
    device const float* x = jb.xsel ? x1 : x0;
    const uint ldx = jb.xsel ? p.ldx1 : p.ldx0;
    device const uchar* base = W + (ulong(jb.w_hi) << 32 | ulong(jb.w_lo));
    const uint t0 = tg.y * NT;
    if (row0 + 1u < jb.rows) {
        float acc0[NT], acc1[NT];
        for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
        NC_FOR_GGUF_RAW_CODE(jb.code, nc_row_dot2_t<NCC, NT>(base, row0, jb.rows, jb.K, e8p, lane, int(p.M), x, ldx, t0, acc0, acc1);)
        for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
        if (lane == 0u) {
            for (int t = 0; t < NT; ++t) {
                if (t0 + uint(t) < p.M) {
                    const ulong o = ulong(t0 + t) * jb.ldy + jb.y_off + row0;
                    y[o] = acc0[t];
                    y[o + 1u] = acc1[t];
                }
            }
        }
    } else {
        float acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        NC_FOR_GGUF_RAW_CODE(jb.code, nc_row_dot_t<NCC, NT>(base, row0, jb.rows, jb.K, e8p, lane, int(p.M), x, ldx, t0, acc);)
        for (int t = 0; t < NT; ++t) acc[t] = simd_sum(acc[t]);
        if (lane == 0u)
            for (int t = 0; t < NT; ++t)
                if (t0 + uint(t) < p.M) y[ulong(t0 + t) * jb.ldy + jb.y_off + row0] = acc[t];
    }
}
template [[host_name("nc_multi_gemv6_iq_1")]] kernel void nc_multi_gemv6_iq<1>(device const uchar*, device const float*, device const float*, device float*, constant MultiP6&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv6_iq_2")]] kernel void nc_multi_gemv6_iq<2>(device const uchar*, device const float*, device const float*, device float*, constant MultiP6&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv6_iq_3")]] kernel void nc_multi_gemv6_iq<3>(device const uchar*, device const float*, device const float*, device float*, constant MultiP6&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv6_iq_4")]] kernel void nc_multi_gemv6_iq<4>(device const uchar*, device const float*, device const float*, device float*, constant MultiP6&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_multi_gemv6_iq_8")]] kernel void nc_multi_gemv6_iq<8>(device const uchar*, device const float*, device const float*, device float*, constant MultiP6&, device const uchar*, uint2, uint, uint);

// Dense FFN w1 + relu2 WITHOUT FWHT (GGUF Q8_0 / any GGUF code)
template <int NT>
kernel void nc_gemv_act_gguf(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                             device float* y [[buffer(2)]], constant GemvP& p [[buffer(3)]],
                             device const uchar* e8p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (tg.x * 4u + sg) * 2u;
    if (row0 >= p.rows) return;
    const uint t0 = tg.y * NT;
    float acc0[NT], acc1[NT];
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    NC_FOR_GGUF_RAW_CODE(p.code, nc_row_dot2_t<NCC, NT>(W, row0, p.rows, p.K, e8p, lane, int(p.M), x, p.ldx, t0, acc0, acc1);)
    for (int t = 0; t < NT; ++t) { acc0[t] = simd_sum(acc0[t]); acc1[t] = simd_sum(acc1[t]); }
    if (lane == 0u) {
        for (int t = 0; t < NT; ++t) {
            if (t0 + uint(t) < p.M) {
                device float* o = y + ulong(t0 + uint(t)) * p.ldy + row0;
                o[0] = nc_relu2(acc0[t]);
                o[1] = nc_relu2(acc1[t]);
            }
        }
    }
}
template [[host_name("nc_gemv_act_gguf_1")]] kernel void nc_gemv_act_gguf<1>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_act_gguf_2")]] kernel void nc_gemv_act_gguf<2>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_act_gguf_3")]] kernel void nc_gemv_act_gguf<3>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_act_gguf_4")]] kernel void nc_gemv_act_gguf<4>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);
template [[host_name("nc_gemv_act_gguf_8")]] kernel void nc_gemv_act_gguf<8>(device const uchar*, device const float*, device float*, constant GemvP&, device const uchar*, uint2, uint, uint);

// ---- Ultra-Lean Repacked MoE Kernels (Zero-LUT RP_Q2/RP_Q3/RP_Q4_3S/RP_Q4_3XXS) & Raw IQ Fallback ----

inline float2 nc_dot2_rp(uint code, device const uchar* rp, device const uchar* sp, ulong rb, uint sbytes, uint nsb,
                         device const float* xs, uint lane, device const uchar* e8p) {
    float2 r = float2(0.0f);
    NC_FOR_RP_EXP_CODE(code, r = nc_dot2_t<NCC>(rp, sp, rb, sbytes, nsb, xs, lane, e8p);)
    return r;
}

inline float nc_dot1_rp(uint code, device const uchar* rp, device const uchar* sp, uint nsb,
                        device const float* xs, uint lane, device const uchar* e8p) {
    float r = 0.0f;
    NC_FOR_RP_EXP_CODE(code, r = nc_dot1_t<NCC>(rp, sp, nsb, xs, lane, e8p);)
    return r;
}

inline float2 nc_dot2_iq(uint code, device const uchar* rp, device const uchar* sp, ulong rb, uint sbytes, uint nsb,
                         device const float* xs, uint lane, device const uchar* e8p) {
    float2 r = float2(0.0f);
    NC_FOR_RAW_EXP_CODE(code, r = nc_dot2_t<NCC>(rp, sp, rb, sbytes, nsb, xs, lane, e8p);)
    return r;
}

inline float nc_dot1_iq(uint code, device const uchar* rp, device const uchar* sp, uint nsb,
                        device const float* xs, uint lane, device const uchar* e8p) {
    float r = 0.0f;
    NC_FOR_RAW_EXP_CODE(code, r = nc_dot1_t<NCC>(rp, sp, nsb, xs, lane, e8p);)
    return r;
}

kernel void nc_moe_fused_rp(device const ExpertEntry* dir [[buffer(1)]],
                            device const int* idx [[buffer(2)]], device const float* x_raw [[buffer(3)]],
                            device const float* x_rot [[buffer(4)]], device float* y [[buffer(5)]],
                            constant FusedP& p [[buffer(6)]], device const uchar* e8p [[buffer(7)]],
                            device const uchar* shw [[buffer(8)]], device const float* shx [[buffer(9)]],
                            device float* shy [[buffer(10)]], uint tgid [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const bool s1 = (p.stage == 1u);
    if (tgid >= p.nrouted) {
        const uint row0 = ((tgid - p.nrouted) * 4u + sg) * 2u;
        if (row0 >= p.sh_rows) return;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p.T == 1u) { NC_FOR_GGUF_FAST_CODE(p.sh_code, nc_row_dot2_t<NCC, 1>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);) }
        else if (p.T == 2u) { NC_FOR_GGUF_FAST_CODE(p.sh_code, nc_row_dot2_t<NCC, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);) }
        else if (p.T == 3u) { NC_FOR_GGUF_FAST_CODE(p.sh_code, nc_row_dot2_t<NCC, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);) }
        else { NC_FOR_GGUF_FAST_CODE(p.sh_code, nc_row_dot2_t<NCC, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);) }
        for (uint t = 0u; t < p.T; ++t) { a0[t] = simd_sum(a0[t]); a1[t] = simd_sum(a1[t]); }
        if (lane == 0u) {
            for (uint t = 0u; t < p.T; ++t) {
                shy[ulong(t) * p.sh_rows + row0] = s1 ? nc_relu2(a0[t]) : a0[t];
                if (row0 + 1u < p.sh_rows) shy[ulong(t) * p.sh_rows + row0 + 1u] = s1 ? nc_relu2(a1[t]) : a1[t];
            }
        }
        return;
    }
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    const uint R = (p.R == 4u) ? 4u : (p.R == 2u) ? 2u : 1u;
    const uint per_q = rows / (4u * R);
    const uint q = tgid / per_q;
    const uint row0 = ((tgid - q * per_q) * 4u + sg) * R;
    const ExpertEntry e = dir[p.moe_slot * 512u + uint(idx[q])];
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    device const float* xs = s1 ? (x_raw + ulong(q / 10u) * 768ul) : (x_raw + ulong(q) * 4096ul);
    const ulong rb = nc_row_bytes(code, K);
    device const uchar* rp = W + ulong(row0) * rb;
    if (R == 4u) {
        const float2 v = nc_dot2_rp(code, rp, rp, rb, 0u, K >> 8, xs, lane, e8p);
        const float2 u = nc_dot2_rp(code, rp + 2ul * rb, rp, rb, 0u, K >> 8, xs, lane, e8p);
        const float s0 = simd_sum(v.x), s1v = simd_sum(v.y), s2 = simd_sum(u.x), s3 = simd_sum(u.y);
        if (lane == 0u) {
            const ulong o = ulong(q) * rows + row0;
            y[o] = s1 ? nc_relu2(s0) : s0; y[o + 1u] = s1 ? nc_relu2(s1v) : s1v;
            y[o + 2u] = s1 ? nc_relu2(s2) : s2; y[o + 3u] = s1 ? nc_relu2(s3) : s3;
        }
        return;
    }
    if (R == 2u) {
        const float2 v = nc_dot2_rp(code, rp, rp, rb, 0u, K >> 8, xs, lane, e8p);
        const float s0 = simd_sum(v.x), s1v = simd_sum(v.y);
        if (lane == 0u) {
            y[ulong(q) * rows + row0] = s1 ? nc_relu2(s0) : s0;
            y[ulong(q) * rows + row0 + 1u] = s1 ? nc_relu2(s1v) : s1v;
        }
        return;
    }
    const float s = simd_sum(nc_dot1_rp(code, rp, rp, K >> 8, xs, lane, e8p));
    if (lane == 0u) y[ulong(q) * rows + row0] = s1 ? nc_relu2(s) : s;
}

kernel void nc_moe_fused_iq(device const ExpertEntry* dir [[buffer(1)]],
                            device const int* idx [[buffer(2)]], device const float* x_raw [[buffer(3)]],
                            device const float* x_rot [[buffer(4)]], device float* y [[buffer(5)]],
                            constant FusedP& p [[buffer(6)]], device const uchar* e8p [[buffer(7)]],
                            device const uchar* shw [[buffer(8)]], device const float* shx [[buffer(9)]],
                            device float* shy [[buffer(10)]], uint tgid [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const bool s1 = (p.stage == 1u);
    if (tgid >= p.nrouted) {
        const uint row0 = ((tgid - p.nrouted) * 4u + sg) * 2u;
        if (row0 >= p.sh_rows) return;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p.sh_code == NC_RP_Q8_0) {
            if (p.T == 1u) nc_row_dot2_t<NC_RP_Q8_0, 1>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 2u) nc_row_dot2_t<NC_RP_Q8_0, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 3u) nc_row_dot2_t<NC_RP_Q8_0, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);
            else nc_row_dot2_t<NC_RP_Q8_0, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);
        } else if (p.sh_code == NC_Q8_0) {
            if (p.T == 1u) nc_row_dot2_t<NC_Q8_0, 1>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 2u) nc_row_dot2_t<NC_Q8_0, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 3u) nc_row_dot2_t<NC_Q8_0, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);
            else nc_row_dot2_t<NC_Q8_0, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);
        } else if (p.sh_code == NC_IQ4_XS) {
            if (p.T == 1u) nc_row_dot2_t<NC_IQ4_XS, 1>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 2u) nc_row_dot2_t<NC_IQ4_XS, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 3u) nc_row_dot2_t<NC_IQ4_XS, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);
            else nc_row_dot2_t<NC_IQ4_XS, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);
        } else {
            if (p.T == 1u) { NC_FOR_GGUF_RAW_CODE(p.sh_code, nc_row_dot2_t<NCC, 1>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);) }
            else if (p.T == 2u) { NC_FOR_GGUF_RAW_CODE(p.sh_code, nc_row_dot2_t<NCC, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);) }
            else if (p.T == 3u) { NC_FOR_GGUF_RAW_CODE(p.sh_code, nc_row_dot2_t<NCC, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);) }
            else { NC_FOR_GGUF_RAW_CODE(p.sh_code, nc_row_dot2_t<NCC, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);) }
        }
        for (uint t = 0u; t < p.T; ++t) { a0[t] = simd_sum(a0[t]); a1[t] = simd_sum(a1[t]); }
        if (lane == 0u) {
            for (uint t = 0u; t < p.T; ++t) {
                shy[ulong(t) * p.sh_rows + row0] = s1 ? nc_relu2(a0[t]) : a0[t];
                if (row0 + 1u < p.sh_rows) shy[ulong(t) * p.sh_rows + row0 + 1u] = s1 ? nc_relu2(a1[t]) : a1[t];
            }
        }
        return;
    }
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    const uint R = (p.R == 4u) ? 4u : (p.R == 2u) ? 2u : 1u;
    const uint per_q = rows / (4u * R);
    const uint q = tgid / per_q;
    const uint row0 = ((tgid - q * per_q) * 4u + sg) * R;
    const ExpertEntry e = dir[p.moe_slot * 512u + uint(idx[q])];
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    device const float* xs = s1 ? (x_raw + ulong(q / 10u) * 768ul) : (x_raw + ulong(q) * 4096ul);
    const ulong rb = nc_row_bytes(code, K);
    device const uchar* rp = W + ulong(row0) * rb;
    if (R == 4u) {
        const float2 v = nc_dot2_iq(code, rp, rp, rb, 0u, K >> 8, xs, lane, e8p);
        const float2 u = nc_dot2_iq(code, rp + 2ul * rb, rp, rb, 0u, K >> 8, xs, lane, e8p);
        const float s0 = simd_sum(v.x), s1v = simd_sum(v.y), s2 = simd_sum(u.x), s3 = simd_sum(u.y);
        if (lane == 0u) {
            const ulong o = ulong(q) * rows + row0;
            y[o] = s1 ? nc_relu2(s0) : s0; y[o + 1u] = s1 ? nc_relu2(s1v) : s1v;
            y[o + 2u] = s1 ? nc_relu2(s2) : s2; y[o + 3u] = s1 ? nc_relu2(s3) : s3;
        }
        return;
    }
    if (R == 2u) {
        const float2 v = nc_dot2_iq(code, rp, rp, rb, 0u, K >> 8, xs, lane, e8p);
        const float s0 = simd_sum(v.x), s1v = simd_sum(v.y);
        if (lane == 0u) {
            y[ulong(q) * rows + row0] = s1 ? nc_relu2(s0) : s0;
            y[ulong(q) * rows + row0 + 1u] = s1 ? nc_relu2(s1v) : s1v;
        }
        return;
    }
    const float s = simd_sum(nc_dot1_iq(code, rp, rp, K >> 8, xs, lane, e8p));
    if (lane == 0u) y[ulong(q) * rows + row0] = s1 ? nc_relu2(s) : s;
}

kernel void nc_moe_fused_dedup_rp(device const ExpertEntry* dir [[buffer(1)]],
                                  device const SmallExpGroup* groups [[buffer(2)]], device const uint* meta [[buffer(3)]],
                                  device const float* x_raw [[buffer(4)]], device const float* x_rot [[buffer(5)]],
                                  device float* y [[buffer(6)]], constant FusedP& p [[buffer(7)]],
                                  device const uchar* e8p [[buffer(8)]], device const uchar* shw [[buffer(9)]],
                                  device const float* shx [[buffer(10)]], device float* shy [[buffer(11)]],
                                  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const bool s1 = (p.stage == 1u);
    if (tgid >= p.nrouted) {
        const uint row0 = ((tgid - p.nrouted) * 4u + sg) * 2u;
        if (row0 >= p.sh_rows) return;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p.T == 2u) { NC_FOR_GGUF_FAST_CODE(p.sh_code, nc_row_dot2_t<NCC, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);) }
        else if (p.T == 3u) { NC_FOR_GGUF_FAST_CODE(p.sh_code, nc_row_dot2_t<NCC, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);) }
        else { NC_FOR_GGUF_FAST_CODE(p.sh_code, nc_row_dot2_t<NCC, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);) }
        for (uint t = 0u; t < p.T; ++t) { a0[t] = simd_sum(a0[t]); a1[t] = simd_sum(a1[t]); }
        if (lane == 0u) {
            for (uint t = 0u; t < p.T; ++t) {
                shy[ulong(t) * p.sh_rows + row0] = s1 ? nc_relu2(a0[t]) : a0[t];
                if (row0 + 1u < p.sh_rows) shy[ulong(t) * p.sh_rows + row0 + 1u] = s1 ? nc_relu2(a1[t]) : a1[t];
            }
        }
        return;
    }
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    const uint R = (p.R == 4u) ? 4u : 2u;
    const uint per_g = rows / (4u * R);
    const uint g = tgid / per_g;
    if (g >= meta[0]) return;
    const SmallExpGroup grp = groups[g];
    const uint row0 = ((tgid - g * per_g) * 4u + sg) * R;
    const ExpertEntry e = dir[p.moe_slot * 512u + grp.expert_id];
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    const ulong rb = nc_row_bytes(code, K);
    device const uchar* rp = W + ulong(row0) * rb;
    const uint qidx[4] = {grp.q[0], grp.q[1], grp.q[2], grp.q[3]};
    const uint xidx[4] = {
        s1 ? (qidx[0] / 10u) : qidx[0], s1 ? (qidx[1] / 10u) : qidx[1],
        s1 ? (qidx[2] / 10u) : qidx[2], s1 ? (qidx[3] / 10u) : qidx[3]
    };
    if (R == 4u) {
        float acc0[4], acc1[4], acc2[4], acc3[4];
        NC_FOR_RP_EXP_CODE(code, nc_dot4_multi_t<NCC>(rp, rp, rb, 0u, K >> 8, x_raw, K, grp.count, xidx, lane, e8p, acc0, acc1, acc2, acc3);)
        for (uint c = 0u; c < grp.count; ++c) {
            const float v0 = simd_sum(acc0[c]), v1 = simd_sum(acc1[c]), v2 = simd_sum(acc2[c]), v3 = simd_sum(acc3[c]);
            if (lane == 0u) {
                const ulong o = ulong(qidx[c]) * rows + row0;
                y[o] = s1 ? nc_relu2(v0) : v0; y[o + 1u] = s1 ? nc_relu2(v1) : v1;
                y[o + 2u] = s1 ? nc_relu2(v2) : v2; y[o + 3u] = s1 ? nc_relu2(v3) : v3;
            }
        }
        return;
    }
    float acc0[4], acc1[4];
    NC_FOR_RP_EXP_CODE(code, nc_dot2_multi_t<NCC>(rp, rp, rb, 0u, K >> 8, x_raw, K, grp.count, xidx, lane, e8p, acc0, acc1);)
    for (uint c = 0u; c < grp.count; ++c) {
        const float v0 = simd_sum(acc0[c]), v1 = simd_sum(acc1[c]);
        if (lane == 0u) {
            const ulong o = ulong(qidx[c]) * rows + row0;
            y[o] = s1 ? nc_relu2(v0) : v0; y[o + 1u] = s1 ? nc_relu2(v1) : v1;
        }
    }
}

kernel void nc_moe_fused_dedup_iq(device const ExpertEntry* dir [[buffer(1)]],
                                  device const SmallExpGroup* groups [[buffer(2)]], device const uint* meta [[buffer(3)]],
                                  device const float* x_raw [[buffer(4)]], device const float* x_rot [[buffer(5)]],
                                  device float* y [[buffer(6)]], constant FusedP& p [[buffer(7)]],
                                  device const uchar* e8p [[buffer(8)]], device const uchar* shw [[buffer(9)]],
                                  device const float* shx [[buffer(10)]], device float* shy [[buffer(11)]],
                                  uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const bool s1 = (p.stage == 1u);
    if (tgid >= p.nrouted) {
        const uint row0 = ((tgid - p.nrouted) * 4u + sg) * 2u;
        if (row0 >= p.sh_rows) return;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p.sh_code == NC_RP_Q8_0) {
            if (p.T == 2u) nc_row_dot2_t<NC_RP_Q8_0, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 3u) nc_row_dot2_t<NC_RP_Q8_0, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);
            else nc_row_dot2_t<NC_RP_Q8_0, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);
        } else if (p.sh_code == NC_Q8_0) {
            if (p.T == 2u) nc_row_dot2_t<NC_Q8_0, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 3u) nc_row_dot2_t<NC_Q8_0, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);
            else nc_row_dot2_t<NC_Q8_0, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);
        } else if (p.sh_code == NC_IQ4_XS) {
            if (p.T == 2u) nc_row_dot2_t<NC_IQ4_XS, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 3u) nc_row_dot2_t<NC_IQ4_XS, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);
            else nc_row_dot2_t<NC_IQ4_XS, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);
        } else {
            if (p.T == 2u) { NC_FOR_GGUF_RAW_CODE(p.sh_code, nc_row_dot2_t<NCC, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);) }
            else if (p.T == 3u) { NC_FOR_GGUF_RAW_CODE(p.sh_code, nc_row_dot2_t<NCC, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);) }
            else { NC_FOR_GGUF_RAW_CODE(p.sh_code, nc_row_dot2_t<NCC, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);) }
        }
        for (uint t = 0u; t < p.T; ++t) { a0[t] = simd_sum(a0[t]); a1[t] = simd_sum(a1[t]); }
        if (lane == 0u) {
            for (uint t = 0u; t < p.T; ++t) {
                shy[ulong(t) * p.sh_rows + row0] = s1 ? nc_relu2(a0[t]) : a0[t];
                if (row0 + 1u < p.sh_rows) shy[ulong(t) * p.sh_rows + row0 + 1u] = s1 ? nc_relu2(a1[t]) : a1[t];
            }
        }
        return;
    }
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    const uint R = (p.R == 4u) ? 4u : 2u;
    const uint per_g = rows / (4u * R);
    const uint g = tgid / per_g;
    if (g >= meta[0]) return;
    const SmallExpGroup grp = groups[g];
    const uint row0 = ((tgid - g * per_g) * 4u + sg) * R;
    const ExpertEntry e = dir[p.moe_slot * 512u + grp.expert_id];
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    const ulong rb = nc_row_bytes(code, K);
    device const uchar* rp = W + ulong(row0) * rb;
    const uint qidx[4] = {grp.q[0], grp.q[1], grp.q[2], grp.q[3]};
    const uint xidx[4] = {
        s1 ? (qidx[0] / 10u) : qidx[0], s1 ? (qidx[1] / 10u) : qidx[1],
        s1 ? (qidx[2] / 10u) : qidx[2], s1 ? (qidx[3] / 10u) : qidx[3]
    };
    if (R == 4u) {
        float acc0[4], acc1[4], acc2[4], acc3[4];
        NC_FOR_RAW_EXP_CODE(code, nc_dot4_multi_t<NCC>(rp, rp, rb, 0u, K >> 8, x_raw, K, grp.count, xidx, lane, e8p, acc0, acc1, acc2, acc3);)
        for (uint c = 0u; c < grp.count; ++c) {
            const float v0 = simd_sum(acc0[c]), v1 = simd_sum(acc1[c]), v2 = simd_sum(acc2[c]), v3 = simd_sum(acc3[c]);
            if (lane == 0u) {
                const ulong o = ulong(qidx[c]) * rows + row0;
                y[o] = s1 ? nc_relu2(v0) : v0; y[o + 1u] = s1 ? nc_relu2(v1) : v1;
                y[o + 2u] = s1 ? nc_relu2(v2) : v2; y[o + 3u] = s1 ? nc_relu2(v3) : v3;
            }
        }
        return;
    }
    float acc0[4], acc1[4];
    NC_FOR_RAW_EXP_CODE(code, nc_dot2_multi_t<NCC>(rp, rp, rb, 0u, K >> 8, x_raw, K, grp.count, xidx, lane, e8p, acc0, acc1);)
    for (uint c = 0u; c < grp.count; ++c) {
        const float v0 = simd_sum(acc0[c]), v1 = simd_sum(acc1[c]);
        if (lane == 0u) {
            const ulong o = ulong(qidx[c]) * rows + row0;
            y[o] = s1 ? nc_relu2(v0) : v0; y[o + 1u] = s1 ? nc_relu2(v1) : v1;
        }
    }
}

kernel void nc_expert_gemv_iq(device const ExpertEntry* dir [[buffer(1)]],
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
    const uint code = (p.stage == 1u) ? e.w1_code : e.w2_code;
    device const uchar* W = (p.stage == 1u) ? e.w1_ptr : e.w2_ptr;
    device const float* xs = (p.stage == 1u) ? (x_raw + ulong(q / 10u) * 768ul) : (x_raw + ulong(q) * 4096ul);
    device const uchar* rp = W + ulong(row) * nc_row_bytes(code, K);
    float acc = 0.0f;
    NC_FOR_GGUF_RAW_CODE(code, acc = nc_dot1_t<NCC>(rp, rp, K >> 8, xs, lane, e8p);)
    acc = simd_sum(acc);
    if (lane == 0u) y[ulong(q) * rows + row] = acc;
}

// ---- Metal 4 Neural Accelerator (mpp::tensor_ops::matmul2d) Grouped MoE Prefill for Repacked & Raw IQ ----

template <int BM, typename AT, typename YT, bool ACT>
inline void nc_gemm_core_mpp_rp(uint code, device const uchar* W, uint rows, uint K, uint row0, device const uchar* e8p,
                                device const AT* A, uint lda, threadgroup const uint* qlist, uint nq, uint a_div,
                                threadgroup half* smem, device YT* Y, uint ldy, uint acc, uint tid, uint sg, uint lane) {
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
    NC_FOR_RP_EXP_CODE(code, for (uint kb = 0; kb < K; kb += BK) {
        for (uint i = 0; i < uint((NC_RB * BK / 8) / NC_NTH); ++i) {
            const uint ci = tid + i * uint(NC_NTH);
            const uint r = ci / uint(BK / 8), cc = ci % uint(BK / 8);
            float w[8];
            float eff = 0.0f;
            const uint row = row0 + r;
            if (row < rows) {
                device const uchar* rp = W + ulong(row) * rb;
                eff = nc_dec8t<NCC>(rp, rp, kb >> 8, ((kb & 255u) >> 3) + cc, e8p, w);
            } else {
                for (int j = 0; j < 8; ++j) w[j] = 0.0f;
            }
            const float4 v0 = float4(w[0], w[1], w[2], w[3]) * eff;
            const float4 v1 = float4(w[4], w[5], w[6], w[7]) * eff;
            threadgroup half4* d4 = (threadgroup half4*)(Bs + r * AST + cc * 8u);
            d4[0] = half4(v0);
            d4[1] = half4(v1);
        }
        for (uint i = 0; i < uint((BM * BK / 4) / NC_NTH); ++i) {
            const uint ai = tid + i * uint(NC_NTH);
            const uint tk = ai / uint(BK / 4), c4 = ai % uint(BK / 4);
            float4 v = float4(0.0f);
            if (tk < nq) v = nc_ld4(A + ulong(qlist[tk] / a_div) * lda + kb + c4 * 4u);
            *(threadgroup half4*)(As + tk * AST + c4 * 4u) = half4(v);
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
            if (tk < nq && row < rows) {
                device YT* y = Y + ulong(qlist[tk]) * ldy + row;
                const float val = ACT ? nc_relu2(cT[i]) : cT[i];
                *y = acc ? YT(float(*y) + val) : YT(val);
            }
        }
    }
}

template <int BM, typename AT, typename YT, bool ACT>
inline void nc_gemm_core_mpp_iq(uint code, device const uchar* W, uint rows, uint K, uint row0, device const uchar* e8p,
                                device const AT* A, uint lda, threadgroup const uint* qlist, uint nq, uint a_div,
                                threadgroup half* smem, device YT* Y, uint ldy, uint acc, uint tid, uint sg, uint lane) {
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
    NC_FOR_RAW_EXP_CODE(code, for (uint kb = 0; kb < K; kb += BK) {
        for (uint i = 0; i < uint((NC_RB * BK / 8) / NC_NTH); ++i) {
            const uint ci = tid + i * uint(NC_NTH);
            const uint r = ci / uint(BK / 8), cc = ci % uint(BK / 8);
            float w[8];
            float eff = 0.0f;
            const uint row = row0 + r;
            if (row < rows) {
                device const uchar* rp = W + ulong(row) * rb;
                eff = nc_dec8t<NCC>(rp, rp, kb >> 8, ((kb & 255u) >> 3) + cc, e8p, w);
            } else {
                for (int j = 0; j < 8; ++j) w[j] = 0.0f;
            }
            const float4 v0 = float4(w[0], w[1], w[2], w[3]) * eff;
            const float4 v1 = float4(w[4], w[5], w[6], w[7]) * eff;
            threadgroup half4* d4 = (threadgroup half4*)(Bs + r * AST + cc * 8u);
            d4[0] = half4(v0);
            d4[1] = half4(v1);
        }
        for (uint i = 0; i < uint((BM * BK / 4) / NC_NTH); ++i) {
            const uint ai = tid + i * uint(NC_NTH);
            const uint tk = ai / uint(BK / 4), c4 = ai % uint(BK / 4);
            float4 v = float4(0.0f);
            if (tk < nq) v = nc_ld4(A + ulong(qlist[tk] / a_div) * lda + kb + c4 * 4u);
            *(threadgroup half4*)(As + tk * AST + c4 * 4u) = half4(v);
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
            if (tk < nq && row < rows) {
                device YT* y = Y + ulong(qlist[tk]) * ldy + row;
                const float val = ACT ? nc_relu2(cT[i]) : cT[i];
                *y = acc ? YT(float(*y) + val) : YT(val);
            }
        }
    }
}

template <int BM, typename AT, typename YT, bool ACT>
kernel void nc_expert_gemm_mpp_rp(device const ExpertEntry* dir [[buffer(1)]],
                                  device const MoeTile* tiles [[buffer(2)]], device const uint* meta [[buffer(3)]],
                                  device const uint* order [[buffer(4)]], device const AT* x_raw [[buffer(5)]],
                                  device const AT* x_rot [[buffer(6)]], device YT* y [[buffer(7)]],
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
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    nc_gemm_core_mpp_rp<BM, AT, YT, ACT>(code, W, rows, K, tg.x * uint(NC_RB), e8p, x_raw, K, ql, t.count, s1 ? 10u : 1u, smem, y, rows, 0u, tid, sg, lane);
}
template [[host_name("nc_expert_gemm_mpp_rp_32")]] kernel void nc_expert_gemm_mpp_rp<32, float, float, false>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device float*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_rp_32_acth")]] kernel void nc_expert_gemm_mpp_rp<32, float, half, true>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device half*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_rp_32h")]] kernel void nc_expert_gemm_mpp_rp<32, half, float, false>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const half*, device const half*, device float*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_rp_64")]] kernel void nc_expert_gemm_mpp_rp<64, float, float, false>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device float*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_rp_64_acth")]] kernel void nc_expert_gemm_mpp_rp<64, float, half, true>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device half*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_rp_64h")]] kernel void nc_expert_gemm_mpp_rp<64, half, float, false>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const half*, device const half*, device float*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);

template <int BM, typename AT, typename YT, bool ACT>
kernel void nc_expert_gemm_mpp_iq(device const ExpertEntry* dir [[buffer(1)]],
                                  device const MoeTile* tiles [[buffer(2)]], device const uint* meta [[buffer(3)]],
                                  device const uint* order [[buffer(4)]], device const AT* x_raw [[buffer(5)]],
                                  device const AT* x_rot [[buffer(6)]], device YT* y [[buffer(7)]],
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
    const uint code = s1 ? e.w1_code : e.w2_code;
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    nc_gemm_core_mpp_iq<BM, AT, YT, ACT>(code, W, rows, K, tg.x * uint(NC_RB), e8p, x_raw, K, ql, t.count, s1 ? 10u : 1u, smem, y, rows, 0u, tid, sg, lane);
}
template [[host_name("nc_expert_gemm_mpp_iq_32")]] kernel void nc_expert_gemm_mpp_iq<32, float, float, false>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device float*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_iq_32_acth")]] kernel void nc_expert_gemm_mpp_iq<32, float, half, true>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device half*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_iq_32h")]] kernel void nc_expert_gemm_mpp_iq<32, half, float, false>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const half*, device const half*, device float*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_iq_64")]] kernel void nc_expert_gemm_mpp_iq<64, float, float, false>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device float*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_iq_64_acth")]] kernel void nc_expert_gemm_mpp_iq<64, float, half, true>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device half*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);
template [[host_name("nc_expert_gemm_mpp_iq_64h")]] kernel void nc_expert_gemm_mpp_iq<64, half, float, false>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const half*, device const half*, device float*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);

// ---- Zero-Switch Per-Codec Specialized MoE Kernels (Decode + Dedup Verify + Metal 4 Prefill) ----
// Every GGUF MoE layer has a uniform codec across all 512 experts, eliminating switch register bloat.

template <uint code>
inline float4 nc_dot4_t(device const uchar* rp, ulong rb, uint nsb, device const float* xs, uint lane, device const uchar* e8p) {
    float4 acc = float4(0.0f);
    for (uint sb = 0u; sb < nsb; ++sb) {
        device const float4* xp = (device const float4*)(xs + sb * 256u + lane * 8u);
        const float4 a = xp[0], b = xp[1];
        float w[8];
        {
            const float s0 = nc_dec8t<code>(rp, rp, sb, lane, e8p, w);
            acc.x = fma(s0, dot(float4(w[0], w[1], w[2], w[3]), a) + dot(float4(w[4], w[5], w[6], w[7]), b), acc.x);
        }
        {
            const float s1 = nc_dec8t<code>(rp + rb, rp, sb, lane, e8p, w);
            acc.y = fma(s1, dot(float4(w[0], w[1], w[2], w[3]), a) + dot(float4(w[4], w[5], w[6], w[7]), b), acc.y);
        }
        {
            const float s2 = nc_dec8t<code>(rp + 2ul * rb, rp, sb, lane, e8p, w);
            acc.z = fma(s2, dot(float4(w[0], w[1], w[2], w[3]), a) + dot(float4(w[4], w[5], w[6], w[7]), b), acc.z);
        }
        {
            const float s3 = nc_dec8t<code>(rp + 3ul * rb, rp, sb, lane, e8p, w);
            acc.w = fma(s3, dot(float4(w[0], w[1], w[2], w[3]), a) + dot(float4(w[4], w[5], w[6], w[7]), b), acc.w);
        }
    }
    return acc;
}

template <uint CODE>
kernel void nc_moe_fused_c(device const ExpertEntry* dir [[buffer(1)]],
                           device const int* idx [[buffer(2)]], device const float* x_raw [[buffer(3)]],
                           device const float* x_rot [[buffer(4)]], device float* y [[buffer(5)]],
                           constant FusedP& p [[buffer(6)]], device const uchar* e8p [[buffer(7)]],
                           device const uchar* shw [[buffer(8)]], device const float* shx [[buffer(9)]],
                           device float* shy [[buffer(10)]], uint tgid [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const bool s1 = (p.stage == 1u);
    if (tgid >= p.nrouted) {
        const uint row0 = ((tgid - p.nrouted) * 4u + sg) * 2u;
        if (row0 >= p.sh_rows) return;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p.T == 1u) {
            if (p.sh_code == NC_RP_Q8_0) nc_row_dot2_t<NC_RP_Q8_0, 1>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);
            else if (p.sh_code == NC_Q8_0) nc_row_dot2_t<NC_Q8_0, 1>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);
            else if (p.sh_code == NC_IQ4_XS) nc_row_dot2_t<NC_IQ4_XS, 1>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);
            else if (p.sh_code == NC_RP_Q4_3S) nc_row_dot2_t<NC_RP_Q4_3S, 1>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);
            else { NC_FOR_GGUF_FAST_CODE(p.sh_code, nc_row_dot2_t<NCC, 1>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 1, shx, p.sh_K, 0u, a0, a1);) }
        } else if (p.T == 2u) {
            NC_FOR_GGUF_FAST_CODE(p.sh_code, nc_row_dot2_t<NCC, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);)
        } else if (p.T == 3u) {
            NC_FOR_GGUF_FAST_CODE(p.sh_code, nc_row_dot2_t<NCC, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);)
        } else {
            NC_FOR_GGUF_FAST_CODE(p.sh_code, nc_row_dot2_t<NCC, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);)
        }
        for (uint t = 0u; t < p.T; ++t) { a0[t] = simd_sum(a0[t]); a1[t] = simd_sum(a1[t]); }
        if (lane == 0u) {
            for (uint t = 0u; t < p.T; ++t) {
                shy[ulong(t) * p.sh_rows + row0] = s1 ? nc_relu2(a0[t]) : a0[t];
                if (row0 + 1u < p.sh_rows) shy[ulong(t) * p.sh_rows + row0 + 1u] = s1 ? nc_relu2(a1[t]) : a1[t];
            }
        }
        return;
    }
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    const uint R = (p.R == 4u) ? 4u : (p.R == 2u) ? 2u : 1u;
    const uint per_q = rows / (4u * R);
    const uint q = tgid / per_q;
    const uint row0 = ((tgid - q * per_q) * 4u + sg) * R;
    const ExpertEntry e = dir[p.moe_slot * 512u + uint(idx[q])];
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    device const float* xs = s1 ? (x_raw + ulong(q / 10u) * 768ul) : (x_raw + ulong(q) * 4096ul);
    const ulong rb = nc_row_bytes(CODE, K);
    device const uchar* rp = W + ulong(row0) * rb;
    if (R == 4u) {
        const float4 v = nc_dot4_t<CODE>(rp, rb, K >> 8, xs, lane, e8p);
        const float s0 = simd_sum(v.x), s1v = simd_sum(v.y), s2 = simd_sum(v.z), s3 = simd_sum(v.w);
        if (lane == 0u) {
            const ulong o = ulong(q) * rows + row0;
            y[o] = s1 ? nc_relu2(s0) : s0; y[o + 1u] = s1 ? nc_relu2(s1v) : s1v;
            y[o + 2u] = s1 ? nc_relu2(s2) : s2; y[o + 3u] = s1 ? nc_relu2(s3) : s3;
        }
        return;
    }
    if (R == 2u) {
        const float2 v = nc_dot2_t<CODE>(rp, rp, rb, 0u, K >> 8, xs, lane, e8p);
        const float s0 = simd_sum(v.x), s1v = simd_sum(v.y);
        if (lane == 0u) {
            const ulong o = ulong(q) * rows + row0;
            y[o] = s1 ? nc_relu2(s0) : s0; y[o + 1u] = s1 ? nc_relu2(s1v) : s1v;
        }
        return;
    }
    const float s = simd_sum(nc_dot1_t<CODE>(rp, rp, K >> 8, xs, lane, e8p));
    if (lane == 0u) y[ulong(q) * rows + row0] = s1 ? nc_relu2(s) : s;
}

template <uint CODE>
kernel void nc_moe_fused_dedup_c(device const ExpertEntry* dir [[buffer(1)]],
                                 device const SmallExpGroup* groups [[buffer(2)]], device const uint* meta [[buffer(3)]],
                                 device const float* x_raw [[buffer(4)]], device const float* x_rot [[buffer(5)]],
                                 device float* y [[buffer(6)]], constant FusedP& p [[buffer(7)]],
                                 device const uchar* e8p [[buffer(8)]], device const uchar* shw [[buffer(9)]],
                                 device const float* shx [[buffer(10)]], device float* shy [[buffer(11)]],
                                 uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const bool s1 = (p.stage == 1u);
    if (tgid >= p.nrouted) {
        const uint row0 = ((tgid - p.nrouted) * 4u + sg) * 2u;
        if (row0 >= p.sh_rows) return;
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p.sh_code == NC_RP_Q8_0) {
            if (p.T == 2u) nc_row_dot2_t<NC_RP_Q8_0, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 3u) nc_row_dot2_t<NC_RP_Q8_0, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);
            else nc_row_dot2_t<NC_RP_Q8_0, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);
        } else if (p.sh_code == NC_Q8_0) {
            if (p.T == 2u) nc_row_dot2_t<NC_Q8_0, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 3u) nc_row_dot2_t<NC_Q8_0, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);
            else nc_row_dot2_t<NC_Q8_0, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);
        } else if (p.sh_code == NC_IQ4_XS) {
            if (p.T == 2u) nc_row_dot2_t<NC_IQ4_XS, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 3u) nc_row_dot2_t<NC_IQ4_XS, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);
            else nc_row_dot2_t<NC_IQ4_XS, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);
        } else if (p.sh_code == NC_RP_Q4_3S) {
            if (p.T == 2u) nc_row_dot2_t<NC_RP_Q4_3S, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);
            else if (p.T == 3u) nc_row_dot2_t<NC_RP_Q4_3S, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);
            else nc_row_dot2_t<NC_RP_Q4_3S, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);
        } else {
            if (p.T == 2u) { NC_FOR_GGUF_RAW_CODE(p.sh_code, nc_row_dot2_t<NCC, 2>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 2, shx, p.sh_K, 0u, a0, a1);) }
            else if (p.T == 3u) { NC_FOR_GGUF_RAW_CODE(p.sh_code, nc_row_dot2_t<NCC, 3>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, 3, shx, p.sh_K, 0u, a0, a1);) }
            else { NC_FOR_GGUF_RAW_CODE(p.sh_code, nc_row_dot2_t<NCC, 4>(shw, row0, p.sh_rows, p.sh_K, e8p, lane, int(p.T), shx, p.sh_K, 0u, a0, a1);) }
        }
        for (uint t = 0u; t < p.T; ++t) { a0[t] = simd_sum(a0[t]); a1[t] = simd_sum(a1[t]); }
        if (lane == 0u) {
            for (uint t = 0u; t < p.T; ++t) {
                shy[ulong(t) * p.sh_rows + row0] = s1 ? nc_relu2(a0[t]) : a0[t];
                if (row0 + 1u < p.sh_rows) shy[ulong(t) * p.sh_rows + row0 + 1u] = s1 ? nc_relu2(a1[t]) : a1[t];
            }
        }
        return;
    }
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    const uint R = (p.R == 4u) ? 4u : 2u;
    const uint per_g = rows / (4u * R);
    const uint g = tgid / per_g;
    if (g >= meta[0]) return;
    const SmallExpGroup grp = groups[g];
    const uint row0 = ((tgid - g * per_g) * 4u + sg) * R;
    const ExpertEntry e = dir[p.moe_slot * 512u + grp.expert_id];
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    const ulong rb = nc_row_bytes(CODE, K);
    device const uchar* rp = W + ulong(row0) * rb;
    const uint qidx[4] = {grp.q[0], grp.q[1], grp.q[2], grp.q[3]};
    const uint xidx[4] = {
        s1 ? (qidx[0] / 10u) : qidx[0], s1 ? (qidx[1] / 10u) : qidx[1],
        s1 ? (qidx[2] / 10u) : qidx[2], s1 ? (qidx[3] / 10u) : qidx[3]
    };
    if (R == 4u) {
        float acc0[4], acc1[4], acc2[4], acc3[4];
        nc_dot4_multi_t<CODE>(rp, rp, rb, 0u, K >> 8, x_raw, K, grp.count, xidx, lane, e8p, acc0, acc1, acc2, acc3);
        for (uint c = 0u; c < grp.count; ++c) {
            const float v0 = simd_sum(acc0[c]), v1 = simd_sum(acc1[c]), v2 = simd_sum(acc2[c]), v3 = simd_sum(acc3[c]);
            if (lane == 0u) {
                const ulong o = ulong(qidx[c]) * rows + row0;
                y[o] = s1 ? nc_relu2(v0) : v0; y[o + 1u] = s1 ? nc_relu2(v1) : v1;
                y[o + 2u] = s1 ? nc_relu2(v2) : v2; y[o + 3u] = s1 ? nc_relu2(v3) : v3;
            }
        }
        return;
    }
    float acc0[4], acc1[4];
    nc_dot2_multi_t<CODE>(rp, rp, rb, 0u, K >> 8, x_raw, K, grp.count, xidx, lane, e8p, acc0, acc1);
    for (uint c = 0u; c < grp.count; ++c) {
        const float v0 = simd_sum(acc0[c]), v1 = simd_sum(acc1[c]);
        if (lane == 0u) {
            const ulong o = ulong(qidx[c]) * rows + row0;
            y[o] = s1 ? nc_relu2(v0) : v0; y[o + 1u] = s1 ? nc_relu2(v1) : v1;
        }
    }
}

template <uint CODE, int BM, typename AT, typename YT, bool ACT>
kernel void nc_expert_gemm_mpp_c(device const ExpertEntry* dir [[buffer(1)]],
                                 device const MoeTile* tiles [[buffer(2)]], device const uint* meta [[buffer(3)]],
                                 device const uint* order [[buffer(4)]], device const AT* x_raw [[buffer(5)]],
                                 device const AT* x_rot [[buffer(6)]], device YT* y [[buffer(7)]],
                                 constant ExpertP& p [[buffer(8)]], device const uchar* e8p [[buffer(9)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (tg.y >= meta[0]) return;
    constexpr int BK = NC_BKM;
    constexpr int AST = BK + 8;
    threadgroup half smem[(BM + NC_RB) * AST];
    threadgroup uint ql[BM];
    const MoeTile t = tiles[tg.y];
    for (uint i = tid; i < uint(BM); i += uint(NC_NTH)) ql[i] = (i < t.count) ? order[t.start + i] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ExpertEntry e = dir[p.moe_slot * 512u + t.expert];
    const bool s1 = (p.stage == 1u);
    device const uchar* W = s1 ? e.w1_ptr : e.w2_ptr;
    const uint rows = s1 ? 4096u : 768u;
    const uint K = s1 ? 768u : 4096u;
    const uint row0 = tg.x * uint(NC_RB);
    const uint a_div = s1 ? 10u : 1u;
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
    const ulong rb = nc_row_bytes(CODE, K);
    for (uint kb = 0u; kb < K; kb += BK) {
        for (uint i = 0u; i < uint((NC_RB * BK / 8) / NC_NTH); ++i) {
            const uint ci = tid + i * uint(NC_NTH);
            const uint r = ci / uint(BK / 8), cc = ci % uint(BK / 8);
            float w[8];
            float eff = 0.0f;
            const uint row = row0 + r;
            if (row < rows) {
                device const uchar* rp = W + ulong(row) * rb;
                eff = nc_dec8t<CODE>(rp, rp, kb >> 8, ((kb & 255u) >> 3) + cc, e8p, w);
            } else {
                for (int j = 0; j < 8; ++j) w[j] = 0.0f;
            }
            const float4 v0 = float4(w[0], w[1], w[2], w[3]) * eff;
            const float4 v1 = float4(w[4], w[5], w[6], w[7]) * eff;
            threadgroup half4* d4 = (threadgroup half4*)(Bs + r * AST + cc * 8u);
            d4[0] = half4(v0);
            d4[1] = half4(v1);
        }
        for (uint i = 0u; i < uint((BM * BK / 4) / NC_NTH); ++i) {
            const uint ai = tid + i * uint(NC_NTH);
            const uint tk = ai / uint(BK / 4), c4 = ai % uint(BK / 4);
            float4 v = float4(0.0f);
            if (tk < t.count) v = nc_ld4(x_raw + ulong(ql[tk] / a_div) * K + kb + c4 * 4u);
            *(threadgroup half4*)(As + tk * AST + c4 * 4u) = half4(v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            const auto ix = cT.get_multidimensional_index(i);
            const uint col = uint(ix[0]), tk = uint(ix[1]);
            const uint row = row0 + col;
            if (tk < t.count && row < rows) {
                const float val = ACT ? nc_relu2(cT[i]) : cT[i];
                y[ulong(ql[tk]) * rows + row] = YT(val);
            }
        }
    }
}

#define NC_INST_MOE_CODEC(CODE, SUF) \
    template [[host_name("nc_moe_fused_" SUF)]] kernel void nc_moe_fused_c<CODE>(device const ExpertEntry*, device const int*, device const float*, device const float*, device float*, constant FusedP&, device const uchar*, device const uchar*, device const float*, device float*, uint, uint, uint); \
    template [[host_name("nc_moe_fused_dedup_" SUF)]] kernel void nc_moe_fused_dedup_c<CODE>(device const ExpertEntry*, device const SmallExpGroup*, device const uint*, device const float*, device const float*, device float*, constant FusedP&, device const uchar*, device const uchar*, device const float*, device float*, uint, uint, uint); \
    template [[host_name("nc_expert_gemm_mpp_" SUF "_32_acth")]] kernel void nc_expert_gemm_mpp_c<CODE, 32, float, half, true>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device half*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint); \
    template [[host_name("nc_expert_gemm_mpp_" SUF "_32h")]] kernel void nc_expert_gemm_mpp_c<CODE, 32, half, float, false>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const half*, device const half*, device float*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint); \
    template [[host_name("nc_expert_gemm_mpp_" SUF "_64_acth")]] kernel void nc_expert_gemm_mpp_c<CODE, 64, float, half, true>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const float*, device const float*, device half*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint); \
    template [[host_name("nc_expert_gemm_mpp_" SUF "_64h")]] kernel void nc_expert_gemm_mpp_c<CODE, 64, half, float, false>(device const ExpertEntry*, device const MoeTile*, device const uint*, device const uint*, device const half*, device const half*, device float*, constant ExpertP&, device const uchar*, uint2, uint, uint, uint);

NC_INST_MOE_CODEC(31, "iq1s")
NC_INST_MOE_CODEC(32, "iq1m")
NC_INST_MOE_CODEC(33, "iq2xxs")
NC_INST_MOE_CODEC(34, "iq2xs")
NC_INST_MOE_CODEC(35, "iq2s")
NC_INST_MOE_CODEC(36, "iq3xxs")
NC_INST_MOE_CODEC(37, "iq3s")
NC_INST_MOE_CODEC(38, "iq4xs")
NC_INST_MOE_CODEC(47, "mxfp4")
#undef NC_INST_MOE_CODEC

// =============================================================================
// #12663: Pure Metal 3.2 Pixtral Vision Encoder Kernels (FP32, zero mpp::tensor_ops)
// =============================================================================
struct NcvIm2colP { uint h, w, wp, n; };
struct NcvNormP   { uint D; float eps; };
struct NcvRopeP   { uint n, wp; };
struct NcvSoftP   { uint n, rows, sn_stride; float scale; };
struct NcvCntP    { uint cnt; };
struct NcvUnfoldP { uint wp, gw, D; };
struct NcvDecS8P  { uint N, K, fwht, pad; };

inline float nc_tg_max(float v, threadgroup float* sm, uint tid, uint nthr) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a = -INFINITY;
    const uint nw = (nthr + 31u) >> 5;
    for (uint i = 0; i < nw; ++i) a = max(a, sm[i]);
    return a;
}

// patches [n, 588]: element c*196 + ky*14 + kx of patch (py, px)
kernel void ncv_im2col(device const float* img [[buffer(0)]], device float* out [[buffer(1)]],
                       constant NcvIm2colP& p [[buffer(2)]],
                       uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint py = tg / p.wp, px = tg % p.wp;
    for (uint e = tid; e < 588u; e += 128u) {
        const uint c = e / 196u, r = e % 196u, ky = r / 14u, kx = r % 14u;
        out[ulong(tg) * 588ul + ulong(e)] =
            img[(ulong(c) * ulong(p.h) + ulong(py * 14u + ky)) * ulong(p.w) + ulong(px * 14u + kx)];
    }
}

// y = x * rsqrt(mean(x^2) + eps) * w, one threadgroup (256 threads) per row
kernel void ncv_rmsnorm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                        device float* y [[buffer(2)]], constant NcvNormP& p [[buffer(3)]],
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const ulong base = ulong(r) * ulong(p.D);
    float ss = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        const float v = x[base + i];
        ss += v * v;
    }
    ss = nc_tg_sum(ss, sm, tid, 256u);
    const float inv = rsqrt(ss / float(p.D) + p.eps);
    for (uint i = tid; i < p.D; i += 256u) y[base + i] = x[base + i] * inv * w[i];
}

// 2D RoPE in place on [n, 16*128]: pair i < 32 uses row * fr[2i], i >= 32 uses col * fr[2(i-32)+1]
kernel void ncv_rope2d(device float* t [[buffer(0)]], device const float* fr [[buffer(1)]],
                       constant NcvRopeP& p [[buffer(2)]], uint idx [[thread_position_in_grid]]) {
    if (idx >= p.n * 1024u) return;
    const uint pt = idx >> 10, hh = (idx >> 6) & 15u, i = idx & 63u;
    const float pos = (i < 32u) ? float(pt / p.wp) : float(pt % p.wp);
    const float ang = pos * ((i < 32u) ? fr[2u * i] : fr[2u * (i - 32u) + 1u]);
    const float s = sin(ang), c = cos(ang);
    device float* e = t + ulong(pt) * 2048ul + ulong(hh) * 128ul + ulong(2u * i);
    const float a = e[0], b = e[1];
    e[0] = a * c - b * s;
    e[1] = a * s + b * c;
}

// P[h, r, :] = softmax(scale * S[h, r, :]), one threadgroup (256 threads) per row
kernel void ncv_softmax(device const float* S [[buffer(0)]], device float* P [[buffer(1)]],
                        constant NcvSoftP& p [[buffer(2)]],
                        uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[8];
    const uint h_idx = tg / p.rows;
    const uint r_idx = tg % p.rows;
    const ulong base = ulong(h_idx) * ulong(p.sn_stride) + ulong(r_idx) * ulong(p.n);
    device const float* sr = S + base;
    device float* pr = P + base;
    float mx = -INFINITY;
    for (uint j = tid; j < p.n; j += 256u) mx = max(mx, sr[j] * p.scale);
    mx = nc_tg_max(mx, sm, tid, 256u);
    float l = 0.0f;
    for (uint j = tid; j < p.n; j += 256u) l += exp(sr[j] * p.scale - mx);
    l = nc_tg_sum(l, sm, tid, 256u);
    const float il = 1.0f / l;
    for (uint j = tid; j < p.n; j += 256u) pr[j] = exp(sr[j] * p.scale - mx) * il;
}

kernel void ncv_add(device float* h [[buffer(0)]], device const float* y [[buffer(1)]],
                    constant NcvCntP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < p.cnt) h[gid] += y[gid];
}

kernel void ncv_swiglu(device float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                       constant NcvCntP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.cnt) return;
    const float x = a[gid];
    a[gid] = (x / (1.0f + exp(-x))) * b[gid];
}

kernel void ncv_gelu(device float* a [[buffer(0)]], constant NcvCntP& p [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid >= p.cnt) return;
    const float x = a[gid];
    a[gid] = 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// 2x2 unfold of [hp, wp, D] -> [gh*gw, 4D], column c*4 + ky*2 + kx
kernel void ncv_unfold(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                       constant NcvUnfoldP& p [[buffer(2)]],
                       uint l [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint i = l / p.gw, j = l % p.gw;
    const uint D4 = 4u * p.D;
    for (uint e = tid; e < D4; e += 256u) {
        const uint c = e >> 2, ky = (e >> 1) & 1u, kx = e & 1u;
        out[ulong(l) * ulong(D4) + ulong(e)] =
            x[(ulong(2u * i + ky) * ulong(p.wp) + ulong(2u * j + kx)) * ulong(p.D) + ulong(c)];
    }
}

kernel void ncv_bf16_to_f32(device const ushort* a [[buffer(0)]], device float* b [[buffer(1)]],
                            constant NcvCntP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < p.cnt) b[gid] = as_type<float>(uint(a[gid]) << 16);
}

kernel void ncv_f32_to_bf16(device const float* a [[buffer(0)]], device ushort* b [[buffer(1)]],
                            constant NcvCntP& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.cnt) return;
    uint u = as_type<uint>(a[gid]);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        b[gid] = ushort((u >> 16) | 0x0040u);
    } else {
        u += 0x7FFFu + ((u >> 16) & 1u);
        b[gid] = ushort(u >> 16);
    }
}

// Decode S8_K [N, K] (K % 256 == 0, 262 B per 256 weights) to FP32 [N, K] + optional inverse FWHT128.
// One simdgroup (32 lanes) per 128-weight block: dispatchThreads(ulong(N) * ulong(K >> 7) * 32ul).
kernel void ncv_decode_s8k_f32(device const uchar* src [[buffer(0)]], device float* out [[buffer(1)]],
                               constant NcvDecS8P& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint g_idx = gid >> 5;
    const uint lane  = gid & 31u;
    const uint n128  = p.K >> 7;
    const uint row   = g_idx / n128;
    const uint blk   = g_idx % n128;
    if (row >= p.N) return;
    const uint sb = blk >> 1;
    const uint half_sb = blk & 1u;
    device const uchar* bp = src + (ulong(row) * ulong(p.K >> 8) + ulong(sb)) * 262ul;
    const uint grp = (half_sb << 1) | (lane >> 4);
    const float D = float(as_type<half>(*(device const ushort*)bp));
    const float eff = D * (float(bp[2u + grp]) * (1.0f / 255.0f));
    const uint qoff = 6u + half_sb * 128u + lane * 4u;
    float4 v = float4(
        float(char(bp[qoff + 0u])),
        float(char(bp[qoff + 1u])),
        float(char(bp[qoff + 2u])),
        float(char(bp[qoff + 3u]))
    ) * eff;
    if (p.fwht != 0u) v = nc_fwht128_sg(v, lane);
    *(device float4*)(out + ulong(row) * ulong(p.K) + ulong(blk) * 128ul + ulong(lane) * 4ul) = v;
}
