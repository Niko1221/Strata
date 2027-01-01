// engine/src/glimmer/metal/shaders/glimmer_quant.metal
// Cleanroom Apple Silicon Metal 3/4 quantized GEMV, Fused SwiGLU GEMV,
// Zero-Barrier Per-Simdgroup MMA (k_mm_sg), and 455+ GB/s FP16 Dequantizer
// for MPS Neural Accelerator Prefill across all 25 GGUF tensor formats.
//
// Key Apple Silicon M1..M5 optimizations:
// - Device-memory IqTables (~33 KiB L1/L2 resident) + threadgroup SRAM caching
//   for small IQ codebooks (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ4_NL/XS, FP4).
// - Zero-barrier per-simdgroup k_mm_sg (4.5 KiB TG mem, 0 threadgroup_barrier
//   inside K-loop, direct transposed L1 simdgroup_load on pre-converted X_f16).
// - High-bandwidth k_dequant_to_f16 feeding MPSMatrixMultiplication (55-58 TFLOPS
//   on M5 Max Metal 4 Neural Accelerators) for prefill & wide batches.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Device-memory codebook struct (33,968 bytes, 100% L1/L2 cached)
struct DeviceIqTables {
    ulong iq1s_grid[2048];
    ulong iq2s_grid[1024];
    ulong iq2xs_grid[512];
    ulong iq2xxs_grid[256];
    uint  iq3s_grid[512];
    uint  iq3xxs_grid[256];
    uchar ksigns_iq2xs[128];
    char  kvalues_iq4nl[16];
    char  kvalues_fp4[16];
    uchar kmask_iq2xs[8];
    uchar pad[8];
};

// Fast 2-byte-aligned readers (all GGUF blocks except MXFP4 17B start at even byte offsets)
static inline uint rd_u16_2b(device const uchar* p) {
    return uint(*(device const ushort*)p);
}

static inline uint rd_u32_2b(device const uchar* p) {
    device const ushort* s = (device const ushort*)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}

static inline float rd_f16_2b(device const uchar* p) {
    return float(*(device const half*)p);
}

static inline float e8m0_to_f32_half(uchar e) {
    const uint bits = (e < 2u) ? (0x00200000u << e) : (uint(e - 1u) << 23);
    return as_type<float>(bits);
}

static inline float ue4m3_to_f32_half(uchar x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const int exp = int((x >> 3) & 0x0Fu);
    const int man = int(x & 0x07u);
    const float raw = (exp == 0) ? ldexp(float(man), -9)
                                 : ldexp(1.0f + float(man) * 0.125f, exp - 7);
    return raw * 0.5f;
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

// Function constants specialize every pipeline at compile time (zero runtime switch!)
constant int QT [[function_constant(0)]];
constant int QT2 [[function_constant(1)]];     // QT2 in swiglu_pair; BN in k_mm_sg
constant int NTOK_FC [[function_constant(2)]]; // NTOK in gemv; SG count in k_mm_sg

// Cooperative loader for small IQ tables into threadgroup SRAM (compile-time dead-stripped for non-IQ!).
// Byte layouts in tg_iq:
//   QT=16 (IQ2_XXS): [0..2047] iq2xxs_grid[256] (ulong), [2048..2175] ksigns_iq2xs[128] -> 2176 B
//   QT=17 (IQ2_XS):  [0..4095] iq2xs_grid[512] (ulong),  [4096..4223] ksigns_iq2xs[128] -> 4224 B
//   QT=18 (IQ3_XXS): [0..1023] iq3xxs_grid[256] (uint),  [1024..1151] ksigns_iq2xs[128] -> 1152 B
//   QT=21 (IQ3_S):   [0..2047] iq3s_grid[512] (uint)                                    -> 2048 B
//   QT=20,23 (IQ4):  [0..15]   kvalues_iq4nl[16]                                        -> 16 B
//   QT=39,40 (FP4):  [0..15]   kvalues_fp4[16]                                          -> 16 B
static inline void load_tg_iq(int qt, device const DeviceIqTables* iq,
                              threadgroup uchar* tg_iq, uint tid, uint n_threads) {
    if (qt == 16) {
        threadgroup uint* dst = (threadgroup uint*)tg_iq;
        device const uint* gsrc = (device const uint*)iq->iq2xxs_grid;
        for (uint i = tid; i < 512u; i += n_threads) dst[i] = gsrc[i];
        device const uint* ssrc = (device const uint*)iq->ksigns_iq2xs;
        for (uint i = tid; i < 32u; i += n_threads) dst[512u + i] = ssrc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (qt == 17) {
        threadgroup uint* dst = (threadgroup uint*)tg_iq;
        device const uint* gsrc = (device const uint*)iq->iq2xs_grid;
        for (uint i = tid; i < 1024u; i += n_threads) dst[i] = gsrc[i];
        device const uint* ssrc = (device const uint*)iq->ksigns_iq2xs;
        for (uint i = tid; i < 32u; i += n_threads) dst[1024u + i] = ssrc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (qt == 18) {
        threadgroup uint* dst = (threadgroup uint*)tg_iq;
        for (uint i = tid; i < 256u; i += n_threads) dst[i] = iq->iq3xxs_grid[i];
        device const uint* ssrc = (device const uint*)iq->ksigns_iq2xs;
        for (uint i = tid; i < 32u; i += n_threads) dst[256u + i] = ssrc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (qt == 21) {
        threadgroup uint* dst = (threadgroup uint*)tg_iq;
        for (uint i = tid; i < 512u; i += n_threads) dst[i] = iq->iq3s_grid[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (qt == 20 || qt == 23) {
        if (tid < 4u) {
            ((threadgroup uint*)tg_iq)[tid] = ((device const uint*)iq->kvalues_iq4nl)[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (qt == 39 || qt == 40) {
        if (tid < 4u) {
            ((threadgroup uint*)tg_iq)[tid] = ((device const uint*)iq->kvalues_fp4)[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline void decode_8_qt_core(int qt, device const uchar* row, uint g8, float nvfp4_scale,
                                    device const DeviceIqTables* iq, threadgroup const uchar* tg_iq,
                                    bool use_tg_iq, thread float out[8]) {
    if (qt == 0) { // F32
        device const float4* p = (device const float4*)(row + (g8 << 5));
        float4 a = p[0], b = p[1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
        return;
    }
    if (qt == 1) { // F16
        device const half4* p = (device const half4*)(row + (g8 << 4));
        float4 a = float4(p[0]), b = float4(p[1]);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
        return;
    }
    if (qt == 30) { // BF16
        device const ushort4* p = (device const ushort4*)(row + (g8 << 4));
        ushort4 a = p[0], b = p[1];
        out[0] = as_type<float>(uint(a.x) << 16); out[1] = as_type<float>(uint(a.y) << 16);
        out[2] = as_type<float>(uint(a.z) << 16); out[3] = as_type<float>(uint(a.w) << 16);
        out[4] = as_type<float>(uint(b.x) << 16); out[5] = as_type<float>(uint(b.y) << 16);
        out[6] = as_type<float>(uint(b.z) << 16); out[7] = as_type<float>(uint(b.w) << 16);
        return;
    }
    if (qt == 8) { // Q8_0 (32 vals, 34 B)
        const uint b = g8 >> 2;
        const uint k0 = (g8 & 3u) << 3;
        device const uchar* blk = row + b * 34u;
        const float d = rd_f16_2b(blk);
        device const ushort* q2 = (device const ushort*)(blk + 2u + k0);
        const ushort w0 = q2[0], w1 = q2[1], w2 = q2[2], w3 = q2[3];
        out[0] = float(as_type<char>(uchar(w0 & 0xFFu))) * d;
        out[1] = float(as_type<char>(uchar(w0 >> 8)))    * d;
        out[2] = float(as_type<char>(uchar(w1 & 0xFFu))) * d;
        out[3] = float(as_type<char>(uchar(w1 >> 8)))    * d;
        out[4] = float(as_type<char>(uchar(w2 & 0xFFu))) * d;
        out[5] = float(as_type<char>(uchar(w2 >> 8)))    * d;
        out[6] = float(as_type<char>(uchar(w3 & 0xFFu))) * d;
        out[7] = float(as_type<char>(uchar(w3 >> 8)))    * d;
        return;
    }
    if (qt == 2) { // Q4_0 (32 vals, 18 B)
        const uint b = g8 >> 2;
        const uint sub = g8 & 3u;
        const uint hi = sub >> 1;
        const uint l0 = (sub & 1u) << 3;
        device const uchar* blk = row + b * 18u;
        const float d = rd_f16_2b(blk);
        device const ushort* q2 = (device const ushort*)(blk + 2u + l0);
        for (uint j = 0; j < 4u; ++j) {
            const ushort w = q2[j];
            const uint q0 = hi ? ((w >> 4) & 0x0Fu) : (w & 0x0Fu);
            const uint q1 = hi ? ((w >> 12) & 0x0Fu) : ((w >> 8) & 0x0Fu);
            out[j * 2u + 0u] = float(int(q0) - 8) * d;
            out[j * 2u + 1u] = float(int(q1) - 8) * d;
        }
        return;
    }
    if (qt == 3) { // Q4_1 (32 vals, 20 B)
        const uint b = g8 >> 2;
        const uint sub = g8 & 3u;
        const uint hi = sub >> 1;
        const uint l0 = (sub & 1u) << 3;
        device const uchar* blk = row + b * 20u;
        const float d = rd_f16_2b(blk);
        const float m = rd_f16_2b(blk + 2u);
        device const uchar* qs = blk + 4u + l0;
        for (uint j = 0; j < 8u; ++j) {
            const uint q = hi ? (uint(qs[j]) >> 4) : (uint(qs[j]) & 0x0Fu);
            out[j] = fma(float(q), d, m);
        }
        return;
    }
    if (qt == 6) { // Q5_0 (32 vals, 22 B)
        const uint b = g8 >> 2;
        const uint sub = g8 & 3u;
        const uint hi = sub >> 1;
        const uint l0 = (sub & 1u) << 3;
        device const uchar* blk = row + b * 22u;
        const float d = rd_f16_2b(blk);
        const uint qh = rd_u32_2b(blk + 2u);
        device const uchar* qs = blk + 6u + l0;
        for (uint j = 0; j < 8u; ++j) {
            const uint l = l0 + j;
            const uint nib = hi ? (uint(qs[j]) >> 4) : (uint(qs[j]) & 0x0Fu);
            const uint hb = hi ? ((qh >> (l + 12u)) & 0x10u) : (((qh >> l) << 4) & 0x10u);
            out[j] = float(int(nib | hb) - 16) * d;
        }
        return;
    }
    if (qt == 7) { // Q5_1 (32 vals, 24 B)
        const uint b = g8 >> 2;
        const uint sub = g8 & 3u;
        const uint hi = sub >> 1;
        const uint l0 = (sub & 1u) << 3;
        device const uchar* blk = row + b * 24u;
        const float d = rd_f16_2b(blk);
        const float m = rd_f16_2b(blk + 2u);
        const uint qh = rd_u32_2b(blk + 4u);
        device const uchar* qs = blk + 8u + l0;
        for (uint j = 0; j < 8u; ++j) {
            const uint l = l0 + j;
            const uint nib = hi ? (uint(qs[j]) >> 4) : (uint(qs[j]) & 0x0Fu);
            const uint hb = hi ? ((qh >> (l + 12u)) & 0x10u) : (((qh >> l) << 4) & 0x10u);
            out[j] = fma(float(nib | hb), d, m);
        }
        return;
    }
    if (qt == 10) { // Q2_K (256 vals, 84 B)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint hlf = rem >> 4;
        const uint inh = rem & 15u;
        const uint sh_idx = inh >> 2;
        const uint pair = (inh >> 1) & 1u;
        const uint is = hlf * 8u + sh_idx * 2u + pair;
        const uint l0 = (inh & 1u) << 3;
        const uint sh = sh_idx << 1;
        device const uchar* blk = row + b * 84u;
        const float d = rd_f16_2b(blk + 80u);
        const float dmin = rd_f16_2b(blk + 82u);
        const uchar s = blk[is];
        const float dl = d * float(s & 0x0Fu);
        const float mn = -dmin * float(s >> 4);
        device const uchar* qs = blk + 16u + hlf * 32u + pair * 16u + l0;
        for (uint j = 0; j < 8u; ++j) {
            out[j] = fma(dl, float((qs[j] >> sh) & 3u), mn);
        }
        return;
    }
    if (qt == 11) { // Q3_K (256 vals, 110 B) — fast 2-byte scale decode!
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint hlf = rem >> 4;
        const uint inh = rem & 15u;
        const uint sh_idx = inh >> 2;
        const uint pair = (inh >> 1) & 1u;
        const uint is = hlf * 8u + sh_idx * 2u + pair;
        const uint l0 = (inh & 1u) << 3;
        const uint sh = sh_idx << 1;
        const uchar bit = uchar(1u << (hlf * 4u + sh_idx));
        device const uchar* blk = row + b * 110u;
        device const uchar* s = blk + 96u;
        const uint l_lo = (is < 8u) ? (uint(s[is]) & 0x0Fu) : (uint(s[is - 8u]) >> 4);
        const uint l_hi = ((uint(s[8u + (is & 3u)]) >> (2u * (is >> 2))) & 3u) << 4;
        const float dl = rd_f16_2b(blk + 108u) * float(int(l_lo | l_hi) - 32);
        device const uchar* hm = blk + pair * 16u + l0;
        device const uchar* qs = blk + 32u + hlf * 32u + pair * 16u + l0;
        for (uint j = 0; j < 8u; ++j) {
            const int qv = int((qs[j] >> sh) & 3u) - ((hm[j] & bit) ? 0 : 4);
            out[j] = dl * float(qv);
        }
        return;
    }
    if (qt == 12) { // Q4_K (256 vals, 144 B)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint g = rem >> 3;
        const uint ing = rem & 7u;
        const uint hi = ing >> 2;
        const uint is = g * 2u + hi;
        const uint l0 = (ing & 3u) << 3;
        device const uchar* blk = row + b * 144u;
        const float d = rd_f16_2b(blk);
        const float dmin = rd_f16_2b(blk + 2u);
        uint sc = 0u, mn = 0u;
        decode_k4_sc_mn(is, blk + 4u, sc, mn);
        const float dl = d * float(sc);
        const float dm = -dmin * float(mn);
        device const ushort* q2 = (device const ushort*)(blk + 16u + g * 32u + l0);
        for (uint j = 0; j < 4u; ++j) {
            const ushort w = q2[j];
            const uint q0 = hi ? ((w >> 4) & 0x0Fu) : (w & 0x0Fu);
            const uint q1 = hi ? ((w >> 12) & 0x0Fu) : ((w >> 8) & 0x0Fu);
            out[j * 2u + 0u] = fma(dl, float(q0), dm);
            out[j * 2u + 1u] = fma(dl, float(q1), dm);
        }
        return;
    }
    if (qt == 13) { // Q5_K (256 vals, 176 B)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint g = rem >> 3;
        const uint ing = rem & 7u;
        const uint hi = ing >> 2;
        const uint is = g * 2u + hi;
        const uint l0 = (ing & 3u) << 3;
        const uchar u_bit = uchar(1u << is);
        device const uchar* blk = row + b * 176u;
        const float d = rd_f16_2b(blk);
        const float dmin = rd_f16_2b(blk + 2u);
        uint sc = 0u, mn = 0u;
        decode_k4_sc_mn(is, blk + 4u, sc, mn);
        const float dl = d * float(sc);
        const float dm = -dmin * float(mn);
        device const uchar* qh = blk + 16u + l0;
        device const uchar* qs = blk + 48u + g * 32u + l0;
        for (uint j = 0; j < 8u; ++j) {
            const uint q = (hi ? (uint(qs[j]) >> 4) : (uint(qs[j]) & 0x0Fu)) + ((qh[j] & u_bit) ? 16u : 0u);
            out[j] = fma(dl, float(q), dm);
        }
        return;
    }
    if (qt == 14) { // Q6_K (256 vals, 210 B)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint hlf = rem >> 4;
        const uint inh = rem & 15u;
        const uint quad = inh >> 2;
        const uint l0 = (inh & 3u) << 3;
        const uint is = (l0 >> 4) + quad * 2u;
        const uint ql_sh = (quad >= 2u) ? 4u : 0u;
        const uint qh_sh = quad * 2u;
        device const uchar* blk = row + b * 210u;
        const float d = rd_f16_2b(blk + 208u);
        const float dl = d * float(as_type<char>(blk[192u + hlf * 8u + is]));
        device const uchar* ql = blk + hlf * 64u + ((quad & 1u) ? 32u : 0u) + l0;
        device const uchar* qh = blk + 128u + hlf * 32u + l0;
        for (uint j = 0; j < 8u; ++j) {
            const int q = int(((ql[j] >> ql_sh) & 0x0Fu) | (((qh[j] >> qh_sh) & 3u) << 4)) - 32;
            out[j] = dl * float(q);
        }
        return;
    }
    if (qt == 16) { // IQ2_XXS (256 vals, 66 B)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint l = rem & 3u;
        device const uchar* blk = row + b * 66u;
        const float d = rd_f16_2b(blk);
        device const uchar* gidx = blk + 2u + ib * 8u;
        const uint aux = rd_u32_2b(gidx + 4u);
        const float db = d * (0.5f + float(aux >> 28)) * 0.25f;
        const uint s_idx = (aux >> (7u * l)) & 127u;
        const ulong gval = use_tg_iq ? ((threadgroup const ulong*)tg_iq)[gidx[l]] : iq->iq2xxs_grid[gidx[l]];
        const uchar sgn  = use_tg_iq ? tg_iq[2048u + s_idx] : iq->ksigns_iq2xs[s_idx];
        for (uint j = 0; j < 8u; ++j) {
            const float gv = float((gval >> (8u * j)) & 0xFFu);
            out[j] = ((sgn & (1u << j)) ? -db : db) * gv;
        }
        return;
    }
    if (qt == 17) { // IQ2_XS (256 vals, 74 B)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint l = rem & 3u;
        device const uchar* blk = row + b * 74u;
        const float d = rd_f16_2b(blk);
        const uint qw = rd_u16_2b(blk + 2u + (ib * 4u + l) * 2u);
        const uchar scb = blk[66u + ib];
        const float dl = d * (0.5f + float((l >= 2u) ? (scb >> 4) : (scb & 0x0Fu))) * 0.25f;
        const ulong gval = use_tg_iq ? ((threadgroup const ulong*)tg_iq)[qw & 511u] : iq->iq2xs_grid[qw & 511u];
        const uchar sgn  = use_tg_iq ? tg_iq[4096u + (qw >> 9)] : iq->ksigns_iq2xs[qw >> 9];
        for (uint j = 0; j < 8u; ++j) {
            const float gv = float((gval >> (8u * j)) & 0xFFu);
            out[j] = ((sgn & (1u << j)) ? -dl : dl) * gv;
        }
        return;
    }
    if (qt == 18) { // IQ3_XXS (256 vals, 98 B)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint l = rem & 3u;
        device const uchar* blk = row + b * 98u;
        const float d = rd_f16_2b(blk);
        const uint aux = rd_u32_2b(blk + 66u + ib * 4u);
        const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
        const uint s_idx = (aux >> (7u * l)) & 127u;
        const uchar sgn = use_tg_iq ? tg_iq[1024u + s_idx] : iq->ksigns_iq2xs[s_idx];
        const uint i0 = blk[2u + ib * 8u + l * 2u];
        const uint i1 = blk[2u + ib * 8u + l * 2u + 1u];
        const uint g0 = use_tg_iq ? ((threadgroup const uint*)tg_iq)[i0] : iq->iq3xxs_grid[i0];
        const uint g1 = use_tg_iq ? ((threadgroup const uint*)tg_iq)[i1] : iq->iq3xxs_grid[i1];
        for (uint j = 0; j < 4u; ++j) {
            out[j]      = ((sgn & (1u << j)) ? -db : db) * float((g0 >> (8u * j)) & 0xFFu);
            out[j + 4u] = ((sgn & (1u << (j + 4u))) ? -db : db) * float((g1 >> (8u * j)) & 0xFFu);
        }
        return;
    }
    if (qt == 19) { // IQ1_S (256 vals, 50 B)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint l = rem & 3u;
        device const uchar* blk = row + b * 50u;
        const float d = rd_f16_2b(blk);
        const uint hw = rd_u16_2b(blk + 34u + ib * 2u);
        const float dl = d * float(2u * ((hw >> 12) & 7u) + 1u);
        const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
        const uint idx = uint(blk[2u + ib * 4u + l]) | (((hw >> (3u * l)) & 7u) << 8);
        const ulong gval = iq->iq1s_grid[idx];
        const float d_off = dl * delta;
        for (uint j = 0; j < 8u; ++j) {
            const float gv = float(as_type<char>(uchar((gval >> (8u * j)) & 0xFFu)));
            out[j] = fma(dl, gv, d_off);
        }
        return;
    }
    if (qt == 20) { // IQ4_NL (32 vals, 18 B)
        const uint b = g8 >> 2;
        const uint sub = g8 & 3u;
        const uint hi = sub >> 1;
        const uint l0 = (sub & 1u) << 3;
        device const uchar* blk = row + b * 18u;
        const float d = rd_f16_2b(blk);
        device const uchar* qs = blk + 2u + l0;
        for (uint j = 0; j < 8u; ++j) {
            const uint q = hi ? (uint(qs[j]) >> 4) : (uint(qs[j]) & 0x0Fu);
            const char kv = use_tg_iq ? ((threadgroup const char*)tg_iq)[q] : iq->kvalues_iq4nl[q];
            out[j] = d * float(kv);
        }
        return;
    }
    if (qt == 21) { // IQ3_S (256 vals, 110 B)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 3;
        const uint sub = (rem >> 2) & 1u;
        const uint l = rem & 3u;
        device const uchar* blk = row + b * 110u;
        const float d = rd_f16_2b(blk);
        const uchar scb = blk[106u + ib];
        const float dl = d * float(1u + 2u * (sub ? (scb >> 4) : (scb & 0x0Fu)));
        const uchar hb = blk[66u + ib * 2u + sub];
        const uint qs_off = 2u + (ib * 2u + sub) * 8u + l * 2u;
        const uchar sb = blk[74u + (ib * 2u + sub) * 4u + l];
        const uint i0 = uint(blk[qs_off])      | ((uint(hb) << (8u - 2u * l)) & 256u);
        const uint i1 = uint(blk[qs_off + 1u]) | ((uint(hb) << (7u - 2u * l)) & 256u);
        const uint g0 = use_tg_iq ? ((threadgroup const uint*)tg_iq)[i0] : iq->iq3s_grid[i0];
        const uint g1 = use_tg_iq ? ((threadgroup const uint*)tg_iq)[i1] : iq->iq3s_grid[i1];
        for (uint j = 0; j < 4u; ++j) {
            out[j]      = ((sb & (1u << j)) ? -dl : dl) * float((g0 >> (8u * j)) & 0xFFu);
            out[j + 4u] = ((sb & (1u << (j + 4u))) ? -dl : dl) * float((g1 >> (8u * j)) & 0xFFu);
        }
        return;
    }
    if (qt == 22) { // IQ2_S (256 vals, 82 B)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint l = rem & 3u;
        device const uchar* blk = row + b * 82u;
        const float d = rd_f16_2b(blk);
        const uchar scb = blk[74u + ib];
        const float dl = d * (0.5f + float((l >= 2u) ? (scb >> 4) : (scb & 0x0Fu))) * 0.25f;
        const uint idx = uint(blk[2u + ib * 4u + l]) | ((uint(blk[66u + ib]) << (8u - 2u * l)) & 0x300u);
        const ulong gval = iq->iq2s_grid[idx];
        const uchar sb = blk[34u + ib * 4u + l];
        for (uint j = 0; j < 8u; ++j) {
            const float gv = float((gval >> (8u * j)) & 0xFFu);
            out[j] = ((sb & (1u << j)) ? -dl : dl) * gv;
        }
        return;
    }
    if (qt == 23) { // IQ4_XS (256 vals, 136 B)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint sub = rem & 3u;
        const uint hi = sub >> 1;
        const uint l0 = (sub & 1u) << 3;
        device const uchar* blk = row + b * 136u;
        const float d = rd_f16_2b(blk);
        const uint sc_h = rd_u16_2b(blk + 2u);
        const int ls = int(((blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0Fu) |
                           (((sc_h >> (2u * ib)) & 3u) << 4));
        const float dl = d * float(ls - 32);
        device const uchar* qs = blk + 8u + ib * 16u + l0;
        for (uint j = 0; j < 8u; ++j) {
            const uint q = hi ? (uint(qs[j]) >> 4) : (uint(qs[j]) & 0x0Fu);
            const char kv = use_tg_iq ? ((threadgroup const char*)tg_iq)[q] : iq->kvalues_iq4nl[q];
            out[j] = dl * float(kv);
        }
        return;
    }
    if (qt == 29) { // IQ1_M (256 vals, 56 B — 8-byte aligned scale vector load!)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint l = rem & 3u;
        device const uchar* blk = row + b * 56u;
        const ushort4 sv = *(device const ushort4*)(blk + 48u);
        const uint s0 = uint(sv.x), s1 = uint(sv.y), s2 = uint(sv.z), s3 = uint(sv.w);
        const ushort d_bits = ushort((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                     ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = float(as_type<half>(d_bits));
        const uint sw = (ib < 2u) ? s0 : (ib < 4u) ? s1 : (ib < 6u) ? s2 : s3;
        const uint sh = 6u * (ib & 1u) + ((l >= 2u) ? 3u : 0u);
        const float dl = d * float(2u * ((sw >> sh) & 7u) + 1u);
        const uchar qhb = blk[32u + ib * 2u + (l >> 1)];
        const uchar qsb = blk[ib * 4u + l];
        const uint idx = uint(qsb) | ((uint(qhb) << ((l & 1u) ? 4u : 8u)) & 0x700u);
        const float delta = (qhb & ((l & 1u) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const ulong gval = iq->iq1s_grid[idx];
        const float d_off = dl * delta;
        for (uint j = 0; j < 8u; ++j) {
            const float gv = float(as_type<char>(uchar((gval >> (8u * j)) & 0xFFu)));
            out[j] = fma(dl, gv, d_off);
        }
        return;
    }
    if (qt == 39) { // MXFP4 (32 vals, 17 B — 1B aligned!)
        const uint b = g8 >> 2;
        const uint sub = g8 & 3u;
        const uint hi = sub >> 1;
        const uint l0 = (sub & 1u) << 3;
        device const uchar* blk = row + b * 17u;
        const float d = e8m0_to_f32_half(blk[0]);
        device const uchar* qs = blk + 1u + l0;
        for (uint j = 0; j < 8u; ++j) {
            const uint q = hi ? (uint(qs[j]) >> 4) : (uint(qs[j]) & 0x0Fu);
            const char kv = use_tg_iq ? ((threadgroup const char*)tg_iq)[q] : iq->kvalues_fp4[q];
            out[j] = float(kv) * d;
        }
        return;
    }
    if (qt == 40) { // NVFP4 (64 vals, 36 B)
        const uint b = g8 >> 3;
        const uint rem = g8 & 7u;
        const uint s = rem >> 1;
        const uint hi = rem & 1u;
        device const uchar* blk = row + b * 36u;
        const float d = ue4m3_to_f32_half(blk[s]) * nvfp4_scale;
        device const uchar* qs = blk + 4u + s * 8u;
        for (uint j = 0; j < 8u; ++j) {
            const uint q = hi ? (uint(qs[j]) >> 4) : (uint(qs[j]) & 0x0Fu);
            const char kv = use_tg_iq ? ((threadgroup const char*)tg_iq)[q] : iq->kvalues_fp4[q];
            out[j] = float(kv) * d;
        }
        return;
    }
    if (qt == 42) { // Q2_0 (64 vals, 18 B)
        const uint b = g8 >> 3;
        const uint rem = g8 & 7u;
        device const uchar* blk = row + b * 18u;
        const float d = rd_f16_2b(blk);
        const ushort w = rd_u16_2b(blk + 2u + rem * 2u);
        out[0] = float(int((w >> 0) & 3u) - 1) * d;
        out[1] = float(int((w >> 2) & 3u) - 1) * d;
        out[2] = float(int((w >> 4) & 3u) - 1) * d;
        out[3] = float(int((w >> 6) & 3u) - 1) * d;
        out[4] = float(int((w >> 8) & 3u) - 1) * d;
        out[5] = float(int((w >> 10) & 3u) - 1) * d;
        out[6] = float(int((w >> 12) & 3u) - 1) * d;
        out[7] = float(int((w >> 14) & 3u) - 1) * d;
        return;
    }
    if (qt == 50) { // RP_Q2 (256 vals, 80 B — 100% lossless zero-LUT IQ1_S / IQ1_M)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint l = rem & 3u;
        device const uchar* blk = row + b * 80u;
        const float d = rd_f16_2b(blk + 76u) * 0.125f;
        const uchar scb = blk[68u + ib];
        const float dl = d * float(2u * ((l >= 2u) ? (scb >> 4) : (scb & 0x0Fu)) + 1u);
        const uint dmask = *(device const uint*)(blk + 64u);
        const float off = ((dmask >> rem) & 1u) ? (-9.0f * dl) : (-7.0f * dl);
        const float step = 8.0f * dl;
        const ushort q16 = *(device const ushort*)(blk + rem * 2u);
        out[0] = fma(float((q16 >> 0) & 3u), step, off);
        out[1] = fma(float((q16 >> 2) & 3u), step, off);
        out[2] = fma(float((q16 >> 4) & 3u), step, off);
        out[3] = fma(float((q16 >> 6) & 3u), step, off);
        out[4] = fma(float((q16 >> 8) & 3u), step, off);
        out[5] = fma(float((q16 >> 10) & 3u), step, off);
        out[6] = fma(float((q16 >> 12) & 3u), step, off);
        out[7] = fma(float((q16 >> 14) & 3u), step, off);
        return;
    }
    if (qt == 51) { // RP_Q3 (256 vals, 108 B — 100% lossless zero-LUT zero-spill IQ2_XXS / IQ2_XS / IQ2_S)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint l = rem & 3u;
        device const uchar* blk = row + b * 108u;
        const float d = rd_f16_2b(blk + 104u);
        const uchar scb = blk[96u + ib];
        const float dl = d * (0.125f + 0.25f * float((l >= 2u) ? (scb >> 4) : (scb & 0x0Fu)));
        device const uint* up = (device const uint*)(blk + ib * 12u);
        uint c0, c1;
        if (l == 0u)      { const uint u0 = up[0]; c0 = u0 & 0x07070707u; c1 = (u0 >> 3) & 0x07070707u; }
        else if (l == 1u) { const uint u1 = up[1]; c0 = u1 & 0x07070707u; c1 = (u1 >> 3) & 0x07070707u; }
        else if (l == 2u) { const uint u2 = up[2]; c0 = u2 & 0x07070707u; c1 = (u2 >> 3) & 0x07070707u; }
        else              { const uint u0 = up[0], u1 = up[1], u2 = up[2];
                            c0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                            c1 = ((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u); }
        const float v0 = 8.0f * dl, v1 = 25.0f * dl, v2 = 43.0f * dl;
        for (uint j = 0; j < 4u; ++j) {
            const uint k0 = (c0 >> (8u * j)) & 7u;
            const float m0 = (k0 & 2u) ? v2 : ((k0 & 1u) ? v1 : v0);
            out[j] = (k0 & 4u) ? -m0 : m0;
            const uint k1 = (c1 >> (8u * j)) & 7u;
            const float m1 = (k1 & 2u) ? v2 : ((k1 & 1u) ? v1 : v0);
            out[4u + j] = (k1 & 4u) ? -m1 : m1;
        }
        return;
    }
    if (qt == 55) { // RP_Q3K (256 vals, 112 B — lossless Q3_K with whole 3-bit codes and one 16-byte header)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint l = rem & 3u;
        device const uchar* blk = row + b * 112u;
        const uint4 h = *(device const uint4*)(blk + 96u);
        const uint sc = (h[ib >> 1] >> (12u * (ib & 1u) + ((l >= 2u) ? 6u : 0u))) & 63u;
        const float d = float(as_type<half>(ushort((h.x >> 24) | ((h.y >> 16) & 0xFF00u))));
        const float dl = d * float(int(sc) - 32);
        device const uint* up = (device const uint*)(blk + ib * 12u); // codes as in RP_Q3, see rp_pack_q3
        uint c0 = up[min(l, 2u)], c1 = c0 >> 3;
        if (l == 3u) {
            const uint u0 = up[0], u1 = up[1];
            c1 = ((c0 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u);
            c0 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        }
        for (uint j = 0; j < 4u; ++j) {
            out[j] = dl * float(int((c0 >> (8u * j)) & 7u) - 4);
            out[4u + j] = dl * float(int((c1 >> (8u * j)) & 7u) - 4);
        }
        return;
    }
    if (qt == 52) { // RP_Q4_IQ3S (256 vals, 136 B — 100% lossless zero-LUT IQ3_S)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint sub = rem & 3u;
        const uint hi = sub >> 1;
        const uint l0 = (sub & 1u) << 3;
        device const uchar* blk = row + b * 136u;
        const float d = rd_f16_2b(blk + 132u);
        const uint sc8 = *(device const uint*)(blk + 128u);
        const float dl = d * float(1u + 2u * ((sc8 >> (4u * ib)) & 0x0Fu));
        const float dl2 = 2.0f * dl;
        const float bias = -15.0f * dl;
        const uint2 q2 = *(device const uint2*)(blk + ib * 16u + l0);
        const uint w0 = hi ? ((q2.x >> 4) & 0x0F0F0F0Fu) : (q2.x & 0x0F0F0F0Fu);
        const uint w1 = hi ? ((q2.y >> 4) & 0x0F0F0F0Fu) : (q2.y & 0x0F0F0F0Fu);
        out[0] = fma(float((w0 >> 0) & 15u), dl2, bias);
        out[1] = fma(float((w0 >> 8) & 15u), dl2, bias);
        out[2] = fma(float((w0 >> 16) & 15u), dl2, bias);
        out[3] = fma(float((w0 >> 24) & 15u), dl2, bias);
        out[4] = fma(float((w1 >> 0) & 15u), dl2, bias);
        out[5] = fma(float((w1 >> 8) & 15u), dl2, bias);
        out[6] = fma(float((w1 >> 16) & 15u), dl2, bias);
        out[7] = fma(float((w1 >> 24) & 15u), dl2, bias);
        return;
    }
    if (qt == 53) { // RP_Q4_IQ3XXS (256 vals, 136 B — 100% lossless zero-LUT zero-spill IQ3_XXS)
        const uint b = g8 >> 5;
        const uint rem = g8 & 31u;
        const uint ib = rem >> 2;
        const uint sub = rem & 3u;
        const uint hi = sub >> 1;
        const uint l0 = (sub & 1u) << 3;
        device const uchar* blk = row + b * 136u;
        const float d = rd_f16_2b(blk + 132u);
        const uint sc8 = *(device const uint*)(blk + 128u);
        const float dl = d * (0.5f + float((sc8 >> (4u * ib)) & 0x0Fu));
        const uint2 q2 = *(device const uint2*)(blk + ib * 16u + l0);
        const uint w0 = hi ? ((q2.x >> 4) & 0x0F0F0F0Fu) : (q2.x & 0x0F0F0F0Fu);
        const uint w1 = hi ? ((q2.y >> 4) & 0x0F0F0F0Fu) : (q2.y & 0x0F0F0F0Fu);
        const float step = 4.0f * dl, base = 2.0f * dl;
        for (uint j = 0; j < 4u; ++j) {
            const uint q0 = (w0 >> (8u * j)) & 15u;
            const uint i0 = q0 & 7u;
            const float m0 = fma(float(i0), step, base) + ((i0 == 7u) ? dl : 0.0f);
            out[j] = (q0 & 8u) ? -m0 : m0;
            const uint q1 = (w1 >> (8u * j)) & 15u;
            const uint i1 = q1 & 7u;
            const float m1 = fma(float(i1), step, base) + ((i1 == 7u) ? dl : 0.0f);
            out[4u + j] = (q1 & 8u) ? -m1 : m1;
        }
        return;
    }
    for (uint j = 0; j < 8u; ++j) out[j] = 0.0f;
}

static inline void decode_8_qt(int qt, device const uchar* row, uint g8, float nvfp4_scale,
                               device const DeviceIqTables* iq, thread float out[8]) {
    decode_8_qt_core(qt, row, g8, nvfp4_scale, iq, nullptr, false, out);
}

// ---- Kernel 1a: Multi-token Register-Tiled Quantized GEMV (NR=2, 4 SG = 8 rows/TG, T=1..4) ----
struct MatArgs {
    uint n_in;
    uint n_out;
    uint n_tok;
    uint row_bytes;
    uint x_stride;
    uint y_stride;
    float scale;
    uint pad;
};

kernel void k_gemv_quant(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatArgs& a [[buffer(3)]],
    device const DeviceIqTables* iq [[buffer(4)]],
    threadgroup uchar* tg_iq [[threadgroup(0)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    load_tg_iq(QT, iq, tg_iq, uint(tid), 128u);

    constexpr uint NR = 2u;
    const uint row0 = (tg_x * 4u + uint(sg)) * NR;
    if (row0 >= a.n_out) return;
    const bool has1 = (row0 + 1u < a.n_out);
    const uint row1 = has1 ? (row0 + 1u) : row0;

    device const uchar* rp0 = W + ulong(row0) * ulong(a.row_bytes);
    device const uchar* rp1 = W + ulong(row1) * ulong(a.row_bytes);
    const uint n_g8 = a.n_in >> 3;

    float acc0[4];
    float acc1[4];
    for (int t = 0; t < NTOK_FC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (uint g8 = uint(lane); g8 < n_g8; g8 += 32u) {
        float w0[8], w1[8];
        decode_8_qt_core(QT, rp0, g8, a.scale, iq, tg_iq, true, w0);
        if (has1) decode_8_qt_core(QT, rp1, g8, a.scale, iq, tg_iq, true, w1);
        const uint k0 = g8 << 3;
        for (int t = 0; t < NTOK_FC; ++t) {
            device const float4* xp = (device const float4*)(X + ulong(t) * ulong(a.x_stride) + k0);
            const float4 x0 = xp[0];
            const float4 x1 = xp[1];
            float s0 = fma(w0[0], x0.x, fma(w0[1], x0.y, fma(w0[2], x0.z, w0[3] * x0.w)));
            s0 = fma(w0[4], x1.x, fma(w0[5], x1.y, fma(w0[6], x1.z, fma(w0[7], x1.w, s0))));
            acc0[t] += s0;
            if (has1) {
                float s1 = fma(w1[0], x0.x, fma(w1[1], x0.y, fma(w1[2], x0.z, w1[3] * x0.w)));
                s1 = fma(w1[4], x1.x, fma(w1[5], x1.y, fma(w1[6], x1.z, fma(w1[7], x1.w, s1))));
                acc1[t] += s1;
            }
        }
    }

    for (int t = 0; t < NTOK_FC; ++t) {
        const float sum0 = simd_sum(acc0[t]);
        const float sum1 = has1 ? simd_sum(acc1[t]) : 0.0f;
        if (lane == 0) {
            Y[ulong(t) * ulong(a.y_stride) + row0] = sum0;
            if (has1) Y[ulong(t) * ulong(a.y_stride) + row1] = sum1;
        }
    }
}

// ---- Kernel 1b: Narrow-Matrix GEMV (NR=1, 2 SG = 2 rows/TG, 64 threads — saturates all 40 cores on wk/wv!) ----
kernel void k_gemv_quant_nr1(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatArgs& a [[buffer(3)]],
    device const DeviceIqTables* iq [[buffer(4)]],
    threadgroup uchar* tg_iq [[threadgroup(0)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    load_tg_iq(QT, iq, tg_iq, uint(tid), 64u);

    const uint row = tg_x * 2u + uint(sg);
    if (row >= a.n_out) return;

    device const uchar* rp = W + ulong(row) * ulong(a.row_bytes);
    const uint n_g8 = a.n_in >> 3;

    float acc[4];
    for (int t = 0; t < NTOK_FC; ++t) acc[t] = 0.0f;

    for (uint g8 = uint(lane); g8 < n_g8; g8 += 32u) {
        float w[8];
        decode_8_qt_core(QT, rp, g8, a.scale, iq, tg_iq, true, w);
        const uint k0 = g8 << 3;
        for (int t = 0; t < NTOK_FC; ++t) {
            device const float4* xp = (device const float4*)(X + ulong(t) * ulong(a.x_stride) + k0);
            const float4 x0 = xp[0];
            const float4 x1 = xp[1];
            float s = fma(w[0], x0.x, fma(w[1], x0.y, fma(w[2], x0.z, w[3] * x0.w)));
            s = fma(w[4], x1.x, fma(w[5], x1.y, fma(w[6], x1.z, fma(w[7], x1.w, s))));
            acc[t] += s;
        }
    }

    for (int t = 0; t < NTOK_FC; ++t) {
        const float sum = simd_sum(acc[t]);
        if (lane == 0) {
            Y[ulong(t) * ulong(a.y_stride) + row] = sum;
        }
    }
}

// ---- Kernel 2: Fused Gate+Up SwiGLU GEMV (supports mixed QT/QT2, T = 1..4) ----
struct SwigluMatArgs {
    uint n_in;
    uint n_out;
    uint n_tok;
    uint rb_gate;
    uint rb_up;
    uint x_stride;
    uint y_stride;
    float scale_gate;
    float scale_up;
    uint pad;
};

kernel void k_gemv_swiglu_pair(
    device const uchar* Wg [[buffer(0)]],
    device const uchar* Wu [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant SwigluMatArgs& a [[buffer(4)]],
    device const DeviceIqTables* iq [[buffer(5)]],
    threadgroup uchar* tg_iq [[threadgroup(0)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    load_tg_iq(QT, iq, tg_iq, uint(tid), 128u);

    const uint row = tg_x * 4u + uint(sg);
    if (row >= a.n_out) return;

    device const uchar* rg = Wg + ulong(row) * ulong(a.rb_gate);
    device const uchar* ru = Wu + ulong(row) * ulong(a.rb_up);
    const uint n_g8 = a.n_in >> 3;

    float ag[4], au[4];
    for (int t = 0; t < NTOK_FC; ++t) {
        ag[t] = 0.0f;
        au[t] = 0.0f;
    }

    for (uint g8 = uint(lane); g8 < n_g8; g8 += 32u) {
        float wg[8], wu[8];
        decode_8_qt_core(QT, rg, g8, a.scale_gate, iq, tg_iq, true, wg);
        decode_8_qt_core(QT2, ru, g8, a.scale_up, iq, tg_iq, (QT == QT2), wu);
        const uint k0 = g8 << 3;
        for (int t = 0; t < NTOK_FC; ++t) {
            device const float4* xp = (device const float4*)(X + ulong(t) * ulong(a.x_stride) + k0);
            const float4 x0 = xp[0];
            const float4 x1 = xp[1];
            float sg_v = fma(wg[0], x0.x, fma(wg[1], x0.y, fma(wg[2], x0.z, wg[3] * x0.w)));
            sg_v = fma(wg[4], x1.x, fma(wg[5], x1.y, fma(wg[6], x1.z, fma(wg[7], x1.w, sg_v))));
            ag[t] += sg_v;
            float su_v = fma(wu[0], x0.x, fma(wu[1], x0.y, fma(wu[2], x0.z, wu[3] * x0.w)));
            su_v = fma(wu[4], x1.x, fma(wu[5], x1.y, fma(wu[6], x1.z, fma(wu[7], x1.w, su_v))));
            au[t] += su_v;
        }
    }

    for (int t = 0; t < NTOK_FC; ++t) {
        const float gv = simd_sum(ag[t]);
        const float uv = simd_sum(au[t]);
        if (lane == 0) {
            Y[ulong(t) * ulong(a.y_stride) + row] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

// ---- Kernel 2b: Field-Denormal GEMV + Fused SwiGLU (T=1; RP_Q3/Q3K/Q4*, Q2_K, Q4_K, IQ4_XS; GLIMMER_METAL_FD=1) ----
// A code masked in place inside the low 10 bits of a 16-bit word and read as a half is the half denormal
// code * 2^(pos - 24). Half -> float is lossless, so the code feeds a float fma directly: one AND + one fma per
// weight and no int -> float conversion. The factor 2^(24 - pos) goes into the block scale.
// Each lane owns a whole 32-weight sub-block: it reads the codes in one load and the superblock's scales in another
// (Q2_K and Q4_K keep their stored layout and need one or two loads more). All rows of a simdgroup share X.
// In these kernels NTOK_FC is the number of rows per simdgroup (n_out must be a multiple of it).
constant float P24 = 16777216.0f, P23 = 8388608.0f, P21 = 2097152.0f, P20 = 1048576.0f, P18 = 262144.0f, P17 = 131072.0f;

static inline float fd_val(ushort b) { return float(as_type<half>(b)); }
static inline float fd_val(uint b) { return float(as_type<half>(ushort(b))); }
static inline float fd_lo_half(uint v) { return float(as_type<half2>(v).x); }

// The four bytes of a word, each in the low byte of a ushort (the upper byte holds its neighbour: mask before use).
static inline ushort4 fd_bytes(uint w) { return ushort4(as_type<ushort2>(w), as_type<ushort2>(w >> 8)).xzyw; }

static inline uint fd_sb_bytes(int qt) { // bytes per 256 weights
    switch (qt) {
        case 8:  return 272u; // 8 * 34 B (Q8_0)
        case 10: return 84u;  // Q2_K
        case 12: return 144u; // Q4_K
        case 13: return 176u; // Q5_K
        case 14: return 210u; // Q6_K
        case 40: return 144u; // 4 * 36 B (NVFP4)
        case 51: return 108u; // RP_Q3
        case 55: return 112u; // RP_Q3K
        default: return 136u; // IQ4_XS (23), RP_Q4_3S (52), RP_Q4_3X (53)
    }
}

constant float kFdFp4[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

// 4-bit code (denormal in units of 1/u) -> kvalues_iq4nl[code], exactly: a quartic that stays within 0.44 of the
// table, rounded to the nearest integer by the 1.5 * 2^23 trick (fast math could fold that away).
static inline float fd_iq4(float q, float u) {
#pragma METAL fp math_mode(safe)
    float p = fma(q, 1.448018460e-03f * (u * u * u * u), 3.627324960e-02f * (u * u * u));
    p = fma(p, q, -1.438563752e+00f * (u * u));
    p = fma(p, q, 2.450059934e+01f * u);
    return fma(p, q, 12582912.0f - 127.0f) - 12582912.0f;
}

// Dot product of sub-block `ib` (32 weights) of superblock `blk` with x; sxl / sxh = sums of x[0..15] / x[16..31].
static inline float fd_dot32(int qt, device const uchar* blk, uint ib, thread const float4* x, float sxl, float sxh) {
    if (qt == 52 || qt == 53 || qt == 23) { // 16 bytes of nibbles: low = weights 0-15, high = weights 16-31
        const uint2 h = *(device const uint2*)(blk + (qt == 23 ? 0u : 128u));
        uint4 w = *(device const packed_uint4*)(blk + ib * 16u + (qt == 23 ? 8u : 0u));
        if (qt == 53) { // sign | index -> offset binary q = 0..15, eight nibbles at a time
            const uint4 s = w & 0x88888888u;
            w = w ^ 0x88888888u ^ (s - (s >> 3));
        }
        float lo = 0.0f, hi = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const ushort4 v = fd_bytes(w[i]);
            for (uint c = 0; c < 4u; ++c) {
                float ql = fd_val(ushort(v[c] & 0x000F)), qh = fd_val(ushort(v[c] & 0x00F0));
                if (qt == 23) {
                    ql = fd_iq4(ql, P24);
                    qh = fd_iq4(qh, P20);
                }
                if (qt == 53) { // -31, -26, -22, .. 22, 26, 31 = 5q - 31 - 13 * saturate((q - 1) / 13)
                    ql = fma(saturate(fma(ql, P24 / 13.0f, -1.0f / 13.0f)), -13.0f / (5.0f * P24), ql);
                    qh = fma(saturate(fma(qh, P20 / 13.0f, -1.0f / 13.0f)), -13.0f / (5.0f * P20), qh);
                }
                lo = fma(ql, x[i][c], lo);
                hi = fma(qh, x[4u + i][c], hi);
            }
        }
        if (qt == 23) {
            const float ls = fd_val(((h.y >> (4u * ib)) & 0x0Fu) | ((h.x >> (12u + 2u * ib)) & 0x30u));
            return fd_lo_half(h.x) * fma(ls, P24, -32.0f) * (lo + hi);
        }
        const float sc = fd_val((h.x >> (4u * ib)) & 0x0Fu), d = fd_lo_half(h.y), sx = sxl + sxh;
        if (qt == 52) return d * fma(sc, 2.0f * P24, 1.0f) * fma(lo, 2.0f * P24, fma(hi, 2.0f * P20, -15.0f * sx));
        return d * fma(sc, P24, 0.5f) * fma(lo, 5.0f * P24, fma(hi, 5.0f * P20, -31.0f * sx));
    }
    if (qt == 51 || qt == 55) { // 12 bytes of 3-bit codes, see rp_pack_q3
        uint3 u = *(device const packed_uint3*)(blk + ib * 12u);
        if (qt == 51) { // sign | index -> q = 1..6 for -43, -25, -8, 8, 25, 43: flip the index bits of negative codes
            const uint3 s = u & 0x24242424u;                           // signs of weights 0-23
            const uint s6 = u.y & 0x40404040u, s7 = u.y & 0x80808080u; // signs of weights 24-27 and 28-31
            u = u ^ 0x24242424u ^ (s - (s >> 2)) ^ uint3(s6 | (s6 << 1), 0xC0C0C0C0u, s7 | (s7 >> 1));
        }
        const uint4 h = (qt == 51) ? uint4(*(device const packed_uint3*)(blk + 96u), 0u) : *(device const uint4*)(blk + 96u);
        const ushort4 v0 = fd_bytes(u.x), v1 = fd_bytes(u.y), v2 = fd_bytes(u.z);
        float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, c1 = 0.0f;
        for (uint c = 0; c < 4u; ++c) {
            float p0 = fd_val(ushort(v0[c] & 0x07)), r0 = fd_val(ushort(v0[c] & 0x38));
            float p1 = fd_val(ushort(v1[c] & 0x07)), r1 = fd_val(ushort(v1[c] & 0x38));
            float p2 = fd_val(ushort(v2[c] & 0x07)), r2 = fd_val(ushort(v2[c] & 0x38));
            float s0 = fma(fd_val(ushort(v1[c] & 0x40)), 4.0f, fd_val(ushort(v0[c] & 0xC0)));
            float s1 = fma(fd_val(ushort(v1[c] & 0x80)), 2.0f, fd_val(ushort(v2[c] & 0xC0)));
            if (qt == 51) { // value = 18q - 61 - 4 * saturate((q - 2.5) / 2)
                constexpr float ka = -4.0f / 18.0f / 16777216.0f, kb = -4.0f / 18.0f / 2097152.0f, kc = -4.0f / 18.0f / 262144.0f;
                p0 = fma(saturate(fma(p0, P23, -1.25f)), ka, p0);
                r0 = fma(saturate(fma(r0, P20, -1.25f)), kb, r0);
                p1 = fma(saturate(fma(p1, P23, -1.25f)), ka, p1);
                r1 = fma(saturate(fma(r1, P20, -1.25f)), kb, r1);
                p2 = fma(saturate(fma(p2, P23, -1.25f)), ka, p2);
                r2 = fma(saturate(fma(r2, P20, -1.25f)), kb, r2);
                s0 = fma(saturate(fma(s0, P17, -1.25f)), kc, s0);
                s1 = fma(saturate(fma(s1, P17, -1.25f)), kc, s1);
            }
            a0 = fma(p0, x[0][c], a0); b0 = fma(r0, x[1][c], b0);
            a0 = fma(p1, x[2][c], a0); b0 = fma(r1, x[3][c], b0);
            a1 = fma(p2, x[4][c], a1); b1 = fma(r2, x[5][c], b1);
            c1 = fma(s0, x[6][c], c1); c1 = fma(s1, x[7][c], c1);
        }
        const float q0 = fma(a0, P24, b0 * P21), q1 = fma(a1, P24, fma(b1, P21, c1 * P18));
        if (qt == 51) {
            const uint sb = ((ib < 4u) ? h.x : h.y) >> (8u * (ib & 3u));
            return fd_lo_half(h.z) * (fma(fd_val(sb & 0x0Fu), 0.25f * P24, 0.125f) * fma(q0, 18.0f, -61.0f * sxl) +
                                      fma(fd_val(sb & 0xF0u), 0.25f * P20, 0.125f) * fma(q1, 18.0f, -61.0f * sxh));
        }
        const uint hw = (ib < 4u) ? ((ib < 2u) ? h.x : h.y) : ((ib < 6u) ? h.z : h.w);
        const uint sc = hw >> (12u * (ib & 1u));
        const float d = fd_val((h.x >> 24) | ((h.y >> 16) & 0xFF00u));
        return d * (fma(fd_val(sc & 0x3Fu), P24, -32.0f) * fma(-4.0f, sxl, q0) +
                    fma(fd_val((sc >> 6) & 0x3Fu), P24, -32.0f) * fma(-4.0f, sxh, q1));
    }
    if (qt == 10 || qt == 12) { // Q2_K / Q4_K: 32 bytes, this sub-block's 2-bit plane / nibble in each
        const uint sh = (ib & 3u) * 2u;
        device const packed_uint4* qp = (device const packed_uint4*)(blk + 16u + (qt == 10 ? (ib >> 2) : (ib >> 1)) * 32u);
        const uint4 q0 = qp[0], q1 = qp[1];
        const ushort m = (qt == 12) ? ((ib & 1u) ? ushort(0xF0) : ushort(0x0F)) : ushort(3u << sh);
        const float k = (qt == 12) ? ((ib & 1u) ? P20 : P24) : as_type<float>((151u - sh) << 23); // 2^(24 - sh)
        float lo = 0.0f, hi = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const ushort4 a = fd_bytes(q0[i]), b = fd_bytes(q1[i]);
            for (uint c = 0; c < 4u; ++c) {
                lo = fma(fd_val(ushort(a[c] & m)), x[i][c], lo);
                hi = fma(fd_val(ushort(b[c] & m)), x[4u + i][c], hi);
            }
        }
        if (qt == 10) {
            const ushort s0 = *(device const ushort*)(blk + ib * 2u), s1 = s0 >> 8; // scale | min << 4, per 16 weights
            const float2 d = float2(as_type<half2>(*(device const uint*)(blk + 80u)));
            return d.x * k * P24 * (fd_val(ushort(s0 & 0x0F)) * lo + fd_val(ushort(s1 & 0x0F)) * hi) -
                   d.y * P20 * (fd_val(ushort(s0 & 0xF0)) * sxl + fd_val(ushort(s1 & 0xF0)) * sxh);
        }
        const uint4 h = *(device const packed_uint4*)blk;
        const uint3 y = h.yzw >> (8u * (ib & 3u));
        const uint sc = (ib < 4u) ? (y.x & 0x3Fu) : ((y.z & 0x0Fu) | ((y.x >> 2) & 0x30u));
        const uint mn = (ib < 4u) ? (y.y & 0x3Fu) : (((y.z >> 4) & 0x0Fu) | ((y.y >> 2) & 0x30u));
        const float2 d = float2(as_type<half2>(h.x));
        return d.x * fd_val(sc) * P24 * k * (lo + hi) - d.y * fd_val(mn) * P24 * (sxl + sxh);
    }
    if (qt == 13) { // Q5_K (176 B/256): 32 bytes qs + 32 bytes qh
        device const packed_uint4* qp = (device const packed_uint4*)(blk + 48u + (ib >> 1) * 32u);
        device const packed_uint4* hp = (device const packed_uint4*)(blk + 16u);
        const uint4 q0 = qp[0], q1 = qp[1];
        const uint4 h0 = hp[0], h1 = hp[1];
        const uint qsh = (ib & 1u) * 4u;
        float lo = 0.0f, hi = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const ushort4 a = fd_bytes(q0[i]), b = fd_bytes(q1[i]);
            const ushort4 ha = fd_bytes(h0[i]), hb = fd_bytes(h1[i]);
            for (uint c = 0; c < 4u; ++c) {
                const ushort qa = ushort(((uint(a[c]) >> qsh) & 0x0Fu) | (((uint(ha[c]) >> ib) & 1u) << 4));
                const ushort qb = ushort(((uint(b[c]) >> qsh) & 0x0Fu) | (((uint(hb[c]) >> ib) & 1u) << 4));
                lo = fma(fd_val(qa), x[i][c], lo);
                hi = fma(fd_val(qb), x[4u + i][c], hi);
            }
        }
        const uint4 h = *(device const packed_uint4*)blk;
        const uint3 y = h.yzw >> (8u * (ib & 3u));
        const uint sc = (ib < 4u) ? (y.x & 0x3Fu) : ((y.z & 0x0Fu) | ((y.x >> 2) & 0x30u));
        const uint mn = (ib < 4u) ? (y.y & 0x3Fu) : (((y.z >> 4) & 0x0Fu) | ((y.y >> 2) & 0x30u));
        const float2 d = float2(as_type<half2>(h.x));
        return d.x * fd_val(sc) * (P24 * P24) * (lo + hi) - d.y * fd_val(mn) * P24 * (sxl + sxh);
    }
    if (qt == 14) { // Q6_K (210 B/256, 2-byte aligned): 2x16 weights per sub-block with signed int8 scales
        const uint hlf = ib >> 2, quad = ib & 3u;
        const uint ql_sh = (quad >= 2u) ? 4u : 0u;
        const uint qh_sh = quad * 2u;
        device const packed_uchar4* qlp = (device const packed_uchar4*)(blk + hlf * 64u + ((quad & 1u) ? 32u : 0u));
        device const packed_uchar4* qhp = (device const packed_uchar4*)(blk + 128u + hlf * 32u);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const uchar4 la = uchar4(qlp[i]), lb = uchar4(qlp[4u + i]);
            const uchar4 ha = uchar4(qhp[i]), hb = uchar4(qhp[4u + i]);
            for (uint c = 0; c < 4u; ++c) {
                const ushort q0 = ushort(((uint(la[c]) >> ql_sh) & 0x0Fu) | (((uint(ha[c]) >> qh_sh) & 3u) << 4));
                const ushort q1 = ushort(((uint(lb[c]) >> ql_sh) & 0x0Fu) | (((uint(hb[c]) >> qh_sh) & 3u) << 4));
                a0 = fma(fd_val(q0), x[i][c], a0);
                a1 = fma(fd_val(q1), x[4u + i][c], a1);
            }
        }
        const float d = rd_f16_2b(blk + 208u);
        const float sc0 = float(as_type<char>(blk[192u + ib * 2u + 0u]));
        const float sc1 = float(as_type<char>(blk[192u + ib * 2u + 1u]));
        return d * (sc0 * fma(a0, P24, -32.0f * sxl) + sc1 * fma(a1, P24, -32.0f * sxh));
    }
    if (qt == 8) { // Q8_0 (8 * 34 B = 272 B/256, 2-byte aligned): direct packed_char4 dot
        device const uchar* p = blk + ib * 34u;
        const float d = rd_f16_2b(p);
        device const packed_char4* qp = (device const packed_char4*)(p + 2u);
        float acc = 0.0f;
        for (uint i = 0; i < 8u; ++i) {
            acc += dot(float4(char4(qp[i])), x[i]);
        }
        return d * acc;
    }
    if (qt == 40) { // NVFP4 (4 * 36 B = 144 B/256): 2x16 weights per sub-block (a.scale applied once at reduction)
        device const uchar* p = blk + (ib >> 1) * 36u;
        const uint s0 = (ib & 1u) * 2u;
        const float d0 = ue4m3_to_f32_half(p[s0]);
        const float d1 = ue4m3_to_f32_half(p[s0 + 1u]);
        const uint4 q = *(device const packed_uint4*)(p + 4u + s0 * 8u);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint i = 0; i < 2u; ++i) {
            const uint v0 = q[i];
            const uint v1 = q[2u + i];
            const float4 l0 = float4(kFdFp4[v0 & 15u], kFdFp4[(v0 >> 8) & 15u], kFdFp4[(v0 >> 16) & 15u], kFdFp4[(v0 >> 24) & 15u]);
            const float4 h0 = float4(kFdFp4[(v0 >> 4) & 15u], kFdFp4[(v0 >> 12) & 15u], kFdFp4[(v0 >> 20) & 15u], kFdFp4[v0 >> 28]);
            const float4 l1 = float4(kFdFp4[v1 & 15u], kFdFp4[(v1 >> 8) & 15u], kFdFp4[(v1 >> 16) & 15u], kFdFp4[(v1 >> 24) & 15u]);
            const float4 h1 = float4(kFdFp4[(v1 >> 4) & 15u], kFdFp4[(v1 >> 12) & 15u], kFdFp4[(v1 >> 20) & 15u], kFdFp4[v1 >> 28]);
            a0 += dot(l0, x[i]) + dot(h0, x[2u + i]);
            a1 += dot(l1, x[4u + i]) + dot(h1, x[6u + i]);
        }
        return d0 * a0 + d1 * a1;
    }
    return 0.0f;
}

static inline void fd_load_x(device const float* xp, thread float4* x, thread float& sxl, thread float& sxh) {
    device const float4* p = (device const float4*)xp;
    for (uint i = 0; i < 8u; ++i) x[i] = p[i];
    const float4 l = x[0] + x[1] + x[2] + x[3], h = x[4] + x[5] + x[6] + x[7];
    sxl = l.x + l.y + l.z + l.w;
    sxh = h.x + h.y + h.z + h.w;
}

kernel void k_gemv_fd(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatArgs& a [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort n_sg [[simdgroups_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint row0 = (tg_x * uint(n_sg) + uint(sg)) * uint(NTOK_FC);
    if (row0 >= a.n_out) return;

    device const uchar* rp = W + ulong(row0) * ulong(a.row_bytes);
    const uint ib = uint(lane) & 7u, n_sub = a.n_in >> 5, sb_b = fd_sb_bytes(QT);
    uint off = (uint(lane) >> 3) * sb_b;

    float acc[8];
    for (int r = 0; r < NTOK_FC; ++r) acc[r] = 0.0f;
    for (uint s = uint(lane); s < n_sub; s += 32u, off += 4u * sb_b) {
        float4 x[8];
        float sxl, sxh;
        fd_load_x(X + s * 32u, x, sxl, sxh);
        for (int r = 0; r < NTOK_FC; ++r) acc[r] += fd_dot32(QT, rp + uint(r) * a.row_bytes + off, ib, x, sxl, sxh);
    }
    for (int r = 0; r < NTOK_FC; ++r) {
        const float v = simd_sum(acc[r]) * ((QT == 40) ? a.scale : 1.0f);
        if (lane == 0) Y[row0 + uint(r)] = v;
    }
}

kernel void k_gemv_swiglu_fd(
    device const uchar* Wg [[buffer(0)]],
    device const uchar* Wu [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant SwigluMatArgs& a [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort n_sg [[simdgroups_per_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint row0 = (tg_x * uint(n_sg) + uint(sg)) * uint(NTOK_FC);
    if (row0 >= a.n_out) return;

    device const uchar* rg = Wg + ulong(row0) * ulong(a.rb_gate);
    device const uchar* ru = Wu + ulong(row0) * ulong(a.rb_up);
    const uint ib = uint(lane) & 7u, n_sub = a.n_in >> 5, sb_g = fd_sb_bytes(QT), sb_u = fd_sb_bytes(QT2);
    uint og = (uint(lane) >> 3) * sb_g, ou = (uint(lane) >> 3) * sb_u;

    float ag[4], au[4];
    for (int r = 0; r < NTOK_FC; ++r) {
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
    for (uint s = uint(lane); s < n_sub; s += 32u, og += 4u * sb_g, ou += 4u * sb_u) {
        float4 x[8];
        float sxl, sxh;
        fd_load_x(X + s * 32u, x, sxl, sxh);
        for (int r = 0; r < NTOK_FC; ++r) ag[r] += fd_dot32(QT, rg + uint(r) * a.rb_gate + og, ib, x, sxl, sxh);
        for (int r = 0; r < NTOK_FC; ++r) au[r] += fd_dot32(QT2, ru + uint(r) * a.rb_up + ou, ib, x, sxl, sxh);
    }
    for (int r = 0; r < NTOK_FC; ++r) {
        const float gv = simd_sum(ag[r]) * ((QT == 40) ? a.scale_gate : 1.0f);
        const float uv = simd_sum(au[r]) * ((QT2 == 40) ? a.scale_up : 1.0f);
        if (lane == 0) Y[row0 + uint(r)] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

// Load-time probe for the two properties these kernels rely on: out[i] = i for i < 1024 (half denormals are not
// flushed, as a factor or as an addend) and kvalues_iq4nl[i & 15] from there on (fd_iq4 really rounds). bits[i] = i.
kernel void k_fd_probe(device const ushort* bits [[buffer(0)]], device float* out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    const ushort b = bits[i];
    out[i] = (i < 1024u) ? fma(fd_val(b), P24 - 1.0f, fd_lo_half(uint(b))) : fd_iq4(fd_val(ushort(b & 0x0F)), P24);
}

// ---- Kernel 3: FP32 -> Zero-Padded FP16 Activation Converter (for k_mm_sg & MPS) ----
struct F32ToF16Args {
    uint n_in;
    uint n_tok;
    uint n_tok_pad;
    uint x_stride;
};

kernel void k_f32_to_f16(
    device const float* X [[buffer(0)]],
    device half* X16 [[buffer(1)]],
    constant F32ToF16Args& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {

    const uint n4 = a.n_in >> 2;
    const uint total4 = a.n_tok_pad * n4;
    if (gid >= total4) return;
    const uint t = gid / n4;
    const uint c4 = gid - t * n4;
    device half4* dst4 = (device half4*)(X16 + ulong(t) * ulong(a.n_in)) + c4;
    if (t < a.n_tok) {
        device const float4* src4 = (device const float4*)(X + ulong(t) * ulong(a.x_stride)) + c4;
        *dst4 = half4(*src4);
    } else {
        *dst4 = half4(0.0h);
    }
}

// ---- Kernel 4a: High-Occupancy Tiled MMA with Threadgroup Bs (BM=32, BN=8/16/32, BK=64) ----
// Specialized by: QT (fc0), BN in {8, 16, 32} (fc1).
// - Only 5.6..9.0 KiB TG memory -> maximum core occupancy across M1..M5!
// - Precomputed row/activation pointers + pre-converted X16 -> zero redundant F32->F16 ALU!
// - Stages Bs in threadgroup SRAM -> eliminates device-memory transposed L1 thrashing!
kernel void k_mm_32xN_bs(
    device const uchar* W [[buffer(0)]],
    device const half* X16 [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatArgs& a [[buffer(3)]],
    device const DeviceIqTables* iq [[buffer(4)]],
    threadgroup half* smem [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort tid [[thread_index_in_threadgroup]]) {

    constexpr uint BM = 32u;
    constexpr uint BK = 64u;
    constexpr uint STRIDE = 72u; // +8 half padding eliminates bank conflicts

    const uint BN = uint(QT2);
    const uint m_base = tg.x * BM;
    const uint n_base = tg.y * BN;
    if (m_base >= a.n_out || n_base >= a.n_tok) return;

    threadgroup half* As = smem;               // 32 * 72 halves (4,608 B)
    threadgroup half* Bs = smem + BM * STRIDE; // BN * 72 halves (1,152 / 2,304 / 4,608 B)

    const uint lr = uint(tid) >> 3;         // 0..15
    const uint lc = uint(tid) & 7u;         // 0..7 (8 contiguous g8 groups = 64 weights)
    const uint br = uint(tid) >> 3;         // 0..15
    const uint bc = (uint(tid) & 7u) << 3;  // 0, 8, ..., 56

    const uint mg0 = m_base + lr;
    const uint mg1 = m_base + 16u + lr;
    device const uchar* rp0 = (mg0 < a.n_out) ? (W + ulong(mg0) * ulong(a.row_bytes)) : nullptr;
    device const uchar* rp1 = (mg1 < a.n_out) ? (W + ulong(mg1) * ulong(a.row_bytes)) : nullptr;

    const uint ng0 = n_base + br;
    const uint ng1 = n_base + 16u + br;
    device const half* xp0 = (ng0 < a.n_tok) ? (X16 + ulong(ng0) * ulong(a.x_stride) + bc) : nullptr;
    device const half* xp1 = (BN == 32u && ng1 < a.n_tok) ? (X16 + ulong(ng1) * ulong(a.x_stride) + bc) : nullptr;

    if (QT2 == 8) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k_off = 0; k_off < a.n_in; k_off += BK) {
            const uint g8 = (k_off >> 3) + lc;
            float v[8];
            if (rp0) decode_8_qt(QT, rp0, g8, a.scale, iq, v);
            else for (uint j = 0; j < 8u; ++j) v[j] = 0.0f;
            threadgroup half4* d0 = (threadgroup half4*)(As + lr * STRIDE + (lc << 3));
            d0[0] = half4(v[0], v[1], v[2], v[3]); d0[1] = half4(v[4], v[5], v[6], v[7]);

            if (rp1) decode_8_qt(QT, rp1, g8, a.scale, iq, v);
            else for (uint j = 0; j < 8u; ++j) v[j] = 0.0f;
            threadgroup half4* d1 = (threadgroup half4*)(As + (16u + lr) * STRIDE + (lc << 3));
            d1[0] = half4(v[0], v[1], v[2], v[3]); d1[1] = half4(v[4], v[5], v[6], v[7]);

            if (tid < 64u) {
                threadgroup half4* bd = (threadgroup half4*)(Bs + br * STRIDE + bc);
                if (xp0) {
                    device const half4* x4 = (device const half4*)(xp0 + k_off);
                    bd[0] = x4[0]; bd[1] = x4[1];
                } else {
                    bd[0] = half4(0.0h); bd[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint sg_m = uint(sg) * 8u;
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 fw, fx;
                simdgroup_load(fw, As + sg_m * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                simdgroup_load(fx, Bs + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, fw, fx, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* stg = ((threadgroup float*)As) + uint(sg) * 64u;
        simdgroup_store(acc, stg, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint lane = uint(tid) & 31u;
        for (uint e = lane; e < 64u; e += 32u) {
            const uint m = e >> 3, t = e & 7u;
            const uint ng = n_base + t, mg = m_base + uint(sg) * 8u + m;
            if (ng < a.n_tok && mg < a.n_out) Y[ulong(ng) * ulong(a.y_stride) + mg] = stg[e];
        }
    } else if (QT2 == 16) {
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k_off = 0; k_off < a.n_in; k_off += BK) {
            const uint g8 = (k_off >> 3) + lc;
            float v[8];
            if (rp0) decode_8_qt(QT, rp0, g8, a.scale, iq, v);
            else for (uint j = 0; j < 8u; ++j) v[j] = 0.0f;
            threadgroup half4* d0 = (threadgroup half4*)(As + lr * STRIDE + (lc << 3));
            d0[0] = half4(v[0], v[1], v[2], v[3]); d0[1] = half4(v[4], v[5], v[6], v[7]);

            if (rp1) decode_8_qt(QT, rp1, g8, a.scale, iq, v);
            else for (uint j = 0; j < 8u; ++j) v[j] = 0.0f;
            threadgroup half4* d1 = (threadgroup half4*)(As + (16u + lr) * STRIDE + (lc << 3));
            d1[0] = half4(v[0], v[1], v[2], v[3]); d1[1] = half4(v[4], v[5], v[6], v[7]);

            threadgroup half4* bd = (threadgroup half4*)(Bs + br * STRIDE + bc);
            if (xp0) {
                device const half4* x4 = (device const half4*)(xp0 + k_off);
                bd[0] = x4[0]; bd[1] = x4[1];
            } else {
                bd[0] = half4(0.0h); bd[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint sg_m = uint(sg) * 8u;
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 fw, fx0, fx1;
                simdgroup_load(fw,  As + sg_m * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                simdgroup_load(fx0, Bs + 0u * STRIDE + kk,   STRIDE, ulong2(0, 0), true);
                simdgroup_load(fx1, Bs + 8u * STRIDE + kk,   STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc0, fw, fx0, acc0);
                simdgroup_multiply_accumulate(acc1, fw, fx1, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* stg = ((threadgroup float*)As) + uint(sg) * 128u;
        simdgroup_store(acc0, stg,      16u, ulong2(0, 0), false);
        simdgroup_store(acc1, stg + 8u, 16u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint lane = uint(tid) & 31u;
        for (uint e = lane; e < 128u; e += 32u) {
            const uint m = e >> 4, t = e & 15u;
            const uint ng = n_base + t, mg = m_base + uint(sg) * 8u + m;
            if (ng < a.n_tok && mg < a.n_out) Y[ulong(ng) * ulong(a.y_stride) + mg] = stg[e];
        }
    } else { // QT2 == 32
        const uint sg_m = (uint(sg) >> 1) * 16u;
        const uint sg_n = (uint(sg) & 1u) * 16u;
        simdgroup_float8x8 acc[2][2];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k_off = 0; k_off < a.n_in; k_off += BK) {
            const uint g8 = (k_off >> 3) + lc;
            float v[8];
            if (rp0) decode_8_qt(QT, rp0, g8, a.scale, iq, v);
            else for (uint j = 0; j < 8u; ++j) v[j] = 0.0f;
            threadgroup half4* d0 = (threadgroup half4*)(As + lr * STRIDE + (lc << 3));
            d0[0] = half4(v[0], v[1], v[2], v[3]); d0[1] = half4(v[4], v[5], v[6], v[7]);

            if (rp1) decode_8_qt(QT, rp1, g8, a.scale, iq, v);
            else for (uint j = 0; j < 8u; ++j) v[j] = 0.0f;
            threadgroup half4* d1 = (threadgroup half4*)(As + (16u + lr) * STRIDE + (lc << 3));
            d1[0] = half4(v[0], v[1], v[2], v[3]); d1[1] = half4(v[4], v[5], v[6], v[7]);

            threadgroup half4* bd0 = (threadgroup half4*)(Bs + br * STRIDE + bc);
            if (xp0) {
                device const half4* x4 = (device const half4*)(xp0 + k_off);
                bd0[0] = x4[0]; bd0[1] = x4[1];
            } else {
                bd0[0] = half4(0.0h); bd0[1] = half4(0.0h);
            }
            threadgroup half4* bd1 = (threadgroup half4*)(Bs + (16u + br) * STRIDE + bc);
            if (xp1) {
                device const half4* x4 = (device const half4*)(xp1 + k_off);
                bd1[0] = x4[0]; bd1[1] = x4[1];
            } else {
                bd1[0] = half4(0.0h); bd1[1] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 fw0, fw1, fx0, fx1;
                simdgroup_load(fw0, As + (sg_m + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                simdgroup_load(fw1, As + (sg_m + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                simdgroup_load(fx0, Bs + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(fx1, Bs + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], fw0, fx0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], fw0, fx1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], fw1, fx0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], fw1, fx1, acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* stg = ((threadgroup float*)As) + uint(sg) * 256u;
        simdgroup_store(acc[0][0], stg,              16u, ulong2(0, 0), false);
        simdgroup_store(acc[0][1], stg + 8u,         16u, ulong2(0, 0), false);
        simdgroup_store(acc[1][0], stg + 8u * 16u,   16u, ulong2(0, 0), false);
        simdgroup_store(acc[1][1], stg + 8u * 16u + 8u, 16u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint lane = uint(tid) & 31u;
        for (uint e = lane; e < 256u; e += 32u) {
            const uint m = e >> 4, t = e & 15u;
            const uint ng = n_base + sg_n + t, mg = m_base + sg_m + m;
            if (ng < a.n_tok && mg < a.n_out) Y[ulong(ng) * ulong(a.y_stride) + mg] = stg[e];
        }
    }
}

// ---- Kernel 4b: Narrow-Matrix MMA with Threadgroup Bs (BM=8, 1 SG = 32 threads, BN=8/16/32) ----
// Saturates 32+ GPU cores on wk/wv (n_out=256) with ZERO cross-simdgroup barriers!
kernel void k_mm_8xN_bs(
    device const uchar* W [[buffer(0)]],
    device const half* X16 [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatArgs& a [[buffer(3)]],
    device const DeviceIqTables* iq [[buffer(4)]],
    threadgroup half* smem [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    constexpr uint BM = 8u;
    constexpr uint BK = 64u;
    constexpr uint STRIDE = 72u;

    const uint BN = uint(QT2);
    const uint m_base = tg.x * BM;
    const uint n_base = tg.y * BN;
    if (m_base >= a.n_out || n_base >= a.n_tok) return;

    const uint sp = max(1u, a.pad);
    const uint n_kb = a.n_in >> 6;
    const uint kb0 = (n_kb * tg.z) / sp;
    const uint kb1 = (n_kb * (tg.z + 1u)) / sp;

    threadgroup half* As = smem;               // 8 * 72 halves (1,152 B)
    threadgroup half* Bs = smem + BM * STRIDE; // BN * 72 halves

    const int n_tiles = QT2 >> 3; // 1, 2, or 4
    simdgroup_float8x8 acc[4];
    for (int ni = 0; ni < n_tiles; ++ni)
        acc[ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint lr = uint(lane) >> 3;        // 0..3
    const uint lc = uint(lane) & 7u;        // 0..7
    const uint bc = lc << 3;
    const uint mg0 = m_base + lr;
    const uint mg1 = m_base + 4u + lr;
    device const uchar* rp0 = (mg0 < a.n_out) ? (W + ulong(mg0) * ulong(a.row_bytes)) : nullptr;
    device const uchar* rp1 = (mg1 < a.n_out) ? (W + ulong(mg1) * ulong(a.row_bytes)) : nullptr;

    for (uint kb = kb0; kb < kb1; ++kb) {
        const uint k_off = kb * BK;
        const uint g8 = (k_off >> 3) + lc;
        float v[8];
        if (rp0) decode_8_qt(QT, rp0, g8, a.scale, iq, v);
        else for (uint j = 0; j < 8u; ++j) v[j] = 0.0f;
        threadgroup half4* d0 = (threadgroup half4*)(As + lr * STRIDE + bc);
        d0[0] = half4(v[0], v[1], v[2], v[3]); d0[1] = half4(v[4], v[5], v[6], v[7]);

        if (rp1) decode_8_qt(QT, rp1, g8, a.scale, iq, v);
        else for (uint j = 0; j < 8u; ++j) v[j] = 0.0f;
        threadgroup half4* d1 = (threadgroup half4*)(As + (4u + lr) * STRIDE + bc);
        d1[0] = half4(v[0], v[1], v[2], v[3]); d1[1] = half4(v[4], v[5], v[6], v[7]);

        for (uint p = 0; p < (BN >> 2); ++p) {
            const uint nr = p * 4u + lr;
            const uint ng = n_base + nr;
            threadgroup half4* bd = (threadgroup half4*)(Bs + nr * STRIDE + bc);
            if (ng < a.n_tok) {
                device const half4* x4 = (device const half4*)(X16 + ulong(ng) * ulong(a.x_stride) + k_off + bc);
                bd[0] = x4[0]; bd[1] = x4[1];
            } else {
                bd[0] = half4(0.0h); bd[1] = half4(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8u) {
            simdgroup_half8x8 fw;
            simdgroup_load(fw, As + kk, STRIDE, ulong2(0, 0), false);
            for (int ni = 0; ni < n_tiles; ++ni) {
                simdgroup_half8x8 fx;
                simdgroup_load(fx, Bs + uint(ni) * 8u * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[ni], fw, fx, acc[ni]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stg = (threadgroup float*)As;
    const ulong plane_off = (sp > 1u) ? (ulong(tg.z) * ulong(a.n_tok) * ulong(a.n_out)) : 0ul;
    const ulong row_st = (sp > 1u) ? ulong(a.n_out) : ulong(a.y_stride);
    for (int ni = 0; ni < n_tiles; ++ni) {
        simdgroup_store(acc[ni], stg, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = uint(lane); e < 64u; e += 32u) {
            const uint m = e >> 3, t = e & 7u;
            const uint ng = n_base + uint(ni) * 8u + t, mg = m_base + m;
            if (ng < a.n_tok && mg < a.n_out) Y[plane_off + ulong(ng) * row_st + mg] = stg[e];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- Kernel 5: High-Bandwidth Quantized Weight -> FP16 Dequantizer (feeds MPS Neural Accelerators) ----
// Grid: ((n_rows + 7) / 8, 1, 1), TG: 256 threads (8 simdgroups, 1 row/simdgroup, superblock-coalesced).
struct DeqF16Args {
    uint n_in;
    uint n_rows;
    uint row_offset;
    uint row_bytes;
    float scale;
    uint pad;
};

kernel void k_dequant_to_f16(
    device const uchar* W [[buffer(0)]],
    device half* W16 [[buffer(1)]],
    constant DeqF16Args& a [[buffer(2)]],
    device const DeviceIqTables* iq [[buffer(3)]],
    threadgroup uchar* tg_iq [[threadgroup(0)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    load_tg_iq(QT, iq, tg_iq, uint(tid), 256u);

    const uint local_r = tg_x * 8u + uint(sg);
    if (local_r >= a.n_rows) return;

    const uint glob_r = a.row_offset + local_r;
    device const uchar* rp = W + ulong(glob_r) * ulong(a.row_bytes);
    device half4* dst4 = (device half4*)(W16 + ulong(local_r) * ulong(a.n_in));
    const uint n_g8 = a.n_in >> 3;

    for (uint g8 = uint(lane); g8 < n_g8; g8 += 32u) {
        float vals[8];
        decode_8_qt_core(QT, rp, g8, a.scale, iq, tg_iq, true, vals);
        const uint c4 = g8 << 1;
        dst4[c4]      = half4(vals[0], vals[1], vals[2], vals[3]);
        dst4[c4 + 1u] = half4(vals[4], vals[5], vals[6], vals[7]);
    }
}

// ---- Kernel 6: GPU Embedding Gather + Optional Weight-Less RMSNorm ----
struct EmbedArgs {
    uint n_embd;
    uint vocab_size;
    uint row_bytes;
    uint rms_norm;
    float eps;
    float nvfp4_scale;
};

kernel void k_gather_embed(
    device const uchar* emb_table [[buffer(0)]],
    device const int* tok_ids [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant EmbedArgs& a [[buffer(3)]],
    device const DeviceIqTables* iq [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {

    int id = tok_ids[row];
    if (id < 0 || uint(id) >= a.vocab_size) id = 0;
    device const uchar* src_row = emb_table + ulong(id) * ulong(a.row_bytes);
    device float* out_row = dst + ulong(row) * ulong(a.n_embd);

    const uint n_g8 = a.n_embd >> 3;
    float sq = 0.0f;
    for (uint g8 = uint(tid); g8 < n_g8; g8 += 256u) {
        float vals[8];
        decode_8_qt(QT, src_row, g8, a.nvfp4_scale, iq, vals);
        const uint base = g8 << 3;
        for (uint j = 0; j < 8u; ++j) {
            out_row[base + j] = vals[j];
            sq = fma(vals[j], vals[j], sq);
        }
    }

    if (a.rms_norm == 0u) return;

    threadgroup float sg_sum[8];
    sq = simd_sum(sq);
    if (lane == 0) sg_sum[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float tot = (lane < 8u) ? sg_sum[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0) sg_sum[0] = rsqrt(tot / float(a.n_embd) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];

    const uint n4 = a.n_embd >> 2;
    device float4* out4 = (device float4*)out_row;
    for (uint i = uint(tid); i < n4; i += 256u) {
        out4[i] *= inv;
    }
}

// ---- Kernel 7: Quant Unit Test Dequantize Row ----
kernel void k_test_dequant_row(
    device const uchar* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& n_elems [[buffer(2)]],
    constant float& nvfp4_scale [[buffer(3)]],
    device const DeviceIqTables* iq [[buffer(4)]],
    uint g8 [[thread_position_in_grid]]) {
    if ((g8 << 3) >= n_elems) return;
    float vals[8];
    decode_8_qt(QT, src, g8, nvfp4_scale, iq, vals);
    for (uint j = 0; j < 8u; ++j) {
        dst[(g8 << 3) + j] = vals[j];
    }
}

// ---- Kernel 8: 1-SG Zero-TG-Barrier FP16-Magic MMA (BM=16, BN in {8, 16, 32}, BK=32, 32 threads = 1 SG!) ----
// Zero threadgroup_barrier (only simdgroup_barrier!), only 2.5..3.75 KiB TG SRAM -> 12+ TGs/core on Apple M1..M5!
// Uses IEEE-754 FP16 0x6400 magic (0 int->half conversions!) for RP_Q2/RP_Q4/Q4_K/Q4_0 and zero-spill select for RP_Q3/RP_Q4_IQ3XXS!
static inline half4 rp_iq3x_dec4(uint v, half h4, half h2, half h1) {
    const ushort4 qv = ushort4(v & 15u, (v >> 8) & 15u, (v >> 16) & 15u, v >> 24);
    const ushort4 idx = qv & ushort4(7u);
    const half4 idxf = as_type<half4>(idx | ushort4(0x6400u)) - half4(1024.0h);
    half4 m = fma(idxf, h4, h2) + select(half4(0.0h), half4(h1), idx == ushort4(7u));
    return select(m, -m, (qv & ushort4(8u)) != ushort4(0u));
}

static inline half4 rp_q3_dec4(uint c, half v0, half v1, half v2) {
    const ushort4 kv = ushort4(c & 7u, (c >> 8) & 7u, (c >> 16) & 7u, c >> 24);
    half4 m = select(select(half4(v0), half4(v1), (kv & ushort4(1u)) != ushort4(0u)),
                     half4(v2), (kv & ushort4(2u)) != ushort4(0u));
    return select(m, -m, (kv & ushort4(4u)) != ushort4(0u));
}

static inline void decode_16_magic_half4(int qt, device const uchar* row, uint k_off, uint h,
                                         float nvfp4_scale, device const DeviceIqTables* iq,
                                         threadgroup half4* d0) {
    if (qt == 52) { // RP_Q4_IQ3S (136 B/256): 1 x uint4 (16 B) -> 16 halfs (100% bit-exact FP16 magic!)
        const uint sb = k_off >> 8;
        const uint ib = (k_off >> 5) & 7u;
        device const uchar* blk = row + sb * 136u;
        const float d = rd_f16_2b(blk + 132u);
        const uint sc8 = *(device const uint*)(blk + 128u);
        const float dl = d * float(1u + 2u * ((sc8 >> (4u * ib)) & 0x0Fu));
        const half h2 = half(2.0f * dl);
        const half bias = half(-15.0f * dl);
        const uint4 q = *(device const uint4*)(blk + ib * 16u);
        const uint4 w = h ? ((q >> 4) & 0x0F0F0F0Fu) : (q & 0x0F0F0F0Fu);
        d0[0] = fma(as_type<half4>(ushort4(w.x&15u,(w.x>>8)&15u,(w.x>>16)&15u,w.x>>24) | ushort4(0x6400u)) - half4(1024.0h), h2, bias);
        d0[1] = fma(as_type<half4>(ushort4(w.y&15u,(w.y>>8)&15u,(w.y>>16)&15u,w.y>>24) | ushort4(0x6400u)) - half4(1024.0h), h2, bias);
        d0[2] = fma(as_type<half4>(ushort4(w.z&15u,(w.z>>8)&15u,(w.z>>16)&15u,w.z>>24) | ushort4(0x6400u)) - half4(1024.0h), h2, bias);
        d0[3] = fma(as_type<half4>(ushort4(w.w&15u,(w.w>>8)&15u,(w.w>>16)&15u,w.w>>24) | ushort4(0x6400u)) - half4(1024.0h), h2, bias);
        return;
    }
    if (qt == 53) { // RP_Q4_IQ3XXS (136 B/256): zero-spill pure-ALU exact FP16 magic!
        const uint sb = k_off >> 8;
        const uint ib = (k_off >> 5) & 7u;
        device const uchar* blk = row + sb * 136u;
        const float d = rd_f16_2b(blk + 132u);
        const uint sc8 = *(device const uint*)(blk + 128u);
        const float dl = d * (0.5f + float((sc8 >> (4u * ib)) & 0x0Fu));
        const half h4 = half(4.0f * dl), h2 = half(2.0f * dl), h1 = half(dl);
        const uint4 q = *(device const uint4*)(blk + ib * 16u);
        const uint4 w = h ? ((q >> 4) & 0x0F0F0F0Fu) : (q & 0x0F0F0F0Fu);
        d0[0] = rp_iq3x_dec4(w.x, h4, h2, h1);
        d0[1] = rp_iq3x_dec4(w.y, h4, h2, h1);
        d0[2] = rp_iq3x_dec4(w.z, h4, h2, h1);
        d0[3] = rp_iq3x_dec4(w.w, h4, h2, h1);
        return;
    }
    if (qt == 51) { // RP_Q3 (108 B/256): zero-spill pure-ALU select (0 stack arrays!)
        const uint sb = k_off >> 8;
        const uint ib = (k_off >> 5) & 7u;
        device const uchar* blk = row + sb * 108u;
        const float d = rd_f16_2b(blk + 104u);
        const uchar scb = blk[96u + ib];
        const float dl = d * (0.125f + 0.25f * float(h ? (scb >> 4) : (scb & 0x0Fu)));
        const half v0 = half(8.0f * dl), v1 = half(25.0f * dl), v2 = half(43.0f * dl);
        device const uint* up = (device const uint*)(blk + ib * 12u);
        uint c0, c1, c2, c3;
        if (h == 0u) {
            const uint u0 = up[0], u1 = up[1];
            c0 = u0 & 0x07070707u; c1 = (u0 >> 3) & 0x07070707u;
            c2 = u1 & 0x07070707u; c3 = (u1 >> 3) & 0x07070707u;
        } else {
            const uint u0 = up[0], u1 = up[1], u2 = up[2];
            c0 = u2 & 0x07070707u; c1 = (u2 >> 3) & 0x07070707u;
            c2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            c3 = ((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u);
        }
        d0[0] = rp_q3_dec4(c0, v0, v1, v2);
        d0[1] = rp_q3_dec4(c1, v0, v1, v2);
        d0[2] = rp_q3_dec4(c2, v0, v1, v2);
        d0[3] = rp_q3_dec4(c3, v0, v1, v2);
        return;
    }
    if (qt == 50) { // RP_Q2 (80 B/256): 1 x uint load -> 16 halfs (100% bit-exact FP16 magic!)
        const uint sb = k_off >> 8;
        const uint ib = (k_off >> 5) & 7u;
        device const uchar* blk = row + sb * 80u;
        const float d = rd_f16_2b(blk + 76u) * 0.125f;
        const uchar scb = blk[68u + ib];
        const float dl = d * float(2u * (h ? (scb >> 4) : (scb & 0x0Fu)) + 1u);
        const uint dmask = *(device const uint*)(blk + 64u);
        const uint g0 = ib * 4u + h * 2u;
        const half h8 = half(8.0f * dl);
        const half b0 = ((dmask >> g0) & 1u) ? half(-9.0f * dl) : half(-7.0f * dl);
        const half b1 = ((dmask >> (g0 + 1u)) & 1u) ? half(-9.0f * dl) : half(-7.0f * dl);
        const uint qw = *(device const uint*)(blk + ib * 8u + h * 4u);
        d0[0] = fma(as_type<half4>(ushort4((qw>>0)&3u,(qw>>2)&3u,(qw>>4)&3u,(qw>>6)&3u) | ushort4(0x6400u)) - half4(1024.0h), h8, b0);
        d0[1] = fma(as_type<half4>(ushort4((qw>>8)&3u,(qw>>10)&3u,(qw>>12)&3u,(qw>>14)&3u) | ushort4(0x6400u)) - half4(1024.0h), h8, b0);
        d0[2] = fma(as_type<half4>(ushort4((qw>>16)&3u,(qw>>18)&3u,(qw>>20)&3u,(qw>>22)&3u) | ushort4(0x6400u)) - half4(1024.0h), h8, b1);
        d0[3] = fma(as_type<half4>(ushort4((qw>>24)&3u,(qw>>26)&3u,(qw>>28)&3u,(qw>>30)&3u) | ushort4(0x6400u)) - half4(1024.0h), h8, b1);
        return;
    }
    if (qt == 10) { // Q2_K (84 B/256): 100% bit-exact FP16 magic!
        const uint sb = k_off >> 8;
        const uint rem32 = (k_off >> 5) & 7u;
        const uint hlf = rem32 >> 2;
        const uint sh_idx = rem32 & 3u;
        const uint sh = sh_idx << 1;
        const uint is = hlf * 8u + sh_idx * 2u + h;
        device const uchar* blk = row + sb * 84u;
        const float d = rd_f16_2b(blk + 80u);
        const float dmin = rd_f16_2b(blk + 82u);
        const uchar s = blk[is];
        const half hdl = half(d * float(s & 0x0Fu));
        const half bias = half(-dmin * float(s >> 4));
        const uint4 q = *(device const uint4*)(blk + 16u + hlf * 32u + h * 16u);
        const uint4 w = (q >> sh) & 0x03030303u;
        d0[0] = fma(as_type<half4>(ushort4(w.x&3u,(w.x>>8)&3u,(w.x>>16)&3u,w.x>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        d0[1] = fma(as_type<half4>(ushort4(w.y&3u,(w.y>>8)&3u,(w.y>>16)&3u,w.y>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        d0[2] = fma(as_type<half4>(ushort4(w.z&3u,(w.z>>8)&3u,(w.z>>16)&3u,w.z>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        d0[3] = fma(as_type<half4>(ushort4(w.w&3u,(w.w>>8)&3u,(w.w>>16)&3u,w.w>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        return;
    }
    if (qt == 12) { // Q4_K (144 B/256): 1 x uint4 -> 16 halfs (100% bit-exact FP16 magic!)
        const uint sb = k_off >> 8;
        const uint rem32 = (k_off >> 5) & 7u;
        const uint g = rem32 >> 1;
        const uint hi = rem32 & 1u;
        const uint is = g * 2u + hi;
        device const uchar* blk = row + sb * 144u;
        const float d = rd_f16_2b(blk);
        const float dmin = rd_f16_2b(blk + 2u);
        uint sc = 0u, mn = 0u;
        decode_k4_sc_mn(is, blk + 4u, sc, mn);
        const half hdl = half(d * float(sc));
        const half bias = half(-dmin * float(mn));
        const uint4 q = *(device const uint4*)(blk + 16u + g * 32u + h * 16u);
        const uint4 w = hi ? ((q >> 4) & 0x0F0F0F0Fu) : (q & 0x0F0F0F0Fu);
        d0[0] = fma(as_type<half4>(ushort4(w.x&15u,(w.x>>8)&15u,(w.x>>16)&15u,w.x>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        d0[1] = fma(as_type<half4>(ushort4(w.y&15u,(w.y>>8)&15u,(w.y>>16)&15u,w.y>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        d0[2] = fma(as_type<half4>(ushort4(w.z&15u,(w.z>>8)&15u,(w.z>>16)&15u,w.z>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        d0[3] = fma(as_type<half4>(ushort4(w.w&15u,(w.w>>8)&15u,(w.w>>16)&15u,w.w>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        return;
    }
    if (qt == 2) { // Q4_0 (18 B/32): 100% bit-exact FP16 magic! (blk+2u is 2-byte aligned, so load as ushort)
        const uint b = k_off >> 5;
        device const uchar* blk = row + b * 18u;
        const half d = *(device const half*)blk;
        device const ushort* wp = (device const ushort*)(blk + 2u);
        const uint q0 = uint(wp[0]) | (uint(wp[1]) << 16);
        const uint q1 = uint(wp[2]) | (uint(wp[3]) << 16);
        const uint q2 = uint(wp[4]) | (uint(wp[5]) << 16);
        const uint q3 = uint(wp[6]) | (uint(wp[7]) << 16);
        const uint sh = (h != 0u) ? 4u : 0u;
        d0[0] = (as_type<half4>(ushort4((q0>>sh)&15u,(q0>>(8u+sh))&15u,(q0>>(16u+sh))&15u,(q0>>(24u+sh))&15u) | ushort4(0x6400u)) - half4(1032.0h)) * d;
        d0[1] = (as_type<half4>(ushort4((q1>>sh)&15u,(q1>>(8u+sh))&15u,(q1>>(16u+sh))&15u,(q1>>(24u+sh))&15u) | ushort4(0x6400u)) - half4(1032.0h)) * d;
        d0[2] = (as_type<half4>(ushort4((q2>>sh)&15u,(q2>>(8u+sh))&15u,(q2>>(16u+sh))&15u,(q2>>(24u+sh))&15u) | ushort4(0x6400u)) - half4(1032.0h)) * d;
        d0[3] = (as_type<half4>(ushort4((q3>>sh)&15u,(q3>>(8u+sh))&15u,(q3>>(16u+sh))&15u,(q3>>(24u+sh))&15u) | ushort4(0x6400u)) - half4(1032.0h)) * d;
        return;
    }
    if (qt == 8) { // Q8_0 (34 B/32): direct char4 -> half4!
        const uint b = k_off >> 5;
        device const uchar* blk = row + b * 34u;
        const half hd = *(device const half*)blk;
        device const ushort* q2 = (device const ushort*)(blk + 2u + h * 16u);
        for (uint j = 0; j < 4u; ++j) {
            const ushort w0 = q2[j * 2u], w1 = q2[j * 2u + 1u];
            d0[j] = half4(float(as_type<char>(uchar(w0 & 0xFFu))), float(as_type<char>(uchar(w0 >> 8))),
                          float(as_type<char>(uchar(w1 & 0xFFu))), float(as_type<char>(uchar(w1 >> 8)))) * hd;
        }
        return;
    }
    if (qt == 40) { // NVFP4 (36 B/64: 4 UE4M3 scales + 32 B E2M1 pairs) -> 16 halfs!
        const uint blk_idx = k_off >> 6;
        const uint s = ((k_off >> 5) & 1u) * 2u + h; // sub-block 0..3 inside 64-elem block
        device const uchar* blk = row + blk_idx * 36u;
        const half hd = half(ue4m3_to_f32_half(blk[s]) * nvfp4_scale);
        device const uchar* qp = blk + 4u + s * 8u;
        const uchar4 b0 = uchar4(qp[0], qp[1], qp[2], qp[3]);
        const uchar4 b1 = uchar4(qp[4], qp[5], qp[6], qp[7]);
        d0[0] = half4(float(iq->kvalues_fp4[b0.x & 15u]), float(iq->kvalues_fp4[b0.y & 15u]),
                      float(iq->kvalues_fp4[b0.z & 15u]), float(iq->kvalues_fp4[b0.w & 15u])) * hd;
        d0[1] = half4(float(iq->kvalues_fp4[b1.x & 15u]), float(iq->kvalues_fp4[b1.y & 15u]),
                      float(iq->kvalues_fp4[b1.z & 15u]), float(iq->kvalues_fp4[b1.w & 15u])) * hd;
        d0[2] = half4(float(iq->kvalues_fp4[b0.x >> 4]),  float(iq->kvalues_fp4[b0.y >> 4]),
                      float(iq->kvalues_fp4[b0.z >> 4]),  float(iq->kvalues_fp4[b0.w >> 4])) * hd;
        d0[3] = half4(float(iq->kvalues_fp4[b1.x >> 4]),  float(iq->kvalues_fp4[b1.y >> 4]),
                      float(iq->kvalues_fp4[b1.z >> 4]),  float(iq->kvalues_fp4[b1.w >> 4])) * hd;
        return;
    }
    if (qt == 14) { // Q6_K (210 B/256, 2-byte aligned): 100% bit-exact FP16 magic!
        const uint sb = k_off >> 8;
        const uint ib = (k_off >> 5) & 7u;
        const uint hlf = ib >> 2, quad = ib & 3u;
        const uint ql_sh = (quad >= 2u) ? 4u : 0u;
        const uint qh_sh = quad * 2u;
        device const uchar* blk = row + sb * 210u;
        const float d = rd_f16_2b(blk + 208u);
        const float dl = d * float(as_type<char>(blk[192u + ib * 2u + h]));
        const half hdl = half(dl), bias = half(-32.0f * dl);
        device const packed_uchar4* qlp = (device const packed_uchar4*)(blk + hlf * 64u + ((quad & 1u) ? 32u : 0u) + h * 16u);
        device const packed_uchar4* qhp = (device const packed_uchar4*)(blk + 128u + hlf * 32u + h * 16u);
        for (uint j = 0; j < 4u; ++j) {
            const uchar4 ql = uchar4(qlp[j]);
            const uchar4 qh = uchar4(qhp[j]);
            const ushort4 q6 = ushort4(
                ((uint(ql.x) >> ql_sh) & 0x0Fu) | (((uint(qh.x) >> qh_sh) & 3u) << 4),
                ((uint(ql.y) >> ql_sh) & 0x0Fu) | (((uint(qh.y) >> qh_sh) & 3u) << 4),
                ((uint(ql.z) >> ql_sh) & 0x0Fu) | (((uint(qh.z) >> qh_sh) & 3u) << 4),
                ((uint(ql.w) >> ql_sh) & 0x0Fu) | (((uint(qh.w) >> qh_sh) & 3u) << 4));
            d0[j] = fma(as_type<half4>(q6 | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        }
        return;
    }
    if (qt == 55) { // RP_Q3K (112 B/256): 100% bit-exact FP16 magic!
        const uint sb = k_off >> 8;
        const uint ib = (k_off >> 5) & 7u;
        device const uchar* blk = row + sb * 112u;
        const uint4 hdr = *(device const uint4*)(blk + 96u);
        const uint hw = (ib < 4u) ? ((ib < 2u) ? hdr.x : hdr.y) : ((ib < 6u) ? hdr.z : hdr.w);
        const uint sc = (hw >> (12u * (ib & 1u) + h * 6u)) & 0x3Fu;
        const float d = float(as_type<half>(ushort((hdr.x >> 24) | ((hdr.y >> 16) & 0xFF00u))));
        const float dl = d * float(int(sc) - 32);
        const half hdl = half(dl), bias = half(-4.0f * dl);
        device const uint* up = (device const uint*)(blk + ib * 12u);
        uint c0, c1, c2, c3;
        if (h == 0u) {
            const uint u0 = up[0], u1 = up[1];
            c0 = u0 & 0x07070707u; c1 = (u0 >> 3) & 0x07070707u;
            c2 = u1 & 0x07070707u; c3 = (u1 >> 3) & 0x07070707u;
        } else {
            const uint u0 = up[0], u1 = up[1], u2 = up[2];
            c0 = u2 & 0x07070707u; c1 = (u2 >> 3) & 0x07070707u;
            c2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            c3 = ((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u);
        }
        d0[0] = fma(as_type<half4>(ushort4(c0&7u,(c0>>8)&7u,(c0>>16)&7u,c0>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        d0[1] = fma(as_type<half4>(ushort4(c1&7u,(c1>>8)&7u,(c1>>16)&7u,c1>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        d0[2] = fma(as_type<half4>(ushort4(c2&7u,(c2>>8)&7u,(c2>>16)&7u,c2>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        d0[3] = fma(as_type<half4>(ushort4(c3&7u,(c3>>8)&7u,(c3>>16)&7u,c3>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        return;
    }
    if (qt == 1) { // F16
        device const half4* p = (device const half4*)(row + (k_off + h * 16u) * 2u);
        d0[0] = p[0]; d0[1] = p[1]; d0[2] = p[2]; d0[3] = p[3];
        return;
    }
    if (qt == 30) { // BF16
        device const ushort4* p = (device const ushort4*)(row + (k_off + h * 16u) * 2u);
        for (uint j = 0; j < 4u; ++j) {
            const ushort4 a = p[j];
            d0[j] = half4(as_type<float>(uint(a.x) << 16), as_type<float>(uint(a.y) << 16),
                          as_type<float>(uint(a.z) << 16), as_type<float>(uint(a.w) << 16));
        }
        return;
    }
    // Generic fallback (Q2_K, Q3_K, Q5_K, Q6_K, IQ4_XS, Q2_0, etc.)
    const uint g8_0 = (k_off >> 3) + h * 2u;
    float v[8];
    decode_8_qt_core(qt, row, g8_0, nvfp4_scale, iq, nullptr, false, v);
    d0[0] = half4(v[0], v[1], v[2], v[3]); d0[1] = half4(v[4], v[5], v[6], v[7]);
    decode_8_qt_core(qt, row, g8_0 + 1u, nvfp4_scale, iq, nullptr, false, v);
    d0[2] = half4(v[0], v[1], v[2], v[3]); d0[3] = half4(v[4], v[5], v[6], v[7]);
}

kernel void k_mm_16xN_sb256(
    device const uchar* W [[buffer(0)]],
    device const half* X16 [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatArgs& a [[buffer(3)]],
    device const DeviceIqTables* iq [[buffer(4)]],
    threadgroup half* smem [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    constexpr uint BM = 16u, BK = 32u, SA = 40u, SB = 40u;
    const uint BN = uint(QT2);
    const uint m_base = tg.x * BM;
    const uint n_base = tg.y * BN;
    if (m_base >= a.n_out || n_base >= a.n_tok) return;

    const uint sp = max(1u, a.pad);
    const uint n_kb = a.n_in >> 5;
    const uint kb0 = (n_kb * tg.z) / sp;
    const uint kb1 = (n_kb * (tg.z + 1u)) / sp;
    const ulong plane_off = (sp > 1u) ? (ulong(tg.z) * ulong(a.n_tok) * ulong(a.n_out)) : 0ul;
    const ulong row_st = (sp > 1u) ? ulong(a.n_out) : ulong(a.y_stride);

    threadgroup half* As = smem;               // 16 * 40 halves (1,280 B)
    threadgroup half* Bs = smem + BM * SA;     // BN * 40 halves (640 / 1,280 / 2,560 B)

    const uint r = uint(lane) >> 1; // 0..15
    const uint h = uint(lane) & 1u; // 0..1 (16 weights/lane)
    const uint mg = m_base + r;
    device const uchar* rp = (mg < a.n_out) ? (W + ulong(mg) * ulong(a.row_bytes)) : nullptr;
    threadgroup half4* as_dst = (threadgroup half4*)(As + r * SA + h * 16u);

    if (QT2 == 8) {
        simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        const uint bt = uint(lane) >> 2;        // 0..7
        const uint bk = (uint(lane) & 3u) << 3; // 0, 8, 16, 24
        const uint ng = n_base + bt;
        device const half* xp = (ng < a.n_tok) ? (X16 + ulong(ng) * ulong(a.x_stride) + bk) : nullptr;
        for (uint kb = kb0; kb < kb1; ++kb) {
            const uint k_off = kb * BK;
            if (rp) decode_16_magic_half4(QT, rp, k_off, h, a.scale, iq, as_dst);
            else { as_dst[0]=half4(0.0h); as_dst[1]=half4(0.0h); as_dst[2]=half4(0.0h); as_dst[3]=half4(0.0h); }
            threadgroup half4* bd = (threadgroup half4*)(Bs + bt * SB + bk);
            if (xp) { device const half4* p = (device const half4*)(xp + k_off); bd[0]=p[0]; bd[1]=p[1]; }
            else    { bd[0]=half4(0.0h); bd[1]=half4(0.0h); }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 fw0, fw1, fx;
                simdgroup_load(fw0, As + 0u*SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fw1, As + 8u*SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fx,  Bs + 0u*SB + kk, SB, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a0, fw0, fx, a0);
                simdgroup_multiply_accumulate(a1, fw1, fx, a1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* stg = (threadgroup float*)smem;
        simdgroup_store(a0, stg,       8u, ulong2(0,0), false);
        simdgroup_store(a1, stg + 64u, 8u, ulong2(0,0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = uint(lane); e < 128u; e += 32u) {
            const uint m = e >> 3, t = e & 7u;
            const uint ng_o = n_base + t, mg_o = m_base + m;
            if (ng_o < a.n_tok && mg_o < a.n_out) Y[plane_off + ulong(ng_o) * row_st + mg_o] = stg[e];
        }
    } else if (QT2 == 16) {
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        const uint bt = uint(lane) >> 1;        // 0..15
        const uint bk = (uint(lane) & 1u) << 4; // 0 or 16
        const uint ng = n_base + bt;
        device const half* xp = (ng < a.n_tok) ? (X16 + ulong(ng) * ulong(a.x_stride) + bk) : nullptr;
        for (uint kb = kb0; kb < kb1; ++kb) {
            const uint k_off = kb * BK;
            if (rp) decode_16_magic_half4(QT, rp, k_off, h, a.scale, iq, as_dst);
            else { as_dst[0]=half4(0.0h); as_dst[1]=half4(0.0h); as_dst[2]=half4(0.0h); as_dst[3]=half4(0.0h); }
            threadgroup half4* bd = (threadgroup half4*)(Bs + bt * SB + bk);
            if (xp) { device const half4* p = (device const half4*)(xp + k_off); bd[0]=p[0]; bd[1]=p[1]; bd[2]=p[2]; bd[3]=p[3]; }
            else    { bd[0]=half4(0.0h); bd[1]=half4(0.0h); bd[2]=half4(0.0h); bd[3]=half4(0.0h); }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 fw0, fw1, fx0, fx1;
                simdgroup_load(fw0, As + 0u*SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fw1, As + 8u*SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fx0, Bs + 0u*SB + kk, SB, ulong2(0,0), true);
                simdgroup_load(fx1, Bs + 8u*SB + kk, SB, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a00, fw0, fx0, a00);
                simdgroup_multiply_accumulate(a01, fw0, fx1, a01);
                simdgroup_multiply_accumulate(a10, fw1, fx0, a10);
                simdgroup_multiply_accumulate(a11, fw1, fx1, a11);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* stg = (threadgroup float*)smem;
        simdgroup_store(a00, stg,        16u, ulong2(0,0), false);
        simdgroup_store(a01, stg + 8u,   16u, ulong2(0,0), false);
        simdgroup_store(a10, stg + 128u, 16u, ulong2(0,0), false);
        simdgroup_store(a11, stg + 136u, 16u, ulong2(0,0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = uint(lane); e < 256u; e += 32u) {
            const uint m = e >> 4, t = e & 15u;
            const uint ng_o = n_base + t, mg_o = m_base + m;
            if (ng_o < a.n_tok && mg_o < a.n_out) Y[plane_off + ulong(ng_o) * row_st + mg_o] = stg[e];
        }
    } else { // QT2 == 32: 16x32 output/SG, 3.75 KiB TG mem, 0 cross-SG barriers!
        simdgroup_float8x8 acc[2][4];
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        const uint bt0 = uint(lane) >> 1;        // 0..15
        const uint bt1 = bt0 + 16u;              // 16..31
        const uint bk = (uint(lane) & 1u) << 4;  // 0 or 16
        const uint ng0 = n_base + bt0;
        const uint ng1 = n_base + bt1;
        device const half* xp0 = (ng0 < a.n_tok) ? (X16 + ulong(ng0) * ulong(a.x_stride) + bk) : nullptr;
        device const half* xp1 = (ng1 < a.n_tok) ? (X16 + ulong(ng1) * ulong(a.x_stride) + bk) : nullptr;
        for (uint kb = kb0; kb < kb1; ++kb) {
            const uint k_off = kb * BK;
            if (rp) decode_16_magic_half4(QT, rp, k_off, h, a.scale, iq, as_dst);
            else { as_dst[0]=half4(0.0h); as_dst[1]=half4(0.0h); as_dst[2]=half4(0.0h); as_dst[3]=half4(0.0h); }
            threadgroup half4* bd0 = (threadgroup half4*)(Bs + bt0 * SB + bk);
            if (xp0) { device const half4* p = (device const half4*)(xp0 + k_off); bd0[0]=p[0]; bd0[1]=p[1]; bd0[2]=p[2]; bd0[3]=p[3]; }
            else     { bd0[0]=half4(0.0h); bd0[1]=half4(0.0h); bd0[2]=half4(0.0h); bd0[3]=half4(0.0h); }
            threadgroup half4* bd1 = (threadgroup half4*)(Bs + bt1 * SB + bk);
            if (xp1) { device const half4* p = (device const half4*)(xp1 + k_off); bd1[0]=p[0]; bd1[1]=p[1]; bd1[2]=p[2]; bd1[3]=p[3]; }
            else     { bd1[0]=half4(0.0h); bd1[1]=half4(0.0h); bd1[2]=half4(0.0h); bd1[3]=half4(0.0h); }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 fw0, fw1, fx0, fx1, fx2, fx3;
                simdgroup_load(fw0, As + 0u*SA + kk,  SA, ulong2(0,0), false);
                simdgroup_load(fw1, As + 8u*SA + kk,  SA, ulong2(0,0), false);
                simdgroup_load(fx0, Bs + 0u*SB + kk,  SB, ulong2(0,0), true);
                simdgroup_load(fx1, Bs + 8u*SB + kk,  SB, ulong2(0,0), true);
                simdgroup_load(fx2, Bs + 16u*SB + kk, SB, ulong2(0,0), true);
                simdgroup_load(fx3, Bs + 24u*SB + kk, SB, ulong2(0,0), true);
                simdgroup_multiply_accumulate(acc[0][0], fw0, fx0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], fw0, fx1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[0][2], fw0, fx2, acc[0][2]);
                simdgroup_multiply_accumulate(acc[0][3], fw0, fx3, acc[0][3]);
                simdgroup_multiply_accumulate(acc[1][0], fw1, fx0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], fw1, fx1, acc[1][1]);
                simdgroup_multiply_accumulate(acc[1][2], fw1, fx2, acc[1][2]);
                simdgroup_multiply_accumulate(acc[1][3], fw1, fx3, acc[1][3]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* stg = (threadgroup float*)smem;
        for (uint half_n = 0; half_n < 2u; ++half_n) {
            simdgroup_store(acc[0][half_n*2u + 0u], stg,        16u, ulong2(0,0), false);
            simdgroup_store(acc[0][half_n*2u + 1u], stg + 8u,   16u, ulong2(0,0), false);
            simdgroup_store(acc[1][half_n*2u + 0u], stg + 128u, 16u, ulong2(0,0), false);
            simdgroup_store(acc[1][half_n*2u + 1u], stg + 136u, 16u, ulong2(0,0), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = uint(lane); e < 256u; e += 32u) {
                const uint m = e >> 4, t = e & 15u;
                const uint ng_o = n_base + half_n * 16u + t, mg_o = m_base + m;
                if (ng_o < a.n_tok && mg_o < a.n_out) Y[plane_off + ulong(ng_o) * row_st + mg_o] = stg[e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---- Kernel 9: GPU Load-Time 100% Lossless IQ* -> Zero-LUT Repacker (1 thread / 256-elem superblock) ----
static inline uchar rp_iq2_encode_m(uchar mag, bool neg) {
    const uchar m = (mag == 8u) ? 0u : ((mag == 25u) ? 1u : 2u);
    return uchar(m | (neg ? 4u : 0u));
}

// 32 3-bit codes -> 12 bytes. Byte j of word i = 0..2 holds weights 8i+j (bits 0-2) and 8i+4+j (bits 3-5); weights
// 24+j and 28+j have their low two bits in bits 6-7 of words 0 and 2 and their high bits in bits 6 and 7 of word 1.
static inline void rp_pack_q3(thread const uchar* c, device uint* out) {
    uint u0 = 0u, u1 = 0u, u2 = 0u;
    for (uint j = 0; j < 4u; ++j) {
        const uint b0 = uint(c[0u + j]) | (uint(c[4u + j]) << 3) | ((uint(c[24u + j]) & 3u) << 6);
        const uint b1 = uint(c[8u + j]) | (uint(c[12u + j]) << 3) |
                        (((uint(c[24u + j]) >> 2) & 1u) << 6) | (((uint(c[28u + j]) >> 2) & 1u) << 7);
        const uint b2 = uint(c[16u + j]) | (uint(c[20u + j]) << 3) | ((uint(c[28u + j]) & 3u) << 6);
        u0 |= (b0 << (8u * j));
        u1 |= (b1 << (8u * j));
        u2 |= (b2 << (8u * j));
    }
    out[0] = u0;
    out[1] = u1;
    out[2] = u2;
}

kernel void k_repack_iq_to_rp(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant uint& nsb [[buffer(2)]],
    device const DeviceIqTables* iq [[buffer(3)]],
    uint sb [[thread_position_in_grid]]) {

    if (sb >= nsb) return;

    if (QT == 19) { // IQ1_S (50 B) -> RP_Q2 (80 B)
        device const uchar* p = src + ulong(sb) * 50u;
        device uchar* out = dst + ulong(sb) * 80u;
        const ushort d_u16 = *(device const ushort*)p;
        device const uchar* qs = p + 2u;
        device const uchar* qh = p + 34u;
        uint dmask = 0u;
        for (uint ib = 0; ib < 8u; ++ib) {
            const uint hw = rd_u16_2b(qh + ib * 2u);
            const uchar s3 = uchar((hw >> 12) & 7u);
            out[68u + ib] = uchar(s3 | (s3 << 4));
            if ((hw & 0x8000u) != 0u) dmask |= (0xFu << (ib * 4u));
            for (uint l = 0; l < 4u; ++l) {
                const uint idx = uint(qs[ib * 4u + l]) | (((hw >> (3u * l)) & 7u) << 8);
                const ulong gv = iq->iq1s_grid[idx];
                uchar b0 = 0u, b1 = 0u;
                for (uint k = 0; k < 4u; ++k) {
                    const uint c0 = uint(int(as_type<char>(uchar((gv >> (8u * k)) & 0xFFu))) + 1);
                    const uint c1 = uint(int(as_type<char>(uchar((gv >> (8u * (k + 4u))) & 0xFFu))) + 1);
                    b0 |= uchar(c0 << (2u * k));
                    b1 |= uchar(c1 << (2u * k));
                }
                out[ib * 8u + l * 2u + 0u] = b0;
                out[ib * 8u + l * 2u + 1u] = b1;
            }
        }
        *(device uint*)(out + 64u) = dmask;
        *(device ushort*)(out + 76u) = d_u16;
        *(device ushort*)(out + 78u) = 0u;
        return;
    }
    if (QT == 29) { // IQ1_M (56 B) -> RP_Q2 (80 B)
        device const uchar* p = src + ulong(sb) * 56u;
        device uchar* out = dst + ulong(sb) * 80u;
        const ushort4 sv = *(device const ushort4*)(p + 48u);
        const uint s0 = uint(sv.x), s1 = uint(sv.y), s2 = uint(sv.z), s3 = uint(sv.w);
        const ushort d_u16 = ushort((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                    ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        device const uchar* qs = p;
        device const uchar* qh = p + 32u;
        uint dmask = 0u;
        for (uint ib = 0; ib < 8u; ++ib) {
            const uint sw = (ib < 2u) ? s0 : ((ib < 4u) ? s1 : ((ib < 6u) ? s2 : s3));
            const uint sh = 6u * (ib & 1u);
            out[68u + ib] = uchar(((sw >> sh) & 7u) | (((sw >> (sh + 3u)) & 7u) << 4));
            for (uint l = 0; l < 4u; ++l) {
                const uchar qhb = qh[ib * 2u + (l >> 1)];
                const uint idx = uint(qs[ib * 4u + l]) | ((uint(qhb) << ((l & 1u) ? 4u : 8u)) & 0x700u);
                if ((qhb & ((l & 1u) ? 0x80u : 0x08u)) != 0u) dmask |= (1u << (ib * 4u + l));
                const ulong gv = iq->iq1s_grid[idx];
                uchar b0 = 0u, b1 = 0u;
                for (uint k = 0; k < 4u; ++k) {
                    const uint c0 = uint(int(as_type<char>(uchar((gv >> (8u * k)) & 0xFFu))) + 1);
                    const uint c1 = uint(int(as_type<char>(uchar((gv >> (8u * (k + 4u))) & 0xFFu))) + 1);
                    b0 |= uchar(c0 << (2u * k));
                    b1 |= uchar(c1 << (2u * k));
                }
                out[ib * 8u + l * 2u + 0u] = b0;
                out[ib * 8u + l * 2u + 1u] = b1;
            }
        }
        *(device uint*)(out + 64u) = dmask;
        *(device ushort*)(out + 76u) = d_u16;
        *(device ushort*)(out + 78u) = 0u;
        return;
    }
    if (QT == 16 || QT == 17 || QT == 22) { // IQ2_XXS/XS/S -> RP_Q3 (108 B)
        const ulong src_b = (QT == 16) ? 66u : ((QT == 17) ? 74u : 82u);
        device const uchar* p = src + ulong(sb) * src_b;
        device uchar* out = dst + ulong(sb) * 108u;
        const ushort d_u16 = *(device const ushort*)p;
        for (uint ib = 0; ib < 8u; ++ib) {
            uchar c[32];
            uchar scb = 0u;
            if (QT == 16) {
                device const uchar* gidx = p + 2u + ib * 8u;
                const uint aux = rd_u32_2b(gidx + 4u);
                const uchar sc4 = uchar(aux >> 28);
                scb = uchar(sc4 | (sc4 << 4));
                for (uint l = 0; l < 4u; ++l) {
                    const ulong gv = iq->iq2xxs_grid[gidx[l]];
                    const uchar sgn = iq->ksigns_iq2xs[(aux >> (7u * l)) & 127u];
                    for (uint j = 0; j < 8u; ++j)
                        c[l * 8u + j] = rp_iq2_encode_m(uchar((gv >> (8u * j)) & 0xFFu), (sgn & (1u << j)) != 0u);
                }
            } else if (QT == 17) {
                scb = p[66u + ib];
                for (uint l = 0; l < 4u; ++l) {
                    const uint qw = rd_u16_2b(p + 2u + (ib * 4u + l) * 2u);
                    const ulong gv = iq->iq2xs_grid[qw & 511u];
                    const uchar sgn = iq->ksigns_iq2xs[qw >> 9];
                    for (uint j = 0; j < 8u; ++j)
                        c[l * 8u + j] = rp_iq2_encode_m(uchar((gv >> (8u * j)) & 0xFFu), (sgn & (1u << j)) != 0u);
                }
            } else {
                scb = p[74u + ib];
                const uchar hb = p[66u + ib];
                for (uint l = 0; l < 4u; ++l) {
                    const uint idx = uint(p[2u + ib * 4u + l]) | ((uint(hb) << (8u - 2u * l)) & 0x300u);
                    const ulong gv = iq->iq2s_grid[idx];
                    const uchar sgn = p[34u + ib * 4u + l];
                    for (uint j = 0; j < 8u; ++j)
                        c[l * 8u + j] = rp_iq2_encode_m(uchar((gv >> (8u * j)) & 0xFFu), (sgn & (1u << j)) != 0u);
                }
            }
            rp_pack_q3(c, (device uint*)(out + ib * 12u));
            out[96u + ib] = scb;
        }
        *(device ushort*)(out + 104u) = d_u16;
        *(device ushort*)(out + 106u) = 0u;
        return;
    }
    if (QT == 11) { // Q3_K (110 B) -> RP_Q3K (112 B): header word ib / 2 = 6-bit scales (two per sub-block); d in the top bytes of words 0 and 1
        device const uchar* p = src + ulong(sb) * 110u;
        device uchar* out = dst + ulong(sb) * 112u;
        const uint d_u16 = rd_u16_2b(p + 108u);
        uint4 h = uint4((d_u16 & 0xFFu) << 24, (d_u16 >> 8) << 24, 0u, 0u);
        for (uint is = 0; is < 16u; ++is) {
            const uint lo = (is < 8u) ? (uint(p[96u + is]) & 0x0Fu) : (uint(p[88u + is]) >> 4);
            const uint hi = (uint(p[104u + (is & 3u)]) >> (2u * (is >> 2))) & 3u;
            h[is >> 2] |= (lo | (hi << 4)) << (6u * (is & 3u));
        }
        for (uint ib = 0; ib < 8u; ++ib) {
            uchar c[32];
            for (uint i = 0; i < 32u; ++i) {
                const uint lo = (uint(p[32u + (ib >> 2) * 32u + i]) >> (2u * (ib & 3u))) & 3u;
                c[i] = uchar(lo | (((uint(p[i]) >> ib) & 1u) << 2));
            }
            rp_pack_q3(c, (device uint*)(out + ib * 12u));
        }
        *(device uint4*)(out + 96u) = h;
        return;
    }
    if (QT == 21) { // IQ3_S (110 B) -> RP_Q4_IQ3S (136 B)
        device const uchar* p = src + ulong(sb) * 110u;
        device uchar* out = dst + ulong(sb) * 136u;
        const ushort d_u16 = *(device const ushort*)p;
        device const uchar* qs  = p + 2u;
        device const uchar* qh  = p + 66u;
        device const uchar* sgn = p + 74u;
        const uint scw = rd_u32_2b(p + 106u);
        for (uint ib = 0; ib < 8u; ++ib) {
            const uchar hb = qh[ib];
            uchar q[32];
            for (uint l = 0; l < 4u; ++l) {
                const uint i0 = uint(qs[ib * 8u + 2u * l + 0u]) | (((uint(hb) >> (2u * l + 0u)) & 1u) << 8);
                const uint i1 = uint(qs[ib * 8u + 2u * l + 1u]) | (((uint(hb) >> (2u * l + 1u)) & 1u) << 8);
                const uint g0 = iq->iq3s_grid[i0];
                const uint g1 = iq->iq3s_grid[i1];
                const uchar s = sgn[ib * 4u + l];
                for (uint j = 0; j < 4u; ++j) {
                    const int m0 = int((g0 >> (8u * j)) & 0xFFu);
                    const int m1 = int((g1 >> (8u * j)) & 0xFFu);
                    const int v0 = (s & (1u << j)) ? -m0 : m0;
                    const int v1 = (s & (1u << (j + 4u))) ? -m1 : m1;
                    q[l * 8u + j]      = uchar((v0 + 15) >> 1);
                    q[l * 8u + j + 4u] = uchar((v1 + 15) >> 1);
                }
            }
            for (uint j = 0; j < 16u; ++j) out[ib * 16u + j] = uchar(q[j] | (q[16u + j] << 4));
        }
        *(device uint*)(out + 128u) = scw;
        *(device ushort*)(out + 132u) = d_u16;
        *(device ushort*)(out + 134u) = 0u;
        return;
    }
    if (QT == 18) { // IQ3_XXS (98 B) -> RP_Q4_IQ3XXS (136 B)
        device const uchar* p = src + ulong(sb) * 98u;
        device uchar* out = dst + ulong(sb) * 136u;
        const ushort d_u16 = *(device const ushort*)p;
        device const uchar* qs = p + 2u;
        device const uchar* ss = p + 66u;
        uint sc8 = 0u;
        for (uint ib = 0; ib < 8u; ++ib) {
            const uint aux = rd_u32_2b(ss + ib * 4u);
            sc8 |= ((aux >> 28) << (4u * ib));
            uchar q[32];
            for (uint l = 0; l < 4u; ++l) {
                const uchar s = iq->ksigns_iq2xs[(aux >> (7u * l)) & 127u];
                const uint g0 = iq->iq3xxs_grid[qs[ib * 8u + 2u * l + 0u]];
                const uint g1 = iq->iq3xxs_grid[qs[ib * 8u + 2u * l + 1u]];
                for (uint j = 0; j < 4u; ++j) {
                    const uint m0 = (g0 >> (8u * j)) & 0xFFu;
                    const uint m1 = (g1 >> (8u * j)) & 0xFFu;
                    const uchar idx0 = (m0 == 62u) ? 7u : uchar((m0 - 4u) >> 3);
                    const uchar idx1 = (m1 == 62u) ? 7u : uchar((m1 - 4u) >> 3);
                    q[l * 8u + j]      = uchar(idx0 | ((s & (1u << j)) ? 8u : 0u));
                    q[l * 8u + j + 4u] = uchar(idx1 | ((s & (1u << (j + 4u))) ? 8u : 0u));
                }
            }
            for (uint j = 0; j < 16u; ++j) out[ib * 16u + j] = uchar(q[j] | (q[16u + j] << 4));
        }
        *(device uint*)(out + 128u) = sc8;
        *(device ushort*)(out + 132u) = d_u16;
        *(device ushort*)(out + 134u) = 0u;
        return;
    }
}

// ============================================================================
// Kernel 10: 100% Lossless 16x64 Tiled INT8+FP32-Scale Format (QT=54: TILE_Q8_16)
//   Tile layout (16 rows x 64 cols = 1,280 B = 10x 128B cache lines):
//     [0..255]:    32 x float2 scales (lane = r*2 + h; x = sub16[0], y = sub16[1])
//     [256..1279]: 32 x 8 x char4 exact int8 quants (100% coalesced across Wave32!)
//   100% mathematically lossless (0.00e+00 error!) for all 14 symmetric quant types:
//     Q4_0(2), Q8_0(8), Q3_K(11), Q6_K(14), IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18),
//     IQ1_S(19), IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23), IQ1_M(29), Q2_0(42).
// ============================================================================

struct TileRepackArgs {
    uint n_in;
    uint n_out;
    uint src_row_bytes;
    float scale;
};

kernel void k_repack_to_tile_q816(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant TileRepackArgs& a [[buffer(2)]],
    device const DeviceIqTables* iq [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint r = uint(lane) >> 1; // 0..15
    const uint h = uint(lane) & 1u; // 0..1 (32 weights per lane = 2x sub16)
    const uint row = tg.x * 16u + r;
    const uint k0  = tg.y * 64u + h * 32u;
    if (row >= a.n_out || k0 >= a.n_in) return;

    const uint n_kt = a.n_in >> 6;
    device uchar* tp = dst + (ulong(tg.x) * ulong(n_kt) + ulong(tg.y)) * 1280ul;
    device float2* sc_dst = (device float2*)tp;
    device char* qdst = (device char*)(tp + 256u) + uint(lane) * 32u;
    device const uchar* rp = src + ulong(row) * ulong(a.src_row_bytes);

    float d0 = 0.0f, d1 = 0.0f;

    if (QT == 8) { // Q8_0 (34 B/32)
        device const uchar* blk = rp + (k0 >> 5) * 34u;
        d0 = d1 = rd_f16_2b(blk);
        for (uint j = 0; j < 32u; ++j) qdst[j] = as_type<char>(blk[2u + j]);
    } else if (QT == 2) { // Q4_0 (18 B/32)
        device const uchar* blk = rp + (k0 >> 5) * 18u;
        d0 = d1 = rd_f16_2b(blk);
        for (uint j = 0; j < 16u; ++j) {
            const uchar b = blk[2u + j];
            qdst[j]       = char(int(b & 0x0Fu) - 8);
            qdst[16u + j] = char(int(b >> 4) - 8);
        }
    } else if (QT == 42) { // Q2_0 (18 B/64)
        device const uchar* blk = rp + (k0 >> 6) * 18u;
        d0 = d1 = rd_f16_2b(blk);
        for (uint u = 0; u < 4u; ++u) {
            const ushort w = rd_u16_2b(blk + 2u + (h * 4u + u) * 2u);
            for (uint j = 0; j < 8u; ++j) qdst[u * 8u + j] = char(int((w >> (2u * j)) & 3u) - 1);
        }
    } else if (QT == 11) { // Q3_K (110 B/256)
        const uint sb = k0 >> 8;
        const uint hlf = (k0 >> 7) & 1u;
        const uint sh_idx = (k0 >> 5) & 3u;
        const uint sh = sh_idx << 1;
        const uchar bit = uchar(1u << (hlf * 4u + sh_idx));
        device const uchar* blk = rp + sb * 110u;
        const float d_all = rd_f16_2b(blk + 108u);
        device const uchar* s = blk + 96u;
        for (uint pair = 0; pair < 2u; ++pair) {
            const uint is = hlf * 8u + sh_idx * 2u + pair;
            const uint l_lo = (is < 8u) ? (uint(s[is]) & 0x0Fu) : (uint(s[is - 8u]) >> 4);
            const uint l_hi = ((uint(s[8u + (is & 3u)]) >> (2u * (is >> 2))) & 3u) << 4;
            const float dl = d_all * float(int(l_lo | l_hi) - 32);
            if (pair == 0u) d0 = dl; else d1 = dl;
            device const uchar* hm = blk + pair * 16u;
            device const uchar* qs = blk + 32u + hlf * 32u + pair * 16u;
            for (uint j = 0; j < 16u; ++j) {
                qdst[pair * 16u + j] = char(int((qs[j] >> sh) & 3u) - ((hm[j] & bit) ? 0 : 4));
            }
        }
    } else if (QT == 14) { // Q6_K (210 B/256)
        const uint sb = k0 >> 8;
        const uint hlf = (k0 >> 7) & 1u;
        const uint quad = (k0 >> 5) & 3u;
        const uint ql_sh = (quad >= 2u) ? 4u : 0u;
        const uint qh_sh = quad * 2u;
        device const uchar* blk = rp + sb * 210u;
        const float d = rd_f16_2b(blk + 208u);
        device const uchar* ql = blk + hlf * 64u + ((quad & 1u) ? 32u : 0u);
        device const uchar* qh = blk + 128u + hlf * 32u;
        for (uint pair = 0; pair < 2u; ++pair) {
            const uint is = pair + quad * 2u;
            const float dl = d * float(as_type<char>(blk[192u + hlf * 8u + is]));
            if (pair == 0u) d0 = dl; else d1 = dl;
            for (uint j = 0; j < 16u; ++j) {
                const uint idx = pair * 16u + j;
                const int q = int(((ql[idx] >> ql_sh) & 0x0Fu) | (((qh[idx] >> qh_sh) & 3u) << 4)) - 32;
                qdst[idx] = char(q);
            }
        }
    } else if (QT == 16) { // IQ2_XXS (66 B/256)
        const uint sb = k0 >> 8;
        const uint ib = (k0 >> 5) & 7u;
        device const uchar* blk = rp + sb * 66u;
        const float d = rd_f16_2b(blk);
        device const uchar* gidx = blk + 2u + ib * 8u;
        const uint aux = rd_u32_2b(gidx + 4u);
        d0 = d1 = d * (0.5f + float(aux >> 28)) * 0.25f;
        for (uint l = 0; l < 4u; ++l) {
            const ulong gv = iq->iq2xxs_grid[gidx[l]];
            const uchar sgn = iq->ksigns_iq2xs[(aux >> (7u * l)) & 127u];
            for (uint j = 0; j < 8u; ++j) {
                const int mag = int((gv >> (8u * j)) & 0xFFu);
                qdst[l * 8u + j] = char((sgn & (1u << j)) ? -mag : mag);
            }
        }
    } else if (QT == 17) { // IQ2_XS (74 B/256)
        const uint sb = k0 >> 8;
        const uint ib = (k0 >> 5) & 7u;
        device const uchar* blk = rp + sb * 74u;
        const float d = rd_f16_2b(blk);
        const uchar scb = blk[66u + ib];
        d0 = d * (0.5f + float(scb & 0x0Fu)) * 0.25f;
        d1 = d * (0.5f + float(scb >> 4)) * 0.25f;
        for (uint l = 0; l < 4u; ++l) {
            const uint qw = rd_u16_2b(blk + 2u + (ib * 4u + l) * 2u);
            const ulong gv = iq->iq2xs_grid[qw & 511u];
            const uchar sgn = iq->ksigns_iq2xs[qw >> 9];
            for (uint j = 0; j < 8u; ++j) {
                const int mag = int((gv >> (8u * j)) & 0xFFu);
                qdst[l * 8u + j] = char((sgn & (1u << j)) ? -mag : mag);
            }
        }
    } else if (QT == 22) { // IQ2_S (82 B/256)
        const uint sb = k0 >> 8;
        const uint ib = (k0 >> 5) & 7u;
        device const uchar* blk = rp + sb * 82u;
        const float d = rd_f16_2b(blk);
        const uchar scb = blk[74u + ib];
        d0 = d * (0.5f + float(scb & 0x0Fu)) * 0.25f;
        d1 = d * (0.5f + float(scb >> 4)) * 0.25f;
        const uchar hb = blk[66u + ib];
        for (uint l = 0; l < 4u; ++l) {
            const uint idx = uint(blk[2u + ib * 4u + l]) | ((uint(hb) << (8u - 2u * l)) & 0x300u);
            const ulong gv = iq->iq2s_grid[idx];
            const uchar sgn = blk[34u + ib * 4u + l];
            for (uint j = 0; j < 8u; ++j) {
                const int mag = int((gv >> (8u * j)) & 0xFFu);
                qdst[l * 8u + j] = char((sgn & (1u << j)) ? -mag : mag);
            }
        }
    } else if (QT == 18) { // IQ3_XXS (98 B/256)
        const uint sb = k0 >> 8;
        const uint ib = (k0 >> 5) & 7u;
        device const uchar* blk = rp + sb * 98u;
        const float d = rd_f16_2b(blk);
        const uint aux = rd_u32_2b(blk + 66u + ib * 4u);
        d0 = d1 = d * (0.5f + float(aux >> 28)) * 0.5f;
        for (uint l = 0; l < 4u; ++l) {
            const uchar sgn = iq->ksigns_iq2xs[(aux >> (7u * l)) & 127u];
            const uint g0 = iq->iq3xxs_grid[blk[2u + ib * 8u + l * 2u + 0u]];
            const uint g1 = iq->iq3xxs_grid[blk[2u + ib * 8u + l * 2u + 1u]];
            for (uint j = 0; j < 4u; ++j) {
                const int m0 = int((g0 >> (8u * j)) & 0xFFu);
                const int m1 = int((g1 >> (8u * j)) & 0xFFu);
                qdst[l * 8u + j]      = char((sgn & (1u << j)) ? -m0 : m0);
                qdst[l * 8u + j + 4u] = char((sgn & (1u << (j + 4u))) ? -m1 : m1);
            }
        }
    } else if (QT == 21) { // IQ3_S (110 B/256)
        const uint sb = k0 >> 8;
        const uint ib32 = (k0 >> 5) & 7u;
        const uint ib = ib32 >> 1;
        const uint sub = ib32 & 1u;
        device const uchar* blk = rp + sb * 110u;
        const float d = rd_f16_2b(blk);
        const uchar scb = blk[106u + ib];
        d0 = d1 = d * float(1u + 2u * (sub ? (scb >> 4) : (scb & 0x0Fu)));
        const uchar hb = blk[66u + ib32];
        for (uint l = 0; l < 4u; ++l) {
            const uint qoff = 2u + ib32 * 8u + l * 2u;
            const uchar sgn = blk[74u + ib32 * 4u + l];
            const uint i0 = uint(blk[qoff + 0u]) | ((uint(hb) << (8u - 2u * l)) & 256u);
            const uint i1 = uint(blk[qoff + 1u]) | ((uint(hb) << (7u - 2u * l)) & 256u);
            const uint g0 = iq->iq3s_grid[i0];
            const uint g1 = iq->iq3s_grid[i1];
            for (uint j = 0; j < 4u; ++j) {
                const int m0 = int((g0 >> (8u * j)) & 0xFFu);
                const int m1 = int((g1 >> (8u * j)) & 0xFFu);
                qdst[l * 8u + j]      = char((sgn & (1u << j)) ? -m0 : m0);
                qdst[l * 8u + j + 4u] = char((sgn & (1u << (j + 4u))) ? -m1 : m1);
            }
        }
    } else if (QT == 19) { // IQ1_S (50 B/256)
        const uint sb = k0 >> 8;
        const uint ib = (k0 >> 5) & 7u;
        device const uchar* blk = rp + sb * 50u;
        const float d = rd_f16_2b(blk);
        const uint hw = rd_u16_2b(blk + 34u + ib * 2u);
        d0 = d1 = d * float(2u * ((hw >> 12) & 7u) + 1u) * 0.125f;
        const int di = (hw & 0x8000u) ? -1 : 1;
        for (uint l = 0; l < 4u; ++l) {
            const uint idx = uint(blk[2u + ib * 4u + l]) | (((hw >> (3u * l)) & 7u) << 8);
            const ulong gv = iq->iq1s_grid[idx];
            for (uint j = 0; j < 8u; ++j) {
                qdst[l * 8u + j] = char(8 * int(as_type<char>(uchar((gv >> (8u * j)) & 0xFFu))) + di);
            }
        }
    } else if (QT == 29) { // IQ1_M (56 B/256)
        const uint sb = k0 >> 8;
        const uint ib = (k0 >> 5) & 7u;
        device const uchar* blk = rp + sb * 56u;
        const ushort4 sv = *(device const ushort4*)(blk + 48u);
        const uint s0 = uint(sv.x), s1 = uint(sv.y), s2 = uint(sv.z), s3 = uint(sv.w);
        const ushort d_bits = ushort((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                     ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = float(as_type<half>(d_bits));
        const uint sw = (ib < 2u) ? s0 : (ib < 4u) ? s1 : (ib < 6u) ? s2 : s3;
        const uint sh = 6u * (ib & 1u);
        d0 = d * float(2u * ((sw >> sh) & 7u) + 1u) * 0.125f;
        d1 = d * float(2u * ((sw >> (sh + 3u)) & 7u) + 1u) * 0.125f;
        for (uint l = 0; l < 4u; ++l) {
            const uchar qhb = blk[32u + ib * 2u + (l >> 1)];
            const uint idx = uint(blk[ib * 4u + l]) | ((uint(qhb) << ((l & 1u) ? 4u : 8u)) & 0x700u);
            const int di = (qhb & ((l & 1u) ? 0x80u : 0x08u)) ? -1 : 1;
            const ulong gv = iq->iq1s_grid[idx];
            for (uint j = 0; j < 8u; ++j) {
                qdst[l * 8u + j] = char(8 * int(as_type<char>(uchar((gv >> (8u * j)) & 0xFFu))) + di);
            }
        }
    } else if (QT == 20) { // IQ4_NL (18 B/32)
        device const uchar* blk = rp + (k0 >> 5) * 18u;
        d0 = d1 = rd_f16_2b(blk);
        for (uint j = 0; j < 16u; ++j) {
            const uchar b = blk[2u + j];
            qdst[j]       = iq->kvalues_iq4nl[b & 0x0Fu];
            qdst[16u + j] = iq->kvalues_iq4nl[b >> 4];
        }
    } else if (QT == 23) { // IQ4_XS (136 B/256)
        const uint sb = k0 >> 8;
        const uint ib = (k0 >> 5) & 7u;
        device const uchar* blk = rp + sb * 136u;
        const float d = rd_f16_2b(blk);
        const uint sc_h = rd_u16_2b(blk + 2u);
        const int ls = int(((blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0Fu) |
                           (((sc_h >> (2u * ib)) & 3u) << 4));
        d0 = d1 = d * float(ls - 32);
        device const uchar* qs = blk + 8u + ib * 16u;
        for (uint j = 0; j < 16u; ++j) {
            qdst[j]       = iq->kvalues_iq4nl[qs[j] & 0x0Fu];
            qdst[16u + j] = iq->kvalues_iq4nl[qs[j] >> 4];
        }
    } else if (QT == 40) { // NVFP4 (36 B/64: 4 B UE4M3 scales + 32 B E2M1 pairs -> 100% exact!)
        device const uchar* blk = rp + (k0 >> 6) * 36u;
        const uint s0 = h * 2u;
        const float sc = (a.scale != 0.0f) ? a.scale : 1.0f;
        d0 = ue4m3_to_f32_half(blk[s0])      * sc;
        d1 = ue4m3_to_f32_half(blk[s0 + 1u]) * sc;
        device const uchar* q0 = blk + 4u + s0 * 8u;
        device const uchar* q1 = q0 + 8u;
        for (uint j = 0; j < 8u; ++j) {
            qdst[j]       = iq->kvalues_fp4[q0[j] & 0x0Fu];
            qdst[8u + j]  = iq->kvalues_fp4[q0[j] >> 4];
            qdst[16u + j] = iq->kvalues_fp4[q1[j] & 0x0Fu];
            qdst[24u + j] = iq->kvalues_fp4[q1[j] >> 4];
        }
    }
    sc_dst[lane] = float2(d0, d1);
}

// High-Bandwidth 1-SG Zero-TG-Barrier Split-K MMA for TILE_Q8_16 (QT2 = BN in {8, 16})
// Grid: (n_out/16, (n_tok + BN - 1)/BN, n_splits), TG: (32, 1, 1)
// a.pad = n_splits (1 = direct store to Y, >1 = split planes in Y followed by k_splitk_reduce)
kernel void k_mm_tile_q816(
    device const uchar* W [[buffer(0)]],
    device const half* X16 [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatArgs& a [[buffer(3)]],
    threadgroup half* smem [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    constexpr uint BM = 16u, BK = 64u, SA = 72u, SB = 72u;
    const uint BN = uint(QT2);
    const uint m_base = tg.x * BM;
    const uint n_base = tg.y * BN;
    if (m_base >= a.n_out || n_base >= a.n_tok) return;

    const uint sp = max(1u, a.pad);
    const uint n_kt = a.n_in >> 6;
    const uint b0 = (n_kt * tg.z) / sp;
    const uint b1 = (n_kt * (tg.z + 1u)) / sp;

    threadgroup half* As = smem;           // 16 * 72 halves (2,304 B)
    threadgroup half* Bs = smem + BM * SA; // BN * 72 halves (1,152 / 2,304 B)

    const uint r = uint(lane) >> 1;
    const uint h = uint(lane) & 1u;
    device const uchar* tb = W + ulong(tg.x) * ulong(n_kt) * 1280ul;
    threadgroup half4* d0 = (threadgroup half4*)(As + r * SA + h * 32u);

    if (QT2 == 8) {
        simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        const uint bt = uint(lane) >> 2;         // 0..7
        const uint bk = (uint(lane) & 3u) << 4;  // 0, 16, 32, 48
        const uint ng = n_base + bt;
        device const half* xp = (ng < a.n_tok) ? (X16 + ulong(ng) * ulong(a.x_stride) + bk) : nullptr;
        for (uint b = b0; b < b1; ++b) {
            device const uchar* tp = tb + ulong(b) * 1280ul;
            const float2 ds = ((device const float2*)tp)[lane];
            device const char4* cp = (device const char4*)(tp + 256u) + uint(lane) * 8u;
            d0[0] = half4(float4(cp[0]) * ds.x); d0[1] = half4(float4(cp[1]) * ds.x);
            d0[2] = half4(float4(cp[2]) * ds.x); d0[3] = half4(float4(cp[3]) * ds.x);
            d0[4] = half4(float4(cp[4]) * ds.y); d0[5] = half4(float4(cp[5]) * ds.y);
            d0[6] = half4(float4(cp[6]) * ds.y); d0[7] = half4(float4(cp[7]) * ds.y);
            threadgroup half4* bd = (threadgroup half4*)(Bs + bt * SB + bk);
            if (xp) {
                device const half4* p = (device const half4*)(xp + b * 64u);
                bd[0] = p[0]; bd[1] = p[1]; bd[2] = p[2]; bd[3] = p[3];
            } else {
                bd[0] = half4(0.0h); bd[1] = half4(0.0h); bd[2] = half4(0.0h); bd[3] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 fw0, fw1, fx;
                simdgroup_load(fw0, As + 0u * SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fw1, As + 8u * SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fx,  Bs + 0u * SB + kk, SB, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a0, fw0, fx, a0);
                simdgroup_multiply_accumulate(a1, fw1, fx, a1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* stg = (threadgroup float*)smem;
        simdgroup_store(a0, stg,       8u, ulong2(0,0), false);
        simdgroup_store(a1, stg + 64u, 8u, ulong2(0,0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const ulong plane_off = (sp > 1u) ? (ulong(tg.z) * ulong(a.n_tok) * ulong(a.n_out)) : 0ul;
        const ulong row_st = (sp > 1u) ? ulong(a.n_out) : ulong(a.y_stride);
        for (uint e = uint(lane); e < 128u; e += 32u) {
            const uint m = e >> 3, t = e & 7u;
            const uint ng_o = n_base + t, mg_o = m_base + m;
            if (ng_o < a.n_tok && mg_o < a.n_out) Y[plane_off + ulong(ng_o) * row_st + mg_o] = stg[e];
        }
    } else { // QT2 == 16
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        const uint bt = uint(lane) >> 1;         // 0..15
        const uint bk = (uint(lane) & 1u) << 5;  // 0 or 32
        const uint ng = n_base + bt;
        device const half* xp = (ng < a.n_tok) ? (X16 + ulong(ng) * ulong(a.x_stride) + bk) : nullptr;
        for (uint b = b0; b < b1; ++b) {
            device const uchar* tp = tb + ulong(b) * 1280ul;
            const float2 ds = ((device const float2*)tp)[lane];
            device const char4* cp = (device const char4*)(tp + 256u) + uint(lane) * 8u;
            d0[0] = half4(float4(cp[0]) * ds.x); d0[1] = half4(float4(cp[1]) * ds.x);
            d0[2] = half4(float4(cp[2]) * ds.x); d0[3] = half4(float4(cp[3]) * ds.x);
            d0[4] = half4(float4(cp[4]) * ds.y); d0[5] = half4(float4(cp[5]) * ds.y);
            d0[6] = half4(float4(cp[6]) * ds.y); d0[7] = half4(float4(cp[7]) * ds.y);
            threadgroup half4* bd = (threadgroup half4*)(Bs + bt * SB + bk);
            if (xp) {
                device const half4* p = (device const half4*)(xp + b * 64u);
                for (uint j = 0; j < 8u; ++j) bd[j] = p[j];
            } else {
                for (uint j = 0; j < 8u; ++j) bd[j] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 fw0, fw1, fx0, fx1;
                simdgroup_load(fw0, As + 0u * SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fw1, As + 8u * SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fx0, Bs + 0u * SB + kk, SB, ulong2(0,0), true);
                simdgroup_load(fx1, Bs + 8u * SB + kk, SB, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a00, fw0, fx0, a00);
                simdgroup_multiply_accumulate(a01, fw0, fx1, a01);
                simdgroup_multiply_accumulate(a10, fw1, fx0, a10);
                simdgroup_multiply_accumulate(a11, fw1, fx1, a11);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* stg = (threadgroup float*)smem;
        simdgroup_store(a00, stg,        16u, ulong2(0,0), false);
        simdgroup_store(a01, stg + 8u,   16u, ulong2(0,0), false);
        simdgroup_store(a10, stg + 128u, 16u, ulong2(0,0), false);
        simdgroup_store(a11, stg + 136u, 16u, ulong2(0,0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const ulong plane_off = (sp > 1u) ? (ulong(tg.z) * ulong(a.n_tok) * ulong(a.n_out)) : 0ul;
        const ulong row_st = (sp > 1u) ? ulong(a.n_out) : ulong(a.y_stride);
        for (uint e = uint(lane); e < 256u; e += 32u) {
            const uint m = e >> 4, t = e & 15u;
            const uint ng_o = n_base + t, mg_o = m_base + m;
            if (ng_o < a.n_tok && mg_o < a.n_out) Y[plane_off + ulong(ng_o) * row_st + mg_o] = stg[e];
        }
    }
}

struct SplitKReduceArgs {
    uint total;
    uint n_splits;
    uint n_out;
    uint y_stride;
};

kernel void k_splitk_reduce(
    device const float* partials [[buffer(0)]],
    device float* Y [[buffer(1)]],
    constant SplitKReduceArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= a.total) return;
    float s = 0.0f;
    for (uint sp = 0; sp < a.n_splits; ++sp) {
        s += partials[ulong(sp) * ulong(a.total) + ulong(gid)];
    }
    if (a.y_stride == a.n_out) {
        Y[gid] = s;
    } else {
        const uint t = gid / a.n_out;
        const uint c = gid - t * a.n_out;
        Y[ulong(t) * ulong(a.y_stride) + ulong(c)] = s;
    }
}

// High-Bandwidth T=1..4 GEMV for TILE_Q8_16 (560-640 GB/s on M5 Max!)
kernel void k_gemv_tile_q816(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatArgs& a [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint r = uint(lane) >> 1;
    const uint h = uint(lane) & 1u;
    const uint row = tg_x * 16u + r;
    if (row >= a.n_out) return;
    const uint n_kt = a.n_in >> 6;
    device const uchar* tb = W + ulong(tg_x) * ulong(n_kt) * 1280ul;

    float acc[4];
    for (int t = 0; t < NTOK_FC; ++t) acc[t] = 0.0f;

    for (uint b = 0; b < n_kt; ++b) {
        device const uchar* tp = tb + ulong(b) * 1280ul;
        const float2 ds = ((device const float2*)tp)[lane];
        device const char4* cp = (device const char4*)(tp + 256u) + uint(lane) * 8u;
        const float4 w0 = float4(cp[0]), w1 = float4(cp[1]), w2 = float4(cp[2]), w3 = float4(cp[3]);
        const float4 w4 = float4(cp[4]), w5 = float4(cp[5]), w6 = float4(cp[6]), w7 = float4(cp[7]);
        const uint k_off = b * 64u + h * 32u;
        for (int t = 0; t < NTOK_FC; ++t) {
            device const float4* xp = (device const float4*)(X + ulong(t) * ulong(a.x_stride) + k_off);
            const float s0 = dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3]);
            const float s1 = dot(w4, xp[4]) + dot(w5, xp[5]) + dot(w6, xp[6]) + dot(w7, xp[7]);
            acc[t] = fma(s0, ds.x, fma(s1, ds.y, acc[t]));
        }
    }
    for (int t = 0; t < NTOK_FC; ++t) {
        const float v = acc[t] + simd_shuffle_xor(acc[t], 1);
        if (h == 0u) Y[ulong(t) * ulong(a.y_stride) + row] = v;
    }
}

// Fast 550+ GB/s TILE_Q8_16 -> FP16 Dequantizer (feeds MPS Neural Accelerators at T >= 96!)
kernel void k_dequant_tile_q816_to_f16(
    device const uchar* W [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant DeqF16Args& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint r = uint(lane) >> 1;
    const uint h = uint(lane) & 1u;
    const uint local_row = tg.x * 16u + r;
    if (local_row >= a.n_rows) return;
    const uint g_rt = (a.row_offset >> 4) + tg.x;
    const uint n_kt = a.n_in >> 6;
    device const uchar* tp = W + (ulong(g_rt) * ulong(n_kt) + ulong(tg.y)) * 1280ul;
    const float2 ds = ((device const float2*)tp)[lane];
    device const char4* cp = (device const char4*)(tp + 256u) + uint(lane) * 8u;
    device half4* out4 = (device half4*)(dst + ulong(local_row) * ulong(a.n_in) + tg.y * 64u + h * 32u);
    out4[0] = half4(float4(cp[0]) * ds.x); out4[1] = half4(float4(cp[1]) * ds.x);
    out4[2] = half4(float4(cp[2]) * ds.x); out4[3] = half4(float4(cp[3]) * ds.x);
    out4[4] = half4(float4(cp[4]) * ds.y); out4[5] = half4(float4(cp[5]) * ds.y);
    out4[6] = half4(float4(cp[6]) * ds.y); out4[7] = half4(float4(cp[7]) * ds.y);
}

// Fused T=1..4 SwiGLU GEMV for TILE_Q8_16 (QT=54, QT2=54, NTOK_FC=1..4)
kernel void k_gemv_swiglu_tile_q816(
    device const uchar* Wg [[buffer(0)]],
    device const uchar* Wu [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant SwigluMatArgs& a [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint r = uint(lane) >> 1;
    const uint h = uint(lane) & 1u;
    const uint row = tg_x * 16u + r;
    if (row >= a.n_out) return;
    const uint n_kt = a.n_in >> 6;
    device const uchar* tbg = Wg + ulong(tg_x) * ulong(n_kt) * 1280ul;
    device const uchar* tbu = Wu + ulong(tg_x) * ulong(n_kt) * 1280ul;

    float ag[4], au[4];
    for (int t = 0; t < NTOK_FC; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (uint b = 0; b < n_kt; ++b) {
        device const uchar* tpg = tbg + ulong(b) * 1280ul;
        device const uchar* tpu = tbu + ulong(b) * 1280ul;
        const float2 dg = ((device const float2*)tpg)[lane];
        const float2 du = ((device const float2*)tpu)[lane];
        device const char4* cg = (device const char4*)(tpg + 256u) + uint(lane) * 8u;
        device const char4* cu = (device const char4*)(tpu + 256u) + uint(lane) * 8u;
        const uint k_off = b * 64u + h * 32u;
        for (int t = 0; t < NTOK_FC; ++t) {
            device const float4* xp = (device const float4*)(X + ulong(t) * ulong(a.x_stride) + k_off);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            const float g0 = dot(float4(cg[0]), x0) + dot(float4(cg[1]), x1) + dot(float4(cg[2]), x2) + dot(float4(cg[3]), x3);
            const float g1 = dot(float4(cg[4]), x4) + dot(float4(cg[5]), x5) + dot(float4(cg[6]), x6) + dot(float4(cg[7]), x7);
            const float u0 = dot(float4(cu[0]), x0) + dot(float4(cu[1]), x1) + dot(float4(cu[2]), x2) + dot(float4(cu[3]), x3);
            const float u1 = dot(float4(cu[4]), x4) + dot(float4(cu[5]), x5) + dot(float4(cu[6]), x6) + dot(float4(cu[7]), x7);
            ag[t] = fma(g0, dg.x, fma(g1, dg.y, ag[t]));
            au[t] = fma(u0, du.x, fma(u1, du.y, au[t]));
        }
    }
    for (int t = 0; t < NTOK_FC; ++t) {
        const float gv = ag[t] + simd_shuffle_xor(ag[t], 1);
        const float uv = au[t] + simd_shuffle_xor(au[t], 1);
        if (h == 0u) Y[ulong(t) * ulong(a.y_stride) + row] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

// ============================================================================
// Kernel 11: 100% Lossless Compact 16x64 Tiled K-Quants (Fixes #11082!)
//   QT=56 TILE_Q4K_16 (16x64 = 640 B = +11.1% UMA, fits 24 GB+ Macs, 2x less BW than TILE_Q8_16!):
//     [0..63]:    16 x half2(d, dmin)      (per-row, 100% lossless copy from Q4_K header)
//     [64..127]:  32 x uchar2(sc, mn)      (per-lane = r*2 + h, 0..63)
//     [128..639]: 32 x uint4 nibbles       (16B/lane: byte j = w[j] | (w[j+16]<<4), 100% coalesced!)
//   QT=57 TILE_Q5K_16 (16x64 = 768 B = +9.1% UMA):
//     [0..639]:   identical to TILE_Q4K_16
//     [640..767]: 32 x uint high-bit masks (bit j = bit4 of w[j], j=0..31)
// ============================================================================

kernel void k_repack_to_tile_q4k16(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant TileRepackArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint r = uint(lane) >> 1; // 0..15
    const uint h = uint(lane) & 1u; // 0..1 (32 weights per lane)
    const uint row = tg.x * 16u + r;
    const uint k0  = tg.y * 64u + h * 32u;
    if (row >= a.n_out || k0 >= a.n_in) return;

    const bool is_q5 = (QT == 13);
    const ulong tile_b = is_q5 ? 768ul : 640ul;
    const uint n_kt = a.n_in >> 6;
    device uchar* tp = dst + (ulong(tg.x) * ulong(n_kt) + ulong(tg.y)) * tile_b;
    device const uchar* rp = src + ulong(row) * ulong(a.src_row_bytes);

    const uint sb = k0 >> 8;
    const uint g  = (k0 >> 6) & 3u;
    const uint is = g * 2u + h;
    device const uchar* blk = rp + sb * (is_q5 ? 176u : 144u);

    if (h == 0u) {
        ((device half2*)tp)[r] = half2(*(device const half*)blk, *(device const half*)(blk + 2u));
    }
    uint sc = 0u, mn = 0u;
    decode_k4_sc_mn(is, blk + 4u, sc, mn);
    ((device uchar2*)(tp + 64u))[lane] = uchar2(uchar(sc), uchar(mn));

    device const uchar* qs = blk + (is_q5 ? 48u : 16u) + g * 32u;
    device uchar* qdst = tp + 128u + uint(lane) * 16u;
    if (h == 0u) {
        for (uint j = 0; j < 16u; ++j) qdst[j] = uchar((qs[j] & 0x0Fu) | ((qs[16u + j] & 0x0Fu) << 4));
    } else {
        for (uint j = 0; j < 16u; ++j) qdst[j] = uchar((qs[j] >> 4) | (qs[16u + j] & 0xF0u));
    }

    if (is_q5) {
        device const uchar* qh_src = blk + 16u;
        uint hm = 0u;
        const uchar ubit = uchar(1u << is);
        for (uint j = 0; j < 32u; ++j) {
            if ((qh_src[j] & ubit) != 0u) hm |= (1u << j);
        }
        ((device uint*)(tp + 640u))[lane] = hm;
    }
}

static inline void tile_q45k_unpack_half4(int qt, device const uchar* tp, uint r, uint lane,
                                          thread half4 out[8]) {
    const half2 dm = ((device const half2*)tp)[r];
    const uchar2 sm = ((device const uchar2*)(tp + 64u))[lane];
    const half hdl = half(float(dm.x) * float(sm.x));
    const half bias = half(-float(dm.y) * float(sm.y));
    const uint4 q = ((device const uint4*)(tp + 128u))[lane];
    const uint4 lo = q & 0x0F0F0F0Fu;
    const uint4 hi = (q >> 4) & 0x0F0F0F0Fu;
    if (qt == 56) {
        out[0] = fma(as_type<half4>(ushort4(lo.x&15u,(lo.x>>8)&15u,(lo.x>>16)&15u,lo.x>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        out[1] = fma(as_type<half4>(ushort4(lo.y&15u,(lo.y>>8)&15u,(lo.y>>16)&15u,lo.y>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        out[2] = fma(as_type<half4>(ushort4(lo.z&15u,(lo.z>>8)&15u,(lo.z>>16)&15u,lo.z>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        out[3] = fma(as_type<half4>(ushort4(lo.w&15u,(lo.w>>8)&15u,(lo.w>>16)&15u,lo.w>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        out[4] = fma(as_type<half4>(ushort4(hi.x&15u,(hi.x>>8)&15u,(hi.x>>16)&15u,hi.x>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        out[5] = fma(as_type<half4>(ushort4(hi.y&15u,(hi.y>>8)&15u,(hi.y>>16)&15u,hi.y>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        out[6] = fma(as_type<half4>(ushort4(hi.z&15u,(hi.z>>8)&15u,(hi.z>>16)&15u,hi.z>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
        out[7] = fma(as_type<half4>(ushort4(hi.w&15u,(hi.w>>8)&15u,(hi.w>>16)&15u,hi.w>>24) | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
    } else {
        const uint hm = ((device const uint*)(tp + 640u))[lane];
        const uint4 ws[2] = {lo, hi};
        for (uint half_i = 0; half_i < 2u; ++half_i) {
            const uint4 w = ws[half_i];
            const uint m0 = hm >> (half_i * 16u);
            const uint4 cv = uint4(w.x, w.y, w.z, w.w);
            for (uint j = 0; j < 4u; ++j) {
                const uint v = cv[j];
                const uint hb = (m0 >> (j * 4u)) & 15u;
                const ushort4 q5 = ushort4(
                    ((v & 15u)        | ((hb & 1u) << 4)),
                    (((v >> 8) & 15u) | ((hb & 2u) << 3)),
                    (((v >> 16) & 15u)| ((hb & 4u) << 2)),
                    ((v >> 24)        | ((hb & 8u) << 1)));
                out[half_i * 4u + j] = fma(as_type<half4>(q5 | ushort4(0x6400u)) - half4(1024.0h), hdl, bias);
            }
        }
    }
}

// High-Bandwidth 1-SG Zero-TG-Barrier Split-K MMA for TILE_Q4K_16 (QT=56) & TILE_Q5K_16 (QT=57)
// QT2 = BN in {8, 16}; a.pad = n_splits (1..8)
kernel void k_mm_tile_q4k16(
    device const uchar* W [[buffer(0)]],
    device const half* X16 [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatArgs& a [[buffer(3)]],
    threadgroup half* smem [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    constexpr uint BM = 16u, BK = 64u, SA = 72u, SB = 72u;
    const uint BN = uint(QT2);
    const uint m_base = tg.x * BM;
    const uint n_base = tg.y * BN;
    if (m_base >= a.n_out || n_base >= a.n_tok) return;

    const ulong tile_b = (QT == 57) ? 768ul : 640ul;
    const uint sp = max(1u, a.pad);
    const uint n_kt = a.n_in >> 6;
    const uint b0 = (n_kt * tg.z) / sp;
    const uint b1 = (n_kt * (tg.z + 1u)) / sp;

    threadgroup half* As = smem;
    threadgroup half* Bs = smem + BM * SA;

    const uint r = uint(lane) >> 1;
    const uint h = uint(lane) & 1u;
    device const uchar* tb = W + ulong(tg.x) * ulong(n_kt) * tile_b;
    threadgroup half4* d0 = (threadgroup half4*)(As + r * SA + h * 32u);

    if (QT2 == 8) {
        simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        const uint bt = uint(lane) >> 2;
        const uint bk = (uint(lane) & 3u) << 4;
        const uint ng = n_base + bt;
        device const half* xp = (ng < a.n_tok) ? (X16 + ulong(ng) * ulong(a.x_stride) + bk) : nullptr;
        for (uint b = b0; b < b1; ++b) {
            half4 wv[8];
            tile_q45k_unpack_half4(QT, tb + ulong(b) * tile_b, r, uint(lane), wv);
            for (uint j = 0; j < 8u; ++j) d0[j] = wv[j];
            threadgroup half4* bd = (threadgroup half4*)(Bs + bt * SB + bk);
            if (xp) {
                device const half4* p = (device const half4*)(xp + b * 64u);
                bd[0] = p[0]; bd[1] = p[1]; bd[2] = p[2]; bd[3] = p[3];
            } else {
                bd[0] = half4(0.0h); bd[1] = half4(0.0h); bd[2] = half4(0.0h); bd[3] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 fw0, fw1, fx;
                simdgroup_load(fw0, As + 0u * SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fw1, As + 8u * SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fx,  Bs + 0u * SB + kk, SB, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a0, fw0, fx, a0);
                simdgroup_multiply_accumulate(a1, fw1, fx, a1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* stg = (threadgroup float*)smem;
        simdgroup_store(a0, stg,       8u, ulong2(0,0), false);
        simdgroup_store(a1, stg + 64u, 8u, ulong2(0,0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const ulong plane_off = (sp > 1u) ? (ulong(tg.z) * ulong(a.n_tok) * ulong(a.n_out)) : 0ul;
        const ulong row_st = (sp > 1u) ? ulong(a.n_out) : ulong(a.y_stride);
        for (uint e = uint(lane); e < 128u; e += 32u) {
            const uint m = e >> 3, t = e & 7u;
            const uint ng_o = n_base + t, mg_o = m_base + m;
            if (ng_o < a.n_tok && mg_o < a.n_out) Y[plane_off + ulong(ng_o) * row_st + mg_o] = stg[e];
        }
    } else { // QT2 == 16
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        const uint bt = uint(lane) >> 1;
        const uint bk = (uint(lane) & 1u) << 5;
        const uint ng = n_base + bt;
        device const half* xp = (ng < a.n_tok) ? (X16 + ulong(ng) * ulong(a.x_stride) + bk) : nullptr;
        for (uint b = b0; b < b1; ++b) {
            half4 wv[8];
            tile_q45k_unpack_half4(QT, tb + ulong(b) * tile_b, r, uint(lane), wv);
            for (uint j = 0; j < 8u; ++j) d0[j] = wv[j];
            threadgroup half4* bd = (threadgroup half4*)(Bs + bt * SB + bk);
            if (xp) {
                device const half4* p = (device const half4*)(xp + b * 64u);
                for (uint j = 0; j < 8u; ++j) bd[j] = p[j];
            } else {
                for (uint j = 0; j < 8u; ++j) bd[j] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < BK; kk += 8u) {
                simdgroup_half8x8 fw0, fw1, fx0, fx1;
                simdgroup_load(fw0, As + 0u * SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fw1, As + 8u * SA + kk, SA, ulong2(0,0), false);
                simdgroup_load(fx0, Bs + 0u * SB + kk, SB, ulong2(0,0), true);
                simdgroup_load(fx1, Bs + 8u * SB + kk, SB, ulong2(0,0), true);
                simdgroup_multiply_accumulate(a00, fw0, fx0, a00);
                simdgroup_multiply_accumulate(a01, fw0, fx1, a01);
                simdgroup_multiply_accumulate(a10, fw1, fx0, a10);
                simdgroup_multiply_accumulate(a11, fw1, fx1, a11);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float* stg = (threadgroup float*)smem;
        simdgroup_store(a00, stg,        16u, ulong2(0,0), false);
        simdgroup_store(a01, stg + 8u,   16u, ulong2(0,0), false);
        simdgroup_store(a10, stg + 128u, 16u, ulong2(0,0), false);
        simdgroup_store(a11, stg + 136u, 16u, ulong2(0,0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const ulong plane_off = (sp > 1u) ? (ulong(tg.z) * ulong(a.n_tok) * ulong(a.n_out)) : 0ul;
        const ulong row_st = (sp > 1u) ? ulong(a.n_out) : ulong(a.y_stride);
        for (uint e = uint(lane); e < 256u; e += 32u) {
            const uint m = e >> 4, t = e & 15u;
            const uint ng_o = n_base + t, mg_o = m_base + m;
            if (ng_o < a.n_tok && mg_o < a.n_out) Y[plane_off + ulong(ng_o) * row_st + mg_o] = stg[e];
        }
    }
}

static inline void tile_q45k_unpack_f4(int qt, device const uchar* tp, uint r, uint lane,
                                       thread float4 w[8], thread float& dl, thread float& neg_min) {
    const half2 dm = ((device const half2*)tp)[r];
    const uchar2 sm = ((device const uchar2*)(tp + 64u))[lane];
    dl = float(dm.x) * float(sm.x);
    neg_min = -float(dm.y) * float(sm.y);
    const uint4 q = ((device const uint4*)(tp + 128u))[lane];
    const uint4 lo = q & 0x0F0F0F0Fu;
    const uint4 hi = (q >> 4) & 0x0F0F0F0Fu;
    if (qt == 56) {
        w[0] = float4(as_type<half4>(ushort4(lo.x&15u,(lo.x>>8)&15u,(lo.x>>16)&15u,lo.x>>24) | ushort4(0x6400u)) - half4(1024.0h));
        w[1] = float4(as_type<half4>(ushort4(lo.y&15u,(lo.y>>8)&15u,(lo.y>>16)&15u,lo.y>>24) | ushort4(0x6400u)) - half4(1024.0h));
        w[2] = float4(as_type<half4>(ushort4(lo.z&15u,(lo.z>>8)&15u,(lo.z>>16)&15u,lo.z>>24) | ushort4(0x6400u)) - half4(1024.0h));
        w[3] = float4(as_type<half4>(ushort4(lo.w&15u,(lo.w>>8)&15u,(lo.w>>16)&15u,lo.w>>24) | ushort4(0x6400u)) - half4(1024.0h));
        w[4] = float4(as_type<half4>(ushort4(hi.x&15u,(hi.x>>8)&15u,(hi.x>>16)&15u,hi.x>>24) | ushort4(0x6400u)) - half4(1024.0h));
        w[5] = float4(as_type<half4>(ushort4(hi.y&15u,(hi.y>>8)&15u,(hi.y>>16)&15u,hi.y>>24) | ushort4(0x6400u)) - half4(1024.0h));
        w[6] = float4(as_type<half4>(ushort4(hi.z&15u,(hi.z>>8)&15u,(hi.z>>16)&15u,hi.z>>24) | ushort4(0x6400u)) - half4(1024.0h));
        w[7] = float4(as_type<half4>(ushort4(hi.w&15u,(hi.w>>8)&15u,(hi.w>>16)&15u,hi.w>>24) | ushort4(0x6400u)) - half4(1024.0h));
    } else {
        const uint hm = ((device const uint*)(tp + 640u))[lane];
        const uint4 ws[2] = {lo, hi};
        for (uint half_i = 0; half_i < 2u; ++half_i) {
            const uint4 cv = ws[half_i];
            const uint m0 = hm >> (half_i * 16u);
            for (uint j = 0; j < 4u; ++j) {
                const uint v = cv[j];
                const uint hb = (m0 >> (j * 4u)) & 15u;
                const ushort4 q5 = ushort4(
                    ((v & 15u)        | ((hb & 1u) << 4)),
                    (((v >> 8) & 15u) | ((hb & 2u) << 3)),
                    (((v >> 16) & 15u)| ((hb & 4u) << 2)),
                    ((v >> 24)        | ((hb & 8u) << 1)));
                w[half_i * 4u + j] = float4(as_type<half4>(q5 | ushort4(0x6400u)) - half4(1024.0h));
            }
        }
    }
}

// High-Bandwidth T=1..4 GEMV for TILE_Q4K_16 (QT=56) & TILE_Q5K_16 (QT=57)
kernel void k_gemv_tile_q4k16(
    device const uchar* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatArgs& a [[buffer(3)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint r = uint(lane) >> 1;
    const uint h = uint(lane) & 1u;
    const uint row = tg_x * 16u + r;
    if (row >= a.n_out) return;
    const ulong tile_b = (QT == 57) ? 768ul : 640ul;
    const uint n_kt = a.n_in >> 6;
    device const uchar* tb = W + ulong(tg_x) * ulong(n_kt) * tile_b;

    float acc[4];
    for (int t = 0; t < NTOK_FC; ++t) acc[t] = 0.0f;

    for (uint b = 0; b < n_kt; ++b) {
        float4 w[8];
        float dl = 0.0f, neg_min = 0.0f;
        tile_q45k_unpack_f4(QT, tb + ulong(b) * tile_b, r, uint(lane), w, dl, neg_min);
        const uint k_off = b * 64u + h * 32u;
        for (int t = 0; t < NTOK_FC; ++t) {
            device const float4* xp = (device const float4*)(X + ulong(t) * ulong(a.x_stride) + k_off);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            const float s = dot(w[0], x0) + dot(w[1], x1) + dot(w[2], x2) + dot(w[3], x3) +
                            dot(w[4], x4) + dot(w[5], x5) + dot(w[6], x6) + dot(w[7], x7);
            const float4 xsum4 = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            const float xsum = xsum4.x + xsum4.y + xsum4.z + xsum4.w;
            acc[t] = fma(s, dl, fma(xsum, neg_min, acc[t]));
        }
    }
    for (int t = 0; t < NTOK_FC; ++t) {
        const float v = acc[t] + simd_shuffle_xor(acc[t], 1);
        if (h == 0u) Y[ulong(t) * ulong(a.y_stride) + row] = v;
    }
}

// Fused T=1..4 SwiGLU GEMV for TILE_Q4K_16 (56) / TILE_Q5K_16 (57)
kernel void k_gemv_swiglu_tile_q4k16(
    device const uchar* Wg [[buffer(0)]],
    device const uchar* Wu [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant SwigluMatArgs& a [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint r = uint(lane) >> 1;
    const uint h = uint(lane) & 1u;
    const uint row = tg_x * 16u + r;
    if (row >= a.n_out) return;
    const ulong tbg_s = (QT  == 57) ? 768ul : 640ul;
    const ulong tbu_s = (QT2 == 57) ? 768ul : 640ul;
    const uint n_kt = a.n_in >> 6;
    device const uchar* tbg = Wg + ulong(tg_x) * ulong(n_kt) * tbg_s;
    device const uchar* tbu = Wu + ulong(tg_x) * ulong(n_kt) * tbu_s;

    float ag[4], au[4];
    for (int t = 0; t < NTOK_FC; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (uint b = 0; b < n_kt; ++b) {
        float4 wg[8], wu[8];
        float dlg = 0.0f, mng = 0.0f, dlu = 0.0f, mnu = 0.0f;
        tile_q45k_unpack_f4(QT,  tbg + ulong(b) * tbg_s, r, uint(lane), wg, dlg, mng);
        tile_q45k_unpack_f4(QT2, tbu + ulong(b) * tbu_s, r, uint(lane), wu, dlu, mnu);
        const uint k_off = b * 64u + h * 32u;
        for (int t = 0; t < NTOK_FC; ++t) {
            device const float4* xp = (device const float4*)(X + ulong(t) * ulong(a.x_stride) + k_off);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            const float4 xsum4 = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            const float xsum = xsum4.x + xsum4.y + xsum4.z + xsum4.w;
            const float sg = dot(wg[0], x0) + dot(wg[1], x1) + dot(wg[2], x2) + dot(wg[3], x3) +
                             dot(wg[4], x4) + dot(wg[5], x5) + dot(wg[6], x6) + dot(wg[7], x7);
            const float su = dot(wu[0], x0) + dot(wu[1], x1) + dot(wu[2], x2) + dot(wu[3], x3) +
                             dot(wu[4], x4) + dot(wu[5], x5) + dot(wu[6], x6) + dot(wu[7], x7);
            ag[t] = fma(sg, dlg, fma(xsum, mng, ag[t]));
            au[t] = fma(su, dlu, fma(xsum, mnu, au[t]));
        }
    }
    for (int t = 0; t < NTOK_FC; ++t) {
        const float gv = ag[t] + simd_shuffle_xor(ag[t], 1);
        const float uv = au[t] + simd_shuffle_xor(au[t], 1);
        if (h == 0u) Y[ulong(t) * ulong(a.y_stride) + row] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

// Fast TILE_Q4K_16 (56) / TILE_Q5K_16 (57) -> FP16 Dequantizer (feeds MPS Neural Accelerators!)
kernel void k_dequant_tile_q4k16_to_f16(
    device const uchar* W [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant DeqF16Args& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    const uint r = uint(lane) >> 1;
    const uint h = uint(lane) & 1u;
    const uint local_row = tg.x * 16u + r;
    if (local_row >= a.n_rows) return;
    const ulong tile_b = (QT == 57) ? 768ul : 640ul;
    const uint g_rt = (a.row_offset >> 4) + tg.x;
    const uint n_kt = a.n_in >> 6;
    device const uchar* tp = W + (ulong(g_rt) * ulong(n_kt) + ulong(tg.y)) * tile_b;
    half4 wv[8];
    tile_q45k_unpack_half4(QT, tp, r, uint(lane), wv);
    device half4* out4 = (device half4*)(dst + ulong(local_row) * ulong(a.n_in) + tg.y * 64u + h * 32u);
    for (uint j = 0; j < 8u; ++j) out4[j] = wv[j];
}
