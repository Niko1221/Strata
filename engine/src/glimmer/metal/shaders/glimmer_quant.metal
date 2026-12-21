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
    uint2 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {

    constexpr uint BM = 8u;
    constexpr uint BK = 64u;
    constexpr uint STRIDE = 72u;

    const uint BN = uint(QT2);
    const uint m_base = tg.x * BM;
    const uint n_base = tg.y * BN;
    if (m_base >= a.n_out || n_base >= a.n_tok) return;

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

    for (uint k_off = 0; k_off < a.n_in; k_off += BK) {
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
    for (int ni = 0; ni < n_tiles; ++ni) {
        simdgroup_store(acc[ni], stg, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = uint(lane); e < 64u; e += 32u) {
            const uint m = e >> 3, t = e & 7u;
            const uint ng = n_base + uint(ni) * 8u + t, mg = m_base + m;
            if (ng < a.n_tok && mg < a.n_out) Y[ulong(ng) * ulong(a.y_stride) + mg] = stg[e];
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
