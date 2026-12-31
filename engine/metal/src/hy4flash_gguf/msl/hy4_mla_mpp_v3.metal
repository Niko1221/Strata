// engine/metal/src/hy4flash_gguf/msl/hy4_mla_mpp_v3.metal
// Cleanroom Apple Silicon Metal v3 Split-K Trunk Decode/Verify Flash-MLA (T = 1..8) for Hy4.1-Flash:
//   1. Metal 4 MPP Path (Apple M5+ ONLY, strictly guarded by HY4_V2_ENABLE_MPP & __METAL_VERSION__ >= 400
//      and runtime coop_k4() probe; stripped cleanly on M1-M4 / STRATA_METAL_EMULATE_PRE26=1):
//      - `hy4_v3_mla_mpp_part`: 16-head batched Split-K matmul2d Flash-MLA (22.4 KiB TG, 128 threads,
//        100% bitwise M-invariant across T=1..8; handles causal, SWA linear/ring, and per-token sparse sel!).
//      - `hy4_v3_mla_mpp_tshared_part`: 32-row (H_pack x T_pack) T-shared Split-K matmul2d Flash-MLA
//        (28.9 KiB TG, 256 threads) for SWA & causal decode/verify (T=2..8), reading every KV row ONCE across
//        all T verify tokens + multiple heads simultaneously (up to 24x fewer KV reads vs v1!).
//   2. Pure Metal 3 simdgroup_half8x8 Fallback Path (UNCONDITIONAL — M1/M2/M3/M4 & M5, ZERO MPP dependency!):
//      - `hy4_v3_mla_simd_part`: 8-head batched Split-K simdgroup_half8x8 Flash-MLA (9.7 KiB TG -> 3 TGs/core,
//        128 threads, 100% bitwise M-invariant across T=1..8; handles causal, SWA linear/ring, and sparse sel).
//      - `hy4_v3_mla_simd_tshared_part`: 1-head x T-token (T=1..8) T-shared Split-K simdgroup_half8x8 Flash-MLA
//        (9.7 KiB TG -> 3 TGs/core) reading every SWA/causal KV row ONCE across all T verify tokens!
//   3. Shared Split-K Final Reduction (`hy4_v3_mla_split_reduce`):
//      - Consumes the uniform `ws[t][h][sp][514] = {m, l, acc[512]}` workspace produced by all 4 part kernels,
//        combining deferred-sink online softmax splits in exact ascending split order into FP32 `o[t][h][512]`.
//
// Assumes `hy4_flash_common.metal` precedes this file in the compiled Metal library.

#include <metal_simdgroup_matrix>

#define HY4_V3_MLA_ROW 576
#define HY4_V3_MLA_KV  512
#define HY4_V3_MLA_WS  514   // { m, l, acc[512] }

struct Hy4V3MlaArgs {
    uint n_head;       // 64 (SWA) or 32 (DSA)
    uint d_qk;         // 576 = kv_lora_rank (512) + rope_dim (64)
    uint d_v;          // 512 = kv_lora_rank
    uint kv_stride;    // halves between cache rows (576)
    uint q_stride;     // floats between tokens of q (n_head * d_qk)
    uint o_stride;     // floats between tokens of o (n_head * d_v)
    uint sel_stride;   // ints between tokens of sel (e.g. 2051)
    uint mode;         // 0 = causal [0..pos[t]], 1 = SWA [max(0, pos[t]-window+1)..pos[t]], 2 = sparse sel[t]
    uint window;       // sliding window size (512) when mode == 1
    uint kv_ring;      // 0 = linear (s - kv_base), >0 = ring (s % kv_ring)
    int  kv_base;      // subtracted from logical position when kv_ring == 0
    uint n_tok;        // T in 1..8
    uint n_split;      // S in 1..16
    float kq_scale;    // 1 / sqrt(qk_head_dim)
};

static inline ulong hy4_v3_mla_kv_phys(int s, constant Hy4V3MlaArgs& a) {
    return a.kv_ring != 0u ? ulong(uint(s) % a.kv_ring) : ulong(s - a.kv_base);
}

static inline half4 hy4_v3_mla_f4_to_h4(float4 v) {
    return half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
}

// ====================================================================================================================
// 1. METAL 4 MPP SPLIT-K FLASH-MLA (Apple M5+ ONLY — strictly guarded by HY4_V2_ENABLE_MPP & Metal 4.0+)
//    Stripped cleanly by resident_uma_v2.cpp::strip_mpp_blocks() on M1-M4 / STRATA_METAL_EMULATE_PRE26=1.
// ====================================================================================================================
#if defined(HY4_V2_ENABLE_MPP) && defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// ---- 1a. Per-Token 16-Head Split-K MPP Flash-MLA (100% Bitwise M-Invariant across T = 1..8) ------------------------
// Grid (ceil(n_head / 16), n_split, n_tok), threads 128 (4 simdgroups). TG memory: 22.4 KiB.
// Reads each 64-row KV tile ONCE across 16 heads simultaneously for both QK and PV, with zero DRAM score scratch
// and exact deferred-sink FP32 online softmax. Handles causal, SWA (linear/ring), and per-token sparse sel.
kernel void hy4_v3_mla_mpp_part(device const float* q [[buffer(0)]], device const half* kv [[buffer(1)]],
                                device const float* sinks [[buffer(2)]], device const int* sel [[buffer(3)]],
                                device const int* n_sel [[buffer(4)]], device const int* pos [[buffer(5)]],
                                device float* ws [[buffer(6)]], constant Hy4V3MlaArgs& a [[buffer(7)]],
                                uint3 tgp [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;

    threadgroup half sBuf[64 * 128];   // 16,384 B: K[64][128], V[64][128], S[16][64] (4 KB), Oout[16][128] (8 KB)
    threadgroup half sQ[16 * 128];     //  4,096 B: staged half Q[16][128] per K-chunk
    threadgroup half sP[16 * 64];      //  2,048 B: softmax weights P[16][64]
    threadgroup float sm[16], sl[16], sc[16];
    threadgroup int sslot[64];

    threadgroup float* sF = reinterpret_cast<threadgroup float*>(sBuf);

    const uint h0 = tgp.x * 16u;
    const uint sp = tgp.y;
    const uint t  = tgp.z;
    if (h0 >= a.n_head || sp >= a.n_split || t >= a.n_tok) return;

    const uint nh = min(16u, a.n_head - h0);
    const int p = pos[t];
    int nk = 0, lo = 0;
    if (a.mode == 0u) {
        nk = max(0, p + 1);
    } else if (a.mode == 1u) {
        lo = (a.window != 0u) ? max(0, p - int(a.window) + 1) : 0;
        nk = max(0, p - lo + 1);
    } else {
        nk = max(0, n_sel[t]);
    }

    const int ntiles = (nk + 63) >> 6;
    const int tps = (ntiles + int(a.n_split) - 1) / int(a.n_split);
    const int j_start = (int(sp) * tps) << 6;
    const int j_end = min(nk, ((int(sp) + 1) * tps) << 6);

    if (j_start >= j_end) {
        for (uint r = 0u; r < nh; ++r) {
            device float* o = ws + (((ulong(t) * a.n_head + (h0 + r)) * a.n_split + sp) * HY4_V3_MLA_WS);
            if (tid == 0u) {
                const float sk = sinks[h0 + r];
                o[0] = (sp == 0u) ? sk : -INFINITY;
                o[1] = (sp == 0u && sk > -INFINITY) ? 1.0f : 0.0f;
            }
            for (uint c = tid; c < HY4_V3_MLA_KV; c += 128u) o[2u + c] = 0.0f;
        }
        return;
    }

    if (tid < 16u) {
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
        sc[tid] = 1.0f;
    }

    device const float* qbase = q + ulong(t) * a.q_stride + ulong(h0) * a.d_qk;
    device half* cbase = (device half*)kv;
    device const int* klist = sel + ulong(t) * a.sel_stride;

    tensor<device half, dextents<int32_t, 2>, tensor_inline> tCache(
        cbase, dextents<int32_t, 2>(int32_t(a.kv_stride), 1 << 24));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ128(sQ, dextents<int32_t, 2>(128, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ64(sQ, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK128(sBuf, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK64(sBuf, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sF, dextents<int32_t, 2>(64, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO128(sF, dextents<int32_t, 2>(128, 16));

    constexpr auto dQK_128 = matmul2d_descriptor(16, 64, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dQK_64  = matmul2d_descriptor(16, 64, 64,  false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dPV_128 = matmul2d_descriptor(16, 128, 64, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK_128, execution_simdgroups<4>> opQK_128;
    matmul2d<dQK_64,  execution_simdgroups<4>> opQK_64;
    matmul2d<dPV_128, execution_simdgroups<4>> opPV;

    auto vdummy = tCache.template slice<128, 64>(0, 0);
    auto acc0 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    auto acc1 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    auto acc2 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    auto acc3 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f; acc1[i] = 0.0f; acc2[i] = 0.0f; acc3[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j0 = j_start; j0 < j_end; j0 += 64) {
        bool contig = false;
        int slot0 = 0;
        if (j0 + 64 <= j_end && a.mode != 2u) {
            const int log0 = (a.mode == 0u) ? j0 : (lo + j0);
            if (a.kv_ring > 0u) {
                slot0 = int(uint(log0) % a.kv_ring);
                contig = (slot0 + 64 <= int(a.kv_ring));
            } else {
                slot0 = log0 - a.kv_base;
                contig = (slot0 >= 0);
            }
        }

        if (!contig) {
            if (tid < 64u) {
                const int j = j0 + int(tid);
                int sl_i = -1;
                if (j < j_end) {
                    const int log_s = (a.mode == 0u) ? j : ((a.mode == 1u) ? (lo + j) : klist[j]);
                    if (log_s >= 0) sl_i = int(hy4_v3_mla_kv_phys(log_s, a));
                }
                sslot[tid] = sl_i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto accS = opQK_128.template get_destination_cooperative_tensor<decltype(tQ128), decltype(tK128), float>();
        for (uint16_t i = 0; i < accS.get_capacity(); ++i)
            if (accS.is_valid_element(i)) accS[i] = 0.0f;

        // 4 steps of BK = 128 (latent dims 0..511)
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = ks * 128;
            // Stage Q[16][128] float -> half (4 float4 loads per thread)
            for (int p4 = 0; p4 < 4; ++p4) {
                const uint idx = uint(p4 * 128) + tid;
                const uint qr = idx >> 5;
                const uint qc = (idx & 31u) << 2;
                const float4 qv = (qr < nh) ? *((device const float4*)(qbase + ulong(qr) * a.d_qk + d0 + int(qc)))
                                            : float4(0.0f);
                *((threadgroup half4*)(sQ + qr * 128u + qc)) = hy4_v3_mla_f4_to_h4(qv);
            }
            if (!contig) {
                for (int p8 = 0; p8 < 8; ++p8) {
                    const uint idx = uint(p8 * 128) + tid;
                    const uint kr = idx >> 4;
                    const uint kc = (idx & 15u) << 3;
                    const int sl_i = sslot[kr];
                    *((threadgroup uint4*)(sBuf + kr * 128u + kc)) =
                        (sl_i >= 0) ? *((device const uint4*)(kv + ulong(sl_i) * a.kv_stride + d0 + int(kc)))
                                    : uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (contig) {
                auto mK = tCache.template slice<128, 64>(d0, slot0);
                opQK_128.run(tQ128, mK, accS);
            } else {
                opQK_128.run(tQ128, tK128, accS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Final step of BK = 64 (RoPE dims 512..575)
        {
            for (int p4 = 0; p4 < 2; ++p4) {
                const uint idx = uint(p4 * 128) + tid;
                const uint qr = idx >> 4;
                const uint qc = (idx & 15u) << 2;
                const float4 qv = (qr < nh) ? *((device const float4*)(qbase + ulong(qr) * a.d_qk + 512 + int(qc)))
                                            : float4(0.0f);
                *((threadgroup half4*)(sQ + qr * 64u + qc)) = hy4_v3_mla_f4_to_h4(qv);
            }
            if (!contig) {
                for (int p8 = 0; p8 < 4; ++p8) {
                    const uint idx = uint(p8 * 128) + tid;
                    const uint kr = idx >> 3;
                    const uint kc = (idx & 7u) << 3;
                    const int sl_i = sslot[kr];
                    *((threadgroup uint4*)(sBuf + kr * 64u + kc)) =
                        (sl_i >= 0) ? *((device const uint4*)(kv + ulong(sl_i) * a.kv_stride + 512 + int(kc)))
                                    : uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (contig) {
                auto mKlast = tCache.template slice<64, 64>(512, slot0);
                opQK_64.run(tQ64, mKlast, accS);
            } else {
                opQK_64.run(tQ64, tK64, accS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        accS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exact FP32 online softmax over sF[16][64] (8 lanes per head row) -> sP[16][64]
        {
            const uint r = tid >> 3;
            const uint lane8 = tid & 7u;
            const uint kbase = lane8 * 8u;
            float vals[8];
            float mx = -INFINITY;
            for (uint e = 0u; e < 8u; ++e) {
                const int kidx = j0 + int(kbase + e);
                const bool valid = (r < nh) && (kidx < j_end) && (contig || sslot[kbase + e] >= 0);
                const float x = valid ? (sF[r * 64u + kbase + e] * a.kq_scale) : -INFINITY;
                vals[e] = x;
                mx = max(mx, x);
            }
            mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
            const float m_old = sm[r];
            const float mn = max(m_old, mx);
            const float corr = (m_old > -INFINITY && mn > -INFINITY) ? precise::exp(m_old - mn) : 0.0f;
            float ps = 0.0f;
            for (uint e = 0u; e < 8u; ++e) {
                const float p_val = (mn > -INFINITY && vals[e] > -INFINITY) ? precise::exp(vals[e] - mn) : 0.0f;
                ps += p_val;
                sP[r * 64u + kbase + e] = half(p_val);
            }
            ps += simd_shuffle_xor(ps, ushort(1));
            ps += simd_shuffle_xor(ps, ushort(2));
            ps += simd_shuffle_xor(ps, ushort(4));
            if (lane8 == 0u) {
                sm[r] = mn;
                sl[r] = sl[r] * corr + ps;
                sc[r] = corr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (j0 > j_start) {
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (acc0.is_valid_element(i)) {
                    const float c = sc[acc0.get_multidimensional_index(i)[1]];
                    acc0[i] *= c; acc1[i] *= c; acc2[i] *= c; acc3[i] *= c;
                }
            }
        }

        if (contig) {
            auto v0 = tCache.template slice<128, 64>(0,   slot0); opPV.run(tP, v0, acc0);
            auto v1 = tCache.template slice<128, 64>(128, slot0); opPV.run(tP, v1, acc1);
            auto v2 = tCache.template slice<128, 64>(256, slot0); opPV.run(tP, v2, acc2);
            auto v3 = tCache.template slice<128, 64>(384, slot0); opPV.run(tP, v3, acc3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            #define HY4_V3_PV128(COL0, ACC)                                                                        \
                for (int p8 = 0; p8 < 8; ++p8) {                                                                   \
                    const uint idx = uint(p8 * 128) + tid;                                                         \
                    const uint vr = idx >> 4;                                                                      \
                    const uint vc = (idx & 15u) << 3;                                                              \
                    const int sl_i = sslot[vr];                                                                    \
                    *((threadgroup uint4*)(sBuf + vr * 128u + vc)) =                                               \
                        (sl_i >= 0) ? *((device const uint4*)(kv + ulong(sl_i) * a.kv_stride + (COL0) + int(vc)))  \
                                    : uint4(0u);                                                                   \
                }                                                                                                  \
                threadgroup_barrier(mem_flags::mem_threadgroup);                                                   \
                opPV.run(tP, tK128, ACC);                                                                          \
                threadgroup_barrier(mem_flags::mem_threadgroup);
            HY4_V3_PV128(0,   acc0)
            HY4_V3_PV128(128, acc1)
            HY4_V3_PV128(256, acc2)
            HY4_V3_PV128(384, acc3)
            #undef HY4_V3_PV128
        }
    }

    // Fold deferred learnable sink into split 0 cleanly in FP32 (NaN-safe even if sk == -INFINITY)
    if (tid < nh) {
        if (sp == 0u) {
            const float sk = sinks[h0 + tid];
            const float m_k = sm[tid];
            const float m_fin = max(m_k, sk);
            const float so = (m_k > -INFINITY && m_fin > -INFINITY) ? precise::exp(m_k - m_fin) : 0.0f;
            const float s_exp = (sk > -INFINITY && m_fin > -INFINITY) ? precise::exp(sk - m_fin) : 0.0f;
            sc[tid] = so;
            sm[tid] = m_fin;
            sl[tid] = sl[tid] * so + s_exp;
        } else {
            sc[tid] = 1.0f;
        }
        device float* o = ws + (((ulong(t) * a.n_head + (h0 + tid)) * a.n_split + sp) * HY4_V3_MLA_WS);
        o[0] = sm[tid];
        o[1] = sl[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #define HY4_V3_STORE_WS128(COL0, ACC)                                                                           \
        ACC.store(tO128);                                                                                           \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                            \
        for (int p = 0; p < 16; ++p) {                                                                              \
            const uint idx = uint(p * 128) + tid;                                                                   \
            const uint r = idx >> 7;                                                                                \
            const uint c = idx & 127u;                                                                              \
            if (r < nh) {                                                                                           \
                device float* o = ws + (((ulong(t) * a.n_head + (h0 + r)) * a.n_split + sp) * HY4_V3_MLA_WS);       \
                o[2u + (COL0) + c] = sF[r * 128u + c] * sc[r];                                                      \
            }                                                                                                       \
        }                                                                                                           \
        threadgroup_barrier(mem_flags::mem_threadgroup);
    HY4_V3_STORE_WS128(0,   acc0)
    HY4_V3_STORE_WS128(128, acc1)
    HY4_V3_STORE_WS128(256, acc2)
    HY4_V3_STORE_WS128(384, acc3)
    #undef HY4_V3_STORE_WS128
}

// ---- 1b. T-Shared 32-Row (H_pack x T_pack) Split-K MPP Flash-MLA for SWA & Causal Decode/Verify (T = 2..8) ---------
// Packs H_pack = 4 heads x T_pack = 8 tokens = 32 query rows per TG (256 threads = 8 simdgroups, 28.9 KiB TG).
// Reads each 64-row KV tile ONCE across ALL T verify tokens + 4 heads simultaneously (exact per-token causal/SWA mask!).
// Grid (ceil(n_head / 4), n_split, 1), threads 256.
kernel void hy4_v3_mla_mpp_tshared_part(device const float* q [[buffer(0)]], device const half* kv [[buffer(1)]],
                                        device const float* sinks [[buffer(2)]], device const int* pos [[buffer(3)]],
                                        device float* ws [[buffer(4)]], constant Hy4V3MlaArgs& a [[buffer(5)]],
                                        uint3 tgp [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr uint H_PACK = 4u, T_PACK = 8u, M_TILE = 32u;

    threadgroup half sBuf[64 * 128];   // 16,384 B: K[64][128], V[64][128], S[32][64] (8 KB), Oout[32][128] (16 KB)
    threadgroup half sQ[32 * 128];     //  8,192 B: staged half Q[32][128] per K-chunk
    threadgroup half sP[32 * 64];      //  4,096 B: softmax weights P[32][64]
    threadgroup float sm[32], sl[32], sc[32];
    threadgroup int row_lo[32], row_hi[32], sslot[64];

    threadgroup float* sF = reinterpret_cast<threadgroup float*>(sBuf);

    const uint h0 = tgp.x * H_PACK;
    const uint sp = tgp.y;
    const uint T  = min(a.n_tok, T_PACK);
    if (h0 >= a.n_head || sp >= a.n_split || T == 0u) return;

    // Compute union logical key interval [lo_u, hi_u] across all T tokens in the window
    int p_min = pos[0], p_max = pos[0];
    for (uint tt = 1u; tt < T; ++tt) {
        const int pt = pos[tt];
        p_min = min(p_min, pt);
        p_max = max(p_max, pt);
    }
    const int lo_u = (a.mode == 1u && a.window != 0u) ? max(0, p_min - int(a.window) + 1) : 0;
    const int nk = max(0, p_max - lo_u + 1);

    const int ntiles = (nk + 63) >> 6;
    const int tps = (ntiles + int(a.n_split) - 1) / int(a.n_split);
    const int j_start = (int(sp) * tps) << 6;
    const int j_end = min(nk, ((int(sp) + 1) * tps) << 6);

    if (j_start >= j_end) {
        for (uint hl = 0u; hl < H_PACK && h0 + hl < a.n_head; ++hl) {
            for (uint tl = 0u; tl < T; ++tl) {
                device float* o = ws + (((ulong(tl) * a.n_head + (h0 + hl)) * a.n_split + sp) * HY4_V3_MLA_WS);
                if (tid == 0u) {
                    const float sk = sinks[h0 + hl];
                    o[0] = (sp == 0u) ? sk : -INFINITY;
                    o[1] = (sp == 0u && sk > -INFINITY) ? 1.0f : 0.0f;
                }
                for (uint c = tid; c < HY4_V3_MLA_KV; c += 256u) o[2u + c] = 0.0f;
            }
        }
        return;
    }

    if (tid < M_TILE) {
        const uint hl = tid / T_PACK;
        const uint tl = tid % T_PACK;
        const bool ok = (h0 + hl < a.n_head) && (tl < T);
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
        sc[tid] = 1.0f;
        if (ok) {
            const int pt = pos[tl];
            const int lt = (a.mode == 1u && a.window != 0u) ? max(0, pt - int(a.window) + 1) : 0;
            row_lo[tid] = lt - lo_u;
            row_hi[tid] = pt - lo_u;
        } else {
            row_lo[tid] = 1;
            row_hi[tid] = -1;
        }
    }

    device half* cbase = (device half*)kv;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tCache(
        cbase, dextents<int32_t, 2>(int32_t(a.kv_stride), 1 << 24));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ128(sQ, dextents<int32_t, 2>(128, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ64(sQ, dextents<int32_t, 2>(64, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK128(sBuf, dextents<int32_t, 2>(128, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK64(sBuf, dextents<int32_t, 2>(64, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(sP, dextents<int32_t, 2>(64, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sF, dextents<int32_t, 2>(64, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO128(sF, dextents<int32_t, 2>(128, 32));

    constexpr auto dQK_128 = matmul2d_descriptor(32, 64, 128, false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dQK_64  = matmul2d_descriptor(32, 64, 64,  false, true, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dPV_128 = matmul2d_descriptor(32, 128, 64, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK_128, execution_simdgroups<8>> opQK_128;
    matmul2d<dQK_64,  execution_simdgroups<8>> opQK_64;
    matmul2d<dPV_128, execution_simdgroups<8>> opPV;

    auto vdummy = tCache.template slice<128, 64>(0, 0);
    auto acc0 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    auto acc1 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    auto acc2 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    auto acc3 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(vdummy), float>();
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f; acc1[i] = 0.0f; acc2[i] = 0.0f; acc3[i] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j0 = j_start; j0 < j_end; j0 += 64) {
        bool contig = false;
        int slot0 = 0;
        if (j0 + 64 <= j_end) {
            const int log0 = lo_u + j0;
            if (a.kv_ring > 0u) {
                slot0 = int(uint(log0) % a.kv_ring);
                contig = (slot0 + 64 <= int(a.kv_ring));
            } else {
                slot0 = log0 - a.kv_base;
                contig = (slot0 >= 0);
            }
        }
        if (!contig) {
            if (tid < 64u) {
                const int j = j0 + int(tid);
                sslot[tid] = (j < j_end) ? int(hy4_v3_mla_kv_phys(lo_u + j, a)) : -1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto accS = opQK_128.template get_destination_cooperative_tensor<decltype(tQ128), decltype(tK128), float>();
        for (uint16_t i = 0; i < accS.get_capacity(); ++i)
            if (accS.is_valid_element(i)) accS[i] = 0.0f;

        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = ks * 128;
            // Stage Q[32][128] float -> half (4 float4 loads per thread across 256 threads)
            for (int p4 = 0; p4 < 4; ++p4) {
                const uint idx = uint(p4 * 256) + tid;
                const uint qr = idx >> 5;
                const uint qc = (idx & 31u) << 2;
                const uint hl = qr / T_PACK, tl = qr % T_PACK;
                const bool ok = (h0 + hl < a.n_head) && (tl < T);
                const float4 qv = ok ? *((device const float4*)(q + ulong(tl) * a.q_stride +
                                                                 ulong(h0 + hl) * a.d_qk + d0 + int(qc)))
                                     : float4(0.0f);
                *((threadgroup half4*)(sQ + qr * 128u + qc)) = hy4_v3_mla_f4_to_h4(qv);
            }
            if (!contig) {
                for (int p8 = 0; p8 < 4; ++p8) {
                    const uint idx = uint(p8 * 256) + tid;
                    const uint kr = idx >> 4;
                    const uint kc = (idx & 15u) << 3;
                    const int sl_i = sslot[kr];
                    *((threadgroup uint4*)(sBuf + kr * 128u + kc)) =
                        (sl_i >= 0) ? *((device const uint4*)(kv + ulong(sl_i) * a.kv_stride + d0 + int(kc)))
                                    : uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (contig) {
                auto mK = tCache.template slice<128, 64>(d0, slot0);
                opQK_128.run(tQ128, mK, accS);
            } else {
                opQK_128.run(tQ128, tK128, accS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            for (int p4 = 0; p4 < 2; ++p4) {
                const uint idx = uint(p4 * 256) + tid;
                const uint qr = idx >> 4;
                const uint qc = (idx & 15u) << 2;
                const uint hl = qr / T_PACK, tl = qr % T_PACK;
                const bool ok = (h0 + hl < a.n_head) && (tl < T);
                const float4 qv = ok ? *((device const float4*)(q + ulong(tl) * a.q_stride +
                                                                 ulong(h0 + hl) * a.d_qk + 512 + int(qc)))
                                     : float4(0.0f);
                *((threadgroup half4*)(sQ + qr * 64u + qc)) = hy4_v3_mla_f4_to_h4(qv);
            }
            if (!contig) {
                for (int p8 = 0; p8 < 2; ++p8) {
                    const uint idx = uint(p8 * 256) + tid;
                    const uint kr = idx >> 3;
                    const uint kc = (idx & 7u) << 3;
                    const int sl_i = sslot[kr];
                    *((threadgroup uint4*)(sBuf + kr * 64u + kc)) =
                        (sl_i >= 0) ? *((device const uint4*)(kv + ulong(sl_i) * a.kv_stride + 512 + int(kc)))
                                    : uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (contig) {
                auto mKlast = tCache.template slice<64, 64>(512, slot0);
                opQK_64.run(tQ64, mKlast, accS);
            } else {
                opQK_64.run(tQ64, tK64, accS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        accS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exact FP32 per-row online softmax over sF[32][64] (8 lanes per row x 32 rows = 256 threads)
        {
            const uint r = tid >> 3;
            const uint lane8 = tid & 7u;
            const uint kbase = lane8 * 8u;
            const int rlo = row_lo[r], rhi = row_hi[r];
            float vals[8];
            float mx = -INFINITY;
            for (uint e = 0u; e < 8u; ++e) {
                const int kidx = j0 + int(kbase + e);
                const bool valid = (kidx < j_end) && (kidx >= rlo) && (kidx <= rhi);
                const float x = valid ? (sF[r * 64u + kbase + e] * a.kq_scale) : -INFINITY;
                vals[e] = x;
                mx = max(mx, x);
            }
            mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(2)));
            mx = max(mx, simd_shuffle_xor(mx, ushort(4)));
            const float m_old = sm[r];
            const float mn = max(m_old, mx);
            const float corr = (m_old > -INFINITY && mn > -INFINITY) ? precise::exp(m_old - mn) : 0.0f;
            float ps = 0.0f;
            for (uint e = 0u; e < 8u; ++e) {
                const float p_val = (mn > -INFINITY && vals[e] > -INFINITY) ? precise::exp(vals[e] - mn) : 0.0f;
                ps += p_val;
                sP[r * 64u + kbase + e] = half(p_val);
            }
            ps += simd_shuffle_xor(ps, ushort(1));
            ps += simd_shuffle_xor(ps, ushort(2));
            ps += simd_shuffle_xor(ps, ushort(4));
            if (lane8 == 0u) {
                sm[r] = mn;
                sl[r] = sl[r] * corr + ps;
                sc[r] = corr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (j0 > j_start) {
            for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
                if (acc0.is_valid_element(i)) {
                    const float c = sc[acc0.get_multidimensional_index(i)[1]];
                    acc0[i] *= c; acc1[i] *= c; acc2[i] *= c; acc3[i] *= c;
                }
            }
        }

        if (contig) {
            auto v0 = tCache.template slice<128, 64>(0,   slot0); opPV.run(tP, v0, acc0);
            auto v1 = tCache.template slice<128, 64>(128, slot0); opPV.run(tP, v1, acc1);
            auto v2 = tCache.template slice<128, 64>(256, slot0); opPV.run(tP, v2, acc2);
            auto v3 = tCache.template slice<128, 64>(384, slot0); opPV.run(tP, v3, acc3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            #define HY4_V3_TPV128(COL0, ACC)                                                                        \
                for (int p8 = 0; p8 < 4; ++p8) {                                                                    \
                    const uint idx = uint(p8 * 256) + tid;                                                          \
                    const uint vr = idx >> 4;                                                                       \
                    const uint vc = (idx & 15u) << 3;                                                               \
                    const int sl_i = sslot[vr];                                                                     \
                    *((threadgroup uint4*)(sBuf + vr * 128u + vc)) =                                                \
                        (sl_i >= 0) ? *((device const uint4*)(kv + ulong(sl_i) * a.kv_stride + (COL0) + int(vc)))   \
                                    : uint4(0u);                                                                    \
                }                                                                                                   \
                threadgroup_barrier(mem_flags::mem_threadgroup);                                                    \
                opPV.run(tP, tK128, ACC);                                                                           \
                threadgroup_barrier(mem_flags::mem_threadgroup);
            HY4_V3_TPV128(0,   acc0)
            HY4_V3_TPV128(128, acc1)
            HY4_V3_TPV128(256, acc2)
            HY4_V3_TPV128(384, acc3)
            #undef HY4_V3_TPV128
        }
    }

    if (tid < M_TILE) {
        const uint hl = tid / T_PACK, tl = tid % T_PACK;
        if (h0 + hl < a.n_head && tl < T) {
            if (sp == 0u) {
                const float sk = sinks[h0 + hl];
                const float m_k = sm[tid];
                const float m_fin = max(m_k, sk);
                const float so = (m_k > -INFINITY && m_fin > -INFINITY) ? precise::exp(m_k - m_fin) : 0.0f;
                const float s_exp = (sk > -INFINITY && m_fin > -INFINITY) ? precise::exp(sk - m_fin) : 0.0f;
                sc[tid] = so;
                sm[tid] = m_fin;
                sl[tid] = sl[tid] * so + s_exp;
            } else {
                sc[tid] = 1.0f;
            }
            device float* o = ws + (((ulong(tl) * a.n_head + (h0 + hl)) * a.n_split + sp) * HY4_V3_MLA_WS);
            o[0] = sm[tid];
            o[1] = sl[tid];
        } else {
            sc[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #define HY4_V3_TSTORE_WS128(COL0, ACC)                                                                           \
        ACC.store(tO128);                                                                                            \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                             \
        for (int p = 0; p < 16; ++p) {                                                                               \
            const uint idx = uint(p * 256) + tid;                                                                    \
            const uint r = idx >> 7;                                                                                 \
            const uint c = idx & 127u;                                                                               \
            const uint hl = r / T_PACK, tl = r % T_PACK;                                                             \
            if (h0 + hl < a.n_head && tl < T) {                                                                      \
                device float* o = ws + (((ulong(tl) * a.n_head + (h0 + hl)) * a.n_split + sp) * HY4_V3_MLA_WS);      \
                o[2u + (COL0) + c] = sF[r * 128u + c] * sc[r];                                                       \
            }                                                                                                        \
        }                                                                                                            \
        threadgroup_barrier(mem_flags::mem_threadgroup);
    HY4_V3_TSTORE_WS128(0,   acc0)
    HY4_V3_TSTORE_WS128(128, acc1)
    HY4_V3_TSTORE_WS128(256, acc2)
    HY4_V3_TSTORE_WS128(384, acc3)
    #undef HY4_V3_TSTORE_WS128
}
#endif   // HY4_V2_ENABLE_MPP && __METAL_VERSION__ >= 400

// ====================================================================================================================
// 2. PURE METAL 3 SIMDGROUP_HALF8X8 SPLIT-K FLASH-MLA (UNCONDITIONAL — M1/M2/M3/M4 Fallback + M5 Reference!)
//    9.7 KiB TG memory -> 3 TGs/core, 128 threads (4 simdgroups), ZERO Metal 4 MPP dependency!
//    Matches hy4_indexer_v2.metal's proven half8x8 MMA core and emits the exact same ws[t][h][sp][514] layout.
// ====================================================================================================================
struct Hy4V3SimdTg {
    union {
        struct {
            half qs[8 * 64];    // 1,024 B (8 query rows x 64 dims)
            half ks[32 * 64];   // 4,096 B (32 keys x 64 dims)
        } qk;
        half vs[8 * 512];       // 8,192 B (8 keys x 512 dims)
    } stage;
    union {
        float f[8 * 32];        // 1,024 B (also reused as 4 x 64-float store scratch)
        half  h[8 * 32];        //   512 B
    } st;
    float dg[64];               //   256 B diagonal rescale matrix
    float rm[8];
    float rl[8];
    float sc[8];
    int row_lo[8];
    int row_hi[8];
    int kid[32];
    int moved;
};

// ---- 2a. Per-Token 8-Head Split-K simdgroup_half8x8 Flash-MLA (100% Bitwise M-Invariant across T = 1..8) -----------
// Grid (ceil(n_head / 8), n_split, n_tok), threads 128 (4 simdgroups). Handles causal, SWA (linear/ring), and sel.
kernel void hy4_v3_mla_simd_part(device const float* q [[buffer(0)]], device const half* kv [[buffer(1)]],
                                 device const float* sinks [[buffer(2)]], device const int* sel [[buffer(3)]],
                                 device const int* n_sel [[buffer(4)]], device const int* pos [[buffer(5)]],
                                 device float* ws [[buffer(6)]], constant Hy4V3MlaArgs& a [[buffer(7)]],
                                 uint3 tgp [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int KT = 32, DC = 64, NT = 128;
    threadgroup Hy4V3SimdTg sm;

    const uint h0 = tgp.x * 8u;
    const uint sp = tgp.y;
    const uint t  = tgp.z;
    if (h0 >= a.n_head || sp >= a.n_split || t >= a.n_tok) return;

    const uint nh = min(8u, a.n_head - h0);
    const int p = pos[t];
    int nk = 0, lo = 0;
    if (a.mode == 0u) {
        nk = max(0, p + 1);
    } else if (a.mode == 1u) {
        lo = (a.window != 0u) ? max(0, p - int(a.window) + 1) : 0;
        nk = max(0, p - lo + 1);
    } else {
        nk = max(0, n_sel[t]);
    }

    const int n_tiles = (nk + KT - 1) / KT;
    const int t_per = (n_tiles + int(a.n_split) - 1) / int(a.n_split);
    const int k_begin = min(nk, int(sp) * t_per * KT);
    const int k_end   = min(nk, (int(sp) + 1) * t_per * KT);

    if (k_begin >= k_end) {
        for (uint r = 0u; r < nh; ++r) {
            device float* o = ws + (((ulong(t) * a.n_head + (h0 + r)) * a.n_split + sp) * HY4_V3_MLA_WS);
            if (tid == 0u) {
                const float sk = sinks[h0 + r];
                o[0] = (sp == 0u) ? sk : -INFINITY;
                o[1] = (sp == 0u && sk > -INFINITY) ? 1.0f : 0.0f;
            }
            for (uint c = tid; c < HY4_V3_MLA_KV; c += uint(NT)) o[2u + c] = 0.0f;
        }
        return;
    }

    if (tid < 8u) {
        sm.rm[tid] = -INFINITY;
        sm.rl[tid] = 0.0f;
        sm.sc[tid] = 1.0f;
    }
    if (tid < 64u) sm.dg[tid] = 0.0f;

    device const float* qbase = q + ulong(t) * a.q_stride + ulong(h0) * a.d_qk;
    device const int* klist = sel + ulong(t) * a.sel_stride;

    simdgroup_float8x8 acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint dv0 = uint(sg) * 128u;

    for (int i0 = k_begin; i0 < k_end; i0 += KT) {
        const int tile_n = min(KT, k_end - i0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(KT)) {
            int sl_i = -1;
            if (int(tid) < tile_n) {
                const int j = i0 + int(tid);
                const int log_s = (a.mode == 0u) ? j : ((a.mode == 1u) ? (lo + j) : klist[j]);
                if (log_s >= 0) sl_i = int(hy4_v3_mla_kv_phys(log_s, a));
            }
            sm.kid[tid] = sl_i;
        }

        simdgroup_float8x8 s_blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0u; d0 < a.d_qk; d0 += uint(DC)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                const uint r = uint(tid) >> 4, c = uint(tid) & 15u;
                const float4 qv = (r < nh) ? ((device const float4*)(qbase + ulong(r) * a.d_qk + d0))[c] : float4(0.0f);
                ((threadgroup half4*)(sm.stage.qk.qs + r * uint(DC)))[c] = hy4_v3_mla_f4_to_h4(qv);
            }
            for (uint idx = tid; idx < uint(KT * (DC / 4)); idx += uint(NT)) {
                const uint kr = idx >> 4, c = idx & 15u;
                const int sl_i = sm.kid[kr];
                ((threadgroup half4*)(sm.stage.qk.ks + kr * uint(DC)))[c] =
                    (sl_i >= 0) ? ((device const half4*)(kv + ulong(sl_i) * a.kv_stride + d0))[c] : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int dd = 0; dd < DC; dd += 8) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, sm.stage.qk.qs + dd, DC);
                simdgroup_load(km, sm.stage.qk.ks + (int(sg) * 8) * DC + dd, DC, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_blk, qm, km, s_blk);
            }
        }
        simdgroup_store(s_blk, sm.st.f + int(sg) * 8, KT);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online FP32 softmax across 32 keys for 8 heads (16 lanes/row, 2 keys/lane)
        {
            const uint r = uint(tid) >> 4, sub = uint(tid) & 15u;
            const uint k0 = sub * 2u, k1 = k0 + 1u;
            const bool v0 = (r < nh) && (int(k0) < tile_n) && (sm.kid[k0] >= 0);
            const bool v1 = (r < nh) && (int(k1) < tile_n) && (sm.kid[k1] >= 0);
            const float s0 = v0 ? (sm.st.f[r * uint(KT) + k0] * a.kq_scale) : -INFINITY;
            const float s1 = v1 ? (sm.st.f[r * uint(KT) + k1] * a.kq_scale) : -INFINITY;
            const float old_m = sm.rm[r];
            float mx = max(old_m, max(s0, s1));
            for (ushort off = 8; off > 0; off >>= 1) mx = max(mx, simd_shuffle_xor(mx, off));
            const float e0 = (mx > -INFINITY && s0 > -INFINITY) ? precise::exp(s0 - mx) : 0.0f;
            const float e1 = (mx > -INFINITY && s1 > -INFINITY) ? precise::exp(s1 - mx) : 0.0f;
            float ls = e0 + e1;
            for (ushort off = 8; off > 0; off >>= 1) ls += simd_shuffle_xor(ls, off);
            if (tid == 0u) sm.moved = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub == 0u && r < nh) {
                const float corr = (old_m > -INFINITY && mx > -INFINITY) ? precise::exp(old_m - mx) : 0.0f;
                sm.rl[r] = sm.rl[r] * corr + ls;
                sm.rm[r] = mx;
                sm.dg[r * 9u] = (mx == old_m && old_m > -INFINITY) ? 1.0f : corr;
                if (mx != old_m) sm.moved = 1;
            } else if (sub == 0u) {
                sm.dg[r * 9u] = 1.0f;
            }
            sm.st.h[r * uint(KT) + k0] = half(e0);
            sm.st.h[r * uint(KT) + k1] = half(e1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm.moved != 0 && i0 > k_begin) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, sm.dg, 8);
            for (int j = 0; j < 16; ++j) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, dm, acc[j]);
                acc[j] = tmp;
            }
        }
        for (int kk = 0; kk < tile_n; kk += 8) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 8u * (HY4_V3_MLA_KV / 4u); idx += uint(NT)) {
                const uint vr = idx >> 7, c = idx & 127u;
                const int sl_i = (kk + int(vr) < tile_n) ? sm.kid[kk + int(vr)] : -1;
                ((threadgroup half4*)(sm.stage.vs + vr * HY4_V3_MLA_KV))[c] =
                    (sl_i >= 0) ? ((device const half4*)(kv + ulong(sl_i) * a.kv_stride))[c] : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 pm;
            simdgroup_load(pm, sm.st.h + kk, KT);
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, sm.stage.vs + dv0 + uint(j) * 8u, HY4_V3_MLA_KV);
                simdgroup_multiply_accumulate(acc[j], pm, vm, acc[j]);
            }
        }
    }

    // Fold deferred learnable sink into split 0 cleanly in FP32
    if (tid < nh) {
        if (sp == 0u) {
            const float sk = sinks[h0 + tid];
            const float m_k = sm.rm[tid];
            const float m_fin = max(m_k, sk);
            const float so = (m_k > -INFINITY && m_fin > -INFINITY) ? precise::exp(m_k - m_fin) : 0.0f;
            const float s_exp = (sk > -INFINITY && m_fin > -INFINITY) ? precise::exp(sk - m_fin) : 0.0f;
            sm.sc[tid] = so;
            sm.rm[tid] = m_fin;
            sm.rl[tid] = sm.rl[tid] * so + s_exp;
        } else {
            sm.sc[tid] = 1.0f;
        }
        device float* o = ws + (((ulong(t) * a.n_head + (h0 + tid)) * a.n_split + sp) * HY4_V3_MLA_WS);
        o[0] = sm.rm[tid];
        o[1] = sm.rl[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* my_scr = sm.st.f + uint(sg) * 64u;
    for (int j = 0; j < 16; ++j) {
        simdgroup_store(acc[j], my_scr, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = uint(lane); e < 64u; e += 32u) {
            const uint r = e >> 3, c = dv0 + uint(j) * 8u + (e & 7u);
            if (r < nh && c < a.d_v) {
                device float* o = ws + (((ulong(t) * a.n_head + (h0 + r)) * a.n_split + sp) * HY4_V3_MLA_WS);
                o[2u + c] = my_scr[e] * sm.sc[r];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- 2b. T-Shared 1-Head x T-Token (T = 1..8) Split-K simdgroup_half8x8 Flash-MLA (M1-M4 SWA / Causal) -------------
// Grid (n_head, n_split, 1), threads 128 (4 simdgroups). Reads every SWA/causal KV row ONCE across ALL T=1..8 tokens!
kernel void hy4_v3_mla_simd_tshared_part(device const float* q [[buffer(0)]], device const half* kv [[buffer(1)]],
                                         device const float* sinks [[buffer(2)]], device const int* pos [[buffer(3)]],
                                         device float* ws [[buffer(4)]], constant Hy4V3MlaArgs& a [[buffer(5)]],
                                         uint3 tgp [[threadgroup_position_in_grid]],
                                         ushort tid [[thread_index_in_threadgroup]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int KT = 32, DC = 64, NT = 128;
    threadgroup Hy4V3SimdTg sm;

    const uint h  = tgp.x;
    const uint sp = tgp.y;
    const uint T  = min(a.n_tok, 8u);
    if (h >= a.n_head || sp >= a.n_split || T == 0u) return;

    int p_min = pos[0], p_max = pos[0];
    for (uint tt = 1u; tt < T; ++tt) {
        const int pt = pos[tt];
        p_min = min(p_min, pt);
        p_max = max(p_max, pt);
    }
    const int lo_u = (a.mode == 1u && a.window != 0u) ? max(0, p_min - int(a.window) + 1) : 0;
    const int nk = max(0, p_max - lo_u + 1);

    const int n_tiles = (nk + KT - 1) / KT;
    const int t_per = (n_tiles + int(a.n_split) - 1) / int(a.n_split);
    const int k_begin = min(nk, int(sp) * t_per * KT);
    const int k_end   = min(nk, (int(sp) + 1) * t_per * KT);

    if (k_begin >= k_end) {
        for (uint tl = 0u; tl < T; ++tl) {
            device float* o = ws + (((ulong(tl) * a.n_head + h) * a.n_split + sp) * HY4_V3_MLA_WS);
            if (tid == 0u) {
                const float sk = sinks[h];
                o[0] = (sp == 0u) ? sk : -INFINITY;
                o[1] = (sp == 0u && sk > -INFINITY) ? 1.0f : 0.0f;
            }
            for (uint c = tid; c < HY4_V3_MLA_KV; c += uint(NT)) o[2u + c] = 0.0f;
        }
        return;
    }

    if (tid < 8u) {
        sm.rm[tid] = -INFINITY;
        sm.rl[tid] = 0.0f;
        sm.sc[tid] = 1.0f;
        if (tid < T) {
            const int pt = pos[tid];
            const int lt = (a.mode == 1u && a.window != 0u) ? max(0, pt - int(a.window) + 1) : 0;
            sm.row_lo[tid] = lt - lo_u;
            sm.row_hi[tid] = pt - lo_u;
        } else {
            sm.row_lo[tid] = 1;
            sm.row_hi[tid] = -1;
        }
    }
    if (tid < 64u) sm.dg[tid] = 0.0f;

    simdgroup_float8x8 acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint dv0 = uint(sg) * 128u;

    for (int i0 = k_begin; i0 < k_end; i0 += KT) {
        const int tile_n = min(KT, k_end - i0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(KT)) {
            sm.kid[tid] = (int(tid) < tile_n) ? int(hy4_v3_mla_kv_phys(lo_u + i0 + int(tid), a)) : -1;
        }

        simdgroup_float8x8 s_blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0u; d0 < a.d_qk; d0 += uint(DC)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                const uint r = uint(tid) >> 4, c = uint(tid) & 15u;
                const float4 qv = (r < T) ? ((device const float4*)(q + ulong(r) * a.q_stride + ulong(h) * a.d_qk + d0))[c]
                                          : float4(0.0f);
                ((threadgroup half4*)(sm.stage.qk.qs + r * uint(DC)))[c] = hy4_v3_mla_f4_to_h4(qv);
            }
            for (uint idx = tid; idx < uint(KT * (DC / 4)); idx += uint(NT)) {
                const uint kr = idx >> 4, c = idx & 15u;
                const int sl_i = sm.kid[kr];
                ((threadgroup half4*)(sm.stage.qk.ks + kr * uint(DC)))[c] =
                    (sl_i >= 0) ? ((device const half4*)(kv + ulong(sl_i) * a.kv_stride + d0))[c] : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int dd = 0; dd < DC; dd += 8) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, sm.stage.qk.qs + dd, DC);
                simdgroup_load(km, sm.stage.qk.ks + (int(sg) * 8) * DC + dd, DC, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_blk, qm, km, s_blk);
            }
        }
        simdgroup_store(s_blk, sm.st.f + int(sg) * 8, KT);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            const uint r = uint(tid) >> 4, sub = uint(tid) & 15u;
            const uint k0 = sub * 2u, k1 = k0 + 1u;
            const int rlo = sm.row_lo[r], rhi = sm.row_hi[r];
            const int g0 = i0 + int(k0), g1 = i0 + int(k1);
            const bool v0 = (r < T) && (int(k0) < tile_n) && (g0 >= rlo) && (g0 <= rhi);
            const bool v1 = (r < T) && (int(k1) < tile_n) && (g1 >= rlo) && (g1 <= rhi);
            const float s0 = v0 ? (sm.st.f[r * uint(KT) + k0] * a.kq_scale) : -INFINITY;
            const float s1 = v1 ? (sm.st.f[r * uint(KT) + k1] * a.kq_scale) : -INFINITY;
            const float old_m = sm.rm[r];
            float mx = max(old_m, max(s0, s1));
            for (ushort off = 8; off > 0; off >>= 1) mx = max(mx, simd_shuffle_xor(mx, off));
            const float e0 = (mx > -INFINITY && s0 > -INFINITY) ? precise::exp(s0 - mx) : 0.0f;
            const float e1 = (mx > -INFINITY && s1 > -INFINITY) ? precise::exp(s1 - mx) : 0.0f;
            float ls = e0 + e1;
            for (ushort off = 8; off > 0; off >>= 1) ls += simd_shuffle_xor(ls, off);
            if (tid == 0u) sm.moved = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub == 0u && r < T) {
                const float corr = (old_m > -INFINITY && mx > -INFINITY) ? precise::exp(old_m - mx) : 0.0f;
                sm.rl[r] = sm.rl[r] * corr + ls;
                sm.rm[r] = mx;
                sm.dg[r * 9u] = (mx == old_m && old_m > -INFINITY) ? 1.0f : corr;
                if (mx != old_m) sm.moved = 1;
            } else if (sub == 0u) {
                sm.dg[r * 9u] = 1.0f;
            }
            sm.st.h[r * uint(KT) + k0] = half(e0);
            sm.st.h[r * uint(KT) + k1] = half(e1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm.moved != 0 && i0 > k_begin) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, sm.dg, 8);
            for (int j = 0; j < 16; ++j) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, dm, acc[j]);
                acc[j] = tmp;
            }
        }
        for (int kk = 0; kk < tile_n; kk += 8) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 8u * (HY4_V3_MLA_KV / 4u); idx += uint(NT)) {
                const uint vr = idx >> 7, c = idx & 127u;
                const int sl_i = (kk + int(vr) < tile_n) ? sm.kid[kk + int(vr)] : -1;
                ((threadgroup half4*)(sm.stage.vs + vr * HY4_V3_MLA_KV))[c] =
                    (sl_i >= 0) ? ((device const half4*)(kv + ulong(sl_i) * a.kv_stride))[c] : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 pm;
            simdgroup_load(pm, sm.st.h + kk, KT);
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, sm.stage.vs + dv0 + uint(j) * 8u, HY4_V3_MLA_KV);
                simdgroup_multiply_accumulate(acc[j], pm, vm, acc[j]);
            }
        }
    }

    if (tid < T) {
        if (sp == 0u) {
            const float sk = sinks[h];
            const float m_k = sm.rm[tid];
            const float m_fin = max(m_k, sk);
            const float so = (m_k > -INFINITY && m_fin > -INFINITY) ? precise::exp(m_k - m_fin) : 0.0f;
            const float s_exp = (sk > -INFINITY && m_fin > -INFINITY) ? precise::exp(sk - m_fin) : 0.0f;
            sm.sc[tid] = so;
            sm.rm[tid] = m_fin;
            sm.rl[tid] = sm.rl[tid] * so + s_exp;
        } else {
            sm.sc[tid] = 1.0f;
        }
        device float* o = ws + (((ulong(tid) * a.n_head + h) * a.n_split + sp) * HY4_V3_MLA_WS);
        o[0] = sm.rm[tid];
        o[1] = sm.rl[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* my_scr = sm.st.f + uint(sg) * 64u;
    for (int j = 0; j < 16; ++j) {
        simdgroup_store(acc[j], my_scr, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = uint(lane); e < 64u; e += 32u) {
            const uint r = e >> 3, c = dv0 + uint(j) * 8u + (e & 7u);
            if (r < T && c < a.d_v) {
                device float* o = ws + (((ulong(r) * a.n_head + h) * a.n_split + sp) * HY4_V3_MLA_WS);
                o[2u + c] = my_scr[e] * sm.sc[r];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ====================================================================================================================
// 3. Shared Split-K Final Reduction (consumes ws[t][h][0..S-1][514] -> exact FP32 o[t][h][0..511])
//    Grid (n_head, n_tok), threads 256 (each thread owns 2 output dims).
// ====================================================================================================================
kernel void hy4_v3_mla_split_reduce(device const float* ws [[buffer(0)]], device float* o [[buffer(1)]],
                                    constant Hy4V3MlaArgs& a [[buffer(2)]],
                                    uint2 tgp [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= a.n_head || t >= a.n_tok) return;

    const uint S = min(a.n_split, 16u);
    const ulong th_base = (ulong(t) * a.n_head + h) * a.n_split;

    float mx = -INFINITY;
    for (uint s = 0u; s < S; ++s) {
        mx = max(mx, ws[(th_base + s) * HY4_V3_MLA_WS + 0u]);
    }
    float z = 0.0f;
    float w[16];
    for (uint s = 0u; s < S; ++s) {
        const ulong base = (th_base + s) * HY4_V3_MLA_WS;
        const float ms = ws[base + 0u];
        const float ls = ws[base + 1u];
        const float f = (ms > -INFINITY && mx > -INFINITY && ls > 0.0f) ? precise::exp(ms - mx) : 0.0f;
        w[s] = f;
        z += ls * f;
    }
    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
    const uint d0 = 2u * uint(tid);
    if (d0 + 1u < a.d_v) {
        float a0 = 0.0f, a1 = 0.0f;
        for (uint s = 0u; s < S; ++s) {
            const float f = w[s];
            if (f != 0.0f) {
                const ulong base = (th_base + s) * HY4_V3_MLA_WS + 2u + d0;
                a0 = fma(f, ws[base], a0);
                a1 = fma(f, ws[base + 1u], a1);
            }
        }
        device float* dst = o + ulong(t) * a.o_stride + ulong(h) * a.d_v + d0;
        dst[0] = a0 * inv_z;
        dst[1] = a1 * inv_z;
    }
}
