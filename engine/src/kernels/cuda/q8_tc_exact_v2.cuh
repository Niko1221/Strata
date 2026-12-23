// src/kernels/cuda/q8_tc_exact_v2.cuh - Clean-room MIT 0-ULP Q8_0 INT8 Tensor Core
// v2 single & multi-matrix MMVQ kernel (sm_80+, opt-in via STRATA_Q8_TC_EXACT_V2=1|2|3,
// ncols = 5..16) plus opt-in observable-op parity (rel_err < 1e-6) 1x mma.m16n8k32
// kernel (sm_80+, opt-in via STRATA_Q8_TC_OP_M16N8K32=1|2, ncols = 9..64 / 1..64).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Included inside namespace strata::kernels in native_mmvq.cu (compiled with identical
// --use_fast_math flags as native_mmvq_multi_kernel) after Q81Block, i2f_small,
// kI2fMagic, MAX_NCOLS, g_multi_exact, q8_packed_registry, launch_pdl, and launch_check.
//
// Key v2 upgrades over q8_tc_exact v1 (all strictly 0-ULP bit-identical to
// SmallTraits<Q80Block, 8> + native_mmvq_multi_kernel):
//   1. Paired K_CHUNK=512 (2 x 256-elem sub-chunks of the SAME warp-slice w) in
//      zero-bank-conflict sw[2][2][BM][272] + sx[2][2][TMAX][304]: halves __syncthreads()
//      barriers (4 stages for n_in=2048, 8 for n_in=4096) with 0 extra accum regs.
//   2. Even kw replaces 2x LDS.U16+SHL+OR with 4B-aligned LDS.32 + __funnelshift_r;
//      odd kw uses direct 4B-aligned LDS.32.
//   3. Output-only zero-C mma.sync.aligned.{m16n8k16,m8n8k16}.row.col.s32.s8.s8.s32
//      (PTX 9.5 sec. 9.7.16.5.3 & 9.7.16.5.14; RZ C-inputs).
//   4. Scalar-arg multi-matrix CTA routing (1/2/3 matrices sharing xq_) fuses
//      40x sh_gate+sh_up [512+512], 10x QSA wq+wk+wv [8192+512+512], and
//      30x GDN wqkv+wg [8192+4096] in a single launch (+0 B VRAM).
//   5. BM=8 (mma.m8n8k16_z) covers small total_out (1024 -> 128 CTAs, 512 -> 64 CTAs;
//      mode=2 also covers 2048 -> 256 CTAs) with 0 B scratch and 0 fold launch.
//   6. Extends exact 0-ULP coverage to T = 5..8 (256 thr, TW=1, 18-26.5 KiB SMEM)
//      on both MAX_T=8 and MAX_T=16 builds.
#pragma once

namespace {

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)

[[maybe_unused]] static int q8_tc_exact_v2_ring3_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_Q8_TC_V2_RING3");
        if (v == nullptr || v[0] == '\0') return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '3' && v[1] == '\0') return 3;
        return 0;
    }();
    return mode;
}

[[maybe_unused]] static int q8_tc_exact_v2_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_Q8_TC_EXACT_V2");
        if (v != nullptr) return q8_tc_exact_v2::parse_mode(v);
        return (q8_tc_exact_v2_ring3_mode() > 0) ? 1 : 0;
    }();
    return mode;
}

// Strict opt-in parser for STRATA_Q8_TC_OP_M16N8K32 (observable-op parity, rel_err < 1e-6):
//   unset / "" / "0" -> 0 (default OFF, 100% unchanged default path)
//   "1"              -> 1 (1x mma.m16n8k32 per 32-elem Q8_0 block across T=9..64;
//                          T=1..8 stays 0-ULP bit-exact; BM=8 for total_out <= 2048, BM=16 > 2048)
//   "2"              -> 2 (same as 1, full T=1..64 range for DFlash2 head & ablation)
//   anything else    -> 0 (safe reject)
[[maybe_unused]] static int q8_tc_op_m16n8k32_parse_mode(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    if (v[0] == '2' && v[1] == '\0') return 2;
    return 0;
}

[[maybe_unused]] static int q8_tc_op_m16n8k32_mode() {
    static const int mode = q8_tc_op_m16n8k32_parse_mode(std::getenv("STRATA_Q8_TC_OP_M16N8K32"));
    return mode;
}

// Strict opt-in parser for STRATA_Q8_SOA_SM120 (lossless in-place Q8_0 SoA, +0.0 MiB VRAM):
//   unset / "" / "0" -> 0 (default OFF, 100% unchanged default path)
//   "1"              -> 1 (primary: T=1..4 0-ULP bit-exact 128-bit dp4a SoA +
//                          T=5..8 0-ULP bit-exact SoA m16n8k16 +
//                          T=9..64 observable-op < 1e-6 m16n8k32 SoA; 100% 0-ULP on T=1..8)
//   "2"              -> 2 (ablation: T=1..4 0-ULP dp4a SoA + T=5..64 observable-op m16n8k32 SoA)
//   "3"              -> 3 (ablation: T=1..8 0-ULP dp4a SoA + T=9..64 observable-op m16n8k32 SoA)
//   anything else    -> 0 (safe reject)
[[maybe_unused]] static int q8_soa_sm120_parse_mode(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return 0;
    if (v[0] == '1' && v[1] == '\0') return 1;
    if (v[0] == '2' && v[1] == '\0') return 2;
    if (v[0] == '3' && v[1] == '\0') return 3;
    return 0;
}

[[maybe_unused]] static int q8_soa_sm120_mode() {
    static const int mode = q8_soa_sm120_parse_mode(std::getenv("STRATA_Q8_SOA_SM120"));
    return mode;
}

[[maybe_unused]] static bool q8_soa_sm120_shape_eligible(int n_in, int n_out) noexcept {
    return n_in >= 512 && (n_in % 256) == 0 && n_out >= 512;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ float q8_v2_smem_fp16(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

// Even kw: blk is 4B-aligned; qs starts at blk+2. Read aligned u[word_idx] & u[word_idx+1]
// and shift right by 16 bits via hardware SHF.R (single funnelshift, 0 bank conflicts).
__device__ __forceinline__ uint32_t q8_v2_ld32_even(const uint8_t* blk, int word_idx) {
    const auto* u = reinterpret_cast<const uint32_t*>(blk);
    return __funnelshift_r(u[word_idx], u[word_idx + 1], 16u);
}

// Odd kw: blk+2 is 4B-aligned; direct 32-bit SMEM load (0 bank conflicts).
__device__ __forceinline__ uint32_t q8_v2_ld32_odd(const uint8_t* blk, int byte_off) {
    return *reinterpret_cast<const uint32_t*>(blk + byte_off);
}

// Output-only zero-C mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 (PTX 9.5).
__device__ __forceinline__ void q8_v2_mma_m16n8k16_z(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(z));
}

// Output-only zero-C mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 (PTX 9.5 sec. 9.7.16.5.3).
__device__ __forceinline__ void q8_v2_mma_m8n8k16_z(int32_t (&d)[2], uint32_t a0, uint32_t b0) {
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %4};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a0), "r"(b0), "r"(z));
}

// Output-only zero-C mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (sm_80+, PTX 9.5).
// Evaluates a full 32-element Q8_0 block dot product in a single INT8 Tensor Core instruction.
__device__ __forceinline__ void q8_op_mma_m16n8k32_z(
    int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}

// Load both 16-elem halves of a 32-elem Q8_0 block from SMEM with 0-way bank conflict:
// odd kw has 4B-aligned qs (direct LDS.32); even kw uses 4B-aligned LDS.32 + __funnelshift_r.
__device__ __forceinline__ void q8_op_load_a_pair(
    const uint8_t* blk, bool odd_kw, int tig, uint32_t& a_lo, uint32_t& a_hi) {
    if (odd_kw) {
        a_lo = q8_v2_ld32_odd(blk, 2 + tig * 4);
        a_hi = q8_v2_ld32_odd(blk, 18 + tig * 4);
    } else {
        const auto* u = reinterpret_cast<const uint32_t*>(blk);
        a_lo = __funnelshift_r(u[tig], u[tig + 1], 16u);
        a_hi = __funnelshift_r(u[4 + tig], u[5 + tig], 16u);
    }
}

// Zero-division 128-bit cp.async.cg SoA weight loader for 256 threads:
//   - qs: 256 contiguous bytes/row (16 x 16B uint4 = 2x 128B cache lines, 100% coalesced, 0 tail branch!)
//   - d:  16 contiguous bytes/row (8 x fp16 scales, 16B-aligned since n_in % 256 == 0)
// Strict gr < n_out guards prevent OOB reads on odd n_out (e.g. DFlash2 106,299).
template<int BM>
__device__ __forceinline__ void q8_soa_stage_w(
    int8_t (&swq_slot)[BM][272],
    __half (&sdw_slot)[BM][8],
    const int8_t* qs_base0, bool w_ok0, int wr0, int ws0,
    const int8_t* w_qs, const __half* w_d,
    int nb32, int m0, int n_out,
    int chunk, int tid) {
    const size_t q_off = size_t(chunk) * 256u;
    if constexpr (BM == 16) {
        const unsigned sm_q = unsigned(__cvta_generic_to_shared(&swq_slot[wr0][ws0 * 16]));
        const int8_t* src_q = w_ok0 ? (qs_base0 + q_off) : w_qs;
        const int wz_q = w_ok0 ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(sm_q), "l"(src_q), "r"(wz_q) : "memory");
        if (tid < 16) {
            const int gr_d = m0 + tid;
            const bool dok = (gr_d < n_out);
            const unsigned sm_d = unsigned(__cvta_generic_to_shared(&sdw_slot[tid][0]));
            const __half* src_d = dok ? (w_d + size_t(gr_d) * size_t(nb32) + size_t(chunk) * 8u) : w_d;
            const int wz_d = dok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm_d), "l"(src_d), "r"(wz_d) : "memory");
        }
    } else {
        if (tid < 128) {
            const unsigned sm_q = unsigned(__cvta_generic_to_shared(&swq_slot[wr0][ws0 * 16]));
            const int8_t* src_q = w_ok0 ? (qs_base0 + q_off) : w_qs;
            const int wz_q = w_ok0 ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm_q), "l"(src_q), "r"(wz_q) : "memory");
        } else if (tid < 136) {
            const int dr = tid - 128;
            const int gr_d = m0 + dr;
            const bool dok = (gr_d < n_out);
            const unsigned sm_d = unsigned(__cvta_generic_to_shared(&sdw_slot[dr][0]));
            const __half* src_d = dok ? (w_d + size_t(gr_d) * size_t(nb32) + size_t(chunk) * 8u) : w_d;
            const int wz_d = dok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm_d), "l"(src_d), "r"(wz_d) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Zero-division 128-bit cp.async.cg weight loader for 256 threads (BM=8: 136 segs, BM=16: 272 segs).
// Strict gr < n_out guards prevent OOB reads on odd n_out (e.g. DFlash2 106,299).
template<int BM>
__device__ __forceinline__ void q8_op_stage_w(
    uint8_t (&sw_slot)[BM][272],
    const uint8_t* w_base0, bool w_ok0, int wr0, int ws0,
    const uint8_t* weights, size_t w_rbytes, int m0, int n_out,
    int chunk, int tid) {
    const size_t c_off = size_t(chunk) * 272u;
    if constexpr (BM == 16) {
        const unsigned sm = unsigned(__cvta_generic_to_shared(&sw_slot[wr0][ws0 * 16]));
        const uint8_t* src = w_ok0 ? (w_base0 + c_off) : weights;
        const int wz = w_ok0 ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(sm), "l"(src), "r"(wz) : "memory");
        if (tid < 16) {
            const int gr16 = m0 + tid;
            const bool wok16 = (gr16 < n_out);
            const unsigned sm16 = unsigned(__cvta_generic_to_shared(&sw_slot[tid][256]));
            const uint8_t* src16 = wok16 ? (weights + size_t(gr16) * w_rbytes + c_off + 256u) : weights;
            const int wz16 = wok16 ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm16), "l"(src16), "r"(wz16) : "memory");
        }
    } else {
        if (tid < 136) {
            const unsigned sm = unsigned(__cvta_generic_to_shared(&sw_slot[wr0][ws0 * 16]));
            const uint8_t* src = w_ok0 ? (w_base0 + c_off) : weights;
            const int wz = w_ok0 ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(wz) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Pre-zero inactive token slots (tk >= T) across all 3 ring stages before pdl_wait()
// so stage_x skips tk >= T inside the hot loop while keeping SMEM fully initialized.
template<int NTILES, int BN, int DX_STRIDE>
__device__ __forceinline__ void q8_op_zero_inactive_x(
    int8_t (&sxq)[3][BN][272],
    __half (&sdx)[3][8][DX_STRIDE],
    int T, int warp, int lane) {
    const int b = lane >> 2;
    const int ql = lane & 3;
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int tk = nt * 8 + warp;
        if (tk >= T) {
#pragma unroll
            for (int s = 0; s < 3; ++s) {
                *reinterpret_cast<uint2*>(&sxq[s][tk][b * 32 + ql * 8]) = make_uint2(0u, 0u);
                if (ql == 0) {
                    sdx[s][b][tk] = __float2half(0.0f);
                }
            }
        }
    }
}

// Warp-coalesced activation staging for active tokens (tk < T) with transposed __half sdx.
// 8 warps stage 8*NTILES tokens (1 token/warp/tile), 4 lanes per 32-elem Q81Block (0 bank conflicts).
template<int NTILES, int BN, int DX_STRIDE>
__device__ __forceinline__ void q8_op_stage_x(
    int8_t (&sxq_slot)[BN][272],
    __half (&sdx_slot)[8][DX_STRIDE],
    const Q81Block* STRATA_PDL_RESTRICT xq,
    int nb32, int T, int chunk, int warp, int lane) {
    const int b = lane >> 2;
    const int ql = lane & 3;
    const size_t blk_c_off = size_t(chunk * 8 + b);
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int tk = nt * 8 + warp;
        if (tk < T) {
            const Q81Block& blk = xq[size_t(tk) * size_t(nb32) + blk_c_off];
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            *reinterpret_cast<uint2*>(&sxq_slot[tk][b * 32 + ql * 8]) =
                make_uint2(s32[ql * 2], s32[ql * 2 + 1]);
            if (ql == 0) {
                sdx_slot[b][tk] = __low2half(blk.ds);
            }
        }
    }
}

// Zero-division 128-bit cp.async.cg weight loader for 272B (17 x 16B) Q8_0 chunks.
// Strict gr < n_out guard prevents OOB reads on odd n_out (e.g. DFlash2 106,299).
template<int BM, int TW>
__device__ __forceinline__ void q8_v2_ring3_stage_w(
    uint8_t (&sw_slot)[BM][272],
    const uint8_t* __restrict__ weights,
    size_t w_rbytes, int m0, int n_out, int chunk, int tid) {
    const size_t c_off = size_t(chunk) * 272u;
    if constexpr (BM == 16 && TW == 1) {
        const int wr = tid >> 4;
        const int ws = tid & 15;
        const int gr = m0 + wr;
        const bool wok = (gr < n_out);
        const unsigned sm = unsigned(__cvta_generic_to_shared(&sw_slot[wr][ws * 16]));
        const uint8_t* src = wok ? (weights + size_t(gr) * w_rbytes + c_off + size_t(ws) * 16u) : weights;
        const int wz = wok ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(sm), "l"(src), "r"(wz) : "memory");
        if (tid < 16) {
            const int gr16 = m0 + tid;
            const bool wok16 = (gr16 < n_out);
            const unsigned sm16 = unsigned(__cvta_generic_to_shared(&sw_slot[tid][256]));
            const uint8_t* src16 = wok16 ? (weights + size_t(gr16) * w_rbytes + c_off + 256u) : weights;
            const int wz16 = wok16 ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm16), "l"(src16), "r"(wz16) : "memory");
        }
    } else if constexpr (BM == 16 && TW == 2) {
        if (tid < 272) {
            const bool tail = (tid >= 256);
            const int wr = tail ? (tid - 256) : (tid >> 4);
            const int ws = tail ? 16 : (tid & 15);
            const int gr = m0 + wr;
            const bool wok = (gr < n_out);
            const unsigned sm = unsigned(__cvta_generic_to_shared(&sw_slot[wr][ws * 16]));
            const uint8_t* src = wok ? (weights + size_t(gr) * w_rbytes + c_off + size_t(ws) * 16u) : weights;
            const int wz = wok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(wz) : "memory");
        }
    } else {
        // BM == 8 (256 or 512 threads): 8 * 17 = 136 transfers, <= 1 per thread, zero division
        if (tid < 136) {
            const bool tail = (tid >= 128);
            const int wr = tail ? (tid - 128) : (tid >> 4);
            const int ws = tail ? 16 : (tid & 15);
            const int gr = m0 + wr;
            const bool wok = (gr < n_out);
            const unsigned sm = unsigned(__cvta_generic_to_shared(&sw_slot[wr][ws * 16]));
            const uint8_t* src = wok ? (weights + size_t(gr) * w_rbytes + c_off + size_t(ws) * 16u) : weights;
            const int wz = wok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(wz) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Zero-division warp-coalesced activation staging with transposed __half s_dx[3][8][BN].
// Each warp stages one token tk = warp (8 tokens for TW=1, 16 for TW=2), 4 lanes per Q81Block.
template<int BN>
__device__ __forceinline__ void q8_v2_ring3_stage_x(
    int8_t (&s_xq_slot)[BN][272],
    __half (&s_dx_slot)[8][BN],
    const Q81Block* STRATA_PDL_RESTRICT xq,
    int nb32, int T, int chunk, int warp, int lane) {
    const int tk = warp;
    const int b = lane >> 2;
    const int ql = lane & 3;
    uint2* dst2 = reinterpret_cast<uint2*>(&s_xq_slot[tk][b * 32 + ql * 8]);
    if (tk < T) {
        const Q81Block& blk = xq[size_t(tk) * size_t(nb32) + size_t(chunk * 8 + b)];
        const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
        *dst2 = make_uint2(s32[ql * 2], s32[ql * 2 + 1]);
        if (ql == 0) {
            s_dx_slot[b][tk] = __low2half(blk.ds);
        }
    } else {
        *dst2 = make_uint2(0u, 0u);
        if (ql == 0) {
            s_dx_slot[b][tk] = __float2half(0.0f);
        }
    }
}
#endif

// Opt-in 3-stage cp.async.cg single-barrier ring + zero-div + transposed half2 dx kernel
// (STRATA_Q8_TC_V2_RING3=1|2|3). Strictly 0-ULP bit-identical (memcmp == 0) to baseline.
template<int BM, int TW>
__global__ void __launch_bounds__(
    q8_tc_exact_v2::Layout<BM, TW>::kThreads,
    (TW == 2) ? 2 : ((BM == 16) ? 3 : 4))
q8_0_tc_exact_v2_ring3_kernel(const uint8_t* __restrict__ w0, float* y0, int n0, int b0,
                              const uint8_t* __restrict__ w1, float* y1, int n1, int b1,
                              const uint8_t* __restrict__ w2, float* y2, int n2,
                              const Q81Block* xq_,
                              int n_in,
                              int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace q8_tc_exact_v2;
    using L = Layout<BM, TW>;
    constexpr int BN = L::kTileCols;
    constexpr int kNR = (BM == 16) ? 4 : 2;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kw = warp & 7;
    const int tw = (TW == 2) ? (warp >> 3) : 0;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int bxi = int(blockIdx.x);
    const uint8_t* __restrict__ weights = w0;
    float* y_ = y0;
    int n_out = n0;
    int m0 = bxi * BM;
    if (bxi >= b1) {
        weights = w2;
        y_ = y2;
        n_out = n2;
        m0 = (bxi - b1) * BM;
    } else if (bxi >= b0) {
        weights = w1;
        y_ = y1;
        n_out = n1;
        m0 = (bxi - b0) * BM;
    }

    const int chunks = n_in / kSubChunkElems;
    const int nb32 = chunks * 8;
    const size_t w_rbytes = size_t(chunks) * size_t(kSubChunkWBytes);

    __shared__ union {
        struct {
            alignas(16) uint8_t sw[3][BM][272];
            alignas(16) int8_t sxq[3][BN][272];
            alignas(16) __half sdx[3][8][BN];
        } st;
        alignas(16) float red[8][4][BN][BM];
        alignas(16) float full_red[8][4][BN * BM];
    } u;
    static_assert(sizeof(u) <= 32768u, "q8_0_tc_exact_v2_ring3_kernel SMEM must stay <= 32 KiB");

    auto advance_wc = [&](int& w, int& c) -> bool {
        if (c + 4 < chunks) {
            c += 4;
            return true;
        }
        ++w;
        if (w < 4 && w < chunks) {
            c = w;
            return true;
        }
        return false;
    };

    // PDL: prefetch first 2 weight chunks of stock order before waiting on activations.
    int w_pf = 0, c_pf = 0;
    const int c0 = c_pf;
    q8_v2_ring3_stage_w<BM, TW>(u.st.sw[0], weights, w_rbytes, m0, n_out, c0, tid);
    bool pf_ok = advance_wc(w_pf, c_pf);
    const int c1 = pf_ok ? c_pf : -1;
    if (pf_ok) {
        q8_v2_ring3_stage_w<BM, TW>(u.st.sw[1], weights, w_rbytes, m0, n_out, c1, tid);
        pf_ok = advance_wc(w_pf, c_pf);
    }

    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;
    q8_v2_ring3_stage_x<BN>(u.st.sxq[0], u.st.sdx[0], xq, nb32, T, c0, warp, lane);
    if (c1 >= 0) {
        q8_v2_ring3_stage_x<BN>(u.st.sxq[1], u.st.sdx[1], xq, nb32, T, c1, warp, lane);
    }

    const bool v0 = (m0 + g) < n_out;
    const bool v1 = (BM == 16) ? ((m0 + 8 + g) < n_out) : false;
    const int t0 = tw * 8 + 2 * tig;
    const int t1 = t0 + 1;
    const int tg = tw * 8 + g;
    const bool odd_kw = (kw & 1) != 0;

    float sum_w[4][kNR] = {};
    float tmp_w[4][kNR] = {};

    auto eval_slot = [&](int slot) {
        const uint8_t* const blk0 = u.st.sw[slot][g] + kw * kBlockWBytes;
        const float dw0 = v0 ? q8_v2_smem_fp16(blk0) : 0.0f;
        const half2 hdx = *reinterpret_cast<const half2*>(&u.st.sdx[slot][kw][t0]);
        const float dx0 = __low2float(hdx);
        const float dx1 = __high2float(hdx);
        const float sc0 = dw0 * dx0;
        const float sc1 = dw0 * dx1;

        if constexpr (BM == 16) {
            const uint8_t* const blk1 = u.st.sw[slot][g + 8] + kw * kBlockWBytes;
            const float dw1 = v1 ? q8_v2_smem_fp16(blk1) : 0.0f;
            const float sc2 = dw1 * dx0;
            const float sc3 = dw1 * dx1;

            // Half 0: qs[0..15] -> exact 8-elem sub-dots t = 0 and t = 1
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 2 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, tig))
                                       : 0u;
                const uint32_t a1 = v1 ? (odd_kw ? q8_v2_ld32_odd(blk1, 2 + tig * 4)
                                                 : q8_v2_ld32_even(blk1, tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    &u.st.sxq[slot][tg][kw * 32 + tig * 4]);
                int32_t d[4];
                q8_v2_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[0][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[0][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[0][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[0][3] += sc3 * i2f_small(d[3] + kI2fMagic);

                q8_v2_mma_m16n8k16_z(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[1][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[1][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[1][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[1][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
            // Half 1: qs[16..31] -> exact 8-elem sub-dots t = 2 and t = 3
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 18 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, 4 + tig))
                                       : 0u;
                const uint32_t a1 = v1 ? (odd_kw ? q8_v2_ld32_odd(blk1, 18 + tig * 4)
                                                 : q8_v2_ld32_even(blk1, 4 + tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    &u.st.sxq[slot][tg][kw * 32 + 16 + tig * 4]);
                int32_t d[4];
                q8_v2_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[2][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[2][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[2][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[2][3] += sc3 * i2f_small(d[3] + kI2fMagic);

                q8_v2_mma_m16n8k16_z(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[3][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[3][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[3][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[3][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
        } else {
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 2 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    &u.st.sxq[slot][tg][kw * 32 + tig * 4]);
                int32_t d[2];
                q8_v2_mma_m8n8k16_z(d, tig < 2 ? a0 : 0u, b0);
                tmp_w[0][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[0][1] += sc1 * i2f_small(d[1] + kI2fMagic);

                q8_v2_mma_m8n8k16_z(d, tig >= 2 ? a0 : 0u, b0);
                tmp_w[1][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[1][1] += sc1 * i2f_small(d[1] + kI2fMagic);
            }
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 18 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, 4 + tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    &u.st.sxq[slot][tg][kw * 32 + 16 + tig * 4]);
                int32_t d[2];
                q8_v2_mma_m8n8k16_z(d, tig < 2 ? a0 : 0u, b0);
                tmp_w[2][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[2][1] += sc1 * i2f_small(d[1] + kI2fMagic);

                q8_v2_mma_m8n8k16_z(d, tig >= 2 ? a0 : 0u, b0);
                tmp_w[3][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[3][1] += sc1 * i2f_small(d[1] + kI2fMagic);
            }
        }
    };

    int w_cur = 0, c_cur = 0;
    int slot = 0;

#pragma unroll 1
    for (int step = 0; step < chunks; ++step) {
        if (step + 1 < chunks) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (pf_ok) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            q8_v2_ring3_stage_w<BM, TW>(u.st.sw[nslot], weights, w_rbytes, m0, n_out, c_pf, tid);
            q8_v2_ring3_stage_x<BN>(u.st.sxq[nslot], u.st.sdx[nslot], xq, nb32, T, c_pf, warp, lane);
            pf_ok = advance_wc(w_pf, c_pf);
        }

        if (c_cur < 4) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int r = 0; r < kNR; ++r) tmp_w[t][r] = 0.0f;
            }
        }

        eval_slot(slot);

        if (c_cur + 4 >= chunks) {
            if (w_cur == 0) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int r = 0; r < kNR; ++r) sum_w[t][r] = tmp_w[t][r];
                }
            } else {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int r = 0; r < kNR; ++r) sum_w[t][r] += tmp_w[t][r];
                }
            }
        }

        (void) advance_wc(w_cur, c_cur);
        slot = (slot == 2) ? 0 : (slot + 1);
    }

    // All warps finish reading u.st before epilogue writes into u.red / u.full_red.
    __syncthreads();

    if (chunks < 4) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int r = 0; r < kNR; ++r) sum_w[t][r] += 0.0f;
        }
    }

    if constexpr (BM == 16 && TW == 2) {
        const int offset = (16 * t0 + g) ^ (tig << 3);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            u.full_red[kw][t][offset]      = sum_w[t][0];
            u.full_red[kw][t][offset ^ 16] = sum_w[t][1];
            u.full_red[kw][t][offset ^ 8]  = sum_w[t][2];
            u.full_red[kw][t][offset ^ 24] = sum_w[t][3];
        }
        __syncthreads();
        const int row = m0 + (tid & 15);
        const int col = tid >> 4;
        if (tid < 256 && col < T && row < n_out) {
            const int addr = tid ^ ((col & 6) << 2);
            float c[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                c[t] = ((u.full_red[0][t][addr] + u.full_red[4][t][addr]) +
                        (u.full_red[2][t][addr] + u.full_red[6][t][addr])) +
                       ((u.full_red[1][t][addr] + u.full_red[5][t][addr]) +
                        (u.full_red[3][t][addr] + u.full_red[7][t][addr]));
            }
            y[size_t(col) * size_t(n_out) + size_t(row)] = (c[0] + c[2]) + (c[1] + c[3]);
        }
    } else {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            u.red[kw][t][t0][g] = sum_w[t][0];
            u.red[kw][t][t1][g] = sum_w[t][1];
            if constexpr (BM == 16) {
                u.red[kw][t][t0][g + 8] = sum_w[t][2];
                u.red[kw][t][t1][g + 8] = sum_w[t][3];
            }
        }
        __syncthreads();

        constexpr int kEpiThreads = BN * BM;
        if (tid < kEpiThreads) {
            const int erow = tid & (BM - 1);
            const int ecol = tid >> ((BM == 16) ? 4 : 3);
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                float c[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    c[t] = ((u.red[0][t][ecol][erow] + u.red[4][t][ecol][erow]) +
                            (u.red[2][t][ecol][erow] + u.red[6][t][ecol][erow])) +
                           ((u.red[1][t][ecol][erow] + u.red[5][t][ecol][erow]) +
                            (u.red[3][t][ecol][erow] + u.red[7][t][ecol][erow]));
                }
                y[size_t(ecol) * size_t(n_out) + size_t(row)] = (c[0] + c[2]) + (c[1] + c[3]);
            }
        }
    }
#else
    (void) w0; (void) y0; (void) n0; (void) b0;
    (void) w1; (void) y1; (void) n1; (void) b1;
    (void) w2; (void) y2; (void) n2;
    (void) xq_; (void) n_in; (void) T;
#endif
}

// Opt-in exact 0-ULP 4-slice Split-K Stage 1 (grid.y == 4 warp-slices w = 0..3, chunks >= 8).
// Uses only tmp_w (no sum_w -> half accumulator regs, STACK:0 LOCAL:0) and zero-bank-conflict
// XOR-swizzled SMEM epilogue for 128B coalesced stores into L2-resident scratch `part`.
template<int BM, int TW>
__global__ void __launch_bounds__(
    q8_tc_exact_v2::Layout<BM, TW>::kThreads,
    (TW == 2) ? 2 : ((BM == 16) ? 3 : 4))
q8_0_tc_exact_v2_splitk_s1_kernel(const uint8_t* __restrict__ w0, int n0, int b0,
                                  const uint8_t* __restrict__ w1, int n1, int b1,
                                  const uint8_t* __restrict__ w2, int n2,
                                  const Q81Block* xq_,
                                  float* part_,
                                  int n_in,
                                  int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace q8_tc_exact_v2;
    using L = Layout<BM, TW>;
    constexpr int BN = L::kTileCols;
    constexpr int kNR = (BM == 16) ? 4 : 2;
    constexpr int kWarps = L::kThreads / 32;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kw = warp & 7;
    const int tw = (TW == 2) ? (warp >> 3) : 0;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int bxi = int(blockIdx.x);
    const int w_slice = int(blockIdx.y);  // 0..3 -> exact stock warp-slice w
    const uint8_t* __restrict__ weights = w0;
    int n_out = n0;
    int m0 = bxi * BM;
    int row_off = 0;
    if (bxi >= b1) {
        weights = w2;
        n_out = n2;
        m0 = (bxi - b1) * BM;
        row_off = n0 + n1;
    } else if (bxi >= b0) {
        weights = w1;
        n_out = n1;
        m0 = (bxi - b0) * BM;
        row_off = n0;
    }
    const int total_out = n0 + n1 + n2;

    const int chunks = n_in / kSubChunkElems;
    const int nb32 = chunks * 8;
    const size_t w_rbytes = size_t(chunks) * size_t(kSubChunkWBytes);
    const int n_w = (chunks - 1 - w_slice) / 4 + 1;  // >= 2 since launcher requires chunks >= 8

    __shared__ union {
        struct {
            alignas(16) uint8_t sw[3][BM][272];
            alignas(16) int8_t sxq[3][BN][272];
            alignas(16) __half sdx[3][8][BN];
        } st;
        alignas(16) float epi[BN][BM][32];
    } u;
    static_assert(sizeof(u) <= 32768u, "q8_0_tc_exact_v2_splitk_s1_kernel SMEM must stay <= 32 KiB");

    q8_v2_ring3_stage_w<BM, TW>(u.st.sw[0], weights, w_rbytes, m0, n_out, w_slice, tid);
    q8_v2_ring3_stage_w<BM, TW>(u.st.sw[1], weights, w_rbytes, m0, n_out, w_slice + 4, tid);

    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT part = part_;
    q8_v2_ring3_stage_x<BN>(u.st.sxq[0], u.st.sdx[0], xq, nb32, T, w_slice, warp, lane);
    q8_v2_ring3_stage_x<BN>(u.st.sxq[1], u.st.sdx[1], xq, nb32, T, w_slice + 4, warp, lane);

    const bool v0 = (m0 + g) < n_out;
    const bool v1 = (BM == 16) ? ((m0 + 8 + g) < n_out) : false;
    const int t0 = tw * 8 + 2 * tig;
    const int t1 = t0 + 1;
    const int tg = tw * 8 + g;
    const bool odd_kw = (kw & 1) != 0;

    float tmp_w[4][kNR] = {};
    int slot = 0;

#pragma unroll 1
    for (int step = 0; step < n_w; ++step) {
        if (step + 1 < n_w) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (step + 2 < n_w) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            const int pf_c = w_slice + 4 * (step + 2);
            q8_v2_ring3_stage_w<BM, TW>(u.st.sw[nslot], weights, w_rbytes, m0, n_out, pf_c, tid);
            q8_v2_ring3_stage_x<BN>(u.st.sxq[nslot], u.st.sdx[nslot], xq, nb32, T, pf_c, warp, lane);
        }

        const uint8_t* const blk0 = u.st.sw[slot][g] + kw * kBlockWBytes;
        const float dw0 = v0 ? q8_v2_smem_fp16(blk0) : 0.0f;
        const half2 hdx = *reinterpret_cast<const half2*>(&u.st.sdx[slot][kw][t0]);
        const float dx0 = __low2float(hdx);
        const float dx1 = __high2float(hdx);
        const float sc0 = dw0 * dx0;
        const float sc1 = dw0 * dx1;

        if constexpr (BM == 16) {
            const uint8_t* const blk1 = u.st.sw[slot][g + 8] + kw * kBlockWBytes;
            const float dw1 = v1 ? q8_v2_smem_fp16(blk1) : 0.0f;
            const float sc2 = dw1 * dx0;
            const float sc3 = dw1 * dx1;

            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 2 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, tig))
                                       : 0u;
                const uint32_t a1 = v1 ? (odd_kw ? q8_v2_ld32_odd(blk1, 2 + tig * 4)
                                                 : q8_v2_ld32_even(blk1, tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    &u.st.sxq[slot][tg][kw * 32 + tig * 4]);
                int32_t d[4];
                q8_v2_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[0][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[0][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[0][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[0][3] += sc3 * i2f_small(d[3] + kI2fMagic);

                q8_v2_mma_m16n8k16_z(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[1][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[1][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[1][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[1][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 18 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, 4 + tig))
                                       : 0u;
                const uint32_t a1 = v1 ? (odd_kw ? q8_v2_ld32_odd(blk1, 18 + tig * 4)
                                                 : q8_v2_ld32_even(blk1, 4 + tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    &u.st.sxq[slot][tg][kw * 32 + 16 + tig * 4]);
                int32_t d[4];
                q8_v2_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[2][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[2][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[2][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[2][3] += sc3 * i2f_small(d[3] + kI2fMagic);

                q8_v2_mma_m16n8k16_z(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[3][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[3][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[3][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[3][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
        } else {
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 2 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    &u.st.sxq[slot][tg][kw * 32 + tig * 4]);
                int32_t d[2];
                q8_v2_mma_m8n8k16_z(d, tig < 2 ? a0 : 0u, b0);
                tmp_w[0][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[0][1] += sc1 * i2f_small(d[1] + kI2fMagic);

                q8_v2_mma_m8n8k16_z(d, tig >= 2 ? a0 : 0u, b0);
                tmp_w[1][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[1][1] += sc1 * i2f_small(d[1] + kI2fMagic);
            }
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 18 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, 4 + tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    &u.st.sxq[slot][tg][kw * 32 + 16 + tig * 4]);
                int32_t d[2];
                q8_v2_mma_m8n8k16_z(d, tig < 2 ? a0 : 0u, b0);
                tmp_w[2][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[2][1] += sc1 * i2f_small(d[1] + kI2fMagic);

                q8_v2_mma_m8n8k16_z(d, tig >= 2 ? a0 : 0u, b0);
                tmp_w[3][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[3][1] += sc1 * i2f_small(d[1] + kI2fMagic);
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }

    __syncthreads();

    // Bank-conflict-free XOR-swizzled scatter into u.epi[BN][BM][32].
    // For all 4 outputs of lane = (g<<2)|tig, key(ecol, erow) == ((erow&7)<<2)|((ecol&7)>>1) == lane.
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int swz = (kw * 4 + t) ^ lane;
        u.epi[t0][g][swz] = tmp_w[t][0];
        u.epi[t1][g][swz] = tmp_w[t][1];
        if constexpr (BM == 16) {
            u.epi[t0][g + 8][swz] = tmp_w[t][2];
            u.epi[t1][g + 8][swz] = tmp_w[t][3];
        }
    }
    __syncthreads();

    // Coalesced 128B global stores (1 warp = 32 lanes per (ecol, erow)).
    for (int idx = warp; idx < BN * BM; idx += kWarps) {
        const int erow = idx & (BM - 1);
        const int ecol = idx >> ((BM == 16) ? 4 : 3);
        const int local_row = m0 + erow;
        if (ecol < T && local_row < n_out) {
            const int g_row = row_off + local_row;
            const int key = ((erow & 7) << 2) | ((ecol & 7) >> 1);
            const float val = u.epi[ecol][erow][lane ^ key];
            part[((size_t(ecol) * size_t(total_out) + size_t(g_row)) * 4u + size_t(w_slice)) * 32u + size_t(lane)] = val;
        }
    }
#else
    (void) w0; (void) n0; (void) b0;
    (void) w1; (void) n1; (void) b1;
    (void) w2; (void) n2;
    (void) xq_; (void) part_; (void) n_in; (void) T;
#endif
}

// Exact 0-ULP 4-slice Split-K Stage 2 fold: per-lane (((w0+w1)+w2)+w3) then exact 32-lane warp_sum.
// Grid: dim3((total_out + 7) / 8, T), Block: 256 (8 warps, 0 division, 0 SMEM, STACK:0 LOCAL:0).
__global__ void __launch_bounds__(256, 4)
q8_0_tc_exact_v2_splitk_s2_kernel(const float* part_,
                                  float* y0_, int n0,
                                  float* y1_, int n1,
                                  float* y2_, int n2,
                                  int total_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();
    const float* STRATA_PDL_RESTRICT part = part_;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int g_row = int(blockIdx.x) * 8 + warp;
    const int col = int(blockIdx.y);
    if (g_row >= total_out) return;

    const size_t base = (size_t(col) * size_t(total_out) + size_t(g_row)) * 128u + size_t(lane);
    const float v0 = part[base + 0u];
    const float v1 = part[base + 32u];
    const float v2 = part[base + 64u];
    const float v3 = part[base + 96u];
    float s = ((v0 + v1) + v2) + v3;
    s = warp_sum(s);
    if (lane == 0) {
        if (g_row >= n0 + n1) {
            float* STRATA_PDL_RESTRICT y2 = y2_;
            y2[size_t(col) * size_t(n2) + size_t(g_row - (n0 + n1))] = s;
        } else if (g_row >= n0) {
            float* STRATA_PDL_RESTRICT y1 = y1_;
            y1[size_t(col) * size_t(n1) + size_t(g_row - n0)] = s;
        } else {
            float* STRATA_PDL_RESTRICT y0 = y0_;
            y0[size_t(col) * size_t(n0) + size_t(g_row)] = s;
        }
    }
#else
    (void) part_; (void) y0_; (void) n0; (void) y1_; (void) n1; (void) y2_; (void) n2; (void) total_out;
#endif
}

// Per-device CUDA-Graph-safe scratch allocator for exact 4-slice Split-K (allocated outside capture).
static float* q8_v2_splitk_scratch(int dev, size_t need_bytes, cudaStream_t stream) {
    if (dev < 0 || dev >= 64 || need_bytes == 0u) return nullptr;
    struct DevBuf {
        std::atomic<float*> ptr{nullptr};
        std::atomic<size_t> cap{0};
    };
    static DevBuf bufs[64];
    size_t cur_cap = bufs[dev].cap.load(std::memory_order_acquire);
    if (cur_cap >= need_bytes) {
        return bufs[dev].ptr.load(std::memory_order_relaxed);
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return nullptr;
    }
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    cur_cap = bufs[dev].cap.load(std::memory_order_acquire);
    if (cur_cap >= need_bytes) {
        return bufs[dev].ptr.load(std::memory_order_relaxed);
    }
    // Allocate upfront to max cap for the configured ring3 mode so we never reallocate during capture.
    const int r3 = q8_tc_exact_v2_ring3_mode();
    const size_t max_rows = (r3 == 3) ? 2048u : 1024u;
    const size_t max_cols = size_t(MAX_NCOLS < 16 ? MAX_NCOLS : 16);
    const size_t alloc_bytes = std::max(need_bytes, max_rows * max_cols * 128u * sizeof(float));
    float* p = nullptr;
    if (cudaMalloc(&p, alloc_bytes) != cudaSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return nullptr;
    }
    bufs[dev].ptr.store(p, std::memory_order_relaxed);
    bufs[dev].cap.store(alloc_bytes, std::memory_order_release);
    return p;
}

// Plain y0/y1/y2/xq_ pointer parameters for PDL (pdl.hpp: STRATA_PDL_RESTRICT bound after pdl_wait()).
template<int BM, int TW, int ExactK = 0>
__global__ void __launch_bounds__(
    q8_tc_exact_v2::Layout<BM, TW>::kThreads,
    (TW == 2) ? 2 : ((BM == 16) ? 3 : 4))
q8_0_tc_exact_v2_kernel(const uint8_t* __restrict__ w0, float* y0, int n0, int b0,
                        const uint8_t* __restrict__ w1, float* y1, int n1, int b1,
                        const uint8_t* __restrict__ w2, float* y2, int n2,
                        const Q81Block* xq_,
                        int n_in,
                        int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace q8_tc_exact_v2;
    using L = Layout<BM, TW>;
    constexpr int kNR = (BM == 16) ? 4 : 2;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kw = warp & 7;                  // 0..7 -> exact Q8_0 block within 256-elem sub-chunk
    const int tw = (TW == 2) ? (warp >> 3) : 0;  // 0 (TW=1) or 0..1 (TW=2)
    const int g = lane >> 2;                  // 0..7 -> MMA groupID (row within 8-row half)
    const int tig = lane & 3;                 // 0..3 -> MMA threadID_in_group

    // Scalar-arg multi-matrix CTA routing (100% CTA-uniform, 0 spill)
    const int bxi = int(blockIdx.x);
    const uint8_t* __restrict__ weights = w0;
    float* y_ = y0;
    int n_out = n0;
    int m0 = bxi * BM;
    if (bxi >= b1) {
        weights = w2;
        y_ = y2;
        n_out = n2;
        m0 = (bxi - b1) * BM;
    } else if (bxi >= b0) {
        weights = w1;
        y_ = y1;
        n_out = n1;
        m0 = (bxi - b0) * BM;
    }

    static_assert(ExactK == 0 || (BM == 16 && TW == 2 && (ExactK == 2048 || ExactK == 4096 || ExactK == 8192)));
    constexpr bool full = ExactK != 0;
    const int chunks = (full ? ExactK : n_in) / kSubChunkElems;
    const size_t w_rbytes = size_t(chunks) * size_t(kSubChunkWBytes);
    const size_t x_rbytes = size_t(chunks) * size_t(kSubChunkXBytes);

    __shared__ union {
        struct {
            alignas(16) uint8_t sw[2][kSubChunksPerStage][BM][kSmemWStride];
            alignas(16) uint8_t sx[2][kSubChunksPerStage][L::kTileCols][kSmemXStride];
        } st;
        alignas(16) float red[8][L::kRedSlices][L::kTileCols][BM];
        alignas(16) float full_red[8][4][L::kTileCols * BM];
    } u;
    static_assert(sizeof(u) == L::kSmemBytes);

    // Weight cp.async.cg staging (1 transfer per thread for BM=8 or TW=2; 1-2 for BM=16 TW=1)
    auto stage_w_sub = [&](int chunk, int slot, int sub) {
        if constexpr (L::kStageWTransfers <= L::kThreads) {
            if (tid < L::kStageWTransfers) {
                const int wr = tid / kSubChunkWU4;
                const int ws = tid - wr * kSubChunkWU4;
                const bool wok = full || (m0 + wr) < n_out;
                const unsigned sm = unsigned(__cvta_generic_to_shared(&u.st.sw[slot][sub][wr][ws * 16]));
                const uint8_t* src = wok
                    ? (weights + size_t(m0 + wr) * w_rbytes + size_t(chunk) * size_t(kSubChunkWBytes) + size_t(ws) * 16u)
                    : weights;
                const int wz = wok ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(sm), "l"(src), "r"(wz) : "memory");
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < L::kStageWTransfers; idx += L::kThreads) {
                const int wr = idx / kSubChunkWU4;
                const int ws = idx - wr * kSubChunkWU4;
                const bool wok = (m0 + wr) < n_out;
                const unsigned sm = unsigned(__cvta_generic_to_shared(&u.st.sw[slot][sub][wr][ws * 16]));
                const uint8_t* src = wok
                    ? (weights + size_t(m0 + wr) * w_rbytes + size_t(chunk) * size_t(kSubChunkWBytes) + size_t(ws) * 16u)
                    : weights;
                const int wz = wok ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(sm), "l"(src), "r"(wz) : "memory");
            }
        }
    };

    // PDL: prefetch stage-0 weights before waiting on upstream activation producer.
    const StageSpec st0 = stage_spec(0, 0, chunks);
    stage_w_sub(st0.chunk0, 0, 0);
    if (st0.chunk1 >= 0) stage_w_sub(st0.chunk1, 0, 1);

    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;
    const uint8_t* const x_bytes = reinterpret_cast<const uint8_t*>(xq);

    const int x_idx = tid - L::kStageXBaseTid;
    const int x_tk = (tid >= L::kStageXBaseTid) ? (x_idx / kSubChunkXU4) : 0;
    const int x_seg = (tid >= L::kStageXBaseTid) ? (x_idx - x_tk * kSubChunkXU4) : 0;
    const bool x_ok = (tid >= L::kStageXBaseTid) && (full || x_tk < T);
    const uint8_t* const x_base =
        x_ok ? (x_bytes + size_t(x_tk) * x_rbytes + size_t(x_seg) * 16u) : x_bytes;
    const int x_z = x_ok ? 16 : 0;

    auto stage_x_sub = [&](int chunk, int slot, int sub) {
        if (tid >= L::kStageXBaseTid) {
            const unsigned sm = unsigned(__cvta_generic_to_shared(&u.st.sx[slot][sub][x_tk][x_seg * 16]));
            const uint8_t* src = x_ok ? (x_base + size_t(chunk) * size_t(kSubChunkXBytes)) : x_bytes;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(x_z) : "memory");
        }
    };

    stage_x_sub(st0.chunk0, 0, 0);
    if (st0.chunk1 >= 0) stage_x_sub(st0.chunk1, 0, 1);
    asm volatile("cp.async.commit_group;" ::: "memory");

    const bool v0 = full || (m0 + g) < n_out;
    const bool v1 = (BM == 16) ? (full || (m0 + 8 + g) < n_out) : false;
    const int t0 = tw * 8 + 2 * tig;
    const int t1 = t0 + 1;
    const bool vt0 = full || t0 < T;
    const bool vt1 = full || t1 < T;
    const int tg = tw * 8 + g;
    const bool odd_kw = (kw & 1) != 0;   // warp-uniform: odd kw has 4B-aligned qs

    float sum_w[4][kNR] = {};
    float tmp_w[4][kNR] = {};

    auto eval_sub = [&](int slot, int sub) {
        const uint8_t* const blk0 = u.st.sw[slot][sub][g] + kw * kBlockWBytes;
        const float dw0 = v0 ? q8_v2_smem_fp16(blk0) : 0.0f;
        const float dx0 = vt0 ? q8_v2_smem_fp16(u.st.sx[slot][sub][t0] + kw * kBlockXBytes) : 0.0f;
        const float dx1 = vt1 ? q8_v2_smem_fp16(u.st.sx[slot][sub][t1] + kw * kBlockXBytes) : 0.0f;
        const float sc0 = dw0 * dx0;
        const float sc1 = dw0 * dx1;

        if constexpr (BM == 16) {
            const uint8_t* const blk1 = u.st.sw[slot][sub][g + 8] + kw * kBlockWBytes;
            const float dw1 = v1 ? q8_v2_smem_fp16(blk1) : 0.0f;
            const float sc2 = dw1 * dx0;
            const float sc3 = dw1 * dx1;

            // Half 0: qs[0..15] -> exact 8-elem sub-dots t = 0 (qs[0..7]) and t = 1 (qs[8..15])
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 2 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, tig))
                                       : 0u;
                const uint32_t a1 = v1 ? (odd_kw ? q8_v2_ld32_odd(blk1, 2 + tig * 4)
                                                 : q8_v2_ld32_even(blk1, tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    u.st.sx[slot][sub][tg] + kw * kBlockXBytes + 4 + tig * 4);
                int32_t d[4];
                q8_v2_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[0][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[0][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[0][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[0][3] += sc3 * i2f_small(d[3] + kI2fMagic);

                q8_v2_mma_m16n8k16_z(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[1][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[1][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[1][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[1][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
            // Half 1: qs[16..31] -> exact 8-elem sub-dots t = 2 (qs[16..23]) and t = 3 (qs[24..31])
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 18 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, 4 + tig))
                                       : 0u;
                const uint32_t a1 = v1 ? (odd_kw ? q8_v2_ld32_odd(blk1, 18 + tig * 4)
                                                 : q8_v2_ld32_even(blk1, 4 + tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    u.st.sx[slot][sub][tg] + kw * kBlockXBytes + 20 + tig * 4);
                int32_t d[4];
                q8_v2_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[2][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[2][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[2][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[2][3] += sc3 * i2f_small(d[3] + kI2fMagic);

                q8_v2_mma_m16n8k16_z(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[3][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[3][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[3][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[3][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
        } else {
            // BM == 8: half accumulators, zero-C mma.m8n8k16_z (PTX 9.5)
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 2 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    u.st.sx[slot][sub][tg] + kw * kBlockXBytes + 4 + tig * 4);
                int32_t d[2];
                q8_v2_mma_m8n8k16_z(d, tig < 2 ? a0 : 0u, b0);
                tmp_w[0][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[0][1] += sc1 * i2f_small(d[1] + kI2fMagic);

                q8_v2_mma_m8n8k16_z(d, tig >= 2 ? a0 : 0u, b0);
                tmp_w[1][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[1][1] += sc1 * i2f_small(d[1] + kI2fMagic);
            }
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_v2_ld32_odd(blk0, 18 + tig * 4)
                                                 : q8_v2_ld32_even(blk0, 4 + tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    u.st.sx[slot][sub][tg] + kw * kBlockXBytes + 20 + tig * 4);
                int32_t d[2];
                q8_v2_mma_m8n8k16_z(d, tig < 2 ? a0 : 0u, b0);
                tmp_w[2][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[2][1] += sc1 * i2f_small(d[1] + kI2fMagic);

                q8_v2_mma_m8n8k16_z(d, tig >= 2 ? a0 : 0u, b0);
                tmp_w[3][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[3][1] += sc1 * i2f_small(d[1] + kI2fMagic);
            }
        }
    };

    int w_idx = 0;
    int it_idx = 0;
    int cur = 0;

#pragma unroll 1
    for (int step = 0;; ++step) {
        auto spec = [&](int idx) -> StageSpec {
            if constexpr (full) {
                constexpr int pairs = ExactK / 2048;
                const int w = idx / pairs;
                const int i = idx % pairs;
                const int c = w + 8 * i;
                return {w, w < 4 ? c : -1, c + 4, i == 0, i == pairs - 1};
            } else {
                return idx == step ? stage_spec(w_idx, it_idx, chunks) : next_stage_spec(w_idx, it_idx, chunks);
            }
        };
        const StageSpec si = spec(step);
        const StageSpec nxt = spec(step + 1);
        const bool has_nxt = (nxt.chunk0 >= 0);

        if (has_nxt) {
            stage_w_sub(nxt.chunk0, cur ^ 1, 0);
            stage_x_sub(nxt.chunk0, cur ^ 1, 0);
            if (nxt.chunk1 >= 0) {
                stage_w_sub(nxt.chunk1, cur ^ 1, 1);
                stage_x_sub(nxt.chunk1, cur ^ 1, 1);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (si.is_first) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int r = 0; r < kNR; ++r) tmp_w[t][r] = 0.0f;
            }
        }

        eval_sub(cur, 0);
        if (si.chunk1 >= 0) eval_sub(cur, 1);

        if (si.is_last) {
            if (si.w == 0) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int r = 0; r < kNR; ++r) sum_w[t][r] = tmp_w[t][r];
                }
            } else {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int r = 0; r < kNR; ++r) sum_w[t][r] += tmp_w[t][r];
                }
            }
        }

        // Ensures all warps finish reading u.st[cur] before the next iteration overwrites
        // u.st[cur] via cp.async.cg OR before epilogue writes into the u.red union.
        __syncthreads();

        if (!has_nxt) break;
        if (si.is_last) {
            ++w_idx;
            it_idx = 0;
        } else {
            it_idx += 2;
        }
        cur ^= 1;
    }

    // Signed-zero parity when chunks < 4 (stock adds +0.0f for empty warp-slices w in 1..3).
    if (chunks < 4) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int r = 0; r < kNR; ++r) sum_w[t][r] += 0.0f;
        }
    }

    // Exact XOR-butterfly tree reduction matching warp_sum / s26ts::tsum:
    //   c_t = ((red[0] + red[4]) + (red[2] + red[6])) + ((red[1] + red[5]) + (red[3] + red[7]))
    //   y   = (c_0 + c_2) + (c_1 + c_3)
    if constexpr (BM == 16 && TW == 2) {
        // Use 32 KiB of the 36 KiB staging union. Low five address bits
        // distinguish the four thread IDs within each MMA group on writes.
        // On reads this is a fixed XOR within each consecutive warp.
        const int offset = (16 * t0 + g) ^ (tig << 3);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            u.full_red[kw][t][offset]      = sum_w[t][0];
            u.full_red[kw][t][offset ^ 16] = sum_w[t][1];
            u.full_red[kw][t][offset ^ 8]  = sum_w[t][2];
            u.full_red[kw][t][offset ^ 24] = sum_w[t][3];
        }
        __syncthreads();
        const int row = m0 + (tid & 15);
        const int col = tid >> 4;
        if (tid < 256 && (full || (col < T && row < n_out))) {
            const int addr = tid ^ ((col & 6) << 2);
            float c[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                c[t] = ((u.full_red[0][t][addr] + u.full_red[4][t][addr]) +
                        (u.full_red[2][t][addr] + u.full_red[6][t][addr])) +
                       ((u.full_red[1][t][addr] + u.full_red[5][t][addr]) +
                        (u.full_red[3][t][addr] + u.full_red[7][t][addr]));
            }
            y[size_t(col)*size_t(n_out)+size_t(row)] = (c[0] + c[2]) + (c[1] + c[3]);
        }
    } else if constexpr (L::kSinglePassEpilogue) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            u.red[kw][t][t0][g] = sum_w[t][0];
            u.red[kw][t][t1][g] = sum_w[t][1];
            if constexpr (BM == 16) {
                u.red[kw][t][t0][g + 8] = sum_w[t][2];
                u.red[kw][t][t1][g + 8] = sum_w[t][3];
            }
        }
        __syncthreads();

        constexpr int kEpiThreads = L::kTileCols * BM;
        if (tid < kEpiThreads) {
            const int erow = tid & (BM - 1);
            const int ecol = tid >> ((BM == 16) ? 4 : 3);
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                float c[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    c[t] = ((u.red[0][t][ecol][erow] + u.red[4][t][ecol][erow]) +
                            (u.red[2][t][ecol][erow] + u.red[6][t][ecol][erow])) +
                           ((u.red[1][t][ecol][erow] + u.red[5][t][ecol][erow]) +
                            (u.red[3][t][ecol][erow] + u.red[7][t][ecol][erow]));
                }
                y[size_t(ecol) * size_t(n_out) + size_t(row)] = (c[0] + c[2]) + (c[1] + c[3]);
            }
        }
    } else {
        // BM == 16, TW == 2: 2-pass exact epilogue in u.red[8][2][16][16] (16 KiB <= 36 KiB)
        u.red[kw][0][t0][g]     = sum_w[0][0];
        u.red[kw][0][t1][g]     = sum_w[0][1];
        u.red[kw][0][t0][g + 8] = sum_w[0][2];
        u.red[kw][0][t1][g + 8] = sum_w[0][3];
        u.red[kw][1][t0][g]     = sum_w[2][0];
        u.red[kw][1][t1][g]     = sum_w[2][1];
        u.red[kw][1][t0][g + 8] = sum_w[2][2];
        u.red[kw][1][t1][g + 8] = sum_w[2][3];
        __syncthreads();

        float s02 = 0.0f;
        if (tid < 256) {
            const int erow = tid & 15;
            const int ecol = tid >> 4;
            const float c0 = ((u.red[0][0][ecol][erow] + u.red[4][0][ecol][erow]) +
                              (u.red[2][0][ecol][erow] + u.red[6][0][ecol][erow])) +
                             ((u.red[1][0][ecol][erow] + u.red[5][0][ecol][erow]) +
                              (u.red[3][0][ecol][erow] + u.red[7][0][ecol][erow]));
            const float c2 = ((u.red[0][1][ecol][erow] + u.red[4][1][ecol][erow]) +
                              (u.red[2][1][ecol][erow] + u.red[6][1][ecol][erow])) +
                             ((u.red[1][1][ecol][erow] + u.red[5][1][ecol][erow]) +
                              (u.red[3][1][ecol][erow] + u.red[7][1][ecol][erow]));
            s02 = c0 + c2;
        }
        __syncthreads();

        u.red[kw][0][t0][g]     = sum_w[1][0];
        u.red[kw][0][t1][g]     = sum_w[1][1];
        u.red[kw][0][t0][g + 8] = sum_w[1][2];
        u.red[kw][0][t1][g + 8] = sum_w[1][3];
        u.red[kw][1][t0][g]     = sum_w[3][0];
        u.red[kw][1][t1][g]     = sum_w[3][1];
        u.red[kw][1][t0][g + 8] = sum_w[3][2];
        u.red[kw][1][t1][g + 8] = sum_w[3][3];
        __syncthreads();

        if (tid < 256) {
            const int erow = tid & 15;
            const int ecol = tid >> 4;
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                const float c1 = ((u.red[0][0][ecol][erow] + u.red[4][0][ecol][erow]) +
                                  (u.red[2][0][ecol][erow] + u.red[6][0][ecol][erow])) +
                                 ((u.red[1][0][ecol][erow] + u.red[5][0][ecol][erow]) +
                                  (u.red[3][0][ecol][erow] + u.red[7][0][ecol][erow]));
                const float c3 = ((u.red[0][1][ecol][erow] + u.red[4][1][ecol][erow]) +
                                  (u.red[2][1][ecol][erow] + u.red[6][1][ecol][erow])) +
                                 ((u.red[1][1][ecol][erow] + u.red[5][1][ecol][erow]) +
                                  (u.red[3][1][ecol][erow] + u.red[7][1][ecol][erow]));
                y[size_t(ecol) * size_t(n_out) + size_t(row)] = s02 + (c1 + c3);
            }
        }
    }
#else
    (void) w0; (void) y0; (void) n0; (void) b0;
    (void) w1; (void) y1; (void) n1; (void) b1;
    (void) w2; (void) y2; (void) n2;
    (void) xq_; (void) n_in; (void) T;
#endif
}

// Opt-in observable-op parity (rel_err < 1e-6) 1x mma.m16n8k32 Q8_0 Tensor Core kernel
// (STRATA_Q8_TC_OP_M16N8K32=1: ncols=9..64, =2: ncols=1..64 via 32-col host chunking,
// 1/2/3-matrix fused, sm_80+, STACK:0 LOCAL:0).
// 256 threads (8 warps: kw=0..7), 3-stage single-barrier cp.async.cg ring, zero-div staging,
// transposed half2 dx, 0-way bank-conflict SMEM and XOR-swizzled epilogue.
template<int BM, int NTILES>
__global__ void __launch_bounds__(
    256,
    (NTILES == 4) ? 2 : ((NTILES == 2 && BM == 16) ? 3 : 4))
q8_0_tc_op_m16n8k32_kernel(const uint8_t* __restrict__ w0, float* y0, int n0, int b0,
                           const uint8_t* __restrict__ w1, float* y1, int n1, int b1,
                           const uint8_t* __restrict__ w2, float* y2, int n2,
                           const Q81Block* xq_,
                           int n_in,
                           int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(BM == 8 || BM == 16, "BM must be 8 or 16");
    static_assert(NTILES == 1 || NTILES == 2 || NTILES == 4, "NTILES must be 1, 2, or 4");
    constexpr int BN = NTILES * 8;
    constexpr int kDxStride = BN + 2;
    constexpr int kNR = (BM == 16) ? 4 : 2;
    constexpr int kEpiElems = BN * BM;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..7 -> Q8_0 block index kw inside 256-elem chunk
    const int lane = tid & 31;
    const int kw = warp;
    const int g = lane >> 2;     // 0..7 -> MMA groupID
    const int tig = lane & 3;    // 0..3 -> MMA threadID_in_group

    // Scalar-arg multi-matrix CTA routing (CTA-uniform, 0 spill)
    const int bxi = int(blockIdx.x);
    const uint8_t* __restrict__ weights = w0;
    float* y_ = y0;
    int n_out = n0;
    int m0 = bxi * BM;
    if (bxi >= b1) {
        weights = w2;
        y_ = y2;
        n_out = n2;
        m0 = (bxi - b1) * BM;
    } else if (bxi >= b0) {
        weights = w1;
        y_ = y1;
        n_out = n1;
        m0 = (bxi - b0) * BM;
    }

    const int chunks = n_in >> 8;
    const int nb32 = chunks << 3;
    const size_t w_rbytes = size_t(chunks) * 272u;

    __shared__ union {
        struct {
            alignas(16) uint8_t sw[3][BM][272];
            alignas(16) int8_t sxq[3][BN][272];
            alignas(16) __half sdx[3][8][kDxStride];
        } st;
        alignas(16) float red[8][kEpiElems];
    } u;
    static_assert(sizeof(u) <= 49152u, "q8_0_tc_op_m16n8k32_kernel SMEM must stay <= 48 KiB");

    // Precompute zero-division primary weight transfer coordinates & base pointer.
    int wr0 = 0;
    int ws0 = 0;
    bool w_ok0 = false;
    if constexpr (BM == 16) {
        wr0 = tid >> 4;
        ws0 = tid & 15;
        w_ok0 = (m0 + wr0) < n_out;
    } else {
        if (tid < 136) {
            const bool tail = (tid >= 128);
            wr0 = tail ? (tid - 128) : (tid >> 4);
            ws0 = tail ? 16 : (tid & 15);
            w_ok0 = (m0 + wr0) < n_out;
        }
    }
    const uint8_t* const w_base0 =
        w_ok0 ? (weights + size_t(m0 + wr0) * w_rbytes + size_t(ws0) * 16u) : weights;

    // PDL: prefetch chunks 0 & 1 weights + zero inactive token slots before pdl_wait().
    q8_op_stage_w<BM>(u.st.sw[0], w_base0, w_ok0, wr0, ws0, weights, w_rbytes, m0, n_out, 0, tid);
    if (chunks > 1) {
        q8_op_stage_w<BM>(u.st.sw[1], w_base0, w_ok0, wr0, ws0, weights, w_rbytes, m0, n_out, 1, tid);
    }
    q8_op_zero_inactive_x<NTILES, BN, kDxStride>(u.st.sxq, u.st.sdx, T, warp, lane);

    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;
    q8_op_stage_x<NTILES, BN, kDxStride>(u.st.sxq[0], u.st.sdx[0], xq, nb32, T, 0, warp, lane);
    if (chunks > 1) {
        q8_op_stage_x<NTILES, BN, kDxStride>(u.st.sxq[1], u.st.sdx[1], xq, nb32, T, 1, warp, lane);
    }

    const bool v0 = (m0 + g) < n_out;
    const bool v1 = (BM == 16) ? ((m0 + 8 + g) < n_out) : false;
    const bool odd_kw = (kw & 1) != 0;

    float acc[NTILES][kNR];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        if constexpr (BM == 16) {
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }
    }
    int slot = 0;

#pragma unroll 1
    for (int step = 0; step < chunks; ++step) {
        if (step + 1 < chunks) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (step + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            q8_op_stage_w<BM>(u.st.sw[nslot], w_base0, w_ok0, wr0, ws0, weights, w_rbytes, m0, n_out, step + 2, tid);
            q8_op_stage_x<NTILES, BN, kDxStride>(u.st.sxq[nslot], u.st.sdx[nslot], xq, nb32, T, step + 2, warp, lane);
        }

        // Load weight block once and reuse across all NTILES token tiles in registers.
        const uint8_t* const blk0 = u.st.sw[slot][g] + kw * 34;
        const float dw0 = v0 ? q8_v2_smem_fp16(blk0) : 0.0f;
        uint32_t a0 = 0u;
        uint32_t a2 = 0u;
        if (v0) {
            q8_op_load_a_pair(blk0, odd_kw, tig, a0, a2);
        }
        float dw1 = 0.0f;
        uint32_t a1 = 0u;
        uint32_t a3 = 0u;
        if constexpr (BM == 16) {
            const uint8_t* const blk1 = u.st.sw[slot][g + 8] + kw * 34;
            if (v1) {
                dw1 = q8_v2_smem_fp16(blk1);
                q8_op_load_a_pair(blk1, odd_kw, tig, a1, a3);
            }
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const int t0 = nt * 8 + 2 * tig;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.st.sxq[slot][tg][kw * 32 + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.st.sxq[slot][tg][kw * 32 + 16 + tig * 4]);
            const half2 hdx = *reinterpret_cast<const half2*>(&u.st.sdx[slot][kw][t0]);
            const float dx0 = __low2float(hdx);
            const float dx1 = __high2float(hdx);

            int32_t d[4];
            q8_op_mma_m16n8k32_z(d, a0, a1, a2, a3, b0, b1);

            acc[nt][0] = fmaf(dw0 * dx0, i2f_small(d[0] + kI2fMagic), acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx1, i2f_small(d[1] + kI2fMagic), acc[nt][1]);
            if constexpr (BM == 16) {
                acc[nt][2] = fmaf(dw1 * dx0, i2f_small(d[2] + kI2fMagic), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, i2f_small(d[3] + kI2fMagic), acc[nt][3]);
            }
        }

        slot = (slot == 2) ? 0 : (slot + 1);
    }

    // All warps finish reading u.st before epilogue writes into u.red.
    __syncthreads();

    if constexpr (BM == 16) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int offset = (16 * t0 + g) ^ (tig << 3);
            u.red[kw][offset]      = acc[nt][0];
            u.red[kw][offset ^ 16] = acc[nt][1];
            u.red[kw][offset ^ 8]  = acc[nt][2];
            u.red[kw][offset ^ 24] = acc[nt][3];
        }
        __syncthreads();
        if constexpr (kEpiElems <= 256) {
            if (tid < kEpiElems) {
                const int erow = tid & 15;
                const int ecol = tid >> 4;
                const int row = m0 + erow;
                if (ecol < T && row < n_out) {
                    const int addr = tid ^ ((ecol & 6) << 2);
                    const float s =
                        ((u.red[0][addr] + u.red[4][addr]) + (u.red[2][addr] + u.red[6][addr])) +
                        ((u.red[1][addr] + u.red[5][addr]) + (u.red[3][addr] + u.red[7][addr]));
                    y[size_t(ecol) * size_t(n_out) + size_t(row)] = s;
                }
            }
        } else {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int idx = tid + pass * 256;
                const int erow = idx & 15;
                const int ecol = idx >> 4;
                const int row = m0 + erow;
                if (ecol < T && row < n_out) {
                    const int addr = idx ^ ((ecol & 6) << 2);
                    const float s =
                        ((u.red[0][addr] + u.red[4][addr]) + (u.red[2][addr] + u.red[6][addr])) +
                        ((u.red[1][addr] + u.red[5][addr]) + (u.red[3][addr] + u.red[7][addr]));
                    y[size_t(ecol) * size_t(n_out) + size_t(row)] = s;
                }
            }
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int offset = (8 * t0 + g) ^ ((tig & 2) << 2);
            u.red[kw][offset]     = acc[nt][0];
            u.red[kw][offset ^ 8] = acc[nt][1];
        }
        __syncthreads();
        if (tid < kEpiElems) {
            const int erow = tid & 7;
            const int ecol = tid >> 3;
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                const int addr = tid ^ ((ecol & 4) << 1);
                const float s =
                    ((u.red[0][addr] + u.red[4][addr]) + (u.red[2][addr] + u.red[6][addr])) +
                    ((u.red[1][addr] + u.red[5][addr]) + (u.red[3][addr] + u.red[7][addr]));
                y[size_t(ecol) * size_t(n_out) + size_t(row)] = s;
            }
        }
    }
#else
    (void) w0; (void) y0; (void) n0; (void) b0;
    (void) w1; (void) y1; (void) n1; (void) b1;
    (void) w2; (void) y2; (void) n2;
    (void) xq_; (void) n_in; (void) T;
#endif
}

// Opt-in 0-ULP bit-exact 128-bit SoA dp4a multi-matrix Q8_0 kernel (STRATA_Q8_SOA_SM120=1|2|3,
// T = 1..4 [or 1..8 in mode=3 via 4-col passes], 1/2/3-matrix fused, sm_80+, STACK:0 LOCAL:0).
// 128 threads (4 warps = 4 rows/CTA): each warp reads 512 contiguous bytes (16 Q8_0 blocks)
// in ONE 100%-coalesced uint4 __ldcs load + 16 contiguous fp16 scales, overlaps both warp-pairs
// in flight for 2x weight MLP, and preserves the exact SmallTraits<Q80Block, 8> +
// native_mmvq_multi_kernel accumulation order and XOR-butterfly tree via warp-only shuffles
// (0 reduction SMEM, 0 reduction barriers).
template<int NCOLS>
__global__ void __launch_bounds__(128, 6)
q8_0_soa_dp4a_multi_kernel(
    const int8_t* __restrict__ qs0, const __half* __restrict__ d0, float* y0, int n0, int b0,
    const int8_t* __restrict__ qs1, const __half* __restrict__ d1, float* y1, int n1, int b1,
    const int8_t* __restrict__ qs2, const __half* __restrict__ d2, float* y2, int n2,
    const Q81Block* xq_,
    int n_in) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(NCOLS >= 1 && NCOLS <= 4, "q8_0_soa_dp4a_multi_kernel requires 1 <= NCOLS <= 4");
    constexpr int kRowsPerCta = 4;
    constexpr int kTileBlocks = 128;  // 4096 elems per tile (1 tile for all n_in <= 4096)

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;        // 0..3 -> row within CTA
    const int lane = tid & 31;        // 0..31 -> blk_in_16 = lane>>1, half_in_blk = lane&1
    const int blk_in_16 = lane >> 1;  // 0..15

    // Scalar-arg multi-matrix CTA routing (CTA-uniform, 0 spill)
    const int bxi = int(blockIdx.x);
    const int8_t* __restrict__ w_qs = qs0;
    const __half* __restrict__ w_d = d0;
    float* y_ = y0;
    int n_out = n0;
    int m0 = bxi * kRowsPerCta;
    if (bxi >= b1) {
        w_qs = qs2;
        w_d = d2;
        y_ = y2;
        n_out = n2;
        m0 = (bxi - b1) * kRowsPerCta;
    } else if (bxi >= b0) {
        w_qs = qs1;
        w_d = d1;
        y_ = y1;
        n_out = n1;
        m0 = (bxi - b0) * kRowsPerCta;
    }

    const int row = m0 + warp;
    const bool row_ok = (row < n_out);
    const int nb = n_in >> 5;
    const int tile_nb = (nb < kTileBlocks) ? nb : kTileBlocks;

    extern __shared__ uint4 soa_dp4a_smem[];
    uint4* const sx_u4 = soa_dp4a_smem;
    float* const sdx = reinterpret_cast<float*>(sx_u4 + size_t(NCOLS) * size_t(tile_nb) * 2u);

    const uint4* const wrow_u4 =
        row_ok ? reinterpret_cast<const uint4*>(w_qs + size_t(row) * size_t(n_in)) : nullptr;
    const uint16_t* const wrow_d_u16 =
        row_ok ? reinterpret_cast<const uint16_t*>(w_d + size_t(row) * size_t(nb)) : nullptr;

    // PDL: prefetch first 512B weight chunk (base=0, w_pair=0; strictly in bounds for n_in >= 512).
    uint4 w_pf = make_uint4(0u, 0u, 0u, 0u);
    float d_pf = 0.0f;
    if (row_ok) {
        w_pf = __ldcs(wrow_u4 + lane);
        d_pf = __half2float(__ushort_as_half(__ldcs(wrow_d_u16 + blk_in_16)));
    }

    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;

    float acc[2][2][NCOLS];
#pragma unroll
    for (int wp = 0; wp < 2; ++wp) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[wp][q][j] = 0.0f;
        }
    }

#pragma unroll 1
    for (int t_base = 0; t_base < nb; t_base += kTileBlocks) {
        const int t_len = (nb - t_base < kTileBlocks) ? (nb - t_base) : kTileBlocks;
        if (t_base > 0) __syncthreads();

        // Cooperative zero-division staging: 2 threads per Q81Block (128 threads cover 64 blocks = 2048 elems/pass).
        const int h = tid & 1;
        for (int blk0 = 0; blk0 < t_len; blk0 += 64) {
            const int lb = blk0 + (tid >> 1);
            if (lb < t_len) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const Q81Block& blk = xq[size_t(j) * size_t(nb) + size_t(t_base + lb)];
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs) + h * 4;
                    sx_u4[size_t(j) * size_t(tile_nb) * 2u + size_t(lb) * 2u + size_t(h)] =
                        make_uint4(s32[0], s32[1], s32[2], s32[3]);
                    if (h == 0) {
                        sdx[size_t(j) * size_t(tile_nb) + size_t(lb)] = __low2float(blk.ds);
                    }
                }
            }
        }
        __syncthreads();

        if (row_ok) {
            for (int lb = 0; lb < t_len; lb += 32) {
                const int base = t_base + lb;
                const int kbx0 = base + blk_in_16;
                const int kbx1 = base + 16 + blk_in_16;
                const bool ok0 = (kbx0 < nb);
                const bool ok1 = (kbx1 < nb);

                // Issue both 512B warp-pair streaming loads upfront so both bursts overlap in flight.
                const uint4 wv0 = ok0
                    ? ((base == 0) ? w_pf : __ldcs(wrow_u4 + size_t(base) * 2u + lane))
                    : make_uint4(0u, 0u, 0u, 0u);
                const float dw0 = ok0
                    ? ((base == 0) ? d_pf : __half2float(__ushort_as_half(__ldcs(wrow_d_u16 + kbx0))))
                    : 0.0f;
                const uint4 wv1 = ok1
                    ? __ldcs(wrow_u4 + size_t(base + 16) * 2u + lane)
                    : make_uint4(0u, 0u, 0u, 0u);
                const float dw1 = ok1
                    ? __half2float(__ushort_as_half(__ldcs(wrow_d_u16 + kbx1)))
                    : 0.0f;

                // w_pair = 0: blocks [base .. base+15] -> stock warp 0 (lane 0..15) and warp 1 (lane 16..31)
                if (ok0) {
                    const int x_u4_off = lb * 2 + lane;
                    const int x_d_off = lb + blk_in_16;
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const uint4 xv = sx_u4[size_t(j) * size_t(tile_nb) * 2u + size_t(x_u4_off)];
                        const float sc = dw0 * sdx[size_t(j) * size_t(tile_nb) + size_t(x_d_off)];
                        int s0 = STRATA_DP4A(int(wv0.x), int(xv.x), 0);
                        s0 = STRATA_DP4A(int(wv0.y), int(xv.y), s0);
                        acc[0][0][j] += sc * i2f_small(s0 + kI2fMagic);
                        int s1 = STRATA_DP4A(int(wv0.z), int(xv.z), 0);
                        s1 = STRATA_DP4A(int(wv0.w), int(xv.w), s1);
                        acc[0][1][j] += sc * i2f_small(s1 + kI2fMagic);
                    }
                }
                // w_pair = 1: blocks [base+16 .. base+31] -> stock warp 2 (lane 0..15) and warp 3 (lane 16..31)
                if (ok1) {
                    const int x_u4_off = (lb + 16) * 2 + lane;
                    const int x_d_off = lb + 16 + blk_in_16;
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const uint4 xv = sx_u4[size_t(j) * size_t(tile_nb) * 2u + size_t(x_u4_off)];
                        const float sc = dw1 * sdx[size_t(j) * size_t(tile_nb) + size_t(x_d_off)];
                        int s0 = STRATA_DP4A(int(wv1.x), int(xv.x), 0);
                        s0 = STRATA_DP4A(int(wv1.y), int(xv.y), s0);
                        acc[1][0][j] += sc * i2f_small(s0 + kI2fMagic);
                        int s1 = STRATA_DP4A(int(wv1.z), int(xv.z), 0);
                        s1 = STRATA_DP4A(int(wv1.w), int(xv.w), s1);
                        acc[1][1][j] += sc * i2f_small(s1 + kI2fMagic);
                    }
                }
            }
        }
    }

    // Exact 0-ULP cross-warp fold (((w0+w1)+w2)+w3) + XOR-butterfly tree (warp-uniform row_ok).
    if (row_ok) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float w0_0 = acc[0][0][j];
            const float w1_0 = __shfl_xor_sync(0xffffffffu, w0_0, 16);
            const float w2_0 = acc[1][0][j];
            const float w3_0 = __shfl_xor_sync(0xffffffffu, w2_0, 16);
            float s0 = ((w0_0 + w1_0) + w2_0) + w3_0;

            const float w0_1 = acc[0][1][j];
            const float w1_1 = __shfl_xor_sync(0xffffffffu, w0_1, 16);
            const float w2_1 = acc[1][1][j];
            const float w3_1 = __shfl_xor_sync(0xffffffffu, w2_1, 16);
            float s1 = ((w0_1 + w1_1) + w2_1) + w3_1;

            s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);

            if (lane == 0) {
                y[size_t(j) * size_t(n_out) + size_t(row)] = s0 + s1;
            }
        }
    }
#else
    (void) qs0; (void) d0; (void) y0; (void) n0; (void) b0;
    (void) qs1; (void) d1; (void) y1; (void) n1; (void) b1;
    (void) qs2; (void) d2; (void) y2; (void) n2;
    (void) xq_; (void) n_in;
#endif
}

// Opt-in 0-ULP bit-exact SoA INT8 Tensor Core multi-matrix Q8_0 kernel (STRATA_Q8_SOA_SM120=1,
// T = 5..8, 1/2/3-matrix fused, sm_80+, <= 20.3 KiB SMEM, STACK:0 LOCAL:0).
// Reuses q8_soa_stage_w<BM> (3-stage single-barrier cp.async.cg ring of contiguous 256B/row qs +
// 16B/row d, ZERO funnelshift, ZERO odd_kw branch) and preserves the EXACT SmallTraits<Q80Block, 8>
// + native_mmvq_multi_kernel FP32 accumulation order (bit_diff == 0, memcmp == 0):
//   - BM == 8  (total_out <= 2048, 13.6 KiB SMEM): 2x mma.m16n8k16 per 32-elem block by packing
//     both 8-elem sub-dots of each 16-elem half into rows 0..7 (tig<2) and rows 8..15 (tig>=2).
//   - BM == 16 (total_out >  2048, 20.3 KiB SMEM): 2x mma.m16n8k16 per 16-elem half (4 per block).
template<int BM>
__global__ void __launch_bounds__(256, (BM == 16) ? 3 : 4)
q8_0_soa_tc_exact_m16n8k16_multi_kernel(
    const int8_t* __restrict__ qs0, const __half* __restrict__ d0, float* y0, int n0, int b0,
    const int8_t* __restrict__ qs1, const __half* __restrict__ d1, float* y1, int n1, int b1,
    const int8_t* __restrict__ qs2, const __half* __restrict__ d2, float* y2, int n2,
    const Q81Block* xq_,
    int n_in,
    int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(BM == 8 || BM == 16, "BM must be 8 or 16");
    constexpr int BN = 8;
    constexpr int kDxStride = BN + 2;
    constexpr int kNR = (BM == 16) ? 4 : 2;
    constexpr int kEpiElems = BN * BM;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kw = warp;
    const int g = lane >> 2;
    const int tig = lane & 3;

    // Scalar-arg multi-matrix CTA routing (CTA-uniform, 0 spill)
    const int bxi = int(blockIdx.x);
    const int8_t* __restrict__ w_qs = qs0;
    const __half* __restrict__ w_d = d0;
    float* y_ = y0;
    int n_out = n0;
    int m0 = bxi * BM;
    if (bxi >= b1) {
        w_qs = qs2;
        w_d = d2;
        y_ = y2;
        n_out = n2;
        m0 = (bxi - b1) * BM;
    } else if (bxi >= b0) {
        w_qs = qs1;
        w_d = d1;
        y_ = y1;
        n_out = n1;
        m0 = (bxi - b0) * BM;
    }

    const int chunks = n_in >> 8;
    const int nb32 = chunks << 3;

    __shared__ union {
        struct {
            alignas(16) int8_t swq[3][BM][272];
            alignas(16) __half sdw[3][BM][8];
            alignas(16) int8_t sxq[3][BN][272];
            alignas(16) __half sdx[3][8][kDxStride];
        } st;
        alignas(16) float red[8][4][kEpiElems];
    } u;
    static_assert(sizeof(u) <= 32768u, "q8_0_soa_tc_exact_m16n8k16_multi_kernel SMEM must stay <= 32 KiB");

    const int wr0 = tid >> 4;
    const int ws0 = tid & 15;
    const bool w_ok0 = (BM == 16) ? ((m0 + wr0) < n_out) : ((tid < 128) && ((m0 + wr0) < n_out));
    const int8_t* const qs_base0 =
        w_ok0 ? (w_qs + size_t(m0 + wr0) * size_t(n_in) + size_t(ws0) * 16u) : w_qs;

    auto advance_wc = [&](int& w, int& c) -> bool {
        if (c + 4 < chunks) {
            c += 4;
            return true;
        }
        ++w;
        if (w < 4 && w < chunks) {
            c = w;
            return true;
        }
        return false;
    };

    // PDL: prefetch first 2 weight chunks in stock (w, c) order + zero inactive token slots before pdl_wait().
    int w_pf = 0, c_pf = 0;
    const int c0 = c_pf;
    q8_soa_stage_w<BM>(u.st.swq[0], u.st.sdw[0], qs_base0, w_ok0, wr0, ws0, w_qs, w_d, nb32, m0, n_out, c0, tid);
    bool pf_ok = advance_wc(w_pf, c_pf);
    const int c1 = pf_ok ? c_pf : -1;
    if (pf_ok) {
        q8_soa_stage_w<BM>(u.st.swq[1], u.st.sdw[1], qs_base0, w_ok0, wr0, ws0, w_qs, w_d, nb32, m0, n_out, c1, tid);
        pf_ok = advance_wc(w_pf, c_pf);
    }
    q8_op_zero_inactive_x<1, BN, kDxStride>(u.st.sxq, u.st.sdx, T, warp, lane);

    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;
    q8_op_stage_x<1, BN, kDxStride>(u.st.sxq[0], u.st.sdx[0], xq, nb32, T, c0, warp, lane);
    if (c1 >= 0) {
        q8_op_stage_x<1, BN, kDxStride>(u.st.sxq[1], u.st.sdx[1], xq, nb32, T, c1, warp, lane);
    }

    const bool v0 = (m0 + g) < n_out;
    const bool v1 = (BM == 16) ? ((m0 + 8 + g) < n_out) : false;
    const int t0 = 2 * tig;
    const int tg = g;

    float sum_w[4][kNR] = {};
    float tmp_w[4][kNR] = {};

    auto eval_slot = [&](int slot) {
        const float dw0 = v0 ? __half2float(u.st.sdw[slot][g][kw]) : 0.0f;
        const half2 hdx = *reinterpret_cast<const half2*>(&u.st.sdx[slot][kw][t0]);
        const float dx0 = __low2float(hdx);
        const float dx1 = __high2float(hdx);
        const float sc0 = dw0 * dx0;
        const float sc1 = dw0 * dx1;
        const uint32_t* const wp0 = reinterpret_cast<const uint32_t*>(&u.st.swq[slot][g][kw * 32]);
        const uint32_t* const xp = reinterpret_cast<const uint32_t*>(&u.st.sxq[slot][tg][kw * 32]);

        if constexpr (BM == 16) {
            const float dw1 = v1 ? __half2float(u.st.sdw[slot][g + 8][kw]) : 0.0f;
            const float sc2 = dw1 * dx0;
            const float sc3 = dw1 * dx1;
            const uint32_t* const wp1 = reinterpret_cast<const uint32_t*>(&u.st.swq[slot][g + 8][kw * 32]);

            // Half 0: qs[0..15] -> exact 8-elem sub-dots t = 0 (qs[0..7]) and t = 1 (qs[8..15])
            {
                const uint32_t a0 = v0 ? wp0[tig] : 0u;
                const uint32_t a1 = v1 ? wp1[tig] : 0u;
                const uint32_t b0 = xp[tig];
                int32_t d[4];
                q8_v2_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[0][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[0][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[0][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[0][3] += sc3 * i2f_small(d[3] + kI2fMagic);

                q8_v2_mma_m16n8k16_z(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[1][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[1][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[1][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[1][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
            // Half 1: qs[16..31] -> exact 8-elem sub-dots t = 2 (qs[16..23]) and t = 3 (qs[24..31])
            {
                const uint32_t a0 = v0 ? wp0[4 + tig] : 0u;
                const uint32_t a1 = v1 ? wp1[4 + tig] : 0u;
                const uint32_t b0 = xp[4 + tig];
                int32_t d[4];
                q8_v2_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[2][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[2][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[2][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[2][3] += sc3 * i2f_small(d[3] + kI2fMagic);

                q8_v2_mma_m16n8k16_z(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[3][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[3][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[3][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[3][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
        } else {
            // BM == 8: pack both 8-elem sub-dots of each 16-elem half into ONE mma.m16n8k16:
            // rows 0..7 hold [qs[0..7], 0] -> d[0..1] (t=0/2), rows 8..15 hold [0, qs[8..15]] -> d[2..3] (t=1/3).
            {
                const uint32_t a0 = v0 ? wp0[tig] : 0u;
                const uint32_t b0 = xp[tig];
                int32_t d[4];
                q8_v2_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig >= 2 ? a0 : 0u, b0);
                tmp_w[0][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[0][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[1][0] += sc0 * i2f_small(d[2] + kI2fMagic);
                tmp_w[1][1] += sc1 * i2f_small(d[3] + kI2fMagic);
            }
            {
                const uint32_t a0 = v0 ? wp0[4 + tig] : 0u;
                const uint32_t b0 = xp[4 + tig];
                int32_t d[4];
                q8_v2_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig >= 2 ? a0 : 0u, b0);
                tmp_w[2][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[2][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[3][0] += sc0 * i2f_small(d[2] + kI2fMagic);
                tmp_w[3][1] += sc1 * i2f_small(d[3] + kI2fMagic);
            }
        }
    };

    int w_cur = 0, c_cur = 0;
    int slot = 0;

#pragma unroll 1
    for (int step = 0; step < chunks; ++step) {
        if (step + 1 < chunks) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (pf_ok) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            q8_soa_stage_w<BM>(u.st.swq[nslot], u.st.sdw[nslot], qs_base0, w_ok0, wr0, ws0,
                               w_qs, w_d, nb32, m0, n_out, c_pf, tid);
            q8_op_stage_x<1, BN, kDxStride>(u.st.sxq[nslot], u.st.sdx[nslot], xq, nb32, T, c_pf, warp, lane);
            pf_ok = advance_wc(w_pf, c_pf);
        }

        if (c_cur < 4) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
#pragma unroll
                for (int r = 0; r < kNR; ++r) tmp_w[t][r] = 0.0f;
            }
        }

        eval_slot(slot);

        if (c_cur + 4 >= chunks) {
            if (w_cur == 0) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int r = 0; r < kNR; ++r) sum_w[t][r] = tmp_w[t][r];
                }
            } else {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int r = 0; r < kNR; ++r) sum_w[t][r] += tmp_w[t][r];
                }
            }
        }

        (void) advance_wc(w_cur, c_cur);
        slot = (slot == 2) ? 0 : (slot + 1);
    }

    // All warps finish reading u.st before epilogue writes into u.red.
    __syncthreads();

    // Signed-zero parity when chunks < 4 (stock adds +0.0f for empty warp-slices w in chunks..3).
    if (chunks < 4) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
#pragma unroll
            for (int r = 0; r < kNR; ++r) sum_w[t][r] += 0.0f;
        }
    }

    // Zero-bank-conflict XOR-swizzled scatter + exact XOR-butterfly tree reduction.
    if constexpr (BM == 16) {
        const int offset = (16 * t0 + g) ^ (tig << 3);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            u.red[kw][t][offset]      = sum_w[t][0];
            u.red[kw][t][offset ^ 16] = sum_w[t][1];
            u.red[kw][t][offset ^ 8]  = sum_w[t][2];
            u.red[kw][t][offset ^ 24] = sum_w[t][3];
        }
        __syncthreads();
        if (tid < kEpiElems) {
            const int erow = tid & 15;
            const int ecol = tid >> 4;
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                const int addr = tid ^ ((ecol & 6) << 2);
                float c[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    c[t] = ((u.red[0][t][addr] + u.red[4][t][addr]) +
                            (u.red[2][t][addr] + u.red[6][t][addr])) +
                           ((u.red[1][t][addr] + u.red[5][t][addr]) +
                            (u.red[3][t][addr] + u.red[7][t][addr]));
                }
                y[size_t(ecol) * size_t(n_out) + size_t(row)] = (c[0] + c[2]) + (c[1] + c[3]);
            }
        }
    } else {
        const int offset = (8 * t0 + g) ^ ((tig & 2) << 2);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            u.red[kw][t][offset]     = sum_w[t][0];
            u.red[kw][t][offset ^ 8] = sum_w[t][1];
        }
        __syncthreads();
        if (tid < kEpiElems) {
            const int erow = tid & 7;
            const int ecol = tid >> 3;
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                const int addr = tid ^ ((ecol & 4) << 1);
                float c[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    c[t] = ((u.red[0][t][addr] + u.red[4][t][addr]) +
                            (u.red[2][t][addr] + u.red[6][t][addr])) +
                           ((u.red[1][t][addr] + u.red[5][t][addr]) +
                            (u.red[3][t][addr] + u.red[7][t][addr]));
                }
                y[size_t(ecol) * size_t(n_out) + size_t(row)] = (c[0] + c[2]) + (c[1] + c[3]);
            }
        }
    }
#else
    (void) qs0; (void) d0; (void) y0; (void) n0; (void) b0;
    (void) qs1; (void) d1; (void) y1; (void) n1; (void) b1;
    (void) qs2; (void) d2; (void) y2; (void) n2;
    (void) xq_; (void) n_in; (void) T;
#endif
}

// Opt-in observable-op parity (rel_err < 1e-6) SoA 1x mma.m16n8k32 Q8_0 Tensor Core kernel
// (STRATA_Q8_SOA_SM120=1|2|3, 1/2/3-matrix fused, sm_80+, STACK:0 LOCAL:0).
// Direct 100%-coalesced 128-bit cp.async.cg staging of contiguous 256B/row qs + 16B/row d
// into zero-bank-conflict SMEM: ZERO funnelshift, ZERO odd_kw branch, ZERO 34B byte-repack.
template<int BM, int NTILES>
__global__ void __launch_bounds__(
    256,
    (NTILES == 4) ? 2 : ((NTILES == 2 && BM == 16) ? 3 : 4))
q8_0_soa_tc_m16n8k32_multi_kernel(
    const int8_t* __restrict__ qs0, const __half* __restrict__ d0, float* y0, int n0, int b0,
    const int8_t* __restrict__ qs1, const __half* __restrict__ d1, float* y1, int n1, int b1,
    const int8_t* __restrict__ qs2, const __half* __restrict__ d2, float* y2, int n2,
    const Q81Block* xq_,
    int n_in,
    int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(BM == 8 || BM == 16, "BM must be 8 or 16");
    static_assert(NTILES == 1 || NTILES == 2 || NTILES == 4, "NTILES must be 1, 2, or 4");
    constexpr int BN = NTILES * 8;
    constexpr int kDxStride = BN + 2;
    constexpr int kNR = (BM == 16) ? 4 : 2;
    constexpr int kEpiElems = BN * BM;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kw = warp;
    const int g = lane >> 2;
    const int tig = lane & 3;

    // Scalar-arg multi-matrix CTA routing (CTA-uniform, 0 spill)
    const int bxi = int(blockIdx.x);
    const int8_t* __restrict__ w_qs = qs0;
    const __half* __restrict__ w_d = d0;
    float* y_ = y0;
    int n_out = n0;
    int m0 = bxi * BM;
    if (bxi >= b1) {
        w_qs = qs2;
        w_d = d2;
        y_ = y2;
        n_out = n2;
        m0 = (bxi - b1) * BM;
    } else if (bxi >= b0) {
        w_qs = qs1;
        w_d = d1;
        y_ = y1;
        n_out = n1;
        m0 = (bxi - b0) * BM;
    }

    const int chunks = n_in >> 8;
    const int nb32 = chunks << 3;

    __shared__ union {
        struct {
            alignas(16) int8_t swq[3][BM][272];
            alignas(16) __half sdw[3][BM][8];
            alignas(16) int8_t sxq[3][BN][272];
            alignas(16) __half sdx[3][8][kDxStride];
        } st;
        alignas(16) float red[8][kEpiElems];
    } u;
    static_assert(sizeof(u) <= 49152u, "q8_0_soa_tc_m16n8k32_multi_kernel SMEM must stay <= 48 KiB");

    const int wr0 = tid >> 4;
    const int ws0 = tid & 15;
    const bool w_ok0 = (BM == 16) ? ((m0 + wr0) < n_out) : ((tid < 128) && ((m0 + wr0) < n_out));
    const int8_t* const qs_base0 =
        w_ok0 ? (w_qs + size_t(m0 + wr0) * size_t(n_in) + size_t(ws0) * 16u) : w_qs;

    // PDL: prefetch chunks 0 & 1 weights + zero inactive token slots before pdl_wait().
    q8_soa_stage_w<BM>(u.st.swq[0], u.st.sdw[0], qs_base0, w_ok0, wr0, ws0, w_qs, w_d, nb32, m0, n_out, 0, tid);
    if (chunks > 1) {
        q8_soa_stage_w<BM>(u.st.swq[1], u.st.sdw[1], qs_base0, w_ok0, wr0, ws0, w_qs, w_d, nb32, m0, n_out, 1, tid);
    }
    q8_op_zero_inactive_x<NTILES, BN, kDxStride>(u.st.sxq, u.st.sdx, T, warp, lane);

    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;
    q8_op_stage_x<NTILES, BN, kDxStride>(u.st.sxq[0], u.st.sdx[0], xq, nb32, T, 0, warp, lane);
    if (chunks > 1) {
        q8_op_stage_x<NTILES, BN, kDxStride>(u.st.sxq[1], u.st.sdx[1], xq, nb32, T, 1, warp, lane);
    }

    const bool v0 = (m0 + g) < n_out;
    const bool v1 = (BM == 16) ? ((m0 + 8 + g) < n_out) : false;

    float acc[NTILES][kNR];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        if constexpr (BM == 16) {
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }
    }
    int slot = 0;

#pragma unroll 1
    for (int step = 0; step < chunks; ++step) {
        if (step + 1 < chunks) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (step + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            q8_soa_stage_w<BM>(u.st.swq[nslot], u.st.sdw[nslot], qs_base0, w_ok0, wr0, ws0,
                               w_qs, w_d, nb32, m0, n_out, step + 2, tid);
            q8_op_stage_x<NTILES, BN, kDxStride>(u.st.sxq[nslot], u.st.sdx[nslot], xq, nb32, T, step + 2, warp, lane);
        }

        // Direct 4B-aligned LDS.32 loads from contiguous SoA swq (0 funnelshift, 0 bank conflict).
        const float dw0 = v0 ? __half2float(u.st.sdw[slot][g][kw]) : 0.0f;
        uint32_t a0 = 0u;
        uint32_t a2 = 0u;
        if (v0) {
            const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(&u.st.swq[slot][g][kw * 32]);
            a0 = wp0[tig];
            a2 = wp0[4 + tig];
        }
        float dw1 = 0.0f;
        uint32_t a1 = 0u;
        uint32_t a3 = 0u;
        if constexpr (BM == 16) {
            if (v1) {
                dw1 = __half2float(u.st.sdw[slot][g + 8][kw]);
                const uint32_t* wp1 = reinterpret_cast<const uint32_t*>(&u.st.swq[slot][g + 8][kw * 32]);
                a1 = wp1[tig];
                a3 = wp1[4 + tig];
            }
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const int t0 = nt * 8 + 2 * tig;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.st.sxq[slot][tg][kw * 32 + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.st.sxq[slot][tg][kw * 32 + 16 + tig * 4]);
            const half2 hdx = *reinterpret_cast<const half2*>(&u.st.sdx[slot][kw][t0]);
            const float dx0 = __low2float(hdx);
            const float dx1 = __high2float(hdx);

            int32_t d[4];
            q8_op_mma_m16n8k32_z(d, a0, a1, a2, a3, b0, b1);

            acc[nt][0] = fmaf(dw0 * dx0, i2f_small(d[0] + kI2fMagic), acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx1, i2f_small(d[1] + kI2fMagic), acc[nt][1]);
            if constexpr (BM == 16) {
                acc[nt][2] = fmaf(dw1 * dx0, i2f_small(d[2] + kI2fMagic), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * dx1, i2f_small(d[3] + kI2fMagic), acc[nt][3]);
            }
        }

        slot = (slot == 2) ? 0 : (slot + 1);
    }

    __syncthreads();

    if constexpr (BM == 16) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int offset = (16 * t0 + g) ^ (tig << 3);
            u.red[kw][offset]      = acc[nt][0];
            u.red[kw][offset ^ 16] = acc[nt][1];
            u.red[kw][offset ^ 8]  = acc[nt][2];
            u.red[kw][offset ^ 24] = acc[nt][3];
        }
        __syncthreads();
        if constexpr (kEpiElems <= 256) {
            if (tid < kEpiElems) {
                const int erow = tid & 15;
                const int ecol = tid >> 4;
                const int row = m0 + erow;
                if (ecol < T && row < n_out) {
                    const int addr = tid ^ ((ecol & 6) << 2);
                    const float s =
                        ((u.red[0][addr] + u.red[4][addr]) + (u.red[2][addr] + u.red[6][addr])) +
                        ((u.red[1][addr] + u.red[5][addr]) + (u.red[3][addr] + u.red[7][addr]));
                    y[size_t(ecol) * size_t(n_out) + size_t(row)] = s;
                }
            }
        } else {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int idx = tid + pass * 256;
                const int erow = idx & 15;
                const int ecol = idx >> 4;
                const int row = m0 + erow;
                if (ecol < T && row < n_out) {
                    const int addr = idx ^ ((ecol & 6) << 2);
                    const float s =
                        ((u.red[0][addr] + u.red[4][addr]) + (u.red[2][addr] + u.red[6][addr])) +
                        ((u.red[1][addr] + u.red[5][addr]) + (u.red[3][addr] + u.red[7][addr]));
                    y[size_t(ecol) * size_t(n_out) + size_t(row)] = s;
                }
            }
        }
    } else {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int offset = (8 * t0 + g) ^ ((tig & 2) << 2);
            u.red[kw][offset]     = acc[nt][0];
            u.red[kw][offset ^ 8] = acc[nt][1];
        }
        __syncthreads();
        if (tid < kEpiElems) {
            const int erow = tid & 7;
            const int ecol = tid >> 3;
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                const int addr = tid ^ ((ecol & 4) << 1);
                const float s =
                    ((u.red[0][addr] + u.red[4][addr]) + (u.red[2][addr] + u.red[6][addr])) +
                    ((u.red[1][addr] + u.red[5][addr]) + (u.red[3][addr] + u.red[7][addr]));
                y[size_t(ecol) * size_t(n_out) + size_t(row)] = s;
            }
        }
    }
#else
    (void) qs0; (void) d0; (void) y0; (void) n0; (void) b0;
    (void) qs1; (void) d1; (void) y1; (void) n1; (void) b1;
    (void) qs2; (void) d2; (void) y2; (void) n2;
    (void) xq_; (void) n_in; (void) T;
#endif
}

static bool q8_soa_sm120_arch_ok(int& dev_out, cudaStream_t stream) {
    int dev = 0;
    const cudaError_t derr = cudaGetDevice(&dev);
    if (derr != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> ready[64];
    int cap = ready[dev].load(std::memory_order_acquire);
    if (cap == 0) {
        cudaFuncAttributes fa{};
        const cudaError_t ferr = cudaFuncGetAttributes(&fa, q8_0_soa_tc_m16n8k32_multi_kernel<16, 1>);
        if (ferr != cudaSuccess) {
            (void) cudaGetLastError();
            cap = -1;
        } else {
            cap = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80) ? 1 : -1;
        }
        ready[dev].store(cap, std::memory_order_release);
    }
    if (cap <= 0) return false;
    if (stream != nullptr) {
        static std::atomic<int> carveout[64];
        if (carveout[dev].load(std::memory_order_acquire) == 0) {
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
                (void) cudaFuncSetAttribute(q8_0_soa_dp4a_multi_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(q8_0_soa_dp4a_multi_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(q8_0_soa_dp4a_multi_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(q8_0_soa_dp4a_multi_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(q8_0_soa_tc_exact_m16n8k16_multi_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(q8_0_soa_tc_exact_m16n8k16_multi_kernel<16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(q8_0_soa_tc_m16n8k32_multi_kernel<8, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(q8_0_soa_tc_m16n8k32_multi_kernel<16, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(q8_0_soa_tc_m16n8k32_multi_kernel<8, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(q8_0_soa_tc_m16n8k32_multi_kernel<16, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(q8_0_soa_tc_m16n8k32_multi_kernel<8, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaFuncSetAttribute(q8_0_soa_tc_m16n8k32_multi_kernel<16, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                (void) cudaGetLastError();
                carveout[dev].store(1, std::memory_order_release);
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    dev_out = dev;
    return true;
}

static bool q8_soa_sm120_eligible_multi(
    int mode, int n_in, int ncols, std::uintptr_t x_ptr,
    std::uintptr_t w0, std::uintptr_t y0, int n0,
    std::uintptr_t w1, std::uintptr_t y1, int n1,
    std::uintptr_t w2, std::uintptr_t y2, int n2) noexcept {
    if (mode < 1 || mode > 3) return false;
    if (ncols < 1) return false;
    if (!q8_soa_sm120_shape_eligible(n_in, n0)) return false;
    if (x_ptr == 0u || (x_ptr & 3u) != 0u) return false;
    if (w0 == 0u || y0 == 0u || (y0 & 3u) != 0u) return false;
    if (n1 < 0 || n2 < 0) return false;
    if (n1 == 0 && n2 > 0) return false;
    if (n1 > 0 && (!q8_soa_sm120_shape_eligible(n_in, n1) || w1 == 0u || y1 == 0u || (y1 & 3u) != 0u)) return false;
    if (n2 > 0 && (!q8_soa_sm120_shape_eligible(n_in, n2) || w2 == 0u || y2 == 0u || (y2 & 3u) != 0u)) return false;
    const std::int64_t total_out = std::int64_t(n0) + std::int64_t(n1) + std::int64_t(n2);
    if (total_out <= 0 || total_out > 0x3fffffff) return false;
    return true;
}

static bool q8_tc_op_m16n8k32_arch_ok(int& dev_out, cudaStream_t stream) {
    int dev = 0;
    const cudaError_t derr = cudaGetDevice(&dev);
    if (derr != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> ready[64];
    int cap = ready[dev].load(std::memory_order_acquire);
    if (cap == 0) {
        cudaFuncAttributes fa{};
        const cudaError_t ferr = cudaFuncGetAttributes(&fa, q8_0_tc_op_m16n8k32_kernel<16, 1>);
        if (ferr != cudaSuccess) {
            (void) cudaGetLastError();
            cap = -1;
        } else {
            cap = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80) ? 1 : -1;
        }
        ready[dev].store(cap, std::memory_order_release);
    }
    if (cap <= 0) return false;
    // Best-effort SMEM carveout hint; strictly skip during CUDA graph capture.
    static std::atomic<int> carveout[64];
    if (carveout[dev].load(std::memory_order_acquire) == 0) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
            (void) cudaFuncSetAttribute(q8_0_tc_op_m16n8k32_kernel<8, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_op_m16n8k32_kernel<16, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_op_m16n8k32_kernel<8, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_op_m16n8k32_kernel<16, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_op_m16n8k32_kernel<8, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_op_m16n8k32_kernel<16, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaGetLastError();
            carveout[dev].store(1, std::memory_order_release);
        } else {
            (void) cudaGetLastError();
        }
    }
    dev_out = dev;
    return true;
}

static bool q8_tc_op_m16n8k32_eligible_multi(
    int mode, int n_in, int ncols, std::uintptr_t x_ptr,
    std::uintptr_t w0, std::uintptr_t y0, int n0,
    std::uintptr_t w1, std::uintptr_t y1, int n1,
    std::uintptr_t w2, std::uintptr_t y2, int n2) noexcept {
    if (mode < 1 || mode > 2) return false;
    const int min_cols = (mode == 1) ? 9 : 1;
    if (ncols < min_cols || ncols > 64) return false;
    if (n_in < 256 || (n_in % 256) != 0) return false;
    if (x_ptr == 0u || (x_ptr & 3u) != 0u) return false;
    if (n0 <= 0 || w0 == 0u || (w0 & 15u) != 0u || y0 == 0u || (y0 & 3u) != 0u) return false;
    if (n1 < 0 || n2 < 0) return false;
    if (n1 == 0 && n2 > 0) return false;
    if (n1 > 0 && (w1 == 0u || (w1 & 15u) != 0u || y1 == 0u || (y1 & 3u) != 0u)) return false;
    if (n2 > 0 && (w2 == 0u || (w2 & 15u) != 0u || y2 == 0u || (y2 & 3u) != 0u)) return false;
    const std::int64_t total_out = std::int64_t(n0) + std::int64_t(n1) + std::int64_t(n2);
    if (total_out <= 0 || total_out > 0x3fffffff) return false;
    return true;
}

static bool q8_tc_exact_v2_arch_ok(int& dev_out, cudaStream_t stream) {
    int dev = 0;
    const cudaError_t derr = cudaGetDevice(&dev);
    if (derr != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> ready[64];
    int cap = ready[dev].load(std::memory_order_acquire);
    if (cap == 0) {
        cudaFuncAttributes fa{};
        const cudaError_t ferr = cudaFuncGetAttributes(&fa, q8_0_tc_exact_v2_kernel<16, 1>);
        if (ferr != cudaSuccess) {
            (void) cudaGetLastError();
            cap = -1;
        } else {
            cap = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80) ? 1 : -1;
        }
        ready[dev].store(cap, std::memory_order_release);
    }
    if (cap <= 0) return false;
    // Best-effort SMEM carveout hint; strictly skip during CUDA graph capture to avoid capture errors.
    static std::atomic<int> carveout[64];
    if (carveout[dev].load(std::memory_order_acquire) == 0) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_kernel<16, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_kernel<8, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_ring3_kernel<16, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_ring3_kernel<8, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_splitk_s1_kernel<16, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_splitk_s1_kernel<8, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#if STRATA_VERIFY_MAX_T > 8
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_kernel<16, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_kernel<8, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_ring3_kernel<16, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_ring3_kernel<8, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_splitk_s1_kernel<16, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_splitk_s1_kernel<8, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
#endif
            (void) cudaGetLastError();
            carveout[dev].store(1, std::memory_order_release);
        } else {
            (void) cudaGetLastError();
        }
    }
    dev_out = dev;
    return true;
}

#if STRATA_VERIFY_MAX_T > 8
template<int K>
static bool q8_full_image(int dev, cudaStream_t stream) {
    static std::atomic<int> status[64]{};
    int ok = status[dev].load(std::memory_order_acquire);
    if (!ok) {
        cudaFuncAttributes attr{};
        const auto kernel = q8_0_tc_exact_v2_kernel<16, 2, K>;
        const auto err = cudaFuncGetAttributes(&attr, kernel);
        if (err != cudaSuccess) (void) cudaGetLastError();
        ok = err == cudaSuccess && attr.binaryVersion == 120 && attr.ptxVersion >= 80 &&
             attr.maxThreadsPerBlock >= 512 ? 1 : -1;
        cudaStreamCaptureStatus cs{};
        if (ok > 0 && cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
            if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
                (void)cudaGetLastError();
        }
        status[dev].store(ok, std::memory_order_release);
    }
    return ok > 0;
}
#endif

static bool q8_tc_exact_v2_ptr_local_vram(const void* ptr, int dev) {
    cudaPointerAttributes pattr{};
    const cudaError_t perr = cudaPointerGetAttributes(&pattr, ptr);
    if (perr != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return pattr.type == cudaMemoryTypeDevice && pattr.device == dev;
}

static bool q8_soa_sm120_launch_impl(
    const void* x_q8_1, int n_in, int ncols,
    const void* w0, float* y0, int n0,
    const void* w1, float* y1, int n1,
    const void* w2, float* y2, int n2,
    void* stream) {
    const int mode = q8_soa_sm120_mode();
    if (mode == 0 || stream == nullptr) return false;
    if (!q8_soa_sm120_eligible_multi(
            mode, n_in, ncols,
            reinterpret_cast<std::uintptr_t>(x_q8_1),
            reinterpret_cast<std::uintptr_t>(w0), reinterpret_cast<std::uintptr_t>(y0), n0,
            reinterpret_cast<std::uintptr_t>(w1), reinterpret_cast<std::uintptr_t>(y1), n1,
            reinterpret_cast<std::uintptr_t>(w2), reinterpret_cast<std::uintptr_t>(y2), n2)) {
        return false;
    }
    const auto& reg = q8_packed_registry();
    if (reg.empty()) return false;
    auto lookup_soa = [&](const void* w, int expect_out, const int8_t*& qs_out, const __half*& d_out) -> bool {
        const auto it = reg.find(w);
        if (it == reg.end()) return false;
        if (it->second.n_in != n_in || it->second.n_out != expect_out) return false;
        if (it->second.qs == nullptr || it->second.d == nullptr) return false;
        if (((reinterpret_cast<std::uintptr_t>(it->second.qs) |
              reinterpret_cast<std::uintptr_t>(it->second.d)) & 15u) != 0u) {
            return false;
        }
        qs_out = it->second.qs;
        d_out = it->second.d;
        return true;
    };
    const int8_t* qs0 = nullptr; const __half* d0 = nullptr;
    const int8_t* qs1 = nullptr; const __half* d1 = nullptr;
    const int8_t* qs2 = nullptr; const __half* d2 = nullptr;
    if (!lookup_soa(w0, n0, qs0, d0)) return false;
    if (n1 > 0 && !lookup_soa(w1, n1, qs1, d1)) return false;
    if (n2 > 0 && !lookup_soa(w2, n2, qs2, d2)) return false;

    const auto s = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (!q8_soa_sm120_arch_ok(dev, s)) return false;
    if (!q8_tc_exact_v2_ptr_local_vram(qs0, dev) ||
        (n1 > 0 && !q8_tc_exact_v2_ptr_local_vram(qs1, dev)) ||
        (n2 > 0 && !q8_tc_exact_v2_ptr_local_vram(qs2, dev))) {
        return false;
    }

    const auto* px = static_cast<const Q81Block*>(x_q8_1);
    const size_t x_col_blocks = size_t(n_in / 32);
    // Mode dispatch:
    //   mode=1 (primary):  T=1..4 0-ULP dp4a, T=5..8 0-ULP SoA m16n8k16, T=9..64 observable-op m16n8k32
    //   mode=2 (ablation): T=1..4 0-ULP dp4a, T=5..64 observable-op m16n8k32
    //   mode=3 (ablation): T=1..8 0-ULP dp4a, T=9..64 observable-op m16n8k32
    const bool use_dp4a = (ncols <= 4) || (mode == 3 && ncols <= 8);
    const bool use_exact_tc = (mode == 1 && ncols >= 5 && ncols <= 8);

    if (use_dp4a) {
        constexpr int kRows = 4;
        const int b0 = (n0 + kRows - 1) / kRows;
        const int b1 = b0 + ((n1 > 0) ? ((n1 + kRows - 1) / kRows) : 0);
        const int total_blocks = b1 + ((n2 > 0) ? ((n2 + kRows - 1) / kRows) : 0);
        const dim3 grid(static_cast<unsigned>(total_blocks));
        const dim3 block(128u);
        const int tile_nb = std::min(n_in / 32, 128);
        for (int col0 = 0; col0 < ncols; col0 += 4) {
            const int rem = std::min(4, ncols - col0);
            const auto* px_col = px + size_t(col0) * x_col_blocks;
            float* y0_col = y0 + size_t(col0) * size_t(n0);
            float* y1_col = (n1 > 0) ? (y1 + size_t(col0) * size_t(n1)) : nullptr;
            float* y2_col = (n2 > 0) ? (y2 + size_t(col0) * size_t(n2)) : nullptr;
            const size_t smem = size_t(rem) * size_t(tile_nb) * (32u + sizeof(float));
            switch (rem) {
                case 1:
                    launch_pdl(q8_0_soa_dp4a_multi_kernel<1>, grid, block, smem, s,
                               qs0, d0, y0_col, n0, b0, qs1, d1, y1_col, n1, b1, qs2, d2, y2_col, n2, px_col, n_in);
                    break;
                case 2:
                    launch_pdl(q8_0_soa_dp4a_multi_kernel<2>, grid, block, smem, s,
                               qs0, d0, y0_col, n0, b0, qs1, d1, y1_col, n1, b1, qs2, d2, y2_col, n2, px_col, n_in);
                    break;
                case 3:
                    launch_pdl(q8_0_soa_dp4a_multi_kernel<3>, grid, block, smem, s,
                               qs0, d0, y0_col, n0, b0, qs1, d1, y1_col, n1, b1, qs2, d2, y2_col, n2, px_col, n_in);
                    break;
                default:
                    launch_pdl(q8_0_soa_dp4a_multi_kernel<4>, grid, block, smem, s,
                               qs0, d0, y0_col, n0, b0, qs1, d1, y1_col, n1, b1, qs2, d2, y2_col, n2, px_col, n_in);
                    break;
            }
        }
        launch_check();
        strata::dispatch::note(n1 > 0 ? "q8_soa_sm120_dp4a_multi" : "q8_soa_sm120_dp4a");
        return true;
    }

    const int total_out = n0 + n1 + n2;
    const bool bm8 = (total_out <= 2048);
    const int bm = bm8 ? 8 : 16;
    const int b0 = q8_tc_exact_v2::cta_count(n0, bm);
    const int b1 = b0 + q8_tc_exact_v2::cta_count(n1, bm);
    const int total_blocks = b1 + q8_tc_exact_v2::cta_count(n2, bm);
    const dim3 grid(static_cast<unsigned>(total_blocks));
    const dim3 block(256u);

    if (use_exact_tc) {
        if (bm8) {
            launch_pdl(q8_0_soa_tc_exact_m16n8k16_multi_kernel<8>, grid, block, 0, s,
                       qs0, d0, y0, n0, b0, qs1, d1, y1, n1, b1, qs2, d2, y2, n2, px, n_in, ncols);
        } else {
            launch_pdl(q8_0_soa_tc_exact_m16n8k16_multi_kernel<16>, grid, block, 0, s,
                       qs0, d0, y0, n0, b0, qs1, d1, y1, n1, b1, qs2, d2, y2, n2, px, n_in, ncols);
        }
        launch_check();
        strata::dispatch::note(n1 > 0 ? "q8_soa_sm120_tc_exact_multi_t8" : "q8_soa_sm120_tc_exact_t8");
        return true;
    }

    for (int col0 = 0; col0 < ncols; col0 += 32) {
        const int rem = std::min(32, ncols - col0);
        const auto* px_col = px + size_t(col0) * x_col_blocks;
        float* y0_col = y0 + size_t(col0) * size_t(n0);
        float* y1_col = (n1 > 0) ? (y1 + size_t(col0) * size_t(n1)) : nullptr;
        float* y2_col = (n2 > 0) ? (y2 + size_t(col0) * size_t(n2)) : nullptr;

        if (rem <= 8) {
            if (bm8) {
                launch_pdl(q8_0_soa_tc_m16n8k32_multi_kernel<8, 1>, grid, block, 0, s,
                           qs0, d0, y0_col, n0, b0, qs1, d1, y1_col, n1, b1, qs2, d2, y2_col, n2, px_col, n_in, rem);
            } else {
                launch_pdl(q8_0_soa_tc_m16n8k32_multi_kernel<16, 1>, grid, block, 0, s,
                           qs0, d0, y0_col, n0, b0, qs1, d1, y1_col, n1, b1, qs2, d2, y2_col, n2, px_col, n_in, rem);
            }
        } else if (rem <= 16) {
            if (bm8) {
                launch_pdl(q8_0_soa_tc_m16n8k32_multi_kernel<8, 2>, grid, block, 0, s,
                           qs0, d0, y0_col, n0, b0, qs1, d1, y1_col, n1, b1, qs2, d2, y2_col, n2, px_col, n_in, rem);
            } else {
                launch_pdl(q8_0_soa_tc_m16n8k32_multi_kernel<16, 2>, grid, block, 0, s,
                           qs0, d0, y0_col, n0, b0, qs1, d1, y1_col, n1, b1, qs2, d2, y2_col, n2, px_col, n_in, rem);
            }
        } else {
            if (bm8) {
                launch_pdl(q8_0_soa_tc_m16n8k32_multi_kernel<8, 4>, grid, block, 0, s,
                           qs0, d0, y0_col, n0, b0, qs1, d1, y1_col, n1, b1, qs2, d2, y2_col, n2, px_col, n_in, rem);
            } else {
                launch_pdl(q8_0_soa_tc_m16n8k32_multi_kernel<16, 4>, grid, block, 0, s,
                           qs0, d0, y0_col, n0, b0, qs1, d1, y1_col, n1, b1, qs2, d2, y2_col, n2, px_col, n_in, rem);
            }
        }
    }
    launch_check();
    if (ncols <= 8) {
        strata::dispatch::note(n1 > 0 ? "q8_soa_sm120_tc_multi_t8" : "q8_soa_sm120_tc_t8");
    } else if (ncols <= 16) {
        strata::dispatch::note(n1 > 0 ? "q8_soa_sm120_tc_multi_t16" : "q8_soa_sm120_tc_t16");
    } else if (ncols <= 32) {
        strata::dispatch::note(n1 > 0 ? "q8_soa_sm120_tc_multi_t32" : "q8_soa_sm120_tc_t32");
    } else {
        strata::dispatch::note(n1 > 0 ? "q8_soa_sm120_tc_multi_t64" : "q8_soa_sm120_tc_t64");
    }
    return true;
}

[[maybe_unused]] static bool q8_soa_sm120_launch_single(
    const void* weights, const void* x_q8_1, float* y,
    int n_in, int n_out, int ncols, void* stream) {
    return q8_soa_sm120_launch_impl(x_q8_1, n_in, ncols, weights, y, n_out,
                                    nullptr, nullptr, 0, nullptr, nullptr, 0, stream);
}

static bool q8_tc_op_m16n8k32_launch_impl(
    const void* x_q8_1, int n_in, int ncols,
    const void* w0, float* y0, int n0,
    const void* w1, float* y1, int n1,
    const void* w2, float* y2, int n2,
    void* stream) {
    const int mode = q8_tc_op_m16n8k32_mode();
    if (mode == 0 || stream == nullptr) return false;
    if (!q8_tc_op_m16n8k32_eligible_multi(
            mode, n_in, ncols,
            reinterpret_cast<std::uintptr_t>(x_q8_1),
            reinterpret_cast<std::uintptr_t>(w0), reinterpret_cast<std::uintptr_t>(y0), n0,
            reinterpret_cast<std::uintptr_t>(w1), reinterpret_cast<std::uintptr_t>(y1), n1,
            reinterpret_cast<std::uintptr_t>(w2), reinterpret_cast<std::uintptr_t>(y2), n2)) {
        return false;
    }
    // Decline in-place / packed Q8_0 weights (their bytes are not standard 34B Q80Block).
    if (!q8_packed_registry().empty()) {
        const auto& reg = q8_packed_registry();
        if (reg.count(w0) || (n1 > 0 && reg.count(w1)) || (n2 > 0 && reg.count(w2))) return false;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (!q8_tc_op_m16n8k32_arch_ok(dev, s)) return false;
    if (!q8_tc_exact_v2_ptr_local_vram(x_q8_1, dev) ||
        !q8_tc_exact_v2_ptr_local_vram(w0, dev) ||
        (n1 > 0 && !q8_tc_exact_v2_ptr_local_vram(w1, dev)) ||
        (n2 > 0 && !q8_tc_exact_v2_ptr_local_vram(w2, dev))) {
        return false;
    }

    const int total_out = n0 + n1 + n2;
    const bool bm8 = (total_out <= 2048);
    const int bm = bm8 ? 8 : 16;
    const int b0 = q8_tc_exact_v2::cta_count(n0, bm);
    const int b1 = b0 + q8_tc_exact_v2::cta_count(n1, bm);
    const int total_blocks = b1 + q8_tc_exact_v2::cta_count(n2, bm);

    const auto* pw0 = static_cast<const uint8_t*>(w0);
    const auto* pw1 = static_cast<const uint8_t*>(w1);
    const auto* pw2 = static_cast<const uint8_t*>(w2);
    const auto* px = static_cast<const Q81Block*>(x_q8_1);
    const dim3 grid(static_cast<unsigned>(total_blocks));
    const dim3 block(256u);
    const size_t x_col_blocks = size_t(n_in / 32);

    for (int col0 = 0; col0 < ncols; col0 += 32) {
        const int rem = std::min(32, ncols - col0);
        const auto* px_col = px + size_t(col0) * x_col_blocks;
        float* y0_col = y0 + size_t(col0) * size_t(n0);
        float* y1_col = (n1 > 0) ? (y1 + size_t(col0) * size_t(n1)) : nullptr;
        float* y2_col = (n2 > 0) ? (y2 + size_t(col0) * size_t(n2)) : nullptr;

        if (rem <= 8) {
            if (bm8) {
                launch_pdl(q8_0_tc_op_m16n8k32_kernel<8, 1>, grid, block, 0, s,
                           pw0, y0_col, n0, b0, pw1, y1_col, n1, b1, pw2, y2_col, n2, px_col, n_in, rem);
            } else {
                launch_pdl(q8_0_tc_op_m16n8k32_kernel<16, 1>, grid, block, 0, s,
                           pw0, y0_col, n0, b0, pw1, y1_col, n1, b1, pw2, y2_col, n2, px_col, n_in, rem);
            }
        } else if (rem <= 16) {
            if (bm8) {
                launch_pdl(q8_0_tc_op_m16n8k32_kernel<8, 2>, grid, block, 0, s,
                           pw0, y0_col, n0, b0, pw1, y1_col, n1, b1, pw2, y2_col, n2, px_col, n_in, rem);
            } else {
                launch_pdl(q8_0_tc_op_m16n8k32_kernel<16, 2>, grid, block, 0, s,
                           pw0, y0_col, n0, b0, pw1, y1_col, n1, b1, pw2, y2_col, n2, px_col, n_in, rem);
            }
        } else {
            if (bm8) {
                launch_pdl(q8_0_tc_op_m16n8k32_kernel<8, 4>, grid, block, 0, s,
                           pw0, y0_col, n0, b0, pw1, y1_col, n1, b1, pw2, y2_col, n2, px_col, n_in, rem);
            } else {
                launch_pdl(q8_0_tc_op_m16n8k32_kernel<16, 4>, grid, block, 0, s,
                           pw0, y0_col, n0, b0, pw1, y1_col, n1, b1, pw2, y2_col, n2, px_col, n_in, rem);
            }
        }
    }
    launch_check();
    if (ncols <= 8) {
        strata::dispatch::note(n1 > 0 ? "q8_tc_op_m16n8k32_multi_t8" : "q8_tc_op_m16n8k32_t8");
    } else if (ncols <= 16) {
        strata::dispatch::note(n1 > 0 ? "q8_tc_op_m16n8k32_multi_t16" : "q8_tc_op_m16n8k32_t16");
    } else if (ncols <= 32) {
        strata::dispatch::note(n1 > 0 ? "q8_tc_op_m16n8k32_multi_t32" : "q8_tc_op_m16n8k32_t32");
    } else {
        strata::dispatch::note(n1 > 0 ? "q8_tc_op_m16n8k32_multi_t64" : "q8_tc_op_m16n8k32_t64");
    }
    return true;
}

[[maybe_unused]] static bool q8_tc_op_m16n8k32_launch(
    const void* weights, const void* x_q8_1, float* y,
    int n_in, int n_out, int ncols, void* stream) {
    return q8_tc_op_m16n8k32_launch_impl(x_q8_1, n_in, ncols, weights, y, n_out,
                                         nullptr, nullptr, 0, nullptr, nullptr, 0, stream);
}

static bool q8_tc_exact_v2_launch_impl(
    const void* x_q8_1, int n_in, int ncols,
    const void* w0, float* y0, int n0,
    const void* w1, float* y1, int n1,
    const void* w2, float* y2, int n2,
    void* stream, int mode_override = 0) {
    if (q8_soa_sm120_mode() > 0 &&
        q8_soa_sm120_launch_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream)) {
        return true;
    }
    if (q8_tc_op_m16n8k32_mode() > 0 &&
        q8_tc_op_m16n8k32_launch_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream)) {
        return true;
    }
    const int mode = (mode_override > 0) ? mode_override : q8_tc_exact_v2_mode();
    if (mode == 0) return false;
    if (stream == nullptr) return false;
    if (!q8_tc_exact_v2::eligible_multi(
            mode, g_multi_exact, n_in, ncols, MAX_NCOLS,
            reinterpret_cast<std::uintptr_t>(x_q8_1),
            reinterpret_cast<std::uintptr_t>(w0), reinterpret_cast<std::uintptr_t>(y0), n0,
            reinterpret_cast<std::uintptr_t>(w1), reinterpret_cast<std::uintptr_t>(y1), n1,
            reinterpret_cast<std::uintptr_t>(w2), reinterpret_cast<std::uintptr_t>(y2), n2)) {
        return false;
    }
    // Decline in-place / packed Q8_0 weights (their bytes are not standard 34B Q80Block).
    if (!q8_packed_registry().empty()) {
        const auto& reg = q8_packed_registry();
        if (reg.count(w0) || (n1 > 0 && reg.count(w1)) || (n2 > 0 && reg.count(w2))) return false;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (!q8_tc_exact_v2_arch_ok(dev, s)) return false;
    if (!q8_tc_exact_v2_ptr_local_vram(x_q8_1, dev) ||
        !q8_tc_exact_v2_ptr_local_vram(w0, dev) ||
        (n1 > 0 && !q8_tc_exact_v2_ptr_local_vram(w1, dev)) ||
        (n2 > 0 && !q8_tc_exact_v2_ptr_local_vram(w2, dev))) {
        return false;
    }

    const int total_out = n0 + n1 + n2;
    const bool bm8 = q8_tc_exact_v2::use_bm8(mode, total_out);
    const int bm = bm8 ? 8 : 16;
    const int b0 = q8_tc_exact_v2::cta_count(n0, bm);
    const int b1 = b0 + q8_tc_exact_v2::cta_count(n1, bm);
    const int total_blocks = b1 + q8_tc_exact_v2::cta_count(n2, bm);

    const auto* pw0 = static_cast<const uint8_t*>(w0);
    const auto* pw1 = static_cast<const uint8_t*>(w1);
    const auto* pw2 = static_cast<const uint8_t*>(w2);
    const auto* px = static_cast<const Q81Block*>(x_q8_1);
    const dim3 grid(static_cast<unsigned>(total_blocks));

    const int r3 = q8_tc_exact_v2_ring3_mode();
    if (r3 > 0) {
        const int chunks = n_in / q8_tc_exact_v2::kSubChunkElems;
        const bool want_splitk =
            ((r3 == 1 || r3 == 3) && total_out <= 1024 && chunks >= 8) ||
            (r3 == 3 && total_out <= 2048 && chunks >= 16);
        if (want_splitk) {
            const size_t need_bytes = size_t(total_out) * size_t(ncols) * 128u * sizeof(float);
            float* part = q8_v2_splitk_scratch(dev, need_bytes, s);
            if (part != nullptr) {
                const dim3 grid_sk(static_cast<unsigned>(total_blocks), 4u);
                const dim3 grid_s2(static_cast<unsigned>((total_out + 7) / 8), static_cast<unsigned>(ncols));
                if (ncols <= q8_tc_exact_v2::kMaxColsT8) {
                    if (bm8) {
                        const dim3 block(q8_tc_exact_v2::Layout<8, 1>::kThreads);
                        launch_pdl(q8_0_tc_exact_v2_splitk_s1_kernel<8, 1>, grid_sk, block, 0, s,
                                   pw0, n0, b0, pw1, n1, b1, pw2, n2, px, part, n_in, ncols);
                    } else {
                        const dim3 block(q8_tc_exact_v2::Layout<16, 1>::kThreads);
                        launch_pdl(q8_0_tc_exact_v2_splitk_s1_kernel<16, 1>, grid_sk, block, 0, s,
                                   pw0, n0, b0, pw1, n1, b1, pw2, n2, px, part, n_in, ncols);
                    }
                    launch_pdl(q8_0_tc_exact_v2_splitk_s2_kernel, grid_s2, dim3(256), 0, s,
                               part, y0, n0, y1, n1, y2, n2, total_out);
                    launch_check();
                    strata::dispatch::note(n1 > 0 ? "q8_tc_exact_v2_ring3_sk4_multi_t8" : "q8_tc_exact_v2_ring3_sk4_t8");
                    return true;
                }
#if STRATA_VERIFY_MAX_T > 8
                if (bm8) {
                    const dim3 block(q8_tc_exact_v2::Layout<8, 2>::kThreads);
                    launch_pdl(q8_0_tc_exact_v2_splitk_s1_kernel<8, 2>, grid_sk, block, 0, s,
                               pw0, n0, b0, pw1, n1, b1, pw2, n2, px, part, n_in, ncols);
                } else {
                    const dim3 block(q8_tc_exact_v2::Layout<16, 2>::kThreads);
                    launch_pdl(q8_0_tc_exact_v2_splitk_s1_kernel<16, 2>, grid_sk, block, 0, s,
                               pw0, n0, b0, pw1, n1, b1, pw2, n2, px, part, n_in, ncols);
                }
                launch_pdl(q8_0_tc_exact_v2_splitk_s2_kernel, grid_s2, dim3(256), 0, s,
                           part, y0, n0, y1, n1, y2, n2, total_out);
                launch_check();
                strata::dispatch::note(n1 > 0 ? "q8_tc_exact_v2_ring3_sk4_multi_t16" : "q8_tc_exact_v2_ring3_sk4_t16");
                return true;
#endif
            }
        }

        if (ncols <= q8_tc_exact_v2::kMaxColsT8) {
            if (bm8) {
                const dim3 block(q8_tc_exact_v2::Layout<8, 1>::kThreads);
                launch_pdl(q8_0_tc_exact_v2_ring3_kernel<8, 1>, grid, block, 0, s,
                           pw0, y0, n0, b0, pw1, y1, n1, b1, pw2, y2, n2, px, n_in, ncols);
            } else {
                const dim3 block(q8_tc_exact_v2::Layout<16, 1>::kThreads);
                launch_pdl(q8_0_tc_exact_v2_ring3_kernel<16, 1>, grid, block, 0, s,
                           pw0, y0, n0, b0, pw1, y1, n1, b1, pw2, y2, n2, px, n_in, ncols);
            }
            launch_check();
            strata::dispatch::note(n1 > 0 ? "q8_tc_exact_v2_ring3_multi_t8" : "q8_tc_exact_v2_ring3_t8");
            return true;
        }
#if STRATA_VERIFY_MAX_T > 8
        if (bm8) {
            const dim3 block(q8_tc_exact_v2::Layout<8, 2>::kThreads);
            launch_pdl(q8_0_tc_exact_v2_ring3_kernel<8, 2>, grid, block, 0, s,
                       pw0, y0, n0, b0, pw1, y1, n1, b1, pw2, y2, n2, px, n_in, ncols);
        } else {
            const dim3 block(q8_tc_exact_v2::Layout<16, 2>::kThreads);
            launch_pdl(q8_0_tc_exact_v2_ring3_kernel<16, 2>, grid, block, 0, s,
                       pw0, y0, n0, b0, pw1, y1, n1, b1, pw2, y2, n2, px, n_in, ncols);
        }
        launch_check();
        strata::dispatch::note(n1 > 0 ? "q8_tc_exact_v2_ring3_multi_t16" : "q8_tc_exact_v2_ring3_t16");
        return true;
#else
        return false;
#endif
    }

    if (ncols <= q8_tc_exact_v2::kMaxColsT8) {
        if (bm8) {
            const dim3 block(q8_tc_exact_v2::Layout<8, 1>::kThreads);
            launch_pdl(q8_0_tc_exact_v2_kernel<8, 1>, grid, block, 0, s,
                       pw0, y0, n0, b0, pw1, y1, n1, b1, pw2, y2, n2, px, n_in, ncols);
        } else {
            const dim3 block(q8_tc_exact_v2::Layout<16, 1>::kThreads);
            launch_pdl(q8_0_tc_exact_v2_kernel<16, 1>, grid, block, 0, s,
                       pw0, y0, n0, b0, pw1, y1, n1, b1, pw2, y2, n2, px, n_in, ncols);
        }
        launch_check();
        strata::dispatch::note(n1 > 0 ? "q8_tc_exact_v2_multi_t8" : "q8_tc_exact_v2_t8");
        return true;
    }
#if STRATA_VERIFY_MAX_T > 8
    if (bm8) {
        const dim3 block(q8_tc_exact_v2::Layout<8, 2>::kThreads);
        launch_pdl(q8_0_tc_exact_v2_kernel<8, 2>, grid, block, 0, s,
                   pw0, y0, n0, b0, pw1, y1, n1, b1, pw2, y2, n2, px, n_in, ncols);
    } else {
        const dim3 block(q8_tc_exact_v2::Layout<16, 2>::kThreads);
        const bool full = ncols == 16 && ((n0 | n1 | n2) & 15) == 0;
        auto kernel = q8_0_tc_exact_v2_kernel<16, 2>;
        if (full && n_in == 2048 && q8_full_image<2048>(dev, s)) kernel = q8_0_tc_exact_v2_kernel<16, 2, 2048>;
        if (full && n_in == 4096 && q8_full_image<4096>(dev, s)) kernel = q8_0_tc_exact_v2_kernel<16, 2, 4096>;
        if (full && n_in == 8192 && q8_full_image<8192>(dev, s)) kernel = q8_0_tc_exact_v2_kernel<16, 2, 8192>;
        launch_pdl(kernel, grid, block, 0, s, pw0, y0, n0, b0, pw1, y1, n1, b1, pw2, y2, n2, px, n_in, ncols);
    }
    launch_check();
    strata::dispatch::note(n1 > 0 ? "q8_tc_exact_v2_multi_t16" : "q8_tc_exact_v2_t16");
    return true;
#else
    return false;
#endif
}

static void q8_tc_exact_v2_prepare_impl(void* stream) {
    if (stream == nullptr) return;
    int dev = -1;
    const auto s = static_cast<cudaStream_t>(stream);
    if (q8_soa_sm120_mode() > 0) {
        int soa_dev = -1;
        (void) q8_soa_sm120_arch_ok(soa_dev, s);
    }
    if (q8_tc_op_m16n8k32_mode() > 0) {
        int op_dev = -1;
        (void) q8_tc_op_m16n8k32_arch_ok(op_dev, s);
    }
    if (!q8_tc_exact_v2_arch_ok(dev, s)) return;
    const int r3 = q8_tc_exact_v2_ring3_mode();
    if (r3 == 1 || r3 == 3) {
        const size_t max_rows = (r3 == 3) ? 2048u : 1024u;
        const size_t max_cols = size_t(MAX_NCOLS < 16 ? MAX_NCOLS : 16);
        (void) q8_v2_splitk_scratch(dev, max_rows * max_cols * 128u * sizeof(float), s);
    }
}

static bool q8_tc_exact_v2_launch(const void* weights, const void* x_q8_1, float* y,
                                  int n_in, int n_out, int ncols, void* stream) {
    return q8_tc_exact_v2_launch_impl(x_q8_1, n_in, ncols, weights, y, n_out,
                                      nullptr, nullptr, 0, nullptr, nullptr, 0, stream);
}

#else

[[maybe_unused]] static int q8_tc_exact_v2_ring3_mode() { return 0; }

[[maybe_unused]] static int q8_tc_exact_v2_mode() { return 0; }

[[maybe_unused]] static int q8_tc_op_m16n8k32_mode() { return 0; }

[[maybe_unused]] static int q8_soa_sm120_mode() { return 0; }

[[maybe_unused]] static bool q8_soa_sm120_shape_eligible(int, int) noexcept { return false; }

[[maybe_unused]] static bool q8_soa_sm120_launch_impl(
    const void*, int, int, const void*, float*, int, const void*, float*, int,
    const void*, float*, int, void*) {
    return false;
}

[[maybe_unused]] static bool q8_soa_sm120_launch_single(
    const void*, const void*, float*, int, int, int, void*) {
    return false;
}

[[maybe_unused]] static bool q8_tc_op_m16n8k32_launch_impl(
    const void*, int, int, const void*, float*, int, const void*, float*, int,
    const void*, float*, int, void*) {
    return false;
}

[[maybe_unused]] static bool q8_tc_op_m16n8k32_launch(
    const void*, const void*, float*, int, int, int, void*) {
    return false;
}

[[maybe_unused]] static void q8_tc_exact_v2_prepare_impl(void*) {}

[[maybe_unused]] static bool q8_tc_exact_v2_launch_impl(
    const void*, int, int, const void*, float*, int, const void*, float*, int,
    const void*, float*, int, void*, int = 0) {
    return false;
}

[[maybe_unused]] static bool q8_tc_exact_v2_launch(const void*, const void*, float*, int, int, int, void*) {
    return false;
}

#endif  // CUDA-only guard

}  // namespace
