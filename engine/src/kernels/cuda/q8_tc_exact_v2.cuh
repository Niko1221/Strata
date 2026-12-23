// src/kernels/cuda/q8_tc_exact_v2.cuh - Clean-room MIT 0-ULP Q8_0 INT8 Tensor Core
// v2 single & multi-matrix MMVQ kernel (sm_80+, opt-in via STRATA_Q8_TC_EXACT_V2=1|2|3,
// ncols = 5..16).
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

[[maybe_unused]] static int q8_tc_exact_v2_mode() {
    static const int mode = q8_tc_exact_v2::parse_mode(std::getenv("STRATA_Q8_TC_EXACT_V2"));
    return mode;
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
#endif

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
#if STRATA_VERIFY_MAX_T > 8
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_kernel<16, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_v2_kernel<8, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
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

static bool q8_tc_exact_v2_launch_impl(
    const void* x_q8_1, int n_in, int ncols,
    const void* w0, float* y0, int n0,
    const void* w1, float* y1, int n1,
    const void* w2, float* y2, int n2,
    void* stream, int mode_override = 0) {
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
    (void) q8_tc_exact_v2_arch_ok(dev, static_cast<cudaStream_t>(stream));
}

static bool q8_tc_exact_v2_launch(const void* weights, const void* x_q8_1, float* y,
                                  int n_in, int n_out, int ncols, void* stream) {
    return q8_tc_exact_v2_launch_impl(x_q8_1, n_in, ncols, weights, y, n_out,
                                      nullptr, nullptr, 0, nullptr, nullptr, 0, stream);
}

#else

[[maybe_unused]] static int q8_tc_exact_v2_mode() { return 0; }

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
