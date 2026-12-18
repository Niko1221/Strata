// engine/src/kernels/cuda/q8_tc_exact_w32.cuh - Single-pass 0-ULP Q8_0 Tensor Core
// single & multi-matrix MMVQ kernel for T = 17..32 (sm_80+, opt-in via
// STRATA_BATCH_WINDOW_PLANNER=1|2 on STRATA_WINDOW_MAX_T > 16 builds).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Included inside namespace strata::kernels in native_mmvq.cu after Q81Block,
// i2f_small, kI2fMagic, g_multi_exact, q8_packed_registry, launch_pdl, and launch_check.
//
// Key properties (all strictly 0-ULP bit-identical to SmallTraits<Q80Block, 8> +
// native_mmvq_multi_kernel):
//   1. Single-pass over Q8_0 weights for all 17..32 columns (eliminates 2x16 / 4x8
//      weight re-reads at B=16+MTP T=32, including Q8_0 lm_head and all GDN/QSA/ShExp).
//   2. 1024 threads = 8 KW x 4 TW x 32 lanes, double-buffered K_CHUNK=256 in 32.0 KiB
//      static SMEM (zero bank conflicts: sw stride 272B, sx stride 304B; <= 48 KiB default).
//   3. Disjoint <=1 cp.async.cg per thread: tid in [0, 17*BM) stages sw, tid in [448, 1024)
//      stages sx (272 <= 448 -> 100% disjoint).
//   4. Even kw uses 4B-aligned LDS.32 + __funnelshift_r; odd kw uses direct 4B-aligned LDS.32.
//   5. Output-only zero-C mma.sync.aligned.{m16n8k16,m8n8k16}.row.col.s32.s8.s8.s32 (PTX 9.5).
//   6. Scalar-arg multi-matrix CTA routing (1/2/3 matrices sharing xq_): fuses sh_gate+sh_up,
//      QSA wq+wk+wv, and GDN wqkv+wg in one launch (+0 B VRAM).
//   7. Compiled ONLY when STRATA_VERIFY_MAX_T > 16 (+0 B cubin on MAX_T=8/16 builds).
#pragma once

namespace {

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && \
    (STRATA_VERIFY_MAX_T > 16)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ float q8_w32_smem_fp16(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t q8_w32_ld32_even(const uint8_t* blk, int word_idx) {
    const auto* u = reinterpret_cast<const uint32_t*>(blk);
    return __funnelshift_r(u[word_idx], u[word_idx + 1], 16u);
}

__device__ __forceinline__ uint32_t q8_w32_ld32_odd(const uint8_t* blk, int byte_off) {
    return *reinterpret_cast<const uint32_t*>(blk + byte_off);
}

__device__ __forceinline__ void q8_w32_mma_m16n8k16_z(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(z));
}

__device__ __forceinline__ void q8_w32_mma_m8n8k16_z(int32_t (&d)[2], uint32_t a0, uint32_t b0) {
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %4};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a0), "r"(b0), "r"(z));
}
#endif

// Plain y0/y1/y2/xq_ pointer parameters for PDL (pdl.hpp: STRATA_PDL_RESTRICT bound after pdl_wait()).
template<int BM>
__global__ void __launch_bounds__(q8_tc_exact_w32::Layout<BM>::kBlockThreads, 1)
q8_0_tc_exact_w32_kernel(const uint8_t* __restrict__ w0, float* y0, int n0, int b0,
                         const uint8_t* __restrict__ w1, float* y1, int n1, int b1,
                         const uint8_t* __restrict__ w2, float* y2, int n2,
                         const Q81Block* xq_,
                         int n_in,
                         int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace q8_tc_exact_w32;
    using L = Layout<BM>;
    constexpr int kNR = (BM == 16) ? 4 : 2;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kw = warp & 7;       // 0..7 -> Q8_0 block inside 256-elem chunk
    const int tw = warp >> 3;      // 0..3 -> 8-token tile [tw*8, tw*8+7]
    const int g = lane >> 2;       // 0..7 -> MMA groupID (row within 8-row half)
    const int tig = lane & 3;      // 0..3 -> MMA threadID_in_group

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

    const int chunks = n_in / kSubChunkElems;
    const size_t w_rbytes = size_t(chunks) * size_t(kSubChunkWBytes);
    const size_t x_rbytes = size_t(chunks) * size_t(kSubChunkXBytes);

    __shared__ union {
        struct {
            alignas(16) uint8_t sw[2][BM][kSmemWStride];
            alignas(16) uint8_t sx[2][kTileCols][kSmemXStride];
        } st;
        alignas(16) float red[8][L::kRedSlices][kTileCols][BM];
    } u;

    // Disjoint cp.async.cg staging for W: tid in [0, BM * 17)
    const int w_row = tid / kSubChunkWU4;
    const int w_seg = tid - w_row * kSubChunkWU4;
    const bool w_tid = tid < L::kStageWTransfers;
    const bool w_ok = w_tid && ((m0 + w_row) < n_out);
    const uint8_t* const w_base =
        w_ok ? (weights + size_t(m0 + w_row) * w_rbytes + size_t(w_seg) * 16u) : weights;
    const int w_z = w_ok ? 16 : 0;

    auto stage_w = [&](int chunk, int slot) {
        if (w_tid) {
            const unsigned sm = unsigned(__cvta_generic_to_shared(&u.st.sw[slot][w_row][w_seg * 16]));
            const uint8_t* src = w_ok ? (w_base + size_t(chunk) * size_t(kSubChunkWBytes)) : weights;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(w_z) : "memory");
        }
    };

    // Prefetch first weight chunk before pdl_wait() (weights are static; activations wait for PDL)
    const StageSpec st0 = stage_spec(0, 0, chunks);
    stage_w(st0.chunk, 0);

    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;
    const uint8_t* const x_bytes = reinterpret_cast<const uint8_t*>(xq);

    // Disjoint cp.async.cg staging for X: tid in [448, 1024)
    const int x_idx = tid - L::kStageXBaseTid;
    const int x_tk = (tid >= L::kStageXBaseTid) ? (x_idx / kSubChunkXU4) : 0;
    const int x_seg = (tid >= L::kStageXBaseTid) ? (x_idx - x_tk * kSubChunkXU4) : 0;
    const bool x_ok = (tid >= L::kStageXBaseTid) && (x_tk < T);
    const uint8_t* const x_base =
        x_ok ? (x_bytes + size_t(x_tk) * x_rbytes + size_t(x_seg) * 16u) : x_bytes;
    const int x_z = x_ok ? 16 : 0;

    auto stage_x = [&](int chunk, int slot) {
        if (tid >= L::kStageXBaseTid) {
            const unsigned sm = unsigned(__cvta_generic_to_shared(&u.st.sx[slot][x_tk][x_seg * 16]));
            const uint8_t* src = x_ok ? (x_base + size_t(chunk) * size_t(kSubChunkXBytes)) : x_bytes;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(x_z) : "memory");
        }
    };

    stage_x(st0.chunk, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

    const bool v0 = (m0 + g) < n_out;
    const bool v1 = (BM == 16) ? ((m0 + 8 + g) < n_out) : false;
    const int t0 = tw * 8 + 2 * tig;
    const int t1 = t0 + 1;
    const bool vt0 = t0 < T;
    const bool vt1 = t1 < T;
    const int tg = tw * 8 + g;
    const bool odd_kw = (kw & 1) != 0;   // warp-uniform: odd kw has 4B-aligned qs

    float sum_w[4][kNR] = {};
    float tmp_w[4][kNR] = {};

    auto eval_slot = [&](int slot) {
        const uint8_t* const blk0 = u.st.sw[slot][g] + kw * kBlockWBytes;
        const float dw0 = v0 ? q8_w32_smem_fp16(blk0) : 0.0f;
        const float dx0 = vt0 ? q8_w32_smem_fp16(u.st.sx[slot][t0] + kw * kBlockXBytes) : 0.0f;
        const float dx1 = vt1 ? q8_w32_smem_fp16(u.st.sx[slot][t1] + kw * kBlockXBytes) : 0.0f;
        const float sc0 = dw0 * dx0;
        const float sc1 = dw0 * dx1;

        if constexpr (BM == 16) {
            const uint8_t* const blk1 = u.st.sw[slot][g + 8] + kw * kBlockWBytes;
            const float dw1 = v1 ? q8_w32_smem_fp16(blk1) : 0.0f;
            const float sc2 = dw1 * dx0;
            const float sc3 = dw1 * dx1;

            // Half 0: qs[0..15] -> exact 8-elem sub-dots t = 0 (qs[0..7]) and t = 1 (qs[8..15])
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_w32_ld32_odd(blk0, 2 + tig * 4)
                                                 : q8_w32_ld32_even(blk0, tig))
                                       : 0u;
                const uint32_t a1 = v1 ? (odd_kw ? q8_w32_ld32_odd(blk1, 2 + tig * 4)
                                                 : q8_w32_ld32_even(blk1, tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    u.st.sx[slot][tg] + kw * kBlockXBytes + 4 + tig * 4);
                int32_t d[4];
                q8_w32_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[0][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[0][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[0][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[0][3] += sc3 * i2f_small(d[3] + kI2fMagic);

                q8_w32_mma_m16n8k16_z(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[1][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[1][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[1][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[1][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
            // Half 1: qs[16..31] -> exact 8-elem sub-dots t = 2 (qs[16..23]) and t = 3 (qs[24..31])
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_w32_ld32_odd(blk0, 18 + tig * 4)
                                                 : q8_w32_ld32_even(blk0, 4 + tig))
                                       : 0u;
                const uint32_t a1 = v1 ? (odd_kw ? q8_w32_ld32_odd(blk1, 18 + tig * 4)
                                                 : q8_w32_ld32_even(blk1, 4 + tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    u.st.sx[slot][tg] + kw * kBlockXBytes + 20 + tig * 4);
                int32_t d[4];
                q8_w32_mma_m16n8k16_z(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[2][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[2][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[2][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[2][3] += sc3 * i2f_small(d[3] + kI2fMagic);

                q8_w32_mma_m16n8k16_z(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[3][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[3][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[3][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[3][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
        } else {
            // BM == 8: half accumulators, zero-C mma.m8n8k16_z (PTX 9.5)
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_w32_ld32_odd(blk0, 2 + tig * 4)
                                                 : q8_w32_ld32_even(blk0, tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    u.st.sx[slot][tg] + kw * kBlockXBytes + 4 + tig * 4);
                int32_t d[2];
                q8_w32_mma_m8n8k16_z(d, tig < 2 ? a0 : 0u, b0);
                tmp_w[0][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[0][1] += sc1 * i2f_small(d[1] + kI2fMagic);

                q8_w32_mma_m8n8k16_z(d, tig >= 2 ? a0 : 0u, b0);
                tmp_w[1][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[1][1] += sc1 * i2f_small(d[1] + kI2fMagic);
            }
            {
                const uint32_t a0 = v0 ? (odd_kw ? q8_w32_ld32_odd(blk0, 18 + tig * 4)
                                                 : q8_w32_ld32_even(blk0, 4 + tig))
                                       : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                    u.st.sx[slot][tg] + kw * kBlockXBytes + 20 + tig * 4);
                int32_t d[2];
                q8_w32_mma_m8n8k16_z(d, tig < 2 ? a0 : 0u, b0);
                tmp_w[2][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[2][1] += sc1 * i2f_small(d[1] + kI2fMagic);

                q8_w32_mma_m8n8k16_z(d, tig >= 2 ? a0 : 0u, b0);
                tmp_w[3][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[3][1] += sc1 * i2f_small(d[1] + kI2fMagic);
            }
        }
    };

    int w_idx = 0;
    int it_idx = 0;
    int cur = 0;

#pragma unroll 1
    for (;;) {
        const StageSpec si = stage_spec(w_idx, it_idx, chunks);
        const StageSpec nxt = next_stage_spec(w_idx, it_idx, chunks);
        const bool has_nxt = (nxt.chunk >= 0);

        if (has_nxt) {
            stage_w(nxt.chunk, cur ^ 1);
            stage_x(nxt.chunk, cur ^ 1);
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

        eval_slot(cur);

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

        // All warps finish reading u.st[cur] before the next stage overwrites u.st[cur]
        // or before the epilogue writes into u.red.
        __syncthreads();

        if (!has_nxt) break;
        if (si.is_last) {
            ++w_idx;
            it_idx = 0;
        } else {
            ++it_idx;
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
    if constexpr (L::kSinglePassEpilogue) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            u.red[kw][t][t0][g] = sum_w[t][0];
            u.red[kw][t][t1][g] = sum_w[t][1];
        }
        __syncthreads();

        constexpr int kEpiThreads = kTileCols * BM;   // 256
        if (tid < kEpiThreads) {
            const int erow = tid & 7;
            const int ecol = tid >> 3;
            const int row = m0 + erow;
            if (ecol < T && row < n_out) {
                float c[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const float a04 = u.red[0][t][ecol][erow] + u.red[4][t][ecol][erow];
                    const float a26 = u.red[2][t][ecol][erow] + u.red[6][t][ecol][erow];
                    const float a15 = u.red[1][t][ecol][erow] + u.red[5][t][ecol][erow];
                    const float a37 = u.red[3][t][ecol][erow] + u.red[7][t][ecol][erow];
                    c[t] = (a04 + a26) + (a15 + a37);
                }
                y[size_t(ecol) * size_t(n_out) + size_t(row)] = (c[0] + c[2]) + (c[1] + c[3]);
            }
        }
    } else {
        // BM == 16: 2-pass epilogue fitting exactly inside 32.0 KiB static SMEM
        constexpr int kEpiThreads = kTileCols * BM;   // 512
        const int erow = tid & 15;
        const int ecol = tid >> 4;
        const int row = m0 + erow;
        const bool evalid = (tid < kEpiThreads) && (ecol < T) && (row < n_out);

        float c0 = 0.0f;
        float c1 = 0.0f;

        // Pass 0: sub-dots t = 0, 1
        u.red[kw][0][t0][g] = sum_w[0][0];
        u.red[kw][0][t1][g] = sum_w[0][1];
        u.red[kw][0][t0][g + 8] = sum_w[0][2];
        u.red[kw][0][t1][g + 8] = sum_w[0][3];
        u.red[kw][1][t0][g] = sum_w[1][0];
        u.red[kw][1][t1][g] = sum_w[1][1];
        u.red[kw][1][t0][g + 8] = sum_w[1][2];
        u.red[kw][1][t1][g + 8] = sum_w[1][3];
        __syncthreads();

        if (evalid) {
            const float a04 = u.red[0][0][ecol][erow] + u.red[4][0][ecol][erow];
            const float a26 = u.red[2][0][ecol][erow] + u.red[6][0][ecol][erow];
            const float a15 = u.red[1][0][ecol][erow] + u.red[5][0][ecol][erow];
            const float a37 = u.red[3][0][ecol][erow] + u.red[7][0][ecol][erow];
            c0 = (a04 + a26) + (a15 + a37);

            const float b04 = u.red[0][1][ecol][erow] + u.red[4][1][ecol][erow];
            const float b26 = u.red[2][1][ecol][erow] + u.red[6][1][ecol][erow];
            const float b15 = u.red[1][1][ecol][erow] + u.red[5][1][ecol][erow];
            const float b37 = u.red[3][1][ecol][erow] + u.red[7][1][ecol][erow];
            c1 = (b04 + b26) + (b15 + b37);
        }
        __syncthreads();

        // Pass 1: sub-dots t = 2, 3
        u.red[kw][0][t0][g] = sum_w[2][0];
        u.red[kw][0][t1][g] = sum_w[2][1];
        u.red[kw][0][t0][g + 8] = sum_w[2][2];
        u.red[kw][0][t1][g + 8] = sum_w[2][3];
        u.red[kw][1][t0][g] = sum_w[3][0];
        u.red[kw][1][t1][g] = sum_w[3][1];
        u.red[kw][1][t0][g + 8] = sum_w[3][2];
        u.red[kw][1][t1][g + 8] = sum_w[3][3];
        __syncthreads();

        if (evalid) {
            const float a04 = u.red[0][0][ecol][erow] + u.red[4][0][ecol][erow];
            const float a26 = u.red[2][0][ecol][erow] + u.red[6][0][ecol][erow];
            const float a15 = u.red[1][0][ecol][erow] + u.red[5][0][ecol][erow];
            const float a37 = u.red[3][0][ecol][erow] + u.red[7][0][ecol][erow];
            const float c2 = (a04 + a26) + (a15 + a37);

            const float b04 = u.red[0][1][ecol][erow] + u.red[4][1][ecol][erow];
            const float b26 = u.red[2][1][ecol][erow] + u.red[6][1][ecol][erow];
            const float b15 = u.red[1][1][ecol][erow] + u.red[5][1][ecol][erow];
            const float b37 = u.red[3][1][ecol][erow] + u.red[7][1][ecol][erow];
            const float c3 = (b04 + b26) + (b15 + b37);

            y[size_t(ecol) * size_t(n_out) + size_t(row)] = (c0 + c2) + (c1 + c3);
        }
    }
#else
    (void) w0; (void) y0; (void) n0; (void) b0;
    (void) w1; (void) y1; (void) n1; (void) b1;
    (void) w2; (void) y2; (void) n2;
    (void) xq_; (void) n_in; (void) T;
#endif
}

static bool q8_tc_exact_w32_device_ready(cudaStream_t stream, int& dev_out) {
    dev_out = -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> ready[64];
    int cap = ready[dev].load(std::memory_order_acquire);
    if (cap == 0) {
        cudaFuncAttributes fa{};
        const cudaError_t ferr = cudaFuncGetAttributes(&fa, q8_0_tc_exact_w32_kernel<16>);
        if (ferr != cudaSuccess) {
            (void) cudaGetLastError();
            cap = -1;
        } else {
            cap = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80) ? 1 : -1;
        }
        ready[dev].store(cap, std::memory_order_release);
    }
    if (cap <= 0) return false;
    static std::atomic<int> carveout[64];
    if (carveout[dev].load(std::memory_order_acquire) == 0) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
            (void) cudaFuncSetAttribute(q8_0_tc_exact_w32_kernel<16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaFuncSetAttribute(q8_0_tc_exact_w32_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaGetLastError();
            carveout[dev].store(1, std::memory_order_release);
        } else {
            (void) cudaGetLastError();
        }
    }
    dev_out = dev;
    return true;
}

static bool q8_tc_exact_w32_ptr_local_vram(const void* ptr, int dev) {
    cudaPointerAttributes pattr{};
    const cudaError_t perr = cudaPointerGetAttributes(&pattr, ptr);
    if (perr != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return pattr.type == cudaMemoryTypeDevice && pattr.device == dev;
}

static bool q8_tc_exact_w32_launch_impl(
    const void* x_q8_1, int n_in, int ncols,
    const void* w0, float* y0, int n0,
    const void* w1, float* y1, int n1,
    const void* w2, float* y2, int n2,
    void* stream) {
    const int pmode = strata::program::batch_window_planner::planner_mode();
    if (!q8_tc_exact_w32::eligible_multi(
            pmode, g_multi_exact, n_in, ncols, STRATA_VERIFY_MAX_T,
            reinterpret_cast<std::uintptr_t>(x_q8_1),
            reinterpret_cast<std::uintptr_t>(w0), reinterpret_cast<std::uintptr_t>(y0), n0,
            reinterpret_cast<std::uintptr_t>(w1), reinterpret_cast<std::uintptr_t>(y1), n1,
            reinterpret_cast<std::uintptr_t>(w2), reinterpret_cast<std::uintptr_t>(y2), n2)) {
        return false;
    }
    if (!stream) return false;

    const auto& reg = q8_packed_registry();
    if (reg.count(w0) != 0) return false;
    if (n1 > 0 && reg.count(w1) != 0) return false;
    if (n2 > 0 && reg.count(w2) != 0) return false;

    const auto cs = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (!q8_tc_exact_w32_device_ready(cs, dev)) return false;

    if (!q8_tc_exact_w32_ptr_local_vram(x_q8_1, dev) || !q8_tc_exact_w32_ptr_local_vram(w0, dev)) return false;
    if (n1 > 0 && !q8_tc_exact_w32_ptr_local_vram(w1, dev)) return false;
    if (n2 > 0 && !q8_tc_exact_w32_ptr_local_vram(w2, dev)) return false;

#if defined(STRATA_PAIRED_Q8_BUILD) && STRATA_VERIFY_MAX_T == 32 && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
    if(paired_active && pmode==1 && cuda_provider::paired_shape(n_in,ncols,n0,n1,n2) &&
       q8_tc_exact_w32_ptr_local_vram(y0,dev) && (!n1 || q8_tc_exact_w32_ptr_local_vram(y1,dev)) &&
       (!n2 || q8_tc_exact_w32_ptr_local_vram(y2,dev)) &&
       paired_q8::run(x_q8_1,n_in,ncols,w0,y0,n0,w1,y1,n1,w2,y2,n2,stream)) {
        launch_check();
        strata::dispatch::note("paired_q8_w32");
        return true;
    }
#endif
    const int total_out = n0 + n1 + n2;
    const int bm = q8_tc_exact_w32::tile_rows_for(total_out);
    const q8_tc_exact_w32::MultiGrid mg = q8_tc_exact_w32::compute_multi_grid(bm, n0, n1, n2);
    if (mg.total <= 0) return false;

    const auto* p0 = static_cast<const uint8_t*>(w0);
    const auto* p1 = static_cast<const uint8_t*>(w1);
    const auto* p2 = static_cast<const uint8_t*>(w2);
    const auto* xq = static_cast<const Q81Block*>(x_q8_1);
    const dim3 grid(static_cast<unsigned>(mg.total));
    const dim3 block(static_cast<unsigned>(q8_tc_exact_w32::kThreads));

    if (bm == 8) {
        launch_pdl(q8_0_tc_exact_w32_kernel<8>, grid, block, 0, cs,
                   p0, y0, n0, mg.b0, p1, y1, n1, mg.b1, p2, y2, n2, xq, n_in, ncols);
    } else {
        launch_pdl(q8_0_tc_exact_w32_kernel<16>, grid, block, 0, cs,
                   p0, y0, n0, mg.b0, p1, y1, n1, mg.b1, p2, y2, n2, xq, n_in, ncols);
    }
    launch_check();
    return true;
}

static bool q8_tc_exact_w32_try_single(const void* weights, const void* x_q8_1, float* y,
                                       int n_in, int n_out, int ncols, void* stream) {
    return q8_tc_exact_w32_launch_impl(x_q8_1, n_in, ncols,
                                       weights, y, n_out,
                                       nullptr, nullptr, 0,
                                       nullptr, nullptr, 0,
                                       stream);
}

#else

[[maybe_unused]] static bool q8_tc_exact_w32_launch_impl(
    const void*, int, int,
    const void*, float*, int,
    const void*, float*, int,
    const void*, float*, int,
    void*) {
    return false;
}

[[maybe_unused]] static bool q8_tc_exact_w32_try_single(
    const void*, const void*, float*, int, int, int, void*) {
    return false;
}

#endif

}  // namespace
