// src/kernels/cuda/q6k_tc_exact.cuh - Clean-room MIT 0-ULP coalesced cp.async.cg + exact-4
// mma.m16n8k16 Q6_K wide MMVQ kernel (sm_80+, opt-in via STRATA_Q6K_TC_EXACT=1|2, ncols = 9..16).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Included inside namespace strata::kernels in native_mmvq.cu (compiled with identical compiler
// flags as native_mmvq_multi_kernel) right before native_q6_k_mmvq, after Q6KBlock, Q81Block,
// i2f_small, kI2fMagic, MAX_NCOLS, g_multi_exact, launch_pdl, and launch_check are defined.
//
// Design & 0-ULP Proof (v3 zero-spill 2-CTA/SM architecture):
//   - Eliminates both bottlenecks of native_mmvq_multi_kernel<Q6KTraits, 16, 4, 1|2> on lm_head
//     (2048 -> 248320 Q6_K, 417 MB/win) and dense Q6_K projections:
//       (1) replaces uncoalesced scalar LDG.U16 weight reads on 210B stride with 16B-aligned
//           L1-bypassing cp.async.cg into double-buffered sw[2][16][240] (7.5 KiB, 0 bank conflicts)
//           with exact zero-OOB scalar boundary fixup for tensor head/tail edges, and
//       (2) replaces 16-col x_q8_1 L1/L2 reloading + dp4a/I2F compute with single-buffered
//           L2-resident sx[16][304] (4.75 KiB, 0 bank conflicts) + exact-4 tig-masked mma.m16n8k16_z.
//   - Zero-spill REG <= 64 design at full 2 CTAs/SM (1,024 threads/SM = 32 warps/SM):
//       * Persistent warp-fold accumulator sm.sum[8][4][16][16] (32 KiB SMEM, touched only 4x total
//         per CTA at is_last_it) eliminates 16 sum_w registers AND merges the 2-pass epilogue into
//         a single 0-bank-conflict reduction pass (saving 2 __syncthreads() + 16 stores/thread).
//       * Total static SMEM = 45,312 B (+1,024 B runtime = 46,336 B <= 48 KiB static limit;
//         2 CTAs/SM = 92,672 B <= 100 KiB with cudaFuncAttributePreferredSharedMemoryCarveout=100).
//       * Output-only zero-C mma.m16n8k16_z eliminates 32 MOV RZ insns/warp/superblock; direct
//         float/int8 scale loads eliminate half2/sc_pack overhead; 32-bit SMEM indexing and cold-path
//         st_row recomputation keep peak live GPRs ~52 <= 64 (STACK:0, LOCAL:0).
//   - 512 threads = KW=8 x TW=2 warps partition staging 1:1 with zero overlap and zero idle threads
//     (tid < 224 stages 16x14 weight uint4s; tid >= 224 stages 16x18 activation uint4s).
//   - Preserves bit-for-bit identical arithmetic to Q6KTraits + q6_q8_dot_sc + native_mmvq_multi_kernel:
//       * Warp kw in [0..7] maps directly to Q6KTraits lane = 4*kw + w4 (w4 in 0..3):
//         n = kw>>2, sub32 = (kw>>1)&1, half16 = kw&1, b0 = 4*n+sub32, b1 = b0+2.
//       * One ql + one qh SMEM read per thread decodes both b0 and b1 signed int8 weights via
//         exact 2-insn sub32_bytes ((x + 0x60606060) ^ 0x80808080).
//       * For each w4 in 0..3, tig-masked mma.sync.aligned.m16n8k16 computes the exact 4-element
//         int32 dp4a for b0 and b1 (|dp| <= 16384, |dp*sc| <= 2^21 < 2^22 -> i2f_small exact).
//       * Exact q6_q8_dot_sc order: s = 0.0f; s += d8_0 * f0; s += d8_1 * f1; tmp_w[w4] += d * s.
//       * Superblocks are visited in exact (w = 0..3, it = 0..nit-1) order (chunk = w + 4*it),
//         folded into sm.sum in exact w = 0,1,2,3 order, and reduced in exact XOR-butterfly tree
//         ((0+4)+(2+6)) + ((1+5)+(3+7)) then (c0+c2)+(c1+c3).
//   - Zero extra VRAM (+0 MiB), 1 kernel covering all ncols = 9..16, PDL stage-0 weight prefetch.
#pragma once

namespace {

#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
[[maybe_unused]] static int q6k_tc_exact_mode() {
    static const int mode = q6k_tc_exact::parse_mode(std::getenv("STRATA_Q6K_TC_EXACT"));
    return mode;
}
#else
[[maybe_unused]] static int q6k_tc_exact_mode() { return 0; }
#endif

#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && (STRATA_VERIFY_MAX_T > 8)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ float q6k_tc_smem_fp16(const uint8_t* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p)));
}

__device__ __forceinline__ uint32_t q6k_tc_smem_ld32_b2(const uint8_t* p) {
    const auto* u16 = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(u16[0]) | (uint32_t(u16[1]) << 16);
}

__device__ __forceinline__ uint32_t q6k_tc_sub32(uint32_t x) {
    return (x + 0x60606060u) ^ 0x80808080u;
}

__device__ __forceinline__ void q6k_tc_mma_m16n8k16_z(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(z));
}
#endif

// Plain xq_ / y_ pointer parameters for PDL (pdl.hpp: STRATA_PDL_RESTRICT bound inside body after pdl_wait()).
template <bool Head>
__global__ void __launch_bounds__(q6k_tc_exact::kThreadsPerCta, 2)
q6k_tc_exact_kernel(const uint8_t* __restrict__ weights,
                    const Q81Block* xq_,
                    float* y_,
                    int input_size,
                    int output_size,
                    int columns) {
    const int n_in = Head ? 2048 : input_size;
    const int n_out = output_size;
    const int T = Head ? 16 : columns;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace q6k_tc_exact;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;   // 0..31
    const int kw = warp & 7;     // 0..7 -> exact Q6KTraits (n, sub32, half16)
    const int tw = warp >> 3;    // 0..1 -> token tile [tw*8 .. tw*8 + 7]
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int m0 = int(blockIdx.x) * kTileRows;
    const int chunks = n_in >> 8;   // n_in / 256 >= 1
    const size_t w_rbytes = size_t(chunks) * size_t(kBlockWBytes);
    const size_t x_rbytes = size_t(chunks) * size_t(kChunkXBytes);
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + size_t(n_out) * w_rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ struct {
        alignas(16) uint8_t sw[2][kTileRows][kSmemWStride];          //  7,680 B (double-buffered weights, 0 bank conflicts)
        alignas(16) uint8_t sx[kTileCols][kSmemXStride];             //  4,864 B (single-buffered L2 x, 0 bank conflicts)
        alignas(16) float   sum[kWarpsK][4][kTileCols][kRedStride];  // 32,768 B (persistent sum_w + 1-pass epilogue)
    } sm;

    // Disjoint 512-thread cp.async.cg staging (1 load/thread, 0 overlap, 0 idle threads):
    //   is_w (tid < 224):   weights (16 rows x 14 uint4s = 224)
    //   !is_w (tid >= 224): activations (16 cols x 18 uint4s = 288)
    const bool is_w = (tid < kStageWCount);
    const int st_idx = is_w ? tid : (tid - kStageXBaseTid);
    const int st_row_init = is_w ? (st_idx / kStageWU4) : (st_idx / kChunkXU4);
    const int st_seg_init = is_w ? (st_idx - st_row_init * kStageWU4) : (st_idx - st_row_init * kChunkXU4);
    const bool st_ok = Head || (is_w ? ((m0 + st_row_init) < n_out) : (st_row_init < T));
    const unsigned st_smem0 = is_w
        ? unsigned(__cvta_generic_to_shared(&sm.sw[0][st_row_init][st_seg_init * 16]))
        : unsigned(__cvta_generic_to_shared(&sm.sx[st_row_init][st_seg_init * 16]));
    const unsigned st_seg16 = unsigned(st_seg_init * 16);
    const bool tile_has_edge = !Head && (((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + kTileRows >= n_out));

    uintptr_t st_base = is_w ? (w_lo + size_t(st_ok ? (m0 + st_row_init) : 0) * w_rbytes) : 0u;

    auto issue_w = [&](int c, int slot) {
        const uintptr_t raw = st_base + size_t(c) * size_t(kBlockWBytes);
        const uintptr_t base16 = raw & ~uintptr_t(15);
        const uintptr_t addr = base16 + size_t(st_seg16);
        // Full head rows start on 16-byte boundaries. The last load ends at 7*208 + 224 = 1680.
        const bool full16 = Head || (st_ok && (addr >= w_lo) && (addr + 16u <= w_hi));
        const uintptr_t src = full16 ? addr : safe16;
        const int z = full16 ? 16 : 0;
        const unsigned sm_addr = st_smem0 + (slot ? unsigned(kSmemWSlotBytes) : 0u);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(sm_addr), "l"(src), "r"(z) : "memory");
    };

    // Prefetch chunk 0 constant weights BEFORE waiting for predecessor kernel's activations (REVIEW-NV S4: wait before trigger).
    if (is_w) issue_w(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;
    const uintptr_t x_lo = reinterpret_cast<uintptr_t>(xq);
    if (!is_w) {
        st_base = st_ok ? (x_lo + size_t(st_row_init) * x_rbytes + size_t(st_seg16)) : x_lo;
    }

    auto issue_x = [&](int c) {
        const uintptr_t src = st_ok ? (st_base + size_t(c) * size_t(kChunkXBytes)) : x_lo;
        const int z = st_ok ? 16 : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(st_smem0), "l"(src), "r"(z) : "memory");
    };

    const KwCoords kc = kw_coords(kw);
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = Head || r0 < n_out;
    const bool v1 = Head || r1 < n_out;
    const uint32_t off_pack =
        uint32_t((w_lo + size_t(v0 ? r0 : 0) * w_rbytes) & 15u) |
        (uint32_t((w_lo + size_t(v1 ? r1 : 0) * w_rbytes) & 15u) << 4);

    const int t0 = tw * 8 + 2 * tig;
    const int t1 = t0 + 1;
    const bool vt0 = Head || t0 < T;
    const bool vt1 = Head || t1 < T;
    const int tg = tw * 8 + g;

    // Original scatter hits each bank four times per warp. XOR two column bits into
    // the low five address bits. Apply the same permutation to the epilogue reads.
    auto sum_at = [&](int k, int w, int t, int r) -> float& {
        return sm.sum[k][w][t ^ ((t >> 2) & 1)][r ^ ((t & 2) << 2)];
    };

    float tmp_w[4][4] = {};
    int chunk = 0;

#pragma unroll (Head ? 8 : 1)
    for (int step = 0; step < chunks; ++step) {
        const int cur = step & 1;
        const bool is_first_it = chunk_is_first_it(chunk);
        const bool is_last_it = chunk_is_last_it(chunk, chunks);
        const int nxt_chunk = next_chunk(chunk, chunks);

        // Stage current chunk's L2-resident activations into single-buffered sm.sx while sw[cur] finishes arriving.
        if (!is_w) issue_x(chunk);
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");

        // Exact zero-OOB scalar boundary fixup for unaligned head/tail 16B weight edges (cold path).
        if (tile_has_edge && is_w && st_ok && (chunk == 0 || chunk == chunks - 1)) {
            const int w_row = tid / kStageWU4;
            const uintptr_t raw = st_base + size_t(chunk) * size_t(kBlockWBytes);
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + size_t(st_seg16);
            if ((addr < w_lo) || (addr + 16u > w_hi)) {
                const uintptr_t lo = (addr > raw) ? addr : raw;
                const uintptr_t hi = (addr + 16u < raw + size_t(kBlockWBytes))
                                         ? (addr + 16u)
                                         : (raw + size_t(kBlockWBytes));
                for (uintptr_t p = lo; p < hi; ++p) {
                    sm.sw[cur][w_row][int(p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
        __syncthreads();

        // Overlap NEXT superblock's HBM weight prefetch into sm.sw[cur ^ 1] with THIS superblock's compute.
        if (step + 1 < chunks) {
            if (is_w) issue_w(nxt_chunk, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        // Load scales and decode Q6_K weights directly from sm.sw[cur] (off0/off1 die before MMA loop!).
        float d0, d1;
        int sc0_r0, sc1_r0, sc0_r1, sc1_r1;
        uint32_t a0_r0, a0_r1, a1_r0, a1_r1;
        {
            const uint32_t c2 = uint32_t(chunk << 1);
            const uint32_t off0 = Head ? c2 : ((off_pack & 15u) + c2) & 15u;
            const uint32_t off1 = Head ? c2 : (((off_pack >> 4) & 15u) + c2) & 15u;
            auto unpack = [&](const uint8_t* p) {
                if constexpr (Head) {
                    if ((chunk & 1) == 0) return *reinterpret_cast<const uint32_t*>(p);
                    const auto* aligned = reinterpret_cast<const uint32_t*>(p - 2);
                    return __funnelshift_r(aligned[0], aligned[1], 16);
                }
                return q6k_tc_smem_ld32_b2(p);
            };
            d0 = v0 ? q6k_tc_smem_fp16(&sm.sw[cur][g][off0 + 208u]) : 0.0f;
            d1 = v1 ? q6k_tc_smem_fp16(&sm.sw[cur][g + 8][off1 + 208u]) : 0.0f;
            sc0_r0 = v0 ? int(static_cast<int8_t>(sm.sw[cur][g][off0 + 192u + uint32_t(kc.sc0_idx)])) : 0;
            sc1_r0 = v0 ? int(static_cast<int8_t>(sm.sw[cur][g][off0 + 192u + uint32_t(kc.sc1_idx)])) : 0;
            sc0_r1 = v1 ? int(static_cast<int8_t>(sm.sw[cur][g + 8][off1 + 192u + uint32_t(kc.sc0_idx)])) : 0;
            sc1_r1 = v1 ? int(static_cast<int8_t>(sm.sw[cur][g + 8][off1 + 192u + uint32_t(kc.sc1_idx)])) : 0;

            const uint32_t ql0 = v0 ? unpack(&sm.sw[cur][g][off0 + uint32_t(kc.ql_off + tig * 4)]) : 0u;
            const uint32_t ql1 = v1 ? unpack(&sm.sw[cur][g + 8][off1 + uint32_t(kc.ql_off + tig * 4)]) : 0u;
            const uint32_t qh0 =
                v0 ? (unpack(&sm.sw[cur][g][off0 + 128u + uint32_t(kc.qh_off + tig * 4)]) >> kc.vh_shift) : 0u;
            const uint32_t qh1 =
                v1 ? (unpack(&sm.sw[cur][g + 8][off1 + 128u + uint32_t(kc.qh_off + tig * 4)]) >> kc.vh_shift) : 0u;

            a0_r0 = q6k_tc_sub32((ql0 & 0x0f0f0f0fu) | ((qh0 << 4) & 0x30303030u));
            a0_r1 = q6k_tc_sub32((ql1 & 0x0f0f0f0fu) | ((qh1 << 4) & 0x30303030u));
            a1_r0 = q6k_tc_sub32(((ql0 >> 4) & 0x0f0f0f0fu) | (qh0 & 0x30303030u));
            a1_r1 = q6k_tc_sub32(((ql1 >> 4) & 0x0f0f0f0fu) | (qh1 & 0x30303030u));
        }

        const float d8_00 = vt0 ? q6k_tc_smem_fp16(&sm.sx[t0][kc.b0 * kBlockXBytes]) : 0.0f;
        const float d8_01 = vt1 ? q6k_tc_smem_fp16(&sm.sx[t1][kc.b0 * kBlockXBytes]) : 0.0f;
        const float d8_10 = vt0 ? q6k_tc_smem_fp16(&sm.sx[t0][kc.b1 * kBlockXBytes]) : 0.0f;
        const float d8_11 = vt1 ? q6k_tc_smem_fp16(&sm.sx[t1][kc.b1 * kBlockXBytes]) : 0.0f;
        const uint32_t xb0 = *reinterpret_cast<const uint32_t*>(
            &sm.sx[tg][kc.b0 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4]);
        const uint32_t xb1 = *reinterpret_cast<const uint32_t*>(
            &sm.sx[tg][kc.b1 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4]);

        if (is_first_it) {
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                tmp_w[w4][0] = 0.0f;
                tmp_w[w4][1] = 0.0f;
                tmp_w[w4][2] = 0.0f;
                tmp_w[w4][3] = 0.0f;
            }
        }

        // Exact 4-element sub-dots w4 = 0..3 matching Q6KTraits lane = 4*kw + w4 and q6_q8_dot_sc order.
#pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
            int32_t dp[4];
            q6k_tc_mma_m16n8k16_z(dp, a0_r0, a0_r1, (tig == w4) ? xb0 : 0u);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            s0 += d8_00 * i2f_small(dp[0] * sc0_r0 + kI2fMagic);
            s1 += d8_01 * i2f_small(dp[1] * sc0_r0 + kI2fMagic);
            s2 += d8_00 * i2f_small(dp[2] * sc0_r1 + kI2fMagic);
            s3 += d8_01 * i2f_small(dp[3] * sc0_r1 + kI2fMagic);

            q6k_tc_mma_m16n8k16_z(dp, a1_r0, a1_r1, (tig == w4) ? xb1 : 0u);
            s0 += d8_10 * i2f_small(dp[0] * sc1_r0 + kI2fMagic);
            s1 += d8_11 * i2f_small(dp[1] * sc1_r0 + kI2fMagic);
            s2 += d8_10 * i2f_small(dp[2] * sc1_r1 + kI2fMagic);
            s3 += d8_11 * i2f_small(dp[3] * sc1_r1 + kI2fMagic);

            tmp_w[w4][0] += d0 * s0;
            tmp_w[w4][1] += d0 * s1;
            tmp_w[w4][2] += d1 * s2;
            tmp_w[w4][3] += d1 * s3;
        }

        if (is_last_it) {
            if (chunk_warp(chunk) == 0) {
#pragma unroll
                for (int w4 = 0; w4 < 4; ++w4) {
                    sum_at(kw,w4,t0,g)     = tmp_w[w4][0];
                    sum_at(kw,w4,t1,g)     = tmp_w[w4][1];
                    sum_at(kw,w4,t0,g + 8) = tmp_w[w4][2];
                    sum_at(kw,w4,t1,g + 8) = tmp_w[w4][3];
                }
            } else {
#pragma unroll
                for (int w4 = 0; w4 < 4; ++w4) {
                    sum_at(kw,w4,t0,g)     += tmp_w[w4][0];
                    sum_at(kw,w4,t1,g)     += tmp_w[w4][1];
                    sum_at(kw,w4,t0,g + 8) += tmp_w[w4][2];
                    sum_at(kw,w4,t1,g + 8) += tmp_w[w4][3];
                }
            }
        }
        chunk = nxt_chunk;
        // Ensures all threads finished reading sm.sw[cur]/sm.sx (and on final step publishes sm.sum to epilogue).
        __syncthreads();
    }

    // Match native_mmvq_multi_kernel's +0.0f folds for inactive warps when chunks < 4 (signed-zero parity).
    if (chunks < 4) {
        for (int wr = chunks; wr < 4; ++wr) {
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                sum_at(kw,w4,t0,g)     += 0.0f;
                sum_at(kw,w4,t1,g)     += 0.0f;
                sum_at(kw,w4,t0,g + 8) += 0.0f;
                sum_at(kw,w4,t1,g + 8) += 0.0f;
            }
        }
        __syncthreads();
    }

    // Single-pass exact XOR-butterfly tree reduction directly from sm.sum[8][4][16][16] (0 read bank conflicts).
    if (tid < 256) {
        const int erow = tid & 15;
        const int ecol = tid >> 4;
        const int row = m0 + erow;
        if (ecol < T && row < n_out) {
            auto red_w4 = [&](int w4) {
                return ((sum_at(0,w4,ecol,erow) + sum_at(4,w4,ecol,erow)) +
                        (sum_at(2,w4,ecol,erow) + sum_at(6,w4,ecol,erow))) +
                       ((sum_at(1,w4,ecol,erow) + sum_at(5,w4,ecol,erow)) +
                        (sum_at(3,w4,ecol,erow) + sum_at(7,w4,ecol,erow)));
            };
            const float s02 = red_w4(0) + red_w4(2);
            const float s13 = red_w4(1) + red_w4(3);
            y[size_t(ecol) * size_t(n_out) + size_t(row)] = s02 + s13;
        }
    }
#else
    (void) weights; (void) xq_; (void) y_; (void) n_in; (void) n_out; (void) T;
#endif
}

// Each instantiation has a separate capability cache. A missing fast image
// must not disable the checked kernel on the same device.
template <bool Head>
static bool q6k_tc_exact_arch_ok(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> ready[64];
    int cap = ready[dev].load(std::memory_order_acquire);
    if (cap == 0) {
        // Under CUDA_MODULE_LOADING=LAZY inside graph capture, first-use kernel queries/attributes
        // require relaxed thread capture mode (matches dense_i8_tc_k512_hw_ok / gr_up_soa4_cluster_ok).
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        cudaFuncAttributes fa{};
        const cudaError_t ferr = cudaFuncGetAttributes(&fa, q6k_tc_exact_kernel<Head>);
        if (ferr != cudaSuccess) {
            (void) cudaGetLastError();
            cap = -1;
        } else {
            cap = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                   fa.maxThreadsPerBlock >= q6k_tc_exact::kThreadsPerCta) ? 1 : -1;
            if (cap > 0) {
                // Request 100 KiB SMEM carveout so 2 CTAs/SM (2 x 46.3 KiB = 92.7 KiB) stay resident on sm_80..sm_120.
                if (cudaFuncSetAttribute(q6k_tc_exact_kernel<Head>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) !=
                    cudaSuccess) {
                    (void) cudaGetLastError();
                }
            }
        }
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        ready[dev].store(cap, std::memory_order_release);
    }
    return cap > 0;
}

static bool q6k_tc_exact_ptr_local_vram(const void* ptr, int dev) {
    cudaPointerAttributes pattr{};
    const cudaError_t perr = cudaPointerGetAttributes(&pattr, ptr);
    if (perr != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return pattr.type == cudaMemoryTypeDevice && pattr.device == dev;
}

static bool q6k_tc_exact_launch(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int ncols, void* stream) {
    const int mode = q6k_tc_exact_mode();
    if (mode == 0 || n_out <= 0) return false;
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || stream == nullptr) return false;
    if (!q6k_tc_exact::eligible(mode, g_multi_exact, n_in, n_out, ncols, MAX_NCOLS,
                                reinterpret_cast<std::uintptr_t>(weights),
                                reinterpret_cast<std::uintptr_t>(x_q8_1),
                                reinterpret_cast<std::uintptr_t>(y), true, true)) {
        return false;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    // A positive multiple of 16 rows prevents staging data past the end.
    // Eight 210-byte blocks give a 16-byte aligned stride.
    const bool head = n_in == 2048 && ncols == 16 && n_out % q6k_tc_exact::kTileRows == 0 &&
                      !(reinterpret_cast<uintptr_t>(weights) & 15u) && q6k_tc_exact_arch_ok<true>(dev);
    if (!head && !q6k_tc_exact_arch_ok<false>(dev)) return false;
    if (!q6k_tc_exact_ptr_local_vram(weights, dev) || !q6k_tc_exact_ptr_local_vram(x_q8_1, dev)) {
        return false;
    }

    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(unsigned((size_t(n_out) + q6k_tc_exact::kTileRows - 1) / q6k_tc_exact::kTileRows));
    const dim3 block(q6k_tc_exact::kThreadsPerCta);

    if (head)
        launch_pdl(q6k_tc_exact_kernel<true>, grid, block, 0, s, w, x, y, n_in, n_out, ncols);
    else
        launch_pdl(q6k_tc_exact_kernel<false>, grid, block, 0, s, w, x, y, n_in, n_out, ncols);
    launch_check();
    strata::dispatch::note("q6k_tc_exact");
    return true;
}

#else

[[maybe_unused]] static bool q6k_tc_exact_launch(const void*, const void*, float*, int, int, int, void*) {
    (void) q6k_tc_exact_mode();
    return false;
}

#endif  // !__HIPCC__ && !STRATA_GPU_METAL && STRATA_VERIFY_MAX_T > 8

}  // namespace
