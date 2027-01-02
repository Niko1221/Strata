// engine/src/kernels/cuda/t32_dense_exact.cuh
// 512-thread (2 CTAs/SM) single-pass 0-ULP Q6_K and Q8_0 Tensor Core MMVQ kernels for T = 17..32
// (sm_80+, opt-in via STRATA_T32_DENSE_EXACT=1|2|3 on STRATA_WINDOW_MAX_T > 16 builds).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Included inside namespace strata::kernels in native_mmvq.cu after Q81Block, i2f_small,
// kI2fMagic, g_multi_exact, q8_packed_registry, launch_pdl, and launch_check.
#pragma once

namespace {

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && \
    (STRATA_VERIFY_MAX_T > 16)

[[maybe_unused]] static int t32_dense_exact_mode() {
    static const int mode = t32_dense_exact::parse_mode(std::getenv("STRATA_T32_DENSE_EXACT"));
    return mode;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ float t32_smem_fp16(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t t32_ld32_even(const uint8_t* blk, int word_idx) {
    const auto* u = reinterpret_cast<const uint32_t*>(blk);
    return __funnelshift_r(u[word_idx], u[word_idx + 1], 16u);
}

__device__ __forceinline__ uint32_t t32_ld32_odd(const uint8_t* blk, int byte_off) {
    return *reinterpret_cast<const uint32_t*>(blk + byte_off);
}

// 2B-aligned 32-bit SMEM load (exact for 210B Q6_K superblocks at any even offset)
__device__ __forceinline__ uint32_t t32_smem_ld32_b2(const uint8_t* p) {
    const auto* h = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(h[0]) | (uint32_t(h[1]) << 16);
}

// Vectorized 4-lane byte subtract by 32 (q6 in [0..63] -> signed [-32..31])
__device__ __forceinline__ uint32_t t32_q6_sub32(uint32_t u) {
    return __vsub4(u, 0x20202020u);
}

// Output-only zero-C mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 (PTX 9.5)
__device__ __forceinline__ void t32_mma_m8n8k16_z(int32_t (&d)[2], uint32_t a0, uint32_t b0) {
    const int32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %4};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a0), "r"(b0), "r"(z));
}
#endif

// ============================================================================
// Kernel 1: 512-thread (2 CTAs/SM) 0-ULP Q8_0 Fast T=17..32 (1/2/3-matrix fused)
// ============================================================================
__global__ void __launch_bounds__(t32_dense_exact::kThreads, 2)
q8_0_tc_exact_w32_fast_kernel(const uint8_t* __restrict__ w0, float* y0, int n0, int b0,
                              const uint8_t* __restrict__ w1, float* y1, int n1, int b1,
                              const uint8_t* __restrict__ w2, float* y2, int n2,
                              const Q81Block* xq_,
                              int n_in,
                              int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace t32_dense_exact;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;   // 0..31
    const int kw = warp & 7;     // 0..7 -> Q8_0 block inside 256-elem chunk
    const int tw = warp >> 3;    // 0..1 -> 16-token pair [tw*16 .. tw*16 + 15]
    const int g = lane >> 2;     // 0..7 -> row within BM=8 tile
    const int tig = lane & 3;    // 0..3

    // Scalar-arg multi-matrix CTA routing
    const int bxi = int(blockIdx.x);
    const uint8_t* __restrict__ weights = w0;
    float* y_ = y0;
    int n_out = n0;
    int m0 = bxi * kTileRows;
    if (bxi >= b1) {
        weights = w2; y_ = y2; n_out = n2; m0 = (bxi - b1) * kTileRows;
    } else if (bxi >= b0) {
        weights = w1; y_ = y1; n_out = n1; m0 = (bxi - b0) * kTileRows;
    }

    const int chunks = n_in >> 8;
    const size_t w_rbytes = size_t(chunks) * size_t(kQ8ChunkWBytes);
    const size_t x_rbytes = size_t(chunks) * size_t(kChunkXBytes);

    __shared__ union {
        struct {
            alignas(16) uint8_t sw[2][kTileRows][kQ8SmemWStride];
            alignas(16) uint8_t sx[2][kTileCols][kSmemXStride];
        } st;
        alignas(16) float red[kWarpsK][2][kTileCols][kTileRows];
    } u;

    // W staging: tid in [0, 136) -> 1 cp.async.cg/thr
    const bool w_tid = (tid < kQ8StageWCount);
    const int w_row = w_tid ? (tid / kQ8ChunkWU4) : 0;
    const int w_seg = w_tid ? (tid - w_row * kQ8ChunkWU4) : 0;
    const bool w_ok = w_tid && ((m0 + w_row) < n_out);
    const uint8_t* const w_base =
        w_ok ? (weights + size_t(m0 + w_row) * w_rbytes + size_t(w_seg) * 16u) : weights;
    const int w_z = w_ok ? 16 : 0;

    auto stage_w = [&](int c, int slot) {
        if (w_tid) {
            const unsigned sm = unsigned(__cvta_generic_to_shared(&u.st.sw[slot][w_row][w_seg * 16]));
            const uint8_t* src = w_ok ? (w_base + size_t(c) * size_t(kQ8ChunkWBytes)) : weights;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(w_z) : "memory");
        }
    };

    stage_w(0, 0);
    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;
    const uint8_t* const x_bytes = reinterpret_cast<const uint8_t*>(xq);

    // X staging: 576 uint4s across 512 threads (tid -> x0, tid < 64 -> x1 = 512 + tid)
    const int x0_tk = tid / kChunkXU4;
    const int x0_seg = tid - x0_tk * kChunkXU4;
    const bool x0_ok = (x0_tk < T);
    const uint8_t* const x0_base =
        x0_ok ? (x_bytes + size_t(x0_tk) * x_rbytes + size_t(x0_seg) * 16u) : x_bytes;
    const int x0_z = x0_ok ? 16 : 0;

    const bool has_x1 = (tid < (kStageXTotal - kThreads));
    const int x1_idx = tid + kThreads;
    const int x1_tk = has_x1 ? (x1_idx / kChunkXU4) : 0;
    const int x1_seg = has_x1 ? (x1_idx - x1_tk * kChunkXU4) : 0;
    const bool x1_ok = has_x1 && (x1_tk < T);
    const uint8_t* const x1_base =
        x1_ok ? (x_bytes + size_t(x1_tk) * x_rbytes + size_t(x1_seg) * 16u) : x_bytes;
    const int x1_z = x1_ok ? 16 : 0;

    auto stage_x = [&](int c, int slot) {
        {
            const unsigned sm = unsigned(__cvta_generic_to_shared(&u.st.sx[slot][x0_tk][x0_seg * 16]));
            const uint8_t* src = x0_ok ? (x0_base + size_t(c) * size_t(kChunkXBytes)) : x_bytes;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(x0_z) : "memory");
        }
        if (has_x1) {
            const unsigned sm = unsigned(__cvta_generic_to_shared(&u.st.sx[slot][x1_tk][x1_seg * 16]));
            const uint8_t* src = x1_ok ? (x1_base + size_t(c) * size_t(kChunkXBytes)) : x_bytes;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(x1_z) : "memory");
        }
    };

    stage_x(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

    const bool v0 = (m0 + g) < n_out;
    const int t0_a = tw * 16 + 2 * tig;
    const int t1_a = t0_a + 1;
    const int t0_b = t0_a + 8;
    const int t1_b = t0_b + 1;
    const bool vt0_a = t0_a < T;
    const bool vt1_a = t1_a < T;
    const bool vt0_b = t0_b < T;
    const bool vt1_b = t1_b < T;
    const int tg_a = tw * 16 + g;
    const int tg_b = tg_a + 8;
    const bool odd_kw = (kw & 1) != 0;

    // [sub-dot 0..3][tile0_c0, tile0_c1, tile1_c0, tile1_c1]
    float sum_w[4][4] = {};
    float tmp_w[4][4] = {};

    int chunk = 0;
#pragma unroll 1
    for (int step = 0; step < chunks; ++step) {
        const int cur = step & 1;
        const bool is_first = chunk_is_first_it(chunk);
        const bool is_last = chunk_is_last_it(chunk, chunks);
        const int nxt = next_chunk(chunk, chunks);

        if (step + 1 < chunks) {
            stage_w(nxt, cur ^ 1);
            stage_x(nxt, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        if (is_first) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                tmp_w[t][0] = 0.0f; tmp_w[t][1] = 0.0f;
                tmp_w[t][2] = 0.0f; tmp_w[t][3] = 0.0f;
            }
        }

        // Load weight block ONCE and reuse across BOTH 8-token tiles (nt=0 and nt=1)!
        const uint8_t* const blk0 = u.st.sw[cur][g] + kw * kQ8BlockWBytes;
        const float dw0 = v0 ? t32_smem_fp16(blk0) : 0.0f;
        const float sc0_a = dw0 * (vt0_a ? t32_smem_fp16(u.st.sx[cur][t0_a] + kw * kBlockXBytes) : 0.0f);
        const float sc1_a = dw0 * (vt1_a ? t32_smem_fp16(u.st.sx[cur][t1_a] + kw * kBlockXBytes) : 0.0f);
        const float sc0_b = dw0 * (vt0_b ? t32_smem_fp16(u.st.sx[cur][t0_b] + kw * kBlockXBytes) : 0.0f);
        const float sc1_b = dw0 * (vt1_b ? t32_smem_fp16(u.st.sx[cur][t1_b] + kw * kBlockXBytes) : 0.0f);

        // Half 0: qs[0..15] -> sub-dots t=0 (qs[0..7]) and t=1 (qs[8..15])
        {
            const uint32_t a0 = v0 ? (odd_kw ? t32_ld32_odd(blk0, 2 + tig * 4)
                                             : t32_ld32_even(blk0, tig))
                                   : 0u;
            const uint32_t a_lo = (tig < 2) ? a0 : 0u;
            const uint32_t a_hi = (tig >= 2) ? a0 : 0u;
            const uint32_t b_a = *reinterpret_cast<const uint32_t*>(
                u.st.sx[cur][tg_a] + kw * kBlockXBytes + 4 + tig * 4);
            const uint32_t b_b = *reinterpret_cast<const uint32_t*>(
                u.st.sx[cur][tg_b] + kw * kBlockXBytes + 4 + tig * 4);
            int32_t d[2];
            t32_mma_m8n8k16_z(d, a_lo, b_a);
            tmp_w[0][0] += sc0_a * i2f_small(d[0] + kI2fMagic);
            tmp_w[0][1] += sc1_a * i2f_small(d[1] + kI2fMagic);
            t32_mma_m8n8k16_z(d, a_lo, b_b);
            tmp_w[0][2] += sc0_b * i2f_small(d[0] + kI2fMagic);
            tmp_w[0][3] += sc1_b * i2f_small(d[1] + kI2fMagic);

            t32_mma_m8n8k16_z(d, a_hi, b_a);
            tmp_w[1][0] += sc0_a * i2f_small(d[0] + kI2fMagic);
            tmp_w[1][1] += sc1_a * i2f_small(d[1] + kI2fMagic);
            t32_mma_m8n8k16_z(d, a_hi, b_b);
            tmp_w[1][2] += sc0_b * i2f_small(d[0] + kI2fMagic);
            tmp_w[1][3] += sc1_b * i2f_small(d[1] + kI2fMagic);
        }
        // Half 1: qs[16..31] -> sub-dots t=2 (qs[16..23]) and t=3 (qs[24..31])
        {
            const uint32_t a0 = v0 ? (odd_kw ? t32_ld32_odd(blk0, 18 + tig * 4)
                                             : t32_ld32_even(blk0, 4 + tig))
                                   : 0u;
            const uint32_t a_lo = (tig < 2) ? a0 : 0u;
            const uint32_t a_hi = (tig >= 2) ? a0 : 0u;
            const uint32_t b_a = *reinterpret_cast<const uint32_t*>(
                u.st.sx[cur][tg_a] + kw * kBlockXBytes + 20 + tig * 4);
            const uint32_t b_b = *reinterpret_cast<const uint32_t*>(
                u.st.sx[cur][tg_b] + kw * kBlockXBytes + 20 + tig * 4);
            int32_t d[2];
            t32_mma_m8n8k16_z(d, a_lo, b_a);
            tmp_w[2][0] += sc0_a * i2f_small(d[0] + kI2fMagic);
            tmp_w[2][1] += sc1_a * i2f_small(d[1] + kI2fMagic);
            t32_mma_m8n8k16_z(d, a_lo, b_b);
            tmp_w[2][2] += sc0_b * i2f_small(d[0] + kI2fMagic);
            tmp_w[2][3] += sc1_b * i2f_small(d[1] + kI2fMagic);

            t32_mma_m8n8k16_z(d, a_hi, b_a);
            tmp_w[3][0] += sc0_a * i2f_small(d[0] + kI2fMagic);
            tmp_w[3][1] += sc1_a * i2f_small(d[1] + kI2fMagic);
            t32_mma_m8n8k16_z(d, a_hi, b_b);
            tmp_w[3][2] += sc0_b * i2f_small(d[0] + kI2fMagic);
            tmp_w[3][3] += sc1_b * i2f_small(d[1] + kI2fMagic);
        }

        if (is_last) {
            if (chunk_warp(chunk) == 0) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    sum_w[t][0] = tmp_w[t][0]; sum_w[t][1] = tmp_w[t][1];
                    sum_w[t][2] = tmp_w[t][2]; sum_w[t][3] = tmp_w[t][3];
                }
            } else {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    sum_w[t][0] += tmp_w[t][0]; sum_w[t][1] += tmp_w[t][1];
                    sum_w[t][2] += tmp_w[t][2]; sum_w[t][3] += tmp_w[t][3];
                }
            }
        }
        chunk = nxt;
        __syncthreads();
    }

    if (chunks < 4) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sum_w[t][0] += 0.0f; sum_w[t][1] += 0.0f;
            sum_w[t][2] += 0.0f; sum_w[t][3] += 0.0f;
        }
    }

    // 2-pass exact XOR-butterfly epilogue inside 16.0 KiB union (0 read bank conflicts)
    constexpr int kEpiThreads = kTileCols * kTileRows;  // 256
    const int erow = tid & 7;
    const int ecol = tid >> 3;
    const int row = m0 + erow;
    const bool evalid = (tid < kEpiThreads) && (ecol < T) && (row < n_out);

    float c0 = 0.0f, c1 = 0.0f;
    // Pass 0: t = 0, 1
    u.red[kw][0][t0_a][g] = sum_w[0][0]; u.red[kw][0][t1_a][g] = sum_w[0][1];
    u.red[kw][0][t0_b][g] = sum_w[0][2]; u.red[kw][0][t1_b][g] = sum_w[0][3];
    u.red[kw][1][t0_a][g] = sum_w[1][0]; u.red[kw][1][t1_a][g] = sum_w[1][1];
    u.red[kw][1][t0_b][g] = sum_w[1][2]; u.red[kw][1][t1_b][g] = sum_w[1][3];
    __syncthreads();
    if (evalid) {
        c0 = ((u.red[0][0][ecol][erow] + u.red[4][0][ecol][erow]) + (u.red[2][0][ecol][erow] + u.red[6][0][ecol][erow])) +
             ((u.red[1][0][ecol][erow] + u.red[5][0][ecol][erow]) + (u.red[3][0][ecol][erow] + u.red[7][0][ecol][erow]));
        c1 = ((u.red[0][1][ecol][erow] + u.red[4][1][ecol][erow]) + (u.red[2][1][ecol][erow] + u.red[6][1][ecol][erow])) +
             ((u.red[1][1][ecol][erow] + u.red[5][1][ecol][erow]) + (u.red[3][1][ecol][erow] + u.red[7][1][ecol][erow]));
    }
    __syncthreads();
    // Pass 1: t = 2, 3
    u.red[kw][0][t0_a][g] = sum_w[2][0]; u.red[kw][0][t1_a][g] = sum_w[2][1];
    u.red[kw][0][t0_b][g] = sum_w[2][2]; u.red[kw][0][t1_b][g] = sum_w[2][3];
    u.red[kw][1][t0_a][g] = sum_w[3][0]; u.red[kw][1][t1_a][g] = sum_w[3][1];
    u.red[kw][1][t0_b][g] = sum_w[3][2]; u.red[kw][1][t1_b][g] = sum_w[3][3];
    __syncthreads();
    if (evalid) {
        const float c2 = ((u.red[0][0][ecol][erow] + u.red[4][0][ecol][erow]) + (u.red[2][0][ecol][erow] + u.red[6][0][ecol][erow])) +
                         ((u.red[1][0][ecol][erow] + u.red[5][0][ecol][erow]) + (u.red[3][0][ecol][erow] + u.red[7][0][ecol][erow]));
        const float c3 = ((u.red[0][1][ecol][erow] + u.red[4][1][ecol][erow]) + (u.red[2][1][ecol][erow] + u.red[6][1][ecol][erow])) +
                         ((u.red[1][1][ecol][erow] + u.red[5][1][ecol][erow]) + (u.red[3][1][ecol][erow] + u.red[7][1][ecol][erow]));
        y[size_t(ecol) * size_t(n_out) + size_t(row)] = (c0 + c2) + (c1 + c3);
    }
#else
    (void) w0; (void) y0; (void) n0; (void) b0;
    (void) w1; (void) y1; (void) n1; (void) b1;
    (void) w2; (void) y2; (void) n2;
    (void) xq_; (void) n_in; (void) T;
#endif
}

// ============================================================================
// Kernel 2: 512-thread (2 CTAs/SM) 0-ULP Q6_K Single-Pass T=17..32 (45.25 KiB)
// ============================================================================
__global__ void __launch_bounds__(t32_dense_exact::kThreads, 2)
q6k_tc_exact_w32_kernel(const uint8_t* __restrict__ weights,
                        const Q81Block* xq_,
                        float* y_,
                        int n_in,
                        int n_out,
                        int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace t32_dense_exact;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;   // 0..31
    const int kw = warp & 7;     // 0..7 -> exact Q6KTraits (n, sub32, half16)
    const int tw = warp >> 3;    // 0..1 -> 16-token pair [tw*16 .. tw*16 + 15]
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int m0 = int(blockIdx.x) * kTileRows;
    const int chunks = n_in >> 8;
    const size_t w_rbytes = size_t(chunks) * size_t(kQ6BlockWBytes);
    const size_t x_rbytes = size_t(chunks) * size_t(kChunkXBytes);
    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + size_t(n_out) * w_rbytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ struct {
        alignas(16) uint8_t sw[2][kTileRows][kQ6SmemWStride];          //  3,840 B (double-buffered weights)
        alignas(16) uint8_t sx[kTileCols][kSmemXStride];               //  9,728 B (single-buffered L2 x)
        alignas(16) float   sum[kWarpsK][4][kTileCols][kTileRows];     // 32,768 B (persistent sum_w + 1-pass epi)
    } sm;

    // W staging: tid in [0, 112) -> 8 rows x 14 uint4s = 112
    const bool is_w = (tid < kQ6StageWCount);
    const int w_row = is_w ? (tid / kQ6StageWU4) : 0;
    const int w_seg = is_w ? (tid - w_row * kQ6StageWU4) : 0;
    const bool w_ok = is_w && ((m0 + w_row) < n_out);
    const unsigned w_smem0 = is_w ? unsigned(__cvta_generic_to_shared(&sm.sw[0][w_row][w_seg * 16])) : 0u;
    const unsigned w_seg16 = unsigned(w_seg * 16);
    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + kTileRows >= n_out);
    const uintptr_t w_base = is_w ? (w_lo + size_t(w_ok ? (m0 + w_row) : 0) * w_rbytes) : 0u;

    auto issue_w = [&](int c, int slot) {
        if (is_w) {
            const uintptr_t raw = w_base + size_t(c) * size_t(kQ6BlockWBytes);
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + size_t(w_seg16);
            const bool full16 = w_ok && (addr >= w_lo) && (addr + 16u <= w_hi);
            const uintptr_t src = full16 ? addr : safe16;
            const int z = full16 ? 16 : 0;
            const unsigned sm_addr = w_smem0 + (slot ? unsigned(kQ6SmemWSlotBytes) : 0u);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm_addr), "l"(src), "r"(z) : "memory");
        }
    };

    issue_w(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;
    const uintptr_t x_lo = reinterpret_cast<uintptr_t>(xq);

    // X staging: 576 uint4s across 512 threads (tid -> x0, tid < 64 -> x1 = 512 + tid)
    const int x0_tk = tid / kChunkXU4;
    const int x0_seg = tid - x0_tk * kChunkXU4;
    const bool x0_ok = (x0_tk < T);
    const unsigned x0_sm = unsigned(__cvta_generic_to_shared(&sm.sx[x0_tk][x0_seg * 16]));
    const uintptr_t x0_base = x0_ok ? (x_lo + size_t(x0_tk) * x_rbytes + size_t(x0_seg * 16)) : x_lo;
    const int x0_z = x0_ok ? 16 : 0;

    const bool has_x1 = (tid < (kStageXTotal - kThreads));
    const int x1_idx = tid + kThreads;
    const int x1_tk = has_x1 ? (x1_idx / kChunkXU4) : 0;
    const int x1_seg = has_x1 ? (x1_idx - x1_tk * kChunkXU4) : 0;
    const bool x1_ok = has_x1 && (x1_tk < T);
    const unsigned x1_sm = has_x1 ? unsigned(__cvta_generic_to_shared(&sm.sx[x1_tk][x1_seg * 16])) : 0u;
    const uintptr_t x1_base = x1_ok ? (x_lo + size_t(x1_tk) * x_rbytes + size_t(x1_seg * 16)) : x_lo;
    const int x1_z = x1_ok ? 16 : 0;

    auto issue_x = [&](int c) {
        {
            const uintptr_t src = x0_ok ? (x0_base + size_t(c) * size_t(kChunkXBytes)) : x_lo;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(x0_sm), "l"(src), "r"(x0_z) : "memory");
        }
        if (has_x1) {
            const uintptr_t src = x1_ok ? (x1_base + size_t(c) * size_t(kChunkXBytes)) : x_lo;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(x1_sm), "l"(src), "r"(x1_z) : "memory");
        }
    };

    const Q6KwCoords kc = q6_kw_coords(kw);
    const int r0 = m0 + g;
    const bool v0 = r0 < n_out;
    const uint32_t off0_base = uint32_t((w_lo + size_t(v0 ? r0 : 0) * w_rbytes) & 15u);

    const int t0_a = tw * 16 + 2 * tig;
    const int t1_a = t0_a + 1;
    const int t0_b = t0_a + 8;
    const int t1_b = t0_b + 1;
    const bool vt0_a = t0_a < T;
    const bool vt1_a = t1_a < T;
    const bool vt0_b = t0_b < T;
    const bool vt1_b = t1_b < T;
    const int tg_a = tw * 16 + g;
    const int tg_b = tg_a + 8;

    float tmp_w[4][4] = {};
    int chunk = 0;

#pragma unroll 1
    for (int step = 0; step < chunks; ++step) {
        const int cur = step & 1;
        const bool is_first_it = chunk_is_first_it(chunk);
        const bool is_last_it = chunk_is_last_it(chunk, chunks);
        const int nxt_chunk = next_chunk(chunk, chunks);

        issue_x(chunk);
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");

        // Exact zero-OOB scalar boundary fixup for unaligned 16B weight edges (cold path)
        if (tile_has_edge && is_w && w_ok && (chunk == 0 || chunk == chunks - 1)) {
            const uintptr_t raw = w_base + size_t(chunk) * size_t(kQ6BlockWBytes);
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + size_t(w_seg16);
            if ((addr < w_lo) || (addr + 16u > w_hi)) {
                const uintptr_t lo = (addr > raw) ? addr : raw;
                const uintptr_t hi = (addr + 16u < raw + size_t(kQ6BlockWBytes))
                                         ? (addr + 16u)
                                         : (raw + size_t(kQ6BlockWBytes));
                for (uintptr_t p = lo; p < hi; ++p) {
                    sm.sw[cur][w_row][int(p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                }
            }
        }
        __syncthreads();

        // Overlap NEXT superblock's weight prefetch into sm.sw[cur^1] with THIS superblock's compute
        if (step + 1 < chunks) {
            issue_w(nxt_chunk, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }

        // Decode Q6_K weights ONCE per row and reuse across BOTH 8-token tiles (nt=0 and nt=1)!
        float d0;
        int sc0_r0, sc1_r0;
        uint32_t a0_r0, a1_r0;
        {
            const uint32_t off0 = (off0_base + uint32_t(chunk << 1)) & 15u;
            d0 = v0 ? t32_smem_fp16(&sm.sw[cur][g][off0 + 208u]) : 0.0f;
            sc0_r0 = v0 ? int(static_cast<int8_t>(sm.sw[cur][g][off0 + 192u + uint32_t(kc.sc0_idx)])) : 0;
            sc1_r0 = v0 ? int(static_cast<int8_t>(sm.sw[cur][g][off0 + 192u + uint32_t(kc.sc1_idx)])) : 0;
            const uint32_t ql0 = v0 ? t32_smem_ld32_b2(&sm.sw[cur][g][off0 + uint32_t(kc.ql_off + tig * 4)]) : 0u;
            const uint32_t qh0 =
                v0 ? (t32_smem_ld32_b2(&sm.sw[cur][g][off0 + 128u + uint32_t(kc.qh_off + tig * 4)]) >> kc.vh_shift) : 0u;
            a0_r0 = t32_q6_sub32((ql0 & 0x0f0f0f0fu) | ((qh0 << 4) & 0x30303030u));
            a1_r0 = t32_q6_sub32(((ql0 >> 4) & 0x0f0f0f0fu) | (qh0 & 0x30303030u));
        }

        const float d8_00a = vt0_a ? t32_smem_fp16(&sm.sx[t0_a][kc.b0 * kBlockXBytes]) : 0.0f;
        const float d8_01a = vt1_a ? t32_smem_fp16(&sm.sx[t1_a][kc.b0 * kBlockXBytes]) : 0.0f;
        const float d8_10a = vt0_a ? t32_smem_fp16(&sm.sx[t0_a][kc.b1 * kBlockXBytes]) : 0.0f;
        const float d8_11a = vt1_a ? t32_smem_fp16(&sm.sx[t1_a][kc.b1 * kBlockXBytes]) : 0.0f;

        const float d8_00b = vt0_b ? t32_smem_fp16(&sm.sx[t0_b][kc.b0 * kBlockXBytes]) : 0.0f;
        const float d8_01b = vt1_b ? t32_smem_fp16(&sm.sx[t1_b][kc.b0 * kBlockXBytes]) : 0.0f;
        const float d8_10b = vt0_b ? t32_smem_fp16(&sm.sx[t0_b][kc.b1 * kBlockXBytes]) : 0.0f;
        const float d8_11b = vt1_b ? t32_smem_fp16(&sm.sx[t1_b][kc.b1 * kBlockXBytes]) : 0.0f;

        const uint32_t xb0_a = *reinterpret_cast<const uint32_t*>(
            &sm.sx[tg_a][kc.b0 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4]);
        const uint32_t xb1_a = *reinterpret_cast<const uint32_t*>(
            &sm.sx[tg_a][kc.b1 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4]);
        const uint32_t xb0_b = *reinterpret_cast<const uint32_t*>(
            &sm.sx[tg_b][kc.b0 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4]);
        const uint32_t xb1_b = *reinterpret_cast<const uint32_t*>(
            &sm.sx[tg_b][kc.b1 * kBlockXBytes + 4 + kc.half16 * 16 + tig * 4]);

        if (is_first_it) {
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                tmp_w[w4][0] = 0.0f; tmp_w[w4][1] = 0.0f;
                tmp_w[w4][2] = 0.0f; tmp_w[w4][3] = 0.0f;
            }
        }

        // Exact 4-element sub-dots w4 = 0..3 matching Q6KTraits lane = 4*kw + w4 & q6_q8_dot_sc
#pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
            int32_t dp[2];
            float s0a = 0.0f, s1a = 0.0f, s0b = 0.0f, s1b = 0.0f;
            t32_mma_m8n8k16_z(dp, a0_r0, (tig == w4) ? xb0_a : 0u);
            s0a += d8_00a * i2f_small(dp[0] * sc0_r0 + kI2fMagic);
            s1a += d8_01a * i2f_small(dp[1] * sc0_r0 + kI2fMagic);
            t32_mma_m8n8k16_z(dp, a0_r0, (tig == w4) ? xb0_b : 0u);
            s0b += d8_00b * i2f_small(dp[0] * sc0_r0 + kI2fMagic);
            s1b += d8_01b * i2f_small(dp[1] * sc0_r0 + kI2fMagic);

            t32_mma_m8n8k16_z(dp, a1_r0, (tig == w4) ? xb1_a : 0u);
            s0a += d8_10a * i2f_small(dp[0] * sc1_r0 + kI2fMagic);
            s1a += d8_11a * i2f_small(dp[1] * sc1_r0 + kI2fMagic);
            t32_mma_m8n8k16_z(dp, a1_r0, (tig == w4) ? xb1_b : 0u);
            s0b += d8_10b * i2f_small(dp[0] * sc1_r0 + kI2fMagic);
            s1b += d8_11b * i2f_small(dp[1] * sc1_r0 + kI2fMagic);

            tmp_w[w4][0] += d0 * s0a;
            tmp_w[w4][1] += d0 * s1a;
            tmp_w[w4][2] += d0 * s0b;
            tmp_w[w4][3] += d0 * s1b;
        }

        if (is_last_it) {
            if (chunk_warp(chunk) == 0) {
#pragma unroll
                for (int w4 = 0; w4 < 4; ++w4) {
                    sm.sum[kw][w4][t0_a][g] = tmp_w[w4][0];
                    sm.sum[kw][w4][t1_a][g] = tmp_w[w4][1];
                    sm.sum[kw][w4][t0_b][g] = tmp_w[w4][2];
                    sm.sum[kw][w4][t1_b][g] = tmp_w[w4][3];
                }
            } else {
#pragma unroll
                for (int w4 = 0; w4 < 4; ++w4) {
                    sm.sum[kw][w4][t0_a][g] += tmp_w[w4][0];
                    sm.sum[kw][w4][t1_a][g] += tmp_w[w4][1];
                    sm.sum[kw][w4][t0_b][g] += tmp_w[w4][2];
                    sm.sum[kw][w4][t1_b][g] += tmp_w[w4][3];
                }
            }
        }
        chunk = nxt_chunk;
        __syncthreads();
    }

    if (chunks < 4) {
        for (int wr = chunks; wr < 4; ++wr) {
#pragma unroll
            for (int w4 = 0; w4 < 4; ++w4) {
                sm.sum[kw][w4][t0_a][g] += 0.0f;
                sm.sum[kw][w4][t1_a][g] += 0.0f;
                sm.sum[kw][w4][t0_b][g] += 0.0f;
                sm.sum[kw][w4][t1_b][g] += 0.0f;
            }
        }
        __syncthreads();
    }

    // Single-pass exact XOR-butterfly tree reduction from sm.sum[8][4][32][8] (0 read bank conflicts)
    if (tid < 256) {
        const int erow = tid & 7;
        const int ecol = tid >> 3;
        const int row = m0 + erow;
        if (ecol < T && row < n_out) {
            auto red_w4 = [&](int w4) {
                return ((sm.sum[0][w4][ecol][erow] + sm.sum[4][w4][ecol][erow]) +
                        (sm.sum[2][w4][ecol][erow] + sm.sum[6][w4][ecol][erow])) +
                       ((sm.sum[1][w4][ecol][erow] + sm.sum[5][w4][ecol][erow]) +
                        (sm.sum[3][w4][ecol][erow] + sm.sum[7][w4][ecol][erow]));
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

static bool t32_dense_exact_device_ready(cudaStream_t stream, int& dev_out) {
    dev_out = -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> ready[64];
    int cap = ready[dev].load(std::memory_order_acquire);
    if (cap == 0) {
        cudaFuncAttributes fa0{}, fa1{};
        const bool ok =
            cudaFuncGetAttributes(&fa0, q8_0_tc_exact_w32_fast_kernel) == cudaSuccess &&
            cudaFuncGetAttributes(&fa1, q6k_tc_exact_w32_kernel) == cudaSuccess &&
            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80;
        if (!ok) {
            (void) cudaGetLastError();
            cap = -1;
        } else {
            cap = 1;
        }
        ready[dev].store(cap, std::memory_order_release);
    }
    if (cap <= 0) return false;
    // Set PreferredSharedMemoryCarveout=100 only on a non-capturing stream; if the first call
    // happens during graph capture, leave carveout[dev]==0 so the next non-capturing call configures it.
    static std::atomic<int> carveout[64];
    if (carveout[dev].load(std::memory_order_acquire) == 0) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) {
            const cudaError_t e0 = cudaFuncSetAttribute(
                q8_0_tc_exact_w32_fast_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            const cudaError_t e1 = cudaFuncSetAttribute(
                q6k_tc_exact_w32_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            (void) cudaGetLastError();
            if (e0 == cudaSuccess && e1 == cudaSuccess) {
                carveout[dev].store(1, std::memory_order_release);
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    dev_out = dev;
    return true;
}

static bool t32_dense_exact_ptr_local_vram(const void* ptr, int dev) {
    cudaPointerAttributes pattr{};
    const cudaError_t perr = cudaPointerGetAttributes(&pattr, ptr);
    if (perr != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return pattr.type == cudaMemoryTypeDevice && pattr.device == dev;
}

static bool t32_dense_exact_q8_multi_impl(
    const void* x_q8_1, int n_in, int ncols,
    const void* w0, float* y0, int n0,
    const void* w1, float* y1, int n1,
    const void* w2, float* y2, int n2,
    void* stream) {
    const int mode = t32_dense_exact_mode();
    if (!t32_dense_exact::eligible_q8_multi(
            mode, g_multi_exact, n_in, ncols, STRATA_VERIFY_MAX_T,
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
    if (!t32_dense_exact_device_ready(cs, dev)) return false;
    if (!t32_dense_exact_ptr_local_vram(x_q8_1, dev) || !t32_dense_exact_ptr_local_vram(w0, dev)) return false;
    if (n1 > 0 && !t32_dense_exact_ptr_local_vram(w1, dev)) return false;
    if (n2 > 0 && !t32_dense_exact_ptr_local_vram(w2, dev)) return false;

    const t32_dense_exact::MultiGrid mg = t32_dense_exact::compute_multi_grid(n0, n1, n2);
    if (mg.total <= 0) return false;
    launch_pdl(q8_0_tc_exact_w32_fast_kernel,
               dim3(static_cast<unsigned>(mg.total)),
               dim3(static_cast<unsigned>(t32_dense_exact::kThreads)), 0, cs,
               static_cast<const uint8_t*>(w0), y0, n0, mg.b0,
               static_cast<const uint8_t*>(w1), y1, n1, mg.b1,
               static_cast<const uint8_t*>(w2), y2, n2,
               static_cast<const Q81Block*>(x_q8_1), n_in, ncols);
    launch_check();
    return true;
}

static bool t32_dense_exact_q6_single_impl(
    const void* weights, const void* x_q8_1, float* y,
    int n_in, int n_out, int ncols, void* stream) {
    const int mode = t32_dense_exact_mode();
    if (!t32_dense_exact::eligible_q6_single(
            mode, g_multi_exact, n_in, n_out, ncols, STRATA_VERIFY_MAX_T,
            reinterpret_cast<std::uintptr_t>(weights),
            reinterpret_cast<std::uintptr_t>(x_q8_1),
            reinterpret_cast<std::uintptr_t>(y))) {
        return false;
    }
    if (!stream) return false;
    if (!q6_packed_registry().empty() && !g_q6_bypass &&
        q6_packed_registry().find(weights) != q6_packed_registry().end()) {
        return false;
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    int dev = -1;
    if (!t32_dense_exact_device_ready(cs, dev)) return false;
    if (!t32_dense_exact_ptr_local_vram(weights, dev) || !t32_dense_exact_ptr_local_vram(x_q8_1, dev)) return false;
    const unsigned grid_x = unsigned((size_t(n_out) + t32_dense_exact::kTileRows - 1u) / t32_dense_exact::kTileRows);
    launch_pdl(q6k_tc_exact_w32_kernel, dim3(grid_x),
               dim3(static_cast<unsigned>(t32_dense_exact::kThreads)), 0, cs,
               static_cast<const uint8_t*>(weights),
               static_cast<const Q81Block*>(x_q8_1), y, n_in, n_out, ncols);
    launch_check();
    return true;
}

static bool t32_dense_exact_try_single(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                       int n_in, int n_out, int ncols, void* stream) {
    if (ggml_type == t32_dense_exact::kTypeQ8_0) {
        return t32_dense_exact_q8_multi_impl(x_q8_1, n_in, ncols,
                                             weights, y, n_out,
                                             nullptr, nullptr, 0,
                                             nullptr, nullptr, 0, stream);
    }
    if (ggml_type == t32_dense_exact::kTypeQ6_K) {
        return t32_dense_exact_q6_single_impl(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    }
    return false;
}

#else

[[maybe_unused]] static bool t32_dense_exact_q8_multi_impl(
    const void*, int, int,
    const void*, float*, int,
    const void*, float*, int,
    const void*, float*, int,
    void*) {
    return false;
}

[[maybe_unused]] static bool t32_dense_exact_try_single(
    int, const void*, const void*, float*, int, int, int, void*) {
    return false;
}

#endif

}  // namespace
