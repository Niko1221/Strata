// src/kernels/cuda/q8_tc_exact.cuh - Clean-room MIT 0-ULP coalesced cp.async.cg + exact-8
// mma.m16n8k16 Q8_0 wide MMVQ kernel (sm_80+, opt-in via STRATA_Q8_TC_EXACT=1|2, ncols = 9..16).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Included inside namespace strata::kernels in native_mmvq.cu (compiled with identical --use_fast_math
// flags as native_mmvq_multi_kernel) right before native_q8_0_mmvq, after Q81Block, i2f_small,
// kI2fMagic, MAX_NCOLS, g_multi_exact, launch_pdl, and launch_check are defined.
//
// Design & 0-ULP Proof:
//   - Eliminates both bottlenecks of native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, 16, 4, 1|2>:
//       (1) replaces 5x narrow LDG.E.U16 weight reads + L1 pollution with 16B-aligned L1-bypassing
//           cp.async.cg into sw[2][16][272] (8.5 KiB), and
//       (2) replaces 16-col x_q8_1 per-row L1 thrashing (25.3 GB/win) + dp4a/I2F/F2F compute with
//           16-row shared sx[2][16][304] (9.5 KiB, 0 bank conflicts) + 4x masked mma.m16n8k16.
//   - Preserves bit-for-bit identical arithmetic to SmallTraits<Q80Block, 8> + native_mmvq_multi_kernel:
//       * Each Q80Block is decomposed into the exact 4 x 8-element int32 sub-dots (t = 0..3) via
//         tig-masked mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 (exact int32, |d| <= 131,072).
//       * Exact scale order sc = dw * dx reused across t = 0..3; i2f_small(d + kI2fMagic) matches
//         (float) d bit-for-bit for all |d| <= 131,072; tmp_w += sc * f matches SmallTraits FMA/FTZ.
//       * Chunks are visited in exact (w = 0..3, it = 0..nit-1) order (chunk = w + 4*it) so tmp_w
//         accumulates kbx = b_w + 8*w + 32*it identically and folds sum_w in exact w = 0,1,2,3 order.
//       * 2-pass SMEM union epilogue (u.red[8][2][16][16], 16 KiB <= 18 KiB) reduces b_w = 0..7 in
//         exact XOR-butterfly tree ((0+4)+(2+6)) + ((1+5)+(3+7)), then (c0+c2) + (c1+c3).
//   - Zero extra VRAM (+0 MiB), 1 kernel instantiation covering all ncols = 9..16, PDL stage-0 weight
//     prefetch before pdl_wait()/pdl_trigger() (REVIEW-NV S4: wait before trigger).
#pragma once

namespace {

#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
[[maybe_unused]] static int q8_tc_exact_mode() {
    static const int mode = q8_tc_exact::parse_mode(std::getenv("STRATA_Q8_TC_EXACT"));
    return mode;
}
#else
[[maybe_unused]] static int q8_tc_exact_mode() { return 0; }
#endif

#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && (STRATA_VERIFY_MAX_T > 8)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ float q8_tc_smem_fp16(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t q8_tc_smem_ld32_b2(const uint8_t* p) {
    const auto* u16 = reinterpret_cast<const uint16_t*>(p);
    return uint32_t(u16[0]) | (uint32_t(u16[1]) << 16);
}

__device__ __forceinline__ void q8_tc_mma_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

// Plain xq_ / y_ pointer parameters for PDL (pdl.hpp: STRATA_PDL_RESTRICT bound inside body after pdl_wait()).
__global__ void __launch_bounds__(q8_tc_exact::kThreadsPerCta)
q8_0_tc_exact_kernel(const uint8_t* __restrict__ weights,
                     const Q81Block* xq_,
                     float* y_,
                     int n_in,
                     int n_out,
                     int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace q8_tc_exact;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;   // 0..31
    const int kw = warp & 7;     // 0..7 -> exact Q8_0 block b_w within 8-block chunk
    const int tw = warp >> 3;    // 0..1 -> token tile [tw*8 .. tw*8 + 7]
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int m0 = int(blockIdx.x) * kTileRows;
    const int chunks = n_in >> 8;   // n_in / 256 >= 1
    const size_t w_rbytes = size_t(chunks) * size_t(kChunkWBytes);
    const size_t x_rbytes = size_t(chunks) * size_t(kChunkXBytes);

    __shared__ union {
        struct {
            alignas(16) uint8_t sw[2][kTileRows][kChunkWBytes];   // 8,704 B
            alignas(16) uint8_t sx[2][kTileCols][kSmemXStride];   // 9,728 B
        } st;
        alignas(16) float red[kWarpsK][2][kTileCols][kRedStride]; // 16,384 B <= 18,432 B
    } u;

    // 1 cp.async.cg per thread for weights (tid < 272)
    const int w_row = tid / kChunkWU4;
    const int w_seg = tid - w_row * kChunkWU4;
    const bool w_ok = (tid < kStageWCount) && (m0 + w_row < n_out);
    const uint8_t* const w_base =
        w_ok ? (weights + size_t(m0 + w_row) * w_rbytes + size_t(w_seg) * 16u) : weights;
    const int w_z = w_ok ? 16 : 0;

    auto stage_w = [&](int chunk, int slot) {
        if (tid < kStageWCount) {
            const unsigned sm = unsigned(__cvta_generic_to_shared(&u.st.sw[slot][w_row][w_seg * 16]));
            const uint8_t* src = w_ok ? (w_base + size_t(chunk) * size_t(kChunkWBytes)) : weights;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(w_z) : "memory");
        }
    };

    // Prefetch chunk 0 constant weights BEFORE waiting for predecessor kernel's activations (PDL overlap;
    // REVIEW-NV S4: wait before trigger).
    stage_w(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");
    pdl_wait();
    pdl_trigger();

    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;
    const uint8_t* const x_bytes = reinterpret_cast<const uint8_t*>(xq);

    // 1 cp.async.cg per thread for activations (tid >= 224)
    const int x_idx = tid - kStageXBaseTid;
    const int x_tk = (tid >= kStageXBaseTid) ? (x_idx / kChunkXU4) : 0;
    const int x_seg = (tid >= kStageXBaseTid) ? (x_idx - x_tk * kChunkXU4) : 0;
    const bool x_ok = (tid >= kStageXBaseTid) && (x_tk < T);
    const uint8_t* const x_base =
        x_ok ? (x_bytes + size_t(x_tk) * x_rbytes + size_t(x_seg) * 16u) : x_bytes;
    const int x_z = x_ok ? 16 : 0;

    auto stage_x = [&](int chunk, int slot) {
        if (tid >= kStageXBaseTid) {
            const unsigned sm = unsigned(__cvta_generic_to_shared(&u.st.sx[slot][x_tk][x_seg * 16]));
            const uint8_t* src = x_ok ? (x_base + size_t(chunk) * size_t(kChunkXBytes)) : x_bytes;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(sm), "l"(src), "r"(x_z) : "memory");
        }
    };

    stage_x(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

    const bool v0 = (m0 + g) < n_out;
    const bool v1 = (m0 + 8 + g) < n_out;
    const int t0 = tw * 8 + 2 * tig;
    const int t1 = t0 + 1;
    const bool vt0 = t0 < T;
    const bool vt1 = t1 < T;
    const int tg = tw * 8 + g;
    const bool odd_kw = (kw & 1) != 0;   // warp-uniform: odd kw has 4B-aligned qs

    float sum_w[4][4] = {};
    float tmp_w[4][4] = {};

    int w_idx = 0;
    int it_idx = 0;

#pragma unroll 1
    for (int step = 0; step < chunks; ++step) {
        const int cur = step & 1;
        const StepInfo si = step_info(w_idx, it_idx, chunks);

        if (step + 1 < chunks) {
            const int nxt_chunk = next_chunk_after(w_idx, it_idx, chunks);
            stage_w(nxt_chunk, cur ^ 1);
            stage_x(nxt_chunk, cur ^ 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

        const uint8_t* const blk0 = u.st.sw[cur][g] + kw * kBlockWBytes;
        const uint8_t* const blk1 = u.st.sw[cur][g + 8] + kw * kBlockWBytes;
        const float dw0 = v0 ? q8_tc_smem_fp16(blk0) : 0.0f;
        const float dw1 = v1 ? q8_tc_smem_fp16(blk1) : 0.0f;
        const float dx0 = vt0 ? q8_tc_smem_fp16(u.st.sx[cur][t0] + kw * kBlockXBytes) : 0.0f;
        const float dx1 = vt1 ? q8_tc_smem_fp16(u.st.sx[cur][t1] + kw * kBlockXBytes) : 0.0f;
        const float sc0 = dw0 * dx0;
        const float sc1 = dw0 * dx1;
        const float sc2 = dw1 * dx0;
        const float sc3 = dw1 * dx1;

        if (si.is_first_it) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                tmp_w[t][0] = 0.0f;
                tmp_w[t][1] = 0.0f;
                tmp_w[t][2] = 0.0f;
                tmp_w[t][3] = 0.0f;
            }
        }

        // Half 0: qs[0..15] -> exact 8-elem sub-dots t = 0 (qs[0..7]) and t = 1 (qs[8..15])
        {
            const uint32_t a0 = v0 ? (odd_kw ? *reinterpret_cast<const uint32_t*>(blk0 + 2 + tig * 4)
                                             : q8_tc_smem_ld32_b2(blk0 + 2 + tig * 4))
                                   : 0u;
            const uint32_t a1 = v1 ? (odd_kw ? *reinterpret_cast<const uint32_t*>(blk1 + 2 + tig * 4)
                                             : q8_tc_smem_ld32_b2(blk1 + 2 + tig * 4))
                                   : 0u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                u.st.sx[cur][tg] + kw * kBlockXBytes + 4 + tig * 4);
            {
                int32_t d[4] = {0, 0, 0, 0};
                q8_tc_mma_m16n8k16(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[0][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[0][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[0][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[0][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
            {
                int32_t d[4] = {0, 0, 0, 0};
                q8_tc_mma_m16n8k16(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[1][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[1][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[1][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[1][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
        }

        // Half 1: qs[16..31] -> exact 8-elem sub-dots t = 2 (qs[16..23]) and t = 3 (qs[24..31])
        {
            const uint32_t a0 = v0 ? (odd_kw ? *reinterpret_cast<const uint32_t*>(blk0 + 18 + tig * 4)
                                             : q8_tc_smem_ld32_b2(blk0 + 18 + tig * 4))
                                   : 0u;
            const uint32_t a1 = v1 ? (odd_kw ? *reinterpret_cast<const uint32_t*>(blk1 + 18 + tig * 4)
                                             : q8_tc_smem_ld32_b2(blk1 + 18 + tig * 4))
                                   : 0u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(
                u.st.sx[cur][tg] + kw * kBlockXBytes + 20 + tig * 4);
            {
                int32_t d[4] = {0, 0, 0, 0};
                q8_tc_mma_m16n8k16(d, tig < 2 ? a0 : 0u, tig < 2 ? a1 : 0u, b0);
                tmp_w[2][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[2][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[2][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[2][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
            {
                int32_t d[4] = {0, 0, 0, 0};
                q8_tc_mma_m16n8k16(d, tig >= 2 ? a0 : 0u, tig >= 2 ? a1 : 0u, b0);
                tmp_w[3][0] += sc0 * i2f_small(d[0] + kI2fMagic);
                tmp_w[3][1] += sc1 * i2f_small(d[1] + kI2fMagic);
                tmp_w[3][2] += sc2 * i2f_small(d[2] + kI2fMagic);
                tmp_w[3][3] += sc3 * i2f_small(d[3] + kI2fMagic);
            }
        }

        if (si.is_last_it) {
            if (w_idx == 0) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    sum_w[t][0] = tmp_w[t][0];
                    sum_w[t][1] = tmp_w[t][1];
                    sum_w[t][2] = tmp_w[t][2];
                    sum_w[t][3] = tmp_w[t][3];
                }
            } else {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    sum_w[t][0] += tmp_w[t][0];
                    sum_w[t][1] += tmp_w[t][1];
                    sum_w[t][2] += tmp_w[t][2];
                    sum_w[t][3] += tmp_w[t][3];
                }
            }
            ++w_idx;
            it_idx = 0;
        } else {
            ++it_idx;
        }
        // On final step (wait_group 0 already drained), also protects union switch u.st -> u.red.
        __syncthreads();
    }

    // Match native_mmvq_multi_kernel's +0.0f folds for inactive warps when chunks < 4 (signed-zero parity).
    if (chunks < 4) {
        for (int wr = chunks; wr < 4; ++wr) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                sum_w[t][0] += 0.0f;
                sum_w[t][1] += 0.0f;
                sum_w[t][2] += 0.0f;
                sum_w[t][3] += 0.0f;
            }
        }
    }

    // 2-pass exact XOR-butterfly tree reduction in u.red[8][2][16][16]:
    // Pass 0 reduces t=0 and t=2 across b_w=0..7 into s02 = c0 + c2.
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

    // Pass 1 reduces t=1 and t=3 across b_w=0..7 and writes y = s02 + (c1 + c3).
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
#else
    (void) weights; (void) xq_; (void) y_; (void) n_in; (void) n_out; (void) T;
#endif
}

static bool q8_tc_exact_arch_ok(int& dev_out) {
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
        const cudaError_t ferr = cudaFuncGetAttributes(&fa, q8_0_tc_exact_kernel);
        if (ferr != cudaSuccess) {
            (void) cudaGetLastError();
            cap = -1;
        } else {
            cap = (fa.binaryVersion >= 80 && fa.ptxVersion >= 80) ? 1 : -1;
        }
        ready[dev].store(cap, std::memory_order_release);
    }
    if (cap <= 0) return false;
    dev_out = dev;
    return true;
}

static bool q8_tc_exact_ptr_local_vram(const void* ptr, int dev) {
    cudaPointerAttributes pattr{};
    const cudaError_t perr = cudaPointerGetAttributes(&pattr, ptr);
    if (perr != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return pattr.type == cudaMemoryTypeDevice && pattr.device == dev;
}

static bool q8_tc_exact_launch(const void* weights, const void* x_q8_1, float* y,
                               int n_in, int n_out, int ncols, void* stream) {
    const int mode = q8_tc_exact_mode();
    if (mode == 0) return false;
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || stream == nullptr) return false;
    if (!q8_tc_exact::eligible(mode, g_multi_exact, n_in, n_out, ncols, MAX_NCOLS,
                               reinterpret_cast<std::uintptr_t>(weights),
                               reinterpret_cast<std::uintptr_t>(x_q8_1),
                               reinterpret_cast<std::uintptr_t>(y), true, true)) {
        return false;
    }
    int dev = -1;
    if (!q8_tc_exact_arch_ok(dev)) return false;
    if (!q8_tc_exact_ptr_local_vram(weights, dev) || !q8_tc_exact_ptr_local_vram(x_q8_1, dev)) {
        return false;
    }

    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(unsigned((size_t(n_out) + q8_tc_exact::kTileRows - 1) / q8_tc_exact::kTileRows));
    const dim3 block(q8_tc_exact::kThreadsPerCta);

    launch_pdl(q8_0_tc_exact_kernel, grid, block, 0, s, w, x, y, n_in, n_out, ncols);
    launch_check();
    strata::dispatch::note("q8_tc_exact");
    return true;
}

#else

[[maybe_unused]] static bool q8_tc_exact_launch(const void*, const void*, float*, int, int, int, void*) {
    (void) q8_tc_exact_mode();
    return false;
}

#endif  // !__HIPCC__ && STRATA_VERIFY_MAX_T > 8

}  // namespace
