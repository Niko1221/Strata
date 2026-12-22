#pragma once
// engine/src/glimmer/glimmer_tc16_wide.cuh
// Wide BM=32 (RM=2) / BM=64 (RM=4) INT8 Tensor Core verify kernels (T <= 16)
// for Muse-Glimmer k-quant and i-quant packs.
//
// Why this exists:
//   At BM=16 on ffn_gate/ffn_up (N=19968, K=6656), 1,248 CTAs each re-read the entire
//   T=16 Q8_1 activation matrix (119.8 KB * 1248 = 149.5 MB!) and re-copy s_grid LUTs,
//   exceeding the size of the 2-bit weight matrix itself (42.5 MB).
//   BM=32/64 shares each loaded activation + s_grid LUT + b0/b1 MMA fragment across
//   RM=2/4 row-pairs (2x-4x less activation/LUT traffic & barriers, RM x higher weight MLP).
//
//   For Q4_K (144 B, 16B-aligned), uses a 3-stage cp.async.cg ring with 1 __syncthreads()/chunk.
//
// Included by glimmer_tc16.cuh inside namespace strata::glimmer::tc16.

namespace wide {

__device__ __forceinline__ uint16_t smem_u16_a2(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t unpack_q2_0_4(uint8_t byte_val) {
    const uint32_t sel = (static_cast<uint32_t>(byte_val) & 0x03u) |
                         ((static_cast<uint32_t>(byte_val >> 2) & 0x03u) << 4) |
                         ((static_cast<uint32_t>(byte_val >> 4) & 0x03u) << 8) |
                         ((static_cast<uint32_t>(byte_val >> 6) & 0x03u) << 12);
    return __byte_perm(0x020100FFu, 0x020100FFu, sel);
}

template <int RM, int NTILES, int BN>
__device__ __forceinline__ void reduce_and_store_wide(
    float (&acc)[RM][NTILES][4], float (&red)[8][BN][17],
    float* __restrict__ y, int m0, int n_out, int T,
    int tid, int warp, int g, int tig) {
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            red[warp][t0][g] = acc[rm][nt][0];
            red[warp][t1][g] = acc[rm][nt][1];
            red[warp][t0][8 + g] = acc[rm][nt][2];
            red[warp][t1][8 + g] = acc[rm][nt][3];
        }
        __syncthreads();
        const int m_rm = m0 + rm * 16;
        for (int idx = tid; idx < T * 16; idx += 256) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            const int row = m_rm + lr;
            if (row < n_out) {
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) sum += red[k][tk][lr];
                y[static_cast<size_t>(tk) * n_out + row] = sum;
            }
        }
    }
}

template <int BN, bool WITH_SUM16 = false>
__device__ __forceinline__ void stage_act_2s(
    const Q81Block* __restrict__ xq, int chunk, int slot, int tid, int nb32, int T,
    int8_t (&s_xq)[2][BN][272], float (&s_dx)[2][BN][8], float (*s_xs16)[BN][16] = nullptr) {
    if (tid < BN * 8) {
        const int tk = tid >> 3;
        const int b = tid & 7;
        if (tk < T) {
            const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
            s_dx[slot][tk][b] = __low2float(blk.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
            const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[slot][tk][b * 32]);
            dst4[0] = make_uint4(x0, x1, x2, x3);
            dst4[1] = make_uint4(x4, x5, x6, x7);
            if constexpr (WITH_SUM16) {
                int s0 = __dp4a(0x01010101, static_cast<int>(x0), 0);
                s0 = __dp4a(0x01010101, static_cast<int>(x1), s0);
                s0 = __dp4a(0x01010101, static_cast<int>(x2), s0);
                s0 = __dp4a(0x01010101, static_cast<int>(x3), s0);
                int s1 = __dp4a(0x01010101, static_cast<int>(x4), 0);
                s1 = __dp4a(0x01010101, static_cast<int>(x5), s1);
                s1 = __dp4a(0x01010101, static_cast<int>(x6), s1);
                s1 = __dp4a(0x01010101, static_cast<int>(x7), s1);
                s_xs16[slot][tk][b * 2 + 0] = static_cast<float>(s0);
                s_xs16[slot][tk][b * 2 + 1] = static_cast<float>(s1);
            }
        } else {
            s_dx[slot][tk][b] = 0.0f;
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[slot][tk][b * 32]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (WITH_SUM16) {
                s_xs16[slot][tk][b * 2 + 0] = 0.0f;
                s_xs16[slot][tk][b * 2 + 1] = 0.0f;
            }
        }
    }
}

// Generic 2-stage weight prefetch/commit for RM * 16 rows x CHUNK_BYTES (<= 128 B).
// Uses strictly 4B-aligned 32-bit __ldg (zero LDG.U16).
template <int RM, int CHUNK_BYTES>
__device__ __forceinline__ void prefetch_wide(
    const uint8_t* weights, size_t rbytes, int m0, int n_out,
    int chunk, int w_row0, int w_col,
    uint32_t (&pf0)[RM], uint32_t (&pf1)[RM]) {
    constexpr int LOAD_U32 = (CHUNK_BYTES >> 2) + ((CHUNK_BYTES & 2) ? 1 : 0);
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int gr = m0 + rm * 16 + w_row0;
        if (gr < n_out) {
            const uint8_t* p = weights + static_cast<size_t>(gr) * rbytes + static_cast<size_t>(chunk) * CHUNK_BYTES;
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(
                (CHUNK_BYTES & 2) ? (reinterpret_cast<uintptr_t>(p) & ~uintptr_t(3))
                                  : reinterpret_cast<uintptr_t>(p));
            if (w_col < LOAD_U32) pf0[rm] = __ldg(p32 + w_col);
            if (w_col + 16 < LOAD_U32) pf1[rm] = __ldg(p32 + w_col + 16);
        }
    }
}

template <int RM, int CHUNK_BYTES, int STRIDE_U32>
__device__ __forceinline__ void commit_wide(
    uint32_t (&sw)[2][RM * 16][STRIDE_U32], int slot, int w_row0, int w_col,
    const uint32_t (&pf0)[RM], const uint32_t (&pf1)[RM]) {
    constexpr int LOAD_U32 = (CHUNK_BYTES >> 2) + ((CHUNK_BYTES & 2) ? 1 : 0);
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int lr = rm * 16 + w_row0;
        if (w_col < LOAD_U32) sw[slot][lr][w_col] = pf0[rm];
        if (w_col + 16 < LOAD_U32) sw[slot][lr][w_col + 16] = pf1[rm];
    }
}

// ============================================================================
// 1. Q4_K (12): 3-stage cp.async.cg single-barrier ring, BM=32/64 (RM=2/4)
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_wide_3stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;

    __shared__ alignas(16) uint8_t sw[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            float dx[3][BN][8];
            float xs[3][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    const bool seg_ok = (w_seg < 9);

    auto stage_chunk = [&](int chunk, int slot) {
        if (seg_ok) {
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int lr = rm * 16 + w_row0;
                const int gr = m0 + lr;
                const bool ok = (gr < n_out);
                const uint8_t* src = weights + static_cast<size_t>(ok ? gr : 0) * rbytes +
                                     static_cast<size_t>(chunk) * 144u + static_cast<size_t>(w_seg) * 16u;
                const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(src), "r"(ok ? 16 : 0) : "memory");
            }
        }
        if (tid < BN * 8) {
            const int tk = tid >> 3, b = tid & 7;
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
                const float dx = __low2float(blk.ds);
                u.act.dx[slot][tk][b] = dx;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
                const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
                int qsum = __dp4a(0x01010101, static_cast<int>(x0), 0);
                qsum = __dp4a(0x01010101, static_cast<int>(x1), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x2), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x3), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x4), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x5), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x6), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x7), qsum);
                u.act.xs[slot][tk][b] = dx * static_cast<float>(qsum);
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                u.act.dx[slot][tk][b] = 0.0f;
                u.act.xs[slot][tk][b] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (chunks > 0) stage_chunk(0, 0);
    if (chunks > 1) stage_chunk(1, 1);

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        // Guarantees: (1) chunk's slot is ready, (2) all threads finished reading (chunk-1)'s slot.
        __syncthreads();
        if (chunk + 2 < chunks) {
            // (chunk + 2) % 3 == (chunk - 1) % 3, safe to overwrite now!
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            stage_chunk(chunk + 2, nslot);
        }

        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES], xs0[NTILES], xs1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            dx0[nt] = u.act.dx[slot][t0][b];
            dx1[nt] = u.act.dx[slot][t1][b];
            xs0[nt] = u.act.xs[slot][t0][b];
            xs1[nt] = u.act.xs[slot][t1][b];
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = sw[slot][rm * 16 + g];
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8];
            const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
            const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
            if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                acc[rm][nt][0] = fmaf(ds0 * dx0[nt], static_cast<float>(d[0]), fmaf(-ms0, xs0[nt], acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1[nt], static_cast<float>(d[1]), fmaf(-ms0, xs1[nt], acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0[nt], static_cast<float>(d[2]), fmaf(-ms1, xs0[nt], acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1[nt], static_cast<float>(d[3]), fmaf(-ms1, xs1[nt], acc[rm][nt][3]));
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ============================================================================
// 1b. Q4_K (12) Split-K (3-stage cp.async.cg, BM=16/32/64) for small-N (wk/wv)
//     and medium-N large-K projections (ffn_dn N=6656, K=19968).
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_wide_3stage_gm(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;

    __shared__ alignas(16) uint4 smeta[3][BM];
    __shared__ alignas(16) uint4 sqs[3][BM][8];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            float dx[3][BN][8];
            float xs[3][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    const bool seg_ok = (w_seg < 9);

    auto stage_chunk = [&](int chunk, int slot) {
        if (seg_ok) {
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int lr = rm * 16 + w_row0;
                const int gr = m0 + lr;
                const bool ok = (gr < n_out);
                const uint8_t* src = weights + static_cast<size_t>(ok ? gr : 0) * rbytes +
                                     static_cast<size_t>(chunk) * 144u + static_cast<size_t>(w_seg) * 16u;
                unsigned smem = 0u;
                if (w_seg == 0) {
                    smem = static_cast<unsigned>(__cvta_generic_to_shared(&smeta[slot][lr]));
                } else {
                    const int swz_seg = (w_seg - 1) ^ (lr & 7);
                    smem = static_cast<unsigned>(__cvta_generic_to_shared(&sqs[slot][lr][swz_seg]));
                }
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(src), "r"(ok ? 16 : 0) : "memory");
            }
        }
        if (tid < BN * 8) {
            const int tk = tid >> 3, b = tid & 7;
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
                const float dx = __low2float(blk.ds);
                u.act.dx[slot][tk][b] = dx;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
                const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
                int qsum = __dp4a(0x01010101, static_cast<int>(x0), 0);
                qsum = __dp4a(0x01010101, static_cast<int>(x1), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x2), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x3), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x4), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x5), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x6), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x7), qsum);
                u.act.xs[slot][tk][b] = dx * static_cast<float>(qsum);
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                u.act.dx[slot][tk][b] = 0.0f;
                u.act.xs[slot][tk][b] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (chunks > 0) stage_chunk(0, 0);
    if (chunks > 1) stage_chunk(1, 1);

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    const int swz_lo = (2 * j) ^ g;
    const int swz_hi = (2 * j + 1) ^ g;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            stage_chunk(chunk + 2, nslot);
        }

        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES], xs0[NTILES], xs1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            dx0[nt] = u.act.dx[slot][t0][b];
            dx1[nt] = u.act.dx[slot][t1][b];
            xs0[nt] = u.act.xs[slot][t0][b];
            xs1[nt] = u.act.xs[slot][t1][b];
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr0 = rm * 16 + g;
            const int lr1 = lr0 + 8;
            const int r0 = m0 + lr0, r1 = m0 + lr1;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint4 m0v = v0 ? smeta[slot][lr0] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 m1v = v1 ? smeta[slot][lr1] : make_uint4(0u, 0u, 0u, 0u);
            half2 dm0, dm1;
            memcpy(&dm0, &m0v.x, sizeof(dm0));
            memcpy(&dm1, &m1v.x, sizeof(dm1));
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min_u32(m0v.y, m0v.z, m0v.w, b, s0, mn0);
            if (v1) decode_k4_scale_min_u32(m1v.y, m1v.z, m1v.w, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr0][swz_lo])[tig] : 0u;
            const uint32_t raw0_hi = v0 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr0][swz_hi])[tig] : 0u;
            const uint32_t raw1_lo = v1 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr1][swz_lo])[tig] : 0u;
            const uint32_t raw1_hi = v1 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr1][swz_hi])[tig] : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                acc[rm][nt][0] = fmaf(ds0 * dx0[nt], static_cast<float>(d[0]), fmaf(-ms0, xs0[nt], acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1[nt], static_cast<float>(d[1]), fmaf(-ms0, xs1[nt], acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0[nt], static_cast<float>(d[2]), fmaf(-ms1, xs0[nt], acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1[nt], static_cast<float>(d[3]), fmaf(-ms1, xs1[nt], acc[rm][nt][3]));
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_wide_splitk_s1(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ part, int n_in, int n_out, int T, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int sk = static_cast<int>(blockIdx.y);
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int c_per = (chunks + num_splits - 1) / num_splits;
    const int c0 = sk * c_per;
    const int c1 = min(chunks, c0 + c_per);
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    float* dst_y = part + static_cast<size_t>(sk) * T * n_out;

    if (c0 >= c1) {
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int m_rm = m0 + rm * 16;
            for (int idx = tid; idx < T * 16; idx += 256) {
                const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                if (row < n_out) dst_y[static_cast<size_t>(tk) * n_out + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) uint8_t sw[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            float dx[3][BN][8];
            float xs[3][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    const bool seg_ok = (w_seg < 9);

    auto stage_chunk = [&](int chunk, int slot) {
        if (seg_ok) {
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int lr = rm * 16 + w_row0;
                const int gr = m0 + lr;
                const bool ok = (gr < n_out);
                const uint8_t* src = weights + static_cast<size_t>(ok ? gr : 0) * rbytes +
                                     static_cast<size_t>(chunk) * 144u + static_cast<size_t>(w_seg) * 16u;
                const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][lr][w_seg * 16]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(src), "r"(ok ? 16 : 0) : "memory");
            }
        }
        if (tid < BN * 8) {
            const int tk = tid >> 3, b = tid & 7;
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
                const float dx = __low2float(blk.ds);
                u.act.dx[slot][tk][b] = dx;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
                const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
                int qsum = __dp4a(0x01010101, static_cast<int>(x0), 0);
                qsum = __dp4a(0x01010101, static_cast<int>(x1), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x2), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x3), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x4), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x5), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x6), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x7), qsum);
                u.act.xs[slot][tk][b] = dx * static_cast<float>(qsum);
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                u.act.dx[slot][tk][b] = 0.0f;
                u.act.xs[slot][tk][b] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    stage_chunk(c0, 0);
    if (c0 + 1 < c1) stage_chunk(c0 + 1, 1);

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    int slot = 0;

    for (int chunk = c0; chunk < c1; ++chunk) {
        if (chunk + 1 < c1) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        if (chunk + 2 < c1) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            stage_chunk(chunk + 2, nslot);
        }

        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES], xs0[NTILES], xs1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            dx0[nt] = u.act.dx[slot][t0][b];
            dx1[nt] = u.act.dx[slot][t1][b];
            xs0[nt] = u.act.xs[slot][t0][b];
            xs1[nt] = u.act.xs[slot][t1][b];
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = sw[slot][rm * 16 + g];
            const uint8_t* blk1 = sw[slot][rm * 16 + g + 8];
            const half2 dm0 = v0 ? *reinterpret_cast<const half2*>(blk0) : __floats2half2_rn(0.0f, 0.0f);
            const half2 dm1 = v1 ? *reinterpret_cast<const half2*>(blk1) : __floats2half2_rn(0.0f, 0.0f);
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min(blk0 + 4, b, s0, mn0);
            if (v1) decode_k4_scale_min(blk1 + 4, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw0_hi = v0 ? *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t raw1_lo = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4) : 0u;
            const uint32_t raw1_hi = v1 ? *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4) : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                acc[rm][nt][0] = fmaf(ds0 * dx0[nt], static_cast<float>(d[0]), fmaf(-ms0, xs0[nt], acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1[nt], static_cast<float>(d[1]), fmaf(-ms0, xs1[nt], acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0[nt], static_cast<float>(d[2]), fmaf(-ms1, xs0[nt], acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1[nt], static_cast<float>(d[3]), fmaf(-ms1, xs1[nt], acc[rm][nt][3]));
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, dst_y, m0, n_out, T, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)part; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

template <int UNUSED = 0>
__global__ void __launch_bounds__(256) k_tc16_splitk_reduce_f4(
    const float* __restrict__ part, float* __restrict__ y,
    int n_out, int T, int num_splits) {
    const int n4 = n_out >> 2;
    const int idx4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int tot4 = T * n4;
    if (idx4 >= tot4) return;
    const float4* p4 = reinterpret_cast<const float4*>(part) + idx4;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int sk = 0; sk < num_splits; ++sk) {
        const float4 v = p4[static_cast<size_t>(sk) * tot4];
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    reinterpret_cast<float4*>(y)[idx4] = sum;
}

// ============================================================================
// 2. IQ3_XXS (18, 98B) / IQ3_S (21, 110B): Wide BM=32/64, shared b0/b1 across RM
// ============================================================================
template <int GTYPE, int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq3_wide(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static_assert(GTYPE == 18 || GTYPE == 21, "IQ3_XXS or IQ3_S");
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = (GTYPE == 18) ? 98 : 110;
    constexpr int STRIDE_U32 = (GTYPE == 18) ? 26 : 28;
    constexpr int GRID_U32 = (GTYPE == 18) ? 256 : 512;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][BM][STRIDE_U32];
    __shared__ alignas(16) uint32_t s_grid[GRID_U32];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    if constexpr (GTYPE == 18) {
        for (int i = tid; i < 256; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq3xxs_grid[i];
    } else {
        for (int i = tid; i < 512; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq3s_grid[i];
    }

    const int w_row0 = tid >> 4, w_col = tid & 15;
    uint32_t pf0[RM] = {}, pf1[RM] = {};
    prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, 0, w_row0, w_col, pf0, pf1);
    commit_wide<RM, CHUNK_BYTES>(sw, 0, w_row0, w_col, pf0, pf1);
    stage_act_2s<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, p_lo = tig >> 1, s_sh = 4 * (tig & 1);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, chunk + 1, w_row0, w_col, pf0, pf1);
            stage_act_2s<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
        }
        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig;
            dx0[nt] = u.act.dx[slot][t0][b];
            dx1[nt] = u.act.dx[slot][t0 + 1][b];
        }
        const int mis = (((g & chunks) ^ chunk) & 1) << 1;
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g]) + mis;
            const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g + 8]) + mis;
            float dw0 = 0.0f, dw1 = 0.0f;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if constexpr (GTYPE == 18) {
                const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                const uint32_t aux0 = v0 ? smem_u32_a2(blk0 + 66 + 4 * b) : 0u;
                const uint32_t aux1 = v1 ? smem_u32_a2(blk1 + 66 + 4 * b) : 0u;
                dw0 = v0 ? (d0_all * static_cast<float>(2u * (aux0 >> 28) + 1u)) : 0.0f;
                dw1 = v1 ? (d1_all * static_cast<float>(2u * (aux1 >> 28) + 1u)) : 0.0f;
                a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig]],
                                          ksigns_iq2xs((aux0 >> (7 * p_lo)) & 127u) >> s_sh) : 0u;
                a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig]],
                                          ksigns_iq2xs((aux0 >> (7 * (2 + p_lo))) & 127u) >> s_sh) : 0u;
                a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig]],
                                          ksigns_iq2xs((aux1 >> (7 * p_lo)) & 127u) >> s_sh) : 0u;
                a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig]],
                                          ksigns_iq2xs((aux1 >> (7 * (2 + p_lo))) & 127u) >> s_sh) : 0u;
            } else {
                const float d0_all = v0 ? smem_f16_a2(blk0) : 0.0f;
                const float d1_all = v1 ? smem_f16_a2(blk1) : 0.0f;
                const uint32_t ls0 = v0 ? (1u + 2u * ((blk0[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                const uint32_t ls1 = v1 ? (1u + 2u * ((blk1[106 + (b >> 1)] >> (4 * (b & 1))) & 0x0Fu)) : 0u;
                dw0 = d0_all * static_cast<float>(ls0);
                dw1 = d1_all * static_cast<float>(ls1);
                const uint32_t qh0 = v0 ? static_cast<uint32_t>(blk0[66 + b]) : 0u;
                const uint32_t qh1 = v1 ? static_cast<uint32_t>(blk1[66 + b]) : 0u;
                a0 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + tig] | (((qh0 >> tig) & 1u) << 8)],
                                          blk0[74 + 4 * b + p_lo] >> s_sh) : 0u;
                a2 = v0 ? apply_sign_nib4(s_grid[blk0[2 + 8 * b + 4 + tig] | (((qh0 >> (4 + tig)) & 1u) << 8)],
                                          blk0[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
                a1 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + tig] | (((qh1 >> tig) & 1u) << 8)],
                                          blk1[74 + 4 * b + p_lo] >> s_sh) : 0u;
                a3 = v1 ? apply_sign_nib4(s_grid[blk1[2 + 8 * b + 4 + tig] | (((qh1 >> (4 + tig)) & 1u) << 8)],
                                          blk1[74 + 4 * b + 2 + p_lo] >> s_sh) : 0u;
            }
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                acc[rm][nt][0] = fmaf(dw0 * dx0[nt], static_cast<float>(d[0]), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dw0 * dx1[nt], static_cast<float>(d[1]), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dw1 * dx0[nt], static_cast<float>(d[2]), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dw1 * dx1[nt], static_cast<float>(d[3]), acc[rm][nt][3]);
            }
        }
        if (chunk + 1 < chunks) {
            commit_wide<RM, CHUNK_BYTES>(sw, next_slot, w_row0, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ============================================================================
// 3. IQ2_S (22, 82B): Wide BM=32/64, m16n8k16
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq2s_wide(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 82;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][BM][22];
    __shared__ alignas(16) uint64_t s_grid[1024];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    for (int i = tid; i < 1024; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq2s_grid[i];

    const int w_row0 = tid >> 4, w_col = tid & 15;
    uint32_t pf0[RM] = {}, pf1[RM] = {};
    prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, 0, w_row0, w_col, pf0, pf1);
    commit_wide<RM, CHUNK_BYTES>(sw, 0, w_row0, w_col, pf0, pf1);
    stage_act_2s<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, half_w = tig & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, chunk + 1, w_row0, w_col, pf0, pf1);
            stage_act_2s<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
        }
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int l = h16 * 2 + l_lo;
            uint32_t b0[NTILES];
            float dx0[NTILES], dx1[NTILES];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                dx0[nt] = u.act.dx[slot][t0][b];
                dx1[nt] = u.act.dx[slot][t0 + 1][b];
            }
            const int mis = (((g & chunks) ^ chunk) & 1) << 1;
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g]) + mis;
                const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g + 8]) + mis;
                const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                const uint8_t scb0 = v0 ? blk0[74 + b] : 0u;
                const uint8_t scb1 = v1 ? blk1[74 + b] : 0u;
                const float dw0 = v0 ? (d0_all * (0.5f + static_cast<float>(h16 ? (scb0 >> 4) : (scb0 & 0xFu)))) : 0.0f;
                const float dw1 = v1 ? (d1_all * (0.5f + static_cast<float>(h16 ? (scb1 >> 4) : (scb1 & 0xFu)))) : 0.0f;
                const uint8_t qh0 = v0 ? blk0[66 + b] : 0u;
                const uint8_t qh1 = v1 ? blk1[66 + b] : 0u;
                const uint64_t g0 = v0 ? s_grid[static_cast<uint32_t>(blk0[2 + 4 * b + l]) | ((static_cast<uint32_t>(qh0 >> (2 * l)) & 3u) << 8)] : 0ULL;
                const uint64_t g1 = v1 ? s_grid[static_cast<uint32_t>(blk1[2 + 4 * b + l]) | ((static_cast<uint32_t>(qh1 >> (2 * l)) & 3u) << 8)] : 0ULL;
                const uint8_t sb0 = v0 ? blk0[34 + 4 * b + l] : 0u;
                const uint8_t sb1 = v1 ? blk1[34 + 4 * b + l] : 0u;
                const uint32_t a0 = v0 ? apply_sign_nib4(static_cast<uint32_t>(half_w ? (g0 >> 32) : g0), half_w ? (sb0 >> 4) : (sb0 & 0xFu)) : 0u;
                const uint32_t a1 = v1 ? apply_sign_nib4(static_cast<uint32_t>(half_w ? (g1 >> 32) : g1), half_w ? (sb1 >> 4) : (sb1 & 0xFu)) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d, a0, a1, b0[nt]);
                    acc[rm][nt][0] = fmaf(dw0 * dx0[nt], static_cast<float>(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1[nt], static_cast<float>(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0[nt], static_cast<float>(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1[nt], static_cast<float>(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (chunk + 1 < chunks) {
            commit_wide<RM, CHUNK_BYTES>(sw, next_slot, w_row0, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ============================================================================
// 4. IQ2_XS (17, 74B): Wide BM=32/64, m16n8k16
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq2xs_wide(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 74;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][BM][20];
    __shared__ alignas(16) uint64_t s_grid[512];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    for (int i = tid; i < 512; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq2xs_grid[i];

    const int w_row0 = tid >> 4, w_col = tid & 15;
    uint32_t pf0[RM] = {}, pf1[RM] = {};
    prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, 0, w_row0, w_col, pf0, pf1);
    commit_wide<RM, CHUNK_BYTES>(sw, 0, w_row0, w_col, pf0, pf1);
    stage_act_2s<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, half_w = tig & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, chunk + 1, w_row0, w_col, pf0, pf1);
            stage_act_2s<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
        }
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int l = h16 * 2 + l_lo;
            uint32_t b0[NTILES];
            float dx0[NTILES], dx1[NTILES];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                dx0[nt] = u.act.dx[slot][t0][b];
                dx1[nt] = u.act.dx[slot][t0 + 1][b];
            }
            const int mis = (((g & chunks) ^ chunk) & 1) << 1;
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g]) + mis;
                const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g + 8]) + mis;
                const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
                const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
                const uint8_t scb0 = v0 ? blk0[66 + b] : 0u;
                const uint8_t scb1 = v1 ? blk1[66 + b] : 0u;
                const float dw0 = v0 ? (d0_all * (0.5f + static_cast<float>(h16 ? (scb0 >> 4) : (scb0 & 0xFu)))) : 0.0f;
                const float dw1 = v1 ? (d1_all * (0.5f + static_cast<float>(h16 ? (scb1 >> 4) : (scb1 & 0xFu)))) : 0.0f;
                const uint16_t q0 = v0 ? smem_u16_a2(blk0 + 2 + (4 * b + l) * 2) : 0u;
                const uint16_t q1 = v1 ? smem_u16_a2(blk1 + 2 + (4 * b + l) * 2) : 0u;
                const uint64_t g0 = v0 ? s_grid[q0 & 511u] : 0ULL;
                const uint64_t g1 = v1 ? s_grid[q1 & 511u] : 0ULL;
                const uint8_t s0 = v0 ? ksigns_iq2xs(q0 >> 9) : 0u;
                const uint8_t s1 = v1 ? ksigns_iq2xs(q1 >> 9) : 0u;
                const uint32_t a0 = v0 ? apply_sign_nib4(static_cast<uint32_t>(half_w ? (g0 >> 32) : g0), half_w ? (s0 >> 4) : (s0 & 0xFu)) : 0u;
                const uint32_t a1 = v1 ? apply_sign_nib4(static_cast<uint32_t>(half_w ? (g1 >> 32) : g1), half_w ? (s1 >> 4) : (s1 & 0xFu)) : 0u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d, a0, a1, b0[nt]);
                    acc[rm][nt][0] = fmaf(dw0 * dx0[nt], static_cast<float>(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1[nt], static_cast<float>(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0[nt], static_cast<float>(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1[nt], static_cast<float>(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (chunk + 1 < chunks) {
            commit_wide<RM, CHUNK_BYTES>(sw, next_slot, w_row0, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ============================================================================
// 5. Q2_K (10, 84B): Wide BM=32/64, m16n8k16
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_wide_splitk_s1_gm(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ part, int n_in, int n_out, int T, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int sk = static_cast<int>(blockIdx.y);
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int c_per = (chunks + num_splits - 1) / num_splits;
    const int c0 = sk * c_per;
    const int c1 = min(chunks, c0 + c_per);
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;
    float* dst_y = part + static_cast<size_t>(sk) * T * n_out;

    if (c0 >= c1) {
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int m_rm = m0 + rm * 16;
            for (int idx = tid; idx < T * 16; idx += 256) {
                const int tk = idx >> 4, lr = idx & 15, row = m_rm + lr;
                if (row < n_out) dst_y[static_cast<size_t>(tk) * n_out + row] = 0.0f;
            }
        }
        return;
    }

    __shared__ alignas(16) uint4 smeta[3][BM];
    __shared__ alignas(16) uint4 sqs[3][BM][8];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            float dx[3][BN][8];
            float xs[3][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    const bool seg_ok = (w_seg < 9);

    auto stage_chunk = [&](int chunk, int slot) {
        if (seg_ok) {
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int lr = rm * 16 + w_row0;
                const int gr = m0 + lr;
                const bool ok = (gr < n_out);
                const uint8_t* src = weights + static_cast<size_t>(ok ? gr : 0) * rbytes +
                                     static_cast<size_t>(chunk) * 144u + static_cast<size_t>(w_seg) * 16u;
                unsigned smem = 0u;
                if (w_seg == 0) {
                    smem = static_cast<unsigned>(__cvta_generic_to_shared(&smeta[slot][lr]));
                } else {
                    const int swz_seg = (w_seg - 1) ^ (lr & 7);
                    smem = static_cast<unsigned>(__cvta_generic_to_shared(&sqs[slot][lr][swz_seg]));
                }
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(src), "r"(ok ? 16 : 0) : "memory");
            }
        }
        if (tid < BN * 8) {
            const int tk = tid >> 3, b = tid & 7;
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
                const float dx = __low2float(blk.ds);
                u.act.dx[slot][tk][b] = dx;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
                const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
                int qsum = __dp4a(0x01010101, static_cast<int>(x0), 0);
                qsum = __dp4a(0x01010101, static_cast<int>(x1), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x2), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x3), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x4), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x5), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x6), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x7), qsum);
                u.act.xs[slot][tk][b] = dx * static_cast<float>(qsum);
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                u.act.dx[slot][tk][b] = 0.0f;
                u.act.xs[slot][tk][b] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    stage_chunk(c0, 0);
    if (c0 + 1 < c1) stage_chunk(c0 + 1, 1);

    float acc[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    const int swz_lo = (2 * j) ^ g;
    const int swz_hi = (2 * j + 1) ^ g;
    int slot = 0;

    for (int chunk = c0; chunk < c1; ++chunk) {
        if (chunk + 1 < c1) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        if (chunk + 2 < c1) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            stage_chunk(chunk + 2, nslot);
        }

        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES], xs0[NTILES], xs1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            dx0[nt] = u.act.dx[slot][t0][b];
            dx1[nt] = u.act.dx[slot][t1][b];
            xs0[nt] = u.act.xs[slot][t0][b];
            xs1[nt] = u.act.xs[slot][t1][b];
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr0 = rm * 16 + g;
            const int lr1 = lr0 + 8;
            const int r0 = m0 + lr0, r1 = m0 + lr1;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint4 m0v = v0 ? smeta[slot][lr0] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 m1v = v1 ? smeta[slot][lr1] : make_uint4(0u, 0u, 0u, 0u);
            half2 dm0, dm1;
            memcpy(&dm0, &m0v.x, sizeof(dm0));
            memcpy(&dm1, &m1v.x, sizeof(dm1));
            float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
            if (v0) decode_k4_scale_min_u32(m0v.y, m0v.z, m0v.w, b, s0, mn0);
            if (v1) decode_k4_scale_min_u32(m1v.y, m1v.z, m1v.w, b, s1, mn1);
            const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
            const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
            const uint32_t raw0_lo = v0 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr0][swz_lo])[tig] : 0u;
            const uint32_t raw0_hi = v0 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr0][swz_hi])[tig] : 0u;
            const uint32_t raw1_lo = v1 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr1][swz_lo])[tig] : 0u;
            const uint32_t raw1_hi = v1 ? reinterpret_cast<const uint32_t*>(&sqs[slot][lr1][swz_hi])[tig] : 0u;
            const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
            const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
            const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
            const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                acc[rm][nt][0] = fmaf(ds0 * dx0[nt], static_cast<float>(d[0]), fmaf(-ms0, xs0[nt], acc[rm][nt][0]));
                acc[rm][nt][1] = fmaf(ds0 * dx1[nt], static_cast<float>(d[1]), fmaf(-ms0, xs1[nt], acc[rm][nt][1]));
                acc[rm][nt][2] = fmaf(ds1 * dx0[nt], static_cast<float>(d[2]), fmaf(-ms1, xs0[nt], acc[rm][nt][2]));
                acc[rm][nt][3] = fmaf(ds1 * dx1[nt], static_cast<float>(d[3]), fmaf(-ms1, xs1[nt], acc[rm][nt][3]));
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, dst_y, m0, n_out, T, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)part; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q2k_wide(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 84;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][BM][22];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
            float xs16[2][BN][16];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row0 = tid >> 4, w_col = tid & 15;
    uint32_t pf0[RM] = {}, pf1[RM] = {};
    prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, 0, w_row0, w_col, pf0, pf1);
    commit_wide<RM, CHUNK_BYTES>(sw, 0, w_row0, w_col, pf0, pf1);
    stage_act_2s<BN, true>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx, u.act.xs16);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, shift = (b & 3) * 2;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, chunk + 1, w_row0, w_col, pf0, pf1);
            stage_act_2s<BN, true>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx, u.act.xs16);
        }
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            uint32_t b0[NTILES];
            float dx0[NTILES], dx1[NTILES], s0[NTILES], s1[NTILES];
            const int hidx = b * 2 + h16;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                dx0[nt] = u.act.dx[slot][t0][b];
                dx1[nt] = u.act.dx[slot][t1][b];
                s0[nt] = u.act.xs16[slot][t0][hidx];
                s1[nt] = u.act.xs16[slot][t1][hidx];
            }
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g]);
                const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g + 8]);
                const float d0 = v0 ? smem_f16_a2(blk0 + 80) : 0.0f;
                const float dm0 = v0 ? smem_f16_a2(blk0 + 82) : 0.0f;
                const float d1 = v1 ? smem_f16_a2(blk1 + 80) : 0.0f;
                const float dm1 = v1 ? smem_f16_a2(blk1 + 82) : 0.0f;
                const uint8_t scb0 = v0 ? blk0[2 * b + h16] : 0u;
                const uint8_t scb1 = v1 ? blk1[2 * b + h16] : 0u;
                const float ds0 = d0 * static_cast<float>(scb0 & 0xFu);
                const float ms0 = dm0 * static_cast<float>(scb0 >> 4);
                const float ds1 = d1 * static_cast<float>(scb1 & 0xFu);
                const float ms1 = dm1 * static_cast<float>(scb1 >> 4);
                const uint32_t raw0 = v0 ? smem_u32_a2(blk0 + 16 + 32 * n + 16 * h16 + tig * 4) : 0u;
                const uint32_t raw1 = v1 ? smem_u32_a2(blk1 + 16 + 32 * n + 16 * h16 + tig * 4) : 0u;
                const uint32_t a0 = (raw0 >> shift) & 0x03030303u;
                const uint32_t a1 = (raw1 >> shift) & 0x03030303u;
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d, a0, a1, b0[nt]);
                    acc[rm][nt][0] = fmaf(dx0[nt], fmaf(ds0, static_cast<float>(d[0]), -ms0 * s0[nt]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dx1[nt], fmaf(ds0, static_cast<float>(d[1]), -ms0 * s1[nt]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dx0[nt], fmaf(ds1, static_cast<float>(d[2]), -ms1 * s0[nt]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dx1[nt], fmaf(ds1, static_cast<float>(d[3]), -ms1 * s1[nt]), acc[rm][nt][3]);
                }
            }
        }
        if (chunk + 1 < chunks) {
            commit_wide<RM, CHUNK_BYTES>(sw, next_slot, w_row0, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ============================================================================
// 6. Q3_K (11, 110B): Wide BM=32/64, m16n8k16
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q3k_wide(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 110;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][BM][28];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row0 = tid >> 4, w_col = tid & 15;
    uint32_t pf0[RM] = {}, pf1[RM] = {};
    prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, 0, w_row0, w_col, pf0, pf1);
    commit_wide<RM, CHUNK_BYTES>(sw, 0, w_row0, w_col, pf0, pf1);
    stage_act_2s<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, n = b >> 2, s = b & 3;
    const uint32_t hshift = static_cast<uint32_t>(4 * n + s);
    auto q3k_sc = [](const uint8_t* p, int t) -> float {
        const uint8_t sb_lo = p[96 + (t & 7)];
        const uint8_t sb_hi = p[104 + (t & 3)];
        const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
        const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
        return static_cast<float>((lo4 | (hi2 << 4)) - 32);
    };

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, chunk + 1, w_row0, w_col, pf0, pf1);
            stage_act_2s<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
        }
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int t_sc = 8 * n + 2 * s + h16;
            uint32_t b0[NTILES];
            float dx0[NTILES], dx1[NTILES];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                const int t0 = nt * 8 + 2 * tig;
                dx0[nt] = u.act.dx[slot][t0][b];
                dx1[nt] = u.act.dx[slot][t0 + 1][b];
            }
            const int mis = (((g & chunks) ^ chunk) & 1) << 1;
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
                const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
                const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g]) + mis;
                const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g + 8]) + mis;
                const float dw0 = v0 ? (smem_f16_a2(blk0 + 108) * q3k_sc(blk0, t_sc)) : 0.0f;
                const float dw1 = v1 ? (smem_f16_a2(blk1 + 108) * q3k_sc(blk1, t_sc)) : 0.0f;
                const uint32_t hmw0 = v0 ? smem_u32_a2(blk0 + 16 * h16 + tig * 4) : 0u;
                const uint32_t qsw0 = v0 ? smem_u32_a2(blk0 + 32 + 32 * n + 16 * h16 + tig * 4) : 0u;
                const uint32_t hmw1 = v1 ? smem_u32_a2(blk1 + 16 * h16 + tig * 4) : 0u;
                const uint32_t qsw1 = v1 ? smem_u32_a2(blk1 + 32 + 32 * n + 16 * h16 + tig * 4) : 0u;
                const uint32_t a0 = ((qsw0 >> (2 * s)) & 0x03030303u) | (((~((hmw0 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);
                const uint32_t a1 = ((qsw1 >> (2 * s)) & 0x03030303u) | (((~((hmw1 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k16(d, a0, a1, b0[nt]);
                    acc[rm][nt][0] = fmaf(dw0 * dx0[nt], static_cast<float>(d[0]), acc[rm][nt][0]);
                    acc[rm][nt][1] = fmaf(dw0 * dx1[nt], static_cast<float>(d[1]), acc[rm][nt][1]);
                    acc[rm][nt][2] = fmaf(dw1 * dx0[nt], static_cast<float>(d[2]), acc[rm][nt][2]);
                    acc[rm][nt][3] = fmaf(dw1 * dx1[nt], static_cast<float>(d[3]), acc[rm][nt][3]);
                }
            }
        }
        if (chunk + 1 < chunks) {
            commit_wide<RM, CHUNK_BYTES>(sw, next_slot, w_row0, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ============================================================================
// 7. IQ2_XXS (16, 66B): Wide BM=32/64, m16n8k32
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq2xxs_wide(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 66;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][BM][18];
    __shared__ alignas(16) uint64_t s_grid[256];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    for (int i = tid; i < 256; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq2xxs_grid[i];

    const int w_row0 = tid >> 4, w_col = tid & 15;
    uint32_t pf0[RM] = {}, pf1[RM] = {};
    prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, 0, w_row0, w_col, pf0, pf1);
    commit_wide<RM, CHUNK_BYTES>(sw, 0, w_row0, w_col, pf0, pf1);
    stage_act_2s<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, chunk + 1, w_row0, w_col, pf0, pf1);
            stage_act_2s<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
        }
        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig;
            dx0[nt] = u.act.dx[slot][t0][b];
            dx1[nt] = u.act.dx[slot][t0 + 1][b];
        }
        const int mis = (((g & chunks) ^ chunk) & 1) << 1;
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g]) + mis;
            const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g + 8]) + mis;
            const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
            const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
            const uint32_t aux0_0 = v0 ? smem_u32_a2(blk0 + 2 + b * 8) : 0u;
            const uint32_t aux1_0 = v0 ? smem_u32_a2(blk0 + 6 + b * 8) : 0u;
            const uint32_t aux0_1 = v1 ? smem_u32_a2(blk1 + 2 + b * 8) : 0u;
            const uint32_t aux1_1 = v1 ? smem_u32_a2(blk1 + 6 + b * 8) : 0u;
            const float dw0 = v0 ? (d0_all * (0.5f + static_cast<float>(aux1_0 >> 28))) : 0.0f;
            const float dw1 = v1 ? (d1_all * (0.5f + static_cast<float>(aux1_1 >> 28))) : 0.0f;
            const uint64_t g0l = v0 ? s_grid[(aux0_0 >> (8 * l_lo)) & 0xFFu] : 0ULL;
            const uint64_t g0h = v0 ? s_grid[(aux0_0 >> (8 * l_hi)) & 0xFFu] : 0ULL;
            const uint64_t g1l = v1 ? s_grid[(aux0_1 >> (8 * l_lo)) & 0xFFu] : 0ULL;
            const uint64_t g1h = v1 ? s_grid[(aux0_1 >> (8 * l_hi)) & 0xFFu] : 0ULL;
            const uint8_t s0l = v0 ? ksigns_iq2xs((aux1_0 >> (7 * l_lo)) & 127u) : 0u;
            const uint8_t s0h = v0 ? ksigns_iq2xs((aux1_0 >> (7 * l_hi)) & 127u) : 0u;
            const uint8_t s1l = v1 ? ksigns_iq2xs((aux1_1 >> (7 * l_lo)) & 127u) : 0u;
            const uint8_t s1h = v1 ? ksigns_iq2xs((aux1_1 >> (7 * l_hi)) & 127u) : 0u;
            const uint32_t a0 = v0 ? apply_sign_nib4(static_cast<uint32_t>(half_w ? (g0l >> 32) : g0l), half_w ? (s0l >> 4) : (s0l & 0xFu)) : 0u;
            const uint32_t a2 = v0 ? apply_sign_nib4(static_cast<uint32_t>(half_w ? (g0h >> 32) : g0h), half_w ? (s0h >> 4) : (s0h & 0xFu)) : 0u;
            const uint32_t a1 = v1 ? apply_sign_nib4(static_cast<uint32_t>(half_w ? (g1l >> 32) : g1l), half_w ? (s1l >> 4) : (s1l & 0xFu)) : 0u;
            const uint32_t a3 = v1 ? apply_sign_nib4(static_cast<uint32_t>(half_w ? (g1h >> 32) : g1h), half_w ? (s1h >> 4) : (s1h & 0xFu)) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                acc[rm][nt][0] = fmaf(dw0 * dx0[nt], static_cast<float>(d[0]), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dw0 * dx1[nt], static_cast<float>(d[1]), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dw1 * dx0[nt], static_cast<float>(d[2]), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dw1 * dx1[nt], static_cast<float>(d[3]), acc[rm][nt][3]);
            }
        }
        if (chunk + 1 < chunks) {
            commit_wide<RM, CHUNK_BYTES>(sw, next_slot, w_row0, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ============================================================================
// 8. Q2_0 (42, 72B): Wide BM=32/64, m16n8k32, branchless PRMT
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q2_0_wide(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 72;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][BM][18];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row0 = tid >> 4, w_col = tid & 15;
    uint32_t pf0[RM] = {}, pf1[RM] = {};
    prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, 0, w_row0, w_col, pf0, pf1);
    commit_wide<RM, CHUNK_BYTES>(sw, 0, w_row0, w_col, pf0, pf1);
    stage_act_2s<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp, q2_off = (b >> 1) * 18, q2_byte_off = (b & 1) * 8;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_wide<RM, CHUNK_BYTES>(weights, rbytes, m0, n_out, chunk + 1, w_row0, w_col, pf0, pf1);
            stage_act_2s<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
        }
        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig;
            dx0[nt] = u.act.dx[slot][t0][b];
            dx1[nt] = u.act.dx[slot][t0 + 1][b];
        }
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g]) + q2_off;
            const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g + 8]) + q2_off;
            const float dw0 = v0 ? smem_f16_a2(blk0) : 0.0f;
            const float dw1 = v1 ? smem_f16_a2(blk1) : 0.0f;
            const uint32_t a0 = v0 ? unpack_q2_0_4(blk0[2 + q2_byte_off + tig]) : 0u;
            const uint32_t a2 = v0 ? unpack_q2_0_4(blk0[2 + q2_byte_off + 4 + tig]) : 0u;
            const uint32_t a1 = v1 ? unpack_q2_0_4(blk1[2 + q2_byte_off + tig]) : 0u;
            const uint32_t a3 = v1 ? unpack_q2_0_4(blk1[2 + q2_byte_off + 4 + tig]) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                acc[rm][nt][0] = fmaf(dw0 * dx0[nt], static_cast<float>(d[0]), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dw0 * dx1[nt], static_cast<float>(d[1]), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dw1 * dx0[nt], static_cast<float>(d[2]), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dw1 * dx1[nt], static_cast<float>(d[3]), acc[rm][nt][3]);
            }
        }
        if (chunk + 1 < chunks) {
            commit_wide<RM, CHUNK_BYTES>(sw, next_slot, w_row0, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ============================================================================
// 9. IQ4_XS (23, 136B): Wide BM=32/64, m16n8k32
// ============================================================================
template <int RM, int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq4xs_wide(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BM = RM * 16;
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 136;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][BM][34];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row0 = tid >> 4, w_col = tid & 15;
    uint32_t pf0[RM] = {}, pf1[RM] = {}, pf2[RM] = {};
    auto pf_w = [&](int chunk) {
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int gr = m0 + rm * 16 + w_row0;
            if (gr < n_out) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(
                    weights + static_cast<size_t>(gr) * rbytes + static_cast<size_t>(chunk) * CHUNK_BYTES);
                pf0[rm] = __ldg(p32 + w_col);
                pf1[rm] = __ldg(p32 + w_col + 16);
                if (w_col + 32 < 34) pf2[rm] = __ldg(p32 + w_col + 32);
            }
        }
    };
    auto cm_w = [&](int slot) {
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int lr = rm * 16 + w_row0;
            sw[slot][lr][w_col] = pf0[rm];
            sw[slot][lr][w_col + 16] = pf1[rm];
            if (w_col + 32 < 34) sw[slot][lr][w_col + 32] = pf2[rm];
        }
    };
    auto map_iq4nl_4 = [](uint32_t raw, bool hi) -> uint32_t {
        const uint32_t r = hi ? (raw >> 4) : raw;
        const uint32_t v0 = static_cast<uint8_t>(strata::nemochonk::iq::c_kvalues_iq4nl[r & 0x0Fu]);
        const uint32_t v1 = static_cast<uint8_t>(strata::nemochonk::iq::c_kvalues_iq4nl[(r >> 8) & 0x0Fu]);
        const uint32_t v2 = static_cast<uint8_t>(strata::nemochonk::iq::c_kvalues_iq4nl[(r >> 16) & 0x0Fu]);
        const uint32_t v3 = static_cast<uint8_t>(strata::nemochonk::iq::c_kvalues_iq4nl[(r >> 24) & 0x0Fu]);
        return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
    };

    pf_w(0); cm_w(0);
    stage_act_2s<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[RM][NTILES][4] = {};
    const int b = warp;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            pf_w(chunk + 1);
            stage_act_2s<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
        }
        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig;
            dx0[nt] = u.act.dx[slot][t0][b];
            dx1[nt] = u.act.dx[slot][t0 + 1][b];
        }
#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int r0 = m0 + rm * 16 + g, r1 = r0 + 8;
            const bool v0 = (r0 < n_out), v1 = (r1 < n_out);
            const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g]);
            const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][rm * 16 + g + 8]);
            float dw0 = 0.0f, dw1 = 0.0f;
            if (v0) {
                const uint16_t sh = smem_u16_a2(blk0 + 2);
                const uint8_t sl = blk0[4 + (b >> 1)];
                const int ls = ((sl >> (4 * (b & 1))) & 15) | (((sh >> (2 * b)) & 3) << 4);
                dw0 = smem_f16_a2(blk0) * static_cast<float>(ls - 32);
            }
            if (v1) {
                const uint16_t sh = smem_u16_a2(blk1 + 2);
                const uint8_t sl = blk1[4 + (b >> 1)];
                const int ls = ((sl >> (4 * (b & 1))) & 15) | (((sh >> (2 * b)) & 3) << 4);
                dw1 = smem_f16_a2(blk1) * static_cast<float>(ls - 32);
            }
            const uint32_t raw0 = v0 ? smem_u32_a2(blk0 + 8 + b * 16 + tig * 4) : 0u;
            const uint32_t raw1 = v1 ? smem_u32_a2(blk1 + 8 + b * 16 + tig * 4) : 0u;
            const uint32_t a0 = v0 ? map_iq4nl_4(raw0, false) : 0u;
            const uint32_t a2 = v0 ? map_iq4nl_4(raw0, true) : 0u;
            const uint32_t a1 = v1 ? map_iq4nl_4(raw1, false) : 0u;
            const uint32_t a3 = v1 ? map_iq4nl_4(raw1, true) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                acc[rm][nt][0] = fmaf(dw0 * dx0[nt], static_cast<float>(d[0]), acc[rm][nt][0]);
                acc[rm][nt][1] = fmaf(dw0 * dx1[nt], static_cast<float>(d[1]), acc[rm][nt][1]);
                acc[rm][nt][2] = fmaf(dw1 * dx0[nt], static_cast<float>(d[2]), acc[rm][nt][2]);
                acc[rm][nt][3] = fmaf(dw1 * dx1[nt], static_cast<float>(d[3]), acc[rm][nt][3]);
            }
        }
        if (chunk + 1 < chunks) {
            cm_w(next_slot);
            __syncthreads();
        }
    }
    reduce_and_store_wide<RM, NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

} // namespace wide

// Fused paired Q4_K ffn_gate + ffn_up + SwiGLU + Q8_1 quantization (T <= 16, BM = 32).
// Shares x_q8_1 cp.async loads and b0/b1 MMA fragments across both matrices (2x less activation traffic),
// eliminates intermediate ffn_g/ffn_u DRAM traffic, and removes the standalone SwiGLU+Q8_1 kernel launch.
// Requires n_in % 256 == 0, n_out % 32 == 0, 16-byte aligned weight pointers.
namespace wide {
__device__ __forceinline__ float ffn_q81_div_full(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float ffn_q81_clamp(float v) {
    if (!isfinite(v)) return 0.0f;
    return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v;
}

template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q4k_ffn_gu_swiglu_q8_1(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
    const Q81Block* __restrict__ xq, Q81Block* __restrict__ y_q8,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int RM = 2;
    constexpr int BM = 32;
    constexpr int BN = NTILES * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * 144u;

    __shared__ alignas(16) uint8_t sw_g[3][BM][144];
    __shared__ alignas(16) uint8_t sw_u[3][BM][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[3][BN][272];
            float dx[3][BN][8];
            float xs[3][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row0 = tid >> 4;
    const int w_seg = tid & 15;
    const bool seg_ok = (w_seg < 9);

    auto stage_chunk = [&](int chunk, int slot) {
        if (seg_ok) {
#pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int lr = rm * 16 + w_row0;
                const int gr = m0 + lr;
                const size_t woff = static_cast<size_t>(gr) * rbytes +
                                    static_cast<size_t>(chunk) * 144u + static_cast<size_t>(w_seg) * 16u;
                const unsigned sg_addr = static_cast<unsigned>(__cvta_generic_to_shared(&sw_g[slot][lr][w_seg * 16]));
                const unsigned su_addr = static_cast<unsigned>(__cvta_generic_to_shared(&sw_u[slot][lr][w_seg * 16]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;"
                             :: "r"(sg_addr), "l"(wg + woff) : "memory");
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 16;"
                             :: "r"(su_addr), "l"(wu + woff) : "memory");
            }
        }
        if (tid < BN * 8) {
            const int tk = tid >> 3, b = tid & 7;
            if (tk < T) {
                const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
                const float dx = __low2float(blk.ds);
                u.act.dx[slot][tk][b] = dx;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                const uint32_t x0 = s32[0], x1 = s32[1], x2 = s32[2], x3 = s32[3];
                const uint32_t x4 = s32[4], x5 = s32[5], x6 = s32[6], x7 = s32[7];
                int qsum = __dp4a(0x01010101, static_cast<int>(x0), 0);
                qsum = __dp4a(0x01010101, static_cast<int>(x1), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x2), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x3), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x4), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x5), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x6), qsum);
                qsum = __dp4a(0x01010101, static_cast<int>(x7), qsum);
                u.act.xs[slot][tk][b] = dx * static_cast<float>(qsum);
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(x0, x1, x2, x3);
                dst4[1] = make_uint4(x4, x5, x6, x7);
            } else {
                u.act.dx[slot][tk][b] = 0.0f;
                u.act.xs[slot][tk][b] = 0.0f;
                uint4* dst4 = reinterpret_cast<uint4*>(&u.act.xq[slot][tk][b * 32]);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (chunks > 0) stage_chunk(0, 0);
    if (chunks > 1) stage_chunk(1, 1);

    float acc_g[RM][NTILES][4] = {};
    float acc_u[RM][NTILES][4] = {};
    const int b = warp, j = b >> 1, hi = b & 1;
    int slot = 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        if (chunk + 2 < chunks) {
            const int nslot = (slot == 0) ? 2 : (slot - 1);
            stage_chunk(chunk + 2, nslot);
        }

        uint32_t b0[NTILES], b1[NTILES];
        float dx0[NTILES], dx1[NTILES], xs0[NTILES], xs1[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            b0[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            b1[nt] = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            dx0[nt] = u.act.dx[slot][t0][b];
            dx1[nt] = u.act.dx[slot][t1][b];
            xs0[nt] = u.act.xs[slot][t0][b];
            xs1[nt] = u.act.xs[slot][t1][b];
        }

#pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            // Gate matrix
            {
                const uint8_t* blk0 = sw_g[slot][rm * 16 + g];
                const uint8_t* blk1 = sw_g[slot][rm * 16 + g + 8];
                const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
                const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4);
                const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4);
                const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                    acc_g[rm][nt][0] = fmaf(ds0 * dx0[nt], static_cast<float>(d[0]), fmaf(-ms0, xs0[nt], acc_g[rm][nt][0]));
                    acc_g[rm][nt][1] = fmaf(ds0 * dx1[nt], static_cast<float>(d[1]), fmaf(-ms0, xs1[nt], acc_g[rm][nt][1]));
                    acc_g[rm][nt][2] = fmaf(ds1 * dx0[nt], static_cast<float>(d[2]), fmaf(-ms1, xs0[nt], acc_g[rm][nt][2]));
                    acc_g[rm][nt][3] = fmaf(ds1 * dx1[nt], static_cast<float>(d[3]), fmaf(-ms1, xs1[nt], acc_g[rm][nt][3]));
                }
            }
            // Up matrix
            {
                const uint8_t* blk0 = sw_u[slot][rm * 16 + g];
                const uint8_t* blk1 = sw_u[slot][rm * 16 + g + 8];
                const half2 dm0 = *reinterpret_cast<const half2*>(blk0);
                const half2 dm1 = *reinterpret_cast<const half2*>(blk1);
                float s0 = 0.0f, mn0 = 0.0f, s1 = 0.0f, mn1 = 0.0f;
                decode_k4_scale_min(blk0 + 4, b, s0, mn0);
                decode_k4_scale_min(blk1 + 4, b, s1, mn1);
                const float ds0 = __low2float(dm0) * s0, ms0 = __high2float(dm0) * mn0;
                const float ds1 = __low2float(dm1) * s1, ms1 = __high2float(dm1) * mn1;
                const uint32_t raw0_lo = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + tig * 4);
                const uint32_t raw0_hi = *reinterpret_cast<const uint32_t*>(blk0 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t raw1_lo = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + tig * 4);
                const uint32_t raw1_hi = *reinterpret_cast<const uint32_t*>(blk1 + 16 + 32 * j + 16 + tig * 4);
                const uint32_t a0 = hi ? ((raw0_lo >> 4) & 0x0F0F0F0Fu) : (raw0_lo & 0x0F0F0F0Fu);
                const uint32_t a2 = hi ? ((raw0_hi >> 4) & 0x0F0F0F0Fu) : (raw0_hi & 0x0F0F0F0Fu);
                const uint32_t a1 = hi ? ((raw1_lo >> 4) & 0x0F0F0F0Fu) : (raw1_lo & 0x0F0F0F0Fu);
                const uint32_t a3 = hi ? ((raw1_hi >> 4) & 0x0F0F0F0Fu) : (raw1_hi & 0x0F0F0F0Fu);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    int32_t d[4] = {0, 0, 0, 0};
                    mma_s8_m16n8k32(d, a0, a1, a2, a3, b0[nt], b1[nt]);
                    acc_u[rm][nt][0] = fmaf(ds0 * dx0[nt], static_cast<float>(d[0]), fmaf(-ms0, xs0[nt], acc_u[rm][nt][0]));
                    acc_u[rm][nt][1] = fmaf(ds0 * dx1[nt], static_cast<float>(d[1]), fmaf(-ms0, xs1[nt], acc_u[rm][nt][1]));
                    acc_u[rm][nt][2] = fmaf(ds1 * dx0[nt], static_cast<float>(d[2]), fmaf(-ms1, xs0[nt], acc_u[rm][nt][2]));
                    acc_u[rm][nt][3] = fmaf(ds1 * dx1[nt], static_cast<float>(d[3]), fmaf(-ms1, xs1[nt], acc_u[rm][nt][3]));
                }
            }
        }
        slot = (slot == 2) ? 0 : (slot + 1);
    }

    // Reuse sw_g / sw_u (free after loop!) to hold reduced 32xBN gate and up outputs.
    float* s_g = reinterpret_cast<float*>(&sw_g[0][0][0]); // [BN][32] (<= 2048 B)
    float* s_u = reinterpret_cast<float*>(&sw_u[0][0][0]); // [BN][32] (<= 2048 B)
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            u.red[warp][t0][g] = acc_g[rm][nt][0];
            u.red[warp][t1][g] = acc_g[rm][nt][1];
            u.red[warp][t0][8 + g] = acc_g[rm][nt][2];
            u.red[warp][t1][8 + g] = acc_g[rm][nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < T * 16; idx += 256) {
            const int tk = idx >> 4, lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            s_g[tk * 32 + rm * 16 + lr] = sum;
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            u.red[warp][t0][g] = acc_u[rm][nt][0];
            u.red[warp][t1][g] = acc_u[rm][nt][1];
            u.red[warp][t0][8 + g] = acc_u[rm][nt][2];
            u.red[warp][t1][8 + g] = acc_u[rm][nt][3];
        }
        __syncthreads();
        for (int idx = tid; idx < T * 16; idx += 256) {
            const int tk = idx >> 4, lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += u.red[k][tk][lr];
            s_u[tk * 32 + rm * 16 + lr] = sum;
        }
    }
    __syncthreads();

    // Fused SwiGLU + Q8_1 quantization: 1 warp = 32 contiguous rows = 1 exact Q8_1 block.
    const int n_blk_out = n_out >> 5;
    const int blk_col = m0 >> 5;
    for (int tk = warp; tk < T; tk += 8) {
        const float gv = s_g[tk * 32 + lane];
        const float uv = s_u[tk * 32 + lane];
        const float v_raw = (gv / (1.0f + expf(-gv))) * uv;
        const float v = isfinite(v_raw) ? v_raw : 0.0f;
        float amax = fabsf(v);
        float sum = v;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        const float d = ffn_q81_clamp(ffn_q81_div_full(amax, 127.0f));
        int8_t q = 0;
        if (isfinite(d) && d > 0.0f) {
            const float qf_raw = ffn_q81_div_full(v, d);
            const float qf = isfinite(qf_raw) ? roundf(qf_raw) : 0.0f;
            q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
        }
        Q81Block& out_blk = y_q8[static_cast<size_t>(tk) * n_blk_out + blk_col];
        out_blk.qs[lane] = q;
        if (lane == 0) {
            out_blk.ds = __halves2half2(__float2half(d), __float2half(ffn_q81_clamp(sum)));
        }
    }
#else
    (void)wg; (void)wu; (void)xq; (void)y_q8; (void)n_in; (void)n_out; (void)T;
#endif
}
} // namespace wide

inline bool launch_tc16_q4k_ffn_gu_swiglu_q8_1(
    const void* wg, const void* wu, const void* x_q8_1, void* y_q8_1,
    int K, int N, int T, cudaStream_t s) {
    if (!tc16_device_supported()) return false;
    if ((K & 255) != 0 || (N & 31) != 0 || T <= 0 || T > 16) return false;
    if ((reinterpret_cast<uintptr_t>(wg) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(wu) & 15u) != 0) return false;
    const unsigned grid = static_cast<unsigned>(N >> 5);
    const auto* wgp = static_cast<const uint8_t*>(wg);
    const auto* wup = static_cast<const uint8_t*>(wu);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    auto* y = static_cast<Q81Block*>(y_q8_1);
    if (T <= 8) wide::k_tc16_q4k_ffn_gu_swiglu_q8_1<1><<<grid, 256, 0, s>>>(wgp, wup, x, y, K, N, T);
    else        wide::k_tc16_q4k_ffn_gu_swiglu_q8_1<2><<<grid, 256, 0, s>>>(wgp, wup, x, y, K, N, T);
    return cudaGetLastError() == cudaSuccess;
}

// Q4_K Split-K launcher for small-N (N<=1024 -> BM=16, SK=10..13) and medium-N large-K (ffn_dn N=6656, K>=16384 -> BM=32, SK=2).
inline bool launch_tc16_q4k_splitk(const void* weights, const void* x_q8_1, float* y,
                                   float* scratch, size_t scratch_floats,
                                   int K, int N, int T, cudaStream_t s,
                                   int force_bm = 0, int force_sk = 0,
                                   bool q4k_gm = false) {
    if (!tc16_device_supported()) return false;
    if (!scratch || (K & 255) != 0 || T <= 0 || T > 16 ||
        (reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
    const int chunks = K >> 8;
    int bm = 0, sk = 0;
    if (force_bm > 0 && force_sk > 1) {
        bm = force_bm;
        sk = force_sk;
    } else if (N <= 1024) {
        bm = 16;
        const int n_tiles = (N + 15) / 16;
        sk = (chunks >= 26) ? 10 : ((chunks >= 16) ? 8 : ((chunks >= 8) ? 4 : 1));
        if (n_tiles * sk > 256) sk = std::max(1, 256 / std::max(1, n_tiles));
    } else if (N >= 6144 && N < 16384 && K >= 4096) {
        // ffn_dn (N=6656, K=19968) and wo (N=6656, K=4096): BM=32, SK=2 -> 416 CTAs.
        // Measured on RTX 5090: wo 1.086 -> 0.974 ms/r (734.6 -> 818.4 GB/s).
        bm = 32;
        sk = 2;
    } else {
        return false;
    }
    if (sk <= 1) return false;
    if (static_cast<size_t>(sk) * static_cast<size_t>(T) * static_cast<size_t>(N) > scratch_floats) return false;
    const unsigned n_tiles = static_cast<unsigned>((N + bm - 1) / bm);
    const dim3 g1(n_tiles, static_cast<unsigned>(sk));
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const bool t8 = (T <= 8);
    if (q4k_gm) {
        if (bm == 16) {
            if (t8) wide::k_tc16_q4k_wide_splitk_s1_gm<1, 1><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
            else    wide::k_tc16_q4k_wide_splitk_s1_gm<1, 2><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
        } else if (bm == 32) {
            if (t8) wide::k_tc16_q4k_wide_splitk_s1_gm<2, 1><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
            else    wide::k_tc16_q4k_wide_splitk_s1_gm<2, 2><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
        } else if (bm == 64) {
            if (t8) wide::k_tc16_q4k_wide_splitk_s1_gm<4, 1><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
            else    wide::k_tc16_q4k_wide_splitk_s1_gm<4, 2><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
        } else {
            return false;
        }
    } else if (bm == 16) {
        if (t8) wide::k_tc16_q4k_wide_splitk_s1<1, 1><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
        else    wide::k_tc16_q4k_wide_splitk_s1<1, 2><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
    } else if (bm == 32) {
        if (t8) wide::k_tc16_q4k_wide_splitk_s1<2, 1><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
        else    wide::k_tc16_q4k_wide_splitk_s1<2, 2><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
    } else if (bm == 64) {
        if (t8) wide::k_tc16_q4k_wide_splitk_s1<4, 1><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
        else    wide::k_tc16_q4k_wide_splitk_s1<4, 2><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
    } else {
        return false;
    }
    const bool aligned_f4 = ((N & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(scratch) & 15u) == 0) &&
                            ((reinterpret_cast<uintptr_t>(y) & 15u) == 0);
    if (aligned_f4) {
        const unsigned tot4 = static_cast<unsigned>(T * (N >> 2));
        wide::k_tc16_splitk_reduce_f4<0><<<(tot4 + 255u) / 256u, 256, 0, s>>>(scratch, y, N, T, sk);
    } else {
        const dim3 g2(static_cast<unsigned>(T), static_cast<unsigned>((N + 255) / 256));
        ext::k_tc16_q8_0_splitk_s2<0><<<g2, 256, 0, s>>>(scratch, y, N, T, sk);
    }
    return cudaGetLastError() == cudaSuccess;
}

// Dispatch wide BM=32 (RM=2) / BM=64 (RM=4) tc16 kernels.
// bm_mode: 0 = auto shape-aware (LUT-free Q4_K/Q2_K/Q2_0 only: N>=16384 -> BM=64, N>=6144 -> BM=32, else BM=16),
//          16 = disable wide (force Round 1 BM=16), 32 = force BM=32, 64 = force BM=64.
inline bool launch_tc16_wide(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                             int K, int N, int T, cudaStream_t s, int bm_mode = 0,
                             bool q4k_gm = false) {
    if (!tc16_device_supported()) return false;
    if ((K & 255) != 0 || T <= 0 || T > 16 || bm_mode == 16 ||
        (reinterpret_cast<uintptr_t>(weights) & 3u) != 0) return false;
    const bool even_chunks = (((static_cast<size_t>(N) * (K >> 8)) & 1u) == 0);
    int bm = 32;
    if (bm_mode == 64) bm = 64;
    else if (bm_mode == 32) bm = 32;
    else {
        // Measured on RTX 5090 (170 SMs, GLIMMER_PROFILE_OPS=1):
        //   - LUT-free Q4_K (12), Q2_K (10), Q2_0 (42) gain at BM=32/64 when N>=6144:
        //       Q4_K ffn_gu 921->1255 GB/s, lm_head 1108->1469 GB/s, ffn_dn 772->831 GB/s.
        //   - N=4096 (qkvg) regresses at BM=32 (128 CTAs leaves 42/170 SMs idle): keep BM=16.
        //   - LUT-based IQ/Q3_K kernels regress at BM=32/64 on RTX 5090 (170 SMs), but win at BM=32
        //     on smaller Ada/Blackwell parts (e.g. RTX 5080 84 SMs: ISTA 3.25.gguf 30.90 -> 28.86 ms, +6.9%).
        const bool lut_free = (ggml_type == 12 || ggml_type == 10 || ggml_type == 42);
        if (N < 6144) return false;
        if (lut_free) {
            bm = (N >= 16384) ? 64 : 32;
        } else {
            static int cached_sms[16] = {};
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
            if (cached_sms[dev] == 0) {
                cudaDeviceGetAttribute(&cached_sms[dev], cudaDevAttrMultiProcessorCount, dev);
            }
            if (cached_sms[dev] <= 0 || cached_sms[dev] >= 128) return false;
            bm = 32;
        }
    }
    const bool t8 = (T <= 8);
    const unsigned grid = static_cast<unsigned>((N + bm - 1) / bm);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);

#define LAUNCH_W(fn) do { \
    if (bm == 64) { if (t8) fn<4, 1><<<grid, 256, 0, s>>>(w, x, y, K, N, T); else fn<4, 2><<<grid, 256, 0, s>>>(w, x, y, K, N, T); } \
    else          { if (t8) fn<2, 1><<<grid, 256, 0, s>>>(w, x, y, K, N, T); else fn<2, 2><<<grid, 256, 0, s>>>(w, x, y, K, N, T); } \
    return cudaGetLastError() == cudaSuccess; \
} while (0)

    switch (ggml_type) {
    case 12:
        if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
        if (q4k_gm) { LAUNCH_W(wide::k_tc16_q4k_wide_3stage_gm); }
        LAUNCH_W(wide::k_tc16_q4k_wide_3stage);
    case 10: LAUNCH_W(wide::k_tc16_q2k_wide);
    case 11: if (!even_chunks) return false; LAUNCH_W(wide::k_tc16_q3k_wide);
    case 16: if (!even_chunks) return false; LAUNCH_W(wide::k_tc16_iq2xxs_wide);
    case 17: if (!even_chunks) return false; LAUNCH_W(wide::k_tc16_iq2xs_wide);
    case 18:
        if (!even_chunks) return false;
        if (bm == 64) { if (t8) wide::k_tc16_iq3_wide<18, 4, 1><<<grid, 256, 0, s>>>(w, x, y, K, N, T); else wide::k_tc16_iq3_wide<18, 4, 2><<<grid, 256, 0, s>>>(w, x, y, K, N, T); }
        else          { if (t8) wide::k_tc16_iq3_wide<18, 2, 1><<<grid, 256, 0, s>>>(w, x, y, K, N, T); else wide::k_tc16_iq3_wide<18, 2, 2><<<grid, 256, 0, s>>>(w, x, y, K, N, T); }
        return cudaGetLastError() == cudaSuccess;
    case 21:
        if (!even_chunks) return false;
        if (bm == 64) { if (t8) wide::k_tc16_iq3_wide<21, 4, 1><<<grid, 256, 0, s>>>(w, x, y, K, N, T); else wide::k_tc16_iq3_wide<21, 4, 2><<<grid, 256, 0, s>>>(w, x, y, K, N, T); }
        else          { if (t8) wide::k_tc16_iq3_wide<21, 2, 1><<<grid, 256, 0, s>>>(w, x, y, K, N, T); else wide::k_tc16_iq3_wide<21, 2, 2><<<grid, 256, 0, s>>>(w, x, y, K, N, T); }
        return cudaGetLastError() == cudaSuccess;
    case 22: if (!even_chunks) return false; LAUNCH_W(wide::k_tc16_iq2s_wide);
    case 23: LAUNCH_W(wide::k_tc16_iq4xs_wide);
    case 42: LAUNCH_W(wide::k_tc16_q2_0_wide);
    default: return false;
    }
#undef LAUNCH_W
}
