#pragma once
// engine/src/glimmer/glimmer_tc16_ext.cuh
// 2-stage double-buffered SMEM INT8 Tensor Core (mma.sync.m16n8k32 / m16n8k16 on SM80+,
// m8n8k16 on SM75) verify & batched decode kernels (T <= 64 via blockIdx.y) covering:
//   Q8_0 (8), Q2_K (10), Q3_K (11), Q6_K (14), IQ2_XXS (16), IQ2_XS (17),
//   IQ1_S (19), IQ4_XS (23), IQ1_M (29), NVFP4 (40), Q2_0 (42).
//
// Included by glimmer_tc16.cuh inside namespace strata::glimmer::tc16.

namespace ext {

// Shared helper to load a chunk of 16 rows x CHUNK_BYTES (up to 128 B = 32 u32) via 256 threads.
// Uses strictly 4B-aligned 32-bit ld.global.cs streaming loads (zero LDG.U16, zero L2 thrash).
// For CHUNK_BYTES % 4 == 2, loads 1 extra u32 from floor-4B address and readers add
// ((row * chunks + chunk) & 1) << 1 byte offset.
template <int CHUNK_BYTES>
__device__ __forceinline__ void prefetch_chunk_16r(
    const uint8_t* row_ptr, bool w_ok, int chunk, int w_col,
    uint32_t& pf0, uint32_t& pf1) {
    static_assert(CHUNK_BYTES <= 128, "use wide helper for > 128B");
    constexpr int LOAD_U32 = (CHUNK_BYTES >> 2) + ((CHUNK_BYTES & 2) ? 1 : 0);
    if (w_ok) {
        const uint8_t* p = row_ptr + static_cast<size_t>(chunk) * CHUNK_BYTES;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(
            (CHUNK_BYTES & 2) ? (reinterpret_cast<uintptr_t>(p) & ~uintptr_t(3))
                              : reinterpret_cast<uintptr_t>(p));
        if (w_col < LOAD_U32) pf0 = pdl::ld_cs_u32(p32 + w_col);
        if (w_col + 16 < LOAD_U32) pf1 = pdl::ld_cs_u32(p32 + w_col + 16);
    }
}

template <int CHUNK_BYTES, int STRIDE_U32>
__device__ __forceinline__ void commit_chunk_16r(
    uint32_t (&sw)[2][16][STRIDE_U32], int slot, int w_row, int w_col,
    uint32_t pf0, uint32_t pf1) {
    constexpr int LOAD_U32 = (CHUNK_BYTES >> 2) + ((CHUNK_BYTES & 2) ? 1 : 0);
    if (w_col < LOAD_U32) sw[slot][w_row][w_col] = pf0;
    if (w_col + 16 < LOAD_U32) sw[slot][w_row][w_col + 16] = pf1;
}

template <int BN, bool WITH_SUM16 = false, bool WITH_SUM8 = false>
__device__ __forceinline__ void stage_act_blk(
    const Q81Block* xq_tile, int chunk, int slot, int tid, int nb32, int T_cur,
    int8_t (&s_xq)[2][BN][272], float (&s_dx)[2][BN][8],
    float (*s_xs16)[BN][16] = nullptr, int16_t (*s_xs8)[BN][32] = nullptr) {
    if (tid < BN * 8) {
        const int tk = tid >> 3;
        const int b = tid & 7;
        if (tk < T_cur) {
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
            const float dx = __low2float(pdl::ld_act(&blk.ds));
            s_dx[slot][tk][b] = dx;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = pdl::ld_act(s32 + 0), x1 = pdl::ld_act(s32 + 1), x2 = pdl::ld_act(s32 + 2), x3 = pdl::ld_act(s32 + 3);
            const uint32_t x4 = pdl::ld_act(s32 + 4), x5 = pdl::ld_act(s32 + 5), x6 = pdl::ld_act(s32 + 6), x7 = pdl::ld_act(s32 + 7);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_xq[slot][tk][b * 32]);
            dst4[0] = make_uint4(x0, x1, x2, x3);
            dst4[1] = make_uint4(x4, x5, x6, x7);
            if constexpr (WITH_SUM16) {
                int s0 = tc16_dp4a(0x01010101, static_cast<int>(x0), 0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x1), s0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x2), s0);
                s0 = tc16_dp4a(0x01010101, static_cast<int>(x3), s0);
                int s1 = tc16_dp4a(0x01010101, static_cast<int>(x4), 0);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x5), s1);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x6), s1);
                s1 = tc16_dp4a(0x01010101, static_cast<int>(x7), s1);
                s_xs16[slot][tk][b * 2 + 0] = static_cast<float>(s0);
                s_xs16[slot][tk][b * 2 + 1] = static_cast<float>(s1);
            }
            if constexpr (WITH_SUM8) {
                s_xs8[slot][tk][b * 4 + 0] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x1), tc16_dp4a(0x01010101, static_cast<int>(x0), 0)));
                s_xs8[slot][tk][b * 4 + 1] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x3), tc16_dp4a(0x01010101, static_cast<int>(x2), 0)));
                s_xs8[slot][tk][b * 4 + 2] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x5), tc16_dp4a(0x01010101, static_cast<int>(x4), 0)));
                s_xs8[slot][tk][b * 4 + 3] = static_cast<int16_t>(
                    tc16_dp4a(0x01010101, static_cast<int>(x7), tc16_dp4a(0x01010101, static_cast<int>(x6), 0)));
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
            if constexpr (WITH_SUM8) {
                s_xs8[slot][tk][b * 4 + 0] = 0;
                s_xs8[slot][tk][b * 4 + 1] = 0;
                s_xs8[slot][tk][b * 4 + 2] = 0;
                s_xs8[slot][tk][b * 4 + 3] = 0;
            }
        }
    }
}

template <int NTILES, int BN>
__device__ __forceinline__ void reduce_and_store_16r(
    float (&acc)[NTILES][4], float (&red)[8][BN][17],
    float* y_tile, int m0, int n_out, int T_cur,
    int tid, int warp, int g, int tig) {
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        red[warp][t0][g] = acc[nt][0];
        red[warp][t1][g] = acc[nt][1];
        red[warp][t0][8 + g] = acc[nt][2];
        red[warp][t1][8 + g] = acc[nt][3];
    }
    __syncthreads();
    for (int idx = tid; idx < T_cur * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += red[k][tk][lr];
            y_tile[static_cast<size_t>(tk) * n_out + row] = sum;
        }
    }
}

// ---- IQ2_XS (17, 74 B / 256w, 16-elem sub-scales -> m16n8k16) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq2xs_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 74;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint32_t sw[2][16][20];
    __shared__ alignas(16) uint32_t s_grid[2][512];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    for (int i = tid; i < 512; i += 256) {
        const uint64_t gv = __ldg(&strata::nemochonk::iq::c_iq2xs_grid[i]);
        s_grid[0][i] = static_cast<uint32_t>(gv);
        s_grid[1][i] = static_cast<uint32_t>(gv >> 32);
    }

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u;
    prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, 0, w_col, pf0, pf1);
    commit_chunk_16r<CHUNK_BYTES>(sw, 0, w_row, w_col, pf0, pf1);
    pdl::wait();
    pdl::trigger();
    stage_act_blk<BN>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];
    const int row_par = g & chunks & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN>(xq_tile, chunk + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }
        const int mis = ((row_par ^ chunk) & 1) << 1;
        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][g]) + mis;
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][g + 8]) + mis;
        const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
        const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
        const uint8_t scb0 = v0 ? blk0[66 + b] : 0u;
        const uint8_t scb1 = v1 ? blk1[66 + b] : 0u;

#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int l = h16 * 2 + l_lo;
            const float dw0 = v0 ? (d0_all * (0.5f + static_cast<float>(h16 ? (scb0 >> 4) : (scb0 & 0xFu)))) : 0.0f;
            const float dw1 = v1 ? (d1_all * (0.5f + static_cast<float>(h16 ? (scb1 >> 4) : (scb1 & 0xFu)))) : 0.0f;
            const uint16_t q0 = v0 ? smem_u16_a2(blk0 + 2 + (4 * b + l) * 2) : 0u;
            const uint16_t q1 = v1 ? smem_u16_a2(blk1 + 2 + (4 * b + l) * 2) : 0u;
            const uint32_t g0 = v0 ? my_grid[q0 & 511u] : 0u;
            const uint32_t g1 = v1 ? my_grid[q1 & 511u] : 0u;
            const uint8_t s0 = v0 ? ksigns_iq2xs(q0 >> 9) : 0u;
            const uint8_t s1 = v1 ? ksigns_iq2xs(q1 >> 9) : 0u;
            const uint32_t a0 = v0 ? apply_sign_nib4(g0, half_w ? (s0 >> 4) : (s0 & 0xFu)) : 0u;
            const uint32_t a1 = v1 ? apply_sign_nib4(g1, half_w ? (s1 >> 4) : (s1 & 0xFu)) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d, a0, a1, b0);
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), acc[nt][3]);
            }
        }
        if (chunk + 1 < chunks) {
            commit_chunk_16r<CHUNK_BYTES>(sw, next_slot, w_row, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- IQ2_XXS (16, 66 B / 256w, 32-elem scales -> m16n8k32) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq2xxs_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 66;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint32_t sw[2][16][18];
    __shared__ alignas(16) uint32_t s_grid[2][256];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    for (int i = tid; i < 256; i += 256) {
        const uint64_t gv = __ldg(&strata::nemochonk::iq::c_iq2xxs_grid[i]);
        s_grid[0][i] = static_cast<uint32_t>(gv);
        s_grid[1][i] = static_cast<uint32_t>(gv >> 32);
    }

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u;
    prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, 0, w_col, pf0, pf1);
    commit_chunk_16r<CHUNK_BYTES>(sw, 0, w_row, w_col, pf0, pf1);
    pdl::wait();
    pdl::trigger();
    stage_act_blk<BN>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];
    const int row_par = g & chunks & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN>(xq_tile, chunk + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }
        const int mis = ((row_par ^ chunk) & 1) << 1;
        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][g]) + mis;
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][g + 8]) + mis;
        const float d0_all = v0 ? (smem_f16_a2(blk0) * 0.25f) : 0.0f;
        const float d1_all = v1 ? (smem_f16_a2(blk1) * 0.25f) : 0.0f;
        const uint32_t aux0_0 = v0 ? smem_u32_a2(blk0 + 2 + b * 8) : 0u;
        const uint32_t aux1_0 = v0 ? smem_u32_a2(blk0 + 6 + b * 8) : 0u;
        const uint32_t aux0_1 = v1 ? smem_u32_a2(blk1 + 2 + b * 8) : 0u;
        const uint32_t aux1_1 = v1 ? smem_u32_a2(blk1 + 6 + b * 8) : 0u;
        const float dw0 = v0 ? (d0_all * (0.5f + static_cast<float>(aux1_0 >> 28))) : 0.0f;
        const float dw1 = v1 ? (d1_all * (0.5f + static_cast<float>(aux1_1 >> 28))) : 0.0f;

        const uint32_t g0l = v0 ? my_grid[(aux0_0 >> (8 * l_lo)) & 0xFFu] : 0u;
        const uint32_t g0h = v0 ? my_grid[(aux0_0 >> (8 * l_hi)) & 0xFFu] : 0u;
        const uint32_t g1l = v1 ? my_grid[(aux0_1 >> (8 * l_lo)) & 0xFFu] : 0u;
        const uint32_t g1h = v1 ? my_grid[(aux0_1 >> (8 * l_hi)) & 0xFFu] : 0u;
        const uint8_t s0l = v0 ? ksigns_iq2xs((aux1_0 >> (7 * l_lo)) & 127u) : 0u;
        const uint8_t s0h = v0 ? ksigns_iq2xs((aux1_0 >> (7 * l_hi)) & 127u) : 0u;
        const uint8_t s1l = v1 ? ksigns_iq2xs((aux1_1 >> (7 * l_lo)) & 127u) : 0u;
        const uint8_t s1h = v1 ? ksigns_iq2xs((aux1_1 >> (7 * l_hi)) & 127u) : 0u;
        const uint32_t a0 = v0 ? apply_sign_nib4(g0l, half_w ? (s0l >> 4) : (s0l & 0xFu)) : 0u;
        const uint32_t a2 = v0 ? apply_sign_nib4(g0h, half_w ? (s0h >> 4) : (s0h & 0xFu)) : 0u;
        const uint32_t a1 = v1 ? apply_sign_nib4(g1l, half_w ? (s1l >> 4) : (s1l & 0xFu)) : 0u;
        const uint32_t a3 = v1 ? apply_sign_nib4(g1h, half_w ? (s1h >> 4) : (s1h & 0xFu)) : 0u;

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            acc[nt][0] = fmaf(dw0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), acc[nt][3]);
        }
        if (chunk + 1 < chunks) {
            commit_chunk_16r<CHUNK_BYTES>(sw, next_slot, w_row, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- Q2_K (10, 84 B / 256w, 16-elem scale+min -> m16n8k16) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q2k_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 84;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint32_t sw[2][16][22];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
            float xs16[2][BN][16];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u;
    prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, 0, w_col, pf0, pf1);
    commit_chunk_16r<CHUNK_BYTES>(sw, 0, w_row, w_col, pf0, pf1);
    pdl::wait();
    pdl::trigger();
    stage_act_blk<BN, true>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs16);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, n = b >> 2, shift = (b & 3) * 2;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN, true>(xq_tile, chunk + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs16);
        }
        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][g]);
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][g + 8]);
        const float d0 = v0 ? smem_f16_a2(blk0 + 80) : 0.0f;
        const float dm0 = v0 ? smem_f16_a2(blk0 + 82) : 0.0f;
        const float d1 = v1 ? smem_f16_a2(blk1 + 80) : 0.0f;
        const float dm1 = v1 ? smem_f16_a2(blk1 + 82) : 0.0f;

#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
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
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d, a0, a1, b0);
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                const int hidx = b * 2 + h16;
                const float x0 = u.act.dx[slot][t0][b], x1 = u.act.dx[slot][t1][b];
                const float s0 = u.act.xs16[slot][t0][hidx], s1 = u.act.xs16[slot][t1][hidx];
                acc[nt][0] = fmaf(x0, fmaf(ds0, static_cast<float>(d[0]), -ms0 * s0), acc[nt][0]);
                acc[nt][1] = fmaf(x1, fmaf(ds0, static_cast<float>(d[1]), -ms0 * s1), acc[nt][1]);
                acc[nt][2] = fmaf(x0, fmaf(ds1, static_cast<float>(d[2]), -ms1 * s0), acc[nt][2]);
                acc[nt][3] = fmaf(x1, fmaf(ds1, static_cast<float>(d[3]), -ms1 * s1), acc[nt][3]);
            }
        }
        if (chunk + 1 < chunks) {
            commit_chunk_16r<CHUNK_BYTES>(sw, next_slot, w_row, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- Q3_K (11, 110 B / 256w, 16-elem signed scales -> m16n8k16) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q3k_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 110;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint32_t sw[2][16][28];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u;
    prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, 0, w_col, pf0, pf1);
    commit_chunk_16r<CHUNK_BYTES>(sw, 0, w_row, w_col, pf0, pf1);
    pdl::wait();
    pdl::trigger();
    stage_act_blk<BN>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, n = b >> 2, s = b & 3;
    const uint32_t hshift = static_cast<uint32_t>(4 * n + s);

    auto q3k_sc = [](const uint8_t* p, int t) -> float {
        const uint8_t sb_lo = p[96 + (t & 7)];
        const uint8_t sb_hi = p[104 + (t & 3)];
        const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
        const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
        return static_cast<float>((lo4 | (hi2 << 4)) - 32);
    };

    const int row_par = g & chunks & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN>(xq_tile, chunk + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }
        const int mis = ((row_par ^ chunk) & 1) << 1;
        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][g]) + mis;
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][g + 8]) + mis;
        const float d0_all = v0 ? smem_f16_a2(blk0 + 108) : 0.0f;
        const float d1_all = v1 ? smem_f16_a2(blk1 + 108) : 0.0f;

#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int t_sc = 8 * n + 2 * s + h16;
            const float dw0 = v0 ? (d0_all * q3k_sc(blk0, t_sc)) : 0.0f;
            const float dw1 = v1 ? (d1_all * q3k_sc(blk1, t_sc)) : 0.0f;
            const uint32_t hmw0 = v0 ? smem_u32_a2(blk0 + 16 * h16 + tig * 4) : 0u;
            const uint32_t qsw0 = v0 ? smem_u32_a2(blk0 + 32 + 32 * n + 16 * h16 + tig * 4) : 0u;
            const uint32_t hmw1 = v1 ? smem_u32_a2(blk1 + 16 * h16 + tig * 4) : 0u;
            const uint32_t qsw1 = v1 ? smem_u32_a2(blk1 + 32 + 32 * n + 16 * h16 + tig * 4) : 0u;
            const uint32_t a0 = ((qsw0 >> (2 * s)) & 0x03030303u) | (((~((hmw0 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);
            const uint32_t a1 = ((qsw1 >> (2 * s)) & 0x03030303u) | (((~((hmw1 >> hshift) & 0x01010101u)) & 0x01010101u) * 0xFCu);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d, a0, a1, b0);
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), acc[nt][3]);
            }
        }
        if (chunk + 1 < chunks) {
            commit_chunk_16r<CHUNK_BYTES>(sw, next_slot, w_row, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- Q6_K (14, 210 B / 256w, 16-elem signed int8 scales -> m16n8k16) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q6k_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 210;
    constexpr int LOAD_U32 = 53;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint32_t sw[2][16][54];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u, pf2 = 0u, pf3 = 0u;
    auto pf_w = [&](int chunk) {
        if (w_ok) {
            const uint8_t* p = row_ptr + static_cast<size_t>(chunk) * CHUNK_BYTES;
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(3));
            pf0 = pdl::ld_cs_u32(p32 + w_col);
            pf1 = pdl::ld_cs_u32(p32 + w_col + 16);
            pf2 = pdl::ld_cs_u32(p32 + w_col + 32);
            if (w_col + 48 < LOAD_U32) pf3 = pdl::ld_cs_u32(p32 + w_col + 48);
        }
    };
    auto cm_w = [&](int slot) {
        sw[slot][w_row][w_col] = pf0;
        sw[slot][w_row][w_col + 16] = pf1;
        sw[slot][w_row][w_col + 32] = pf2;
        if (w_col + 48 < LOAD_U32) sw[slot][w_row][w_col + 48] = pf3;
    };

    pf_w(0); cm_w(0);
    pdl::wait();
    pdl::trigger();
    stage_act_blk<BN>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, n = b >> 2, q_id = b & 3;
    const int ql_base = 64 * n + ((q_id & 1) ? 32 : 0);
    const bool ql_hi = (q_id >= 2);
    const int qh_base = 128 + 32 * n;
    const uint32_t qh_sh = static_cast<uint32_t>(2 * q_id);
    const int sc_base = 192 + 8 * n + 2 * q_id;
    const int row_par = g & chunks & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            pf_w(chunk + 1);
            stage_act_blk<BN>(xq_tile, chunk + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }
        const int mis = ((row_par ^ chunk) & 1) << 1;
        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][g]) + mis;
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][g + 8]) + mis;
        const float d0_all = v0 ? smem_f16_a2(blk0 + 208) : 0.0f;
        const float d1_all = v1 ? smem_f16_a2(blk1 + 208) : 0.0f;

#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const float dw0 = v0 ? (d0_all * static_cast<float>(static_cast<int8_t>(blk0[sc_base + h16]))) : 0.0f;
            const float dw1 = v1 ? (d1_all * static_cast<float>(static_cast<int8_t>(blk1[sc_base + h16]))) : 0.0f;
            const uint32_t ql0 = v0 ? smem_u32_a2(blk0 + ql_base + 16 * h16 + tig * 4) : 0u;
            const uint32_t qh0 = v0 ? smem_u32_a2(blk0 + qh_base + 16 * h16 + tig * 4) : 0u;
            const uint32_t ql1 = v1 ? smem_u32_a2(blk1 + ql_base + 16 * h16 + tig * 4) : 0u;
            const uint32_t qh1 = v1 ? smem_u32_a2(blk1 + qh_base + 16 * h16 + tig * 4) : 0u;
            const uint32_t u6_0 = (ql_hi ? ((ql0 >> 4) & 0x0F0F0F0Fu) : (ql0 & 0x0F0F0F0Fu)) | (((qh0 >> qh_sh) & 0x03030303u) << 4);
            const uint32_t u6_1 = (ql_hi ? ((ql1 >> 4) & 0x0F0F0F0Fu) : (ql1 & 0x0F0F0F0Fu)) | (((qh1 >> qh_sh) & 0x03030303u) << 4);
            const uint32_t a0 = v0 ? bias32_bytes(u6_0) : 0u;
            const uint32_t a1 = v1 ? bias32_bytes(u6_1) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d, a0, a1, b0);
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), acc[nt][3]);
            }
        }
        if (chunk + 1 < chunks) {
            cm_w(next_slot);
            __syncthreads();
        }
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- Q2_0 (42, 72 B = 4 x 18 B / 256w -> m16n8k32, branchless PRMT unpack) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q2_0_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 72;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint32_t sw[2][16][18];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u;
    prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, 0, w_col, pf0, pf1);
    commit_chunk_16r<CHUNK_BYTES>(sw, 0, w_row, w_col, pf0, pf1);
    pdl::wait();
    pdl::trigger();
    stage_act_blk<BN>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp;
    const int q2_off = (b >> 1) * 18;
    const int q2_byte_off = (b & 1) * 8;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN>(xq_tile, chunk + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }
        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][g]) + q2_off;
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][g + 8]) + q2_off;
        const float dw0 = v0 ? smem_f16_a2(blk0) : 0.0f;
        const float dw1 = v1 ? smem_f16_a2(blk1) : 0.0f;
        const uint32_t a0 = v0 ? unpack_q2_0_4(blk0[2 + q2_byte_off + tig]) : 0u;
        const uint32_t a2 = v0 ? unpack_q2_0_4(blk0[2 + q2_byte_off + 4 + tig]) : 0u;
        const uint32_t a1 = v1 ? unpack_q2_0_4(blk1[2 + q2_byte_off + tig]) : 0u;
        const uint32_t a3 = v1 ? unpack_q2_0_4(blk1[2 + q2_byte_off + 4 + tig]) : 0u;

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            acc[nt][0] = fmaf(dw0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), acc[nt][3]);
        }
        if (chunk + 1 < chunks) {
            commit_chunk_16r<CHUNK_BYTES>(sw, next_slot, w_row, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- NVFP4 (40, 144 B = 4 x 36 B / 256w, 16B-aligned cp.async.cg -> m16n8k16, branchless PRMT) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_nvfp4_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 144;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][16][144];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row = tid >> 4, w_seg = tid & 15;
    const bool w_ok = (w_seg < 9) && ((m0 + w_row) < n_out);
    const uint8_t* const w_base = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes + static_cast<size_t>(w_seg) * 16u;

    auto stage_w = [&](int chunk, int slot) {
        if (w_seg < 9) {
            tc16_cp_async_16(&sw[slot][w_row][w_seg * 16], w_base + static_cast<size_t>(chunk) * CHUNK_BYTES, w_ok);
        }
        tc16_cp_async_commit();
    };

    stage_w(0, 0);
    if (chunks > 1) stage_w(1, 1);
    pdl::wait();
    pdl::trigger();
    stage_act_blk<BN>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    if (chunks > 1) stage_act_blk<BN>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);

    float acc[NTILES][4] = {};
    const int b = warp;
    const int nv_off = (b >> 1) * 36;
    const int half_blk = b & 1;
    const int byte_off = (tig & 1) * 4;
    const bool hi_nib = (tig >= 2);

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();

        const int slot = chunk & 1;
        const uint8_t* blk0 = sw[slot][g] + nv_off;
        const uint8_t* blk1 = sw[slot][g + 8] + nv_off;

#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int s = half_blk * 2 + h16;
            const float dw0 = v0 ? nvfp4_ue4m3_half(blk0[s]) : 0.0f;
            const float dw1 = v1 ? nvfp4_ue4m3_half(blk1[s]) : 0.0f;
            const uint32_t raw0 = v0 ? smem_u32_a2(blk0 + 4 + s * 8 + byte_off) : 0u;
            const uint32_t raw1 = v1 ? smem_u32_a2(blk1 + 4 + s * 8 + byte_off) : 0u;
            const uint32_t a0 = v0 ? unpack_e2m1x2_4(raw0, hi_nib) : 0u;
            const uint32_t a1 = v1 ? unpack_e2m1x2_4(raw1, hi_nib) : 0u;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d, a0, a1, b0);
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), acc[nt][3]);
            }
        }
        __syncthreads();
        if (chunk + 2 < chunks) {
            stage_w(chunk + 2, slot);
            stage_act_blk<BN>(xq_tile, chunk + 2, slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- IQ4_XS (23, 136 B / 256w, 32-elem scales -> m16n8k32, branchless PRMT LUT) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq4xs_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 136;
    constexpr int FULL_U32 = 34;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint32_t sw[2][16][34];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u, pf2 = 0u;
    auto pf_w = [&](int chunk) {
        if (w_ok) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row_ptr + static_cast<size_t>(chunk) * CHUNK_BYTES);
            pf0 = pdl::ld_cs_u32(p32 + w_col);
            pf1 = pdl::ld_cs_u32(p32 + w_col + 16);
            if (w_col + 32 < FULL_U32) pf2 = pdl::ld_cs_u32(p32 + w_col + 32);
        }
    };
    auto cm_w = [&](int slot) {
        sw[slot][w_row][w_col] = pf0;
        sw[slot][w_row][w_col + 16] = pf1;
        if (w_col + 32 < FULL_U32) sw[slot][w_row][w_col + 32] = pf2;
    };

    pf_w(0); cm_w(0);
    pdl::wait();
    pdl::trigger();
    stage_act_blk<BN>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            pf_w(chunk + 1);
            stage_act_blk<BN>(xq_tile, chunk + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }
        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][g]);
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][g + 8]);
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
        const uint32_t a0 = v0 ? unpack_iq4nl_4(raw0, false) : 0u;
        const uint32_t a2 = v0 ? unpack_iq4nl_4(raw0, true) : 0u;
        const uint32_t a1 = v1 ? unpack_iq4nl_4(raw1, false) : 0u;
        const uint32_t a3 = v1 ? unpack_iq4nl_4(raw1, true) : 0u;

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            acc[nt][0] = fmaf(dw0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), acc[nt][3]);
        }
        if (chunk + 1 < chunks) {
            cm_w(next_slot);
            __syncthreads();
        }
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- Q8_0 (8, 272 B = 17 x 16 B / 256w -> cp.async.cg 16B + m16n8k32, zero unpack ALU!) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q8_0_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 272;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][16][272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    const int r_ld0 = tid / 17;
    const int s_ld0 = tid - r_ld0 * 17;
    const bool ok0 = (m0 + r_ld0) < n_out;
    const uint8_t* const wb0 = weights + static_cast<size_t>(ok0 ? (m0 + r_ld0) : 0) * rbytes + static_cast<size_t>(s_ld0) * 16u;
    const bool ok1 = (m0 + 15) < n_out;
    const uint8_t* const wb1 = (tid < 16)
        ? (weights + static_cast<size_t>(ok1 ? (m0 + 15) : 0) * rbytes + static_cast<size_t>(1 + tid) * 16u)
        : nullptr;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = static_cast<size_t>(chunk) * CHUNK_BYTES;
        tc16_cp_async_16(&sw[slot][r_ld0][s_ld0 * 16], wb0 + coff, ok0);
        if (tid < 16) {
            tc16_cp_async_16(&sw[slot][15][(1 + tid) * 16], wb1 + coff, ok1);
        }
        tc16_cp_async_commit();
    };

    stage_w(0, 0);
    if (chunks > 1) stage_w(1, 1);
    pdl::wait();
    pdl::trigger();
    stage_act_blk<BN>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
    if (chunks > 1) stage_act_blk<BN>(xq_tile, 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);

    float acc[NTILES][4] = {};
    const int b = warp;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) tc16_cp_async_wait<1>();
        else tc16_cp_async_wait<0>();
        __syncthreads();
        const int slot = chunk & 1;
        const uint8_t* blk0 = sw[slot][g] + b * 34;
        const uint8_t* blk1 = sw[slot][g + 8] + b * 34;
        const float dw0 = v0 ? smem_f16_a2(blk0) : 0.0f;
        const float dw1 = v1 ? smem_f16_a2(blk1) : 0.0f;
        const uint32_t a0 = v0 ? smem_u32_a2(blk0 + 2 + tig * 4) : 0u;
        const uint32_t a2 = v0 ? smem_u32_a2(blk0 + 18 + tig * 4) : 0u;
        const uint32_t a1 = v1 ? smem_u32_a2(blk1 + 2 + tig * 4) : 0u;
        const uint32_t a3 = v1 ? smem_u32_a2(blk1 + 18 + tig * 4) : 0u;

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            acc[nt][0] = fmaf(dw0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), acc[nt][3]);
        }
        __syncthreads();
        if (chunk + 2 < chunks) {
            stage_w(chunk + 2, slot);
            stage_act_blk<BN>(xq_tile, chunk + 2, slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
        }
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- IQ1_S (19, 50 B / 256w, 32-elem scales + +/-0.125 offset -> m16n8k32) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq1s_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 50;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint32_t sw[2][16][14];
    __shared__ alignas(16) uint32_t s_grid[2][2048];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
            float xs16[2][BN][16];
        } act;
        float red[8][BN][17];
    } u;

    for (int i = tid; i < 2048; i += 256) {
        const uint64_t gv = strata::nemochonk::iq::c_iq1s_grid[i];
        s_grid[0][i] = static_cast<uint32_t>(gv);
        s_grid[1][i] = static_cast<uint32_t>(gv >> 32);
    }

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u;
    prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, 0, w_col, pf0, pf1);
    commit_chunk_16r<CHUNK_BYTES>(sw, 0, w_row, w_col, pf0, pf1);
    pdl::wait();
    pdl::trigger();
    stage_act_blk<BN, true>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs16);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];
    const int row_par = g & chunks & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN, true>(xq_tile, chunk + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx, u.act.xs16);
        }
        const int mis = ((row_par ^ chunk) & 1) << 1;
        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][g]) + mis;
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][g + 8]) + mis;
        const uint16_t qhv0 = v0 ? smem_u16_a2(blk0 + 34 + b * 2) : 0u;
        const uint16_t qhv1 = v1 ? smem_u16_a2(blk1 + 34 + b * 2) : 0u;
        const float dl0 = v0 ? (smem_f16_a2(blk0) * static_cast<float>(2u * ((qhv0 >> 12) & 7u) + 1u)) : 0.0f;
        const float dl1 = v1 ? (smem_f16_a2(blk1) * static_cast<float>(2u * ((qhv1 >> 12) & 7u) + 1u)) : 0.0f;
        const float delta0 = (qhv0 & 0x8000u) ? -0.125f : 0.125f;
        const float delta1 = (qhv1 & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t i0l = v0 ? (static_cast<uint32_t>(blk0[2 + b * 4 + l_lo]) | ((static_cast<uint32_t>(qhv0 >> (3 * l_lo)) & 7u) << 8)) : 0u;
        const uint32_t i0h = v0 ? (static_cast<uint32_t>(blk0[2 + b * 4 + l_hi]) | ((static_cast<uint32_t>(qhv0 >> (3 * l_hi)) & 7u) << 8)) : 0u;
        const uint32_t i1l = v1 ? (static_cast<uint32_t>(blk1[2 + b * 4 + l_lo]) | ((static_cast<uint32_t>(qhv1 >> (3 * l_lo)) & 7u) << 8)) : 0u;
        const uint32_t i1h = v1 ? (static_cast<uint32_t>(blk1[2 + b * 4 + l_hi]) | ((static_cast<uint32_t>(qhv1 >> (3 * l_hi)) & 7u) << 8)) : 0u;
        const uint32_t a0 = v0 ? my_grid[i0l] : 0u;
        const uint32_t a2 = v0 ? my_grid[i0h] : 0u;
        const uint32_t a1 = v1 ? my_grid[i1l] : 0u;
        const uint32_t a3 = v1 ? my_grid[i1h] : 0u;

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            const float s0 = u.act.xs16[slot][t0][b * 2 + 0] + u.act.xs16[slot][t0][b * 2 + 1];
            const float s1 = u.act.xs16[slot][t1][b * 2 + 0] + u.act.xs16[slot][t1][b * 2 + 1];
            acc[nt][0] = fmaf(dl0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]) + delta0 * s0, acc[nt][0]);
            acc[nt][1] = fmaf(dl0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]) + delta0 * s1, acc[nt][1]);
            acc[nt][2] = fmaf(dl1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]) + delta1 * s0, acc[nt][2]);
            acc[nt][3] = fmaf(dl1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]) + delta1 * s1, acc[nt][3]);
        }
        if (chunk + 1 < chunks) {
            commit_chunk_16r<CHUNK_BYTES>(sw, next_slot, w_row, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// ---- IQ1_M (29, 56 B / 256w, 16-elem scales + +/-0.125 offset -> m16n8k16) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq1m_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* xq, float* y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.y) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 56;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const y_tile = y + static_cast<size_t>(t_base) * n_out;

    __shared__ alignas(16) uint32_t sw[2][16][14];
    __shared__ alignas(16) uint32_t s_grid[2][2048];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
            int16_t xs8[2][BN][32];
        } act;
        float red[8][BN][17];
    } u;

    for (int i = tid; i < 2048; i += 256) {
        const uint64_t gv = strata::nemochonk::iq::c_iq1s_grid[i];
        s_grid[0][i] = static_cast<uint32_t>(gv);
        s_grid[1][i] = static_cast<uint32_t>(gv >> 32);
    }

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u;
    prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, 0, w_col, pf0, pf1);
    commit_chunk_16r<CHUNK_BYTES>(sw, 0, w_row, w_col, pf0, pf1);
    pdl::wait();
    pdl::trigger();
    stage_act_blk<BN, false, true>(xq_tile, 0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, u.act.xs8);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, half_w = tig & 1;
    const uint32_t* const my_grid = s_grid[half_w];

    auto iq1m_d_and_sc = [](const uint8_t* p, int ib, int hf) -> float {
        const uint16_t sc0 = smem_u16_a2(p + 48);
        const uint16_t sc1 = smem_u16_a2(p + 50);
        const uint16_t sc2 = smem_u16_a2(p + 52);
        const uint16_t sc3 = smem_u16_a2(p + 54);
        const uint16_t scale_u16 = static_cast<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) |
                                                         ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = __half2float(__ushort_as_half(scale_u16));
        const uint16_t sc_pair = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
        const uint16_t sc_ib = static_cast<uint16_t>(sc_pair >> (6 * (ib & 1)));
        const int sc3b = hf ? ((sc_ib >> 3) & 7u) : (sc_ib & 7u);
        return d * static_cast<float>(2 * sc3b + 1);
    };

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN, false, true>(xq_tile, chunk + 1, next_slot, tid, nb32, T_cur, u.act.xq, u.act.dx, nullptr, u.act.xs8);
        }
        const uint8_t* blk0 = reinterpret_cast<const uint8_t*>(sw[slot][g]);
        const uint8_t* blk1 = reinterpret_cast<const uint8_t*>(sw[slot][g + 8]);

#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int l = h16 * 2 + l_lo;
            const float dl0 = v0 ? iq1m_d_and_sc(blk0, b, h16) : 0.0f;
            const float dl1 = v1 ? iq1m_d_and_sc(blk1, b, h16) : 0.0f;
            const uint8_t qhb0 = v0 ? blk0[32 + 2 * b + h16] : 0u;
            const uint8_t qhb1 = v1 ? blk1[32 + 2 * b + h16] : 0u;
            const uint8_t qsb0 = v0 ? blk0[4 * b + l] : 0u;
            const uint8_t qsb1 = v1 ? blk1[4 * b + l] : 0u;
            const uint32_t i0 = static_cast<uint32_t>(qsb0) | ((static_cast<uint32_t>(qhb0) << ((l & 1) ? 4 : 8)) & 0x700u);
            const uint32_t i1 = static_cast<uint32_t>(qsb1) | ((static_cast<uint32_t>(qhb1) << ((l & 1) ? 4 : 8)) & 0x700u);
            const uint32_t a0 = v0 ? my_grid[i0] : 0u;
            const uint32_t a1 = v1 ? my_grid[i1] : 0u;
            const float d0a = (qhb0 & 0x08u) ? -0.125f : 0.125f;
            const float d0b = (qhb0 & 0x80u) ? -0.125f : 0.125f;
            const float d1a = (qhb1 & 0x08u) ? -0.125f : 0.125f;
            const float d1b = (qhb1 & 0x80u) ? -0.125f : 0.125f;
            const int s8_idx = b * 4 + h16 * 2;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + h16 * 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k16(d, a0, a1, b0);
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                const float s0a = static_cast<float>(u.act.xs8[slot][t0][s8_idx]);
                const float s0b = static_cast<float>(u.act.xs8[slot][t0][s8_idx + 1]);
                const float s1a = static_cast<float>(u.act.xs8[slot][t1][s8_idx]);
                const float s1b = static_cast<float>(u.act.xs8[slot][t1][s8_idx + 1]);
                acc[nt][0] = fmaf(dl0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]) + d0a * s0a + d0b * s0b, acc[nt][0]);
                acc[nt][1] = fmaf(dl0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]) + d0a * s1a + d0b * s1b, acc[nt][1]);
                acc[nt][2] = fmaf(dl1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]) + d1a * s0a + d1b * s0b, acc[nt][2]);
                acc[nt][3] = fmaf(dl1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]) + d1a * s1a + d1b * s1b, acc[nt][3]);
            }
        }
        if (chunk + 1 < chunks) {
            commit_chunk_16r<CHUNK_BYTES>(sw, next_slot, w_row, w_col, pf0, pf1);
            __syncthreads();
        }
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y_tile, m0, n_out, T_cur, tid, warp, g, tig);
#else
    (void)weights; (void)xq; (void)y; (void)n_in; (void)n_out; (void)T;
#endif
}

// Deterministic Split-K Q8_0 (8) tc16 kernel for small-N projections (e.g. attn_k/attn_v N=256).
// Supports T up to 64 via blockIdx.z T-tiling.
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q8_0_splitk_s1(
    const uint8_t* __restrict__ weights, const Q81Block* xq,
    float* part, int n_in, int n_out, int T, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int BN = NTILES * 8;
    const int t_base = static_cast<int>(blockIdx.z) * BN;
    const int t_rem = T - t_base;
    if (t_rem <= 0) return;
    const int T_cur = (t_rem < BN) ? t_rem : BN;

    constexpr int CHUNK_BYTES = 272;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int sk = static_cast<int>(blockIdx.y);
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const int c_per = (chunks + num_splits - 1) / num_splits;
    const int c0 = sk * c_per;
    const int c1 = min(chunks, c0 + c_per);
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;
    const Q81Block* const xq_tile = xq + static_cast<size_t>(t_base) * nb32;
    float* const part_tile = part + (static_cast<size_t>(sk) * T + t_base) * n_out;

    __shared__ alignas(16) uint8_t sw[2][16][272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    if (c0 < c1) {
        const int r_ld0 = tid / 17;
        const int s_ld0 = tid - r_ld0 * 17;
        const bool ok0 = (m0 + r_ld0) < n_out;
        const uint8_t* const wb0 = weights + static_cast<size_t>(ok0 ? (m0 + r_ld0) : 0) * rbytes + static_cast<size_t>(s_ld0) * 16u;
        const bool ok1 = (m0 + 15) < n_out;
        const uint8_t* const wb1 = (tid < 16)
            ? (weights + static_cast<size_t>(ok1 ? (m0 + 15) : 0) * rbytes + static_cast<size_t>(1 + tid) * 16u)
            : nullptr;

        auto stage_w = [&](int chunk, int slot) {
            const size_t coff = static_cast<size_t>(chunk) * CHUNK_BYTES;
            tc16_cp_async_16(&sw[slot][r_ld0][s_ld0 * 16], wb0 + coff, ok0);
            if (tid < 16) {
                tc16_cp_async_16(&sw[slot][15][(1 + tid) * 16], wb1 + coff, ok1);
            }
            tc16_cp_async_commit();
        };

        stage_w(c0, 0);
        if (c0 + 1 < c1) stage_w(c0 + 1, 1);
        pdl::wait();
        pdl::trigger();
        stage_act_blk<BN>(xq_tile, c0, 0, tid, nb32, T_cur, u.act.xq, u.act.dx);
        if (c0 + 1 < c1) stage_act_blk<BN>(xq_tile, c0 + 1, 1, tid, nb32, T_cur, u.act.xq, u.act.dx);

        float acc[NTILES][4] = {};
        const int b = warp;

        for (int chunk = c0; chunk < c1; ++chunk) {
            if (chunk + 1 < c1) tc16_cp_async_wait<1>();
            else tc16_cp_async_wait<0>();
            __syncthreads();
            const int slot = (chunk - c0) & 1;
            const uint8_t* blk0 = sw[slot][g] + b * 34;
            const uint8_t* blk1 = sw[slot][g + 8] + b * 34;
            const float dw0 = v0 ? smem_f16_a2(blk0) : 0.0f;
            const float dw1 = v1 ? smem_f16_a2(blk1) : 0.0f;
            const uint32_t a0 = v0 ? smem_u32_a2(blk0 + 2 + tig * 4) : 0u;
            const uint32_t a2 = v0 ? smem_u32_a2(blk0 + 18 + tig * 4) : 0u;
            const uint32_t a1 = v1 ? smem_u32_a2(blk1 + 2 + tig * 4) : 0u;
            const uint32_t a3 = v1 ? smem_u32_a2(blk1 + 18 + tig * 4) : 0u;

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.act.xq[slot][tg][b * 32 + 16 + tig * 4]);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                const int t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
                acc[nt][0] = fmaf(dw0 * u.act.dx[slot][t0][b], static_cast<float>(d[0]), acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * u.act.dx[slot][t1][b], static_cast<float>(d[1]), acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * u.act.dx[slot][t0][b], static_cast<float>(d[2]), acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * u.act.dx[slot][t1][b], static_cast<float>(d[3]), acc[nt][3]);
            }
            __syncthreads();
            if (chunk + 2 < c1) {
                stage_w(chunk + 2, slot);
                stage_act_blk<BN>(xq_tile, chunk + 2, slot, tid, nb32, T_cur, u.act.xq, u.act.dx);
            }
        }
        reduce_and_store_16r<NTILES, BN>(acc, u.red, part_tile, m0, n_out, T_cur, tid, warp, g, tig);
    } else {
        pdl::wait();
        pdl::trigger();
        for (int idx = tid; idx < T_cur * 16; idx += 256) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            const int row = m0 + lr;
            if (row < n_out) {
                part_tile[static_cast<size_t>(tk) * n_out + row] = 0.0f;
            }
        }
    }
#else
    (void)weights; (void)xq; (void)part; (void)n_in; (void)n_out; (void)T; (void)num_splits;
#endif
}

template <int UNUSED = 0>
__global__ void k_tc16_q8_0_splitk_s2(
    const float* part, float* y,
    int n_out, int T, int num_splits) {
    pdl::wait();
    pdl::trigger();
    const int tk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (tk >= T || row >= n_out) return;
    float sum = 0.0f;
    const size_t stride = static_cast<size_t>(T) * n_out;
    const float* p = part + static_cast<size_t>(tk) * n_out + row;
    for (int sk = 0; sk < num_splits; ++sk) {
        sum += pdl::ld_act(p + static_cast<size_t>(sk) * stride);
    }
    y[static_cast<size_t>(tk) * n_out + row] = sum;
}

} // namespace ext

inline bool launch_tc16_q8_0_splitk(const void* weights, const void* x_q8_1, float* y,
                                    float* scratch, int K, int N, int T, cudaStream_t s) {
    if (!scratch || K <= 0 || N <= 0 || (K & 255) != 0 || T <= 0 || T > 64 || N > 1024 ||
        (reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
    const int chunks = K >> 8;
    const int n_tiles = (N + 15) / 16;
    int sk = (chunks >= 26) ? 13 : ((chunks >= 16) ? 8 : ((chunks >= 8) ? 4 : 1));
    if (n_tiles * sk > 256) sk = std::max(1, 256 / std::max(1, n_tiles));
    if (sk <= 1) return false;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (T <= 8) {
        pdl::launch(ext::k_tc16_q8_0_splitk_s1<1>, dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>(sk), 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
    } else if (T <= 16) {
        pdl::launch(ext::k_tc16_q8_0_splitk_s1<2>, dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>(sk), 1), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
    } else {
        const unsigned gz = static_cast<unsigned>((T + 31) / 32);
        pdl::launch(ext::k_tc16_q8_0_splitk_s1<4>, dim3(static_cast<unsigned>(n_tiles), static_cast<unsigned>(sk), gz), dim3(256), 0, s, w, x, scratch, K, N, T, sk);
    }
    const dim3 g2(static_cast<unsigned>(T), static_cast<unsigned>((N + 255) / 256));
    pdl::launch(ext::k_tc16_q8_0_splitk_s2<0>, g2, dim3(256), 0, s, scratch, y, N, T, sk);
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_tc16_ext(int qtype, const void* weights, const void* x_q8_1, float* y,
                            int K, int N, int T, cudaStream_t s) {
    if (K <= 0 || N <= 0 || (K & 255) != 0 || T <= 0 || T > 64 || (reinterpret_cast<uintptr_t>(weights) & 3u) != 0) return false;
    const bool even_chunks = (((static_cast<size_t>(N) * (K >> 8)) & 1u) == 0);
    const unsigned gx = static_cast<unsigned>((N + 15) / 16);
    const unsigned gy32 = static_cast<unsigned>((T + 31) / 32);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);

#define LAUNCH_EXT(fn) do { \
    if (T <= 8)       pdl::launch(fn<1>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
    else if (T <= 16) pdl::launch(fn<2>, dim3(gx, 1), dim3(256), 0, s, w, x, y, K, N, T); \
    else              pdl::launch(fn<4>, dim3(gx, gy32), dim3(256), 0, s, w, x, y, K, N, T); \
    return cudaGetLastError() == cudaSuccess; \
} while (0)

    switch (qtype) {
    case 8:  // Q8_0 (16B aligned cp.async)
        if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
        LAUNCH_EXT(ext::k_tc16_q8_0_2stage);
    case 10: // Q2_K
        LAUNCH_EXT(ext::k_tc16_q2k_2stage);
    case 11: // Q3_K
        if (!even_chunks) return false;
        LAUNCH_EXT(ext::k_tc16_q3k_2stage);
    case 14: // Q6_K
        if (!even_chunks) return false;
        LAUNCH_EXT(ext::k_tc16_q6k_2stage);
    case 16: // IQ2_XXS
        if (!even_chunks) return false;
        LAUNCH_EXT(ext::k_tc16_iq2xxs_2stage);
    case 17: // IQ2_XS
        if (!even_chunks) return false;
        LAUNCH_EXT(ext::k_tc16_iq2xs_2stage);
    case 19: // IQ1_S
        if (!even_chunks) return false;
        LAUNCH_EXT(ext::k_tc16_iq1s_2stage);
    case 23: // IQ4_XS
        LAUNCH_EXT(ext::k_tc16_iq4xs_2stage);
    case 29: // IQ1_M
        LAUNCH_EXT(ext::k_tc16_iq1m_2stage);
    case 40: // NVFP4 (16B aligned cp.async)
        if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
        LAUNCH_EXT(ext::k_tc16_nvfp4_2stage);
    case 42: // Q2_0
        LAUNCH_EXT(ext::k_tc16_q2_0_2stage);
    default:
        return false;
    }
#undef LAUNCH_EXT
}
