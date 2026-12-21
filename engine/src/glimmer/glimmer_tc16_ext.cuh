#pragma once
// engine/src/glimmer/glimmer_tc16_ext.cuh
// 2-stage double-buffered SMEM INT8 Tensor Core (mma.sync.m16n8k32 / m16n8k16)
// verify kernels (T <= 16) covering additional GGUF quant types missing from glimmer_tc16.cuh:
//   IQ2_XS (17), IQ2_XXS (16), Q2_K (10), Q3_K (11), Q2_0 (42), IQ4_XS (23),
//   Q8_0 (8), IQ1_S (19), IQ1_M (29).
//
// Included by glimmer_tc16.cuh inside namespace strata::glimmer::tc16.

namespace ext {

__device__ __forceinline__ uint16_t smem_u16_a2(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

// Branchless 1-instruction PRMT unpack of 4 Q2_0 2-bit codes -> signed int8 {-1, 0, +1, +2}.
__device__ __forceinline__ uint32_t unpack_q2_0_4(uint8_t byte_val) {
    const uint32_t sel = (static_cast<uint32_t>(byte_val) & 0x03u) |
                         ((static_cast<uint32_t>(byte_val >> 2) & 0x03u) << 4) |
                         ((static_cast<uint32_t>(byte_val >> 4) & 0x03u) << 8) |
                         ((static_cast<uint32_t>(byte_val >> 6) & 0x03u) << 12);
    return __byte_perm(0x020100FFu, 0x020100FFu, sel);
}

// Shared helper to load a chunk of 16 rows x CHUNK_BYTES (up to 128 B = 32 u32) via 256 threads.
// Uses strictly 4B-aligned 32-bit __ldg (zero LDG.U16). For CHUNK_BYTES % 4 == 2, loads 1 extra u32
// from floor-4B address and readers add ((row * chunks + chunk) & 1) << 1 byte offset.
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
        if (w_col < LOAD_U32) pf0 = __ldg(p32 + w_col);
        if (w_col + 16 < LOAD_U32) pf1 = __ldg(p32 + w_col + 16);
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
    const Q81Block* __restrict__ xq, int chunk, int slot, int tid, int nb32, int T,
    int8_t (&s_xq)[2][BN][272], float (&s_dx)[2][BN][8],
    float (*s_xs16)[BN][16] = nullptr, int16_t (*s_xs8)[BN][32] = nullptr) {
    if (tid < BN * 8) {
        const int tk = tid >> 3;
        const int b = tid & 7;
        if (tk < T) {
            const Q81Block& blk = xq[static_cast<size_t>(tk) * nb32 + chunk * 8 + b];
            const float dx = __low2float(blk.ds);
            s_dx[slot][tk][b] = dx;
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
            if constexpr (WITH_SUM8) {
                s_xs8[slot][tk][b * 4 + 0] = static_cast<int16_t>(
                    __dp4a(0x01010101, static_cast<int>(x1), __dp4a(0x01010101, static_cast<int>(x0), 0)));
                s_xs8[slot][tk][b * 4 + 1] = static_cast<int16_t>(
                    __dp4a(0x01010101, static_cast<int>(x3), __dp4a(0x01010101, static_cast<int>(x2), 0)));
                s_xs8[slot][tk][b * 4 + 2] = static_cast<int16_t>(
                    __dp4a(0x01010101, static_cast<int>(x5), __dp4a(0x01010101, static_cast<int>(x4), 0)));
                s_xs8[slot][tk][b * 4 + 3] = static_cast<int16_t>(
                    __dp4a(0x01010101, static_cast<int>(x7), __dp4a(0x01010101, static_cast<int>(x6), 0)));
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
    float* __restrict__ y, int m0, int n_out, int T,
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
    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum += red[k][tk][lr];
            y[static_cast<size_t>(tk) * n_out + row] = sum;
        }
    }
}

// ---- IQ2_XS (17, 74 B / 256w, 16-elem sub-scales -> m16n8k16) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq2xs_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 74;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][16][20];
    __shared__ alignas(16) uint64_t s_grid[512];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    for (int i = tid; i < 512; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq2xs_grid[i];

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u;
    prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, 0, w_col, pf0, pf1);
    commit_chunk_16r<CHUNK_BYTES>(sw, 0, w_row, w_col, pf0, pf1);
    stage_act_blk<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, half_w = tig & 1;
    const int row_par = g & chunks & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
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
            const uint64_t g0 = v0 ? s_grid[q0 & 511u] : 0ULL;
            const uint64_t g1 = v1 ? s_grid[q1 & 511u] : 0ULL;
            const uint8_t s0 = v0 ? ksigns_iq2xs(q0 >> 9) : 0u;
            const uint8_t s1 = v1 ? ksigns_iq2xs(q1 >> 9) : 0u;
            const uint32_t a0 = v0 ? apply_sign_nib4(static_cast<uint32_t>(half_w ? (g0 >> 32) : g0), half_w ? (s0 >> 4) : (s0 & 0xFu)) : 0u;
            const uint32_t a1 = v1 ? apply_sign_nib4(static_cast<uint32_t>(half_w ? (g1 >> 32) : g1), half_w ? (s1 >> 4) : (s1 & 0xFu)) : 0u;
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
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ---- IQ2_XXS (16, 66 B / 256w, 32-elem scales -> m16n8k32) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq2xxs_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 66;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][16][18];
    __shared__ alignas(16) uint64_t s_grid[256];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    for (int i = tid; i < 256; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq2xxs_grid[i];

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u;
    prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, 0, w_col, pf0, pf1);
    commit_chunk_16r<CHUNK_BYTES>(sw, 0, w_row, w_col, pf0, pf1);
    stage_act_blk<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const int row_par = g & chunks & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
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
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ---- Q2_K (10, 84 B / 256w, 16-elem scale+min -> m16n8k16) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q2k_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 84;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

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
    stage_act_blk<BN, true>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx, u.act.xs16);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, n = b >> 2, shift = (b & 3) * 2;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN, true>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx, u.act.xs16);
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
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ---- Q3_K (11, 110 B / 256w, 16-elem signed scales -> m16n8k16) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q3k_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 110;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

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
    stage_act_blk<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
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
            stage_act_blk<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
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
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ---- Q2_0 (42, 72 B = 4 x 18 B / 256w -> m16n8k32, branchless PRMT unpack) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q2_0_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 72;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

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
    stage_act_blk<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp;
    const int q2_off = (b >> 1) * 18;      // 64-weight block offset
    const int q2_byte_off = (b & 1) * 8;   // 32-weight half within 16 code bytes

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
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
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ---- IQ4_XS (23, 136 B / 256w, 32-elem scales -> m16n8k32) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq4xs_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 136;
    constexpr int FULL_U32 = 34;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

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
            pf0 = __ldg(p32 + w_col);
            pf1 = __ldg(p32 + w_col + 16);
            if (w_col + 32 < FULL_U32) pf2 = __ldg(p32 + w_col + 32);
        }
    };
    auto cm_w = [&](int slot) {
        sw[slot][w_row][w_col] = pf0;
        sw[slot][w_row][w_col + 16] = pf1;
        if (w_col + 32 < FULL_U32) sw[slot][w_row][w_col + 32] = pf2;
    };
    auto map_iq4nl_4 = [](uint32_t raw, bool hi) -> uint32_t {
        uint32_t out = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t nib = static_cast<uint8_t>((raw >> (8 * k + (hi ? 4 : 0))) & 0x0Fu);
            const uint8_t val = static_cast<uint8_t>(strata::nemochonk::iq::c_kvalues_iq4nl[nib]);
            out |= static_cast<uint32_t>(val) << (8 * k);
        }
        return out;
    };

    pf_w(0); cm_w(0);
    stage_act_blk<BN>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            pf_w(chunk + 1);
            stage_act_blk<BN>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx);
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
        const uint32_t a0 = v0 ? map_iq4nl_4(raw0, false) : 0u;
        const uint32_t a2 = v0 ? map_iq4nl_4(raw0, true) : 0u;
        const uint32_t a1 = v1 ? map_iq4nl_4(raw1, false) : 0u;
        const uint32_t a3 = v1 ? map_iq4nl_4(raw1, true) : 0u;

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
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ---- Q8_0 (8, 272 B = 17 x 16 B / 256w -> cp.async.cg 16B + m16n8k32, zero unpack ALU!) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q8_0_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 272; // 17 * 16B
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint8_t sw[2][16][272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
        } act;
        float red[8][BN][17];
    } u;

    // 16 rows x 17 16B segments = 272 ops: threads 0..255 cover 0..255, threads 0..15 cover 256..271 (row 15, segs 1..16).
    const int r_ld0 = tid / 17;
    const int s_ld0 = tid - r_ld0 * 17;
    const bool ok0 = (m0 + r_ld0) < n_out;
    const uint8_t* const wb0 = weights + static_cast<size_t>(ok0 ? (m0 + r_ld0) : 0) * rbytes + static_cast<size_t>(s_ld0) * 16u;
    const int z0 = ok0 ? 16 : 0;
    const bool ok1 = (m0 + 15) < n_out;
    const uint8_t* const wb1 = (tid < 16)
        ? (weights + static_cast<size_t>(ok1 ? (m0 + 15) : 0) * rbytes + static_cast<size_t>(1 + tid) * 16u)
        : nullptr;
    const int z1 = ok1 ? 16 : 0;

    auto stage = [&](int chunk, int slot) {
        const size_t coff = static_cast<size_t>(chunk) * CHUNK_BYTES;
        {
            const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][r_ld0][s_ld0 * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(smem), "l"(wb0 + coff), "r"(z0) : "memory");
        }
        if (tid < 16) {
            const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][15][(1 + tid) * 16]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(smem), "l"(wb1 + coff), "r"(z1) : "memory");
        }
        stage_act_blk<BN>(xq, chunk, slot, tid, nb32, T, u.act.xq, u.act.dx);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    stage(0, 0);
    if (chunks > 1) stage(1, 1);

    float acc[NTILES][4] = {};
    const int b = warp;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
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
        if (chunk + 2 < chunks) stage(chunk + 2, slot);
    }
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ---- IQ1_S (19, 50 B / 256w, 32-elem scales + +/-0.125 offset -> m16n8k32) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq1s_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 50;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][16][14];
    __shared__ alignas(16) uint64_t s_grid[2048];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
            float xs16[2][BN][16];
        } act;
        float red[8][BN][17];
    } u;

    for (int i = tid; i < 2048; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq1s_grid[i];

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u;
    prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, 0, w_col, pf0, pf1);
    commit_chunk_16r<CHUNK_BYTES>(sw, 0, w_row, w_col, pf0, pf1);
    stage_act_blk<BN, true>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx, u.act.xs16);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, l_hi = 2 + l_lo, half_w = tig & 1;
    const int row_par = g & chunks & 1;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk & 1, next_slot = slot ^ 1;
        if (chunk + 1 < chunks) {
            prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, chunk + 1, w_col, pf0, pf1);
            stage_act_blk<BN, true>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx, u.act.xs16);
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
        const uint64_t g0l = v0 ? s_grid[i0l] : 0ULL, g0h = v0 ? s_grid[i0h] : 0ULL;
        const uint64_t g1l = v1 ? s_grid[i1l] : 0ULL, g1h = v1 ? s_grid[i1h] : 0ULL;
        const uint32_t a0 = static_cast<uint32_t>(half_w ? (g0l >> 32) : g0l);
        const uint32_t a2 = static_cast<uint32_t>(half_w ? (g0h >> 32) : g0h);
        const uint32_t a1 = static_cast<uint32_t>(half_w ? (g1l >> 32) : g1l);
        const uint32_t a3 = static_cast<uint32_t>(half_w ? (g1h >> 32) : g1h);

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
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// ---- IQ1_M (29, 56 B / 256w, 16-elem scales + +/-0.125 offset -> m16n8k16) ----
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_iq1m_2stage(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
    int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
    constexpr int CHUNK_BYTES = 56;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int m0 = static_cast<int>(blockIdx.x) * 16;
    const int r0 = m0 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const int chunks = n_in >> 8, nb32 = n_in >> 5;
    const size_t rbytes = static_cast<size_t>(chunks) * CHUNK_BYTES;

    __shared__ alignas(16) uint32_t sw[2][16][14];
    __shared__ alignas(16) uint64_t s_grid[2048];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[2][BN][272];
            float dx[2][BN][8];
            int16_t xs8[2][BN][32];
        } act;
        float red[8][BN][17];
    } u;

    for (int i = tid; i < 2048; i += 256) s_grid[i] = strata::nemochonk::iq::c_iq1s_grid[i];

    const int w_row = tid >> 4, w_col = tid & 15;
    const bool w_ok = (m0 + w_row) < n_out;
    const uint8_t* const row_ptr = weights + static_cast<size_t>(w_ok ? (m0 + w_row) : 0) * rbytes;
    uint32_t pf0 = 0u, pf1 = 0u;
    prefetch_chunk_16r<CHUNK_BYTES>(row_ptr, w_ok, 0, w_col, pf0, pf1);
    commit_chunk_16r<CHUNK_BYTES>(sw, 0, w_row, w_col, pf0, pf1);
    stage_act_blk<BN, false, true>(xq, 0, 0, tid, nb32, T, u.act.xq, u.act.dx, nullptr, u.act.xs8);
    __syncthreads();

    float acc[NTILES][4] = {};
    const int b = warp, l_lo = tig >> 1, half_w = tig & 1;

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
            stage_act_blk<BN, false, true>(xq, chunk + 1, next_slot, tid, nb32, T, u.act.xq, u.act.dx, nullptr, u.act.xs8);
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
            const uint64_t g0 = v0 ? s_grid[i0] : 0ULL;
            const uint64_t g1 = v1 ? s_grid[i1] : 0ULL;
            const uint32_t a0 = static_cast<uint32_t>(half_w ? (g0 >> 32) : g0);
            const uint32_t a1 = static_cast<uint32_t>(half_w ? (g1 >> 32) : g1);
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
    reduce_and_store_16r<NTILES, BN>(acc, u.red, y, m0, n_out, T, tid, warp, g, tig);
#endif
}

// Deterministic Split-K Q8_0 (8) tc16 verify kernel for small-N projections (e.g. attn_k/attn_v N=256).
// Eliminates 91% SM underutilization on RTX 5090 (16 CTAs -> up to 208 CTAs at SK=13).
template <int NTILES>
__global__ void __launch_bounds__(256) k_tc16_q8_0_splitk_s1(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ part, int n_in, int n_out, int T, int num_splits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int BN = NTILES * 8;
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
        const int z0 = ok0 ? 16 : 0;
        const bool ok1 = (m0 + 15) < n_out;
        const uint8_t* const wb1 = (tid < 16)
            ? (weights + static_cast<size_t>(ok1 ? (m0 + 15) : 0) * rbytes + static_cast<size_t>(1 + tid) * 16u)
            : nullptr;
        const int z1 = ok1 ? 16 : 0;

        auto stage = [&](int chunk, int slot) {
            const size_t coff = static_cast<size_t>(chunk) * CHUNK_BYTES;
            {
                const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][r_ld0][s_ld0 * 16]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(wb0 + coff), "r"(z0) : "memory");
            }
            if (tid < 16) {
                const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(&sw[slot][15][(1 + tid) * 16]));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(smem), "l"(wb1 + coff), "r"(z1) : "memory");
            }
            stage_act_blk<BN>(xq, chunk, slot, tid, nb32, T, u.act.xq, u.act.dx);
            asm volatile("cp.async.commit_group;" ::: "memory");
        };

        stage(c0, 0);
        if (c0 + 1 < c1) stage(c0 + 1, 1);

        float acc[NTILES][4] = {};
        const int b = warp;

        for (int chunk = c0; chunk < c1; ++chunk) {
            if (chunk + 1 < c1) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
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
            if (chunk + 2 < c1) stage(chunk + 2, slot);
        }
        reduce_and_store_16r<NTILES, BN>(acc, u.red, part + static_cast<size_t>(sk) * T * n_out,
                                         m0, n_out, T, tid, warp, g, tig);
    } else {
        for (int idx = tid; idx < T * 16; idx += 256) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            const int row = m0 + lr;
            if (row < n_out) {
                part[(static_cast<size_t>(sk) * T + tk) * n_out + row] = 0.0f;
            }
        }
    }
#endif
}

template <int UNUSED = 0>
__global__ void k_tc16_q8_0_splitk_s2(
    const float* __restrict__ part, float* __restrict__ y,
    int n_out, int T, int num_splits) {
    const int tk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (tk >= T || row >= n_out) return;
    float sum = 0.0f;
    const size_t stride = static_cast<size_t>(T) * n_out;
    const float* p = part + static_cast<size_t>(tk) * n_out + row;
    for (int sk = 0; sk < num_splits; ++sk) {
        sum += p[static_cast<size_t>(sk) * stride];
    }
    y[static_cast<size_t>(tk) * n_out + row] = sum;
}

} // namespace ext

inline bool launch_tc16_q8_0_splitk(const void* weights, const void* x_q8_1, float* y,
                                    float* scratch, int K, int N, int T, cudaStream_t s) {
    if (!scratch || (K & 255) != 0 || T <= 0 || T > 16 || N > 1024 ||
        (reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
    const int chunks = K >> 8;
    const int n_tiles = (N + 15) / 16;
    // Target ~192-224 CTAs across RTX 5090 (170 SMs). For N=256, K=6656: 16 * 13 = 208 CTAs, 2 chunks/CTA.
    int sk = (chunks >= 26) ? 13 : ((chunks >= 16) ? 8 : ((chunks >= 8) ? 4 : 1));
    if (n_tiles * sk > 256) sk = std::max(1, 256 / std::max(1, n_tiles));
    if (sk <= 1) return false;
    const dim3 g1(static_cast<unsigned>(n_tiles), static_cast<unsigned>(sk));
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (T <= 8) ext::k_tc16_q8_0_splitk_s1<1><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
    else        ext::k_tc16_q8_0_splitk_s1<2><<<g1, 256, 0, s>>>(w, x, scratch, K, N, T, sk);
    const dim3 g2(static_cast<unsigned>(T), static_cast<unsigned>((N + 255) / 256));
    ext::k_tc16_q8_0_splitk_s2<0><<<g2, 256, 0, s>>>(scratch, y, N, T, sk);
    return cudaGetLastError() == cudaSuccess;
}

inline bool launch_tc16_ext(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                            int K, int N, int T, cudaStream_t s) {
    if ((K & 255) != 0 || T <= 0 || T > 16 || (reinterpret_cast<uintptr_t>(weights) & 3u) != 0) return false;
    const bool even_chunks = (((static_cast<size_t>(N) * (K >> 8)) & 1u) == 0);
    const unsigned grid = static_cast<unsigned>((N + 15) / 16);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const bool t8 = (T <= 8);
    switch (ggml_type) {
    case 8:  // Q8_0 (16B aligned cp.async)
        if ((reinterpret_cast<uintptr_t>(weights) & 15u) != 0) return false;
        if (t8) ext::k_tc16_q8_0_2stage<1><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        else    ext::k_tc16_q8_0_2stage<2><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        return cudaGetLastError() == cudaSuccess;
    case 10: // Q2_K
        if (t8) ext::k_tc16_q2k_2stage<1><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        else    ext::k_tc16_q2k_2stage<2><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        return cudaGetLastError() == cudaSuccess;
    case 11: // Q3_K
        if (!even_chunks) return false;
        if (t8) ext::k_tc16_q3k_2stage<1><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        else    ext::k_tc16_q3k_2stage<2><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        return cudaGetLastError() == cudaSuccess;
    case 16: // IQ2_XXS
        if (!even_chunks) return false;
        if (t8) ext::k_tc16_iq2xxs_2stage<1><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        else    ext::k_tc16_iq2xxs_2stage<2><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        return cudaGetLastError() == cudaSuccess;
    case 17: // IQ2_XS
        if (!even_chunks) return false;
        if (t8) ext::k_tc16_iq2xs_2stage<1><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        else    ext::k_tc16_iq2xs_2stage<2><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        return cudaGetLastError() == cudaSuccess;
    case 19: // IQ1_S
        if (!even_chunks) return false;
        if (t8) ext::k_tc16_iq1s_2stage<1><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        else    ext::k_tc16_iq1s_2stage<2><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        return cudaGetLastError() == cudaSuccess;
    case 23: // IQ4_XS
        if (t8) ext::k_tc16_iq4xs_2stage<1><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        else    ext::k_tc16_iq4xs_2stage<2><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        return cudaGetLastError() == cudaSuccess;
    case 29: // IQ1_M
        if (t8) ext::k_tc16_iq1m_2stage<1><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        else    ext::k_tc16_iq1m_2stage<2><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        return cudaGetLastError() == cudaSuccess;
    case 42: // Q2_0
        if (t8) ext::k_tc16_q2_0_2stage<1><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        else    ext::k_tc16_q2_0_2stage<2><<<grid, 256, 0, s>>>(w, x, y, K, N, T);
        return cudaGetLastError() == cudaSuccess;
    default:
        return false;
    }
}
