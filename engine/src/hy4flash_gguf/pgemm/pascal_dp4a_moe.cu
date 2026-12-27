// Cleanroom Pascal sm_61 (GTX 1080 Ti / Tesla P40 / GP102-GP106, plus non-TC GTX 16xx)
// Warp-Broadcast Dp4aTile MoE & Dense GEMM + BF16->FP32 cublasSgemm Helper for Hy4.1-Flash.
//
// See strata/hy4flash_gguf/pascal_dp4a_moe.hpp for the API contract and supported formats.
#include "strata/hy4flash_gguf/pascal_dp4a_moe.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

#include "../own/act_format.hpp"
#include "../own/iq_smem_codebooks.cuh"
#include "strata/hy4flash_gguf/own_decode.hpp"

namespace strata::hy4_flash::pgemm {

namespace {

namespace iqtab_p61 {
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
}  // namespace iqtab_p61

constexpr int kTypeQ8_0    = own::kTypeQ8_0;
constexpr int kTypeQ2_K    = own::kTypeQ2_K;
constexpr int kTypeQ3_K    = own::kTypeQ3_K;
constexpr int kTypeQ4_K    = own::kTypeQ4_K;
constexpr int kTypeQ6_K    = own::kTypeQ6_K;
constexpr int kTypeIQ2_XXS = own::kTypeIQ2_XXS;
constexpr int kTypeIQ2_S   = own::kTypeIQ2_S;

constexpr int kMaxDevices = 32;

std::atomic<std::uint64_t> g_moe_launches{0};
std::atomic<std::uint64_t> g_dense_q8_launches{0};
std::atomic<std::uint64_t> g_bf16_sgemm_launches{0};
std::atomic<std::uint64_t> g_ctas_launched{0};

// ---------------------------------------------------------------------------------------------------------------
// Device primitives (sm_61 hardware __dp4a + exact 0x4B400000 zero-I2F + 2-byte-safe __ldg loads)

__device__ __forceinline__ int p61_dp4a(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    // Compile-only fallback when building a fatbin that includes sm_60; runtime never dispatches on sm_60.
    int r = c;
    r += ((a << 24) >> 24) * ((b << 24) >> 24);
    r += ((a << 16) >> 24) * ((b << 16) >> 24);
    r += ((a << 8) >> 24) * ((b << 8) >> 24);
    r += (a >> 24) * (b >> 24);
    return r;
#endif
}

__device__ __forceinline__ float p61_i2f(int v) {
    return __uint_as_float(0x4B400000u + static_cast<std::uint32_t>(v)) - 12582912.0f;
}

__device__ __forceinline__ std::uint32_t p61_ld16_g(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(__ldg(reinterpret_cast<const std::uint16_t*>(p)));
}

__device__ __forceinline__ std::uint32_t p61_ld32_g(const std::uint8_t* p) {
    return p61_ld16_g(p) | (p61_ld16_g(p + 2) << 16);
}

__device__ __forceinline__ std::uint32_t p61_ld16_s(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(p));
}

__device__ __forceinline__ std::uint32_t p61_ld32_s(const std::uint8_t* p) {
    return p61_ld16_s(p) | (p61_ld16_s(p + 2) << 16);
}

__device__ __forceinline__ float p61_h2f(std::uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xFFFFu)));
}

// ---------------------------------------------------------------------------------------------------------------
// Format traits

constexpr __host__ __device__ int p61_block_bytes(int type) {
    switch (type) {
        case kTypeQ8_0:    return 34;
        case kTypeQ2_K:    return 84;
        case kTypeQ3_K:    return 110;
        case kTypeQ4_K:    return 144;
        case kTypeQ6_K:    return 210;
        case kTypeIQ2_XXS: return 66;
        case kTypeIQ2_S:   return 82;
        default:           return 0;
    }
}

constexpr __host__ __device__ int p61_block_elems(int type) {
    return (type == kTypeQ8_0) ? 32 : 256;
}

constexpr __host__ __device__ int p61_wsw(int type) {
    return (p61_block_bytes(type) + 3) / 4;
}

constexpr __host__ __device__ int p61_grid_words(int type) {
    switch (type) {
        case kTypeIQ2_XXS: return 512;   // 256 lo + 256 hi (2,048 B)
        case kTypeIQ2_S:   return 2048;  // 1024 lo + 1024 hi (8,192 B)
        default:           return 1;
    }
}

constexpr __host__ __device__ bool p61_is_k16(int type) {
    return type == kTypeIQ2_S || type == kTypeQ3_K || type == kTypeQ6_K;
}

constexpr __host__ __device__ bool p61_is_k16_comb(int type) {
    return type == kTypeIQ2_S || type == kTypeQ3_K;
}

template <int TYPE>
__device__ __forceinline__ void p61_stage_sgrid(std::uint32_t* __restrict__ s_grid, int tid, int nt) {
    if constexpr (TYPE == kTypeIQ2_XXS) {
        own::stage_iq2_split16<256>(s_grid, iqtab_p61::iq2xxs_grid, tid, nt);
        __syncthreads();
    } else if constexpr (TYPE == kTypeIQ2_S) {
        own::stage_iq2_split16<1024>(s_grid, iqtab_p61::iq2s_grid, tid, nt);
        __syncthreads();
    } else {
        (void) s_grid;
        (void) tid;
        (void) nt;
    }
}

__device__ __forceinline__ void p61_q3k_scales(const std::uint8_t* sc, int ib, int& s0, int& s1) {
    const int is0 = 2 * ib;
    const std::uint32_t lo16 = p61_ld16_s(sc + (is0 & 7));
    const std::uint32_t lo0 = (is0 < 8) ? (lo16 & 15u) : ((lo16 >> 4) & 15u);
    const std::uint32_t lo1 = (is0 < 8) ? ((lo16 >> 8) & 15u) : ((lo16 >> 12) & 15u);
    const std::uint32_t hi16 = p61_ld16_s(sc + 8 + (is0 & 3));
    const int sh = 2 * (is0 >> 2);
    const std::uint32_t hi0 = (hi16 >> sh) & 3u;
    const std::uint32_t hi1 = ((hi16 >> 8) >> sh) & 3u;
    s0 = static_cast<int>(lo0 | (hi0 << 4)) - 32;
    s1 = static_cast<int>(lo1 | (hi1 << 4)) - 32;
}

// Cooperative coalesced load of BM weight rows x 1 superblock (256 elems) into 4-byte-aligned SMEM `s_w_raw`.
template <int TYPE, int BM, int NT>
__device__ __forceinline__ void p61_load_w_raw(const std::uint8_t* __restrict__ wbase_j0_sb,
                                               int rows_avail,
                                               std::uint32_t row_bytes_u32,
                                               std::uint32_t* __restrict__ s_w_raw, int tid) {
    constexpr int SB = p61_block_bytes(TYPE);
    constexpr int WSW = p61_wsw(TYPE);
    constexpr bool kAligned4 = (SB & 3) == 0;
#pragma unroll
    for (int u = tid; u < BM * WSW; u += NT) {
        const int row = u / WSW;
        const int w = u - row * WSW;
        std::uint32_t val = 0u;
        if (row < rows_avail) {
            const std::uint8_t* ptr = wbase_j0_sb + static_cast<std::size_t>(static_cast<std::uint32_t>(row) * row_bytes_u32) + 4 * w;
            if constexpr (kAligned4) {
                val = __ldg(reinterpret_cast<const std::uint32_t*>(ptr));
            } else if (4 * w + 4 <= SB) {
                val = p61_ld32_g(ptr);
            } else {
                val = p61_ld16_g(ptr);
            }
        }
        s_w_raw[u] = val;
    }
}

// Decode 1 sub-block (32 elems) from 4-byte-aligned SMEM `wr` + split-16 SMEM `s_grid` into 8 packed int8x4 words.
template <int TYPE>
__device__ __forceinline__ void p61_decode_smem_sb(const std::uint32_t* __restrict__ wr,
                                                   int kb,
                                                   const std::uint32_t* __restrict__ s_grid,
                                                   int (&q)[8],
                                                   float& f0, float& f1, float& f2) {
    const std::uint8_t* blk = reinterpret_cast<const std::uint8_t*>(wr);
    f1 = 0.0f;
    f2 = 0.0f;
    if constexpr (TYPE == kTypeIQ2_XXS) {
        const std::uint32_t a0 = p61_ld32_s(blk + 2 + 8 * kb);
        const std::uint32_t a1 = p61_ld32_s(blk + 6 + 8 * kb);
        own::iq2xxs_smem_decode8(s_grid, a0 & 255u, a1 & 127u, q[0], q[1]);
        own::iq2xxs_smem_decode8(s_grid, (a0 >> 8) & 255u, (a1 >> 7) & 127u, q[2], q[3]);
        own::iq2xxs_smem_decode8(s_grid, (a0 >> 16) & 255u, (a1 >> 14) & 127u, q[4], q[5]);
        own::iq2xxs_smem_decode8(s_grid, a0 >> 24, (a1 >> 21) & 127u, q[6], q[7]);
        const float d = __fmul_rn(p61_h2f(wr[0]), 0.125f);
        f0 = __fmul_rn(d, static_cast<float>(2 * static_cast<int>(a1 >> 28) + 1));
    } else if constexpr (TYPE == kTypeIQ2_S) {
        const std::uint32_t qs4 = p61_ld32_s(blk + 2 + 4 * kb);
        const std::uint32_t sn4 = p61_ld32_s(blk + 34 + 4 * kb);
        const std::uint32_t qhb = blk[66 + kb];
        const std::uint32_t scb = blk[74 + kb];
        own::iq2s_smem_decode8(s_grid, (qs4 & 255u) | ((qhb << 8) & 0x300u), sn4 & 255u, q[0], q[1]);
        own::iq2s_smem_decode8(s_grid, ((qs4 >> 8) & 255u) | ((qhb << 6) & 0x300u), (sn4 >> 8) & 255u, q[2], q[3]);
        own::iq2s_smem_decode8(s_grid, ((qs4 >> 16) & 255u) | ((qhb << 4) & 0x300u), (sn4 >> 16) & 255u, q[4], q[5]);
        own::iq2s_smem_decode8(s_grid, (qs4 >> 24) | ((qhb << 2) & 0x300u), sn4 >> 24, q[6], q[7]);
        const float d = p61_h2f(wr[0]);
        f0 = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(scb & 15u)), 0.25f);
        f1 = __fmul_rn(__fmul_rn(d, 0.5f + static_cast<float>(scb >> 4)), 0.25f);
    } else if constexpr (TYPE == kTypeQ2_K) {
        const std::uint32_t sb16 = p61_ld16_s(blk + 2 * kb);
        const std::uint32_t sc0 = sb16 & 15u;
        const std::uint32_t m0 = (sb16 >> 4) & 15u;
        const std::uint32_t sc1 = (sb16 >> 8) & 15u;
        const std::uint32_t m1 = sb16 >> 12;
        const int n128 = kb >> 2;
        const int sh = 2 * (kb & 3);
        const std::uint32_t* qp = wr + 4 + 8 * n128;
#pragma unroll
        for (int k = 0; k < 4; ++k) q[k] = static_cast<int>(((qp[k] >> sh) & 0x03030303u) * sc0);
#pragma unroll
        for (int k = 4; k < 8; ++k) q[k] = static_cast<int>(((qp[k] >> sh) & 0x03030303u) * sc1);
        const std::uint32_t dm = wr[20];  // offset 80 is 4-byte aligned
        f0 = p61_h2f(dm);
        const float dmin = p61_h2f(dm >> 16);
        f1 = __fmul_rn(dmin, static_cast<float>(m0));
        f2 = __fmul_rn(dmin, static_cast<float>(m1));
    } else if constexpr (TYPE == kTypeQ3_K) {
        const int n128 = kb >> 2;
        const int sh = 2 * (kb & 3);
        const std::uint32_t* hmp = wr;
        const std::uint32_t* qp = wr + 8 + 8 * n128;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t ql = (qp[k] >> sh) & 0x03030303u;
            const std::uint32_t neg = ((~hmp[k]) >> kb) & 0x01010101u;
            q[k] = static_cast<int>(ql | (neg * 0xFCu));
        }
        int sc0, sc1;
        p61_q3k_scales(blk + 96, kb, sc0, sc1);
        const float d = p61_h2f(p61_ld16_s(blk + 108));
        f0 = __fmul_rn(d, static_cast<float>(sc0));
        f1 = __fmul_rn(d, static_cast<float>(sc1));
    } else if constexpr (TYPE == kTypeQ4_K) {
        const std::uint32_t dm = wr[0];
        const std::uint32_t* qp = wr + 4 + 8 * (kb >> 1);
        const int sh = 4 * (kb & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = static_cast<int>((qp[k] >> sh) & 0x0F0F0F0Fu);
        const std::uint8_t* sc_b = blk + 4;
        int sc, m;
        if (kb < 4) {
            sc = sc_b[kb] & 63;
            m = sc_b[kb + 4] & 63;
        } else {
            sc = (sc_b[kb + 4] & 15) | ((sc_b[kb - 4] >> 6) << 4);
            m = (sc_b[kb + 4] >> 4) | ((sc_b[kb] >> 6) << 4);
        }
        f0 = __fmul_rn(p61_h2f(dm), static_cast<float>(sc));
        f1 = __fmul_rn(p61_h2f(dm >> 16), static_cast<float>(m));
    } else if constexpr (TYPE == kTypeQ6_K) {
        const int n = kb >> 2;
        const int p = kb & 3;
        const std::uint32_t* qlp = wr + 16 * n + 8 * (p & 1);
        const std::uint32_t* qhp = wr + 32 + 8 * n;
        const int sl = 4 * (p >> 1);
        const int sh = 2 * p;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const std::uint32_t v = ((qlp[k] >> sl) & 0x0F0F0F0Fu) | (((qhp[k] >> sh) & 0x03030303u) << 4);
            q[k] = static_cast<int>(((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        const float d = p61_h2f(p61_ld16_s(blk + 208));
        f0 = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(blk[192 + 2 * kb])));
        f1 = __fmul_rn(d, static_cast<float>(static_cast<std::int8_t>(blk[192 + 2 * kb + 1])));
    }
}

struct DevParams {
    const std::uint8_t* w;
    const void* const* w_ptrs;
    std::size_t w_ptr_byte_offset;
    std::int64_t w_rows;
    std::int64_t row_bytes;
    std::size_t expert_bytes;
    int kb_total;
    const std::uint8_t* xq;
    std::int64_t act_row_bytes;
    const std::int32_t* xq_row_map;
    const std::int32_t* bounds;
    const std::int32_t* ids;
    const PascalTileDesc* tiles;
    int n_tiles;
    std::int64_t max_rows;
    float* dst;
    std::int64_t ld_dst;
};

__device__ __forceinline__ bool p61_resolve_tile(const DevParams& p, int bn,
                                                 int& z, int& row0, int& tok0, int& cnt,
                                                 const std::uint8_t*& wbase) {
    if (p.tiles != nullptr) {
        const int ti = static_cast<int>(blockIdx.y);
        if (ti >= p.n_tiles) return false;
        const PascalTileDesc td = p.tiles[ti];
        z = td.z;
        tok0 = td.tok0;
    } else {
        z = static_cast<int>(blockIdx.z);
        tok0 = static_cast<int>(blockIdx.y) * bn;
    }
    row0 = (p.bounds != nullptr) ? p.bounds[z] : 0;
    const int rows = (p.bounds != nullptr) ? (p.bounds[z + 1] - row0) : static_cast<int>(p.max_rows);
    if (tok0 >= rows) return false;
    cnt = min(bn, rows - tok0);
    if (p.w_ptrs != nullptr) {
        const void* ptr = p.w_ptrs[z];
        if (ptr == nullptr) return false;
        wbase = static_cast<const std::uint8_t*>(ptr) + p.w_ptr_byte_offset;
    } else {
        wbase = p.w + static_cast<std::size_t>(z) * p.expert_bytes;
    }
    return true;
}

__device__ __forceinline__ const std::uint8_t* p61_act_block_ptr(const DevParams& p, int row0, int tok, int kb) {
    const int r = row0 + tok;
    const int src = (p.xq_row_map != nullptr) ? p.xq_row_map[r] : r;
    return p.xq + static_cast<std::int64_t>(src) * p.act_row_bytes + static_cast<std::int64_t>(kb) * 40;
}

// ===============================================================================================================
// Kernel 1: Small-T Warp-Broadcast Dp4aTile (`BM = 32, BN = 8, NT = 128`, 4-way K-parallel, 100% active at T=1!)
// ===============================================================================================================

template <int TYPE>
struct SmemSmall {
    static constexpr int WSW = p61_wsw(TYPE);
    static constexpr int GW  = p61_grid_words(TYPE);
    std::uint32_t s_grid[GW];
    union {
        struct {
            std::uint32_t w_raw[32 * WSW];
            int x_q[8][8][8];      // [kb][tok][w8] = 2,048 B
            float x_d[8][8];       // 256 B
            float x_s0[8][8];      // ActBlock::s (Q4_K) or qsum0 (Q2_K)
            float x_s1[8][8];      // qsum1 (Q2_K)
        } stg;
        float red[4][32][8];       // 4,096 B warp reduction epilogue
    } u;
};

template <int TYPE>
__global__ void __launch_bounds__(128)
k_sm61_dp4a_small(const DevParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
    (void) p;
    return;
#else
    constexpr int BM = 32;
    constexpr int BN = 8;
    constexpr int NT = 128;
    constexpr int WSW = p61_wsw(TYPE);
    __shared__ __align__(16) SmemSmall<TYPE> sm;
    static_assert(sizeof(SmemSmall<TYPE>) <= 48 * 1024, "SmemSmall exceeds 48 KiB Pascal SMEM limit");

    int z, row0, tok0, cnt;
    const std::uint8_t* wbase = nullptr;
    if (!p61_resolve_tile(p, BN, z, row0, tok0, cnt, wbase)) return;

    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    p61_stage_sgrid<TYPE>(sm.s_grid, tid, NT);

    float acc[BN];
#pragma unroll
    for (int t = 0; t < BN; ++t) acc[t] = 0.0f;

    const int nsb = p.kb_total >> 3;
    const int rows_avail = (p.w_rows - j0 < BM) ? static_cast<int>(p.w_rows - j0) : BM;
    const std::uint32_t row_bytes_u32 = static_cast<std::uint32_t>(p.row_bytes);
    const std::uint8_t* wbase_j0 = wbase + j0 * p.row_bytes;
    constexpr int SB = p61_block_bytes(TYPE);
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb > 0) __syncthreads();
        p61_load_w_raw<TYPE, BM, NT>(wbase_j0 + static_cast<std::size_t>(sb) * SB, rows_avail, row_bytes_u32, sm.u.stg.w_raw, tid);

        // Load cnt <= 8 tokens x 8 ActBlocks (= <= 64 blocks) cooperatively across 128 threads (2 threads/block).
        const int bidx = tid >> 1;
        const int half = tid & 1;
        const int t_idx = bidx >> 3;
        const int kb_idx = bidx & 7;
        if (t_idx < cnt) {
            const std::uint8_t* ab = p61_act_block_ptr(p, row0, tok0 + t_idx, sb * 8 + kb_idx);
            const int* qp = reinterpret_cast<const int*>(ab + 8);
            const int w0 = qp[4 * half + 0];
            const int w1 = qp[4 * half + 1];
            const int w2 = qp[4 * half + 2];
            const int w3 = qp[4 * half + 3];
            sm.u.stg.x_q[kb_idx][t_idx][4 * half + 0] = w0;
            sm.u.stg.x_q[kb_idx][t_idx][4 * half + 1] = w1;
            sm.u.stg.x_q[kb_idx][t_idx][4 * half + 2] = w2;
            sm.u.stg.x_q[kb_idx][t_idx][4 * half + 3] = w3;
            if (half == 0) {
                sm.u.stg.x_d[kb_idx][t_idx] = *reinterpret_cast<const float*>(ab);
                if constexpr (TYPE == kTypeQ4_K) {
                    sm.u.stg.x_s0[kb_idx][t_idx] = *reinterpret_cast<const float*>(ab + 4);
                } else if constexpr (TYPE == kTypeQ2_K) {
                    int qs0 = p61_dp4a(0x01010101, w0, 0);
                    qs0 = p61_dp4a(0x01010101, w1, qs0);
                    qs0 = p61_dp4a(0x01010101, w2, qs0);
                    qs0 = p61_dp4a(0x01010101, w3, qs0);
                    sm.u.stg.x_s0[kb_idx][t_idx] = p61_i2f(qs0);
                }
            } else if constexpr (TYPE == kTypeQ2_K) {
                int qs1 = p61_dp4a(0x01010101, w0, 0);
                qs1 = p61_dp4a(0x01010101, w1, qs1);
                qs1 = p61_dp4a(0x01010101, w2, qs1);
                qs1 = p61_dp4a(0x01010101, w3, qs1);
                sm.u.stg.x_s1[kb_idx][t_idx] = p61_i2f(qs1);
            }
        }
        __syncthreads();

        // Warp wid handles sub-blocks 2*wid and 2*wid+1; lane owns row `lane` and broadcasts activations across 32 rows.
        if (j0 + lane < p.w_rows) {
            const std::uint32_t* wr = sm.u.stg.w_raw + lane * WSW;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int kb = 2 * wid + u;
                int wv[8];
                float f0, f1, f2;
                p61_decode_smem_sb<TYPE>(wr, kb, sm.s_grid, wv, f0, f1, f2);
                for (int t = 0; t < cnt; ++t) {
                    const float da = sm.u.stg.x_d[kb][t];
                    if constexpr (p61_is_k16(TYPE)) {
                        int s0 = p61_dp4a(wv[0], sm.u.stg.x_q[kb][t][0], 0);
                        s0 = p61_dp4a(wv[1], sm.u.stg.x_q[kb][t][1], s0);
                        s0 = p61_dp4a(wv[2], sm.u.stg.x_q[kb][t][2], s0);
                        s0 = p61_dp4a(wv[3], sm.u.stg.x_q[kb][t][3], s0);
                        int s1 = p61_dp4a(wv[4], sm.u.stg.x_q[kb][t][4], 0);
                        s1 = p61_dp4a(wv[5], sm.u.stg.x_q[kb][t][5], s1);
                        s1 = p61_dp4a(wv[6], sm.u.stg.x_q[kb][t][6], s1);
                        s1 = p61_dp4a(wv[7], sm.u.stg.x_q[kb][t][7], s1);
                        acc[t] = fmaf(p61_i2f(s0), f0 * da, acc[t]);
                        acc[t] = fmaf(p61_i2f(s1), f1 * da, acc[t]);
                    } else {
                        int s = p61_dp4a(wv[0], sm.u.stg.x_q[kb][t][0], 0);
                        s = p61_dp4a(wv[1], sm.u.stg.x_q[kb][t][1], s);
                        s = p61_dp4a(wv[2], sm.u.stg.x_q[kb][t][2], s);
                        s = p61_dp4a(wv[3], sm.u.stg.x_q[kb][t][3], s);
                        s = p61_dp4a(wv[4], sm.u.stg.x_q[kb][t][4], s);
                        s = p61_dp4a(wv[5], sm.u.stg.x_q[kb][t][5], s);
                        s = p61_dp4a(wv[6], sm.u.stg.x_q[kb][t][6], s);
                        s = p61_dp4a(wv[7], sm.u.stg.x_q[kb][t][7], s);
                        acc[t] = fmaf(p61_i2f(s), f0 * da, acc[t]);
                        if constexpr (TYPE == kTypeQ4_K) {
                            acc[t] = fmaf(-f1, sm.u.stg.x_s0[kb][t], acc[t]);
                        } else if constexpr (TYPE == kTypeQ2_K) {
                            acc[t] = fmaf(-(f1 * sm.u.stg.x_s0[kb][t] + f2 * sm.u.stg.x_s1[kb][t]), da, acc[t]);
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int t = 0; t < BN; ++t) sm.u.red[wid][lane][t] = acc[t];
    __syncthreads();

    if (wid == 0 && j0 + lane < p.w_rows) {
        for (int t = 0; t < cnt; ++t) {
            const float sum = (sm.u.red[0][lane][t] + sm.u.red[1][lane][t]) +
                              (sm.u.red[2][lane][t] + sm.u.red[3][lane][t]);
            const int r = row0 + tok0 + t;
            const std::int64_t o = (p.ids != nullptr) ? static_cast<std::int64_t>(p.ids[r]) : static_cast<std::int64_t>(r);
            p.dst[o * p.ld_dst + (j0 + lane)] = sum;
        }
    }
#endif
}

// ===============================================================================================================
// Kernel 2: Register-Tiled 64x32 (NT=128, 4x4) & 128x64 (NT=256, 8x4) Dp4aTile (Coalesced X + int2 LDS.64!)
// ===============================================================================================================

template <int TYPE, int BM, int BN>
struct SmemTiled {
    static constexpr int WSW = p61_wsw(TYPE);
    static constexpr int GW  = p61_grid_words(TYPE);
    std::uint32_t s_grid[GW];
    std::uint32_t w_raw[BM * WSW];
    int2 w_dec[2][4][BM];           // 4,096 B (BM=64) or 8,192 B (BM=128)
    int2 x_dec[2][4][BN];           // 2,048 B (BN=32) or 4,096 B (BN=64)
    float w_f0[2][BM];
    float w_f1[2][BM];
    float w_f2[2][BM];
    std::uint32_t w_ls[2][BM];      // Packed (ls0:16 | ls1:16) for IQ2_S / Q3_K single-epilogue combine
    float x_d[2][BN];
    float x_s0[2][BN];
    float x_s1[2][BN];
};

template <int TYPE, int BM, int BN, int NT>
__global__ void __launch_bounds__(NT)
k_sm61_dp4a_tiled(const DevParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
    (void) p;
    return;
#else
    static_assert(NT == 2 * BM, "NT must equal 2*BM for 1-thread-per-(sub,row) weight decode");
    constexpr int TX_DIM = (BN == 32) ? 8 : 16;
    constexpr int TY_DIM = NT / TX_DIM;  // 16 for both (128/8 and 256/16)
    constexpr int RM = BM / TY_DIM;      // 4 for BM=64, 8 for BM=128
    constexpr int RN = BN / TX_DIM;      // 4 for both BN=32 and BN=64
    constexpr int WSW = p61_wsw(TYPE);
    __shared__ __align__(16) SmemTiled<TYPE, BM, BN> sm;
    static_assert(sizeof(SmemTiled<TYPE, BM, BN>) <= 48 * 1024, "SmemTiled exceeds 48 KiB Pascal SMEM limit");

    int z, row0, tok0, cnt;
    const std::uint8_t* wbase = nullptr;
    if (!p61_resolve_tile(p, BN, z, row0, tok0, cnt, wbase)) return;

    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & (TX_DIM - 1);
    const int ty = tid / TX_DIM;

    p61_stage_sgrid<TYPE>(sm.s_grid, tid, NT);

    float acc[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = 0.0f;

    const int g8 = tid >> 3;       // 0..(NT/8 - 1) = 0..15 or 0..31
    const int lane8 = tid & 7;     // 0..7 (8 adjacent threads per token -> 100% coalesced 32B/128B loads!)
    constexpr int kTokPerPass = NT >> 3;
    static_assert(BN == 2 * kTokPerPass, "BN must equal 2*(NT/8)");

    // Precompute token activation base pointers ONCE outside the K-loop (eliminates 64-bit XMAD chains!).
    const std::uint8_t* x_ptr[2];
    bool x_ok[2];
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int tok = g8 + pass * kTokPerPass;
        x_ok[pass] = (tok < cnt);
        x_ptr[pass] = x_ok[pass] ? p61_act_block_ptr(p, row0, tok0 + tok, 0) : p.xq;
    }

    const int nsb = p.kb_total >> 3;
    const int rows_avail = (p.w_rows - j0 < BM) ? static_cast<int>(p.w_rows - j0) : BM;
    const std::uint32_t row_bytes_u32 = static_cast<std::uint32_t>(p.row_bytes);
    const std::uint8_t* wbase_j0 = wbase + j0 * p.row_bytes;
    constexpr int SB = p61_block_bytes(TYPE);
    for (int sb = 0; sb < nsb; ++sb) {
        p61_load_w_raw<TYPE, BM, NT>(wbase_j0 + static_cast<std::size_t>(sb) * SB, rows_avail, row_bytes_u32, sm.w_raw, tid);
        __syncthreads();

        // 4 sub-steps of 2 sub-blocks (64 K-elems) per 256-elem superblock.
        for (int kb0 = 0; kb0 < 8; kb0 += 2) {
            if (kb0 > 0) __syncthreads();
            // 1. All NT threads decode 2 sub-blocks x BM rows -> int2 SMEM (zero idle threads!)
            {
                const int sub = (tid >= BM) ? 1 : 0;
                const int row = tid - sub * BM;
                int wv[8];
                float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
                if (row < rows_avail) {
                    p61_decode_smem_sb<TYPE>(sm.w_raw + row * WSW, kb0 + sub, sm.s_grid, wv, f0, f1, f2);
                    if constexpr (TYPE == kTypeIQ2_S) {
                        const std::uint8_t* blk = reinterpret_cast<const std::uint8_t*>(sm.w_raw + row * WSW);
                        const std::uint32_t scb = blk[74 + kb0 + sub];
                        const int ls0 = static_cast<int>(2u * (scb & 15u) + 1u);
                        const int ls1 = static_cast<int>(2u * (scb >> 4) + 1u);
                        f0 = __fmul_rn(p61_h2f(sm.w_raw[row * WSW]), 0.125f);
                        sm.w_ls[sub][row] = (static_cast<std::uint32_t>(ls0) & 0xFFFFu) |
                                            (static_cast<std::uint32_t>(ls1) << 16);
                    } else if constexpr (TYPE == kTypeQ3_K) {
                        const std::uint8_t* blk = reinterpret_cast<const std::uint8_t*>(sm.w_raw + row * WSW);
                        int sc0, sc1;
                        p61_q3k_scales(blk + 96, kb0 + sub, sc0, sc1);
                        f0 = p61_h2f(p61_ld16_s(blk + 108));
                        sm.w_ls[sub][row] = (static_cast<std::uint32_t>(sc0) & 0xFFFFu) |
                                            (static_cast<std::uint32_t>(sc1) << 16);
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < 8; ++k) wv[k] = 0;
                    if constexpr (p61_is_k16_comb(TYPE)) sm.w_ls[sub][row] = 0u;
                }
#pragma unroll
                for (int k2 = 0; k2 < 4; ++k2) {
                    sm.w_dec[sub][k2][row] = make_int2(wv[2 * k2], wv[2 * k2 + 1]);
                }
                sm.w_f0[sub][row] = f0;
                if constexpr (TYPE == kTypeQ6_K || TYPE == kTypeQ4_K || TYPE == kTypeQ2_K) sm.w_f1[sub][row] = f1;
                if constexpr (TYPE == kTypeQ2_K) sm.w_f2[sub][row] = f2;
            }
            // 2. All NT threads load 2 sub-blocks x BN activations 100% COALESCED (branchless precomputed ptrs)!
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int tok = g8 + pass * kTokPerPass;
                const bool tok_ok = x_ok[pass];
                const std::uint8_t* ab0 = x_ptr[pass];
                x_ptr[pass] = ab0 + 80;
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const std::uint8_t* ab = ab0 + sub * 40;
                    const int qv = tok_ok ? __ldg(reinterpret_cast<const int*>(ab + 8) + lane8) : 0;
                    const int qm = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
                    if ((lane8 & 1) == 0) sm.x_dec[sub][lane8 >> 1][tok] = make_int2(qv, qm);
                    if (lane8 == 0) {
                        sm.x_d[sub][tok] = tok_ok ? __ldg(reinterpret_cast<const float*>(ab)) : 0.0f;
                        if constexpr (TYPE == kTypeQ4_K) {
                            sm.x_s0[sub][tok] = tok_ok ? __ldg(reinterpret_cast<const float*>(ab + 4)) : 0.0f;
                        }
                    }
                    if constexpr (TYPE == kTypeQ2_K) {
                        int qs = p61_dp4a(0x01010101, qv, 0);
                        qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 1);
                        qs += __shfl_xor_sync(0xFFFFFFFFu, qs, 2);
                        if (lane8 == 0) sm.x_s0[sub][tok] = p61_i2f(qs);
                        if (lane8 == 4) sm.x_s1[sub][tok] = p61_i2f(qs);
                    }
                }
            }
            __syncthreads();

#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float xd[RN];
#pragma unroll
                for (int j = 0; j < RN; ++j) xd[j] = sm.x_d[sub][tx + j * TX_DIM];

                if constexpr (p61_is_k16_comb(TYPE)) {
                    // Single-epilogue exact integer-scale combine (IQ2_S & Q3_K):
                    // |dot0*ls0 + dot1*ls1| <= 882K << 2^22 -> 1x p61_i2f + 1x FMUL + 1x FFMA per 32 K-elems!
                    constexpr int RM_H = (RM >= 8) ? 4 : RM;
                    constexpr int N_IH = RM / RM_H;
#pragma unroll
                    for (int ih = 0; ih < N_IH; ++ih) {
                        int dot0[RM_H][RN], dot1[RM_H][RN];
#pragma unroll
                        for (int r = 0; r < RM_H; ++r)
#pragma unroll
                            for (int j = 0; j < RN; ++j) { dot0[r][j] = 0; dot1[r][j] = 0; }
#pragma unroll
                        for (int k2 = 0; k2 < 2; ++k2) {
                            int2 xv[RN];
#pragma unroll
                            for (int j = 0; j < RN; ++j) xv[j] = sm.x_dec[sub][k2][tx + j * TX_DIM];
#pragma unroll
                            for (int r = 0; r < RM_H; ++r) {
                                const int2 wv = sm.w_dec[sub][k2][ty + (ih * RM_H + r) * TY_DIM];
#pragma unroll
                                for (int j = 0; j < RN; ++j) {
                                    dot0[r][j] = p61_dp4a(wv.x, xv[j].x, dot0[r][j]);
                                    dot0[r][j] = p61_dp4a(wv.y, xv[j].y, dot0[r][j]);
                                }
                            }
                        }
#pragma unroll
                        for (int k2 = 2; k2 < 4; ++k2) {
                            int2 xv[RN];
#pragma unroll
                            for (int j = 0; j < RN; ++j) xv[j] = sm.x_dec[sub][k2][tx + j * TX_DIM];
#pragma unroll
                            for (int r = 0; r < RM_H; ++r) {
                                const int2 wv = sm.w_dec[sub][k2][ty + (ih * RM_H + r) * TY_DIM];
#pragma unroll
                                for (int j = 0; j < RN; ++j) {
                                    dot1[r][j] = p61_dp4a(wv.x, xv[j].x, dot1[r][j]);
                                    dot1[r][j] = p61_dp4a(wv.y, xv[j].y, dot1[r][j]);
                                }
                            }
                        }
#pragma unroll
                        for (int r = 0; r < RM_H; ++r) {
                            const int ri = ih * RM_H + r;
                            const float wf = sm.w_f0[sub][ty + ri * TY_DIM];
                            const std::uint32_t pk = sm.w_ls[sub][ty + ri * TY_DIM];
                            const int ls0 = static_cast<int>(static_cast<std::int16_t>(pk & 0xFFFFu));
                            const int ls1 = static_cast<int>(static_cast<std::int16_t>(pk >> 16));
#pragma unroll
                            for (int j = 0; j < RN; ++j) {
                                const int comb = static_cast<int>(static_cast<std::int16_t>(dot0[r][j])) * ls0 +
                                                 static_cast<int>(static_cast<std::int16_t>(dot1[r][j])) * ls1;
                                acc[ri][j] = fmaf(p61_i2f(comb), wf * xd[j], acc[ri][j]);
                            }
                        }
                    }
                } else if constexpr (p61_is_k16(TYPE)) {
                    // Reuse dot[RM][RN] across k=0..3 and k=4..7 to keep peak regs lean (0 spills!).
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        int dot[RM][RN];
#pragma unroll
                        for (int i = 0; i < RM; ++i)
#pragma unroll
                            for (int j = 0; j < RN; ++j) dot[i][j] = 0;
#pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            const int k2 = half * 2 + u;
                            int2 xv[RN];
#pragma unroll
                            for (int j = 0; j < RN; ++j) xv[j] = sm.x_dec[sub][k2][tx + j * TX_DIM];
#pragma unroll
                            for (int i = 0; i < RM; ++i) {
                                const int2 wv = sm.w_dec[sub][k2][ty + i * TY_DIM];
#pragma unroll
                                for (int j = 0; j < RN; ++j) {
                                    dot[i][j] = p61_dp4a(wv.x, xv[j].x, dot[i][j]);
                                    dot[i][j] = p61_dp4a(wv.y, xv[j].y, dot[i][j]);
                                }
                            }
                        }
#pragma unroll
                        for (int i = 0; i < RM; ++i) {
                            const float wf = (half == 0) ? sm.w_f0[sub][ty + i * TY_DIM] : sm.w_f1[sub][ty + i * TY_DIM];
#pragma unroll
                            for (int j = 0; j < RN; ++j) {
                                acc[i][j] = fmaf(p61_i2f(dot[i][j]), wf * xd[j], acc[i][j]);
                            }
                        }
                    }
                } else {
                    int dot[RM][RN];
#pragma unroll
                    for (int i = 0; i < RM; ++i)
#pragma unroll
                        for (int j = 0; j < RN; ++j) dot[i][j] = 0;
#pragma unroll
                    for (int k2 = 0; k2 < 4; ++k2) {
                        int2 xv[RN];
#pragma unroll
                        for (int j = 0; j < RN; ++j) xv[j] = sm.x_dec[sub][k2][tx + j * TX_DIM];
#pragma unroll
                        for (int i = 0; i < RM; ++i) {
                            const int2 wv = sm.w_dec[sub][k2][ty + i * TY_DIM];
#pragma unroll
                            for (int j = 0; j < RN; ++j) {
                                dot[i][j] = p61_dp4a(wv.x, xv[j].x, dot[i][j]);
                                dot[i][j] = p61_dp4a(wv.y, xv[j].y, dot[i][j]);
                            }
                        }
                    }
#pragma unroll
                    for (int i = 0; i < RM; ++i) {
                        const float wf0 = sm.w_f0[sub][ty + i * TY_DIM];
                        const float wf1 = (TYPE == kTypeQ4_K || TYPE == kTypeQ2_K) ? sm.w_f1[sub][ty + i * TY_DIM] : 0.0f;
                        const float wf2 = (TYPE == kTypeQ2_K) ? sm.w_f2[sub][ty + i * TY_DIM] : 0.0f;
#pragma unroll
                        for (int j = 0; j < RN; ++j) {
                            acc[i][j] = fmaf(p61_i2f(dot[i][j]), wf0 * xd[j], acc[i][j]);
                            if constexpr (TYPE == kTypeQ4_K) {
                                acc[i][j] = fmaf(-wf1, sm.x_s0[sub][tx + j * TX_DIM], acc[i][j]);
                            } else if constexpr (TYPE == kTypeQ2_K) {
                                acc[i][j] = fmaf(-(wf1 * sm.x_s0[sub][tx + j * TX_DIM] + wf2 * sm.x_s1[sub][tx + j * TX_DIM]),
                                                 xd[j], acc[i][j]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const std::int64_t jrow = j0 + ty + i * TY_DIM;
        if (jrow < p.w_rows) {
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int tok = tx + j * TX_DIM;
                if (tok < cnt) {
                    const int r = row0 + tok0 + tok;
                    const std::int64_t o = (p.ids != nullptr) ? static_cast<std::int64_t>(p.ids[r])
                                                              : static_cast<std::int64_t>(r);
                    p.dst[o * p.ld_dst + jrow] = acc[i][j];
                }
            }
        }
    }
#endif
}

// ===============================================================================================================
// Kernel 3: Dedicated Q8_0 Direct-Transposed Dp4aTile (Small 32x8 + Med 64x32 + Large 64x64, <= 9.5 KiB SMEM!)
// ===============================================================================================================

struct SmemQ80Small {
    union {
        struct {
            int x_q[4][8][8];      // 4 blocks x 8 toks x 8 words = 1,024 B
            float x_d[4][8];       // 128 B
        } stg;
        float red[4][32][8];       // 4,096 B
    } u;
};

__global__ void __launch_bounds__(128)
k_sm61_dp4a_q80_small(const DevParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
    (void) p;
    return;
#else
    constexpr int BM = 32;
    constexpr int BN = 8;
    __shared__ __align__(16) SmemQ80Small sm;
    static_assert(sizeof(SmemQ80Small) <= 48 * 1024, "SmemQ80Small exceeds 48 KiB");

    int z, row0, tok0, cnt;
    const std::uint8_t* wbase = nullptr;
    if (!p61_resolve_tile(p, BN, z, row0, tok0, cnt, wbase)) return;

    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const bool row_ok = (j0 + lane) < p.w_rows;
    const std::uint8_t* wrow = row_ok ? (wbase + (j0 + lane) * p.row_bytes) : nullptr;

    float acc[BN];
#pragma unroll
    for (int t = 0; t < BN; ++t) acc[t] = 0.0f;

    for (int kb0 = 0; kb0 < p.kb_total; kb0 += 4) {
        if (kb0 > 0) __syncthreads();
        // Stage up to 4 blocks x cnt tokens into SMEM (32 blocks max -> 4 threads/block).
        const int bidx = tid >> 2;  // 0..31
        const int seg  = tid & 3;   // 0..3 (2 words per thread)
        const int t_idx = bidx >> 2;
        const int kb_sub = bidx & 3;
        if (t_idx < cnt && kb0 + kb_sub < p.kb_total) {
            const std::uint8_t* ab = p61_act_block_ptr(p, row0, tok0 + t_idx, kb0 + kb_sub);
            const int* qp = reinterpret_cast<const int*>(ab + 8);
            sm.u.stg.x_q[kb_sub][t_idx][2 * seg + 0] = qp[2 * seg + 0];
            sm.u.stg.x_q[kb_sub][t_idx][2 * seg + 1] = qp[2 * seg + 1];
            if (seg == 0) sm.u.stg.x_d[kb_sub][t_idx] = *reinterpret_cast<const float*>(ab);
        }
        __syncthreads();

        const int kb = kb0 + wid;
        if (row_ok && kb < p.kb_total) {
            const std::uint8_t* blk = wrow + static_cast<std::size_t>(kb) * 34u;
            const float dw = p61_h2f(p61_ld16_g(blk));
            int wv[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) wv[k] = static_cast<int>(p61_ld32_g(blk + 2 + 4 * k));
            for (int t = 0; t < cnt; ++t) {
                int s = p61_dp4a(wv[0], sm.u.stg.x_q[wid][t][0], 0);
                s = p61_dp4a(wv[1], sm.u.stg.x_q[wid][t][1], s);
                s = p61_dp4a(wv[2], sm.u.stg.x_q[wid][t][2], s);
                s = p61_dp4a(wv[3], sm.u.stg.x_q[wid][t][3], s);
                s = p61_dp4a(wv[4], sm.u.stg.x_q[wid][t][4], s);
                s = p61_dp4a(wv[5], sm.u.stg.x_q[wid][t][5], s);
                s = p61_dp4a(wv[6], sm.u.stg.x_q[wid][t][6], s);
                s = p61_dp4a(wv[7], sm.u.stg.x_q[wid][t][7], s);
                acc[t] = fmaf(p61_i2f(s), dw * sm.u.stg.x_d[wid][t], acc[t]);
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int t = 0; t < BN; ++t) sm.u.red[wid][lane][t] = acc[t];
    __syncthreads();

    if (wid == 0 && row_ok) {
        for (int t = 0; t < cnt; ++t) {
            const float sum = (sm.u.red[0][lane][t] + sm.u.red[1][lane][t]) +
                              (sm.u.red[2][lane][t] + sm.u.red[3][lane][t]);
            const int r = row0 + tok0 + t;
            const std::int64_t o = (p.ids != nullptr) ? static_cast<std::int64_t>(p.ids[r]) : static_cast<std::int64_t>(r);
            p.dst[o * p.ld_dst + (j0 + lane)] = sum;
        }
    }
#endif
}

template <int BM, int BN>
struct SmemQ80Tiled {
    static constexpr int SUB = 4;
    int2 w_dec[SUB][4][BM];         // 8,192 B (BM=64) or 16,384 B (BM=128)
    int2 x_dec[SUB][4][BN];         // 4,096 B (BN=32) or 8,192 B (BN=64)
    float w_d[SUB][BM];             // 1,024 B or 2,048 B
    float x_d[SUB][BN];             // 512 B or 1,024 B
};

template <int BM, int BN, int NT>
__global__ void __launch_bounds__(NT)
k_sm61_dp4a_q80_tiled(const DevParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
    (void) p;
    return;
#else
    constexpr int SUB = SmemQ80Tiled<BM, BN>::SUB;
    constexpr int TX_DIM = (BN == 32) ? 8 : 16;
    constexpr int TY_DIM = NT / TX_DIM;  // 16
    constexpr int RM = BM / TY_DIM;      // 4 or 8
    constexpr int RN = BN / TX_DIM;      // 4
    __shared__ __align__(16) SmemQ80Tiled<BM, BN> sm;
    static_assert(sizeof(SmemQ80Tiled<BM, BN>) <= 48 * 1024, "SmemQ80Tiled exceeds 48 KiB");

    int z, row0, tok0, cnt;
    const std::uint8_t* wbase = nullptr;
    if (!p61_resolve_tile(p, BN, z, row0, tok0, cnt, wbase)) return;

    const std::int64_t j0 = static_cast<std::int64_t>(blockIdx.x) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & (TX_DIM - 1);
    const int ty = tid / TX_DIM;
    const int g8 = tid >> 3;
    const int lane8 = tid & 7;
    constexpr int kGrp = NT >> 3;  // 16 (NT=128) or 32 (NT=256)
    static_assert(BM == 4 * kGrp && BN == 2 * kGrp, "Q8_0 tile dims mismatch");

    float acc[RM][RN];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < RN; ++j) acc[i][j] = 0.0f;

    // Precompute W and X base pointers ONCE outside the K-loop (zero 64-bit XMADs & zero branches in inner loop!).
    const std::uint8_t* w_ptr[4];
    float w_mask[4];
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int row = g8 + pass * kGrp;
        const bool ok = (j0 + row < p.w_rows);
        w_ptr[pass] = ok ? (wbase + (j0 + row) * p.row_bytes) : wbase;
        w_mask[pass] = ok ? 1.0f : 0.0f;
    }
    const std::uint8_t* x_ptr[2];
    float x_mask[2];
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int tok = g8 + pass * kGrp;
        const bool ok = (tok < cnt);
        x_ptr[pass] = ok ? p61_act_block_ptr(p, row0, tok0 + tok, 0) : p.xq;
        x_mask[pass] = ok ? 1.0f : 0.0f;
    }

    const int grp_base_lane = (tid & 31) & ~7;
    const bool fast_q80_al4 = ((reinterpret_cast<std::uintptr_t>(wbase) & 3u) == 0u) &&
                              ((p.row_bytes & 3) == 0);
    const int kb_full = p.kb_total & ~3;

    // Fast path: full 4-block (128 K-elem) unrolled iterations with aligned 32-bit LDG + __funnelshift_r!
    for (int kb0 = 0; kb0 < kb_full; kb0 += SUB) {
        if (kb0 > 0) __syncthreads();
        if (fast_q80_al4) {
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int row = g8 + pass * kGrp;
                const std::uint32_t* wp = reinterpret_cast<const std::uint32_t*>(w_ptr[pass]);
                w_ptr[pass] += SUB * 34;
                const float wm_f = w_mask[pass];
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const std::uint32_t* bp = wp + pair * 17;
                    const std::uint32_t u0 = __ldg(bp + lane8);
                    const std::uint32_t u1 = __ldg(bp + 8 + lane8);
                    const std::uint32_t u2 = __ldg(bp + 16);
                    const std::uint32_t u0_dn = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
                    const std::uint32_t u1_dn = __shfl_down_sync(0xFFFFFFFFu, u1, 1);
                    const std::uint32_t u1_g0 = __shfl_sync(0xFFFFFFFFu, u1, grp_base_lane);
                    const int wv0 = static_cast<int>(__funnelshift_r(u0, (lane8 < 7) ? u0_dn : u1_g0, 16));
                    const int wv1 = static_cast<int>((lane8 < 7) ? u1_dn : u2);
                    const int wv0_m = __shfl_xor_sync(0xFFFFFFFFu, wv0, 1);
                    const int wv1_m = __shfl_xor_sync(0xFFFFFFFFu, wv1, 1);
                    if ((lane8 & 1) == 0) {
                        sm.w_dec[2 * pair + 0][lane8 >> 1][row] = make_int2(wv0, wv0_m);
                        sm.w_dec[2 * pair + 1][lane8 >> 1][row] = make_int2(wv1, wv1_m);
                    }
                    if (lane8 == 0) {
                        sm.w_d[2 * pair + 0][row] = p61_h2f(u0) * wm_f;
                        sm.w_d[2 * pair + 1][row] = p61_h2f(u1 >> 16) * wm_f;
                    }
                }
            }
        } else {
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int row = g8 + pass * kGrp;
                const std::uint8_t* wp = w_ptr[pass];
                w_ptr[pass] = wp + SUB * 34;
                const float wm_f = w_mask[pass];
#pragma unroll
                for (int sub = 0; sub < SUB; ++sub) {
                    const std::uint8_t* blk = wp + sub * 34;
                    const int wv = static_cast<int>(p61_ld32_g(blk + 2 + 4 * lane8));
                    const int wm = __shfl_xor_sync(0xFFFFFFFFu, wv, 1);
                    if ((lane8 & 1) == 0) sm.w_dec[sub][lane8 >> 1][row] = make_int2(wv, wm);
                    if (lane8 == 0) sm.w_d[sub][row] = p61_h2f(p61_ld16_g(blk)) * wm_f;
                }
            }
        }
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int tok = g8 + pass * kGrp;
            const std::uint8_t* ab0 = x_ptr[pass];
            x_ptr[pass] = ab0 + SUB * 40;
            const float xm_f = x_mask[pass];
#pragma unroll
            for (int sub = 0; sub < SUB; ++sub) {
                const std::uint8_t* ab = ab0 + sub * 40;
                const int qv = __ldg(reinterpret_cast<const int*>(ab + 8) + lane8);
                const int qm = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
                if ((lane8 & 1) == 0) sm.x_dec[sub][lane8 >> 1][tok] = make_int2(qv, qm);
                if (lane8 == 0) sm.x_d[sub][tok] = __ldg(reinterpret_cast<const float*>(ab)) * xm_f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < SUB; ++sub) {
            int dot[RM][RN];
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) dot[i][j] = 0;
#pragma unroll
            for (int k2 = 0; k2 < 4; ++k2) {
                int2 xv[RN];
#pragma unroll
                for (int j = 0; j < RN; ++j) xv[j] = sm.x_dec[sub][k2][tx + j * TX_DIM];
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const int2 wv = sm.w_dec[sub][k2][ty + i * TY_DIM];
#pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        dot[i][j] = p61_dp4a(wv.x, xv[j].x, dot[i][j]);
                        dot[i][j] = p61_dp4a(wv.y, xv[j].y, dot[i][j]);
                    }
                }
            }
            float xd[RN];
#pragma unroll
            for (int j = 0; j < RN; ++j) xd[j] = sm.x_d[sub][tx + j * TX_DIM];
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float dw = sm.w_d[sub][ty + i * TY_DIM];
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    acc[i][j] = fmaf(p61_i2f(dot[i][j]), dw * xd[j], acc[i][j]);
                }
            }
        }
    }

    // Tail for kb_total not divisible by 4 (1..3 remaining blocks)
    if (kb_full < p.kb_total) {
        if (kb_full > 0) __syncthreads();
        const int nrem = p.kb_total - kb_full;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int row = g8 + pass * kGrp;
            const std::uint8_t* wp = w_ptr[pass];
            const float wm_f = w_mask[pass];
            for (int sub = 0; sub < nrem; ++sub) {
                const std::uint8_t* blk = wp + sub * 34;
                const int wv = static_cast<int>(p61_ld32_g(blk + 2 + 4 * lane8));
                const int wm = __shfl_xor_sync(0xFFFFFFFFu, wv, 1);
                if ((lane8 & 1) == 0) sm.w_dec[sub][lane8 >> 1][row] = make_int2(wv, wm);
                if (lane8 == 0) sm.w_d[sub][row] = p61_h2f(p61_ld16_g(blk)) * wm_f;
            }
        }
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int tok = g8 + pass * kGrp;
            const std::uint8_t* ab0 = x_ptr[pass];
            const float xm_f = x_mask[pass];
            for (int sub = 0; sub < nrem; ++sub) {
                const std::uint8_t* ab = ab0 + sub * 40;
                const int qv = __ldg(reinterpret_cast<const int*>(ab + 8) + lane8);
                const int qm = __shfl_xor_sync(0xFFFFFFFFu, qv, 1);
                if ((lane8 & 1) == 0) sm.x_dec[sub][lane8 >> 1][tok] = make_int2(qv, qm);
                if (lane8 == 0) sm.x_d[sub][tok] = __ldg(reinterpret_cast<const float*>(ab)) * xm_f;
            }
        }
        __syncthreads();
        for (int sub = 0; sub < nrem; ++sub) {
            int dot[RM][RN];
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < RN; ++j) dot[i][j] = 0;
#pragma unroll
            for (int k2 = 0; k2 < 4; ++k2) {
                int2 xv[RN];
#pragma unroll
                for (int j = 0; j < RN; ++j) xv[j] = sm.x_dec[sub][k2][tx + j * TX_DIM];
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    const int2 wv = sm.w_dec[sub][k2][ty + i * TY_DIM];
#pragma unroll
                    for (int j = 0; j < RN; ++j) {
                        dot[i][j] = p61_dp4a(wv.x, xv[j].x, dot[i][j]);
                        dot[i][j] = p61_dp4a(wv.y, xv[j].y, dot[i][j]);
                    }
                }
            }
            float xd[RN];
#pragma unroll
            for (int j = 0; j < RN; ++j) xd[j] = sm.x_d[sub][tx + j * TX_DIM];
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float dw = sm.w_d[sub][ty + i * TY_DIM];
#pragma unroll
                for (int j = 0; j < RN; ++j) {
                    acc[i][j] = fmaf(p61_i2f(dot[i][j]), dw * xd[j], acc[i][j]);
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const std::int64_t jrow = j0 + ty + i * TY_DIM;
        if (jrow < p.w_rows) {
#pragma unroll
            for (int j = 0; j < RN; ++j) {
                const int tok = tx + j * TX_DIM;
                if (tok < cnt) {
                    const int r = row0 + tok0 + tok;
                    const std::int64_t o = (p.ids != nullptr) ? static_cast<std::int64_t>(p.ids[r])
                                                              : static_cast<std::int64_t>(r);
                    p.dst[o * p.ld_dst + jrow] = acc[i][j];
                }
            }
        }
    }
#endif
}

// ===============================================================================================================
// Standalone Rule-E Activation Quantizer & Vectorized BF16 -> FP32 Converter
// ===============================================================================================================

__device__ __forceinline__ float p61_round_half_away(float v) {
    return v >= 0.0f ? floorf(__fadd_rn(v, 0.5f)) : -floorf(__fadd_rn(-v, 0.5f));
}

__global__ void __launch_bounds__(128)
k_sm61_quantize_act(const float* __restrict__ x, const std::int32_t* __restrict__ ids,
                    std::uint8_t* __restrict__ out, std::int64_t cols, std::int64_t ld,
                    std::int64_t rows, int nblk) {
    const std::int64_t gw = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gw >= rows * nblk) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t row = gw / nblk;
    const int b = static_cast<int>(gw - row * nblk);
    const std::int64_t srow = (ids != nullptr) ? static_cast<std::int64_t>(ids[row]) : row;
    const std::int64_t col = static_cast<std::int64_t>(b) * 32 + lane;
    const float v = (col < cols) ? x[srow * ld + col] : 0.0f;

    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const bool live = amax >= own::kActFlush;
    const float id = live ? __fdiv_rn(127.0f, amax) : 0.0f;
    float r = p61_round_half_away(__fmul_rn(v, id));
    r = fminf(127.0f, fmaxf(-127.0f, r));
    const int q = static_cast<int>(r);
    int sq = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    std::uint32_t w = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int qq = __shfl_sync(0xffffffffu, q, 4 * (lane & 7) + k);
        w |= (static_cast<std::uint32_t>(qq) & 0xffu) << (8 * k);
    }
    std::uint8_t* dst = out + gw * 40;
    if (lane == 0) {
        const float d = live ? __fdiv_rn(amax, 127.0f) : 0.0f;
        reinterpret_cast<float*>(dst)[0] = d;
        reinterpret_cast<float*>(dst)[1] = __fmul_rn(d, __int2float_rn(sq));
    }
    if (lane < 8) reinterpret_cast<std::uint32_t*>(dst + 8)[lane] = w;
}

__global__ void __launch_bounds__(256)
k_sm61_bf16_to_f32(const std::uint16_t* __restrict__ src, float* __restrict__ dst, std::int64_t n) {
    const std::int64_t tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const bool al16 = ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
                      ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u);
    if (al16) {
        const std::int64_t n8 = n >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        float4* d4 = reinterpret_cast<float4*>(dst);
        for (std::int64_t i = tid; i < n8; i += stride) {
            const uint4 v = __ldg(s4 + i);
            d4[2 * i + 0] = make_float4(__uint_as_float((v.x & 0xFFFFu) << 16),
                                        __uint_as_float(v.x & 0xFFFF0000u),
                                        __uint_as_float((v.y & 0xFFFFu) << 16),
                                        __uint_as_float(v.y & 0xFFFF0000u));
            d4[2 * i + 1] = make_float4(__uint_as_float((v.z & 0xFFFFu) << 16),
                                        __uint_as_float(v.z & 0xFFFF0000u),
                                        __uint_as_float((v.w & 0xFFFFu) << 16),
                                        __uint_as_float(v.w & 0xFFFF0000u));
        }
        for (std::int64_t i = (n8 << 3) + tid; i < n; i += stride) {
            dst[i] = __uint_as_float(static_cast<std::uint32_t>(__ldg(src + i)) << 16);
        }
    } else {
        for (std::int64_t i = tid; i < n; i += stride) {
            dst[i] = __uint_as_float(static_cast<std::uint32_t>(__ldg(src + i)) << 16);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host-side device detection & dispatch helpers

bool icontains_p61(const char* hay, const char* needle) {
    if (!hay || !needle || !needle[0]) return false;
    for (const char* p = hay; *p; ++p) {
        std::size_t i = 0;
        for (; needle[i] && p[i]; ++i) {
            char a = p[i], b = needle[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) break;
        }
        if (needle[i] == '\0') return true;
    }
    return false;
}

struct DevCapP61 {
    bool init = false;
    int cc = 0;
    bool pascal_dp4a_ok = false;
};

DevCapP61 query_cap(int device) {
    static DevCapP61 cache[kMaxDevices];
    static std::mutex mu;
    if (device < 0) {
        if (cudaGetDevice(&device) != cudaSuccess) {
            cudaGetLastError();
            return {};
        }
    }
    if (device < 0 || device >= kMaxDevices) return {};
    std::lock_guard<std::mutex> lk(mu);
    DevCapP61& c = cache[device];
    if (!c.init) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            c.cc = prop.major * 10 + prop.minor;
            const bool is_turing_tc = (c.cc == 75) &&
                (icontains_p61(prop.name, "RTX 20") || icontains_p61(prop.name, "TITAN RTX") ||
                 icontains_p61(prop.name, "Quadro RTX") || icontains_p61(prop.name, "Tesla T"));
            // Strict sm_61 != sm_60 split: enable on sm_61/sm_62 and non-TC sm_75 (GTX 16xx), NEVER sm_60!
            c.pascal_dp4a_ok = (c.cc == 61 || c.cc == 62) || (c.cc == 75 && !is_turing_tc);
        } else {
            cudaGetLastError();
        }
        c.init = true;
    }
    return c;
}

int pick_cfg_p61(std::int64_t typical_rows, int cfg_override) {
    if (cfg_override >= 0 && cfg_override <= 2) return cfg_override;
    if (typical_rows <= 8) return 0;   // 32x8 Small-T warp-broadcast
    if (typical_rows <= 32) return 1;  // 64x32 Med-T 4x2
    return 2;                          // 64x64 Large-T 4x4
}

template <int TYPE>
bool launch_type_p61(const DevParams& dp, int cfg, int n_groups, cudaStream_t st) {
    const int bm = (cfg == 0) ? 32 : (cfg == 1 ? 64 : 128);
    const int bn = (cfg == 0) ? 8 : (cfg == 1 ? 32 : 64);
    const unsigned gx = static_cast<unsigned>((dp.w_rows + bm - 1) / bm);
    const unsigned gy = (dp.tiles != nullptr)
        ? static_cast<unsigned>(dp.n_tiles)
        : static_cast<unsigned>((dp.max_rows + bn - 1) / bn);
    const unsigned gz = (dp.tiles != nullptr) ? 1u : static_cast<unsigned>(n_groups);
    if (gx == 0 || gy == 0 || gz == 0 || gy > 65535u || gz > 65535u) return false;
    const dim3 grid(gx, gy, gz);
    if constexpr (TYPE == kTypeQ8_0) {
        if (cfg == 0) k_sm61_dp4a_q80_small<<<grid, 128, 0, st>>>(dp);
        else if (cfg == 1) k_sm61_dp4a_q80_tiled<64, 32, 128><<<grid, 128, 0, st>>>(dp);
        else k_sm61_dp4a_q80_tiled<128, 64, 256><<<grid, 256, 0, st>>>(dp);
    } else {
        if (cfg == 0) k_sm61_dp4a_small<TYPE><<<grid, 128, 0, st>>>(dp);
        else if (cfg == 1) k_sm61_dp4a_tiled<TYPE, 64, 32, 128><<<grid, 128, 0, st>>>(dp);
        else k_sm61_dp4a_tiled<TYPE, 128, 64, 256><<<grid, 256, 0, st>>>(dp);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return false;
    g_ctas_launched.fetch_add(static_cast<std::uint64_t>(gx) * gy * gz, std::memory_order_relaxed);
    return true;
}

bool validate_product_p61(const PascalDp4aProduct& p) {
    if (!pascal_dp4a_type_supported(p.type)) return false;
    if ((p.w == nullptr && p.w_ptrs == nullptr) || p.xq == nullptr || p.dst == nullptr) return false;
    if (p.n <= 0 || p.w_rows <= 0 || p.w_cols <= 0 || p.ld_dst < p.w_rows) return false;
    if (p.n > 1 && p.bounds == nullptr) return false;
    if (p.tiles != nullptr && p.n_tiles <= 0) return false;
    if (p.tiles == nullptr && p.max_rows <= 0) return false;
    if (p.w_cols % p61_block_elems(p.type) != 0) return false;
    if (p.w != nullptr && (reinterpret_cast<std::uintptr_t>(p.w) & 1u) != 0u) return false;
    if (p.w == nullptr && (p.w_ptr_byte_offset & 1u) != 0u) return false;
    if ((p.expert_bytes & 1u) != 0u) return false;
    if ((reinterpret_cast<std::uintptr_t>(p.xq) & 3u) != 0u) return false;
    return true;
}

}  // namespace

bool pascal_dp4a_device_supported(int device) {
    return query_cap(device).pascal_dp4a_ok;
}

bool pascal_dp4a_type_supported(int type) {
    return p61_block_bytes(type) > 0;
}

bool pascal_dp4a_can_run(const PascalDp4aProduct& p, int device) {
    return pascal_dp4a_device_supported(device) && validate_product_p61(p);
}

bool pascal_dp4a_run(const PascalDp4aProduct& p, void* stream, int cfg_override) {
    if (!validate_product_p61(p)) return false;
    DevParams dp{};
    dp.w = static_cast<const std::uint8_t*>(p.w);
    dp.w_ptrs = p.w_ptrs;
    dp.w_ptr_byte_offset = p.w_ptr_byte_offset;
    dp.w_rows = p.w_rows;
    dp.row_bytes = (p.w_cols / p61_block_elems(p.type)) * p61_block_bytes(p.type);
    dp.expert_bytes = p.expert_bytes;
    dp.kb_total = static_cast<int>(p.w_cols / 32);
    dp.xq = static_cast<const std::uint8_t*>(p.xq);
    dp.act_row_bytes = static_cast<std::int64_t>(own::act_row_bytes(p.w_cols));
    dp.xq_row_map = p.xq_row_map;
    dp.bounds = p.bounds;
    dp.ids = p.ids;
    dp.tiles = p.tiles;
    dp.n_tiles = p.n_tiles;
    dp.max_rows = p.max_rows;
    dp.dst = p.dst;
    dp.ld_dst = p.ld_dst;

    const std::int64_t typ = (p.opt_rows > 0) ? p.opt_rows : p.max_rows;
    const int cfg = pick_cfg_p61(typ, cfg_override);
    const auto st = static_cast<cudaStream_t>(stream);
    bool ok = false;
    switch (p.type) {
        case kTypeIQ2_XXS: ok = launch_type_p61<kTypeIQ2_XXS>(dp, cfg, p.n, st); break;
        case kTypeIQ2_S:   ok = launch_type_p61<kTypeIQ2_S>(dp, cfg, p.n, st); break;
        case kTypeQ2_K:    ok = launch_type_p61<kTypeQ2_K>(dp, cfg, p.n, st); break;
        case kTypeQ3_K:    ok = launch_type_p61<kTypeQ3_K>(dp, cfg, p.n, st); break;
        case kTypeQ4_K:    ok = launch_type_p61<kTypeQ4_K>(dp, cfg, p.n, st); break;
        case kTypeQ6_K:    ok = launch_type_p61<kTypeQ6_K>(dp, cfg, p.n, st); break;
        case kTypeQ8_0:    ok = launch_type_p61<kTypeQ8_0>(dp, cfg, p.n, st); break;
        default:           return false;
    }
    if (ok) g_moe_launches.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool pascal_dp4a_dense_q8(const void* w_q80, const void* xq, float* dst,
                          std::int64_t w_rows, std::int64_t w_cols, std::int64_t n_tok,
                          std::int64_t ld_dst, void* stream, int cfg_override) {
    if (!w_q80 || !xq || !dst || w_rows <= 0 || w_cols <= 0 || n_tok <= 0 || ld_dst < w_rows) return false;
    if ((w_cols & 31) != 0) return false;
    PascalDp4aProduct p{};
    p.w = w_q80;
    p.type = kTypeQ8_0;
    p.w_rows = w_rows;
    p.w_cols = w_cols;
    p.n = 1;
    p.xq = xq;
    p.max_rows = n_tok;
    p.opt_rows = n_tok;
    p.dst = dst;
    p.ld_dst = ld_dst;
    if (!pascal_dp4a_run(p, stream, cfg_override)) return false;
    g_dense_q8_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void pascal_dp4a_quantize_act(const float* x, const std::int32_t* ids, void* xq,
                              std::int64_t cols, std::int64_t ld, std::int64_t rows, void* stream) {
    if (!x || !xq || cols <= 0 || rows <= 0) return;
    const int nblk = static_cast<int>((cols + 31) / 32);
    const std::int64_t warps = rows * nblk;
    const std::int64_t blocks = (warps + 3) / 4;
    k_sm61_quantize_act<<<static_cast<unsigned>(blocks), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, ids, static_cast<std::uint8_t*>(xq), cols, ld, rows, nblk);
}

void pascal_bf16_to_f32(const std::uint16_t* src, float* dst, std::int64_t n, void* stream) {
    if (!src || !dst || n <= 0) return;
    const std::int64_t blocks = std::min<std::int64_t>((n + 255) / 256, 65535);
    k_sm61_bf16_to_f32<<<static_cast<unsigned>(blocks), 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, n);
}

bool pascal_bf16_dense_sgemm(void* cublas_handle, const std::uint16_t* w_bf16, const float* x_f32,
                             float* y_f32, std::int64_t n_in, std::int64_t n_out, std::int64_t n_tok,
                             float* w_f32_scratch, std::int64_t scratch_floats, void* stream) {
    if (!cublas_handle || !w_bf16 || !x_f32 || !y_f32 || !w_f32_scratch) return false;
    if (n_in <= 0 || n_out <= 0 || n_tok <= 0 || scratch_floats < n_in) return false;
    auto blas = static_cast<cublasHandle_t>(cublas_handle);
    const auto st = static_cast<cudaStream_t>(stream);
    if (cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) return false;
    const std::int64_t tn_max = std::min<std::int64_t>(n_out, std::max<std::int64_t>(1, scratch_floats / n_in));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (std::int64_t o0 = 0; o0 < n_out; o0 += tn_max) {
        const std::int64_t tn = std::min<std::int64_t>(tn_max, n_out - o0);
        pascal_bf16_to_f32(w_bf16 + o0 * n_in, w_f32_scratch, tn * n_in, stream);
        // Column-major CUBLAS: Y_cm[n_out, n_tok] = W_cm^T[n_out, n_in] * X_cm[n_in, n_tok]
        const cublasStatus_t rc = cublasSgemm(
            blas, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(tn), static_cast<int>(n_tok), static_cast<int>(n_in),
            &alpha,
            w_f32_scratch, static_cast<int>(n_in),
            x_f32, static_cast<int>(n_in),
            &beta,
            y_f32 + o0, static_cast<int>(n_out));
        if (rc != CUBLAS_STATUS_SUCCESS) return false;
    }
    g_bf16_sgemm_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool pascal_bf16_batched_sgemm(void* cublas_handle, const std::uint16_t* w_bf16, std::int64_t w_stride_elems,
                               const float* x_f32, std::int64_t x_stride_elems,
                               float* y_f32, std::int64_t y_stride_elems,
                               std::int64_t n_in, std::int64_t n_out, std::int64_t n_tok, int n_groups,
                               float* w_f32_scratch, std::int64_t scratch_floats, void* stream) {
    if (!cublas_handle || !w_bf16 || !x_f32 || !y_f32 || !w_f32_scratch) return false;
    if (n_in <= 0 || n_out <= 0 || n_tok <= 0 || n_groups <= 0) return false;
    const std::int64_t mat_elems = n_out * n_in;
    if (scratch_floats < mat_elems) return false;
    auto blas = static_cast<cublasHandle_t>(cublas_handle);
    const auto st = static_cast<cudaStream_t>(stream);
    if (cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) return false;
    const int grp_batch = std::min<int>(n_groups, static_cast<int>(scratch_floats / mat_elems));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (int g0 = 0; g0 < n_groups; g0 += grp_batch) {
        const int ng = std::min<int>(grp_batch, n_groups - g0);
        if (w_stride_elems == mat_elems) {
            pascal_bf16_to_f32(w_bf16 + static_cast<std::int64_t>(g0) * w_stride_elems,
                               w_f32_scratch, static_cast<std::int64_t>(ng) * mat_elems, stream);
        } else {
            for (int g = 0; g < ng; ++g) {
                pascal_bf16_to_f32(w_bf16 + static_cast<std::int64_t>(g0 + g) * w_stride_elems,
                                   w_f32_scratch + static_cast<std::int64_t>(g) * mat_elems, mat_elems, stream);
            }
        }
        const cublasStatus_t rc = cublasSgemmStridedBatched(
            blas, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(n_out), static_cast<int>(n_tok), static_cast<int>(n_in),
            &alpha,
            w_f32_scratch, static_cast<int>(n_in), static_cast<long long>(mat_elems),
            x_f32 + static_cast<std::int64_t>(g0) * x_stride_elems, static_cast<int>(n_in),
            static_cast<long long>(x_stride_elems),
            &beta,
            y_f32 + static_cast<std::int64_t>(g0) * y_stride_elems, static_cast<int>(n_out),
            static_cast<long long>(y_stride_elems),
            ng);
        if (rc != CUBLAS_STATUS_SUCCESS) return false;
    }
    g_bf16_sgemm_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
}

PascalDp4aMoeStats pascal_dp4a_moe_stats() {
    PascalDp4aMoeStats s;
    s.moe_launches = g_moe_launches.load(std::memory_order_relaxed);
    s.dense_q8_launches = g_dense_q8_launches.load(std::memory_order_relaxed);
    s.bf16_sgemm_launches = g_bf16_sgemm_launches.load(std::memory_order_relaxed);
    s.ctas_launched = g_ctas_launched.load(std::memory_order_relaxed);
    return s;
}

void pascal_dp4a_moe_reset_stats() {
    g_moe_launches.store(0, std::memory_order_relaxed);
    g_dense_q8_launches.store(0, std::memory_order_relaxed);
    g_bf16_sgemm_launches.store(0, std::memory_order_relaxed);
    g_ctas_launched.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::pgemm
