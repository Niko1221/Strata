// src/ling32/ling32_moe_tc.cu - routed experts for batches of tokens (prefill chunks, verify batches): the (token, expert) pairs are grouped by expert so that
// each expert slab is read once per batch, and the S_K weights are decoded to fp16 tiles for the tensor cores (wmma 16x16x16, fp32 accumulate).
// The per-pair kernels in ling32_layers.cu stay the path for single-token decode.  A null slab address (an expert the store does not hold) writes nothing.
#include "ling32_dev.cuh"

#include <cuda_fp16.h>
#if !defined(STRATA_USE_HIP)
#include <mma.h>
#endif

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {

namespace {

using namespace dev;

constexpr int kTn = 16;      // tokens per tile (one wmma n-fragment)
constexpr int kTm = 64;      // weight rows per block (4 warps x 16)
constexpr int kLd = 72;
constexpr int kCl = kTm + 4;
constexpr size_t kMoeSmem = 2 * Stage<8>::kBytes + (kTm + 3 * kTn) * kLd * 2 + 16 * 4;   // the largest case: three activation terms   // two S8_K stages (the largest) + the fp16 weight and activation tiles
static_assert(2 * Stage<4>::kBytes >= kTn * kCl * 4, "epilogue tile fits the staging area");
// CUDA: tiles of TN pairs of one expert (16, 32 or 64): the decode of a weight tile is amortised over more tokens; the tile width follows the pairs per expert of the batch.
// The staging area also holds the epilogue tile [TN][kCl] floats: S4 stages give 2 * 8576 B, so TN = 64 needs the S8-sized area (always allocated).
// shared memory of a tile: two weight stages of the LARGEST code the model's routed experts use (g_moe_max_code, 8 until the model says otherwise: Stage<4..8>), the fp16 weight tile and two activation terms (hi, lo; the 3-term mode a third);
// the epilogue tile [TN][kCl] floats reuses the beginning of it.  With codes up to 6 a TN = 16 / 32 tile needs ~40 / 44 KiB, so two blocks share an SM.
static std::atomic<int> g_moe_max_code{8};
static size_t moe_stage_bytes(int code) { return code == 2 ? Stage<2>::kBytes : code == 3 ? Stage<3>::kBytes : code <= 4 ? Stage<4>::kBytes : code == 5 ? Stage<5>::kBytes : code == 6 ? Stage<6>::kBytes : Stage<8>::kBytes; }
template <int TN>
static size_t moe_smem_bytes(int code, int mode, bool one) { return (one ? 1 : 2) * moe_stage_bytes(code) + (kTm + ((mode & 1) ? 3 : 2) * TN) * kLd * 2 + TN * 4 + volta_extra_smem(); }   // + the per-warp accumulator tiles of the sm_70 WMMA step
static int tn_for(int P, int n_exp) {
#if defined(STRATA_USE_HIP)
    (void)P; (void)n_exp;
    return g_w2_etn >= 2 ? 32 : 16;
#else
    const int avg = P / std::max(1, n_exp);
    return avg >= 24 ? 32 : 16;   // 64 is built but no faster than 32 once two 32-wide blocks share an SM
#endif
}

// grouping of the P = tokens * top_k pairs by expert; tiles of up to kTn pairs of one expert
__global__ void __launch_bounds__(1024) moe_route_kernel(const int* __restrict__ idx, int P, int n_exp, int* __restrict__ perm, int* __restrict__ exp_start, int* __restrict__ exp_cnt,
                                                         int* __restrict__ tile_e, int* __restrict__ tile_j, int* __restrict__ ntiles, int tn) {
    __shared__ int cnt[1024], start[1024], tstart[1024], fill[1024];
    const int t = threadIdx.x;
    if (t < n_exp) { cnt[t] = 0; fill[t] = 0; }
    __syncthreads();
    for (int p = t; p < P; p += blockDim.x) {
        const int e = idx[p];
        if (e >= 0 && e < n_exp) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (t == 0) {
        int a = 0, b = 0;
        for (int e = 0; e < n_exp; ++e) {
            start[e] = a;
            tstart[e] = b;
            a += cnt[e];
            b += (cnt[e] + tn - 1) / tn;
        }
        ntiles[0] = b;
    }
    __syncthreads();
    if (t < n_exp) {
        exp_start[t] = start[t];
        exp_cnt[t] = cnt[t];
        const int nt = (cnt[t] + tn - 1) / tn;
        for (int j = 0; j < nt; ++j) { tile_e[tstart[t] + j] = t; tile_j[tstart[t] + j] = j; }
    }
    for (int p = t; p < P; p += blockDim.x) {
        const int e = idx[p];
        if (e >= 0 && e < n_exp) perm[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
}

#if !defined(STRATA_USE_HIP)   // the CUDA kernels (PTX mma); AMD uses ling32_wmma2.inc
template <int CODE, bool DN, int MODE, int TN, bool ONE>
__device__ __forceinline__ void tile_body(const uint8_t* wbase, int rows, int K, const float* __restrict__ x, float* __restrict__ out, const int* pairs, int nt, int top_k, int row0, uint8_t* smem) {
    constexpr int SB = Stage<CODE>::kBytes;
    constexpr bool kOne = ONE;   // one weight stage: three blocks of a TN = 32 tile fit the 100 KB of an SM (two stages: two); the launcher picks by the measured occupancy (prefer_one_stage)
    constexpr int NST = kOne ? 1 : Stage<CODE>::kStages;
    uint8_t* stg[2] = {smem, smem + (NST - 1) * SB};
    __half* Ws = reinterpret_cast<__half*>(smem + NST * SB);
    __half* Xh = Ws + kTm * kLd;
    __half* Xl = Xh + TN * kLd;
    __half* Xm = Xl + TN * kLd;
    float* Sx = reinterpret_cast<float*>(Xm + ((MODE & 1) ? TN * kLd : 0));   // per token: the inverse power-of-two scale of the current group
    float* Cb = reinterpret_cast<float*>(smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = tid >> 1, half_ = (tid & 1) * 32;
    const bool row_ok = row0 + wr < rows;
    const int grow = row_ok ? row0 + wr : row0;
    const int nsb = K >> 8;
    constexpr int TQ = TN / 16;   // token groups of 16 per thread block pass
    const int tk0 = tid >> 3, kk = (tid & 7) * 8;
    bool t_ok[TQ];
    int xrow[TQ];
#pragma unroll
    for (int q = 0; q < TQ; ++q) {
        t_ok[q] = tk0 + 16 * q < nt;
        xrow[q] = t_ok[q] ? (DN ? pairs[tk0 + 16 * q] : pairs[tk0 + 16 * q] / top_k) : 0;
    }
    const int gq = lane >> 2, tq = lane & 3;
    const int rA = warp * 16 + gq, rB = rA + 8;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    float tot[TN / 8][4];
#pragma unroll
    for (int j = 0; j < TN / 8; ++j) tot[j][0] = tot[j][1] = tot[j][2] = tot[j][3] = 0.0f;
    float4 xc[TQ][2], xn[TQ][2];
    auto fetch_x = [&](int gi, float4 (&xv)[TQ][2]) {
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            if (t_ok[q]) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(xrow[q]) * K + gi * 64 + kk);
                xv[q][0] = xp[0];
                xv[q][1] = xp[1];
            } else {
                xv[q][0] = xv[q][1] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    stage_issue<CODE>(stg[0], wbase, row0, rows, nsb, 0, tid);
    cp_async_commit();
    fetch_x(0, xc);
    for (int sb = 0; sb < nsb; ++sb) {
        if (!kOne && sb + 1 < nsb) {
            stage_issue<CODE>(stg[(sb + 1) & 1], wbase, row0, rows, nsb, sb + 1, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            if (kOne && sb > 0) {   // the single stage is free again: the last group of the previous superblock ended with a __syncthreads after its last read of it
                stage_issue<CODE>(stg[0], wbase, row0, rows, nsb, sb, tid);
                cp_async_commit();
            }
            cp_async_wait<0>();
        }
        __syncthreads();
        const uint8_t* blk = stage_row<CODE>(stg[sb & 1], wbase, grow, wr, nsb, sb);
        const uint8_t* blkA = stage_row<CODE>(stg[sb & 1], wbase, row0 + rA < rows ? row0 + rA : row0, rA, nsb, sb);
        const uint8_t* blkB = stage_row<CODE>(stg[sb & 1], wbase, row0 + rB < rows ? row0 + rB : row0, rB, nsb, sb);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(blkA[0] | (blkA[1] << 8))));
        const float DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(blkB[0] | (blkB[1] << 8))));
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1, xn);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kLd + half_);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w[2];
                load_w8<CODE>(blk + 6, g * 64 + half_ + c * 8, w);
                wd[c] = decode8_int<CODE>(w);
            }
#pragma unroll
            for (int q = 0; q < TQ; ++q) {
                const int tk = tk0 + 16 * q;
                float am = 0.0f;
                const float vv[8] = {xc[q][0].x, xc[q][0].y, xc[q][0].z, xc[q][0].w, xc[q][1].x, xc[q][1].y, xc[q][1].z, xc[q][1].w};
#pragma unroll
                for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(vv[j]));
#pragma unroll
                for (int m = 4; m >= 1; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, m, 8));
                float sc, isc;
                group_pow2(am, sc, isc);
                if ((tid & 7) == 0) Sx[tk] = isc;
                uint2 hi0, mid0, lo0, hi1, mid1, lo1;
                split_x4<(MODE & 1) != 0>(make_float4(xc[q][0].x * sc, xc[q][0].y * sc, xc[q][0].z * sc, xc[q][0].w * sc), hi0, mid0, lo0);
                split_x4<(MODE & 1) != 0>(make_float4(xc[q][1].x * sc, xc[q][1].y * sc, xc[q][1].z * sc, xc[q][1].w * sc), hi1, mid1, lo1);
                *reinterpret_cast<uint4*>(Xh + tk * kLd + kk) = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
                *reinterpret_cast<uint4*>(Xl + tk * kLd + kk) = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
                if (MODE & 1) *reinterpret_cast<uint4*>(Xm + tk * kLd + kk) = make_uint4(mid0.x, mid0.y, mid1.x, mid1.y);
            }
            __syncthreads();
            float cg[TN / 8][4];
#if defined(L32_VOLTA_PATH)   // sm_70: WMMA group step (ling32_dev.cuh); the fresh-accumulator mode (MODE & 2) is not modelled there
            volta_group_step<MODE, TN / 16>(Ws + warp * 16 * kLd, Xh, Xl, Xm, kLd, Sx + TN + warp * 16 * kVoltaCwLd, lane, cg);
#else
#pragma unroll
            for (int j = 0; j < TN / 8; ++j) cg[j][0] = cg[j][1] = cg[j][2] = cg[j][3] = 0.0f;
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t a[4];
                ldsm_x4(a, Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kLd + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int q = 0; q < TN / 16; ++q) {
                    uint32_t bh[4], bl[4], bm[4];
                    const int off = (q * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kLd + k16 * 16 + ((lane >> 3) & 1) * 8;
                    ldsm_x4(bh, Xh + off);
                    ldsm_x4(bl, Xl + off);
                    if (MODE & 1) ldsm_x4(bm, Xm + off);
                    float cz[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
                    float (&c0)[4] = (MODE & 2) ? cz[0] : cg[2 * q];
                    float (&c1)[4] = (MODE & 2) ? cz[1] : cg[2 * q + 1];
                    mma16816(c0, a, bh[0], bh[1]);
                    mma16816(c1, a, bh[2], bh[3]);
                    if (MODE & 1) {
                        mma16816(c0, a, bm[0], bm[1]);
                        mma16816(c1, a, bm[2], bm[3]);
                    }
                    mma16816(c0, a, bl[0], bl[1]);
                    mma16816(c1, a, bl[2], bl[3]);
                    if (MODE & 2) {
#pragma unroll
                        for (int j = 0; j < 2; ++j) { cg[2 * q + j][0] += cz[j][0]; cg[2 * q + j][1] += cz[j][1]; cg[2 * q + j][2] += cz[j][2]; cg[2 * q + j][3] += cz[j][3]; }
                    }
                }
            }
#endif
            const float effA = okA ? group_scale<CODE>(blkA, DhA, g) : 0.0f, effB = okB ? group_scale<CODE>(blkB, DhB, g) : 0.0f;
#pragma unroll
            for (int j = 0; j < TN / 8; ++j) {
                const float c0 = Sx[j * 8 + 2 * tq], c1 = Sx[j * 8 + 2 * tq + 1];
                tot[j][0] += (effA * c0) * cg[j][0];
                tot[j][1] += (effA * c1) * cg[j][1];
                tot[j][2] += (effB * c0) * cg[j][2];
                tot[j][3] += (effB * c1) * cg[j][3];
            }
            __syncthreads();
#pragma unroll
            for (int q = 0; q < TQ; ++q) { xc[q][0] = xn[q][0]; xc[q][1] = xn[q][1]; }
        }
    }
#pragma unroll
    for (int j = 0; j < TN / 8; ++j) {
        Cb[(j * 8 + 2 * tq) * kCl + rA] = tot[j][0];
        Cb[(j * 8 + 2 * tq + 1) * kCl + rA] = tot[j][1];
        Cb[(j * 8 + 2 * tq) * kCl + rB] = tot[j][2];
        Cb[(j * 8 + 2 * tq + 1) * kCl + rB] = tot[j][3];
    }
    __syncthreads();
    for (int i = tid; i < TN * kTm; i += 128) {
        const int c = i / kTm, r = i % kTm;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pairs[c]) * rows + row0 + r] = Cb[c * kCl + r];
    }
}

template <bool DN, int MODE, int TN, bool ONE>
__global__ void __launch_bounds__(128) moe_tc_kernel(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                     const int* __restrict__ perm, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, const int* __restrict__ tile_e,
                                                     const int* __restrict__ tile_j, const int* __restrict__ ntiles, int top_k, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int cls) {
    const int t = blockIdx.y;
    if (t >= ntiles[0]) return;
    const int e = tile_e[t], j = tile_j[t];
    const ExpertDesc d = desc[layer_base + e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    const int first = exp_start[e] + j * TN, nt = min(TN, exp_cnt[e] - j * TN);
    const uint8_t* wbase = slab + (DN ? d.dn_off : rows);   // gate/up rows follow the S_xd vector (rows = 2I bytes of fp16 I)
    const int code = DN ? d.dn_code : d.gu_code;
    if ((cls == 0 && code > 6) || (cls == 1 && code <= 6)) return;   // cls 0: the experts of codes S4..S6 (small stages), 1: S8 (large stages), 2: all
    const int row0 = blockIdx.x * kTm;
    extern __shared__ __align__(128) uint8_t smem[];
    switch (code) {
    case 2: tile_body<2, DN, MODE, TN, ONE>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    case 3: tile_body<3, DN, MODE, TN, ONE>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    case 4: tile_body<4, DN, MODE, TN, ONE>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    case 5: tile_body<5, DN, MODE, TN, ONE>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    case 6: tile_body<6, DN, MODE, TN, ONE>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    default: tile_body<8, DN, MODE, TN, ONE>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    }
}

#endif   // !STRATA_USE_HIP

#if defined(STRATA_USE_HIP)
#define W2_SUNROLL 2
#include "ling32_wmma2.inc"
#endif

}  // namespace

static int tiles_for(const MoeTcWork& w, int P) { return std::min(w.max_tiles, (P + kTn - 1) / kTn + w.n_exp); }

bool moe_tc_alloc(MoeTcWork& w, int max_pairs, int n_exp) {
    w.max_tiles = (max_pairs + kTn - 1) / kTn + n_exp;
    w.n_exp = n_exp;
    return cudaMalloc(reinterpret_cast<void**>(&w.perm), size_t(max_pairs) * 4) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&w.tile_e), size_t(w.max_tiles) * 4) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&w.tile_j), size_t(w.max_tiles) * 4) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&w.exp_start), size_t(n_exp) * 4) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&w.exp_cnt), size_t(n_exp) * 4) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&w.ntiles), 4) == cudaSuccess;
}

void moe_tc_free(MoeTcWork& w) {
    for (int* p : {w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles})
        if (p) cudaFree(p);
    w = MoeTcWork{};
}

void set_moe_max_code(int code) { g_moe_max_code.store(code < 4 ? 4 : code > 8 ? 8 : code); }

void moe_tc_route(const MoeTcWork& w, const int* idx, int P, cudaStream_t s) {
    moe_route_kernel<<<1, 1024, 0, s>>>(idx, P, w.n_exp, w.perm, w.exp_start, w.exp_cnt, w.tile_e, w.tile_j, w.ntiles, tn_for(P, w.n_exp));
}

template <bool DN, int MODE>
static void launch_moe_tc(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out, cudaStream_t s, bool low_codes) {
#if defined(STRATA_USE_HIP)
    {
        size_t dl, dm;
        const __half* xh = static_cast<const __half*>(w2_split_acts(x, static_cast<size_t>(DN ? P : P / top_k), K, MODE, s, &dl, &dm));
        const dim3 grid((rows + kW2Rows * kW2Waves - 1) / (kW2Rows * kW2Waves), tiles_for(w, P));
#define L32_W2_LAUNCH(C, E) moe_w2_kernel<DN, MODE, C, E><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.exp_start, w.exp_cnt, w.tile_e, w.tile_j, w.ntiles, top_k, rows, K, xh, dl, dm, out)
        if (g_w2_etn >= 2) {   // tiles of 32 pairs: an expert slab is decoded once per 32 pairs instead of once per 16
            if (low_codes) {   // the MTP layer: its 2 / 3-bit experts (the blocks of the other codes leave at once)
                L32_W2_LAUNCH(2, 2);
                L32_W2_LAUNCH(3, 2);
            }
            L32_W2_LAUNCH(4, 2);
            L32_W2_LAUNCH(5, 2);
            L32_W2_LAUNCH(6, 2);
            L32_W2_LAUNCH(8, 2);
        } else {
            if (low_codes) {
                L32_W2_LAUNCH(2, 1);
                L32_W2_LAUNCH(3, 1);
            }
            L32_W2_LAUNCH(4, 1);
            L32_W2_LAUNCH(5, 1);
            L32_W2_LAUNCH(6, 1);
            L32_W2_LAUNCH(8, 1);
        }
#undef L32_W2_LAUNCH
        return;
    }
#else
    static std::atomic<unsigned> attr_done[3][2] = {{{0}, {0}}, {{0}, {0}}, {{0}, {0}}};   // one bit per device, tile width and stage variant: the attribute is per device
    static std::atomic<int> pick[3][16] = {};   // per tile width and device: 0 unknown, 1 two stages, 2 one stage (prefer_one_stage)
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    const int tn = tn_for(P, w.n_exp), ti = tn == 64 ? 2 : tn == 32 ? 1 : 0;
    const int mc = g_moe_max_code.load();
    // the few S8_K experts (1 % of the matrices of SQ-96) would force the large stages on every block: two passes, the S4..S6 experts with the small shared memory (more blocks per SM), then the S8 ones
    auto go = [&](auto kern2, auto kern1, auto smem_of) {
        const int pc = mc >= 8 ? 6 : mc;   // the stage choice is made for the bulk class
        if (!pick[ti][dev].load()) pick[ti][dev].store(prefer_one_stage(kern2, smem_of(pc, false), kern1, smem_of(pc, true), 128) ? 2 : 1);
        const bool one = pick[ti][dev].load() == 2;
        if (!(attr_done[ti][one ? 1 : 0].load() & (1u << dev))) {
            if (one) set_dyn_smem(kern1, smem_of(8, true), 0, "moe_tc_kernel"); else set_dyn_smem(kern2, smem_of(8, false), 0, "moe_tc_kernel");
            attr_done[ti][one ? 1 : 0].fetch_or(1u << dev);
        }
        const dim3 grid((rows + kTm - 1) / kTm, tiles_for(w, P));
        auto run = [&](int cls, int code) {
            if (one) kern1<<<grid, 128, smem_of(code, true), s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.exp_start, w.exp_cnt, w.tile_e, w.tile_j, w.ntiles, top_k, rows, K, x, out, cls);
            else kern2<<<grid, 128, smem_of(code, false), s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.exp_start, w.exp_cnt, w.tile_e, w.tile_j, w.ntiles, top_k, rows, K, x, out, cls);
        };
        if (mc >= 8) { run(0, 6); run(1, 8); }
        else run(2, mc);
    };
    if (tn == 64) go(moe_tc_kernel<DN, MODE, 64, false>, moe_tc_kernel<DN, MODE, 64, true>, [](int code, bool one) { return moe_smem_bytes<64>(code, MODE, one); });
    else if (tn == 32) go(moe_tc_kernel<DN, MODE, 32, false>, moe_tc_kernel<DN, MODE, 32, true>, [](int code, bool one) { return moe_smem_bytes<32>(code, MODE, one); });
    else go(moe_tc_kernel<DN, MODE, 16, false>, moe_tc_kernel<DN, MODE, 16, true>, [](int code, bool one) { return moe_smem_bytes<16>(code, MODE, one); });
#endif
}

template <bool DN>
static void launch_moe_mode(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out, cudaStream_t s, bool low_codes) {
    switch (g_tc_mode & 3) {
    case 1: launch_moe_tc<DN, 1>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s, low_codes); break;
    case 2: launch_moe_tc<DN, 2>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s, low_codes); break;
    case 3: launch_moe_tc<DN, 3>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s, low_codes); break;
    default: launch_moe_tc<DN, 0>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s, low_codes); break;
    }
}

void moe_tc_gu(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, cudaStream_t s, bool low_codes) {
    launch_moe_mode<false>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, x, gu, s, low_codes);
}

void moe_tc_dn(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, cudaStream_t s, bool low_codes) {
    launch_moe_mode<true>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, act, ye, s, low_codes);
}

}  // namespace strata::ling32::gpu
