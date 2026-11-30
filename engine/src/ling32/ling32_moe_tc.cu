// src/ling32/ling32_moe_tc.cu - routed experts for batches of tokens (prefill chunks, verify batches): the (token, expert) pairs are grouped by expert so that
// each expert slab is read once per batch, and the S_K weights are decoded to fp16 tiles for the tensor cores (wmma 16x16x16, fp32 accumulate).
// The per-pair kernels in ling32_layers.cu stay the path for single-token decode.  A null slab address (an expert the store does not hold) writes nothing.
#include "ling32_dev.cuh"

#include <cuda_fp16.h>
#if !defined(STRATA_USE_HIP)
#include <mma.h>
#endif

#include <algorithm>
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
constexpr size_t kMoeSmem = Stage<8>::kStages * Stage<8>::kBytes + (kTm + 3 * kTn) * kLd * 2;   // the largest case: three activation terms   // the S8_K stages (the largest) + the fp16 weight and activation tiles
#if defined(STRATA_USE_HIP)
static_assert(Stage<4>::kStages * Stage<4>::kBytes + kTm * kLd * 2 >= kTn * kCl * 4, "epilogue tile fits the staging + tile area");
#else
static_assert(2 * Stage<4>::kBytes >= kTn * kCl * 4, "epilogue tile fits the staging area");
#endif

// grouping of the P = tokens * top_k pairs by expert; tiles of up to kTn pairs of one expert
__global__ void __launch_bounds__(1024) moe_route_kernel(const int* __restrict__ idx, int P, int n_exp, int* __restrict__ perm, int* __restrict__ exp_start, int* __restrict__ exp_cnt,
                                                         int* __restrict__ tile_e, int* __restrict__ tile_j, int* __restrict__ ntiles) {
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
            b += (cnt[e] + kTn - 1) / kTn;
        }
        ntiles[0] = b;
    }
    __syncthreads();
    if (t < n_exp) {
        exp_start[t] = start[t];
        exp_cnt[t] = cnt[t];
        const int nt = (cnt[t] + kTn - 1) / kTn;
        for (int j = 0; j < nt; ++j) { tile_e[tstart[t] + j] = t; tile_j[tstart[t] + j] = j; }
    }
    for (int p = t; p < P; p += blockDim.x) {
        const int e = idx[p];
        if (e >= 0 && e < n_exp) perm[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
}

template <int CODE, bool DN, int MODE>
__device__ __forceinline__ void tile_body(const uint8_t* wbase, int rows, int K, const float* __restrict__ x, float* __restrict__ out, const int* pairs, int nt, int top_k, int row0, uint8_t* smem) {
    constexpr int SB = Stage<CODE>::kBytes;
    constexpr int NST = Stage<CODE>::kStages;
    uint8_t* stg[2] = {smem, smem + (NST - 1) * SB};
    __half* Ws = reinterpret_cast<__half*>(smem + NST * SB);
    __half* Xh = Ws + kTm * kLd;
    __half* Xl = Xh + kTn * kLd;
    __half* Xm = Xl + kTn * kLd;
    float* Cb = reinterpret_cast<float*>(smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = tid >> 1, half_ = (tid & 1) * 32;
    const bool row_ok = row0 + wr < rows;
    const int grow = row_ok ? row0 + wr : row0;
    const int nsb = K >> 8;
    const int tk = tid >> 3, kk = (tid & 7) * 8;
    const bool t_ok = tk < nt;
    const int xrow = t_ok ? (DN ? pairs[tk] : pairs[tk] / top_k) : 0;
#if defined(STRATA_USE_HIP)
    wacc_t tot = wacc_t{0, 0, 0, 0, 0, 0, 0, 0};   // 16 tokens (columns) x this warp's 16 weight rows; element i = row warp * 16 + wmma_row_of(i)
#else
    const int gq = lane >> 2, tq = lane & 3;
    const int rA = warp * 16 + gq, rB = rA + 8;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    float tot[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) tot[j][0] = tot[j][1] = tot[j][2] = tot[j][3] = 0.0f;
#endif
    float4 xc[2], xn[2];
    auto fetch_x = [&](int gi, float4 (&xv)[2]) {
        if (t_ok) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(xrow) * K + gi * 64 + kk);
            xv[0] = xp[0];
            xv[1] = xp[1];
        } else {
            xv[0] = xv[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
#if !defined(STRATA_USE_HIP)
    stage_issue<CODE>(stg[0], wbase, row0, rows, nsb, 0, tid);
    cp_async_commit();
#endif
    fetch_x(0, xc);
    for (int sb = 0; sb < nsb; ++sb) {
#if defined(STRATA_USE_HIP)
        stage_issue<CODE>(stg[0], wbase, row0, rows, nsb, sb, tid);
#else
        if (sb + 1 < nsb) {
            stage_issue<CODE>(stg[(sb + 1) & 1], wbase, row0, rows, nsb, sb + 1, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
#endif
        __syncthreads();
        const uint8_t* blk = stage_row<CODE>(stg[sb & 1], wbase, grow, wr, nsb, sb);
#if defined(STRATA_USE_HIP)
        const uint8_t* blkR[8];
        float DhR[8];
        bool okR[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = warp * 16 + wmma_row_of(i, lane);
            okR[i] = row0 + r < rows;
            blkR[i] = stage_row<CODE>(stg[sb & 1], wbase, okR[i] ? row0 + r : row0, r, nsb, sb);
            DhR[i] = __half2float(__ushort_as_half(static_cast<unsigned short>(blkR[i][0] | (blkR[i][1] << 8))));
        }
#else
        const uint8_t* blkA = stage_row<CODE>(stg[sb & 1], wbase, row0 + rA < rows ? row0 + rA : row0, rA, nsb, sb);
        const uint8_t* blkB = stage_row<CODE>(stg[sb & 1], wbase, row0 + rB < rows ? row0 + rB : row0, rB, nsb, sb);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(blkA[0] | (blkA[1] << 8))));
        const float DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(blkB[0] | (blkB[1] << 8))));
#endif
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
            {
                uint2 hi0, mid0, lo0, hi1, mid1, lo1;
                split_x4<(MODE & 1) != 0>(xc[0], hi0, mid0, lo0);
                split_x4<(MODE & 1) != 0>(xc[1], hi1, mid1, lo1);
                *reinterpret_cast<uint4*>(Xh + tk * kLd + kk) = make_uint4(hi0.x, hi0.y, hi1.x, hi1.y);
                *reinterpret_cast<uint4*>(Xl + tk * kLd + kk) = make_uint4(lo0.x, lo0.y, lo1.x, lo1.y);
                if (MODE & 1) *reinterpret_cast<uint4*>(Xm + tk * kLd + kk) = make_uint4(mid0.x, mid0.y, mid1.x, mid1.y);
            }
            __syncthreads();
#if defined(STRATA_USE_HIP)
            wacc_t cg = wacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const wfrag_t a = wmma_load(Ws + (warp * 16 + (lane & 15)) * kLd + k16 * 16, lane);
                const int off = (lane & 15) * kLd + k16 * 16;
                wacc_t c = (MODE & 2) ? wacc_t{0, 0, 0, 0, 0, 0, 0, 0} : cg;
                c = wmma_f16(a, wmma_load(Xh + off, lane), c);
                if (MODE & 1) c = wmma_f16(a, wmma_load(Xm + off, lane), c);
                c = wmma_f16(a, wmma_load(Xl + off, lane), c);
                cg = (MODE & 2) ? cg + c : c;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[i] += (okR[i] ? group_scale<CODE>(blkR[i], DhR[i], g) : 0.0f) * cg[i];
#else
            float cg[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) cg[j][0] = cg[j][1] = cg[j][2] = cg[j][3] = 0.0f;
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t a[4], bh[4], bl[4], bm[4];
                ldsm_x4(a, Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kLd + k16 * 16 + (lane >> 4) * 8);
                const int off = (((lane >> 4) & 1) * 8 + (lane & 7)) * kLd + k16 * 16 + ((lane >> 3) & 1) * 8;
                ldsm_x4(bh, Xh + off);
                ldsm_x4(bl, Xl + off);
                if (MODE & 1) ldsm_x4(bm, Xm + off);
                float cz[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
                float (&c0)[4] = (MODE & 2) ? cz[0] : cg[0];
                float (&c1)[4] = (MODE & 2) ? cz[1] : cg[1];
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
                    for (int j = 0; j < 2; ++j) { cg[j][0] += cz[j][0]; cg[j][1] += cz[j][1]; cg[j][2] += cz[j][2]; cg[j][3] += cz[j][3]; }
                }
            }
            const float effA = okA ? group_scale<CODE>(blkA, DhA, g) : 0.0f, effB = okB ? group_scale<CODE>(blkB, DhB, g) : 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                tot[j][0] += effA * cg[j][0];
                tot[j][1] += effA * cg[j][1];
                tot[j][2] += effB * cg[j][2];
                tot[j][3] += effB * cg[j][3];
            }
#endif
            __syncthreads();
            xc[0] = xn[0];
            xc[1] = xn[1];
        }
    }
#if defined(STRATA_USE_HIP)
    Cb = reinterpret_cast<float*>(smem + NST * SB);   // over the weight / activation tiles
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) Cb[(lane & 15) * kCl + warp * 16 + wmma_row_of(i, lane)] = tot[i];
#else
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        Cb[(j * 8 + 2 * tq) * kCl + rA] = tot[j][0];
        Cb[(j * 8 + 2 * tq + 1) * kCl + rA] = tot[j][1];
        Cb[(j * 8 + 2 * tq) * kCl + rB] = tot[j][2];
        Cb[(j * 8 + 2 * tq + 1) * kCl + rB] = tot[j][3];
    }
#endif
    __syncthreads();
    for (int i = tid; i < kTn * kTm; i += 128) {
        const int c = i / kTm, r = i % kTm;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pairs[c]) * rows + row0 + r] = Cb[c * kCl + r];
    }
}

template <bool DN, int MODE>
__global__ void __launch_bounds__(128) moe_tc_kernel(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                     const int* __restrict__ perm, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt, const int* __restrict__ tile_e,
                                                     const int* __restrict__ tile_j, const int* __restrict__ ntiles, int top_k, int rows, int K, const float* __restrict__ x, float* __restrict__ out) {
    const int t = blockIdx.y;
    if (t >= ntiles[0]) return;
    const int e = tile_e[t], j = tile_j[t];
    const ExpertDesc d = desc[layer_base + e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    const int first = exp_start[e] + j * kTn, nt = min(kTn, exp_cnt[e] - j * kTn);
    const uint8_t* wbase = slab + (DN ? d.dn_off : rows);   // gate/up rows follow the S_xd vector (rows = 2I bytes of fp16 I)
    const int code = DN ? d.dn_code : d.gu_code;
    const int row0 = blockIdx.x * kTm;
    extern __shared__ __align__(128) uint8_t smem[];
    switch (code) {
    case 4: tile_body<4, DN, MODE>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    case 5: tile_body<5, DN, MODE>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    case 6: tile_body<6, DN, MODE>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    default: tile_body<8, DN, MODE>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    }
}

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

void moe_tc_route(const MoeTcWork& w, const int* idx, int P, cudaStream_t s) {
    moe_route_kernel<<<1, 1024, 0, s>>>(idx, P, w.n_exp, w.perm, w.exp_start, w.exp_cnt, w.tile_e, w.tile_j, w.ntiles);
}

template <bool DN, int MODE>
static void launch_moe_tc(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    static const bool v2 = [] { const char* e = std::getenv("STRATA_L32_WMMA1"); return !(e && e[0] == '1'); }();   // STRATA_L32_WMMA1=1: the LDS-staged version 1
    if (v2) {
        size_t dl, dm;
        const __half* xh = static_cast<const __half*>(w2_split_acts(x, static_cast<size_t>(DN ? P : P / top_k), K, MODE, s, &dl, &dm));
        const dim3 grid((rows + kW2Rows * kW2Waves - 1) / (kW2Rows * kW2Waves), tiles_for(w, P));
#define L32_W2_LAUNCH(C) moe_w2_kernel<DN, MODE, C><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.exp_start, w.exp_cnt, w.tile_e, w.tile_j, w.ntiles, top_k, rows, K, xh, dl, dm, out)
        L32_W2_LAUNCH(4);
        L32_W2_LAUNCH(5);
        L32_W2_LAUNCH(6);
        L32_W2_LAUNCH(8);
#undef L32_W2_LAUNCH
        return;
    }
#endif
    static bool attr = false;
    if (!attr) { cudaFuncSetAttribute(moe_tc_kernel<DN, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kMoeSmem)); attr = true; }
    moe_tc_kernel<DN, MODE><<<dim3((rows + kTm - 1) / kTm, tiles_for(w, P)), 128, kMoeSmem, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.exp_start, w.exp_cnt, w.tile_e, w.tile_j, w.ntiles, top_k, rows, K, x, out);
}

template <bool DN>
static void launch_moe_mode(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out, cudaStream_t s) {
    switch (g_tc_mode & 3) {
    case 1: launch_moe_tc<DN, 1>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s); break;
    case 2: launch_moe_tc<DN, 2>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s); break;
    case 3: launch_moe_tc<DN, 3>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s); break;
    default: launch_moe_tc<DN, 0>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s); break;
    }
}

void moe_tc_gu(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, cudaStream_t s) {
    launch_moe_mode<false>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, x, gu, s);
}

void moe_tc_dn(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, cudaStream_t s) {
    launch_moe_mode<true>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, act, ye, s);
}

}  // namespace strata::ling32::gpu
