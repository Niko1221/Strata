// src/ling32/ling32_moe_tc.cu - routed experts for batches of tokens (prefill chunks, verify batches): the (token, expert) pairs are grouped by expert so that
// each expert slab is read once per batch, and the S_K weights are decoded to fp16 tiles for the tensor cores (wmma 16x16x16, fp32 accumulate).
// The per-pair kernels in ling32_layers.cu stay the path for single-token decode.  A null slab address (an expert the store does not hold) writes nothing.
#include "ling32_dev.cuh"

#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {

namespace {

using namespace dev;

constexpr int kTn = 16;      // tokens per tile (one wmma n-fragment)
constexpr int kTm = 64;      // weight rows per block (4 warps x 16)
constexpr int kLd = 72;
constexpr int kCl = kTm + 4;
constexpr size_t kMoeSmem = 2 * Stage<8>::kBytes + (kTm + kTn) * kLd * 2;   // two S8_K stages (the largest) + the fp16 weight and activation tiles
static_assert(2 * Stage<4>::kBytes >= kTn * kCl * 4, "epilogue tile fits the staging area");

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

template <int CODE, bool DN>
__device__ __forceinline__ void tile_body(const uint8_t* wbase, int rows, int K, const float* __restrict__ x, float* __restrict__ out, const int* pairs, int nt, int top_k, int row0, uint8_t* smem) {
    namespace wm = nvcuda::wmma;
    constexpr int SB = Stage<CODE>::kBytes;
    uint8_t* stg[2] = {smem, smem + SB};
    __half* Ws = reinterpret_cast<__half*>(smem + 2 * SB);
    __half* Xs = Ws + kTm * kLd;
    float* Cb = reinterpret_cast<float*>(smem);
    const int tid = threadIdx.x, warp = tid >> 5;
    const int wr = tid >> 1, half_ = (tid & 1) * 32;
    const bool row_ok = row0 + wr < rows;
    const int grow = row_ok ? row0 + wr : row0;
    const int nsb = K >> 8;
    const int tk = tid >> 3, kk = (tid & 7) * 8;
    const bool t_ok = tk < nt;
    const int xrow = t_ok ? (DN ? pairs[tk] : pairs[tk] / top_k) : 0;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.0f);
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
    stage_issue<CODE>(stg[0], wbase, row0, rows, nsb, 0, tid);
    cp_async_commit();
    fetch_x(0, xc);
    for (int sb = 0; sb < nsb; ++sb) {
        if (sb + 1 < nsb) {
            stage_issue<CODE>(stg[(sb + 1) & 1], wbase, row0, rows, nsb, sb + 1, tid);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        const uint8_t* blk = stage_row<CODE>(stg[sb & 1], wbase, grow, wr, nsb, sb);
        const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1, xn);
            const float eff = row_ok ? Dh * (static_cast<float>(blk[2 + g]) / 255.0f) : 0.0f;
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kLd + half_);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w[2];
                load_w8<CODE>(blk + 6, g * 64 + half_ + c * 8, w);
                wd[c] = decode8_h<CODE>(w, eff);
            }
            *reinterpret_cast<uint4*>(Xs + tk * kLd + kk) = pack_x8(xc[0], xc[1]);
            __syncthreads();
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                wm::load_matrix_sync(a, Ws + warp * 16 * kLd + k16 * 16, kLd);
                wm::load_matrix_sync(b, Xs + k16 * 16, kLd);
                wm::mma_sync(acc, a, b, acc);
            }
            __syncthreads();
            xc[0] = xn[0];
            xc[1] = xn[1];
        }
    }
    wm::store_matrix_sync(Cb + warp * 16, acc, kCl, wm::mem_col_major);
    __syncthreads();
    for (int i = tid; i < kTn * kTm; i += 128) {
        const int c = i / kTm, r = i % kTm;
        if (c < nt && row0 + r < rows) out[static_cast<size_t>(pairs[c]) * rows + row0 + r] = Cb[c * kCl + r];
    }
}

template <bool DN>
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
    case 4: tile_body<4, DN>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    case 5: tile_body<5, DN>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    case 6: tile_body<6, DN>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    default: tile_body<8, DN>(wbase, rows, K, x, out, perm + first, nt, top_k, row0, smem); break;
    }
}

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

void moe_tc_gu(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, cudaStream_t s) {
    moe_tc_kernel<false><<<dim3((2 * I + kTm - 1) / kTm, tiles_for(w, P)), 128, kMoeSmem, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.exp_start, w.exp_cnt, w.tile_e, w.tile_j, w.ntiles, top_k, 2 * I, D, x, gu);
}

void moe_tc_dn(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, cudaStream_t s) {
    moe_tc_kernel<true><<<dim3((D + kTm - 1) / kTm, tiles_for(w, P)), 128, kMoeSmem, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.exp_start, w.exp_cnt, w.tile_e, w.tile_j, w.ntiles, top_k, D, I, act, ye);
}

}  // namespace strata::ling32::gpu
