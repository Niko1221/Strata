// src/ling32/sycl/ling32_sy_k_moe.cpp - the routed-expert and SwiGLU kernels of ling32_layers.cu / ling32_moe_tc.cu on SYCL: moe_gu / moe_act / moe_dn (S2..S8 slabs, Q8 or float activations),
// swiglu, gemv2_swiglu_s8, moe_combine(_norm), the grouped-by-expert batch path (moe_tc_*, scalar for now: same rows and the same summation order as moe_gu / moe_dn with float activations).
// One warp = one weight row, 16 weights per lane-step, xor-butterfly sum: the arithmetic of the CUDA kernels.  The fused single-token expert kernel is not ported (moe_experts_fused_ok = false).
#include "ling32_sy.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {
int moe_is_xe2(cudaStream_t s);   // ling32_sy_k_moe_xmx.cpp: a Battlemage / PVC / Lunar Lake class device
namespace {

inline float siluf(float x) { return x / (1.0f + sycl::exp(-x)); }

// post_silu: min(silu(g), lim) * clamp(u, -lim, lim)  (upstream BailingMoeV3MLP); else silu(min(g, lim)) * clamp(u).  lim <= 0: no clamp.
inline float swiglu1(float g, float u, float lim, int post_silu) {
    if (lim > 0.0f) {
        const float gg = post_silu ? sycl::fmin(siluf(g), lim) : siluf(sycl::fmin(g, lim));
        return gg * sycl::fmax(-lim, sycl::fmin(u, lim));
    }
    return siluf(g) * u;
}

// ---- float-activation row dots for the decode path: the arithmetic of sy::row_dot<CODE, 1, false> (same lane ownership, same fma chain: bit for bit the same results), with the memory traffic
// reorganised: 16-bit loads of exactly the words a lane needs (header word, the word with its scale byte, 1 .. 4 payload words) and the activations as two float4 per superblock, loaded once for R
// consecutive weight rows of the same slab (the activation row is re-read by every row of the matrix otherwise: 6 times the bytes of the weights).  A SIMD32 work-item has room for about 32 live
// values, so more than one superblock in flight spills (measured on the A750: 2 superblocks 1.6x slower, 4 superblocks 3.5x slower).
template <int CODE, int R>
inline void rowdot_f_fast(const uint8_t* rowp, size_t row_bytes, int nr, int nsb, const float* act, int lane, float acc[R]) {
    constexpr int SBB = sy::Sk<CODE>::kBytes;
    const int g = lane >> 3, idx0 = lane * 8;
    auto rd16 = [](const uint8_t* p) -> uint32_t { return *reinterpret_cast<const uint16_t*>(p); };
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const sycl::float4* xp = reinterpret_cast<const sycl::float4*>(act + static_cast<size_t>(sb) * 256 + idx0);
        const sycl::float4 xa = xp[0], xb = xp[1];
        uint32_t hd[R], hs[R], raw0[R], raw1[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = rowp + static_cast<size_t>(r < nr ? r : 0) * row_bytes + static_cast<size_t>(sb) * SBB;
            const uint8_t* pl = blk + 6;
            hd[r] = rd16(blk);
            hs[r] = rd16(blk + ((2 + g) & ~1));
            raw0[r] = raw1[r] = 0;
            if (CODE == 8) {
                raw0[r] = rd16(pl + idx0) | (rd16(pl + idx0 + 2) << 16);
                raw1[r] = rd16(pl + idx0 + 4) | (rd16(pl + idx0 + 6) << 16);
            } else if (CODE == 2 || CODE == 3) {
                raw0[r] = rd16(pl + 2 * lane);
                if (CODE == 3) raw1[r] = rd16(pl + ((64 + lane) & ~1));
            } else {
                raw0[r] = rd16(pl + 4 * lane) | (rd16(pl + 4 * lane + 2) << 16);
                if (CODE == 5) raw1[r] = rd16(pl + ((128 + lane) & ~1));
                else if (CODE == 6) raw1[r] = rd16(pl + 128 + 2 * lane);
            }
        }
        const float xv[8] = {xa.x(), xa.y(), xa.z(), xa.w(), xb.x(), xb.y(), xb.z(), xb.w()};
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float D = sy::h2f(static_cast<uint16_t>(hd[r] & 0xFFFFu));
            const float eff = D * (static_cast<float>((hs[r] >> (8 * (g & 1))) & 0xFFu) / 255.0f);
            float s = 0.0f;
            if (CODE == 8) {
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>(((j < 4 ? raw0[r] : raw1[r]) >> (8 * (j & 3))) & 0xFFu)) * xv[j];
            } else if (CODE == 2 || CODE == 3) {
                const uint32_t hb = CODE == 3 ? ((raw1[r] >> (8 * (lane & 1))) & 0xFFu) : 0u;
                for (int j = 0; j < 8; ++j) {
                    uint32_t v = (raw0[r] >> (2 * j)) & 3u;
                    if (CODE == 3) v |= ((hb >> j) & 1u) << 2;
                    s += (static_cast<float>(v) - sy::Sk<CODE>::kHalf) * xv[j];
                }
            } else {
                const uint32_t hb = CODE == 5 ? ((raw1[r] >> (8 * (lane & 1))) & 0xFFu) : 0u;
                for (int j = 0; j < 8; ++j) {
                    uint32_t v = (raw0[r] >> (4 * j)) & 15u;
                    if (CODE == 5) v |= ((hb >> j) & 1u) << 4;
                    else if (CODE == 6) v |= ((raw1[r] >> (2 * j)) & 3u) << 4;
                    s += (static_cast<float>(v) - sy::Sk<CODE>::kHalf) * xv[j];
                }
            }
            acc[r] += eff * s;
        }
    }
}

// R rows of one slab matrix against one float activation row; acc[r] = the lane partial sums (not yet reduced)
template <int R>
inline void rowdot_fast_rows(int code, const uint8_t* rowp, size_t row_bytes, int nr, int K, const float* act, int lane, float acc[R]) {
    switch (code) {
    case 2: rowdot_f_fast<2, R>(rowp, row_bytes, nr, K >> 8, act, lane, acc); break;
    case 3: rowdot_f_fast<3, R>(rowp, row_bytes, nr, K >> 8, act, lane, acc); break;
    case 4: rowdot_f_fast<4, R>(rowp, row_bytes, nr, K >> 8, act, lane, acc); break;
    case 5: rowdot_f_fast<5, R>(rowp, row_bytes, nr, K >> 8, act, lane, acc); break;
    case 6: rowdot_f_fast<6, R>(rowp, row_bytes, nr, K >> 8, act, lane, acc); break;
    default: rowdot_f_fast<8, R>(rowp, row_bytes, nr, K >> 8, act, lane, acc); break;
    }
}

// one weight row of an S_K slab against ONE activation (a Q8Blk row or a float row): the 32 lane partial sums are NOT yet reduced
template <bool Q8>
inline float rowdot_code(int code, const uint8_t* rowp, int K, const void* act, int lane) {
    float a[1] = {0.0f};
    switch (code) {
    case 2: sy::row_dot<2, 1, Q8>(rowp, K >> 8, act, K, 1, 0, lane, a); break;
    case 3: sy::row_dot<3, 1, Q8>(rowp, K >> 8, act, K, 1, 0, lane, a); break;
    case 4: sy::row_dot<4, 1, Q8>(rowp, K >> 8, act, K, 1, 0, lane, a); break;
    case 5: sy::row_dot<5, 1, Q8>(rowp, K >> 8, act, K, 1, 0, lane, a); break;
    case 6: sy::row_dot<6, 1, Q8>(rowp, K >> 8, act, K, 1, 0, lane, a); break;
    default: sy::row_dot<8, 1, Q8>(rowp, K >> 8, act, K, 1, 0, lane, a); break;
    }
    return a[0];
}

// the float-activation decode path: R consecutive weight rows per warp share one read of the activation row (STRATA_L32_MOE_DEC = 1 / 2 / 4 rows per warp, 0 = launch_moe_gemv below)
template <bool DN, int R>
void launch_moe_gemv_f(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int P, int top_k, int rows, int K, const float* act, float* out,
                       const uint8_t* const* slab_ptrs, cudaStream_t s, bool old8) {
    const int gx = (rows + 4 * R - 1) / (4 * R);
    sy::launch(s, gx * P, 128, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, p = b.bid() / gx;
        const int row0 = (bx * 4 + b.warp()) * R;
        if (row0 >= rows) return;   // uniform over the warp
        const int lane = b.lane();
        const int token = p / top_k;
        const int e = layer_base + idx[p];
        const ExpertDesc d = desc[e];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[e] : sec4 + d.off;
        if (!slab) return;   // a null entry of the table: this expert belongs to another pass of the layer (tiering)
        const int code = DN ? d.dn_code : d.gu_code;
        const size_t row_bytes = static_cast<size_t>(K >> 8) * sy::sk_sb_bytes(code);
        const uint8_t* rowp = slab + (DN ? d.dn_off : rows) /* S_xd: I fp16 = 2I bytes = rows bytes (rows = 2I) */ + static_cast<size_t>(row0) * row_bytes;
        const float* a = act + static_cast<size_t>(DN ? p : token) * K;
        const int nr = rows - row0 < R ? rows - row0 : R;
        float acc[R];
        if (old8 && code == 8) {   // S8 on the Xe2 devices: the generic row dot is faster (B70: 0.070 vs 0.089 ms)
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = r < nr ? rowdot_code<false>(8, rowp + static_cast<size_t>(r) * row_bytes, K, a, lane) : 0.0f;
        } else {
            rowdot_fast_rows<R>(code, rowp, row_bytes, nr, K, a, lane, acc);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float v = sy::warp_sum_xor(b, acc[r]);
            if (lane == 0 && r < nr) out[static_cast<size_t>(p) * rows + row0 + r] = v;
        }
    });
}

// pair p = token * top_k + slot; DN = false: gu[p][r] = W_gu(row r) . act[token] (rows 2I, K = D);  DN = true: ye[p][r] = W_dn(row r) . act2[p] (rows D, K = I)
template <bool DN, bool Q8>
void launch_moe_gemv(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int P, int top_k, int rows, int K, const void* act, float* out, const uint8_t* const* slab_ptrs,
                     cudaStream_t s) {
    const int gx = (rows + 3) / 4;
    sy::launch(s, gx * P, 128, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, p = b.bid() / gx;
        const int row = bx * 4 + b.warp();
        if (row >= rows) return;   // uniform over the warp
        const int lane = b.lane();
        const int token = p / top_k;
        const int e = layer_base + idx[p];
        const ExpertDesc d = desc[e];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[e] : sec4 + d.off;
        if (!slab) return;   // a null entry of the table: this expert belongs to another pass of the layer (tiering)
        const int code = DN ? d.dn_code : d.gu_code;
        const uint8_t* rowp = slab + (DN ? d.dn_off : rows) /* S_xd: I fp16 = 2I bytes = rows bytes (rows = 2I) */ + static_cast<size_t>(row) * (K >> 8) * sy::sk_sb_bytes(code);
        const size_t a_off = static_cast<size_t>(DN ? p : token);
        const void* a = Q8 ? static_cast<const void*>(static_cast<const Q8Blk*>(act) + a_off * (K >> 6)) : static_cast<const void*>(static_cast<const float*>(act) + a_off * K);
        const float acc = sy::warp_sum_xor(b, rowdot_code<Q8>(code, rowp, K, a, lane));
        if (lane == 0) out[static_cast<size_t>(p) * rows + row] = acc;
    });
}

// float activations (the decode default).  Rows per warp that share one read of the activation row, by device (measured): Xe2 / Battlemage-class (B70): 2 for one token, 4 for several (N >= 2), and the
// generic row dot for S8 slabs (0.070 vs 0.089 ms at N = 1); other devices (Alchemist, 8-wide XMX, 32-wide work-items spill registers with more rows in flight): 1 row per warp.
// STRATA_L32_MOE_DEC overrides: 0 the generic row dot, 1 / 2 / 4 rows per warp (S8 with the new row dot).
template <bool DN>
void launch_moe_gemv_float(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int P, int top_k, int rows, int K, const float* act, float* out,
                           const uint8_t* const* slab_ptrs, cudaStream_t s) {
    static const int env = std::getenv("STRATA_L32_MOE_DEC") ? std::atoi(std::getenv("STRATA_L32_MOE_DEC")) : -1;
    const bool xe2 = moe_is_xe2(s) != 0;
    const int mode = env >= 0 ? env : (xe2 ? (P <= top_k ? 2 : 4) : 1);
    const bool old8 = env < 0 && xe2;
    if (mode >= 4) launch_moe_gemv_f<DN, 4>(sec4, desc, layer_base, idx, P, top_k, rows, K, act, out, slab_ptrs, s, old8);
    else if (mode >= 2) launch_moe_gemv_f<DN, 2>(sec4, desc, layer_base, idx, P, top_k, rows, K, act, out, slab_ptrs, s, old8);
    else if (mode == 1) launch_moe_gemv_f<DN, 1>(sec4, desc, layer_base, idx, P, top_k, rows, K, act, out, slab_ptrs, s, old8);
    else launch_moe_gemv<DN, false>(sec4, desc, layer_base, idx, P, top_k, rows, K, act, out, slab_ptrs, s);
}

// pair p: a = swiglu(gu[p]) / S_xd[e] -> FWHT-128 -> Q8_1 (or float).  one block per pair, one warp per 128 features
template <bool Q8>
void launch_moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int P, int I, float lim, int post_silu, void* out,
                    const uint8_t* const* slab_ptrs, cudaStream_t s) {
    sy::launch(s, P, (I / 128) * 32, 0, [=](sy::Blk b, char*) {
        const int p = b.bid(), lane = b.lane(), w = b.warp();
        const int e = layer_base + idx[p];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[e] : sec4 + desc[e].off;
        if (!slab) return;   // another pass of the layer (tiering); uniform over the block
        const float* g = gu + static_cast<size_t>(p) * 2 * I;
        float v[4];
        for (int i = 0; i < 4; ++i) {
            const int f = w * 128 + lane * 4 + i;
            const float sxd = sy::h2f(static_cast<uint16_t>(slab[2 * f] | (slab[2 * f + 1] << 8)));
            v[i] = swiglu1(g[f], g[I + f], lim, post_silu) / sxd;
        }
        sy::fwht128_warp(b, v);
        if (Q8) {
            sy::q8_store_warp(b, v, static_cast<Q8Blk*>(out) + (static_cast<size_t>(p) * (I / 64) + w * 2));
        } else {
            float* o = static_cast<float*>(out) + static_cast<size_t>(p) * I + w * 128 + lane * 4;
            o[0] = v[0]; o[1] = v[1]; o[2] = v[2]; o[3] = v[3];
        }
    });
}

// out[t][r] = swiglu(W_gate[r] . x[t], W_up[r] . x[t]): one pass over both S8_K matrices, float activations
template <int NT>
void launch_gemv2_swiglu(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const float* act, int N, float lim, int post_silu, float* out, int out_stride, cudaStream_t s) {
    const int gx = (rows + 3) / 4, gy = (N + NT - 1) / NT;
    sy::launch(s, gx * gy, 128, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, by = b.bid() / gx;
        const int row = bx * 4 + b.warp();
        if (row >= rows) return;
        const int lane = b.lane(), t0 = by * NT, nsb = K >> 8;
        float ag[NT], au[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) ag[t] = au[t] = 0.0f;
        sy::row_dot<8, NT, false>(Wg + static_cast<size_t>(row) * nsb * 262, nsb, act, K, N, t0, lane, ag);
        sy::row_dot<8, NT, false>(Wu + static_cast<size_t>(row) * nsb * 262, nsb, act, K, N, t0, lane, au);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                ag[t] += b.shfl_xor(ag[t], off);
                au[t] += b.shfl_xor(au[t], off);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t0 + t < N) out[static_cast<size_t>(t0 + t) * out_stride + row] = swiglu1(ag[t], au[t], lim, post_silu);
        }
    });
}

// ---------------------------------------------------------------------------------------------- grouped by expert (batches)
constexpr int kTn = 16;   // pairs per tile

// one weight row against up to kTn pairs of ONE expert, float activations, gathered through pairs[]: the summation order of row_dot (so the results equal moe_gu / moe_dn)
template <int CODE, bool DN>
inline void gather_dot(const uint8_t* rowp, int nsb, const float* x, int K, const int* pairs, int nt, int top_k, int lane, float acc[kTn]) {
    const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
    size_t xoff[kTn];
    for (int t = 0; t < kTn; ++t) xoff[t] = t < nt ? static_cast<size_t>(DN ? pairs[t] : pairs[t] / top_k) * K : 0;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rowp + static_cast<size_t>(sb) * sy::Sk<CODE>::kBytes;
        const float Dh = sy::h2f(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
        const float eff = Dh * (static_cast<float>(blk[2 + g]) / 255.0f);
        uint32_t w[2];
        sy::load_w8<CODE>(blk + 6, idx0, w);
        for (int t = 0; t < kTn; ++t) {
            if (t >= nt) break;
            const float* xp = x + xoff[t] + sb * 256 + idx0;
            float sum = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const uint32_t word = w[j >> 2];
                const uint32_t byte = (word >> (8 * (j & 3))) & 0xFFu;
                const float q = (CODE == 8) ? static_cast<float>(static_cast<int8_t>(byte)) : static_cast<float>(byte) - sy::Sk<CODE>::kHalf;
                sum += q * xp[j];
            }
            acc[t] += eff * sum;
        }
    }
}

template <bool DN>
void launch_moe_tc(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out,
                   cudaStream_t s) {
    const int gx = (rows + 3) / 4;
    const int ntile_bound = std::min(w.max_tiles, (P + kTn - 1) / kTn + std::min(w.n_exp, P));
    const int* perm = w.perm;
    const int *exp_start = w.exp_start, *exp_cnt = w.exp_cnt, *tile_e = w.tile_e, *tile_j = w.tile_j, *ntiles = w.ntiles;
    sy::launch(s, gx * ntile_bound, 128, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, t = b.bid() / gx;
        if (t >= ntiles[0]) return;
        const int e = tile_e[t], j = tile_j[t];
        const ExpertDesc d = desc[layer_base + e];
        const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
        if (!slab) return;
        const int row = bx * 4 + b.warp();
        if (row >= rows) return;
        const int first = exp_start[e] + j * kTn, nt = sycl::min(kTn, exp_cnt[e] - j * kTn);
        const int code = DN ? d.dn_code : d.gu_code;
        const uint8_t* rowp = slab + (DN ? d.dn_off : rows) + static_cast<size_t>(row) * (K >> 8) * sy::sk_sb_bytes(code);
        const int lane = b.lane(), nsb = K >> 8;
        float acc[kTn];
        for (int i = 0; i < kTn; ++i) acc[i] = 0.0f;
        const int* pairs = perm + first;
        switch (code) {
        case 2: gather_dot<2, DN>(rowp, nsb, x, K, pairs, nt, top_k, lane, acc); break;
        case 3: gather_dot<3, DN>(rowp, nsb, x, K, pairs, nt, top_k, lane, acc); break;
        case 4: gather_dot<4, DN>(rowp, nsb, x, K, pairs, nt, top_k, lane, acc); break;
        case 5: gather_dot<5, DN>(rowp, nsb, x, K, pairs, nt, top_k, lane, acc); break;
        case 6: gather_dot<6, DN>(rowp, nsb, x, K, pairs, nt, top_k, lane, acc); break;
        default: gather_dot<8, DN>(rowp, nsb, x, K, pairs, nt, top_k, lane, acc); break;
        }
        for (int i = 0; i < kTn; ++i) {
            for (int off = 16; off >= 1; off >>= 1) acc[i] += b.shfl_xor(acc[i], off);
        }
        if (lane == 0)
            for (int i = 0; i < kTn; ++i)
                if (i < nt) out[static_cast<size_t>(perm[first + i]) * rows + row] = acc[i];
    });
}

}  // namespace

// ================================================================================================ launchers
void swiglu(const float* g, int g_stride, const float* u, int u_stride, float lim, bool post_silu, float* out, int out_stride, int N, int I, cudaStream_t s) {
    const int gx = (I + 255) / 256;
    const int ps = post_silu ? 1 : 0;
    sy::launch(s, gx * N, 256, 0, [=](sy::Blk b, char*) {
        const int t = b.bid() / gx, i = (b.bid() % gx) * b.bdim() + b.tid();
        if (i < I) out[static_cast<size_t>(t) * out_stride + i] = swiglu1(g[static_cast<size_t>(t) * g_stride + i], u[static_cast<size_t>(t) * u_stride + i], lim, ps);
    });
}

void gemv2_swiglu_s8(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const float* act, int N, float lim, bool post_silu, float* out, int out_stride, cudaStream_t s) {
    const int ps = post_silu ? 1 : 0;
    if (N <= 1) launch_gemv2_swiglu<1>(Wg, Wu, rows, K, act, N, lim, ps, out, out_stride, s);
    else if (N <= 4) launch_gemv2_swiglu<4>(Wg, Wu, rows, K, act, N, lim, ps, out, out_stride, s);
    else launch_gemv2_swiglu<8>(Wg, Wu, rows, K, act, N, lim, ps, out, out_stride, s);
}

void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void)E;
    if (act_q8) launch_moe_gemv<false, true>(sec4, desc, layer_base, idx, N * top_k, top_k, 2 * I, D, act, gu, slab_ptrs, s);
    else launch_moe_gemv_float<false>(sec4, desc, layer_base, idx, N * top_k, top_k, 2 * I, D, static_cast<const float*>(act), gu, slab_ptrs, s);
}

void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8,
             cudaStream_t s, const uint8_t* const* slab_ptrs) {
    if (out_q8) launch_moe_act<true>(sec4, desc, layer_base, idx, gu, N * top_k, I, lim, post_silu ? 1 : 0, out, slab_ptrs, s);
    else launch_moe_act<false>(sec4, desc, layer_base, idx, gu, N * top_k, I, lim, post_silu ? 1 : 0, out, slab_ptrs, s);
}

void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void)E;
    if (act_q8) launch_moe_gemv<true, true>(sec4, desc, layer_base, idx, N * top_k, top_k, D, I, act, ye, slab_ptrs, s);
    else launch_moe_gemv_float<true>(sec4, desc, layer_base, idx, N * top_k, top_k, D, I, static_cast<const float*>(act), ye, slab_ptrs, s);
}

// x[t] = (x[t] + ysh[t]) + sum_k w[t][k] * ye[t * top_k + k]
void moe_combine(float* x, const float* ye, const float* w, int N, int top_k, int D, cudaStream_t s, const float* ysh) {
    sy::launch(s, N, 256, 0, [=](sy::Blk b, char*) {
        const int t = b.bid();
        for (int d = b.tid(); d < D; d += b.bdim()) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) sum += w[t * top_k + k] * ye[(static_cast<size_t>(t) * top_k + k) * D + d];
            const size_t at = static_cast<size_t>(t) * D + d;
            x[at] = (ysh ? x[at] + ysh[at] : x[at]) + sum;   // (x + shared) + routed, the order of the two accumulating GEMVs
        }
    });
}

// moe_combine + the NEXT layer's input rmsnorm in one kernel (the code of rmsnorm: 256 threads, same reduction order); D <= 4096
void moe_combine_norm(float* x, const float* ye, const float* w, int N, int top_k, int D, cudaStream_t s, const float* ysh, const float* gamma, float eps, float* hout) {
    sy::launch(s, N, 256, 32 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* part = reinterpret_cast<float*>(smem);
        const int t = b.bid();
        float xv[16];
        float ss = 0.0f;
        int n = 0;
        for (int d = b.tid(); d < D; d += 256, ++n) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) sum += w[t * top_k + k] * ye[(static_cast<size_t>(t) * top_k + k) * D + d];
            const size_t at = static_cast<size_t>(t) * D + d;
            const float v = (ysh ? x[at] + ysh[at] : x[at]) + sum;
            x[at] = v;
            xv[n] = v;
            ss += v * v;
        }
        for (int off = 16; off >= 1; off >>= 1) ss += b.shfl_xor(ss, off);
        if (b.lane() == 0) part[b.warp()] = ss;
        b.sync();
        if (b.tid() < 32) {
            float v = b.tid() < (b.bdim() >> 5) ? part[b.tid()] : 0.0f;
            for (int off = 16; off >= 1; off >>= 1) v += b.shfl_xor(v, off);
            if (b.tid() == 0) part[0] = v;
        }
        b.sync();
        const float r = 1.0f / sycl::sqrt(part[0] / static_cast<float>(D) + eps);
        n = 0;
        for (int d = b.tid(); d < D; d += 256, ++n) hout[static_cast<size_t>(t) * D + d] = xv[n] * r * gamma[d];
    });
}

// ---- grouped by expert (moe_tc_*): the XMX kernels of ling32_sy_k_moe_xmx.cpp where the device has them, else the scalar kernel above
bool moe_xmx_try(bool dn, const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out, cudaStream_t s);
int moe_xmx_tile(int P, int n_exp, cudaStream_t s);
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

void set_moe_max_code(int code) { (void)code; }   // sizes the shared memory of the CUDA tensor-core tiles; nothing to size here

// grouping of the P = tokens * top_k pairs by expert: perm (pairs sorted by expert), exp_start / exp_cnt, and the tile list (tiles of up to kTn pairs of one expert)
void moe_tc_route(const MoeTcWork& w, const int* idx, int P, cudaStream_t s) {
    const int n_exp = w.n_exp;
    const int kTn = moe_xmx_tile(P, n_exp, s);   // tiles of 16 pairs, or of 32 for the XMX kernel (shadows the scalar kernel's constant: that kernel only runs with 16)
    int *perm = w.perm, *exp_start = w.exp_start, *exp_cnt = w.exp_cnt, *tile_e = w.tile_e, *tile_j = w.tile_j, *ntiles = w.ntiles;
    sy::launch(s, 1, 256, size_t(4) * n_exp * sizeof(int), [=](sy::Blk b, char* smem) {
        int* cnt = reinterpret_cast<int*>(smem);
        int* start = cnt + n_exp;
        int* tstart = start + n_exp;
        int* fill = tstart + n_exp;
        const int t = b.tid(), nt = b.bdim();
        for (int e = t; e < n_exp; e += nt) { cnt[e] = 0; fill[e] = 0; }
        b.sync();
        for (int p = t; p < P; p += nt) {
            const int e = idx[p];
            if (e >= 0 && e < n_exp) sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group>(cnt[e]).fetch_add(1);
        }
        b.sync();
        if (t == 0) {
            int a = 0, bb = 0;
            for (int e = 0; e < n_exp; ++e) {
                start[e] = a;
                tstart[e] = bb;
                a += cnt[e];
                bb += (cnt[e] + kTn - 1) / kTn;
            }
            ntiles[0] = bb;
        }
        b.sync();
        for (int e = t; e < n_exp; e += nt) {
            exp_start[e] = start[e];
            exp_cnt[e] = cnt[e];
            const int ntl = (cnt[e] + kTn - 1) / kTn;
            for (int j = 0; j < ntl; ++j) { tile_e[tstart[e] + j] = e; tile_j[tstart[e] + j] = j; }
        }
        for (int p = t; p < P; p += nt) {
            const int e = idx[p];
            if (e >= 0 && e < n_exp) perm[start[e] + sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group>(fill[e]).fetch_add(1)] = p;
        }
    });
}

void moe_tc_gu(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, cudaStream_t s, bool /*low_codes: AMD launch choice, no meaning here*/) {
    if (moe_xmx_try(false, w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, x, gu, s)) return;
    launch_moe_tc<false>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, x, gu, s);
}

void moe_tc_dn(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, cudaStream_t s, bool /*low_codes*/) {
    if (moe_xmx_try(true, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, act, ye, s)) return;
    launch_moe_tc<true>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, act, ye, s);
}

// ---- the fused single-token expert kernel is not ported: the engine asks moe_experts_fused_ok first
bool moe_experts_fused_ok(int, int, int) { return false; }
void moe_experts_fused(const uint8_t*, const ExpertDesc*, int, const int*, int, int, int, const float*, float, bool, float*, float*, int*, const uint8_t* const*, cudaStream_t) {
    std::fprintf(stderr, "ling32 (SYCL): moe_experts_fused is not available (moe_experts_fused_ok is false)\n");
    std::abort();
}

}  // namespace strata::ling32::gpu
