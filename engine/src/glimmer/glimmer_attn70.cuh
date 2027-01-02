#pragma once
// engine/src/glimmer/glimmer_attn70.cuh - split-K tensor-core attention for draft-verify rows (Volta sm_70)
//
// Ported from merbanan/project-maya (feat/glimmer-volta, glimmer_attn70.cuh, MIT License)
// via cobra91/Strata-DualGPU#100.
// Credit: @merbanan (Benjamin Larsson), @cobra91.
//
// Adapted to Strata's tight SWA ring (kv_cap + sw_slot_fast) and separate part_m / part_l arrays
// so it reuses launch_gqa_split_reduce unchanged.
#include <cuda_fp16.h>
#include <mma.h>
#include "glimmer_kernels.cuh"

namespace strata::glimmer::kernels {

namespace wmma70 {
constexpr int kKT = 64;              // keys per tile
constexpr int kLdKV = 136;           // halves per K / V row in shared memory (128 + 8)
constexpr int kLdS = kKT + 4;        // floats per S row
constexpr int kLdP = kKT + 8;        // halves per P row
constexpr int kKVBytes = kKT * kLdKV * 2;              // 17408
constexpr int kSBytes = 16 * kLdS * 4;                 // 4352 (also holds the 16 x 136 half Q staging)
constexpr int kPBytes = 16 * kLdP * 2;                 // 2304
constexpr int kABytes = 16 * 16 * 4;                   // 1024
constexpr int kWarpBytes = kSBytes + kPBytes + kABytes;

static_assert((kKVBytes % 32) == 0, "wmma70 kKVBytes must stay 32-byte aligned");
static_assert((kSBytes % 32) == 0, "wmma70 kSBytes must stay 32-byte aligned");
static_assert((kPBytes % 32) == 0, "wmma70 kPBytes must stay 32-byte aligned");
static_assert((kABytes % 32) == 0, "wmma70 kABytes must stay 32-byte aligned");
static_assert((kWarpBytes % 32) == 0, "wmma70 kWarpBytes must stay 32-byte aligned");
}  // namespace wmma70

namespace split70 {
constexpr int kKT = wmma70::kKT, kLdKV = wmma70::kLdKV, kLdS = wmma70::kLdS, kLdP = wmma70::kLdP;
constexpr int smem_bytes(int warps) { return 2 * wmma70::kKVBytes + warps * wmma70::kWarpBytes; }
static_assert(smem_bytes(8) <= 98304, "split70(8) must fit V100 96 KiB opt-in shared memory");
}  // namespace split70

// A warp takes 16 queries: 16 / kHpk consecutive tokens times the kHpk query heads of one KV head.
// Grid: (ceil(T * kHpk / (16 * kWarps)), n_kv, splits), block kWarps * 32, smem split70::smem_bytes(kWarps). head_dim 128.
template <bool kQ8, int kWarps, int kHpk, bool kCausal>
__global__ void __launch_bounds__(kWarps * 32) k_split_attention70(
    const float* __restrict__ q, const void* __restrict__ cache_k, const void* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int sw_win, int kv_cap, float scale, int splits,
    const int* __restrict__ row_depth = nullptr, const uint16_t* __restrict__ row_mask = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700)
    using namespace nvcuda;
    using namespace split70;
    constexpr int kD = 128, kTok = 16 / kHpk;
    extern __shared__ __align__(128) unsigned char smem[];
    __half* s_k = reinterpret_cast<__half*>(smem);
    __half* s_v = reinterpret_cast<__half*>(smem + wmma70::kKVBytes);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    unsigned char* wbase = smem + 2 * wmma70::kKVBytes + warp * wmma70::kWarpBytes;
    float* s_s = reinterpret_cast<float*>(wbase);
    __half* s_q = reinterpret_cast<__half*>(wbase);   // staging only, before the first S tile
    __half* s_p = reinterpret_cast<__half*>(wbase + wmma70::kSBytes);
    float* s_a = reinterpret_cast<float*>(wbase + wmma70::kSBytes + wmma70::kPBytes);

    const int kv_h = static_cast<int>(blockIdx.y), split = static_cast<int>(blockIdx.z);
    const int nv = n_kv * kD;
    const int kv_mask = sw_pow2_mask(kv_cap);
    const int blk_tok = static_cast<int>(blockIdx.x) * kWarps * kTok;
    const int tok0 = blk_tok + warp * kTok;
    const bool warp_ok = tok0 < T;
    const int len = *d_pos;
    auto key_end = [&](int tok) { return kCausal ? len + tok + 1 : len; };
    auto key_beg = [&](int end) { return (sw_win > 0 && end > sw_win) ? end - sw_win : 0; };
    auto tok_beg = [&](int tok) { return key_beg(row_depth ? len + row_depth[tok] + 1 : key_end(tok)); };
    int all_beg = tok_beg(blk_tok);
    if (row_depth) for (int t = blk_tok + 1; t < min(T, blk_tok + kWarps * kTok); ++t) all_beg = min(all_beg, tok_beg(t));
    const int all_end = key_end(min(T, blk_tok + kWarps * kTok) - 1);
    const int per = ((all_end - all_beg + kKT - 1) / kKT + splits - 1) / splits * kKT;
    const int blk_beg = all_beg + split * per, blk_end = min(all_end, blk_beg + per);
    const int warp_beg = row_depth && kTok > 1 ? all_beg : (tok0 < T ? tok_beg(tok0) : 0);
    const int warp_end = key_end(min(T, tok0 + kTok) - 1);
    const int sr = lane >> 1, sc0 = (lane & 1) * (kKT / 2);
    const int my_tok = tok0 + sr / kHpk;
    const int my_end = (my_tok < T) ? key_end(my_tok) : 0, my_beg = (my_tok < T) ? tok_beg(my_tok) : 0;
    const uint32_t my_mask = (row_mask && my_tok < T) ? static_cast<uint32_t>(row_mask[my_tok]) : 0xffffffffu;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[8];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[8];
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) wmma::fill_fragment(o[dt], 0.0f);
    if (warp_ok) {
        for (int i = lane; i < 16 * 32; i += 32) {
            const int r = i >> 5, c = (i & 31) * 4, tok = min(tok0 + r / kHpk, T - 1);
            const float4 v = *reinterpret_cast<const float4*>(
                q + (static_cast<size_t>(tok) * n_head + kv_h * kHpk + r % kHpk) * kD + c);
            __half2* dst = reinterpret_cast<__half2*>(s_q + r * kLdKV + c);
            dst[0] = __floats2half2_rn(v.x, v.y);
            dst[1] = __floats2half2_rn(v.z, v.w);
        }
        __syncwarp();
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) wmma::load_matrix_sync(qa[kc], s_q + kc * 16, kLdKV);
        __syncwarp();
    }
    float m = -INFINITY, l = 0.0f;

    for (int kt0 = blk_beg; kt0 < blk_end; kt0 += kKT) {
        const int kt_len = min(kKT, blk_end - kt0);
        for (int idx = tid; idx < kKT * 16; idx += kWarps * 32) {
            const int lt = idx >> 4, lc = (idx & 15) * 8;
            __align__(16) __half hk[8];
            __align__(16) __half hv[8];
            if (lt >= kt_len) {
                *reinterpret_cast<int4*>(hk) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(hv) = make_int4(0, 0, 0, 0);
            } else if constexpr (kQ8) {
                const int slot = sw_slot_fast(kt0 + lt, kv_cap, kv_mask), stride = kv8_stride(n_kv, kD), e0 = kv_h * kD + lc;
                const int8_t* kc8 = static_cast<const int8_t*>(cache_k) + static_cast<size_t>(slot) * stride;
                const int8_t* vc8 = static_cast<const int8_t*>(cache_v) + static_cast<size_t>(slot) * stride;
                const float ks = __half2float(reinterpret_cast<const __half*>(kc8 + nv)[e0 >> 5]);
                const float vs = __half2float(reinterpret_cast<const __half*>(vc8 + nv)[e0 >> 5]);
                const int2 kq = *reinterpret_cast<const int2*>(kc8 + e0);
                const int2 vq = *reinterpret_cast<const int2*>(vc8 + e0);
                const int8_t* kb = reinterpret_cast<const int8_t*>(&kq);
                const int8_t* vb = reinterpret_cast<const int8_t*>(&vq);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hk[j] = __float2half_rn(static_cast<float>(kb[j]) * ks);
                    hv[j] = __float2half_rn(static_cast<float>(vb[j]) * vs);
                }
            } else {
                const size_t off = static_cast<size_t>(sw_slot_fast(kt0 + lt, kv_cap, kv_mask)) * nv + kv_h * kD + lc;
                *reinterpret_cast<int4*>(hk) = *reinterpret_cast<const int4*>(static_cast<const __half*>(cache_k) + off);
                *reinterpret_cast<int4*>(hv) = *reinterpret_cast<const int4*>(static_cast<const __half*>(cache_v) + off);
            }
            *reinterpret_cast<int4*>(s_k + lt * kLdKV + lc) = *reinterpret_cast<const int4*>(hk);
            *reinterpret_cast<int4*>(s_v + lt * kLdKV + lc) = *reinterpret_cast<const int4*>(hv);
        }
        __syncthreads();
        if (warp_ok && kt0 < warp_end && kt0 + kt_len > warp_beg) {
#pragma unroll
            for (int nt = 0; nt < kKT / 16; ++nt) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> sf;
                wmma::fill_fragment(sf, 0.0f);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb;
                    wmma::load_matrix_sync(kb, s_k + nt * 16 * kLdKV + kc * 16, kLdKV);
                    wmma::mma_sync(sf, qa[kc], kb, sf);
                }
                wmma::store_matrix_sync(s_s + nt * 16, sf, kLdS, wmma::mem_row_major);
            }
            __syncwarp();
            float tmax = -1e30f;
            for (int j = 0; j < kKT / 2; ++j) {
                const int c = sc0 + j, t = kt0 + c;
                const float x = (c < kt_len && t >= my_beg && t < my_end && (t < len || !kCausal || (my_mask >> (t - len) & 1u))) ? s_s[sr * kLdS + c] * scale : -1e30f;
                s_s[sr * kLdS + c] = x;
                tmax = fmaxf(tmax, x);
            }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            const float m_new = fmaxf(m, tmax);
            const float alpha = (m > -INFINITY) ? expf(m - m_new) : 0.0f;
            float sum = 0.0f;
            for (int j = 0; j < kKT / 2; ++j) {
                const int c = sc0 + j;
                const float x = s_s[sr * kLdS + c];
                const float p = (x > -1e29f) ? expf(x - m_new) : 0.0f;
                sum += p;
                s_p[sr * kLdP + c] = __float2half_rn(p);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            l = l * alpha + sum;
            m = m_new;
#pragma unroll
            for (int j = 0; j < 8; ++j) s_a[sr * 16 + (lane & 1) * 8 + j] = alpha;
            __syncwarp();
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> af;
            wmma::load_matrix_sync(af, s_a, 16, wmma::mem_row_major);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int e = 0; e < af.num_elements; ++e) o[dt].x[e] *= af.x[e];
            }
#pragma unroll
            for (int kk = 0; kk < kKT / 16; ++kk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
                wmma::load_matrix_sync(pa, s_p + kk * 16, kLdP);
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                    wmma::load_matrix_sync(vb, s_v + kk * 16 * kLdKV + dt * 16, kLdKV);
                    wmma::mma_sync(o[dt], pa, vb, o[dt]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if (!warp_ok) return;
    auto part = [&](int r) {
        return (static_cast<size_t>(tok0 + r / kHpk) * n_head + kv_h * kHpk + r % kHpk) * splits + split;
    };
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        wmma::store_matrix_sync(s_s, o[dt], 16, wmma::mem_row_major);
        __syncwarp();
        if (my_tok < T) {
            const float4* src = reinterpret_cast<const float4*>(s_s + sr * 16 + (lane & 1) * 8);
            float4* dst = reinterpret_cast<float4*>(part_o + part(sr) * kD + dt * 16 + (lane & 1) * 8);
            dst[0] = src[0];
            dst[1] = src[1];
        }
        __syncwarp();
    }
    if ((lane & 1) == 0 && my_tok < T) {
        const size_t p = part(sr);
        part_m[p] = m;
        part_l[p] = l;
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)part_o; (void)part_m; (void)part_l;
    (void)d_pos; (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap;
    (void)scale; (void)splits; (void)row_depth; (void)row_mask;
#endif
}

}  // namespace strata::glimmer::kernels
