// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// src/kernels/cuda/strata_hmma_grouped_experts.cuh
// Cleanroom Strata-native Volta (sm_70) / Turing (sm_75) 4P+8C FP16 HMMA grouped expert kernel.
//
// Architecture (96 KiB opt-in dynamic shared memory on sm_70, 64 KiB fallback avoided via smem check):
//   - Tile geometry: BN = 128 output weight rows, MCAP = 192 routed token rows, KS = 64 K-slice.
//   - Padded half row strides AP = WP = 72 (+8 halves) eliminate SMEM bank conflicts for wmma::load_matrix_sync.
//   - Warp specialization (NT = 384 threads = 12 warps):
//       * Consumer warps 0..7 (256 threads): 2 row-halves x 4 col-quarters; each warp holds 6 x 2
//         wmma::accumulator<16,16,16,float> fragments (96 x 32 tile per warp -> 192 x 128 per CTA).
//       * Producer warps 8..11 (128 threads): cooperatively load 64-wide FP16 activation slices and
//         decode Strata Q4S super-blocks to FP16 via single-rounding __float22half2_rn into the 2-stage
//         92,160 B SMEM ring, synchronized via PTX named barriers (bar.arrive / bar.sync).
//   - Epilogue: consumers sync on barrier 5 (256 threads), reuse the SMEM ring as 16x20 FP32 staging
//     per warp, and write coalesced float4 rows to Y.
//
// Included only from q4s_expert.cu under CUDA (!STRATA_USE_HIP && !__HIPCC__).
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)

#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

namespace hmma_grouped {

constexpr int kBN = 128;      // weight rows per CTA
constexpr int kMCap = 192;    // max routed tokens per CTA tile
constexpr int kKS = 64;       // K slice per ring stage
constexpr int kAP = 72;       // activation SMEM stride in halves (64 + 8 pad)
constexpr int kWP = 72;       // weight SMEM stride in halves (64 + 8 pad)
constexpr int kNT = 384;      // 8 consumer warps (0..7) + 4 producer warps (8..11)
constexpr int kCW = 8;        // consumer warps
constexpr int kPW = 4;        // producer warps

// 2-stage ring: 2 * (192*72 + 128*72) * 2 B = 92,160 B (+ 2,048 B LUT when C == 1 || C == 7 = 94,208 B <= 96 KiB)
constexpr size_t kStageActElems = static_cast<size_t>(kMCap) * kAP;
constexpr size_t kStageWgtElems = static_cast<size_t>(kBN) * kWP;
constexpr size_t kRingBytes = 2u * (kStageActElems + kStageWgtElems) * sizeof(__half);

template <int C>
constexpr size_t smem_bytes() {
    const size_t lut_b = (C == 1 || C == 7) ? 2048u : 0u;
    return kRingBytes + lut_b;
}

__device__ __forceinline__ void bar_arrive(int id, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("bar.arrive %0, %1;" : : "r"(id), "r"(count) : "memory");
#else
    (void) id; (void) count;
#endif
}

__device__ __forceinline__ void bar_sync(int id, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("bar.sync %0, %1;" : : "r"(id), "r"(count) : "memory");
#else
    (void) id; (void) count;
#endif
}

template <int C>
__device__ __forceinline__ void decode8_scaled_h2(uint32_t w0, uint32_t w1, float eff, __half2 (&out)[4]) {
    const bool is_sgn = ::strata::q4lite::code_signed(C);
    const float half_off = ::strata::q4lite::sk_half(C);
    const uint32_t p0 = is_sgn ? (w0 ^ 0x80808080u) : w0;
    const uint32_t p1 = is_sgn ? (w1 ^ 0x80808080u) : w1;
    const float bias = is_sgn ? 8388736.0f : (8388608.0f + half_off);
    const float q0 = (__uint_as_float((p0 & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q1 = (__uint_as_float(((p0 >> 8) & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q2 = (__uint_as_float(((p0 >> 16) & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q3 = (__uint_as_float(((p0 >> 24) & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q4 = (__uint_as_float((p1 & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q5 = (__uint_as_float(((p1 >> 8) & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q6 = (__uint_as_float(((p1 >> 16) & 0xFFu) | 0x4B000000u) - bias) * eff;
    const float q7 = (__uint_as_float(((p1 >> 24) & 0xFFu) | 0x4B000000u) - bias) * eff;
    out[0] = __float22half2_rn(make_float2(q0, q1));
    out[1] = __float22half2_rn(make_float2(q2, q3));
    out[2] = __float22half2_rn(make_float2(q4, q5));
    out[3] = __float22half2_rn(make_float2(q6, q7));
}

// 4P+8C FP16 WMMA grouped kernel for Strata Q4S super-blocks on Volta (sm_70) / Turing (sm_75).
// Uses existing tile_g / tile_j built with tile_n = kMCap (or single-pass chunks <= kMCap).
template <int C, bool DN>
__global__ void __launch_bounds__(kNT, 1)
k_q4s_hmma_4p8c(const unsigned long long* __restrict__ grp_ptr,
                const int32_t* __restrict__ grp_start,
                const int32_t* __restrict__ tile_g,
                const int32_t* __restrict__ tile_j,
                const int32_t* __restrict__ ntiles,
                const int32_t* __restrict__ ent_dst,
                const int32_t* __restrict__ ent_tok,
                const float* __restrict__ x_f32,
                float* __restrict__ out_f32,
                int rows, int K,
                const uint32_t* __restrict__ e8p,
                const uint32_t* __restrict__ trit) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750)
    extern __shared__ __align__(128) uint8_t smem[];
    const int ti = static_cast<int>(blockIdx.y);
    if (ti >= ntiles[0]) return;
    const int gidx = tile_g[ti];
    const int jt = tile_j[ti];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[gidx]));
    if (!blob) return;
    const int g0 = grp_start[gidx];
    const int g1 = grp_start[gidx + 1];
    const int first = g0 + jt * kMCap;
    const int nt = min(kMCap, g1 - first);
    if (nt <= 0) return;

    const auto* hdr = reinterpret_cast<const ::strata::core::Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + ::strata::core::kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);

    __half* s_act[2];
    __half* s_wgt[2];
    s_act[0] = reinterpret_cast<__half*>(smem);
    s_wgt[0] = s_act[0] + kStageActElems;
    s_act[1] = s_wgt[0] + kStageWgtElems;
    s_wgt[1] = s_act[1] + kStageActElems;
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kRingBytes);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kBN;
    const int nstages = K / kKS;
    const int nsb = K >> 8;
    constexpr int kSbb = ::strata::q4lite::sb_bytes(C);

    if constexpr (C == 7) {
        for (int i = tid; i < 512; i += kNT) s_tab[i] = e8p[i];
    } else if constexpr (C == 1) {
        for (int i = tid; i < 512; i += kNT) s_tab[i] = trit[i];
    }
    __syncthreads();

    if (warp >= kCW) {
        // ---- Producer warps 8..11 (128 threads): decode weights & convert activations to FP16 ----
        const int ptid = tid - kCW * 32;  // 0..127
        const int w_row = ptid;           // 1 weight row per producer thread (128 rows total)
        const int g_row = (row0 + w_row < rows) ? (row0 + w_row) : row0;
        const bool w_ok = (row0 + w_row < rows);
        const uint8_t* rowp = wbase + static_cast<size_t>(g_row) * static_cast<size_t>(nsb) * kSbb;

        for (int st = 0; st < nstages; ++st) {
            const int b = st & 1;
            if (st >= 2) bar_sync(3 + b, kNT);

            // 1) Activations: 192 tokens x 64 floats -> 128 producer threads each convert 96 floats (6 rows x 16)
            __half* adst = s_act[b];
            for (int r = ptid >> 2; r < kMCap; r += 32) {
                const int c16 = (ptid & 3) * 16;
                __half2* out2 = reinterpret_cast<__half2*>(adst + r * kAP + c16);
                if (r < nt) {
                    const int e = first + r;
                    const int tok = DN ? e : ent_tok[e];
                    const float4* xp = reinterpret_cast<const float4*>(
                        x_f32 + static_cast<size_t>(tok) * static_cast<size_t>(K) + st * kKS + c16);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 v = __ldg(xp + q);
                        out2[2 * q + 0] = __float22half2_rn(make_float2(v.x, v.y));
                        out2[2 * q + 1] = __float22half2_rn(make_float2(v.z, v.w));
                    }
                } else {
                    const __half2 z = __float2half2_rn(0.0f);
#pragma unroll
                    for (int q = 0; q < 8; ++q) out2[q] = z;
                }
            }

            // 2) Weights: 128 weight rows x 64 values (1 sub-block of a 256-value super-block)
            const int sb = st >> 2;
            const int g_sub = st & 3;
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * kSbb;
            const float D = w_ok ? __half2float(__ushort_as_half(
                                       static_cast<unsigned short>(blk[0] | (static_cast<uint32_t>(blk[1]) << 8))))
                                 : 0.0f;
            const float uf = __uint_as_float(static_cast<uint32_t>(blk[2 + g_sub]) | 0x4B000000u) - 8388608.0f;
            const float eff = w_ok ? (D * (uf * (1.0f / 255.0f))) : 0.0f;
            __half2* wdst2 = reinterpret_cast<__half2*>(s_wgt[b] + w_row * kWP);
#pragma unroll
            for (int seg = 0; seg < 8; ++seg) {
                uint32_t w0 = 0, w1 = 0;
                ::strata::kernels::unpack8_public<C>(blk, g_sub * 8 + seg, s_tab, w0, w1);
                __half2 h2[4];
                decode8_scaled_h2<C>(w0, w1, eff, h2);
                wdst2[seg * 4 + 0] = h2[0];
                wdst2[seg * 4 + 1] = h2[1];
                wdst2[seg * 4 + 2] = h2[2];
                wdst2[seg * 4 + 3] = h2[3];
            }

            bar_arrive(1 + b, kNT);
        }
    } else {
        // ---- Consumer warps 0..7 (256 threads): 2 row-halves (96 each) x 4 col-quarters (32 each) ----
        using namespace nvcuda::wmma;
        const int wm = warp >> 2;   // 0..1 (96 token rows each = 6 x 16)
        const int wn = warp & 3;    // 0..3 (32 weight rows each = 2 x 16)

        fragment<accumulator, 16, 16, 16, float> acc[6][2];
#pragma unroll
        for (int mi = 0; mi < 6; ++mi)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) fill_fragment(acc[mi][ni], 0.0f);

        for (int st = 0; st < nstages; ++st) {
            const int b = st & 1;
            bar_sync(1 + b, kNT);

            const __half* abase = s_act[b] + (wm * 96) * kAP;
            const __half* wbase_s = s_wgt[b] + (wn * 32) * kWP;

#pragma unroll
            for (int ks = 0; ks < kKS; ks += 16) {
                fragment<matrix_b, 16, 16, 16, __half, col_major> fb[2];
                load_matrix_sync(fb[0], wbase_s + 0 * kWP + ks, kWP);
                load_matrix_sync(fb[1], wbase_s + 16 * kWP + ks, kWP);
#pragma unroll
                for (int mi = 0; mi < 6; ++mi) {
                    fragment<matrix_a, 16, 16, 16, __half, row_major> fa;
                    load_matrix_sync(fa, abase + (mi * 16) * kAP + ks, kAP);
                    mma_sync(acc[mi][0], fa, fb[0], acc[mi][0]);
                    mma_sync(acc[mi][1], fa, fb[1], acc[mi][1]);
                }
            }

            if (st + 2 < nstages) bar_arrive(3 + b, kNT);
        }

        // Epilogue: consumers sync on barrier 5 (256 threads), reuse SMEM as 8 x (16 x 20) FP32 staging
        bar_sync(5, kCW * 32);
        constexpr int kEpLd = 20;
        float* ep_warp = reinterpret_cast<float*>(smem) + warp * (16 * kEpLd);

        for (int mi = 0; mi < 6; ++mi) {
            const int m0 = wm * 96 + mi * 16;
            if (m0 >= nt) break;
            for (int ni = 0; ni < 2; ++ni) {
                const int n0 = row0 + wn * 32 + ni * 16;
                if (n0 >= rows) continue;
                store_matrix_sync(ep_warp, acc[mi][ni], kEpLd, mem_row_major);
                __syncwarp();
                // 32 lanes write 16 rows x 16 floats via coalesced float4 stores (2 lanes/row -> 4 float4/row)
                for (int idx = lane; idx < 16 * 4; idx += 32) {
                    const int rm = idx >> 2;
                    const int c4 = (idx & 3) * 4;
                    if (m0 + rm < nt && n0 + c4 < rows) {
                        const int e = first + m0 + rm;
                        const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
                        const float4 v = *reinterpret_cast<const float4*>(ep_warp + rm * kEpLd + c4);
                        *reinterpret_cast<float4*>(out_f32 + dst_row * static_cast<size_t>(rows) + n0 + c4) = v;
                    }
                }
                __syncwarp();
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles;
    (void) ent_dst; (void) ent_tok; (void) x_f32; (void) out_f32; (void) rows; (void) K;
    (void) e8p; (void) trit;
    __trap();
#endif
}

}  // namespace hmma_grouped

#endif  // !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
