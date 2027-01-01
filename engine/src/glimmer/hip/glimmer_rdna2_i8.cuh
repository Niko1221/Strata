// RDNA2 prompt projections. Load IQ blocks once per token tile and consume
// their signed bytes directly in v_dot4. No expanded weight buffer in VRAM.
#pragma once
#include "glimmer_hip_wmma.cuh"

namespace strata::glimmer::rdna2::prompt {
using hip_wmma::detail::Q81Block;

// One work item expands 32 coefficients with one or two scales.
template <int Q> __device__ __forceinline__ void expand(const uint8_t* b, int i, int (&v)[8], float& d0, float& d1) {
    using namespace hip_wmma::detail;
    const float d = lds_f16(b);
    if constexpr (Q == 12 || Q == 13) { // Q4_K / Q5_K: two adjacent groups share each packed byte.
        const auto* scales = b + 4;
        const int sc = i < 4 ? scales[i] & 63 : (scales[i + 4] & 15) | ((scales[i - 4] >> 6) << 4);
        const int mn = i < 4 ? scales[i + 4] & 63 : (scales[i + 4] >> 4) | ((scales[i] >> 6) << 4);
        d0 = d * sc;
        d1 = -lds_f16(b + 2) * mn;
        constexpr int kQsOff = (Q == 13) ? 48 : 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t q = (lds_u32_a4(b + kQsOff + 32 * (i / 2) + 4 * j) >> (4 * (i % 2))) & 0x0f0f0f0fu;
            if constexpr (Q == 13) {
                q |= ((lds_u32_a4(b + 16 + 4 * j) >> i) & 0x01010101u) << 4;
            }
            v[j] = static_cast<int>(q);
        }
    } else if constexpr (Q == 14) { // Q6_K: 6-bit signed (q - 32), two 16-elem scales per 32-elem sub-block.
        const float dk = lds_f16(b + 208);
        d0 = dk * static_cast<float>(static_cast<int8_t>(b[192 + 2 * i + 0]));
        d1 = dk * static_cast<float>(static_cast<int8_t>(b[192 + 2 * i + 1]));
        const int n = i >> 2;
        const int sub = i & 3;
        const uint8_t* qlp = b + 64 * n + 32 * (sub & 1);
        const uint8_t* qhp = b + 128 + 32 * n;
        const int ql_sh = (sub >> 1) * 4;
        const int qh_sh = sub * 2;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t lo4 = (lds_u32_a2(qlp + 4 * j) >> ql_sh) & 0x0F0F0F0Fu;
            const uint32_t hi2 = ((lds_u32_a2(qhp + 4 * j) >> qh_sh) & 0x03030303u) << 4;
            v[j] = hip_dev::sub32_bytes(lo4 | hi2);
        }
    } else if constexpr (Q == 11) { // Q3_K: low two bits and inverted sign plane
        float scale[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int s = 2 * i + j;
            const int lo = (b[96 + s % 8] >> (4 * (s / 8))) & 15;
            const int hi = (b[104 + s % 4] >> (2 * (s / 4))) & 3;
            scale[j] = lds_f16(b + 108) * (lo + hi * 16 - 32);
        }
        d0 = scale[0];
        d1 = scale[1];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const auto lo = lds_u32_a2(b + 32 + 32 * (i / 4) + 4 * j) >> (2 * (i % 4));
            const auto neg = (~lds_u32_a2(b + 4 * j) >> i) & 0x01010101u;
            v[j] = hip_dev::vsub4(lo & 0x03030303u, neg << 2);
        }
    } else if constexpr (Q == 23 || Q == 52 || Q == 53) {
        // IQ4_XS and the two IQ3 native repacks share nibble order.
        const int offset = Q == 23 ? 8 : 0;
        const int sc = (b[(Q == 23 ? 4 : 128) + i / 2] >> (4 * (i % 2))) & 15;
        if constexpr (Q == 23) {
            const int hi = (lds_u16(b + 2) >> (2 * i)) & 3;
            d0 = d1 = d * (sc + 16 * hi - 32);
        } else {
            d0 = d1 = lds_f16(b + 132) * (1 + 2 * sc) * (Q == 52 ? 1.f : 0.5f);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto u = lds_u32_a4(b + offset + 16 * i + 4 * j);
            if constexpr (Q == 52) {
                v[j] = hip_dev::vsub4((u & 0x0f0f0f0fu) << 1, 0x0f0f0f0f);
                v[j + 4] = hip_dev::vsub4(((u >> 4) & 0x0f0f0f0fu) << 1, 0x0f0f0f0f);
            } else {
                const auto pair = Q == 23 ? hip_dev::iq4_lut16(u) : hip_dev::iq3xxs_lut16(u);
                v[j] = pair.x;
                v[j + 4] = pair.y;
            }
        }
    } else if constexpr (Q == 50) { // RP_Q2 (80 B): lossless IQ1_S/IQ1_M native repack
        const float d2 = lds_f16(b + 76) * 0.125f;
        const int sb = b[68 + i];
        d0 = d2 * static_cast<float>(2 * (sb & 15) + 1);
        d1 = d2 * static_cast<float>(2 * (sb >> 4) + 1);
        const uint32_t dmask = lds_u32_a4(b + 64);
        const uint32_t qw0 = lds_u32_a4(b + 8 * i + 0);
        const uint32_t qw1 = lds_u32_a4(b + 8 * i + 4);
        const bool n0a = ((dmask >> (4 * i + 0)) & 1u) != 0u;
        const bool n0b = ((dmask >> (4 * i + 1)) & 1u) != 0u;
        const bool n1a = ((dmask >> (4 * i + 2)) & 1u) != 0u;
        const bool n1b = ((dmask >> (4 * i + 3)) & 1u) != 0u;
        v[0] = hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw0 & 0xFFu), n0a);
        v[1] = hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw0 >> 8) & 0xFFu), n0a);
        v[2] = hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw0 >> 16) & 0xFFu), n0b);
        v[3] = hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw0 >> 24), n0b);
        v[4] = hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw1 & 0xFFu), n1a);
        v[5] = hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw1 >> 8) & 0xFFu), n1a);
        v[6] = hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw1 >> 16) & 0xFFu), n1b);
        v[7] = hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw1 >> 24), n1b);
    } else if constexpr (Q == 51) { // IQ2 native repack, eight signed triples per byte lane
        const int sc = b[96 + i];
        d0 = lds_f16(b + 104) * (0.125f + 0.25f * (sc & 15));
        d1 = lds_f16(b + 104) * (0.125f + 0.25f * (sc >> 4));
        const auto* p = b + 12 * i;
        const uint32_t first = lds_u32_a4(p), mid = lds_u32_a4(p + 4), last = lds_u32_a4(p + 8);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const auto u = lds_u32_a4(p + 4 * j);
            v[2 * j] = hip_dev::rp_q3_unpack4(u & 0x07070707u);
            v[2 * j + 1] = hip_dev::rp_q3_unpack4((u >> 3) & 0x07070707u);
        }
        v[6] = hip_dev::rp_q3_unpack4(((first >> 6) & 0x03030303u) | ((mid >> 4) & 0x04040404u));
        v[7] = hip_dev::rp_q3_unpack4(((last >> 6) & 0x03030303u) | ((mid >> 5) & 0x04040404u));
    } else if constexpr (Q == 18 || Q == 16) {
        const auto* q = b + 2 + i * 8;
        const auto z = lds_u32_a2(Q == 18 ? b + 66 + i * 4 : q + 4);
        d0 = d1 = d * (Q == 18 ? 0.25f : 0.125f) * (1 + 2 * (z >> 28));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned signs = ksigns_iq2xs_dev((z >> (7 * j)) & 127u);
            if constexpr (Q == 18) {
                v[2 * j] = hip_dev::iq_sign_negate(__ldg(&iq::c_iq3xxs_grid[q[2 * j]]), signs & 15);
                v[2 * j + 1] = hip_dev::iq_sign_negate(__ldg(&iq::c_iq3xxs_grid[q[2 * j + 1]]), signs >> 4);
            } else {
                iq_grid64_signed(__ldg(&iq::c_iq2xxs_grid[q[j]]), signs, v[2 * j], v[2 * j + 1]);
            }
        }
    } else if constexpr (Q == 21) {
        const unsigned hi = b[66 + i], sc = (b[106 + i / 2] >> (4 * (i % 2))) & 15;
        d0 = d1 = d * (1 + sc * 2);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned idx = b[2 + 8 * i + j] + (((hi >> j) & 1u) << 8);
            const unsigned signs = (b[74 + 4 * i + j / 2] >> (4 * (j % 2))) & 15;
            v[j] = hip_dev::iq_sign_negate(__ldg(&iq::c_iq3s_grid[idx]), signs);
        }
    } else {
        static_assert(Q == 17 || Q == 22);
        const unsigned sc = b[(Q == 17 ? 66 : 74) + i];
        d0 = d * 0.125f * (1 + 2 * (sc & 15));
        d1 = d * 0.125f * (1 + 2 * (sc >> 4));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = 4 * i + j;
            if constexpr (Q == 17) {
                const auto p = lds_u16(b + 2 + 2 * pos);
                iq_grid64_signed(__ldg(&iq::c_iq2xs_grid[p & 511]), ksigns_iq2xs_dev(p >> 9), v[2 * j], v[2 * j + 1]);
            } else {
                const unsigned idx = b[2 + pos] + (((b[66 + i] >> (2 * j)) & 3u) << 8);
                iq_grid64_signed(__ldg(&iq::c_iq2s_grid[idx]), b[34 + pos], v[2 * j], v[2 * j + 1]);
            }
        }
    }
}

// 16 x 8 lanes, each with a register tile of eight tokens by four rows.
// The reduction runs over complete 64-element slabs. K is a multiple of
// 256. Clamp only the loads of the last token tile, mask its stores.
template <int Q>
__global__ void __launch_bounds__(128) project_i8(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
                                                  float* __restrict__ y, int K, int N, int T) {
    constexpr int BS = hip_wmma::detail::Quant256Traits<Q>::kBlockBytes;
    constexpr bool HAS_MIN = (Q == 12 || Q == 13);
    constexpr int L = (Q == 11 || Q == 14 || Q == 17 || Q == 22 || Q == 50 || Q == 51) ? 2 : 1;
    constexpr int D = 8 / L;
    __shared__ int sw[2][8][64], sx[2][8][64];
    __shared__ float dw[2][HAS_MIN ? 2 : L][64], dx[2][64];
    __shared__ float sums[2][HAS_MIN ? 64 : 1];
    const int tid = threadIdx.x, n = tid % 16, t = tid / 16;
    const int n0 = 64 * blockIdx.x, t0 = 64 * blockIdx.y;
    const int row = tid / 2, halfk = tid % 2;
    const int token = min(t0 + row, T - 1);
    float acc[8][4] = {};
    for (int k = 0; k < K; k += 64) {
        const Q81Block a = x[static_cast<size_t>(token) * (K / 32) + k / 32 + halfk];
        int v[8];
        float d0, d1;
        const uint8_t* b = w + (static_cast<size_t>(n0 + row) * (K / 256) + k / 256) * BS;
        expand<Q>(b, (k / 32) % 8 + halfk, v, d0, d1);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sw[halfk][i][row] = v[i];
        dw[halfk][0][row] = d0;
        if constexpr (L == 2 || HAS_MIN)
            dw[halfk][1][row] = d1;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sx[halfk][i][row] = reinterpret_cast<const int*>(a.qs)[i];
        dx[halfk][row] = __half2float(__low2half(a.ds));
        if constexpr (HAS_MIN)
            sums[halfk][row] = __half2float(__high2half(a.ds));
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int l = 0; l < L; ++l) {
                int wreg[4][D];
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int i = 0; i < D; ++i)
                        wreg[j][i] = sw[h][l * D + i][n + 16 * j];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int u = t + 8 * m;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int dot = 0;
#pragma unroll
                        for (int i = 0; i < D; ++i)
                            dot = hip_dev::dp4a(wreg[j][i], sx[h][l * D + i][u], dot);
                        acc[m][j] = fmaf(static_cast<float>(dot), dx[h][u] * dw[h][l][n + 16 * j], acc[m][j]);
                        if constexpr (HAS_MIN)
                            acc[m][j] = fmaf(sums[h][u], dw[h][1][n + 16 * j], acc[m][j]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int u = t0 + t + 8 * m;
        if (u < T) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                y[static_cast<size_t>(u) * N + n0 + n + 16 * j] = acc[m][j];
        }
    }
}

// Native RDNA2 INT8 DP4A prefill for Q8_0 (34 B / 32 elems) and NVFP4 (36 B / 64 elems).
template <int Q>
__global__ void __launch_bounds__(128) project_i8_smallblk(const uint8_t* __restrict__ w, const Q81Block* __restrict__ x,
                                                           float* __restrict__ y, int K, int N, int T) {
    using namespace hip_wmma::detail;
    constexpr int L = (Q == 40) ? 2 : 1;
    constexpr int D = 8 / L;
    __shared__ int sw[2][8][64], sx[2][8][64];
    __shared__ float dw[2][L][64], dx[2][64];
    const int tid = threadIdx.x, n = tid % 16, t = tid / 16;
    const int n0 = 64 * blockIdx.x, t0 = 64 * blockIdx.y;
    const int row = tid / 2, halfk = tid % 2;
    const int token = min(t0 + row, T - 1);
    float acc[8][4] = {};
    for (int k = 0; k < K; k += 64) {
        const Q81Block a = x[static_cast<size_t>(token) * (K / 32) + k / 32 + halfk];
        int v[8];
        float d0, d1 = 0.0f;
        if constexpr (Q == 8) {
            const uint8_t* b = w + (static_cast<size_t>(n0 + row) * (K / 32) + k / 32 + halfk) * 34u;
            d0 = lds_f16(b);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = static_cast<int>(lds_u32_a2(b + 2 + 4 * j));
        } else {
            static_assert(Q == 40);
            const uint8_t* b = w + (static_cast<size_t>(n0 + row) * (K / 64) + k / 64) * 36u;
            const int s0 = halfk * 2;
            const int s1 = s0 + 1;
            d0 = nvfp4_ue4m3_half_dev(__ldg(b + s0));
            d1 = nvfp4_ue4m3_half_dev(__ldg(b + s1));
            const uint8_t* p0 = b + 4 + 8 * s0;
            const uint8_t* p1 = b + 4 + 8 * s1;
            const int2 u0 = hip_dev::fp4_lut16(lds_u32_a4(p0 + 0));
            const int2 u1 = hip_dev::fp4_lut16(lds_u32_a4(p0 + 4));
            const int2 w0 = hip_dev::fp4_lut16(lds_u32_a4(p1 + 0));
            const int2 w1 = hip_dev::fp4_lut16(lds_u32_a4(p1 + 4));
            v[0] = u0.x; v[1] = u1.x; v[2] = u0.y; v[3] = u1.y;
            v[4] = w0.x; v[5] = w1.x; v[6] = w0.y; v[7] = w1.y;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sw[halfk][i][row] = v[i];
        dw[halfk][0][row] = d0;
        if constexpr (L == 2)
            dw[halfk][1][row] = d1;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            sx[halfk][i][row] = reinterpret_cast<const int*>(a.qs)[i];
        dx[halfk][row] = __half2float(__low2half(a.ds));
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int l = 0; l < L; ++l) {
                int wreg[4][D];
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int i = 0; i < D; ++i)
                        wreg[j][i] = sw[h][l * D + i][n + 16 * j];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int u = t + 8 * m;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int dot = 0;
#pragma unroll
                        for (int i = 0; i < D; ++i)
                            dot = hip_dev::dp4a(wreg[j][i], sx[h][l * D + i][u], dot);
                        acc[m][j] = fmaf(static_cast<float>(dot), dx[h][u] * dw[h][l][n + 16 * j], acc[m][j]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int u = t0 + t + 8 * m;
        if (u < T) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                y[static_cast<size_t>(u) * N + n0 + n + 16 * j] = acc[m][j];
        }
    }
}

inline bool supported(int q, int K, int N) {
    if (K <= 0 || N <= 0 || (N % 64) != 0) return false;
    if (q == 8 || q == 40) return (K % 64) == 0;
    return (q == 11 || q == 12 || q == 13 || q == 14 || q == 16 || q == 17 || q == 18 || q == 21 ||
            q == 22 || q == 23 || q == 50 || q == 51 || q == 52 || q == 53) &&
           (K % 256) == 0;
}
inline void launch(int q, const void* w, const void* x, float* y, int K, int N, int T, hipStream_t stream) {
    hip_wmma::dispatch_stats().rdna2_i8_prefill.fetch_add(1, std::memory_order_relaxed);
    const dim3 grid(N / 64, (T + 63) / 64);
    if (q == 8) {
        project_i8_smallblk<8><<<grid, 128, 0, stream>>>(static_cast<const uint8_t*>(w), static_cast<const Q81Block*>(x), y, K, N, T);
        return;
    }
    if (q == 40) {
        project_i8_smallblk<40><<<grid, 128, 0, stream>>>(static_cast<const uint8_t*>(w), static_cast<const Q81Block*>(x), y, K, N, T);
        return;
    }
#define DISPATCH_IQ(Q)                                                                                                 \
    case Q:                                                                                                            \
        project_i8<Q>                                                                                                  \
            <<<grid, 128, 0, stream>>>(static_cast<const uint8_t*>(w), static_cast<const Q81Block*>(x), y, K, N, T);   \
        break
    switch (q) {
        DISPATCH_IQ(12);
        DISPATCH_IQ(13);
        DISPATCH_IQ(14);
        DISPATCH_IQ(11);
        DISPATCH_IQ(23);
        DISPATCH_IQ(50);
        DISPATCH_IQ(51);
        DISPATCH_IQ(52);
        DISPATCH_IQ(53);
        DISPATCH_IQ(16);
        DISPATCH_IQ(17);
        DISPATCH_IQ(18);
        DISPATCH_IQ(21);
        DISPATCH_IQ(22);
    }
#undef DISPATCH_IQ
}
} // namespace strata::glimmer::rdna2::prompt
