#pragma once
// =============================================================================
// ncsy_xmx_i8.hpp - prefill GEMMs on the XMX units with INT8 operands (DPAS s8 x s8 -> s32, 8x16x32 per instruction).
// Trunk matrices in the repacked S8_K layout (C_S8R: int8 [N][K], fp16 group scales [N][K/64]) are used as they are (no weight decode into fp16 tiles);
// the activations are quantized once per chunk to int8 per row and 64 values (Xq, Sx).  Every 64-value group is accumulated in int32 and then scaled by
// sx[row][g] * sw[col][g] into float registers.
// =============================================================================
#include "ncsy_xmx.hpp"

namespace ncsy {

// Xq[m][k] = round(X[m][k] * 127 / max|X[m][64g..64g+63]|), Sx[m][g] = max / 127.  One sub-group per 64-group (4 values per lane).
inline void quant_rows64(sycl::queue& q, const float* X, int8_t* Xq, float* Sx, int M, int K) {
    const size_t ngr = static_cast<size_t>(M) * (K >> 6);
    const size_t gsz = (ngr * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t gi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (gi >= ngr) return;
            const sycl::vec<float, 4> v = *reinterpret_cast<const sycl::vec<float, 4>*>(X + gi * 64 + l * 4);
            float mx = sycl::fmax(sycl::fmax(sycl::fabs(v[0]), sycl::fabs(v[1])), sycl::fmax(sycl::fabs(v[2]), sycl::fabs(v[3])));
            mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
            const float inv = mx > 0.f ? 127.0f / mx : 0.f;
            uint32_t w = 0;
#pragma unroll
            for (int e = 0; e < 4; ++e) w |= (static_cast<uint32_t>(static_cast<int>(sycl::rint(v[e] * inv))) & 255u) << (8 * e);
            *reinterpret_cast<uint32_t*>(Xq + gi * 64 + l * 4) = w;
            if (l == 0) Sx[gi] = mx * (1.0f / 127.0f);
        });
    });
}

// relu2 + FWHT-128 (rows with flag set) + quantization to int8 per 64 values, one sub-group per 128-block (8 values per lane); same arithmetic as relu2, fwht128_flagged, quant_rows64.
inline void relu2_fwht_quant(sycl::queue& q, const float* Y, int8_t* Xq, float* Sx, int nrows, int K, const uint8_t* flag) {
    const int bpr = K >> 7;
    const size_t nblocks = static_cast<size_t>(nrows) * bpr;
    const size_t gsz = (nblocks * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t b = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (b >= nblocks) return;
            float v[8];
            const float* p = Y + b * 128 + l * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float c = 16.0f * sycl::tanh(p[e] * (1.0f / 16.0f));
                const float r = c > 0.f ? c : 0.f;
                v[e] = r * r;
            }
            if (flag[b / bpr]) {
#pragma unroll
                for (int s = 1; s < 8; s <<= 1) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if ((e & s) == 0) { const float a = v[e], c = v[e + s]; v[e] = a + c; v[e + s] = a - c; }
                    }
                }
#pragma unroll
                for (int s = 1; s < 16; s <<= 1) {
                    const bool hi = (l & s) != 0;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float o = sycl::permute_group_by_xor(sg, v[e], static_cast<unsigned>(s));
                        v[e] = hi ? (o - v[e]) : (v[e] + o);
                    }
                }
                constexpr float inv = 0.08838834764831845f;
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] *= inv;
            }
            float mx = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) mx = sycl::fmax(mx, sycl::fabs(v[e]));
#pragma unroll
            for (int s = 1; s < 8; s <<= 1) mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, static_cast<unsigned>(s)));  // the 8 lanes of one 64-group
            const float inv = mx > 0.f ? 127.0f / mx : 0.f;
            uint64_t w = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) w |= (static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int>(sycl::rint(v[e] * inv))) & 255u)) << (8 * e);
            *reinterpret_cast<uint64_t*>(Xq + b * 128 + l * 8) = w;
            if ((l & 7) == 0) Sx[b * 2 + (l >> 3)] = mx * (1.0f / 127.0f);
        });
    });
}

// Y[M][N] = X . W^T for W in the C_S8R layout.  One sub-group = MT*8 rows x 16 columns; N % 16 == 0, K % 64 == 0; Xq must have 8*MT rows of slack past M.
template <int MT>
inline void gemm_i8_launch(sycl::queue& q, const uint8_t* W, int N, int K, const int8_t* Xq, const float* Sx, float* Y, int M) {
    namespace jx = sycl::ext::oneapi::experimental::matrix;
    const int ntile = N / 16;
    const int mblk = (M + 8 * MT - 1) / (8 * MT);
    const int ng = K >> 6;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sb(sycl::range<1>(4 * 128), h);          // B tile 32 x 16 int8, VNNI-4 packed
        sycl::local_accessor<int32_t, 1> sc(sycl::range<1>(4 * 128), h);           // accumulator tile 8 x 16
        sycl::local_accessor<float, 1> ss(sycl::range<1>(4 * (16 + 8 * MT)), h);   // sw[16], sx[8 MT]
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(mblk), ((static_cast<size_t>(ntile) + 3) / 4 * 4) * 16), sycl::range<2>(1, 64)), [=](sycl::nd_item<2> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int mb = static_cast<int>(it.get_group(0));
            const int sgi = static_cast<int>(it.get_local_id(1)) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int nt = static_cast<int>(it.get_group(1)) * 4 + sgi;
            if (nt >= ntile) return;
            const int n0 = nt * 16, m0 = mb * 8 * MT;
            uint32_t* b32 = sb.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 128;
            int32_t* c32 = sc.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 128;
            float* sw = ss.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * (16 + 8 * MT);
            float* sx = sw + 16;
            const uint8_t* wrow = W + static_cast<size_t>(n0 + l) * K;
            const sycl::half* wsc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * K) + static_cast<size_t>(n0 + l) * ng;
            float acc[MT][8];
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[m][r] = 0.f;
            for (int g = 0; g < ng; ++g) {
                jx::joint_matrix<sycl::sub_group, int32_t, jx::use::accumulator, 8, 16> C[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) jx::joint_matrix_fill(sg, C[m], 0);
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const int k0 = g * 64 + hf * 32;
                    const sycl::vec<uint32_t, 8> wv = *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(wrow + k0);
#pragma unroll
                    for (int j = 0; j < 8; ++j) b32[j * 16 + l] = wv[j];
                    sycl::group_barrier(sg);
                    jx::joint_matrix<sycl::sub_group, int8_t, jx::use::b, 32, 16, jx::layout::ext_intel_packed> B;
                    jx::joint_matrix_load(sg, B, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32)), 64);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A;
                        jx::joint_matrix_load(sg, A, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(Xq + static_cast<size_t>(m0 + 8 * m) * K + k0), K);
                        jx::joint_matrix_mad(sg, C[m], A, B, C[m]);
                    }
                    sycl::group_barrier(sg);
                }
                sw[l] = static_cast<float>(wsc[g]);
                for (int r = l; r < 8 * MT; r += 16) sx[r] = (m0 + r < M) ? Sx[static_cast<size_t>(m0 + r) * ng + g] : 0.f;
                sycl::group_barrier(sg);
                const float swl = sw[l];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    jx::joint_matrix_store(sg, C[m], sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(c32), 16, jx::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) acc[m][r] += static_cast<float>(c32[r * 16 + l]) * (sx[8 * m + r] * swl);
                    sycl::group_barrier(sg);
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = m0 + 8 * m + r;
                    if (row < M) Y[static_cast<size_t>(row) * N + n0 + l] = acc[m][r];
                }
        });
    });
}


inline void gemm_i8(sycl::queue& q, const uint8_t* W, int N, int K, const int8_t* Xq, const float* Sx, float* Y, int M) {
    // MT=4 (32 rows/sub-group): zero register spills and 2x Xe2 occupancy vs MT=8
    gemm_i8_launch<4>(q, W, N, K, Xq, Sx, Y, M);
}

// Carry-free SWAR unpack of 2 packed nibble bytes (4 weights q in [0..15]) -> 4 signed int8 holding (2*q - 15) in [-15, +15].
inline uint32_t s4_unpack4_i8(uint32_t b2) {
    const uint32_t n0 = b2 & 15u, n1 = (b2 >> 4) & 15u, n2 = (b2 >> 8) & 15u, n3 = (b2 >> 12) & 15u;
    const uint32_t q2 = (n0 << 1) | (n1 << 9) | (n2 << 17) | (n3 << 25);
    return (q2 + 0x71717171u) ^ 0x80808080u;
}

// Y[M][N] = X . W^T for W in native C_S4R layout (q4 [N][K/2], fp16 half-scales [N][K/64]).
// Unpacks 16 bytes -> 32 signed int8 weights directly into SLM B-tile for s8 x s8 -> s32 XMX DPAS (0 register spills).
template <int MT>
inline void gemm_i8_s4r_launch(sycl::queue& q, const uint8_t* W, int N, int K, const int8_t* Xq, const float* Sx, float* Y, int M) {
    namespace jx = sycl::ext::oneapi::experimental::matrix;
    const int ntile = N / 16;
    const int mblk = (M + 8 * MT - 1) / (8 * MT);
    const int ng = K >> 6;
    const size_t halfK = static_cast<size_t>(K) >> 1;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sb(sycl::range<1>(4 * 128), h);
        sycl::local_accessor<int32_t, 1> sc(sycl::range<1>(4 * 128), h);
        sycl::local_accessor<float, 1> ss(sycl::range<1>(4 * (16 + 8 * MT)), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(mblk), ((static_cast<size_t>(ntile) + 3) / 4 * 4) * 16), sycl::range<2>(1, 64)), [=](sycl::nd_item<2> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int mb = static_cast<int>(it.get_group(0));
            const int sgi = static_cast<int>(it.get_local_id(1)) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int nt = static_cast<int>(it.get_group(1)) * 4 + sgi;
            if (nt >= ntile) return;
            const int n0 = nt * 16, m0 = mb * 8 * MT;
            uint32_t* b32 = sb.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 128;
            int32_t* c32 = sc.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 128;
            float* sw = ss.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * (16 + 8 * MT);
            float* sx = sw + 16;
            const uint8_t* wrow = W + static_cast<size_t>(n0 + l) * halfK;
            const sycl::half* wsc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * halfK) + static_cast<size_t>(n0 + l) * ng;
            float acc[MT][8];
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[m][r] = 0.f;
            for (int g = 0; g < ng; ++g) {
                jx::joint_matrix<sycl::sub_group, int32_t, jx::use::accumulator, 8, 16> C[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) jx::joint_matrix_fill(sg, C[m], 0);
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const int k0 = g * 64 + hf * 32;
                    const sycl::vec<uint32_t, 4> qw = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wrow + (k0 >> 1));
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t u = qw[j];
                        b32[(2 * j + 0) * 16 + l] = s4_unpack4_i8(u & 0xFFFFu);
                        b32[(2 * j + 1) * 16 + l] = s4_unpack4_i8(u >> 16);
                    }
                    sycl::group_barrier(sg);
                    jx::joint_matrix<sycl::sub_group, int8_t, jx::use::b, 32, 16, jx::layout::ext_intel_packed> B;
                    jx::joint_matrix_load(sg, B, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32)), 64);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A;
                        jx::joint_matrix_load(sg, A, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(Xq + static_cast<size_t>(m0 + 8 * m) * K + k0), K);
                        jx::joint_matrix_mad(sg, C[m], A, B, C[m]);
                    }
                    sycl::group_barrier(sg);
                }
                sw[l] = static_cast<float>(wsc[g]);
                for (int r = l; r < 8 * MT; r += 16) sx[r] = (m0 + r < M) ? Sx[static_cast<size_t>(m0 + r) * ng + g] : 0.f;
                sycl::group_barrier(sg);
                const float swl = sw[l];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    jx::joint_matrix_store(sg, C[m], sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(c32), 16, jx::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) acc[m][r] += static_cast<float>(c32[r * 16 + l]) * (sx[8 * m + r] * swl);
                    sycl::group_barrier(sg);
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = m0 + 8 * m + r;
                    if (row < M) Y[static_cast<size_t>(row) * N + n0 + l] = acc[m][r];
                }
        });
    });
}

inline void gemm_i8_s4r(sycl::queue& q, const uint8_t* W, int N, int K, const int8_t* Xq, const float* Sx, float* Y, int M) {
    gemm_i8_s4r_launch<4>(q, W, N, K, Xq, Sx, Y, M);
}


// ---------------------------------------------------------------------------------------------------------------------------------------------
// Grouped expert GEMMs (MXFP4 / S2_E8P / S3_K weights decoded to int8 tiles; activations int8 per row and 64 values).
// Tables (device, built once): [0,2048) E8P magnitudes, [2048,4096) their negatives as bytes, [4096,4608) MXFP4 byte -> two int8 (2 x E2M1).
// A K = 32 step of one column: 8 packed words of 4 int8 weights plus the float scale of the weight group (weight = scale * int8 value).
// ---------------------------------------------------------------------------------------------------------------------------------------------
inline uint32_t spread_nib(uint32_t nib) { return ((nib * 0x00204081u) & 0x01010101u); }  // 4 bits -> 0/1 per byte

template <int CODE>
inline float fill_b_i8(const uint8_t* W, int N, int K, int n, int k0, const uint8_t* tab, uint32_t* w) {
    if constexpr (CODE == C_E8P) {
        const uint8_t* bp = W + (static_cast<size_t>(n) * (K >> 8) + (k0 >> 8)) * 70;
        const int t0 = k0 & 255;
        const float eff = rd_half(bp) * div255(bp[2 + (t0 >> 6)]);
        const uint8_t* pl = bp + 6 + (t0 >> 2);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t cw = *reinterpret_cast<const uint16_t*>(pl + 2 * b);
            const uint64_t pos = *reinterpret_cast<const uint64_t*>(tab + (cw & 255u) * 8), neg = *reinterpret_cast<const uint64_t*>(tab + 2048 + (cw & 255u) * 8);
            const uint32_t sgn = cw >> 8;
            const uint32_t m0 = spread_nib(sgn & 15u) * 255u, m1 = spread_nib(sgn >> 4) * 255u;
            w[2 * b] = (static_cast<uint32_t>(pos) & ~m0) | (static_cast<uint32_t>(neg) & m0);
            w[2 * b + 1] = (static_cast<uint32_t>(pos >> 32) & ~m1) | (static_cast<uint32_t>(neg >> 32) & m1);
        }
        return eff;
    } else if constexpr (CODE == C_S3K) {
        const uint8_t* bp = W + (static_cast<size_t>(n) * (K >> 8) + (k0 >> 8)) * 102;
        const int t0 = k0 & 255;
        const float eff = rd_half(bp) * div255(bp[2 + (t0 >> 6)]) * 0.5f;
        const uint8_t* pl = bp + 6;
        const uint16_t* lo = reinterpret_cast<const uint16_t*>(pl + (t0 >> 2));        // 8 bytes: 2 bits x 32 weights
        const uint16_t* hi = reinterpret_cast<const uint16_t*>(pl + 64 + (t0 >> 3));   // 4 bytes: 1 bit x 32 weights
        uint32_t L[4], H = static_cast<uint32_t>(hi[0]) | (static_cast<uint32_t>(hi[1]) << 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) L[i] = lo[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) {  // weights 4j .. 4j+3: low bits from byte j of the 8 low bytes, high bits from nibble j of H
            const uint32_t b = (L[j >> 1] >> (8 * (j & 1))) & 255u;
            const uint32_t e = (b | (b << 6) | (b << 12) | (b << 18)) & 0x03030303u;
            const uint32_t q = e | (spread_nib((H >> (4 * j)) & 15u) << 2);
            w[j] = (((q << 1) | 0x80808080u) - 0x07070707u) ^ 0x80808080u;  // 2q - 7 per byte
        }
        return eff;
    } else {  // C_MXFP4
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1) + (k0 >> 1);
        const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5) + (k0 >> 5);
        const uint16_t* mx = reinterpret_cast<const uint16_t*>(tab + 4096);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(wr);  // 4-byte aligned (the w2 slab offset is a multiple of 8)
        const uint32_t v[4] = {wp[0], wp[1], wp[2], wp[3]};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = v[j];
            w[2 * j] = static_cast<uint32_t>(mx[u & 255u]) | (static_cast<uint32_t>(mx[(u >> 8) & 255u]) << 16);
            w[2 * j + 1] = static_cast<uint32_t>(mx[(u >> 16) & 255u]) | (static_cast<uint32_t>(mx[u >> 24]) << 16);
        }
        return 0.5f * ue8m0(sr[0]);
    }
}

// one sub-group: nrows (<= 8 MT) rows of the activation block [xrow0..) x 16 output columns of one expert matrix
template <int CODE, int MT>
inline void xmx_tile_i8(sycl::sub_group sg, const uint8_t* W, int N, int K, int n0, const int8_t* Xq, const float* Sx, int xrow0, int nrows, float* Y, const int32_t* ymap, int ldy,
                        const uint8_t* tab, uint32_t* b32, int32_t* c32) {
    namespace jx = sycl::ext::oneapi::experimental::matrix;
    const int l = static_cast<int>(sg.get_local_linear_id());
    const int ng = K >> 6;
    float acc[MT][8];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[m][r] = 0.f;
    const int nmt = (nrows + 7) >> 3;
    constexpr int KS = (CODE == C_MXFP4) ? 32 : 64;  // MXFP4 has a scale per 32 values; E8P / S3_K per 64 (like the activations)
    for (int k0 = 0; k0 < K; k0 += KS) {
        uint32_t w[8];
        const float swl = fill_b_i8<CODE>(W, N, K, n0 + l, k0, tab, w);
#pragma unroll
        for (int j = 0; j < 8; ++j) b32[j * 16 + l] = w[j];
        if constexpr (KS == 64) {
            uint32_t w2[8];
            fill_b_i8<CODE>(W, N, K, n0 + l, k0 + 32, tab, w2);
#pragma unroll
            for (int j = 0; j < 8; ++j) b32[128 + j * 16 + l] = w2[j];
        }
        sycl::group_barrier(sg);
        jx::joint_matrix<sycl::sub_group, int8_t, jx::use::b, 32, 16, jx::layout::ext_intel_packed> B, B2;
        jx::joint_matrix_load(sg, B, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32)), 64);
        if constexpr (KS == 64) jx::joint_matrix_load(sg, B2, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32 + 128)), 64);
        const int g = k0 >> 6;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < nmt) {
                jx::joint_matrix<sycl::sub_group, int32_t, jx::use::accumulator, 8, 16> C;
                jx::joint_matrix_fill(sg, C, 0);
                jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A;
                jx::joint_matrix_load(sg, A, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(Xq + static_cast<size_t>(xrow0 + 8 * m) * K + k0), K);
                jx::joint_matrix_mad(sg, C, A, B, C);
                if constexpr (KS == 64) {
                    jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A2;
                    jx::joint_matrix_load(sg, A2, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(Xq + static_cast<size_t>(xrow0 + 8 * m) * K + k0 + 32), K);
                    jx::joint_matrix_mad(sg, C, A2, B2, C);
                }
                jx::joint_matrix_store(sg, C, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(c32), 16, jx::layout::row_major);
                sycl::group_barrier(sg);
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[m][r] += static_cast<float>(c32[r * 16 + l]) * (Sx[static_cast<size_t>(xrow0 + 8 * m + r) * ng + g] * swl);
                sycl::group_barrier(sg);
            }
        }
        sycl::group_barrier(sg);
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 8 * m + r;
            if (rr < nrows) {
                const int yr = ymap ? ymap[xrow0 + rr] : (xrow0 + rr);
                Y[static_cast<size_t>(yr) * ldy + n0 + l] = acc[m][r];
            }
        }
}

// grouped: tiles of up to 8*MT rows (one expert matrix each, codec 7 / 3 / 9 only); Xq / Sx hold the quantized activation rows (row0 indexes them).
// Caches the 4608-byte E8P/MXFP4 lookup table in work-group SLM once per group to eliminate global table traffic in the inner K loop.
template <int MT>
inline void gemm_grouped_i8_mt(sycl::queue& q, const Tile* tiles, int ntiles, int N, int K, const int8_t* Xq, const float* Sx, float* Y, const int32_t* ymap, const uint8_t* tab) {
    if (ntiles <= 0) return;
    const int ntile = N / 16;
    const size_t g1 = ((static_cast<size_t>(ntile) + 3) / 4 * 4) * 16;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sb(sycl::range<1>(4 * 256), h);
        sycl::local_accessor<int32_t, 1> sc(sycl::range<1>(4 * 128), h);
        sycl::local_accessor<uint32_t, 1> stab(sycl::range<1>(4608 / 4), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(ntiles), g1), sycl::range<2>(1, 64)), [=](sycl::nd_item<2> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_id(1));
            const uint32_t* tab32 = reinterpret_cast<const uint32_t*>(tab);
            for (int i = tid; i < 4608 / 4; i += 64) stab[i] = tab32[i];
            sycl::group_barrier(it.get_group());
            const Tile tl = tiles[it.get_group(0)];
            const int sgi = tid >> 4;
            const int nt = static_cast<int>(it.get_group(1)) * 4 + sgi;
            if (nt >= ntile) return;
            uint32_t* b32 = sb.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 256;
            int32_t* c32 = sc.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 128;
            const uint8_t* ltab = reinterpret_cast<const uint8_t*>(stab.get_multi_ptr<sycl::access::decorated::no>().get());
            switch (tl.code) {
                case C_E8P: xmx_tile_i8<C_E8P, MT>(sg, tl.W, N, K, nt * 16, Xq, Sx, tl.row0, tl.nrows, Y, ymap, N, ltab, b32, c32); break;
                case C_S3K: xmx_tile_i8<C_S3K, MT>(sg, tl.W, N, K, nt * 16, Xq, Sx, tl.row0, tl.nrows, Y, ymap, N, ltab, b32, c32); break;
                default: xmx_tile_i8<C_MXFP4, MT>(sg, tl.W, N, K, nt * 16, Xq, Sx, tl.row0, tl.nrows, Y, ymap, N, ltab, b32, c32); break;
            }
        });
    });
}

inline void gemm_grouped_i8(sycl::queue& q, const Tile* tiles, int ntiles, int N, int K, const int8_t* Xq, const float* Sx, float* Y, const int32_t* ymap, const uint8_t* tab, int tile_rows = 32) {
    (void)tile_rows;
    // MT=4 (32-row tiles): zero register spills and better load balance across MoE experts
    gemm_grouped_i8_mt<4>(q, tiles, ntiles, N, K, Xq, Sx, Y, ymap, tab);
}

}  // namespace ncsy
