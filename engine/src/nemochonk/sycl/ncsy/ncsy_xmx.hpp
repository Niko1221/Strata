#pragma once
// =============================================================================
// ncsy_xmx.hpp - prefill GEMMs on the XMX (DPAS) units: fp16 x fp16 -> fp32 joint_matrix 8x16x16.
// The weights are decoded from their codec into a 16(k) x 16(n) packed fp16 tile in local memory (once per 32 / 64 activation rows),
// the activations are converted to fp16 once per matrix (X is normalised / FWHT-rotated, so fp16 keeps ~3 digits).
// =============================================================================
#include "ncsy_kernels.hpp"

namespace ncsy {

namespace jmx = sycl::ext::oneapi::experimental::matrix;

inline void to_half(sycl::queue& q, const float* x, sycl::half* y, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) { y[id[0]] = static_cast<sycl::half>(x[id[0]]); });
}

// 16 consecutive weights k0..k0+15 (k0 % 16 == 0) of row n of a matrix [N][K] in codec CODE, written as halves to out[0..15]
template <int CODE>
inline void decode16(const uint8_t* W, int N, int K, int n, int k0, const uint8_t* e8p, sycl::half* out) {
    if constexpr (CODE >= 2 && CODE <= 8) {
        constexpr int BS = (CODE == 2) ? 70 : (CODE == 3) ? 102 : (CODE == 4) ? 134 : (CODE == 5) ? 166 : (CODE == 6) ? 198 : (CODE == 7) ? 70 : 262;
        const int nsb = K >> 8;
        const uint8_t* bp = W + (static_cast<size_t>(n) * nsb + (k0 >> 8)) * BS;
        const int t0 = k0 & 255;
        const float eff = rd_half(bp) * (static_cast<float>(bp[2 + (t0 >> 6)]) * (1.0f / 255.0f));
        const uint8_t* pl = bp + 6;
#pragma unroll
        for (int j = 0; j < 16; ++j) out[j] = static_cast<sycl::half>(sb_weight<CODE>(pl, t0 + j, eff, e8p));
    } else if constexpr (CODE == C_MXFP4) {
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
        const float sc = ue8m0(sr[k0 >> 5]);
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            const int b = wr[(k0 + j) >> 1];
            out[j] = static_cast<sycl::half>(mx_lut(b & 15) * sc);
            out[j + 1] = static_cast<sycl::half>(mx_lut(b >> 4) * sc);
        }
    } else {  // BF16
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(W) + static_cast<size_t>(n) * K + k0;
#pragma unroll
        for (int j = 0; j < 16; ++j) out[j] = static_cast<sycl::half>(bf16f(wr[j]));
    }
}

// one sub-group: C[MT*8 rows][16 cols] += X[rows][K] * W[16 rows n0..n0+15][K]^T
//   Xh: activation rows (fp16, row stride K), row index base `xrow0`; valid rows `nrows` (<= MT*8); output rows written to
//   Y[(ymap ? ymap[yrow0 + r] : yrow0 + r) * ldy + n0 + l]
template <int CODE, int MT>
inline void xmx_tile(sycl::sub_group sg, const uint8_t* W, int N, int K, int n0, const sycl::half* Xh, int xrow0, int yrow0, int nrows,
                     float* Y, const int32_t* ymap, int ldy, const uint8_t* e8p, sycl::half* slm_b, float* slm_c) {
    const int l = static_cast<int>(sg.get_local_linear_id());
    jmx::joint_matrix<sycl::sub_group, float, jmx::use::accumulator, 8, 16> C[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) jmx::joint_matrix_fill(sg, C[m], 0.0f);
    constexpr int nmt_max = MT;
    const int nmt = (nrows + 7) >> 3;
    for (int k0 = 0; k0 < K; k0 += 32) {
        sycl::half w[16];
        decode16<CODE>(W, N, K, n0 + l, k0, e8p, w);
#pragma unroll
        for (int j = 0; j < 16; ++j) slm_b[(j >> 1) * 32 + l * 2 + (j & 1)] = w[j];
        decode16<CODE>(W, N, K, n0 + l, k0 + 16, e8p, w);
#pragma unroll
        for (int j = 0; j < 16; ++j) slm_b[256 + (j >> 1) * 32 + l * 2 + (j & 1)] = w[j];
        sycl::group_barrier(sg);
        jmx::joint_matrix<sycl::sub_group, sycl::half, jmx::use::b, 16, 16, jmx::layout::ext_intel_packed> B0, B1;
        jmx::joint_matrix_load(sg, B0, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(slm_b), 32);
        jmx::joint_matrix_load(sg, B1, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(slm_b + 256), 32);
#pragma unroll
        for (int m = 0; m < nmt_max; ++m) {
            if (m < nmt) {
                jmx::joint_matrix<sycl::sub_group, sycl::half, jmx::use::a, 8, 16, jmx::layout::row_major> A;
                const sycl::half* xp = Xh + static_cast<size_t>(xrow0 + m * 8) * K + k0;
                jmx::joint_matrix_load(sg, A, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(xp), K);
                jmx::joint_matrix_mad(sg, C[m], A, B0, C[m]);
                jmx::joint_matrix_load(sg, A, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(xp + 16), K);
                jmx::joint_matrix_mad(sg, C[m], A, B1, C[m]);
            }
        }
        sycl::group_barrier(sg);
    }
#pragma unroll
    for (int m = 0; m < nmt_max; ++m) {
        if (m < nmt) {
            jmx::joint_matrix_store(sg, C[m], sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(slm_c), 16, jmx::layout::row_major);
            sycl::group_barrier(sg);
            for (int r = 0; r < 8; ++r) {
                const int rr = m * 8 + r;
                if (rr < nrows) {
                    const int yr = ymap ? ymap[yrow0 + rr] : (yrow0 + rr);
                    Y[static_cast<size_t>(yr) * ldy + n0 + l] = slm_c[r * 16 + l];
                }
            }
            sycl::group_barrier(sg);
        }
    }
}

// dense: Y[M][N] = Xh[M][K] . W[N][K]^T   (N % 16 == 0, M >= 1; Xh must have 32 rows of slack past M)
template <int CODE, int MT>
inline void gemm_xmx_launch(sycl::queue& q, const uint8_t* W, int N, int K, const sycl::half* Xh, float* Y, int M, const uint8_t* e8p) {
    const int ntile = N / 16;
    const int mblk = (M + 8 * MT - 1) / (8 * MT);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> sb(sycl::range<1>(4 * 512), h);
        sycl::local_accessor<float, 1> sc(sycl::range<1>(4 * 128), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(mblk), ((static_cast<size_t>(ntile) + 3) / 4 * 4) * 16), sycl::range<2>(1, 64)),
                       [=](sycl::nd_item<2> it) NCSY_SG16 {
                           auto sg = it.get_sub_group();
                           const int mb = static_cast<int>(it.get_group(0));
                           const int sgi = static_cast<int>(it.get_local_id(1)) >> 4;
                           const int nt = static_cast<int>(it.get_group(1)) * 4 + sgi;
                           if (nt >= ntile) return;
                           const int m0 = mb * 8 * MT;
                           xmx_tile<CODE, MT>(sg, W, N, K, nt * 16, Xh, m0, m0, sycl::min(8 * MT, M - m0), Y, nullptr, N, e8p, sb.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 512, sc.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 128);
                       });
    });
}

// grouped: tiles of up to 32 rows (one expert matrix each); Y row = ymap ? ymap[row] : row, row stride N
inline void gemm_grouped_xmx(sycl::queue& q, const Tile* tiles, int ntiles, int N, int K, const sycl::half* Xh, float* Y, const int32_t* ymap, const uint8_t* e8p) {
    if (ntiles <= 0) return;
    const int ntile = N / 16;
    const size_t g1 = ((static_cast<size_t>(ntile) + 3) / 4 * 4) * 16;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> sb(sycl::range<1>(4 * 512), h);
        sycl::local_accessor<float, 1> sc(sycl::range<1>(4 * 128), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(ntiles), g1), sycl::range<2>(1, 64)), [=](sycl::nd_item<2> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const Tile tl = tiles[it.get_group(0)];
            const int sgi = static_cast<int>(it.get_local_id(1)) >> 4;
            const int nt = static_cast<int>(it.get_group(1)) * 4 + sgi;
            if (nt >= ntile) return;
            sycl::half* sbp = sb.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 512;
            float* scp = sc.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 128;
            switch (tl.code) {
                case C_S2K: xmx_tile<C_S2K, 4>(sg, tl.W, N, K, nt * 16, Xh, tl.row0, tl.row0, tl.nrows, Y, ymap, N, e8p, sbp, scp); break;
                case C_S3K: xmx_tile<C_S3K, 4>(sg, tl.W, N, K, nt * 16, Xh, tl.row0, tl.row0, tl.nrows, Y, ymap, N, e8p, sbp, scp); break;
                case C_S4K: xmx_tile<C_S4K, 4>(sg, tl.W, N, K, nt * 16, Xh, tl.row0, tl.row0, tl.nrows, Y, ymap, N, e8p, sbp, scp); break;
                case C_S5K: xmx_tile<C_S5K, 4>(sg, tl.W, N, K, nt * 16, Xh, tl.row0, tl.row0, tl.nrows, Y, ymap, N, e8p, sbp, scp); break;
                case C_S6K: xmx_tile<C_S6K, 4>(sg, tl.W, N, K, nt * 16, Xh, tl.row0, tl.row0, tl.nrows, Y, ymap, N, e8p, sbp, scp); break;
                case C_E8P: xmx_tile<C_E8P, 4>(sg, tl.W, N, K, nt * 16, Xh, tl.row0, tl.row0, tl.nrows, Y, ymap, N, e8p, sbp, scp); break;
                case C_S8K: xmx_tile<C_S8K, 4>(sg, tl.W, N, K, nt * 16, Xh, tl.row0, tl.row0, tl.nrows, Y, ymap, N, e8p, sbp, scp); break;
                default: xmx_tile<C_MXFP4, 4>(sg, tl.W, N, K, nt * 16, Xh, tl.row0, tl.row0, tl.nrows, Y, ymap, N, e8p, sbp, scp); break;
            }
        });
    });
}

inline bool gemm_xmx(sycl::queue& q, int code, const uint8_t* W, int N, int K, const sycl::half* Xh, float* Y, int M, const uint8_t* e8p) {
    if (N % 16 || K % 32) return false;
    switch (code) {
        case C_S2K: if (M >= 96) gemm_xmx_launch<C_S2K, 8>(q, W, N, K, Xh, Y, M, e8p); else gemm_xmx_launch<C_S2K, 4>(q, W, N, K, Xh, Y, M, e8p); break;
        case C_S3K: if (M >= 96) gemm_xmx_launch<C_S3K, 8>(q, W, N, K, Xh, Y, M, e8p); else gemm_xmx_launch<C_S3K, 4>(q, W, N, K, Xh, Y, M, e8p); break;
        case C_S4K: if (M >= 96) gemm_xmx_launch<C_S4K, 8>(q, W, N, K, Xh, Y, M, e8p); else gemm_xmx_launch<C_S4K, 4>(q, W, N, K, Xh, Y, M, e8p); break;
        case C_S5K: if (M >= 96) gemm_xmx_launch<C_S5K, 8>(q, W, N, K, Xh, Y, M, e8p); else gemm_xmx_launch<C_S5K, 4>(q, W, N, K, Xh, Y, M, e8p); break;
        case C_S6K: if (M >= 96) gemm_xmx_launch<C_S6K, 8>(q, W, N, K, Xh, Y, M, e8p); else gemm_xmx_launch<C_S6K, 4>(q, W, N, K, Xh, Y, M, e8p); break;
        case C_E8P: if (M >= 96) gemm_xmx_launch<C_E8P, 8>(q, W, N, K, Xh, Y, M, e8p); else gemm_xmx_launch<C_E8P, 4>(q, W, N, K, Xh, Y, M, e8p); break;
        case C_S8K: if (M >= 96) gemm_xmx_launch<C_S8K, 8>(q, W, N, K, Xh, Y, M, e8p); else gemm_xmx_launch<C_S8K, 4>(q, W, N, K, Xh, Y, M, e8p); break;
        case C_MXFP4: if (M >= 96) gemm_xmx_launch<C_MXFP4, 8>(q, W, N, K, Xh, Y, M, e8p); else gemm_xmx_launch<C_MXFP4, 4>(q, W, N, K, Xh, Y, M, e8p); break;
        case C_BF16: if (M >= 96) gemm_xmx_launch<C_BF16, 8>(q, W, N, K, Xh, Y, M, e8p); else gemm_xmx_launch<C_BF16, 4>(q, W, N, K, Xh, Y, M, e8p); break;
        default: return false;
    }
    return true;
}

}  // namespace ncsy
