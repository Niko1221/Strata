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


// Carry-free SWAR unpack of 2 packed nibble bytes (4 weights q in [0..15]) -> 4 signed int8 holding (2*q - 15) in [-15, +15].
inline uint32_t s4_unpack4_i8(uint32_t b2) {
    const uint32_t n0 = b2 & 15u, n1 = (b2 >> 4) & 15u, n2 = (b2 >> 8) & 15u, n3 = (b2 >> 12) & 15u;
    const uint32_t q2 = (n0 << 1) | (n1 << 9) | (n2 << 17) | (n3 << 25);
    return (q2 + 0x71717171u) ^ 0x80808080u;
}

// 2D SLM-tiled INT8 XMX GEMM: 16 SG16 sub-groups (4 M-SGs x 4 N-SGs = 256 threads) per 128x64 output tile.
// Fuses a full K=64 quantization group per barrier pair (2x B-load parallelism, 2.5x fewer WG barriers, 0 spills!).
template <bool IS_S4>
inline void gemm_i8_2d_launch(sycl::queue& q, const uint8_t* W, int N, int K, const int8_t* Xq, const float* Sx, float* Y, int M) {
    namespace jx = sycl::ext::oneapi::experimental::matrix;
    const int nblk = (N + 63) / 64;
    const int mblk = (M + 127) / 128;
    const int ng = K >> 6;
    const size_t wstride = IS_S4 ? (static_cast<size_t>(K) >> 1) : static_cast<size_t>(K);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sb(sycl::range<1>(4 * 256), h);    // 4 KB: 4 N-SGs x 2 halves x (32x16 int8 VNNI-4)
        sycl::local_accessor<uint32_t, 1> sa(sycl::range<1>(128 * 16), h);   // 8 KB: 128 rows x 64 int8 (row-major)
        sycl::local_accessor<int32_t, 1> sc(sycl::range<1>(16 * 128), h);    // 8 KB: 16 SGs x (8x16 int32)
        sycl::local_accessor<float, 1> sw(sycl::range<1>(64), h);
        sycl::local_accessor<float, 1> sx(sycl::range<1>(128), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(mblk), static_cast<size_t>(nblk) * 256), sycl::range<2>(1, 256)),
                       [=](sycl::nd_item<2> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int mb = static_cast<int>(it.get_group(0));
            const int nb = static_cast<int>(it.get_group(1));
            const int tid = static_cast<int>(it.get_local_id(1));  // 0..255
            const int sgi = tid >> 4;                              // 0..15
            const int m_sg = sgi >> 2;                             // 0..3
            const int n_sg = sgi & 3;                              // 0..3
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int m0 = mb * 128;
            const int n0 = nb * 64;
            const int col = n0 + n_sg * 16 + l;
            const bool valid_col = (col < N);

            uint32_t* sb_base = sb.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* sa_base = sa.get_multi_ptr<sycl::access::decorated::no>().get();
            int32_t* c32 = sc.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 128;
            const uint8_t* wrow = valid_col ? (W + static_cast<size_t>(col) * wstride) : W;
            const sycl::half* wsc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * wstride);

            float acc[4][8];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[m][r] = 0.f;

            const int a_row = tid >> 1;      // 0..127
            const int a_half = tid & 1;      // 0..1 (32 bytes each)
            const bool valid_arow = (m0 + a_row < M);
            const int8_t* a_row_ptr = valid_arow ? (Xq + static_cast<size_t>(m0 + a_row) * K) : Xq;

            for (int g = 0; g < ng; ++g) {
                const int gk = g * 64;
                // 1. 128 threads (m_sg == 0 -> hf=0, m_sg == 1 -> hf=1) load full 64x64 B tile in parallel!
                if (m_sg < 2) {
                    const int hf = m_sg;
                    const int k0 = gk + hf * 32;
                    uint32_t* b32 = sb_base + n_sg * 256 + hf * 128;
                    if (valid_col) {
                        if constexpr (IS_S4) {
                            const sycl::vec<uint32_t, 4> qw = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wrow + (k0 >> 1));
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t u = qw[j];
                                b32[(2 * j + 0) * 16 + l] = s4_unpack4_i8(u & 0xFFFFu);
                                b32[(2 * j + 1) * 16 + l] = s4_unpack4_i8(u >> 16);
                            }
                        } else {
                            const sycl::vec<uint32_t, 8> wv = *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(wrow + k0);
#pragma unroll
                            for (int j = 0; j < 8; ++j) b32[j * 16 + l] = wv[j];
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) b32[j * 16 + l] = 0u;
                    }
                }
                // 2. All 256 threads cooperatively load full 128x64 A tile (32B/thread coalesced!)
                {
                    uint32_t* adst = sa_base + a_row * 16 + a_half * 8;
                    if (valid_arow) {
                        const sycl::vec<uint32_t, 4> av0 = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(a_row_ptr + gk + a_half * 32);
                        const sycl::vec<uint32_t, 4> av1 = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(a_row_ptr + gk + a_half * 32 + 16);
                        adst[0] = av0[0]; adst[1] = av0[1]; adst[2] = av0[2]; adst[3] = av0[3];
                        adst[4] = av1[0]; adst[5] = av1[1]; adst[6] = av1[2]; adst[7] = av1[3];
                    } else {
                        for (int j = 0; j < 8; ++j) adst[j] = 0u;
                    }
                }
                // 3. Load scales sw[64] and sx[128] before the single compute barrier
                if (tid < 64) sw[tid] = (n0 + tid < N) ? static_cast<float>(wsc[static_cast<size_t>(n0 + tid) * ng + g]) : 0.f;
                if (tid < 128) sx[tid] = (m0 + tid < M) ? Sx[static_cast<size_t>(m0 + tid) * ng + g] : 0.f;

                sycl::group_barrier(it.get_group());

                jx::joint_matrix<sycl::sub_group, int32_t, jx::use::accumulator, 8, 16> C[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) jx::joint_matrix_fill(sg, C[m], 0);
                jx::joint_matrix<sycl::sub_group, int8_t, jx::use::b, 32, 16, jx::layout::ext_intel_packed> B0, B1;
                jx::joint_matrix_load(sg, B0, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(sb_base + n_sg * 256)), 64);
                jx::joint_matrix_load(sg, B1, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(sb_base + n_sg * 256 + 128)), 64);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int8_t* asm_ptr = reinterpret_cast<const int8_t*>(sa_base + (m_sg * 32 + 8 * m) * 16);
                    jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A0, A1;
                    jx::joint_matrix_load(sg, A0, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(asm_ptr), 64);
                    jx::joint_matrix_mad(sg, C[m], A0, B0, C[m]);
                    jx::joint_matrix_load(sg, A1, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(asm_ptr + 32), 64);
                    jx::joint_matrix_mad(sg, C[m], A1, B1, C[m]);
                }
                const float swl = sw[n_sg * 16 + l];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    jx::joint_matrix_store(sg, C[m], sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(c32), 16, jx::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) acc[m][r] += static_cast<float>(c32[r * 16 + l]) * (sx[m_sg * 32 + 8 * m + r] * swl);
                    sycl::group_barrier(sg);
                }
                sycl::group_barrier(it.get_group());
            }
            if (valid_col) {
#pragma unroll
                for (int m = 0; m < 4; ++m)
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int row = m0 + m_sg * 32 + 8 * m + r;
                        if (row < M) Y[static_cast<size_t>(row) * N + col] = acc[m][r];
                    }
            }
        });
    });
}

inline void gemm_i8(sycl::queue& q, const uint8_t* W, int N, int K, const int8_t* Xq, const float* Sx, float* Y, int M) {
    if (M >= 96 && N >= 768) gemm_i8_2d_launch<false>(q, W, N, K, Xq, Sx, Y, M);
    else gemm_i8_launch<4>(q, W, N, K, Xq, Sx, Y, M);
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
    if (M >= 96 && N >= 768) gemm_i8_2d_launch<true>(q, W, N, K, Xq, Sx, Y, M);
    else gemm_i8_s4r_launch<4>(q, W, N, K, Xq, Sx, Y, M);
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

// 2D SLM-tiled grouped expert GEMM body: 2 M-SGs x 4 N-SGs = 8 SGs (128 threads) per 64x64 tile.
// Shares decoded B weights across 2 M-SGs (2x fewer expert weight decodes/reads for >32-row experts!),
// shares quantized A activations & Sx scales in SLM across all 4 N-SGs (4x fewer Xq reads, 32x fewer Sx reads!).
template <int CODE>
inline void xmx_tile_i8_2d(sycl::nd_item<2> it, sycl::sub_group sg, const uint8_t* W, int N, int K, int n0,
                           const int8_t* Xq, const float* Sx, int xrow0, int nrows, float* Y, const int32_t* ymap, int ldy,
                           const uint8_t* ltab, uint32_t* sb_base, uint32_t* sa_base, int32_t* c32, float* sw, float* sx) {
    namespace jx = sycl::ext::oneapi::experimental::matrix;
    const int tid = static_cast<int>(it.get_local_id(1));  // 0..127
    const int sgi = tid >> 4;                              // 0..7
    const int m_sg = sgi >> 2;                             // 0..1
    const int n_sg = sgi & 3;                              // 0..3
    const int l = static_cast<int>(sg.get_local_linear_id());
    const int col = n0 + n_sg * 16 + l;
    const bool valid_col = (col < N);
    const int ng = K >> 6;
    constexpr int KS = (CODE == C_MXFP4) ? 32 : 64;
    constexpr int SA_STRIDE_U32 = KS >> 2;  // 8 for MXFP4, 16 for E8P/S3K

    float acc[4][8];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[m][r] = 0.f;

    const int my_rows = nrows - m_sg * 32;
    const int nmt = (my_rows > 0) ? ((sycl::min(32, my_rows) + 7) >> 3) : 0;
    const int a_row = tid >> 1;      // 0..63
    const int a_half = tid & 1;      // 0..1
    const bool valid_arow = (a_row < nrows);
    const int8_t* a_ptr = valid_arow ? (Xq + static_cast<size_t>(xrow0 + a_row) * K) : Xq;

    for (int k0 = 0; k0 < K; k0 += KS) {
        // 1. m_sg == 0 (64 threads) decodes 64 cols x KS weights once into sb + sw
        if (m_sg == 0) {
            uint32_t* b32 = sb_base + n_sg * 256;
            if (valid_col) {
                uint32_t w[8];
                sw[n_sg * 16 + l] = fill_b_i8<CODE>(W, N, K, col, k0, ltab, w);
#pragma unroll
                for (int j = 0; j < 8; ++j) b32[j * 16 + l] = w[j];
                if constexpr (KS == 64) {
                    uint32_t w2[8];
                    fill_b_i8<CODE>(W, N, K, col, k0 + 32, ltab, w2);
#pragma unroll
                    for (int j = 0; j < 8; ++j) b32[128 + j * 16 + l] = w2[j];
                }
            } else {
                sw[n_sg * 16 + l] = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) b32[j * 16 + l] = 0u;
                if constexpr (KS == 64) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) b32[128 + j * 16 + l] = 0u;
                }
            }
        }
        // 2. All 128 threads cooperatively load A tile (nrows x KS int8) into sa (16B coalesced!)
        if constexpr (KS == 32) {
            uint32_t* adst = sa_base + a_row * SA_STRIDE_U32 + a_half * 4;
            if (valid_arow) {
                const sycl::vec<uint32_t, 4> av = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(a_ptr + k0 + a_half * 16);
                adst[0] = av[0]; adst[1] = av[1]; adst[2] = av[2]; adst[3] = av[3];
            } else {
                adst[0] = 0u; adst[1] = 0u; adst[2] = 0u; adst[3] = 0u;
            }
        } else {
            uint32_t* adst = sa_base + a_row * SA_STRIDE_U32 + a_half * 8;
            if (valid_arow) {
                const sycl::vec<uint32_t, 4> av0 = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(a_ptr + k0 + a_half * 32);
                const sycl::vec<uint32_t, 4> av1 = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(a_ptr + k0 + a_half * 32 + 16);
                adst[0] = av0[0]; adst[1] = av0[1]; adst[2] = av0[2]; adst[3] = av0[3];
                adst[4] = av1[0]; adst[5] = av1[1]; adst[6] = av1[2]; adst[7] = av1[3];
            } else {
                for (int j = 0; j < 8; ++j) adst[j] = 0u;
            }
        }
        // 3. Cache Sx[0..nrows-1] for group g = k0 >> 6 once into SLM
        const int g = k0 >> 6;
        if (tid < 64) sx[tid] = (tid < nrows) ? Sx[static_cast<size_t>(xrow0 + tid) * ng + g] : 0.f;

        sycl::group_barrier(it.get_group());

        if (nmt > 0 && valid_col) {
            uint32_t* b32 = sb_base + n_sg * 256;
            const float swl = sw[n_sg * 16 + l];
            jx::joint_matrix<sycl::sub_group, int8_t, jx::use::b, 32, 16, jx::layout::ext_intel_packed> B, B2;
            jx::joint_matrix_load(sg, B, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32)), 64);
            if constexpr (KS == 64) jx::joint_matrix_load(sg, B2, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32 + 128)), 64);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < nmt) {
                    const int row_base = m_sg * 32 + 8 * m;
                    const int8_t* a_sm = reinterpret_cast<const int8_t*>(sa_base + row_base * SA_STRIDE_U32);
                    jx::joint_matrix<sycl::sub_group, int32_t, jx::use::accumulator, 8, 16> C;
                    jx::joint_matrix_fill(sg, C, 0);
                    jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A;
                    jx::joint_matrix_load(sg, A, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(a_sm), KS);
                    jx::joint_matrix_mad(sg, C, A, B, C);
                    if constexpr (KS == 64) {
                        jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A2;
                        jx::joint_matrix_load(sg, A2, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(a_sm + 32), KS);
                        jx::joint_matrix_mad(sg, C, A2, B2, C);
                    }
                    jx::joint_matrix_store(sg, C, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(c32), 16, jx::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) acc[m][r] += static_cast<float>(c32[r * 16 + l]) * (sx[row_base + r] * swl);
                    sycl::group_barrier(sg);
                }
            }
        }
        sycl::group_barrier(it.get_group());
    }
    if (nmt > 0 && valid_col) {
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = m_sg * 32 + 8 * m + r;
                if (rr < nrows) {
                    const int yr = ymap ? ymap[xrow0 + rr] : (xrow0 + rr);
                    Y[static_cast<size_t>(yr) * ldy + col] = acc[m][r];
                }
            }
    }
}

// Grouped expert GEMM (up to 64 rows x 64 cols per WG = 2 M-SGs x 4 N-SGs = 128 threads).
// Selectively copies only the needed portion of i8tab into SLM (512B for MXFP4, 4KB for E8P, 0B for S3K).
inline void gemm_grouped_i8(sycl::queue& q, const Tile* tiles, int ntiles, int N, int K, const int8_t* Xq, const float* Sx, float* Y, const int32_t* ymap, const uint8_t* tab, int tile_rows = 64) {
    (void)tile_rows;
    if (ntiles <= 0) return;
    const int nblk = (N + 63) / 64;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sb(sycl::range<1>(4 * 256), h);    // 4 KB
        sycl::local_accessor<uint32_t, 1> sa(sycl::range<1>(64 * 16), h);    // 4 KB
        sycl::local_accessor<int32_t, 1> sc(sycl::range<1>(8 * 128), h);     // 4 KB
        sycl::local_accessor<float, 1> sw(sycl::range<1>(64), h);
        sycl::local_accessor<float, 1> sx(sycl::range<1>(64), h);
        sycl::local_accessor<uint32_t, 1> stab(sycl::range<1>(4608 / 4), h); // 4.5 KB
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(ntiles), static_cast<size_t>(nblk) * 128), sycl::range<2>(1, 128)),
                       [=](sycl::nd_item<2> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_id(1));
            const Tile tl = tiles[it.get_group(0)];
            const uint32_t* tab32 = reinterpret_cast<const uint32_t*>(tab);
            if (tl.code == C_E8P) {
                for (int i = tid; i < 4096 / 4; i += 128) stab[i] = tab32[i];
            } else if (tl.code == C_MXFP4) {
                stab[1024 + tid] = tab32[1024 + tid];  // 512 bytes = 1 uint32 per thread!
            }
            sycl::group_barrier(it.get_group());
            const int sgi = tid >> 4;
            const int n0 = static_cast<int>(it.get_group(1)) * 64;
            uint32_t* sb_base = sb.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* sa_base = sa.get_multi_ptr<sycl::access::decorated::no>().get();
            int32_t* c32 = sc.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * 128;
            float* sw_base = sw.get_multi_ptr<sycl::access::decorated::no>().get();
            float* sx_base = sx.get_multi_ptr<sycl::access::decorated::no>().get();
            const uint8_t* ltab = reinterpret_cast<const uint8_t*>(stab.get_multi_ptr<sycl::access::decorated::no>().get());
            switch (tl.code) {
                case C_E8P: xmx_tile_i8_2d<C_E8P>(it, sg, tl.W, N, K, n0, Xq, Sx, tl.row0, tl.nrows, Y, ymap, N, ltab, sb_base, sa_base, c32, sw_base, sx_base); break;
                case C_S3K: xmx_tile_i8_2d<C_S3K>(it, sg, tl.W, N, K, n0, Xq, Sx, tl.row0, tl.nrows, Y, ymap, N, ltab, sb_base, sa_base, c32, sw_base, sx_base); break;
                default: xmx_tile_i8_2d<C_MXFP4>(it, sg, tl.W, N, K, n0, Xq, Sx, tl.row0, tl.nrows, Y, ymap, N, ltab, sb_base, sa_base, c32, sw_base, sx_base); break;
            }
        });
    });
}

}  // namespace ncsy
