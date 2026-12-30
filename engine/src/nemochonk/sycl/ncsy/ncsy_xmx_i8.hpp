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
template <bool GroupMajor = false>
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
            if (l == 0) Sx[GroupMajor ? (gi % (K / 64)) * M + gi / (K / 64) : gi] = mx * (1.0f / 127.0f);
        });
    });
}

// W1 gathers in expert order. W2 consumes the expanded rows from W1.
// The grouped path has a fixed scale stride across all the rounds.
template <bool GroupMajor = false, bool Gather = false>
inline void expert_input_i8(sycl::queue& q, const float* Y, int8_t* Xq, float* Sx, int nrows, int K, const uint8_t* flag,
                            int pitch = 0, const int32_t* rows = nullptr) {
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
            size_t src = b;
            if constexpr (Gather) src = static_cast<size_t>(rows[b / bpr]) * bpr + b % bpr;
            const float* p = Y + src * 128 + l * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if constexpr (Gather) v[e] = p[e];
                else {
                    const float c = 16.0f * sycl::tanh(p[e] * (1.0f / 16.0f));
                    const float r = c > 0.f ? c : 0.f;
                    v[e] = r * r;
                }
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
            } else if constexpr (GroupMajor) {
                // With uniform flags, only MXFP4 skips FWHT. Pair the low
                // nibbles first and the high nibbles next on both operands.
                const float v1 = v[1], v3 = v[3], v5 = v[5];
                v[1] = v[2]; v[2] = v[4]; v[3] = v[6];
                v[4] = v1; v[5] = v3; v[6] = v5;
            }
            float mx = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) mx = sycl::fmax(mx, sycl::fabs(v[e]));
#pragma unroll
            for (int s = 1; s < 8; s <<= 1) mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, static_cast<unsigned>(s)));  // eight lanes per group
            const float inv = mx > 0.f ? 127.0f / mx : 0.f;
            uint64_t w = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) w |= (static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int>(sycl::rint(v[e] * inv))) & 255u)) << (8 * e);
            *reinterpret_cast<uint64_t*>(Xq + b * 128 + l * 8) = w;
            if ((l & 7) == 0) {
                const size_t g = 2 * (b % bpr) + (l >> 3);
                const size_t i = GroupMajor ? g * pitch + b / bpr : b * 2 + (l >> 3);
                Sx[i] = mx * (1.0f / 127.0f);
            }
        });
    });
}

#ifndef NCSY_DG2
inline void trunk_quant(sycl::queue& q, const float* Y, int8_t* Xq, float* Sx, int nrows, int K) {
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
            for (int e = 0; e < 8; ++e) v[e] = p[e];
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
            constexpr float fwht_scale = 0.08838834764831845f;
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] *= fwht_scale;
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
            // Sibling lanes consume consecutive rows for each K group.
            if ((l & 7) == 0) Sx[(b % bpr * 2 + (l >> 3)) * nrows + b / bpr] = mx * (1.0f / 127.0f);
        });
    });
}

// On Xe with SIMD16 each lane owns one output column of the packed B
// fragment, and the eight rows of that column in C. Keep both fragments in
// registers. One lane loads each activation scale and broadcasts it to the
// other columns, including on the last, partially populated tile.
namespace i8 = sycl::ext::oneapi::experimental::matrix;
using PackedI8 = i8::joint_matrix<sycl::sub_group, int8_t, i8::use::b, 32, 16, i8::layout::ext_intel_packed>;
using AccI8 = i8::joint_matrix<sycl::sub_group, int32_t, i8::use::accumulator, 8, 16>;

// A row is reused across every output column. Round each input
// once, in the same bit order as the raw Xe2 prefill kernel. The engine
// uses its existing half scratch while the projection is in flight.
using BfWord = sycl::ext::oneapi::bfloat16;
inline void compact_bf_input(sycl::queue& q, const float* x, BfWord* scratch, size_t count) {
    q.parallel_for(sycl::range<1>(count / 4), [=](sycl::id<1> it) {
        const size_t i = it[0] * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t u = sycl::bit_cast<uint32_t>(x[i + j]);
            const uint16_t v = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
            scratch[i + j] = sycl::bit_cast<BfWord>(v);
        }
    });
}

// Pack consecutive K pairs across 16 adjacent output channels.
// Reuse the existing INT8 activation scratch for this projection only.
inline void compact_bf_weights(sycl::queue& q, const uint16_t* w, BfWord* tmp, int N, int K) {
    q.parallel_for(sycl::nd_range<1>(size_t(N) * (K / 16), 128), [=](sycl::nd_item<1> it) NCSY_SG16 {
        const int l = it.get_local_id(0) & 15;
        const size_t block = it.get_global_id(0) / 16;
        const int n = (block / (K / 16)) * 16 + l;
        const int k = block % (K / 16);
        const auto v = *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(w + size_t(n) * K + k * 16);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            reinterpret_cast<uint32_t*>(tmp)[block * 128 + j * 16 + l] = v[j];
    });
}

template <int MT, int NT>
inline void compact_bf_product(sycl::queue& q, const BfWord* w, int N, int K, const BfWord* x, float* y, int M) {
    using FragA = i8::joint_matrix<sycl::sub_group, BfWord, i8::use::a, 8, 16, i8::layout::row_major>;
    using FragB = i8::joint_matrix<sycl::sub_group, BfWord, i8::use::b, 16, 16, i8::layout::ext_intel_packed>;
    using FragC = i8::joint_matrix<sycl::sub_group, float, i8::use::accumulator, 8, 16>;
    q.parallel_for(sycl::nd_range<2>({size_t(M / (8 * MT)), size_t(N / NT)}, {1, 64}), [=](sycl::nd_item<2> it) NCSY_SG16 {
        const auto sg = it.get_sub_group();
        const int m = static_cast<int>(it.get_group(0)) * 8 * MT;
        const int n = (static_cast<int>(it.get_global_id(1)) >> 4) * 16 * NT;
        FragC acc[MT * NT];
#pragma unroll
        for (int j = 0; j < MT * NT; ++j) i8::joint_matrix_fill(sg, acc[j], 0.f);
#pragma unroll 1
        for (int k = 0; k < K; k += 16) {
            FragB b[NT];
#pragma unroll
            for (int c = 0; c < NT; ++c) {
                const auto* p = w + size_t(n + c * 16) * K + size_t(k) * 16;
                i8::joint_matrix_load(sg, b[c], sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p), 32);
            }
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                FragA a;
                const auto* p = x + size_t(m + 8 * j) * K + k;
                i8::joint_matrix_load(sg, a, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p), K);
#pragma unroll
                for (int c = 0; c < NT; ++c)
                    i8::joint_matrix_mad(sg, acc[j * NT + c], a, b[c], acc[j * NT + c]);
            }
        }
#pragma unroll
        for (int j = 0; j < MT; ++j) {
#pragma unroll
            for (int c = 0; c < NT; ++c) {
                float* p = y + size_t(m + 8 * j) * N + n + 16 * c;
                i8::joint_matrix_store(sg, acc[j * NT + c], sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p), N, i8::layout::row_major);
            }
        }
    });
}

template <class Words>
inline void column_i8(sycl::sub_group sg, PackedI8& b, const Words& w) {
    i8::joint_matrix_fill(sg, b, 0);
    int j = 0;
    i8::joint_matrix_apply(sg, b, [&](auto& v) {
        v = static_cast<int8_t>(w[j / 4] >> (8 * (j % 4)));
        ++j;
    });
}

inline void scaled_i8(sycl::sub_group sg, AccI8& c, float sx, int base, float sw, float* acc) {
    int r = 0;
    i8::joint_matrix_apply(sg, c, [&](auto& v) {
        const float scale = sycl::select_from_group(sg, sx, base + r);
        acc[r++] += static_cast<float>(v) * (scale * sw);
    });
}

// Y[M][N] = X . W^T for W in the C_S8T layout.  One sub-group = MT*8 rows x 16 columns; N % 16 == 0, K % 64 == 0; Xq must have 8*MT rows of slack past M.
template <int MT, bool Full = false, int Fan = 1>
inline void gemm_s8t_launch(sycl::queue& q, const uint8_t* W, int N, int K, const int8_t* Xq, const float* Sx, float* Y, int M) {
    static_assert(MT % 2 == 0 && Fan >= 1);
    // Run a few complete row tiles against each weight panel before
    // advancing across the output channels. The arithmetic is unchanged.
    const int ntile = N / 16;
    const int mblk = (M + 8 * MT - 1) / (8 * MT);
    const int ng = K >> 6;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(mblk / Fan), ((static_cast<size_t>(ntile) + 3) / 4) * 64 * Fan), sycl::range<2>(1, 64)), [=](sycl::nd_item<2> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int g = static_cast<int>(it.get_group(1));
            const int mb = static_cast<int>(it.get_group(0)) * Fan + (g % Fan);
            const int sgi = static_cast<int>(it.get_local_id(1)) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int nt = (g / Fan) * 4 + sgi;
            if (nt >= ntile) return;
            const int n0 = nt * 16, m0 = mb * 8 * MT;

            const sycl::half* wsc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * K);
            // All K groups of an output panel share these bases.
            const uint8_t* panel = W + static_cast<size_t>(n0) * K + l * 128;
            const sycl::half* sc0 = wsc + static_cast<size_t>(n0) * ng + l;
            float acc[MT][8] = {};
#pragma unroll 1
            for (int g = 0; g < ng; ++g) {
                float sx[MT / 2];
#pragma unroll
                for (int i = 0; i < MT / 2; ++i) {
                    const int row = m0 + 16 * i + l;
                    sx[i] = (Full || row < M) ? Sx[static_cast<size_t>(g) * M + row] : 0.f;
                }
                const auto* group = panel + (g >> 1) * 2048 + (g & 1) * 64;
                const float sw = static_cast<float>(sc0[g * 16]);
                PackedI8 b[2];
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    const auto w = *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(group + 32 * z);
                    column_i8(sg, b[z], w);
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    AccI8 c;
                    i8::joint_matrix_fill(sg, c, 0);
#pragma unroll
                    for (int z = 0; z < 2; ++z) {
                        const int8_t* x = Xq + static_cast<size_t>(m0 + 8 * m) * K + 64 * g + 32 * z;
                        i8::joint_matrix<sycl::sub_group, int8_t, i8::use::a, 8, 32, i8::layout::row_major> a;
                        i8::joint_matrix_load(sg, a, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(x), K);
                        i8::joint_matrix_mad(sg, c, a, b[z], c);
                    }
                    scaled_i8(sg, c, sx[m / 2], (m & 1) * 8, sw, acc[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = m0 + 8 * m + r;
                    if (Full || row < M) Y[static_cast<size_t>(row) * N + n0 + l] = acc[m][r];
                }
        });
    });
}

inline void gemm_s8t(sycl::queue& q, const uint8_t* W, int N, int K, const int8_t* Xq, const float* Sx, float* Y, int M) {
    if (M >= 2048 && M % 2048 == 0) gemm_s8t_launch<8, true, 32>(q, W, N, K, Xq, Sx, Y, M);
    else if (M % 64 == 0) gemm_s8t_launch<8, true>(q, W, N, K, Xq, Sx, Y, M);
    else if (M >= 96) gemm_s8t_launch<8>(q, W, N, K, Xq, Sx, Y, M);
    else gemm_s8t_launch<4>(q, W, N, K, Xq, Sx, Y, M);
}
#endif

// Y[M][N] = X . W^T for W in the C_S8R layout.  One sub-group = MT*8 rows x 16 columns; N % 16 == 0, K % 64 == 0; Xq must have 8*MT rows of slack past M.
template <int MT>
inline void gemm_i8_launch(sycl::queue& q, const uint8_t* W, int N, int K, const int8_t* Xq, const float* Sx, float* Y, int M) {
    namespace jx = sycl::ext::oneapi::experimental::matrix;
    const int ntile = N / XMX_N;
    const int mblk = (M + 8 * MT - 1) / (8 * MT);
    const int ng = K >> 6;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sb(sycl::range<1>(64 * 8), h);
        sycl::local_accessor<int32_t, 1> sc(sycl::range<1>(64 * 8), h);
        sycl::local_accessor<float, 1> ss(sycl::range<1>(XMX_GROUPS * (XMX_N + 8 * MT)), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(mblk), ((static_cast<size_t>(ntile) + XMX_GROUPS - 1) / XMX_GROUPS) * 64), sycl::range<2>(1, 64)), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(XMX_N)]] {
            auto sg = it.get_sub_group();
            const int mb = static_cast<int>(it.get_group(0));
            const int sgi = static_cast<int>(sg.get_group_linear_id());
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int nt = static_cast<int>(it.get_group(1)) * XMX_GROUPS + sgi;
            if (nt >= ntile) return;
            const int n0 = nt * XMX_N, m0 = mb * 8 * MT;
            uint32_t* b32 = sb.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * (8 * XMX_N);
            int32_t* c32 = sc.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * (8 * XMX_N);
            float* sw = ss.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * (XMX_N + 8 * MT);
            float* sx = sw + XMX_N;
            const uint8_t* wrow = W + static_cast<size_t>(n0 + l) * K;
            const sycl::half* wsc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * K) + static_cast<size_t>(n0 + l) * ng;
            float acc[MT][8];
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[m][r] = 0.f;
            for (int g = 0; g < ng; ++g) {
                jx::joint_matrix<sycl::sub_group, int32_t, jx::use::accumulator, 8, XMX_N> C[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) jx::joint_matrix_fill(sg, C[m], 0);
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const int k0 = g * 64 + hf * 32;
                    const sycl::vec<uint32_t, 8> wv = *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(wrow + k0);
#pragma unroll
                    for (int j = 0; j < 8; ++j) b32[j * XMX_N + l] = wv[j];
                    sycl::group_barrier(sg);
                    jx::joint_matrix<sycl::sub_group, int8_t, jx::use::b, 32, XMX_N, jx::layout::ext_intel_packed> B;
                    jx::joint_matrix_load(sg, B, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32)), 4 * XMX_N);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A;
                        jx::joint_matrix_load(sg, A, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(Xq + static_cast<size_t>(m0 + 8 * m) * K + k0), K);
                        jx::joint_matrix_mad(sg, C[m], A, B, C[m]);
                    }
                    sycl::group_barrier(sg);
                }
                sw[l] = static_cast<float>(wsc[g]);
                for (int r = l; r < 8 * MT; r += XMX_N) sx[r] = (m0 + r < M) ? Sx[static_cast<size_t>(m0 + r) * ng + g] : 0.f;
                sycl::group_barrier(sg);
                const float swl = sw[l];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    jx::joint_matrix_store(sg, C[m], sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(c32), XMX_N, jx::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) acc[m][r] += static_cast<float>(c32[r * XMX_N + l]) * (sx[8 * m + r] * swl);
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
        sycl::local_accessor<uint32_t, 1> sb(sycl::range<1>(64 * 16), h);
        sycl::local_accessor<uint32_t, 1> sa(sycl::range<1>(128 * 16), h);
        sycl::local_accessor<int32_t, 1> sc(sycl::range<1>(256 * 8), h);
        sycl::local_accessor<float, 1> sw(sycl::range<1>(64), h);
        sycl::local_accessor<float, 1> sx(sycl::range<1>(128), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(mblk), static_cast<size_t>(nblk) * 256), sycl::range<2>(1, 256)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(XMX_N)]] {
            auto sg = it.get_sub_group();
            const int mb = static_cast<int>(it.get_group(0));
            const int nb = static_cast<int>(it.get_group(1));
            const int tid = static_cast<int>(it.get_local_id(1));  // 0..255
            const int sgi = static_cast<int>(sg.get_group_linear_id());
            const int m_sg = sgi / XMX_GROUPS;                             // 0..3
            const int n_sg = sgi % XMX_GROUPS;
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int m0 = mb * 128;
            const int n0 = nb * 64;
            const int col = n0 + n_sg * XMX_N + l;
            const bool valid_col = (col < N);

            uint32_t* sb_base = sb.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* sa_base = sa.get_multi_ptr<sycl::access::decorated::no>().get();
            int32_t* c32 = sc.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * (8 * XMX_N);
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
                    uint32_t* b32 = sb_base + n_sg * (16 * XMX_N) + hf * (8 * XMX_N);
                    if (valid_col) {
                        if constexpr (IS_S4) {
                            const sycl::vec<uint32_t, 4> qw = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wrow + (k0 >> 1));
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t u = qw[j];
                                b32[(2 * j + 0) * XMX_N + l] = s4_unpack4_i8(u & 0xFFFFu);
                                b32[(2 * j + 1) * XMX_N + l] = s4_unpack4_i8(u >> 16);
                            }
                        } else {
                            const sycl::vec<uint32_t, 8> wv = *reinterpret_cast<const sycl::vec<uint32_t, 8>*>(wrow + k0);
#pragma unroll
                            for (int j = 0; j < 8; ++j) b32[j * XMX_N + l] = wv[j];
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) b32[j * XMX_N + l] = 0u;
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

                jx::joint_matrix<sycl::sub_group, int32_t, jx::use::accumulator, 8, XMX_N> C[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) jx::joint_matrix_fill(sg, C[m], 0);
                jx::joint_matrix<sycl::sub_group, int8_t, jx::use::b, 32, XMX_N, jx::layout::ext_intel_packed> B0, B1;
                jx::joint_matrix_load(sg, B0, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(sb_base + n_sg * (16 * XMX_N))), 4 * XMX_N);
                jx::joint_matrix_load(sg, B1, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(sb_base + n_sg * (16 * XMX_N) + 8 * XMX_N)), 4 * XMX_N);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int8_t* asm_ptr = reinterpret_cast<const int8_t*>(sa_base + (m_sg * 32 + 8 * m) * 16);
                    jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A0, A1;
                    jx::joint_matrix_load(sg, A0, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(asm_ptr), 64);
                    jx::joint_matrix_mad(sg, C[m], A0, B0, C[m]);
                    jx::joint_matrix_load(sg, A1, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(asm_ptr + 32), 64);
                    jx::joint_matrix_mad(sg, C[m], A1, B1, C[m]);
                }
                const float swl = sw[n_sg * XMX_N + l];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    jx::joint_matrix_store(sg, C[m], sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(c32), XMX_N, jx::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) acc[m][r] += static_cast<float>(c32[r * XMX_N + l]) * (sx[m_sg * 32 + 8 * m + r] * swl);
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
    const int ntile = N / XMX_N;
    const int mblk = (M + 8 * MT - 1) / (8 * MT);
    const int ng = K >> 6;
    const size_t halfK = static_cast<size_t>(K) >> 1;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sb(sycl::range<1>(64 * 8), h);
        sycl::local_accessor<int32_t, 1> sc(sycl::range<1>(64 * 8), h);
        sycl::local_accessor<float, 1> ss(sycl::range<1>(XMX_GROUPS * (XMX_N + 8 * MT)), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(mblk), ((static_cast<size_t>(ntile) + XMX_GROUPS - 1) / XMX_GROUPS) * 64), sycl::range<2>(1, 64)), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(XMX_N)]] {
            auto sg = it.get_sub_group();
            const int mb = static_cast<int>(it.get_group(0));
            const int sgi = static_cast<int>(sg.get_group_linear_id());
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int nt = static_cast<int>(it.get_group(1)) * XMX_GROUPS + sgi;
            if (nt >= ntile) return;
            const int n0 = nt * XMX_N, m0 = mb * 8 * MT;
            uint32_t* b32 = sb.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * (8 * XMX_N);
            int32_t* c32 = sc.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * (8 * XMX_N);
            float* sw = ss.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * (XMX_N + 8 * MT);
            float* sx = sw + XMX_N;
            const uint8_t* wrow = W + static_cast<size_t>(n0 + l) * halfK;
            const sycl::half* wsc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * halfK) + static_cast<size_t>(n0 + l) * ng;
            float acc[MT][8];
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[m][r] = 0.f;
            for (int g = 0; g < ng; ++g) {
                jx::joint_matrix<sycl::sub_group, int32_t, jx::use::accumulator, 8, XMX_N> C[MT];
#pragma unroll
                for (int m = 0; m < MT; ++m) jx::joint_matrix_fill(sg, C[m], 0);
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const int k0 = g * 64 + hf * 32;
                    const sycl::vec<uint32_t, 4> qw = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wrow + (k0 >> 1));
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t u = qw[j];
                        b32[(2 * j + 0) * XMX_N + l] = s4_unpack4_i8(u & 0xFFFFu);
                        b32[(2 * j + 1) * XMX_N + l] = s4_unpack4_i8(u >> 16);
                    }
                    sycl::group_barrier(sg);
                    jx::joint_matrix<sycl::sub_group, int8_t, jx::use::b, 32, XMX_N, jx::layout::ext_intel_packed> B;
                    jx::joint_matrix_load(sg, B, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32)), 4 * XMX_N);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A;
                        jx::joint_matrix_load(sg, A, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(Xq + static_cast<size_t>(m0 + 8 * m) * K + k0), K);
                        jx::joint_matrix_mad(sg, C[m], A, B, C[m]);
                    }
                    sycl::group_barrier(sg);
                }
                sw[l] = static_cast<float>(wsc[g]);
                for (int r = l; r < 8 * MT; r += XMX_N) sx[r] = (m0 + r < M) ? Sx[static_cast<size_t>(m0 + r) * ng + g] : 0.f;
                sycl::group_barrier(sg);
                const float swl = sw[l];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    jx::joint_matrix_store(sg, C[m], sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(c32), XMX_N, jx::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) acc[m][r] += static_cast<float>(c32[r * XMX_N + l]) * (sx[8 * m + r] * swl);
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

// Each byte carries an E2M1 magnitude and a sign bit. Expand the
// low nibbles to four signed bytes, including negative zero as zero.
inline uint32_t compact_e2m1(uint32_t u) {
    const uint32_t m = u & 0x07070707u;
    const uint32_t hi = (m >> 2) & 0x01010101u;
    const uint32_t mag = m + (m & (hi * 3u)) + ((m & (m >> 1) & hi) << 1);
    const uint32_t neg = (u >> 3) & 0x01010101u;
    return ((mag ^ (neg * 127u)) + neg) ^ (neg << 7);
}

template <int CODE, bool Compact = false>
inline float fill_b_i8(const uint8_t* W, int N, int K, int n, int k0, const uint8_t* tab, uint32_t* w) {
    if constexpr (CODE == C_E8P || CODE == C_E8P4) {
        uint32_t pair[2];
        float eff;
        if constexpr (CODE == C_E8P4) {
            const int g = ExpertRows4::group(n, K, k0 >> 8), l = (k0 >> 4) & 15;
            const auto* pl = reinterpret_cast<const uint32_t*>(W) + ExpertRows4::word(g, l, n & 3);
            pair[0] = pl[0];
            pair[1] = pl[4];
            eff = ExpertRows4::factor(W, C_E8P, g, l >> 2, n & 3);
        } else {
            const uint8_t* bp = W + (static_cast<size_t>(n) * (K >> 8) + (k0 >> 8)) * 70;
            const int t0 = k0 & 255;
            eff = rd_half(bp) * div255(bp[2 + (t0 >> 6)]);
            const auto* pl = reinterpret_cast<const uint16_t*>(bp + 6 + (t0 >> 2));
            pair[0] = uint32_t(pl[0]) | (uint32_t(pl[1]) << 16);
            pair[1] = uint32_t(pl[2]) | (uint32_t(pl[3]) << 16);
        }
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t cw = (pair[b >> 1] >> (16 * (b & 1))) & 65535u;
            if constexpr (Compact) {
                // Negate the selected bytes modulo 256 without a second
                // lookup. Separate bit 7 so no carry crosses byte lanes.
                const auto values = *reinterpret_cast<const sycl::uint2*>(tab + (cw & 255u) * 8);
    #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t sign = spread_nib((cw >> (8 + 4 * h)) & 15u);
                    const uint32_t flipped = values[h] ^ (sign * 255u);
                    const uint32_t low = (flipped & 0x7f7f7f7fu) + sign;
                    w[2 * b + h] = low ^ (flipped & 0x80808080u);
                }
            } else {
                const uint64_t pos = *reinterpret_cast<const uint64_t*>(tab + (cw & 255u) * 8), neg = *reinterpret_cast<const uint64_t*>(tab + 2048 + (cw & 255u) * 8);
                const uint32_t sgn = cw >> 8;
                const uint32_t m0 = spread_nib(sgn & 15u) * 255u, m1 = spread_nib(sgn >> 4) * 255u;
                w[2 * b] = (static_cast<uint32_t>(pos) & ~m0) | (static_cast<uint32_t>(neg) & m0);
                w[2 * b + 1] = (static_cast<uint32_t>(pos >> 32) & ~m1) | (static_cast<uint32_t>(neg >> 32) & m1);
            }
        }
        return eff;
    } else if constexpr (CODE == C_S3K || CODE == C_S3K4) {
        uint32_t L[4], H;
        float eff;
        if constexpr (CODE == C_S3K4) {
            const int g = ExpertRows4::group(n, K, k0 >> 8), l = (k0 >> 4) & 15;
            const int idx = ExpertRows4::word(g, l, n & 3);
            const auto* lo = reinterpret_cast<const uint32_t*>(W) + idx;
            const auto* hi = reinterpret_cast<const uint16_t*>(W + ExpertRows4::lo_bytes) + idx;
            L[0] = lo[0]; L[1] = lo[0] >> 16;
            L[2] = lo[4]; L[3] = lo[4] >> 16;
            H = uint32_t(hi[0]) | (uint32_t(hi[4]) << 16);
            eff = ExpertRows4::factor(W, C_S3K, g, l >> 2, n & 3) * 0.5f;
        } else {
            const uint8_t* bp = W + (static_cast<size_t>(n) * (K >> 8) + (k0 >> 8)) * 102;
            const int t0 = k0 & 255;
            eff = rd_half(bp) * div255(bp[2 + (t0 >> 6)]) * 0.5f;
            const auto* lo = reinterpret_cast<const uint16_t*>(bp + 6 + (t0 >> 2));
            const auto* hi = reinterpret_cast<const uint16_t*>(bp + 70 + (t0 >> 3));
            H = uint32_t(hi[0]) | (uint32_t(hi[1]) << 16);
#pragma unroll
            for (int i = 0; i < 4; ++i) L[i] = lo[i];
        }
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
            if constexpr (Compact) {
                w[2 * j] = compact_e2m1(u);
                w[2 * j + 1] = compact_e2m1(u >> 4);
            } else {
                w[2 * j] = static_cast<uint32_t>(mx[u & 255u]) | (static_cast<uint32_t>(mx[(u >> 8) & 255u]) << 16);
                w[2 * j + 1] = static_cast<uint32_t>(mx[(u >> 16) & 255u]) | (static_cast<uint32_t>(mx[u >> 24]) << 16);
            }
        }
        return 0.5f * ue8m0(sr[0]);
    }
}

struct StageCopy {
    const uint8_t* src;
    uint8_t* dst;
    size_t bytes;
};

#ifndef NCSY_DG2
template <int CODE>
inline float compact_column(sycl::sub_group sg, const uint8_t* W, int N, int K, int n, int k0, const uint8_t* tab, PackedI8& b0, PackedI8& b1) {
    uint32_t w[8];
    const float factor = fill_b_i8<CODE, true>(W, N, K, n, k0, tab, w);
    column_i8(sg, b0, w);
    if constexpr (CODE != C_MXFP4) {
        fill_b_i8<CODE, true>(W, N, K, n, k0 + 32, tab, w);
        column_i8(sg, b1, w);
    }
    return factor;
}

// Native Compact uses 768 -> 4096 -> 768. A subgroup processes a single
// expert tile. Share its activations and scales between two DPAS columns
// without staging A, the unpacked weights or the accumulators in SLM.
// Both expert workspaces have 64 spare rows for partial 8-row loads.
template <int Code, int N, int M, int Panels>
inline void compact_tile(sycl::sub_group sg, const Tile& t, int n0, const int8_t* xq, const float* sx,
                         float* y, const int32_t* rows, const uint8_t* table, int pitch) {
    using Input = i8::joint_matrix<sycl::sub_group, int8_t, i8::use::a, 8, 32, i8::layout::row_major>;
    static_assert((N == 4096 || N == 768) && M % 16 == 0 && (Panels == 1 || Panels == 2));
    constexpr int K = N == 4096 ? 768 : 4096;
    constexpr int step = Code == C_MXFP4 ? 32 : 64;
    const int lane = sg.get_local_linear_id();
    const int n = n0 + lane;
    float acc[Panels][M / 8][8] = {};
    xq += size_t(t.row0) * K;
    // Adjacent lanes load the same 64-value group across up to 16 rows.
    sx += t.row0;
#pragma unroll 1
    for (int k = 0; k < K; k += step) {
        float scales[M / 16];
#pragma unroll
        for (int j = 0; j < M / 16; ++j) {
            const int r = 16 * j + lane;
            scales[j] = r < t.nrows ? sx[(k >> 6) * pitch + r] : 0.f;
        }
        // Keep matrix fragments as individual values for the Xe AOT compiler.
        PackedI8 b0, b1, c0, c1;
        const float sw = compact_column<Code>(sg, t.W, N, K, n, k, table, b0, b1);
        float sw_right = 0.f;
        if constexpr (Panels == 2) sw_right = compact_column<Code>(sg, t.W, N, K, n + 16, k, table, c0, c1);
#pragma unroll
        for (int j = 0; j < M / 8; ++j) {
            if (j * 8 >= t.nrows) continue;
            const int8_t* src = xq + j * 8 * K + k;
            Input a, a2;
            i8::joint_matrix_load(sg, a, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(src), K);
            if constexpr (step == 64)
                i8::joint_matrix_load(sg, a2, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(src + 32), K);
            AccI8 c;
            i8::joint_matrix_fill(sg, c, 0);
            i8::joint_matrix_mad(sg, c, a, b0, c);
            if constexpr (step == 64) i8::joint_matrix_mad(sg, c, a2, b1, c);
            scaled_i8(sg, c, scales[j / 2], (j & 1) * 8, sw, acc[0][j]);
            if constexpr (Panels == 2) {
                i8::joint_matrix_fill(sg, c, 0);
                i8::joint_matrix_mad(sg, c, a, c0, c);
                if constexpr (step == 64) i8::joint_matrix_mad(sg, c, a2, c1, c);
                scaled_i8(sg, c, scales[j / 2], (j & 1) * 8, sw_right, acc[1][j]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        if (r < t.nrows) {
            const int dest = N == 4096 ? t.row0 + r : rows[t.row0 + r];
#pragma unroll
            for (int p = 0; p < Panels; ++p)
                y[size_t(dest) * N + n + 16 * p] = acc[p][r / 8][r & 7];
        }
    }
}

template <int N, int M = 32, int Panels = 2>
inline void compact_grouped(sycl::queue& q, const Tile* tiles, int count, const int8_t* xq, const float* sx,
                            float* y, const int32_t* rows, const uint8_t* table, int pitch,
                            const StageCopy* stage = nullptr, int copies = 0) {
    if (count <= 0) return;
    static_assert(N % (64 * Panels) == 0);
    constexpr int cols = N / (64 * Panels), stripes = 128;
    const int extra = N == 4096 ? (copies * stripes + count - 1) / count : 0;
    q.parallel_for(sycl::nd_range<2>({size_t(count), size_t(cols + extra) * 64}, {1, 64}), [=](sycl::nd_item<2> it) NCSY_SG16 {
        if constexpr (N == 4096) {
            // The next round uses the opposite scratch bank. Interleave
            // independent copy groups with this round's W1 tiles.
            const int col = it.get_group(1);
            if (col >= cols) {
                const int part = static_cast<int>(it.get_group(0)) * extra + col - cols;
                if (part < copies * stripes) {
                    const StageCopy task = stage[part / stripes];
                    const auto* src = reinterpret_cast<const sycl::uint4*>(task.src);
                    auto* dst = reinterpret_cast<sycl::uint4*>(task.dst);
                    const int offset = (part % stripes) * 64 + it.get_local_id(1);
                    for (size_t j = offset; j < task.bytes / sizeof(sycl::uint4); j += stripes * 64)
                        dst[j] = src[j];
                }
                return;
            }
        }
        const auto sg = it.get_sub_group();
        const Tile t = tiles[it.get_group(0)];
        const int n0 = static_cast<int>(it.get_global_id(1) >> 4) * 16 * Panels;
        switch (t.code) {
            case C_E8P: compact_tile<C_E8P, N, M, Panels>(sg, t, n0, xq, sx, y, rows, table, pitch); break;
            case C_E8P4: compact_tile<C_E8P4, N, M, Panels>(sg, t, n0, xq, sx, y, rows, table, pitch); break;
            case C_S3K: compact_tile<C_S3K, N, M, Panels>(sg, t, n0, xq, sx, y, rows, table, pitch); break;
            case C_S3K4: compact_tile<C_S3K4, N, M, Panels>(sg, t, n0, xq, sx, y, rows, table, pitch); break;
            case C_MXFP4: compact_tile<C_MXFP4, N, M, Panels>(sg, t, n0, xq, sx, y, rows, table, pitch); break;
        }
    });
}
#endif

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
        for (int j = 0; j < 8; ++j) b32[j * XMX_N + l] = w[j];
        if constexpr (KS == 64) {
            uint32_t w2[8];
            fill_b_i8<CODE>(W, N, K, n0 + l, k0 + 32, tab, w2);
#pragma unroll
            for (int j = 0; j < 8; ++j) b32[8 * XMX_N + j * XMX_N + l] = w2[j];
        }
        sycl::group_barrier(sg);
        jx::joint_matrix<sycl::sub_group, int8_t, jx::use::b, 32, XMX_N, jx::layout::ext_intel_packed> B, B2;
        jx::joint_matrix_load(sg, B, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32)), 4 * XMX_N);
        if constexpr (KS == 64) jx::joint_matrix_load(sg, B2, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32 + 8 * XMX_N)), 4 * XMX_N);
        const int g = k0 >> 6;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < nmt) {
                jx::joint_matrix<sycl::sub_group, int32_t, jx::use::accumulator, 8, XMX_N> C;
                jx::joint_matrix_fill(sg, C, 0);
                jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A;
                jx::joint_matrix_load(sg, A, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(Xq + static_cast<size_t>(xrow0 + 8 * m) * K + k0), K);
                jx::joint_matrix_mad(sg, C, A, B, C);
                if constexpr (KS == 64) {
                    jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A2;
                    jx::joint_matrix_load(sg, A2, sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(Xq + static_cast<size_t>(xrow0 + 8 * m) * K + k0 + 32), K);
                    jx::joint_matrix_mad(sg, C, A2, B2, C);
                }
                jx::joint_matrix_store(sg, C, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(c32), XMX_N, jx::layout::row_major);
                sycl::group_barrier(sg);
#pragma unroll
                for (int r = 0; r < 8; ++r) acc[m][r] += static_cast<float>(c32[r * XMX_N + l]) * (Sx[static_cast<size_t>(xrow0 + 8 * m + r) * ng + g] * swl);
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

// Bucketed 2D SLM-tiled grouped expert GEMM body: M_SG (1 or 2) x 4 N-SGs = (64 or 128) threads per (M_SG*MT*8)x64 tile.
//   - Bucket A (nrows <= 16):  M_SG=1, MT=2 -> 16x64 tile, 64 threads, zero idle SGs, 1/2 registers & SLM, 2x occupancy!
//   - Bucket B (17..32 rows):  M_SG=1, MT=4 -> 32x64 tile, 64 threads, zero idle SGs, 2x occupancy!
//   - Bucket C (> 32 rows):    M_SG=2, MT=4 -> 64x64 tile, 128 threads, 2x B-weight reuse across m_sg=0,1!
template <int CODE, int M_SG, int MT>
inline void xmx_tile_i8_2d_b(sycl::nd_item<2> it, sycl::sub_group sg, const uint8_t* W, int N, int K, int n0,
                             const int8_t* Xq, const float* Sx, int xrow0, int nrows, float* Y, const int32_t* ymap, int ldy,
                             const uint8_t* ltab, uint32_t* sb_base, uint32_t* sa_base, int32_t* c32, float* sw, float* sx) {
    namespace jx = sycl::ext::oneapi::experimental::matrix;
    constexpr int M_ROWS = M_SG * MT * 8;
    const int tid = static_cast<int>(it.get_local_id(1));
    const int sgi = static_cast<int>(sg.get_group_linear_id());
    const int m_sg = (M_SG == 1) ? 0 : (sgi / XMX_GROUPS);
    const int n_sg = sgi % XMX_GROUPS;
    const int l = static_cast<int>(sg.get_local_linear_id());
    const int col = n0 + n_sg * XMX_N + l;
    const bool valid_col = (col < N);
    const int ng = K >> 6;
    constexpr int KS = (CODE == C_MXFP4) ? 32 : 64;
    constexpr int SA_STRIDE_U32 = KS >> 2;  // 8 for MXFP4, 16 for E8P/S3K

    float acc[MT][8];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[m][r] = 0.f;

    const int my_rows = nrows - m_sg * (MT * 8);
    const int nmt = (my_rows > 0) ? ((sycl::min(MT * 8, my_rows) + 7) >> 3) : 0;

    // Cooperative A-tile indexing: all M_SG*64 threads load M_ROWS x KS bytes coalesced
    constexpr int A_PARTS = (M_SG == 1 && MT == 2) ? 4 : 2;  // 64 threads / 16 rows = 4; 64/32 = 2; 128/64 = 2
    const int a_row = (A_PARTS == 4) ? (tid >> 2) : (tid >> 1);
    const int a_part = tid & (A_PARTS - 1);
    const bool valid_arow = (a_row < nrows);
    const int8_t* a_ptr = valid_arow ? (Xq + static_cast<size_t>(xrow0 + a_row) * K) : Xq;

    for (int k0 = 0; k0 < K; k0 += KS) {
        // 1. m_sg == 0 (64 threads) decodes 64 cols x KS weights once into sb + sw
        if (m_sg == 0) {
            uint32_t* b32 = sb_base + n_sg * (16 * XMX_N);
            if (valid_col) {
                uint32_t w[8];
                sw[n_sg * XMX_N + l] = fill_b_i8<CODE>(W, N, K, col, k0, ltab, w);
#pragma unroll
                for (int j = 0; j < 8; ++j) b32[j * XMX_N + l] = w[j];
                if constexpr (KS == 64) {
                    uint32_t w2[8];
                    fill_b_i8<CODE>(W, N, K, col, k0 + 32, ltab, w2);
#pragma unroll
                    for (int j = 0; j < 8; ++j) b32[8 * XMX_N + j * XMX_N + l] = w2[j];
                }
            } else {
                sw[n_sg * XMX_N + l] = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) b32[j * XMX_N + l] = 0u;
                if constexpr (KS == 64) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) b32[8 * XMX_N + j * XMX_N + l] = 0u;
                }
            }
        }
        // 2. All threads cooperatively load A tile (nrows x KS int8) into sa
        if constexpr (A_PARTS == 4 && KS == 32) {
            uint32_t* adst = sa_base + a_row * SA_STRIDE_U32 + a_part * 2;
            if (valid_arow) {
                const sycl::vec<uint32_t, 2> av = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(a_ptr + k0 + a_part * 8);
                adst[0] = av[0]; adst[1] = av[1];
            } else {
                adst[0] = 0u; adst[1] = 0u;
            }
        } else if constexpr ((A_PARTS == 4 && KS == 64) || (A_PARTS == 2 && KS == 32)) {
            uint32_t* adst = sa_base + a_row * SA_STRIDE_U32 + a_part * 4;
            if (valid_arow) {
                const sycl::vec<uint32_t, 4> av = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(a_ptr + k0 + a_part * 16);
                adst[0] = av[0]; adst[1] = av[1]; adst[2] = av[2]; adst[3] = av[3];
            } else {
                adst[0] = 0u; adst[1] = 0u; adst[2] = 0u; adst[3] = 0u;
            }
        } else {
            uint32_t* adst = sa_base + a_row * SA_STRIDE_U32 + a_part * 8;
            if (valid_arow) {
                const sycl::vec<uint32_t, 4> av0 = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(a_ptr + k0 + a_part * 32);
                const sycl::vec<uint32_t, 4> av1 = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(a_ptr + k0 + a_part * 32 + 16);
                adst[0] = av0[0]; adst[1] = av0[1]; adst[2] = av0[2]; adst[3] = av0[3];
                adst[4] = av1[0]; adst[5] = av1[1]; adst[6] = av1[2]; adst[7] = av1[3];
            } else {
                for (int j = 0; j < 8; ++j) adst[j] = 0u;
            }
        }
        // 3. Cache Sx[0..M_ROWS-1] for group g = k0 >> 6 once into SLM
        const int g = k0 >> 6;
        if (tid < M_ROWS) sx[tid] = (tid < nrows) ? Sx[static_cast<size_t>(xrow0 + tid) * ng + g] : 0.f;

        sycl::group_barrier(it.get_group());

        if (nmt > 0 && valid_col) {
            uint32_t* b32 = sb_base + n_sg * (16 * XMX_N);
            const float swl = sw[n_sg * XMX_N + l];
            jx::joint_matrix<sycl::sub_group, int8_t, jx::use::b, 32, XMX_N, jx::layout::ext_intel_packed> B, B2;
            jx::joint_matrix_load(sg, B, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32)), 4 * XMX_N);
            if constexpr (KS == 64) jx::joint_matrix_load(sg, B2, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<int8_t*>(b32 + 8 * XMX_N)), 4 * XMX_N);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < nmt) {
                    const int row_base = m_sg * (MT * 8) + 8 * m;
                    const int8_t* a_sm = reinterpret_cast<const int8_t*>(sa_base + row_base * SA_STRIDE_U32);
                    jx::joint_matrix<sycl::sub_group, int32_t, jx::use::accumulator, 8, XMX_N> C;
                    jx::joint_matrix_fill(sg, C, 0);
                    jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A;
                    jx::joint_matrix_load(sg, A, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(a_sm), KS);
                    jx::joint_matrix_mad(sg, C, A, B, C);
                    if constexpr (KS == 64) {
                        jx::joint_matrix<sycl::sub_group, int8_t, jx::use::a, 8, 32, jx::layout::row_major> A2;
                        jx::joint_matrix_load(sg, A2, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(a_sm + 32), KS);
                        jx::joint_matrix_mad(sg, C, A2, B2, C);
                    }
                    jx::joint_matrix_store(sg, C, sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(c32), XMX_N, jx::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) acc[m][r] += static_cast<float>(c32[r * XMX_N + l]) * (sx[row_base + r] * swl);
                    sycl::group_barrier(sg);
                }
            }
        }
        sycl::group_barrier(it.get_group());
    }
    if (nmt > 0 && valid_col) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = m_sg * (MT * 8) + 8 * m + r;
                if (rr < nrows) {
                    const int yr = ymap ? ymap[xrow0 + rr] : (xrow0 + rr);
                    Y[static_cast<size_t>(yr) * ldy + col] = acc[m][r];
                }
            }
    }
}

template <int M_SG, int MT>
inline void gemm_grouped_i8_bucket(sycl::queue& q, const Tile* tiles, int ntiles, int N, int K, const int8_t* Xq, const float* Sx, float* Y, const int32_t* ymap, const uint8_t* tab) {
    if (ntiles <= 0) return;
    constexpr int WG = M_SG * 64;
    constexpr int M_ROWS = M_SG * MT * 8;
    const int nblk = (N + 63) / 64;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> sb(sycl::range<1>(64 * 16), h);
        sycl::local_accessor<uint32_t, 1> sa(sycl::range<1>(M_ROWS * 16), h);
        sycl::local_accessor<int32_t, 1> sc(sycl::range<1>(M_SG * 64 * 8), h);
        sycl::local_accessor<float, 1> sw(sycl::range<1>(64), h);
        sycl::local_accessor<float, 1> sx(sycl::range<1>(M_ROWS), h);
        sycl::local_accessor<uint32_t, 1> stab(sycl::range<1>(4608 / 4), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(ntiles), static_cast<size_t>(nblk) * WG), sycl::range<2>(1, WG)),
                       [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(XMX_N)]] {
            auto sg = it.get_sub_group();
            const int tid = static_cast<int>(it.get_local_id(1));
            const Tile tl = tiles[it.get_group(0)];
            const uint32_t* tab32 = reinterpret_cast<const uint32_t*>(tab);
            if (tl.code == C_E8P || tl.code == C_E8P4) {
                for (int i = tid; i < 4096 / 4; i += WG) stab[i] = tab32[i];
            } else if (tl.code == C_MXFP4) {
                for (int i = tid; i < 512 / 4; i += WG) stab[1024 + i] = tab32[1024 + i];
            }
            sycl::group_barrier(it.get_group());
            const int sgi = static_cast<int>(sg.get_group_linear_id());
            const int n0 = static_cast<int>(it.get_group(1)) * 64;
            uint32_t* sb_base = sb.get_multi_ptr<sycl::access::decorated::no>().get();
            uint32_t* sa_base = sa.get_multi_ptr<sycl::access::decorated::no>().get();
            int32_t* c32 = sc.get_multi_ptr<sycl::access::decorated::no>().get() + sgi * (8 * XMX_N);
            float* sw_base = sw.get_multi_ptr<sycl::access::decorated::no>().get();
            float* sx_base = sx.get_multi_ptr<sycl::access::decorated::no>().get();
            const uint8_t* ltab = reinterpret_cast<const uint8_t*>(stab.get_multi_ptr<sycl::access::decorated::no>().get());
            switch (tl.code) {
                case C_E8P: xmx_tile_i8_2d_b<C_E8P, M_SG, MT>(it, sg, tl.W, N, K, n0, Xq, Sx, tl.row0, tl.nrows, Y, ymap, N, ltab, sb_base, sa_base, c32, sw_base, sx_base); break;
                case C_E8P4: xmx_tile_i8_2d_b<C_E8P4, M_SG, MT>(it, sg, tl.W, N, K, n0, Xq, Sx, tl.row0, tl.nrows, Y, ymap, N, ltab, sb_base, sa_base, c32, sw_base, sx_base); break;
                case C_S3K: xmx_tile_i8_2d_b<C_S3K, M_SG, MT>(it, sg, tl.W, N, K, n0, Xq, Sx, tl.row0, tl.nrows, Y, ymap, N, ltab, sb_base, sa_base, c32, sw_base, sx_base); break;
                case C_S3K4: xmx_tile_i8_2d_b<C_S3K4, M_SG, MT>(it, sg, tl.W, N, K, n0, Xq, Sx, tl.row0, tl.nrows, Y, ymap, N, ltab, sb_base, sa_base, c32, sw_base, sx_base); break;
                default: xmx_tile_i8_2d_b<C_MXFP4, M_SG, MT>(it, sg, tl.W, N, K, n0, Xq, Sx, tl.row0, tl.nrows, Y, ymap, N, ltab, sb_base, sa_base, c32, sw_base, sx_base); break;
            }
        });
    });
}

inline void gemm_grouped_i8(sycl::queue& q, const Tile* tiles, int ntiles, int N, int K, const int8_t* Xq, const float* Sx, float* Y, const int32_t* ymap, const uint8_t* tab, int tile_rows = 64) {
    (void)tile_rows;
    gemm_grouped_i8_bucket<2, 4>(q, tiles, ntiles, N, K, Xq, Sx, Y, ymap, tab);
}

}  // namespace ncsy
