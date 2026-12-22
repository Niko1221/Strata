#pragma once
// =============================================================================
// ncsy_kernels.hpp - SYCL kernels of the NemoChonk-Nano-95B-A7B Intel engine ("ncsy").
// Written from the wire spec and the independent numpy reference (nc_ref.py); float32 activations.
// Every kernel is SG16; no FP64 anywhere (Arc Pro B70: FP64 is emulated and slow).
// =============================================================================
#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/oneapi/experimental/group_load_store.hpp>)
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>
#endif
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <type_traits>

namespace ncsy {

constexpr int kSg = 16;
#define NCSY_SG16 [[sycl::reqd_sub_group_size(16)]]

// codec ids (same numbers as the .strata wire format)
enum : int { C_S2K = 2, C_S3K = 3, C_S4K = 4, C_S5K = 5, C_S6K = 6, C_E8P = 7, C_S8K = 8, C_MXFP4 = 9, C_BF16 = 16, C_F32 = 17,
             C_S8R = 30,    // internal, never in a pack: S8_K repacked at load = int8 [N][K] + fp16 group scales [N][K/64] (D * u / 255)
             C_S4R = 31 };  // internal, never in a pack: S4_K repacked at load = q4 [N][K/2] + fp16 half-scales [N][K/64] (0.5 * D * u / 255)

// The tiled S8R variant is only a device layout. A 16-output panel
// holds consecutive 128-byte rows for one slice of K. Its scale plane
// has consecutive outputs at each 64-element group.
constexpr int C_S8T = 0x100 + C_S8R;
struct S8Panel {
    static size_t weight(int n, int k, int K) {
        return static_cast<size_t>(n & ~15) * K + ((k >> 7) * 16 + (n & 15)) * 128 + (k & 127);
    }
    static size_t scale(int n, int g, int K) {
        return static_cast<size_t>(n & ~15) * (K >> 6) + g * 16 + (n & 15);
    }
};

inline int sb_bytes(int code) {
    switch (code) { case 2: return 70; case 3: return 102; case 4: return 134; case 5: return 166; case 6: return 198; case 7: return 70; case 8: return 262; default: return 0; }
}
// bytes of a [rows, cols] matrix in codec `code`
inline size_t mat_bytes(int code, size_t rows, size_t cols) {
    switch (code) {
        case C_F32: return rows * cols * 4;
        case C_BF16: return rows * cols * 2;
        case C_MXFP4: return rows * cols / 2 + rows * cols / 32;
        case C_S8R: return rows * cols + rows * (cols / 64) * 2;
        case C_S4R: return rows * (cols / 2) + rows * (cols / 64) * 2;
        default: return rows * (cols / 256) * (size_t)sb_bytes(code);
    }
}

inline float bf16f(uint16_t v) { return sycl::bit_cast<float>(static_cast<uint32_t>(v) << 16); }
inline uint16_t f2bf16(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline void f32_to_bf16(sycl::queue& q, const float* src, uint16_t* dst, size_t n) {
    if (n == 0) return;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { dst[i[0]] = f2bf16(src[i[0]]); });
}
// u / 255 exactly as the reference rounds it (f32 of the double quotient): a 256-entry constant table
struct Div255Table {
    float v[256];
    constexpr Div255Table() : v() { for (int i = 0; i < 256; ++i) v[i] = static_cast<float>(static_cast<double>(i) / 255.0); }
};
inline constexpr Div255Table kDiv255{};
inline float div255(uint8_t u) { return kDiv255.v[u]; }
inline float rd_half(const uint8_t* p) { return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(p[0] | (p[1] << 8)))); }

// weight t (0..255) of a superblock codec, eff = D * scale[g] / 255 of the weight's 64-group
template <int CODE>
inline float sb_weight(const uint8_t* pl, int t, float eff, const uint8_t* e8p) {
    if constexpr (CODE == C_S8K) {
        return eff * static_cast<float>(static_cast<int8_t>(pl[t]));
    } else if constexpr (CODE == C_S6K) {
        const int q = ((pl[t >> 1] >> (4 * (t & 1))) & 15) | (((pl[128 + (t >> 2)] >> (2 * (t & 3))) & 3) << 4);
        return eff * (static_cast<float>(q) - 31.5f);
    } else if constexpr (CODE == C_S5K) {
        const int q = ((pl[t >> 1] >> (4 * (t & 1))) & 15) | (((pl[128 + (t >> 3)] >> (t & 7)) & 1) << 4);
        return eff * (static_cast<float>(q) - 15.5f);
    } else if constexpr (CODE == C_S4K) {
        const int q = (pl[t >> 1] >> (4 * (t & 1))) & 15;
        return eff * (static_cast<float>(q) - 7.5f);
    } else if constexpr (CODE == C_S3K) {
        const int q = ((pl[t >> 2] >> (2 * (t & 3))) & 3) | (((pl[64 + (t >> 3)] >> (t & 7)) & 1) << 2);
        return eff * (static_cast<float>(q) - 3.5f);
    } else if constexpr (CODE == C_S2K) {
        const int q = (pl[t >> 2] >> (2 * (t & 3))) & 3;
        return eff * (static_cast<float>(q) - 1.5f);
    } else {  // C_E8P
        const int b = t >> 3, k = t & 7;
        const int idx8 = pl[2 * b], sgn8 = pl[2 * b + 1];
        const int mag = e8p[idx8 * 8 + k];
        return (mag == 0) ? 0.0f : eff * ((sgn8 & (1 << k)) ? -static_cast<float>(mag) : static_cast<float>(mag));
    }
}

// E2M1 value of a 4-bit code (branch-free arithmetic: no private-memory table lookups)
inline float mx_lut(int n) {
    const int m = n & 7;
    const float mag = (m < 4) ? 0.5f * static_cast<float>(m) : static_cast<float>((2 + (m & 1)) << ((m - 4) >> 1));
    return (n & 8) ? -mag : mag;
}
inline float ue8m0(uint8_t e) { return sycl::ldexp(1.0f, static_cast<int>(e) - 127); }

// ---------------------------------------------------------------------------------------------
// gemv / small-M gemm:  Y[m][n] = sum_k W[n][k] * X[m][k]   (X [M,K] f32, Y [M,N] f32), one sub-group per output row,
// MB activation rows per pass (the weights of a row are decoded once per MB rows).
// ---------------------------------------------------------------------------------------------
template <int CODE, int MB>
inline void gemv_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M0, int Mcnt, int M, const uint8_t* e8p) {
    const size_t gsz = (static_cast<size_t>(N) * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int n = static_cast<int>(it.get_global_id(0)) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (n >= N) return;
            const float* xp[MB];
            for (int m = 0; m < MB; ++m) xp[m] = X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K;
            float acc[MB];
            for (int m = 0; m < MB; ++m) acc[m] = 0.f;
            if constexpr (CODE >= 2 && CODE <= 8) {
                constexpr int BS = (CODE == 2) ? 70 : (CODE == 3) ? 102 : (CODE == 4) ? 134 : (CODE == 5) ? 166 : (CODE == 6) ? 198 : (CODE == 7) ? 70 : 262;
                const int nsb = K >> 8;
                const uint8_t* rp = W + static_cast<size_t>(n) * nsb * BS;
                for (int i = 0; i < nsb; ++i) {
                    const uint8_t* bp = rp + static_cast<size_t>(i) * BS;
                    const float D = rd_half(bp);
                    const uint8_t* pl = bp + 6;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int t = l + 16 * j;
                        const float eff = D * (div255(bp[2 + (j >> 2)]));
                        const float w = sb_weight<CODE>(pl, t, eff, e8p);
#pragma unroll
                        for (int m = 0; m < MB; ++m) acc[m] += w * xp[m][(i << 8) + t];
                    }
                }
            } else if constexpr (CODE == C_MXFP4) {
                const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
                const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
                for (int k0 = 0; k0 < K; k0 += 16) {
                    const int k = k0 + l;
                    const int nib = (wr[k >> 1] >> (4 * (k & 1))) & 15;
                    const float w = mx_lut(nib) * ue8m0(sr[k >> 5]);
#pragma unroll
                    for (int m = 0; m < MB; ++m) acc[m] += w * xp[m][k];
                }
            } else if constexpr (CODE == C_BF16) {
                const uint16_t* wr = reinterpret_cast<const uint16_t*>(W) + static_cast<size_t>(n) * K;
                for (int k0 = 0; k0 < K; k0 += 16) {
                    const int k = k0 + l;
                    const float w = bf16f(wr[k]);
#pragma unroll
                    for (int m = 0; m < MB; ++m) acc[m] += w * xp[m][k];
                }
            } else {  // F32
                const float* wr = reinterpret_cast<const float*>(W) + static_cast<size_t>(n) * K;
                for (int k0 = 0; k0 < K; k0 += 16) {
                    const int k = k0 + l;
                    const float w = wr[k];
#pragma unroll
                    for (int m = 0; m < MB; ++m) acc[m] += w * xp[m][k];
                }
            }
#pragma unroll
            for (int m = 0; m < MB; ++m) {
                const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (l == 0 && m < Mcnt) Y[static_cast<size_t>(M0 + m) * N + n] = s;
            }
        });
    });
}

template <int CODE>
inline void gemv_code(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M, const uint8_t* e8p) {
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 8) { gemv_launch<CODE, 8>(q, W, N, K, X, Y, m0, 8, M, e8p); m0 += 8; }
        else if (rem >= 4) { gemv_launch<CODE, 4>(q, W, N, K, X, Y, m0, 4, M, e8p); m0 += 4; }
        else if (rem >= 2) { gemv_launch<CODE, 2>(q, W, N, K, X, Y, m0, 2, M, e8p); m0 += 2; }
        else { gemv_launch<CODE, 1>(q, W, N, K, X, Y, m0, 1, M, e8p); m0 += 1; }
    }
}

// ---------------------------------------------------------------------------------------------
// S8R (repacked S8_K): int8 weights [N][K], K contiguous, then fp16 scales [N][K/64].  One sub-group per R output rows (R=4: each lane's 16 activations
// are read once for 4 rows); every lane reads 16 weight bytes per row and step with one 128-bit load.  K % 256 == 0.
// ---------------------------------------------------------------------------------------------
inline float s8_dot16(const sycl::vec<uint32_t, 4>& w, const float* xv) {
    float p = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u = w[j];
        p += static_cast<float>(static_cast<int32_t>(u << 24) >> 24) * xv[4 * j + 0];
        p += static_cast<float>(static_cast<int32_t>(u << 16) >> 24) * xv[4 * j + 1];
        p += static_cast<float>(static_cast<int32_t>(u << 8) >> 24) * xv[4 * j + 2];
        p += static_cast<float>(static_cast<int32_t>(u) >> 24) * xv[4 * j + 3];
    }
    return p;
}

template <int R>
inline void gemv_s8r_m1_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* x, float* y) {
    const size_t nsg = static_cast<size_t>(N) / R;
    const size_t gsz = (nsg + 3) / 4 * 4 * 16;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t sgi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (sgi >= static_cast<size_t>(N) / R) return;
            const int n0 = static_cast<int>(sgi) * R;
            const uint8_t* wq = W + static_cast<size_t>(n0) * K;
            const sycl::half* sc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * K) + static_cast<size_t>(n0) * (K >> 6);
            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.f;
            const int ns = K >> 8;
#pragma unroll 2
            for (int s = 0; s < ns; ++s) {
                const int k = (s << 8) + l * 16;
                float xv[16];
                const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + k);
#pragma unroll
                for (int j = 0; j < 4; ++j) { const sycl::vec<float, 4> t = xp[j]; xv[4 * j] = t[0]; xv[4 * j + 1] = t[1]; xv[4 * j + 2] = t[2]; xv[4 * j + 3] = t[3]; }
                sycl::vec<uint32_t, 4> wv[R];
                float sv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    wv[r] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wq + static_cast<size_t>(r) * K + k);
                    sv[r] = static_cast<float>(sc[static_cast<size_t>(r) * (K >> 6) + (k >> 6)]);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r] += s8_dot16(wv[r], xv) * sv[r];
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (l == 0) y[n0 + r] = s;
            }
        });
    });
}

// M activation rows (MB at a time), R output rows per sub-group.
// For MB <= 4: hoists xv[MB][16] once per step and unpacks each row's 16 int8 weights ONCE across all MB tokens (4x fewer unpacks, bit-exact to M=1!).
template <int MB, int R = 1>
inline void gemv_s8r_mb_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M0, int Mcnt) {
    const size_t nsg = static_cast<size_t>(N) / R;
    const size_t gsz = (nsg + 3) / 4 * 4 * 16;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t sgi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (sgi >= nsg) return;
            const int n0 = static_cast<int>(sgi) * R;
            const uint8_t* wq = W + static_cast<size_t>(n0) * K;
            const sycl::half* sc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * K) + static_cast<size_t>(n0) * (K >> 6);
            float acc[R][MB];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < MB; ++m) acc[r][m] = 0.f;
            const int ns = K >> 8;
            if constexpr (MB <= 4) {
                const float* xp_base[MB];
#pragma unroll
                for (int m = 0; m < MB; ++m) xp_base[m] = X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K;
                for (int s = 0; s < ns; ++s) {
                    const int k = (s << 8) + l * 16;
                    float xv[MB][16];
#pragma unroll
                    for (int m = 0; m < MB; ++m) {
                        const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xp_base[m] + k);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const sycl::vec<float, 4> t = xp[j];
                            xv[m][4 * j] = t[0]; xv[m][4 * j + 1] = t[1]; xv[m][4 * j + 2] = t[2]; xv[m][4 * j + 3] = t[3];
                        }
                    }
                    sycl::vec<uint32_t, 4> wv[R];
                    float sv[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        wv[r] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wq + static_cast<size_t>(r) * K + k);
                        sv[r] = static_cast<float>(sc[static_cast<size_t>(r) * (K >> 6) + (k >> 6)]);
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float wf[16];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t u = wv[r][j];
                            wf[4 * j + 0] = static_cast<float>(static_cast<int32_t>(u << 24) >> 24);
                            wf[4 * j + 1] = static_cast<float>(static_cast<int32_t>(u << 16) >> 24);
                            wf[4 * j + 2] = static_cast<float>(static_cast<int32_t>(u << 8) >> 24);
                            wf[4 * j + 3] = static_cast<float>(static_cast<int32_t>(u) >> 24);
                        }
                        const float svr = sv[r];
#pragma unroll
                        for (int m = 0; m < MB; ++m) {
                            float p = 0.f;
#pragma unroll
                            for (int j = 0; j < 16; ++j) p += wf[j] * xv[m][j];
                            acc[r][m] += p * svr;
                        }
                    }
                }
            } else {
                for (int s = 0; s < ns; ++s) {
                    const int k = (s << 8) + l * 16;
                    sycl::vec<uint32_t, 4> wv[R];
                    float sv[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        wv[r] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wq + static_cast<size_t>(r) * K + k);
                        sv[r] = static_cast<float>(sc[static_cast<size_t>(r) * (K >> 6) + (k >> 6)]);
                    }
#pragma unroll
                    for (int m = 0; m < MB; ++m) {
                        const float* xr = X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K + k;
                        float xv[16];
                        const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xr);
#pragma unroll
                        for (int j = 0; j < 4; ++j) { const sycl::vec<float, 4> t = xp[j]; xv[4 * j] = t[0]; xv[4 * j + 1] = t[1]; xv[4 * j + 2] = t[2]; xv[4 * j + 3] = t[3]; }
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][m] += s8_dot16(wv[r], xv) * sv[r];
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const float s = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                    if (l == 0 && m < Mcnt) Y[static_cast<size_t>(M0 + m) * N + n0 + r] = s;
                }
            }
        });
    });
}

inline void gemv_s8r(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    if (M == 1) {
        if (N % 4 == 0) gemv_s8r_m1_launch<4>(q, W, N, K, X, Y); else gemv_s8r_m1_launch<1>(q, W, N, K, X, Y);
        return;
    }
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 5) { const int mc = std::min(8, rem); gemv_s8r_mb_launch<8, 1>(q, W, N, K, X, Y, m0, mc); m0 += mc; }
        else if (rem == 4) {
            if (N % 4 == 0) gemv_s8r_mb_launch<4, 4>(q, W, N, K, X, Y, m0, 4);
            else gemv_s8r_mb_launch<4, 1>(q, W, N, K, X, Y, m0, 4);
            m0 += 4;
        } else if (rem == 3) {
            if (N % 4 == 0) gemv_s8r_mb_launch<3, 4>(q, W, N, K, X, Y, m0, 3);
            else gemv_s8r_mb_launch<3, 1>(q, W, N, K, X, Y, m0, 3);
            m0 += 3;
        } else if (rem >= 2) {
            if (N % 4 == 0) gemv_s8r_mb_launch<2, 4>(q, W, N, K, X, Y, m0, 2);
            else gemv_s8r_mb_launch<2, 1>(q, W, N, K, X, Y, m0, 2);
            m0 += 2;
        } else {
            if (N % 4 == 0) gemv_s8r_m1_launch<4>(q, W, N, K, X + static_cast<size_t>(m0) * K, Y + static_cast<size_t>(m0) * N);
            else gemv_s8r_m1_launch<1>(q, W, N, K, X + static_cast<size_t>(m0) * K, Y + static_cast<size_t>(m0) * N);
            m0 += 1;
        }
    }
}

// BF16 single-row product: one sub-group per R rows, every lane reads 8 weights (16 bytes) per row and step; K % 128 == 0
template <int R>
inline void gemv_bf16_m1_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* x, float* y) {
    const size_t nsg = static_cast<size_t>(N) / R;
    const size_t gsz = (nsg + 3) / 4 * 4 * 16;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t sgi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (sgi >= static_cast<size_t>(N) / R) return;
            const int n0 = static_cast<int>(sgi) * R;
            const uint8_t* wq = W + static_cast<size_t>(n0) * K * 2;
            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.f;
            const int ns = K >> 7;
#pragma unroll 2
            for (int s = 0; s < ns; ++s) {
                const int k = (s << 7) + l * 8;
                const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + k);
                const sycl::vec<float, 4> xa = xp[0], xb = xp[1];
                sycl::vec<uint32_t, 4> wv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) wv[r] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wq + (static_cast<size_t>(r) * K + k) * 2);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float p = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t u = wv[r][j];
                        const float x0 = j < 2 ? xa[2 * j] : xb[2 * (j - 2)], x1 = j < 2 ? xa[2 * j + 1] : xb[2 * (j - 2) + 1];
                        p += sycl::bit_cast<float>(u << 16) * x0 + sycl::bit_cast<float>(u & 0xFFFF0000u) * x1;
                    }
                    acc[r] += p;
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (l == 0) y[n0 + r] = s;
            }
        });
    });
}

// Fast vectorized BF16 verify GEMV (M=2..8, R=4 rows/SG): hoists xv[MB][8] and unpacks each BF16 row ONCE across MB tokens (bit-exact to M=1!)
template <int MB, int R = 4>
inline void gemv_bf16_mb_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M0, int Mcnt) {
    const size_t nsg = static_cast<size_t>(N) / R;
    const size_t gsz = (nsg + 3) / 4 * 4 * 16;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t sgi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (sgi >= nsg) return;
            const int n0 = static_cast<int>(sgi) * R;
            const uint8_t* wq = W + static_cast<size_t>(n0) * K * 2;
            float acc[R][MB];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < MB; ++m) acc[r][m] = 0.f;
            const int ns = K >> 7;
            if constexpr (MB <= 4) {
                const float* xp_base[MB];
#pragma unroll
                for (int m = 0; m < MB; ++m) xp_base[m] = X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K;
                for (int s = 0; s < ns; ++s) {
                    const int k = (s << 7) + l * 8;
                    float xv[MB][8];
#pragma unroll
                    for (int m = 0; m < MB; ++m) {
                        const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xp_base[m] + k);
                        const sycl::vec<float, 4> xa = xp[0], xb = xp[1];
                        xv[m][0] = xa[0]; xv[m][1] = xa[1]; xv[m][2] = xa[2]; xv[m][3] = xa[3];
                        xv[m][4] = xb[0]; xv[m][5] = xb[1]; xv[m][6] = xb[2]; xv[m][7] = xb[3];
                    }
                    sycl::vec<uint32_t, 4> wv[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) wv[r] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wq + (static_cast<size_t>(r) * K + k) * 2);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float wf[8];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t u = wv[r][j];
                            wf[2 * j + 0] = sycl::bit_cast<float>(u << 16);
                            wf[2 * j + 1] = sycl::bit_cast<float>(u & 0xFFFF0000u);
                        }
#pragma unroll
                        for (int m = 0; m < MB; ++m) {
                            float p = 0.f;
#pragma unroll
                            for (int j = 0; j < 8; ++j) p += wf[j] * xv[m][j];
                            acc[r][m] += p;
                        }
                    }
                }
            } else {
                for (int s = 0; s < ns; ++s) {
                    const int k = (s << 7) + l * 8;
                    sycl::vec<uint32_t, 4> wv[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) wv[r] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wq + (static_cast<size_t>(r) * K + k) * 2);
#pragma unroll
                    for (int m = 0; m < MB; ++m) {
                        const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K + k);
                        const sycl::vec<float, 4> xa = xp[0], xb = xp[1];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            float p = 0.f;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t u = wv[r][j];
                                const float x0 = j < 2 ? xa[2 * j] : xb[2 * (j - 2)], x1 = j < 2 ? xa[2 * j + 1] : xb[2 * (j - 2) + 1];
                                p += sycl::bit_cast<float>(u << 16) * x0 + sycl::bit_cast<float>(u & 0xFFFF0000u) * x1;
                            }
                            acc[r][m] += p;
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const float s = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                    if (l == 0 && m < Mcnt) Y[static_cast<size_t>(M0 + m) * N + n0 + r] = s;
                }
            }
        });
    });
}

inline void gemv_bf16(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    if (M == 1) {
        if (N % 4 == 0) gemv_bf16_m1_launch<4>(q, W, N, K, X, Y); else gemv_bf16_m1_launch<1>(q, W, N, K, X, Y);
        return;
    }
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 5) { const int mc = std::min(8, rem); gemv_bf16_mb_launch<8, 1>(q, W, N, K, X, Y, m0, mc); m0 += mc; }
        else if (rem == 4) {
            if (N % 4 == 0) gemv_bf16_mb_launch<4, 4>(q, W, N, K, X, Y, m0, 4);
            else gemv_bf16_mb_launch<4, 1>(q, W, N, K, X, Y, m0, 4);
            m0 += 4;
        } else if (rem == 3) {
            if (N % 4 == 0) gemv_bf16_mb_launch<3, 4>(q, W, N, K, X, Y, m0, 3);
            else gemv_bf16_mb_launch<3, 1>(q, W, N, K, X, Y, m0, 3);
            m0 += 3;
        } else if (rem >= 2) {
            if (N % 4 == 0) gemv_bf16_mb_launch<2, 4>(q, W, N, K, X, Y, m0, 2);
            else gemv_bf16_mb_launch<2, 1>(q, W, N, K, X, Y, m0, 2);
            m0 += 2;
        } else {
            if (N % 4 == 0) gemv_bf16_m1_launch<4>(q, W, N, K, X + static_cast<size_t>(m0) * K, Y + static_cast<size_t>(m0) * N);
            else gemv_bf16_m1_launch<1>(q, W, N, K, X + static_cast<size_t>(m0) * K, Y + static_cast<size_t>(m0) * N);
            m0 += 1;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// S4R (repacked S4_K): packed 4-bit nibbles [N][K/2], K contiguous, then fp16 half-scales [N][K/64] (0.5 * D * u / 255).
// Exact wire arithmetic: (2 * sum(q * x) - 15 * sum(x)) * (0.5 * eff) == sum((q - 7.5) * x) * eff.
// Cuts fixed-trunk VRAM by -47% and halves weight bandwidth vs S8R!  K % 256 == 0.
// ---------------------------------------------------------------------------------------------
inline float s4_dot16(uint64_t w, const float* xv, float sx) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t q = static_cast<uint32_t>(w >> (4 * j)) & 15u;
        s += static_cast<float>(q) * xv[j];
    }
    return 2.0f * s - 15.0f * sx;
}

template <int R>
inline void gemv_s4r_m1_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* x, float* y) {
    const size_t nsg = static_cast<size_t>(N) / R;
    const size_t gsz = (nsg + 3) / 4 * 4 * 16;
    const size_t halfK = static_cast<size_t>(K) >> 1;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t sgi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (sgi >= static_cast<size_t>(N) / R) return;
            const int n0 = static_cast<int>(sgi) * R;
            const uint8_t* wq = W + static_cast<size_t>(n0) * halfK;
            const sycl::half* sc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * halfK) + static_cast<size_t>(n0) * (K >> 6);
            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.f;
            const int ns = K >> 8;
#pragma unroll 2
            for (int s = 0; s < ns; ++s) {
                const int k = (s << 8) + l * 16;
                float xv[16];
                const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + k);
                float sx = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const sycl::vec<float, 4> t = xp[j];
                    xv[4 * j] = t[0]; xv[4 * j + 1] = t[1]; xv[4 * j + 2] = t[2]; xv[4 * j + 3] = t[3];
                    sx += (t[0] + t[1]) + (t[2] + t[3]);
                }
                uint64_t wv[R];
                float sv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    wv[r] = *reinterpret_cast<const uint64_t*>(wq + static_cast<size_t>(r) * halfK + (k >> 1));
                    sv[r] = static_cast<float>(sc[static_cast<size_t>(r) * (K >> 6) + (k >> 6)]);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r] += s4_dot16(wv[r], xv, sx) * sv[r];
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (l == 0) y[n0 + r] = s;
            }
        });
    });
}

// Row-invariant M activation rows (MB at a time), R output rows per sub-group.
// For MB <= 4: hoists xv[MB][16] + sx[MB] once and unpacks 16 4-bit weights ONCE per row across all MB tokens (4x fewer unpacks, bit-exact to M=1!).
template <int MB, int R = 1>
inline void gemv_s4r_mb_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M0, int Mcnt) {
    const size_t nsg = static_cast<size_t>(N) / R;
    const size_t gsz = (nsg + 3) / 4 * 4 * 16;
    const size_t halfK = static_cast<size_t>(K) >> 1;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t sgi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (sgi >= nsg) return;
            const int n0 = static_cast<int>(sgi) * R;
            const uint8_t* wq = W + static_cast<size_t>(n0) * halfK;
            const sycl::half* sc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * halfK) + static_cast<size_t>(n0) * (K >> 6);
            float acc[R][MB];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < MB; ++m) acc[r][m] = 0.f;
            const int ns = K >> 8;
            if constexpr (MB <= 4) {
                const float* xp_base[MB];
#pragma unroll
                for (int m = 0; m < MB; ++m) xp_base[m] = X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K;
                for (int s = 0; s < ns; ++s) {
                    const int k = (s << 8) + l * 16;
                    float xv[MB][16];
                    float sx[MB];
#pragma unroll
                    for (int m = 0; m < MB; ++m) {
                        const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xp_base[m] + k);
                        float sm = 0.f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const sycl::vec<float, 4> t = xp[j];
                            xv[m][4 * j] = t[0]; xv[m][4 * j + 1] = t[1]; xv[m][4 * j + 2] = t[2]; xv[m][4 * j + 3] = t[3];
                            sm += (t[0] + t[1]) + (t[2] + t[3]);
                        }
                        sx[m] = sm;
                    }
                    uint64_t wv[R];
                    float sv[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        wv[r] = *reinterpret_cast<const uint64_t*>(wq + static_cast<size_t>(r) * halfK + (k >> 1));
                        sv[r] = static_cast<float>(sc[static_cast<size_t>(r) * (K >> 6) + (k >> 6)]);
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float wf[16];
                        const uint64_t w64 = wv[r];
#pragma unroll
                        for (int j = 0; j < 16; ++j) wf[j] = static_cast<float>(static_cast<uint32_t>(w64 >> (4 * j)) & 15u);
                        const float svr = sv[r];
#pragma unroll
                        for (int m = 0; m < MB; ++m) {
                            float p = 0.f;
#pragma unroll
                            for (int j = 0; j < 16; ++j) p += wf[j] * xv[m][j];
                            acc[r][m] += (2.0f * p - 15.0f * sx[m]) * svr;
                        }
                    }
                }
            } else {
                for (int s = 0; s < ns; ++s) {
                    const int k = (s << 8) + l * 16;
                    uint64_t wv[R];
                    float sv[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        wv[r] = *reinterpret_cast<const uint64_t*>(wq + static_cast<size_t>(r) * halfK + (k >> 1));
                        sv[r] = static_cast<float>(sc[static_cast<size_t>(r) * (K >> 6) + (k >> 6)]);
                    }
#pragma unroll
                    for (int m = 0; m < MB; ++m) {
                        const float* xr = X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K + k;
                        float xv[16];
                        const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xr);
                        float sx = 0.f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const sycl::vec<float, 4> t = xp[j];
                            xv[4 * j] = t[0]; xv[4 * j + 1] = t[1]; xv[4 * j + 2] = t[2]; xv[4 * j + 3] = t[3];
                            sx += (t[0] + t[1]) + (t[2] + t[3]);
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][m] += s4_dot16(wv[r], xv, sx) * sv[r];
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const float s = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                    if (l == 0 && m < Mcnt) Y[static_cast<size_t>(M0 + m) * N + n0 + r] = s;
                }
            }
        });
    });
}

inline void gemv_s4r(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    if (M == 1) {
        if (N % 4 == 0) gemv_s4r_m1_launch<4>(q, W, N, K, X, Y); else gemv_s4r_m1_launch<1>(q, W, N, K, X, Y);
        return;
    }
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 5) { const int mc = std::min(8, rem); gemv_s4r_mb_launch<8, 1>(q, W, N, K, X, Y, m0, mc); m0 += mc; }
        else if (rem == 4) {
            if (N % 4 == 0) gemv_s4r_mb_launch<4, 4>(q, W, N, K, X, Y, m0, 4);
            else gemv_s4r_mb_launch<4, 1>(q, W, N, K, X, Y, m0, 4);
            m0 += 4;
        } else if (rem == 3) {
            if (N % 4 == 0) gemv_s4r_mb_launch<3, 4>(q, W, N, K, X, Y, m0, 3);
            else gemv_s4r_mb_launch<3, 1>(q, W, N, K, X, Y, m0, 3);
            m0 += 3;
        } else if (rem >= 2) {
            if (N % 4 == 0) gemv_s4r_mb_launch<2, 4>(q, W, N, K, X, Y, m0, 2);
            else gemv_s4r_mb_launch<2, 1>(q, W, N, K, X, Y, m0, 2);
            m0 += 2;
        } else {
            if (N % 4 == 0) gemv_s4r_m1_launch<4>(q, W, N, K, X + static_cast<size_t>(m0) * K, Y + static_cast<size_t>(m0) * N);
            else gemv_s4r_m1_launch<1>(q, W, N, K, X + static_cast<size_t>(m0) * K, Y + static_cast<size_t>(m0) * N);
            m0 += 1;
        }
    }
}

// A subgroup owns two output channels. Reuse each activation vector
// across both channels, and each weight across adjacent input rows.
template <int M>
inline void s8t_pair(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int blocks = 1) {
    size_t grid = (static_cast<size_t>(N) / 2 + 3) / 4 * 64;
    q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(blocks), grid}, {1, 64}), [=](sycl::nd_item<2> it) NCSY_SG16 {
        const auto sg = it.get_sub_group();
        const int offset = static_cast<int>(it.get_global_id(0)) * M;
        unsigned subgroup = static_cast<unsigned>(it.get_global_id(1) / 16);
        const int row = static_cast<int>(subgroup) * 2;
        if (row >= N) return;
        const int l = sg.get_local_linear_id();
        const auto* scales = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * K);
        float acc[M][2] = {};
        constexpr int unroll_groups = M == 8 ? 1 : 2;
#pragma unroll unroll_groups
        for (int g = 0; g < K / 256; ++g) {
            sycl::uint4 words[2];
            float sw[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int n = row + r, k = g * 256 + l * 16;
                const size_t pos = S8Panel::weight(n, k, K);
                words[r] = *reinterpret_cast<const sycl::uint4*>(W + pos);
            }
            {
                const auto* p = scales + S8Panel::scale(row, g * 4 + (l >> 2), K);
                const auto pair = *reinterpret_cast<const sycl::half2*>(p);
                sw[0] = static_cast<float>(pair[0]);
                sw[1] = static_cast<float>(pair[1]);
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const auto* p = reinterpret_cast<const sycl::float4*>(X + (offset + m) * K + g * 256 + l * 16);
                sycl::float4 x[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) x[i] = p[i];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const auto codes = words[r].as<sycl::vec<int8_t, 16>>();
                    float dot = 0.f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) dot += static_cast<float>(codes[j]) * x[j / 4][j % 4];
                    acc[m][r] += dot * sw[r];
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (unsigned mask = 8; mask; mask >>= 1)
                    acc[m][r] += sycl::permute_group_by_xor(sg, acc[m][r], mask);
            }
        if (!l) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float* out = Y + (offset + m) * N + row;
                out[0] = acc[m][0];
                out[1] = acc[m][1];
            }
        }
    });
}


inline void gemv_s8t(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    if (M >= 8) {
        s8t_pair<8>(q, W, N, K, X, Y, M / 8);
        X += (M / 8) * 8 * K;
        Y += (M / 8) * 8 * N;
        M %= 8;
    }
    if (M >= 4) {
        s8t_pair<4>(q, W, N, K, X, Y);
        X += 4 * K;
        Y += 4 * N;
        M -= 4;
    }
    switch (M) {
        case 1: return s8t_pair<1>(q, W, N, K, X, Y);
        case 2: return s8t_pair<2>(q, W, N, K, X, Y);
        case 3: return s8t_pair<3>(q, W, N, K, X, Y);
    }
}

template <int R, int M>
inline void gemv_bf16_columns(sycl::sub_group sg, int l, int n0, const uint8_t* W, int N, int K,
                              const float* x, float* y) {
    const uint8_t* wq = W + static_cast<size_t>(n0) * K * 2;
    float acc[M][R] = {};
    const int ns = K >> 7;
#pragma unroll 2
    for (int s = 0; s < ns; ++s) {
        const int k = (s << 7) + l * 8;
        sycl::vec<uint32_t, 4> wv[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wv[r] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wq + (static_cast<size_t>(r) * K + k) * 2);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const auto* xp = reinterpret_cast<const sycl::float4*>(x + m * K + k);
            const sycl::float4 xa = xp[0], xb = xp[1];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float p = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t u = wv[r][j];
                    const float x0 = j < 2 ? xa[2 * j] : xb[2 * (j - 2)], x1 = j < 2 ? xa[2 * j + 1] : xb[2 * (j - 2) + 1];
                    p += sycl::bit_cast<float>(u << 16) * x0 + sycl::bit_cast<float>(u & 0xFFFF0000u) * x1;
                }
                acc[m][r] += p;
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float s = sycl::reduce_over_group(sg, acc[m][r], sycl::plus<float>());
            if (l == 0) y[m * N + n0 + r] = s;
        }
}

// Each part owns a contiguous range of output channels. The device
// loads a descriptor only once per subgroup, then uses the same dot as
// a standalone projection. Parts need not be adjacent in memory.
struct BfProjection {
    const uint8_t* weights;
    const float* input;
    float* output;
    int width;
};

template <int Count>
struct BfBatch { BfProjection part[Count]; };

template <int M, int Count>
inline void bf16_group(sycl::queue& q, BfBatch<Count> batch) {
    constexpr int K = 3072, R = M == 2 ? 2 : 4, W = M == 2 ? 32 : 64;
    int total = 0;
    for (const auto& p : batch.part) total += p.width;
    const size_t grid = (static_cast<size_t>(total) / R + W / 16 - 1) / (W / 16) * W;
    q.parallel_for(sycl::nd_range<1>(grid, W), [=](sycl::nd_item<1> it) NCSY_SG16 {
        const auto sg = it.get_sub_group();
        const int l = sg.get_local_linear_id();
        int n0 = it.get_global_id(0) / 16 * R;
        if (n0 >= total) return;
        auto item = batch.part[0];
#pragma unroll
        for (int i = 1; i < Count; ++i) {
            if (n0 >= item.width) {
                n0 -= item.width;
                item = batch.part[i];
            }
        }
        gemv_bf16_columns<R, M>(sg, l, n0, item.weights, item.width, K, item.input, item.output);
    });
}

inline bool gemv1(sycl::queue& q, int code, const uint8_t* W, int N, int K, const float* x, float* y, const uint8_t* e8p);
inline void gemv(sycl::queue& q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M, const uint8_t* e8p) {
    if (code == C_S8R) { gemv_s8r(q, W, N, K, X, Y, M); return; }
    if (code == C_S4R) { gemv_s4r(q, W, N, K, X, Y, M); return; }
    if (code == C_BF16 && M <= 8 && K % 128 == 0) {
        gemv_bf16(q, W, N, K, X, Y, M);
        return;
    }
    if (M == 1 && (code != C_S8K || N <= 1024) && gemv1(q, code, W, N, K, X, Y, e8p)) return;
    switch (code) {
        case C_S2K: gemv_code<C_S2K>(q, W, N, K, X, Y, M, e8p); break;
        case C_S3K: gemv_code<C_S3K>(q, W, N, K, X, Y, M, e8p); break;
        case C_S4K: gemv_code<C_S4K>(q, W, N, K, X, Y, M, e8p); break;
        case C_S5K: gemv_code<C_S5K>(q, W, N, K, X, Y, M, e8p); break;
        case C_S6K: gemv_code<C_S6K>(q, W, N, K, X, Y, M, e8p); break;
        case C_E8P: gemv_code<C_E8P>(q, W, N, K, X, Y, M, e8p); break;
        case C_S8K: gemv_code<C_S8K>(q, W, N, K, X, Y, M, e8p); break;
        case C_MXFP4: gemv_code<C_MXFP4>(q, W, N, K, X, Y, M, e8p); break;
        case C_BF16: gemv_code<C_BF16>(q, W, N, K, X, Y, M, e8p); break;
        case C_F32: gemv_code<C_F32>(q, W, N, K, X, Y, M, e8p); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------------------------
// grouped small-M gemm for the routed experts of a prefill chunk: one launch covers every (expert, 8-row tile, output row)
//   tile: weights of one expert matrix, rows [row0, row0+nrows) of the expert-sorted activation buffer X[., K]
//   Y row = ymap ? ymap[row] : row ; Y[(row)*N + n] = W[n] . X[row]
// ---------------------------------------------------------------------------------------------
// Private device tags. Neither value is a wire format.
constexpr int C_E8P4 = 32, C_S3K4 = 33;
// Native routed projections are [4096,768] and [768,4096]. In the
// BMG working copy of E8P and S3K, one group holds the same 256 K
// positions for four consecutive output channels. Keep the low words,
// optional S3K high words, FP16 multipliers and byte scales in separate
// planes. This is a permutation of the original 70 or 102 bytes/block.
struct ExpertRows4 {
    static constexpr int blocks = 768 * 4096 / 256;
    static constexpr int groups = blocks / 4;
    static constexpr int lo_bytes = 64 * blocks;
    static int multipliers(int code) { return (code == C_S3K ? 96 : 64) * blocks; }
    static int group(int n, int K, int i) { return (n / 4) * (K / 256) + i; }
    static int word(int g, int l, int r) { return (g * 16 + l) * 4 + r; }
    static int scale(int g, int s, int r) { return (g * 4 + s) * 4 + r; }

    static void pack(const uint8_t* src, uint8_t* dst, int K, int code, int g, int l) {
        const bool s3 = code == C_S3K;
        const int step = K / 256;
        const int first = (g / step) * 4 * step + g % step;
        uint8_t* mult = dst + multipliers(code);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint8_t* p = src + (first + r * step) * (s3 ? 102 : 70);
            const int idx = word(g, l, r);
            const auto* pair = reinterpret_cast<const uint16_t*>(p + 6 + 4 * l);
            reinterpret_cast<uint32_t*>(dst)[idx] = uint32_t(pair[0]) | (uint32_t(pair[1]) << 16);
            if (s3) reinterpret_cast<uint16_t*>(dst + lo_bytes)[idx] = reinterpret_cast<const uint16_t*>(p + 70)[l];
            if (!l) reinterpret_cast<uint16_t*>(mult)[g * 4 + r] = *reinterpret_cast<const uint16_t*>(p);
            if (l < 4) mult[2 * blocks + scale(g, l, r)] = p[2 + l];
        }
    }

    static float factor(const uint8_t* W, int code, int g, int s, int r) {
        const auto* mult = W + multipliers(code);
        return rd_half(mult + (4 * g + r) * 2) * div255(mult[2 * blocks + scale(g, s, r)]);
    }
};


struct Tile {
    const uint8_t* W;
    int32_t code;
    int32_t row0;
    int32_t nrows;
    int32_t pad;
};

template <int CODE, int MB>
inline void tile_body(const uint8_t* W, int N, int K, int n, const float* const* xp, float* acc, int l, const uint8_t* e8p) {
    if constexpr (CODE == C_E8P4 || CODE == C_S3K4) {
        constexpr int base = CODE == C_E8P4 ? C_E8P : C_S3K;
        const int r = n & 3;
        for (int i = 0; i < K / 256; ++i) {
            const int g = ExpertRows4::group(n, K, i);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int index = ExpertRows4::word(g, j, r);
                const uint32_t lo = reinterpret_cast<const uint32_t*>(W)[index];
                const float scale = ExpertRows4::factor(W, base, g, j / 4, r);
                float weight;
                if constexpr (CODE == C_E8P4) {
                    const uint32_t enc = lo >> ((l >> 3) * 16);
                    const float mag = e8p[8 * (enc & 255) + (l & 7)];
                    weight = ((enc >> (8 + (l & 7))) & 1 ? -mag : mag) * scale;
                } else {
                    const uint32_t hi = reinterpret_cast<const uint16_t*>(W + ExpertRows4::lo_bytes)[index];
                    const uint32_t v = ((lo >> (2 * l)) & 3u) | (((hi >> l) & 1u) << 2);
                    weight = (static_cast<float>(v) - 3.5f) * scale;
                }
#pragma unroll
                for (int m = 0; m < MB; ++m) acc[m] += weight * xp[m][i * 256 + 16 * j + l];
            }
        }
    } else if constexpr (CODE >= 2 && CODE <= 8) {
        constexpr int BS = (CODE == 2) ? 70 : (CODE == 3) ? 102 : (CODE == 4) ? 134 : (CODE == 5) ? 166 : (CODE == 6) ? 198 : (CODE == 7) ? 70 : 262;
        const int nsb = K >> 8;
        const uint8_t* rp = W + static_cast<size_t>(n) * nsb * BS;
        for (int i = 0; i < nsb; ++i) {
            const uint8_t* bp = rp + static_cast<size_t>(i) * BS;
            const float D = rd_half(bp);
            const uint8_t* pl = bp + 6;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int t = l + 16 * j;
                const float eff = D * (div255(bp[2 + (j >> 2)]));
                const float w = sb_weight<CODE>(pl, t, eff, e8p);
#pragma unroll
                for (int m = 0; m < MB; ++m) acc[m] += w * xp[m][(i << 8) + t];
            }
        }
    } else {  // MXFP4
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
        for (int k0 = 0; k0 < K; k0 += 32) {
            const int k = k0 + l * 2;
            const int byte = wr[k >> 1];
            const float sc = ue8m0(sr[k0 >> 5]);
            const float w0 = mx_lut(byte & 15) * sc, w1 = mx_lut(byte >> 4) * sc;
#pragma unroll
            for (int m = 0; m < MB; ++m) acc[m] += w0 * xp[m][k] + w1 * xp[m][k + 1];
        }
    }
}

inline void gemm_grouped(sycl::queue& q, const Tile* tiles, int ntiles, int N, int K, const float* X, float* Y, const int32_t* ymap, const uint8_t* e8p) {
    if (ntiles <= 0) return;
    const size_t gsz = (static_cast<size_t>(ntiles) * N * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t row = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (row >= static_cast<size_t>(ntiles) * N) return;
            const int ti = static_cast<int>(row / N), n = static_cast<int>(row % N);
            const Tile tl = tiles[ti];
            // two passes of 4 rows (keeps the register use of the 8-codec switch below the spill limit)
            for (int hb = 0; hb < 2; ++hb) {
                const int r0 = hb * 4;
                if (r0 >= tl.nrows) break;
                const int cnt = sycl::min(4, tl.nrows - r0);
                const float* xp[4];
                for (int m = 0; m < 4; ++m) xp[m] = X + static_cast<size_t>(tl.row0 + r0 + (m < cnt ? m : cnt - 1)) * K;
                float acc[4];
                for (int m = 0; m < 4; ++m) acc[m] = 0.f;
                switch (tl.code) {
                    case C_S2K: tile_body<C_S2K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S3K: tile_body<C_S3K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S3K4: tile_body<C_S3K4, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S4K: tile_body<C_S4K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S5K: tile_body<C_S5K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S6K: tile_body<C_S6K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_E8P: tile_body<C_E8P, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_E8P4: tile_body<C_E8P4, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S8K: tile_body<C_S8K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    default: tile_body<C_MXFP4, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                    if (l == 0 && m < cnt) {
                        const int r = tl.row0 + r0 + m;
                        Y[static_cast<size_t>(ymap ? ymap[r] : r) * N + n] = s;
                    }
                }
            }
        });
    });
}

// FWHT-128 of the 128-blocks of the rows of X whose flag is set (flags per row)
inline void fwht128_flagged(sycl::queue& q, float* X, int nrows, int blocks_per_row, const uint8_t* flag) {
    const size_t nblocks = static_cast<size_t>(nrows) * blocks_per_row;
    const size_t gsz = (nblocks * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t b = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (b >= nblocks) return;
            if (!flag[b / blocks_per_row]) return;
            float v[8];
            float* p = X + b * 128 + l * 8;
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
            constexpr float inv = 0.08838834764831845f;
#pragma unroll
            for (int e = 0; e < 8; ++e) p[e] = v[e] * inv;
        });
    });
}

// Fused prologue of the decode expert GEMVs: X[row] = [relu2](src[row * src_stride]) and then FWHT-128 of its 128-blocks when flag[row] is set.
// replicate (src_stride 0, no relu2) + rotate for the input of w1; relu2 (src = X, in place) + rotate for the input of w2.  One launch instead of two.
template <bool RELU2>
inline void fwht128_flagged_src(sycl::queue& q, const float* src, size_t src_stride, float* X, int nrows, int blocks_per_row, const uint8_t* flag) {
    const size_t nblocks = static_cast<size_t>(nrows) * blocks_per_row;
    const size_t gsz = (nblocks * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t b = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (b >= nblocks) return;
            const size_t row = b / blocks_per_row, blk = b % blocks_per_row;
            const float* sp = src + row * src_stride + blk * 128 + l * 8;
            float* p = X + b * 128 + l * 8;
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = sp[e];
                if constexpr (RELU2) {
                    const float c = 16.0f * sycl::tanh(v[e] * (1.0f / 16.0f));
                    const float r = c > 0.f ? c : 0.f;
                    v[e] = r * r;
                }
            }
            if (flag[row]) {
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
#pragma unroll
            for (int e = 0; e < 8; ++e) p[e] = v[e];
        });
    });
}

// ---------------------------------------------------------------------------------------------
// batched single-row gemv over up to 10 items with different weights / codecs (one launch for all routed experts of a decode token)
// item i: y_i[n] = W_i[n] . x_i  (N and K are the same for all items of one call)
// ---------------------------------------------------------------------------------------------
struct MultiItem {
    const uint8_t* W;
    const float* x;
    float* y;
    int code;
    int pad;
};

// one output row of a single-row product, K split over nparts sub-groups (part = this sub-group's index)
template <int CODE>
inline float dot_row1(const uint8_t* W, int N, int K, int n, const float* x, int l, const uint8_t* e8p, int part = 0, int nparts = 1) {
    float acc = 0.f;
    if constexpr (CODE >= 2 && CODE <= 8) {
        constexpr int BS = (CODE == 2) ? 70 : (CODE == 3) ? 102 : (CODE == 4) ? 134 : (CODE == 5) ? 166 : (CODE == 6) ? 198 : (CODE == 7) ? 70 : 262;
        const int nsb = K >> 8;
        const uint8_t* rp = W + static_cast<size_t>(n) * nsb * BS;
        for (int i = part; i < nsb; i += nparts) {
            const uint8_t* bp = rp + static_cast<size_t>(i) * BS;
            const float D = rd_half(bp);
            const uint8_t* pl = bp + 6;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int t = l + 16 * j;
                const float eff = D * (div255(bp[2 + (j >> 2)]));
                acc += sb_weight<CODE>(pl, t, eff, e8p) * x[(i << 8) + t];
            }
        }
    } else if constexpr (CODE == C_MXFP4) {
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
        for (int k0 = part * 32; k0 < K; k0 += 32 * nparts) {  // 32-weight blocks (one scale each) per part, 2 weights per lane
            const int k = k0 + l * 2;
            const int byte = wr[k >> 1];
            const float sc = ue8m0(sr[k0 >> 5]);
            acc += (mx_lut(byte & 15) * x[k] + mx_lut(byte >> 4) * x[k + 1]) * sc;
        }
    } else if constexpr (CODE == C_BF16) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(W) + static_cast<size_t>(n) * K;
        for (int k0 = part * 16; k0 < K; k0 += 16 * nparts) acc += bf16f(wr[k0 + l]) * x[k0 + l];
    } else {  // F32
        const float* wr = reinterpret_cast<const float*>(W) + static_cast<size_t>(n) * K;
        for (int k0 = part * 16; k0 < K; k0 += 16 * nparts) acc += wr[k0 + l] * x[k0 + l];
    }
    return acc;
}

constexpr int kSplit = 4;  // sub-groups per row in the single-row kernels

template <int CODE>
inline void gemv1_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* x, float* y, const uint8_t* e8p) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16 * 4), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(N) * 16 * kSplit, 16 * kSplit), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int n = static_cast<int>(it.get_group(0));
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int part = static_cast<int>(it.get_local_id(0)) >> 4;
            float acc = dot_row1<CODE>(W, N, K, n, x, l, e8p, part, kSplit);
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (l == 0) red[part] = acc;
            sycl::group_barrier(it.get_group());
            if (it.get_local_id(0) == 0) y[n] = red[0] + red[1] + red[2] + red[3];
        });
    });
}

inline bool gemv1(sycl::queue& q, int code, const uint8_t* W, int N, int K, const float* x, float* y, const uint8_t* e8p) {
    switch (code) {
        case C_S2K: gemv1_launch<C_S2K>(q, W, N, K, x, y, e8p); break;
        case C_S3K: gemv1_launch<C_S3K>(q, W, N, K, x, y, e8p); break;
        case C_S4K: gemv1_launch<C_S4K>(q, W, N, K, x, y, e8p); break;
        case C_S5K: gemv1_launch<C_S5K>(q, W, N, K, x, y, e8p); break;
        case C_S6K: gemv1_launch<C_S6K>(q, W, N, K, x, y, e8p); break;
        case C_E8P: gemv1_launch<C_E8P>(q, W, N, K, x, y, e8p); break;
        case C_S8K: gemv1_launch<C_S8K>(q, W, N, K, x, y, e8p); break;
        case C_MXFP4: gemv1_launch<C_MXFP4>(q, W, N, K, x, y, e8p); break;
        case C_BF16: gemv1_launch<C_BF16>(q, W, N, K, x, y, e8p); break;
        case C_F32: gemv1_launch<C_F32>(q, W, N, K, x, y, e8p); break;
        default: return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Lane-contiguous decode of one row (K % 256 == 0 for the superblock codecs, K % 512 == 0 for MXFP4): in every step lane l owns the 16 consecutive weights
// [16 l, 16 l + 16) of the step's 256 (superblock codecs) or 16-weight run, reads their packed bytes with 16/32-bit loads and the 16 activations with four
// 128-bit loads.  Same arithmetic as dot_row1 (weight = eff * code), only the order of the additions differs.
// ---------------------------------------------------------------------------------------------
inline float ld_f16(const uint8_t* p) { return static_cast<float>(sycl::bit_cast<sycl::half>(*reinterpret_cast<const uint16_t*>(p))); }
inline void ld_x16(const float* x, float* xv) {
    const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x);
#pragma unroll
    for (int j = 0; j < 4; ++j) { const sycl::vec<float, 4> t = xp[j]; xv[4 * j] = t[0]; xv[4 * j + 1] = t[1]; xv[4 * j + 2] = t[2]; xv[4 * j + 3] = t[3]; }
}
inline float xsign(float x, uint32_t neg) { return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(x) ^ (neg << 31)); }

template <int CODE>
inline float dot_lc(const uint8_t* W, int N, int K, int n, const float* x, int l, const uint8_t* e8p) {
    float acc = 0.f;
    if constexpr (CODE == C_E8P) {
        const int nsb = K >> 8;
        const uint8_t* rp = W + static_cast<size_t>(n) * nsb * 70;
        for (int i = 0; i < nsb; ++i) {
            const uint8_t* bp = rp + static_cast<size_t>(i) * 70;
            const float eff = ld_f16(bp) * (div255(bp[2 + (l >> 2)]));
            const uint32_t b0 = *reinterpret_cast<const uint16_t*>(bp + 6 + 4 * l), b1 = *reinterpret_cast<const uint16_t*>(bp + 6 + 4 * l + 2);
            const uint64_t m0 = *reinterpret_cast<const uint64_t*>(e8p + (b0 & 255u) * 8), m1 = *reinterpret_cast<const uint64_t*>(e8p + (b1 & 255u) * 8);
            const uint32_t s0 = b0 >> 8, s1 = b1 >> 8;
            float xv[16];
            ld_x16(x + (i << 8) + 16 * l, xv);
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s += static_cast<float>(static_cast<uint32_t>(m0 >> (8 * k)) & 255u) * xsign(xv[k], (s0 >> k) & 1u);
                s += static_cast<float>(static_cast<uint32_t>(m1 >> (8 * k)) & 255u) * xsign(xv[8 + k], (s1 >> k) & 1u);
            }
            acc += s * eff;
        }
    } else if constexpr (CODE == C_S3K) {
        const int nsb = K >> 8;
        const uint8_t* rp = W + static_cast<size_t>(n) * nsb * 102;
        for (int i = 0; i < nsb; ++i) {
            const uint8_t* bp = rp + static_cast<size_t>(i) * 102;
            const float eff = ld_f16(bp) * (div255(bp[2 + (l >> 2)]));
            const uint8_t* pl = bp + 6;
            const uint32_t L = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pl + 4 * l)) | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pl + 4 * l + 2)) << 16);
            const uint32_t H = *reinterpret_cast<const uint16_t*>(pl + 64 + 2 * l);
            float xv[16];
            ld_x16(x + (i << 8) + 16 * l, xv);
            float s = 0.f, sx = 0.f;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const uint32_t q = ((L >> (2 * m)) & 3u) | (((H >> m) & 1u) << 2);
                s += static_cast<float>(q) * xv[m];
                sx += xv[m];
            }
            acc += (s - 3.5f * sx) * eff;
        }
    } else if constexpr (CODE == C_MXFP4) {
        // 16 weights per lane and step, two lanes per 32-weight scale; E2M1 magnitudes are the fp16 values whose 3 low payload bits sit in the exponent / top mantissa
        // field, scaled by 2^-14 (folded into the scale as 2^14)
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
        for (int k0 = 0; k0 < K; k0 += 256) {
            const int k = k0 + 16 * l;
            const uint64_t wv = *reinterpret_cast<const uint64_t*>(wr + (k >> 1));
            const float sc = ue8m0(sr[k >> 5]) * 16384.0f;
            float xv[16];
            ld_x16(x + k, xv);
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t nb = static_cast<uint32_t>(wv >> (4 * j)) & 15u;
                const uint16_t hb = static_cast<uint16_t>(((nb & 7u) << 9) | ((nb & 8u) << 12));
                s += static_cast<float>(sycl::bit_cast<sycl::half>(hb)) * xv[j];
            }
            acc += s * sc;
        }
    } else {
        acc = dot_row1<CODE>(W, N, K, n, x, l, e8p, 0, 1);
    }
    return acc;
}

inline float e8p_step(uint32_t b0, uint32_t b1, const float* xv, const uint8_t* e8p, float eff) {
    const uint64_t m0 = *reinterpret_cast<const uint64_t*>(e8p + (b0 & 255u) * 8), m1 = *reinterpret_cast<const uint64_t*>(e8p + (b1 & 255u) * 8);
    const uint32_t s0 = b0 >> 8, s1 = b1 >> 8;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s += static_cast<float>(static_cast<uint32_t>(m0 >> (8 * k)) & 255u) * xsign(xv[k], (s0 >> k) & 1u);
        s += static_cast<float>(static_cast<uint32_t>(m1 >> (8 * k)) & 255u) * xsign(xv[8 + k], (s1 >> k) & 1u);
    }
    return s * eff;
}

inline float s3k_step(uint32_t L, uint32_t H, const float* xv, float eff) {
    float s = 0.f, sx = 0.f;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        const uint32_t q = ((L >> (2 * m)) & 3u) | (((H >> m) & 1u) << 2);
        s += static_cast<float>(q) * xv[m];
        sx += xv[m];
    }
    return (s - 3.5f * sx) * eff;
}


// One 256-weight step (superblock `i`) of row n for lane l, with the lane's 16 activations xv already loaded; returns the lane's partial sum.
template <int CODE>
inline float step_lc(const uint8_t* W, int N, int K, int n, int i, const float* xv, int l, const uint8_t* e8p) {
    if constexpr (CODE == C_E8P) {
        const uint8_t* bp = W + (static_cast<size_t>(n) * (K >> 8) + i) * 70;
        const float eff = ld_f16(bp) * (div255(bp[2 + (l >> 2)]));
        const uint32_t b0 = *reinterpret_cast<const uint16_t*>(bp + 6 + 4 * l), b1 = *reinterpret_cast<const uint16_t*>(bp + 6 + 4 * l + 2);
        const uint64_t m0 = *reinterpret_cast<const uint64_t*>(e8p + (b0 & 255u) * 8), m1 = *reinterpret_cast<const uint64_t*>(e8p + (b1 & 255u) * 8);
        const uint32_t s0 = b0 >> 8, s1 = b1 >> 8;
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s += static_cast<float>(static_cast<uint32_t>(m0 >> (8 * k)) & 255u) * xsign(xv[k], (s0 >> k) & 1u);
            s += static_cast<float>(static_cast<uint32_t>(m1 >> (8 * k)) & 255u) * xsign(xv[8 + k], (s1 >> k) & 1u);
        }
        return s * eff;
    } else if constexpr (CODE == C_S3K) {
        const uint8_t* bp = W + (static_cast<size_t>(n) * (K >> 8) + i) * 102;
        const float eff = ld_f16(bp) * (div255(bp[2 + (l >> 2)]));
        const uint8_t* pl = bp + 6;
        const uint32_t L = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pl + 4 * l)) | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pl + 4 * l + 2)) << 16);
        const uint32_t H = *reinterpret_cast<const uint16_t*>(pl + 64 + 2 * l);
        float s = 0.f, sx = 0.f;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const uint32_t q = ((L >> (2 * m)) & 3u) | (((H >> m) & 1u) << 2);
            s += static_cast<float>(q) * xv[m];
            sx += xv[m];
        }
        return (s - 3.5f * sx) * eff;
    } else {  // C_MXFP4
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
        const int k = (i << 8) + 16 * l;
        const uint64_t wv = *reinterpret_cast<const uint64_t*>(wr + (k >> 1));
        const float sc = ue8m0(sr[k >> 5]) * 16384.0f;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t nb = static_cast<uint32_t>(wv >> (4 * j)) & 15u;
            const uint16_t hb = static_cast<uint16_t>(((nb & 7u) << 9) | ((nb & 8u) << 12));
            s += static_cast<float>(sycl::bit_cast<sycl::half>(hb)) * xv[j];
        }
        return s * sc;

    }
}

// R consecutive rows per sub-group: the lane's 16 activations are loaded once per step and used for all R rows (independent accumulators)
template <int CODE, int R>
inline void dot_lc_rows(const uint8_t* W, int N, int K, int n0, const float* x, int l, const uint8_t* e8p, float* acc) {
    const int nsb = K >> 8;
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int i = 0; i < nsb; ++i) {
        float xv[16];
        ld_x16(x + (i << 8) + 16 * l, xv);
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] += step_lc<CODE>(W, N, K, n0 + r, i, xv, l, e8p);
    }
}

// Read 16 weights for each of the four channels with a single
// aligned load.
template <int Code>
inline void dot_rows4(const MultiItem& a, int K, int n, int l, const uint8_t* e8p, float* acc) {
    const auto* scales = a.W + ExpertRows4::multipliers(Code);
    for (int i = 0; i < K / 256; ++i) {
        const int g = ExpertRows4::group(n, K, i);
        const auto lo = reinterpret_cast<const sycl::uint4*>(a.W)[g * 16 + l];
        sycl::ushort4 hi;
        if constexpr (Code == C_S3K) hi = reinterpret_cast<const sycl::ushort4*>(a.W + ExpertRows4::lo_bytes)[g * 16 + l];
        const auto d = reinterpret_cast<const sycl::half4*>(scales)[g];
        const auto sc = reinterpret_cast<const sycl::uchar4*>(scales + 2 * ExpertRows4::blocks)[g * 4 + (l >> 2)];
        float x[16];
        ld_x16(a.x + i * 256 + 16 * l, x);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float eff = static_cast<float>(d[r]) * div255(sc[r]);
            // Keep the rounded, scaled dot separate from accumulation.
            if constexpr (Code == C_E8P) {
                acc[r] += e8p_step(lo[r] & 65535u, lo[r] >> 16, x, e8p, eff);
            } else {
                acc[r] += s3k_step(lo[r], hi[r], x, eff);
            }
        }
    }
}

template <int R>
inline void gemv_multi_lcr(sycl::queue& q, const MultiItem* it_, int nitems, int N, int K, const uint8_t* e8p) {
    const size_t groups_per_item = static_cast<size_t>(N) / R;
    const size_t ngroups = static_cast<size_t>(nitems) * groups_per_item;
    const size_t gsz = (ngroups * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t g = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (g >= ngroups) return;
            const int idx = static_cast<int>(g / groups_per_item);
            const int n0 = static_cast<int>(g % groups_per_item) * R;
            const MultiItem& m = it_[idx];
            float acc[R] = {};
            switch (m.code) {
                case C_E8P4: if constexpr (R == 4) dot_rows4<C_E8P>(m, K, n0, l, e8p, acc); break;
                case C_S3K4: if constexpr (R == 4) dot_rows4<C_S3K>(m, K, n0, l, e8p, acc); break;
                case C_E8P: dot_lc_rows<C_E8P, R>(m.W, N, K, n0, m.x, l, e8p, acc); break;
                case C_S3K: dot_lc_rows<C_S3K, R>(m.W, N, K, n0, m.x, l, e8p, acc); break;
                case C_MXFP4: dot_lc_rows<C_MXFP4, R>(m.W, N, K, n0, m.x, l, e8p, acc); break;
                default:
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        switch (m.code) {
                            case C_S2K: acc[r] = dot_row1<C_S2K>(m.W, N, K, n0 + r, m.x, l, e8p, 0, 1); break;
                            case C_S4K: acc[r] = dot_row1<C_S4K>(m.W, N, K, n0 + r, m.x, l, e8p, 0, 1); break;
                            case C_S5K: acc[r] = dot_row1<C_S5K>(m.W, N, K, n0 + r, m.x, l, e8p, 0, 1); break;
                            case C_S6K: acc[r] = dot_row1<C_S6K>(m.W, N, K, n0 + r, m.x, l, e8p, 0, 1); break;
                            default: acc[r] = dot_row1<C_S8K>(m.W, N, K, n0 + r, m.x, l, e8p, 0, 1); break;
                        }
                    }
                    break;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (l == 0) m.y[n0 + r] = s;
            }
        });
    });
}

inline bool lc_ok(int code, int K) { return (code == C_E8P || code == C_S3K) ? (K % 256 == 0) : (code == C_MXFP4 ? (K % 256 == 0) : false); }

// one sub-group per row; the codes E8P / S3K / MXFP4 take the lane-contiguous path, the rest dot_row1
inline void gemv_multi_lc(sycl::queue& q, const MultiItem* it_, int nitems, int N, int K, const uint8_t* e8p) {
    const size_t rows = static_cast<size_t>(nitems) * N;
    const size_t gsz = (rows * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t row = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (row >= rows) return;
            const int idx = static_cast<int>(row / N), n = static_cast<int>(row % N);
            const MultiItem& m = it_[idx];
            float acc = 0.f;
            switch (m.code) {
                case C_E8P: acc = dot_lc<C_E8P>(m.W, N, K, n, m.x, l, e8p); break;
                case C_S3K: acc = dot_lc<C_S3K>(m.W, N, K, n, m.x, l, e8p); break;
                case C_MXFP4: acc = dot_lc<C_MXFP4>(m.W, N, K, n, m.x, l, e8p); break;
                case C_S2K: acc = dot_row1<C_S2K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S4K: acc = dot_row1<C_S4K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S5K: acc = dot_row1<C_S5K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S6K: acc = dot_row1<C_S6K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                default: acc = dot_row1<C_S8K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (l == 0) m.y[n] = acc;
        });
    });
}

// short rows (K <= 1024: at most 4 superblocks): one sub-group per row, four rows per work-group
inline void gemv_multi_short(sycl::queue& q, const MultiItem* it_, int nitems, int N, int K, const uint8_t* e8p) {
    const size_t rows = static_cast<size_t>(nitems) * N;
    const size_t gsz = (rows * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t row = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (row >= rows) return;
            const int idx = static_cast<int>(row / N), n = static_cast<int>(row % N);
            const MultiItem& m = it_[idx];
            float acc = 0.f;
            switch (m.code) {
                case C_S2K: acc = dot_row1<C_S2K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S3K: acc = dot_row1<C_S3K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S4K: acc = dot_row1<C_S4K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S5K: acc = dot_row1<C_S5K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S6K: acc = dot_row1<C_S6K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_E8P: acc = dot_row1<C_E8P>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S8K: acc = dot_row1<C_S8K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                default: acc = dot_row1<C_MXFP4>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (l == 0) m.y[n] = acc;
        });
    });
}

inline bool g_multi_lc = true;  // lane-contiguous expert GEMV (set false by the engine when the expert slabs are not 8-byte aligned, or by NCSY_OLD_MULTI)
inline void gemv_multi(sycl::queue& q, const MultiItem* it_, int nitems, int N, int K, const uint8_t* e8p) {
    if (g_multi_lc && K % 256 == 0) {
        static const int rw1 = std::getenv("NCSY_LCR1") ? std::atoi(std::getenv("NCSY_LCR1")) : 4, rw2 = std::getenv("NCSY_LCR2") ? std::atoi(std::getenv("NCSY_LCR2")) : 4;
        const int R = N >= 2048 ? rw1 : rw2;
        if (R >= 4 && N % 4 == 0) gemv_multi_lcr<4>(q, it_, nitems, N, K, e8p);
        else if (R == 2 && N % 2 == 0) gemv_multi_lcr<2>(q, it_, nitems, N, K, e8p);
        else if (R == 0) gemv_multi_lc(q, it_, nitems, N, K, e8p);
        else gemv_multi_lcr<1>(q, it_, nitems, N, K, e8p);
        return;
    }
    if (K <= 1024) { gemv_multi_short(q, it_, nitems, N, K, e8p); return; }
    const size_t rows = static_cast<size_t>(nitems) * N;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>(rows * 16 * kSplit, 16 * kSplit), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t row = it.get_group(0);
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int part = static_cast<int>(it.get_local_id(0)) >> 4;
            const int idx = static_cast<int>(row / N), n = static_cast<int>(row % N);
            const MultiItem& m = it_[idx];
            float acc = 0.f;
            switch (m.code) {
                case C_S2K: acc = dot_row1<C_S2K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_S3K: acc = dot_row1<C_S3K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_S4K: acc = dot_row1<C_S4K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_S5K: acc = dot_row1<C_S5K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_S6K: acc = dot_row1<C_S6K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_E8P: acc = dot_row1<C_E8P>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_S8K: acc = dot_row1<C_S8K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                default: acc = dot_row1<C_MXFP4>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (l == 0) red[part] = acc;
            sycl::group_barrier(it.get_group());
            if (it.get_local_id(0) == 0) m.y[n] = red[0] + red[1] + red[2] + red[3];
        });
    });
}

// ---------------------------------------------------------------------------------------------
// Deduplicated multi-row expert GEMV for verify windows (T=2..8): up to 4 tokens sharing one expert slab
// read the expert weights ONCE from VRAM / PCIe while remaining 100% bit-exact to single-row dot_lc!
// ---------------------------------------------------------------------------------------------
struct BatchMultiItem {
    const uint8_t* W;
    const float* x[4];
    float* y[4];
    int32_t code;
    int32_t cnt;  // 1..4
};

// Fast zero-spill multi-row expert verify helper: hoists xp[0..CNT-1] once, unpacks each row's weights ONCE across
// all CNT tokens with only one xv[16] live at a time (0 register spills, 100% bit-exact to M=1!).
template <int CODE, int CNT>
inline void dot_lc_batch_row_c(const uint8_t* W, int N, int K, int n, const float* const* xp_in, int l, const uint8_t* e8p, float* acc) {
    const int nsb = K >> 8;
    const float* xp[CNT];
#pragma unroll
    for (int c = 0; c < CNT; ++c) { xp[c] = xp_in[c]; acc[c] = 0.f; }
    if constexpr (CODE == C_MXFP4) {
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
        for (int i = 0; i < nsb; ++i) {
            const int k = (i << 8) + 16 * l;
            const uint64_t wv = *reinterpret_cast<const uint64_t*>(wr + (k >> 1));
            const float sc = ue8m0(sr[k >> 5]) * 16384.0f;
            float w[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t nb = static_cast<uint32_t>(wv >> (4 * j)) & 15u;
                const uint16_t hb = static_cast<uint16_t>(((nb & 7u) << 9) | ((nb & 8u) << 12));
                w[j] = static_cast<float>(sycl::bit_cast<sycl::half>(hb));
            }
#pragma unroll
            for (int c = 0; c < CNT; ++c) {
                float xv[16];
                ld_x16(xp[c] + k, xv);
                float s = 0.f;
#pragma unroll
                for (int j = 0; j < 16; ++j) s += w[j] * xv[j];
                acc[c] += s * sc;
            }
        }
    } else if constexpr (CODE == C_E8P) {
        const uint8_t* rp = W + static_cast<size_t>(n) * nsb * 70;
        for (int i = 0; i < nsb; ++i) {
            const int k = (i << 8) + 16 * l;
            const uint8_t* bp = rp + static_cast<size_t>(i) * 70;
            const float eff = ld_f16(bp) * (div255(bp[2 + (l >> 2)]));
            const uint32_t b0 = *reinterpret_cast<const uint16_t*>(bp + 6 + 4 * l), b1 = *reinterpret_cast<const uint16_t*>(bp + 6 + 4 * l + 2);
            const uint64_t m0 = *reinterpret_cast<const uint64_t*>(e8p + (b0 & 255u) * 8), m1 = *reinterpret_cast<const uint64_t*>(e8p + (b1 & 255u) * 8);
            const uint32_t s0 = b0 >> 8, s1 = b1 >> 8;
            float w[16];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                w[j] = xsign(static_cast<float>(static_cast<uint32_t>(m0 >> (8 * j)) & 255u), (s0 >> j) & 1u);
                w[8 + j] = xsign(static_cast<float>(static_cast<uint32_t>(m1 >> (8 * j)) & 255u), (s1 >> j) & 1u);
            }
#pragma unroll
            for (int c = 0; c < CNT; ++c) {
                float xv[16];
                ld_x16(xp[c] + k, xv);
                float s = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s += w[j] * xv[j];
                    s += w[8 + j] * xv[8 + j];
                }
                acc[c] += s * eff;
            }
        }
    } else if constexpr (CODE == C_S3K) {
        const uint8_t* rp = W + static_cast<size_t>(n) * nsb * 102;
        for (int i = 0; i < nsb; ++i) {
            const int k = (i << 8) + 16 * l;
            const uint8_t* bp = rp + static_cast<size_t>(i) * 102;
            const float eff = ld_f16(bp) * (div255(bp[2 + (l >> 2)]));
            const uint8_t* pl = bp + 6;
            const uint32_t L = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pl + 4 * l)) | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pl + 4 * l + 2)) << 16);
            const uint32_t H = *reinterpret_cast<const uint16_t*>(pl + 64 + 2 * l);
            float w[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t q = ((L >> (2 * j)) & 3u) | (((H >> j) & 1u) << 2);
                w[j] = static_cast<float>(q);
            }
#pragma unroll
            for (int c = 0; c < CNT; ++c) {
                float xv[16];
                ld_x16(xp[c] + k, xv);
                float s = 0.f, sx = 0.f;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s += w[j] * xv[j];
                    sx += xv[j];
                }
                acc[c] += (s - 3.5f * sx) * eff;
            }
        }
    }
}

template <int CNT, int R>
inline void gemv_multi_batch_emit(sycl::sub_group sg, const BatchMultiItem& m, int N, int K, int n0, int l, const uint8_t* e8p) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float acc[CNT];
        if (m.code == C_MXFP4) dot_lc_batch_row_c<C_MXFP4, CNT>(m.W, N, K, n0 + r, m.x, l, e8p, acc);
        else if (m.code == C_E8P) dot_lc_batch_row_c<C_E8P, CNT>(m.W, N, K, n0 + r, m.x, l, e8p, acc);
        else if (m.code == C_S3K) dot_lc_batch_row_c<C_S3K, CNT>(m.W, N, K, n0 + r, m.x, l, e8p, acc);
        else {
            for (int c = 0; c < CNT; ++c) {
                switch (m.code) {
                    case C_S2K: acc[c] = dot_row1<C_S2K>(m.W, N, K, n0 + r, m.x[c], l, e8p, 0, 1); break;
                    case C_S4K: acc[c] = dot_row1<C_S4K>(m.W, N, K, n0 + r, m.x[c], l, e8p, 0, 1); break;
                    case C_S5K: acc[c] = dot_row1<C_S5K>(m.W, N, K, n0 + r, m.x[c], l, e8p, 0, 1); break;
                    case C_S6K: acc[c] = dot_row1<C_S6K>(m.W, N, K, n0 + r, m.x[c], l, e8p, 0, 1); break;
                    default: acc[c] = dot_row1<C_S8K>(m.W, N, K, n0 + r, m.x[c], l, e8p, 0, 1); break;
                }
            }
        }
#pragma unroll
        for (int c = 0; c < CNT; ++c) {
            const float s = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
            if (l == 0) m.y[c][n0 + r] = s;
        }
    }
}

template <int R>
inline void gemv_multi_batch_launch(sycl::queue& q, const BatchMultiItem* it_, int max_items, const int32_t* d_nitems, int N, int K, const uint8_t* e8p) {
    const size_t groups_per_item = static_cast<size_t>(N) / R;
    const size_t ngroups = static_cast<size_t>(max_items) * groups_per_item;
    const size_t gsz = (ngroups * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t g = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (g >= ngroups) return;
            const int idx = static_cast<int>(g / groups_per_item);
            if (d_nitems && idx >= d_nitems[0]) return;
            const int n0 = static_cast<int>(g % groups_per_item) * R;
            const BatchMultiItem m = it_[idx];
            if (m.code == C_E8P4 || m.code == C_S3K4) {
                static_assert(R == 4);
                for (int c = 0; c < m.cnt; ++c) {
                    const MultiItem row{m.W, m.x[c], m.y[c], m.code, 0};
                    float acc[4] = {};
                    if (m.code == C_E8P4) dot_rows4<C_E8P>(row, K, n0, l, e8p, acc);
                    else dot_rows4<C_S3K>(row, K, n0, l, e8p, acc);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                        if (!l) m.y[c][n0 + r] = sum;
                    }
                }
                return;
            }
            if (m.cnt <= 1) {
                float acc[R];
                switch (m.code) {
                    case C_E8P: dot_lc_rows<C_E8P, R>(m.W, N, K, n0, m.x[0], l, e8p, acc); break;
                    case C_S3K: dot_lc_rows<C_S3K, R>(m.W, N, K, n0, m.x[0], l, e8p, acc); break;
                    case C_MXFP4: dot_lc_rows<C_MXFP4, R>(m.W, N, K, n0, m.x[0], l, e8p, acc); break;
                    default:
                        for (int r = 0; r < R; ++r) {
                            switch (m.code) {
                                case C_S2K: acc[r] = dot_row1<C_S2K>(m.W, N, K, n0 + r, m.x[0], l, e8p, 0, 1); break;
                                case C_S4K: acc[r] = dot_row1<C_S4K>(m.W, N, K, n0 + r, m.x[0], l, e8p, 0, 1); break;
                                case C_S5K: acc[r] = dot_row1<C_S5K>(m.W, N, K, n0 + r, m.x[0], l, e8p, 0, 1); break;
                                case C_S6K: acc[r] = dot_row1<C_S6K>(m.W, N, K, n0 + r, m.x[0], l, e8p, 0, 1); break;
                                default: acc[r] = dot_row1<C_S8K>(m.W, N, K, n0 + r, m.x[0], l, e8p, 0, 1); break;
                            }
                        }
                        break;
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float s = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                    if (l == 0) m.y[0][n0 + r] = s;
                }
            } else if (m.cnt == 2) {
                gemv_multi_batch_emit<2, R>(sg, m, N, K, n0, l, e8p);
            } else if (m.cnt == 3) {
                gemv_multi_batch_emit<3, R>(sg, m, N, K, n0, l, e8p);
            } else {
                gemv_multi_batch_emit<4, R>(sg, m, N, K, n0, l, e8p);
            }
        });
    });
}

inline void gemv_multi_batch(sycl::queue& q, const BatchMultiItem* it_, int max_items, const int32_t* d_nitems, int N, int K, const uint8_t* e8p) {
    if (max_items <= 0) return;
    gemv_multi_batch_launch<4>(q, it_, max_items, d_nitems, N, K, e8p);
}

// per-expert device table of the no-sync decode path: where the slab is (VRAM or pinned host RAM) and what is in it
struct ExpDev {
    uint8_t* ptr;
    uint32_t w2_off;
    uint8_t w1_code, w2_code;
    uint8_t rot1, rot2;  // the activations of w1 / w2 are FWHT-rotated (flag set, and the codec is not MXFP4)
    uint8_t vram, pad;
    uint32_t pad2;
};

// decode, one token: from the 10 routed ids build the 20 gemv items (w1 and w2 of every expert), the per-expert rotation flags and the hit counters
inline void moe_prep_items(sycl::queue& q, const int32_t* idx, const ExpDev* ed, MultiItem* items, float* xin10, float* h10, float* eo, uint8_t* f1, uint8_t* f2, unsigned long long* cnt) {
    q.parallel_for(sycl::range<1>(10), [=](sycl::id<1> id) {
        const int j = static_cast<int>(id[0]);
        const ExpDev d = ed[idx[j]];
        items[j] = MultiItem{d.ptr, xin10 + j * 768, h10 + j * 4096, d.w1_code, 0};
        items[10 + j] = MultiItem{d.ptr + d.w2_off, h10 + j * 4096, eo + j * 768, d.w2_code, 0};
        f1[j] = d.rot1;
        f2[j] = d.rot2;
        sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> a0(cnt[0]), a1(cnt[1]);
        a1.fetch_add(1ull);
        if (d.vram) a0.fetch_add(1ull);
    });
}

// y[j][d] = x[d] for j < n (copy z to the per-expert input rows)
inline void replicate_row(sycl::queue& q, const float* x, float* y, int n, int K) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n) * K), [=](sycl::id<1> id) { y[id[0]] = x[id[0] % K]; });
}

// ---------------------------------------------------------------------------------------------
// FWHT-128 of every 128-block of X [M,K] (in place, normalized by 1/sqrt(128)); one sub-group per block
// ---------------------------------------------------------------------------------------------
inline void fwht128(sycl::queue& q, float* X, size_t nblocks, uint32_t row_mask = 0xFFFFFFFFu, int blocks_per_row = 1) {
    const size_t gsz = (nblocks * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t b = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (b >= nblocks) return;
            if (row_mask != 0xFFFFFFFFu && !((row_mask >> static_cast<unsigned>((b / blocks_per_row) & 31)) & 1u)) return;
            float v[8];
            float* p = X + b * 128 + l * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = p[e];
            // strides 1,2,4: inside the lane
#pragma unroll
            for (int s = 1; s < 8; s <<= 1) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if ((e & s) == 0) {
                        const float a = v[e], c = v[e + s];
                        v[e] = a + c;
                        v[e + s] = a - c;
                    }
                }
            }
            // strides 8,16,32,64: across lanes (lane xor 1,2,4,8)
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
            for (int e = 0; e < 8; ++e) p[e] = v[e] * inv;
        });
    });
}

// ---------------------------------------------------------------------------------------------
// WideResidual: x = rmsnorm(sum_s alpha[s] * st[t][s]) * nw   (one work-group of 256 per token)
// ---------------------------------------------------------------------------------------------
inline void wide_read_rms(sycl::queue& q, const float* st, float a0, float a1, float a2, const float* nw, float* out, int T, int D, float eps) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const float* s0 = st + static_cast<size_t>(t) * 3 * D;
            float ss = 0.f;
            for (int d = tid; d < D; d += 256) {
                const float m = a0 * s0[d] + a1 * s0[D + d] + a2 * s0[2 * D + d];
                ss += m * m;
            }
            auto sg = it.get_sub_group();
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[tid >> 4] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[i];
            const float inv = sycl::rsqrt(tot / static_cast<float>(D) + eps);
            for (int d = tid; d < D; d += 256) {
                const float m = a0 * s0[d] + a1 * s0[D + d] + a2 * s0[2 * D + d];
                out[static_cast<size_t>(t) * D + d] = m * inv * (nw ? nw[d] : 1.0f);
            }
        });
    });
}

// plain RMSNorm of rows (one group per row): out = x * rsqrt(mean(x^2)+eps) * w
inline void rms_rows(sycl::queue& q, const float* x, const float* w, float* out, int T, int D, float eps) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const float* xr = x + static_cast<size_t>(t) * D;
            float ss = 0.f;
            for (int d = tid; d < D; d += 256) ss += xr[d] * xr[d];
            auto sg = it.get_sub_group();
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[tid >> 4] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[i];
            const float inv = sycl::rsqrt(tot / static_cast<float>(D) + eps);
            for (int d = tid; d < D; d += 256) out[static_cast<size_t>(t) * D + d] = xr[d] * inv * (w ? w[d] : 1.0f);
        });
    });
}

// LayerNorm of rows (one group per row, D <= 4096): out = (x-mu)/sqrt(var+eps)*w + b
inline void layernorm_rows(sycl::queue& q, const float* x, const float* w, const float* b, float* out, int T, int D, float eps) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const float* xr = x + static_cast<size_t>(t) * D;
            auto sg = it.get_sub_group();
            float s = 0.f;
            for (int d = tid; d < D; d += 256) s += xr[d];
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[tid >> 4] = s;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[i];
            const float mu = tot / static_cast<float>(D);
            float v = 0.f;
            for (int d = tid; d < D; d += 256) { const float c = xr[d] - mu; v += c * c; }
            v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[16 + (tid >> 4)] = v;
            sycl::group_barrier(it.get_group());
            float tv = 0.f;
            for (int i = 0; i < 16; ++i) tv += red[16 + i];
            const float inv = sycl::rsqrt(tv / static_cast<float>(D) + eps);
            for (int d = tid; d < D; d += 256) out[static_cast<size_t>(t) * D + d] = (xr[d] - mu) * inv * w[d] + b[d];
        });
    });
}

// st_out[t][s][d] = g[s]*st_pre[t][s][d] + w[s]*upd[t][d]
inline void wide_write(sycl::queue& q, const float* pre, const float* upd, float* out, float w0, float w1, float w2, float g0, float g1, float g2, int T, int D) {
    const size_t n = static_cast<size_t>(T) * D;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const size_t t = i / D, d = i % D;
        const float u = upd[i];
        const size_t b = t * 3 * D + d;
        out[b] = g0 * pre[b] + w0 * u;
        out[b + D] = g1 * pre[b + D] + w1 * u;
        out[b + 2 * D] = g2 * pre[b + 2 * D] + w2 * u;
    });
}

inline void relu2(sycl::queue& q, float* x, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const float v = x[id[0]];
        const float c = 16.0f * sycl::tanh(v * (1.0f / 16.0f));
        const float r = c > 0.f ? c : 0.f;
        x[id[0]] = r * r;
    });
}

inline void scale_inplace(sycl::queue& q, float* a, size_t n, float s) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) { a[id[0]] *= s; });
}

inline void add_out(sycl::queue& q, float* o, const float* a, const float* b, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) { o[id[0]] = a[id[0]] + b[id[0]]; });
}

inline void add_inplace(sycl::queue& q, float* a, const float* b, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) { a[id[0]] += b[id[0]]; });
}

// st[t][s][d] = embedding row (decoded from codec, FWHT applied by the caller) copied into the 3 streams
inline void spread3(sycl::queue& q, const float* emb, float* st, int T, int D) {
    const size_t n = static_cast<size_t>(T) * D;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const size_t t = id[0] / D, d = id[0] % D;
        const float v = emb[id[0]];
        const size_t b = t * 3 * D + d;
        st[b] = v; st[b + D] = v; st[b + 2 * D] = v;
    });
}

// embedding rows: out[t][k] = decode(W[ids[t]][k]) (superblock codecs and BF16); the caller applies fwht128 afterwards
template <int CODE>
inline void embed_code(sycl::queue& q, const uint8_t* W, const int32_t* ids, float* out, int T, int K, const uint8_t* e8p) {
    const size_t n = static_cast<size_t>(T) * K;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int t = static_cast<int>(id[0] / K), k = static_cast<int>(id[0] % K);
        const size_t row = ids ? static_cast<size_t>(ids[t]) : static_cast<size_t>(t);
        if constexpr (CODE >= 2 && CODE <= 8) {
            constexpr int BS = (CODE == 2) ? 70 : (CODE == 3) ? 102 : (CODE == 4) ? 134 : (CODE == 5) ? 166 : (CODE == 6) ? 198 : (CODE == 7) ? 70 : 262;
            const int nsb = K >> 8;
            const uint8_t* bp = W + (row * nsb + (k >> 8)) * BS;
            const int tt = k & 255;
            const float eff = rd_half(bp) * (div255(bp[2 + (tt >> 6)]));
            out[id[0]] = sb_weight<CODE>(bp + 6, tt, eff, e8p);
        } else {
            out[id[0]] = bf16f(reinterpret_cast<const uint16_t*>(W)[row * K + k]);
        }
    });
}
inline void embed_rows(sycl::queue& q, int code, const uint8_t* W, const int32_t* ids, float* out, int T, int K, const uint8_t* e8p) {
    switch (code) {
        case C_S8K: embed_code<C_S8K>(q, W, ids, out, T, K, e8p); break;
        case C_S6K: embed_code<C_S6K>(q, W, ids, out, T, K, e8p); break;
        case C_S5K: embed_code<C_S5K>(q, W, ids, out, T, K, e8p); break;
        case C_S4K: embed_code<C_S4K>(q, W, ids, out, T, K, e8p); break;
        case C_S3K: embed_code<C_S3K>(q, W, ids, out, T, K, e8p); break;
        case C_E8P: embed_code<C_E8P>(q, W, ids, out, T, K, e8p); break;
        default: embed_code<C_BF16>(q, W, ids, out, T, K, e8p); break;
    }
}

// ---------------------------------------------------------------------------------------------
// Gated DeltaProduct (P=3) mixer pieces
// ---------------------------------------------------------------------------------------------
// proj [T, 18528]; conv state prev [3][16896]; co[T][16896] = silu(sum_j full[t+j][c] * wc[c][j]); then prev <- last 3 rows
inline void gdp_conv(sycl::queue& q, const float* proj, int proj_stride, float* prev, const uint16_t* wc_bf16, float* co, int T, int C) {
    if (T == 1) {  // decode: the conv output and the state shift in one launch (channel c only touches column c of the state)
        q.parallel_for(sycl::range<1>(static_cast<size_t>(C)), [=](sycl::id<1> id) {
            const int c = static_cast<int>(id[0]);
            const float p0 = prev[c], p1 = prev[static_cast<size_t>(C) + c], p2 = prev[2 * static_cast<size_t>(C) + c], x = proj[c];
            const float acc = p0 * bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 0]) + p1 * bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 1]) + p2 * bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 2]) +
                              x * bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 3]);
            co[c] = acc / (1.0f + sycl::exp(-acc));
            prev[c] = p1;
            prev[static_cast<size_t>(C) + c] = p2;
            prev[2 * static_cast<size_t>(C) + c] = x;
        });
        return;
    }
    const size_t n = static_cast<size_t>(T) * C;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int t = static_cast<int>(id[0] / C), c = static_cast<int>(id[0] % C);
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = t + j;  // row of full = concat(prev(3), proj(T))
            const float v = (r < 3) ? prev[static_cast<size_t>(r) * C + c] : proj[static_cast<size_t>(r - 3) * proj_stride + c];
            acc += v * bf16f(wc_bf16[static_cast<size_t>(c) * 4 + j]);
        }
        co[id[0]] = acc / (1.0f + sycl::exp(-acc));
    });
    q.parallel_for(sycl::range<1>(static_cast<size_t>(C)), [=](sycl::id<1> id) {
        const int c = static_cast<int>(id[0]);
        float nv[3];
        for (int r = 0; r < 3; ++r) {
            const int fr = T + r;
            nv[r] = (fr < 3) ? prev[static_cast<size_t>(fr) * C + c] : proj[static_cast<size_t>(fr - 3) * proj_stride + c];
        }
        for (int r = 0; r < 3; ++r) prev[static_cast<size_t>(r) * C + c] = nv[r];
    });
}

// per (t, vector of 128): normalize q (24x128, scale 128^-0.5) and k (24x3x128); beta, decay per (t,h)
inline void gdp_conv_norm(sycl::queue& q, const float* x, float* prev, const uint16_t* wc,
                          float* values, float* qk, int T) {
    // Each subgroup owns 128 channels for a time tile. The first tile
    // alone consumes and replaces the incoming three-row history.
    constexpr int Steps = 4;
    constexpr int Width = 16896, Stride = 18528;
    q.parallel_for(sycl::nd_range<2>({static_cast<size_t>((T + Steps - 1) / Steps), 132 * 16}, {1, 64}),
                   [=](sycl::nd_item<2> it) NCSY_SG16 {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), r = it.get_global_id(1) / 16;
        const int first = it.get_global_id(0) * Steps;
        float w[4][8], p[3][8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = r * 128 + lane + i * 16;
            const auto tap = *reinterpret_cast<const sycl::ushort4*>(wc + 4 * c);
#pragma unroll
            for (int j = 0; j < 4; ++j) w[j][i] = bf16f(tap[j]);
#pragma unroll
            for (int j = 0; j < 3; ++j) p[j][i] = first ? x[(first + j - 3) * Stride + c] : prev[j * Width + c];
        }
#pragma unroll 1
        for (int t = first; t < sycl::min(first + Steps, T); ++t) {
            float a[8], ss = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int c = r * 128 + lane + i * 16;
                const float f = x[t * Stride + c];
                float y = 0.f;
#pragma unroll
                for (int j = 0; j < 3; ++j) y += p[j][i] * w[j][i];
                y += f * w[3][i];
                a[i] = y / (1.f + sycl::exp(-y));
                ss += a[i] * a[i];
                p[0][i] = p[1][i]; p[1][i] = p[2][i]; p[2][i] = f;
            }
            // Emit keys and the query together for each head and step.
            // Pack each output pair with its three value vectors in update order.
            if (r < 96) {
                ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                float scale = sycl::rsqrt(ss + 1.e-6f);
                if (r < 24) scale *= 0.08838834764831845f;
                const int head = r < 24 ? r : (r - 24) / 3;
                const int pos = r < 24 ? 3 : (r - 24) % 3;
                float* dest = qk + ((head * T + t) * 4 + pos) * 128;
#pragma unroll
                for (int i = 0; i < 8; ++i) dest[lane + i * 16] = a[i] * scale;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int v = (r - 96) * 2 + i / 4;
                    const int u = lane + (i % 4) * 16;
                    values[(v / 3 * T + t) * 192 + (u / 2 * 3 + v % 3) * 2 + u % 2] = a[i];
                }
            }
        }
        if (!first) {
#pragma unroll
            for (int j = 0; j < 3; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int c = r * 128 + lane + i * 16;
                    prev[j * Width + c] = x[(T - 3 + j) * Stride + c];
                }
        }
    });
}

inline void gdp_prompt_gates(sycl::queue& q, const float* proj, int proj_stride, const float* Alog,
                      const float* dtb, float* gates, int T) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(T) * 24), [=](sycl::id<1> id) {
        const int t = static_cast<int>(id[0] / 24), h = static_cast<int>(id[0] % 24);
        const float* input = proj + static_cast<size_t>(t) * proj_stride;
        float* dest = gates + (h * T + t) * 4;
#pragma unroll
        for (int p = 0; p < 3; ++p)
            dest[p] = 1.0f / (1.0f + sycl::exp(-input[18456 + h * 3 + p]));
        const float a = input[18432 + h] + dtb[h];
        const float sp = a > 20.f ? a : sycl::log1p(sycl::exp(sycl::fmin(a, 20.f)));
        dest[3] = sycl::exp(-sycl::exp(Alog[h]) * sp);
    });
}

// per (t, vector of 128): normalize q (24x128, scale 128^-0.5) and k (24x3x128); beta, decay per (t,h)
inline void gdp_prep(sycl::queue& q, const float* co, const float* proj, int proj_stride, const float* Alog, const float* dtb, float* qn, float* kn, float* beta, float* decay, int T) {
    // 24 q vectors + 72 k vectors per token, one sub-group each
    const size_t nvec = static_cast<size_t>(T) * 96;
    if (T == 1) {  // decode: the beta / decay values ride on 6 extra sub-groups of the same launch
        const size_t gsz1 = ((nvec + 6) * 16 + 63) / 64 * 64;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gsz1, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
                auto sg = it.get_sub_group();
                const size_t v = it.get_global_id(0) >> 4;
                const int l = static_cast<int>(sg.get_local_linear_id());
                if (v >= nvec) {
                    const int i = static_cast<int>(v - nvec) * 16 + l;  // 0..95: 72 betas then 24 decays
                    if (v >= nvec + 6) return;
                    if (i < 72) {
                        beta[i] = 1.0f / (1.0f + sycl::exp(-proj[18456 + i]));
                    } else {
                        const int r = i - 72;
                        const float a = proj[18432 + r] + dtb[r];
                        const float sp = a > 20.f ? a : sycl::log1p(sycl::exp(sycl::fmin(a, 20.f)));
                        decay[r] = sycl::exp(-sycl::exp(Alog[r]) * sp);
                    }
                    return;
                }
                const int r = static_cast<int>(v);
                const float* src = (r < 24) ? co + r * 128 : co + 3072 + (r - 24) * 128;
                float x[8];
                float ss = 0.f;
                for (int e = 0; e < 8; ++e) { x[e] = src[l + 16 * e]; ss += x[e] * x[e]; }
                ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                float sc = sycl::rsqrt(ss + 1e-6f);
                float* dst;
                if (r < 24) { sc *= 0.08838834764831845f; dst = qn + r * 128; }
                else dst = kn + (r - 24) * 128;
                for (int e = 0; e < 8; ++e) dst[l + 16 * e] = x[e] * sc;
            });
        });
        return;
    }
    const size_t gsz = (nvec * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t v = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (v >= nvec) return;
            const int t = static_cast<int>(v / 96), r = static_cast<int>(v % 96);
            const float* src = (r < 24) ? co + static_cast<size_t>(t) * 16896 + r * 128 : co + static_cast<size_t>(t) * 16896 + 3072 + (r - 24) * 128;
            float x[8];
            float ss = 0.f;
            for (int e = 0; e < 8; ++e) { x[e] = src[l + 16 * e]; ss += x[e] * x[e]; }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            float sc = sycl::rsqrt(ss + 1e-6f);
            float* dst;
            if (r < 24) { sc *= 0.08838834764831845f; dst = qn + (static_cast<size_t>(t) * 24 + r) * 128; }
            else dst = kn + (static_cast<size_t>(t) * 72 + (r - 24)) * 128;
            for (int e = 0; e < 8; ++e) dst[l + 16 * e] = x[e] * sc;
        });
    });
    q.parallel_for(sycl::range<1>(static_cast<size_t>(T) * 72), [=](sycl::id<1> id) {
        const int t = static_cast<int>(id[0] / 72), r = static_cast<int>(id[0] % 72);
        const float b = proj[static_cast<size_t>(t) * proj_stride + 18456 + r];
        beta[id[0]] = 1.0f / (1.0f + sycl::exp(-b));
        if (r < 24) {
            const float a = proj[static_cast<size_t>(t) * proj_stride + 18432 + r] + dtb[r];
            const float sp = a > 20.f ? a : sycl::log1p(sycl::exp(sycl::fmin(a, 20.f)));
            decay[static_cast<size_t>(t) * 24 + r] = sycl::exp(-sycl::exp(Alog[r]) * sp);
        }
    });
}

// the row-decoupled recurrence: one sub-group per (head, v-row) for T < 16; for T >= 16, one work-group per head
// (32 sub-groups = 512 threads, 2 v-rows/sub-group) cooperatively buffers BT=8 tokens of kn/qn/v in SLM (64x less global reads).
// v values: co[t][12288 + (h*3+p)*64 + v]; output out[t][h][v]
inline void striped_load8(sycl::sub_group sg, const float* x, float* v) {
#if __has_include(<sycl/ext/oneapi/experimental/group_load_store.hpp>)
    namespace ex = sycl::ext::oneapi::experimental;
    auto p = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(x);
    ex::group_load(sg, p.get_decorated(), sycl::span<float, 8>(v, 8),
                   ex::properties{ex::data_placement_striped, ex::full_group, ex::alignment<16>});
#else
    const int lane = sg.get_local_linear_id();
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = x[lane + 16 * e];
#endif
}

// Interleave both independent columns at every butterfly step,
// retaining the BMG subgroup's descending FP32 reduction order.
inline void gdp_reduce_pair(sycl::sub_group sg, float (&x)[2]) {
#pragma unroll
    for (unsigned mask = 8; mask; mask >>= 1)
#pragma unroll
        for (int i = 0; i < 2; ++i) x[i] += sycl::permute_group_by_xor(sg, x[i], mask);
}

// Each subgroup holds two value rows in registers through the whole
// prompt. The layout follows the scan, preserving decode's lane order.
inline void gdp_prompt(sycl::queue& q, float* S, const float* packed, const float* values,
                       const float* gates, float* out, int T) {
    constexpr int R = 2;
    q.parallel_for(sycl::nd_range<1>(24 * 64 * 16 / R, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
        const auto sg = it.get_sub_group();
        const int row = static_cast<int>(it.get_global_id(0) / 16) * R;
        const int l = sg.get_local_linear_id(), head = row / 64, v = row % 64;
        float state[R][8];
#pragma unroll
        for (int b = 0; b < R; ++b)
#pragma unroll
            for (int e = 0; e < 8; ++e) state[b][e] = S[(row + b) * 128 + l + 16 * e];
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const int h = t * 24 + head;
            const float* control = gates + (head * T + t) * 4;
            const float dc = control[3];
            float qk[4][8];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float* src = packed + ((head * T + t) * 4 + p) * 128;
                striped_load8(sg, src, qk[p]);
            }
            float bt[3], vp[3][R];
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                bt[p] = control[p];
#pragma unroll
                for (int b = 0; b < R; ++b) vp[p][b] = values[(head * T + t) * 192 + (v / R * 3 + p) * R + b];
            }
#pragma unroll
            for (int b = 0; b < R; ++b)
#pragma unroll
                for (int e = 0; e < 8; ++e) state[b][e] *= dc;
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                float pred[R] = {};
#pragma unroll
                for (int e = 0; e < 8; ++e)
#pragma unroll
                    for (int b = 0; b < R; ++b) pred[b] += state[b][e] * qk[p][e];
                gdp_reduce_pair(sg, pred);
#pragma unroll
                for (int b = 0; b < R; ++b) {
                    const float delta = (vp[p][b] - pred[b]) * bt[p];
#pragma unroll
                    for (int e = 0; e < 8; ++e) state[b][e] += qk[p][e] * delta;
                }
            }
            float y[R] = {};
#pragma unroll
            for (int e = 0; e < 8; ++e)
#pragma unroll
                for (int b = 0; b < R; ++b) y[b] += state[b][e] * qk[3][e];
            gdp_reduce_pair(sg, y);
            if (!l) *reinterpret_cast<sycl::float2*>(out + h * 64 + v) = sycl::float2(y[0], y[1]);
        }
#pragma unroll
        for (int b = 0; b < R; ++b)
#pragma unroll
            for (int e = 0; e < 8; ++e) S[(row + b) * 128 + l + 16 * e] = state[b][e];
    });
}

// the row-decoupled recurrence: one sub-group per (head, v-row); state row S[h][v][0..127] lives in registers across all T tokens.
// v values: co[t][12288 + (h*3+p)*64 + v]; output out[t][h][v]
inline void gdp_scan(sycl::queue& q, float* S, const float* qn, const float* kn, const float* co, const float* beta, const float* decay, float* out, int T) {
    if (T >= 16) {
        constexpr int BT = 8;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_k(sycl::range<1>(BT * 3 * 128), h);
            sycl::local_accessor<float, 1> sm_q(sycl::range<1>(BT * 128), h);
            sycl::local_accessor<float, 1> sm_v(sycl::range<1>(BT * 3 * 64), h);
            sycl::local_accessor<float, 1> sm_b(sycl::range<1>(BT * 3), h);
            sycl::local_accessor<float, 1> sm_d(sycl::range<1>(BT), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(24) * 512, 512), [=](sycl::nd_item<1> it) NCSY_SG16 {
                auto sg = it.get_sub_group();
                const int hh = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const int sgid = tid >> 4;  // 0..31
                const int l = static_cast<int>(sg.get_local_linear_id());
                const int v0 = sgid * 2, v1 = sgid * 2 + 1;
                float s0[8], s1[8];
                float* Sr0 = S + static_cast<size_t>(hh * 64 + v0) * 128;
                float* Sr1 = S + static_cast<size_t>(hh * 64 + v1) * 128;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s0[e] = Sr0[l + 16 * e];
                    s1[e] = Sr1[l + 16 * e];
                }
                for (int t0 = 0; t0 < T; t0 += BT) {
                    const int cnt = sycl::min(BT, T - t0);
                    for (int idx = tid; idx < cnt * 3 * 128; idx += 512) {
                        const int tt = idx / 384, rem = idx % 384;
                        sm_k[idx] = kn[(static_cast<size_t>(t0 + tt) * 72 + hh * 3) * 128 + rem];
                    }
                    for (int idx = tid; idx < cnt * 128; idx += 512) {
                        const int tt = idx >> 7, d = idx & 127;
                        sm_q[idx] = qn[(static_cast<size_t>(t0 + tt) * 24 + hh) * 128 + d];
                    }
                    for (int idx = tid; idx < cnt * 192; idx += 512) {
                        const int tt = idx / 192, rem = idx % 192;
                        sm_v[idx] = co[static_cast<size_t>(t0 + tt) * 16896 + 12288 + hh * 192 + rem];
                    }
                    if (tid < cnt * 3) {
                        const int tt = tid / 3, pp = tid % 3;
                        sm_b[tid] = beta[static_cast<size_t>(t0 + tt) * 72 + hh * 3 + pp];
                    }
                    if (tid < cnt) sm_d[tid] = decay[static_cast<size_t>(t0 + tid) * 24 + hh];
                    sycl::group_barrier(it.get_group());
                    for (int tt = 0; tt < cnt; ++tt) {
                        const float dc = sm_d[tt];
#pragma unroll
                        for (int e = 0; e < 8; ++e) { s0[e] *= dc; s1[e] *= dc; }
                        const int kb = tt * 384;
#pragma unroll
                        for (int p = 0; p < 3; ++p) {
                            float kv[8];
#pragma unroll
                            for (int e = 0; e < 8; ++e) kv[e] = sm_k[kb + p * 128 + l + 16 * e];
                            float p0 = 0.f, p1 = 0.f;
#pragma unroll
                            for (int e = 0; e < 8; ++e) { p0 += s0[e] * kv[e]; p1 += s1[e] * kv[e]; }
                            p0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
                            p1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
                            const float bt = sm_b[tt * 3 + p];
                            const float d0 = (sm_v[tt * 192 + p * 64 + v0] - p0) * bt;
                            const float d1 = (sm_v[tt * 192 + p * 64 + v1] - p1) * bt;
#pragma unroll
                            for (int e = 0; e < 8; ++e) { s0[e] += d0 * kv[e]; s1[e] += d1 * kv[e]; }
                        }
                        const int qb = tt * 128;
                        float o0 = 0.f, o1 = 0.f;
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float qv = sm_q[qb + l + 16 * e];
                            o0 += s0[e] * qv;
                            o1 += s1[e] * qv;
                        }
                        o0 = sycl::reduce_over_group(sg, o0, sycl::plus<float>());
                        o1 = sycl::reduce_over_group(sg, o1, sycl::plus<float>());
                        if (l == 0) {
                            const size_t ob = (static_cast<size_t>(t0 + tt) * 24 + hh) * 64;
                            out[ob + v0] = o0;
                            out[ob + v1] = o1;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    Sr0[l + 16 * e] = s0[e];
                    Sr1[l + 16 * e] = s1[e];
                }
            });
        });
        return;
    }
    const size_t nrow = 24 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nrow * 16, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int row = static_cast<int>(it.get_global_id(0) >> 4);
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int hh = row >> 6, v = row & 63;
            float s[8];
            float* Sr = S + static_cast<size_t>(row) * 128;
            for (int e = 0; e < 8; ++e) s[e] = Sr[l + 16 * e];
            for (int t = 0; t < T; ++t) {
                const float dc = decay[static_cast<size_t>(t) * 24 + hh];
                for (int e = 0; e < 8; ++e) s[e] *= dc;
                const float* kt = kn + (static_cast<size_t>(t) * 72 + hh * 3) * 128;
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    float pred = 0.f;
                    for (int e = 0; e < 8; ++e) pred += s[e] * kt[p * 128 + l + 16 * e];
                    pred = sycl::reduce_over_group(sg, pred, sycl::plus<float>());
                    const float vp = co[static_cast<size_t>(t) * 16896 + 12288 + (hh * 3 + p) * 64 + v];
                    const float bt = beta[static_cast<size_t>(t) * 72 + hh * 3 + p];
                    const float dlt = (vp - pred) * bt;
                    for (int e = 0; e < 8; ++e) s[e] += dlt * kt[p * 128 + l + 16 * e];
                }
                const float* qt = qn + (static_cast<size_t>(t) * 24 + hh) * 128;
                float o = 0.f;
                for (int e = 0; e < 8; ++e) o += s[e] * qt[l + 16 * e];
                o = sycl::reduce_over_group(sg, o, sycl::plus<float>());
                if (l == 0) out[(static_cast<size_t>(t) * 24 + hh) * 64 + v] = o;
            }
            for (int e = 0; e < 8; ++e) Sr[l + 16 * e] = s[e];
        });
    });
}

// u[t][h*64+v] = rms64(out[t][h][:] * silu(z)) * o_norm ; z = proj[t][16896 + h*64+v]
inline void gdp_post(sycl::queue& q, const float* out, const float* proj, int proj_stride, const float* onorm, float* u, int T) {
    const size_t nvec = static_cast<size_t>(T) * 24;
    const size_t gsz = (nvec * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t v = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (v >= nvec) return;
            const int t = static_cast<int>(v / 24), hh = static_cast<int>(v % 24);
            float x[4];
            float ss = 0.f;
            for (int e = 0; e < 4; ++e) {
                const int d = l + 16 * e;
                const float z = proj[static_cast<size_t>(t) * proj_stride + 16896 + hh * 64 + d];
                x[e] = out[v * 64 + d] * (z / (1.0f + sycl::exp(-z)));
                ss += x[e] * x[e];
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            const float inv = sycl::rsqrt(ss * (1.0f / 64.0f) + 1e-5f);
            for (int e = 0; e < 4; ++e) {
                const int d = l + 16 * e;
                u[static_cast<size_t>(t) * 1536 + hh * 64 + d] = x[e] * inv * onorm[hh * 64 + d];
            }
        });
    });
}

// ---------------------------------------------------------------------------------------------
// Sparse-MQA (NoPE, 16 query heads share one 256-wide BF16 K and one 256-wide BF16 V per token)
// K,V [ctx][256] BF16, q [T][16][256]; token t sees n = past+t+1 keys (all of them when n <= 2048, else the 2048 listed in sel[t])
// One work-group of 256 threads (16 sub-groups = 16 heads) per token reads K and V ONCE into SLM (16x less KV bandwidth)
// and computes exact online-softmax FlashAttention across BK=16 tiles.
// ---------------------------------------------------------------------------------------------
inline void dsa_attn(sycl::queue& q, const float* qv, const uint16_t* K, const uint16_t* V, const int32_t* sel, int topk, float* out, int T, int past) {
    constexpr int BK = 16;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_k(sycl::range<1>(BK * 256), h);
        sycl::local_accessor<float, 1> sm_v(sycl::range<1>(BK * 256), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int hh = tid >> 4;  // 0..15
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int n = past + t + 1;
            const bool use_sel = n > topk;
            const int S = use_sel ? topk : n;
            const float* qh = qv + (static_cast<size_t>(t) * 16 + hh) * 256;
            float qr[16], o[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                qr[e] = qh[l + 16 * e] * 0.0625f;
                o[e] = 0.f;
            }
            float m_i = -3.0e38f;
            float l_i = 0.f;
            for (int j0 = 0; j0 < S; j0 += BK) {
                const int cnt = sycl::min(BK, S - j0);
                // 16 sub-groups cooperatively load up to 16 BF16 K/V rows (each sub-group loads 1 row of 256 bf16)
                if (hh < cnt) {
                    const int key = use_sel ? sel[static_cast<size_t>(t) * topk + j0 + hh] : (j0 + hh);
                    const uint16_t* kr = K + static_cast<size_t>(key) * 256;
                    const uint16_t* vr = V + static_cast<size_t>(key) * 256;
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        const int d = l + 16 * e;
                        sm_k[hh * 256 + d] = bf16f(kr[d]);
                        sm_v[hh * 256 + d] = bf16f(vr[d]);
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int r = 0; r < cnt; ++r) {
                    const int row_off = r * 256;
                    float d = 0.f;
#pragma unroll
                    for (int e = 0; e < 16; ++e) d += qr[e] * sm_k[row_off + l + 16 * e];
                    d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                    const float m_new = sycl::fmax(m_i, d);
                    const float alpha = (m_i > -2.5e38f) ? sycl::exp(m_i - m_new) : 0.f;
                    const float p = sycl::exp(d - m_new);
                    l_i = l_i * alpha + p;
                    m_i = m_new;
#pragma unroll
                    for (int e = 0; e < 16; ++e) o[e] = o[e] * alpha + p * sm_v[row_off + l + 16 * e];
                }
                sycl::group_barrier(it.get_group());
            }
            const float inv = (l_i > 0.f) ? (1.0f / l_i) : 0.f;
            float* oh = out + (static_cast<size_t>(t) * 16 + hh) * 256;
#pragma unroll
            for (int e = 0; e < 16; ++e) oh[l + 16 * e] = o[e] * inv;
        });
    });
}

// decode (one token): the keys are split over chunks of 64, one work-group per (head, chunk), then a small combine kernel.
// part: [16][32][258] floats of scratch (m, l, o[256])
inline void dsa_attn_decode(sycl::queue& q, const float* qv, const uint16_t* K, const uint16_t* V, const int32_t* sel, int topk, float* out, int past, float* part) {
    const int n = past + 1;
    const bool use_sel = n > topk;
    const int S = use_sel ? topk : n;
    constexpr int KC = 64, MAXC = 32;  // keys per work-group chunk (short serial V loop) and the partial-result slots per head (topk <= 2048)
    const int nch = (S + KC - 1) / KC;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>(KC), h);
        sycl::local_accessor<float, 1> red(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nch) * 16 * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int grp = static_cast<int>(it.get_group(0));
            const int c = grp / 16, hh = grp % 16;
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int sgid = tid >> 4;
            const float* qh = qv + static_cast<size_t>(hh) * 256;
            float qr[16];
            for (int e = 0; e < 16; ++e) qr[e] = qh[l + 16 * e];
            const int j0 = c * KC, j1 = sycl::min(S, j0 + KC);
            float mx = -3.0e38f;
            for (int j = j0 + sgid; j < j1; j += 16) {
                const int key = use_sel ? sel[j] : j;
                const uint16_t* kr = K + static_cast<size_t>(key) * 256;
                float d = 0.f;
                for (int e = 0; e < 16; ++e) d += qr[e] * bf16f(kr[l + 16 * e]);
                d = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * 0.0625f;
                if (l == 0) sc[j - j0] = d;
                mx = sycl::fmax(mx, d);
            }
            if (l == 0) red[sgid] = mx;
            sycl::group_barrier(it.get_group());
            float gm = -3.0e38f;
            for (int i = 0; i < 16; ++i) gm = sycl::fmax(gm, red[i]);
            sycl::group_barrier(it.get_group());
            float sum = 0.f;
            for (int j = tid; j < j1 - j0; j += 256) {
                const float e = sycl::exp(sc[j] - gm);
                sc[j] = e;
                sum += e;
            }
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (l == 0) red[16 + sgid] = sum;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[16 + i];
            float acc = 0.f;
            for (int j = j0; j < j1; ++j) {
                const int key = use_sel ? sel[j] : j;
                acc += sc[j - j0] * bf16f(V[static_cast<size_t>(key) * 256 + tid]);
            }
            float* po = part + (static_cast<size_t>(hh) * MAXC + c) * 258;
            po[2 + tid] = acc;
            if (tid == 0) { po[0] = gm; po[1] = tot; }
        });
    });
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(16 * 256, 256), [=](sycl::nd_item<1> it) {
            const int hh = static_cast<int>(it.get_group(0)), d = static_cast<int>(it.get_local_id(0));
            const float* base = part + static_cast<size_t>(hh) * MAXC * 258;
            float M = -3.0e38f;
            for (int c = 0; c < nch; ++c) M = sycl::fmax(M, base[c * 258]);
            float L = 0.f, acc = 0.f;
            for (int c = 0; c < nch; ++c) {
                const float w = sycl::exp(base[c * 258] - M);
                L += base[c * 258 + 1] * w;
                acc += base[c * 258 + 2 + d] * w;
            }
            out[static_cast<size_t>(hh) * 256 + d] = acc / L;
        });
    });
}

// Decode attention (T = 1), second version: every BF16 K row and every BF16 V row is read ONCE for all 16 heads (MQA).
// sc: [16][2048] floats, part: [32][16][256] floats.
inline void dsa_attn_decode2(sycl::queue& q, const float* qv, const uint16_t* K, const uint16_t* V, const int32_t* sel, int topk, float* out, int past, float* sc, float* part) {
    const int n = past + 1;
    const bool use_sel = n > topk;
    const int S = use_sel ? topk : n;
    constexpr int KC1 = 128, KC3 = 64, SCS = 2048;
    const int ng1 = (S + KC1 - 1) / KC1, ng3 = (S + KC3 - 1) / KC3;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(16 * 256), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(ng1) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int grp = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int sgid = tid >> 4;
            for (int i = tid; i < 16 * 256; i += 256) qs[i] = qv[i];
            sycl::group_barrier(it.get_group());
            const int j0 = grp * KC1, j1 = sycl::min(S, j0 + KC1);
            for (int j = j0 + sgid; j < j1; j += 16) {
                const int key = use_sel ? sel[j] : j;
                const uint16_t* kr = K + static_cast<size_t>(key) * 256;
                float kv[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) kv[e] = bf16f(kr[l + 16 * e]);
                // Process 4 heads per pass to stay strictly below Xe2 GRF budget (0 register spills)
                for (int h0 = 0; h0 < 16; h0 += 4) {
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        const int d = l + 16 * e;
                        const float v = kv[e];
                        a0 += qs[(h0 + 0) * 256 + d] * v;
                        a1 += qs[(h0 + 1) * 256 + d] * v;
                        a2 += qs[(h0 + 2) * 256 + d] * v;
                        a3 += qs[(h0 + 3) * 256 + d] * v;
                    }
                    a0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>()) * 0.0625f;
                    a1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>()) * 0.0625f;
                    a2 = sycl::reduce_over_group(sg, a2, sycl::plus<float>()) * 0.0625f;
                    a3 = sycl::reduce_over_group(sg, a3, sycl::plus<float>()) * 0.0625f;
                    if (l == 0) {
                        sc[static_cast<size_t>(h0 + 0) * SCS + j] = a0;
                        sc[static_cast<size_t>(h0 + 1) * SCS + j] = a1;
                        sc[static_cast<size_t>(h0 + 2) * SCS + j] = a2;
                        sc[static_cast<size_t>(h0 + 3) * SCS + j] = a3;
                    }
                }
            }
        });
    });
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(16 * 256, 256), [=](sycl::nd_item<1> it) {
            const int hh = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
            float* s = sc + static_cast<size_t>(hh) * SCS;
            float mx = -3.0e38f;
            for (int j = tid; j < S; j += 256) mx = sycl::fmax(mx, s[j]);
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            float sum = 0.f;
            for (int j = tid; j < S; j += 256) { const float e = sycl::exp(s[j] - mx); s[j] = e; sum += e; }
            sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            const float inv = 1.0f / sum;
            for (int j = tid; j < S; j += 256) s[j] *= inv;
        });
    });
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ps(sycl::range<1>(16 * KC3), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(ng3) * 256, 256), [=](sycl::nd_item<1> it) {
            const int c = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
            const int j0 = c * KC3, j1 = sycl::min(S, j0 + KC3);
            for (int i = tid; i < 16 * KC3; i += 256) {
                const int hh = i / KC3, jj = i % KC3;
                ps[i] = (j0 + jj < S) ? sc[static_cast<size_t>(hh) * SCS + j0 + jj] : 0.f;
            }
            sycl::group_barrier(it.get_group());
            float acc[16];
#pragma unroll
            for (int hh = 0; hh < 16; ++hh) acc[hh] = 0.f;
            for (int jj = 0; jj < j1 - j0; ++jj) {
                const int key = use_sel ? sel[j0 + jj] : j0 + jj;
                const float v = bf16f(V[static_cast<size_t>(key) * 256 + tid]);
#pragma unroll
                for (int hh = 0; hh < 16; ++hh) acc[hh] += ps[hh * KC3 + jj] * v;
            }
#pragma unroll
            for (int hh = 0; hh < 16; ++hh) part[(static_cast<size_t>(c) * 16 + hh) * 256 + tid] = acc[hh];
        });
    });
    q.parallel_for(sycl::range<1>(16 * 256), [=](sycl::id<1> id) {
        const int hh = static_cast<int>(id[0] / 256), d = static_cast<int>(id[0] % 256);
        float a = 0.f;
        for (int c = 0; c < ng3; ++c) a += part[(static_cast<size_t>(c) * 16 + hh) * 256 + d];
        out[id[0]] = a;
    });
}

// ---------------------------------------------------------------------------------------------
// Lightning indexer: scores[t][j] = sum_h relu(qi[t][h] . IK[j]) * wi[t][h]   for j < n_t = past+t+1 (rows are padded to `stride`)
// qi [T][4][128], wi [T][4], IK [ctx][128] BF16
// ---------------------------------------------------------------------------------------------
inline void dsa_scores(sycl::queue& q, const float* qi, const float* wi, const uint16_t* IK,
                       float* scores, size_t stride, int T, int past) {
    constexpr int NT = 2, NK = 4;
    const int nmax = past + T;
    const size_t g1 = (static_cast<size_t>(nmax) + NK * 4 - 1) / (NK * 4) * 64;
    // Keep the number of work-items per dispatch below the 32-bit limit.
    const int tb = static_cast<int>(std::max<size_t>(1, std::min<size_t>(T, (1ull << 30) / g1))) * NT;
    for (int t0 = 0; t0 < T; t0 += tb) {
        const int tn = std::min(tb, T - t0);
        q.parallel_for(sycl::nd_range<2>({(static_cast<size_t>(tn) + NT - 1) / NT, g1}, {1, 64}),
                       [=](sycl::nd_item<2> it) NCSY_SG16 {
            const auto sg = it.get_sub_group();
            const int t = t0 + static_cast<int>(it.get_global_id(0)) * NT;
            const int j = static_cast<int>(it.get_global_id(1) >> 4) * NK;
            const int l = sg.get_local_linear_id();
            if (j >= past + sycl::min(t + NT, T)) return;
            float keys[NK][8];
#pragma unroll
            for (int a = 0; a < NK; ++a) {
                const uint16_t* key = IK + static_cast<size_t>(sycl::min(j + a, nmax - 1)) * 128;
#pragma unroll
                for (int e = 0; e < 8; ++e) keys[a][e] = bf16f(key[l + 16 * e]);
            }
#pragma unroll
            for (int r = 0; r < NT; ++r) {
                if (t + r >= T) break;
                float s[NK] = {};
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float query[8], dot[NK] = {};
                    striped_load8(sg, qi + static_cast<size_t>((t + r) * 4 + h) * 128, query);
#pragma unroll
                    for (int e = 0; e < 8; ++e)
#pragma unroll
                        for (int a = 0; a < NK; ++a) dot[a] += query[e] * keys[a][e];
                    const float scale = wi[(t + r) * 4 + h];
#pragma unroll
                    for (int a = 0; a < NK; ++a) {
                        const float d = sycl::reduce_over_group(sg, dot[a], sycl::plus<float>());
                        s[a] += (d > 0.f ? d : 0.f) * scale;
                    }
                }
#pragma unroll
                for (int a = 0; a < NK; ++a)
                    if (!l && j + a < past + t + r + 1) scores[static_cast<size_t>(t + r) * stride + j + a] = s[a];
            }
        });
    }
}

// top-k (k = 2048) of scores[t][0..n_t) for tokens with n_t > k; deterministic: ties at the threshold go to the lowest index,
// selected indices are written in ascending index order.  Tokens with n_t <= k are skipped (sel untouched).
inline void dsa_topk(sycl::queue& q, const float* scores, size_t stride, int32_t* sel, int T, int past, int k) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> hist(sycl::range<1>(256), h);
        sycl::local_accessor<int, 1> scan(sycl::range<1>(1024), h);
        sycl::local_accessor<int, 1> misc(sycl::range<1>(8), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 1024, 1024), [=](sycl::nd_item<1> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const int n = past + t + 1;
            if (n <= k) return;
            const float* sc = scores + static_cast<size_t>(t) * stride;
            auto key = [&](int j) -> uint32_t {
                const uint32_t b = sycl::bit_cast<uint32_t>(sc[j]);
                return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
            };
            // radix select of the k-th largest key
            uint32_t prefix = 0, pmask = 0;
            int remaining = k;
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - 8 * pass;
                for (int i = tid; i < 256; i += 1024) hist[i] = 0;
                sycl::group_barrier(it.get_group());
                for (int j = tid; j < n; j += 1024) {
                    const uint32_t kk = key(j);
                    if ((kk & pmask) == prefix) {
                        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> a(hist[(kk >> shift) & 255]);
                        a.fetch_add(1);
                    }
                }
                sycl::group_barrier(it.get_group());
                if (tid == 0) {
                    int cum = 0, bin = 255;
                    for (; bin >= 0; --bin) {
                        if (cum + hist[bin] >= remaining) break;
                        cum += hist[bin];
                    }
                    misc[0] = bin;
                    misc[1] = remaining - cum;
                }
                sycl::group_barrier(it.get_group());
                const int bin = misc[0];
                remaining = misc[1];
                prefix |= static_cast<uint32_t>(bin) << shift;
                pmask |= 0xFFu << shift;
                sycl::group_barrier(it.get_group());
            }
            const uint32_t thr = prefix;  // key of the k-th largest; `remaining` of the elements equal to it are taken (lowest indices)
            // per-thread contiguous segment
            const int seg = (n + 1023) / 1024;
            const int j0 = tid * seg, j1 = sycl::min(n, j0 + seg);
            int cgt = 0, ceq = 0;
            for (int j = j0; j < j1; ++j) {
                const uint32_t kk = key(j);
                cgt += (kk > thr);
                ceq += (kk == thr);
            }
            // exclusive scans (Hillis-Steele) of cgt and ceq
            scan[tid] = cgt;
            sycl::group_barrier(it.get_group());
            for (int off = 1; off < 1024; off <<= 1) {
                const int v = (tid >= off) ? scan[tid - off] : 0;
                sycl::group_barrier(it.get_group());
                scan[tid] += v;
                sycl::group_barrier(it.get_group());
            }
            const int gt_before = scan[tid] - cgt;
            const int gt_total = scan[1023];
            sycl::group_barrier(it.get_group());
            scan[tid] = ceq;
            sycl::group_barrier(it.get_group());
            for (int off = 1; off < 1024; off <<= 1) {
                const int v = (tid >= off) ? scan[tid - off] : 0;
                sycl::group_barrier(it.get_group());
                scan[tid] += v;
                sycl::group_barrier(it.get_group());
            }
            const int eq_before = scan[tid] - ceq;
            // positions: all > thr and the first `remaining` == thr are in ascending index order only within each class;
            // merge by writing greater elements first (positions 0..gt_total-1) and equal ones after: the attention does not depend on order
            int pg = gt_before, pe = gt_total + eq_before;
            int32_t* o = sel + static_cast<size_t>(t) * k;
            for (int j = j0; j < j1; ++j) {
                const uint32_t kk = key(j);
                if (kk > thr) o[pg++] = j;
                else if (kk == thr) { if (pe - gt_total < remaining) o[pe] = j; ++pe; }
            }
        });
    });
}

// ---------------------------------------------------------------------------------------------
// MoE router: logits [T][512] -> sigmoid; select top-10 by (sigmoid + bias) with lower index winning ties;
// idx[t][10], w[t][10] = sigmoid[idx] / max(sum, 1e-20) * routed_scale
// ---------------------------------------------------------------------------------------------
inline void moe_route(sycl::queue& q, const float* logits, const float* bias, int32_t* idx, float* w, int T, float scale) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sel(sycl::range<1>(512), h);
        sycl::local_accessor<float, 1> sg_v(sycl::range<1>(16), h);
        sycl::local_accessor<int, 1> sg_i(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int l = static_cast<int>(sg.get_local_linear_id());
            const float* lg = logits + static_cast<size_t>(t) * 512;
            for (int e = tid; e < 512; e += 256) sel[e] = 1.0f / (1.0f + sycl::exp(-lg[e])) + bias[e];
            sycl::group_barrier(it.get_group());
            float wsum = 0.f;
            int chosen[10];
            float cw[10];
            for (int j = 0; j < 10; ++j) {
                float bv = -3.0e38f;
                int bi = 0x7fffffff;
                for (int e = tid; e < 512; e += 256) {
                    const float v = sel[e];
                    if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                }
                // sub-group arg-max (value desc, index asc)
                for (int s = 1; s < 16; s <<= 1) {
                    const float ov = sycl::permute_group_by_xor(sg, bv, static_cast<unsigned>(s));
                    const int oi = sycl::permute_group_by_xor(sg, bi, static_cast<unsigned>(s));
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (l == 0) { sg_v[tid >> 4] = bv; sg_i[tid >> 4] = bi; }
                sycl::group_barrier(it.get_group());
                float gv = -3.0e38f;
                int gi = 0x7fffffff;
                for (int i = 0; i < 16; ++i) {
                    if (sg_v[i] > gv || (sg_v[i] == gv && sg_i[i] < gi)) { gv = sg_v[i]; gi = sg_i[i]; }
                }
                sycl::group_barrier(it.get_group());
                chosen[j] = gi;
                if (tid == 0) sel[gi] = -3.4e38f;
                const float sgm = 1.0f / (1.0f + sycl::exp(-lg[gi]));
                cw[j] = sgm;
                wsum += sgm;
                sycl::group_barrier(it.get_group());
            }
            if (tid == 0) {
                const float den = sycl::fmax(wsum, 1e-20f);
                for (int j = 0; j < 10; ++j) {
                    idx[static_cast<size_t>(t) * 10 + j] = chosen[j];
                    w[static_cast<size_t>(t) * 10 + j] = cw[j] / den * scale;
                }
            }
        });
    });
}

// zr[t][d] = sum_j w[t][j] * eo[t*10+j][d]  (fixed j order), d < 768
inline void moe_combine(sycl::queue& q, const float* eo, const float* w, float* zr, int T) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(T) * 768), [=](sycl::id<1> id) {
        const int t = static_cast<int>(id[0] / 768), d = static_cast<int>(id[0] % 768);
        float acc = 0.f;
        for (int j = 0; j < 10; ++j) acc += w[t * 10 + j] * eo[(static_cast<size_t>(t) * 10 + j) * 768 + d];
        zr[id[0]] = acc;
    });
}

// decode (T = 1): moe_combine and the RMSNorm of its result in one launch (one work-group of 256 threads, 3 outputs per thread)
inline void moe_combine_rms1(sycl::queue& q, const float* eo, const float* w, float* zr, const float* nw, float* zn, float eps) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int tid = static_cast<int>(it.get_local_id(0));
            float v[3];
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int d = tid + 256 * k;
                float acc = 0.f;
                for (int j = 0; j < 10; ++j) acc += w[j] * eo[j * 768 + d];
                v[k] = acc;
                zr[d] = acc;
                ss += acc * acc;
            }
            auto sg = it.get_sub_group();
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[tid >> 4] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[i];
            const float inv = sycl::rsqrt(tot / 768.0f + eps);
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int d = tid + 256 * k;
                zn[d] = v[k] * inv * (nw ? nw[d] : 1.0f);
            }
        });
    });
}

// gather rows: dst[r][:] = src[rows[r]][:]  (row length K)
inline void gather_rows(sycl::queue& q, const float* src, const int32_t* rows, float* dst, int R, int K) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(R) * K), [=](sycl::id<1> id) {
        const int r = static_cast<int>(id[0] / K), k = static_cast<int>(id[0] % K);
        dst[id[0]] = src[static_cast<size_t>(rows[r]) * K + k];
    });
}
// scatter rows: dst[pos[r]][:] = src[r][:]
inline void scatter_rows(sycl::queue& q, const float* src, const int32_t* pos, float* dst, int R, int K) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(R) * K), [=](sycl::id<1> id) {
        const int r = static_cast<int>(id[0] / K), k = static_cast<int>(id[0] % K);
        dst[static_cast<size_t>(pos[r]) * K + k] = src[id[0]];
    });
}

// argmax of logits [V] per row (one group of 1024 per row); out[row] = index (lowest index wins ties)
inline void argmax_rows(sycl::queue& q, const float* logits, int V, int32_t* out, int rows) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(64), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(64), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * 1024, 1024), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int r = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            float bv = -3.4e38f;
            int bi = 0x7fffffff;
            for (int i = tid; i < V; i += 1024) {
                const float v = logits[static_cast<size_t>(r) * V + i];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
            for (int s = 1; s < 16; s <<= 1) {
                const float ov = sycl::permute_group_by_xor(sg, bv, static_cast<unsigned>(s));
                const int oi = sycl::permute_group_by_xor(sg, bi, static_cast<unsigned>(s));
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (sg.get_local_linear_id() == 0) { sv[tid >> 4] = bv; si[tid >> 4] = bi; }
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                float gv = -3.4e38f;
                int gi = 0x7fffffff;
                for (int i = 0; i < 64; ++i) if (sv[i] > gv || (sv[i] == gv && si[i] < gi)) { gv = sv[i]; gi = si[i]; }
                out[r] = gi;
            }
        });
    });
}

}  // namespace ncsy
