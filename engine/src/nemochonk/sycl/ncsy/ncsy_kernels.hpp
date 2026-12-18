#pragma once
// =============================================================================
// ncsy_kernels.hpp - SYCL kernels of the NemoChonk-Nano-95B-A7B Intel engine ("ncsy").
// Written from the wire spec and the independent numpy reference (nc_ref.py); float32 activations.
// Every kernel is SG16; no FP64 anywhere (Arc Pro B70: FP64 is emulated and slow).
// =============================================================================
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstddef>

namespace ncsy {

constexpr int kSg = 16;
#define NCSY_SG16 [[sycl::reqd_sub_group_size(16)]]

// codec ids (same numbers as the .strata wire format)
enum : int { C_S2K = 2, C_S3K = 3, C_S4K = 4, C_S5K = 5, C_S6K = 6, C_E8P = 7, C_S8K = 8, C_MXFP4 = 9, C_BF16 = 16, C_F32 = 17 };

inline int sb_bytes(int code) {
    switch (code) { case 2: return 70; case 3: return 102; case 4: return 134; case 5: return 166; case 6: return 198; case 7: return 70; case 8: return 262; default: return 0; }
}
// bytes of a [rows, cols] matrix in codec `code`
inline size_t mat_bytes(int code, size_t rows, size_t cols) {
    switch (code) {
        case C_F32: return rows * cols * 4;
        case C_BF16: return rows * cols * 2;
        case C_MXFP4: return rows * cols / 2 + rows * cols / 32;
        default: return rows * (cols / 256) * (size_t)sb_bytes(code);
    }
}

inline float bf16f(uint16_t v) { return sycl::bit_cast<float>(static_cast<uint32_t>(v) << 16); }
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

inline float mx_lut(int n) {
    const float v[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (n & 8) ? -v[n & 7] : v[n & 7];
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
                        const float eff = D * (static_cast<float>(bp[2 + (j >> 2)]) * (1.0f / 255.0f));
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

inline void gemv(sycl::queue& q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M, const uint8_t* e8p) {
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
// FWHT-128 of every 128-block of X [M,K] (in place, normalized by 1/sqrt(128)); one sub-group per block
// ---------------------------------------------------------------------------------------------
inline void fwht128(sycl::queue& q, float* X, size_t nblocks) {
    const size_t gsz = (nblocks * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t b = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (b >= nblocks) return;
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
        const size_t row = static_cast<size_t>(ids[t]);
        if constexpr (CODE >= 2 && CODE <= 8) {
            constexpr int BS = (CODE == 2) ? 70 : (CODE == 3) ? 102 : (CODE == 4) ? 134 : (CODE == 5) ? 166 : (CODE == 6) ? 198 : (CODE == 7) ? 70 : 262;
            const int nsb = K >> 8;
            const uint8_t* bp = W + (row * nsb + (k >> 8)) * BS;
            const int tt = k & 255;
            const float eff = rd_half(bp) * (static_cast<float>(bp[2 + (tt >> 6)]) * (1.0f / 255.0f));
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
inline void gdp_prep(sycl::queue& q, const float* co, const float* proj, int proj_stride, const float* Alog, const float* dtb, float* qn, float* kn, float* beta, float* decay, int T) {
    // 24 q vectors + 72 k vectors per token, one sub-group each
    const size_t nvec = static_cast<size_t>(T) * 96;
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

// the row-decoupled recurrence: one sub-group per (head, v-row); state row S[h][v][0..127] lives in registers across all T tokens.
// v values: co[t][12288 + (h*3+p)*64 + v]; output out[t][h][v]
inline void gdp_scan(sycl::queue& q, float* S, const float* qn, const float* kn, const float* co, const float* beta, const float* decay, float* out, int T) {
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
// Sparse-MQA (NoPE, 16 query heads share one 256-wide K and one 256-wide V per token)
// K,V [ctx][256], q [T][16][256]; token t sees n = past+t+1 keys (all of them when n <= 2048, else the 2048 listed in sel[t])
// ---------------------------------------------------------------------------------------------
inline void dsa_attn(sycl::queue& q, const float* qv, const float* K, const float* V, const int32_t* sel, int topk, float* out, int T, int past) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>(2048), h);
        sycl::local_accessor<float, 1> red(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 16 * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int grp = static_cast<int>(it.get_group(0));
            const int t = grp >> 4, hh = grp & 15;
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int sgid = tid >> 4;
            const int n = past + t + 1;
            const bool use_sel = n > topk;
            const int S = use_sel ? topk : n;
            const float* qh = qv + (static_cast<size_t>(t) * 16 + hh) * 256;
            float qr[16];
            for (int e = 0; e < 16; ++e) qr[e] = qh[l + 16 * e];
            const float scale = 0.0625f;
            float mx = -3.0e38f;
            for (int j = sgid; j < S; j += 16) {
                const int key = use_sel ? sel[static_cast<size_t>(t) * topk + j] : j;
                const float* kr = K + static_cast<size_t>(key) * 256;
                float d = 0.f;
                for (int e = 0; e < 16; ++e) d += qr[e] * kr[l + 16 * e];
                d = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                if (l == 0) sc[j] = d;
                mx = sycl::fmax(mx, d);
            }
            // group max
            if (l == 0) red[sgid] = mx;
            sycl::group_barrier(it.get_group());
            float gm = -3.0e38f;
            for (int i = 0; i < 16; ++i) gm = sycl::fmax(gm, red[i]);
            sycl::group_barrier(it.get_group());
            float sum = 0.f;
            for (int j = tid; j < S; j += 256) {
                const float e = sycl::exp(sc[j] - gm);
                sc[j] = e;
                sum += e;
            }
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (l == 0) red[16 + sgid] = sum;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[16 + i];
            const float inv = 1.0f / tot;
            float acc = 0.f;
            for (int j = 0; j < S; ++j) {
                const int key = use_sel ? sel[static_cast<size_t>(t) * topk + j] : j;
                acc += sc[j] * V[static_cast<size_t>(key) * 256 + tid];
            }
            out[(static_cast<size_t>(t) * 16 + hh) * 256 + tid] = acc * inv;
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
