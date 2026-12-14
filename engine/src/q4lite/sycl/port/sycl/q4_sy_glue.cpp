// src/q4lite/sycl/q4_sy_glue.cpp - SYCL kernels for strata-q4-lite on Intel Arc Pro B70 (bmg_g31 Xe2):
//   * Fused hyper-connection + FWHT-128 / Q8_1 kernels (eliminating ~400 Level Zero launches/token)
//   * Aligned packed S8_K & S6_K SG32 dp4a / FP32 decode GEMVs (1..8 tokens)
//   * 1-pass Block-FP16 Xe2 XMX systolic trunk GEMM (joint_matrix<half, 8, 16>, grf_size<256>)
//   * BF16 GEMV for MTP drafter & full 27L GPU ViT + 4608->4608->2048 merger for Vision.strata.
#include "../q4_glue.hpp"
#include "sycl/ling32_sy.hpp"

#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif
#if __has_include(<sycl/ext/oneapi/matrix/matrix.hpp>)
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#define Q4_HAVE_JM 1
#else
#define Q4_HAVE_JM 0
#endif

#if Q4_HAVE_JM && defined(__SYCL_DEVICE_ONLY__) && \
    ((defined(__SYCL_TARGET_INTEL_GPU_BMG_G21__) && __SYCL_TARGET_INTEL_GPU_BMG_G21__ == 1) || \
     (defined(__SYCL_TARGET_INTEL_GPU_BMG_G31__) && __SYCL_TARGET_INTEL_GPU_BMG_G31__ == 1) || \
     (defined(__SYCL_TARGET_INTEL_GPU_LNL_M__)   && __SYCL_TARGET_INTEL_GPU_LNL_M__   == 1) || \
     (defined(__SYCL_TARGET_INTEL_GPU_PVC__)     && __SYCL_TARGET_INTEL_GPU_PVC__     == 1))
#define Q4_PASS_JM16 1
#else
#define Q4_PASS_JM16 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::ling32::gpu { int moe_is_xe2(cudaStream_t s); }

namespace strata::q4lite::gpu {

namespace L = strata::ling32::gpu;
namespace sy = strata::ling32::gpu::sy;

namespace {

inline float sigmoidf_(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }
inline float siluf_(float x) { return x / (1.0f + sycl::exp(-x)); }
inline float bf2f_(uint16_t v) { return sycl::bit_cast<float>(static_cast<uint32_t>(v) << 16); }

inline float block_sum(const sy::Blk& b, float v, float* sh) {
    for (int off = 16; off >= 1; off >>= 1) v += b.shfl_xor(v, off);
    const int w = b.tid() >> 5, nw = (b.bdim() + 31) >> 5;
    b.sync();
    if ((b.tid() & 31) == 0) sh[w] = v;
    b.sync();
    float r = 0.0f;
    for (int i = 0; i < nw; ++i) r += sh[i];
    return r;
}

inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

}  // namespace

// ================================================================================================ Hyper-Connections & Router
void hc_norm(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, cudaStream_t s) {
    if (N <= 0) return;
    sy::launch(s, N * hc, 256, 32 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sh = reinterpret_cast<float*>(smem);
        const int bx = b.bid() / hc, by = b.bid() % hc;
        const size_t base = (static_cast<size_t>(bx) * hc + by) * D;
        const size_t wb = static_cast<size_t>(by) * D;
        float ss = 0.0f;
        for (int d = b.tid(); d < D; d += b.bdim()) {
            const float v = h[base + d];
            ss += v * v;
        }
        ss = block_sum(b, ss, sh);
        const float r = sycl::rsqrt(ss / static_cast<float>(D) + eps);
        for (int d = b.tid(); d < D; d += b.bdim()) hn[base + d] = h[base + d] * r * (1.0f + w[wb + d]);
    });
}

void hc_norm_rot(const float* h, const float* w, int N, int hc, int D, float eps, float* hn,
                 float* rot_f32, void* out_q8, bool use_q8, cudaStream_t s) {
    if (N <= 0) return;
    if ((D % 128) != 0) {
        hc_norm(h, w, N, hc, D, eps, hn, s);
        if (use_q8) L::quant_q8(hn, static_cast<L::Q8Blk*>(out_q8), N, hc * D, true, s);
        else L::fwht128(hn, rot_f32, N, hc * D, s);
        return;
    }
    L::Q8Blk* qdst = static_cast<L::Q8Blk*>(out_q8);
    sy::launch(s, N * hc, 256, 32 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sh = reinterpret_cast<float*>(smem);
        const int bx = b.bid() / hc, by = b.bid() % hc;
        const size_t base = (static_cast<size_t>(bx) * hc + by) * D;
        const size_t wb = static_cast<size_t>(by) * D;
        float ss = 0.0f;
        for (int d = b.tid(); d < D; d += 256) {
            const float v = h[base + d];
            ss += v * v;
        }
        ss = block_sum(b, ss, sh);
        const float r = sycl::rsqrt(ss / static_cast<float>(D) + eps);
        const int warp = b.warp(), lane = b.lane();
        const int n128 = D >> 7;
        for (int blk = warp; blk < n128; blk += 8) {
            const size_t off = base + static_cast<size_t>(blk) * 128 + lane * 4;
            const size_t woff = wb + static_cast<size_t>(blk) * 128 + lane * 4;
            float v[4];
            for (int i = 0; i < 4; ++i) {
                v[i] = h[off + i] * r * (1.0f + w[woff + i]);
                hn[off + i] = v[i];
            }
            sy::fwht128_warp(b, v);
            if (use_q8) {
                sy::q8_store_warp(b, v, qdst + (base >> 6) + static_cast<size_t>(blk) * 2);
            } else {
                float* rp = rot_f32 + off;
                rp[0] = v[0]; rp[1] = v[1]; rp[2] = v[2]; rp[3] = v[3];
            }
        }
    });
}

void hc_down_act(float* t, int N, int rank, int hc, cudaStream_t s) {
    const int total = N * rank;
    if (total <= 0) return;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    sy::launch(s, (total + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i < total) t[i] = siluf_(t[i] * inv_hc);
    });
}

void hc_down_act_rot(float* t, int N, int rank, int hc, float* trot_f32, void* out_q8, bool use_q8, cudaStream_t s) {
    if (N <= 0) return;
    if ((rank % 128) != 0) {
        hc_down_act(t, N, rank, hc, s);
        if (use_q8) L::quant_q8(t, static_cast<L::Q8Blk*>(out_q8), N, rank, true, s);
        else L::fwht128(t, trot_f32, N, rank, s);
        return;
    }
    const int n128 = N * (rank >> 7);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    L::Q8Blk* qdst = static_cast<L::Q8Blk*>(out_q8);
    sy::launch(s, (n128 + 3) / 4, 128, 0, [=](sy::Blk b, char*) {
        const int blk = b.bid() * 4 + b.warp();
        if (blk >= n128) return;
        const int lane = b.lane();
        float* p = t + static_cast<size_t>(blk) * 128 + lane * 4;
        float v[4];
        for (int i = 0; i < 4; ++i) {
            v[i] = siluf_(p[i] * inv_hc);
            p[i] = v[i];
        }
        sy::fwht128_warp(b, v);
        if (use_q8) {
            sy::q8_store_warp(b, v, qdst + static_cast<size_t>(blk) * 2);
        } else {
            float* rp = trot_f32 + static_cast<size_t>(blk) * 128 + lane * 4;
            rp[0] = v[0]; rp[1] = v[1]; rp[2] = v[2]; rp[3] = v[3];
        }
    });
}

void hc_mix(const float* u, const float* hn, int N, int hc, int D, float* x, cudaStream_t s) {
    if (N <= 0) return;
    const int gx = (D + 255) / 256;
    sy::launch(s, gx * N, 256, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, t = b.bid() / gx;
        const int d = bx * b.bdim() + b.tid();
        if (d >= D) return;
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t at = (static_cast<size_t>(t) * hc + c) * D + d;
            acc += sigmoidf_(u[at]) * hn[at];
        }
        x[static_cast<size_t>(t) * D + d] = acc / static_cast<float>(hc);
    });
}

void hc_mix_rot(const float* u, const float* hn, int N, int hc, int D, float* x,
                float* xr_f32, void* out_q8, bool use_q8, cudaStream_t s) {
    if (N <= 0) return;
    if ((D % 128) != 0) {
        hc_mix(u, hn, N, hc, D, x, s);
        if (use_q8) L::quant_q8(x, static_cast<L::Q8Blk*>(out_q8), N, D, true, s);
        else L::fwht128(x, xr_f32, N, D, s);
        return;
    }
    const int b128_per_tok = D >> 7;
    const int total128 = N * b128_per_tok;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    L::Q8Blk* qdst = static_cast<L::Q8Blk*>(out_q8);
    sy::launch(s, (total128 + 3) / 4, 128, 0, [=](sy::Blk b, char*) {
        const int blk = b.bid() * 4 + b.warp();
        if (blk >= total128) return;
        const int tok = blk / b128_per_tok, sub = blk % b128_per_tok;
        const int d0 = sub * 128 + b.lane() * 4;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int c = 0; c < hc; ++c) {
            const size_t at = (static_cast<size_t>(tok) * hc + c) * D + d0;
            for (int i = 0; i < 4; ++i) v[i] += sigmoidf_(u[at + i]) * hn[at + i];
        }
        float* xp = x + static_cast<size_t>(tok) * D + d0;
        for (int i = 0; i < 4; ++i) {
            v[i] *= inv_hc;
            xp[i] = v[i];
        }
        sy::fwht128_warp(b, v);
        if (use_q8) {
            sy::q8_store_warp(b, v, qdst + static_cast<size_t>(blk) * 2);
        } else {
            float* rp = xr_f32 + static_cast<size_t>(tok) * D + d0;
            rp[0] = v[0]; rp[1] = v[1]; rp[2] = v[2]; rp[3] = v[3];
        }
    });
}

void hc_inject(float* h, const float* y, const float* raw, int N, int hc, int D, cudaStream_t s) {
    if (N <= 0) return;
    const int gx = (D + 255) / 256;
    sy::launch(s, gx * N, 256, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, t = b.bid() / gx;
        const int d = bx * b.bdim() + b.tid();
        if (d >= D) return;
        const float yv = y[static_cast<size_t>(t) * D + d];
        for (int c = 0; c < hc; ++c) {
            const float wgt = 2.0f * sigmoidf_(raw[t * hc + c] / static_cast<float>(hc));
            h[(static_cast<size_t>(t) * hc + c) * D + d] += yv * wgt;
        }
    });
}

void hc_repeat(const float* x, int N, int hc, int D, float* h, cudaStream_t s) {
    if (N <= 0) return;
    const int gx = (D + 255) / 256;
    sy::launch(s, gx * N, 256, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, t = b.bid() / gx;
        const int d = bx * b.bdim() + b.tid();
        if (d >= D) return;
        const float v = x[static_cast<size_t>(t) * D + d];
        for (int c = 0; c < hc; ++c) h[(static_cast<size_t>(t) * hc + c) * D + d] = v;
    });
}

template <int NT>
void launch_gemv2_f32_nt(const float* W1, int rows1, float* out1, const float* W2, int rows2, float* out2,
                         int K, const float* x, int N, cudaStream_t s) {
    const int tot_rows = rows1 + rows2;
    const int gx = (tot_rows + 3) / 4, gy = (N + NT - 1) / NT;
    sy::launch(s, gx * gy, 128, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, by = b.bid() / gx;
        const int r_all = bx * 4 + b.warp();
        if (r_all >= tot_rows) return;
        const bool is2 = (r_all >= rows1);
        const int row = is2 ? (r_all - rows1) : r_all;
        const int out_ld = is2 ? rows2 : rows1;
        float* op = is2 ? out2 : out1;
        const float* wr = (is2 ? W2 : W1) + static_cast<size_t>(row) * K;
        const int lane = b.lane(), t0 = by * NT;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        for (int i = lane; i < (K >> 2); i += 32) {
            const sycl::float4 wv = *reinterpret_cast<const sycl::float4*>(wr + 4 * i);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t0 + t >= N) break;
                const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x + static_cast<size_t>(t0 + t) * K + 4 * i);
                acc[t] += wv.x() * xv.x() + wv.y() * xv.y() + wv.z() * xv.z() + wv.w() * xv.w();
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[t] += b.shfl_xor(acc[t], off);
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t0 + t < N) op[static_cast<size_t>(t0 + t) * out_ld + row] = acc[t];
        }
    });
}

void gemv2_f32(const float* W1, int rows1, float* out1, const float* W2, int rows2, float* out2,
               int K, const float* x, int N, cudaStream_t s) {
    if (N <= 0) return;
    if (N == 1) launch_gemv2_f32_nt<1>(W1, rows1, out1, W2, rows2, out2, K, x, N, s);
    else if (N <= 4) launch_gemv2_f32_nt<4>(W1, rows1, out1, W2, rows2, out2, K, x, N, s);
    else launch_gemv2_f32_nt<8>(W1, rows1, out1, W2, rows2, out2, K, x, N, s);
}

void route_topk(const float* logits, int N, int E, int top_k, bool norm_topk, int* idx, float* w, cudaStream_t s) {
    if (N <= 0) return;
    const int thr = ((E + 31) / 32) * 32;
    const int nrm = norm_topk ? 1 : 0;
    sy::launch(s, N, thr, static_cast<size_t>(E + 64) * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sm = reinterpret_cast<float*>(smem);
        float* p = sm;
        float* redv = sm + E;
        int* redi = reinterpret_cast<int*>(sm + E + 32);
        const int t = b.bid(), e = b.tid();
        const int nw = (b.bdim() + 31) >> 5;
        constexpr float kNegInf = -std::numeric_limits<float>::infinity();
        const float v = e < E ? logits[static_cast<size_t>(t) * E + e] : kNegInf;
        float m = v;
        for (int off = 16; off >= 1; off >>= 1) m = sycl::fmax(m, b.shfl_xor(m, off));
        if ((e & 31) == 0) redv[e >> 5] = m;
        b.sync();
        m = kNegInf;
        for (int i = 0; i < nw; ++i) m = sycl::fmax(m, redv[i]);
        b.sync();
        const float ex = e < E ? sycl::exp(v - m) : 0.0f;
        float ssum = ex;
        for (int off = 16; off >= 1; off >>= 1) ssum += b.shfl_xor(ssum, off);
        if ((e & 31) == 0) redv[e >> 5] = ssum;
        b.sync();
        ssum = 0.0f;
        for (int i = 0; i < nw; ++i) ssum += redv[i];
        b.sync();
        if (e < E) p[e] = ex / ssum;
        b.sync();
        float chosen_sum = 0.0f;
        float outv[16];
        for (int k = 0; k < top_k; ++k) {
            float mv = e < E ? p[e] : -1.0f;
            int mi = e;
            for (int off = 16; off >= 1; off >>= 1) {
                const float ov = b.shfl_xor(mv, off);
                const int oi = b.shfl_xor(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if ((e & 31) == 0) { redv[e >> 5] = mv; redi[e >> 5] = mi; }
            b.sync();
            mv = -2.0f; mi = 0x7fffffff;
            for (int i = 0; i < nw; ++i)
                if (redv[i] > mv || (redv[i] == mv && redi[i] < mi)) { mv = redv[i]; mi = redi[i]; }
            b.sync();
            if (e == 0) { idx[t * top_k + k] = mi; outv[k] = mv; }
            if (e == mi) p[e] = -1.0f;
            chosen_sum += mv;
            b.sync();
        }
        if (e == 0)
            for (int k = 0; k < top_k; ++k) w[t * top_k + k] = nrm ? outv[k] / chosen_sum : outv[k];
    });
}

void moe_merge(const float* ye, const float* w, const float* sh, const float* sg, int N, int top_k, int D, float* y, cudaStream_t s) {
    if (N <= 0) return;
    const int gx = (D + 255) / 256;
    sy::launch(s, gx * N, 256, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, t = b.bid() / gx;
        const int d = bx * b.bdim() + b.tid();
        if (d >= D) return;
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) acc += w[t * top_k + k] * ye[(static_cast<size_t>(t) * top_k + k) * D + d];
        const size_t at = static_cast<size_t>(t) * D + d;
        y[at] = acc + sigmoidf_(sg[t]) * sh[at];
    });
}

// ================================================================================================ Packed S8_K / S6_K Trunk Kernels
void repack_sk_s8(const uint8_t* W, int code, int rows, int K, int8_t* q, float* sc, cudaStream_t s) {
    const int nsb = K >> 8;
    const size_t total = static_cast<size_t>(rows) * nsb * 4;
    const size_t sbb = (code == 8) ? 262 : 198;
    sy::launch(s, 4096, 256, 0, [=](sy::Blk b, char*) {
        for (size_t i = static_cast<size_t>(b.bid()) * b.bdim() + b.tid(); i < total; i += static_cast<size_t>(b.nblk()) * b.bdim()) {
            const size_t g = i & 3, sbi = i >> 2;
            const uint8_t* blk = W + sbi * sbb;
            const float Dh = sy::h2f(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            const size_t row = sbi / nsb, sb = sbi % nsb;
            sc[row * (K >> 6) + sb * 4 + g] = Dh * sy::kDiv255.v[blk[2 + g]];
            int8_t* dst = q + row * K + sb * 256 + g * 64;
            const uint8_t* pl = blk + 6;
            if (code == 8) {
                for (int j = 0; j < 64; ++j) dst[j] = static_cast<int8_t>(pl[g * 64 + j]);
            } else {
                for (int j = 0; j < 64; ++j) {
                    const int idx = static_cast<int>(g) * 64 + j;
                    const uint32_t lo = (pl[idx >> 1] >> (4 * (idx & 1))) & 0xFu;
                    const uint32_t hi = (pl[128 + (idx >> 2)] >> (2 * (idx & 3))) & 0x3u;
                    dst[j] = static_cast<int8_t>(static_cast<int>(lo | (hi << 4)) - 32);
                }
            }
        }
    });
}

template <int NT>
void launch_s8p_q8_nt(const int8_t* q, const float* ep, int rows, int K, const L::Q8Blk* aq, int N, float* out, int out_stride, cudaStream_t s) {
    if constexpr (NT == 1) {
        const int gx = (rows + 7) / 8;
        sy::launch(s, gx, 128, 0, [=](sy::Blk b, char*) {
            const int r0 = (b.bid() * 4 + b.warp()) * 2;
            if (r0 >= rows) return;
            const bool has_r1 = (r0 + 1 < rows);
            const int lane = b.lane(), nsb = K >> 8;
            const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
            const int8_t* qr0 = q + static_cast<size_t>(r0) * K;
            const int8_t* qr1 = has_r1 ? (qr0 + K) : qr0;
            const float* er0 = ep + static_cast<size_t>(r0) * (K >> 6);
            const float* er1 = has_r1 ? (er0 + (K >> 6)) : er0;
            float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 2
            for (int sb = 0; sb < nsb; ++sb) {
                const L::Q8Blk& xb = aq[sb * 4 + g];
                const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g);
                const int x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
                const float xd = xb.d;
                const sycl::vec<int, 2> w0 = *reinterpret_cast<const sycl::vec<int, 2>*>(qr0 + sb * 256 + idx0);
                const sycl::vec<int, 2> w1 = *reinterpret_cast<const sycl::vec<int, 2>*>(qr1 + sb * 256 + idx0);
                const int s0 = sy::dp4a(w0[0], x0, sy::dp4a(w0[1], x1, 0));
                const int s1 = sy::dp4a(w1[0], x0, sy::dp4a(w1[1], x1, 0));
                acc0 += (er0[sb * 4 + g] * xd) * static_cast<float>(s0);
                acc1 += (er1[sb * 4 + g] * xd) * static_cast<float>(s1);
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                acc0 += b.shfl_xor(acc0, off);
                acc1 += b.shfl_xor(acc1, off);
            }
            if (lane == 0) {
                out[r0] = acc0;
                if (has_r1) out[r0 + 1] = acc1;
            }
        });
    } else {
        const int gx = (rows + 3) / 4, gy = (N + NT - 1) / NT;
        sy::launch(s, gx * gy, 128, 0, [=](sy::Blk b, char*) {
            const int bx = b.bid() % gx, by = b.bid() / gx;
            const int row = bx * 4 + b.warp();
            if (row >= rows) return;
            const int lane = b.lane(), t0 = by * NT, nsb = K >> 8;
            const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
            const int8_t* qr = q + static_cast<size_t>(row) * K;
            const float* er = ep + static_cast<size_t>(row) * (K >> 6);
            float acc[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 2
            for (int sb = 0; sb < nsb; ++sb) {
                const float eff = er[sb * 4 + g];
                const sycl::vec<int, 2> w = *reinterpret_cast<const sycl::vec<int, 2>*>(qr + sb * 256 + idx0);
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t0 + t >= N) break;
                    const L::Q8Blk& xb = aq[static_cast<size_t>(t0 + t) * (K >> 6) + sb * 4 + g];
                    const int x0 = *reinterpret_cast<const int*>(xb.qs + in_g);
                    const int x1 = *reinterpret_cast<const int*>(xb.qs + in_g + 4);
                    const int isum = sy::dp4a(w[0], x0, sy::dp4a(w[1], x1, 0));
                    acc[t] += (eff * xb.d) * static_cast<float>(isum);
                }
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) acc[t] += b.shfl_xor(acc[t], off);
            }
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (t0 + t < N) out[static_cast<size_t>(t0 + t) * out_stride + row] = acc[t];
            }
        });
    }
}

void gemv_s8p_q8(const int8_t* q, const float* ep, int rows, int K, const void* act_q8, int N, float* out, int out_stride, cudaStream_t s) {
    const auto* aq = static_cast<const L::Q8Blk*>(act_q8);
    if (N <= 1) launch_s8p_q8_nt<1>(q, ep, rows, K, aq, N, out, out_stride, s);
    else if (N == 2) launch_s8p_q8_nt<2>(q, ep, rows, K, aq, N, out, out_stride, s);
    else if (N == 3) launch_s8p_q8_nt<3>(q, ep, rows, K, aq, N, out, out_stride, s);
    else if (N <= 4) launch_s8p_q8_nt<4>(q, ep, rows, K, aq, N, out, out_stride, s);
    else launch_s8p_q8_nt<8>(q, ep, rows, K, aq, N, out, out_stride, s);
}

template <int NT>
void launch_s8p_f32_nt(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    const int gx = (rows + 3) / 4, gy = (N + NT - 1) / NT;
    sy::launch(s, gx * gy, 128, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, by = b.bid() / gx;
        const int row = bx * 4 + b.warp();
        if (row >= rows) return;
        const int lane = b.lane(), t0 = by * NT, nsb = K >> 8;
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qr = q + static_cast<size_t>(row) * K;
        const float* er = ep + static_cast<size_t>(row) * (K >> 6);
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 2
        for (int sb = 0; sb < nsb; ++sb) {
            const float eff = er[sb * 4 + g];
            const sycl::vec<uint32_t, 2> w = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(qr + sb * 256 + idx0);
            const uint32_t ww[2] = {w[0], w[1]};
            float wf[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t0 + t >= N) break;
                const float* xp = x + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0;
                const sycl::float4 xa = *reinterpret_cast<const sycl::float4*>(xp);
                const sycl::float4 xb = *reinterpret_cast<const sycl::float4*>(xp + 4);
                const float xs[8] = {xa.x(), xa.y(), xa.z(), xa.w(), xb.x(), xb.y(), xb.z(), xb.w()};
                float sacc = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) sacc += wf[j] * xs[j];
                acc[t] += eff * sacc;
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[t] += b.shfl_xor(acc[t], off);
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t0 + t < N) out[static_cast<size_t>(t0 + t) * out_stride + row] = acc[t];
        }
    });
}

void gemv_s8p_f32(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if (N == 1) L::gemv_s8p1(q, ep, rows, K, x, out, false, s);
    else if (N == 2) launch_s8p_f32_nt<2>(q, ep, rows, K, x, N, out, out_stride, s);
    else if (N == 3) launch_s8p_f32_nt<3>(q, ep, rows, K, x, N, out, out_stride, s);
    else if (N <= 4) launch_s8p_f32_nt<4>(q, ep, rows, K, x, N, out, out_stride, s);
    else launch_s8p_f32_nt<8>(q, ep, rows, K, x, N, out, out_stride, s);
}

// ------------------------------------------------------------------------------------------------ 1-Pass Block-FP16 Xe2 XMX Trunk GEMM
namespace {

constexpr int kXmxBmr = 128;
constexpr int kXmxWg  = 128;
constexpr int kXmxLdb = kXmxBmr * 2 + 8;
constexpr int kXmxXld = 72;

template <int TN>
inline void s8p_xmx_tn_body(sycl::nd_item<1> it, char* p, const int8_t* q, const float* ep, int rows, int K,
                            const float* x, int N, float* out, int out_stride, int gx) {
#if Q4_PASS_JM16
    uint16_t* sB  = reinterpret_cast<uint16_t*>(p); p += static_cast<size_t>(32) * kXmxLdb * 2;
    uint16_t* sXh = reinterpret_cast<uint16_t*>(p); p += static_cast<size_t>(TN) * kXmxXld * 2;
    float* sIsc   = reinterpret_cast<float*>(p);    p += 32 * 4;
    float* sEff   = reinterpret_cast<float*>(p);
    float* sC     = reinterpret_cast<float*>(sB);

    const int bid = static_cast<int>(it.get_group(0));
    const int tid = static_cast<int>(it.get_local_id(0));
    const int bx = bid % gx, t_tile = bid / gx;
    const int tok0 = t_tile * TN, nt = sycl::min(TN, N - tok0);
    const int row0 = bx * kXmxBmr;
    const int sgi = tid >> 4, lane = tid & 15;
    const int rbase = sgi * 16;
    const int ng64 = K >> 6;
    auto sg = it.get_sub_group();

    using h2 = sycl::vec<sycl::half, 2>;
    const h2 cst(static_cast<sycl::half>(1152.0f), static_cast<sycl::half>(1152.0f));
    auto fin_i8 = [&](uint32_t v16) -> uint32_t {
        const uint32_t w = (v16 & 0xFFu) | ((v16 & 0xFF00u) << 8);
        const uint32_t u = (w ^ 0x00800080u) | 0x64006400u;
        return sycl::bit_cast<uint32_t>(sycl::bit_cast<h2>(u) - cst);
    };

    namespace jm = sycl::ext::oneapi::experimental::matrix;
    auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<sycl::half*>(sB));
    auto pH = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(reinterpret_cast<sycl::half*>(sXh));
    float* sCs = sC + sgi * TN * 16;
    auto pC = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sCs);

    const int grow = (row0 + tid < rows) ? (row0 + tid) : row0;
    const int8_t* qrow = q + static_cast<size_t>(grow) * K;
    const float* erow  = ep + static_cast<size_t>(grow) * ng64;

    if constexpr (TN == 16) {
        jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> t0, t1, c0, c1;
        jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1;
        jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> bm;
        jm::joint_matrix_fill(sg, t0, 0.0f);
        jm::joint_matrix_fill(sg, t1, 0.0f);

        for (int g64 = 0; g64 < ng64; ++g64) {
            uint32_t* sB32 = reinterpret_cast<uint32_t*>(sB);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const sycl::vec<uint32_t, 2> rw = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(qrow + g64 * 64 + c * 8);
                sB32[(c * 4 + 0) * (kXmxLdb / 2) + tid] = fin_i8(rw[0] & 0xFFFFu);
                sB32[(c * 4 + 1) * (kXmxLdb / 2) + tid] = fin_i8(rw[0] >> 16);
                sB32[(c * 4 + 2) * (kXmxLdb / 2) + tid] = fin_i8(rw[1] & 0xFFFFu);
                sB32[(c * 4 + 3) * (kXmxLdb / 2) + tid] = fin_i8(rw[1] >> 16);
            }
            sEff[tid] = (row0 + tid < rows) ? erow[g64] : 0.0f;

            const int kk8 = (tid & 7) * 8;
            const int pr = tid >> 3;
            const bool x_ok = pr < nt;
            const float* xp = x + static_cast<size_t>(x_ok ? (tok0 + pr) : tok0) * K + g64 * 64 + kk8;
            float v[8], am = 0.0f;
            for (int i = 0; i < 8; ++i) {
                v[i] = x_ok ? xp[i] : 0.0f;
                am = sycl::fmax(am, sycl::fabs(v[i]));
            }
            for (int m = 4; m >= 1; m >>= 1) am = sycl::fmax(am, sycl::permute_group_by_xor(sg, am, static_cast<unsigned>(m)));
            int e = static_cast<int>((sycl::bit_cast<uint32_t>(am) >> 23) & 255u) - 127;
            e = sycl::max(e, -100);
            const float sc  = sycl::bit_cast<float>(static_cast<uint32_t>(127 + 10 - e) << 23);
            const float isc = sycl::bit_cast<float>(static_cast<uint32_t>(127 + e - 10) << 23);
            if ((tid & 7) == 0) sIsc[pr] = isc;
            uint32_t* xh32 = reinterpret_cast<uint32_t*>(sXh) + (pr * kXmxXld + kk8) / 2;
            for (int i = 0; i < 4; ++i) {
                const uint16_t h0 = sy::f2h(v[2 * i] * sc);
                const uint16_t h1 = sy::f2h(v[2 * i + 1] * sc);
                xh32[i] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            }
            sycl::group_barrier(it.get_group());

            jm::joint_matrix_fill(sg, c0, 0.0f);
            jm::joint_matrix_fill(sg, c1, 0.0f);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                jm::joint_matrix_load(sg, bm, pB + ks * 8 * kXmxLdb + rbase * 2, kXmxLdb);
                jm::joint_matrix_load(sg, a0, pH + ks * 16, kXmxXld);
                jm::joint_matrix_load(sg, a1, pH + 8 * kXmxXld + ks * 16, kXmxXld);
                jm::joint_matrix_mad(sg, c0, a0, bm, c0);
                jm::joint_matrix_mad(sg, c1, a1, bm, c1);
            }
            const float eff = sEff[rbase + lane];
            int ia = 0;
            jm::joint_matrix_apply(sg, t0, c0, [&](float& t, float& c) { t += (eff * sIsc[ia]) * c; ++ia; });
            ia = 8;
            jm::joint_matrix_apply(sg, t1, c1, [&](float& t, float& c) { t += (eff * sIsc[ia]) * c; ++ia; });
            sycl::group_barrier(it.get_group());
        }
        jm::joint_matrix_store(sg, t0, pC, 16, jm::layout::row_major);
        jm::joint_matrix_store(sg, t1, pC + 8 * 16, 16, jm::layout::row_major);
    } else {
        jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> t0, t1, t2, t3, c0, c1, c2, c3;
        jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> a0, a1, a2, a3;
        jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 16, jm::layout::ext_intel_packed> bm;
        jm::joint_matrix_fill(sg, t0, 0.0f);
        jm::joint_matrix_fill(sg, t1, 0.0f);
        jm::joint_matrix_fill(sg, t2, 0.0f);
        jm::joint_matrix_fill(sg, t3, 0.0f);

        for (int g64 = 0; g64 < ng64; ++g64) {
            uint32_t* sB32 = reinterpret_cast<uint32_t*>(sB);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const sycl::vec<uint32_t, 2> rw = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(qrow + g64 * 64 + c * 8);
                sB32[(c * 4 + 0) * (kXmxLdb / 2) + tid] = fin_i8(rw[0] & 0xFFFFu);
                sB32[(c * 4 + 1) * (kXmxLdb / 2) + tid] = fin_i8(rw[0] >> 16);
                sB32[(c * 4 + 2) * (kXmxLdb / 2) + tid] = fin_i8(rw[1] & 0xFFFFu);
                sB32[(c * 4 + 3) * (kXmxLdb / 2) + tid] = fin_i8(rw[1] >> 16);
            }
            sEff[tid] = (row0 + tid < rows) ? erow[g64] : 0.0f;

            const int kk8 = (tid & 7) * 8;
            for (int qq = 0; qq < 2; ++qq) {
                const int pr = (tid >> 3) + 16 * qq;
                const bool x_ok = pr < nt;
                const float* xp = x + static_cast<size_t>(x_ok ? (tok0 + pr) : tok0) * K + g64 * 64 + kk8;
                float v[8], am = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    v[i] = x_ok ? xp[i] : 0.0f;
                    am = sycl::fmax(am, sycl::fabs(v[i]));
                }
                for (int m = 4; m >= 1; m >>= 1) am = sycl::fmax(am, sycl::permute_group_by_xor(sg, am, static_cast<unsigned>(m)));
                int e = static_cast<int>((sycl::bit_cast<uint32_t>(am) >> 23) & 255u) - 127;
                e = sycl::max(e, -100);
                const float sc  = sycl::bit_cast<float>(static_cast<uint32_t>(127 + 10 - e) << 23);
                const float isc = sycl::bit_cast<float>(static_cast<uint32_t>(127 + e - 10) << 23);
                if ((tid & 7) == 0) sIsc[pr] = isc;
                uint32_t* xh32 = reinterpret_cast<uint32_t*>(sXh) + (pr * kXmxXld + kk8) / 2;
                for (int i = 0; i < 4; ++i) {
                    const uint16_t h0 = sy::f2h(v[2 * i] * sc);
                    const uint16_t h1 = sy::f2h(v[2 * i + 1] * sc);
                    xh32[i] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                }
            }
            sycl::group_barrier(it.get_group());

            jm::joint_matrix_fill(sg, c0, 0.0f);
            jm::joint_matrix_fill(sg, c1, 0.0f);
            jm::joint_matrix_fill(sg, c2, 0.0f);
            jm::joint_matrix_fill(sg, c3, 0.0f);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                jm::joint_matrix_load(sg, bm, pB + ks * 8 * kXmxLdb + rbase * 2, kXmxLdb);
                jm::joint_matrix_load(sg, a0, pH + ks * 16, kXmxXld);
                jm::joint_matrix_load(sg, a1, pH + 8 * kXmxXld + ks * 16, kXmxXld);
                jm::joint_matrix_load(sg, a2, pH + 16 * kXmxXld + ks * 16, kXmxXld);
                jm::joint_matrix_load(sg, a3, pH + 24 * kXmxXld + ks * 16, kXmxXld);
                jm::joint_matrix_mad(sg, c0, a0, bm, c0);
                jm::joint_matrix_mad(sg, c1, a1, bm, c1);
                jm::joint_matrix_mad(sg, c2, a2, bm, c2);
                jm::joint_matrix_mad(sg, c3, a3, bm, c3);
            }
            const float eff = sEff[rbase + lane];
            int ia = 0;
            jm::joint_matrix_apply(sg, t0, c0, [&](float& t, float& c) { t += (eff * sIsc[ia]) * c; ++ia; });
            ia = 8;
            jm::joint_matrix_apply(sg, t1, c1, [&](float& t, float& c) { t += (eff * sIsc[ia]) * c; ++ia; });
            ia = 16;
            jm::joint_matrix_apply(sg, t2, c2, [&](float& t, float& c) { t += (eff * sIsc[ia]) * c; ++ia; });
            ia = 24;
            jm::joint_matrix_apply(sg, t3, c3, [&](float& t, float& c) { t += (eff * sIsc[ia]) * c; ++ia; });
            sycl::group_barrier(it.get_group());
        }
        jm::joint_matrix_store(sg, t0, pC, 16, jm::layout::row_major);
        jm::joint_matrix_store(sg, t1, pC + 8 * 16, 16, jm::layout::row_major);
        jm::joint_matrix_store(sg, t2, pC + 16 * 16, 16, jm::layout::row_major);
        jm::joint_matrix_store(sg, t3, pC + 24 * 16, 16, jm::layout::row_major);
    }
    sycl::group_barrier(sg);
    const int row = row0 + rbase + lane;
    if (row < rows) {
        for (int m = 0; m < TN; ++m)
            if (m < nt) out[static_cast<size_t>(tok0 + m) * out_stride + row] = sCs[m * 16 + lane];
    }
#else
    (void)it; (void)p; (void)q; (void)ep; (void)rows; (void)K; (void)x; (void)N; (void)out; (void)out_stride; (void)gx;
#endif
}

template <int TN>
void launch_s8p_xmx_tn(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    const int gx = (rows + kXmxBmr - 1) / kXmxBmr;
    const int ntt = (N + TN - 1) / TN;
    const size_t smem = static_cast<size_t>(32) * kXmxLdb * 2 + static_cast<size_t>(TN) * kXmxXld * 2 + 32 * 4 + kXmxBmr * 4 + 64;
    sycl::queue& sq = strata::sy::queue_of(s);
    sq.submit([&](sycl::handler& h) {
        sycl::local_accessor<char, 1> lm(sycl::range<1>(smem), h);
        const size_t total = static_cast<size_t>(gx) * ntt * kXmxWg;
        h.parallel_for(
            sycl::nd_range<1>(total, kXmxWg),
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                char* p = lm.get_multi_ptr<sycl::access::decorated::no>().get();
                s8p_xmx_tn_body<TN>(it, p, q, ep, rows, K, x, N, out, out_stride, gx);
            });
    });
}

}  // namespace

bool gemm_s8p_xmx(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    static const int en = std::getenv("STRATA_Q4_TRUNK_1PASS") ? std::atoi(std::getenv("STRATA_Q4_TRUNK_1PASS")) : 1;
    if (!en || !q || !ep || N < 16 || (K & 63) != 0) return false;
#if Q4_HAVE_JM
    if (!L::moe_is_xe2(s)) return false;
    const int gx = (rows + kXmxBmr - 1) / kXmxBmr;
    const bool big = (N >= 24);
    const int ntt = (N + (big ? 32 : 16) - 1) / (big ? 32 : 16);
    if (gx * ntt < 8) return false;
    if (big) launch_s8p_xmx_tn<32>(q, ep, rows, K, x, N, out, out_stride, s);
    else launch_s8p_xmx_tn<16>(q, ep, rows, K, x, N, out, out_stride, s);
    return true;
#else
    (void)rows; (void)x; (void)out; (void)out_stride; (void)s;
    return false;
#endif
}

// ================================================================================================ BF16 GEMV (MTP Drafter)
template <int NT>
void launch_gemv_bf16_nt(const uint16_t* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    const int gx = (rows + 3) / 4, gy = (N + NT - 1) / NT;
    sy::launch(s, gx * gy, 128, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, by = b.bid() / gx;
        const int row = bx * 4 + b.warp();
        if (row >= rows) return;
        const int lane = b.lane(), t0 = by * NT;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        const uint16_t* wr = W + static_cast<size_t>(row) * K;
        for (int i = lane; i < (K >> 2); i += 32) {
            const sycl::vec<uint32_t, 2> u = *reinterpret_cast<const sycl::vec<uint32_t, 2>*>(wr + 4 * i);
            const float w0 = sycl::bit_cast<float>(u[0] << 16);
            const float w1 = sycl::bit_cast<float>(u[0] & 0xFFFF0000u);
            const float w2 = sycl::bit_cast<float>(u[1] << 16);
            const float w3 = sycl::bit_cast<float>(u[1] & 0xFFFF0000u);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t0 + t >= N) break;
                const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(x + static_cast<size_t>(t0 + t) * K + 4 * i);
                acc[t] += w0 * xv.x() + w1 * xv.y() + w2 * xv.z() + w3 * xv.w();
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[t] += b.shfl_xor(acc[t], off);
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t0 + t < N) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
        }
    });
}

void gemv_bf16(const uint16_t* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    if (N <= 0) return;
    if (N == 1) launch_gemv_bf16_nt<1>(W, rows, K, x, N, out, s);
    else if (N <= 4) launch_gemv_bf16_nt<4>(W, rows, K, x, N, out, s);
    else launch_gemv_bf16_nt<8>(W, rows, K, x, N, out, s);
}

// ================================================================================================ PLE / MTP / Loop / Vision Glue
void ple_gate(const float* key_n, const float* q_n, const float* value, int N, int hc, int D, float* gv, cudaStream_t s) {
    if (N <= 0) return;
    sy::launch(s, hc * N, 256, 32 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sh = reinterpret_cast<float*>(smem);
        const int c = b.bid() % hc, t = b.bid() / hc;
        const size_t base = (static_cast<size_t>(t) * hc + c) * D;
        float acc = 0.0f;
        for (int d = b.tid(); d < D; d += b.bdim()) acc += key_n[base + d] * q_n[base + d];
        acc = block_sum(b, acc, sh);
        float gate = acc / sycl::sqrt(static_cast<float>(D));
        const float sgn = gate > 0.0f ? 1.0f : (gate < 0.0f ? -1.0f : 0.0f);
        gate = sycl::sqrt(sycl::fmax(sycl::fabs(gate), 1e-6f)) * sgn;
        const float sg = sigmoidf_(gate);
        for (int d = b.tid(); d < D; d += b.bdim()) gv[base + d] = sg * value[static_cast<size_t>(t) * D + d];
    });
}

void ple_conv_add(float* h, const float* gv, const float* gvn, const float* w, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s) {
    if (N <= 0) return;
    const int H = (K - 1) * dil;
    const int gx = (ch + 255) / 256;
    sy::launch(s, gx * N, 256, 0, [=](sy::Blk b, char*) {
        const int c = (b.bid() % gx) * b.bdim() + b.tid(), t = b.bid() / gx;
        if (c >= ch) return;
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            const int src = t - (K - 1 - j) * dil;
            const float x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
            acc += w[static_cast<size_t>(c) * K + j] * x;
        }
        const size_t at = static_cast<size_t>(t) * ch + c;
        h[at] += gv[at] + siluf_(acc);
    });
    const int total_h = ch * H;
    sy::launch(s, (total_h + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i >= total_h) return;
        const int c = i / H, k = i % H;
        const int p = N + k - H;
        scratch[i] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
    });
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(total_h) * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void ple_hist_advance(const float* gvn, float* hist, float* scratch, int N, int ch, int K, int dil, cudaStream_t s) {
    if (N <= 0) return;
    const int H = (K - 1) * dil;
    const int total_h = ch * H;
    sy::launch(s, (total_h + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i >= total_h) return;
        const int c = i / H, k = i % H;
        const int p = N + k - H;
        scratch[i] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
    });
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(total_h) * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void rmsnorm_1pw(const float* x, const float* w_raw, int N, int D, float eps, float* y, cudaStream_t s) {
    if (N <= 0) return;
    sy::launch(s, N, 256, 32 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sh = reinterpret_cast<float*>(smem);
        const size_t base = static_cast<size_t>(b.bid()) * D;
        float ss = 0.0f;
        for (int d = b.tid(); d < D; d += b.bdim()) {
            const float v = x[base + d];
            ss += v * v;
        }
        ss = block_sum(b, ss, sh);
        const float r = sycl::rsqrt(ss / static_cast<float>(D) + eps);
        for (int d = b.tid(); d < D; d += b.bdim()) y[base + d] = x[base + d] * r * (1.0f + w_raw[d]);
    });
}

void mtp_add_emb(float* r_m, const float* e2, int N, int hc, int D, cudaStream_t s) {
    const int total = N * hc * D;
    if (total <= 0) return;
    sy::launch(s, (total + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i >= total) return;
        const int t = i / (hc * D), d = i % D;
        r_m[i] += e2[static_cast<size_t>(t) * D + d];
    });
}

void swiglu_f32(const float* g, const float* u, int total, float* out, cudaStream_t s) {
    if (total <= 0) return;
    sy::launch(s, (total + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i < total) out[i] = siluf_(g[i]) * u[i];
    });
}

void argmax_rows(const float* logits, int N, int V, int* out_ids, cudaStream_t s) {
    if (N <= 0) return;
    sy::launch(s, N, 256, 64 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sv = reinterpret_cast<float*>(smem);
        int* si = reinterpret_cast<int*>(sv + 32);
        const float* row = logits + static_cast<size_t>(b.bid()) * V;
        constexpr float kNegInf = -std::numeric_limits<float>::infinity();
        float mv = kNegInf;
        int mi = 0x7fffffff;
        for (int i = b.tid(); i < V; i += b.bdim()) {
            const float v = row[i];
            if (v > mv || (v == mv && i < mi)) { mv = v; mi = i; }
        }
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = b.shfl_xor(mv, off);
            const int oi = b.shfl_xor(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if ((b.tid() & 31) == 0) { sv[b.tid() >> 5] = mv; si[b.tid() >> 5] = mi; }
        b.sync();
        if (b.tid() == 0) {
            const int nw = b.bdim() >> 5;
            mv = kNegInf; mi = 0x7fffffff;
            for (int w = 0; w < nw; ++w) {
                if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) { mv = sv[w]; mi = si[w]; }
            }
            out_ids[b.bid()] = mi;
        }
    });
}

void loop_delta_rmsnorm(const float* r_exit, const float* r_entry, const float* w_raw, int N, int HD, float eps, float* dn, cudaStream_t s) {
    if (N <= 0) return;
    sy::launch(s, N, 256, 32 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* sh = reinterpret_cast<float*>(smem);
        const size_t base = static_cast<size_t>(b.bid()) * HD;
        float ss = 0.0f;
        for (int d = b.tid(); d < HD; d += b.bdim()) {
            const float diff = r_exit[base + d] - r_entry[base + d];
            ss += diff * diff;
        }
        ss = block_sum(b, ss, sh);
        const float r = sycl::rsqrt(ss / static_cast<float>(HD) + eps);
        for (int d = b.tid(); d < HD; d += b.bdim()) {
            dn[base + d] = (r_exit[base + d] - r_entry[base + d]) * r * (1.0f + w_raw[d]);
        }
    });
}

void loop_silu(float* x, int total, cudaStream_t s) {
    if (total <= 0) return;
    sy::launch(s, (total + 255) / 256, 256, 0, [=](sy::Blk b, char*) {
        const int i = b.bid() * b.bdim() + b.tid();
        if (i < total) x[i] = siluf_(x[i]);
    });
}

void loop_gate_add(const float* r_entry, const float* upd, const float* gate_w, int N, int HD, float* r_mixed, cudaStream_t s) {
    const size_t total = static_cast<size_t>(N) * HD;
    if (!total) return;
    sy::launch(s, static_cast<int>((total + 255) / 256), 256, 0, [=](sy::Blk b, char*) {
        const size_t i = static_cast<size_t>(b.bid()) * b.bdim() + b.tid();
        if (i >= total) return;
        const int d = static_cast<int>(i % HD);
        r_mixed[i] = r_entry[i] + sigmoidf_(gate_w[d]) * upd[i];
    });
}

void loop_scale_add(float* y, const float* dy, const float* d_omega, float fixed_scale, int N, int D, cudaStream_t s) {
    const size_t total = static_cast<size_t>(N) * D;
    if (!total) return;
    sy::launch(s, static_cast<int>((total + 255) / 256), 256, 0, [=](sy::Blk b, char*) {
        const size_t i = static_cast<size_t>(b.bid()) * b.bdim() + b.tid();
        if (i >= total) return;
        const size_t t = i / D;
        const float om = d_omega ? d_omega[t] : 1.0f;
        y[i] += dy[i] * (fixed_scale * om);
    });
}

void bias_gelu_erf(float* x, const float* b, int N, int D, cudaStream_t s) {
    const size_t total = static_cast<size_t>(N) * D;
    if (!total) return;
    sy::launch(s, static_cast<int>((total + 255) / 256), 256, 0, [=](sy::Blk bk, char*) {
        const size_t i = static_cast<size_t>(bk.bid()) * bk.bdim() + bk.tid();
        if (i >= total) return;
        const float v = x[i] + b[i % D];
        x[i] = 0.5f * v * (1.0f + sycl::erf(v * 0.7071067811865476f));
    });
}

void bias_add(float* x, const float* b, int N, int D, cudaStream_t s) {
    const size_t total = static_cast<size_t>(N) * D;
    if (!total) return;
    sy::launch(s, static_cast<int>((total + 255) / 256), 256, 0, [=](sy::Blk bk, char*) {
        const size_t i = static_cast<size_t>(bk.bid()) * bk.bdim() + bk.tid();
        if (i < total) x[i] += b[i % D];
    });
}

void df2_capture_tap(const float* x, float* taps_out, int N, int D, int n_taps, int tap_slot, cudaStream_t s) {
    if (N <= 0 || D <= 0) return;
    const int d4 = D >> 2;
    const int total = N * d4;
    sy::launch(s, (total + 255) / 256, 256, 0, [=](sy::Blk bk, char*) {
        const int idx = bk.bid() * bk.bdim() + bk.tid();
        if (idx >= total) return;
        const int row = idx / d4, i4 = idx % d4;
        const sycl::float4 v = reinterpret_cast<const sycl::float4*>(x + static_cast<size_t>(row) * D)[i4];
        reinterpret_cast<sycl::float4*>(taps_out + (static_cast<size_t>(row) * n_taps + tap_slot) * D)[i4] = v;
    });
}

// ================================================================================================ GPU 27L ViT Encoder (Gate G8)
namespace {

constexpr int kVitBM = 64, kVitBN = 64, kVitBK = 16;
constexpr int kVitAQ = 8, kVitAK = 64, kVitAHD = 72;
constexpr int kVitMlpRows = 4096;

void vit_gemm(cudaStream_t s, int M, int N, int K, const float* A, int lda, const uint16_t* Wp, int ldw, const float* bias, float* C, int ldc, bool add) {
    const int gx = (N + kVitBN - 1) / kVitBN, gy = (M + kVitBM - 1) / kVitBM;
    const size_t smem = sizeof(float) * kVitBK * (kVitBM + 4) * 2;
    sy::launch(s, gx * gy, 256, smem, [=](sy::Blk b, char* sm) {
        float(*As)[kVitBM + 4] = reinterpret_cast<float(*)[kVitBM + 4]>(sm);
        float(*Bs)[kVitBN + 4] = reinterpret_cast<float(*)[kVitBN + 4]>(sm + sizeof(float) * kVitBK * (kVitBM + 4));
        const int tid = b.tid(), tx = tid & 15, ty = tid >> 4;
        const int n0 = (b.bid() % gx) * kVitBN, m0 = (b.bid() / gx) * kVitBM;
        const int lrow = tid >> 2, lk = (tid & 3) * 4;
        float acc[4][4] = {};
        for (int k0 = 0; k0 < K; k0 += kVitBK) {
            float a[4] = {0.f, 0.f, 0.f, 0.f}, w[4] = {0.f, 0.f, 0.f, 0.f};
            if (m0 + lrow < M && k0 + lk < K) {
                const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(A + static_cast<size_t>(m0 + lrow) * lda + k0 + lk);
                a[0] = v.x(); a[1] = v.y(); a[2] = v.z(); a[3] = v.w();
            }
            if (n0 + lrow < N && k0 + lk < K) {
                const uint16_t* p = Wp + static_cast<size_t>(n0 + lrow) * ldw + k0 + lk;
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(p), u1 = *reinterpret_cast<const uint32_t*>(p + 2);
                w[0] = sycl::bit_cast<float>(u0 << 16); w[1] = sycl::bit_cast<float>(u0 & 0xFFFF0000u);
                w[2] = sycl::bit_cast<float>(u1 << 16); w[3] = sycl::bit_cast<float>(u1 & 0xFFFF0000u);
            }
            for (int i = 0; i < 4; ++i) { As[lk + i][lrow] = a[i]; Bs[lk + i][lrow] = w[i]; }
            b.sync();
#pragma unroll
            for (int kk = 0; kk < kVitBK; ++kk) {
                const sycl::float4 av = *reinterpret_cast<const sycl::float4*>(&As[kk][ty * 4]);
                const sycl::float4 bv = *reinterpret_cast<const sycl::float4*>(&Bs[kk][tx * 4]);
                const float ar[4] = {av.x(), av.y(), av.z(), av.w()}, br[4] = {bv.x(), bv.y(), bv.z(), bv.w()};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] = sycl::fma(ar[i], br[j], acc[i][j]);
            }
            b.sync();
        }
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + ty * 4 + i;
            if (m >= M) continue;
            for (int j = 0; j < 4; ++j) {
                const int n = n0 + tx * 4 + j;
                if (n >= N) continue;
                const float v = acc[i][j] + (bias ? bias[n] : 0.0f);
                float* c = C + static_cast<size_t>(m) * ldc + n;
                *c = add ? *c + v : v;
            }
        }
    });
}

void vit_layernorm(cudaStream_t s, const float* x, const float* w, const float* bb, float* y, int rows, int D, float eps) {
    sy::launch(s, (rows + 7) / 8, 256, 0, [=](sy::Blk b, char*) {
        const int row = b.bid() * 8 + b.warp(), lane = b.lane();
        if (row >= rows) return;
        const float* xr = x + static_cast<size_t>(row) * D;
        float sum = 0.0f;
        for (int i = lane; i < D; i += 32) sum += xr[i];
        for (int o = 16; o > 0; o >>= 1) sum += b.shfl_xor(sum, o);
        const float mu = sum / D;
        float v = 0.0f;
        for (int i = lane; i < D; i += 32) { const float d = xr[i] - mu; v += d * d; }
        for (int o = 16; o > 0; o >>= 1) v += b.shfl_xor(v, o);
        const float inv = 1.0f / sycl::sqrt(v / D + eps);
        float* yr = y + static_cast<size_t>(row) * D;
        for (int i = lane; i < D; i += 32) yr[i] = (xr[i] - mu) * inv * w[i] + bb[i];
    });
}

void vit_gelu(cudaStream_t s, float* x, size_t n, bool erf_form) {
    const int blocks = static_cast<int>(std::min<size_t>(4096, (n + 255) / 256));
    sy::launch(s, blocks, 256, 0, [=](sy::Blk b, char*) {
        for (size_t i = static_cast<size_t>(b.bid()) * 256 + b.tid(); i < n; i += static_cast<size_t>(b.nblk()) * 256) {
            const float v = x[i];
            x[i] = erf_form ? 0.5f * v * (1.0f + sycl::erf(v * 0.7071067811865476f))
                            : 0.5f * v * (1.0f + sycl::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
        }
    });
}

void vit_pos_embed(cudaStream_t s, float* x, const uint16_t* pos, const int* pidx, const float* pw, int S, int D) {
    sy::launch(s, S, 128, 0, [=](sy::Blk b, char*) {
        const int p = b.bid();
        const int i00 = pidx[p * 4], i01 = pidx[p * 4 + 1], i10 = pidx[p * 4 + 2], i11 = pidx[p * 4 + 3];
        const float w00 = pw[p * 4], w01 = pw[p * 4 + 1], w10 = pw[p * 4 + 2], w11 = pw[p * 4 + 3];
        const uint16_t *p00 = pos + static_cast<size_t>(i00) * D, *p01 = pos + static_cast<size_t>(i01) * D,
                       *p10 = pos + static_cast<size_t>(i10) * D, *p11 = pos + static_cast<size_t>(i11) * D;
        for (int i = b.tid(); i < D; i += 128)
            x[static_cast<size_t>(p) * D + i] += bf2f_(p00[i]) * w00 + bf2f_(p01[i]) * w01 + bf2f_(p10[i]) * w10 + bf2f_(p11[i]) * w11;
    });
}

void vit_rope(cudaStream_t s, float* qkv, const int* prow, const int* pcol, const float* cs, const float* sn, int S, int H, int hd, int D) {
    const int half = hd / 2, nf = half / 2;
    sy::launch(s, S, 128, 0, [=](sy::Blk b, char*) {
        const int sp = b.bid();
        for (int idx = b.tid(); idx < 2 * H * half; idx += 128) {
            const int part = idx / (H * half), hh = (idx / half) % H, j = idx % half;
            const int pos = j < nf ? prow[sp] : pcol[sp];
            const int f = j % nf;
            const float co = cs[pos * nf + f], si = sn[pos * nf + f];
            float* v = qkv + static_cast<size_t>(sp) * 3 * D + part * D + hh * hd;
            const float a = v[j], bq = v[j + half];
            v[j] = a * co - bq * si;
            v[j + half] = bq * co + a * si;
        }
    });
}

void vit_attention(cudaStream_t s, const float* qkv, float* out, int S, int H, int D, float scale) {
    const int gx = (S + kVitAQ - 1) / kVitAQ;
    const size_t smem = sizeof(float) * (kVitAQ * kVitAHD + kVitAK * (kVitAHD + 1) + kVitAK * kVitAHD + kVitAQ * kVitAK);
    sy::launch(s, gx * H, 256, smem, [=](sy::Blk b, char* sm) {
        float* qs = reinterpret_cast<float*>(sm);
        float* Ks = qs + kVitAQ * kVitAHD;
        float* Vs = Ks + kVitAK * (kVitAHD + 1);
        float* ps = Vs + kVitAK * kVitAHD;
        const int w = b.warp(), lane = b.lane(), hh = b.bid() / gx, q = (b.bid() % gx) * kVitAQ + w;
        const size_t rs = static_cast<size_t>(3) * D;
        if (q < S)
            for (int d = lane; d < kVitAHD; d += 32) qs[w * kVitAHD + d] = qkv[q * rs + hh * kVitAHD + d];
        float o[3] = {0.f, 0.f, 0.f}, m = -INFINITY, l = 0.f;
        for (int j0 = 0; j0 < S; j0 += kVitAK) {
            b.sync();
            for (int i = b.tid(); i < kVitAK * kVitAHD; i += 256) {
                const int j = i / kVitAHD, d = i % kVitAHD;
                const bool ok = j0 + j < S;
                Ks[j * (kVitAHD + 1) + d] = ok ? qkv[(j0 + j) * rs + D + hh * kVitAHD + d] : 0.f;
                Vs[j * kVitAHD + d] = ok ? qkv[(j0 + j) * rs + 2 * D + hh * kVitAHD + d] : 0.f;
            }
            b.sync();
            if (q < S) {
                float s0 = 0.f, s1 = 0.f;
#pragma unroll 8
                for (int d = 0; d < kVitAHD; ++d) {
                    const float qd = qs[w * kVitAHD + d];
                    s0 = sycl::fma(qd, Ks[lane * (kVitAHD + 1) + d], s0);
                    s1 = sycl::fma(qd, Ks[(lane + 32) * (kVitAHD + 1) + d], s1);
                }
                s0 = (j0 + lane < S) ? s0 * scale : -INFINITY;
                s1 = (j0 + lane + 32 < S) ? s1 * scale : -INFINITY;
                float wmax = sycl::fmax(s0, s1);
                for (int off = 16; off > 0; off >>= 1) wmax = sycl::fmax(wmax, b.shfl_xor(wmax, off));
                const float mn = sycl::fmax(m, wmax);
                const float corr = sycl::exp(m - mn);
                const float p0 = sycl::exp(s0 - mn), p1 = sycl::exp(s1 - mn);
                float psum = p0 + p1;
                for (int off = 16; off > 0; off >>= 1) psum += b.shfl_xor(psum, off);
                l = l * corr + psum;
                m = mn;
                ps[w * kVitAK + lane] = p0;
                ps[w * kVitAK + lane + 32] = p1;
                b.warp_sync();
                o[0] *= corr; o[1] *= corr; o[2] *= corr;
#pragma unroll 8
                for (int j = 0; j < kVitAK; ++j) {
                    const float p = ps[w * kVitAK + j];
                    o[0] = sycl::fma(p, Vs[j * kVitAHD + lane], o[0]);
                    o[1] = sycl::fma(p, Vs[j * kVitAHD + lane + 32], o[1]);
                    if (lane < kVitAHD - 64) o[2] = sycl::fma(p, Vs[j * kVitAHD + lane + 64], o[2]);
                }
                b.warp_sync();
            }
        }
        if (q < S) {
            const float inv = 1.0f / l;
            float* op = out + static_cast<size_t>(q) * D + hh * kVitAHD;
            op[lane] = o[0] * inv;
            op[lane + 32] = o[1] * inv;
            if (lane < kVitAHD - 64) op[lane + 64] = o[2] * inv;
        }
    });
}

}  // namespace

bool vision_gpu_upload(const strata::ling32::VisionWeights& w, const std::vector<float>& fc1_w, const std::vector<float>& fc1_b,
                       const std::vector<float>& fc2_w, const std::vector<float>& fc2_b, int device, Q4VisionGpuArena& out, std::string& err) {
    vision_gpu_free(out, device);
    if (cudaSetDevice(device) != cudaSuccess) { err = "vision_gpu_upload: cudaSetDevice failed"; return false; }

    std::vector<uint16_t> fc1_bf16(fc1_w.size()), fc2_bf16(fc2_w.size());
    for (size_t i = 0; i < fc1_w.size(); ++i) fc1_bf16[i] = f32_to_bf16_host(fc1_w[i]);
    for (size_t i = 0; i < fc2_w.size(); ++i) fc2_bf16[i] = f32_to_bf16_host(fc2_w[i]);

    struct Item { const void* src; size_t bytes; size_t off; };
    std::vector<Item> items;
    size_t total = 0;
    auto add = [&](const void* p, size_t n) {
        const size_t o = total;
        total += (n + 255) & ~size_t(255);
        items.push_back({p, n, o});
        return items.size() - 1;
    };

    const size_t i_pw = add(w.patch_w.data(), w.patch_w.size() * 2);
    const size_t i_pb = add(w.patch_b.data(), w.patch_b.size() * 4);
    const size_t i_ps = add(w.pos.data(), w.pos.size() * 2);
    const size_t i_mw = add(w.merger_w.data(), w.merger_w.size() * 4);
    const size_t i_mb = add(w.merger_b.data(), w.merger_b.size() * 4);
    const size_t i_f1w = add(fc1_bf16.data(), fc1_bf16.size() * 2);
    const size_t i_f1b = add(fc1_b.data(), fc1_b.size() * 4);
    const size_t i_f2w = add(fc2_bf16.data(), fc2_bf16.size() * 2);
    const size_t i_f2b = add(fc2_b.data(), fc2_b.size() * 4);

    struct BI { size_t n1w, n1b, n2w, n2b, qkv_b, proj_b, fc1_b, fc2_b, qkv_w, proj_w, fc1_w, fc2_w; };
    std::vector<BI> bi;
    for (const auto& b : w.blk) {
        bi.push_back({
            add(b.n1w.data(), b.n1w.size() * 4), add(b.n1b.data(), b.n1b.size() * 4),
            add(b.n2w.data(), b.n2w.size() * 4), add(b.n2b.data(), b.n2b.size() * 4),
            add(b.qkv_b.data(), b.qkv_b.size() * 4), add(b.proj_b.data(), b.proj_b.size() * 4),
            add(b.fc1_b.data(), b.fc1_b.size() * 4), add(b.fc2_b.data(), b.fc2_b.size() * 4),
            add(b.qkv_w.data(), b.qkv_w.size() * 2), add(b.proj_w.data(), b.proj_w.size() * 2),
            add(b.fc1_w.data(), b.fc1_w.size() * 2), add(b.fc2_w.data(), b.fc2_w.size() * 2)
        });
    }

    size_t free_b = 0, tot_b = 0;
    cudaMemGetInfo(&free_b, &tot_b);
    if (free_b < total + (1536ull << 20)) {
        err = "vision_gpu_upload: insufficient free VRAM";
        return false;
    }

    uint8_t* arena = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&arena), total) != cudaSuccess) {
        err = "vision_gpu_upload: cudaMalloc failed";
        return false;
    }
    for (const Item& it : items) {
        if (cudaMemcpy(arena + it.off, it.src, it.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(arena);
            err = "vision_gpu_upload: cudaMemcpy failed";
            return false;
        }
    }
    auto P = [&](size_t i) { return arena + items[i].off; };
    out.arena = arena;
    out.bytes = total;
    out.patch_w  = reinterpret_cast<uint16_t*>(P(i_pw));
    out.patch_b  = reinterpret_cast<float*>(P(i_pb));
    out.pos      = reinterpret_cast<uint16_t*>(P(i_ps));
    out.merger_w = reinterpret_cast<float*>(P(i_mw));
    out.merger_b = reinterpret_cast<float*>(P(i_mb));
    out.fc1_w    = reinterpret_cast<uint16_t*>(P(i_f1w));
    out.fc1_b    = reinterpret_cast<float*>(P(i_f1b));
    out.fc2_w    = reinterpret_cast<uint16_t*>(P(i_f2w));
    out.fc2_b    = reinterpret_cast<float*>(P(i_f2b));
    out.blk.clear();
    for (const BI& b : bi) {
        out.blk.push_back({
            reinterpret_cast<float*>(P(b.n1w)), reinterpret_cast<float*>(P(b.n1b)),
            reinterpret_cast<float*>(P(b.n2w)), reinterpret_cast<float*>(P(b.n2b)),
            reinterpret_cast<float*>(P(b.qkv_b)), reinterpret_cast<float*>(P(b.proj_b)),
            reinterpret_cast<float*>(P(b.fc1_b)), reinterpret_cast<float*>(P(b.fc2_b)),
            reinterpret_cast<uint16_t*>(P(b.qkv_w)), reinterpret_cast<uint16_t*>(P(b.proj_w)),
            reinterpret_cast<uint16_t*>(P(b.fc1_w)), reinterpret_cast<uint16_t*>(P(b.fc2_w))
        });
    }
    return true;
}

void vision_gpu_free(Q4VisionGpuArena& a, int device) {
    if (!a.arena) return;
    cudaSetDevice(device);
    cudaDeviceSynchronize();
    cudaFree(a.arena);
    a.arena = nullptr;
    a.bytes = 0;
    a.blk.clear();
}

bool vision_gpu_encode(const strata::ling32::VisionCfg& c, const Q4VisionGpuArena& a, const strata::ling32::PreparedImage& img,
                       int device, std::vector<float>& out_embeds, std::string& err) {
    if (!a.arena) { err = "vision_gpu_encode: GPU weights not uploaded"; return false; }
    if (c.head_dim() != kVitAHD || c.hidden % 4 || c.ffn % 4 || img.gh % c.merge || img.gw % c.merge || img.pix.empty()) {
        err = "vision_gpu_encode: unsupported geometry";
        return false;
    }
    if (cudaSetDevice(device) != cudaSuccess) { err = "vision_gpu_encode: cudaSetDevice failed"; return false; }

    const int S = img.gh * img.gw, D = c.hidden, F = c.ffn, H = c.heads, PV = c.patch_vals();
    const int T = S / (c.merge * c.merge), MD = c.merged_dim(), O = c.out_dim, M2 = c.merge, gh = img.gh, gw = img.gw;
    const size_t n_x = static_cast<size_t>(S) * D, n_qkv = static_cast<size_t>(S) * 3 * D;
    const size_t n_mlp = static_cast<size_t>(std::min(S, kVitMlpRows)) * F;
    const size_t n_mid = static_cast<size_t>(T) * MD, n_out = static_cast<size_t>(T) * O;
    const int np = std::max(gh, gw), nf = kVitAHD / 4;
    const size_t extra = static_cast<size_t>(S) * (2 * 4 + 4 * 4 + 4 * 4) + static_cast<size_t>(np) * nf * 8;
    const size_t total_f = n_x * 3 + n_qkv + n_mlp + n_mid + n_out;

    float* buf = nullptr;
    char* aux = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&buf), total_f * 4) != cudaSuccess) { err = "vision_gpu_encode: cudaMalloc buf failed"; return false; }
    if (cudaMalloc(reinterpret_cast<void**>(&aux), extra) != cudaSuccess) { cudaFree(buf); err = "vision_gpu_encode: cudaMalloc aux failed"; return false; }
    struct Free { float* b; char* a; ~Free() { cudaFree(b); cudaFree(a); } } fr{buf, aux};

    float *x = buf, *h = x + n_x, *att = h + n_x, *qkv = att + n_x, *mlp = qkv + n_qkv, *mid = mlp + n_mlp, *dout = mid + n_mid;
    float* pix = qkv;
    int* prow = reinterpret_cast<int*>(aux);
    int* pcol = prow + S;
    int* pidx = pcol + S;
    float* pw = reinterpret_cast<float*>(pidx + static_cast<size_t>(S) * 4);
    float* cs = pw + static_cast<size_t>(S) * 4;
    float* sn = cs + static_cast<size_t>(np) * nf;

    {
        std::vector<int> hr(static_cast<size_t>(S)), hc(static_cast<size_t>(S)), hi4(static_cast<size_t>(S) * 4);
        std::vector<float> hw4(static_cast<size_t>(S) * 4), hcs(static_cast<size_t>(np) * nf), hsn(static_cast<size_t>(np) * nf);
        const int side = c.pos_side;
        auto lin = [&](int i, int n, double& idx, int& fl, int& ce, double& d) {
            idx = n > 1 ? i * (static_cast<double>(side - 1) / (n - 1)) : 0.0;
            fl = static_cast<int>(idx);
            ce = std::min(fl + 1, side - 1);
            d = idx - fl;
        };
        for (int br = 0; br < gh / M2; ++br)
            for (int bc = 0; bc < gw / M2; ++bc)
                for (int dy = 0; dy < M2; ++dy)
                    for (int dx = 0; dx < M2; ++dx) {
                        const size_t i = ((static_cast<size_t>(br) * (gw / M2) + bc) * M2 + dy) * M2 + dx;
                        const int row = br * M2 + dy, col = bc * M2 + dx;
                        hr[i] = row; hc[i] = col;
                        double hiv, wiv, dh, dw;
                        int hf, hcc, wf, wc;
                        lin(row, gh, hiv, hf, hcc, dh);
                        lin(col, gw, wiv, wf, wc, dw);
                        hi4[i * 4 + 0] = hf * side + wf;
                        hi4[i * 4 + 1] = hf * side + wc;
                        hi4[i * 4 + 2] = hcc * side + wf;
                        hi4[i * 4 + 3] = hcc * side + wc;
                        hw4[i * 4 + 0] = static_cast<float>(1.0 - dh - (dw - dh * dw));
                        hw4[i * 4 + 1] = static_cast<float>(dw - dh * dw);
                        hw4[i * 4 + 2] = static_cast<float>(dh - dh * dw);
                        hw4[i * 4 + 3] = static_cast<float>(dh * dw);
                    }
        const int half = kVitAHD / 2;
        for (int p = 0; p < np; ++p)
            for (int f = 0; f < nf; ++f) {
                const double inv = 1.0 / std::pow(10000.0, static_cast<double>(2 * f) / half);
                hcs[static_cast<size_t>(p) * nf + f] = static_cast<float>(std::cos(p * inv));
                hsn[static_cast<size_t>(p) * nf + f] = static_cast<float>(std::sin(p * inv));
            }
        cudaMemcpy(prow, hr.data(), static_cast<size_t>(S) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(pcol, hc.data(), static_cast<size_t>(S) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(pidx, hi4.data(), hi4.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(pw, hw4.data(), hw4.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(cs, hcs.data(), hcs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(sn, hsn.data(), hsn.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(pix, img.pix.data(), static_cast<size_t>(S) * PV * 4, cudaMemcpyHostToDevice);
    }

    cudaStream_t s = nullptr;
    vit_gemm(s, S, D, PV, pix, PV, a.patch_w, PV, a.patch_b, x, D, false);
    vit_pos_embed(s, x, a.pos, pidx, pw, S, D);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kVitAHD));
    for (int il = 0; il < c.depth; ++il) {
        const auto& B = a.blk[static_cast<size_t>(il)];
        vit_layernorm(s, x, B.n1w, B.n1b, h, S, D, c.eps);
        vit_gemm(s, S, 3 * D, D, h, D, B.qkv_w, D, B.qkv_b, qkv, 3 * D, false);
        vit_rope(s, qkv, prow, pcol, cs, sn, S, H, kVitAHD, D);
        vit_attention(s, qkv, att, S, H, D, scale);
        vit_gemm(s, S, D, D, att, D, B.proj_w, D, B.proj_b, x, D, true);
        vit_layernorm(s, x, B.n2w, B.n2b, h, S, D, c.eps);
        for (int r0 = 0; r0 < S; r0 += kVitMlpRows) {
            const int rn = std::min(kVitMlpRows, S - r0);
            vit_gemm(s, rn, F, D, h + static_cast<size_t>(r0) * D, D, B.fc1_w, D, B.fc1_b, mlp, F, false);
            vit_gelu(s, mlp, static_cast<size_t>(rn) * F, false);
            vit_gemm(s, rn, D, F, mlp, F, B.fc2_w, F, B.fc2_b, x + static_cast<size_t>(r0) * D, D, true);
        }
    }
    vit_layernorm(s, x, a.merger_w, a.merger_b, h, S, D, c.eps);
    vit_gemm(s, T, MD, MD, h, MD, a.fc1_w, MD, a.fc1_b, mid, MD, false);
    vit_gelu(s, mid, n_mid, true);
    vit_gemm(s, T, O, MD, mid, MD, a.fc2_w, MD, a.fc2_b, dout, O, false);

    out_embeds.resize(n_out);
    cudaMemcpy(out_embeds.data(), dout, n_out * 4, cudaMemcpyDeviceToHost);
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "vision_gpu_encode: sync failed"; return false; }
    return true;
}

}  // namespace strata::q4lite::gpu
