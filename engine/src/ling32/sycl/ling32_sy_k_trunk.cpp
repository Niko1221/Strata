// src/ling32/sycl/ling32_sy_k_trunk.cpp - the trunk kernels of ling32_kernels.cu on SYCL: Q8_1 / FWHT activation quantisers, the S_K GEMV (4 / 5 / 6 / 8-bit, Q8 or float activations),
// float GEMV (routers), RMSNorm, S8_K embedding.  Same work split and summation order as the CUDA kernels (one warp = one weight row, 16 weights per lane-step, xor-butterfly sum).
// Not here (stubs stay in ling32_sy_todo.cpp): the packed-S8 decode GEMV (repack_s8 / gemv_s8p*, the engine switches opt.s8_packed off on SYCL) and gemm_sk_tc (forwarded to the float GEMV).
#include "ling32_sy.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {
namespace {

// ---------------------------------------------------------------------------------------------- activation quantisers
template <bool FWHT>
void launch_quant(const float* x, Q8Blk* out, int n128, cudaStream_t s) {
    const int blocks = (n128 + 3) / 4;
    sy::launch(s, blocks, 128, 0, [=](sy::Blk b, char*) {
        const int blk = b.bid() * (b.bdim() >> 5) + b.warp();
        const int lane = b.lane();
        if (blk >= n128) return;
        const float* p = x + static_cast<size_t>(blk) * 128 + lane * 4;
        float v[4] = {p[0], p[1], p[2], p[3]};
        if (FWHT) sy::fwht128_warp(b, v);
        sy::q8_store_warp(b, v, out + static_cast<size_t>(blk) * 2);
    });
}

// ---------------------------------------------------------------------------------------------- S_K GEMV
template <int CODE, int NT, bool Q8>
void launch_gemv_nt(const uint8_t* W, int rows, int K, const void* act, int N, float* out, int out_stride, int accumulate, cudaStream_t s) {
    const int gx = (rows + 3) / 4, gy = (N + NT - 1) / NT;
    sy::launch(s, gx * gy, 128, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, by = b.bid() / gx;
        const int row = bx * 4 + b.warp();
        if (row >= rows) return;   // uniform over the warp
        const int lane = b.lane(), t0 = by * NT, nsb = K >> 8;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        sy::row_dot<CODE, NT, Q8>(W + static_cast<size_t>(row) * nsb * sy::Sk<CODE>::kBytes, nsb, act, K, N, t0, lane, acc);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[t] += b.shfl_xor(acc[t], off);
        }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t0 + t < N) {
                    float* o = out + static_cast<size_t>(t0 + t) * out_stride + row;
                    *o = accumulate ? *o + acc[t] : acc[t];
                }
        }
    });
}
template <int CODE, int NT>
void launch_gemv_q(const uint8_t* W, int rows, int K, const void* act, bool q8, int N, float* out, int out_stride, int accumulate, cudaStream_t s) {
    if (q8) launch_gemv_nt<CODE, NT, true>(W, rows, K, act, N, out, out_stride, accumulate, s);
    else launch_gemv_nt<CODE, NT, false>(W, rows, K, act, N, out, out_stride, accumulate, s);
}
template <int CODE>
void launch_gemv_code(const uint8_t* W, int rows, int K, const void* act, bool q8, int N, float* out, int out_stride, int accumulate, cudaStream_t s) {
    if (N <= 1) launch_gemv_q<CODE, 1>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
    else if (N <= 4) launch_gemv_q<CODE, 4>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
    else if (N <= 8) launch_gemv_q<CODE, 8>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
    else launch_gemv_q<CODE, 16>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
}

// ---------------------------------------------------------------------------------------------- float GEMV (routers, b_proj, g_proj)
template <int NT>
void launch_gemv_f32(const float* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    const int gx = (rows + 3) / 4, gy = (N + NT - 1) / NT;
    sy::launch(s, gx * gy, 128, 0, [=](sy::Blk b, char*) {
        const int bx = b.bid() % gx, by = b.bid() / gx;
        const int row = bx * 4 + b.warp();
        if (row >= rows) return;
        const int lane = b.lane(), t0 = by * NT;
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        const float* wr = W + static_cast<size_t>(row) * K;
        for (int i = lane; i < (K >> 2); i += 32) {
            const float w0 = wr[4 * i], w1 = wr[4 * i + 1], w2 = wr[4 * i + 2], w3 = wr[4 * i + 3];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t0 + t >= N) break;
                const float* xv = x + static_cast<size_t>(t0 + t) * K + 4 * i;
                acc[t] += w0 * xv[0] + w1 * xv[1] + w2 * xv[2] + w3 * xv[3];
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[t] += b.shfl_xor(acc[t], off);
        }
        if (lane == 0)
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (t0 + t < N) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
    });
}

}  // namespace

void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s) {
    const int n128 = M * (K / 128);
    if (fwht) launch_quant<true>(x, out, n128, s);
    else launch_quant<false>(x, out, n128, s);
}

void fwht128(const float* x, float* y, int M, int K, cudaStream_t s) {
    const int n128 = M * (K / 128);
    sy::launch(s, (n128 + 3) / 4, 128, 0, [=](sy::Blk b, char*) {
        const int blk = b.bid() * (b.bdim() >> 5) + b.warp();
        const int lane = b.lane();
        if (blk >= n128) return;
        const float* p = x + static_cast<size_t>(blk) * 128 + lane * 4;
        float v[4] = {p[0], p[1], p[2], p[3]};
        sy::fwht128_warp(b, v);
        float* q = y + static_cast<size_t>(blk) * 128 + lane * 4;
        q[0] = v[0]; q[1] = v[1]; q[2] = v[2]; q[3] = v[3];
    });
}

void gemv_sk(const uint8_t* W, int code, int rows, int K, const void* act, bool act_q8, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    switch (code) {
    case 2: launch_gemv_code<2>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 3: launch_gemv_code<3>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 4: launch_gemv_code<4>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 5: launch_gemv_code<5>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 6: launch_gemv_code<6>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 8: launch_gemv_code<8>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    default: std::fprintf(stderr, "ling32: gemv_sk: unknown S_K code %d\n", code); std::abort();
    }
}

// the tensor-core GEMM of the CUDA build: here the float GEMV (same results up to rounding; the XMX version is a later step)
void gemm_sk_tc(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    gemv_sk(W, code, rows, K, x, false, N, out, out_stride, accumulate, s);
}

void gemv_f32(const float* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    if (N <= 1) launch_gemv_f32<1>(W, rows, K, x, N, out, s);
    else if (N <= 4) launch_gemv_f32<4>(W, rows, K, x, N, out, s);
    else launch_gemv_f32<8>(W, rows, K, x, N, out, s);
}

void rmsnorm(const float* x, const float* gamma, float eps, float* y, int N, int D, cudaStream_t s) {
    sy::launch(s, N, 256, 32 * sizeof(float), [=](sy::Blk b, char* smem) {
        float* part = reinterpret_cast<float*>(smem);
        const float* xr = x + static_cast<size_t>(b.bid()) * D;
        float* yr = y + static_cast<size_t>(b.bid()) * D;
        float ss = 0.0f;
        for (int i = b.tid(); i < D; i += b.bdim()) ss += xr[i] * xr[i];
        for (int off = 16; off >= 1; off >>= 1) ss += b.shfl_xor(ss, off);
        if (b.lane() == 0) part[b.warp()] = ss;
        b.sync();
        if (b.tid() < 32) {
            float v = b.tid() < (b.bdim() >> 5) ? part[b.tid()] : 0.0f;
            for (int off = 16; off >= 1; off >>= 1) v += b.shfl_xor(v, off);
            if (b.tid() == 0) part[0] = v;
        }
        b.sync();
        const float r = 1.0f / sycl::sqrt(part[0] / static_cast<float>(D) + eps);
        for (int i = b.tid(); i < D; i += b.bdim()) yr[i] = xr[i] * r * (gamma ? gamma[i] : 1.0f);
    });
}

void embed_s8k(const uint8_t* W, int D, const int* ids, int N, float* x, cudaStream_t s) {
    sy::launch(s, N, 256, 0, [=](sy::Blk b, char*) {
        const int nsb = D >> 8;
        const uint8_t* row = W + static_cast<size_t>(ids[b.bid()]) * nsb * 262;
        for (int i = b.tid(); i < D; i += b.bdim()) {
            const uint8_t* blk = row + (i >> 8) * 262;
            const float Dh = sy::h2f(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            const float eff = Dh * (static_cast<float>(blk[2 + ((i & 255) >> 6)]) / 255.0f);
            x[static_cast<size_t>(b.bid()) * D + i] = static_cast<float>(static_cast<int8_t>(blk[6 + (i & 255)])) * eff;
        }
    });
}

}  // namespace strata::ling32::gpu
