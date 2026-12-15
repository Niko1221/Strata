#pragma once
#include <sycl/sycl.hpp>
#include "strata/kprof.hpp"
#include "strata/core/geometry.hpp"
namespace strata::prefill::bmg_gdn_residual {
constexpr int N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc;
constexpr int K_STEPS = N / 256;
inline uint16_t bf(float v) {
    auto u = sycl::bit_cast<uint32_t>(v);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
struct Q4sCombine {
    const float* rows;
    const int32_t* slots;
    const float* weights;
    const float* shared;
    const float* gate;
};

// Consume routed rows in rank order, once per token, before the four HC
// streams read the result in local memory.
template<bool Half>
inline sycl::float4 routed_mix4(const Q4sCombine& input, size_t token, int col) {
    sycl::float4 mix(0.f);
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        const size_t i = token * 8 + rank;
        const size_t row = input.slots[i];
        sycl::float4 x;
        if constexpr (Half)
            x = reinterpret_cast<const sycl::half4*>(input.rows)[(row * N + col) / 4].convert<float>();
        else
            x = *reinterpret_cast<const sycl::float4*>(input.rows + row * N + col);
        mix = sycl::fma(sycl::float4(input.weights[i]), x, mix);
    }
    const auto sh = *reinterpret_cast<const sycl::float4*>(input.shared + token * N + col);
    return sycl::fma(sh, sycl::float4(1.f / (1.f + sycl::native::exp(-input.gate[token]))), mix);
}

inline void combine_half(sycl::queue& q, Q4sCombine input, float* out, int rows) {
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->parallel_for(
        sycl::range<1>{size_t(rows) * (N / 4)}, [=](sycl::id<1> ix) {
            const size_t i = ix[0];
            reinterpret_cast<sycl::float4*>(out)[i] = routed_mix4<true>(input, i / (N / 4), int(i % (N / 4)) * 4);
        });
}

// Each work-item handles two original channels. Fold the same eight warp sums
// in the same FP32 order as gr_write_norm_rs_kernel.
template <bool Combine = false, bool Half = false>
inline void write_norm(sycl::queue &q, float *r, const float *bo, const float *inj, int stride, const float *weight,
                       float eps, float *rs, uint16_t *hi, uint16_t *lo, int rows, int image_stride,
                       Q4sCombine input = {}) {
    static_assert(!Combine || (HC == 4 && N == 2048));
    constexpr int F = 2, SG = 16, threads = 256 / F;
    constexpr int group_size = Combine ? threads * HC : threads;
    strata::kprof::kp(q, __FILE__, Combine ? "q4s_combine_write_norm" : __func__, __LINE__)->submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float, 1> sums(Combine ? 8 * HC : 8, cgh);
        sycl::local_accessor<sycl::float4, 1> mix;
        if constexpr (Combine) mix = sycl::local_accessor<sycl::float4, 1>(N / 4, cgh);
        cgh.parallel_for(sycl::nd_range<1>{size_t(rows) * HC * threads, group_size},
                         [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                             const int tid = it.get_local_id(0);
                             const int group = it.get_group(0);
                             const int row = Combine ? group * HC + tid / threads : group;
                             const int t = row / HC, c = row % HC, id = tid % threads;
                             const int off_c = Combine ? c * 8 : 0;
                             if constexpr (Combine) {
                                 mix[tid] = routed_mix4<Half>(input, t, tid * 4);
                                 it.barrier(sycl::access::fence_space::local_space);
                             }
                             auto sg = it.get_sub_group();
                             float sc = 2.f * (1.f / (1.f + sycl::native::exp(-inj[t * stride + c] / float(HC))));
                             using Vec = sycl::vec<float, F>;
                             Vec v[K_STEPS];
                             Vec ss(0.f);
#pragma unroll
                             for (int k = 0; k < K_STEPS; ++k) {
                                 int d = 256 * k + id * F;
                                 Vec b;
                                 if constexpr (Combine) {
                                     const auto tmp = mix[d / 4];
                                     b = Vec(tmp[d % 4], tmp[d % 4 + 1]);
                                 } else {
                                     b = *reinterpret_cast<const Vec *>(bo + t * N + d);
                                 }
                                 auto *dest = reinterpret_cast<Vec *>(r + row * N + d);
                                 Vec x = sycl::fma(b, Vec(sc), *dest);
                                 *dest = x;
                                 v[k] = x;
#pragma unroll
                                 for (int j = 0; j < F; ++j)
                                     ss[j] += x[j] * x[j];
                             }
#pragma unroll
                             for (int off = 16 / F; off; off /= 2)
#pragma unroll
                                 for (int j = 0; j < F; ++j)
                                     ss[j] += sycl::permute_group_by_xor(sg, float(ss[j]), off);
#pragma unroll
                             for (int off = F / 2; off; off /= 2)
#pragma unroll
                                 for (int j = 0; j < off; ++j)
                                     ss[j] += ss[j + off];
                             if ((id * F) % 32 == 0)
                                 sums[off_c + id * F / 32] = ss[0];
                             it.barrier(sycl::access::fence_space::local_space);
                             int lane = sg.get_local_linear_id();
                             float part = lane < 8 ? sums[off_c + lane] : 0.f;
#pragma unroll
                             for (int off = 4; off; off /= 2)
                                 part += sycl::permute_group_by_xor(sg, part, off);
                             float inv = sycl::rsqrt(sycl::group_broadcast(sg, part, 0) / float(N) + eps);
                             if (id == 0)
                                 rs[row] = inv;
#pragma unroll
                             for (int k = 0; k < K_STEPS; ++k) {
                                 int d = k * 256 + id * F;
                                 Vec x = v[k] * inv * (*reinterpret_cast<const Vec *>(weight + c * N + d));
                                 sycl::vec<uint16_t, F> upper, lower;
#pragma unroll
                                 for (int j = 0; j < F; ++j) {
                                     upper[j] = bf(x[j]);
                                     if (lo)
                                         lower[j] = bf(x[j] - sycl::bit_cast<float>(uint32_t(upper[j]) << 16));
                                 }
                                 size_t o = size_t(t) * image_stride + c * N + d;
                                 *reinterpret_cast<sycl::vec<uint16_t, F> *>(hi + o) = upper;
                                 if (lo)
                                     *reinterpret_cast<sycl::vec<uint16_t, F> *>(lo + o) = lower;
                             }
                         });
    });
}
} // namespace strata::prefill::bmg_gdn_residual
