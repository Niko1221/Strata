#pragma once
#include <sycl/sycl.hpp>
#include "strata/kprof.hpp"
#include "strata/core/geometry.hpp"
namespace strata::prefill::bmg_gdn_residual {
constexpr int HC = strata::core::kCompiledGeometry.hc;
inline uint16_t bf(float v) {
    auto u = sycl::bit_cast<uint32_t>(v);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
struct WriteNorm {
    float* residual;
    const float* inj;
    int64_t inj_stride;
    const float* weight;
    float eps;
    float* scale;
    uint16_t* hi;
    uint16_t* lo;
    int64_t image_stride;
};

inline constexpr int FeaturesPerLane = 2;
inline constexpr int NormThreads = 256 / FeaturesPerLane;
inline constexpr int Subgroup = 16;

// Each work-item handles two original channels. Fold the same eight warp sums
// in the same FP32 order as gr_write_norm_rs_kernel.
template <int N, typename Read>
inline void write_norm_row(sycl::nd_item<1> it, const WriteNorm& out, int64_t t, int c, int id,
                           const sycl::local_accessor<float, 1>& sums, int sum_offset, Read read) {
    static_assert(N % 256 == 0);
    constexpr int F = FeaturesPerLane;
    using Vec = sycl::vec<float, F>;
    const size_t row = size_t(t) * HC + c;
    const auto sg = it.get_sub_group();
    const float sc = 2.f * (1.f / (1.f + sycl::native::exp(-out.inj[t * out.inj_stride + c] / float(HC))));
    Vec v[N / 256];
    Vec ss(0.f);
#pragma unroll
    for (int k = 0; k < N / 256; ++k) {
        const int d = 256 * k + id * F;
        auto* dest = reinterpret_cast<Vec*>(out.residual + row * N + d);
        const Vec x = sycl::fma(read(d), Vec(sc), *dest);
        *dest = x;
        v[k] = x;
#pragma unroll
        for (int j = 0; j < F; ++j) ss[j] += x[j] * x[j];
    }
#pragma unroll
    for (int off = 16 / F; off; off /= 2)
#pragma unroll
        for (int j = 0; j < F; ++j)
            ss[j] += sycl::permute_group_by_xor(sg, float(ss[j]), off);
#pragma unroll
    for (int off = F / 2; off; off /= 2)
#pragma unroll
        for (int j = 0; j < off; ++j) ss[j] += ss[j + off];
    if ((id * F) % 32 == 0) sums[sum_offset + id * F / 32] = ss[0];
    it.barrier(sycl::access::fence_space::local_space);
    const int lane = sg.get_local_linear_id();
    float part = lane < 8 ? sums[sum_offset + lane] : 0.f;
#pragma unroll
    for (int off = 4; off; off /= 2) part += sycl::permute_group_by_xor(sg, part, off);
    const float inv = sycl::rsqrt(sycl::group_broadcast(sg, part, 0) / float(N) + out.eps);
    if (id == 0) out.scale[row] = inv;
#pragma unroll
    for (int k = 0; k < N / 256; ++k) {
        const int d = k * 256 + id * F;
        const Vec x = v[k] * inv * (*reinterpret_cast<const Vec*>(out.weight + c * N + d));
        sycl::vec<uint16_t, F> upper, lower;
#pragma unroll
        for (int j = 0; j < F; ++j) {
            upper[j] = bf(x[j]);
            if (out.lo)
                lower[j] = bf(x[j] - sycl::bit_cast<float>(uint32_t(upper[j]) << 16));
        }
        const size_t o = size_t(t) * out.image_stride + c * N + d;
        *reinterpret_cast<sycl::vec<uint16_t, F>*>(out.hi + o) = upper;
        if (out.lo) *reinterpret_cast<sycl::vec<uint16_t, F>*>(out.lo + o) = lower;
    }
}

template <int N = strata::core::kCompiledGeometry.n_embd>
inline void write_norm(sycl::queue& q, float* r, const float* bo, const float* inj, int64_t stride, const float* weight,
                       float eps, float* rs, uint16_t* hi, uint16_t* lo, int64_t rows, int64_t image_stride) {
    const WriteNorm out{r, inj, stride, weight, eps, rs, hi, lo, image_stride};
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(8, h);
        h.parallel_for(sycl::nd_range<1>{size_t(rows) * HC * NormThreads, NormThreads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(Subgroup)]] {
                const int64_t row = it.get_group(0), t = row / HC;
                const int c = row % HC, id = it.get_local_id(0);
                write_norm_row<N>(it, out, t, c, id, sums, 0, [&](int d) {
                    return *reinterpret_cast<const sycl::float2*>(bo + t * N + d);
                });
            });
    });
}

template <class Row>
inline sycl::float4 routed_mix4(const Row* dm, const int32_t* slots, const float* weights,
                                const float* shared, const float* gate, size_t token, int column) {
    constexpr int Width = 2048, TopK = 8;
    sycl::float4 mix(0.f);
#pragma unroll
    for (int rank = 0; rank < TopK; ++rank) {
        const size_t r = slots[token * TopK + rank];
        const auto values = *reinterpret_cast<const sycl::vec<Row, 4>*>(dm + r * Width + column);
        const sycl::float4 x = values.template convert<float>();
        mix = sycl::fma(sycl::float4(weights[token * TopK + rank]), x, mix);
    }
    const auto sh = *reinterpret_cast<const sycl::float4*>(shared + token * Width + column);
    return sycl::fma(sh, sycl::float4(1.f / (1.f + sycl::native::exp(-gate[token]))), mix);
}

// At a PLE or final-layer boundary there may be no following normalization.
// Widen compact results before weighting, with the same route order as the fused path.
inline void combine_half(sycl::queue& q, const sycl::half* dm, const int32_t* slot, const float* routing_weight,
                         const float* shared, const float* gate, float* out, int64_t rows) {
    constexpr int columns = 2048 / 4;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->parallel_for(
        sycl::range<1>(size_t(rows) * columns), [=](sycl::id<1> id) {
            const auto mix = routed_mix4(dm, slot, routing_weight, shared, gate, id[0] / columns, int(id[0] % columns) * 4);
            reinterpret_cast<sycl::float4*>(out)[id[0]] = mix;
        });
}

// One work-group combines the eight routed rows for a token. Keep the
// combined row in local memory for the four residual streams.
template <class Row>
inline bool combine_write_norm(sycl::queue& q, const Row* dm, const int32_t* slot,
                               const float* routing_weight, const float* shared, const float* gate,
                               int64_t rows, const WriteNorm& out) {
    constexpr int N = 2048, Threads = HC * NormThreads;
    if (out.image_stride % 2 ||
        ((reinterpret_cast<uintptr_t>(dm) | reinterpret_cast<uintptr_t>(shared)) & 15u) ||
        ((reinterpret_cast<uintptr_t>(out.residual) | reinterpret_cast<uintptr_t>(out.weight)) & 7u) ||
        ((reinterpret_cast<uintptr_t>(out.hi) | reinterpret_cast<uintptr_t>(out.lo)) & 3u))
        return false;

    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> bo(N / 4, h);
        sycl::local_accessor<float, 1> sums(HC * 8, h);
        h.parallel_for(sycl::nd_range<1>{size_t(rows) * Threads, Threads},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(Subgroup)]] {
                const int64_t t = it.get_group(0);
                const int tid = it.get_local_id(0);
                const int d = 4 * tid;
                bo[tid] = routed_mix4(dm, slot, routing_weight, shared, gate, t, d);
                it.barrier(sycl::access::fence_space::local_space);

                const int c = tid / NormThreads, id = tid % NormThreads;
                write_norm_row<N>(it, out, t, c, id, sums, c * 8, [&](int col) {
                    const sycl::float4 v = bo[col / 4];
                    return sycl::float2(v[col % 4], v[col % 4 + 1]);
                });
            });
    });
    return true;
}
}  // namespace strata::prefill::bmg_gdn_residual
