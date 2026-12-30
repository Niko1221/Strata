#pragma once
#include "model.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
// DSpark auxiliary MLP and attention projections only. Four-bit signed
// weights and signed bytes for the 16-row query block, scaled in groups
// of 128. Target dense layers and the LM head use their original GGUF data.
namespace strata::minicpmo::draft_op {
struct Projection {
    int* code;
    float* scale;
    int k, cols;
};
inline Projection create(Memory& mem, int k, int n, bool weight = true) {
    return {mem.alloc<int>(size_t(k) * n / (weight ? 8 : 4)), mem.alloc<float>(size_t(k / 128) * n), k, n};
}

template <bool Weight> inline void pack_values(sycl::nd_item<1> it, Projection m, sycl::float4 v) {
    const int blocks = m.k / 128;
    const int id = int(it.get_global_linear_id());
    const int i = id / 32, r = i / blocks, b = i % blocks, lane = id % 32;
    float high = 0.f;
#pragma unroll
    for (int j = 0; j < 4; j++) high = sycl::fmax(high, sycl::fabs(v[j]));
    high = sycl::reduce_over_group(it.get_sub_group(), high, sycl::maximum<float>());
    const float scale = high / (Weight ? 7.f : 127.f);
    const float inv = high == 0.f ? 0.f : (Weight ? 7.f : 127.f) / high;
    const auto code =
        sycl::clamp(v * inv, sycl::float4(-127.f), sycl::float4(127.f)).convert<int8_t, sycl::rounding_mode::rte>();
    if constexpr (Weight) {
        const unsigned bits = sycl::bit_cast<unsigned>(code);
        unsigned packed = (bits & 15) | ((bits >> 4) & 240) | ((bits >> 8) & 3840) | ((bits >> 12) & 61440);
        packed |= sycl::permute_group_by_xor(it.get_sub_group(), packed, 1) << 16;
        if (lane % 2 == 0) m.code[(r / 16 * blocks + b) * 256 + (lane / 2) * 16 + r % 16] = int(packed);
    } else
        m.code[b * 512 + (lane / 8) * 128 + r * 8 + lane % 8] = sycl::bit_cast<int>(code);
    if (lane == 0) m.scale[Weight ? (r / 16 * blocks + b) * 16 + r % 16 : b * 16 + r] = scale;
}

template <bool Weight> void pack(sycl::queue& q, Projection m, const Half* x, int rows) {
    const int blocks = m.k / 128;
    q.parallel_for(
        sycl::nd_range<1>{size_t(rows * blocks) * 32, 128}, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const auto v = reinterpret_cast<const sycl::half4*>(x)[it.get_global_linear_id()].convert<float>();
            pack_values<Weight>(it, m, v);
        });
}

// Preserve the old FP16 rounding before the activation maximum. Each
// subgroup packs a contiguous 128-element segment from one of 16 rows.
inline void pack_swiglu(sycl::queue& q, Projection m, const float* gu) {
    const int width = m.k / 4;
    q.parallel_for(sycl::nd_range<1>{size_t(16 * width), 128},
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                       const int at = int(it.get_global_linear_id());
                       const auto* p = reinterpret_cast<const sycl::float4*>(gu) + at + at / width * width;
                       sycl::float4 a = *p, b = p[width];
#pragma unroll
                       for (int j = 0; j < 4; ++j) a[j] = float(Half(a[j] * b[j] / (1.f + sycl::exp(-a[j]))));
                       pack_values<false>(it, m, a);
                   });
}

template <int Parts> class TinyQ4;
template <int Parts> void run(sycl::queue& q, Projection w, Projection x, float* y, float* tmp) {
    const int cols = w.cols;
    const int blocks = w.k / 128;
    auto props = sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    // For the 12,288-output MLP, issue one 8-row DPAS tile per thread.
    // With split K, keep both tiles on the same thread to share the weights.
    constexpr int copies = Parts == 1 ? 1 : 2;
    q.parallel_for<TinyQ4<Parts>>(
        sycl::nd_range<1>{size_t(cols / 16) * Parts * (2 / copies), 1}, props,
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            using namespace sycl::ext::intel::esimd;
            constexpr auto s8 = xmx::dpas_argument_type::s8, s4 = xmx::dpas_argument_type::s4;
            const int id = int(it.get_global_linear_id());
            const int idx = id / (2 / copies), row = idx / Parts, t = idx % Parts;
            const int start = 8 * (id % (2 / copies));
            simd<float, 128> acc[copies];
#pragma unroll
            for (int r = 0; r < copies; r++) acc[r] = 0.f;
            for (int b = t; b < blocks; b += Parts) {
                const int pos = row * blocks + b;
                auto d = block_load<float, 16>(w.scale + pos * 16);
                auto a = block_load<float, 16>(x.scale + b * 16);
                simd<int, 128> m[copies];
#pragma unroll
                for (int r = 0; r < copies; r++) m[r] = 0;
#pragma unroll
                for (int p = 0; p < 4; p++) {
                    auto u = block_load<int, 64>(w.code + pos * 256 + p * 64);
                    auto v = block_load<int, 64 * copies>(x.code + b * 512 + p * 128 + start * 8);
#pragma unroll
                    for (int r = 0; r < copies; r++) {
                        simd<int, 64> tile = v.template select<64, 1>(r * 64);
                        m[r] = xmx::dpas<8, 8, int, int, int, int, s4, s8>(m[r], u, tile);
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; j++) {
#pragma unroll
                    for (int r = 0; r < copies; r++) {
                        simd<float, 16> f = simd<int, 16>(m[r].template select<16, 1>(j * 16));
                        acc[r].template select<16, 1>(j * 16) += f * (d * float(a[start + r * 8 + j]));
                    }
                }
            }
            if constexpr (Parts == 1) {
                store_2d<float, 16, 8>(y, cols * 4 - 1, 15, cols * 4 - 1, row * 16, start, acc[0]);
            } else {
                block_store(tmp + idx * 256, acc[0]);
                block_store(tmp + idx * 256 + 128, acc[1]);
            }
        });
    if constexpr (Parts > 1) {
        q.parallel_for(sycl::range<1>(size_t(cols) * 16), [=](sycl::id<1> it) {
            int at = it[0], i = at % cols, r = at / cols;
            const auto* partial = tmp + i / 16 * Parts * 256 + r * 16 + i % 16;
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < Parts; j++) sum += partial[j * 256];
            y[at] = sum;
        });
    }
}
} // namespace strata::minicpmo::draft_op
