#pragma once
#include <cmath>
#include <cstdint>
#include <sycl/sycl.hpp>
#include "strata/kernels/ple.hpp"
#include "cuda/qwen4_bf16_project.hpp"

namespace strata::kernels::ple_window {
constexpr int width = 2048, channels = 4 * width, history = 9 * channels;

// Both matrices have the same input. Each work-group projects one row
// for the entire window, with the existing BF16 pairwise accumulation.
struct Projection {
    const float* input;
    const uint16_t *key, *value;
    float *keys, *values;
};
template <int Rows> class Project;
template <int Rows> inline void project(sycl::queue& q, Projection b) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partials(Rows * 8, h);
        h.parallel_for<Project<Rows>>(
            sycl::nd_range<1>{(channels + width) * 128, 128},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int base = it.get_group_linear_id();
                const int pitch = base < channels ? channels : width;
                const int row = base < channels ? base : base - channels;
                const uint16_t* w = (base < channels ? b.key : b.value) + row * width;
                float* dest = (base < channels ? b.keys : b.values) + row;
                qwen4_bf16_project<Rows>(it, b.input, width, w, dest, pitch, partials);
            });
    });
}

inline void
project_rows(sycl::queue& q, int rows, const float* input, const PleWeights& weights, float* keys, float* values) {
    const Projection b{input, weights.key_bf16, weights.value_bf16, keys, values};
    switch (rows) {
    case 2: return project<2>(q, b);
    case 3: return project<3>(q, b);
    case 4: return project<4>(q, b);
    case 5: return project<5>(q, b);
    case 6: return project<6>(q, b);
    case 7: return project<7>(q, b);
    case 8: return project<8>(q, b);
    }
}

inline float butterfly(sycl::sub_group sg, float x, int delta = 16) {
    for (; delta; delta >>= 1) x += sycl::permute_group_by_xor(sg, x, delta);
    return x;
}
// A 512-thread group covers two stripes of the usual 1024-thread RMS
// reduction. Add their subgroup totals before exchanging the 16 sums.
inline float rms_stage(sycl::sub_group sg, const float (&v)[4]) {
    const float a = sycl::fma(v[2], v[2], v[0] * v[0]);
    const float b = sycl::fma(v[3], v[3], v[1] * v[1]);
    return butterfly(sg, a) + butterfly(sg, b);
}
// The verifier consumes only the residual and history. The key buffer
// becomes the normalized row, and the residual keeps the first two terms
// of the sum until convolution. The three reductions use distinct local
// storage so that a trailing subgroup can still read the preceding one.
inline void apply(
    sycl::queue& q, int rows, float* key, const float* val, float* residual, float* live, float* snapshot,
    const int32_t* parent, const PleWeights& weights) {
    const float *wk = weights.norm_key, *wq = weights.norm_query, *wc = weights.norm_conv;
    const auto* filter = weights.conv1d_f16;
    const float dot_scale = 1.f / std::sqrt(float(width));
    q.parallel_for(
        sycl::nd_range<1>{size_t(rows) * channels / 4, 512},
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
            const int row = item.get_group_linear_id(), local = item.get_local_linear_id();
            const int c = row % 4 * width + local, base = row * width + local;
            const auto sg = item.get_sub_group();
            const int l = sg.get_local_linear_id(), group = sg.get_group_linear_id();
            auto& shared = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][16]>(item.get_group());
            float k[4], r[4], v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                k[j] = key[base + 512 * j];
                r[j] = residual[base + 512 * j];
                v[j] = val[(row / 4) * width + local + 512 * j];
            }
            const float a = rms_stage(sg, k), b = rms_stage(sg, r);
            if (!l) {
                shared[0][group] = a;
                shared[1][group] = b;
            }
            item.barrier(sycl::access::fence_space::local_space);
            const float sk = sycl::rsqrt(butterfly(sg, shared[0][l & 15], 8) / width + 1e-6f);
            const float sr = sycl::rsqrt(butterfly(sg, shared[1][l & 15], 8) / width + 1e-6f);
            // Round the products before adding them, including the convolution below.
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = (sk * k[j]) * wk[c + 512 * j];
                const float y = (sr * r[j]) * wq[c + 512 * j];
                dot += sycl::fma(x, y, 0.f);
            }
            dot = butterfly(sg, dot);
            if (!l) shared[2][group] = dot;
            item.barrier(sycl::access::fence_space::local_space);
            const float d = sycl::fma(dot_scale, butterfly(sg, shared[2][l & 15], 8), 0.f);
            const float mag = sycl::sqrt(sycl::fmax(1e-6f, sycl::fabs(d)));
            const float gate = 1.f / (1.f + sycl::native::exp(d < 0.f ? mag : d > 0.f ? -mag : 0.f));
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= gate;
            const float out = rms_stage(sg, v);
            if (!l) shared[3][group] = out;
            item.barrier(sycl::access::fence_space::local_space);
            const float sv = sycl::rsqrt(butterfly(sg, shared[3][l & 15], 8) / width + 1e-6f);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                residual[base + j * 512] = r[j] + v[j];
                key[base + j * 512] = (sv * v[j]) * wc[c + 512 * j];
            }
        });
    // A single work-item owns all nine samples of one channel in every
    // snapshot. A child can read its parent without a global barrier.
    // A tree leaves the live history untouched until the winning path commits.
    q.parallel_for(sycl::range<1>(channels), [=](sycl::id<1> idx) {
        const int c = idx[0];
        float w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = float(sycl::bit_cast<sycl::half>(filter[4 * c + j]));
        for (int t = 0; t < rows; ++t) {
            const int p = parent ? parent[t] : t - 1;
            const float* prev = (p < 0 ? live : snapshot + p * history) + 9 * c;
            float* next = snapshot + t * history + 9 * c;
            const int h = t * channels + c;
            const float x = key[h];
            float z = prev[0] * w[0];
            z += sycl::fma(prev[3], w[1], 0.f);
            z += sycl::fma(prev[6], w[2], 0.f);
            z += sycl::fma(x, w[3], 0.f);
            residual[h] += z / (1.f + sycl::native::exp(-z));
#pragma unroll
            for (int j = 0; j < 8; ++j) next[j] = prev[j + 1];
            next[8] = x;
        }
        if (!parent) {
#pragma unroll
            for (int j = 0; j < 9; ++j) live[9 * c + j] = snapshot[(rows - 1) * history + 9 * c + j];
        }
    });
}
} // namespace strata::kernels::ple_window
