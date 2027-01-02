#pragma once
#include "../qwen4_bmg.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kprof.hpp"
#ifdef STRATA_HAS_QWEN4_GDN_C16
#include "bmg_gdn_residual.hpp"
#include "qwen4_gdn_mixer.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#endif
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace strata::prefill::hc_read_panels {
#ifdef STRATA_HAS_TLA_HC_UPMIX
// d = 1 + exp(-gate) is at least one. Correct the native reciprocal
// with a fused residual. A subnormal result has a fixed spacing of
// 2^-149. Compare the residual with d times half that spacing.
inline float gate_reciprocal(float d) {
    const float r = sycl::native::recip(d);
    float y = sycl::fma(r, sycl::fma(-d, r, 1.f), r);
    if (d > 0x1p126f) {
        if (d == std::numeric_limits<float>::infinity()) return 0.f;
        const float residual = sycl::fma(-d, y, 1.f);
        // Subtract 150 from the exponent to form d * 2^-150 directly.
        const float half_step = sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(d) - (150u << 23));
        if (sycl::fabs(residual) > half_step) {
            const uint32_t bits = sycl::bit_cast<uint32_t>(y);
            y = sycl::bit_cast<float>(residual > 0.f ? bits + 1 : bits - 1);
        }
    }
    return y;
}

// Use the same normalized BF16 input as the joint-matrix path. The
// caller also needs the FP32 mix for draft taps and INT8 projections.
bool upmix_image(const uint16_t* low, const uint16_t* up, const uint16_t* image,
                 float* mixed, uint16_t* mixed_bf, uint16_t* mixed_h, int64_t rows, void* stream);
#endif
inline constexpr int input = 8192, rank = 256, channels = 4, split_limit = 2688;
inline bool requested() { return qwen4_bmg::hc(); }
inline bool canonical_gemm_settings() {
    const char *own = std::getenv("STRATA_DENSE_XMX"), *det = std::getenv("STRATA_SYCL_BF16_DET");
    const char *f16 = std::getenv("STRATA_BF16_TC");
    return !(own && own[0] == '1') && (!det || !det[0] || std::atoi(det) == 1) && !(f16 && std::atoi(f16) != 0);
}

// Each subgroup owns one token and the same four outputs as the canonical
// deterministic BF16 projection. Block loads deliver eight K pairs per lane
// in canonical order (pair index lane + i * subgroup_width).
inline void inject(sycl::queue& q, const uint16_t* x, const uint16_t* w, float* y, int rows, int pitch) {
    constexpr int width = 16, subgroups = 4, vec = 8;
    const size_t groups = (size_t(rows) + subgroups - 1) / subgroups;
    strata::kprof::kp(&q, __FILE__, __func__, __LINE__)->parallel_for(
        sycl::nd_range<1>{groups * width * subgroups, width * subgroups},
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int t = it.get_group_linear_id() * subgroups + sg.get_group_linear_id();
            if (t >= rows) return;
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(x + size_t(t) * pitch);
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(w);
            const int lane = int(sg.get_local_linear_id());
            float sums[channels]{};
            for (int off = 0; off < input / 2; off += width * vec) {
                uint32_t x8[vec];
#pragma unroll
                for (int j = 0; j < vec; ++j) x8[j] = xp[off + j * width + lane];
#pragma unroll
                for (int c = 0; c < channels; ++c) {
#pragma unroll
                    for (int j = 0; j < vec; ++j) {
                        const uint32_t xx = x8[j], ww = wp[c * input / 2 + off + j * width + lane];
                        sums[c] = sycl::fma(sycl::bit_cast<float>(ww << 16), sycl::bit_cast<float>(xx << 16), sums[c]);
                        sums[c] = sycl::fma(sycl::bit_cast<float>(ww & 0xffff0000u), sycl::bit_cast<float>(xx & 0xffff0000u), sums[c]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < channels; ++c) {
                const float s = sycl::reduce_over_group(sg, sums[c], sycl::plus<float>());
                if (!sg.get_local_linear_id()) y[size_t(t) * channels + c] = s;
            }
        });
}

inline bool run(Gemm& gm, const uint16_t* x, const uint16_t* down, const uint16_t* iw,
                float* low, float* out, int rows, int pitch) {
    if (!canonical_gemm_settings() || rows < 512 || pitch < input || (pitch % 32) ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(iw)) & 63)) return false;
    gm.bf16(x, down, low, rows, rank, input, rank, 0.f, pitch);
    inject(*strata::q_of(gm.stream()), x, iw, out, rows, pitch);
    return true;
}

#ifdef STRATA_HAS_QWEN4_GDN_C16
bool project_down(sycl::queue& q, const uint16_t* x, const uint16_t* down, const uint16_t* inject,
                  float* gates, float* partial, int rows);

inline bool combined(Gemm& gm, const uint16_t* x, const uint16_t* down, const uint16_t* iw,
                     float* gates, uint16_t* low, float* inj, int rows) {
    constexpr int outputs = rank + channels;
    auto& q = *strata::q_of(gm.stream());
    if (!q.is_in_order() || !gm.scratch() || gm.scratch_elems() < outputs * input ||
        rows < 512 || !x || !down || !iw || !gates || !low || !inj || !canonical_gemm_settings()) return false;
    uint16_t* packed = gm.scratch();
    static_assert(2 * split_limit <= input);
    auto* scratch = reinterpret_cast<float*>(packed);
    const bool projected = project_down(q, x, down, iw, gates, scratch, rows);
    const float* partial = projected && rows <= split_limit ? scratch : nullptr;
    if (!projected) {
        q.memcpy(packed, down, size_t(rank) * input * sizeof(uint16_t));
        q.memcpy(packed + rank * input, iw, size_t(channels) * input * sizeof(uint16_t));
        gm.bf16(x, packed, gates, rows, outputs, input, outputs);
    }
    strata::kprof::kp(&q, __FILE__, "hc_split_silu", __LINE__)->parallel_for(
        sycl::nd_range<1>{size_t(rows) * rank, rank}, [=](sycl::nd_item<1> it) {
            const size_t r = it.get_group(0), c = it.get_local_id(0);
            const auto read = [=](size_t col) {
                const size_t offset = r * outputs + col;
                return partial ? gates[offset] + partial[offset] : gates[offset];
            };
            const float value = read(c) / float(channels);
            low[r * rank + c] = bmg_gdn_residual::bf(value / (1.f + sycl::native::exp(-value)));
            if (c < channels) inj[r * channels + c] = read(rank + c);
        });
    return true;
}

inline bool upmix(sycl::queue& q, const uint16_t* low, const uint16_t* up, const float* residual,
                  const float* rs, const float* norm, float* mixed, uint16_t* mixed_bf, uint16_t* mixed_h,
                  int64_t rows, const uint16_t* normalized = nullptr) {
    constexpr int n = input / channels, tile = 16, work_items = 64;
    if (rows < 256 || rows > INT32_MAX / input || !canonical_gemm_settings() || !q.is_in_order() ||
        !qwen4_gdn_mixer::supports(q.get_device()) || !low || !up || !residual || !rs || !norm || !mixed ||
        ((uintptr_t(low) | uintptr_t(up)) & 63))
        return false;
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    using BF = sycl::ext::oneapi::bfloat16;
    using Acc = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, tile>;
    using A = jm::joint_matrix<sycl::sub_group, BF, jm::use::a, 8, tile, jm::layout::row_major>;
    using B = jm::joint_matrix<sycl::sub_group, BF, jm::use::b, tile, tile, jm::layout::col_major>;
    const int tokens = int(rows);
    auto launch = [&]<bool Image>() {
        constexpr int fragments = 4;
        constexpr int panel = fragments * 8, grf = 256;
        constexpr int wg = Image ? work_items : 128;
        const size_t global = size_t((tokens + panel - 1) / panel) * n;
        strata::kprof::kp(&q, __FILE__, Image ? "q4s_hc_bf16" : "q4s_hc_upmix", __LINE__)->submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(global, wg),
                           sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<grf>},
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = it.get_sub_group();
                const int id = int(it.get_global_linear_id()), d = id % n;
                const int first = id / n * panel, d0 = d / tile * tile;
                const int t0 = sycl::min(first, tokens - panel);
                auto in = sycl::address_space_cast<sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(reinterpret_cast<const BF*>(low) + t0 * rank);
                auto weight = sycl::address_space_cast<sycl::access::address_space::global_space,
                    sycl::access::decorated::no>(reinterpret_cast<const BF*>(up) + d0 * rank);
                Acc z[channels][fragments];
#pragma unroll
                for (int c = 0; c < channels; ++c)
#pragma unroll
                    for (int j = 0; j < fragments; ++j) jm::joint_matrix_fill(sg, z[c][j], 0.f);
#pragma unroll (Image ? 2 : 1)
                for (int k = 0; k < rank; k += tile) {
                    A a[fragments];
#pragma unroll
                    for (int j = 0; j < fragments; ++j) jm::joint_matrix_load(sg, a[j], in + 8 * j * rank + k, rank);
#pragma unroll
                    for (int c = 0; c < channels; ++c) {
                        B b;
                        jm::joint_matrix_load(sg, b, weight + c * n * rank + k, rank);
#pragma unroll
                        for (int j = 0; j < fragments; ++j) jm::joint_matrix_mad(sg, z[c][j], a[j], b, z[c][j]);
                    }
                }
#pragma unroll
                for (int j = 0; j < fragments; ++j) {
                    float sum[8]{};
#pragma unroll
                    for (int c = 0; c < channels; ++c) {
                        int row = 0;
                        jm::joint_matrix_apply(sg, z[c][j], [&](float& gate) {
                            const int r = row++, t = t0 + 8 * j + r;
                            const int offset = t * input + c * n + d;
                            const float x = Image ? sycl::bit_cast<float>(uint32_t(normalized[offset]) << 16) :
                                residual[offset] * rs[t * channels + c] * norm[c * n + d];
                            sum[r] = sycl::fma(x, 1.f / (1.f + sycl::native::exp(-gate)), sum[r]);
                        });
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int t = t0 + 8 * j + r;
                        if (t < first) continue;
                        const int idx = t * n + d;
                        const float v = sum[r] / float(channels);
                        mixed[idx] = v;
                        if (mixed_bf) mixed_bf[idx] = bmg_gdn_residual::bf(v);
                        if (mixed_h) mixed_h[idx] = sycl::bit_cast<uint16_t, sycl::half>(
                            sycl::vec<float, 1>(v).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
                    }
                }
            });
        });
    };
    if (normalized) launch.template operator()<true>();
    else launch.template operator()<false>();
    return true;
}
#endif // STRATA_HAS_QWEN4_GDN_C16
} // namespace strata::prefill::hc_read_panels
