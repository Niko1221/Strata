#pragma once
#ifdef STRATA_HAS_QWEN4_GDN_C16
#include "bmg_gdn_residual.hpp"
#include "qwen4_gdn_mixer.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kprof.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
namespace strata::prefill::hc_read_panels {
inline constexpr int input = 8192, rank = 256, channels = 4, split_limit = 2688;
bool project_down(sycl::queue& q, const uint16_t* x, const uint16_t* down, const uint16_t* inject,
                  float* gates, float* partial, int rows);

inline bool canonical_gemm_settings(){
    const char *own=std::getenv("STRATA_DENSE_XMX"), *det=std::getenv("STRATA_SYCL_BF16_DET");
    const char *f16=std::getenv("STRATA_BF16_TC");
    return !(own&&own[0]=='1') && (!det||!det[0]||std::atoi(det)==1) && !(f16&&std::atoi(f16)!=0);
}
// Project the four injection rows with the down projection. For
// intermediate heights, use a contiguous weight copy and oneMKL.
inline bool combined(Gemm& gm, const uint16_t* x, const uint16_t* down, const uint16_t* iw,
                     float* gates, uint16_t* low, float* inj, int rows) {
#ifdef STRATA_SYCL_NO_ONEMKL
    return false;
#else
    constexpr int outputs = rank + channels;
    auto& q = *strata::q_of(gm.stream());
    if (!q.is_in_order() || !gm.scratch() || gm.scratch_elems() < outputs * input ||
        rows < 512 || !x || !down || !iw || !gates || !low || !inj || !canonical_gemm_settings()) return false;
    uint16_t* packed = gm.scratch();
    // Reuse the weight staging area for the short panel's second partial.
    // Both input matrices remain in their original layout.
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
#endif
}

// Q4S HC up projection. One subgroup holds all four gates for 16 tokens
// and 16 output channels. Keep the same BF16 K order and the FP32 mix of
// gr_mix_r without materializing the [tokens, 8192] gate matrix.
inline bool upmix(sycl::queue& q, const uint16_t* low, const uint16_t* up, const float* residual,
                  const float* rs, const float* norm, float* mixed, uint16_t* mixed_bf, uint16_t* mixed_h,
                  int64_t rows, const uint16_t* normalized = nullptr) {
#ifdef STRATA_SYCL_NO_ONEMKL
    return false;
#else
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
    // When the caller requests the normalized BF16 image, share each
    // projection over 32 rows and keep all four HC gates in registers.
    auto launch = [&]<bool Image>() {
        constexpr int fragments = Image ? 4 : 2;
        constexpr int panel = fragments * 8, grf = Image ? 256 : 128;
        const size_t global = size_t((tokens + panel - 1) / panel) * n;
        strata::kprof::kp(&q, __FILE__, Image ? "q4s_hc_bf16" : "q4s_hc_upmix", __LINE__)->submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(global, work_items),
                           sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<grf>},
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = it.get_sub_group();
                const int id = int(it.get_global_linear_id()), d = id % n;
                const int first = id / n * panel, d0 = d / tile * tile;
                // Shift the last panel back into the input. Only store new rows.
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
#endif
}
} // namespace strata::prefill::hc_read_panels
#endif // STRATA_HAS_QWEN4_GDN_C16
