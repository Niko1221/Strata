#pragma once
#ifdef STRATA_HAS_FN_HC_UPMIX
#include "bmg_gdn_residual.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kprof.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
namespace strata::prefill::fn_hc_read_panels {
inline constexpr int input = 10240, rank = 320, channels = 4;

inline bool canonical_gemm_settings(){
    const char *own=std::getenv("STRATA_DENSE_XMX"), *det=std::getenv("STRATA_SYCL_BF16_DET");
    const char *f16=std::getenv("STRATA_BF16_TC");
    return !(own&&own[0]=='1') && (!det||!det[0]||std::atoi(det)==1) && !(f16&&std::atoi(f16)!=0);
}

// Flash-Next HC up projection. One subgroup holds all four gates for 16 tokens
// and 16 output channels. Keep the same BF16 K order and the FP32 mix of
// gr_mix_r without materializing the [tokens, 10240] gate matrix.
inline bool upmix(sycl::queue& q, const uint16_t* low, const uint16_t* up, const float* residual,
                  const float* rs, const float* norm, float* mixed, uint16_t* mixed_bf, uint16_t* mixed_h,
                  int64_t rows) {
#ifdef STRATA_SYCL_NO_ONEMKL
    return false;
#else
    constexpr int n = input / channels, tile = 16, work_items = 64;
    if (rows < 256 || rows > INT32_MAX / input || !canonical_gemm_settings() || !q.is_in_order() ||
        strata::intel_gpu_gen(q.get_device()) != strata::IntelGpuGen::Battlemage ||
        strata::intel_gpu_xe3(q.get_device()) || !low || !up || !residual || !rs || !norm ||
        (!mixed && (!mixed_bf || !mixed_h)) ||
        ((uintptr_t(low) | uintptr_t(up)) & 63))
        return false;
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    using BF = sycl::ext::oneapi::bfloat16;
    using Acc = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, tile>;
    using A = jm::joint_matrix<sycl::sub_group, BF, jm::use::a, 8, tile, jm::layout::row_major>;
    using B = jm::joint_matrix<sycl::sub_group, BF, jm::use::b, tile, tile, jm::layout::col_major>;
    const int tokens = int(rows);
    constexpr int fragments = 2;
    constexpr int panel = fragments * 8, grf = 128;
    const size_t global = size_t((tokens + panel - 1) / panel) * n;
    strata::kprof::kp(&q, __FILE__, "fn_hc_upmix", __LINE__)->submit([&](sycl::handler& h) {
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
#pragma unroll 1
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
                        const float x = residual[offset] * rs[t * channels + c] * norm[c * n + d];
                        sum[r] = sycl::fma(x, 1.f / (1.f + sycl::native::exp(-gate)), sum[r]);
                    });
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int t = t0 + 8 * j + r;
                    if (t < first) continue;
                    const int idx = t * n + d;
                    const float v = sum[r] / float(channels);
                    if (mixed) mixed[idx] = v;
                    if (mixed_bf) mixed_bf[idx] = bmg_gdn_residual::bf(v);
                    if (mixed_h) mixed_h[idx] = sycl::bit_cast<uint16_t, sycl::half>(
                        sycl::vec<float, 1>(v).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
                }
            }
        });
    });
    return true;
#endif
}
} // namespace strata::prefill::fn_hc_read_panels
#endif // STRATA_HAS_FN_HC_UPMIX
