// Prepare Qwen4 INT8 attention queries from interleaved query and gate rows.
#include "qwen4_qsa_prompt.hpp"
#include "strata/sycl_queue.hpp"
#include "strata/kprof.hpp"
#include <dpct/dpct.hpp>
#include "strata/kernels/mrope.hpp"
#include "strata/prefill/kernels.hpp"
#include <cmath>

namespace strata::prefill::qwen4_qsa {
// A subgroup owns one head. Keep the same 32-lane sums as rms_rows and
// reduce those eight partial sums before rotating the first 64 elements.
bool prepare_queries(sycl::queue& q, const float* full, const float* norm, float* out, int64_t rows, int64_t first,
                     float eps, const kernels::RopeScaling& scaling) {
    if (!enabled() || !full || !norm || !out || rows < 128 || rows > 262144 || first < 0 || first > 262144 - rows ||
        !q.is_in_order() || (strata::intel_gpu_gen(q.get_device()) != strata::IntelGpuGen::Battlemage || strata::intel_gpu_xe3(q.get_device())) || kernels::rope_scaling_invalid(scaling))
        return false;
    constexpr int dim = 256, heads = 16, lanes = 32, threads = 64;
    const float theta = std::pow(float(scaling.freq_base), -2.f / 64.f);
    const auto args = scaling.kernel_args(64);
    const auto table = kernels::rope_table_for(scaling);
    const auto mtab = kernels::mrope_table();
    strata::kprof::kp(q, __FILE__, __func__, __LINE__)
        ->parallel_for(sycl::nd_range<1>{size_t(rows) * heads * lanes, threads},
                       [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                           const auto sg = it.get_sub_group();
                           const int row = it.get_global_id(0) / lanes, lane = sg.get_local_id()[0];
                           const float* input = full + size_t(row) * dim * 2;
                           float x[8], square[8];
#pragma unroll
                           for (int j = 0; j < 8; ++j) {
                               x[j] = input[lanes * j + lane];
                               square[j] = x[j] * x[j];
                           }
#pragma unroll
                           for (int off = 16; off; off /= 2)
#pragma unroll
                               for (int j = 0; j < 8; ++j)
                                   square[j] += sycl::permute_group_by_xor(sg, square[j], off);
#pragma unroll
                           for (int off = 4; off; off /= 2)
#pragma unroll
                               for (int j = 0; j < off; ++j)
                                   square[j] += square[j + off];
                           const float scale = sycl::rsqrt(square[0] / dim + eps);
#pragma unroll
                           for (int j = 0; j < 8; ++j)
                               x[j] = scale * x[j] * norm[lanes * j + lane];
                           const int pos = kernels::mrope_pos(mtab, int(first) + row / heads, lane);
                           float c, s;
                           if (!kernels::rope_tab_cs(table, pos, lane, c, s)) {
                               float angle = float(pos) * dpct::pow(theta, float(lane));
                               kernels::rope_scaled_angle(angle, args.freq_scale, args.corr_low, args.corr_high,
                                                          args.ext_factor, args.attn_factor, lane, c, s);
                           }
                           const float a = x[0], b = x[1];
                           x[0] = a * c - b * s;
                           x[1] = a * s + b * c;
#pragma unroll
                           for (int j = 0; j < 8; ++j)
                               out[size_t(row) * dim + lanes * j + lane] = x[j];
                       });
    return true;
}
} // namespace strata::prefill::qwen4_qsa
