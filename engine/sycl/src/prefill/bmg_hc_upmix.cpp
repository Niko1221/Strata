#include "../qwen4_bmg.hpp"
#include "bmg_gdn_residual.hpp"
#include "qwen4_hc_read_panels.hpp"
#include "strata/prefill/kernels.hpp"

#include <cute/layout.hpp>
#include <cute/numeric/numeric_types.hpp>
#include <cute/arch/mma_xe_legacy.hpp>
#ifdef __SYCL_DEVICE_ONLY__
#include <cute/arch/copy_xe_legacy_builtin.hpp>
#endif
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstdlib>
#include <limits>

namespace strata::prefill {

template<bool Image>
static bool upmix_impl(const uint16_t* lo16, const uint16_t* w_up, const float* residual, const float* rs,
                       const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream,
                       const uint16_t* image) {
    constexpr int N = 2048, HC = 4, D = HC * N, LR = 256;
    constexpr auto geo = core::kCompiledGeometry;
    if constexpr (geo.n_embd != N || geo.hc != HC || geo.hc_lr != LR)
        return false;

    static const bool alternate_projection = [] {
        const char* xmx = std::getenv("STRATA_DENSE_XMX");
        const char* det = std::getenv("STRATA_SYCL_BF16_DET");
        const char* fp16 = std::getenv("STRATA_BF16_TC");
        return (xmx && xmx[0] == '1') || (det && std::atoi(det) == 2) || (fp16 && std::atoi(fp16) != 0);
    }();
    auto* q = strata::q_of(stream);
    const auto device = q->get_device();
    if (!qwen4_bmg::hc() || T < 512 || T > std::numeric_limits<int>::max() / D || alternate_projection ||
        q->get_backend() != sycl::backend::ext_oneapi_level_zero || !qwen4_bmg::supported(device) ||
        device.has(sycl::aspect::ext_oneapi_is_integrated_gpu))
        return false;

    constexpr int Columns = 16, Workgroup = 64, TokenTiles = 4, Tokens = 8 * TokenTiles;
    constexpr int ColumnTiles = N / Columns;
    const int rows = int(T);
    const auto aligned = [](const void* pointer) { return (reinterpret_cast<uintptr_t>(pointer) & 63) == 0; };
    if constexpr (Image) {
        if (!q->is_in_order() || !hc_read_panels::canonical_gemm_settings() ||
            !lo16 || !w_up || !image || !mixed || !mixed16 || !mixed_h ||
            !aligned(lo16) || !aligned(w_up) || !aligned(image) ||
            !aligned(mixed) || !aligned(mixed16) || !aligned(mixed_h)) return false;
    }
    const bool block_io = aligned(residual) && aligned(mixed) && aligned(mixed16) && aligned(mixed_h);
    const size_t groups = (size_t(rows) + Tokens - 1) / Tokens * (ColumnTiles / (Workgroup / Columns));
    auto launch = [&]<bool BlockIO>() {
        strata::kprof::kp(q, __FILE__, __func__, __LINE__)->parallel_for(
            sycl::nd_range<1>{groups * Workgroup, Workgroup},
            sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
            [lo16, w_up, residual, rs, w_norm, mixed, mixed16, mixed_h, rows, image](sycl::nd_item<1> it)
                [[sycl::reqd_sub_group_size(16)]] {
#ifdef __SYCL_DEVICE_ONLY__
                using namespace cute::intel;
                using Dot = cute::XE_8x16x16_F32BF16BF16F32_TT;
                const int tile = it.get_global_linear_id() / Columns;
                const int t0 = tile / ColumnTiles * Tokens;
                const int d0 = tile % ColumnTiles * Columns;
                const int d = d0 + it.get_sub_group().get_local_linear_id();
                float8 gate[HC][TokenTiles]{};
                // Advance each stream's FP32 accumulator through K in order.
                // Keep the four gate values in registers for the residual mix.
                const auto accumulate = [&](int k) {
                    short8 a[TokenTiles];
                    coord_t ac{};
                    ac[0] = k;
                    ac[1] = t0;
                    cute::detail::XeSubgroup2DBlockLoad<2, 16, Tokens, 1>{}(
                        lo16, LR * 2, rows, LR * 2, ac, reinterpret_cast<uint16_t*>(a));
#pragma unroll
                    for (int c = 0; c < HC; ++c) {
                        int8 b;
                        coord_t bc{};
                        bc[0] = k / 2;
                        bc[1] = c * N + d0;
                        cute::detail::XeSubgroup2DBlockLoadTranspose<4, 8, Columns, 1>{}(
                            w_up, LR * 2, D, LR * 2, bc, reinterpret_cast<uint32_t*>(&b));
#pragma unroll
                        for (int j = 0; j < TokenTiles; ++j)
                            Dot::fma(gate[c][j], a[j], b, gate[c][j]);
                    }
                };
                if constexpr (Image) {
#pragma unroll 2
                    for (int k = 0; k < LR; k += 16) accumulate(k);
                } else {
                    for (int k = 0; k < LR; k += 16) accumulate(k);
                }
                // The normalized input and all three outputs are bounded by
                // the token count, so block IO clips the last partial tile.
                if constexpr (BlockIO) {
                    if (Image || t0 + Tokens <= rows) {
        #pragma unroll
                        for (int j = 0; j < TokenTiles; ++j) {
                            float8 sum{};
                            coord_t mc{};
                            mc[0] = d0;
                            mc[1] = t0 + 8 * j;
        #pragma unroll
                            for (int c = 0; c < HC; ++c) {
                                float8 vals;
                                coord_t rc = mc;
                                rc[0] += c * N;
                                if constexpr (Image) {
                                    sycl::vec<uint16_t, 8> packed;
                                    cute::detail::XeSubgroup2DBlockLoad<2, 16, 8, 1>{}(
                                        image, D * 2, rows, D * 2, rc, reinterpret_cast<uint16_t*>(&packed));
#pragma unroll
                                    for (int i = 0; i < 8; ++i)
                                        vals[i] = sycl::bit_cast<float>(uint32_t(packed[i]) << 16);
                                } else {
                                    cute::detail::XeSubgroup2DBlockLoad<4, 16, 8, 1>{}(
                                        residual, D * 4, rows, D * 4, rc, reinterpret_cast<uint32_t*>(&vals));
                                    const float w = w_norm[c * N + d];
#pragma unroll
                                    for (int i = 0; i < 8; ++i)
                                        vals[i] = vals[i] * rs[(mc[1] + i) * HC + c] * w;
                                }
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float x = vals[i];
                                    const float denominator = 1.f + sycl::native::exp(-gate[c][j][i]);
                                    const float g = Image ? hc_read_panels::gate_reciprocal(denominator) : 1.f / denominator;
                                    sum[i] = sycl::fma(x, g, sum[i]);
                                }
                            }
                            sycl::vec<uint16_t, 8> bf, fp;
        #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                sum[i] /= float(HC);
                                if (Image || mixed16) bf[i] = bmg_gdn_residual::bf(sum[i]);
                                if (Image || mixed_h) fp[i] = sycl::bit_cast<uint16_t>(
                                    sycl::vec<float, 1>(sum[i]).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
                            }
                            if (Image || mixed) cute::detail::XeSubgroup2DBlockStore<4, 16, 8, 1>{}(
                                mixed, N * 4, rows, N * 4, mc, reinterpret_cast<uint32_t*>(&sum));
                            if (Image || mixed16) cute::detail::XeSubgroup2DBlockStore<2, 16, 8, 1>{}(
                                mixed16, N * 2, rows, N * 2, mc, reinterpret_cast<uint16_t*>(&bf));
                            if (Image || mixed_h) cute::detail::XeSubgroup2DBlockStore<2, 16, 8, 1>{}(
                                mixed_h, N * 2, rows, N * 2, mc, reinterpret_cast<uint16_t*>(&fp));
                        }
                        return;
                    }
                }
#pragma unroll
                for (int j = 0; j < TokenTiles; ++j) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int t = t0 + j * 8 + i;
                        if (t >= rows) continue;
                        float sum = 0.f;
#pragma unroll
                        for (int c = 0; c < HC; ++c) {
                            const int channel = c * N + d;
                            const float x = residual[t * D + channel] * rs[t * HC + c] * w_norm[channel];
                            const float g = 1.f / (1.f + sycl::native::exp(-gate[c][j][i]));
                            sum = sycl::fma(x, g, sum);
                        }
                        sum /= float(HC);
                        const int index = t * N + d;
                        if (mixed) mixed[index] = sum;
                        if (mixed16) mixed16[index] = bmg_gdn_residual::bf(sum);
                        if (mixed_h) mixed_h[index] = sycl::bit_cast<uint16_t>(
                            sycl::vec<float, 1>(sum).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
                    }
                }
#endif
            });
    };
    if constexpr (Image) launch.template operator()<true>();
    else if (block_io) launch.template operator()<true>();
    else launch.template operator()<false>();
    return true;
}

bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* residual, const float* rs,
              const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream,
              bool r16) {
    return !r16 && upmix_impl<false>(lo16, w_up, residual, rs, w_norm, mixed, mixed16, mixed_h, T, stream, nullptr);
}

namespace hc_read_panels {
bool upmix_image(const uint16_t* low, const uint16_t* up, const uint16_t* image,
                 float* mixed, uint16_t* mixed_bf, uint16_t* mixed_h, int64_t rows, void* stream) {
    return upmix_impl<true>(low, up, nullptr, nullptr, nullptr, mixed, mixed_bf, mixed_h, rows, stream, image);
}
} // namespace hc_read_panels
} // namespace strata::prefill
