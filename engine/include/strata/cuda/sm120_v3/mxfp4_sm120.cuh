#pragma once
// mxfp4_sm120.cuh — the routed experts of NemoChonk and DeepSeek-V4.1 in MXFP4, on the FP4 tensor cores. Optional: include it only for such files.
//
// These products differ from all others of the pack, so they have entry points of their own:
//   - The rows of x have to be MXFP4 as well. The pack has no kernel that rounds FP32 activations to FP4, and nobody has measured what a model loses
//     by it. The other entry points answer cudaErrorNotSupported for MXFP4 weights.
//   - The weights lie in two planes instead of 17-byte blocks: mxfp4::repack() converts a matrix at load time, on the host.
//   - An expert is found through two texture descriptors, not through its address.
//
//   models::Device dev;  models::init_device(&dev);
//   mxfp4::repack(blocks, N, K, values, scales);                             // per expert; value_bytes(N, K) and scale_bytes(N, K), then upload
//   gemm::FpGemm p{};                                                        // tma_fp_gemm.cuh describes the members; N and K may stay 0, w is not used
//   p.x = {x_values, x_scales};  p.ids = ids;  p.experts = 10;  p.y = y;  p.M = 1;
//   p.progress = words;                                                      // gemm::progress_words(M, N, experts) zeroed words; a sum needs them
//   mxfp4::Plan c = nemochonk::moe_routed_w1_mxfp4.plan(dev, p);
//   mxfp4::describe(c, {values, scales}, N, K, &maps[2 * e]);                 // per expert; upload the list, p.expert_maps = its device address
//   nemochonk::moe_routed_w1_mxfp4(dev, p, c, stream, /*pdl=*/true);
//
// If every slot has rows of its own (shared_x = false: down, w2), the rows of slot e start at row e * gemm::x_row_stride<gemm::MXFP4>(M), which is M
// rounded up to a multiple of 16, because the scales of 16 rows lie together.
//
// The descriptors depend on the configuration. Launches with another M or number of experts can use the same list if they use the same tile.
// PDL: the order is safe in every chain, see model_ops_sm120.cuh. W, the descriptors and the progress words must not be written by the kernel in front.
// NaN: the scale code 255 is NaN and makes its row of the result NaN.
#include "dsv41_sm120.cuh"
#include "nemochonk_sm120.cuh"
#include "tma_fp_gemm.cuh"

namespace strata::cuda::sm120_v3 {
namespace mxfp4 {

constexpr std::size_t value_bytes(int N, int K) { return static_cast<std::size_t>(N) * gemm::value_row_bytes<gemm::MXFP4>(K); }
constexpr std::size_t scale_bytes(int N, int K) { return gemm::scale_plane_bytes<gemm::MXFP4>(N, K); }

// blocks: N rows of K / 32 blocks of 17 bytes: the scale exponent, then 16 bytes with values 0-15 in the low and 16-31 in the high halves.
// Both planes have to start at a multiple of 128 bytes in device memory. Rows [first, last) are written; ranges that start and end at multiples of 16
// rows touch different bytes, so several threads can share one matrix. last = 0: all rows.
inline void repack(const std::uint8_t* blocks, int N, int K, std::uint8_t* values, std::uint8_t* scales, int first = 0, int last = 0) {
    constexpr int kGroup = gemm::MXFP4::kRowGroup;
    const int per_row = K / 32, end = last > 0 ? last : N;
    for (int n = first; n < end; ++n)
        for (int b = 0; b < per_row; ++b) {
            const std::uint8_t* const from = blocks + (static_cast<std::size_t>(n) * static_cast<std::size_t>(per_row) + static_cast<std::size_t>(b)) * 17;
            std::uint8_t* const to = values + (static_cast<std::size_t>(n) * static_cast<std::size_t>(per_row) + static_cast<std::size_t>(b)) * 16;
            scales[gemm::scale_offset<gemm::MXFP4>(n, b / 4, K) + static_cast<std::size_t>(b % 4)] = from[0];
            for (int i = 0; i < 8; ++i) {
                to[i] = static_cast<std::uint8_t>((from[1 + 2 * i] & 15) | (from[2 + 2 * i] & 15) << 4);
                to[8 + i] = static_cast<std::uint8_t>(from[1 + 2 * i] >> 4 | (from[2 + 2 * i] & 0xF0));
            }
        }
    if (end == N)  // the last group of scales is stored whole
        for (int n = N; n % kGroup != 0; ++n)
            for (int stage = 0; stage < K / gemm::MXFP4::kStageK; ++stage)
                for (int i = 0; i < gemm::MXFP4::kScaleBytes; ++i) scales[gemm::scale_offset<gemm::MXFP4>(n, stage, K) + static_cast<std::size_t>(i)] = 0;
}

struct Plan {
    cudaError_t status = cudaErrorInvalidValue;  // cudaSuccess: the plan can be launched
    gemm::FpConfig config;
    int M = 0, N = 0, K = 0, experts = 0;
};

// The two descriptors of one expert, for the tile of this plan. w: device addresses of the two planes.
inline cudaError_t describe(const Plan& plan, const gemm::FpMatrix& w, int N, int K, CUtensorMap out[2]) {
    int count = 0;
    const gemm::FpTileInfo* const tiles = gemm::fp_tiles<gemm::MXFP4>(&count);
    const auto odd = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 127u) != 0; };
    if (plan.status != cudaSuccess || plan.config.tile < 0 || plan.config.tile >= count || odd(w.values) || odd(w.scales) || N != plan.N || K != plan.K) return cudaErrorInvalidValue;
    return gemm::encode_expert<gemm::MXFP4>(out, w, tiles[plan.config.tile], N, K);
}

// One operation of a model. The number of expert slots is at most 8 x top-k, M is free. The kernels are made for large batches.
template <const models::Op& op>
struct ExpertProduct {
    static_assert((op.listed & models::formats(WeightFormat::MXFP4)) != 0 && op.top_k > 0, "the operation has no MXFP4 experts");

    // early_trigger: read the condition in model_ops_sm120.cuh first.
    Plan plan(const models::Device& d, gemm::FpGemm p, bool early_trigger = false) const {
        Plan c;
        if (!models::has_card(d)) c.status = cudaErrorInvalidDevice;
        if (!models::has_card(d) || !valid(p)) return c;
        p.N = op.N;
        p.K = op.K;
        c.config = gemm::default_config<gemm::MXFP4>(d.card, p, early_trigger);
        c.M = p.M;
        c.N = op.N;
        c.K = op.K;
        c.experts = p.experts;
        c.status = cudaSuccess;
        return c;
    }
    cudaError_t operator()(const models::Device& d, gemm::FpGemm p, const Plan& c, cudaStream_t stream, bool pdl) const {
        if (c.status != cudaSuccess) return c.status;
        if (!models::has_card(d)) return cudaErrorInvalidDevice;
        if (!valid(p) || p.y == nullptr || p.x.values == nullptr || p.x.scales == nullptr || p.ids == nullptr || p.expert_maps == nullptr || c.M != p.M || c.N != op.N || c.K != op.K || c.experts != p.experts) return cudaErrorInvalidValue;
        p.N = op.N;
        p.K = op.K;
        return gemm::launch_fp_gemm<gemm::MXFP4>(p, c.config, d.card, stream, pdl);
    }
    static constexpr const models::Op& shape() { return op; }

  private:
    static bool valid(const gemm::FpGemm& p) {
        return p.M >= 1 && p.experts >= 1 && p.experts <= op.most_slots() && (p.N == 0 || p.N == op.N) && (p.K == 0 || p.K == op.K);
    }
};

}  // namespace mxfp4

namespace nemochonk {
inline constexpr mxfp4::ExpertProduct<ops::moe_routed_w1> moe_routed_w1_mxfp4{};
inline constexpr mxfp4::ExpertProduct<ops::moe_routed_w2> moe_routed_w2_mxfp4{};
}  // namespace nemochonk
namespace dsv41 {
inline constexpr mxfp4::ExpertProduct<ops::moe_routed_gate> moe_routed_gate_mxfp4{};
inline constexpr mxfp4::ExpertProduct<ops::moe_routed_up> moe_routed_up_mxfp4{};
inline constexpr mxfp4::ExpertProduct<ops::moe_routed_gate_up> moe_routed_gate_up_mxfp4{};
inline constexpr mxfp4::ExpertProduct<ops::moe_routed_down> moe_routed_down_mxfp4{};
}  // namespace dsv41

}  // namespace strata::cuda::sm120_v3
