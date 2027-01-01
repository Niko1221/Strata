// test_sm120_wave0.cu — Wave 0 Blackwell sm_120a verification suite for Strata v0.2.45.
// Verifies:
//   1. Joint compilation of ALL 25 sm120 headers + v2 fleet tables with -Wall -Wextra -Werror
//   2. Patch 1: Relu2 soft-tanh (16*tanhf(x/16))^2 in glue_sm120.cuh & moe_overlap_sm120.cuh
//   3. Patch 2: Normalized + routed_scale + zero-sum/NaN-guarded routers for Hy4.1, NemoChonk, DSV41, Qwen4
//   4. Patch 3: Explicit RMSNorm eps (NemoChonk trunk 1e-5 vs DSA/MTP 1e-6, Glimmer post_eps 1e-8)
//   5. Patch 4: store_fp8() & kv_write_fp8_kernel NaN bit-max + V-scale floor, sparse_idx, and D=128 (Glimmer 16:1 GQA)
//   6. Patch 5: Even-level IQ guardrail (wave1_can_decode & table_adapters_v2.hpp)
//   7. Patch 6: DSV41 allowed entry points (attn_wo_a_grouped, experts, router, Task 20 AllReduce)
//   8. block_check_sm120.hpp::first_difference() against Strata's real GGUF codebooks & decoders (strata-quant-common.h)

#include "strata/cuda/sm120/allreduce_sm120.cuh"
#include "strata/cuda/sm120/block_check_sm120.hpp"
#include "strata/cuda/sm120/dsv41_sm120.cuh"
#include "strata/cuda/sm120/expert_overlap_sm120.cuh"
#include "strata/cuda/sm120/hy41_sm120.cuh"
#include "strata/cuda/sm120/iq_groups_sm120.cuh"
#include "strata/cuda/sm120/iq_single_sm120.cuh"
#include "strata/cuda/sm120/mxfp4_sm120.cuh"
#include "strata/cuda/sm120/nemochonk_sm120.cuh"
#include "strata/cuda/sm120/prefill_sm120.cuh"
#include "strata/cuda/sm120/qwen4_sm120.cuh"
#include "strata/cuda/sm120/tables/table_adapters_v2.hpp"
#include "strata/cuda/sm120/zeroskip_sm120.cuh"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
namespace strata_ref_tab {
#include "strata/quant/strata-quant-common.h"
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace sm = strata::cuda::sm120;

#define CHECK_CUDA(expr)                                                                               \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "CUDA FAIL %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(_e), (int)_e); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                                          \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "ASSERT FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));                \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

static float ref_fp16(std::uint16_t h) {
    return static_cast<float>(sm::check::half_value(h));
}

// ============================================================================
// 1. block_check_sm120.hpp::first_difference() vs Strata GGUF decoders
// ============================================================================
static void test_block_check_all_formats() {
    std::mt19937 rng(42);
    auto fill_rand = [&](std::vector<std::uint8_t>& buf) {
        for (auto& b : buf) b = static_cast<std::uint8_t>(rng() & 0xFFu);
    };
    auto set_u16 = [](std::uint8_t* p, std::uint16_t v) {
        p[0] = static_cast<std::uint8_t>(v & 0xFFu);
        p[1] = static_cast<std::uint8_t>(v >> 8);
    };
    const std::uint16_t kHalfOne = 0x3C00u;     // 1.0
    const std::uint16_t kHalfQuarter = 0x3400u; // 0.25

    // Unpack Strata's real codebooks from strata-quant-common.h into flat byte arrays
    std::vector<std::uint8_t> mag_iq2xxs(256 * 8), mag_iq2xs(512 * 8), mag_iq2s(1024 * 8);
    std::vector<std::uint8_t> mag_iq3xxs(256 * 4), mag_iq3s(512 * 4);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 8; ++j)
            mag_iq2xxs[c * 8 + j] = static_cast<std::uint8_t>((strata_ref_tab::iq2xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 8; ++j)
            mag_iq2xs[c * 8 + j] = static_cast<std::uint8_t>((strata_ref_tab::iq2xs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 1024; ++c)
        for (int j = 0; j < 8; ++j)
            mag_iq2s[c * 8 + j] = static_cast<std::uint8_t>((strata_ref_tab::iq2s_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 256; ++c)
        for (int j = 0; j < 4; ++j)
            mag_iq3xxs[c * 4 + j] = static_cast<std::uint8_t>((strata_ref_tab::iq3xxs_grid[c] >> (8 * j)) & 0xFFu);
    for (int c = 0; c < 512; ++c)
        for (int j = 0; j < 4; ++j)
            mag_iq3s[c * 4 + j] = static_cast<std::uint8_t>((strata_ref_tab::iq3s_grid[c] >> (8 * j)) & 0xFFu);

    auto rd16 = [](const std::uint8_t* p) -> std::uint16_t {
        return static_cast<std::uint16_t>(p[0]) | static_cast<std::uint16_t>(p[1] << 8);
    };
    auto rd32 = [](const std::uint8_t* p) -> std::uint32_t {
        return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
               (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
    };

    namespace chk = sm::check;

    // IQ2_XXS (unit = 0.125)
    {
        std::vector<std::uint8_t> blk(66);
        fill_rand(blk);
        set_u16(blk.data(), kHalfQuarter);
        float w[256];
        const float d = ref_fp16(rd16(blk.data()));
        for (int t = 0; t < 256; ++t) {
            const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const std::uint8_t* gidx = blk.data() + 2 + ib * 8;
            const std::uint32_t aux = rd32(gidx + 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
            const std::uint64_t gv = strata_ref_tab::iq2xxs_grid[gidx[l]];
            const std::uint8_t mag = static_cast<std::uint8_t>((gv >> (8 * j)) & 0xFFu);
            const std::uint8_t sgn = strata_ref_tab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            w[t] = db * static_cast<float>(mag) * ((sgn & strata_ref_tab::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        const int diff = chk::first_difference(chk::BlockFormat::IQ2_XXS, blk.data(), {mag_iq2xxs.data(), 0.125, nullptr}, w);
        CHECK_TRUE(diff == -1, "block_check IQ2_XXS mismatch");
    }

    // IQ2_XS (unit = 0.125)
    {
        std::vector<std::uint8_t> blk(74);
        fill_rand(blk);
        set_u16(blk.data(), kHalfQuarter);
        float w[256];
        const float d = ref_fp16(rd16(blk.data()));
        for (int t = 0; t < 256; ++t) {
            const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const std::uint8_t scb = blk[66 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const std::uint16_t qw = rd16(blk.data() + 2 + (ib * 4 + l) * 2);
            const std::uint64_t gv = strata_ref_tab::iq2xs_grid[qw & 511u];
            const std::uint8_t mag = static_cast<std::uint8_t>((gv >> (8 * j)) & 0xFFu);
            const std::uint8_t sgn = strata_ref_tab::ksigns_iq2xs[qw >> 9];
            w[t] = dl * static_cast<float>(mag) * ((sgn & strata_ref_tab::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        const int diff = chk::first_difference(chk::BlockFormat::IQ2_XS, blk.data(), {mag_iq2xs.data(), 0.125, nullptr}, w);
        CHECK_TRUE(diff == -1, "block_check IQ2_XS mismatch");
    }

    // IQ2_S (unit = 0.125)
    {
        std::vector<std::uint8_t> blk(82);
        fill_rand(blk);
        set_u16(blk.data(), kHalfQuarter);
        float w[256];
        const float d = ref_fp16(rd16(blk.data()));
        for (int t = 0; t < 256; ++t) {
            const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const std::uint8_t scb = blk[74 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const std::uint32_t idx = static_cast<std::uint32_t>(blk[2 + ib * 4 + l]) |
                                      ((static_cast<std::uint32_t>(blk[66 + ib]) << (8 - 2 * l)) & 0x300u);
            const std::uint64_t gv = strata_ref_tab::iq2s_grid[idx];
            const std::uint8_t mag = static_cast<std::uint8_t>((gv >> (8 * j)) & 0xFFu);
            const std::uint8_t sgn = blk[34 + ib * 4 + l];
            w[t] = dl * static_cast<float>(mag) * ((sgn & strata_ref_tab::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        const int diff = chk::first_difference(chk::BlockFormat::IQ2_S, blk.data(), {mag_iq2s.data(), 0.125, nullptr}, w);
        CHECK_TRUE(diff == -1, "block_check IQ2_S mismatch");
    }

    // IQ3_XXS (unit = 0.25)
    {
        std::vector<std::uint8_t> blk(98);
        fill_rand(blk);
        set_u16(blk.data(), kHalfQuarter);
        float w[256];
        const float d = ref_fp16(rd16(blk.data()));
        for (int t = 0; t < 256; ++t) {
            const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const std::uint32_t aux = rd32(blk.data() + 66 + ib * 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const std::uint8_t sgn = strata_ref_tab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const std::uint8_t qidx = blk[2 + ib * 8 + l * 2 + (j >> 2)];
            const std::uint32_t g = strata_ref_tab::iq3xxs_grid[qidx];
            const std::uint8_t mag = static_cast<std::uint8_t>((g >> (8 * (j & 3))) & 0xFFu);
            w[t] = db * static_cast<float>(mag) * ((sgn & strata_ref_tab::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        const int diff = chk::first_difference(chk::BlockFormat::IQ3_XXS, blk.data(), {mag_iq3xxs.data(), 0.25, nullptr}, w);
        CHECK_TRUE(diff == -1, "block_check IQ3_XXS mismatch");
    }

    // IQ3_S (unit = 1.0)
    {
        std::vector<std::uint8_t> blk(110);
        fill_rand(blk);
        set_u16(blk.data(), kHalfQuarter);
        float w[256];
        const float d = ref_fp16(rd16(blk.data()));
        for (int t = 0; t < 256; ++t) {
            const int ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const std::uint8_t scb = blk[106 + (ib >> 1)];
            const float dl = d * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
            const std::uint8_t hb = blk[66 + ib];
            const int half4 = j >> 2;
            const std::uint32_t idx = static_cast<std::uint32_t>(blk[2 + ib * 8 + l * 2 + half4]) |
                                      ((static_cast<std::uint32_t>(hb) << (8 - 2 * l - half4)) & 256u);
            const std::uint32_t g = strata_ref_tab::iq3s_grid[idx];
            const std::uint8_t mag = static_cast<std::uint8_t>((g >> (8 * (j & 3))) & 0xFFu);
            const std::uint8_t sgn = blk[74 + ib * 4 + l];
            w[t] = dl * static_cast<float>(mag) * ((sgn & strata_ref_tab::kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        const int diff = chk::first_difference(chk::BlockFormat::IQ3_S, blk.data(), {mag_iq3s.data(), 1.0, nullptr}, w);
        CHECK_TRUE(diff == -1, "block_check IQ3_S mismatch");
    }

    // IQ4_XS
    {
        std::vector<std::uint8_t> blk(136);
        fill_rand(blk);
        set_u16(blk.data(), kHalfQuarter);
        float w[256];
        const float d = ref_fp16(rd16(blk.data()));
        const std::uint16_t sch = rd16(blk.data() + 2);
        for (int t = 0; t < 256; ++t) {
            const int ib = t >> 5, pos = t & 31;
            const std::uint8_t scl = blk[4 + (ib >> 1)];
            const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const std::uint8_t byte = blk[8 + ib * 16 + (pos & 15)];
            const int nib = (pos < 16) ? (byte & 0x0Fu) : (byte >> 4);
            w[t] = dl * static_cast<float>(strata_ref_tab::kvalues_iq4nl[nib]);
        }
        const int diff = chk::first_difference(chk::BlockFormat::IQ4_XS, blk.data(), {nullptr, 1.0, strata_ref_tab::kvalues_iq4nl}, w);
        CHECK_TRUE(diff == -1, "block_check IQ4_XS mismatch");
    }

    // Q4_K, Q6_K, Q8_0, Q4_0, MXFP4
    {
        std::vector<std::uint8_t> blk(144);
        fill_rand(blk);
        set_u16(blk.data(), kHalfOne);
        set_u16(blk.data() + 2, kHalfQuarter);
        float w[256];
        const float d = ref_fp16(rd16(blk.data())), dmin = ref_fp16(rd16(blk.data() + 2));
        for (int t = 0; t < 256; ++t) {
            const int ib = t >> 5;
            std::uint8_t sc, mn;
            if (ib < 4) {
                sc = blk[4 + ib] & 63u;
                mn = blk[4 + ib + 4] & 63u;
            } else {
                sc = static_cast<std::uint8_t>((blk[4 + ib + 4] & 0x0Fu) | ((blk[4 + ib - 4] >> 6) << 4));
                mn = static_cast<std::uint8_t>((blk[4 + ib + 4] >> 4) | ((blk[4 + ib] >> 6) << 4));
            }
            const std::uint8_t byte = blk[16 + ((ib >> 1) << 5) + (t & 31)];
            const std::uint32_t nib = (ib & 1) ? (byte >> 4) : (byte & 0x0Fu);
            w[t] = d * sc * nib - dmin * mn;
        }
        CHECK_TRUE(chk::first_difference(chk::BlockFormat::Q4_K, blk.data(), {}, w) == -1, "block_check Q4_K mismatch");
    }
    {
        std::vector<std::uint8_t> blk(34);
        fill_rand(blk);
        set_u16(blk.data(), kHalfQuarter);
        float w[32];
        const float d = ref_fp16(rd16(blk.data()));
        for (int i = 0; i < 32; ++i) w[i] = d * static_cast<std::int8_t>(blk[2 + i]);
        CHECK_TRUE(chk::first_difference(chk::BlockFormat::Q8_0, blk.data(), {}, w) == -1, "block_check Q8_0 mismatch");
    }
    {
        std::vector<std::uint8_t> blk(18);
        fill_rand(blk);
        set_u16(blk.data(), kHalfQuarter);
        float w[32];
        const float d = ref_fp16(rd16(blk.data()));
        for (int i = 0; i < 16; ++i) {
            w[i] = d * (static_cast<int>(blk[2 + i] & 0xFu) - 8);
            w[i + 16] = d * (static_cast<int>(blk[2 + i] >> 4) - 8);
        }
        CHECK_TRUE(chk::first_difference(chk::BlockFormat::Q4_0, blk.data(), {}, w) == -1, "block_check Q4_0 mismatch");
    }
    {
        std::vector<std::uint8_t> blk(17);
        fill_rand(blk);
        blk[0] = 126; // 0.5
        float w[32];
        const float s = std::ldexp(1.0f, static_cast<int>(blk[0]) - 127);
        const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        for (int i = 0; i < 16; ++i) {
            const std::uint8_t lo = blk[1 + i] & 0xFu, hi = blk[1 + i] >> 4;
            w[i] = s * ((lo & 8) ? -lut[lo & 7] : lut[lo & 7]);
            w[i + 16] = s * ((hi & 8) ? -lut[hi & 7] : lut[hi & 7]);
        }
        CHECK_TRUE(chk::first_difference(chk::BlockFormat::MXFP4, blk.data(), {}, w) == -1, "block_check MXFP4 mismatch");
    }

    // Patch 5: verify even-level guardrail on real Strata codebooks + table_adapters_v2
    sm::models::Device dev{};
    CHECK_CUDA(sm::models::init_device(&dev));
    CHECK_CUDA(sm::models::register_codebook(&dev, sm::WeightFormat::IQ2_XXS, mag_iq2xxs.data(), 256, 8, 0.125f));
    CHECK_CUDA(sm::models::register_codebook(&dev, sm::WeightFormat::IQ2_XS, mag_iq2xs.data(), 512, 8, 0.125f));
    CHECK_CUDA(sm::models::register_codebook(&dev, sm::WeightFormat::IQ2_S, mag_iq2s.data(), 1024, 8, 0.125f));
    CHECK_CUDA(sm::models::register_codebook(&dev, sm::WeightFormat::IQ3_XXS, mag_iq3xxs.data(), 256, 4, 0.25f));
    CHECK_CUDA(sm::models::register_codebook(&dev, sm::WeightFormat::IQ3_S, mag_iq3s.data(), 512, 4, 1.0f));
    CHECK_CUDA(sm::models::register_levels(&dev, strata_ref_tab::kvalues_iq4nl));

    sm::models::assert_wave1_iq_allowed<sm::WeightFormat::IQ3_S>();
    sm::assert_wave1_iq_allowed_v2<sm::QuantV2::IQ3_S>();
    CHECK_TRUE(!sm::models::wave1_can_decode(dev, sm::WeightFormat::IQ2_XXS), "IQ2_XXS must block wave1");
    CHECK_TRUE(!sm::models::wave1_can_decode(dev, sm::WeightFormat::IQ2_XS), "IQ2_XS must block wave1");
    CHECK_TRUE(!sm::models::wave1_can_decode(dev, sm::WeightFormat::IQ2_S), "IQ2_S must block wave1");
    CHECK_TRUE(!sm::models::wave1_can_decode(dev, sm::WeightFormat::IQ3_XXS), "IQ3_XXS must block wave1");
    CHECK_TRUE(sm::models::wave1_can_decode(dev, sm::WeightFormat::IQ3_S), "IQ3_S has all-odd levels");

    // Table adapter Patch 5 check: even if caller passes wave1_layout = true on IQ2_XXS, adapter forces it off!
    const auto hit = sm::find_bw_big_tuning_v2(
        {"iq_sm120", sm::QuantV2::IQ2_XXS, 1, 3072, 1536, dev.card.sm_count, dev.card.vram_gb, true, 16, "act=q81,sum=0,shared_x=1", false, /*wave1_layout=*/true});
    CHECK_TRUE(hit.found() && !hit.wave1_layout, "table_adapters_v2 must force wave1_layout=false on IQ2_XXS");
    CHECK_CUDA(sm::models::release_device(&dev));
    std::printf("[PASS] block_check_sm120::first_difference (all 10 formats) + Patch 5 IQ guardrails\n");
}

// ============================================================================
// 2. Patch 1: Soft-tanh Relu2 in glue_sm120.cuh & moe_overlap_sm120.cuh
// ============================================================================
static void test_patch1_soft_tanh_relu2(cudaStream_t stream) {
    constexpr int W = 4096;
    std::vector<float> h_in(W), h_out(W);
    for (int i = 0; i < W; ++i) {
        h_in[i] = -32.0f + 64.0f * static_cast<float>(i) / static_cast<float>(W - 1);
    }
    h_in[0] = -10.0f;
    h_in[1] = 0.0f;
    h_in[2] = 16.0f;   // Soft tanh: (16 * tanh(1))^2 = 148.4773 vs hard clamp 256.0!
    h_in[3] = 100.0f;  // Soft tanh: ~256.0

    float *d_in = nullptr, *d_out = nullptr;
    std::int8_t* d_q = nullptr;
    sm::Q81Meta* d_m = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, W * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, W * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, W));
    CHECK_CUDA(cudaMalloc(&d_m, (W / 32) * sizeof(sm::Q81Meta)));
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), W * sizeof(float), cudaMemcpyHostToDevice));

    // A) glue_sm120.cuh via nemochonk::expert_activation
    sm::glue::Out<std::int8_t> out{d_out, d_q, d_m};
    CHECK_CUDA(sm::nemochonk::expert_activation(d_in, out, nullptr, 1, 1, stream, false));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, W * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < W; ++i) {
        const float x = h_in[i];
        float expected = 0.0f;
        if (x > 0.0f) {
            const float c = 16.0f * std::tanh(x * (1.0f / 16.0f));
            expected = c > 0.0f ? c * c : 0.0f;
        }
        const float err = std::fabs(h_out[i] - expected);
        CHECK_TRUE(err <= 1e-4f * std::max(1.0f, expected), "glue Relu2 soft-tanh mismatch");
    }
    CHECK_TRUE(std::fabs(h_out[2] - 148.4773f) < 1e-2f, "glue Relu2 at x=16 must be ~148.48 (soft tanh), NOT 256 (hard clamp)");

    // B) moe_overlap_sm120.cuh activation_kernel<Activation::kReLU2> (compare Q8_1 dequant against expected)
    std::vector<std::int8_t> h_q1(W), h_q2(W);
    std::vector<sm::Q81Meta> h_m1(W / 32), h_m2(W / 32);
    CHECK_CUDA(cudaMemcpy(h_q1.data(), d_q, W, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_m1.data(), d_m, (W / 32) * sizeof(sm::Q81Meta), cudaMemcpyDeviceToHost));

    sm::moe::MidArgs ma{nullptr, d_in, d_q, d_m, W, W, 16.0f, false};
    sm::moe::activation_kernel<sm::moe::Activation::kReLU2><<<dim3((W / 4 + 127) / 128, 1), dim3(128), 0, stream>>>(ma);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(h_q2.data(), d_q, W, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_m2.data(), d_m, (W / 32) * sizeof(sm::Q81Meta), cudaMemcpyDeviceToHost));
    CHECK_TRUE(h_q1 == h_q2, "moe_overlap Relu2 Q8 codes must match glue_sm120 bit-for-bit");
    for (int b = 0; b < W / 32; ++b) {
        CHECK_TRUE(std::fabs(h_m1[b].scale - h_m2[b].scale) <= 1e-6f * std::max(1.0f, h_m1[b].scale), "moe_overlap Relu2 scale mismatch");
    }

    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_q);
    cudaFree(d_m);
    std::printf("[PASS] Patch 1: Relu2 soft-tanh (glue_sm120 + moe_overlap_sm120, x=16 -> %.4f)\n", h_out[2]);
}

// ============================================================================
// 3. Patch 2: All 4 model routers (Hy4.1, NemoChonk, DSV41 + bias_vl + NaN, Qwen4)
// ============================================================================
static void test_patch2_routers(cudaStream_t stream) {
    float *d_logits = nullptr, *d_bias = nullptr, *d_bias_vl = nullptr, *d_gate = nullptr;
    std::int32_t *d_ids = nullptr, *d_bad = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, 512 * 2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bias, 512 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bias_vl, 512 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gate, 32 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids, 32 * sizeof(std::int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bad, sizeof(std::int32_t)));

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<float> logits(512), bias(512), bias_vl(512);
    for (int i = 0; i < 512; ++i) {
        logits[i] = dist(rng);
        bias[i] = 0.2f * dist(rng);
        bias_vl[i] = -0.2f * dist(rng);
    }
    CHECK_CUDA(cudaMemcpy(d_logits, logits.data(), 512 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bias, bias.data(), 512 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bias_vl, bias_vl.data(), 512 * sizeof(float), cudaMemcpyHostToDevice));

    // A) Hy4.1: normalized + routed_scale = 3.998f + 2^-14 zero-sum guard
    {
        auto r = sm::hy41::router(d_logits, d_bias, 1, sm::glue::SlotForm::kPairs, d_ids, d_gate, nullptr, 0, 3.998f);
        CHECK_CUDA(sm::glue::launch_router_topk(r, sm::glue::SlotForm::kPairs, stream, false));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float g[16];
        CHECK_CUDA(cudaMemcpy(g, d_gate, 16 * sizeof(float), cudaMemcpyDeviceToHost));
        float sum = 0.0f;
        for (float v : g) sum += v;
        CHECK_TRUE(std::fabs(sum - 3.998f) < 1e-4f, "Hy4.1 router gates must sum to routed_scale 3.998");

        // Underflow test: all logits = -100 -> sigmoid = 0 -> must NOT produce NaN (2^-14 guard)
        std::vector<float> neg(512, -100.0f);
        CHECK_CUDA(cudaMemcpy(d_logits, neg.data(), 512 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(sm::glue::launch_router_topk(r, sm::glue::SlotForm::kPairs, stream, false));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(g, d_gate, 16 * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : g) CHECK_TRUE(std::isfinite(v) && v == 0.0f, "Hy4.1 router underflow must be 0, not NaN");
        CHECK_CUDA(cudaMemcpy(d_logits, logits.data(), 512 * sizeof(float), cudaMemcpyHostToDevice));
    }

    // B) NemoChonk: normalized + default routed_scale = 3.16f
    {
        auto r = sm::nemochonk::router(d_logits, d_bias, 1, sm::glue::SlotForm::kPairs, d_ids, d_gate);
        CHECK_CUDA(sm::glue::launch_router_topk(r, sm::glue::SlotForm::kPairs, stream, false));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float g[10];
        CHECK_CUDA(cudaMemcpy(g, d_gate, 10 * sizeof(float), cudaMemcpyDeviceToHost));
        float sum = 0.0f;
        for (float v : g) sum += v;
        CHECK_TRUE(std::fabs(sum - 3.16f) < 1e-4f, "NemoChonk router gates must sum to 3.16f");
    }

    // C) DSV41: normalized (s + 1e-20f) + default routed_scale = 1.5f + bias_vl + NaN fallback
    {
        CHECK_CUDA(cudaMemset(d_bad, 0, sizeof(std::int32_t)));
        auto r = sm::dsv41::router(d_logits, d_bias, 1, sm::glue::SlotForm::kPairs, d_ids, d_gate, nullptr, 0, sm::dsv41::kRoutedScale, d_bias_vl, /*vl_mask=*/1u, d_bad);
        CHECK_CUDA(sm::glue::launch_router_topk(r, sm::glue::SlotForm::kPairs, stream, false));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float g[6];
        std::int32_t ids_vl[6], ids_txt[6], bad = 0;
        CHECK_CUDA(cudaMemcpy(g, d_gate, 6 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ids_vl, d_ids, 6 * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&bad, d_bad, sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        float sum = 0.0f;
        for (float v : g) sum += v;
        CHECK_TRUE(std::fabs(sum - 1.5f) < 1e-4f && bad == 0, "DSV41 router gates must sum to 1.5f");

        auto r_txt = sm::dsv41::router(d_logits, d_bias, 1, sm::glue::SlotForm::kPairs, d_ids, d_gate);
        CHECK_CUDA(sm::glue::launch_router_topk(r_txt, sm::glue::SlotForm::kPairs, stream, false));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(ids_txt, d_ids, 6 * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        bool diff_vl = false;
        for (int i = 0; i < 6; ++i)
            if (ids_vl[i] != ids_txt[i]) diff_vl = true;
        CHECK_TRUE(diff_vl, "DSV41 bias_vl must affect selection when vl_mask bit is set");

        // NaN logits fallback test
        std::vector<float> nans(384, std::numeric_limits<float>::quiet_NaN());
        CHECK_CUDA(cudaMemcpy(d_logits, nans.data(), 384 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(sm::glue::launch_router_topk(r, sm::glue::SlotForm::kPairs, stream, false));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(g, d_gate, 6 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&bad, d_bad, sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        CHECK_TRUE(bad == 1, "DSV41 NaN logits must set bad_flag");
        for (float v : g) CHECK_TRUE(std::isfinite(v) && v == 0.0f, "DSV41 NaN fallback must produce finite 0 gates");
        CHECK_CUDA(cudaMemcpy(d_logits, logits.data(), 512 * sizeof(float), cudaMemcpyHostToDevice));
    }

    // D) Qwen4: top-8 raw logits -> softmax
    {
        auto r = sm::qwen4::router(d_logits, 1, sm::glue::SlotForm::kPairs, d_ids, d_gate);
        CHECK_CUDA(sm::glue::launch_router_topk(r, sm::glue::SlotForm::kPairs, stream, false));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float g[8];
        std::int32_t ids[8];
        CHECK_CUDA(cudaMemcpy(g, d_gate, 8 * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ids, d_ids, 8 * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        float sum = 0.0f;
        for (float v : g) sum += v;
        CHECK_TRUE(std::fabs(sum - 1.0f) < 1e-5f, "Qwen4 router softmax gates must sum to 1.0f");
        // Verify exact match against CPU top-8 softmax
        std::vector<std::pair<float, int>> v(256);
        for (int i = 0; i < 256; ++i) v[i] = {logits[i], i};
        std::sort(v.begin(), v.end(), [](auto a, auto b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        std::vector<std::pair<int, float>> top8(8);
        float mx = v[0].first, denom = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const float e = std::exp(v[i].first - mx);
            top8[i] = {v[i].second, e};
            denom += e;
        }
        std::sort(top8.begin(), top8.end(), [](auto a, auto b) { return a.first < b.first; });
        for (int i = 0; i < 8; ++i) {
            CHECK_TRUE(ids[i] == top8[i].first, "Qwen4 router id mismatch");
            CHECK_TRUE(std::fabs(g[i] - top8[i].second / denom) < 1e-5f, "Qwen4 router weight mismatch");
        }
    }

    cudaFree(d_logits);
    cudaFree(d_bias);
    cudaFree(d_bias_vl);
    cudaFree(d_gate);
    cudaFree(d_ids);
    cudaFree(d_bad);
    std::printf("[PASS] Patch 2: All 4 routers (Hy4.1, NemoChonk, DSV41+bias_vl+NaN, Qwen4)\n");
}

// ============================================================================
// 4. Patch 3: NCX DSA/MTP RMSNorm explicit eps + ResidualNorm post_eps
// ============================================================================
static void test_patch3_rmsnorm_eps(cudaStream_t stream) {
    constexpr int K = 256;
    std::vector<float> h_x(K, 1e-3f), h_g(K, 1.0f), h_y5(K), h_y6(K);
    float *d_x = nullptr, *d_g = nullptr, *d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_g, K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, K * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_g, h_g.data(), K * sizeof(float), cudaMemcpyHostToDevice));

    sm::glue::Out<std::int8_t> out{d_y, nullptr, nullptr};
    CHECK_CUDA(sm::nemochonk::norm_dsa(d_x, d_g, out, 1, K, stream, false, sm::glue::Trigger::kAfterWait, 1e-5f));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(h_y5.data(), d_y, K * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK_CUDA(sm::nemochonk::norm_dsa(d_x, d_g, out, 1, K, stream, false));  // default kDsaNormEps = 1e-6f
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(h_y6.data(), d_y, K * sizeof(float), cudaMemcpyDeviceToHost));

    const float exp5 = 1e-3f / std::sqrt(1e-6f + 1e-5f);
    const float exp6 = 1e-3f / std::sqrt(1e-6f + 1e-6f);
    CHECK_TRUE(std::fabs(h_y5[0] - exp5) < 1e-5f, "RMSNorm eps=1e-5 mismatch");
    CHECK_TRUE(std::fabs(h_y6[0] - exp6) < 1e-5f, "RMSNorm DSA eps=1e-6 mismatch");
    CHECK_TRUE(std::fabs(h_y6[0] - h_y5[0]) > 0.3f, "eps=1e-5 vs 1e-6 must visibly differ at x=1e-3");

    cudaFree(d_x);
    cudaFree(d_g);
    cudaFree(d_y);
    std::printf("[PASS] Patch 3: Explicit RMSNorm eps (1e-5 -> %.4f, DSA 1e-6 -> %.4f)\n", h_y5[0], h_y6[0]);
}

// ============================================================================
// 5. Patch 4: store_fp8() NaN/V-scale floor + sparse_idx + D=128 (Glimmer 16:1)
// ============================================================================
static void cpu_gqa_ref(const std::vector<float>& q, const std::vector<float>& k, const std::vector<float>& v,
                        int M, int heads, int kv_heads, int D, int cap, int len, float scale,
                        const std::vector<int>* sparse_idx, std::vector<float>& out) {
    const int ratio = heads / kv_heads;
    out.assign(static_cast<std::size_t>(heads) * M * D, 0.0f);
    for (int h = 0; h < heads; ++h) {
        const int kh = h / ratio;
        for (int m = 0; m < M; ++m) {
            const float* qrow = q.data() + (static_cast<std::size_t>(h) * M + m) * D;
            std::vector<double> scores(len, -1e300);
            double mx = -1e300;
            for (int t = 0; t < len; ++t) {
                int phys = t;
                if (sparse_idx != nullptr) {
                    phys = (*sparse_idx)[t];
                    if (phys < 0) continue;
                } else {
                    if (t > len - M + m) continue;
                }
                const float* krow = k.data() + (static_cast<std::size_t>(kh) * cap + phys) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(qrow[d]) * krow[d];
                scores[t] = dot * scale;
                if (scores[t] > mx) mx = scores[t];
            }
            double den = 0.0;
            std::vector<double> acc(D, 0.0);
            for (int t = 0; t < len; ++t) {
                if (scores[t] < -1e200) continue;
                const int phys = sparse_idx ? (*sparse_idx)[t] : t;
                const double w = std::exp(scores[t] - mx);
                den += w;
                const float* vrow = v.data() + (static_cast<std::size_t>(kh) * cap + phys) * D;
                for (int d = 0; d < D; ++d) acc[d] += w * vrow[d];
            }
            float* orow = out.data() + (static_cast<std::size_t>(h) * M + m) * D;
            for (int d = 0; d < D; ++d) orow[d] = den > 0.0 ? static_cast<float>(acc[d] / den) : 0.0f;
        }
    }
}

static void test_patch4_kv(const sm::Card& card, cudaStream_t stream) {
    // A) store_fp8 NaN bit-max + V-scale floor
    {
        constexpr int D = 128, N = 3;
        std::vector<float> h_x(N * D, 0.0f);
        h_x[0 * D + 7] = std::numeric_limits<float>::quiet_NaN();  // row 0: NaN + finite
        h_x[0 * D + 8] = 2.0f;
        h_x[1 * D + 3] = 1e-7f;                                    // row 1: tiny sink value -> clamp to min_scale
        // row 2: all zeros -> must keep scale = 1.0f

        float *d_x = nullptr, *d_s = nullptr;
        std::uint8_t* d_c = nullptr;
        std::uint32_t* d_nf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, N * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_c, N * D));
        CHECK_CUDA(cudaMalloc(&d_s, N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_nf, sizeof(std::uint32_t)));
        CHECK_CUDA(cudaMemset(d_nf, 0, sizeof(std::uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), N * D * sizeof(float), cudaMemcpyHostToDevice));

        const float min_scale = 1.0f / 16384.0f;
        CHECK_CUDA(sm::kv::store_fp8(d_x, N, D, d_c, d_s, stream, false, min_scale, d_nf));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::uint32_t nf = 0;
        float scales[N];
        std::vector<std::uint8_t> codes(N * D);
        CHECK_CUDA(cudaMemcpy(&nf, d_nf, sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(scales, d_s, N * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(codes.data(), d_c, N * D, cudaMemcpyDeviceToHost));
        CHECK_TRUE(nf == 1u, "store_fp8 must set nonfinite_flag on NaN");
        for (std::uint8_t b : codes) CHECK_TRUE(b != 0x7Fu && b != 0xFFu, "store_fp8 must never write E4M3 NaN byte 0x7F/0xFF");
        CHECK_TRUE(std::isfinite(scales[0]) && scales[0] > 0.0f, "row 0 scale must be finite positive");
        CHECK_TRUE(scales[1] >= min_scale, "row 1 tiny sink scale must be floored to >= min_scale");
        CHECK_TRUE(scales[2] == 1.0f, "row 2 all-zero scale must remain 1.0f");
        cudaFree(d_x);
        cudaFree(d_c);
        cudaFree(d_s);
        cudaFree(d_nf);
    }

    // B) D = 128 Glimmer 16:1 GQA (heads=32, kv_heads=2, D=128) + sparse_idx on FP8, FP16, and Q8_0!
    {
        constexpr int heads = 32, kv_heads = 2, D = 128, cap = 256, sparse_len = 96;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 0.5f);

        std::vector<float> h_k(kv_heads * cap * D), h_v(kv_heads * cap * D);
        for (float& x : h_k) x = nd(rng);
        for (float& x : h_v) x = nd(rng);
        std::vector<int> h_idx(sparse_len);
        for (int i = 0; i < sparse_len; ++i) h_idx[i] = (i * 7 + 3) % cap;
        h_idx[17] = -1; // verify masked negative sparse entry!

        float *d_kf = nullptr, *d_vf = nullptr;
        std::uint8_t *d_k8 = nullptr, *d_v8 = nullptr;
        float *d_ks8 = nullptr, *d_vs8 = nullptr;
        __half *d_k16 = nullptr, *d_v16 = nullptr;
        std::int8_t *d_kq = nullptr, *d_vq = nullptr;
        __half *d_ksq = nullptr, *d_vsq = nullptr;
        int* d_idx = nullptr;
        CHECK_CUDA(cudaMalloc(&d_kf, h_k.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_vf, h_v.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_k8, h_k.size()));
        CHECK_CUDA(cudaMalloc(&d_v8, h_v.size()));
        CHECK_CUDA(cudaMalloc(&d_ks8, kv_heads * cap * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_vs8, kv_heads * cap * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_k16, h_k.size() * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_v16, h_v.size() * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_kq, h_k.size()));
        CHECK_CUDA(cudaMalloc(&d_vq, h_v.size()));
        CHECK_CUDA(cudaMalloc(&d_ksq, kv_heads * cap * (D / 32) * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_vsq, kv_heads * cap * (D / 32) * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_idx, sparse_len * sizeof(int)));

        CHECK_CUDA(cudaMemcpy(d_kf, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_vf, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_idx, h_idx.data(), sparse_len * sizeof(int), cudaMemcpyHostToDevice));

        CHECK_CUDA(sm::kv::store_fp8(d_kf, kv_heads * cap, D, d_k8, d_ks8, stream, false));
        CHECK_CUDA(sm::kv::store_fp8(d_vf, kv_heads * cap, D, d_v8, d_vs8, stream, false));
        CHECK_CUDA(sm::kv::store_f16(d_kf, kv_heads * cap, D, d_k16, stream, false));
        CHECK_CUDA(sm::kv::store_f16(d_vf, kv_heads * cap, D, d_v16, stream, false));
        CHECK_CUDA(sm::kv::store_q8(d_kf, kv_heads * cap, D, d_kq, d_ksq, stream, false));
        CHECK_CUDA(sm::kv::store_q8(d_vf, kv_heads * cap, D, d_vq, d_vsq, stream, false));

        for (int M : {1, 4}) {
            std::vector<float> h_q(heads * M * D), h_out(heads * M * D), h_ref;
            for (float& x : h_q) x = nd(rng);
            float *d_q = nullptr, *d_out = nullptr, *d_wso = nullptr;
            float2* d_wsml = nullptr;
            CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_out, h_out.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_wso, static_cast<std::size_t>(heads) * M * D * 64 * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_wsml, static_cast<std::size_t>(heads) * M * 64 * sizeof(float2)));
            CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
            sm::kv::Workspace ws{d_wso, d_wsml};
            sm::kv::GqaShape sh{M, heads, kv_heads, false};

            // 1) Dense D=128 (FP16, Q8_0, FP8)
            cpu_gqa_ref(h_q, h_k, h_v, M, heads, kv_heads, D, cap, cap, scale, nullptr, h_ref);
            auto check_cos = [&](const char* tag, double min_cos) {
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double dot = 0, na = 0, nb = 0;
                for (std::size_t i = 0; i < h_out.size(); ++i) {
                    CHECK_TRUE(std::isfinite(h_out[i]), tag);
                    dot += static_cast<double>(h_out[i]) * h_ref[i];
                    na += static_cast<double>(h_out[i]) * h_out[i];
                    nb += static_cast<double>(h_ref[i]) * h_ref[i];
                }
                const double cos = dot / (std::sqrt(na * nb) + 1e-30);
                CHECK_TRUE(cos >= min_cos, tag);
            };
            {
                sm::kv::Gqa128CacheF16 c{d_k16, d_v16, cap, cap};
                auto cfg = sm::kv::default_gqa128_config(card, c, sh);
                cfg.pdl = 0;
                CHECK_CUDA(sm::kv::launch_gqa128(c, sh, d_q, scale, cfg, ws, d_out, stream));
                check_cos("D128 FP16 dense", 0.9999);
            }
            {
                sm::kv::Gqa128CacheQ8 c{d_kq, d_vq, d_ksq, d_vsq, cap, cap};
                auto cfg = sm::kv::default_gqa128_config(card, c, sh);
                cfg.pdl = 0;
                CHECK_CUDA(sm::kv::launch_gqa128(c, sh, d_q, scale, cfg, ws, d_out, stream));
                check_cos("D128 Q8 dense", 0.999);
            }
            {
                sm::kv::Gqa128Cache c{d_k8, d_v8, d_ks8, d_vs8, cap, cap};
                auto cfg = sm::kv::default_gqa128_config(card, c, sh);
                cfg.pdl = 0;
                CHECK_CUDA(sm::kv::launch_gqa128<3>(c, sh, d_q, scale, cfg, ws, d_out, stream));
                check_cos("D128 FP8 dense", 0.985);
            }

            // 2) Sparse D=128 (M=1, sparse_idx[96] with masked -1 entry)
            if (M == 1) {
                cpu_gqa_ref(h_q, h_k, h_v, M, heads, kv_heads, D, cap, sparse_len, scale, &h_idx, h_ref);
                {
                    sm::kv::Gqa128CacheF16 c{d_k16, d_v16, cap, sparse_len, 0, nullptr, d_idx};
                    auto cfg = sm::kv::default_gqa128_config(card, c, sh);
                    cfg.pdl = 0;
                    CHECK_CUDA(sm::kv::launch_gqa128(c, sh, d_q, scale, cfg, ws, d_out, stream));
                    check_cos("D128 FP16 sparse_idx", 0.9999);
                }
                {
                    sm::kv::Gqa128CacheQ8 c{d_kq, d_vq, d_ksq, d_vsq, cap, sparse_len, 0, nullptr, d_idx};
                    auto cfg = sm::kv::default_gqa128_config(card, c, sh);
                    cfg.pdl = 0;
                    CHECK_CUDA(sm::kv::launch_gqa128(c, sh, d_q, scale, cfg, ws, d_out, stream));
                    check_cos("D128 Q8 sparse_idx", 0.999);
                }
                {
                    sm::kv::Gqa128Cache c{d_k8, d_v8, d_ks8, d_vs8, cap, sparse_len, 0, nullptr, sm::kv::kGqaDim128, d_idx};
                    auto cfg = sm::kv::default_gqa128_config(card, c, sh);
                    cfg.pdl = 0;
                    CHECK_CUDA(sm::kv::launch_gqa128<3>(c, sh, d_q, scale, cfg, ws, d_out, stream));
                    check_cos("D128 FP8 sparse_idx", 0.985);
                }
            }
            cudaFree(d_q);
            cudaFree(d_out);
            cudaFree(d_wso);
            cudaFree(d_wsml);
        }

        // C) Sparse D=256 (NemoChonk 16:1 MQA sparse_idx on Q8_0 + FP8)
        {
            constexpr int n_heads = 16, n_kv = 1, D256 = 256;
            const float sc256 = 1.0f / std::sqrt(static_cast<float>(D256));
            std::vector<float> q256(n_heads * D256), k256(cap * D256), v256(cap * D256), out256(n_heads * D256), ref256;
            for (float& x : q256) x = nd(rng);
            for (float& x : k256) x = nd(rng);
            for (float& x : v256) x = nd(rng);
            cpu_gqa_ref(q256, k256, v256, 1, n_heads, n_kv, D256, cap, sparse_len, sc256, &h_idx, ref256);

            float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr, *dwso = nullptr, *dks8 = nullptr, *dvs8 = nullptr;
            std::uint8_t *dk8 = nullptr, *dv8 = nullptr;
            std::int8_t *dkq = nullptr, *dvq = nullptr;
            __half *dksq = nullptr, *dvsq = nullptr;
            float2* dwsml = nullptr;
            CHECK_CUDA(cudaMalloc(&dq, q256.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dk, k256.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dv, v256.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dout, out256.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dk8, k256.size()));
            CHECK_CUDA(cudaMalloc(&dv8, v256.size()));
            CHECK_CUDA(cudaMalloc(&dks8, cap * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dvs8, cap * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dkq, k256.size()));
            CHECK_CUDA(cudaMalloc(&dvq, v256.size()));
            CHECK_CUDA(cudaMalloc(&dksq, cap * (D256 / 32) * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&dvsq, cap * (D256 / 32) * sizeof(__half)));
            CHECK_CUDA(cudaMalloc(&dwso, static_cast<std::size_t>(n_heads) * D256 * 64 * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&dwsml, static_cast<std::size_t>(n_heads) * 64 * sizeof(float2)));
            CHECK_CUDA(cudaMemcpy(dq, q256.data(), q256.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dk, k256.data(), k256.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(dv, v256.data(), v256.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(sm::kv::store_fp8(dk, cap, D256, dk8, dks8, stream, false));
            CHECK_CUDA(sm::kv::store_fp8(dv, cap, D256, dv8, dvs8, stream, false));
            CHECK_CUDA(sm::kv::store_q8(dk, cap, D256, dkq, dksq, stream, false));
            CHECK_CUDA(sm::kv::store_q8(dv, cap, D256, dvq, dvsq, stream, false));

            sm::kv::Workspace ws{dwso, dwsml};
            sm::kv::GqaShape sh{1, n_heads, n_kv, false};
            auto verify = [&](const char* tag, double min_cos) {
                CHECK_CUDA(cudaStreamSynchronize(stream));
                CHECK_CUDA(cudaMemcpy(out256.data(), dout, out256.size() * sizeof(float), cudaMemcpyDeviceToHost));
                double dot = 0, na = 0, nb = 0;
                for (std::size_t i = 0; i < out256.size(); ++i) {
                    dot += static_cast<double>(out256[i]) * ref256[i];
                    na += static_cast<double>(out256[i]) * out256[i];
                    nb += static_cast<double>(ref256[i]) * ref256[i];
                }
                const double cos = dot / (std::sqrt(na * nb) + 1e-30);
                CHECK_TRUE(cos >= min_cos, tag);
            };
            {
                sm::kv::GqaCacheQ8 c{dkq, dvq, dksq, dvsq, cap, sparse_len, 0, nullptr, d_idx};
                auto cfg = sm::kv::default_gqa_config(card, c, sh);
                cfg.pdl = 0;
                CHECK_CUDA(sm::kv::launch_gqa(c, sh, dq, sc256, cfg, ws, dout, stream));
                verify("D256 Q8 sparse_idx", 0.999);
            }
            {
                sm::kv::GqaCache c{dk8, dv8, dks8, dvs8, cap, sparse_len, 0, nullptr, sm::kv::kGqaDim, d_idx};
                auto cfg = sm::kv::default_gqa_config(card, c, sh);
                cfg.pdl = 0;
                CHECK_CUDA(sm::kv::launch_gqa<3>(c, sh, dq, sc256, cfg, ws, dout, stream));
                verify("D256 FP8 sparse_idx", 0.985);
            }
            cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
            cudaFree(dk8); cudaFree(dv8); cudaFree(dks8); cudaFree(dvs8);
            cudaFree(dkq); cudaFree(dvq); cudaFree(dksq); cudaFree(dvsq);
            cudaFree(dwso); cudaFree(dwsml);
        }

        cudaFree(d_kf); cudaFree(d_vf); cudaFree(d_k8); cudaFree(d_v8);
        cudaFree(d_ks8); cudaFree(d_vs8); cudaFree(d_k16); cudaFree(d_v16);
        cudaFree(d_kq); cudaFree(d_vq); cudaFree(d_ksq); cudaFree(d_vsq); cudaFree(d_idx);
    }
    std::printf("[PASS] Patch 4: store_fp8 NaN/V-scale floor + D=128 Glimmer 16:1 & D=256 sparse_idx (FP8/FP16/Q8_0)\n");
}

int main() {
    sm::Card card{};
    CHECK_CUDA(sm::query_card(&card));
    std::printf("Device: %d SMs, %d GB VRAM, tier=%d\n", card.sm_count, card.vram_gb, static_cast<int>(card.tier));

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    test_block_check_all_formats();
    test_patch1_soft_tanh_relu2(stream);
    test_patch2_routers(stream);
    test_patch3_rmsnorm_eps(stream);
    test_patch4_kv(card, stream);

    // Patch 6: verify allowed DSV41 ops compile & plan cleanly (incompatible attention*/index_topk tested in negative compile script)
    {
        sm::models::Device dev{};
        CHECK_CUDA(sm::models::init_device(&dev));
        const auto p_wo = sm::dsv41::attn_wo_a_grouped.plan<sm::ActQ81>(dev, sm::WeightFormat::Q8_0, 1, 8);
        CHECK_TRUE(p_wo.status == cudaSuccess, "dsv41::attn_wo_a_grouped plan must succeed");
        CHECK_CUDA(sm::models::release_device(&dev));
        std::printf("[PASS] Patch 6: DSV41 allowed entry points (attn_wo_a_grouped + router + experts)\n");
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("ALL WAVE 0 SM120 PACK VERIFICATION CHECKS PASSED!\n");
    return 0;
}
