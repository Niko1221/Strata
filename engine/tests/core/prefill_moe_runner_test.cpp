// SPDX-License-Identifier: MIT
// tests/core/prefill_moe_runner_test.cpp - CPU tests for strata::prefill::run_moe_experts.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/prefill/moe_runner.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

using strata::execution::PrefillExpertKind;
using strata::prefill::MoeBatchView;
using strata::prefill::MoeExpertAdapter;
using strata::prefill::MoeGeomView;
using strata::prefill::MoeLaunchOptions;
using strata::prefill::MoeLaunchResult;
using strata::prefill::run_moe_experts;

namespace {

int g_pass = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "prefill_moe_runner_test line %d failed: %s\n", line, expr);
        std::exit(1);
    }
    ++g_pass;
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct MockState {
    int quant_calls = 0;
    bool quant_ok = true;
    int fail_batch_idx = -1;
    int fp32_batch_idx = -1;
    int non_p1a_batch_idx = -1;
    bool return_f16 = true;
    bool return_p1a = false;
    std::vector<std::pair<int, int>> ranges{};
    std::vector<const std::uint8_t*> first_ptrs{};
};

bool mock_quant(void* ctx, const float*, std::int64_t, std::int64_t, void*, void*) {
    auto* st = static_cast<MockState*>(ctx);
    ++st->quant_calls;
    return st->quant_ok;
}

MoeLaunchResult mock_run(void* ctx, const MoeLaunchOptions&, const MoeGeomView&, const MoeBatchView& batch,
                         int, std::int64_t, const void*, const void*, const std::int32_t*, void*, float*, void*) {
    auto* st = static_cast<MockState*>(ctx);
    const int idx = static_cast<int>(st->ranges.size());
    st->ranges.push_back({batch.e0, batch.e1});
    st->first_ptrs.push_back(batch.blobs[0]);
    if (idx == st->fail_batch_idx) {
        return {false, true, true, 0};
    }
    const bool f16 = st->return_f16 && (idx != st->fp32_batch_idx);
    const bool p1a = st->return_p1a && (idx != st->non_p1a_batch_idx);
    return {true, f16, p1a, 1};
}

std::vector<std::uint8_t> make_dummy_bytes(int n) {
    return std::vector<std::uint8_t>(static_cast<std::size_t>(n), 0x5Au);
}

std::vector<const std::uint8_t*> make_blob_ptrs(const std::vector<std::uint8_t>& buf) {
    std::vector<const std::uint8_t*> ptrs(buf.size());
    for (std::size_t i = 0; i < buf.size(); ++i) ptrs[i] = &buf[i];
    return ptrs;
}

void test_batch_splitting_and_clamping() {
    auto buf = make_dummy_bytes(512);
    auto ptrs = make_blob_ptrs(buf);
    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::int32_t src[1] = {0};
    float dm[4] = {};
    MoeGeomView geom{40, 40, 128, 128, 64, 128};

    // Non-wide batch clamps max_batch=512 down to 128.
    {
        MockState st{};
        MoeExpertAdapter ad{&st, mock_quant, mock_run};
        MoeLaunchOptions opts{};
        opts.kind = PrefillExpertKind::fused_int8;
        opts.want_dm16 = true;
        opts.wide_batch = false;
        opts.max_batch = 512;
        const auto res = run_moe_experts(ad, opts, geom, 300, ptrs.data(), 10, x, 1, 4,
                                         nullptr, nullptr, src, nullptr, dm, nullptr);
        CHECK(res.ok);
        CHECK(res.dm_is_f16);
        CHECK(!res.p1a_used);
        CHECK(res.batches_run == 3);
        CHECK(st.quant_calls == 1);
        CHECK(st.ranges.size() == 3);
        CHECK(st.ranges[0].first == 0 && st.ranges[0].second == 128);
        CHECK(st.ranges[1].first == 128 && st.ranges[1].second == 256);
        CHECK(st.ranges[2].first == 256 && st.ranges[2].second == 300);
        CHECK(st.first_ptrs[0] == ptrs[0]);
        CHECK(st.first_ptrs[1] == ptrs[128]);
        CHECK(st.first_ptrs[2] == ptrs[256]);
    }

    // Wide batch clamps max_batch=512 down to 256.
    {
        MockState st{};
        st.return_p1a = true;
        MoeExpertAdapter ad{&st, mock_quant, mock_run};
        MoeLaunchOptions opts{};
        opts.kind = PrefillExpertKind::nvfp4_w4a4_tc;
        opts.want_dm16 = true;
        opts.wide_batch = true;
        opts.max_batch = 512;
        const auto res = run_moe_experts(ad, opts, geom, 512, ptrs.data(), 10, x, 1, 4,
                                         nullptr, nullptr, src, nullptr, dm, nullptr);
        CHECK(res.ok);
        CHECK(res.dm_is_f16);
        CHECK(res.p1a_used);
        CHECK(res.batches_run == 2);
        CHECK(st.quant_calls == 1);
        CHECK(st.ranges[0].first == 0 && st.ranges[0].second == 256);
        CHECK(st.ranges[1].first == 256 && st.ranges[1].second == 512);
    }
}

void test_early_abort_and_mixed_f16_downgrade() {
    auto buf = make_dummy_bytes(256);
    auto ptrs = make_blob_ptrs(buf);
    MoeGeomView geom{};

    // Failure on batch 1 stops before batch 2 and keeps dm_is_f16 false.
    {
        MockState st{};
        st.fail_batch_idx = 1;
        MoeExpertAdapter ad{&st, mock_quant, mock_run};
        MoeLaunchOptions opts{};
        opts.kind = PrefillExpertKind::fused_int8;
        opts.want_dm16 = true;
        opts.max_batch = 64;
        const auto res = run_moe_experts(ad, opts, geom, 192, ptrs.data(), 16, nullptr, 0, 0,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(!res.ok);
        CHECK(!res.dm_is_f16);
        CHECK(!res.p1a_used);
        CHECK(res.batches_run == 1);
        CHECK(st.ranges.size() == 2);
    }

    // Batch 1 returning FP32 downgrades final dm_is_f16 to false.
    {
        MockState st{};
        st.fp32_batch_idx = 1;
        MoeExpertAdapter ad{&st, mock_quant, mock_run};
        MoeLaunchOptions opts{};
        opts.kind = PrefillExpertKind::fused_int8;
        opts.want_dm16 = true;
        opts.max_batch = 64;
        const auto res = run_moe_experts(ad, opts, geom, 192, ptrs.data(), 16, nullptr, 0, 0,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(res.ok);
        CHECK(!res.dm_is_f16);
        CHECK(res.batches_run == 3);
    }

    // want_dm16=false never reports dm_is_f16=true even if adapter says true.
    {
        MockState st{};
        st.return_f16 = true;
        MoeExpertAdapter ad{&st, mock_quant, mock_run};
        MoeLaunchOptions opts{};
        opts.kind = PrefillExpertKind::fused_int8;
        opts.want_dm16 = false;
        opts.max_batch = 64;
        const auto res = run_moe_experts(ad, opts, geom, 64, ptrs.data(), 16, nullptr, 0, 0,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(res.ok);
        CHECK(!res.dm_is_f16);
    }
}

void test_quant_failure_and_invalid_inputs() {
    auto buf = make_dummy_bytes(16);
    auto ptrs = make_blob_ptrs(buf);
    const float x[4] = {};
    MoeGeomView geom{};

    // quantize_act failure aborts before any batch runs.
    {
        MockState st{};
        st.quant_ok = false;
        MoeExpertAdapter ad{&st, mock_quant, mock_run};
        MoeLaunchOptions opts{};
        opts.kind = PrefillExpertKind::fused_int8;
        const auto res = run_moe_experts(ad, opts, geom, 16, ptrs.data(), 4, x, 1, 4,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(!res.ok);
        CHECK(res.batches_run == 0);
        CHECK(st.quant_calls == 1);
        CHECK(st.ranges.empty());
    }

    // n_expert == 0 succeeds with 0 batches.
    {
        MockState st{};
        MoeExpertAdapter ad{&st, mock_quant, mock_run};
        MoeLaunchOptions opts{};
        opts.kind = PrefillExpertKind::fallback_reference;
        const auto res = run_moe_experts(ad, opts, geom, 0, nullptr, 0, nullptr, 0, 0,
                                         nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(res.ok);
        CHECK(res.batches_run == 0);
        CHECK(!res.dm_is_f16);
    }

    // Null run_batch, negative counts, null expert_blobs, max_batch <= 0.
    {
        MockState st{};
        MoeExpertAdapter null_ad{&st, mock_quant, nullptr};
        MoeLaunchOptions opts{};
        opts.kind = PrefillExpertKind::fused_int8;
        CHECK(!run_moe_experts(null_ad, opts, geom, 1, ptrs.data(), 1, nullptr, 0, 0,
                               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr).ok);

        MoeExpertAdapter ad{&st, mock_quant, mock_run};
        CHECK(!run_moe_experts(ad, opts, geom, -1, ptrs.data(), 1, nullptr, 0, 0,
                               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr).ok);
        CHECK(!run_moe_experts(ad, opts, geom, 4, nullptr, 1, nullptr, 0, 0,
                               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr).ok);
        opts.max_batch = 0;
        CHECK(!run_moe_experts(ad, opts, geom, 4, ptrs.data(), 1, nullptr, 0, 0,
                               nullptr, nullptr, nullptr, nullptr, nullptr, nullptr).ok);
    }
}

void test_stateless_independent_calls() {
    auto buf = make_dummy_bytes(32);
    auto ptrs = make_blob_ptrs(buf);
    MoeGeomView geom{};
    MockState st_a{};
    MockState st_b{};
    st_a.return_f16 = true;
    st_b.return_f16 = false;
    MoeExpertAdapter ad_a{&st_a, nullptr, mock_run};
    MoeExpertAdapter ad_b{&st_b, nullptr, mock_run};
    MoeLaunchOptions opts{};
    opts.kind = PrefillExpertKind::mxfp8_tc;
    opts.want_dm16 = true;
    opts.max_batch = 16;

    const auto ra = run_moe_experts(ad_a, opts, geom, 32, ptrs.data(), 8, nullptr, 0, 0,
                                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    const auto rb = run_moe_experts(ad_b, opts, geom, 32, ptrs.data(), 8, nullptr, 0, 0,
                                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(ra.ok && ra.dm_is_f16 && ra.batches_run == 2);
    CHECK(rb.ok && !rb.dm_is_f16 && rb.batches_run == 2);
}

} // namespace

int main() {
    test_batch_splitting_and_clamping();
    test_early_abort_and_mixed_f16_downgrade();
    test_quant_failure_and_invalid_inputs();
    test_stateless_independent_calls();
    std::printf("prefill_moe_runner_test: %d checks passed\n", g_pass);
    return 0;
}
