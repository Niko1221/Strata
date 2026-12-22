// SPDX-License-Identifier: MIT
// tests/core/prefill_workspace_plan_test.cpp - CPU tests for strata::prefill::plan_prefill_workspace.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/prefill/workspace_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

using strata::prefill::BufferSlice;
using strata::prefill::PrefillWorkspacePlan;
using strata::prefill::PrefillWorkspaceRequest;
using strata::prefill::plan_prefill_workspace;

namespace {

int g_pass = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "prefill_workspace_plan_test line %d failed: %s\n", line, expr);
        std::exit(1);
    }
    ++g_pass;
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

PrefillWorkspaceRequest make_qwen4_req(std::int64_t chunk_tokens = 8192) {
    PrefillWorkspaceRequest r{};
    r.n_embd = 2560;
    r.hc = 4;
    r.hc_lr = 512;
    r.n_expert = 512;
    r.top_k = 10;
    r.i_moe = 640;
    r.conv_ch = 8192;
    r.zv = 4096;
    r.zv_pad = 64;
    r.k_kv_w = 512;
    r.k_idx_k = 128;
    r.k_idx_qw = 256;
    r.q_full = 8192;
    r.chunk_tokens = chunk_tokens;
    r.tail_tokens = 256;
    r.max_blocks = 2048;
    r.sel_batch = 256;
    r.attn_batch = 256;
    r.attn_scratch_floats = 1024;
    r.cap = 2048;
    r.ring_slots = 16;
    r.stage_slots = 16;
    r.max_blob_bytes = 2ull << 20;
    r.gemm_scratch_elems = 17ll << 20;
    r.has_source = true;
    r.fused_layout = true;
    r.hc_in_region = true;
    r.fuse_combine_write = true;
    r.gdn_tile_rows = 2048;
    return r;
}

void test_disjoint_helper() {
    CHECK(PrefillWorkspacePlan::disjoint({0, 0}, {0, 100}));
    CHECK(PrefillWorkspacePlan::disjoint({50, 0}, {0, 100}));
    CHECK(PrefillWorkspacePlan::disjoint({0, 256}, {256, 256}));
    CHECK(PrefillWorkspacePlan::disjoint({256, 256}, {0, 256}));
    CHECK(!PrefillWorkspacePlan::disjoint({0, 257}, {256, 256}));
    CHECK(!PrefillWorkspacePlan::disjoint({100, 100}, {150, 10}));
    // Overflow-safe boundary near UINT64_MAX.
    const std::uint64_t hi = (std::numeric_limits<std::uint64_t>::max)() - 16;
    CHECK(PrefillWorkspacePlan::disjoint({0, 16}, {hi, 16}));
    CHECK(!PrefillWorkspacePlan::disjoint({hi, 16}, {hi + 8, 8}));
}

void test_baseline_and_alignment() {
    const auto req = make_qwen4_req(8192);
    const PrefillWorkspacePlan p = plan_prefill_workspace(req);
    CHECK(p.valid);
    CHECK(p.all_aligned(256));
    CHECK(p.bo.offset == p.emb.offset && p.bo.bytes == p.emb.bytes);
    CHECK(p.ple_emb.offset != p.bo.offset);
    CHECK(PrefillWorkspacePlan::disjoint(p.ple_emb, p.bo));
    CHECK(p.gdn_qkv_y_disjoint);
    CHECK(PrefillWorkspacePlan::disjoint(p.gdn_qkv, p.gdn_y));
    CHECK(PrefillWorkspacePlan::disjoint(p.gdn_qkv, p.gdn_y_h));
    CHECK(PrefillWorkspacePlan::disjoint(p.gdn_y, p.gdn_y_h));
    CHECK(p.ring.bytes == static_cast<std::uint64_t>(req.stage_slots) * req.max_blob_bytes);
    CHECK(p.total_bytes >= p.region.end());
    CHECK(p.total_bytes >= p.ring.end());
    CHECK(p.total_bytes >= p.ple_emb.end());
}

void test_ple_alias_no_double_charge() {
    auto r0 = make_qwen4_req(8192);
    r0.alias_ple = false;
    auto r1 = r0;
    r1.alias_ple = true;

    const auto p0 = plan_prefill_workspace(r0);
    const auto p1 = plan_prefill_workspace(r1);
    CHECK(p0.valid && p1.valid);
    CHECK(p1.ple_emb.offset == p1.bo.offset && p1.ple_emb.bytes == p1.bo.bytes);
    CHECK(p1.bo.offset == p1.emb.offset);
    const std::uint64_t expected_saving =
        strata::core::pf_alias_take256(static_cast<std::uint64_t>(r0.chunk_tokens) *
                                       static_cast<std::uint64_t>(r0.n_embd) * sizeof(float));
    CHECK(p0.total_bytes - p1.total_bytes == expected_saving);
}

void test_gdn_alias_and_double_stage_coexistence() {
    auto r_base = make_qwen4_req(8192);
    r_base.alias_gdn = false;
    r_base.gdn_double_stage = false;

    auto r_alias = r_base;
    r_alias.alias_gdn = true;
    r_alias.gdn_double_stage = false;

    auto r_ds = r_base;
    r_ds.alias_gdn = true;
    r_ds.gdn_double_stage = true;

    auto r_hip = r_base;
    r_hip.alias_gdn = true;
    r_hip.gdn_double_stage = true;
    r_hip.is_hip = true;

    const auto p_base = plan_prefill_workspace(r_base);
    const auto p_alias = plan_prefill_workspace(r_alias);
    const auto p_ds = plan_prefill_workspace(r_ds);
    const auto p_hip = plan_prefill_workspace(r_hip);

    CHECK(p_base.valid && p_alias.valid && p_ds.valid && p_hip.valid);
    CHECK(p_base.all_aligned(256) && p_alias.all_aligned(256) && p_ds.all_aligned(256) && p_hip.all_aligned(256));

    // Standard alias (no double_stage): y aliases qkv.
    CHECK(!p_alias.gdn_qkv_y_disjoint);
    CHECK(p_alias.gdn_y.offset == p_alias.gdn_qkv.offset);
    CHECK(!PrefillWorkspacePlan::disjoint(p_alias.gdn_qkv, p_alias.gdn_y));
    CHECK(PrefillWorkspacePlan::disjoint(p_alias.gdn_y, p_alias.gdn_y_h));

    // CRITICAL: alias_gdn && !is_hip && gdn_double_stage keeps y disjoint as a tile buffer.
    CHECK(p_ds.gdn_qkv_y_disjoint);
    CHECK(PrefillWorkspacePlan::disjoint(p_ds.gdn_qkv, p_ds.gdn_y));
    CHECK(PrefillWorkspacePlan::disjoint(p_ds.gdn_qkv, p_ds.gdn_y_h));
    CHECK(PrefillWorkspacePlan::disjoint(p_ds.gdn_y, p_ds.gdn_y_h));
    CHECK(p_ds.gdn_y.bytes == static_cast<std::uint64_t>(r_ds.gdn_tile_rows) *
                                  static_cast<std::uint64_t>(r_ds.zv) * sizeof(float));
    CHECK(p_ds.gdn_y.bytes < p_base.gdn_y.bytes);
    CHECK(p_ds.gdn_y_h.bytes == static_cast<std::uint64_t>(r_ds.chunk_tokens) *
                                    static_cast<std::uint64_t>(r_ds.zv + r_ds.zv_pad) * sizeof(std::uint16_t));

    // Small chunk smaller than gdn_tile_rows clamps tile rows to chunk_tokens.
    auto r_small = r_ds;
    r_small.chunk_tokens = 512;
    const auto p_small = plan_prefill_workspace(r_small);
    CHECK(p_small.valid);
    CHECK(p_small.gdn_qkv_y_disjoint);
    CHECK(PrefillWorkspacePlan::disjoint(p_small.gdn_qkv, p_small.gdn_y));
    CHECK(p_small.gdn_y.bytes == 512ull * static_cast<std::uint64_t>(r_small.zv) * sizeof(float));

    // HIP disables GDN aliasing completely.
    CHECK(p_hip.gdn_qkv_y_disjoint);
    CHECK(PrefillWorkspacePlan::disjoint(p_hip.gdn_qkv, p_hip.gdn_y));
    CHECK(p_hip.gdn_y.bytes == static_cast<std::uint64_t>(r_hip.chunk_tokens) *
                                   static_cast<std::uint64_t>(r_hip.zv) * sizeof(float));
}

void test_qsa_union_keeps_attn_outside() {
    auto r = make_qwen4_req(8192);
    r.alias_qsa = true;
    r.idx_fp16_check = false;
    const auto p = plan_prefill_workspace(r);
    CHECK(p.valid && p.all_aligned(256));

    // Phase 1 and Phase 2 share the union start.
    CHECK(p.qsa_kc.offset == p.qsa_attn_h.offset);
    CHECK(!PrefillWorkspacePlan::disjoint(p.qsa_kc, p.qsa_attn_h));
    // Phase 1 members are mutually disjoint.
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_kc, p.qsa_vc));
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_vc, p.qsa_idx_raw));
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_idx_raw, p.qsa_q_idx));
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_q_idx, p.qsa_sel_scores));
    // Phase 2 members are mutually disjoint.
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_attn_h, p.qsa_attn_scratch));
    // qsa_attn stays strictly OUTSIDE the union.
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_attn, p.qsa_kc));
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_attn, p.qsa_vc));
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_attn, p.qsa_idx_raw));
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_attn, p.qsa_q_idx));
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_attn, p.qsa_sel_scores));
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_attn, p.qsa_attn_h));
    CHECK(PrefillWorkspacePlan::disjoint(p.qsa_attn, p.qsa_attn_scratch));

    // idx_fp16_check disables QSA union.
    r.idx_fp16_check = true;
    const auto p_chk = plan_prefill_workspace(r);
    CHECK(p_chk.valid);
    CHECK(PrefillWorkspacePlan::disjoint(p_chk.qsa_kc, p_chk.qsa_attn_h));
    CHECK(PrefillWorkspacePlan::disjoint(p_chk.qsa_sel_scores, p_chk.qsa_attn_h));
    CHECK(PrefillWorkspacePlan::disjoint(p_chk.qsa_attn, p_chk.qsa_attn_h));
}

void test_fuse_combine_xn16_disjoint_from_moe_live() {
    auto r = make_qwen4_req(4096);
    r.hc_in_region = true;
    r.fuse_combine_write = true;
    r.alias_gdn = true;
    r.alias_qsa = true;
    r.alias_ple = true;
    const auto p = plan_prefill_workspace(r);
    CHECK(p.valid && p.all_aligned(256));
    CHECK(p.xn16.offset >= p.region.offset && p.xn16.end() <= p.region.end());
    CHECK(PrefillWorkspacePlan::disjoint(p.xn16, p.dm));
    CHECK(PrefillWorkspacePlan::disjoint(p.xn16, p.slot_dev));
    CHECK(PrefillWorkspacePlan::disjoint(p.xn16, p.w));
    CHECK(PrefillWorkspacePlan::disjoint(p.xn16, p.shared));
    CHECK(PrefillWorkspacePlan::disjoint(p.xn16, p.sg));

    // Force MoE to be the smallest sub-arena so fuse_reg_bytes dominates if needed.
    r.conv_ch = 64;
    r.zv = 64;
    r.q_full = 64;
    const auto p2 = plan_prefill_workspace(r);
    CHECK(p2.valid && p2.all_aligned(256));
    CHECK(PrefillWorkspacePlan::disjoint(p2.xn16, p2.dm));
    CHECK(PrefillWorkspacePlan::disjoint(p2.xn16, p2.slot_dev));
    CHECK(PrefillWorkspacePlan::disjoint(p2.xn16, p2.w));
    CHECK(PrefillWorkspacePlan::disjoint(p2.xn16, p2.shared));
    CHECK(PrefillWorkspacePlan::disjoint(p2.xn16, p2.sg));
}

void test_explicit_side_scratches_and_2mib_rounding() {
    auto r0 = make_qwen4_req(2048);
    r0.dense_fp4_act_bytes = 0;
    r0.gdn_tc_scratch_bytes = 0;
    r0.owned_2mib_pages = false;

    auto r1 = r0;
    r1.dense_fp4_act_bytes = 3000;
    r1.gdn_tc_scratch_bytes = 5000;

    const auto p0 = plan_prefill_workspace(r0);
    const auto p1 = plan_prefill_workspace(r1);
    CHECK(p0.valid && p1.valid);
    CHECK(p1.dense_fp4_act.bytes == 3000);
    CHECK(p1.gdn_tc_scratch.bytes == 5000);
    CHECK(PrefillWorkspacePlan::disjoint(p1.dense_fp4_act, p1.gdn_tc_scratch));
    CHECK(PrefillWorkspacePlan::disjoint(p1.dense_fp4_act, p1.region));
    CHECK(PrefillWorkspacePlan::disjoint(p1.gdn_tc_scratch, p1.ring));
    const std::uint64_t expected_delta =
        strata::core::pf_alias_take256(3000) + strata::core::pf_alias_take256(5000);
    CHECK(p1.total_bytes - p0.total_bytes == expected_delta);

    auto r2 = r1;
    r2.owned_2mib_pages = true;
    const auto p2 = plan_prefill_workspace(r2);
    CHECK(p2.valid);
    CHECK((p2.total_bytes % (2ull << 20)) == 0);
    CHECK(p2.total_bytes >= p1.total_bytes);
    CHECK(p2.total_bytes - p1.total_bytes < (2ull << 20));
}

void test_invalid_inputs_and_overflow() {
    auto r = make_qwen4_req(1024);
    r.chunk_tokens = 0;
    CHECK(!plan_prefill_workspace(r).valid);

    r = make_qwen4_req(-16);
    CHECK(!plan_prefill_workspace(r).valid);

    r = make_qwen4_req(1024);
    r.n_embd = 0;
    CHECK(!plan_prefill_workspace(r).valid);

    r = make_qwen4_req(1024);
    r.n_embd = -1;
    CHECK(!plan_prefill_workspace(r).valid);

    r = make_qwen4_req(1024);
    r.gdn_double_stage = true;
    r.gdn_tile_rows = 0;
    CHECK(!plan_prefill_workspace(r).valid);

    r = make_qwen4_req(1024);
    r.hc = (std::numeric_limits<std::int64_t>::max)() / 4;
    CHECK(!plan_prefill_workspace(r).valid);

    r = make_qwen4_req(1024);
    r.stage_slots = (std::numeric_limits<std::int64_t>::max)() / 2;
    r.max_blob_bytes = 1024;
    CHECK(!plan_prefill_workspace(r).valid);

    r = make_qwen4_req(1024);
    r.top_k = -3;
    CHECK(!plan_prefill_workspace(r).valid);
}

} // namespace

int main() {
    test_disjoint_helper();
    test_baseline_and_alignment();
    test_ple_alias_no_double_charge();
    test_gdn_alias_and_double_stage_coexistence();
    test_qsa_union_keeps_attn_outside();
    test_fuse_combine_xn16_disjoint_from_moe_live();
    test_explicit_side_scratches_and_2mib_rounding();
    test_invalid_inputs_and_overflow();
    std::printf("prefill_workspace_plan_test: %d checks passed\n", g_pass);
    return 0;
}
