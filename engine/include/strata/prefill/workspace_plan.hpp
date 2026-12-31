// SPDX-License-Identifier: MIT
// include/strata/prefill/workspace_plan.hpp - Pure C++17 prefill workspace layout planner.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Strict C++17 portable header: zero GPU headers, zero std::getenv, zero virtual dispatch,
// zero mutable global or thread_local state.
#pragma once

#pragma push_macro("DeviceCapabilities")
#undef DeviceCapabilities
#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max

#include "strata/core/pf_alias.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::prefill {

struct PrefillWorkspaceRequest {
    std::int64_t n_embd = 0;
    std::int64_t hc = 0;
    std::int64_t hc_lr = 0;
    std::int64_t n_expert = 0;
    std::int64_t top_k = 0;
    std::int64_t i_moe = 0;
    std::int64_t conv_ch = 0;
    std::int64_t zv = 0;
    std::int64_t zv_pad = 0;
    std::int64_t k_kv_w = 0;
    std::int64_t k_idx_k = 0;
    std::int64_t k_idx_qw = 0;
    std::int64_t q_full = 0;
    std::int64_t chunk_tokens = 0;
    std::int64_t tail_tokens = 0;
    std::int64_t max_blocks = 0;
    std::int64_t sel_batch = 0;
    std::int64_t attn_batch = 0;
    std::int64_t attn_scratch_floats = 0;
    std::int64_t cap = 0;
    std::int64_t ring_slots = 0;
    std::int64_t stage_slots = 0;
    std::uint64_t max_blob_bytes = 0;
    std::int64_t gemm_scratch_elems = 0;
    bool has_source = false;
    bool fused_layout = false;
    bool hc_in_region = false;
    bool fuse_combine_write = false;
    bool alias_gdn = false;
    bool alias_qsa = false;
    bool alias_ple = false;
    bool gdn_double_stage = false;
    bool r16 = false;
    bool loop_enabled = false;
    bool dequant_side = false;
    bool owned_2mib_pages = false;
    bool mmq_any = false;
    bool idx_fp16_check = false;
    bool is_hip = false;
    std::uint64_t dense_fp4_act_bytes = 0;
    std::uint64_t gdn_tc_scratch_bytes = 0;
    std::int64_t gdn_tile_rows = 2048;
};

struct BufferSlice {
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;

    constexpr bool empty() const noexcept { return bytes == 0; }
    constexpr std::uint64_t end() const noexcept { return offset + bytes; }
};

struct PrefillWorkspacePlan {
    bool valid = false;
    const char* error = "";
    std::uint64_t total_bytes = 0;
    BufferSlice region{};
    BufferSlice bo{};
    BufferSlice emb{};
    BufferSlice ple_emb{};
    BufferSlice mixed{};
    BufferSlice mixed_bf{};
    BufferSlice mixed_h{};
    BufferSlice xn16{};
    BufferSlice dm{};
    BufferSlice slot_dev{};
    BufferSlice w{};
    BufferSlice shared{};
    BufferSlice sg{};
    BufferSlice gdn_qkv{};
    BufferSlice gdn_y{};
    BufferSlice gdn_y_h{};
    BufferSlice qsa_kc{};
    BufferSlice qsa_vc{};
    BufferSlice qsa_idx_raw{};
    BufferSlice qsa_q_idx{};
    BufferSlice qsa_sel_scores{};
    BufferSlice qsa_attn{};
    BufferSlice qsa_attn_h{};
    BufferSlice qsa_attn_scratch{};
    BufferSlice ring{};
    BufferSlice dense_fp4_act{};
    BufferSlice gdn_tc_scratch{};
    std::int64_t gemm_scratch_elems = 0;
    bool gdn_qkv_y_disjoint = true;

    static constexpr bool disjoint(BufferSlice a, BufferSlice b) noexcept {
        if (a.empty() || b.empty()) return true;
        const bool a_before_b = (a.offset <= b.offset) && (a.bytes <= b.offset - a.offset);
        const bool b_before_a = (b.offset <= a.offset) && (b.bytes <= a.offset - b.offset);
        return a_before_b || b_before_a;
    }

    bool all_aligned(std::uint64_t align) const noexcept {
        if (align == 0) return false;
        const BufferSlice slices[] = {
            region,       bo,           emb,          ple_emb,        mixed,
            mixed_bf,     mixed_h,      xn16,         dm,             slot_dev,
            w,            shared,       sg,           gdn_qkv,        gdn_y,
            gdn_y_h,      qsa_kc,       qsa_vc,       qsa_idx_raw,    qsa_q_idx,
            qsa_sel_scores, qsa_attn,   qsa_attn_h,   qsa_attn_scratch,
            ring,         dense_fp4_act, gdn_tc_scratch,
        };
        for (const auto& s : slices) {
            if (!s.empty() && (s.offset % align) != 0) return false;
        }
        return true;
    }
};

namespace workspace_detail {

inline constexpr std::uint64_t kAlign = 256ull;
inline constexpr std::uint64_t kGuard = 256ull;
inline constexpr std::uint64_t kPage2MiB = 2ull << 20;

inline bool checked_add(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a > (std::numeric_limits<std::uint64_t>::max)() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a != 0 && b > (std::numeric_limits<std::uint64_t>::max)() / a) return false;
    out = a * b;
    return true;
}

inline bool checked_mul3(std::uint64_t a, std::uint64_t b, std::uint64_t c, std::uint64_t& out) noexcept {
    std::uint64_t tmp = 0;
    return checked_mul(a, b, tmp) && checked_mul(tmp, c, out);
}

inline bool checked_align_up(std::uint64_t n, std::uint64_t align, std::uint64_t& out) noexcept {
    if (align == 0) return false;
    const std::uint64_t rem = n % align;
    if (rem == 0) {
        out = n;
        return true;
    }
    return checked_add(n, align - rem, out);
}

inline bool checked_take256(std::uint64_t bytes, std::uint64_t& stride) noexcept {
    std::uint64_t guarded = 0;
    if (!checked_add(bytes, kGuard, guarded)) return false;
    if (!checked_align_up(guarded, kAlign, stride)) return false;
    return stride == core::pf_alias_take256(bytes);
}

struct CheckedCursor {
    std::uint64_t used = 0;
    bool ok = true;

    BufferSlice take(std::uint64_t bytes) noexcept {
        if (!ok) return {};
        if (bytes == 0) return {used, 0};
        std::uint64_t stride = 0;
        std::uint64_t next = 0;
        if (!checked_take256(bytes, stride) || !checked_add(used, stride, next)) {
            ok = false;
            return {};
        }
        const BufferSlice s{used, bytes};
        used = next;
        return s;
    }

    BufferSlice take_elems(std::uint64_t a, std::uint64_t b, std::uint64_t elem_bytes) noexcept {
        if (!ok) return {};
        std::uint64_t bytes = 0;
        if (!checked_mul3(a, b, elem_bytes, bytes)) {
            ok = false;
            return {};
        }
        return take(bytes);
    }

    BufferSlice take_elems3(std::uint64_t a, std::uint64_t b, std::uint64_t c, std::uint64_t elem_bytes) noexcept {
        if (!ok) return {};
        std::uint64_t count = 0;
        std::uint64_t bytes = 0;
        if (!checked_mul3(a, b, c, count) || !checked_mul(count, elem_bytes, bytes)) {
            ok = false;
            return {};
        }
        return take(bytes);
    }
};

inline bool shift_slice(BufferSlice& s, std::uint64_t base) noexcept {
    if (s.empty()) {
        s.offset = 0;
        return true;
    }
    std::uint64_t shifted = 0;
    std::uint64_t end = 0;
    if (!checked_add(s.offset, base, shifted) || !checked_add(shifted, s.bytes, end)) return false;
    s.offset = shifted;
    return true;
}

inline std::uint64_t max2(std::uint64_t a, std::uint64_t b) noexcept {
    return a >= b ? a : b;
}

inline PrefillWorkspacePlan fail_plan(const char* msg) noexcept {
    PrefillWorkspacePlan p{};
    p.valid = false;
    p.error = msg;
    return p;
}

inline bool non_negative_inputs(const PrefillWorkspaceRequest& r) noexcept {
    return r.hc >= 0 && r.hc_lr >= 0 && r.n_expert >= 0 && r.top_k >= 0 && r.i_moe >= 0 &&
           r.conv_ch >= 0 && r.zv >= 0 && r.zv_pad >= 0 && r.k_kv_w >= 0 && r.k_idx_k >= 0 &&
           r.k_idx_qw >= 0 && r.q_full >= 0 && r.tail_tokens >= 0 && r.max_blocks >= 0 &&
           r.sel_batch >= 0 && r.attn_batch >= 0 && r.attn_scratch_floats >= 0 && r.cap >= 0 &&
           r.ring_slots >= 0 && r.stage_slots >= 0 && r.gemm_scratch_elems >= 0 &&
           r.gdn_tile_rows >= 0;
}

} // namespace workspace_detail

inline PrefillWorkspacePlan plan_prefill_workspace(const PrefillWorkspaceRequest& req) noexcept {
    using namespace workspace_detail;

    if (req.chunk_tokens <= 0) return fail_plan("chunk_tokens must be positive");
    if (req.n_embd <= 0) return fail_plan("n_embd must be positive");
    if (!non_negative_inputs(req)) return fail_plan("negative workspace dimension");
    if (req.gdn_double_stage && req.gdn_tile_rows <= 0) {
        return fail_plan("gdn_tile_rows must be positive when gdn_double_stage is enabled");
    }

    const std::uint64_t T = static_cast<std::uint64_t>(req.chunk_tokens);
    const std::uint64_t N = static_cast<std::uint64_t>(req.n_embd);
    const std::uint64_t HC = static_cast<std::uint64_t>(req.hc);
    const std::uint64_t LR = static_cast<std::uint64_t>(req.hc_lr);
    const std::uint64_t E = static_cast<std::uint64_t>(req.n_expert);
    const std::uint64_t K = static_cast<std::uint64_t>(req.top_k);
    const std::uint64_t IM = static_cast<std::uint64_t>(req.i_moe);
    const std::uint64_t C = static_cast<std::uint64_t>(req.conv_ch);
    const std::uint64_t ZV = static_cast<std::uint64_t>(req.zv);
    const std::uint64_t ZV_PAD = static_cast<std::uint64_t>(req.zv_pad);
    const std::uint64_t K_KV = static_cast<std::uint64_t>(req.k_kv_w);
    const std::uint64_t K_IDX_K = static_cast<std::uint64_t>(req.k_idx_k);
    const std::uint64_t K_IDX_QW = static_cast<std::uint64_t>(req.k_idx_qw);
    const std::uint64_t Q_FULL = static_cast<std::uint64_t>(req.q_full);
    const std::uint64_t MAX_BLK = static_cast<std::uint64_t>(req.max_blocks);
    const std::uint64_t SEL_B = static_cast<std::uint64_t>(req.sel_batch);
    const std::uint64_t ATTN_B = static_cast<std::uint64_t>(req.attn_batch);
    const std::uint64_t ATTN_SF = static_cast<std::uint64_t>(req.attn_scratch_floats);
    const std::uint64_t CAP = static_cast<std::uint64_t>(req.cap);

    std::uint64_t D = 0;
    if (!checked_mul(N, HC, D)) return fail_plan("n_embd * hc overflow");
    std::uint64_t ZVP = 0;
    if (!checked_add(ZV, ZV_PAD, ZVP)) return fail_plan("zv + zv_pad overflow");

    PrefillWorkspacePlan plan{};
    CheckedCursor top{};

    // Persistent chunk buffers. bo aliases emb with zero extra charge.
    plan.emb = top.take_elems(T, N, sizeof(float));
    plan.bo = plan.emb;
    (void) top.take_elems(T, D, sizeof(float)); // R (r16 aliases the lower half of R)
    if (req.loop_enabled) {
        (void) top.take_elems(T, D, sizeof(float)); // R_anchor
        (void) top.take_elems(T, D, sizeof(float)); // R_mprev
        (void) top.take_elems(T, 1, sizeof(float)); // cd_omega
    }
    (void) top.take_elems(T, HC, sizeof(float)); // grs
    if (!req.hc_in_region) {
        plan.xn16 = top.take_elems(T, D, sizeof(std::uint16_t));
        (void) top.take_elems(T, LR, sizeof(float));         // lo
        (void) top.take_elems(T, LR, sizeof(std::uint16_t)); // lo16
        (void) top.take_elems(T, D, sizeof(float));          // gated
    }
    (void) top.take_elems(T, HC, sizeof(float)); // inj
    (void) top.take_elems(T, HC, sizeof(float)); // inj_next
    plan.mixed = top.take_elems(T, N, sizeof(float));
    plan.mixed_bf = top.take_elems(T, N, sizeof(std::uint16_t));
    plan.mixed_h = top.take_elems(T, N, sizeof(std::uint16_t));
    if (!top.ok) return fail_plan("persistent workspace buffer overflow");

    // 1. GDN sub-arena inside shared region.
    CheckedCursor gdn{};
    const bool gdn_alias_active = req.alias_gdn && !req.is_hip;
    if (gdn_alias_active && req.gdn_double_stage) {
        const std::uint64_t tile_rows =
            static_cast<std::uint64_t>(req.gdn_tile_rows) < T ? static_cast<std::uint64_t>(req.gdn_tile_rows) : T;
        plan.gdn_qkv = gdn.take_elems(T, C, sizeof(float));
        plan.gdn_y = gdn.take_elems(tile_rows, ZV, sizeof(float));
        plan.gdn_y_h = gdn.take_elems(T, ZVP, sizeof(std::uint16_t));
        plan.gdn_qkv_y_disjoint = PrefillWorkspacePlan::disjoint(plan.gdn_qkv, plan.gdn_y);
    } else if (gdn_alias_active) {
        std::uint64_t qkv_bytes = 0;
        std::uint64_t y_bytes = 0;
        std::uint64_t y_h_bytes = 0;
        std::uint64_t qkv_stride = 0;
        std::uint64_t y_stride = 0;
        std::uint64_t y_h_stride = 0;
        std::uint64_t phase2_bytes = 0;
        if (!checked_mul3(T, C, sizeof(float), qkv_bytes) ||
            !checked_mul3(T, ZV, sizeof(float), y_bytes) ||
            !checked_mul3(T, ZVP, sizeof(std::uint16_t), y_h_bytes) ||
            !checked_take256(qkv_bytes, qkv_stride) ||
            !checked_take256(y_bytes, y_stride) ||
            !checked_take256(y_h_bytes, y_h_stride) ||
            !checked_add(y_stride, y_h_stride, phase2_bytes)) {
            return fail_plan("gdn union workspace overflow");
        }
        const auto ul = core::pf_alias_gdn_union(T, C, ZV, ZVP);
        const std::uint64_t union_base = gdn.used;
        (void) gdn.take(ul.union_bytes);
        plan.gdn_qkv = {union_base, qkv_bytes};
        plan.gdn_y = {union_base + ul.y_off, y_bytes};
        plan.gdn_y_h = {union_base + ul.y_h_off, y_h_bytes};
        plan.gdn_qkv_y_disjoint = PrefillWorkspacePlan::disjoint(plan.gdn_qkv, plan.gdn_y);
    } else {
        plan.gdn_qkv = gdn.take_elems(T, C, sizeof(float));
        plan.gdn_y = gdn.take_elems(T, ZV, sizeof(float));
        plan.gdn_y_h = gdn.take_elems(T, ZVP, sizeof(std::uint16_t));
        plan.gdn_qkv_y_disjoint = PrefillWorkspacePlan::disjoint(plan.gdn_qkv, plan.gdn_y);
    }
    if (!gdn.ok) return fail_plan("gdn workspace overflow");

    // 2. QSA sub-arena inside shared region (qsa_attn always outside union).
    CheckedCursor qsa{};
    (void) qsa.take_elems(T, Q_FULL, sizeof(float)); // Qf
    plan.qsa_attn = qsa.take_elems(T, ZV, sizeof(float));
    (void) qsa.take_elems(T, CAP, sizeof(std::int32_t)); // sel_ids
    if (req.alias_qsa && !req.idx_fp16_check) {
        std::uint64_t kc_b = 0, vc_b = 0, ir_b = 0, qi_b = 0, ss_b = 0, ah_b = 0, as_b = 0;
        std::uint64_t kc_s = 0, vc_s = 0, ir_s = 0, qi_s = 0, ss_s = 0, ah_s = 0, as_s = 0;
        std::uint64_t p1 = 0, p2 = 0, tmp = 0;
        if (!checked_mul3(T, K_KV, sizeof(float), kc_b) ||
            !checked_mul3(T, K_KV, sizeof(float), vc_b) ||
            !checked_mul3(T, K_IDX_K, sizeof(float), ir_b) ||
            !checked_mul3(T, K_IDX_QW, sizeof(float), qi_b) ||
            !checked_mul3(SEL_B, MAX_BLK, sizeof(float), ss_b) ||
            !checked_mul3(T, ZVP, sizeof(std::uint16_t), ah_b) ||
            !checked_mul3(ATTN_B, ATTN_SF, sizeof(float), as_b) ||
            !checked_take256(kc_b, kc_s) ||
            !checked_take256(vc_b, vc_s) ||
            !checked_take256(ir_b, ir_s) ||
            !checked_take256(qi_b, qi_s) ||
            !checked_take256(ss_b, ss_s) ||
            !checked_take256(ah_b, ah_s) ||
            !checked_take256(as_b, as_s) ||
            !checked_add(kc_s, vc_s, tmp) ||
            !checked_add(tmp, ir_s, tmp) ||
            !checked_add(tmp, qi_s, tmp) ||
            !checked_add(tmp, ss_s, p1) ||
            !checked_add(ah_s, as_s, p2)) {
            return fail_plan("qsa union workspace overflow");
        }
        const auto ul = core::pf_alias_qsa_union(T, K_KV, K_IDX_K, K_IDX_QW, ZVP, SEL_B, MAX_BLK, ATTN_B, ATTN_SF);
        const std::uint64_t union_base = qsa.used;
        (void) qsa.take(ul.union_bytes);
        plan.qsa_kc = {union_base + ul.kc_off, kc_b};
        plan.qsa_vc = {union_base + ul.vc_off, vc_b};
        plan.qsa_idx_raw = {union_base + ul.idx_raw_off, ir_b};
        plan.qsa_q_idx = {union_base + ul.q_idx_off, qi_b};
        plan.qsa_sel_scores = {union_base + ul.sel_scores_off, ss_b};
        plan.qsa_attn_h = {union_base + ul.attn_h_off, ah_b};
        plan.qsa_attn_scratch = {union_base + ul.attn_scratch_off, as_b};
    } else {
        plan.qsa_kc = qsa.take_elems(T, K_KV, sizeof(float));
        plan.qsa_vc = qsa.take_elems(T, K_KV, sizeof(float));
        plan.qsa_idx_raw = qsa.take_elems(T, K_IDX_K, sizeof(float));
        plan.qsa_q_idx = qsa.take_elems(T, K_IDX_QW, sizeof(float));
        plan.qsa_sel_scores = qsa.take_elems(SEL_B, MAX_BLK, sizeof(float));
        plan.qsa_attn_h = qsa.take_elems(T, ZVP, sizeof(std::uint16_t));
        plan.qsa_attn_scratch = qsa.take_elems(ATTN_B, ATTN_SF, sizeof(float));
    }
    if (!qsa.ok) return fail_plan("qsa workspace overflow");

    // 3. MoE sub-arena inside shared region.
    CheckedCursor moe{};
    (void) moe.take_elems(T, E, sizeof(float));          // logits
    plan.w = moe.take_elems(T, K, sizeof(float));
    (void) moe.take_elems(T, K, sizeof(std::int32_t));   // ids
    plan.slot_dev = moe.take_elems(T, K, sizeof(std::int32_t));
    (void) moe.take_elems(T, K, sizeof(std::int32_t));   // src_dev
    plan.dm = moe.take_elems3(T, K, N, sizeof(float));
    (void) moe.take_elems(T, IM, sizeof(float));         // sgate
    (void) moe.take_elems(T, IM, sizeof(float));         // sup
    (void) moe.take_elems(T, IM, sizeof(std::uint16_t)); // sh_h
    plan.shared = moe.take_elems(T, N, sizeof(float));
    plan.sg = moe.take_elems(T, 1, sizeof(float));
    const std::uint64_t moe_live_end = moe.used;
    if (!moe.ok) return fail_plan("moe workspace overflow");

    // 4. HC sub-arena when placed inside region.
    std::uint64_t hc_bytes = 0;
    std::uint64_t fuse_reg_bytes = 0;
    std::uint64_t xn16_bytes = 0;
    std::uint64_t xn16_aligned = 0;
    std::uint64_t xn16_front_end = 0;
    if (req.hc_in_region) {
        CheckedCursor hc{};
        (void) hc.take_elems(T, LR, sizeof(float));         // lo
        (void) hc.take_elems(T, LR, sizeof(std::uint16_t)); // lo16
        (void) hc.take_elems(T, D, sizeof(float));          // gated
        if (!hc.ok) return fail_plan("hc region workspace overflow");
        if (!checked_mul3(T, D, sizeof(std::uint16_t), xn16_bytes) ||
            !checked_align_up(xn16_bytes, kAlign, xn16_aligned) ||
            !checked_align_up(hc.used, kAlign, xn16_front_end) ||
            !checked_add(xn16_front_end, xn16_aligned, hc_bytes)) {
            return fail_plan("hc region xn16 overflow");
        }
        if (req.fuse_combine_write) {
            std::uint64_t live_aligned = 0;
            if (!checked_align_up(moe_live_end, kAlign, live_aligned) ||
                !checked_add(live_aligned, xn16_aligned, fuse_reg_bytes)) {
                return fail_plan("fuse combine region overflow");
            }
        }
    }

    std::uint64_t region_bytes = max2(max2(gdn.used, qsa.used), moe.used);
    region_bytes = max2(region_bytes, max2(hc_bytes, fuse_reg_bytes));

    plan.region = top.take(region_bytes);
    if (!top.ok) return fail_plan("shared region overflow");

    if (req.hc_in_region) {
        const std::uint64_t end_al = region_bytes & ~(kAlign - 1ull);
        const std::uint64_t xn16_off = end_al >= xn16_aligned ? (end_al - xn16_aligned) : 0;
        plan.xn16 = {xn16_off, xn16_bytes};
        if (!shift_slice(plan.xn16, plan.region.offset)) return fail_plan("xn16 offset overflow");
    }

    if (!shift_slice(plan.gdn_qkv, plan.region.offset) ||
        !shift_slice(plan.gdn_y, plan.region.offset) ||
        !shift_slice(plan.gdn_y_h, plan.region.offset) ||
        !shift_slice(plan.qsa_kc, plan.region.offset) ||
        !shift_slice(plan.qsa_vc, plan.region.offset) ||
        !shift_slice(plan.qsa_idx_raw, plan.region.offset) ||
        !shift_slice(plan.qsa_q_idx, plan.region.offset) ||
        !shift_slice(plan.qsa_sel_scores, plan.region.offset) ||
        !shift_slice(plan.qsa_attn, plan.region.offset) ||
        !shift_slice(plan.qsa_attn_h, plan.region.offset) ||
        !shift_slice(plan.qsa_attn_scratch, plan.region.offset) ||
        !shift_slice(plan.w, plan.region.offset) ||
        !shift_slice(plan.slot_dev, plan.region.offset) ||
        !shift_slice(plan.dm, plan.region.offset) ||
        !shift_slice(plan.shared, plan.region.offset) ||
        !shift_slice(plan.sg, plan.region.offset)) {
        return fail_plan("region slice shift overflow");
    }

    // Explicit dense GEMM dequant scratch (no hidden fudge factor).
    plan.gemm_scratch_elems = req.gemm_scratch_elems;
    if (req.gemm_scratch_elems > 0) {
        const std::uint64_t copies = req.dequant_side ? 2ull : 1ull;
        (void) top.take_elems(static_cast<std::uint64_t>(req.gemm_scratch_elems), copies, sizeof(std::uint16_t));
    }

    // Explicit side scratches for dense FP4 activations and GDN tensor-core prep.
    plan.dense_fp4_act = top.take(req.dense_fp4_act_bytes);
    plan.gdn_tc_scratch = top.take(req.gdn_tc_scratch_bytes);

    // Staging ring buffer.
    const std::uint64_t ring_count =
        req.stage_slots > 0 ? static_cast<std::uint64_t>(req.stage_slots)
                            : (req.has_source && req.ring_slots > 0 ? static_cast<std::uint64_t>(req.ring_slots) : 0ull);
    std::uint64_t ring_bytes = 0;
    if (!checked_mul(ring_count, req.max_blob_bytes, ring_bytes)) return fail_plan("ring buffer overflow");
    plan.ring = top.take(ring_bytes);

    // PLE embedding buffer: alias bo (= emb) when alias_ple is enabled.
    if (req.alias_ple) {
        plan.ple_emb = plan.bo;
    } else {
        plan.ple_emb = top.take_elems(T, N, sizeof(float));
    }

    if (!top.ok) return fail_plan("workspace total overflow");

    std::uint64_t total = top.used;
    if (req.owned_2mib_pages) {
        if (!checked_align_up(total, kPage2MiB, total)) return fail_plan("2 MiB page rounding overflow");
    }

    plan.total_bytes = total;
    plan.valid = true;
    plan.error = "";
    return plan;
}

struct GdnAliasTileLayout {
    std::uint64_t qkv_bytes = 0;
    std::uint64_t y_bytes = 0;
    std::uint64_t y_off = 0;
    std::uint64_t y_h_bytes = 0;
    std::uint64_t y_h_off = 0;
    std::uint64_t total_bytes = 0;
};

// Disjoint 2048-row y tile layout so STRATA_PF_ALIAS=1 coexists cleanly with gdn_scan_double.
inline constexpr GdnAliasTileLayout gdn_alias_disjoint_y_layout(
    std::uint64_t T, std::uint64_t C, std::uint64_t ZV, std::uint64_t ZVP,
    std::uint64_t tile_rows = 2048) noexcept {
    constexpr std::uint64_t kA = 256ull;
    const std::uint64_t tr = (tile_rows < T) ? tile_rows : T;
    const std::uint64_t qkv_b = ((T * C * sizeof(float)) + (kA - 1)) & ~(kA - 1);
    const std::uint64_t y_b = ((tr * ZV * sizeof(float)) + (kA - 1)) & ~(kA - 1);
    const std::uint64_t yh_b = ((T * ZVP * sizeof(std::uint16_t)) + (kA - 1)) & ~(kA - 1);
    return {qkv_b, y_b, qkv_b, yh_b, qkv_b + y_b, qkv_b + y_b + yh_b};
}

} // namespace strata::prefill

#pragma pop_macro("max")
#pragma pop_macro("min")
#pragma pop_macro("DeviceCapabilities")
